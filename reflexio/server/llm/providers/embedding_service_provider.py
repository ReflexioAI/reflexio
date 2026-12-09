"""HTTP embedding service provider.

This module is the routing boundary between Reflexio's LLM client and an
OpenAI-compatible embedding service. It lets local Claude Smart installs keep
one model process alive across backend workers, Claude Code, and Codex, while
also supporting a horizontally-scaled internal service in cloud deployments.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache
from ipaddress import ip_address
from time import monotonic
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

from reflexio.embedding_requests import (
    PREFERRED_EMBEDDING_BATCH_SIZE_HEADER,
    embedding_request_max_texts,
    parse_preferred_embedding_batch_size_header,
    parse_preferred_embedding_batch_sizes,
    rejected_embedding_input_limit,
)
from reflexio.inference_launch import container_inference_launch
from reflexio.inference_launch import (
    inference_service_url as resolve_inference_service_url,
)
from reflexio.removed_env import reject_removed_env
from reflexio.server.env_utils import env_str, positive_int_env
from reflexio.server.llm.call_deadline import remaining_call_time
from reflexio.server.search_runtime import (
    checkpoint as _search_checkpoint,
)
from reflexio.server.search_runtime import (
    current,
    http_request_deadline,
    increment,
)
from reflexio.server.search_runtime import (
    remaining as _search_remaining,
)
from reflexio.server.tracing import profile_step

_LOGGER = logging.getLogger(__name__)

EmbeddingProviderMode = Literal["cloud", "local_service", "internal_service", "off"]

_ENV_PROVIDER = "REFLEXIO_EMBEDDING_PROVIDER"
_ENV_SERVICE_URL = "REFLEXIO_EMBEDDING_SERVICE_URL"
_ENV_QUERY_URL = "REFLEXIO_QUERY_EMBEDDING_SERVICE_URL"

_query_contract_cache: dict[tuple[int, str, str], tuple[str, str, int]] = {}
_query_contract_lock = threading.Lock()
_ENV_TIMEOUT_MS = "REFLEXIO_EMBEDDING_SERVICE_TIMEOUT_MS"
CUSTOM_EMBEDDING_MODEL = "custom"
_DEFAULT_INTERNAL_SERVICE_TIMEOUT_MS = 2_000
_DEFAULT_LOCAL_SERVICE_TIMEOUT_MS = 30_000
# Keep-alive must expire below the ALB's default 60s idle timeout so the pool
# never hands out a connection the load balancer already closed.
_HTTP_KEEPALIVE_EXPIRY_SECONDS = 50.0
_EMBEDDING_RETRY_BACKOFF_SECONDS = 0.1
_SERVICE_MODES = {"local_service", "internal_service"}
_VALID_MODES = {"cloud", *_SERVICE_MODES, "off"}
_http_client_lock = threading.Lock()
_http_client_instance: httpx.Client | None = None
_http_client_pid: int | None = None
_configured_model_cache: dict[tuple[int, str], InferenceServiceCapabilities] = {}
_configured_model_lock = threading.Lock()
_ADVERTISED_CAPABILITY_LOCK_SECONDS = 5
_api_local_query_service_url: str | None = None


class EmbeddingUnavailableError(RuntimeError):
    """Raised when the configured embedding provider is unavailable."""


def remaining(default: float = 30.0) -> float:
    """Respect both the search request and the enclosing compute attempt."""
    return remaining_call_time(_search_remaining(default))


def checkpoint() -> None:
    _search_checkpoint()
    remaining_call_time()


@dataclass(frozen=True)
class InferenceServiceCapabilities:
    """Process-cached model contract advertised by one inference service."""

    configured_model: str
    configured_reranker_model: str | None
    reranker_enabled: bool
    reranker_ready: bool
    workload: str = "shared"
    preferred_embedding_batch_sizes: Mapping[str, int] | None = field(
        default=None, hash=False
    )

    def __post_init__(self) -> None:
        if self.preferred_embedding_batch_sizes is not None:
            object.__setattr__(
                self,
                "preferred_embedding_batch_sizes",
                MappingProxyType(dict(self.preferred_embedding_batch_sizes)),
            )


def inference_service_url() -> str:
    """Return the shared local/internal inference-service base URL.

    This resolver is model-agnostic so non-embedding capabilities such as
    reranking can share the same daemon even when an organization uses cloud
    embeddings.
    """
    return resolve_inference_service_url(os.environ)


def remote_inference_service_configured() -> bool:
    """Return whether the configured inference URL targets a non-loopback host."""
    configured = os.environ.get(_ENV_SERVICE_URL, "").strip()
    if not configured:
        return False
    hostname = urlsplit(configured).hostname
    if hostname is None or hostname.lower() == "localhost":
        return False
    try:
        return not ip_address(hostname).is_loopback
    except ValueError:
        return True


def embedding_service_url(mode: EmbeddingProviderMode | None = None) -> str:
    """Return the configured embedding service URL.

    ``local_service`` defaults to ``127.0.0.1:$EMBEDDING_PORT`` so local
    Claude Smart hosts can share a single machine daemon. ``internal_service``
    requires an explicit URL because it is deployment-specific.
    """
    resolved = mode or embedding_provider_mode()
    configured = os.environ.get(_ENV_SERVICE_URL, "").strip()
    if configured:
        return inference_service_url()
    if resolved == "local_service":
        return inference_service_url()
    raise EmbeddingUnavailableError(
        f"{_ENV_SERVICE_URL} is required when {_ENV_PROVIDER}={resolved}"
    )


def embedding_service_timeout_seconds(
    mode: EmbeddingProviderMode | None = None,
) -> float:
    raw = os.environ.get(_ENV_TIMEOUT_MS)
    if raw is None:
        resolved = mode or embedding_provider_mode()
        if resolved == "local_service":
            return _DEFAULT_LOCAL_SERVICE_TIMEOUT_MS / 1000
        return _DEFAULT_INTERNAL_SERVICE_TIMEOUT_MS / 1000
    try:
        timeout_ms = int(raw)
    except ValueError as exc:
        raise EmbeddingUnavailableError(
            f"{_ENV_TIMEOUT_MS} must be an integer number of milliseconds"
        ) from exc
    return max(timeout_ms, 1) / 1000


def _is_local_model(model: str | None) -> bool:
    return bool(model and model.startswith("local/"))


def _uses_embedding_service(model: str | None) -> bool:
    return model == CUSTOM_EMBEDDING_MODEL or _is_local_model(model)


def resolve_service_configured_model(
    model: str | None = CUSTOM_EMBEDDING_MODEL,
) -> str:
    """Resolve ``custom`` to the service's authoritative, process-cached model.

    Exact cloud and local model names pass through unchanged. The service model
    is immutable for a data-plane process lifetime; operators restart the data
    plane after changing the model behind an endpoint.
    """
    if model and model != CUSTOM_EMBEDDING_MODEL:
        return model
    return resolve_inference_service_capabilities().configured_model


def resolve_service_configured_reranker_model() -> str:
    """Return the service-advertised concrete reranker model."""
    model = resolve_inference_service_capabilities().configured_reranker_model
    if model is None:
        raise EmbeddingUnavailableError(
            f"{inference_service_url()}/health did not return configured_reranker_model"
        )
    return model


def cached_inference_service_capabilities() -> InferenceServiceCapabilities | None:
    """Return this process/endpoint contract without network or lock waits."""
    return _configured_model_cache.get((os.getpid(), inference_service_url()))


def resolve_inference_service_capabilities(
    *,
    advertised: dict[str, Any] | None = None,
    service_url: str | None = None,
    query_worker: bool = False,
) -> InferenceServiceCapabilities:
    """Discover and process-cache both models with one ``/health`` request.

    A host may supply a bounded fresh health response to qualify a cold cache
    without another HTTP request. An existing process contract remains immutable;
    supplied metadata never replaces it. Supplied responses wait at most five
    seconds for another caller currently discovering the initial contract.

    Raises:
        EmbeddingUnavailableError: If the provider is ``off``, or the service
            cannot be reached.
    """
    checkpoint()
    # Honour an explicit `off` before deriving a service mode. Deriving one
    # unconditionally made `off` unreachable here: the caller got a connection
    # error against a service it had just disabled, rather than being told the
    # provider is off.
    if embedding_provider_mode() == "off":
        raise EmbeddingUnavailableError(
            f"Embedding provider is disabled ({_ENV_PROVIDER}=off); "
            "no service model can be discovered"
        )
    mode: EmbeddingProviderMode = (
        "internal_service"
        if os.environ.get(_ENV_SERVICE_URL, "").strip()
        else "local_service"
    )
    service_url = (service_url or embedding_service_url(mode)).rstrip("/")
    cache_key = (os.getpid(), service_url)
    cached = _configured_model_cache.get(cache_key)
    if cached is not None:
        return cached
    admission_seconds = (
        _ADVERTISED_CAPABILITY_LOCK_SECONDS
        if advertised is not None
        else embedding_service_timeout_seconds(mode)
    )
    discovery_deadline = time.monotonic() + remaining(admission_seconds)
    admitted = _configured_model_lock.acquire(timeout=remaining(admission_seconds))
    if not admitted:
        raise EmbeddingUnavailableError("Inference capability discovery is busy")
    try:
        checkpoint()
        cached = _configured_model_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            if advertised is None:
                body = _inference_service_health(
                    service_url,
                    seconds=max(0, discovery_deadline - time.monotonic()),
                )
            else:
                body = advertised
            checkpoint()
            configured_model = body.get("configured_model")
        except (
            httpx.HTTPError,
            json.JSONDecodeError,
            ValueError,
            TypeError,
            AttributeError,
        ) as exc:
            raise EmbeddingUnavailableError(
                f"Could not discover embedding model from {service_url}/health: {exc}"
            ) from exc
        if not isinstance(configured_model, str) or not configured_model.strip():
            raise EmbeddingUnavailableError(
                f"{service_url}/health did not return configured_model"
            )
        reranker_model = body.get("configured_reranker_model")
        if not isinstance(reranker_model, str) or not reranker_model.strip():
            reranker_model = None
        workload = body.get("workload", "shared")
        roles = ("query", "search") if query_worker else ("shared", "query", "search")
        if not isinstance(workload, str) or workload not in roles:
            raise EmbeddingUnavailableError(
                "Inference worker advertised an invalid workload"
            )
        capabilities = InferenceServiceCapabilities(
            configured_model=configured_model.strip(),
            configured_reranker_model=(
                reranker_model.strip() if reranker_model is not None else None
            ),
            reranker_enabled=body.get("reranker_enabled") is True,
            reranker_ready=body.get("reranker_ready") is True,
            workload=workload,
            preferred_embedding_batch_sizes=parse_preferred_embedding_batch_sizes(
                body.get("preferred_embedding_batch_sizes")
            )
            or None,
        )
        checkpoint()
        _configured_model_cache[cache_key] = capabilities
        return capabilities
    finally:
        _configured_model_lock.release()


def _inference_service_health(service_url: str, *, seconds: float) -> dict[str, Any]:
    try:
        response = _http_client().get(
            f"{service_url}/health", timeout=remaining(seconds)
        )
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError("Inference health must be an object")
        return body
    except (httpx.HTTPError, ValueError) as exc:
        raise EmbeddingUnavailableError(
            f"Could not discover inference health from {service_url}/health: {exc}"
        ) from exc


def _http_client() -> httpx.Client:
    """Shared keep-alive client for health probes and embedding POSTs.

    A per-request client pays DNS resolution plus a TCP handshake on every
    embedding call. The client is recreated after fork (PID check) so worker
    children never reuse sockets inherited from the parent process.
    """
    global _http_client_instance, _http_client_pid
    pid = os.getpid()
    with _http_client_lock:
        if _http_client_instance is None or _http_client_pid != pid:
            if _http_client_instance is not None and _http_client_pid != pid:
                try:
                    _http_client_instance.close()
                except Exception:
                    _LOGGER.debug(
                        "Failed to close stale embedding HTTP client", exc_info=True
                    )
            _http_client_instance = httpx.Client(
                limits=httpx.Limits(keepalive_expiry=_HTTP_KEEPALIVE_EXPIRY_SECONDS),
                event_hooks={"request": [http_request_deadline]},
            )
            _http_client_pid = pid
        return _http_client_instance


def inference_http_client() -> httpx.Client:
    """Return the process/fork-safe keep-alive client for shared inference APIs."""
    return _http_client()


def _ordered_embeddings_from_response(
    data: Any, expected_count: int, *, dimensions: int | None = None
) -> list[list[float]]:
    """Validate an OpenAI-shaped embedding ``data[]`` and return it in input order.

    Every embedding provider path (the inference service and LiteLLM) goes
    through this one check, so a provider that answers with fewer vectors, a
    gap in ``index``, or an empty vector fails as a provider error instead of
    leaving an input without a vector or shifting later vectors onto the wrong
    input.

    Args:
        data: The response's ``data`` list. Items may be mappings or objects
            exposing ``index`` and ``embedding`` attributes (LiteLLM types).
        expected_count: Number of inputs sent; ``data`` must hold exactly one
            vector per input with indices ``0..expected_count - 1``.
        dimensions: When given, every vector must have exactly this length.

    Returns:
        One non-empty vector per input, ordered by ``index``.

    Raises:
        ValueError: If the response does not hold exactly one valid vector
            per input.
    """
    if not isinstance(data, list):
        raise ValueError("embedding response is missing data[]")
    if len(data) != expected_count:
        raise ValueError(
            "embedding response cardinality mismatch: "
            f"expected {expected_count}, got {len(data)}"
        )

    seen: set[int] = set()
    indexed_embeddings: list[tuple[int, list[Any]]] = []
    for item in data:
        if isinstance(item, Mapping):
            index = item.get("index")
            embedding = item.get("embedding")
        elif item is not None:
            index = getattr(item, "index", None)
            embedding = getattr(item, "embedding", None)
        else:
            raise ValueError("embedding response data[] has invalid item")

        if type(index) is not int:
            raise ValueError("embedding response has invalid index")
        if index in seen:
            raise ValueError(f"embedding response has duplicate index {index}")
        seen.add(index)

        if not isinstance(embedding, list):
            raise ValueError("embedding response has invalid embeddings")
        if not embedding:
            raise ValueError(f"embedding response has an empty vector at index {index}")
        if dimensions and len(embedding) != dimensions:
            raise ValueError(
                f"embedding response vector at index {index} has "
                f"{len(embedding)} dimensions; expected {dimensions}"
            )
        indexed_embeddings.append((index, embedding))

    expected_indices = set(range(expected_count))
    if seen != expected_indices:
        raise ValueError(
            "embedding response indices mismatch: "
            f"expected {sorted(expected_indices)}, got {sorted(seen)}"
        )

    return [
        [float(value) for value in embedding]
        for _, embedding in sorted(indexed_embeddings)
    ]


def embedding_provider_mode(model: str | None = None) -> EmbeddingProviderMode:
    """Resolve the embedding provider mode for a model.

    Local models always use the separate inference-service process. Service
    availability never changes the routing decision and never causes a model to
    load inside an API worker. Cloud models use their provider directly.
    """
    reject_removed_env(os.environ, canonical=_ENV_PROVIDER)
    configured = os.environ.get(_ENV_PROVIDER)
    if configured:
        mode = configured.strip().lower()
        if mode not in _VALID_MODES:
            raise EmbeddingUnavailableError(
                f"Invalid {_ENV_PROVIDER}={configured!r}; expected one of "
                f"{', '.join(sorted(_VALID_MODES))}"
            )
        if mode == "off":
            return "off"
        if model and not _uses_embedding_service(model):
            return "cloud"
        if mode == "internal_service" or os.environ.get(_ENV_SERVICE_URL, "").strip():
            return "internal_service"
        return "local_service"

    if model and not _uses_embedding_service(model):
        return "cloud"

    if os.environ.get(_ENV_SERVICE_URL, "").strip():
        return "internal_service"

    if _uses_embedding_service(model):
        return "local_service"
    return "cloud"


def should_use_embedding_service(model: str) -> bool:
    """Return True when embedding requests should call the HTTP service."""
    return embedding_provider_mode(model) in _SERVICE_MODES


def query_embedding_service_url() -> str:
    """Optional isolated query service; an empty value retains shared routing."""
    reject_removed_env(os.environ, canonical=_ENV_QUERY_URL)
    return env_str(_ENV_QUERY_URL, "").rstrip("/")


@contextmanager
def api_local_query_worker_reranking() -> Iterator[None]:
    """Bind query-only ownership for the lifetime of a supervised API."""
    global _api_local_query_service_url
    plan = container_inference_launch(os.environ)
    if plan.mode != "query" or plan.health_url is None:
        raise RuntimeError("The launcher did not select the API-local query worker")
    previous = _api_local_query_service_url
    _api_local_query_service_url = plan.health_url.removesuffix("/health/model")
    try:
        yield
    finally:
        _api_local_query_service_url = previous


def validate_search_reranker_service(
    *, advertised: dict[str, Any] | None = None
) -> str:
    """Resolve search routing from the isolated worker's admitted workload.

    The vector contract identifies compatible query embeddings. The workload
    in its separate health response binds reranking ownership across worker
    versions. Readiness may refresh operational health without changing that
    workload or either model identity.
    """
    shared_url = inference_service_url()
    query_url = query_embedding_service_url()
    if not query_url:
        return shared_url
    # The supervised API has already bound this child's query-only role.
    # Attached endpoints still need their advertised workload and vector contract.
    if advertised is None and query_url == _api_local_query_service_url:
        return shared_url
    shared = resolve_inference_service_capabilities()
    endpoint = validate_query_embedding_service(shared.configured_model, None)
    cached = _configured_model_cache.get((os.getpid(), endpoint))
    isolated = resolve_inference_service_capabilities(
        advertised=advertised, service_url=endpoint, query_worker=True
    )
    if isolated.workload not in {"query", "search"}:
        raise EmbeddingUnavailableError(
            "Query worker did not advertise a valid workload"
        )
    if (
        isolated.workload == "search"
        and advertised is None
        and cached is not None
        and not isolated.reranker_ready
    ):
        advertised = _inference_service_health(
            endpoint, seconds=embedding_service_timeout_seconds()
        )
    if advertised is not None:
        if (
            advertised.get("configured_model") != isolated.configured_model
            or advertised.get("configured_reranker_model")
            != isolated.configured_reranker_model
            or advertised.get("workload") != isolated.workload
        ):
            raise EmbeddingUnavailableError(
                "Search worker model or workload changed; restart API required"
            )
        # Operational health refreshes independently of the admitted workload
        # and model identities.
        isolated = replace(
            isolated,
            reranker_enabled=advertised.get("reranker_enabled") is True,
            reranker_ready=advertised.get("reranker_ready") is True,
        )
        _configured_model_cache[(os.getpid(), endpoint)] = isolated
    if isolated.workload == "query":
        return shared_url
    if (
        isolated.configured_model != shared.configured_model
        or not isolated.reranker_enabled
        or not isolated.reranker_ready
        or not isolated.configured_reranker_model
        or isolated.configured_reranker_model != shared.configured_reranker_model
    ):
        raise EmbeddingUnavailableError(
            "Search worker reranker contract is incompatible or unready"
        )
    return endpoint


def _vector_contract(body: dict[str, Any], *, query: bool) -> tuple[str, str, int]:
    model, revision, dimensions = (
        body.get("model"),
        body.get("revision"),
        body.get("dimensions"),
    )
    if (
        not isinstance(model, str)
        or not model
        or not isinstance(revision, str)
        or not revision
        or type(dimensions) is not int
        or dimensions <= 0
    ):
        raise EmbeddingUnavailableError("Incomplete vector contract")
    if not query and body.get("workload", "shared") != "shared":
        raise EmbeddingUnavailableError("Document endpoint is not a shared worker")
    if query and body.get("workload") != "query":
        raise EmbeddingUnavailableError("Query endpoint is not a query-only worker")
    return model, revision, dimensions


def validate_query_embedding_service(
    model: str,
    dimensions: int | None,
    *,
    advertised: tuple[dict[str, Any], dict[str, Any]] | None = None,
    deadline: float | None = None,
) -> str:
    """Verify identical immutable vector contracts; never fail over to shared.

    Readiness supplies fresh, bounded health responses. The request path caches
    contracts by PID and both endpoints; a drift requires restarting the API.
    """
    checkpoint()
    query_url = query_embedding_service_url()
    mode = embedding_provider_mode(model)
    if not query_url:
        return embedding_service_url(mode)
    shared_url = embedding_service_url(mode)
    if query_url == shared_url:
        raise EmbeddingUnavailableError("Query embedding capacity must be separate")
    key = (os.getpid(), shared_url, query_url)
    contract = _query_contract_cache.get(key)
    if contract is None or advertised is not None:
        admission_seconds = (
            _ADVERTISED_CAPABILITY_LOCK_SECONDS
            if advertised is not None
            else embedding_service_timeout_seconds(mode)
        )
        discovery_deadline = time.monotonic() + remaining(admission_seconds)
        if deadline is not None:
            discovery_deadline = min(discovery_deadline, deadline)
        if not _query_contract_lock.acquire(
            timeout=remaining(max(0, discovery_deadline - time.monotonic()))
        ):
            raise EmbeddingUnavailableError("Query model contract discovery is busy")
        try:
            checkpoint()
            cached = _query_contract_cache.get(key)
            if cached is not None and advertised is None:
                contract = cached
            else:
                if advertised is None:
                    bodies = []
                    for endpoint in (shared_url, query_url):
                        try:
                            response = _http_client().get(
                                endpoint + "/health/model",
                                timeout=remaining(
                                    max(0, discovery_deadline - time.monotonic())
                                ),
                            )
                            response.raise_for_status()
                            bodies.append(response.json())
                        except (httpx.HTTPError, ValueError) as exc:
                            raise EmbeddingUnavailableError(
                                "Could not verify isolated query embedding contract"
                            ) from exc
                else:
                    bodies = list(advertised)
                if any(not isinstance(body, dict) for body in bodies):
                    raise EmbeddingUnavailableError("Incomplete vector contract")
                contract = _vector_contract(bodies[0], query=False)
                if contract != _vector_contract(bodies[1], query=True):
                    raise EmbeddingUnavailableError(
                        "Query and document vector contracts differ"
                    )
                if cached is not None and cached != contract:
                    raise EmbeddingUnavailableError(
                        "Vector contract changed; restart API required"
                    )
                checkpoint()
                _query_contract_cache[key] = contract
        finally:
            _query_contract_lock.release()
    if contract[0] != model or (dimensions is not None and contract[2] != dimensions):
        raise EmbeddingUnavailableError(
            "Query vector contract differs from requested model/dimensions"
        )
    checkpoint()
    return query_url


@lru_cache(maxsize=32)
def _embedding_batch_guidance(
    _pid: int, _url: str, _model: str
) -> dict[str, int | None]:
    """Keep successful response advice scoped to the actual encoder route."""
    return {}


def get_service_embeddings(
    texts: list[str],
    *,
    model: str,
    dimensions: int | None = None,
    purpose: Literal["document", "query"] = "document",
) -> list[list[float]]:
    """Call the OpenAI-compatible embedding service.

    Args:
        texts: Inputs to embed.
        model: Embedding model name.
        dimensions: Optional embedding dimensions.

    Returns:
        Embeddings in input order.

    Raises:
        EmbeddingUnavailableError: If the service cannot be reached or returns
            an invalid response.
    """
    if not texts:
        return []

    checkpoint()
    mode = embedding_provider_mode(model)
    if mode == "off":
        raise EmbeddingUnavailableError("Embedding provider is disabled")
    if mode not in _SERVICE_MODES:
        raise EmbeddingUnavailableError(
            f"Embedding service requested while {_ENV_PROVIDER}={mode}"
        )

    if purpose not in ("document", "query"):
        raise ValueError("Embedding purpose must be document or query")
    separate = purpose == "query" and bool(query_embedding_service_url())
    base = (
        validate_query_embedding_service(model, dimensions)
        if separate
        else embedding_service_url(mode)
    )
    url = f"{base}/v1/embeddings"
    timeout = embedding_service_timeout_seconds(mode)

    preferred = None
    # Keep the established groups for mixed inputs. Moving a boundary
    # across a prefix change can otherwise reclassify foreground work.
    if not separate:
        priority = None
        if _embedding_batch_is_interactive(texts, purpose):
            priority = "interactive"
        elif not any(_query_prefixed(text) for text in texts):
            priority = "bulk"
        if priority is not None:
            pid = os.getpid()
            guidance = _embedding_batch_guidance(pid, url, model)
            capabilities = _configured_model_cache.get((pid, base))
            if priority in guidance:
                preferred = guidance[priority]
            elif capabilities and capabilities.preferred_embedding_batch_sizes:
                preferred = capabilities.preferred_embedding_batch_sizes.get(priority)
    chunk_size = 1 if separate else embedding_request_max_texts(preferred)

    embeddings: list[list[float]] = []
    receiver_limits: dict[str, int] = {}
    for start in range(0, len(texts), chunk_size):
        checkpoint()
        embeddings.extend(
            _post_embedding_batch(
                url,
                model=model,
                texts=texts[start : start + chunk_size],
                dimensions=dimensions,
                timeout=timeout,
                mode=mode,
                purpose=purpose,
                receiver_limits=receiver_limits,
            )
        )
    checkpoint()
    return embeddings


def _query_prefixed(text: str) -> bool:
    return text.startswith(("query: ", "search_query: "))


def _embedding_batch_is_interactive(
    texts: list[str], purpose: Literal["document", "query"]
) -> bool:
    return (
        purpose == "query"
        or current() is not None
        or all(_query_prefixed(text) for text in texts)
    )


class _EmbeddingBatchRejectedError(Exception):
    def __init__(self, maximum: int | None = None) -> None:
        self.maximum = maximum


def _post_embedding_batch(
    url: str,
    *,
    model: str,
    texts: list[str],
    dimensions: int | None,
    timeout: float,
    mode: EmbeddingProviderMode,
    purpose: Literal["document", "query"] = "document",
    receiver_limits: dict[str, int] | None = None,
) -> list[list[float]]:
    """Encode an ordered batch, sharing verified limits for its priority."""

    payload: dict[str, Any] = {"model": model}
    if purpose == "query":
        payload["purpose"] = "query"
    interactive = _embedding_batch_is_interactive(texts, purpose)
    priority = "interactive" if interactive else "bulk"
    payload["priority"] = priority
    receiver_limit = (
        receiver_limits.get(priority) if receiver_limits is not None else None
    )
    if not interactive:
        timeout = max(
            timeout,
            positive_int_env("REFLEXIO_EMBEDDING_BULK_TIMEOUT_MS", 2_000, _LOGGER)
            / 1000,
        )
    if dimensions:
        payload["dimensions"] = dimensions

    deadline = monotonic() + timeout
    splitting = False
    pending = deque([texts])
    embeddings: list[list[float]] = []
    while pending:
        chunk = pending.popleft()
        if receiver_limit is not None and len(chunk) > receiver_limit:
            splitting = True
            pending.extendleft(
                chunk[start : start + receiver_limit]
                for start in reversed(range(0, len(chunk), receiver_limit))
            )
            continue
        try:
            embeddings.extend(
                _request_embedding_vectors(
                    url,
                    payload={**payload, "input": chunk},
                    count=len(chunk),
                    dimensions=dimensions,
                    timeout=timeout,
                    mode=mode,
                    purpose=purpose,
                    split_deadline=deadline if splitting else None,
                )
            )
        except _EmbeddingBatchRejectedError as refused:
            # Receiver validation refused this batch before accepting work.
            # The smaller calls retain its priority and original deadline.
            splitting = True
            if refused.maximum is None:
                half = len(chunk) // 2
                pending.appendleft(chunk[half:])
                pending.appendleft(chunk[:half])
            else:
                receiver_limit = refused.maximum
                if receiver_limits is not None:
                    receiver_limits[priority] = receiver_limit
                pending.appendleft(chunk)
    return embeddings


def _request_embedding_vectors(
    url: str,
    *,
    payload: dict[str, Any],
    count: int,
    dimensions: int | None,
    timeout: float,
    mode: EmbeddingProviderMode,
    purpose: Literal["document", "query"],
    split_deadline: float | None,
) -> list[list[float]]:
    def time_left(budget: float) -> float:
        left = remaining(budget)
        if split_deadline is not None:
            left = min(left, split_deadline - monotonic())
            if left <= 0:
                raise EmbeddingUnavailableError(
                    "Embedding request split deadline exceeded"
                )
        return left

    last_error: Exception | None = None
    for attempt in range(2):
        try:
            time_left(timeout)
            from reflexio.server.llm.compute_admission import (
                admit_external_compute,
                record_compute_result,
            )

            admit_external_compute()
            client = _http_client()
            left = time_left(timeout)
            if split_deadline is None:
                payload["timeout_ms"] = max(1, min(600_000, int(left * 1000)))
                response = client.post(url, json=payload, timeout=left)
            else:
                # Serialize the potentially large input first. Only the small
                # timeout field is appended after taking the worker budget.
                encoded = json.dumps(
                    payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ).encode("utf-8")
                worker_ms = max(1, min(600_000, int(time_left(timeout) * 1000)))
                timeout_field = f',"timeout_ms":{worker_ms}}}'.encode("ascii")
                request = client.build_request(
                    "POST",
                    url,
                    content=b"".join((memoryview(encoded)[:-1], timeout_field)),
                    headers={"Content-Type": "application/json"},
                )
                request.extensions["timeout"] = httpx.Timeout(
                    time_left(timeout)
                ).as_dict()
                response = client.send(request)
            time_left(timeout)
            response.raise_for_status()
            record_compute_result()
            body = response.json()
            vectors = _ordered_embeddings_from_response(
                body.get("data"), count, dimensions=dimensions
            )
            if purpose == "query" and query_embedding_service_url():
                expected = (
                    dimensions
                    or _query_contract_cache[
                        (
                            os.getpid(),
                            embedding_service_url(mode),
                            query_embedding_service_url(),
                        )
                    ][2]
                )
                if any(
                    len(vector) != expected
                    or not all(math.isfinite(value) for value in vector)
                    for vector in vectors
                ):
                    raise ValueError("Query worker returned invalid vectors")
                increment("search.embedding.query_worker")
            time_left(timeout)
            guidance = _embedding_batch_guidance(os.getpid(), url, payload["model"])
            size = parse_preferred_embedding_batch_size_header(
                response.headers.get(PREFERRED_EMBEDDING_BATCH_SIZE_HEADER)
            )
            priority = payload["priority"]
            # Health-only receivers never issue response advice. Once a
            # receiver has given it, withdrawal must not resurrect old health.
            if size is not None or priority in guidance:
                guidance[priority] = size
            return vectors
        except (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.RemoteProtocolError,
        ) as exc:
            # Connection never established, or the server closed a pooled
            # keep-alive connection before sending a response (stale-reuse
            # race) — the request was not processed, so a single retry is
            # safe and cannot duplicate work.
            last_error = exc
            if attempt == 0:
                with profile_step(
                    "search.embedding.api.retry_backoff",
                    retry_reason=type(exc).__name__,
                    retry_backoff_ms=int(_EMBEDDING_RETRY_BACKOFF_SECONDS * 1000),
                    attempt=attempt + 1,
                    max_attempts=2,
                ):
                    time.sleep(time_left(_EMBEDDING_RETRY_BACKOFF_SECONDS))
                    time_left(timeout)
        except (httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
            if (
                count > 1
                and isinstance(exc, httpx.HTTPStatusError)
                and "retry-after" not in exc.response.headers
            ):
                if exc.response.status_code == 413:
                    raise _EmbeddingBatchRejectedError from exc
                if exc.response.status_code == 422:
                    maximum = rejected_embedding_input_limit(exc.response.text, count)
                    if maximum is not None:
                        raise _EmbeddingBatchRejectedError(maximum) from exc
            # The server already received the request: a read timeout means it
            # is still encoding, and retrying would queue a second identical
            # encode behind the first and amplify load on an already-saturated
            # daemon. HTTPStatusError (4xx/5xx) and malformed-payload errors
            # (JSONDecodeError / the ValueError raised by
            # _ordered_embeddings_from_response) will not change on retry
            # either. Fail fast. Anything outside this set (AttributeError,
            # TypeError, ...) is a programming bug and propagates raw.
            last_error = exc
            break

    # For HTTP-status failures the response body carries the actionable
    # detail (e.g. the daemon's 409 "already owns model X" message) — without
    # it the log reads as a connectivity problem when it is a config conflict.
    error_detail = str(last_error)
    if isinstance(last_error, httpx.HTTPStatusError):
        body = last_error.response.text.strip()
        if body:
            error_detail = f"{last_error} — response body: {body[:300]}"
    _LOGGER.warning(
        "Embedding service unavailable at %s: %s",
        url,
        error_detail,
        extra={"mode": mode},
    )
    raise EmbeddingUnavailableError(
        f"Embedding service unavailable at {url}: {error_detail}"
    ) from last_error
