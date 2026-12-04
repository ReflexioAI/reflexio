"""The production ``CandidateSearchProjector`` for open-world publication.

``search_projection.py`` defines the projector *contract*; this module is its
only production implementation. It builds the one byte-stable search artifact
that ``open_world/publication.py`` stages and commits, and whose bytes the
tenant RPC unpacks into the successor playbook's ``embedding``,
``expanded_terms`` and ``publication_lexical_document`` columns.

Identity, and why it is a compatibility surface
-----------------------------------------------
``projector_id`` / ``projector_version`` / ``code_digest`` are digested into
``CandidateSearchProjection.canonical_bytes()``, and that digest is persisted
(``publication_projection_digest``). Changing any of the three invalidates
every stored projection, so they are pinned deliberately:

* ``PROJECTOR_ID`` names the artifact family, parallel to the GEPA optimizer's
  own ``reflexio-gepa-user-playbook-search-projector``. It never changes.
* ``PROJECTOR_VERSION`` is bumped by hand for a deliberate, reviewed change of
  projection *policy* -- for example, if this projector ever grows LLM document
  expansion (see ``_expanded_terms``).
* The code digest is DERIVED, not typed. It is the SHA-256 of an
  RFC-8785 manifest carrying the schema version, the two pinned identity
  strings, and the full source text of every transform in
  ``CODE_DIGEST_COVERAGE`` -- the closed set of functions that decide what
  bytes come out of :meth:`OpenWorldCandidateSearchProjector.build`. It
  therefore moves on its own whenever the projection algorithm moves, including
  when the *shared* OSS normalization it calls
  (``playbook_trigger_embedding_text``, ``embedding_input``) changes and so
  changes the vector. That is the point: an algorithm change that kept the old
  digest would let two different artifacts claim one identity.

  It deliberately does NOT cover this module's wiring, error strings, or
  docstrings outside those functions, so unrelated edits do not invalidate
  stored rows. ``inspect.getsource`` failing (a source-less deployment) raises
  at import rather than falling back to a weaker identity: a silently different
  digest is worse than a loud failure.

  Each covered transform is keyed in the manifest by a LABEL. A transform
  defined in this module is labelled with the projector's ``transform_label``,
  which the DEPLOYMENT supplies; a shared transform keeps its live dotted name.
  The label is part of every persisted digest, so a deployment whose stored
  projections were derived under an older module path passes that path and
  keeps its digests byte-identical. A deployment with no prior publications
  takes the default, this module's own live name. There is deliberately no
  module-level digest constant: a digest exists only for a chosen label, and a
  global would silently answer for the wrong one.

Embedding
---------
Content-only v1 projections retain the incumbent Trigger. Final-version v2
projections index the explicitly authorized candidate Trigger instead. A user
playbook's stored vector is Trigger text, not its Content. Both versions use
the live index's normalization and fall back to final candidate Content when
the selected Trigger is absent or normalizes away. The v1 transform manifest
stays unchanged; a distinct v2 manifest covers the final-version transforms.

There is no second embedding path here: the model is resolved by the injected
``embedding_model_resolver`` (the deployment's own embedding-model policy) and
the vector comes from the injected embedding client. When the provider
is unavailable, ``build`` RAISES. It never emits an empty or placeholder
vector, because that would be persisted and would silently poison retrieval for
the playbook. Note that storage's own ``_get_embedding`` swallows
``EmbeddingUnavailableError`` and returns ``[]``; an empty vector reaching this
module is therefore treated as an outage, not as data.

That contract is correct and is also expensive to discover late, which is why
:meth:`OpenWorldCandidateSearchProjector.preflight` exists alongside ``build``.
Publication is the LAST step of an attempt, so an unreachable provider fails
only after several qualified analyst round trips have been paid for. The
deployment whose embedding service is scaled to zero, or a local service that
is simply not running, makes "unreachable at 02:00" the NORMAL state, not an
incident. ``preflight`` is the same two checks ``build`` makes, against a fixed
probe string, callable before the spending starts.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol, overload

from reflexio.models.config_schema import EMBEDDING_DIMENSIONS
from reflexio.server.llm.providers.embedding_service_provider import (
    EmbeddingUnavailableError,
)
from reflexio.server.services.embedding_text import (
    embedding_input,
    playbook_trigger_embedding_text,
)
from reflexio.server.services.offline_tuner.evidence.manifests import (
    canonical_json_bytes,
    sha256_hex,
)
from reflexio.server.services.offline_tuner.search_projection import (
    CandidateSearchProjection,
    CandidateSearchProjectionRequest,
    FinalVersionSearchProjection,
    FinalVersionSearchProjectionRequest,
    SearchProjectorKeyIdentity,
)

PROJECTOR_ID = "reflexio-open-world-user-playbook-search-projector"
PROJECTOR_VERSION = "1"
FINAL_VERSION_PROJECTOR_VERSION = "2"

#: The default label for this module's covered transforms: its own live name.
#: A deployment whose persisted digests were derived under another label passes
#: that label to the projector instead (see the module docstring).
DEFAULT_TRANSFORM_LABEL = __name__

#: The text :meth:`OpenWorldCandidateSearchProjector.preflight` embeds. A fixed
#: constant so the probe carries no tenant data off the deployment and costs the
#: same on every tick. It is NOT part of ``CODE_DIGEST_COVERAGE``: it decides no
#: byte of any emitted projection, so changing it invalidates nothing.
_PREFLIGHT_PROBE_TEXT = "reflexio open-world publication embedding preflight"


def _canonical_decimal(value: float) -> str:
    """Render one coordinate as the contract's canonical finite decimal."""
    decimal = Decimal(str(float(value)))
    if not decimal.is_finite():
        raise ValueError("candidate projection coordinates must be finite")
    return "0" if decimal == 0 else format(decimal.normalize(), "f")


def _embedding_source_text(request: CandidateSearchProjectionRequest) -> str:
    """Return the text this projection embeds.

    The successor preserves the incumbent's trigger, and a user playbook's
    stored vector is its trigger, so the trigger is what gets embedded. A
    trigger that is absent -- or that the normalizer strips to nothing, e.g.
    ``"the a an"`` -- falls back to the candidate content, which the request
    contract guarantees is non-empty.
    """
    return playbook_trigger_embedding_text(request.preserved_trigger) or (
        request.candidate_content
    )


def _expanded_terms() -> tuple[str, ...]:
    """Return the projection's lexical expansion terms: none.

    Document expansion is an LLM call that is off by default
    (``enable_document_expansion=False``) and is best-effort -- it returns
    ``None`` on failure. A best-effort value has no place inside an artifact
    whose bytes are digested and pinned, and the request contract carries no
    incumbent terms to preserve. Adding expansion later is a
    ``PROJECTOR_VERSION`` bump, not a silent behavior change.
    """
    return ()


def _lexical_document(
    request: CandidateSearchProjectionRequest, expanded_terms: tuple[str, ...]
) -> str:
    """Compose the FTS document stored as ``publication_lexical_document``."""
    return " ".join(
        part
        for part in (request.preserved_trigger, request.candidate_content)
        + expanded_terms
        if part
    )


#: The closed set of transforms whose source the v1 code digest covers.
#: Every function here decides some part of the emitted bytes; nothing else in
#: this module does.
CODE_DIGEST_COVERAGE: tuple[Any, ...] = (
    _canonical_decimal,
    _embedding_source_text,
    _expanded_terms,
    _lexical_document,
    embedding_input,
    playbook_trigger_embedding_text,
)


def _require_transform_label(transform_label: str) -> str:
    if not isinstance(transform_label, str) or not transform_label.strip():
        raise ValueError("transform_label must be a non-empty module path")
    return transform_label


def _covered_source_label(function: Any, transform_label: str) -> str:
    """The manifest key for one covered transform.

    This module's own transforms take ``transform_label``; a shared transform
    keeps its live name.
    """
    if function.__module__ == __name__:
        return f"{transform_label}.{function.__qualname__}"
    return f"{function.__module__}.{function.__qualname__}"


def derive_projector_code_digest(
    coverage: tuple[Any, ...] = CODE_DIGEST_COVERAGE,
    *,
    transform_label: str = DEFAULT_TRANSFORM_LABEL,
) -> str:
    """Derive the v1 code digest from ``coverage``'s source text."""
    _require_transform_label(transform_label)
    return sha256_hex(
        canonical_json_bytes(
            {
                "schema_version": CandidateSearchProjection.SCHEMA_VERSION,
                "projector_id": PROJECTOR_ID,
                "projector_version": PROJECTOR_VERSION,
                "covered_source": {
                    _covered_source_label(function, transform_label): (
                        inspect.getsource(function)
                    )
                    for function in coverage
                },
            }
        )
    )


def _final_embedding_source_text(request: FinalVersionSearchProjectionRequest) -> str:
    """Embed the authorized final Trigger, with final Content as null/blank fallback."""
    return (
        playbook_trigger_embedding_text(request.candidate_trigger)
        or request.candidate_content
    )


def _final_lexical_document(
    request: FinalVersionSearchProjectionRequest, expanded_terms: tuple[str, ...]
) -> str:
    return " ".join(
        part
        for part in (request.candidate_trigger, request.candidate_content)
        + expanded_terms
        if part
    )


FINAL_VERSION_CODE_DIGEST_COVERAGE: tuple[Any, ...] = (
    _canonical_decimal,
    _final_embedding_source_text,
    _expanded_terms,
    _final_lexical_document,
    embedding_input,
    playbook_trigger_embedding_text,
)


def derive_final_version_projector_code_digest(
    coverage: tuple[Any, ...] = FINAL_VERSION_CODE_DIGEST_COVERAGE,
    *,
    transform_label: str = DEFAULT_TRANSFORM_LABEL,
) -> str:
    """Version the final-pair transforms without changing historical v1 identity."""
    _require_transform_label(transform_label)
    return sha256_hex(
        canonical_json_bytes(
            {
                "schema_version": FinalVersionSearchProjection.SCHEMA_VERSION,
                "projector_id": PROJECTOR_ID,
                "projector_version": FINAL_VERSION_PROJECTOR_VERSION,
                "covered_source": {
                    _covered_source_label(function, transform_label): (
                        inspect.getsource(function)
                    )
                    for function in coverage
                },
            }
        )
    )


class CandidateEmbeddingClient(Protocol):
    """The one embedding call this projector makes (``LiteLLMClient`` shape)."""

    def get_embedding(
        self,
        text: str,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> list[float]: ...


@dataclass(frozen=True)
class OpenWorldCandidateSearchProjector:
    """Build the pinned search projection for one accepted open-world candidate.

    ``embedding_model_resolver`` returns the embedding model id the live search
    index uses for this tenant. It is called per ``build``/``preflight``, not
    once per instance, because a resolver may itself consult a service that can
    be down; any exception it raises propagates unchanged.

    ``transform_label`` labels this module's covered transforms in both code
    digests (see the module docstring). Both identities are derived once, here,
    so a source-less deployment fails at construction rather than mid-attempt.
    """

    embedding_client: CandidateEmbeddingClient
    embedding_model_resolver: Callable[[], str | None]
    transform_label: str = DEFAULT_TRANSFORM_LABEL
    _key_identity: SearchProjectorKeyIdentity = field(init=False, repr=False)
    _final_version_key_identity: SearchProjectorKeyIdentity = field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        label = _require_transform_label(self.transform_label)
        object.__setattr__(
            self,
            "_key_identity",
            SearchProjectorKeyIdentity(
                projector_id=PROJECTOR_ID,
                projector_version=PROJECTOR_VERSION,
                code_digest=derive_projector_code_digest(transform_label=label),
            ),
        )
        object.__setattr__(
            self,
            "_final_version_key_identity",
            SearchProjectorKeyIdentity(
                projector_id=PROJECTOR_ID,
                projector_version=FINAL_VERSION_PROJECTOR_VERSION,
                code_digest=derive_final_version_projector_code_digest(
                    transform_label=label
                ),
            ),
        )

    @property
    def key_identity(self) -> SearchProjectorKeyIdentity:
        return self._key_identity

    @property
    def final_version_key_identity(self) -> SearchProjectorKeyIdentity:
        return self._final_version_key_identity

    @overload
    def build(
        self, request: CandidateSearchProjectionRequest
    ) -> CandidateSearchProjection: ...

    @overload
    def build(
        self, request: FinalVersionSearchProjectionRequest
    ) -> FinalVersionSearchProjection: ...

    def build(
        self,
        request: CandidateSearchProjectionRequest | FinalVersionSearchProjectionRequest,
    ) -> CandidateSearchProjection | FinalVersionSearchProjection:
        if type(request) is FinalVersionSearchProjectionRequest:
            return self._build_final_version(request)
        if type(request) is not CandidateSearchProjectionRequest:
            raise TypeError("request must be a CandidateSearchProjectionRequest")
        # Resolved per build, not per instance: a resolver may answer from an
        # embedding service, and that call raises EmbeddingUnavailableError on
        # an outage.
        embedding_model_id = self.embedding_model_resolver()
        if not isinstance(embedding_model_id, str) or not embedding_model_id.strip():
            raise EmbeddingUnavailableError(
                "no embedding model could be resolved for the candidate projection"
            )
        vector = self.embedding_client.get_embedding(
            embedding_input(
                _embedding_source_text(request),
                model_name=embedding_model_id,
                purpose="document",
            ),
            embedding_model_id,
            EMBEDDING_DIMENSIONS,
        )
        if not vector:
            raise EmbeddingUnavailableError(
                "the candidate projection requires a non-empty embedding; "
                f"{embedding_model_id} produced none"
            )
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"candidate projection embedding must have {EMBEDDING_DIMENSIONS} "
                f"dimensions, got {len(vector)}"
            )
        expanded_terms = _expanded_terms()
        return CandidateSearchProjection(
            projector_id=PROJECTOR_ID,
            projector_version=PROJECTOR_VERSION,
            projector_code_digest=self._key_identity.code_digest,
            candidate_content_digest=request.candidate_content_digest,
            preserved_trigger=request.preserved_trigger,
            embedding_model_id=embedding_model_id,
            embedding=tuple(_canonical_decimal(value) for value in vector),
            expanded_terms=expanded_terms,
            lexical_document=_lexical_document(request, expanded_terms),
        )

    def _build_final_version(
        self, request: FinalVersionSearchProjectionRequest
    ) -> FinalVersionSearchProjection:
        model = self.embedding_model_resolver()
        if not isinstance(model, str) or not model.strip():
            raise EmbeddingUnavailableError(
                "no embedding model could be resolved for the candidate projection"
            )
        vector = self.embedding_client.get_embedding(
            embedding_input(
                _final_embedding_source_text(request),
                model_name=model,
                purpose="document",
            ),
            model,
            EMBEDDING_DIMENSIONS,
        )
        if not vector:
            raise EmbeddingUnavailableError(
                "the final-version projection requires a non-empty embedding"
            )
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"candidate projection embedding must have {EMBEDDING_DIMENSIONS} dimensions, got {len(vector)}"
            )
        terms = _expanded_terms()
        return FinalVersionSearchProjection(
            projector_id=PROJECTOR_ID,
            projector_version=FINAL_VERSION_PROJECTOR_VERSION,
            projector_code_digest=self._final_version_key_identity.code_digest,
            candidate_content_digest=request.candidate_content_digest,
            candidate_trigger=request.candidate_trigger,
            embedding_model_id=model,
            embedding=tuple(_canonical_decimal(value) for value in vector),
            expanded_terms=terms,
            lexical_document=_final_lexical_document(request, terms),
        )

    def preflight(self) -> None:
        """Prove the embedding provider can serve a publication, before spending.

        ``build`` is reached only at the END of an attempt, after the discovery,
        candidate and held-out analysts have each made a real provider round
        trip. When the embedding provider is down, all of that is paid for and
        then thrown away. Where the embedding service is scaled to zero or not
        started, that is the expected case rather than an edge one: a 02:00
        sweep finds nothing listening.

        This runs the same two checks ``build`` runs -- resolve the model, then
        obtain a non-empty vector -- against a fixed probe string. It is
        deliberately the same code path and not a cheaper one (an HTTP ping, a
        config read): a probe that can succeed where ``build`` would fail is a
        check that cannot fail for the thing it guards.

        Deliberately NOT checked here: the ``EMBEDDING_DIMENSIONS`` length
        ``build`` also enforces. A wrong-width provider is a permanent
        configuration fault, and reporting it as an outage would refuse the
        sweep silently on every tick forever with nothing durable written.
        Letting that one reach ``build`` terminalizes it on the job row, where
        an operator can read it. The failure this guards is the transient one,
        which clears by itself the moment the cell is scaled up.

        The probe text is a CONSTANT. It carries no tenant data to the
        provider, and it costs the same on every call, so a tick that refuses
        is cheap to repeat.

        Raises:
            EmbeddingUnavailableError: The embedding model could not be
                resolved, the provider could not be reached, or it returned no
                vector. Every underlying fault is normalised into this one
                class, because the caller's question is binary -- can this
                deployment publish today or not.
        """
        try:
            # Inside the boundary: a resolver may itself ask a service that is
            # down, and that outage is the same "cannot publish" answer.
            embedding_model_id = self.embedding_model_resolver()
        except EmbeddingUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - any fault means "cannot publish"
            raise EmbeddingUnavailableError(
                "the embedding model could not be resolved: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(embedding_model_id, str) or not embedding_model_id.strip():
            raise EmbeddingUnavailableError(
                "no embedding model could be resolved for the candidate projection"
            )
        try:
            vector = self.embedding_client.get_embedding(
                embedding_input(
                    _PREFLIGHT_PROBE_TEXT,
                    model_name=embedding_model_id,
                    purpose="document",
                ),
                embedding_model_id,
                EMBEDDING_DIMENSIONS,
            )
        except EmbeddingUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - any fault means "cannot publish"
            raise EmbeddingUnavailableError(
                f"the embedding provider is unreachable: {type(exc).__name__}: {exc}"
            ) from exc
        if not vector:
            raise EmbeddingUnavailableError(
                "the embedding provider returned no vector for the preflight "
                f"probe; {embedding_model_id} is not serving"
            )


__all__ = [
    "CODE_DIGEST_COVERAGE",
    "DEFAULT_TRANSFORM_LABEL",
    "FINAL_VERSION_CODE_DIGEST_COVERAGE",
    "FINAL_VERSION_PROJECTOR_VERSION",
    "PROJECTOR_ID",
    "PROJECTOR_VERSION",
    "CandidateEmbeddingClient",
    "OpenWorldCandidateSearchProjector",
    "derive_final_version_projector_code_digest",
    "derive_projector_code_digest",
]
