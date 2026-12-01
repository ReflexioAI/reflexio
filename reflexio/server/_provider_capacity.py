"""Resolve provider capacity without importing provider transports."""

import logging
import os
from collections.abc import Mapping
from threading import Lock

from reflexio.removed_env import reject_removed_env
from reflexio.server.env_utils import env_str, positive_int_env

logger = logging.getLogger(__name__)
_DEFAULT_MAX_CONCURRENCY = 8
_policy_lock = Lock()
_policy: tuple[int, Mapping[str, int]] | None = None


def provider_capacity_policy() -> tuple[int, Mapping[str, int]]:
    """Bind one policy for the admission registry's process lifetime."""
    global _policy  # noqa: PLW0603
    if _policy is None:
        with _policy_lock:
            if _policy is None:
                _policy = resolve_provider_capacity_policy()
    return _policy


def _parse_per_provider_cap(raw: str, *, strict: bool) -> dict[str, int]:
    out: dict[str, int] = {}
    for pair in raw.split(","):
        provider, _, value = pair.partition("=")
        provider = provider.strip()
        if strict and provider in out:
            raise ValueError(
                "REFLEXIO_LLM_PROVIDER_CAPACITY requires unique provider names"
            )
        try:
            n = int(value.strip())
        except ValueError:
            n = 0
        if provider and n > 0:
            out[provider] = n
        elif strict:
            raise ValueError(
                "REFLEXIO_LLM_PROVIDER_CAPACITY requires positive provider capacities"
            )
    return out


def resolve_provider_capacity_policy() -> tuple[int, dict[str, int]]:
    """Resolve the loaded settings without constructing provider clients."""
    reject_removed_env(os.environ, canonical="REFLEXIO_LLM_PROVIDER_MAX_CONCURRENCY")
    policy = env_str("REFLEXIO_LLM_PROVIDER_CAPACITY")
    legacy_default = positive_int_env(
        "REFLEXIO_LLM_PROVIDER_MAX_CONCURRENCY", _DEFAULT_MAX_CONCURRENCY, logger
    )
    legacy_pairs = env_str("REFLEXIO_LLM_PROVIDER_MAX_CONCURRENCY_OVERRIDES")
    legacy_overrides = _parse_per_provider_cap(legacy_pairs, strict=False)
    if not policy:
        return legacy_default, legacy_overrides

    default, separator, pairs = policy.partition(",")
    try:
        capacity = int(default)
    except ValueError:
        capacity = 0
    if capacity <= 0:
        raise ValueError(
            "REFLEXIO_LLM_PROVIDER_CAPACITY requires a positive default capacity"
        )
    overrides = _parse_per_provider_cap(pairs, strict=True) if separator else {}
    if env_str("REFLEXIO_LLM_PROVIDER_MAX_CONCURRENCY") and legacy_default != capacity:
        raise ValueError(
            "REFLEXIO_LLM_PROVIDER_CAPACITY conflicts with "
            "REFLEXIO_LLM_PROVIDER_MAX_CONCURRENCY"
        )
    if legacy_pairs and legacy_overrides != overrides:
        raise ValueError(
            "REFLEXIO_LLM_PROVIDER_CAPACITY conflicts with "
            "REFLEXIO_LLM_PROVIDER_MAX_CONCURRENCY_OVERRIDES"
        )
    return capacity, overrides
