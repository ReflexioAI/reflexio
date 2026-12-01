"""Resolve provider capacity without importing provider transports."""

import os
from collections.abc import Mapping
from threading import Lock

from reflexio.removed_env import reject_removed_env
from reflexio.server.env_utils import env_str

_policy_lock = Lock()
_policy: tuple[int, Mapping[str, int]] | None = None


def provider_capacity_policy(
    *, validate_loaded_env: bool = False
) -> tuple[int, Mapping[str, int]]:
    """Bind one policy for the admission registry's process lifetime."""
    global _policy  # noqa: PLW0603
    selected = resolve_provider_capacity_policy() if validate_loaded_env else None
    if _policy is None or selected is not None:
        with _policy_lock:
            if _policy is None:
                _policy = (
                    selected
                    if selected is not None
                    else resolve_provider_capacity_policy()
                )
            elif selected is not None and selected != _policy:
                raise ValueError(
                    "REFLEXIO_LLM_PROVIDER_CAPACITY differs from the active process policy. "
                    "Restart the process to change provider limits."
                )
    return _policy


def validate_unbound_provider_capacity() -> None:
    """Validate standalone calls without changing the process's capacity policy."""
    if _policy is None:
        with _policy_lock:
            if _policy is None:
                resolve_provider_capacity_policy()


def resolve_provider_capacity_policy() -> tuple[int, dict[str, int]]:
    """Resolve the loaded settings without constructing provider clients."""
    reject_removed_env(os.environ, canonical="REFLEXIO_LLM_PROVIDER_CAPACITY")
    policy = env_str("REFLEXIO_LLM_PROVIDER_CAPACITY", "8")
    default, separator, pairs = policy.partition(",")
    try:
        capacity = int(default)
    except ValueError:
        capacity = 0
    if capacity <= 0:
        raise ValueError(
            "REFLEXIO_LLM_PROVIDER_CAPACITY requires a positive default capacity"
        )
    overrides: dict[str, int] = {}
    if separator:
        for entry in pairs.split(","):
            provider, _, value = entry.partition("=")
            provider = provider.strip()
            if provider in overrides:
                raise ValueError(
                    "REFLEXIO_LLM_PROVIDER_CAPACITY requires unique provider names"
                )
            try:
                count = int(value)
            except ValueError:
                count = 0
            if not provider or count <= 0:
                raise ValueError(
                    "REFLEXIO_LLM_PROVIDER_CAPACITY requires positive provider capacities"
                )
            overrides[provider] = count
    return capacity, overrides
