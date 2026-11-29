"""Shared client request capacity for embedding HTTP callers."""

import logging
import os

_LOGGER = logging.getLogger(__name__)
_ENV_MAX_TEXTS_PER_REQUEST = "REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST"
_DEFAULT_MAX_TEXTS_PER_REQUEST = 32


def parse_preferred_embedding_batch_sizes(value: object) -> dict[str, int]:
    """Read optional receiver guidance without accepting invalid counts."""
    if not isinstance(value, dict):
        return {}
    return {
        priority: size
        for priority in ("bulk", "interactive")
        if type(size := value.get(priority)) is int and size > 0
    }


def embedding_request_max_texts(preferred: int | None = None) -> int:
    """Resolve the existing positive per-request input limit; blank means unset.

    A valid explicit override wins. Otherwise the receiver can guide request
    size when the operator left it unset. Invalid values retain the historical
    default.
    """
    raw = os.environ.get(_ENV_MAX_TEXTS_PER_REQUEST, "").strip()
    if not raw:
        return (
            preferred
            if preferred is not None and preferred > 0
            else _DEFAULT_MAX_TEXTS_PER_REQUEST
        )
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        _LOGGER.warning(
            "%s must be a positive integer; using %d",
            _ENV_MAX_TEXTS_PER_REQUEST,
            _DEFAULT_MAX_TEXTS_PER_REQUEST,
        )
        return _DEFAULT_MAX_TEXTS_PER_REQUEST
    return value
