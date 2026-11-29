"""Shared client request capacity for embedding HTTP callers."""

import json
import logging
import os

_LOGGER = logging.getLogger(__name__)
_ENV_MAX_TEXTS_PER_REQUEST = "REFLEXIO_EMBEDDING_SERVICE_MAX_TEXTS_PER_REQUEST"
_DEFAULT_MAX_TEXTS_PER_REQUEST = 32
PREFERRED_EMBEDDING_BATCH_SIZE_HEADER = "Reflexio-Embedding-Batch-Size"


def parse_preferred_embedding_batch_size_header(value: str | None) -> int | None:
    """Read the optional positive input count for the request's priority."""
    if value is None or not value.isascii() or not value.isdecimal():
        return None
    try:
        size = int(value)
    except ValueError:
        return None
    return size if size > 0 else None


def parse_preferred_embedding_batch_sizes(value: object) -> dict[str, int]:
    """Read optional receiver guidance without accepting invalid counts."""
    if not isinstance(value, dict):
        return {}
    return {
        priority: size
        for priority in ("bulk", "interactive")
        if type(size := value.get(priority)) is int and size > 0
    }


def rejected_embedding_input_limit(body: str, sent_count: int) -> int | None:
    """Read a FastAPI list-length rejection covering the submitted input."""
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return None
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if not isinstance(detail, list) or len(detail) not in (1, 2):
        return None
    location = ["body", "input"]
    issue = detail[0]
    scalar_location = None
    if len(detail) == 2:
        # The submitted array cannot satisfy the string alternative. Use the
        # error type and input path, independent of Pydantic's schema labels.
        scalar, issue = detail
        if isinstance(issue, dict) and issue.get("type") == "string_type":
            scalar, issue = issue, scalar
        if not isinstance(scalar, dict) or scalar.get("type") != "string_type":
            return None
        scalar_location = scalar.get("loc")
        if (
            not isinstance(scalar_location, list)
            or len(scalar_location) != 3
            or scalar_location[:2] != location
            or not isinstance(scalar_location[2], str)
        ):
            return None
    if not isinstance(issue, dict) or issue.get("type") != "too_long":
        return None
    error_location = issue.get("loc")
    if scalar_location is not None:
        # An extra index would locate an item rather than the submitted list.
        if (
            not isinstance(error_location, list)
            or len(error_location) != 3
            or error_location[:2] != location
            or not isinstance(error_location[2], str)
            or error_location == scalar_location
        ):
            return None
    elif error_location != location:
        return None
    context = issue.get("ctx")
    if not isinstance(context, dict):
        return None
    field_type = context.get("field_type")
    if field_type != "List":
        echoed_input = issue.get("input")
        if (
            field_type != "Value"
            or len(detail) != 1
            or not isinstance(echoed_input, list)
            or len(echoed_input) != sent_count
        ):
            return None
    maximum = context.get("max_length")
    actual = context.get("actual_length")
    if (
        type(maximum) is int
        and type(actual) is int
        and 0 < maximum < sent_count == actual
    ):
        return maximum
    return None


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
