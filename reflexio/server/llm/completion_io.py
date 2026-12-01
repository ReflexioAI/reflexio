"""Explicit, context-local interception of admitted physical completions.

Local qualification can record or replay a raw provider response without replacing
client methods or bypassing request admission. Nothing is persisted here. A hook
receives provider parameters (which may contain secrets); its caller owns private
storage, request matching and physical-call accounting. Hooks must not alter
parameters, and live calls must go through ``dispatch`` to retain existing
provider timeout, process-isolation and resource ownership behavior.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any

from reflexio.server.llm._litellm_types import ProviderRequestGuardError

CompletionIO = Callable[[dict[str, Any], float, Callable[[], Any]], Any]
_completion_io: ContextVar[CompletionIO | None] = ContextVar(
    "completion_io", default=None
)


@contextmanager
def completion_io_scope(callback: CompletionIO) -> Iterator[None]:
    """Intercept completions in this context, restoring any outer hook on exit."""
    token = _completion_io.set(callback)
    try:
        yield
    finally:
        _completion_io.reset(token)


class PhysicalDispatch[Client]:
    """The unchanged physical call a hook may send, whole or within less time.

    Calling it sends the request with its own ``hard_timeout``. ``within``
    sends the same request with a SHORTER bound (never a longer one), for a
    hook that spent part of the call's allowance before sending. Neither
    alters the request parameters.
    """

    __slots__ = ("_client", "_hard_timeout", "_method", "_params")

    def __init__(
        self,
        method: Callable[[Client, dict[str, Any], float], Any],
        client: Client,
        params: dict[str, Any],
        hard_timeout: float,
    ) -> None:
        self._method = method
        self._client = client
        self._params = params
        self._hard_timeout = hard_timeout

    def __call__(self) -> Any:
        return self._method(self._client, self._params, self._hard_timeout)

    def within(self, seconds: float) -> Any:
        """Send with ``min(hard_timeout, seconds)`` as the bound."""
        return self._method(
            self._client, self._params, min(self._hard_timeout, max(0.0, seconds))
        )


def intercept_completion_io[Client](
    method: Callable[[Client, dict[str, Any], float], Any],
) -> Callable[[Client, dict[str, Any], float], Any]:
    """Wrap the existing physical IO boundary; leave its implementation intact."""

    @wraps(method)
    def completion(self: Client, params: dict[str, Any], hard_timeout: float) -> Any:
        callback = _completion_io.get()
        if callback is None:
            return method(self, params, hard_timeout)
        if params.get("reflexio_private_provider_io"):
            require_no_completion_io_hook()
        return callback(
            params, hard_timeout, PhysicalDispatch(method, self, params, hard_timeout)
        )

    return completion


def require_no_completion_io_hook() -> None:
    if _completion_io.get() is not None:
        raise ProviderRequestGuardError(
            "Private provider I/O cannot run with a completion recorder or replay"
        )
