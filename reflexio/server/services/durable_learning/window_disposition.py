"""One verdict for a failed extraction window: what the worker does about it.

:func:`classify_window_failure` reads the exception a window raised and returns
a closed, frozen :data:`WindowDisposition`. The worker executes it; it never
inspects the exception again to decide.

Precedence, highest first:

- :class:`TransitionHeld` -- a policy transition holds existing work; yield
  without spending another failure or discarding actual compute charges.
- :class:`YieldTurn` -- an execution input is locked elsewhere
  (``ExecutionInputBusyError`` on an explicit ``__cause__`` link,
  :func:`execution_input_is_busy`). Nothing failed; the turn yields with its
  computation and budgets intact.
- :class:`DeferSetup` -- the outermost exception is
  ``ReadinessUnavailableError``: required infrastructure is not qualified yet.
- :class:`Suspend` -- the outermost exception is ``OverflowSuspendedError``:
  saved overflow work needs another turn.
- :class:`Recompute` -- a ``ComputationEvidenceChangedError`` anywhere in the
  chain: the cached computation is stale and only recomputing it can pass.
- :class:`ParkNow` -- a ``RetainedMethodFailureError`` anywhere in the chain:
  a saved method failure was replayed without a model call, so every retry
  would replay it again. The window parks at once as retry-exhausted.
- :class:`HoldInput` -- the first input-budget link in the chain decides the
  label. ``InputBudgetConfigurationError`` is
  ``input_budget_configuration_error``, retried with backoff up to the window
  ceiling, and parked at once when a ``SavedOutputIncompatibleError`` is
  anywhere in the chain. Its non-capacity subclass
  ``ExtractionInputIntegrityError`` (frozen inputs unavailable, changed or
  malformed) is held exactly the same way under the internal label
  ``input_integrity_error``. A capacity overrun (``InputBudgetExceededError``,
  ``ExtractionInputBudgetExceededError``,
  ``OverflowAttemptBudgetExceededError``) is ``input_budget_exceeded``: the
  worker skips that window without replay (``skip_extraction_window``), so the
  user's later inputs are learned. It is the only label that skips; every
  other hold keeps the cursor.

  The label is internal (logs, metrics). :attr:`HoldInput.reason` is what
  storage persists in ``extraction_cursors.last_error`` and what the public
  learning status reports; an integrity hold keeps the public
  ``input_budget_configuration_error`` so clients waiting on it are unchanged.
- :class:`ProviderWait` -- :func:`classify_llm_failure` says
  :class:`OutageWait`: the provider is down for everyone, so the window waits
  without spending an attempt.
- :class:`Retry` -- anything else is the window's own failure: a charged retry,
  which storage parks at the attempt ceiling.

The chain is read through :func:`exception_chain`, the one walk owned by
``reflexio/server/llm/failure.py`` (``__cause__``, else ``__context__`` unless
``raise ... from None``; at most ``MAX_CHAIN_LINKS`` links).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from reflexio.server.llm._litellm_types import RetainedMethodFailureError
from reflexio.server.llm.failure import (
    OutageWait,
    classify_llm_failure,
    exception_chain,
)
from reflexio.server.llm.input_budget import (
    ComputationEvidenceChangedError,
    ExtractionInputIntegrityError,
    InputBudgetConfigurationError,
    InputBudgetExceededError,
    SavedOutputIncompatibleError,
)
from reflexio.server.services.extraction.input_preparation import (
    ExtractionInputBudgetExceededError,
)
from reflexio.server.services.extraction.overflow_coordinator import (
    OverflowSuspendedError,
)
from reflexio.server.services.storage.error import (
    ReadinessUnavailableError,
    execution_input_is_busy,
)
from reflexio.server.services.storage.storage_base._extraction_stream import (
    OverflowAttemptBudgetExceededError,
)

InputHoldReason = Literal["input_budget_configuration_error", "input_budget_exceeded"]
InputHoldLabel = Literal[
    "input_budget_configuration_error", "input_budget_exceeded", "input_integrity_error"
]

#: The public reason each internal label persists and reports.
_STATUS_REASON: dict[InputHoldLabel, InputHoldReason] = {
    "input_budget_configuration_error": "input_budget_configuration_error",
    "input_budget_exceeded": "input_budget_exceeded",
    "input_integrity_error": "input_budget_configuration_error",
}

_CAPACITY_EXCEEDED = (
    InputBudgetExceededError,
    ExtractionInputBudgetExceededError,
    OverflowAttemptBudgetExceededError,
)


@dataclass(frozen=True)
class TransitionHeld:
    """Policy admission is held; saved work and physical charges remain."""


@dataclass(frozen=True)
class YieldTurn:
    """An execution input is locked elsewhere; yield, keeping every budget."""


@dataclass(frozen=True)
class DeferSetup:
    """Required infrastructure is not ready; defer setup, keeping the window."""


@dataclass(frozen=True)
class Suspend:
    """Saved overflow work needs another worker turn."""


@dataclass(frozen=True)
class Recompute:
    """The cached computation's evidence changed; discard it and recompute."""


@dataclass(frozen=True)
class ParkNow:
    """A replayed saved failure: park now instead of spending more attempts."""


@dataclass(frozen=True)
class HoldInput:
    """The input budget refused the window, for the internal ``label``.

    ``park`` asks storage to hold the window for an operator now instead of
    retrying it; storage reports whether it ended up parked.
    """

    label: InputHoldLabel
    park: bool

    @property
    def reason(self) -> InputHoldReason:
        """The persisted and public reason: ``last_error`` and learning status."""
        return _STATUS_REASON[self.label]


@dataclass(frozen=True)
class ProviderWait:
    """The provider is down for everyone: wait ``delay_seconds``, uncharged."""

    delay_seconds: float


@dataclass(frozen=True)
class Retry:
    """The failure is the window's own: a charged retry."""


WindowDisposition = (
    TransitionHeld
    | YieldTurn
    | DeferSetup
    | Suspend
    | Recompute
    | ParkNow
    | HoldInput
    | ProviderWait
    | Retry
)


def classify_window_failure(exc: BaseException) -> WindowDisposition:
    """Classify a failed extraction window (precedence: module docstring).

    Args:
        exc (BaseException): The failure, as the worker caught it.

    Returns:
        WindowDisposition: The action the worker takes.
    """
    from reflexio.server.services.durable_learning.learning_admission import (
        learning_transition_is_held,
    )

    if learning_transition_is_held(exc):
        return TransitionHeld()
    if execution_input_is_busy(exc):
        return YieldTurn()
    if isinstance(exc, ReadinessUnavailableError):
        return DeferSetup()
    if isinstance(exc, OverflowSuspendedError):
        return Suspend()
    chain = list(exception_chain(exc))
    if any(isinstance(link, ComputationEvidenceChangedError) for link in chain):
        return Recompute()
    if any(isinstance(link, RetainedMethodFailureError) for link in chain):
        return ParkNow()
    for link in chain:
        if isinstance(link, InputBudgetConfigurationError):
            return HoldInput(
                "input_integrity_error"
                if isinstance(link, ExtractionInputIntegrityError)
                else "input_budget_configuration_error",
                park=any(
                    isinstance(other, SavedOutputIncompatibleError) for other in chain
                ),
            )
        if isinstance(link, _CAPACITY_EXCEEDED):
            return HoldInput("input_budget_exceeded", park=False)
    verdict = classify_llm_failure(exc)
    if isinstance(verdict, OutageWait):
        return ProviderWait(verdict.delay_seconds)
    return Retry()
