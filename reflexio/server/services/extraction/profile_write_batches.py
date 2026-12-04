"""Bounded replies for an overflow profile chunk child's profile write.

A profile chunk child returns every profile its chunk and the shared protected
record support in one structured reply. Reply length then grows with the number
of facts: a profile carries ``content``, an exact ``source_span``, ``notes`` and
``reader_angle`` (stored median about 2,300 characters, about 600 tokens), so an
8,192-token provider default fits only about a dozen profiles, fewer once a
reasoning model spends part of the cap thinking. A reply cut off there parses
as nothing, and resending the unchanged request is cut off again.

This module pages that answer instead. Each request carries the child's seed
conversation unchanged plus one trailing instruction: write at most ``size``
profiles, none of those already written. An empty reply, or a reply with fewer
than ``size`` profiles all of which are new, ends the child. A reply
that only repeats written profiles does not: the next request carries a
correction, and ``PROFILE_WRITE_MAX_REPEATED_REPLIES`` bounds such replies in a
row. A reply with more than ``size`` new profiles keeps them all but is charged
one page per ``size`` of them, so the batch allowance still bounds the total,
and it never ends the child. A reply cut off by its output limit halves
``size`` for the next request, so the retry is a different request; when the
client salvaged its complete profiles, they are kept but never end the child. At a single profile the identical request is resent; the
coordinator's ``MAX_TRUNCATED_REQUEST_DISPATCHES`` guard and the child's step
budget bound those resends, as they bound every truncated request.

The state is durable in the child's ``active_child`` checkpoint entry
(``profile_batches``) and saved after every accepted batch, so a resumed child
never re-requests a batch it already holds. Nothing here publishes: the child
still completes once, with the union of its batches, and only the window commit
publishes. Every accepted profile has already passed the child's evidence
validator (each batch is a validated structured reply), and the union is
validated again before the child completes.

Multi-chunk profile reconciliation (``overflow_pipeline``) pages its reply with
the same state and instruction appended to the reconciliation request. Its
state is saved under the checkpoint's ``reconcile_batches`` entry, bound to the
reconciliation step key, and the validated union completes that step once.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from reflexio.server.llm._litellm_types import ModelProvenance
from reflexio.server.llm.failure import output_was_truncated
from reflexio.server.llm.input_budget import (
    ExtractionInputIntegrityError,
    InputBudgetExceededError,
)
from reflexio.server.llm.tools import ToolLoopResult
from reflexio.server.services.profile.profile_generation_service_utils import (
    StructuredProfilesOutput,
)

_ops_logger = logging.getLogger("reflexio.ops")


class ProfileWriteRepeatedError(RuntimeError):
    """The model kept repeating written profiles after every correction.

    Not a capacity verdict, and never a completion: ending the write here
    would publish an incomplete set. The window fails as an ordinary charged
    retry that resends the saved correction request, so a model that never
    moves on parks at the window attempt ceiling for an operator.
    """


# Output cap of every profile-write request where the provider default would
# apply (MiniMax: 8,192). An operator-configured cap, a custom endpoint and a
# model's advertised maximum are left as they are. Sized for one full batch
# plus the provider's hidden reasoning, which counts against the same cap.
PROFILE_WRITE_MAX_TOKENS = 16_384

# Profiles per reply. At the stored median of about 600 tokens per profile,
# 8 profiles are about 4,800 tokens and a heavy batch (about 1,000 tokens per
# profile) about 8,000, leaving at least half of PROFILE_WRITE_MAX_TOKENS for
# reasoning and JSON framing. The 8,192 default that failed held about 12.
PROFILE_WRITE_BATCH_SIZE = 8

# Pages that added profiles, per child. Accepted batches make progress, so
# they do not spend the child's step budget; this bounds them instead (128
# profiles at the full batch size, far above any observed chunk). One more
# request is still sent after the last of them, so a chunk with exactly this
# many full pages receives the empty reply that ends it.
PROFILE_WRITE_MAX_BATCHES = 16

# Consecutive replies that added nothing yet were not a complete empty reply. Each gets a
# correction request; one more fails the turn (ProfileWriteRepeatedError).
PROFILE_WRITE_MAX_REPEATED_REPLIES = 2

_REPEAT_CORRECTION = (
    " Your previous reply added no profile that is not already listed above. "
    "Return profiles that are not listed, or an empty profiles list if none "
    "remain."
)


def _identity(profile: dict[str, Any]) -> str:
    # The exact record: a repeat that adds a storage deadline, forget quote or
    # note is a different profile and is kept for consolidation to merge.
    return json.dumps(profile, sort_keys=True, ensure_ascii=False)


@dataclass
class ProfileWriteBatches:
    """Durable paging state of one profile chunk child."""

    size: int = PROFILE_WRITE_BATCH_SIZE
    batches: int = 0
    profiles: list[dict[str, Any]] = field(default_factory=list)
    # Serving model of each profile's batch, parallel to ``profiles``.
    models: list[dict[str, Any]] = field(default_factory=list)
    # Consecutive replies that added nothing and were not empty.
    repeated: int = 0
    last_returned: int = field(default=0, compare=False)
    last_oversized: bool = field(default=False, compare=False)

    @classmethod
    def restore(cls, saved: Any) -> ProfileWriteBatches:
        """Rebuild saved state; a child saved before batching starts fresh."""
        if saved is None:
            return cls()
        if (
            not isinstance(saved, dict)
            # ``repeated`` is saved only while a correction is pending.
            or set(saved) - {"repeated"} != {"size", "batches", "profiles", "models"}
            or type(saved.get("repeated", 0)) is not int
            or not 0 <= saved.get("repeated", 0) <= PROFILE_WRITE_MAX_REPEATED_REPLIES
            or type(saved["size"]) is not int
            or not 1 <= saved["size"] <= PROFILE_WRITE_BATCH_SIZE
            or type(saved["batches"]) is not int
            or not 0 <= saved["batches"] <= PROFILE_WRITE_MAX_BATCHES
            or not isinstance(saved["profiles"], list)
            or not all(isinstance(item, dict) for item in saved["profiles"])
            or not isinstance(saved["models"], list)
            or len(saved["models"]) != len(saved["profiles"])
        ):
            raise ExtractionInputIntegrityError("Saved profile write batches changed")
        state = cls(
            saved["size"],
            saved["batches"],
            list(saved["profiles"]),
            list(saved["models"]),
            saved.get("repeated", 0),
        )
        state.output()  # refuse a saved profile the schema no longer accepts
        state.provenances()
        return state

    def snapshot(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "batches": self.batches,
            "profiles": self.profiles,
            "models": self.models,
            **({"repeated": self.repeated} if self.repeated else {}),
        }

    def request_suffix(self) -> list[dict[str, Any]]:
        """The one message appended to the child's conversation for a request.

        Never refuses: after the last allowed page one more request asks for
        the empty reply that ends the write, and :meth:`accept` refuses a page
        beyond the allowance.
        """
        text = (
            f"Write the profiles in batches. Return at most {self.size} profiles "
            "in this reply, most important first. Keep every profile complete: "
            "do not shorten source_span, notes or reader_angle to fit more. "
            f"A reply with fewer than {self.size} profiles ends the extraction."
        )
        if self.profiles:
            written = json.dumps(
                [
                    {
                        # Content and lifecycle flags only: the quotes are
                        # already in the seed, and copying them into every
                        # page would grow each request with the list.
                        "content": profile.get("content"),
                        "has_storage_deadline": profile.get("explicit_storage_deadline")
                        is not None,
                        "has_forget_quote": profile.get("explicit_forget_quote")
                        is not None,
                    }
                    for profile in self.profiles
                ],
                ensure_ascii=False,
            )
            text += (
                " Earlier replies already returned these profiles; do not return "
                f"them again: {written} Return one again only to add an explicit "
                "storage deadline or forget quote it lacks. "
                f"Return the next at most {self.size} profiles that are not "
                "listed. If none remain, return an empty profiles list."
            )
        if self.repeated:
            text += _REPEAT_CORRECTION
        return [{"role": "user", "content": text}]

    def accept(
        self,
        output: BaseModel | None,
        provenance: ModelProvenance | None = None,
        *,
        cut_off: bool = False,
    ) -> bool:
        """Record one validated reply; return whether the child has finished.

        Only an explicit empty reply, or a short one whose every profile is new
        and that was not cut off by its output limit (``cut_off``: the client
        salvaged the complete items of a truncated reply), ends the write. A
        reply that adds nothing gets a bounded correction. Raises before
        changing any state, so a failed turn resends the saved request.
        """
        if not isinstance(output, StructuredProfilesOutput):
            raise ExtractionInputIntegrityError("Profile write reply schema changed")
        batch = [profile.model_dump(mode="json") for profile in output.profiles or []]
        self.last_returned = len(batch)
        self.last_oversized = False
        if not batch and not cut_off:
            return True
        seen = {_identity(profile) for profile in self.profiles}
        new: list[dict[str, Any]] = []
        for profile in batch:
            identity = _identity(profile)
            if identity not in seen:
                seen.add(identity)
                new.append(profile)
        if not new:
            if cut_off and self.size > 1:
                # The cut-off may have hidden the new profiles (an empty list
                # parsed from an unfinished reply among them): the caller
                # asks for a smaller page, which the halvings bound.
                return False
            # Repeating written profiles is not "none remain": that answer is
            # the empty reply the instruction asks for.
            if self.repeated >= PROFILE_WRITE_MAX_REPEATED_REPLIES:
                raise ProfileWriteRepeatedError(
                    "Profile write replies kept repeating written profiles"
                )
            self.repeated += 1
            return False
        # The size is enforced against the allowance: a reply over it is
        # charged one page per ``size`` new profiles. Its profiles are kept,
        # not dropped, because they are validated and the model need not
        # return them again.
        pages = -(-len(new) // self.size)
        if self.batches + pages > PROFILE_WRITE_MAX_BATCHES:
            raise InputBudgetExceededError("Profile write exceeded its batch allowance")
        self.last_oversized = len(batch) > self.size
        for profile in new:
            self.profiles.append(profile)
            self.models.append(asdict(provenance or ModelProvenance()))
        self.batches += pages
        self.repeated = 0
        # A short reply ends the write as the instruction says, unless it was
        # cut off, or it also repeated a written profile: a model that is not
        # following the list is not trusted to have run out. Either way the
        # next page asks again.
        return not cut_off and len(batch) < self.size and len(new) == len(batch)

    def record_turn(
        self, result: ToolLoopResult, *, completed: bool, log_context: str
    ) -> Literal["finished", "progress", "other"]:
        """Apply one child turn: accept a reply, or shrink after a cut-off one.

        ``progress`` means the child continues in this turn with the next (or a
        smaller) batch. ``other`` leaves the turn to the caller's ordinary
        handling: tool turns, pending answers and failures that are not output
        truncation.
        """
        if completed:
            before = len(self.profiles)
            cut_off = result.finish_reason == "length"
            finished = self.accept(
                result.structured_output, result.provenance, cut_off=cut_off
            )
            size = self.size
            if cut_off:
                # The salvaged page did not fit: ask for fewer next time.
                self.shrink()
            _ops_logger.info(
                "event=profile_write_batch %s batch=%d returned=%d added=%d "
                "oversized=%s cut_off=%s repeated=%d total=%d size=%d "
                "next_size=%d finished=%s",
                log_context,
                self.batches,
                self.last_returned,
                len(self.profiles) - before,
                self.last_oversized,
                cut_off,
                self.repeated,
                len(self.profiles),
                size,
                self.size,
                finished,
            )
            return "finished" if finished else "progress"
        if (
            result.finished_reason == "error"
            and result.error is not None
            and output_was_truncated(result.error)
        ):
            # Ask for fewer profiles. At a single profile the identical
            # request is resent: a reasoning model's cut-off is often
            # transient, and the coordinator refuses it after
            # MAX_TRUNCATED_REQUEST_DISPATCHES (the capacity verdict every
            # truncated request gets), as the step budget also bounds it.
            size = self.size
            self.shrink()
            _ops_logger.warning(
                "event=profile_write_batch_truncated %s size=%d next_size=%d",
                log_context,
                size,
                self.size,
            )
            return "progress"
        return "other"

    def shrink(self) -> None:
        """Ask for fewer profiles after a reply cut off by its output limit."""
        self.size = max(1, self.size // 2)

    def completion(
        self,
        validator: Callable[[BaseModel], Sequence[str]] | None,
        final_provenance: ModelProvenance | None,
    ) -> tuple[StructuredProfilesOutput, ModelProvenance, list[ModelProvenance]]:
        """The child's output: the validated union and who wrote each profile.

        The final page may be empty, so the child as a whole is attributed to
        the model that wrote its last profile, and each profile to its batch.
        """
        output = self.output()
        if validator is not None and validator(output):
            raise ExtractionInputIntegrityError(
                "Profile write batches lack visible original evidence"
            )
        authored = self.provenances()
        provenance = authored[-1] if authored else final_provenance or ModelProvenance()
        return output, provenance, authored

    def provenances(self) -> list[ModelProvenance]:
        """The serving model of each profile, in ``output()`` order."""
        try:
            return [ModelProvenance(**model) for model in self.models]
        except TypeError as error:
            raise ExtractionInputIntegrityError(
                "Saved profile write batches changed"
            ) from error

    def output(self) -> StructuredProfilesOutput:
        try:
            return StructuredProfilesOutput.model_validate({"profiles": self.profiles})
        except ValueError as error:
            raise ExtractionInputIntegrityError(
                "Saved profile write batches changed"
            ) from error


def strip_request_suffix(
    conversation: list[dict[str, Any]],
    sent: list[dict[str, Any]],
    suffix: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove the per-request instruction from a returned conversation.

    The tool loop returns the messages it sent plus any tool turns it appended.
    The instruction is rebuilt from the saved state on every request, so it is
    never kept in the saved conversation.
    """
    head = len(sent)
    if conversation[:head] != sent or conversation[head : head + len(suffix)] != (
        suffix
    ):
        raise ExtractionInputIntegrityError("Profile write conversation changed")
    return [*sent, *conversation[head + len(suffix) :]]
