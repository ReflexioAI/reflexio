"""Dispatch one profile tuner decision to the configured generation model.

Provider-neutral: the request goes through the shared ``LiteLLMClient`` on the
model that client is configured with, so every route the client serves runs
here -- API-key providers of any family and ``local-cli/<host>`` routes on a
subscription login with no API key. Nothing here reads the environment or names
a provider, host or model.

Call sequence for one selected input:

1. Refuse, writing nothing and sending nothing, when the saved switch is off,
   the caller asked to stop, the input is not eligible, or the embedding path
   cannot serve (``needs_embeddings``: a correction is unusable without its
   vector, so no model call is paid for one that cannot be stored). The
   embedding check sends one constant probe text, with no user data, before
   the reservation -- the same preflight the playbook runner makes once per
   tick. Probing after reserving would spend the input on an outage, since a
   reserved packet is never dispatched again.
2. ``reserve_profile_tuning`` -- before any provider I/O. ``False`` ends the
   run with no call.
3. Inside ``profile_tuning_dispatch_scope``, send the method's request once.
   A completion hook re-reads the saved switch and the stop flag immediately
   before the provider is reached and refuses a second physical call, so a
   parse retry or corrective turn is never sent. It never alters the request.
   A switch or stop it finds there asked no model, so the reservation is
   released (as for a refusal in step 5) and the input is tried again later.
4. Parse the reply strictly (``parse_profile_tuning_reply``), validate it with
   the method's own prepared object, then apply two checks the method leaves
   to its host: a repair cites only the input's user messages, and it changes
   the content.
5. A repair is embedded through the storage's document embedding path, again
   inside the dispatch scope, then settled with ``finish_profile_tuning``
   together with the served model the provider reported. Anything else
   settles the reservation as ``preserve`` or ``failed`` -- except a definite
   refusal before any answer (``refused_before_answer``: a rate limit, an
   overloaded provider, an open breaker or a full local cap),
   which releases the reservation with ``release_profile_tuning_reservation``
   so a later run tries the input again. It is judged from the one physical
   call's own failure, never from the walk's final error, which a later rung
   or a vetoed retry can replace. A timeout, a lost connection, a
   server error or an "unavailable" (LiteLLM reports some upstream 500s as
   503) may have reached the model, and a failure after an answer
   arrived did, so those stay ``failed``.

A host that meters model calls passes ``call_gate``: the one physical call is
handed to it instead of being sent directly, and it either sends it or refuses
before the provider is reached. A gate refusal sends nothing, so it releases
the reservation the same way a definite provider refusal does, and the input is
tried again once the gate opens. A host that hands a decided answer onward
(a publisher) passes ``settle``; it settles every decided answer in place of
``finish_profile_tuning``, which still settles every failure.

The request messages are the method's request, unchanged: the prompt followed
by the decision JSON schema as the system message, and the payload as the user
message (``profile_tuning_messages``). No ``response_format`` is sent -- the
decision schema is a discriminated union that not every provider's
structured-output mode accepts -- so the schema travels in the prompt and the
reply is validated here.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from reflexio.models.api_schema.domain.entities import UserProfile
from reflexio.server.llm import ProviderRequestGuardError
from reflexio.server.llm._litellm_types import ModelProvenance
from reflexio.server.llm.completion_io import CompletionIO, completion_io_scope
from reflexio.server.llm.compute_admission import external_compute_admission
from reflexio.server.llm.failure import (
    OutageWait,
    Transient,
    classify_llm_failure,
    exception_chain,
)
from reflexio.server.llm.litellm_client import LiteLLMClient, LiteLLMClientError
from reflexio.server.llm.provider_circuit import ProviderCircuitOpenError
from reflexio.server.llm.providers.embedding_service_provider import (
    EmbeddingUnavailableError,
)
from reflexio.server.services.embedding_text import embedding_text
from reflexio.server.services.offline_tuner.config import (
    TUNER_OUTCOME_LOG_LEVEL,
    OfflineTunerConfig,
)
from reflexio.server.services.offline_tuner.profile.method import (
    PreparedDecision,
    Preserve,
    Repair,
    prepare_decision_request,
)
from reflexio.server.services.offline_tuner.profile.records import (
    MultiSourceProfileCorrection,
    ProfileTuningDispatchUnavailableError,
    ProfileTuningInput,
)
from reflexio.server.services.offline_tuner.profile.store import ProfileTuningStore

logger = logging.getLogger(__name__)

#: A constant probe for the embedding preflight. It carries no user data.
EMBEDDING_PROBE_TEXT = "profile tuner embedding probe"

#: The one surrounding Markdown fence a reply may carry: an optional ``json``
#: tag on the opening line, the body, and the closing fence on its own line.
_FENCED_REPLY = re.compile(
    r"\A```(?:json)?[ \t]*\r?\n(?P<body>.*)\r?\n```\Z", re.DOTALL
)

RefusalCode = Literal[
    "offline_tuner_disabled",
    "stopped",
    "not_eligible",
    "needs_embeddings",
    "not_reserved",
]
DispatchOutcome = Literal[
    "refused", "not_dispatched", "released", "preserve", "repair", "failed"
]

#: Failures that say the provider refused the request before reading it.
#: Type names, so the ``litellm``/``openai`` hierarchies are not imported here.
_REFUSAL_ERROR_NAMES = frozenset({"RateLimitError"})
#: Too many requests, overloaded. An unavailable (503: LiteLLM maps some
#: upstream 500s to it), a gateway timeout (504), a bad gateway (502) and a
#: server error (500) may follow a request the model read.
_REFUSAL_STATUS_CODES = frozenset({429, 529})

#: A document embedding: text in, vector out. Raises
#: ``EmbeddingUnavailableError`` or returns an empty vector when no provider
#: serves (``SQLiteStorage._get_embedding`` does the latter).
EmbedDocument = Callable[[str], Sequence[float]]


class SettleProfileTuning(Protocol):
    """Settles a decided answer; the signature of ``finish_profile_tuning``."""

    def __call__(
        self,
        selected: ProfileTuningInput,
        outcome: Literal["preserve", "failed"] | MultiSourceProfileCorrection,
        *,
        embedding: Sequence[float] | None = None,
        served_model: str | None = None,
    ) -> bool: ...


class _SendOnce:
    """The physical dispatch a ``call_gate`` may send, recording that it did.

    Keeps the ``within`` form of the transport's dispatch, so a gate that
    spent part of the call's allowance waiting sends with the remainder.
    """

    def __init__(self, dispatch: Callable[[], Any], sent: Callable[[], None]) -> None:
        self._dispatch = dispatch
        self._sent = sent

    def __call__(self) -> Any:
        self._sent()
        return self._dispatch()

    def within(self, seconds: float) -> Any:
        self._sent()
        within = getattr(self._dispatch, "within", None)
        return within(seconds) if callable(within) else self._dispatch()


class _OneCall:
    """The one physical call a dispatch may send, and what became of it.

    ``admit`` is the completion hook: it never alters the request, refuses a
    second call, re-checks ``may_dispatch`` and then sends -- directly, or
    through the host's ``call_gate``. ``sent_failure`` is how the one physical
    call failed: release is decided from it, never from the walk's final
    error, which a later rung or retry can replace. ``gate_refusal`` is the
    host gate's refusal when it refused before sending. ``withheld`` says
    ``may_dispatch`` refused it: switched off or stopped, nothing sent.
    """

    def __init__(
        self, may_dispatch: Callable[[], bool], call_gate: CompletionIO | None
    ) -> None:
        self._may_dispatch = may_dispatch
        self._call_gate = call_gate
        self.dispatched = False
        self.answered = False
        self.sent_failure: BaseException | None = None
        self.gate_refusal: BaseException | None = None
        self.withheld = False
        self.observed_model: str | None = None

    def observe(self, provenance: ModelProvenance) -> None:
        """Record an answer; runs before the client can reject it."""
        self.answered = True
        self.observed_model = provenance.model_name

    def _sent(self) -> None:
        self.dispatched = True

    def admit(
        self, params: dict[str, Any], hard_timeout: float, dispatch: Callable[[], Any]
    ) -> Any:
        """Refuse before the provider, or send the unchanged request once."""
        if self.dispatched or self.gate_refusal is not None:
            raise ProviderRequestGuardError(
                "profile tuning sends one model call; a retry was not sent"
            )
        if not self._may_dispatch():
            self.withheld = True
            raise ProviderRequestGuardError(
                "profile tuning was switched off or stopped; the call was not made"
            )
        send = _SendOnce(dispatch, self._sent)
        try:
            if self._call_gate is None:
                return send()
            return self._call_gate(params, hard_timeout, send)
        except BaseException as failure:
            if self.dispatched:
                self.sent_failure = failure
            elif self._call_gate is not None:
                self.gate_refusal = failure
            raise


class OfflineTunerSwitch(Protocol):
    """The configurator read this module needs: the saved on/off switch."""

    def get_offline_tuner_config(
        self, *, read_saved: bool = False
    ) -> OfflineTunerConfig: ...


@dataclass(frozen=True)
class ProfileTuningDispatchResult:
    """What one dispatch did.

    ``refused`` wrote nothing and called nothing; ``refusal`` says why.
    ``not_dispatched`` reserved the input but no provider call was made
    because the reservation could no longer authorize it; it was settled
    ``failed``. ``released``: nothing answered -- the switch went off or a
    stop arrived before the call, the host's ``call_gate`` refused it, or the
    provider refused before answering -- so the reservation was removed
    (``saved`` says whether the store released it) and a later run may
    dispatch the input again.
    ``preserve``, ``repair`` and ``failed`` name the settled decision. ``served_model`` is the model the provider
    reported, or None when no provider answered or the route reports none.
    ``saved`` is what ``finish_profile_tuning`` returned.
    """

    outcome: DispatchOutcome
    refusal: RefusalCode | None = None
    served_model: str | None = None
    saved: bool = False


def profile_tuning_messages(prepared: PreparedDecision) -> list[dict[str, str]]:
    """Return the chat messages for the method's prepared request.

    The system message is the prompt followed by the decision JSON schema; the
    user message is the JSON payload.

    Args:
        prepared (PreparedDecision): The method's prepared request.

    Returns:
        list[dict[str, str]]: The system and user messages, in that order.
    """
    request = prepared.request
    return [
        {
            "role": "system",
            "content": request["prompt"] + json.dumps(request["schema"]),
        },
        {"role": "user", "content": json.dumps(request["payload"], ensure_ascii=False)},
    ]


def parse_profile_tuning_reply(reply: str) -> Any:
    """Decode a reply as JSON, allowing exactly one surrounding code fence.

    A reply that is wholly one Markdown code fence (```` ```json ```` or a
    bare ```` ``` ````) around the JSON is unwrapped once; everything else is
    decoded as it is. There is no further leniency: prose around a fence, two
    fences or a nested fence leave text that is not JSON, so they fail to
    decode. (Backticks inside a JSON string are content, not a fence.) A
    repeated object key is rejected too.

    Args:
        reply (str): The model's text answer.

    Returns:
        Any: The decoded JSON value.

    Raises:
        ValueError: The reply is not JSON under that rule.
    """
    text = reply.strip()
    fenced = _FENCED_REPLY.match(text)
    if fenced is not None:
        text = fenced.group("body")
    return json.loads(text, object_pairs_hook=_unique_keys)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # A repeated key is an ambiguous answer (two ``action`` values, say);
    # ``json.loads`` would silently keep the last one.
    decoded = dict(pairs)
    if len(decoded) != len(pairs):
        raise ValueError("Profile tuner reply repeats a JSON key")
    return decoded


def accept_profile_tuning_decision(
    prepared: PreparedDecision, reply: str
) -> Preserve | Repair:
    """Validate a reply against the method and the host's two extra checks.

    Args:
        prepared (PreparedDecision): The method's prepared request.
        reply (str): The model's text answer.

    Returns:
        Preserve | Repair: The accepted decision.

    Raises:
        ValueError: The reply is malformed, fails the method's validation,
            cites anything but the input's user messages, or does not change
            the content.
    """
    decision = prepared.validate(parse_profile_tuning_reply(reply))
    if isinstance(decision, Repair):
        payload = prepared.request["payload"]
        user_evidence = {
            item["evidence_id"]
            for item in payload["evidence"]
            if item["role"] == "user"
        }
        if not user_evidence.issuperset(decision.evidence_ids):
            raise ValueError("Profile correction must cite stored user messages")
        current = payload["semantic_profile"]["content"]
        if (
            not decision.content.strip()
            or decision.content.split() == (current or "").split()
        ):
            raise ValueError("Profile correction requires changed content")
    return decision


def refused_before_answer(exc: BaseException) -> bool:
    """Whether a failed call is a definite refusal that read nothing.

    Provider-neutral: decided from the shared failure verdict and typed
    attributes, never from message text or a provider, host or model name.
    True for a full local capacity cap or an open breaker (nothing was sent),
    and for a rate limit or an overloaded provider. False for anything that
    may have reached the model: a timeout anywhere in the chain, a lost
    connection, an unavailable, gateway or server error, or any other failure.
    The caller also requires that no response arrived.

    Args:
        exc (BaseException): The failure, as the dispatcher caught it.

    Returns:
        bool: True only for a definite refusal before any answer.
    """
    # The breaker's state is not evidence about this call: a timeout while it
    # is open is still a timeout.
    verdict = classify_llm_failure(exc, consult_breaker=False)
    if isinstance(verdict, OutageWait):
        return True  # our own cap was full: no request was sent
    if not isinstance(verdict, Transient) or verdict.timed_out:
        return False
    for link in exception_chain(exc):
        if isinstance(link, ProviderCircuitOpenError):
            return True
        names = {type(link).__name__, getattr(link, "upstream_error_type", None)}
        status = getattr(link, "upstream_status_code", None)
        if status is None:
            status = getattr(link, "status_code", None)
        if names & _REFUSAL_ERROR_NAMES or status in _REFUSAL_STATUS_CODES:
            return True
    return False


def _embedding(vector: Sequence[float] | None) -> list[float] | None:
    values = list(vector or [])
    if not values or not all(
        isinstance(value, int | float) and math.isfinite(value) for value in values
    ):
        return None
    return [float(value) for value in values]


def _embeddings_serve(embed: EmbedDocument) -> bool:
    try:
        return _embedding(embed(EMBEDDING_PROBE_TEXT)) is not None
    except EmbeddingUnavailableError:
        return False
    except LiteLLMClientError as exc:
        # A hosted provider that timed out, is out, or refused its key. Every
        # verdict refuses the same way -- nothing is reserved or charged, so an
        # outage simply waits for a later run -- and the log names which.
        logger.log(
            TUNER_OUTCOME_LOG_LEVEL,
            "event=profile_tuner_refused reason=needs_embeddings verdict=%s",
            type(classify_llm_failure(exc)).__name__,
        )
        return False


@contextmanager
def _admitted_while(may_dispatch: Callable[[], bool]) -> Iterator[None]:
    """Refuse provider compute in this context once ``may_dispatch`` is False.

    The shared transports call ``admit_external_compute`` after a provider
    slot is granted and immediately before sending, so this check lands after
    any capacity wait. An enclosing admission guard still runs first.
    """
    outer = external_compute_admission.get()

    def admit() -> None:
        if outer is not None:
            outer()
        if not may_dispatch():
            raise ProviderRequestGuardError(
                "profile tuning was switched off or stopped; nothing was sent"
            )

    token = external_compute_admission.set(admit)
    try:
        yield
    finally:
        external_compute_admission.reset(token)


def _switch_refusal(
    configurator: OfflineTunerSwitch, should_stop: Callable[[], bool] | None
) -> ProfileTuningDispatchResult | None:
    if not configurator.get_offline_tuner_config(read_saved=True).enabled:
        return ProfileTuningDispatchResult("refused", "offline_tuner_disabled")
    if should_stop is not None and should_stop():
        return ProfileTuningDispatchResult("refused", "stopped")
    return None


def _prepare(
    selected: ProfileTuningInput,
    embed: EmbedDocument,
    configurator: OfflineTunerSwitch,
    should_stop: Callable[[], bool] | None,
) -> PreparedDecision | ProfileTuningDispatchResult:
    """Every refusal that needs no write, or the prepared request."""
    if refused := _switch_refusal(configurator, should_stop):
        return refused
    packet = selected.packet
    try:
        prepared = prepare_decision_request(
            packet,
            identity="actor-" + packet.packet_id,
            observation_time=packet.cutoff,
            source_order=selected.source_order,
        )
    except ValueError:
        return ProfileTuningDispatchResult("refused", "not_eligible")

    def may_dispatch() -> bool:
        return _switch_refusal(configurator, should_stop) is None

    try:
        with _admitted_while(may_dispatch):
            serving = _embeddings_serve(embed)
    except ProviderRequestGuardError:
        # Refused at compute admission: the probe was not sent.
        serving = False
    if not serving:
        refused = _switch_refusal(configurator, should_stop)
        return refused or ProfileTuningDispatchResult("refused", "needs_embeddings")
    # Again after the probe, which can take a while: a switch turned off
    # meanwhile must not spend this input on a call the hook would refuse.
    return _switch_refusal(configurator, should_stop) or prepared


def dispatch_profile_tuning(
    store: ProfileTuningStore,
    client: LiteLLMClient,
    embed: EmbedDocument,
    selected: ProfileTuningInput,
    *,
    configurator: OfflineTunerSwitch,
    should_stop: Callable[[], bool] | None = None,
    call_gate: CompletionIO | None = None,
    settle: SettleProfileTuning | None = None,
) -> ProfileTuningDispatchResult:
    """Run one selected profile tuner input through the configured model.

    Args:
        store (ProfileTuningStore): The bound project's tuner store.
        client (LiteLLMClient): The organization's generation client, built
            by ``create_generation_litellm_client`` so it carries the
            generation model, timeout and output cap. The request goes to that
            model only: no fallback model is used.
        embed (EmbedDocument): The storage's document embedding path, the one
            profile embeddings use (e.g. ``SQLiteStorage._get_embedding``).
        selected (ProfileTuningInput): The input to decide.
        configurator (OfflineTunerSwitch): Source of the saved switch,
            re-read before reserving and immediately before each provider call.
        should_stop (Callable[[], bool] | None): A stop flag read at the same
            points; True stops before the next provider call.
        call_gate (CompletionIO | None): The host's metering hook. Receives the
            one physical call as ``(params, hard_timeout, send)`` and either
            sends it through ``send`` or raises without sending; a refusal
            releases the reservation (outcome ``released``) and is never
            offered a second time.
        settle (SettleProfileTuning | None): Settles a decided answer
            (``preserve`` or a correction) in place of the store's
            ``finish_profile_tuning``. Failures always settle in the store.

    Returns:
        ProfileTuningDispatchResult: What was decided and settled.
    """

    def may_dispatch() -> bool:
        return configurator.get_offline_tuner_config(read_saved=True).enabled and not (
            should_stop is not None and should_stop()
        )

    prepared = _prepare(selected, embed, configurator, should_stop)
    if isinstance(prepared, ProfileTuningDispatchResult):
        return prepared
    packet = selected.packet
    messages = profile_tuning_messages(prepared)
    if not store.reserve_profile_tuning(selected):
        return ProfileTuningDispatchResult("refused", "not_reserved")

    call = _OneCall(may_dispatch, call_gate)

    served_model: str | None = None
    vector: list[float] | None = None
    outcome: Literal["preserve", "failed"] | MultiSourceProfileCorrection
    try:
        with (
            store.profile_tuning_dispatch_scope(selected),
            completion_io_scope(call.admit),
        ):
            result = client.generate_chat_response_with_provenance(
                messages,
                fallback_models=[],
                max_retries=1,
                temperature=0,
                parse_structured_output=False,
                provider_response_guard=call.observe,
            )
        served_model = result.provenance.model_name
        if not isinstance(result.value, str):
            raise ValueError("Profile tuner did not return a text answer")
        decision = accept_profile_tuning_decision(prepared, result.value)
        if isinstance(decision, Preserve):
            outcome = "preserve"
        else:
            outcome = selected.bind_correction(decision)
            projected = UserProfile.model_validate(
                packet.profiles[0].native
            ).model_copy(update={"content": outcome.content, "embedding": []})
            with (
                store.profile_tuning_dispatch_scope(selected),
                _admitted_while(may_dispatch),
            ):
                # Checked once the scope is held, and again by the transport's
                # compute admission after any provider-capacity wait.
                if not may_dispatch():
                    raise ValueError("Profile tuning stopped before the embedding")
                vector = _embedding(embed(embedding_text(projected)))
            if vector is None:
                raise EmbeddingUnavailableError("No embedding for the correction")
    except Exception as exc:  # noqa: BLE001 - settle the reservation, isolate the input
        release: tuple[str, BaseException] | None = None
        evidence = call.sent_failure if call.dispatched else exc
        if call.gate_refusal is not None and not call.dispatched:
            # The host's gate refused before sending: nothing reached the
            # provider, so the input waits for the gate to open.
            release = ("call_gate", call.gate_refusal)
        elif call.withheld and not call.dispatched:
            # Switched off or stopped after the reservation, before the call:
            # no model was asked, so the input is decided once it runs again.
            release = ("stopped", exc)
        elif (
            not call.answered
            and evidence is not None
            and refused_before_answer(evidence)
        ):
            # Retry later: the provider said no before reading the request.
            release = ("provider_refused", evidence)
        if release is not None:
            released = store.release_profile_tuning_reservation(selected)
            logger.log(
                TUNER_OUTCOME_LOG_LEVEL,
                "event=profile_tuner_released packet=%s reason=%s "
                "error_class=%s released=%s",
                packet.packet_id,
                release[0],
                type(release[1]).__name__,
                released,
            )
            return ProfileTuningDispatchResult("released", saved=released)
        if not call.dispatched:
            # The provider was never reached: the reservation could no longer
            # authorize the upload.
            if not isinstance(
                exc, ProviderRequestGuardError | ProfileTuningDispatchUnavailableError
            ):
                logger.warning(
                    "event=profile_tuner_not_dispatched packet=%s error_class=%s",
                    packet.packet_id,
                    type(exc).__name__,
                )
            saved = store.finish_profile_tuning(selected, "failed", served_model=None)
            return ProfileTuningDispatchResult("not_dispatched", saved=saved)
        logger.warning(
            "event=profile_tuner_dispatch_failed packet=%s error_class=%s",
            packet.packet_id,
            type(exc).__name__,
        )
        served_model = served_model or call.observed_model
        outcome = "failed"
        vector = None
    # Settled once, outside the handler: a store failure is not a model failure.
    # A decided answer goes to the host's ``settle`` when it passed one.
    finish = store.finish_profile_tuning
    if settle is not None and outcome != "failed":
        finish = settle
    try:
        saved = finish(selected, outcome, embedding=vector, served_model=served_model)
    except ValueError as exc:
        if isinstance(outcome, str):
            raise
        # The store rejected the correction (a vector of the wrong size, say):
        # settle it failed rather than leave the packet reserved for good.
        logger.warning(
            "event=profile_tuner_correction_rejected packet=%s error_class=%s",
            packet.packet_id,
            type(exc).__name__,
        )
        outcome = "failed"
        saved = store.finish_profile_tuning(
            selected, outcome, served_model=served_model
        )
    label: DispatchOutcome = outcome if isinstance(outcome, str) else "repair"
    return ProfileTuningDispatchResult(label, None, served_model, saved)


__all__ = [
    "EMBEDDING_PROBE_TEXT",
    "DispatchOutcome",
    "EmbedDocument",
    "OfflineTunerSwitch",
    "ProfileTuningDispatchResult",
    "RefusalCode",
    "SettleProfileTuning",
    "accept_profile_tuning_decision",
    "dispatch_profile_tuning",
    "parse_profile_tuning_reply",
    "profile_tuning_messages",
]
