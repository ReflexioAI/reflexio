"""The production candidate search projector, driven against the real validator.

Every embedding here comes from an in-test stub: no test in this file reaches a
provider, a service, or the network. The embedding model comes from an injected
resolver and the vectors from ``_StubEmbeddingClient`` below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import pytest

from reflexio.models.config_schema import EMBEDDING_DIMENSIONS
from reflexio.server.llm.providers.embedding_service_provider import (
    EmbeddingUnavailableError,
)
from reflexio.server.services.embedding_text import playbook_trigger_embedding_text
from reflexio.server.services.offline_tuner import candidate_projector
from reflexio.server.services.offline_tuner.candidate_projector import (
    DEFAULT_TRANSFORM_LABEL,
    PROJECTOR_ID,
    PROJECTOR_VERSION,
    OpenWorldCandidateSearchProjector,
    derive_final_version_projector_code_digest,
    derive_projector_code_digest,
)
from reflexio.server.services.offline_tuner.open_world.publication import (
    OpenWorldProvisionalPublisher,
    OpenWorldPublicationError,
)
from reflexio.server.services.offline_tuner.search_projection import (
    CandidateSearchProjection,
    CandidateSearchProjectionRequest,
    FinalVersionSearchProjection,
    FinalVersionSearchProjectionRequest,
    SearchProjectorKeyIdentity,
    publication_search_projection,
)

_CONTENT = "Confirm the refund window before promising a same-day reversal."
_TRIGGER = "when a user asks for a refund on a duplicate charge"
_INCUMBENT_DIGEST = "b" * 64
_EMBEDDING_MODEL = "test-provider/test-embedding-model"

#: Every digest below is RECORDED, not derived here: a derivation compared with
#: itself cannot notice that an edit changed what it derives.
#:
#: The default-label digests, which a deployment with no prior publications
#: persists.
_RECORDED_DEFAULT_V1_CODE_DIGEST = (
    "1b1963141d3dffd0d35ea3076f0952ba29650c618209b3a2512b0901619a4094"
)
_RECORDED_DEFAULT_V2_CODE_DIGEST = (
    "e05684804ada66389ed0d9d99f5c11646578ddb0e70b2d093e08b1005f5c7a95"
)
#: A deployment whose projections were persisted under another module path
#: supplies that path as its label, and must get the digests it persisted.
_SUPPLIED_LABEL = "example_deployment.offline_tuner.candidate_projector"
_DEFAULT_PREFIX = "reflexio.server.services.offline_tuner.candidate_projector"


@dataclass
class _StubEmbeddingClient:
    """Records what it was asked to embed and returns a canned vector."""

    vector: list[float] | None = None
    raises: Exception | None = None
    texts: list[str] = field(default_factory=list)
    models: list[str | None] = field(default_factory=list)

    def get_embedding(
        self,
        text: str,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> list[float]:
        self.texts.append(text)
        self.models.append(model)
        if self.raises is not None:
            raise self.raises
        if self.vector is not None:
            return list(self.vector)
        return [0.125] * EMBEDDING_DIMENSIONS


def _request(
    *,
    content: str = _CONTENT,
    trigger: str | None = _TRIGGER,
) -> CandidateSearchProjectionRequest:
    return CandidateSearchProjectionRequest(
        incumbent_user_playbook_id=41,
        incumbent_content_digest=_INCUMBENT_DIGEST,
        candidate_content=content,
        preserved_trigger=trigger,
    )


def _projector(
    client: _StubEmbeddingClient,
    resolver: Any = lambda: _EMBEDDING_MODEL,
    **kwargs: Any,
) -> OpenWorldCandidateSearchProjector:
    return OpenWorldCandidateSearchProjector(
        embedding_client=client, embedding_model_resolver=resolver, **kwargs
    )


def _unavailable() -> str:
    raise EmbeddingUnavailableError("no service model can be discovered")


def _publisher(projector: Any) -> OpenWorldProvisionalPublisher:
    """A publisher wired only far enough to run the real _validate_projection."""
    return OpenWorldProvisionalPublisher(
        analysis_store=cast(Any, None),
        publication_store=cast(Any, None),
        playbook_loader=cast(Any, None),
        projector=projector,
        clock=lambda: 0,
    )


@dataclass(frozen=True)
class _ForeignProjector:
    """A projector with a different pinned identity, used to prove rejection."""

    key_identity: SearchProjectorKeyIdentity = SearchProjectorKeyIdentity(
        projector_id="some-other-projector",
        projector_version="9",
        code_digest="c" * 64,
    )

    def build(
        self, request: CandidateSearchProjectionRequest
    ) -> CandidateSearchProjection:
        raise AssertionError("not used")


def test_the_real_publisher_validator_accepts_the_production_projection() -> None:
    projector = _projector(_StubEmbeddingClient())
    request = _request()

    projection = projector.build(request)

    # The real bound method on a real publisher, not a restatement of it.
    assert _publisher(projector)._validate_projection(projection, request) is None


def test_the_shared_publication_contract_accepts_the_production_projection() -> None:
    projection = _projector(_StubEmbeddingClient()).build(_request())

    shared = publication_search_projection(projection)

    assert shared.digest == projection.digest
    assert shared.projector_code_digest == _RECORDED_DEFAULT_V1_CODE_DIGEST
    assert shared.embedding == projection.embedding


def test_the_content_digest_and_trigger_are_echoed_exactly() -> None:
    request = _request()

    projection = _projector(_StubEmbeddingClient()).build(request)

    assert projection.candidate_content_digest == request.candidate_content_digest
    assert projection.preserved_trigger == request.preserved_trigger
    assert projection.preserved_trigger == _TRIGGER


def test_a_null_trigger_is_echoed_as_null() -> None:
    request = _request(trigger=None)
    projector = _projector(_StubEmbeddingClient())

    projection = projector.build(request)

    assert projection.preserved_trigger is None
    assert _publisher(projector)._validate_projection(projection, request) is None


@pytest.mark.parametrize(
    "trigger", ["When a refund result is unknown", None, "", " \t"]
)
def test_final_version_projection_indexes_exact_final_pair(trigger) -> None:
    client = _StubEmbeddingClient()
    projector = _projector(client)
    request = FinalVersionSearchProjectionRequest(
        incumbent_user_playbook_id=41,
        incumbent_content_digest=_INCUMBENT_DIGEST,
        candidate_content=_CONTENT,
        candidate_trigger=trigger,
    )
    projection = projector.build(request)
    assert type(projection) is FinalVersionSearchProjection
    assert projection.candidate_trigger == trigger
    assert projection.key_identity == projector.final_version_key_identity
    assert projection.key_identity != projector.key_identity
    assert projection.lexical_document == " ".join(v for v in (trigger, _CONTENT) if v)
    assert _TRIGGER not in projection.lexical_document
    from reflexio.server.services.embedding_text import embedding_input

    assert client.texts == [
        embedding_input(
            playbook_trigger_embedding_text(trigger) or _CONTENT,
            model_name=projection.embedding_model_id,
            purpose="document",
        )
    ]
    shared = publication_search_projection(projection)
    assert shared.candidate_trigger == trigger
    assert shared.canonical_json == projection.canonical_bytes().decode()
    assert "preserved_trigger" not in shared.canonical_json


def test_final_pair_projector_does_not_reidentify_historical_v1_transforms() -> None:
    projector = _projector(_StubEmbeddingClient())

    assert projector.final_version_key_identity != projector.key_identity
    assert derive_final_version_projector_code_digest() != (
        derive_projector_code_digest()
    )


def test_the_default_label_digests_are_stable() -> None:
    """A deployment with no prior publications persists these.

    Compared with recorded constants, never a fresh derivation, so an edit to a
    covered transform or to the manifest shape is a visible test change.
    """
    projector = _projector(_StubEmbeddingClient())

    assert DEFAULT_TRANSFORM_LABEL == _DEFAULT_PREFIX
    assert projector.transform_label == DEFAULT_TRANSFORM_LABEL
    assert derive_projector_code_digest() == _RECORDED_DEFAULT_V1_CODE_DIGEST
    assert derive_final_version_projector_code_digest() == (
        _RECORDED_DEFAULT_V2_CODE_DIGEST
    )
    assert projector.key_identity.code_digest == _RECORDED_DEFAULT_V1_CODE_DIGEST
    assert projector.final_version_key_identity.code_digest == (
        _RECORDED_DEFAULT_V2_CODE_DIGEST
    )


def test_a_supplied_label_keys_the_digests_the_projector_carries() -> None:
    """A deployment's label, not the live module path, keys its digests.

    The digests must differ from the default ones and be what the projector
    stamps on both projection kinds; otherwise a deployment that persisted
    projections under its own path could not reproduce them.
    """
    supplied_v1 = derive_projector_code_digest(transform_label=_SUPPLIED_LABEL)
    supplied_v2 = derive_final_version_projector_code_digest(
        transform_label=_SUPPLIED_LABEL
    )
    assert supplied_v1 != _RECORDED_DEFAULT_V1_CODE_DIGEST
    assert supplied_v2 != _RECORDED_DEFAULT_V2_CODE_DIGEST

    projector = _projector(_StubEmbeddingClient(), transform_label=_SUPPLIED_LABEL)
    request = FinalVersionSearchProjectionRequest(
        incumbent_user_playbook_id=41,
        incumbent_content_digest=_INCUMBENT_DIGEST,
        candidate_content=_CONTENT,
        candidate_trigger=_TRIGGER,
    )

    assert projector.key_identity.code_digest == supplied_v1
    assert projector.build(_request()).projector_code_digest == supplied_v1
    assert projector.final_version_key_identity.code_digest == supplied_v2
    assert projector.build(request).projector_code_digest == supplied_v2


def test_the_label_keys_only_this_modules_transforms() -> None:
    """A shared transform keeps its live name whatever the deployment's label."""
    local = candidate_projector._covered_source_label(
        candidate_projector._canonical_decimal, _SUPPLIED_LABEL
    )
    shared = candidate_projector._covered_source_label(
        playbook_trigger_embedding_text, _SUPPLIED_LABEL
    )

    assert local == f"{_SUPPLIED_LABEL}._canonical_decimal"
    assert shared == (
        "reflexio.server.services.embedding_text.playbook_trigger_embedding_text"
    )


@pytest.mark.parametrize("label", ["", "   ", None])
def test_a_blank_transform_label_is_refused(label: Any) -> None:
    with pytest.raises(ValueError, match="transform_label"):
        _projector(_StubEmbeddingClient(), transform_label=label)
    with pytest.raises(ValueError, match="transform_label"):
        derive_projector_code_digest(transform_label=label)
    with pytest.raises(ValueError, match="transform_label"):
        derive_final_version_projector_code_digest(transform_label=label)


def test_the_validator_rejects_a_projection_built_for_other_content() -> None:
    projector = _projector(_StubEmbeddingClient())
    projection = projector.build(_request(content="a different candidate body"))

    with pytest.raises(OpenWorldPublicationError, match="content changed"):
        _publisher(projector)._validate_projection(projection, _request())


def test_the_validator_rejects_a_projection_built_for_another_trigger() -> None:
    projector = _projector(_StubEmbeddingClient())
    projection = projector.build(_request(trigger="when a user asks about shipping"))

    with pytest.raises(OpenWorldPublicationError, match="trigger changed"):
        _publisher(projector)._validate_projection(projection, _request())


def test_the_validator_rejects_a_projection_from_a_foreign_projector() -> None:
    projection = _projector(_StubEmbeddingClient()).build(_request())

    with pytest.raises(OpenWorldPublicationError, match="identity changed"):
        _publisher(_ForeignProjector())._validate_projection(projection, _request())


def test_an_unavailable_embedding_service_propagates_and_emits_nothing() -> None:
    client = _StubEmbeddingClient(
        raises=EmbeddingUnavailableError("Embedding provider is disabled")
    )

    with pytest.raises(EmbeddingUnavailableError):
        _projector(client).build(_request())

    assert client.texts, "the projector must actually have attempted the embedding"


def test_an_empty_vector_raises_rather_than_becoming_a_placeholder() -> None:
    """Storage's _get_embedding swallows the outage and returns []; we must not."""
    client = _StubEmbeddingClient(vector=[])

    with pytest.raises(EmbeddingUnavailableError, match="non-empty embedding"):
        _projector(client).build(_request())


def test_an_unresolvable_embedding_model_raises() -> None:
    client = _StubEmbeddingClient()

    with pytest.raises(EmbeddingUnavailableError):
        _projector(client, _unavailable).build(_request())

    assert client.texts == [], "no embedding may be requested for an unknown model"


@pytest.mark.parametrize("model", [None, "", "   "], ids=["none", "empty", "blank"])
@pytest.mark.parametrize("final_version", [False, True], ids=["v1", "v2"])
def test_a_blank_resolved_model_is_an_outage_not_a_model_name(
    model: str | None, final_version: bool
) -> None:
    client = _StubEmbeddingClient()
    request: Any = (
        FinalVersionSearchProjectionRequest(
            incumbent_user_playbook_id=41,
            incumbent_content_digest=_INCUMBENT_DIGEST,
            candidate_content=_CONTENT,
            candidate_trigger=_TRIGGER,
        )
        if final_version
        else _request()
    )

    with pytest.raises(EmbeddingUnavailableError, match="no embedding model"):
        _projector(client, lambda: model).build(request)
    with pytest.raises(EmbeddingUnavailableError, match="no embedding model"):
        _projector(client, lambda: model).preflight()

    assert client.texts == []


def test_the_resolver_is_asked_per_build_not_per_instance() -> None:
    answers = iter(["first/model", "second/model"])
    client = _StubEmbeddingClient()
    projector = _projector(client, lambda: next(answers))

    first = projector.build(_request())
    second = projector.build(_request())

    assert (first.embedding_model_id, second.embedding_model_id) == (
        "first/model",
        "second/model",
    )
    assert client.models == ["first/model", "second/model"]


def test_a_wrong_dimension_vector_is_rejected() -> None:
    client = _StubEmbeddingClient(vector=[0.5] * (EMBEDDING_DIMENSIONS - 1))

    with pytest.raises(ValueError, match="dimensions"):
        _projector(client).build(_request())


def test_a_non_finite_coordinate_is_rejected() -> None:
    client = _StubEmbeddingClient(
        vector=[float("nan")] + [0.1] * (EMBEDDING_DIMENSIONS - 1)
    )

    with pytest.raises(ValueError, match="finite"):
        _projector(client).build(_request())


# ---------------------------------------------------------------------------
# preflight: the same two checks as `build`, before the spending starts.
# ---------------------------------------------------------------------------


def test_preflight_passes_against_a_reachable_provider() -> None:
    """One embedding call, on the fixed probe text, carrying no tenant data."""
    client = _StubEmbeddingClient()

    _projector(client).preflight()

    assert len(client.texts) == 1
    assert candidate_projector._PREFLIGHT_PROBE_TEXT in client.texts[0]
    assert _CONTENT not in client.texts[0]
    assert _TRIGGER not in client.texts[0]
    assert client.models == [_EMBEDDING_MODEL]


def test_preflight_raises_when_the_provider_returns_no_vector() -> None:
    """The scaled-to-zero cell, which is the case this whole check exists for."""
    client = _StubEmbeddingClient(vector=[])

    with pytest.raises(EmbeddingUnavailableError, match="not serving"):
        _projector(client).preflight()


def test_preflight_normalises_an_arbitrary_transport_fault() -> None:
    """A connection error is the same answer as an empty vector: cannot publish.

    The caller's question is binary, so every underlying fault arrives as one
    class. The original is chained, not swallowed.
    """
    client = _StubEmbeddingClient(raises=ConnectionRefusedError("connection refused"))

    with pytest.raises(EmbeddingUnavailableError, match="unreachable") as error:
        _projector(client).preflight()

    assert isinstance(error.value.__cause__, ConnectionRefusedError)


def test_preflight_raises_when_the_model_cannot_be_resolved() -> None:
    """Resolution is itself a service call, and it is the first thing to fail."""
    client = _StubEmbeddingClient()

    with pytest.raises(EmbeddingUnavailableError):
        _projector(client, _unavailable).preflight()

    assert client.texts == [], "no embedding may be requested for an unknown model"


@pytest.mark.parametrize(
    "fault", [TimeoutError("resolver timed out"), ConnectionError("refused")]
)
def test_preflight_normalises_a_resolver_fault(fault: Exception) -> None:
    """A resolver that raises is the same outage as one that answers nothing.

    Callers catch only ``EmbeddingUnavailableError``; a resolver's own timeout
    escaping as itself would bypass that boundary.
    """
    client = _StubEmbeddingClient()

    def _raising() -> str:
        raise fault

    with pytest.raises(
        EmbeddingUnavailableError, match="could not be resolved"
    ) as error:
        _projector(client, _raising).preflight()

    assert error.value.__cause__ is fault
    assert client.texts == []


def test_preflight_does_not_police_the_vector_width() -> None:
    """A deliberate non-coverage, pinned so it is not "tidied" into the probe.

    `build` rejects a wrong-width vector, and it should. Reporting it HERE
    would refuse the sweep as an outage on every tick forever while writing
    nothing durable -- a permanent configuration fault wearing a transient
    fault's clothes. Letting it reach `build` terminalizes it on the job row,
    where an operator can read it.
    """
    client = _StubEmbeddingClient(vector=[0.5] * (EMBEDDING_DIMENSIONS - 1))

    _projector(client).preflight()

    with pytest.raises(ValueError, match="dimensions"):
        _projector(client).build(_request())


def test_preflight_is_not_a_code_digest_transform() -> None:
    """It decides no emitted byte, so it must not sit in the pinned coverage.

    If it did, changing the probe string would invalidate every stored
    projection in the fleet.
    """
    covered = {
        candidate_projector._covered_source_label(fn, DEFAULT_TRANSFORM_LABEL)
        for fn in candidate_projector.CODE_DIGEST_COVERAGE
    }

    assert not any(name.endswith("preflight") for name in covered)


def test_the_embedded_text_is_the_normalized_trigger_not_the_content() -> None:
    client = _StubEmbeddingClient()

    _projector(client).build(_request())

    assert len(client.texts) == 1
    embedded = client.texts[0]
    assert playbook_trigger_embedding_text(_TRIGGER) in embedded
    assert _CONTENT not in embedded
    assert client.models == [_EMBEDDING_MODEL]


def test_a_trigger_that_normalizes_to_nothing_falls_back_to_the_content() -> None:
    """``the a an`` survives the request validator and normalizes to empty."""
    trigger = "the a an"
    assert playbook_trigger_embedding_text(trigger) == ""
    client = _StubEmbeddingClient()

    projection = _projector(client).build(_request(trigger=trigger))

    assert _CONTENT in client.texts[0]
    assert projection.preserved_trigger == trigger


def test_the_projected_decimals_are_canonical() -> None:
    client = _StubEmbeddingClient(
        vector=[-0.0, 2.0, -1.5, 0.0] + [0.25] * (EMBEDDING_DIMENSIONS - 4)
    )

    projection = _projector(client).build(_request())

    assert projection.embedding[:4] == ("0", "2", "-1.5", "0")


def test_key_identity_is_stable_across_calls_and_instances() -> None:
    first = _projector(_StubEmbeddingClient())
    second = _projector(_StubEmbeddingClient(vector=[0.9] * EMBEDDING_DIMENSIONS))

    assert first.key_identity == second.key_identity
    assert first.build(_request()).key_identity == first.key_identity
    assert second.build(_request()).key_identity == first.key_identity


def test_the_pinned_identity_is_exactly_what_the_projection_carries() -> None:
    projection = _projector(_StubEmbeddingClient()).build(_request())

    assert projection.projector_id == PROJECTOR_ID
    assert projection.projector_version == PROJECTOR_VERSION
    assert projection.projector_code_digest == _RECORDED_DEFAULT_V1_CODE_DIGEST
    assert PROJECTOR_VERSION == "1"
    assert PROJECTOR_ID == "reflexio-open-world-user-playbook-search-projector"


def test_the_projector_identity_is_the_derivation_over_the_declared_coverage() -> None:
    """The identity a projector carries must be the derivation it claims to be."""
    for label in (DEFAULT_TRANSFORM_LABEL, _SUPPLIED_LABEL):
        projector = _projector(_StubEmbeddingClient(), transform_label=label)
        assert projector.key_identity.code_digest == derive_projector_code_digest(
            candidate_projector.CODE_DIGEST_COVERAGE, transform_label=label
        )


def test_the_code_digest_changes_when_a_covered_transform_changes() -> None:
    """Swap one covered transform for a different BODY; the digest must move.

    The replacement is given the original's ``__module__`` and ``__qualname__``
    on purpose, so the manifest's key set is byte-identical and only the source
    text differs. Without that, this would pass against a derivation that had
    stopped reading source at all and was digesting the names alone -- which is
    precisely the coverage claim it exists to prove.
    """

    def _replacement(value: float) -> str:
        return "0"  # a deliberately different rule

    original = candidate_projector._canonical_decimal
    _replacement.__module__ = original.__module__
    _replacement.__qualname__ = original.__qualname__

    covered = candidate_projector.CODE_DIGEST_COVERAGE
    assert original in covered
    mutated = tuple(_replacement if fn is original else fn for fn in covered)

    def _names(functions: tuple[Any, ...]) -> list[str]:
        return sorted(
            candidate_projector._covered_source_label(fn, DEFAULT_TRANSFORM_LABEL)
            for fn in functions
        )

    assert _names(mutated) == _names(covered), (
        "only the source text may differ, or this proves nothing about coverage"
    )
    assert derive_projector_code_digest(mutated) != _RECORDED_DEFAULT_V1_CODE_DIGEST


def test_the_code_digest_covers_every_output_determining_transform() -> None:
    covered = {
        candidate_projector._covered_source_label(fn, DEFAULT_TRANSFORM_LABEL)
        for fn in candidate_projector.CODE_DIGEST_COVERAGE
    }

    assert covered == {
        # Defined in embedding_policy; embedding_text re-exports it.
        "reflexio.server.llm.embedding_policy.embedding_input",
        "reflexio.server.services.embedding_text.playbook_trigger_embedding_text",
        f"{_DEFAULT_PREFIX}._canonical_decimal",
        f"{_DEFAULT_PREFIX}._embedding_source_text",
        f"{_DEFAULT_PREFIX}._expanded_terms",
        f"{_DEFAULT_PREFIX}._lexical_document",
    }


def test_the_final_version_digest_covers_its_own_transforms() -> None:
    covered = {
        candidate_projector._covered_source_label(fn, DEFAULT_TRANSFORM_LABEL)
        for fn in candidate_projector.FINAL_VERSION_CODE_DIGEST_COVERAGE
    }

    assert covered == {
        "reflexio.server.llm.embedding_policy.embedding_input",
        "reflexio.server.services.embedding_text.playbook_trigger_embedding_text",
        f"{_DEFAULT_PREFIX}._canonical_decimal",
        f"{_DEFAULT_PREFIX}._final_embedding_source_text",
        f"{_DEFAULT_PREFIX}._expanded_terms",
        f"{_DEFAULT_PREFIX}._final_lexical_document",
    }


def test_the_final_version_digest_changes_when_a_covered_transform_changes() -> None:
    def _replacement(
        request: FinalVersionSearchProjectionRequest, expanded_terms: tuple[str, ...]
    ) -> str:
        return ""  # a deliberately different rule

    original = candidate_projector._final_lexical_document
    _replacement.__module__ = original.__module__
    _replacement.__qualname__ = original.__qualname__
    covered = candidate_projector.FINAL_VERSION_CODE_DIGEST_COVERAGE
    mutated = tuple(_replacement if fn is original else fn for fn in covered)

    assert derive_final_version_projector_code_digest(mutated) != (
        _RECORDED_DEFAULT_V2_CODE_DIGEST
    )


def test_the_lexical_document_carries_the_trigger_and_the_candidate() -> None:
    projection = _projector(_StubEmbeddingClient()).build(_request())

    assert projection.lexical_document == f"{_TRIGGER} {_CONTENT}"


def test_the_projection_round_trips_through_its_canonical_bytes() -> None:
    projection = _projector(_StubEmbeddingClient()).build(_request())

    restored = CandidateSearchProjection.from_canonical_bytes(
        projection.canonical_bytes()
    )

    assert restored == projection
    assert restored.digest == projection.digest
