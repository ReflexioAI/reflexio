import pytest

from reflexio.server.services.offline_tuner.procedural_bundle import (
    ProceduralBundleRevisionError,
    validate_procedural_bundle_revision,
)
from reflexio.server.services.playbook.procedural import codec
from reflexio.server.services.playbook.procedural.models import Document, Page
from reflexio.server.services.playbook.rule_evidence.models import (
    SourceLinkedAudit,
    SourceLinkedEdit,
)
from reflexio.server.services.playbook.rule_evidence.wire import catalog

LINK = "[Approval](references/work.md#approval)"
BUNDLE = codec.encode(
    Document(
        name="delivery",
        pages=[
            Page(path="SKILL.md", content=f"Read {LINK}."),
            Page(path="references/work.md", content="# Approval\nAsk before sending."),
            Page(path="scripts/check.py", content="print('check')"),
            Page(path="assets/template.txt", content="Example"),
        ],
    )
)


def edit(original, first, last, replacement="synthetic"):
    entries = {entry["text"].strip(): entry["id"] for entry in catalog(original)}
    return SourceLinkedEdit.model_construct(
        clause_start=entries[first], clause_end=entries[last], replacement=replacement
    )


@pytest.mark.parametrize(
    ("first", "last", "revised", "error"),
    [
        (
            "# Approval",
            "# Approval",
            BUNDLE.replace("# Approval", "# Authorization"),
            "Unreadable",
        ),
        ("Read " + LINK + ".", "# Approval", BUNDLE, "page boundary"),
        (
            "print('check')",
            "print('check')",
            BUNDLE.replace("print('check')", "print('new')"),
            "Protected",
        ),
        ("Example", "Example", BUNDLE.replace("Example", "Revised"), "Protected"),
    ],
)
def test_incompatible_revision_is_refused(first, last, revised, error):
    audit = SourceLinkedAudit(
        hypothesis="synthetic", abstention_reason="", edits=[edit(BUNDLE, first, last)]
    )
    with pytest.raises(ProceduralBundleRevisionError, match=error):
        validate_procedural_bundle_revision(BUNDLE, revised, audit)


def test_exact_linked_edit_survives_stale_framing():
    original = BUNDLE.replace("Ask before sending.", "Ask before sending the report.")
    audit = SourceLinkedAudit(
        hypothesis="synthetic",
        abstention_reason="",
        edits=[
            edit(
                original,
                f"Read {LINK}.",
                f"Read {LINK}.",
                f"Read {LINK.replace('#approval', '#authorization')}.",
            ),
            edit(original, "# Approval", "# Approval", "# Authorization"),
        ],
    )
    revised = original.replace("#approval)", "#authorization)").replace(
        "# Approval", "# Authorization"
    )
    validate_procedural_bundle_revision(original, revised, audit)
    assert codec.read_existing(revised).pages[1].content.startswith("# Authorization")


def test_edit_cannot_reassign_reference_content_under_stale_framing():
    marker = "\n## references/work.md\n\n"
    new_reference = "Added" + marker + "Original"
    canonical = codec.encode(
        Document(
            name="delivery",
            pages=[
                Page(path="SKILL.md", content="A" * 8),
                Page(path="references/work.md", content=new_reference),
            ],
        )
    )
    original = canonical.replace("A" * 8 + marker + "Added", "Change.")
    replacement = "A" * 8 + marker + "Added"
    revised = original.replace("Change.", replacement)
    assert revised == canonical
    assert codec.read_existing(original).pages[1].content == "Original"
    audit = SourceLinkedAudit(
        hypothesis="synthetic",
        abstention_reason="",
        edits=[edit(original, "Change.", "Change.", replacement)],
    )
    with pytest.raises(ProceduralBundleRevisionError, match="moved a page boundary"):
        validate_procedural_bundle_revision(original, revised, audit)


def test_plain_text_revision_cannot_introduce_a_procedural_bundle():
    original = "Send after approval."
    audit = SourceLinkedAudit(
        hypothesis="synthetic",
        abstention_reason="",
        edits=[edit(original, original, original, BUNDLE)],
    )
    with pytest.raises(ProceduralBundleRevisionError, match="cannot introduce"):
        validate_procedural_bundle_revision(original, BUNDLE, audit)
