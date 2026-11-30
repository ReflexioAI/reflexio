"""Validate exact tuner edits without rewriting the extractor's stored bundle."""

from collections import defaultdict

from reflexio.server.services.playbook.procedural.codec import PREFIX, read_existing
from reflexio.server.services.playbook.procedural.models import ContractError
from reflexio.server.services.playbook.rule_evidence.models import SourceLinkedAudit
from reflexio.server.services.playbook.rule_evidence.wire import catalog


class ProceduralBundleRevisionError(ValueError):
    """The exact edit cannot be represented as a valid procedural bundle."""

    def __init__(self, message: str, *, output_rejected: bool = True) -> None:
        super().__init__(message)
        self.output_rejected = output_rejected


def validate_procedural_bundle_revision(
    original: str, revised: str, audit: SourceLinkedAudit
) -> None:
    if not original.startswith(PREFIX):
        if revised.startswith(PREFIX):
            raise ProceduralBundleRevisionError(
                "Offline tuning cannot introduce a procedural bundle"
            )
        return
    try:
        before = read_existing(original)
    except ContractError as exc:
        raise ProceduralBundleRevisionError(
            "Unreadable original procedural bundle", output_rejected=False
        ) from exc
    try:
        after = read_existing(revised)
    except ContractError as exc:
        raise ProceduralBundleRevisionError("Unreadable procedural bundle") from exc
    if before is None or after is None or before.name != after.name:
        raise ProceduralBundleRevisionError("Procedural bundle identity changed")
    if [page.path for page in before.pages] != [page.path for page in after.pages]:
        raise ProceduralBundleRevisionError("Procedural bundle page inventory changed")

    # The decoder partitions every body byte, including for unambiguous stale
    # framing. Resolve clause offsets against those exact page boundaries.
    header, delimiter, _ = original.partition(" -->\n")
    cursor = len(header) + len(delimiter)
    editable_ranges = []
    for old, new in zip(before.pages, after.pages, strict=True):
        start = cursor + len(f"\n## {old.path}\n\n")
        cursor = start + len(old.content)
        if old.path.startswith(("scripts/", "assets/")):
            if old.content != new.content:
                raise ProceduralBundleRevisionError(
                    "Protected procedural resource changed"
                )
        else:
            editable_ranges.append((start, cursor, old.path))

    clauses = {clause["id"]: clause for clause in catalog(original)}
    page_edits: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for edit in audit.edits:
        first, last = clauses[edit.clause_start], clauses[edit.clause_end]
        start = first["start"]
        end = last["start"] + len(last["text"])
        raw = original[start:end]
        # The exact-edit resolver preserves leading and trailing whitespace.
        left = start + len(raw) - len(raw.lstrip())
        right = start + len(raw.rstrip())
        for begin, end, path in editable_ranges:
            if begin <= left < right <= end:
                page_edits[path].append(
                    (left - begin, right - begin, edit.replacement.strip())
                )
                break
        else:
            raise ProceduralBundleRevisionError(
                "Edit crosses a procedural page boundary"
            )

    # Stale lengths can make a newly inserted marker look canonical. Check
    # the decoded page payloads against only the edits authorized for each page.
    for old, new in zip(before.pages, after.pages, strict=True):
        cursor = 0
        parts = []
        for left, right, replacement in sorted(page_edits[old.path]):
            parts.extend((old.content[cursor:left], replacement))
            cursor = right
        parts.append(old.content[cursor:])
        if "".join(parts) != new.content:
            raise ProceduralBundleRevisionError("Procedural edit moved a page boundary")
