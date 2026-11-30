"""Subject-bound receipt identity shared by profile repair publication and erasure.

Both values are persisted: the prefix keys operation-state receipts, and the
input digest is stored in each receipt to reject a reused operation ID.
"""

import json
from dataclasses import asdict
from hashlib import sha256

from reflexio.server.services.offline_tuner.profile.records import (
    MultiSourceProfileCorrection,
    ProfileCorrectionEvidence,
)


def profile_repair_receipt_prefix(subject_ref: str) -> str:
    """Return a literal prefix safe for matching an erased subject's receipts."""
    return f"profile-correction-v1:{sha256(subject_ref.encode()).hexdigest()}:"


def profile_correction_input_digests(
    correction: MultiSourceProfileCorrection,
    evidence: tuple[ProfileCorrectionEvidence, ...],
) -> tuple[str, ...]:
    """Return the current input digest, then any legacy digest it also accepts.

    New receipts record only the first digest. A single citation of the
    admitted root request also matches the original single-quote format.
    """
    fields = asdict(correction)
    fields["evidence"] = [asdict(item) for item in evidence]
    digest = sha256(
        json.dumps(fields, default=str, sort_keys=True).encode()
    ).hexdigest()
    if len(evidence) != 1 or evidence[0].request_id != correction.request_id:
        return (digest,)

    # The original single-quote publisher cited the admitted request itself.
    # Recognize the corresponding old receipt without writing more in that format.
    del fields["evidence"]
    item = evidence[0]
    fields.update(
        interaction_id=item.interaction_id,
        source_sha256=item.source_sha256,
        quote=item.quote,
    )
    legacy = sha256(
        json.dumps(fields, default=str, sort_keys=True).encode()
    ).hexdigest()
    return digest, legacy
