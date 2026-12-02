# /reflexio/server/services/offline_tuner
Description: Engine of the offline user-playbook tuner: deterministic evidence selection, judge+tuner data contracts, citation verification, qualification fixtures and sweep progress records.

## Main Entry Points


| Path | Responsibility |
|------|----------------|
| `config.py` | `OfflineTunerConfig`, generation-model resolution and the problem-line log level |
| `evidence/open_world_selection.py`, `evidence/open_world_policy.py` | Deterministic, model-free selection of tuning evidence under the fixed production policy |
| `evidence/open_world_models.py`, `evidence/open_world_snapshot_assembly.py`, `evidence/manifests.py` | Pure evidence records, canonical manifests and snapshot assembly from rows a storage backend has read |
| `evidence/compaction.py`, `evidence/shared_compaction_checkpoint.py`, `evidence/native_capacity.py` | Bounded source-backed session compaction, its versioned checkpoint codec and verified native context limits |
| `evidence/regeneration_fence.py`, `open_world/fence.py` | Regeneration fence digests: refuse a second attempt on identical evidence |
| `open_world/models.py`, `open_world/identity.py` | Frozen judge+tuner data contracts, canonical serialization and stable call identities |
| `open_world/analyst.py` | Role-separated analyst adapters over `LiteLLMClient` and `PromptManager` |
| `open_world/citations.py` | Span-scoped citation verification tolerant of rendering noise only |
| `open_world/qualification.py`, `open_world/rule_evidence_authority.py` | Versioned synthetic qualification fixtures and the immutable identities of the evidence-driven method |
| `open_world/reducer.py`, `open_world/runner.py` | Deterministic memo reduction and the shared job lease |
| `open_world/shared_compaction.py` | Shared compression dispatch and cache journal inside one fenced job |
| `evidence/open_world_store.py` | Atomic freeze and reload of one canonical evidence bundle through the storage port; not re-exported from `evidence/__init__` (import cycle) |
| `open_world/evidence_documents.py`, `open_world/compaction.py`, `open_world/hierarchical_compaction.py`, `open_world/shared_compaction_preparer.py` | Frozen-evidence rehydration, native consumer sizing and shared long-input preparation |
| `open_world/rule_evidence.py`, `open_world/rule_evidence_runtime.py`, `open_world/diagnostics.py` | Single-method diagnostics, exact-clause proposals, durable calls on `RuleEvidenceStorage` and terminal-failure diagnostics |
| `open_world/publication.py` | `OpenWorldProvisionalPublisher`: provisional publication of one accepted attempt |
| `open_world_invocations.py`, `open_world_job_metadata.py` | Refusal vocabulary, durable invocation records and advisory job-metadata keys |
| `open_world_port.py`, `open_world_records.py` | `OpenWorldStoragePort` (the consumer Protocols a storage backend implements to run the active open-world path) and the storage records and refusal errors it returns and raises |
| `exposure_receipts.py` | Signed search receipts and their verification; `receipt_project_id()` is the project resolver issuer and local verifier share |
| `search_projection.py`, `models.py` | Immutable candidate search projection and `CandidateRevision` |
| `exposure_ledger.py` | `ExposureLedgerRecorder`: turns a final search batch into user-playbook exposure events on the org's storage |
| `profile/method.py`, `profile/prompt.py` | Content-only profile tuning method: the frozen prompt, the model-agnostic request a host dispatches to any provider, and validation of the returned preserve/repair decision. `VERSION`, the prompt text and the request bytes are persisted identities: change them only with a new `VERSION` |
| `profile/records.py`, `profile/inputs.py`, `profile/receipt.py`, `profile/store.py` | Profile tuner storage boundary: the values exchanged with storage, the pure builder that turns a backend's evidence rows into the decision input, the correction receipt prefix and input digests, and the `ProfileTuningStore` Protocol a backend implements (SQLite: `storage/sqlite_storage/_profile_tuning.py`; an admitted send holds off the subject's erasure until it finishes; `profile/dispatch.py` releases a reservation only after a definite refusal before any answer, including a local refusal such as a full capacity cap, judged from the one physical call, and after a host `call_gate` refused before sending (the local tuner's spending gates); a host `settle` takes every decided answer (the local profile step passes `publish_profile_decision`); a crashed sender's hold lapses on its own). `packet_id`, `operation_id`, the receipt prefix and the input digests are persisted identities; `test_identity_golden.py` pins them |
| `profile/publish.py` | Review of a pending profile correction: `confirm_profile_tuning` writes it as the predecessor's canonical successor (same lifecycle deadline, cited messages as sources, the stored embedding), supersedes the predecessor, marks it `confirmed` and records the receipt in one writer commit; a repeat returns the same successor. `reject_profile_tuning` marks it `rejected`; its packet stays recorded, so the same evidence is never proposed again. `publish_profile_decision` is the provisional publication: the local profile step hands it every decided answer, and it stores a validated correction `pending` through `finish_profile_tuning`. The local routes are `server/routes/offline_tuner_profiles.py` |
| `storage/sqlite_storage/profiles/_search.py` | Provisional profile corrections in local search: while the offline-tuner switch is on, customer profile search (an HTTP search request for one user) serves a `pending` correction in place of its predecessor, under the same profile ID, with `custom_features["_profile_tuning"] = {"status": "provisional", "proposal_id": ...}`. It is ranked on the corrected text and embedding only, and served only while its predecessor is active and unchanged, its evidence holds and the subject is not being erased. Rejected, invalidated and erased proposals are never served; a confirmed correction is the canonical profile. Turning the switch off hides unconfirmed corrections without deleting them. Canonical reads (get/list profiles, and the explicit rerank-by-ID operation built on them), internal extraction reads and provenance lookups by request ID always return stored profiles |
| `retention.py`, `sweep_progress.py` | Bounded retention sweeps over a supplied storage, and per-tick progress records |

Package data: `open_world/qualification_cases/` and `open_world/qualification_responses/`
hold the versioned qualification suite and its recorded responses. Code loads
them with `importlib.resources.files(__package__)`, so they ship inside the wheel.

## Purpose


1. **Select evidence** - choose one owned playbook's reconstructed, historically version-matched sessions deterministically, before any model call.
2. **Define the judge+tuner contracts** - the request, memo, decision and invocation records every attempt persists, with stable identities.
3. **Verify model output** - citations must resolve to frozen source spans; qualification fixtures gate which analysts may run.
4. **Record progress** - one durable progress record per sweep tick and the outcome vocabulary operators read.

## Architecture Pattern


```
evidence rows (read by the host's storage backend)
   -> evidence/open_world_selection + open_world_snapshot_assembly  (pure, deterministic)
   -> open_world/identity + models                                  (canonical request + identity)
   -> open_world/analyst                                            (LiteLLMClient + PromptManager)
   -> open_world/citations + reducer                                (verify, reduce to one decision)
   -> sweep_progress                                                (per-tick outcome record)
```

No module here imports a storage backend or reads the deployment mode. The
package defines no storage implementation, scheduler or HTTP route: the host
application supplies persistence, the sweep loop and publication. Modules that
write receive a storage object or protocol from the caller; `exposure_ledger.py`
alone resolves the org's storage through the cached `Reflexio` instance.

## Requirements / Problems to Avoid


- **Do not import a storage backend here** - persistence belongs to the host behind its own storage seam; take storage as an argument or protocol.
- **Prompt versions are pinned identities** - `open_world/analyst.py` renders `offline_tuner_open_world_discovery`, `offline_tuner_open_world_held_out` and `offline_tuner_open_world_candidate` from the shared prompt bank. Qualification binds each template digest, and persisted identities render historical versions, so add a new version rather than editing one, and regenerate `qualification_responses/` with it.
- **Do not loosen citation verification into edit distance** - `open_world/citations.py` folds rendering differences only; a one-character substitution of user text must stay rejected.
- **Qualification data is versioned** - change `qualification_cases/` or `qualification_responses/` only together with the suite version and digests that `open_world/qualification.py` checks.
- **Completion labels are optional metadata** - a single unlabeled, unknown-outcome, success-only or failure-only session can supply evidence; do not reintroduce a success/failure contrast requirement.
