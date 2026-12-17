# oneDNN migration: status, failures, limitations and requests

Updated 2026-12-17. This directory makes the experimental migration evidence directly browsable in the repository, rather than requiring reviewers to find PR comments.

## Documents

| Document | Contents |
|---|---|
| [Migration failures and limitations](failures-and-limitations.md) | Gate results with exact tested runtime scope; outstanding functional/performance and coverage limitations. |
| [oneDNN implementation requests](onednn-requests.md) | Prioritized functional/performance requests, existing tickets, implementation status and acceptance criteria. |
| [Complete fork patch disposition](fork-patch-status.md) | All 152 old patches: old SHA, applied/restored/reduced/squashed/upstreamed/dropped/not-applied, replacement commits and evidence. |
| [Machine-readable fork table](fork-patch-status.csv) | The same 152 rows for filtering; [JSON](fork-patch-status.json) includes counts and evidence fields. |
| [Recorded Matmul exceptions](known-matmul-exceptions.tsv) | All 532 historical native G1 exceptions, with test/family/gap/reproducer/baseline result. |

Related PRs:

- [OpenVINO experimental integration PR #6](https://github.com/yuxu42/openvino/pull/6): code migration, focused cleanup validation and remaining issues.
- [oneDNN feature-request RFC #2](https://github.com/yuxu42/oneDNN/pull/2): **documentation-only**, requests plus per-test and TPOT measurement data. It is not an implementation PR.
- [Migration agents/skills](https://github.com/yuxu42/oneDNN-migration-agents): orchestration and explicit exception policy.

## Snapshot identities

- OpenVINO baseline: `ebcb37aa601e82d14273dfdda0d8d4036826a17c`, old oneDNN runtime `4389bf0b`.
- Current published code/cleanup snapshot before these documentation files: OpenVINO `aa40c9de`, oneDNN fork `6de141e80d` on upstream `6799a3798be95402db067060fa495744f4aadac8`.
- Full fork audit covers source `7afbeec201`; `6de141e80d` only removes work reports and leaves source behavior unchanged.
- Historical full native G1 and model gates have their own tested revisions. Current code is **not** automatically recertified by those historical results.
- Latest committed-tree focused validation at `aa40c9de`: plugin SHA256 `50bff0ca1a9d2f97c292918171bfcbd21fa3fc53609fd59159be8aa832711278`.
- Historical post-M-fold model candidate `c8868b1e`: plugin `5be0784c97dedf478feed4b7040aa7da7bc0c616c078a016e75eb16601517834`.

## Headline status

**Draft / not ready for merge.** G1 was accepted with explicitly documented exceptions; G3a accuracy was accepted against original PyTorch-reference evidence. Compressed LLM G4a TPOT remains failed. Broad OnePunch and G5 independent review are not complete. All old patches have a disposition, but six remain not applied; this is not an all-features-restored claim.

Real implementation of selected Matmul RFC requests is now being developed in independent private branches. No resulting feature is marked implemented here until numerical and performance validation is complete and the code is published. Cancelled legacy convolution/depthwise/deconvolution/hybrid-cache patch ports are a separate scope and have not resumed.

Some earlier shared-cache/helper refactors and GatherMatmul test edits remain uncommitted locally and are **not** part of the published branch. The dedicated hygiene pass removed ten root work reports and verified unused IP helper code; it did not resolve all static-audit findings.
