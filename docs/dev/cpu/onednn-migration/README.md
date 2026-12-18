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
- [oneDNN implementation PR #3](https://github.com/yuxu42/oneDNN/pull/3): **real code**, dense u2/u3 N tails and packed-u2 zero-point conversion, including descriptor/reorder hardening. Independently reviewed for an experimental draft; standalone correctness and OV native G1 integration verified with218 approved exceptions. Broad/model reruns and formalG5 remain pending. No TPOT fix claim.
- [oneDNN implementation PR #4](https://github.com/yuxu42/oneDNN/pull/4): **real code**, pre-quantized s8/u8 activations with dense u2/u3 weights on grouped AMX. Independently reviewed, 540 reference/1952 correctness cases including matched small-shape fallbacks. Not yet in the OV pointer; no fused source quantization or TPOT claim.
- [oneDNN implementation PR #5](https://github.com/yuxu42/oneDNN/pull/5): **real code, reference-only**: tiny K16/N2,32 K-group-4 weight decompression admitted on the reference matmul (brgemm declines). Independently reviewed; 2880 benchdnn + 2304-config guard-page oracle pass. No native speed, not yet in OV (OV group-size guards unchanged).
- [Migration agents/skills](https://github.com/yuxu42/oneDNN-migration-agents): orchestration and explicit exception policy.

## Snapshot identities

- OpenVINO baseline: `ebcb37aa601e82d14273dfdda0d8d4036826a17c`, old oneDNN runtime `4389bf0b`.
- Current functional implementation snapshot: OpenVINO `75d6a0ad`, oneDNN fork `11681a18fa` on upstream `6799a3798be95402db067060fa495744f4aadac8`. Earlier cleanup snapshot was OVaa40c9de / fork6de141e80d.
- Latest native G1 plugin SHA256: `438e92e2270353694607efdcc5dda53ecfdf4838483559f6c4764d03942a659a`; [current gate summary](native-g1-summary.json) and [314 case results](tail-case-results.tsv).
- Full fork audit covers source `7afbeec201`; `6de141e80d` only removes work reports and leaves source behavior unchanged.
- Historical full native G1 and model gates have their own tested revisions. Current code is **not** automatically recertified by those historical results.
- Latest committed-tree focused validation at `aa40c9de`: plugin SHA256 `50bff0ca1a9d2f97c292918171bfcbd21fa3fc53609fd59159be8aa832711278`.
- Historical post-M-fold model candidate `c8868b1e`: plugin `5be0784c97dedf478feed4b7040aa7da7bc0c616c078a016e75eb16601517834`.

## Headline status

**Draft / not ready for merge.** G1 was accepted with explicitly documented exceptions; G3a accuracy was accepted against original PyTorch-reference evidence. Compressed LLM G4a TPOT remains failed. Broad OnePunch and G5 independent review are not complete. All old patches have a disposition, but six remain not applied; this is not an all-features-restored claim.

Selected Matmul RFC requests are being implemented in independent branches. Dense u2/u3 tails and packed-u2-ZP correction are now published as real code in oneDNN draft PR#3 with independent standalone numerical review. OV75d6a0ad integrates the implementation and passes all314 historical alignment-gap cases and2816 CPU units. Full96-shard native G1 confirmation is complete: **218 remaining approved exceptions,0 unlisted failures**, no crashed/missing shards. See [summary](native-g1-summary.json) and [current exceptions](remaining-matmul-exceptions.tsv); the original532-row file is historical. Decode-performance work remains an opt-in prototype with no verified win or TPOT fix. Cancelled legacy convolution/depthwise/deconvolution/hybrid-cache patch ports are separate and have not resumed.

Some earlier shared-cache/helper refactors and GatherMatmul test edits remain uncommitted locally and are **not** part of the published branch. The dedicated hygiene pass removed ten root work reports and verified unused IP helper code; it did not resolve all static-audit findings.
