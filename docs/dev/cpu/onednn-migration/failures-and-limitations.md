# Migration failures and limitations

All evidence described here is LOCAL to Xeon Platinum 8468 / Sapphire Rapids unless stated otherwise. Default baseline FC uses old inner_product; candidate FC uses Matmul. This is an intentional migration A/B comparison.

## Gate and coverage status

| Gate/cell | Status | Scope and evidence |
|---|---|---|
| G0 | Build passed | Linux CPU plugin, CPU unit/functional tests and benchmark_app built. Windows/non-x86 not certified. |
| Latest G1 native AMX (OV75d6a0ad / fork11681a18fa) | PASS with approved exceptions | Full96 functional shards complete, no crashed/missing shards: baseline228143 pass/1776 fail; candidate227924 pass/1994 fail. **218 new failures, all approved; 0 unlisted**. All314 alignment-gap cases eliminated. Unit2816 pass/18skip/0fail,96shards allrc0; short-unit sampled peak38, not claimed96-way utilization. See [current summary](native-g1-summary.json) and [remaining exceptions](remaining-matmul-exceptions.tsv). |
| Historical G1 native AMX | PASS with approved exceptions | Before tail implementation: candidate227610 pass/2308fail,532 new failures. [Original532 records](known-matmul-exceptions.tsv) retained as historical evidence, not current exceptions. One obsolete forced SSE4.2 test removed by policy. |
| G1 AVX512_CORE_VNNI | Partial / logged | 530 new failures all known exceptions, unlisted0; two shards crashed on each side. Unit0 new failures;98 fewer typed combinations follow removal of SSE4.1/AVX RegPool parameters; numeric indices renumber, so name-index differences are not a semantic ISA comparison. AVX512 typed suite is unchanged. |
| G1 AVX2 | Not established | All96 functional shards crashed on both baseline/candidate. MVN OV JIT executes AVX512 despite the oneDNN cap; the raw diff is incomplete and must not decide pass. User requested log-only, no further investigation. |
| G2 | Skipped | Formal benchdnn gate disabled. Exploratory probes/microbenchmarks are not a passing G2 gate. |
| G3a CV | Pass | ResNet50 FP16 top1 matches/min cosine~1/maxabs-range1.2e-6; INT8 bit-identical; baseline A/A deterministic. |
| G3a LLM | User-accepted pass vs PyTorch | Original HF/PyTorch fp32,26 prompts,64 generated tokens. No measured systematic accuracy loss; small INT8 deltas within sampling uncertainty. See below. |
| G4a CV | Pass, watch INT8 throughput | FP16 lat+0.76%/tput+0.84%; INT8 lat-0.70%; INT8 tput+4.12% after120s×5 confirmation. Some initial runs noisy, baseline spread worth monitoring. |
| G4a FP16 LLM | Pass after OV fix | Candidate `c8868b1e` folds `[tokens,1,K]` into M; PA TTFT389.0→373.5ms(-4.0%), TPOT12.43→12.03ms(-3.2%). |
| G4a compressed LLM | **Fail** | Corrected PA TPOT:4bit10.166554→12.490860ms(+22.86%); INT8 11.028376→12.250476ms(+11.08%). Confirmation+24.07%/+10.94%. No verified mitigation. |
| G3b/G4b | Not evaluated | Broad OnePunch not configured; no broad-build/model coverage. |
| G5 | Not complete | Static audits exist, but no passing independent gate review; missing/partial code findings remain. |

## Latest implementation validation

OV75d6a0ad integrates oneDNN11681a18fa and removes only proven-obsolete u2/u3 N guards. An OV GroupedMatmul bug was also fixed: experts in a globally packed tensor can start inside a byte, but separate Matmul calls receive byte pointers. Each fractional-boundary expert is now independently transposed/packed in private storage; aligned experts retain the previous path. All314 formerly failing cases pass, including6 grouped K77/N123 cases. [Per-case results](tail-case-results.tsv) and [full native summary](native-g1-summary.json) are included.

The tested CPU plugin SHA256 is438e92e2270353694607efdcc5dda53ecfdf4838483559f6c4764d03942a659a. Tests ran on the exact source subsequently committed as75d6a0ad; version metadata may reflect the pre-commit configuration. Models/TPOT were not rerun for this functional increment. Independent oneDNN and OV code reviews approve an experimental draft, not formal fullG5 or merge readiness.

## Earlier committed-tree hygiene validation (focused only)

OV `aa40c9de`, fork `6de141e80d`, exact clean-commit CPU plugin hash recorded in [index](README.md).

- Build passed; unit133 pass/0 fail/1 skip (baseline same).
- Functional1663 pass/78 known exceptions/148 skip; baseline1741 pass/0 fail/148 skip. Zero unlisted failures, test sets identical.
- MoE/GatherMatmul/GatedResidual288/288 passed on both trees with the malloc temporary-address reuse reproducer.
- Original uncommitted cache/helper refactor and test instrumentation were temporarily excluded and byte-for-byte restored. They were not accidentally certified or pushed.

## Functional exceptions

| Gap | Historical tests | Limitation |
|---|---:|---|
| u3u2-n-align |314|u3 N%8/u2 N%4 restrictions; arbitrary N needs correct packed storage/tails. |
| nf4 |110|NF4 decompression not supported by Matmul; human roadmap proposes removing CPU NF4. Policy decision pending in OV tests. |
| group-lt16 |86|K scale/zp groups smaller than or not multiples of16 rejected unless covering full K. |
| subbyte-odd-kn |12|Grouped u4/i4 K77,N123 descriptors/results; oneDNN-vs-OV repack ownership unresolved. |
| impl-name |10|Numerics pass but forced old-IP implementation name differs; not a functional defect. |

These approved G1 exceptions are not blanket waivers for new builds, other ISA/gate cells, code-review findings or measured performance regressions. Ordinary descriptor/type/cache/precision bugs for supported Matmul features remain actionable.

## Six old fork patches not applied

The [full 152-row audit](fork-patch-status.md) reports six not-applied rows:

1. Legacy int8 conv input zero points/output compensation (#16): API-to-kernel functionality missing in examined configurations. Correction from port review: old JIT kernels also rejected weights zero points; do not claim weights-ZP support existed without matched numerical evidence.
2. Int8 3D depthwise JIT (#17): some configurations reference-fallback.
3. AVX2-only FP32 1x1+depthwise fusion (#22).
4. Its dependent PReLU fix (#82).
5. AMX int8 deconv double-eltwise fastpath (#57): VNNI fallback, not necessarily a numerical failure.
6. Hybrid cache-size revert (#92): historical reason unclear, current upstream logic retained.

The table retains original audit detail; the correction above supersedes any broad legacy weights-ZP claim. These ports were cancelled by the user; partial private attempts were not integrated. They are distinct from Matmul LLM requests.

Reduced old patches also leave legacy quantization/depthwise post-ops unwired in some AVX512/AMX/int8 GEMM conv kernels, so lower-ISA/reference fallback can occur. Tested ResNet50 INT8 used AMX and passed; that does not cover all int8 models.

## LLM accuracy details

WWB vs original PyTorch fp32,26 prompts:

| Variant | Baseline OV | Candidate24t | Candidate48t |
|---|---:|---:|---:|
| FP16 |0.9248|0.9532|0.9647|
| 4BIT_DEFAULT |0.8288|0.8421|0.8301|
| INT8_ASYM |0.9052|0.8975|0.9022|

Paired standard errors roughly0.01–0.03; these limited samples cannot establish exact equivalence. Older baseline-reference similarity was0.9445/0.9734/0.9694 versus baseline A/A1.0, which is not original-model accuracy. Candidate outputs differ across24/48 threads but repeats at fixed thread count are deterministic. Thread-reduction cause not located.

## TPOT evidence limits and optimization status

> **Known issue KI-1:** this regression is open and recorded in the [README](README.md#known-issues). Latest measurements of the experimental `woq_decode` prototype (M=1 u4 about 0.55-0.6x of AMX time, M>=2 slower) are micro only and not integrated.



Confirmed five alternating baseline/candidate invocations and independent confirmation load historical plugin5be0784c (candidate)/135d7b94 (baseline); warmup/aggregate CSV rows excluded. Source and microbenchmarks strongly support per-execution compressed-B→bf16 buffering as a major contributor. Weights are already blocked/prepacked.

Standalone old-IP immediate/in-register decompression is faster for small M. This does not prove every millisecond of model delta is FC alone. Subtraction-based profiles have negative reorder estimates; no-AMX full-model runs suffered severe load drift and are inconclusive. Existing source-int8 microbenches omit activation-quantization cost and accuracy; no OV dynamic-quantization solution is implemented or validated.

An implementation branch must prove numerical correctness and controlled TPOT recovery before changing G4a to pass. RFC documentation, code prototypes and verified implementations are separate statuses.

## Deployment and repository limitations

- Experimental OV75d6a0ad now points `.gitmodules` to yuxu42/oneDNN, which contains the pinned11681a18fa on its implementation branch. Earlier commits needed a local URL override. Before an upstream OV proposal, restore an appropriate upstream URL and ensure the implementation commit is available there; no upstream acceptance is claimed.
- ARM/RISC-V, Windows, AVX10.2/AMX-FP16 and broad model coverage are not established.
- Focused hygiene validation is not a new full G1/model gate. Later dirty-source rebuilds must record a new binary identity.
- The migration remains a draft. Do not equate all patches dispositioned with all patches applied, or approved exceptions with green upstream CI.
