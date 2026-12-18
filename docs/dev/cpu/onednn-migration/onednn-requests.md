# oneDNN Matmul implementation requests and status

The full request/evidence bundle is submitted as [oneDNN fork RFC #2](https://github.com/yuxu42/oneDNN/pull/2), with [the request document](https://github.com/yuxu42/oneDNN/blob/harness/matmul-llm-requests-20261217/doc/openvino/matmul_llm_requests.md), [532 G1 exception records](known-matmul-exceptions.tsv), and historical TPOT sample/summary files in that RFC.

**RFC #2 is documentation-only.** The following implementation work has now been authorized. An initial code prototype is not a verified feature, and no performance fix is claimed here.

## Implementation work now in progress

| Request | Private branch | Status / acceptance |
|---|---|---|
| `woq-decode-copyb-perf` | `harness/rfc-decode-20261217` | Developing small-M fused compressed-weight Matmul. First scope: bf16 activations, u4/u8 weights, grouped f32 scales and s32/asymmetric zp, bias/eltwise, M1..4. Correctness and micro-performance must pass before OV/model integration. Preserve existing large-M AMX and unsupported-config fallback. |
| `woq-decode-copyb-perf` status | | | **Known issue KI-1 (open).** Opt-in prototype `harness/rfc-decode-20261217` (unreviewed): M=1 u4 ~0.55-0.6x of AMX time (1t) on 3 shapes, u8 ~0.88x, M>=2 slower; not integrated in OV; TPOT not fixed. See [README](README.md#known-issues). |
| `u3u2-n-align` / packed-u2-ZP | [implementation PR #3](https://github.com/yuxu42/oneDNN/pull/3), `harness/rfc-u23-20261217` | Real code at `11681a18fa`: independently reviewed for an experimental draft, 5376 guarded/random cases pass, benchdnn11898 pass+198mistrusted (zero fail), dedicated ZP24/24. Exact descriptor density, global reorder storage ownership and partial-batch fallback are included. OV75d6a0ad now passes all314 historical N-tail cases and2816 CPU units; completed96-shard full native functional confirmation has218 remaining approved exceptions and0 unlisted failures. Current results are in [native-g1-summary.json](native-g1-summary.json); no model/broad gate recertification is implied. No unpack-performance claim. |

Both branches begin from fork6de141e80d. The functional tail/ZP implementation is published as draft PR#3; the decode-performance prototype is still separate and opt-in, with no measured improvement or model TPOT fix. Other actionable RFC requests remain to be assessed and implemented in subsequent increments; policy decisions are not automatically new feature commitments. Six cancelled legacy fork-patch ports do not resume.

## Prioritized request list

| ID | Priority | Requested behavior | Evidence/status |
|---|---|---|---|
| `woq-decode-copyb-perf` |P0|Small-M fused/in-register decompression without per-execution expanded bf16 B; bias/post-ops, blocked compressed weights; select non-AMX only when measurements warrant it.|Confirmed4bit TPOT+22.86%,INT8+11.08%; confirmations+24.07%/+10.94%. Prototype developing; no validated model fix.|
| `u3u2-unpack-perf` |P1|Efficient u2/u3/f4 compressed decoding without unpacking the entire weight tensor to u8 each execution.|Exploratory loaded-host ratios6–9x versusu4, not a controlled model gate.|
| `dq-src-quant` |P1|Fused source dynamic quantization or efficient operation returning grouped s8/u8 data+scales.|Current Matmul rejects IP-style source dynamic quant attr. OV external quantization not integrated; no model-level mitigation proved.|
| `int8src-u3u2` |P1/P2|Optimized s8/u8 activation Matmul with u2/u3 compressed weights.|Real code published in [implementation PR#4](https://github.com/yuxu42/oneDNN/pull/4), commit7652c1ce1a: native grouped AMX, u8 weight-ZP initially,420optimized+120matched fallback reference cases and1952 correctness passes. Independent draft review approved. Source quantization itself, model/performance gates and OV integration are not implemented/validated by this increment; some small shapes and masks remain reference.|
| `grouped-matmul-cpu` |P1|Optimized variable-M grouped CPU Matmul with WOQ, stable API availability.|Experimental CPU grouped-memory path reference-only; u2 unimplemented. Not OV per-expert row-sizing.|
| `u3u2-n-align` |P1/P2|Correct arbitrary-N packed storage/tails.|314 historical G1 exceptions; implementation developing.|
| `group-lt16` |P2|Support scale/zp groups dividing K, including2/4/8/100, or document precise fallback contract.|86 historical G1 exceptions; not implemented yet. Bounded reference-only increment published in [PR#5](https://github.com/yuxu42/oneDNN/pull/5) (K16, N2/32, group4, static M; brgemm declines; independently reviewed). Native/other group sizes and OV integration are not done.|
| `nf4` |Policy|Confirm CPU NF4 removal and align OV tests, or choose LUT support explicitly.|110 historical exceptions. Human plan proposes removal; no NF4 implementation authorized by this increment.|
| `subbyte-odd-kn` |P2|Correct grouped u4/i4 K77,N123 descriptors/repack.|12 exceptions; joint OV-vs-oneDNN root cause unresolved.|
| `impl-name` |Info|Review small-shape heuristics with actual performance evidence, or adapt OV old-IP expectations.|10 cases numerically pass; not10 kernel failures.|
| `fpmath-any-bf16-precision` |Investigation|Clarify strict-f32 decompression and OV fpmath mapping.|`any` permits lower precision; not proof oneDNN violates f32 semantics.|
| `thread-dependent-results` |P2|Deterministic/reduction-order control or documented behavior.|Candidate differs across24/48threads; fixed-thread repeats stable, accuracy accepted against PT.|
| `fp8-zp` |P2|Clarify/optimize FP8 weights plus zp.|FP8 grouped scales work on bf16/AMX; zp explored config reference fallback.|
| `zp-u2-numerics` |Investigation|Independent reference to establish u2-zp mismatch ownership before fixing.|benchdnn3958/4096 mismatch withu2zp; u8zp passes; kernel-vs-reference cause unresolved.|

Additional lower-priority contracts: scalar/odd-N sub-byte zp, runtime-M WOQ, per-token src-scale mask, weight-scale datatype, mismatched scale/zp groups, N-grouped scales and bias datatype reference fallbacks. These are listed fully in RFC#2; not all are exercised by current OV G1.

## Existing tickets from the human-maintained comparison

- MFDNN-15848/15850: floating-source u2/u3; functionality partly present, alignment/fast-path work remains.
- MFDNN-15849/15851: quantized-source u2/u3; optimized path missing.
- MFDNN-15703: FP8 grouped scales implemented for bf16/AMX; other activation/ISA/zp combinations remain distinct.
- MFDNN-15642: s8:u4 prefill performance shape-dependent; no universal slowdown or valid end-to-end mitigation demonstrated.
- MFDNN-15643: asymmetric per-channel u8 ref fallback not reproduced with tested `any` layouts; owner exact workload needed.
- MFDNN-15736: M1 quantized-source comparison to IP must use identical workload; confirmed bf16-source model TPOT is a separate measured result.
- MFDNN-15737: Matmul selects blocked INT4 formats; exact old-IP compatible format/sharing requirement may differ.

These are existing ticket references. No new upstream/JIRA issue was created, no existing ticket was closed, and a fork RFC is not upstream acceptance.

## Acceptance before marking implemented

1. Real code commit with narrow admission and safe fallback; independently check bit-packed tensor bounds.
2. Correctness versus high-precision reference across dtype/scales/zp/post-ops/tails/batches, not just primitive creation.
3. Microbench resource/runtime identities, no concurrent builds during timing; source quantization cost included if used.
4. Relevant OV failed cases; once gating issues addressed, full confirmation. Never revive deprecated IP just to match forced implementation names.
5. Controlled LLM WWB against original PyTorch plus >=5 alternating quiet TPOT invocations before G4a changes to pass.
6. Update each row with published implementation commit/PR and evidence; keep incomplete/unsupported cases explicit.
