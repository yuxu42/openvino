# Gather/MoE compressed-weight output parity

Tree/task: `tree-bf16c4b15aaf1a86` / `full-func`
Candidate: `ov-master-clean` at `7c149289b66c91b04b089a98c1f4f8583b1399c1`

## Root cause

The remaining failures originated in the regular compressed FullyConnected router MatMul, before GatherMatmul.

The matmul migration used a source-weight descriptor whose FC stride interpretation differed from the optimized CPU weight memory, and quantization parameters used `weightsNonTransposed` to decide their physical layout. In the failing router path the values still arrive as OV `[N, groups]`; they must always be packed as oneDNN matmul `[groups, N]` independently of the FC weight representation. This caused valid matmul attributes (`mask=3`, `groups={16,1}`) to receive the wrong row/column association.

GatherMatmul itself was not changed.

## Fix

OV-only changes:

- Restore the FC source-weight view semantics in `DnnlMatMulPrimitive::makeTransposedWeightDescriptor`, mapping `[N, K]` FC storage to matmul's `[K, N]` view correctly for both ordinary and fused-transpose paths.
- Prepack decompression scales and zero points from OV `[N, groups]` into the oneDNN matmul `[groups, N]` ordering independently of `weightsNonTransposed`.
- Preserve matmul and the existing grouped f32 scales / s32 zero-point attrs.

## Verification

Build:

- `cmake --build build --target ov_cpu_func_tests -j 16` — passed.

Exact residual failures from `rerun-after-fixes.json`:

- `smoke_MoeCompressedWeights_long_sequences` / bf16 / u8 — passed.
- `smoke_MoeCompressedWeights_long_sequences` / bf16 / i8 — passed.
- `smoke_MoeCompressedWeights_uneven_routing` / f32 / u8 — passed.
- Exact combined rerun: **3 tests passed**.

Regression coverage:

- `smoke_GatedResidualCompressed*` — **23 tests passed**.

Output parity / primitive evidence:

- The uneven-routing test passes the reference comparison with no mismatches.
- `ONEDNN_VERBOSE` confirms the router still dispatches oneDNN matmul:
  - `matmul,brg_matmul:avx512_core`
  - `wei:u8:ap:blocked:BA16a64b`
  - `attr-scales:wei:3:f32:16x1`
  - `attr-zero-points:wei:3:s32:16x1`
  - problem `48x128:128x16`.

No tolerance or test definitions were changed.
