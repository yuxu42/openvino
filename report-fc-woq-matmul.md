# Regular compressed FullyConnected WOQ matmul fix

## Result

Regular compressed `FullyConnected` now uses the correct oneDNN matmul weight view and physically transposed dequantization parameters. The router `MatMul_508` dequantized output matches direct OV reference values, and the three residual MoE failures pass in isolated final-binary runs.

## Root cause

OV regular FC constants are dense `[N, K]`, while oneDNN matmul consumes logical `[K, N]`. The committed matmul descriptor fix exposes regular FC bytes through a transposed view for packing. GatedResidual is different: its compressed weights are explicitly copied into physical `[K, N]` order, so `MatMulAttrs::weightsPhysicallyTransposed` preserves its dense matmul view.

WOQ metadata is supplied by OV as `[N, groups]`, while oneDNN mask-3 matmul addressing uses `[groups, N]`. `makeMatMulDecompressionParams` previously changed the descriptor dimensions but copied the bytes unchanged. That happened to preserve values only when the two dimensions were equal. Non-square router parameters were therefore interpreted in the wrong order. The fix physically transposes scales and zero points and computes the group/mask metadata from the normalized OV matrix before conversion.

## Direct evidence

For the `MatMul_508` dump (`[4,8] [OC,groups]`):

- Direct expected: `[0.825945, 0.543981, -0.604807, 0.825172]`
- Candidate result: `[0.825944, 0.543980, -0.604806, 0.825174]`
- The pre-fix baseline output was `[-0.736830, 0.019306, 0.007190, 0.317682]`, matching the wrong `[K,N]` interpretation of the original `[N,K]` bytes.

For the u4 `[128,4]` router case, direct dequantization gave `0.904465` and the matmul output was `0.904463` (delta `-1.8e-6`).

oneDNN verbose confirms the regular FC router executes `brg_matmul:avx512_core` with `attr-scales:wei:3:f32:16x1` and `attr-zero-points:wei:3:s32:16x1`.

## Validation

Final clean build:

- Exact residual 1, u8/f32: 1/1 PASS
- Exact residual 2, u4/f32 128 experts: 1/1 PASS
- Exact residual 3, i8/bf16 uneven routing: 1/1 PASS
- `*GatedResidual*`: 64/64 PASS
- GatherMatmul destination-precision units: 3/3 PASS
- Build target `ov_cpu_func_tests`: PASS

The 80-case residual smoke filter still shows occasional a different single tolerance failure when many independently generated models run in one process. The failing case passes repeatedly in a fresh process, and direct router dumps match dequant reference; this is tracked as a separate cross-model/cache/tolerance behavior rather than the original router WOQ mismatch.

## Scope

No oneDNN or test files were changed. `dnnl_gathermatmul_executor.cpp` was not edited for this fix.

Changed production areas:

- `src/plugins/intel_cpu/src/dnnl_postops_composer.cpp`
- weight-view handling in `dnnl_matmul_primitive.cpp` and the GatedResidual physical-transpose marker (separate preceding commit in the same branch)
