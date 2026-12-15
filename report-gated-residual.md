# GatedResidual compressed-projection fix

## Result

Fixed all 8 candidate-only failures from `FAILURES_DETAILED.md` cases 42-49.

- OpenVINO CPU build: PASS (`cmake --build build --target ov_cpu_func_tests -j 8`)
- Exact cases 42-49: 8/8 PASS
- Full GatedResidual functional filter (`*GatedResidual*`): 64/64 PASS
- Full compressed GatedResidual family: 23/23 PASS, including i8/u8/i4/u4 and grouped/scalar zero-points
- No test files changed

## Root cause

GatedResidual created each projection with the deprecated `DnnlFCPrimitive`, so the new oneDNN rejected the compressed inner-product descriptor. Merely selecting matmul was not sufficient: the FC weights remain row-major `[N, K]`, while the oneDNN matmul requires packed `[K, N]` input; the FC-semantic adapter only changed logical dimensions and incorrectly reused row-major bytes. Grouped parameters also needed native matmul `[groups, N]` descriptors and integer zero-points.

## Fix

- Select oneDNN `DnnlMatMulPrimitive` for compressed GatedResidual projections; retain the existing FC path for uncompressed projections to preserve baseline numerics.
- Physically transpose constant compressed weights from `[N, K]` to `[K, N]` before oneDNN packing. The transpose works directly on i8/u8 bytes and i4/u4 nibbles, so weights remain compressed.
- Correct FC-semantic matmul weight-dimension/view handling and avoid redundant descriptor reshapes.
- Normalize scales and zero-points to matmul `[groups, N]` runtime descriptors and materialize zero-points as s32.
- Existing functional checks continue to assert that the GatedResidual runtime node receives the stored compressed element type.

## Verification

The exact filter was generated from cases 42-49 in:

`/mnt/disk1/yxu28/harness/runs/20261209-071219-integrate/spr/g1-final/final2/FAILURES_DETAILED.md`

Commands:

```bash
cmake --build build --target ov_cpu_func_tests -j 8
./bin/intel64/Release/ov_cpu_func_tests --gtest_filter='<colon-joined exact cases 42-49>'
./bin/intel64/Release/ov_cpu_func_tests --gtest_filter='*GatedResidual*'
./bin/intel64/Release/ov_cpu_func_tests --gtest_filter='smoke_GatedResidualCompressed*'
```

Exact cases cover f16/f32 sources, i8/u8 weights, group sizes 0/16/128, scalar zero-points, and DQ-disabled group 128. The full GatedResidual run covers uncompressed regressions, dynamic shapes, write-gate/no-write-gate paths, large and tiled shapes, and compressed i4/u4 variants.

## Changed source files

- `src/plugins/intel_cpu/src/dnnl_postops_composer.cpp`
- `src/plugins/intel_cpu/src/nodes/executors/dnnl/dnnl_matmul_primitive.cpp`
- `src/plugins/intel_cpu/src/nodes/executors/dnnl/dnnl_gated_residual_executor.cpp`
- `src/plugins/intel_cpu/src/nodes/executors/dnnl/dnnl_gated_residual_executor.hpp`

No test changes were made.
