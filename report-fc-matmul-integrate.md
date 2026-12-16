# FullyConnected -> oneDNN matmul: integration report (AMX host, default config)

Input: 1061 failing G1 names (`still1.txt`). Result: **529 pass now, 532 remain** (`still2.txt`; all 532 pass on the baseline binary).
Machine-readable gap log: `/mnt/disk1/yxu28/harness/runs/20261209-071219-integrate/spr/g1-default/known_matmul_gaps.tsv`.

Note: the 118 "not run" names were an artifact of `rerun.py` (names containing `-` or `:` break `--gtest_filter`); all 1061 names exist in the binary and were run with a fixed runner.

## Integrated (oneDNN matmul supports it)
| family | how | commit |
|---|---|---|
| u4/i4/f4e2m1(mxfp4)/u2/u3/fp8 compressed FC weights (`basic`, `amx_u2/u3`, `mxfp4`, `u3_symmetric_zp`, dyn-quant u3/u2 aligned shapes, `sym`/`corner_cases` aligned) | `FullyConnected::getSupportedCompressedWeightsTypes()` returns the matmul-capable set on x64; `DnnlMatMulPrimitive::useWeightsDecompressionImpl` + `dnnlMatMulSupportedPrecision` + `dnnlMatMulTypeMapping` accept f4e2m1/u2/u3 (f32 weights md was created before -> "unsupported attribute"); `fpmath any, apply_to_int` is then set | 16b33e57 |
| u2/u3 zero points / scales | `prepackDecompressionParams` unpacks u2/u3 params to u8 first (oneDNN rejects u3/u2 md with strides not a multiple of 8/4: "could not construct a memory descriptor") | ad2b1a52 |
| MoE (GatherMatmul) u3/u2 | `set_fpmath_mode(any, apply_to_int)` was only set for s8/u8/s4/u4; bit-level [G,N,K]->[G,K,N] repack and u2/u3 zp reading (memcpy of element_size crashed) | daf87337 |
| graceful fallback instead of throw at compile time | FC: group_size not multiple of 16 (and != IC), u3 N%8, u2 N%4 -> weights stay decompressed in the graph (numerics pass, test expectation "compressed type kept" fails = gap); GroupedMatMul: u3/u2/u4/i4 misaligned -> same | 16b33e57, (grouped) see git log |

## Gaps (oneDNN matmul cannot do it; recorded in the tsv with verbose reason + reproducer)
| gap_id | tests | oneDNN reason |
|---|---|---|
| u3u2-n-align | 314 | brgemm_matmul_utils.cpp:737/:2770 unsupported format tag; u3 needs N%8, u2 N%4 (K16xN2, N4, N90, N123) |
| nf4 | 110 | matmul.cpp:481 unsupported attribute (no nf4 in matmul) |
| group-lt16 | 86 | matmul.cpp:593 scales K-group must be multiple of 16 (K16 g4) |
| subbyte-odd-kn | 12 | u4/i4 GroupedMatMul K=77,N=123: concrete odd-stride 'ba' md rejected by matmul_desc_init for M!=1 primitives; wtag any gives wrong numerics (needs triage oneDNN vs OV repack) |
| impl-name | 10 | FC_2D_Brgemm 6 (f32 M=1 -> gemm:jit:f32), FC_2D_I8 2 (small-shape fallback brgemm_matmul_utils.cpp:3158 -> jit_gemm_I8), NoDecompressionImpl 2 (GroupedMatMul N=1 -> brgemm_avx2_f32) |

Impl-name tests are numerically fine; the decision to update expectations is left to the owner.
