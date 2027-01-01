# r1 test results (translated PTX on RX 6800 vs nvcc on A10G)

Generated 2026-11-17 18:42 by tools/xvrun.py.

Status legend: IDENTICAL = same bytes; EQUIV = only NaN payloads differ; ULP = within tolerance policy `ulp` (max ulp shown); DIFF = not equal; n/a = not available.


## Summary: translated (RX 6800) vs nvcc-compiled (A10G)

| test | kernel | buffers | identical | NaN-payload-only | within ulp policy | different | CPU model |
|---|---|---|---|---|---|---|---|
| fp_ops | `fp_ops` | 26 | 26 | 0 | 0 | 0  | n/a |
| fp_ops_ftz | `fp_ops` | 26 | 25 | 1 | 0 | 0  | n/a |
| fp_ops_fast | `fp_ops` | 26 | 25 | 1 | 0 | 0  | n/a |
| fp64_ops | `fp64_ops` | 9 | 9 | 0 | 0 | 0  | n/a |
| vadd | `vadd` | 1 | 1 | 0 | 0 | 0  | all identical |

## fp_ops

kernel `fp_ops`, source `fpops.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_add_nc_u32_e64 v_and_or_b32 v_ashrrev_i64 v_cmp_eq_u32_sdwa v_cmp_eq_u64_e64 v_cmp_gt_i64_e64 v_cmp_gt_u32_sdwa v_cmp_gt_u64_e32 v_cmp_lg_f32_e32 v_cmp_lg_f32_e64 v_cmp_lt_i64_e64 v_cmp_lt_u32_e32 v_cmp_lt_u64_e32 v_cmp_neq_f32_e64 v_cmp_neq_f64_e32 v_cmp_ne_u32_e64 v_cmp_ne_u64_e64 v_cmp_nlt_f32_e64 v_cmp_o_f32_e64 v_lshl_or_b32 v_max_f32_e64 v_max_u32_e32 v_min3_u32 v_mul_hi_u32_u24_e32

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| o_add | f32 | exact | IDENTICAL | EQUIV (only NaN payloads differ) | EQUIV (only NaN payloads differ) | n/a |
| o_mul | f32 | exact | IDENTICAL | EQUIV (only NaN payloads differ) | EQUIV (only NaN payloads differ) | n/a |
| o_fma | f32 | exact | IDENTICAL | EQUIV (only NaN payloads differ) | EQUIV (only NaN payloads differ) | n/a |
| o_div | f32 | exact | IDENTICAL | EQUIV (only NaN payloads differ) | EQUIV (only NaN payloads differ) | n/a |
| o_sqrt | f32 | exact | IDENTICAL | EQUIV (only NaN payloads differ) | EQUIV (only NaN payloads differ) | n/a |
| o_rcp | f32 | exact | IDENTICAL | EQUIV (only NaN payloads differ) | EQUIV (only NaN payloads differ) | n/a |
| o_rsqrt | f32 | ulp | IDENTICAL | ULP (451/4096 differ, max 1 ulp at [6], max abs err 2.25e+15) | ULP (451/4096 differ, max 1 ulp at [6], max abs err 2.25e+15) | n/a |
| o_exp | f32 | ulp | IDENTICAL | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | n/a |
| o_log | f32 | ulp | IDENTICAL | ULP (848/4096 differ, max 19 ulp at [985], max abs err 7.63e-06) | ULP (848/4096 differ, max 19 ulp at [985], max abs err 7.63e-06) | n/a |
| o_sin | f32 | ulp | IDENTICAL | ULP (3125/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | ULP (3125/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | n/a |
| o_cos | f32 | ulp | IDENTICAL | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | n/a |
| o_exp2 | f32 | ulp | IDENTICAL | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | n/a |
| o_minmax | f32 | exact | IDENTICAL | EQUIV (only NaN payloads differ) | EQUIV (only NaN payloads differ) | n/a |
| o_round | f32 | exact | IDENTICAL | DIFF (32/4096 differ, max 2147483648 ulp at [15], max abs err 0) | DIFF (32/4096 differ, max 2147483648 ulp at [15], max abs err 0) | n/a |
| o_f2i | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_i2f | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_cvtd | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_dr0 | f32 | exact | IDENTICAL | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr1 | f32 | exact | IDENTICAL | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr2 | f32 | exact | IDENTICAL | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 24.8) | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 24.8) | n/a |
| o_dr3 | f32 | exact | IDENTICAL | DIFF (3840/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3840/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr4 | f32 | exact | IDENTICAL | DIFF (4032/4096 differ, max inf ulp at [103], max abs err 96.9) | DIFF (4032/4096 differ, max inf ulp at [103], max abs err 96.9) | n/a |
| o_dr5 | f32 | exact | IDENTICAL | DIFF (4000/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (4000/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr6 | f32 | exact | IDENTICAL | DIFF (4064/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (4064/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr7 | f32 | exact | IDENTICAL | DIFF (4000/4096 differ, max inf ulp at [95], max abs err 257) | DIFF (4000/4096 differ, max inf ulp at [95], max abs err 257) | n/a |
| o_cmp | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## fp_ops_ftz

kernel `fp_ops`, source `fpops.cu`, nvcc flags `-ftz=true`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_add_nc_u32_e64 v_and_or_b32 v_ashrrev_i64 v_cmp_eq_u32_sdwa v_cmp_eq_u64_e64 v_cmp_gt_f64_e32 v_cmp_gt_i64_e64 v_cmp_gt_u32_sdwa v_cmp_lg_f32_e64 v_cmp_lt_i64_e64 v_cmp_lt_u32_e32 v_cmp_neq_f32_e64 v_cmp_neq_f64_e64 v_cmp_ne_u32_e64 v_cmp_ne_u64_e64 v_cmp_ngt_f32_e32 v_cmp_nlt_f32_e64 v_cmp_o_f32_e64 v_lshl_or_b32 v_max_f32_e64 v_min3_u32 v_mul_hi_u32_u24_e32

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| o_add | f32 | exact | IDENTICAL | DIFF (160/4096 differ, max 16777214 ulp at [39], max abs err 2.35e-38) | DIFF (160/4096 differ, max 16777214 ulp at [39], max abs err 2.35e-38) | n/a |
| o_mul | f32 | exact | IDENTICAL | DIFF (32/4096 differ, max 71362 ulp at [119], max abs err 1e-40) | DIFF (32/4096 differ, max 71362 ulp at [119], max abs err 1e-40) | n/a |
| o_fma | f32 | exact | IDENTICAL | DIFF (160/4096 differ, max 2155872255 ulp at [55], max abs err 1.18e-38) | DIFF (160/4096 differ, max 2155872255 ulp at [55], max abs err 1.18e-38) | n/a |
| o_div | f32 | exact | IDENTICAL | DIFF (160/4096 differ, max inf ulp at [23], max abs err 0) | DIFF (160/4096 differ, max inf ulp at [23], max abs err 0) | n/a |
| o_sqrt | f32 | exact | IDENTICAL | DIFF (160/4096 differ, max inf ulp at [31], max abs err 1.08e-19) | DIFF (160/4096 differ, max inf ulp at [31], max abs err 1.08e-19) | n/a |
| o_rcp | f32 | exact | IDENTICAL | DIFF (128/4096 differ, max 16777215 ulp at [39], max abs err 2.94e-39) | DIFF (128/4096 differ, max 16777215 ulp at [39], max abs err 2.94e-39) | n/a |
| o_rsqrt | f32 | ulp | IDENTICAL | ULP (547/4096 differ, max inf ulp at [31], max abs err 1.19e-07) | ULP (547/4096 differ, max inf ulp at [31], max abs err 1.19e-07) | n/a |
| o_exp | f32 | ulp | IDENTICAL | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | n/a |
| o_log | f32 | ulp | IDENTICAL | ULP (976/4096 differ, max inf ulp at [31], max abs err 7.63e-06) | ULP (976/4096 differ, max inf ulp at [31], max abs err 7.63e-06) | n/a |
| o_sin | f32 | ulp | IDENTICAL | ULP (3125/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | ULP (3125/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | n/a |
| o_cos | f32 | ulp | IDENTICAL | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | n/a |
| o_exp2 | f32 | ulp | IDENTICAL | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | n/a |
| o_minmax | f32 | exact | IDENTICAL | DIFF (160/4096 differ, max 2168455166 ulp at [55], max abs err 5.88e-38) | DIFF (160/4096 differ, max 2168455166 ulp at [55], max abs err 5.88e-38) | n/a |
| o_round | f32 | exact | IDENTICAL | DIFF (192/4096 differ, max 3212836864 ulp at [31], max abs err 2) | DIFF (192/4096 differ, max 3212836864 ulp at [31], max abs err 2) | n/a |
| o_f2i | i32 | exact | IDENTICAL | DIFF (160/4096 elements differ, first at [23]: 1 vs 0) | DIFF (160/4096 elements differ, first at [23]: 1 vs 0) | n/a |
| o_i2f | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_cvtd | f64 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max 13263100901532368896 ulp at [55], max abs err 1.18e-38) | DIFF (160/4096 differ, max 13263100901532368896 ulp at [55], max abs err 1.18e-38) | n/a |
| o_dr0 | f32 | exact | IDENTICAL | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr1 | f32 | exact | IDENTICAL | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr2 | f32 | exact | IDENTICAL | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 24.8) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 24.8) | n/a |
| o_dr3 | f32 | exact | IDENTICAL | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr4 | f32 | exact | IDENTICAL | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 96.9) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 96.9) | n/a |
| o_dr5 | f32 | exact | IDENTICAL | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr6 | f32 | exact | IDENTICAL | DIFF (3968/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr7 | f32 | exact | IDENTICAL | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 257) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 257) | n/a |
| o_cmp | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## fp_ops_fast

kernel `fp_ops`, source `fpops.cu`, nvcc flags `-use_fast_math`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_add_nc_u32_e64 v_and_or_b32 v_ashrrev_i64 v_cmp_eq_u32_sdwa v_cmp_eq_u64_e64 v_cmp_gt_f64_e32 v_cmp_gt_i64_e64 v_cmp_gt_u32_sdwa v_cmp_lg_f32_e64 v_cmp_lt_i64_e64 v_cmp_neq_f32_e64 v_cmp_neq_f64_e64 v_cmp_ne_u32_e64 v_cmp_ne_u64_e64 v_cmp_ngt_f32_e32 v_cmp_nlt_f32_e64 v_cmp_o_f32_e64 v_lshl_or_b32 v_max_f32_e64 v_min3_u32 v_mul_hi_u32_u24_e32

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| o_add | f32 | exact | IDENTICAL | DIFF (160/4096 differ, max 16777214 ulp at [39], max abs err 2.35e-38) | DIFF (160/4096 differ, max 16777214 ulp at [39], max abs err 2.35e-38) | n/a |
| o_mul | f32 | exact | IDENTICAL | DIFF (32/4096 differ, max 71362 ulp at [119], max abs err 1e-40) | DIFF (32/4096 differ, max 71362 ulp at [119], max abs err 1e-40) | n/a |
| o_fma | f32 | exact | IDENTICAL | DIFF (160/4096 differ, max 2155872255 ulp at [55], max abs err 1.18e-38) | DIFF (160/4096 differ, max 2155872255 ulp at [55], max abs err 1.18e-38) | n/a |
| o_div | f32 | ulp | IDENTICAL | ULP (1231/4096 differ, max inf ulp at [23], max abs err 1) | ULP (1231/4096 differ, max inf ulp at [23], max abs err 1) | n/a |
| o_sqrt | f32 | ulp | IDENTICAL | ULP (484/4096 differ, max inf ulp at [31], max abs err 4.77e-07) | ULP (484/4096 differ, max inf ulp at [31], max abs err 4.77e-07) | n/a |
| o_rcp | f32 | ulp | IDENTICAL | ULP (601/4096 differ, max 16777215 ulp at [39], max abs err 1.91e-06) | ULP (601/4096 differ, max 16777215 ulp at [39], max abs err 1.91e-06) | n/a |
| o_rsqrt | f32 | ulp | IDENTICAL | ULP (547/4096 differ, max inf ulp at [31], max abs err 1.19e-07) | ULP (547/4096 differ, max inf ulp at [31], max abs err 1.19e-07) | n/a |
| o_exp | f32 | ulp | IDENTICAL | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | n/a |
| o_log | f32 | ulp | IDENTICAL | ULP (976/4096 differ, max inf ulp at [31], max abs err 7.63e-06) | ULP (976/4096 differ, max inf ulp at [31], max abs err 7.63e-06) | n/a |
| o_sin | f32 | ulp | IDENTICAL | ULP (3125/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | ULP (3125/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | n/a |
| o_cos | f32 | ulp | IDENTICAL | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | n/a |
| o_exp2 | f32 | ulp | IDENTICAL | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | n/a |
| o_minmax | f32 | exact | IDENTICAL | DIFF (160/4096 differ, max 2168455166 ulp at [55], max abs err 5.88e-38) | DIFF (160/4096 differ, max 2168455166 ulp at [55], max abs err 5.88e-38) | n/a |
| o_round | f32 | exact | IDENTICAL | DIFF (192/4096 differ, max 3212836864 ulp at [31], max abs err 2) | DIFF (192/4096 differ, max 3212836864 ulp at [31], max abs err 2) | n/a |
| o_f2i | i32 | exact | IDENTICAL | DIFF (160/4096 elements differ, first at [23]: 1 vs 0) | DIFF (160/4096 elements differ, first at [23]: 1 vs 0) | n/a |
| o_i2f | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_cvtd | f64 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max 13263100901532368896 ulp at [55], max abs err 1.18e-38) | DIFF (160/4096 differ, max 13263100901532368896 ulp at [55], max abs err 1.18e-38) | n/a |
| o_dr0 | f32 | exact | IDENTICAL | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr1 | f32 | exact | IDENTICAL | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr2 | f32 | exact | IDENTICAL | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 24.8) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 24.8) | n/a |
| o_dr3 | f32 | exact | IDENTICAL | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr4 | f32 | exact | IDENTICAL | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 96.9) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 96.9) | n/a |
| o_dr5 | f32 | exact | IDENTICAL | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr6 | f32 | exact | IDENTICAL | DIFF (3968/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr7 | f32 | exact | IDENTICAL | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 257) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 257) | n/a |
| o_cmp | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## fp64_ops

kernel `fp64_ops`, source `fp64.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_cmp_ge_f64_e32 v_cmp_le_f64_e32 v_cmp_nle_f64_e32 v_cmp_nlt_f64_e32 v_cmp_o_f64_e64 v_cmp_u_f64_e32

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| o_arith | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_div | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_sqrt | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_rcp | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_fma | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_cvt | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_f32 | f32 | exact | IDENTICAL | EQUIV (only NaN payloads differ) | EQUIV (only NaN payloads differ) | n/a |
| o_misc | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_cmp | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## vadd

kernel `vadd`, source `vadd.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| c | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
