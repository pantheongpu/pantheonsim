# r1 test results (translated PTX on RX 6800 vs nvcc on A10G)

Generated 2026-11-17 16:54 by tools/xvrun.py.

Status legend: IDENTICAL = same bytes; EQUIV = only NaN payloads differ; ULP = within tolerance policy `ulp` (max ulp shown); DIFF = not equal; n/a = not available.


## Summary: translated (RX 6800) vs nvcc-compiled (A10G)

| test | kernel | buffers | identical | NaN-payload-only | within ulp policy | different | CPU model |
|---|---|---|---|---|---|---|---|
| vadd | `vadd` | 1 | 1 | 0 | 0 | 0  | all identical |
| gemm_k | `gemm_k` | 1 | 1 | 0 | 0 | 0  | n/a |
| jacobi2d | `jacobi2d` | 1 | 1 | 0 | 0 | 0  | n/a |
| reduce256 | `reduce256` | 1 | 1 | 0 | 0 | 0  | n/a |
| scan_blk | `scan_blk` | 1 | 1 | 0 | 0 | 0  | n/a |
| atom_int | `atom_int` | 3 | 3 | 0 | 0 | 0  | all identical |
| atom_exch | `atom_exch` | 0 (+ invariant) | 0 | 0 | 0 | 0  | invariant PASS |
| atom_wide | `atom_wide` | 3 (+ invariant) | 3 | 0 | 0 | 0  | all identical, invariant PASS |
| vec_ldst | `vec_ldst` | 3 | 3 | 0 | 0 | 0  | all identical |
| local_arr | `local_arr` | 1 | 1 | 0 | 0 | 0  | all identical |
| local_big | `local_big` | 1 | 1 | 0 | 0 | 0  | all identical |
| call_fn | `call_fn` | 3 | 3 | 0 | 0 | 0  | all identical |
| const_mem | `const_mem` | 3 | 3 | 0 | 0 | 0  | all identical |
| generic_ptr | `generic_ptr` | 1 | 1 | 0 | 0 | 0  | all identical |
| dyn_small | `dyn_small` | 3 | 3 | 0 | 0 | 0  | all identical |
| int_ops | `int_ops` | 4 | 4 | 0 | 0 | 0  | n/a |
| carry_chain | `carry_chain` | 1 | 1 | 0 | 0 | 0  | n/a |
| bitfield | `bitfield` | 1 | 1 | 0 | 0 | 0  | n/a |
| cache_ops | `cache_ops` | 2 | 2 | 0 | 0 | 0  | n/a |
| fp_ops | `fp_ops` | 26 | 4 | 16 | 6 | 0  | n/a |
| fp_ops_ftz | `fp_ops` | 26 | 3 | 17 | 6 | 0  | n/a |
| fp_ops_fast | `fp_ops` | 26 | 3 | 14 | 9 | 0  | n/a |
| fp64_ops | `fp64_ops` | 9 | 8 | 1 | 0 | 0  | n/a |

## vadd

kernel `vadd`, source `vadd.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| c | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |

## gemm_k

kernel `gemm_k`, source `bench.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: s_ashr_i32 s_cmp_eq_u32

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| C | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## jacobi2d

kernel `jacobi2d`, source `bench.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| B | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## reduce256

kernel `reduce256`, source `bench.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: s_cmp_gt_u32 v_add_lshl_u32

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| out | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## scan_blk

kernel `scan_blk`, source `bench.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_cmpx_le_i32_e64

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| out | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## atom_int

kernel `atom_int`, source `atomics.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_cmp_gt_u32_e64 v_max_u32_e32

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| acc | u32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| sacc | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| hist | u32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |

## atom_exch

kernel `atom_exch`, source `atomics.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| slot | u32 | invariant | see below | | | |
| sumold | u32 | invariant | see below | | | |
- invariant on nv output: PASS (slot+sum(old) = 2038441389, expected 2038441389; slot in input set: True)
- invariant on xlat output: PASS (slot+sum(old) = 2038441389, expected 2038441389; slot in input set: True)
- invariant on native output: PASS (slot+sum(old) = 2038441389, expected 2038441389; slot in input set: True)

## atom_wide

kernel `atom_wide`, source `atomics.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_cmp_ge_u64_e32 v_cmp_lt_u64_e32

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| a64 | u64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| af | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| ad | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| aex | f32 | invariant | see below | | | |
- invariant on nv output: PASS (aex[0]+aex[1] = 2105091.0, expected 2105091.0)
- invariant on xlat output: PASS (aex[0]+aex[1] = 2105091.0, expected 2105091.0)
- invariant on native output: PASS (aex[0]+aex[1] = 2105091.0, expected 2105091.0)

## vec_ldst

kernel `vec_ldst`, source `memory.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| out4 | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| out2 | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| outi4 | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |

## local_arr

kernel `local_arr`, source `memory.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_mad_u32_u24

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| out | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |

## local_big

kernel `local_big`, source `memory.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| out | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |

## call_fn

kernel `call_fn`, source `memory.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| oi | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| of | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| ow | u64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |

## const_mem

kernel `const_mem`, source `memory.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| o1 | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| o2 | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| sym_d_counter | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |

## generic_ptr

kernel `generic_ptr`, source `memory.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| out | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |

## dyn_small

kernel `dyn_small`, source `memory.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| ob8 | u8 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| os16 | i16 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
| o32 | u32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |

## int_ops

kernel `int_ops`, source `intops.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_cmp_lt_u64_e32 v_cmp_ne_u32_e64 v_cmpx_ne_u64_e32

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| o1 | u32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o2 | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o3 | u64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o4 | u32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## carry_chain

kernel `carry_chain`, source `asmops.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| out | u32 | exact | IDENTICAL | DIFF (12288/12288 elements differ, first at [0]: 3452816845 vs 1462497088) | DIFF (12288/12288 elements differ, first at [0]: 3452816845 vs 1462497088) | n/a |

## bitfield

kernel `bitfield`, source `asmops.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_cmp_lt_u32_e32 v_cmp_ne_u32_e64 v_lshl_or_b32 v_lshlrev_b32_e64 v_not_b32_e32

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| out | u32 | exact | IDENTICAL | DIFF (5120/5120 elements differ, first at [0]: 3452816845 vs 58562976) | DIFF (5120/5120 elements differ, first at [0]: 3452816845 vs 58562976) | n/a |

## cache_ops

kernel `cache_ops`, source `asmops.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| out | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| flag | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## fp_ops

kernel `fp_ops`, source `fpops.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_cmp_le_f32_e64 v_cmp_lg_f32_e64 v_cmp_neq_f32_e64 v_cmp_neq_f64_e32 v_cmp_ne_u32_e64 v_cmp_nlt_f32_e64 v_cmp_o_f32_e64 v_max_f32_e64

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| o_add | f32 | exact | EQUIV (only NaN payloads differ) | IDENTICAL | EQUIV (only NaN payloads differ) | n/a |
| o_mul | f32 | exact | EQUIV (only NaN payloads differ) | IDENTICAL | EQUIV (only NaN payloads differ) | n/a |
| o_fma | f32 | exact | EQUIV (only NaN payloads differ) | IDENTICAL | EQUIV (only NaN payloads differ) | n/a |
| o_div | f32 | exact | EQUIV (only NaN payloads differ) | IDENTICAL | EQUIV (only NaN payloads differ) | n/a |
| o_sqrt | f32 | exact | EQUIV (only NaN payloads differ) | IDENTICAL | EQUIV (only NaN payloads differ) | n/a |
| o_rcp | f32 | exact | EQUIV (only NaN payloads differ) | IDENTICAL | EQUIV (only NaN payloads differ) | n/a |
| o_rsqrt | f32 | ulp | ULP (547/4096 differ, max inf ulp at [31], max abs err 1.19e-07) | ULP (160/4096 differ, max inf ulp at [31], max abs err 0) | ULP (451/4096 differ, max 1 ulp at [6], max abs err 2.25e+15) | n/a |
| o_exp | f32 | ulp | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | IDENTICAL | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | n/a |
| o_log | f32 | ulp | ULP (492/4096 differ, max inf ulp at [31], max abs err 7.63e-06) | ULP (828/4096 differ, max inf ulp at [31], max abs err 7.63e-06) | ULP (848/4096 differ, max 19 ulp at [985], max abs err 7.63e-06) | n/a |
| o_sin | f32 | ulp | ULP (3125/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | IDENTICAL | ULP (3125/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | n/a |
| o_cos | f32 | ulp | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | IDENTICAL | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | n/a |
| o_exp2 | f32 | ulp | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | IDENTICAL | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | n/a |
| o_minmax | f32 | exact | EQUIV (only NaN payloads differ) | IDENTICAL | EQUIV (only NaN payloads differ) | n/a |
| o_round | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (32/4096 differ, max 2147483648 ulp at [15], max abs err 0) | DIFF (32/4096 differ, max 2147483648 ulp at [15], max abs err 0) | n/a |
| o_f2i | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_i2f | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_cvtd | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_dr0 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr1 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr2 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 24.8) | DIFF (4064/4096 differ, max inf ulp at [103], max abs err 24.8) | n/a |
| o_dr3 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3840/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3840/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr4 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (4032/4096 differ, max inf ulp at [103], max abs err 96.9) | DIFF (4032/4096 differ, max inf ulp at [103], max abs err 96.9) | n/a |
| o_dr5 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (4000/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (4000/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr6 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (4064/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (4064/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr7 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (4000/4096 differ, max inf ulp at [95], max abs err 257) | DIFF (4000/4096 differ, max inf ulp at [95], max abs err 257) | n/a |
| o_cmp | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## fp_ops_ftz

kernel `fp_ops`, source `fpops.cu`, nvcc flags `-ftz=true`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_cmp_gt_f64_e32 v_cmp_le_f32_e64 v_cmp_lg_f32_e64 v_cmp_neq_f32_e64 v_cmp_neq_f64_e64 v_cmp_ne_u32_e64 v_cmp_nlt_f32_e64 v_cmp_o_f32_e64 v_max_f32_e64

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| o_add | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max 16777214 ulp at [39], max abs err 2.35e-38) | DIFF (160/4096 differ, max 16777214 ulp at [39], max abs err 2.35e-38) | n/a |
| o_mul | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (32/4096 differ, max 71362 ulp at [119], max abs err 1e-40) | DIFF (32/4096 differ, max 71362 ulp at [119], max abs err 1e-40) | n/a |
| o_fma | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max 2155872255 ulp at [55], max abs err 1.18e-38) | DIFF (160/4096 differ, max 2155872255 ulp at [55], max abs err 1.18e-38) | n/a |
| o_div | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max inf ulp at [23], max abs err 0) | DIFF (160/4096 differ, max inf ulp at [23], max abs err 0) | n/a |
| o_sqrt | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max inf ulp at [31], max abs err 1.08e-19) | DIFF (160/4096 differ, max inf ulp at [31], max abs err 1.08e-19) | n/a |
| o_rcp | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (128/4096 differ, max 16777215 ulp at [39], max abs err 2.94e-39) | DIFF (128/4096 differ, max 16777215 ulp at [39], max abs err 2.94e-39) | n/a |
| o_rsqrt | f32 | ulp | ULP (387/4096 differ, max 1 ulp at [6], max abs err 1.19e-07) | ULP (160/4096 differ, max inf ulp at [31], max abs err 0) | ULP (547/4096 differ, max inf ulp at [31], max abs err 1.19e-07) | n/a |
| o_exp | f32 | ulp | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | IDENTICAL | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | n/a |
| o_log | f32 | ulp | ULP (332/4096 differ, max 18 ulp at [985], max abs err 7.63e-06) | ULP (828/4096 differ, max inf ulp at [31], max abs err 7.63e-06) | ULP (976/4096 differ, max inf ulp at [31], max abs err 7.63e-06) | n/a |
| o_sin | f32 | ulp | ULP (2997/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | ULP (128/4096 differ, max 838861 ulp at [39], max abs err 1.18e-39) | ULP (3125/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | n/a |
| o_cos | f32 | ulp | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | IDENTICAL | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | n/a |
| o_exp2 | f32 | ulp | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | IDENTICAL | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | n/a |
| o_minmax | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max 2168455166 ulp at [55], max abs err 5.88e-38) | DIFF (160/4096 differ, max 2168455166 ulp at [55], max abs err 5.88e-38) | n/a |
| o_round | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (192/4096 differ, max 3212836864 ulp at [31], max abs err 2) | DIFF (192/4096 differ, max 3212836864 ulp at [31], max abs err 2) | n/a |
| o_f2i | i32 | exact | IDENTICAL | DIFF (160/4096 elements differ, first at [23]: 1 vs 0) | DIFF (160/4096 elements differ, first at [23]: 1 vs 0) | n/a |
| o_i2f | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_cvtd | f64 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max 13263100901532368896 ulp at [55], max abs err 1.18e-38) | DIFF (160/4096 differ, max 13263100901532368896 ulp at [55], max abs err 1.18e-38) | n/a |
| o_dr0 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr1 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr2 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 24.8) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 24.8) | n/a |
| o_dr3 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr4 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 96.9) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 96.9) | n/a |
| o_dr5 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr6 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3968/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr7 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 257) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 257) | n/a |
| o_cmp | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## fp_ops_fast

kernel `fp_ops`, source `fpops.cu`, nvcc flags `-use_fast_math`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_cmp_gt_f64_e32 v_cmp_le_f32_e64 v_cmp_lg_f32_e64 v_cmp_neq_f32_e64 v_cmp_neq_f64_e64 v_cmp_ne_u32_e64 v_cmp_nlt_f32_e64 v_cmp_o_f32_e64 v_max_f32_e64

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| o_add | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max 16777214 ulp at [39], max abs err 2.35e-38) | DIFF (160/4096 differ, max 16777214 ulp at [39], max abs err 2.35e-38) | n/a |
| o_mul | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (32/4096 differ, max 71362 ulp at [119], max abs err 1e-40) | DIFF (32/4096 differ, max 71362 ulp at [119], max abs err 1e-40) | n/a |
| o_fma | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max 2155872255 ulp at [55], max abs err 1.18e-38) | DIFF (160/4096 differ, max 2155872255 ulp at [55], max abs err 1.18e-38) | n/a |
| o_div | f32 | ulp | ULP (1071/4096 differ, max 1065353216 ulp at [63], max abs err 1) | ULP (160/4096 differ, max inf ulp at [23], max abs err 0) | ULP (1231/4096 differ, max inf ulp at [23], max abs err 1) | n/a |
| o_sqrt | f32 | ulp | ULP (224/4096 differ, max 1 ulp at [5], max abs err 4.77e-07) | ULP (470/4096 differ, max inf ulp at [31], max abs err 4.77e-07) | ULP (484/4096 differ, max inf ulp at [31], max abs err 4.77e-07) | n/a |
| o_rcp | f32 | ulp | ULP (709/4096 differ, max 1 ulp at [6], max abs err 1.91e-06) | ULP (562/4096 differ, max 16777215 ulp at [39], max abs err 1.91e-06) | ULP (601/4096 differ, max 16777215 ulp at [39], max abs err 1.91e-06) | n/a |
| o_rsqrt | f32 | ulp | ULP (387/4096 differ, max 1 ulp at [6], max abs err 1.19e-07) | ULP (160/4096 differ, max inf ulp at [31], max abs err 0) | ULP (547/4096 differ, max inf ulp at [31], max abs err 1.19e-07) | n/a |
| o_exp | f32 | ulp | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | IDENTICAL | ULP (1142/4096 differ, max 2 ulp at [2920], max abs err 1.19e-07) | n/a |
| o_log | f32 | ulp | ULP (332/4096 differ, max 18 ulp at [985], max abs err 7.63e-06) | ULP (828/4096 differ, max inf ulp at [31], max abs err 7.63e-06) | ULP (976/4096 differ, max inf ulp at [31], max abs err 7.63e-06) | n/a |
| o_sin | f32 | ulp | ULP (2997/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | ULP (128/4096 differ, max 838861 ulp at [39], max abs err 1.18e-39) | ULP (3125/4096 differ, max 479665564 ulp at [119], max abs err 5.36e-07) | n/a |
| o_cos | f32 | ulp | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | IDENTICAL | ULP (2961/4096 differ, max 3709 ulp at [2040], max abs err 5.36e-07) | n/a |
| o_exp2 | f32 | ulp | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | IDENTICAL | ULP (1521/4096 differ, max 2 ulp at [121], max abs err 4.77e-07) | n/a |
| o_minmax | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max 2168455166 ulp at [55], max abs err 5.88e-38) | DIFF (160/4096 differ, max 2168455166 ulp at [55], max abs err 5.88e-38) | n/a |
| o_round | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (192/4096 differ, max 3212836864 ulp at [31], max abs err 2) | DIFF (192/4096 differ, max 3212836864 ulp at [31], max abs err 2) | n/a |
| o_f2i | i32 | exact | IDENTICAL | DIFF (160/4096 elements differ, first at [23]: 1 vs 0) | DIFF (160/4096 elements differ, first at [23]: 1 vs 0) | n/a |
| o_i2f | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_cvtd | f64 | exact | EQUIV (only NaN payloads differ) | DIFF (160/4096 differ, max 13263100901532368896 ulp at [55], max abs err 1.18e-38) | DIFF (160/4096 differ, max 13263100901532368896 ulp at [55], max abs err 1.18e-38) | n/a |
| o_dr0 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr1 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr2 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 24.8) | DIFF (3968/4096 differ, max inf ulp at [103], max abs err 24.8) | n/a |
| o_dr3 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 3.4e+38) | n/a |
| o_dr4 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 96.9) | DIFF (3808/4096 differ, max inf ulp at [103], max abs err 96.9) | n/a |
| o_dr5 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr6 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3968/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | DIFF (3968/4096 differ, max inf ulp at [95], max abs err 3.4e+38) | n/a |
| o_dr7 | f32 | exact | EQUIV (only NaN payloads differ) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 257) | DIFF (3840/4096 differ, max inf ulp at [95], max abs err 257) | n/a |
| o_cmp | f32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |

## fp64_ops

kernel `fp64_ops`, source `fp64.cu`

- translate: ok; assemble: ASSEMBLE_OK; gate: GATE_OK; NOTE_NEWALU: v_cmp_eq_f64_e64 v_cmp_le_f64_e64 v_cmp_nle_f64_e32 v_cmp_nlt_f64_e64 v_cmp_o_f64_e64

| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |
|---|---|---|---|---|---|---|
| o_arith | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_div | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_sqrt | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_rcp | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_fma | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_cvt | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_f32 | f32 | exact | EQUIV (only NaN payloads differ) | IDENTICAL | EQUIV (only NaN payloads differ) | n/a |
| o_misc | f64 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
| o_cmp | i32 | exact | IDENTICAL | IDENTICAL | IDENTICAL | n/a |
