# PTX coverage of PolyBench/GPU and Rodinia (dry run)

Corpus: 45 `.ptx` files from `nvcc -O3 -arch=sm_86 -ptx` (CUDA 13.2), 35 contain `.entry` kernels, 84 kernels, 50029 instructions.

**Translatable with no blocker: 17 of 84 kernels (20%).**


## Blocking ops, ranked

| rank | op (full opcode) | kernels containing it | kernels blocked by it alone | occurrences |
|---|---|---|---|---|
| 1 | `mul.ftz.f32` | 31 | 1 | 1818 |
| 2 | `fma.rn.ftz.f32` | 26 | 1 | 1361 |
| 3 | `add.ftz.f32` | 23 | 0 | 1605 |
| 4 | `sub.ftz.f32` | 22 | 0 | 1027 |
| 5 | `div.approx.ftz.f32` | 19 | 1 | 270 |
| 6 | `abs.s32` | 13 | 0 | 164 |
| 7 | `mov.pred` | 13 | 0 | 92 |
| 8 | `cvt.ftz.f64.f32` | 11 | 0 | 479 |
| 9 | `cvt.rn.ftz.f32.f64` | 11 | 0 | 337 |
| 10 | `ld.global.s32` | 10 | 2 | 36 |
| 11 | `setp.lt.ftz.f32` | 8 | 0 | 82 |
| 12 | `rcp.rn.f64` | 7 | 0 | 35 |
| 13 | `ex2.approx.ftz.f32` | 5 | 0 | 43 |
| 14 | `ld.shared.u8` | 5 | 2 | 12 |
| 15 | `lg2.approx.ftz.f32` | 5 | 0 | 43 |
| 16 | `sqrt.approx.ftz.f32` | 5 | 0 | 35 |
| 17 | `sqrt.rn.f64` | 5 | 2 | 36 |
| 18 | `abs.f64` | 4 | 0 | 60 |
| 19 | `abs.ftz.f32` | 4 | 0 | 92 |
| 20 | `ld.const.f32` | 4 | 2 | 130 |
| 21 | `ld.const.f64` | 4 | 2 | 130 |
| 22 | `ld.param.f64` | 4 | 0 | 67 |
| 23 | `mov.b64` | 4 | 0 | 889 |
| 24 | `setp.ge.ftz.f32` | 4 | 0 | 4 |
| 25 | `setp.geu.ftz.f32` | 4 | 0 | 74 |
| 26 | `setp.gt.ftz.f32` | 4 | 0 | 16 |
| 27 | `setp.ltu.ftz.f32` | 4 | 0 | 6 |
| 28 | `call.uni` | 3 | 0 | 66 |
| 29 | `cvt.rzi.ftz.s32.f32` | 3 | 0 | 4 |
| 30 | `func.definition` | 3 | 0 | 4 |
| 31 | `ld.global.u8` | 3 | 0 | 9 |
| 32 | `rcp.approx.ftz.f32` | 3 | 0 | 11 |
| 33 | `rcp.approx.ftz.f64` | 3 | 0 | 5 |
| 34 | `setp.eq.ftz.f32` | 3 | 0 | 78 |
| 35 | `st.global.u8` | 3 | 0 | 7 |
| 36 | `st.param.f64` | 3 | 0 | 122 |
| 37 | `copysign.f32` | 2 | 0 | 2 |
| 38 | `fma.rz.ftz.f32` | 2 | 0 | 2 |
| 39 | `setp.gtu.ftz.f32` | 2 | 0 | 14 |
| 40 | `setp.le.ftz.f32` | 2 | 0 | 3 |
| 41 | `setp.leu.ftz.f32` | 2 | 0 | 2 |
| 42 | `add.cc.u32` | 1 | 0 | 1 |
| 43 | `addc.cc.u32` | 1 | 0 | 2 |
| 44 | `addc.u32` | 1 | 0 | 3 |
| 45 | `atom.global.or.b32` | 1 | 1 | 4 |
| 46 | `atom.shared.or.b32` | 1 | 0 | 3 |
| 47 | `clz.b64` | 1 | 0 | 1 |
| 48 | `cvt.rni.s32.f64` | 1 | 0 | 2 |
| 49 | `cvt.rpi.f64.f64` | 1 | 1 | 1 |
| 50 | `cvt.s64.s32` | 1 | 0 | 1 |
| 51 | `ld.global.nc.v2.f64` | 1 | 0 | 6 |
| 52 | `ld.local.u64` | 1 | 0 | 3 |
| 53 | `ld.param.b32` | 1 | 0 | 2 |
| 54 | `ld.param.u64` | 1 | 0 | 1 |
| 55 | `ld.shared.u32` | 1 | 0 | 4 |
| 56 | `mad.lo.cc.u32` | 1 | 0 | 6 |
| 57 | `madc.hi.cc.u32` | 1 | 0 | 3 |
| 58 | `madc.hi.u32` | 1 | 0 | 4 |
| 59 | `madc.lo.cc.u32` | 1 | 0 | 1 |
| 60 | `min.ftz.f32` | 1 | 0 | 1 |
| 61 | `mov.u64` | 1 | 0 | 4 |
| 62 | `param.byval-array` | 1 | 0 | 2 |
| 63 | `setp.neu.ftz.f32` | 1 | 0 | 4 |
| 64 | `st.local.u64` | 1 | 0 | 2 |
| 65 | `st.param.b32` | 1 | 0 | 1 |
| 66 | `sub.cc.u32` | 1 | 0 | 1 |
| 67 | `subc.cc.u32` | 1 | 0 | 2 |
| 68 | `subc.u32` | 1 | 0 | 1 |

## Per op family

| family | kernels blocked |
|---|---|
| `mul` | 31 |
| `fma` | 26 |
| `add` | 24 |
| `sub` | 23 |
| `ld` | 22 |
| `div` | 19 |
| `mov` | 17 |
| `abs` | 17 |
| `cvt` | 16 |
| `setp` | 10 |
| `sqrt` | 10 |
| `rcp` | 8 |
| `st` | 6 |
| `ex2` | 5 |
| `lg2` | 5 |
| `func` | 3 |
| `call` | 3 |
| `atom` | 2 |
| `copysign` | 2 |
| `param` | 1 |
| `min` | 1 |
| `madc` | 1 |
| `subc` | 1 |
| `mad` | 1 |
| `addc` | 1 |
| `clz` | 1 |

## Per kernel

| file | kernel | instrs | status / blockers |
|---|---|---|---|
| gpu-rodinia__cuda__b+tree__kernel__kernel_gpu_cuda_wrapper | findK | 174 | `ld.global.s32` |
| gpu-rodinia__cuda__b+tree__kernel__kernel_gpu_cuda_wrapper_2 | findRangeK | 183 | `ld.global.s32` |
| gpu-rodinia__cuda__backprop__backprop_cuda | _Z22bpnn_layerforward_CUDAPfS_S_S_ii | 76 | `add.ftz.f32`, `cvt.rzi.ftz.s32.f32`, `ex2.approx.ftz.f32`, `lg2.approx.ftz.f32`, `mul.ftz.f32`, `setp.ge.ftz.f32`, `setp.ltu.ftz.f32` |
| gpu-rodinia__cuda__backprop__backprop_cuda | _Z24bpnn_adjust_weights_cudaPfiS_iS_S_ | 78 | `cvt.ftz.f64.f32`, `cvt.rn.ftz.f32.f64` |
| gpu-rodinia__cuda__backprop__backprop_cuda_kernel | _Z22bpnn_layerforward_CUDAPfS_S_S_ii | 76 | `add.ftz.f32`, `cvt.rzi.ftz.s32.f32`, `ex2.approx.ftz.f32`, `lg2.approx.ftz.f32`, `mul.ftz.f32`, `setp.ge.ftz.f32`, `setp.ltu.ftz.f32` |
| gpu-rodinia__cuda__backprop__backprop_cuda_kernel | _Z24bpnn_adjust_weights_cudaPfiS_iS_S_ | 78 | `cvt.ftz.f64.f32`, `cvt.rn.ftz.f32.f64` |
| gpu-rodinia__cuda__bfs__bfs | _Z6KernelP4NodePiPbS2_S2_S1_i | 53 | `ld.global.s32`, `ld.global.u8`, `st.global.u8` |
| gpu-rodinia__cuda__bfs__bfs | _Z7Kernel2PbS_S_S_i | 26 | `ld.global.u8`, `st.global.u8` |
| gpu-rodinia__cuda__cfd__euler3d | _Z25cuda_initialize_variablesiPf | 30 | `ld.const.f32` |
| gpu-rodinia__cuda__cfd__euler3d | _Z24cuda_compute_step_factoriPfS_S_ | 52 | `add.ftz.f32`, `div.approx.ftz.f32`, `fma.rn.ftz.f32`, `mul.ftz.f32`, `sqrt.approx.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__cfd__euler3d | _Z17cuda_compute_fluxiPiPfS0_S0_ | 674 | `add.ftz.f32`, `div.approx.ftz.f32`, `fma.rn.ftz.f32`, `ld.const.f32`, `ld.global.s32`, `mul.ftz.f32`, `sqrt.approx.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__cfd__euler3d | _Z14cuda_time_stepiiPfS_S_S_ | 64 | `div.approx.ftz.f32`, `fma.rn.ftz.f32` |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z25cuda_initialize_variablesiPd | 30 | `ld.const.f64` |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z24cuda_compute_step_factoriPdS_S_ | 52 | `sqrt.rn.f64` |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z17cuda_compute_fluxiPiPdS0_S0_ | 724 | `ld.const.f64`, `ld.global.s32`, `sqrt.rn.f64` |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z14cuda_time_stepiiPdS_S_S_ | 64 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z25cuda_initialize_variablesiPf | 30 | `ld.const.f32` |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z24cuda_compute_step_factoriPfS_S_ | 52 | `add.ftz.f32`, `div.approx.ftz.f32`, `fma.rn.ftz.f32`, `mul.ftz.f32`, `sqrt.approx.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z31cuda_compute_flux_contributionsiPfS_S_S_S_ | 77 | `div.approx.ftz.f32`, `fma.rn.ftz.f32`, `mul.ftz.f32` |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z17cuda_compute_fluxiPiPfS0_S0_S0_S0_S0_S0_ | 821 | `add.ftz.f32`, `div.approx.ftz.f32`, `fma.rn.ftz.f32`, `ld.const.f32`, `ld.global.s32`, `mul.ftz.f32`, `sqrt.approx.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z14cuda_time_stepiiPfS_S_S_ | 64 | `div.approx.ftz.f32`, `fma.rn.ftz.f32` |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z25cuda_initialize_variablesiPd | 30 | `ld.const.f64` |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z24cuda_compute_step_factoriPdS_S_ | 52 | `sqrt.rn.f64` |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z31cuda_compute_flux_contributionsiPdS_S_S_S_ | 77 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z17cuda_compute_fluxiPiPdS0_S0_S0_S0_S0_S0_ | 882 | `ld.const.f64`, `ld.global.s32`, `sqrt.rn.f64` |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z14cuda_time_stepiiPdS_S_S_ | 64 | ok |
| gpu-rodinia__cuda__dwt2d__components | _Z21c_CopySrcToComponentsIfEvPT_S1_S1_Phi | 49 | `add.ftz.f32`, `div.approx.ftz.f32`, `ld.shared.u8` |
| gpu-rodinia__cuda__dwt2d__components | _Z21c_CopySrcToComponentsIiEvPT_S1_S1_Phi | 42 | `ld.shared.u8` |
| gpu-rodinia__cuda__dwt2d__components | _Z20c_CopySrcToComponentIfEvPT_Phi | 32 | `add.ftz.f32`, `div.approx.ftz.f32`, `ld.shared.u8` |
| gpu-rodinia__cuda__dwt2d__components | _Z20c_CopySrcToComponentIiEvPT_Phi | 29 | `ld.shared.u8` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt53 | _ZN8dwt_cuda12fdwt53KernelILi192ELi8EEEvPKiPiiii | 1730 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt53 | _ZN8dwt_cuda12fdwt53KernelILi128ELi8EEEvPKiPiiii | 1724 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt53 | _ZN8dwt_cuda12fdwt53KernelILi64ELi8EEEvPKiPiiii | 1724 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt97 | _ZN8dwt_cuda12fdwt97KernelILi192ELi8EEEvPKfPfiii | 2543 | `abs.s32`, `add.ftz.f32`, `fma.rn.ftz.f32`, `mov.pred`, `mul.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt97 | _ZN8dwt_cuda12fdwt97KernelILi128ELi6EEEvPKfPfiii | 2284 | `abs.s32`, `add.ftz.f32`, `fma.rn.ftz.f32`, `mov.pred`, `mul.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt97 | _ZN8dwt_cuda12fdwt97KernelILi64ELi6EEEvPKfPfiii | 2284 | `abs.s32`, `add.ftz.f32`, `fma.rn.ftz.f32`, `mov.pred`, `mul.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt53 | _ZN8dwt_cuda12rdwt53KernelILi192ELi8EEEvPKiPiiii | 2090 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt53 | _ZN8dwt_cuda12rdwt53KernelILi128ELi8EEEvPKiPiiii | 2084 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt53 | _ZN8dwt_cuda12rdwt53KernelILi64ELi8EEEvPKiPiiii | 2084 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt97 | _ZN8dwt_cuda12rdwt97KernelILi192ELi8EEEvPKfPfiii | 2934 | `abs.s32`, `add.ftz.f32`, `fma.rn.ftz.f32`, `mov.pred`, `mul.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt97 | _ZN8dwt_cuda12rdwt97KernelILi128ELi6EEEvPKfPfiii | 2673 | `abs.s32`, `add.ftz.f32`, `fma.rn.ftz.f32`, `mov.pred`, `mul.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt97 | _ZN8dwt_cuda12rdwt97KernelILi64ELi6EEEvPKfPfiii | 2673 | `abs.s32`, `add.ftz.f32`, `fma.rn.ftz.f32`, `mov.pred`, `mul.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__gaussian__gaussian | _Z4Fan1PfS_ii | 31 | `div.approx.ftz.f32` |
| gpu-rodinia__cuda__gaussian__gaussian | _Z4Fan2PfS_S_iii | 54 | `mul.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__hotspot3D__3D | _Z11hotspotOpt1PfS_S_fiiifffffff | 293 | `add.ftz.f32`, `fma.rn.ftz.f32`, `mul.ftz.f32` |
| gpu-rodinia__cuda__hotspot__hotspot | _Z14calculate_tempiPfS_S_iiiiffffff | 162 | `add.ftz.f32`, `cvt.ftz.f64.f32`, `cvt.rn.ftz.f32.f64`, `div.approx.ftz.f32`, `mul.ftz.f32`, `rcp.approx.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__huffman__pack_kernels | _Z5pack2PjS_S_S_j | 140 | `atom.global.or.b32` |
| gpu-rodinia__cuda__huffman__scan | _Z10uniformAddPjS_iii | 39 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb1ELb0EEvPjPKjS0_iii | 123 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb1ELb1EEvPjPKjS0_iii | 125 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb0ELb0EEvPjPKjS0_iii | 113 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb0ELb1EEvPjPKjS0_iii | 115 | ok |
| gpu-rodinia__cuda__huffman__scanLargeArray_kernel | _Z10uniformAddPjS_iii | 39 | ok |
| gpu-rodinia__cuda__huffman__vlc_kernel_sm64huff | _Z26vlc_encode_kernel_sm64huffPjPKjS1_S_S_S_S_S_ | 169 | `atom.shared.or.b32`, `ld.shared.u32`, `ld.shared.u8` |
| gpu-rodinia__cuda__lavaMD__kernel__kernel_gpu_cuda_wrapper | _Z15kernel_gpu_cuda7par_str7dim_strP7box_strP11FOUR_VECTORPd | 423 | `abs.ftz.f32`, `cvt.s64.s32`, `ld.global.s32`, `ld.param.f64`, `ld.param.u64`, `mov.b64`, `param.byval-array`, `setp.geu.ftz.f32`, `setp.lt.ftz.f32` |
| gpu-rodinia__cuda__lud__cuda__lud_kernel | _Z12lud_diagonalPfii | 319 | `div.approx.ftz.f32`, `mul.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__lud__cuda__lud_kernel | _Z13lud_perimeterPfii | 527 | `div.approx.ftz.f32`, `mul.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__lud__cuda__lud_kernel | _Z12lud_internalPfii | 93 | `fma.rn.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__myocyte__main | _Z6kerneliPfS_S_S_ | 4824 | `abs.f64`, `abs.ftz.f32`, `add.ftz.f32`, `call.uni`, `copysign.f32`, `cvt.ftz.f64.f32`, `cvt.rn.ftz.f32.f64`, `div.approx.ftz.f32`, `ex2.approx.ftz.f32`, `fma.rn.ftz.f32`, `fma.rz.ftz.f32`, `func.definition`, `ld.param.f64`, `lg2.approx.ftz.f32`, `mov.b64`, `mul.ftz.f32`, `rcp.approx.ftz.f32`, `rcp.approx.ftz.f64`, `rcp.rn.f64`, `setp.eq.ftz.f32`, `setp.ge.ftz.f32`, `setp.geu.ftz.f32`, `setp.gtu.ftz.f32`, `setp.le.ftz.f32`, `setp.leu.ftz.f32`, `setp.lt.ftz.f32`, `setp.ltu.ftz.f32`, `st.param.f64`, `sub.ftz.f32` |
| gpu-rodinia__cuda__myocyte__main | _Z8solver_2iiPfS_S_S_S_S_S_S_S_ | 5841 | `abs.f64`, `abs.ftz.f32`, `add.ftz.f32`, `call.uni`, `copysign.f32`, `cvt.ftz.f64.f32`, `cvt.rn.ftz.f32.f64`, `cvt.rzi.ftz.s32.f32`, `div.approx.ftz.f32`, `ex2.approx.ftz.f32`, `fma.rn.ftz.f32`, `fma.rz.ftz.f32`, `func.definition`, `ld.param.f64`, `lg2.approx.ftz.f32`, `min.ftz.f32`, `mov.b64`, `mul.ftz.f32`, `rcp.approx.ftz.f32`, `rcp.approx.ftz.f64`, `rcp.rn.f64`, `setp.eq.ftz.f32`, `setp.ge.ftz.f32`, `setp.geu.ftz.f32`, `setp.gt.ftz.f32`, `setp.gtu.ftz.f32`, `setp.le.ftz.f32`, `setp.leu.ftz.f32`, `setp.lt.ftz.f32`, `setp.ltu.ftz.f32`, `setp.neu.ftz.f32`, `st.param.f64`, `sub.ftz.f32` |
| gpu-rodinia__cuda__nn__nn_cuda | _Z6euclidP7latLongPfiff | 27 | `fma.rn.ftz.f32`, `mul.ftz.f32`, `sqrt.approx.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__nw__needle | _Z20needle_cuda_shared_1PiS_iiii | 547 | ok |
| gpu-rodinia__cuda__nw__needle | _Z20needle_cuda_shared_2PiS_iiii | 531 | ok |
| gpu-rodinia__cuda__nw__needle_kernel | _Z20needle_cuda_shared_1PiS_iiii | 547 | ok |
| gpu-rodinia__cuda__nw__needle_kernel | _Z20needle_cuda_shared_2PiS_iiii | 531 | ok |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z17find_index_kernelPdS_S_S_S_S_S_i | 46 | ok |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z24normalize_weights_kernelPdiS_S_S_Pi | 102 | `abs.f64`, `rcp.rn.f64` |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z10sum_kernelPdi | 45 | `cvt.rpi.f64.f64` |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z17likelihood_kernelPdS_S_S_S_PiS0_S_PhS_S_iiiiiiS0_S_ | 1048 | `abs.f64`, `abs.ftz.f32`, `abs.s32`, `add.cc.u32`, `addc.cc.u32`, `addc.u32`, `call.uni`, `clz.b64`, `cvt.rni.s32.f64`, `func.definition`, `ld.global.nc.v2.f64`, `ld.global.s32`, `ld.global.u8`, `ld.local.u64`, `ld.param.b32`, `ld.param.f64`, `mad.lo.cc.u32`, `madc.hi.cc.u32`, `madc.hi.u32`, `madc.lo.cc.u32`, `mov.b64`, `mov.u64`, `rcp.approx.ftz.f64`, `rcp.rn.f64`, `setp.eq.ftz.f32`, `setp.geu.ftz.f32`, `setp.lt.ftz.f32`, `sqrt.rn.f64`, `st.local.u64`, `st.param.b32`, `st.param.f64`, `sub.cc.u32`, `subc.cc.u32`, `subc.u32` |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_naive_seq | _Z6kernelPdS_S_S_S_S_i | 45 | ok |
| gpu-rodinia__cuda__pathfinder__pathfinder | _Z14dynproc_kerneliPiS_S_iiii | 93 | ok |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z7extractlPf | 17 | `div.approx.ftz.f32`, `ex2.approx.ftz.f32`, `mul.ftz.f32` |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z7preparelPfS_S_ | 22 | `mul.ftz.f32` |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z6reduceliiPfS_ | 347 | `add.ftz.f32`, `mov.pred` |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z4sradfiilPiS_S_S_PfS0_S0_S0_fS0_S0_ | 115 | `add.ftz.f32`, `cvt.ftz.f64.f32`, `cvt.rn.ftz.f32.f64`, `div.approx.ftz.f32`, `fma.rn.ftz.f32`, `mul.ftz.f32`, `rcp.rn.f64`, `setp.gt.ftz.f32`, `setp.lt.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z5srad2fiilPiS_S_S_PfS0_S0_S0_S0_S0_ | 72 | `cvt.ftz.f64.f32`, `cvt.rn.ftz.f32.f64`, `fma.rn.ftz.f32`, `mul.ftz.f32` |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z8compresslPf | 16 | `lg2.approx.ftz.f32`, `mul.ftz.f32` |
| gpu-rodinia__cuda__srad__srad_v2__srad | _Z11srad_cuda_1PfS_S_S_S_S_iif | 218 | `add.ftz.f32`, `cvt.ftz.f64.f32`, `cvt.rn.ftz.f32.f64`, `div.approx.ftz.f32`, `fma.rn.ftz.f32`, `mul.ftz.f32`, `rcp.rn.f64`, `setp.gt.ftz.f32`, `setp.lt.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__srad__srad_v2__srad | _Z11srad_cuda_2PfS_S_S_S_S_iiff | 119 | `cvt.ftz.f64.f32`, `cvt.rn.ftz.f32.f64`, `fma.rn.ftz.f32`, `mul.ftz.f32` |
| gpu-rodinia__cuda__srad__srad_v2__srad_kernel | _Z11srad_cuda_1PfS_S_S_S_S_iif | 218 | `add.ftz.f32`, `cvt.ftz.f64.f32`, `cvt.rn.ftz.f32.f64`, `div.approx.ftz.f32`, `fma.rn.ftz.f32`, `mul.ftz.f32`, `rcp.rn.f64`, `setp.gt.ftz.f32`, `setp.lt.ftz.f32`, `sub.ftz.f32` |
| gpu-rodinia__cuda__srad__srad_v2__srad_kernel | _Z11srad_cuda_2PfS_S_S_S_S_iiff | 119 | `cvt.ftz.f64.f32`, `cvt.rn.ftz.f32.f64`, `fma.rn.ftz.f32`, `mul.ftz.f32` |
| gpu-rodinia__cuda__streamcluster__streamcluster_cuda | _Z19kernel_compute_costiilP5PointiiPfS1_PiPb | 117 | `add.ftz.f32`, `fma.rn.ftz.f32`, `ld.global.s32`, `mul.ftz.f32`, `setp.lt.ftz.f32`, `st.global.u8`, `sub.ftz.f32` |
| polybenchGpu__CUDA__DOITGEN__doitgen | _Z15doitgen_kernel1PfS_S_i | 70 | `fma.rn.ftz.f32` |
| polybenchGpu__CUDA__DOITGEN__doitgen | _Z15doitgen_kernel2PfS_S_i | 25 | ok |
