# PTX coverage of PolyBench/GPU and Rodinia (dry run)

Corpus: 66 `.ptx` files from `nvcc -O3 -arch=sm_86 -ptx` (CUDA 13.2), 56 contain `.entry` kernels, 130 kernels, 58265 instructions.

**Translatable with no blocker: 79 of 130 kernels (60%).**


## Blocking ops, ranked

| rank | op (full opcode) | kernels containing it | kernels blocked by it alone | occurrences |
|---|---|---|---|---|
| 1 | `abs.s32` | 13 | 0 | 164 |
| 2 | `mov.pred` | 13 | 1 | 92 |
| 3 | `ld.global.s32` | 10 | 2 | 36 |
| 4 | `sqrt.rn.f32` | 8 | 5 | 44 |
| 5 | `rcp.rn.f64` | 7 | 3 | 35 |
| 6 | `abs.f32` | 5 | 0 | 130 |
| 7 | `ld.const.f32` | 5 | 2 | 131 |
| 8 | `ld.shared.u8` | 5 | 4 | 12 |
| 9 | `sqrt.rn.f64` | 5 | 2 | 36 |
| 10 | `abs.f64` | 4 | 0 | 60 |
| 11 | `ld.const.f64` | 4 | 2 | 130 |
| 12 | `ld.param.f64` | 4 | 0 | 67 |
| 13 | `mov.b64` | 4 | 0 | 889 |
| 14 | `call.uni` | 3 | 0 | 66 |
| 15 | `ex2.approx.ftz.f32` | 3 | 0 | 17 |
| 16 | `fma.rm.f32` | 3 | 0 | 17 |
| 17 | `func.definition` | 3 | 0 | 4 |
| 18 | `ld.global.u8` | 3 | 0 | 9 |
| 19 | `rcp.approx.ftz.f64` | 3 | 0 | 5 |
| 20 | `rcp.rn.f32` | 3 | 1 | 7 |
| 21 | `st.global.u8` | 3 | 0 | 7 |
| 22 | `st.param.f64` | 3 | 0 | 122 |
| 23 | `copysign.f32` | 2 | 0 | 2 |
| 24 | `div.approx.f32` | 2 | 0 | 2 |
| 25 | `fma.rz.f32` | 2 | 0 | 2 |
| 26 | `mov.u64` | 2 | 0 | 5 |
| 27 | `rcp.approx.ftz.f32` | 2 | 0 | 16 |
| 28 | `add.cc.u32` | 1 | 0 | 1 |
| 29 | `addc.cc.u32` | 1 | 0 | 2 |
| 30 | `addc.u32` | 1 | 0 | 3 |
| 31 | `atom.global.or.b32` | 1 | 1 | 4 |
| 32 | `atom.shared.or.b32` | 1 | 0 | 3 |
| 33 | `clz.b64` | 1 | 0 | 1 |
| 34 | `cvt.rni.s32.f64` | 1 | 0 | 2 |
| 35 | `cvt.rpi.f64.f64` | 1 | 1 | 1 |
| 36 | `cvt.s64.s32` | 1 | 0 | 1 |
| 37 | `ld.const.u32` | 1 | 0 | 104 |
| 38 | `ld.const.u64` | 1 | 0 | 91 |
| 39 | `ld.const.v2.u32` | 1 | 0 | 3 |
| 40 | `ld.global.nc.v2.f64` | 1 | 0 | 6 |
| 41 | `ld.local.u64` | 1 | 0 | 3 |
| 42 | `ld.param.b32` | 1 | 0 | 2 |
| 43 | `ld.param.u64` | 1 | 0 | 1 |
| 44 | `ld.shared.u32` | 1 | 0 | 4 |
| 45 | `mad.lo.cc.u32` | 1 | 0 | 6 |
| 46 | `madc.hi.cc.u32` | 1 | 0 | 3 |
| 47 | `madc.hi.u32` | 1 | 0 | 4 |
| 48 | `madc.lo.cc.u32` | 1 | 0 | 1 |
| 49 | `param.byval-array` | 1 | 0 | 2 |
| 50 | `st.local.u64` | 1 | 0 | 2 |
| 51 | `st.param.b32` | 1 | 0 | 1 |
| 52 | `sub.cc.u32` | 1 | 0 | 1 |
| 53 | `subc.cc.u32` | 1 | 0 | 2 |
| 54 | `subc.u32` | 1 | 0 | 1 |

## Per op family

| family | kernels blocked |
|---|---|
| `ld` | 23 |
| `mov` | 18 |
| `abs` | 18 |
| `sqrt` | 13 |
| `rcp` | 8 |
| `st` | 6 |
| `cvt` | 3 |
| `fma` | 3 |
| `func` | 3 |
| `call` | 3 |
| `ex2` | 3 |
| `atom` | 2 |
| `copysign` | 2 |
| `div` | 2 |
| `param` | 1 |
| `sub` | 1 |
| `clz` | 1 |
| `madc` | 1 |
| `mad` | 1 |
| `add` | 1 |
| `addc` | 1 |
| `subc` | 1 |

## Per kernel

| file | kernel | instrs | status / blockers |
|---|---|---|---|
| gpu-rodinia__cuda__b+tree__kernel__kernel_gpu_cuda_wrapper | findK | 174 | `ld.global.s32` |
| gpu-rodinia__cuda__b+tree__kernel__kernel_gpu_cuda_wrapper_2 | findRangeK | 183 | `ld.global.s32` |
| gpu-rodinia__cuda__backprop__backprop_cuda | _Z22bpnn_layerforward_CUDAPfS_S_S_ii | 104 | ok |
| gpu-rodinia__cuda__backprop__backprop_cuda | _Z24bpnn_adjust_weights_cudaPfiS_iS_S_ | 78 | ok |
| gpu-rodinia__cuda__backprop__backprop_cuda_kernel | _Z22bpnn_layerforward_CUDAPfS_S_S_ii | 104 | ok |
| gpu-rodinia__cuda__backprop__backprop_cuda_kernel | _Z24bpnn_adjust_weights_cudaPfiS_iS_S_ | 78 | ok |
| gpu-rodinia__cuda__bfs__bfs | _Z6KernelP4NodePiPbS2_S2_S1_i | 53 | `ld.global.s32`, `ld.global.u8`, `st.global.u8` |
| gpu-rodinia__cuda__bfs__bfs | _Z7Kernel2PbS_S_S_i | 26 | `ld.global.u8`, `st.global.u8` |
| gpu-rodinia__cuda__cfd__euler3d | _Z25cuda_initialize_variablesiPf | 30 | `ld.const.f32` |
| gpu-rodinia__cuda__cfd__euler3d | _Z24cuda_compute_step_factoriPfS_S_ | 52 | `sqrt.rn.f32` |
| gpu-rodinia__cuda__cfd__euler3d | _Z17cuda_compute_fluxiPiPfS0_S0_ | 674 | `ld.const.f32`, `ld.global.s32`, `sqrt.rn.f32` |
| gpu-rodinia__cuda__cfd__euler3d | _Z14cuda_time_stepiiPfS_S_S_ | 64 | ok |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z25cuda_initialize_variablesiPd | 30 | `ld.const.f64` |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z24cuda_compute_step_factoriPdS_S_ | 52 | `sqrt.rn.f64` |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z17cuda_compute_fluxiPiPdS0_S0_ | 724 | `ld.const.f64`, `ld.global.s32`, `sqrt.rn.f64` |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z14cuda_time_stepiiPdS_S_S_ | 64 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z25cuda_initialize_variablesiPf | 30 | `ld.const.f32` |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z24cuda_compute_step_factoriPfS_S_ | 52 | `sqrt.rn.f32` |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z31cuda_compute_flux_contributionsiPfS_S_S_S_ | 77 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z17cuda_compute_fluxiPiPfS0_S0_S0_S0_S0_S0_ | 821 | `ld.const.f32`, `ld.global.s32`, `sqrt.rn.f32` |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z14cuda_time_stepiiPfS_S_S_ | 64 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z25cuda_initialize_variablesiPd | 30 | `ld.const.f64` |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z24cuda_compute_step_factoriPdS_S_ | 52 | `sqrt.rn.f64` |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z31cuda_compute_flux_contributionsiPdS_S_S_S_ | 77 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z17cuda_compute_fluxiPiPdS0_S0_S0_S0_S0_S0_ | 882 | `ld.const.f64`, `ld.global.s32`, `sqrt.rn.f64` |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z14cuda_time_stepiiPdS_S_S_ | 64 | ok |
| gpu-rodinia__cuda__dwt2d__components | _Z21c_CopySrcToComponentsIfEvPT_S1_S1_Phi | 48 | `ld.shared.u8` |
| gpu-rodinia__cuda__dwt2d__components | _Z21c_CopySrcToComponentsIiEvPT_S1_S1_Phi | 42 | `ld.shared.u8` |
| gpu-rodinia__cuda__dwt2d__components | _Z20c_CopySrcToComponentIfEvPT_Phi | 31 | `ld.shared.u8` |
| gpu-rodinia__cuda__dwt2d__components | _Z20c_CopySrcToComponentIiEvPT_Phi | 29 | `ld.shared.u8` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt53 | _ZN8dwt_cuda12fdwt53KernelILi192ELi8EEEvPKiPiiii | 1730 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt53 | _ZN8dwt_cuda12fdwt53KernelILi128ELi8EEEvPKiPiiii | 1724 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt53 | _ZN8dwt_cuda12fdwt53KernelILi64ELi8EEEvPKiPiiii | 1724 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt97 | _ZN8dwt_cuda12fdwt97KernelILi192ELi8EEEvPKfPfiii | 2543 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt97 | _ZN8dwt_cuda12fdwt97KernelILi128ELi6EEEvPKfPfiii | 2284 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt97 | _ZN8dwt_cuda12fdwt97KernelILi64ELi6EEEvPKfPfiii | 2284 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt53 | _ZN8dwt_cuda12rdwt53KernelILi192ELi8EEEvPKiPiiii | 2090 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt53 | _ZN8dwt_cuda12rdwt53KernelILi128ELi8EEEvPKiPiiii | 2084 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt53 | _ZN8dwt_cuda12rdwt53KernelILi64ELi8EEEvPKiPiiii | 2084 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt97 | _ZN8dwt_cuda12rdwt97KernelILi192ELi8EEEvPKfPfiii | 2934 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt97 | _ZN8dwt_cuda12rdwt97KernelILi128ELi6EEEvPKfPfiii | 2673 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt97 | _ZN8dwt_cuda12rdwt97KernelILi64ELi6EEEvPKfPfiii | 2673 | `abs.s32`, `mov.pred` |
| gpu-rodinia__cuda__gaussian__gaussian | _Z4Fan1PfS_ii | 31 | ok |
| gpu-rodinia__cuda__gaussian__gaussian | _Z4Fan2PfS_S_iii | 54 | ok |
| gpu-rodinia__cuda__heartwall__main | _Z6kernelv | 3339 | `abs.f32`, `ld.const.f32`, `ld.const.u32`, `ld.const.u64`, `ld.const.v2.u32`, `mov.u64`, `sqrt.rn.f32` |
| gpu-rodinia__cuda__hotspot3D__3D | _Z11hotspotOpt1PfS_S_fiiifffffff | 293 | ok |
| gpu-rodinia__cuda__hotspot__hotspot | _Z14calculate_tempiPfS_S_iiiiffffff | 162 | `rcp.rn.f32` |
| gpu-rodinia__cuda__huffman__pack_kernels | _Z5pack2PjS_S_S_j | 140 | `atom.global.or.b32` |
| gpu-rodinia__cuda__huffman__scan | _Z10uniformAddPjS_iii | 39 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb1ELb0EEvPjPKjS0_iii | 123 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb1ELb1EEvPjPKjS0_iii | 125 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb0ELb0EEvPjPKjS0_iii | 113 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb0ELb1EEvPjPKjS0_iii | 115 | ok |
| gpu-rodinia__cuda__huffman__scanLargeArray_kernel | _Z10uniformAddPjS_iii | 39 | ok |
| gpu-rodinia__cuda__huffman__vlc_kernel_sm64huff | _Z26vlc_encode_kernel_sm64huffPjPKjS1_S_S_S_S_S_ | 169 | `atom.shared.or.b32`, `ld.shared.u32`, `ld.shared.u8` |
| gpu-rodinia__cuda__lavaMD__kernel__kernel_gpu_cuda_wrapper | _Z15kernel_gpu_cuda7par_str7dim_strP7box_strP11FOUR_VECTORPd | 423 | `abs.f32`, `cvt.s64.s32`, `ld.global.s32`, `ld.param.f64`, `ld.param.u64`, `mov.b64`, `param.byval-array` |
| gpu-rodinia__cuda__lud__cuda__lud_kernel | _Z12lud_diagonalPfii | 319 | ok |
| gpu-rodinia__cuda__lud__cuda__lud_kernel | _Z13lud_perimeterPfii | 527 | ok |
| gpu-rodinia__cuda__lud__cuda__lud_kernel | _Z12lud_internalPfii | 93 | ok |
| gpu-rodinia__cuda__myocyte__main | _Z6kerneliPfS_S_S_ | 5710 | `abs.f32`, `abs.f64`, `call.uni`, `copysign.f32`, `div.approx.f32`, `ex2.approx.ftz.f32`, `fma.rm.f32`, `fma.rz.f32`, `func.definition`, `ld.param.f64`, `mov.b64`, `rcp.approx.ftz.f32`, `rcp.approx.ftz.f64`, `rcp.rn.f32`, `rcp.rn.f64`, `st.param.f64` |
| gpu-rodinia__cuda__myocyte__main | _Z8solver_2iiPfS_S_S_S_S_S_S_S_ | 6915 | `abs.f32`, `abs.f64`, `call.uni`, `copysign.f32`, `div.approx.f32`, `ex2.approx.ftz.f32`, `fma.rm.f32`, `fma.rz.f32`, `func.definition`, `ld.param.f64`, `mov.b64`, `rcp.approx.ftz.f32`, `rcp.approx.ftz.f64`, `rcp.rn.f32`, `rcp.rn.f64`, `st.param.f64` |
| gpu-rodinia__cuda__nn__nn_cuda | _Z6euclidP7latLongPfiff | 27 | `sqrt.rn.f32` |
| gpu-rodinia__cuda__nw__needle | _Z20needle_cuda_shared_1PiS_iiii | 547 | ok |
| gpu-rodinia__cuda__nw__needle | _Z20needle_cuda_shared_2PiS_iiii | 531 | ok |
| gpu-rodinia__cuda__nw__needle_kernel | _Z20needle_cuda_shared_1PiS_iiii | 547 | ok |
| gpu-rodinia__cuda__nw__needle_kernel | _Z20needle_cuda_shared_2PiS_iiii | 531 | ok |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z17find_index_kernelPdS_S_S_S_S_S_i | 46 | ok |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z24normalize_weights_kernelPdiS_S_S_Pi | 102 | `abs.f64`, `rcp.rn.f64` |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z10sum_kernelPdi | 45 | `cvt.rpi.f64.f64` |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z17likelihood_kernelPdS_S_S_S_PiS0_S_PhS_S_iiiiiiS0_S_ | 1048 | `abs.f32`, `abs.f64`, `abs.s32`, `add.cc.u32`, `addc.cc.u32`, `addc.u32`, `call.uni`, `clz.b64`, `cvt.rni.s32.f64`, `func.definition`, `ld.global.nc.v2.f64`, `ld.global.s32`, `ld.global.u8`, `ld.local.u64`, `ld.param.b32`, `ld.param.f64`, `mad.lo.cc.u32`, `madc.hi.cc.u32`, `madc.hi.u32`, `madc.lo.cc.u32`, `mov.b64`, `mov.u64`, `rcp.approx.ftz.f64`, `rcp.rn.f64`, `sqrt.rn.f64`, `st.local.u64`, `st.param.b32`, `st.param.f64`, `sub.cc.u32`, `subc.cc.u32`, `subc.u32` |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_naive_seq | _Z6kernelPdS_S_S_S_S_i | 45 | ok |
| gpu-rodinia__cuda__pathfinder__pathfinder | _Z14dynproc_kerneliPiS_S_iiii | 93 | ok |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z7extractlPf | 32 | `ex2.approx.ftz.f32`, `fma.rm.f32` |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z7preparelPfS_S_ | 22 | ok |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z6reduceliiPfS_ | 347 | `mov.pred` |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z4sradfiilPiS_S_S_PfS0_S0_S0_fS0_S0_ | 115 | `rcp.rn.f64` |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z5srad2fiilPiS_S_S_PfS0_S0_S0_S0_S0_ | 72 | ok |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z8compresslPf | 53 | ok |
| gpu-rodinia__cuda__srad__srad_v2__srad | _Z11srad_cuda_1PfS_S_S_S_S_iif | 218 | `rcp.rn.f64` |
| gpu-rodinia__cuda__srad__srad_v2__srad | _Z11srad_cuda_2PfS_S_S_S_S_iiff | 119 | ok |
| gpu-rodinia__cuda__srad__srad_v2__srad_kernel | _Z11srad_cuda_1PfS_S_S_S_S_iif | 218 | `rcp.rn.f64` |
| gpu-rodinia__cuda__srad__srad_v2__srad_kernel | _Z11srad_cuda_2PfS_S_S_S_S_iiff | 119 | ok |
| gpu-rodinia__cuda__streamcluster__streamcluster_cuda | _Z19kernel_compute_costiilP5PointiiPfS1_PiPb | 117 | `ld.global.s32`, `st.global.u8` |
| polybenchGpu__CUDA__2DCONV__2DConvolution | _Z20convolution2D_kerneliiPfS_ | 50 | ok |
| polybenchGpu__CUDA__2MM__2mm | _Z11mm2_kernel1iiiiffPfS_S_ | 86 | ok |
| polybenchGpu__CUDA__2MM__2mm | _Z11mm2_kernel2iiiiffPfS_S_ | 81 | ok |
| polybenchGpu__CUDA__3DCONV__3DConvolution | _Z20convolution3D_kerneliiiPfS_i | 69 | ok |
| polybenchGpu__CUDA__3MM__3mm | _Z11mm3_kernel1iiiiiPfS_S_ | 80 | ok |
| polybenchGpu__CUDA__3MM__3mm | _Z11mm3_kernel2iiiiiPfS_S_ | 80 | ok |
| polybenchGpu__CUDA__3MM__3mm | _Z11mm3_kernel3iiiiiPfS_S_ | 80 | ok |
| polybenchGpu__CUDA__ADI__adi | _Z11adi_kernel1iPfS_S_ | 129 | ok |
| polybenchGpu__CUDA__ADI__adi | _Z11adi_kernel2iPfS_S_ | 18 | ok |
| polybenchGpu__CUDA__ADI__adi | _Z11adi_kernel3iPfS_S_ | 97 | ok |
| polybenchGpu__CUDA__ADI__adi | _Z11adi_kernel4iPfS_S_i | 34 | ok |
| polybenchGpu__CUDA__ADI__adi | _Z11adi_kernel5iPfS_S_ | 17 | ok |
| polybenchGpu__CUDA__ADI__adi | _Z11adi_kernel6iPfS_S_i | 31 | ok |
| polybenchGpu__CUDA__ATAX__atax | _Z12atax_kernel1iiPfS_S_ | 66 | ok |
| polybenchGpu__CUDA__ATAX__atax | _Z12atax_kernel2iiPfS_S_ | 65 | ok |
| polybenchGpu__CUDA__BICG__bicg | _Z12bicg_kernel1iiPfS_S_ | 65 | ok |
| polybenchGpu__CUDA__BICG__bicg | _Z12bicg_kernel2iiPfS_S_ | 66 | ok |
| polybenchGpu__CUDA__CORR__correlation | _Z11mean_kerneliiPfS_ | 57 | ok |
| polybenchGpu__CUDA__CORR__correlation | _Z10std_kerneliiPfS_S_ | 76 | `sqrt.rn.f32` |
| polybenchGpu__CUDA__CORR__correlation | _Z13reduce_kerneliiPfS_S_ | 34 | ok |
| polybenchGpu__CUDA__CORR__correlation | _Z11corr_kerneliiPfS_ | 133 | ok |
| polybenchGpu__CUDA__COVAR__covariance | _Z11mean_kerneliiPfS_ | 57 | ok |
| polybenchGpu__CUDA__COVAR__covariance | _Z13reduce_kerneliiPfS_ | 27 | ok |
| polybenchGpu__CUDA__COVAR__covariance | _Z12covar_kerneliiPfS_ | 127 | ok |
| polybenchGpu__CUDA__DOITGEN__doitgen | _Z15doitgen_kernel1PfS_S_i | 70 | ok |
| polybenchGpu__CUDA__DOITGEN__doitgen | _Z15doitgen_kernel2PfS_S_i | 25 | ok |
| polybenchGpu__CUDA__FDTD-2D__fdtd2d | _Z17fdtd_step1_kerneliiPfS_S_S_i | 41 | ok |
| polybenchGpu__CUDA__FDTD-2D__fdtd2d | _Z17fdtd_step2_kerneliiPfS_S_i | 33 | ok |
| polybenchGpu__CUDA__FDTD-2D__fdtd2d | _Z17fdtd_step3_kerneliiPfS_S_i | 37 | ok |
| polybenchGpu__CUDA__GEMM__gemm | _Z11gemm_kerneliiiffPfS_S_ | 87 | ok |
| polybenchGpu__CUDA__GEMVER__gemver | _Z14gemver_kernel1iffPfS_S_S_S_ | 41 | ok |
| polybenchGpu__CUDA__GEMVER__gemver | _Z14gemver_kernel2iffPfS_S_S_ | 74 | ok |
| polybenchGpu__CUDA__GEMVER__gemver | _Z14gemver_kernel3iffPfS_S_ | 73 | ok |
| polybenchGpu__CUDA__GESUMMV__gesummv | _Z14gesummv_kerneliffPfS_S_S_S_ | 108 | ok |
| polybenchGpu__CUDA__GRAMSCHM__gramschmidt | _Z19gramschmidt_kernel1iiPfS_S_i | 53 | `sqrt.rn.f32` |
| polybenchGpu__CUDA__GRAMSCHM__gramschmidt | _Z19gramschmidt_kernel2iiPfS_S_i | 25 | ok |
| polybenchGpu__CUDA__GRAMSCHM__gramschmidt | _Z19gramschmidt_kernel3iiPfS_S_i | 129 | ok |
| polybenchGpu__CUDA__JACOBI1D__jacobi1D | _Z21runJacobiCUDA_kernel1iPfS_ | 25 | ok |
| polybenchGpu__CUDA__JACOBI1D__jacobi1D | _Z21runJacobiCUDA_kernel2iPfS_ | 18 | ok |
| polybenchGpu__CUDA__JACOBI2D__jacobi2D | _Z21runJacobiCUDA_kernel1iPfS_ | 36 | ok |
| polybenchGpu__CUDA__JACOBI2D__jacobi2D | _Z21runJacobiCUDA_kernel2iPfS_ | 27 | ok |
| polybenchGpu__CUDA__LU__lu | _Z10lu_kernel1iPfi | 22 | ok |
| polybenchGpu__CUDA__LU__lu | _Z10lu_kernel2iPfi | 36 | ok |
| polybenchGpu__CUDA__MVT__mvt | _Z11mvt_kernel1iPfS_S_ | 65 | ok |
| polybenchGpu__CUDA__MVT__mvt | _Z11mvt_kernel2iPfS_S_ | 64 | ok |
| polybenchGpu__CUDA__SYR2K__syr2k | _Z12syr2k_kerneliiffPfS_S_ | 126 | ok |
| polybenchGpu__CUDA__SYRK__syrk | _Z11syrk_kerneliiffPfS_ | 86 | ok |
