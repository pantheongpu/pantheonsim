# PTX coverage of PolyBench/GPU and Rodinia (dry run)

Corpus: 45 `.ptx` files from `nvcc -O3 -arch=sm_86 -ptx` (CUDA 13.2), 35 contain `.entry` kernels, 84 kernels, 50029 instructions.

**Translatable with no blocker: 83 of 84 kernels (98%).**

Assemble check (opt + llc gfx1030 on the AMD box): 35 of 35 generated modules assemble.


## Blocking ops, ranked

| rank | op (full opcode) | kernels containing it | kernels blocked by it alone | occurrences |
|---|---|---|---|---|
| 1 | `call.uni` | 1 | 0 | 2 |
| 2 | `func.aggregate-return` | 1 | 0 | 1 |

## Per op family

| family | kernels blocked |
|---|---|
| `call` | 1 |
| `func` | 1 |

## Per kernel

| file | kernel | instrs | status / blockers |
|---|---|---|---|
| gpu-rodinia__cuda__b+tree__kernel__kernel_gpu_cuda_wrapper | findK | 174 | ok |
| gpu-rodinia__cuda__b+tree__kernel__kernel_gpu_cuda_wrapper_2 | findRangeK | 183 | ok |
| gpu-rodinia__cuda__backprop__backprop_cuda | _Z22bpnn_layerforward_CUDAPfS_S_S_ii | 76 | ok |
| gpu-rodinia__cuda__backprop__backprop_cuda | _Z24bpnn_adjust_weights_cudaPfiS_iS_S_ | 78 | ok |
| gpu-rodinia__cuda__backprop__backprop_cuda_kernel | _Z22bpnn_layerforward_CUDAPfS_S_S_ii | 76 | ok |
| gpu-rodinia__cuda__backprop__backprop_cuda_kernel | _Z24bpnn_adjust_weights_cudaPfiS_iS_S_ | 78 | ok |
| gpu-rodinia__cuda__bfs__bfs | _Z6KernelP4NodePiPbS2_S2_S1_i | 53 | ok |
| gpu-rodinia__cuda__bfs__bfs | _Z7Kernel2PbS_S_S_i | 26 | ok |
| gpu-rodinia__cuda__cfd__euler3d | _Z25cuda_initialize_variablesiPf | 30 | ok |
| gpu-rodinia__cuda__cfd__euler3d | _Z24cuda_compute_step_factoriPfS_S_ | 52 | ok |
| gpu-rodinia__cuda__cfd__euler3d | _Z17cuda_compute_fluxiPiPfS0_S0_ | 674 | ok |
| gpu-rodinia__cuda__cfd__euler3d | _Z14cuda_time_stepiiPfS_S_S_ | 64 | ok |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z25cuda_initialize_variablesiPd | 30 | ok |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z24cuda_compute_step_factoriPdS_S_ | 52 | ok |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z17cuda_compute_fluxiPiPdS0_S0_ | 724 | ok |
| gpu-rodinia__cuda__cfd__euler3d_double | _Z14cuda_time_stepiiPdS_S_S_ | 64 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z25cuda_initialize_variablesiPf | 30 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z24cuda_compute_step_factoriPfS_S_ | 52 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z31cuda_compute_flux_contributionsiPfS_S_S_S_ | 77 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z17cuda_compute_fluxiPiPfS0_S0_S0_S0_S0_S0_ | 821 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d | _Z14cuda_time_stepiiPfS_S_S_ | 64 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z25cuda_initialize_variablesiPd | 30 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z24cuda_compute_step_factoriPdS_S_ | 52 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z31cuda_compute_flux_contributionsiPdS_S_S_S_ | 77 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z17cuda_compute_fluxiPiPdS0_S0_S0_S0_S0_S0_ | 882 | ok |
| gpu-rodinia__cuda__cfd__pre_euler3d_double | _Z14cuda_time_stepiiPdS_S_S_ | 64 | ok |
| gpu-rodinia__cuda__dwt2d__components | _Z21c_CopySrcToComponentsIfEvPT_S1_S1_Phi | 49 | ok |
| gpu-rodinia__cuda__dwt2d__components | _Z21c_CopySrcToComponentsIiEvPT_S1_S1_Phi | 42 | ok |
| gpu-rodinia__cuda__dwt2d__components | _Z20c_CopySrcToComponentIfEvPT_Phi | 32 | ok |
| gpu-rodinia__cuda__dwt2d__components | _Z20c_CopySrcToComponentIiEvPT_Phi | 29 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt53 | _ZN8dwt_cuda12fdwt53KernelILi192ELi8EEEvPKiPiiii | 1730 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt53 | _ZN8dwt_cuda12fdwt53KernelILi128ELi8EEEvPKiPiiii | 1724 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt53 | _ZN8dwt_cuda12fdwt53KernelILi64ELi8EEEvPKiPiiii | 1724 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt97 | _ZN8dwt_cuda12fdwt97KernelILi192ELi8EEEvPKfPfiii | 2543 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt97 | _ZN8dwt_cuda12fdwt97KernelILi128ELi6EEEvPKfPfiii | 2284 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__fdwt97 | _ZN8dwt_cuda12fdwt97KernelILi64ELi6EEEvPKfPfiii | 2284 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt53 | _ZN8dwt_cuda12rdwt53KernelILi192ELi8EEEvPKiPiiii | 2090 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt53 | _ZN8dwt_cuda12rdwt53KernelILi128ELi8EEEvPKiPiiii | 2084 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt53 | _ZN8dwt_cuda12rdwt53KernelILi64ELi8EEEvPKiPiiii | 2084 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt97 | _ZN8dwt_cuda12rdwt97KernelILi192ELi8EEEvPKfPfiii | 2934 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt97 | _ZN8dwt_cuda12rdwt97KernelILi128ELi6EEEvPKfPfiii | 2673 | ok |
| gpu-rodinia__cuda__dwt2d__dwt_cuda__rdwt97 | _ZN8dwt_cuda12rdwt97KernelILi64ELi6EEEvPKfPfiii | 2673 | ok |
| gpu-rodinia__cuda__gaussian__gaussian | _Z4Fan1PfS_ii | 31 | ok |
| gpu-rodinia__cuda__gaussian__gaussian | _Z4Fan2PfS_S_iii | 54 | ok |
| gpu-rodinia__cuda__hotspot3D__3D | _Z11hotspotOpt1PfS_S_fiiifffffff | 293 | ok |
| gpu-rodinia__cuda__hotspot__hotspot | _Z14calculate_tempiPfS_S_iiiiffffff | 162 | ok |
| gpu-rodinia__cuda__huffman__pack_kernels | _Z5pack2PjS_S_S_j | 140 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z10uniformAddPjS_iii | 39 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb1ELb0EEvPjPKjS0_iii | 123 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb1ELb1EEvPjPKjS0_iii | 125 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb0ELb0EEvPjPKjS0_iii | 113 | ok |
| gpu-rodinia__cuda__huffman__scan | _Z7prescanILb0ELb1EEvPjPKjS0_iii | 115 | ok |
| gpu-rodinia__cuda__huffman__scanLargeArray_kernel | _Z10uniformAddPjS_iii | 39 | ok |
| gpu-rodinia__cuda__huffman__vlc_kernel_sm64huff | _Z26vlc_encode_kernel_sm64huffPjPKjS1_S_S_S_S_S_ | 169 | ok |
| gpu-rodinia__cuda__lavaMD__kernel__kernel_gpu_cuda_wrapper | _Z15kernel_gpu_cuda7par_str7dim_strP7box_strP11FOUR_VECTORPd | 423 | ok |
| gpu-rodinia__cuda__lud__cuda__lud_kernel | _Z12lud_diagonalPfii | 319 | ok |
| gpu-rodinia__cuda__lud__cuda__lud_kernel | _Z13lud_perimeterPfii | 527 | ok |
| gpu-rodinia__cuda__lud__cuda__lud_kernel | _Z12lud_internalPfii | 93 | ok |
| gpu-rodinia__cuda__myocyte__main | _Z6kerneliPfS_S_S_ | 4824 | ok |
| gpu-rodinia__cuda__myocyte__main | _Z8solver_2iiPfS_S_S_S_S_S_S_S_ | 5841 | ok |
| gpu-rodinia__cuda__nn__nn_cuda | _Z6euclidP7latLongPfiff | 27 | ok |
| gpu-rodinia__cuda__nw__needle | _Z20needle_cuda_shared_1PiS_iiii | 547 | ok |
| gpu-rodinia__cuda__nw__needle | _Z20needle_cuda_shared_2PiS_iiii | 531 | ok |
| gpu-rodinia__cuda__nw__needle_kernel | _Z20needle_cuda_shared_1PiS_iiii | 547 | ok |
| gpu-rodinia__cuda__nw__needle_kernel | _Z20needle_cuda_shared_2PiS_iiii | 531 | ok |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z17find_index_kernelPdS_S_S_S_S_S_i | 46 | ok |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z24normalize_weights_kernelPdiS_S_S_Pi | 102 | ok |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z10sum_kernelPdi | 45 | ok |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_float_seq | _Z17likelihood_kernelPdS_S_S_S_PiS0_S_PhS_S_iiiiiiS0_S_ | 1048 | `call.uni`, `func.aggregate-return` |
| gpu-rodinia__cuda__particlefilter__ex_particle_CUDA_naive_seq | _Z6kernelPdS_S_S_S_S_i | 45 | ok |
| gpu-rodinia__cuda__pathfinder__pathfinder | _Z14dynproc_kerneliPiS_S_iiii | 93 | ok |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z7extractlPf | 17 | ok |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z7preparelPfS_S_ | 22 | ok |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z6reduceliiPfS_ | 347 | ok |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z4sradfiilPiS_S_S_PfS0_S0_S0_fS0_S0_ | 115 | ok |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z5srad2fiilPiS_S_S_PfS0_S0_S0_S0_S0_ | 72 | ok |
| gpu-rodinia__cuda__srad__srad_v1__main | _Z8compresslPf | 16 | ok |
| gpu-rodinia__cuda__srad__srad_v2__srad | _Z11srad_cuda_1PfS_S_S_S_S_iif | 218 | ok |
| gpu-rodinia__cuda__srad__srad_v2__srad | _Z11srad_cuda_2PfS_S_S_S_S_iiff | 119 | ok |
| gpu-rodinia__cuda__srad__srad_v2__srad_kernel | _Z11srad_cuda_1PfS_S_S_S_S_iif | 218 | ok |
| gpu-rodinia__cuda__srad__srad_v2__srad_kernel | _Z11srad_cuda_2PfS_S_S_S_S_iiff | 119 | ok |
| gpu-rodinia__cuda__streamcluster__streamcluster_cuda | _Z19kernel_compute_costiilP5PointiiPfS1_PiPb | 117 | ok |
| polybenchGpu__CUDA__DOITGEN__doitgen | _Z15doitgen_kernel1PfS_S_i | 70 | ok |
| polybenchGpu__CUDA__DOITGEN__doitgen | _Z15doitgen_kernel2PfS_S_i | 25 | ok |
