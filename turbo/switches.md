# Turbo and host-card switches

The environment variables Turbo reads that no other page describes. They are **developer switches, not a supported interface**:
each is explained only by the code that reads it, and any of them may change or go. `vgpu --mode turbo` needs none of them set.
The settings meant for use are in [docs/config.md](../docs/config.md). This list is the file each name is read in.

## `amd/src/amdcard_r30.inc`

`VGPU_ENTERPRISE_MODE`, `VGPU_HOST_GPU_AMD`, `VGPU_HOST_GPU_AMD_CHUNK_MIB`, `VGPU_HOST_GPU_AMD_DEVICE`, `VGPU_HOST_GPU_AMD_ROCM`, `VGPU_HOST_GPU_AMD_VERIFY`, `VGPU_HOST_GPU_AMD_WATCHDOG_S`, `VGPU_HOST_GPU_ATOL`, `VGPU_HOST_GPU_RTOL`, `VGPU_HOST_GPU_TOL_TYPE`

## `amd/src/amdcard_r33_delta.inc`

`VGPU_HOST_GPU_AMD_NOHASH`, `VGPU_HOST_GPU_ROUTE_DIR`

## `include/vgpu/amdcard_r33.hpp`

`VGPU_HOST_GPU_AMD_DELTA`, `VGPU_HOST_GPU_AMD_GATE`, `VGPU_HOST_GPU_AMD_GATE_CARDSTART`, `VGPU_HOST_GPU_AMD_GATE_FLOPS`, `VGPU_HOST_GPU_AMD_GATE_FLOP_NS`, `VGPU_HOST_GPU_AMD_GATE_LAUNCH_S`, `VGPU_HOST_GPU_AMD_GATE_LDS`, `VGPU_HOST_GPU_AMD_GATE_NS`, `VGPU_HOST_GPU_AMD_GATE_START_S`, `VGPU_HOST_GPU_AMD_ROUTE`

## `include/vgpu/amdcard_r37.hpp`

`VGPU_HOST_GPU_AMD_ADMIT`, `VGPU_HOST_GPU_AMD_QUEUE`, `VGPU_HOST_GPU_AMD_RESIDENT`

## `include/vgpu/exec/crew.hpp`

`VGPU_TURBO_CREW_SPIN_US`

## `include/vgpu/exec/ptx_host_kernels.inc`

`VGPU_TURBO_PTX_KERNELS`, `VGPU_TURBO_PTX_KERNELS_SCALAR`, `VGPU_TURBO_PTX_MISS`, `VGPU_TURBO_PTX_OTHER_BUILDS`

## `include/vgpu/exec/ptx_host_kernels_dec.inc`

`VGPU_TURBO_PTX_KERNELS_DEC`, `VGPU_TURBO_PTX_KERNELS_TRACE`

## `include/vgpu/exec/ptx_host_kernels_flash.inc`

`VGPU_TURBO_FLASH`, `VGPU_TURBO_FLASH_CHECK`, `VGPU_TURBO_FLASH_TEST_FLIP`, `VGPU_TURBO_FLASH_TRACE`

## `include/vgpu/exec/ptx_host_kernels_fp8.inc`

`VGPU_TURBO_FP8_GROUPED`, `VGPU_TURBO_FP8_GROUPED_CHECK`, `VGPU_TURBO_FP8_GROUPED_DUMP`, `VGPU_TURBO_FP8_GROUPED_SCALAR`, `VGPU_TURBO_FP8_GROUPED_TEST_FLIP`, `VGPU_TURBO_FP8_GROUPED_TRACE`

## `include/vgpu/exec/ptx_host_kernels_fp8b.inc`

`VGPU_TURBO_FP8_BATCHED`, `VGPU_TURBO_FP8_BATCHED_CHECK`, `VGPU_TURBO_FP8_BATCHED_DUMP`, `VGPU_TURBO_FP8_BATCHED_SCALAR`, `VGPU_TURBO_FP8_BATCHED_TEST_FLIP`, `VGPU_TURBO_FP8_BATCHED_TRACE`

## `include/vgpu/exec/ptx_host_kernels_oll.inc`

`VGPU_TURBO_OLL`, `VGPU_TURBO_OLL_CHECK`, `VGPU_TURBO_OLL_TEST_FLIP`, `VGPU_TURBO_OLL_TRACE`

## `include/vgpu/exec/ptx_host_kernels_oll40.inc`

`VGPU_TURBO_OLL40`, `VGPU_TURBO_OLL40_CARD`, `VGPU_TURBO_OLL40_CHECK`, `VGPU_TURBO_OLL40_ISA`, `VGPU_TURBO_OLL40_TEST_FLIP`, `VGPU_TURBO_OLL40_TRACE`, `VGPU_TURBO_PTX_KERNELS_LOG`

## `include/vgpu/exec/ptx_host_kernels_prefill.inc`

`VGPU_TURBO_PTX_PREFILL`, `VGPU_TURBO_PTX_PREFILL_ELEM`

## `include/vgpu/exec/ptx_hybrid.inc`

`VGPU_TURBO_PTXHYB`, `VGPU_TURBO_PTXHYB_CACHE`, `VGPU_TURBO_PTXHYB_CHECK`, `VGPU_TURBO_PTXHYB_CHECK_BLOCKS`, `VGPU_TURBO_PTXHYB_CXX`, `VGPU_TURBO_PTXHYB_FAULT`, `VGPU_TURBO_PTXHYB_JIT`, `VGPU_TURBO_PTXHYB_KEEP`, `VGPU_TURBO_PTXHYB_LOG`, `VGPU_TURBO_PTXHYB_MAX`, `VGPU_TURBO_PTXHYB_ONLY`, `VGPU_TURBO_PTXHYB_OPT`, `VGPU_TURBO_PTXHYB_PACK`, `VGPU_TURBO_PTXHYB_RULE`, `VGPU_TURBO_PTXHYB_TRACE`

## `include/vgpu/exec/turbo_counters.hpp`

`VGPU_TURBO_COUNTERS`

## `include/vgpu/host_gpu.hpp`

`VGPU_HOSTGPU_CAPTURE`

## `include/vgpu/host_gpu_ptxcard.hpp`

`VGPU_HOST_GPU_PARSE_ONCE`, `VGPU_HOST_GPU_PTXLLVM`

## `include/vgpu/host_gpu_r26_libs.hpp`

`VGPU_HOST_GPU_LIBS`, `VGPU_HOST_GPU_LIBS_FORCE`, `VGPU_HOST_GPU_LIBS_GEMM`, `VGPU_HOST_GPU_LIBS_HOST_CEIL`, `VGPU_HOST_GPU_LIBS_HOST_CEIL_FP8`, `VGPU_HOST_GPU_LIBS_LT`, `VGPU_HOST_GPU_LIBS_MIN_WORK`, `VGPU_HOST_GPU_LIBS_VERIFY`, `VGPU_HOST_GPU_LIBS_WARM_HOST_WORK`

## `include/vgpu/host_gpu_r27_jit.hpp`

`VGPU_HOST_GPU_JIT_WIDE`

## `include/vgpu/host_gpu_r28_defaults.hpp`

`VGPU_HOST_GPU_BIGCARD`, `VGPU_HOST_GPU_CALLABS`, `VGPU_HOST_GPU_CARDEDGES`, `VGPU_HOST_GPU_CARDHELP`, `VGPU_HOST_GPU_CARDREGS`, `VGPU_HOST_GPU_CARDSTORES`, `VGPU_HOST_GPU_CARDSTORES_ONCE`, `VGPU_HOST_GPU_COLD`, `VGPU_HOST_GPU_COLDROUTE`, `VGPU_HOST_GPU_CONVPLAN`, `VGPU_HOST_GPU_CUTGUARD`, `VGPU_HOST_GPU_ERGOCARD`, `VGPU_HOST_GPU_EVENTTIME`, `VGPU_HOST_GPU_FRONT`, `VGPU_HOST_GPU_GRAPHBOUND`, `VGPU_HOST_GPU_GRAPHPRED`, `VGPU_HOST_GPU_GRAPHSAME`, `VGPU_HOST_GPU_GRAPHSEG`, `VGPU_HOST_GPU_GRAPHSHAPE`, `VGPU_HOST_GPU_HOSTREG`, `VGPU_HOST_GPU_LATESITE`, `VGPU_HOST_GPU_LATETHREADS`, `VGPU_HOST_GPU_LAUNCHCOST`, `VGPU_HOST_GPU_LAUNCHLANE`, `VGPU_HOST_GPU_LAUNCHQ`, `VGPU_HOST_GPU_LIBS2_PLAN`, `VGPU_HOST_GPU_LOAD`, `VGPU_HOST_GPU_MEMTRACK_USER`, `VGPU_HOST_GPU_NOTICE`, `VGPU_HOST_GPU_PARSEAHEAD`, `VGPU_HOST_GPU_PINREAD`, `VGPU_HOST_GPU_PREFILL4`, `VGPU_HOST_GPU_PRINTQ`, `VGPU_HOST_GPU_PULLPIPE`, `VGPU_HOST_GPU_PUSHFILL`, `VGPU_HOST_GPU_ROUTE3_ASFIXED`, `VGPU_HOST_GPU_ROUTEFILE`, `VGPU_HOST_GPU_ROUTE_GATEBOUND`, `VGPU_HOST_GPU_ROUTE_SERVER`, `VGPU_HOST_GPU_SETTLE2`, `VGPU_HOST_GPU_TORCHHELP`, `VGPU_HOST_GPU_TRAIN`, `VGPU_HOST_GPU_VERIFY`, `VGPU_HOST_GPU_VERIFY_NARROW`, `VGPU_TURBO_CREW`

## `include/vgpu/host_gpu_r28_fusion.hpp`

`VGPU_HOST_GPU_FUSION`

## `include/vgpu/host_gpu_r28_lean.hpp`

`VGPU_HOST_GPU_LEAN`, `VGPU_HOST_GPU_PASSTHRU`

## `include/vgpu/host_gpu_r28_libs2.hpp`

`VGPU_HOST_GPU_LIBS2`, `VGPU_HOST_GPU_LIBS2_FORCE`, `VGPU_HOST_GPU_LIBS2_MIN_WORK`, `VGPU_HOST_GPU_LIBS2_VERIFY`

## `include/vgpu/host_gpu_r28_multi2.hpp`

`VGPU_HOST_GPU_MULTI2`, `VGPU_HOST_GPU_MULTI2_MIN_BYTES`, `VGPU_HOST_GPU_MULTI2_PEER`, `VGPU_HOST_GPU_MULTI3`, `VGPU_HOST_GPU_MULTIPOLICY`

## `include/vgpu/host_gpu_r28_parse1.hpp`

`VGPU_HOST_GPU_PARSE1`

## `include/vgpu/host_gpu_r28_passthru_graph.hpp`

`VGPU_HOST_GPU_GRAPH_COPY`

## `include/vgpu/host_gpu_r28_settle.hpp`

`VGPU_HOST_GPU_SETTLE2_SNAP`, `VGPU_HOST_GPU_SETTLE2_STAT`

## `include/vgpu/host_gpu_r28_torchk.hpp`

`VGPU_HOST_GPU_ALL`, `VGPU_HOST_GPU_ROUTE`, `VGPU_HOST_GPU_TORCHK`, `VGPU_HOST_GPU_TORCHK_ENGAGE`, `VGPU_HOST_GPU_TORCHK_NO_RULE`, `VGPU_HOST_GPU_TORCHK_SMALL`

## `include/vgpu/host_gpu_r29_ergo2.hpp`

`VGPU_HOST_GPU_ERGO2`, `VGPU_HOST_GPU_ROUTE3`, `VGPU_HOST_GPU_ROUTE3_ERGOCARD`

## `include/vgpu/host_gpu_r29_multi3.hpp`

`VGPU_HOST_GPU_MULTI3_GRANT`, `VGPU_HOST_GPU_MULTI3_P2P`, `VGPU_HOST_GPU_MULTI3_PRICE`

## `include/vgpu/host_gpu_r29_start.hpp`

`VGPU_HOST_GPU_START`

## `include/vgpu/host_gpu_r29_thin.hpp`

`VGPU_HOST_GPU_THIN`

## `include/vgpu/host_gpu_r30_firstfwd.hpp`

`VGPU_HOST_GPU_FIRSTFWD`, `VGPU_HOST_GPU_FIRSTFWD_CRASH`, `VGPU_HOST_GPU_FIRSTFWD_FALLBACK`, `VGPU_HOST_GPU_FIRSTFWD_NULL`

## `include/vgpu/host_gpu_r30_launch.hpp`

`VGPU_HOST_GPU_LAUNCH`

## `include/vgpu/host_gpu_r30_libq.hpp`

`VGPU_HOST_GPU_LIBQ`, `VGPU_HOST_GPU_LIBQ_LIB2`

## `include/vgpu/host_gpu_r30_libsame.hpp`

`VGPU_HOST_GPU_LIBS_SAME`

## `include/vgpu/host_gpu_r30_load.hpp`

`VGPU_HOST_GPU_WLOAD`, `VGPU_HOST_GPU_WLOAD_MIN`, `VGPU_HOST_GPU_WLOAD_THREADS`

## `include/vgpu/host_gpu_r30_ollbig.hpp`

`VGPU_HOST_GPU_LIBSPAN`, `VGPU_HOST_GPU_LOADALL`

## `include/vgpu/host_gpu_r31_sametf32.hpp`

`VGPU_HOST_GPU_LIBS_SAME_TF32`

## `include/vgpu/host_gpu_r32_allback.hpp`

`VGPU_HOST_GPU_ALLBACK`

## `include/vgpu/host_gpu_r32_wmapscan.hpp`

`VGPU_HOST_GPU_WMAPSCAN`

## `include/vgpu/host_gpu_r33_allback1.hpp`

`VGPU_HOST_GPU_ALLBACK_RECORD`

## `include/vgpu/host_gpu_r33_multi3chk.hpp`

`VGPU_HOST_GPU_MULTI3_CHECK`, `VGPU_HOST_GPU_MULTI3_CHECK_FAULT`, `VGPU_HOST_GPU_MULTI3_CHECK_MS`

## `include/vgpu/host_gpu_r33_parseahead.hpp`

`VGPU_HOST_GPU_PARSEAHEAD_MIB`, `VGPU_HOST_GPU_PARSEAHEAD_PICK`, `VGPU_HOST_GPU_PARSEAHEAD_POOL`, `VGPU_HOST_GPU_PARSEAHEAD_STATS`, `VGPU_HOST_GPU_PARSEAHEAD_THREADS`, `VGPU_HOST_GPU_PARSENEXT_MIB`

## `include/vgpu/host_gpu_r33_tf32prewarm.hpp`

`VGPU_HOST_GPU_LIBS_TF32_PREWARM`

## `include/vgpu/host_gpu_r33_tf32warm.hpp`

`VGPU_HOST_GPU_LIBS_TF32_WARM`

## `include/vgpu/host_gpu_r33_warmlock.hpp`

`VGPU_HOST_GPU_WARMLOCK`

## `include/vgpu/host_gpu_r34_coldstart.hpp`

`VGPU_HOST_GPU_COLDSTART_CAP_S`, `VGPU_HOST_GPU_COLDSTART_EXIT`, `VGPU_HOST_GPU_COLDSTART_IDLE`, `VGPU_HOST_GPU_COLDSTART_MIN_FREE_MIB`

## `include/vgpu/host_gpu_r34_graphbound.hpp`

`VGPU_HOST_GPU_GRAPHBOUND_FLOOR_S`, `VGPU_HOST_GPU_GRAPHBOUND_RATIO`

## `include/vgpu/host_gpu_r34_kahead.hpp`

`VGPU_HOST_GPU_SECONDRUN_AHEAD`

## `include/vgpu/host_gpu_r34_krent.hpp`

`VGPU_HOST_GPU_KRENT`, `VGPU_HOST_GPU_KRENT_GUARD`

## `include/vgpu/host_gpu_r34_launchcost.hpp`

`VGPU_HOST_GPU_LAUNCHCOST_PROF`

## `include/vgpu/host_gpu_r34_multipol.hpp`

`VGPU_HOST_GPU_MULTIPOLICY_GATE_C`, `VGPU_HOST_GPU_MULTIPOLICY_PEER`, `VGPU_HOST_GPU_MULTIPOLICY_PRICE`, `VGPU_HOST_GPU_MULTIPOLICY_RENT`

## `include/vgpu/host_gpu_r34_safewarm.hpp`

`VGPU_HOST_GPU_SAFEWARM`

## `include/vgpu/host_gpu_r34_secondrun.hpp`

`VGPU_HOST_GPU_SECONDRUN`, `VGPU_HOST_GPU_SECONDRUN_CAP_S`, `VGPU_HOST_GPU_SECONDRUN_CLI`

## `include/vgpu/host_gpu_r35_coldroute.hpp`

`VGPU_HOST_GPU_COLDROUTE_FINAL_S`, `VGPU_HOST_GPU_COLDROUTE_RETRY`

## `include/vgpu/host_gpu_r35_heapwarm.hpp`

`VGPU_HOST_GPU_HEAPWARM`, `VGPU_HOST_GPU_HEAPWARM_DELAY_MS`, `VGPU_HOST_GPU_HEAPWARM_MIB`, `VGPU_HOST_GPU_HEAPWARM_US`

## `include/vgpu/host_gpu_r35_settle.hpp`

`VGPU_HOST_GPU_FLOORAGAIN`, `VGPU_HOST_GPU_SETTLESCAN`, `VGPU_HOST_GPU_SIMFLOOR`

## `include/vgpu/host_gpu_r35_steadyload.hpp`

`VGPU_HOST_GPU_STEADYLOAD`

## `include/vgpu/host_gpu_r36_afterrun.hpp`

`VGPU_HOST_GPU_AFTERRUN`

## `include/vgpu/host_gpu_r36_cardmem.hpp`

`VGPU_HOST_GPU_CARDMEM`

## `include/vgpu/host_gpu_r36_cardstay.hpp`

`VGPU_HOST_GPU_CARDSTAY`

## `include/vgpu/host_gpu_r36_convhot.hpp`

`VGPU_HOST_GPU_CONVHOT`

## `include/vgpu/host_gpu_r36_cutver.hpp`

`VGPU_HOST_GPU_CUTVER`, `VGPU_HOST_GPU_CUTVER_DRIVER`, `VGPU_HOST_GPU_FIRSTFWD_MERC`, `VGPU_HOST_GPU_LIBCUDA`, `VGPU_HOST_GPU_ROUTE_ENDCOST`

## `include/vgpu/host_gpu_r36_frameworks.hpp`

`VGPU_HOST_GPU_FRAMEWORKS`

## `include/vgpu/host_gpu_r36_helper.hpp`

`VGPU_HOST_GPU_HELPER`, `VGPU_HOST_GPU_HELPER_AFTER`, `VGPU_HOST_GPU_HELPER_AUTO`, `VGPU_HOST_GPU_HELPER_CARD_S`, `VGPU_HOST_GPU_HELPER_DIR`

## `include/vgpu/host_gpu_r36_helperlibs.hpp`

`VGPU_HOST_GPU_HELPER_LIBS`

## `include/vgpu/host_gpu_r36_keephuge.hpp`

`VGPU_HOST_GPU_KEEPHUGE`

## `include/vgpu/host_gpu_r36_launchpath.hpp`

`VGPU_HOST_GPU_LAUNCHPATH`

## `include/vgpu/host_gpu_r36_libs2more.hpp`

`VGPU_HOST_GPU_LIBS2_MORE_DNN`

## `include/vgpu/host_gpu_r36_newlen.hpp`

`VGPU_HOST_GPU_NEWLEN_STATS`, `VGPU_HOST_GPU_NEWLEN_STATS_US`, `VGPU_HOST_GPU_PARSEKEEP`, `VGPU_HOST_GPU_PARSENEXT`

## `include/vgpu/host_gpu_r36_plancache.hpp`

`VGPU_HOST_GPU_PLAN_KEEP`

## `include/vgpu/host_gpu_r36_queues.hpp`

`VGPU_HOST_GPU_DEFAULTS`, `VGPU_HOST_GPU_QUEUES`

## `include/vgpu/host_gpu_r36_router.hpp`

`VGPU_HOST_GPU_GRAPHWHOLE`, `VGPU_HOST_GPU_HOSTMEMO`, `VGPU_HOST_GPU_ROUTE_EXITCOST`

## `include/vgpu/host_gpu_r36_spkeep.hpp`

`VGPU_HOST_GPU_LIBS2_MORE`, `VGPU_HOST_GPU_LIBS2_MORE_FLAT`, `VGPU_HOST_GPU_LIBS2_MORE_SPARSE`

## `include/vgpu/host_gpu_r36_torchdec.hpp`

`VGPU_HOST_GPU_HELPKEEP`, `VGPU_HOST_GPU_LAUNCHREP`

## `include/vgpu/host_gpu_r36_torchfirst.hpp`

`VGPU_HOST_GPU_TORCHFIRST`

## `include/vgpu/host_gpu_r36_train.hpp`

`VGPU_HOST_GPU_TRAIN_BN`, `VGPU_HOST_GPU_TRAIN_PLAN`

## `include/vgpu/host_gpu_r36_unback.hpp`

`VGPU_HOST_GPU_UNBACK`, `VGPU_HOST_GPU_UNBACK_FILL`

## `include/vgpu/host_gpu_r37_drvpath.hpp`

`VGPU_HOST_GPU_DRVPATH`, `VGPU_HOST_GPU_DRVSTREAM`

## `include/vgpu/host_gpu_r37_firstuse.hpp`

`VGPU_HOST_GPU_ROUTE_FIRSTUSE`

## `include/vgpu/host_gpu_r37_fwspeed.hpp`

`VGPU_HOST_GPU_FWSPEED`

## `include/vgpu/host_gpu_r37_libstay.hpp`

`VGPU_HOST_GPU_LIBSTAY`

## `include/vgpu/host_gpu_r38_bigroute.hpp`

`VGPU_HOST_GPU_BIGROUTE`

## `include/vgpu/host_gpu_r38_firstreq.hpp`

`VGPU_HOST_GPU_CARDKEEP`, `VGPU_HOST_GPU_WARMAPPEND`

## `include/vgpu/host_gpu_r38_histroute.hpp`

`VGPU_HOST_GPU_HISTROUTE`

## `include/vgpu/host_gpu_r38_ltqueue.hpp`

`VGPU_HOST_GPU_LTQUEUE`

## `include/vgpu/host_gpu_r38_notice.hpp`

`VGPU_HOST_GPU_NOTICE_AFTER_S`

## `include/vgpu/host_gpu_r38_readq.hpp`

`VGPU_HOST_GPU_READQ`

## `include/vgpu/host_gpu_r38_routekey.hpp`

`VGPU_HOST_GPU_ROUTEKEY`

## `include/vgpu/host_gpu_r38_sibling.hpp`

`VGPU_HOST_GPU_SIBLING`

## `include/vgpu/host_gpu_r38_split.hpp`

`VGPU_HOST_GPU_SPLIT`, `VGPU_HOST_GPU_SPLIT_AFTER`, `VGPU_HOST_GPU_SPLIT_CARD_MIB`, `VGPU_HOST_GPU_SPLIT_HOST_MIB`, `VGPU_HOST_GPU_SPLIT_LOSS`, `VGPU_HOST_GPU_SPLIT_LOSS_MS`, `VGPU_HOST_GPU_SPLIT_MOVE`

## `include/vgpu/host_gpu_r38_trial.hpp`

`VGPU_HOST_GPU_TRIALBOUND`

## `include/vgpu/host_gpu_r38_warmbits.hpp`

`VGPU_HOST_GPU_COLDSTART`, `VGPU_HOST_GPU_LIBS_WARM`, `VGPU_HOST_GPU_WARMBITS`

## `include/vgpu/host_gpu_r39_fliplist.hpp`

`VGPU_HOST_GPU_FLIPLIST`

## `include/vgpu/host_gpu_r39_ltrow.hpp`

`VGPU_HOST_GPU_LTROW`

## `include/vgpu/host_gpu_r39_rent.hpp`

`VGPU_HOST_GPU_ROUTE_CARDOPEN`, `VGPU_HOST_GPU_ROUTE_RENT`

## `include/vgpu/host_gpu_r39_rpcmov.hpp`

`VGPU_HOST_GPU_RPCMOV`

## `include/vgpu/host_gpu_r39_samecode.hpp`

`VGPU_HOST_GPU_SAMECODE`

## `include/vgpu/host_gpu_r39_tmap.hpp`

`VGPU_HOST_GPU_TMAP`

## `include/vgpu/host_gpu_r39_trialahead.hpp`

`VGPU_HOST_GPU_TRIALAHEAD`

## `include/vgpu/host_gpu_resident.hpp`

`VGPU_HOST_GPU_MEMTRACK`, `VGPU_HOST_GPU_WATCH`

## `include/vgpu/runtime/host_gpu_r28_fusion_cpu.hpp`

`VGPU_HOST_GPU_FUSION_COUNTS`

## `include/vgpu/runtime/turbo_cat.hpp`

`VGPU_TURBO_CAT`, `VGPU_TURBO_CAT_TRACE`, `VGPU_TURBO_CAT_VERIFY`

## `include/vgpu/runtime/turbo_copy.hpp`

`VGPU_TURBO_COPY`, `VGPU_TURBO_COPY_TRACE`, `VGPU_TURBO_COPY_VERIFY`

## `include/vgpu/runtime/turbo_route.hpp`

`VGPU_TURBO_ROUTE`, `VGPU_TURBO_ROUTE_TRACE`, `VGPU_TURBO_ROUTE_VERIFY`

## `include/vgpu/sass/fp4_direct.hpp`

`VGPU_TURBO_FP4_CHECK`, `VGPU_TURBO_FP4_DIRECT`, `VGPU_TURBO_FP4_TRACE`

## `include/vgpu/sass/fp4_gemm_direct.hpp`

`VGPU_TURBO_FP4_GEMM_CHECK`, `VGPU_TURBO_FP4_GEMM_DIRECT`, `VGPU_TURBO_FP4_GEMM_ZROWS`

## `include/vgpu/sass/small_direct.hpp`

`VGPU_TURBO_SMALL`, `VGPU_TURBO_SMALL_CHECK`, `VGPU_TURBO_SMALL_MT`, `VGPU_TURBO_SMALL_RUN`, `VGPU_TURBO_SMALL_TRACE`

## `include/vgpu/simd/turbo_amx.hpp`

`VGPU_TURBO_AMX`

## `include/vgpu/simd/turbo_fp4_gemm.hpp`

`VGPU_TURBO_FP4_GEMM_FMA`

## `include/vgpu/simd/turbo_gemm16.hpp`

`VGPU_TURBO_GEMM16_ALIGN`, `VGPU_TURBO_GEMM16_BLOCKED`, `VGPU_TURBO_GEMM16_FMA`, `VGPU_TURBO_NN_ROWS_MIN`, `VGPU_TURBO_NN_ROWS_PARTS`

## `include/vgpu/simd/turbo_gemm16_view.hpp`

`VGPU_TURBO_GEMM16_TRACE`, `VGPU_TURBO_GEMM16_VIEW`

## `include/vgpu/simd/turbo_gemv_mt.hpp`

`VGPU_TURBO_POOL_SPIN_US`

## `include/vgpu/simd/turbo_sdpa.hpp`

`VGPU_TURBO_GATTN_FAST`, `VGPU_TURBO_GATTN_KEEP_MB`

## `include/vgpu/simd/turbo_vexp.hpp`

`VGPU_TURBO_VEXP`

## `nvidia/src/cublas_api.cpp`

`VGPU_HOST_GPU_SMALL_GEMM`, `VGPU_TURBO_GEMV_TRACE`, `VGPU_TURBO_GEMV_VIEW`

## `nvidia/src/cublas_card_verify.inc`

`VGPU_HOST_GPU_GEMM_VERIFY`

## `nvidia/src/cudnn_backend.cpp`

`VGPU_TURBO_GATTN`, `VGPU_TURBO_GATTN_MIN`, `VGPU_TURBO_SWA`, `VGPU_TURBO_SWA_TRACE`

## `nvidia/src/cudnn_gattn_view.inc`

`VGPU_TURBO_GATTN_VIEW`

## `nvidia/src/cudnn_r29_ergo2.inc`

`VGPU_TURBO_GATTN_TRACE`

## `nvidia/src/cudnn_sdpa_exact.inc`

`VGPU_TURBO_SDPA_EXACT`, `VGPU_TURBO_SDPA_EXACT_TRACE`

## `nvidia/src/fatbin_sass.cpp`

`VGPU_HOST_GPU_LAZY_IMAGES`

## `nvidia/src/runtime_r26_graph.inc`

`VGPU_HOST_GPU_GRAPH_PDL`

## `src/cli/mode.cpp`

`VGPU_ENTERPRISE_DEV_ROOT`, `VGPU_ENTERPRISE_NVIDIA_DEV`, `VGPU_HOST_GPU_HISTORY`, `VGPU_HOST_GPU_MIN_THREADS`, `VGPU_HOST_GPU_MIN_WORK`

## `src/core/memory.cpp`

`VGPU_TURBO_MAPPED_LOOKUP`

## `src/runtime/host_gpu.cpp`

`VGPU_HOST_GPU_ALT`, `VGPU_HOST_GPU_ALT_MIB`, `VGPU_HOST_GPU_ATOMICS`, `VGPU_HOST_GPU_COOP`, `VGPU_HOST_GPU_DEVICES`, `VGPU_HOST_GPU_DIV`, `VGPU_HOST_GPU_EARLY_POLICY`, `VGPU_HOST_GPU_FAST_KEEP`, `VGPU_HOST_GPU_FIRST_BIG`, `VGPU_HOST_GPU_FIT`, `VGPU_HOST_GPU_FP4_ORDER`, `VGPU_HOST_GPU_GEMM`, `VGPU_HOST_GPU_GEMM_MARGIN`, `VGPU_HOST_GPU_GEMM_MIN_WORK`, `VGPU_HOST_GPU_HISTORY_CARD`, `VGPU_HOST_GPU_HOME_FAST`, `VGPU_HOST_GPU_HOSTMAP`, `VGPU_HOST_GPU_IMAGE_RENT`, `VGPU_HOST_GPU_KEEP`, `VGPU_HOST_GPU_MAX_MIB`, `VGPU_HOST_GPU_NO_FIRST_LAUNCH`, `VGPU_HOST_GPU_OPS_MARGIN`, `VGPU_HOST_GPU_PIPE`, `VGPU_HOST_GPU_PIPE_THREADS`, `VGPU_HOST_GPU_POLICY_COST`, `VGPU_HOST_GPU_PRESTART`, `VGPU_HOST_GPU_PROC_VERSION`, `VGPU_HOST_GPU_PTXK_ORDER`, `VGPU_HOST_GPU_PTX_CARD`, `VGPU_HOST_GPU_PTX_CHECK`, `VGPU_HOST_GPU_PTX_DUMP`, `VGPU_HOST_GPU_PTX_RECORD`, `VGPU_HOST_GPU_PTX_STREAK`, `VGPU_HOST_GPU_PTX_VARIABLES`, `VGPU_HOST_GPU_PULL_RELEASE`, `VGPU_HOST_GPU_PUSH_RENT`, `VGPU_HOST_GPU_RATES`, `VGPU_HOST_GPU_SAMPLE`, `VGPU_HOST_GPU_SAMPLE_BLOCK`, `VGPU_HOST_GPU_SAMPLE_STARTED`, `VGPU_HOST_GPU_SHARE_KEEP`, `VGPU_HOST_GPU_SHORT`, `VGPU_HOST_GPU_SIM_NAMES`, `VGPU_HOST_GPU_SQRT`, `VGPU_HOST_GPU_START_COST`, `VGPU_HOST_GPU_START_LAUNCHES`, `VGPU_HOST_GPU_START_NICE`, `VGPU_HOST_GPU_START_REPEATS`, `VGPU_HOST_GPU_STATIC`, `VGPU_HOST_GPU_STREAK`, `VGPU_HOST_GPU_TIMEOUT`, `VGPU_HOST_GPU_TRACE`, `VGPU_HOST_GPU_TURBO_OFF`, `VGPU_HOST_GPU_VMM`, `VGPU_HOST_GPU_WIDER`, `VGPU_HOST_GPU_WMAPSCAN_STATS`, `VGPU_HOST_GPU_WRITE_THROUGH`

## `src/runtime/host_gpu_cardops.inc`

`VGPU_HOST_GPU_FP4`, `VGPU_HOST_GPU_OPS`, `VGPU_HOST_GPU_OPS_MIN_WORK`, `VGPU_HOST_GPU_SDPA`, `VGPU_HOST_GPU_SUMS`

## `src/runtime/host_gpu_r26_all_members.inc`

`VGPU_HOST_GPU_STEADY`

## `src/runtime/host_gpu_r26_big_members.inc`

`VGPU_HOST_GPU_SPREAD`, `VGPU_HOST_GPU_SPREAD_ALWAYS`, `VGPU_HOST_GPU_SPREAD_CARDS`, `VGPU_HOST_GPU_SPREAD_MIB`

## `src/runtime/host_gpu_r26_graph.inc`

`VGPU_HOST_GPU_GRAPH_WHY`

## `src/runtime/host_gpu_r26_graph_members.inc`

`VGPU_HOST_GPU_BATCH`, `VGPU_HOST_GPU_GRAPH`, `VGPU_HOST_GPU_GRAPH_VERIFY`, `VGPU_HOST_GPU_GRAPH_VERIFY_SIDE`

## `src/runtime/host_gpu_r26_libs_members.inc`

`VGPU_HOST_GPU_LIBS_WS_MIB`

## `src/runtime/host_gpu_r27_route_members.inc`

`VGPU_HOST_GPU_ROUTE_ABORT`, `VGPU_HOST_GPU_ROUTE_BUDGET`, `VGPU_HOST_GPU_ROUTE_GATE`, `VGPU_HOST_GPU_ROUTE_GATEBOUND_CARD_FLOOR_S`, `VGPU_HOST_GPU_ROUTE_GATEBOUND_FLOOR_S`, `VGPU_HOST_GPU_ROUTE_GATEBOUND_RATIO`, `VGPU_HOST_GPU_ROUTE_GATE_MAX_S`, `VGPU_HOST_GPU_ROUTE_GATE_S`, `VGPU_HOST_GPU_ROUTE_LOAD_BUDGET`, `VGPU_HOST_GPU_ROUTE_LOG`, `VGPU_HOST_GPU_ROUTE_MIX`, `VGPU_HOST_GPU_ROUTE_MIX_MARGIN`, `VGPU_HOST_GPU_ROUTE_PRIOR_UNIT_S`, `VGPU_HOST_GPU_ROUTE_PULL_GBS`, `VGPU_HOST_GPU_ROUTE_WINDOW`

## `src/runtime/host_gpu_r27_vars_members.inc`

`VGPU_HOST_GPU_LIVE_SUM`, `VGPU_HOST_GPU_VARS_MOVE`

## `src/runtime/host_gpu_r28_cold_members.inc`

`VGPU_HOST_GPU_CARDKEEP_QUIET`, `VGPU_HOST_GPU_CARDKEEP_SETTLED`, `VGPU_HOST_GPU_CARDNEXT`, `VGPU_HOST_GPU_COLD_HOLD`, `VGPU_HOST_GPU_COLD_LOG`, `VGPU_HOST_GPU_COLD_SPLIT`, `VGPU_HOST_GPU_COLD_THREADS`, `VGPU_HOST_GPU_COLD_WAIT`

## `src/runtime/host_gpu_r28_launchq_members.inc`

`VGPU_HOST_GPU_LAUNCHQ_HIST`, `VGPU_HOST_GPU_LAUNCHQ_PROF`, `VGPU_HOST_GPU_LAUNCHQ_PROF_FILE`

## `src/runtime/host_gpu_r28_libs2_members.inc`

`VGPU_HOST_GPU_LIBS2_CONV_MATH`

## `src/runtime/host_gpu_r28_load_rt.inc`

`VGPU_HOST_GPU_LOAD_THREADS`, `VGPU_HOST_GPU_LOAD_WAIT`

## `src/runtime/host_gpu_r28_memtrack_members.inc`

`VGPU_HOST_GPU_MEMTRACK_TEST`

## `src/runtime/host_gpu_r28_passthru_members.inc`

`VGPU_HOST_GPU_PASSTHRU_N`

## `src/runtime/host_gpu_r28_prefill_members.inc`

`VGPU_HOST_GPU_PREFILL120`, `VGPU_HOST_GPU_PREFILL120_MIN`

## `src/runtime/host_gpu_r28_route2_members.inc`

`VGPU_HOST_GPU_COLDROUTE_CARD_RATIO`, `VGPU_HOST_GPU_ROUTE2`, `VGPU_HOST_GPU_ROUTE2_IDLE_S`, `VGPU_HOST_GPU_ROUTE2_LIB_CALLS`, `VGPU_HOST_GPU_ROUTE2_MARGIN`, `VGPU_HOST_GPU_ROUTE2_RETRY`, `VGPU_HOST_GPU_ROUTE2_TRIAL_FLOOR_S`, `VGPU_HOST_GPU_ROUTE2_TRIAL_HARD`, `VGPU_HOST_GPU_ROUTE2_TRIAL_ONETIME`, `VGPU_HOST_GPU_ROUTE2_TRIAL_PACE`, `VGPU_HOST_GPU_ROUTE2_TRIAL_RATIO`, `VGPU_HOST_GPU_ROUTE2_TRIAL_SHARE`, `VGPU_HOST_GPU_ROUTE2_WARM_CALLS`, `VGPU_HOST_GPU_ROUTE3_AGAIN_MIN_FRAC`, `VGPU_HOST_GPU_ROUTE3_CARDBACK`, `VGPU_HOST_GPU_ROUTE3_CARDBACK_FLOOR_S`, `VGPU_HOST_GPU_ROUTE3_ELIG_SHARE`, `VGPU_HOST_GPU_ROUTE3_LOAD_PEAK`, `VGPU_HOST_GPU_ROUTE3_LOAD_SHARE`, `VGPU_HOST_GPU_ROUTE3_RETRY_RATIO`, `VGPU_HOST_GPU_ROUTE3_SKIP_RATIO`

## `src/runtime/host_gpu_r29_verify_members.inc`

`VGPU_HOST_GPU_VERIFY_NARROW_MAX`

## `src/runtime/host_gpu_r30_router_members.inc`

`VGPU_HOST_GPU_ROUTE3_AGAIN_RATIO`, `VGPU_HOST_GPU_ROUTE3_ASFIXED_FIRST`, `VGPU_HOST_GPU_ROUTE3_ASFIXED_LIB`, `VGPU_HOST_GPU_ROUTE3_ASFIXED_PROBE`, `VGPU_HOST_GPU_ROUTE3_COLD_MIN_UNITS`

## `src/runtime/host_gpu_r34_kahead_members.inc`

`VGPU_HOST_GPU_SECONDRUN_AHEAD_MIB`

## `src/runtime/host_gpu_r36_helper.inc`

`VGPU_HOST_GPU_HELPER_IDLE_S`

## `src/runtime/host_gpu_r36_newlen_members.inc`

`VGPU_HOST_GPU_GRAPHFIRST`

## `src/runtime/host_gpu_r36_router_members.inc`

`VGPU_HOST_GPU_ROUTE_EXIT_S`

## `src/runtime/host_gpu_r37_libresolve.inc`

`VGPU_HOST_GPU_LIBS2_DIR`, `VGPU_HOST_GPU_LIBS_DIR`

## `src/runtime/host_gpu_r38_smallbig_members.inc`

`VGPU_HOST_GPU_LIBSTORES`

## `src/runtime/host_gpu_r39_trialahead_members.inc`

`VGPU_HOST_GPU_TRIALAHEAD_CAP_S`, `VGPU_HOST_GPU_TRIALAHEAD_MIN_FREE_MIB`

## `src/runtime/runtime.cpp`

`VGPU_HOST_GPU_TURBO_COPY`, `VGPU_HOST_GPU_TURBO_ROUTE`

## `src/sass/exec.cpp`

`VGPU_LAUNCH_SETUP`

## `src/sass/jit.cpp`

`VGPU_TURBO_JITEXIT`

## `src/simd/lanes_turbo.cpp`

`VGPU_TURBO_CPU`, `VGPU_TURBO_CPU_LEVEL`

## `tools/turbo-error/cases_cpuamx.cpp`

`VGPU_TURBO_NN_ROWS`
