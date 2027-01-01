# Round 31 part C (same35, patch 0114): a narrower exact rule for qwen3.5:35b-a3b

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r31-same35`, off `r30-extras` 1f1c4f4e. Question (ROUND31.md, part C): `VGPU_HOST_GPU_LIBS_SAME` (0108) makes qwen3.5:35b-a3b bit-exact
with native on the card path, but costs mini-B decode 30%. What is the smallest rule that still gives native's text on the 35b and costs mini-B
2% or less?

**Answer.** Only one class of library call matters: **f32 products that the program lets run at reduced precision** (here Ollama's
`cublasSgemm` with the handle in `CUBLAS_TF32_TENSOR_OP_MATH`). All 78 of the 35b's library calls are in that class, and none of mini-B's
12,903 are (mini-B makes only f16 products with `CUBLAS_COMPUTE_32F` in the default math mode). The new switch
**`VGPU_HOST_GPU_LIBS_SAME_TF32=1`** (off by default) sends only that class to the card's library, with LIBS_SAME's treatment (no minimum work,
no measured rule, no old way while a shape warms or the driver starts). Every other call keeps the defaults. With it, the 35b is bit for bit
native (2/2 runs, deviation 0) and mini-B is unchanged (the switch touches 0 of its calls; timings below).

## 1. Rig and builds

- g7e.4xlarge, us-west-2 (i-0xxxxxxxxxxxxxxxx): RTX PRO 6000 Blackwell Server Edition (sm_120), driver 620.70.10, 16 vCPUs, CUDA 13.0
  (cuBLAS 13.1.1, the same one Ollama bundles). Ollama v0.40.21, qwen3.5:35b-a3b, `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`, profile
  `nvidia/rtx-pro-6000-server`.
- Builds (`scripts/r30-moe35/build.sh`, Release, `-DVGPU_LTO=OFF`): `base` = r30-extras 1f1c4f4e; `fix` = + 0114 (ca3d602a).

## 2. Decides: which products differ, per op class (build `base`, `same35-r31-data/decide`)

Method (`scripts/r31-same35/decide.sh`, `classes.py`): `VGPU_HOST_GPU_LIBS_SAME=1` (every call offered, minimum work 0) +
`VGPU_HOST_GPU_LIBS_VERIFY=1` (the card's cuBLAS and the shim both compute each call, compared element by element) + `VGPU_HOST_GPU_LOG=1`.
The card's own cuBLAS logs each call (`CUBLAS_LOGINFO_DBG=1`: function, A type, compute type, the handle's math mode), and the verify lines
are classed in order (78 = 78 and 3,472 = 3,472 lines paired).

| workload | function | A type | compute | math mode | calls | calls differing | elements differing / compared | worst relative |
|---|---|---|---|---|---:|---:|---|---:|
| 35b-a3b (probe, 20 tokens) | cublasGemmEx (from Sgemm) | f32 | 32F | **TF32_TENSOR_OP** | 78 | 78 | 597,001 / 619,164 (96%) | 3.6e-05 |
| mini-B | cublasGemmEx | f16 | 32F | DEFAULT | 3,268 | 2,545 | 144,932 / 31,660,832 (0.46%) | 0.159 (f16 last bit of small values) |
| mini-B | cublasGemmStridedBatchedEx | f16 | 32F | DEFAULT | 204 | 108 | 2,999 / 5,001,216 (0.06%) | 9.8e-04 |

- Native mini-B's own cuBLAS log (`mini-native.cblog`, not kept: 62 MB): 12,903 products, every one f16 / `CUBLAS_COMPUTE_32F` /
  `CUBLAS_DEFAULT_MATH`; no f32 product, no TF32 mode, no direct cuBLASLt call.
- The 35b's TF32 products differ from the shim's in almost every element (another arithmetic, not a summation order), and that is what tips the
  router's top-k and then token 14 (turbo/docs/moe35-r30.md). mini-B's f16 products differ in the last bit of the f16 result for <0.5% of elements;
  mini-B's output is not native's with or without LIBS_SAME (r30), so sending them to the card buys nothing visible.
- So the rule: force only the reduced-precision f32 class. It covers 78/78 of the 35b's calls and 0/12,903 of mini-B's. A rule by shape (only the
  router GEMM, 256 x 62 x 2048) would not do: r30's rows show the small 1 x 4 x 2048 products also move the logits (LIBS_WARM=0 alone, which
  gives the card only the 39 big ones, still flips token 14).

## 3. The rule: VGPU_HOST_GPU_LIBS_SAME_TF32 (patch 0114)

- `turbo/files/include/vgpu/host_gpu_r31_sametf32.hpp` (no driver): the switch (through `r28_env_with`, so DEFAULTS=0 restores it if main
  makes it a default) and the class: a cuBLAS product with f32 A and B and either the handle's math mode bit 0 (`CUBLAS_TF32_TENSOR_OP_MATH` or
  the old `CUBLAS_TENSOR_OP_MATH`, as the shim's own `gemm_input_rounding` reads it; not under `CUBLAS_COMPUTE_32F_PEDANTIC`) or a
  `CUBLAS_COMPUTE_32F_FAST_TF32/_FAST_16F/_FAST_16BF` compute type; or a cuBLASLt matmul with one of those compute types.
- 0114 hunks:
  - `host_gpu_r26_libs.hpp`: `LibSwitches::same_tf32`, and `lib_forced(switches, call)` = `force || (same_tf32 && class)`;
  - `host_gpu_r26_libs.inc` (`Runtime::lib_call`): the minimum work skipped for a forced call; a counter;
  - `host_gpu_r26_libs_members.inc`: `lib_forced` replaces `libs.force` at the three places (measured rule, driver still starting, warm old way);
    a summary line `host_gpu_libsame_tf32: on=1 force=<0|1> calls=<n>` when the switch is on;
  - `nvidia/src/cublas_r26_libs.inc` (`r26_gemm`): a call of the class is built at any size;
  - `host_gpu_warm_exit.cu` + `run_host_gpu_warm_exit_stub.sh` step 6 (stand-in driver and cuBLAS): with the switch, the two TF32 products (16^3
    under the minimum work, 48^3 of a new shape) go to the card's library and only they (the f16 new shapes still warm the old way); without it
    the 16^3 one is not offered.
- Unit test `tests/unit/test_turbo_sametf32_r31.cpp` (added to `.github/workflows/turbo.yml`).
- Not changed (as LIBS_SAME): calls under stream capture, the router's CPU policy, ALL's held product without TORCHK; libs2 (cuDNN etc.) is
  not touched by this switch (LIBS_SAME still covers it).

## 4. Checks (build `fix`, `same35-r31-data/check`, `scripts/r31-same35/check.sh`)

qwen3.5:35b-a3b, the r30 probe (66-token prompt, raw, greedy, 20 tokens, top-5 logprobs, no warm-up, a fresh server and route dir each):

| variant | first token != native | token-0 dev | max dev | cuBLAS card/rule/refused | warm_calls | libsame_tf32 calls |
|---|---|---:|---:|---|---:|---:|
| native | none | 0 | 0 | | | |
| fix, 0090 defaults | 14 ("The" -1.6116 / "In" -1.6403) | 0.0221 | 0.0400 | 26/0/0 | 13 | - |
| **fix + LIBS_SAME_TF32=1 (a)** | **none** | **0** | **0** | 78/0/0 | 0 | 78 |
| **fix + LIBS_SAME_TF32=1 (b)** | **none** | **0** | **0** | 78/0/0 | 0 | 78 |
| fix, DEFAULTS=0 (control) | 14 | 0.0449 | 0.0483 | 36/0/0 | 2 | - |

Library time with the switch: 0.287 s for 78 calls (the first-call loads now on the calling thread, as LIBS_SAME; r30 measured the 35b prefill
+0.24 s and the request +2.4% for that).

mini-B (`ab26.py`, r30 abmini's command; 2 warm rounds not kept, 5 kept, alternating; medians (range)):

| variant | whole s | prefill s | decode tok/s | output = native | cuBLAS card/rule/refused | libsame_tf32 calls |
|---|---|---|---|---|---|---:|
| native | 4.843 (4.833-5.146) | 1.757 (1.755-1.763) | 49.09 (48.89-49.28) | 5/5 | - | - |
| dflt | 5.845 (5.756-12.860) | 1.056 (1.046-6.319) | 14.61 (11.28-15.13) | 0/5 | 0/0/1 (see below) | - |
| dflt2 (A/A) | 5.844 (5.796-8.237) | 1.085 (1.050-2.030) | 14.61 (11.50-15.07) | 0/5 | 0/0/1 | - |
| **tf32** | **5.874** (5.851-8.278) | 1.054 (1.032-2.025) | **14.49** (11.39-14.57) | 0/5 | 0/0/1 | **0** |
| old (DEFAULTS=0) | 6.172 (6.150-6.953) | 1.365 (1.358-1.621) | 14.50 (11.52-14.64) | 0/5 | 1658/150/0 | - |

- tf32 against dflt: decode -0.8%, whole +0.5% (A/A 0.0% / 0.0%): within the 2% budget. The switch forced 0 calls (`host_gpu_libsame_tf32:
  calls=0` in every run), so the difference is noise and the predicate's check.
- **Finding for main (not this patch):** in these ab26 runs, under the 0090 defaults (dflt, dflt2 and tf32 alike), the card's cuBLAS did not load
  (`host_gpu_libs: on=1 loaded=0 ... why=cublasCreate failed`), so every mini-B product stayed on the host; DEFAULTS=0 loaded it (1,658 card
  calls). The decides run of the same build and command outside ab26 (`decide/mini-dflt.summary`, VGPU_HOST_GPU_LOG=1) loaded it (11,312 card
  calls). Not traced. r30's abmini on the us-east-2 rig had it loaded (1,772 card calls), so the mini-B dflt row here is not r30's row.

## 5. Proofs (build `fix`)

- `test_turbo_sametf32_r31`, `test_turbo_libsame_r30`, `test_turbo_r26_libs`: 3/3 passed (`check/unit.log`).
- `run_host_gpu_warm_exit_stub.sh` with the new step 6: rc=0, PASS (`check/warm_exit.log`).
- `turbo/tools/check.sh`: the layer reproduces public (615 files).
- Not run (wrap-up): the full unit lists, the other stand-in suites, the 140-file proof. 0114 changes nothing unless the switch is set, except
  the `lib_forced` calls that equal `libs.force` when it is off.

## 6. Recommendation and what was not tested

- `VGPU_HOST_GPU_LIBS_SAME_TF32`: **recommend on by default** at the fold (main decides). It makes the 35b native's text for the cost LIBS_SAME
  has there (+2.4% of the request), and touches no call of mini-B, so mini-B pays nothing. A program that asks for TF32 f32 products gets the
  card's TF32 arithmetic instead of the shim's emulation, which is the point of the card path.
- Not tested: the A10G or L4 (no rig), other MoE models, PyTorch programs with `allow_tf32=True` (they would now send every f32 product to the
  card's library at any size: the cost there is unmeasured), the 140-file proof and the full stand-in suite (round wrapped up early; only the
  suites touched were run), a timed Ollama A/B of the 35b (r30's LIBS_SAME numbers apply: the same 78 calls take the same path).
