# Real Ergo, re-profiled on main after round 19 (round 23, part B)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r23-ergoprof` (off `origin/main` 4598a7f6: turbo patches 0001 to 0044 and 0046, so round 19's 0037 attention and small kernels, 0038
MXFP4 prefill, 0041/0042 MoE routing are in). **No patch**: measurement only. Scripts: `scripts/r23/`. Raw data: `docs/ergo-profile-r23-data/`
(`tables.md` and `rank.md` are the generated tables with every cell; `perf/` the perf reports). Method, weights and programs are those of
`turbo/docs/final-stack.md` and `turbo/docs/real-models.md`; what is new is a per-kernel timer and a prefill mode (`scripts/r23/ergo_prof.cu`).

## Rig, build, weights

AWS r7i.4xlarge `i-0xxxxxxxxxxxxxxxx` (us-west-1): Xeon Platinum 8488C (Sapphire Rapids, AVX-512 with BF16), 16 vCPU = 8 cores x 2, 123 GiB,
**no GPU**: turbo here is turbo's CPU side. Host read bandwidth (`scripts/r23/membw.cpp`, a 4 GiB sum, median of 7): **11.9 GB/s on one
thread, 85.6 on 8 (one per core), 95.1 on 16** (`membw.txt`). CUDA 13.0 (nvcc `compiler.36424714_0`, the r16/r18 compiler), g++ 13.
One build of 4598a7f6: `git archive`, `cmake -DVGPU_LTO=OFF` (Release), engine and shims built directly (`build.sh` here is `scripts/r18/build.sh`
with this rig's paths; no wrapper needed). Programs built once for `sm_100a` against the build's shims (`bin-sha.txt`), profile `nvidia/b200`.

`Amazon-FMR/Ergo` revision 6c3135eb, shards 00001 to 00009 and `config.json` fetched from Hugging Face: the embedding and head (shard 1), layer 0
(dense, shard 2), layers 1 to 7 (shards 3 to 9). That is 8 of 64 layers plus the embedding and head, the set round 18 used; **sha256 of all ten files
identical** to round 16/18's records (`meta/ergo_sha256_check.txt`). Manifests by `scripts/r16/ergo_prep.py` (108 tensors for layers 4-7, 81 for 1-3)
and `scripts/r18/ergo_prep_ends.py` (19), unchanged.

Settings everywhere: turbo (`VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0`), `VGPU_JIT=1 VGPU_JIT_LINK=1 VGPU_JIT_FUSE=1`, 1 simulator thread pinned to
vCPU 2, 8 on vCPUs 0-7 (one per core), 16 on 0-15. One process per run; every run first makes one uncounted pass (plans, checked first launches),
then times one pass. Simple mode was not re-measured (`turbo/docs/final-stack.md` has it; this page is about what turbo spends).

## Programs

* **Decode, stage split**: `scripts/r16/ergo_real.cu` unchanged (one decode token through layers 4-7: three local layers, window 512, and global
  layer 7), driver `scripts/r16/ergo_ab.py` unchanged, turbo and an A/A control (the same build and mode again), **5 alternating pairs** per thread
  count (`decode-ab.jsonl`). Layers 1-3 the same way (`l13-ab.jsonl`). Embedding + dense layer 0 + output head: `scripts/r18/ergo_ends.cu` and
  `ends_ab.py` unchanged, 5 pairs (`ends-ab.jsonl`).
* **Kernel split**: `scripts/r23/ergo_prof.cu` (new). It `#include`s `ergo_real.cu` with its `main` renamed, so the kernels, cuBLAS calls, cuDNN plans
  and double-precision references are ergo_real's byte for byte; its decode loop is ergo_real's launch for launch (**same output hash as ergo_real**:
  `0d80478fcfee5913` at context 512, `6a4107afdb257c3f` at 32768, the hashes round 16 and 18 recorded for turbo). With `kprof=1` it synchronises after
  every launch or library call and adds the wall time to a per-kernel total. The synchronises cost nothing measurable: the kernel totals equal the
  unsynchronised group time to within 1% in every cell (`tables.md`, "sum of kernels" against "group"), and kprof's groups equal ergo_real's.
  3 runs per thread count (`kdecode/`, `kprefill/`).
* **Prefill** (new, `ergo_prof mode=prefill tokens=512`): one chunk of 512 tokens through the same real layers 4-7. Context 512 is a whole 512-token
  prompt (positions 0-511); context 32768 is the last 512-token chunk of a 32768-token prompt (positions 32256-32767; the cache rows before it
  pseudo-random as in decode). Per layer: `k_rms` with one block per token; the bf16 products as `cublasGemmEx` with n = 512 (turbo's host GEMM,
  patch 0042's view); `k_qk` once per token (ergo_real's decode kernel at each position); cuDNN SDPA with 512 query rows (bottom-right causal, the
  local layers' 512-key window); the router product, then ergo_real's `route()` per token on the host; per routed expert with tokens: its rows
  gathered with one device-to-device `cudaMemcpyAsync` per row and **padded with zero rows to a multiple of 32** (the prefill kernel's tile),
  `mxfp4_gemm` (patch 0038's kernel, `scripts/r19/fp4_gemm_kernel.cuh`) up, `k_relu2`, `mxfp4_gemm` down, `k_rms`, and each row copied to its
  (token, slot) place; `k_combine` once per token; the gated `k_rms`. The kernels are those the turbo paths know; **the per-row copies, the per-token
  `k_qk`/`k_combine` launches and the padding are this program's choices**, not a framework's. 5 runs (stage split, `prefill/`) and 3 with `kprof=1`.
* **Checks**. Decode: `ergo_real check=1` once at 16 threads, both contexts: all stages within bound (worst 0.50, the output type's rounding),
  routing 4/4, independent double-precision chain 5.8e-3 / 5.9e-3 relative RMS (`decode-check.jsonl`): round 18's figures. Prefill: `check=1` once
  at 16 threads, both contexts, tokens 0, 256 and 511 of the chunk, every stage of every layer against ergo_real's double-precision references from the
  device's own inputs (the MXFP4 products with the (K + 64) 2^-23 bound of `turbo/docs/ergo-fp4pre.md`, attention over keys lo..position of the device
  cache): **ok**, worst 0.5 of the bound, routing 12/12 (`prefill-check.log`). There is no independent chain for prefill.
* Path counts (`trace-decode.log`, `trace-prefill.log`, `VGPU_TURBO_*_TRACE=1`, 16 threads, both contexts): decode MXFP4 `direct=254 checked=2
  mismatched=0`, small kernels all direct after their checks, attention by patch 0037 (`sdpa-exact`) except the global layer at 32768 (patch 0026,
  `gattn`); prefill MXFP4 GEMM `direct=7274 checked=14 mismatched=0`, small kernels `mismatched=0`, attention by patch 0026 (`gattn`) in all layers,
  bf16 products `turbo_gemm16: 64 products read in place`. Nothing fell back to the simulator in a timed pass.

## Decode: layers 4-7, seconds per 4-layer group

| threads | context | turbo, median (range) | A/A control | A/A / turbo | round 18 final turbo (`final-stack.md`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | **0.3823** (0.3767 to 0.3854) | 0.3819 | 0.999 | 0.403 |
| 1 | 32768 | **0.4400** (0.4349 to 0.4526) | 0.4483 | 1.019 | 0.447 |
| 8 | 512 | **0.0756** (0.0730 to 0.0759) | 0.0767 | 1.015 | 0.119 |
| 8 | 32768 | **0.1011** (0.0957 to 0.1027) | 0.0996 | 0.985 | 0.134 |
| 16 | 512 | **0.0704** (0.0693 to 0.0736) | 0.0734 | 1.043 | 0.117 |
| 16 | 32768 | **0.0969** (0.0952 to 0.1005) | 0.1002 | 1.034 | 0.133 |

Same hashes in all 60 runs. The A/A control differs by up to 4.3%: differences under about 5% are not resolved. (Round 18's column is another rig
of the same type, for orientation only; it was not measured here.) Per layer, turbo: local 0.0955 s at 1 thread, 0.0189 at 8, 0.0180 at 16; global
the same at context 512 and 0.159 / 0.045 / 0.045 s at 32768. Layers 1-3 (two local, global layer 3; 5 pairs, all 60 runs passed, `l13-ab.jsonl`): local 0.0956 / 0.0186 / 0.0183 s and global 0.0951 / 0.0186 /
0.0180 s at 1 / 8 / 16 threads, context 512 (global 0.158 / 0.046 / 0.045 s at 32768): **within 2% of layers 4-7**, which is what the whole-token
composition below assumes. (The first layers 1-3 run failed in all 30 processes on the trap round 18 met, `ergo_ab.py` not passing `layers=`; kept as
`l13-first-attempt.log`, rerun with round 18's wrapper.)

### Stage split (seconds per group, summed over the 4 layers, median of the 10 turbo and A/A runs)

| threads | context | input norm + wqkv | q/k norm, rotary, attention | wo + gate | router + shared expert | 8 routed experts | combine | total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 0.0673 | 0.0198 | 0.0544 | 0.1096 | 0.1303 | 0.0004 | 0.382 |
| 1 | 32768 | 0.0670 | 0.0829 | 0.0542 | 0.1096 | 0.1274 | 0.0004 | 0.443 |
| 8 | 512 | 0.0103 | 0.0097 | 0.0095 | 0.0193 | 0.0264 | 0.0006 | 0.076 |
| 8 | 32768 | 0.0101 | 0.0368 | 0.0091 | 0.0186 | 0.0247 | 0.0005 | 0.100 |
| 16 | 512 | 0.0094 | 0.0083 | 0.0085 | 0.0176 | 0.0278 | 0.0005 | 0.072 |
| 16 | 32768 | 0.0092 | 0.0371 | 0.0081 | 0.0168 | 0.0264 | 0.0005 | 0.099 |

### Kernel split (seconds per group, median of 3 kprof runs; share of the group)

| kernel (launches per group) | 1 thr, ctx 512 | 16 thr, ctx 512 | 1 thr, ctx 32768 | 8 thr, ctx 32768 | 16 thr, ctx 32768 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mxfp4_gemv` up (32) | 0.0649 (16.9%) | 0.0137 (18.8%) | 0.0647 (14.7%) | 0.0116 (11.6%) | 0.0126 (12.9%) |
| `mxfp4_gemv` down (32) | 0.0642 (16.7%) | 0.0111 (15.3%) | 0.0649 (14.8%) | 0.0113 (11.3%) | 0.0104 (10.6%) |
| cuBLAS wqkv 10240 x 8192 (4) | 0.0676 (17.5%) | 0.0095 (13.0%) | 0.0682 (15.5%) | 0.0103 (10.2%) | 0.0093 (9.5%) |
| cuBLAS wo 8192 x 8192 (4) | 0.0541 (14.1%) | 0.0083 (11.4%) | 0.0549 (12.5%) | 0.0085 (8.5%) | 0.0078 (7.9%) |
| cuBLAS shared down (4) | 0.0541 (14.1%) | 0.0081 (11.1%) | 0.0537 (12.2%) | 0.0086 (8.6%) | 0.0078 (8.0%) |
| cuBLAS shared up (4) | 0.0541 (14.1%) | 0.0079 (10.9%) | 0.0539 (12.2%) | 0.0083 (8.3%) | 0.0078 (8.0%) |
| cuDNN SDPA, local layers (3) | 0.0149 (3.9%) | 0.0066 (9.0%) | 0.0151 (3.4%) | 0.0067 (6.7%) | 0.0062 (6.3%) |
| cuDNN SDPA, global layer (1) | 0.0049 (1.3%) | 0.0022 (3.0%) | **0.0583 (13.3%)** | **0.0300 (29.9%)** | **0.0307 (31.4%)** |
| `k_rms` after each expert (32) | 0.0017 | 0.0018 (2.5%) | 0.0017 | 0.0016 | 0.0018 (1.8%) |
| cuBLAS router 256 x 8192 (4) | 0.0018 | 0.0010 (1.4%) | 0.0018 | 0.0008 | 0.0008 |
| everything else (12 kinds: norms, relu^2, combine, q/k, host routing) | 0.0028 | 0.0028 (3.8%) | 0.0029 | 0.0027 | 0.0030 |
| sum (group, same runs) | 0.3850 (0.3852) | 0.0728 (0.0730) | 0.4398 (0.4411) | 0.1003 (0.1009) | 0.0980 (0.0976) |

What the products read: wqkv 168 MB per layer in 2.4 ms at 16 threads = **71 GB/s**; wo, shared up and down 134 MB each in about 2.0 ms = 65 to
69 GB/s; the output head (`ends`) 4.29 GB in 0.0548 s = 78 GB/s; an MXFP4 expert product 17.8 MB (packed weights and scales) in 0.43 / 0.35 ms (up /
down) = **42 / 51 GB/s**. One thread: 9.9 GB/s (bf16) and 8.8 GB/s (MXFP4) against 11.9 GB/s measured. 8 threads equal 16 in every product.
So decode is the weights streamed from memory: the bf16 GEMVs are at 70-82% of the read bandwidth and the MXFP4 GEMVs at 44-54%.

`perf` (16 threads, ctx 512, decode repeated 20 times in one process, `perf/decode-t16.sym.txt`): `turbo_gemv::rows_bf16_dp` 30% and
`turbo_fp4::row_avx512` 17% of all samples; the rest is the 36 GiB upload (libc copies, kernel page setup) of the same process.

## Embedding, dense layer 0, output head (seconds per token, median of 10)

| threads | context | total | embedding | layer 0 (all) | of which dense MLP up + down | output head (norm + 262144 x 8192) | argmax |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 0.574 | 0.0001 | 0.143 | 0.107 | **0.430** | 0.0015 |
| 1 | 32768 | 0.573 | 0.0001 | 0.143 | 0.108 | 0.429 | 0.0015 |
| 8 | 512 | 0.0869 | 0.0003 | 0.024 | 0.016 | 0.061 | 0.0014 |
| 16 | 512 | **0.0782** | 0.0002 | 0.021 | 0.014 | **0.0548** | 0.0015 |
| 16 | 32768 | 0.0779 | 0.0002 | 0.021 | 0.014 | 0.0551 | 0.0015 |

(Round 18 measured 0.546 and 0.0832 s for the same program on the final stack.)

## Where a whole decode token goes (composed from the measured parts: an estimate)

Token = the ends above + 47 local and 16 global MoE layers at the per-layer medians of layers 4-7. The class split takes each kernel's seconds per
launch from the kprof runs times its launches per token, plus the ends' stages (`scripts/r23/rank.py`, `rank.md`). The floor is the bytes the class
must read per token over the measured read bandwidth.

| threads, context | token (s) | tok/s | bf16 weight GEMVs | MXFP4 expert GEMVs | global attention | local attention | output head | small kernels + routing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, 512 | 6.59 | 0.152 | 3.79 (57%) | 2.03 (31%) | 0.08 (1%) | 0.24 (4%) | 0.43 (6%) | 0.07 (1%) |
| 1, 32768 | 7.56 | 0.132 | 3.80 (51%) | 2.04 (27%) | 0.93 (12%) | 0.24 (3%) | 0.43 (6%) | 0.07 (1%) |
| 8, 512 | 1.28 | 0.783 | 0.61 (49%) | 0.36 (29%) | 0.04 (3%) | 0.11 (9%) | 0.06 (5%) | 0.07 (5%) |
| 8, 32768 | 1.67 | 0.601 | 0.60 (36%) | 0.36 (22%) | 0.48 (29%) | 0.11 (6%) | 0.06 (4%) | 0.07 (4%) |
| **16, 512** | **1.21** | **0.825** | 0.57 (46%) | 0.39 (32%) | 0.04 (3%) | 0.11 (9%) | 0.06 (5%) | 0.07 (6%) |
| **16, 32768** | **1.62** | **0.616** | 0.55 (34%) | 0.36 (22%) | **0.49 (30%)** | 0.10 (6%) | 0.06 (3%) | 0.07 (5%) |

Bytes per token: bf16 GEMVs 37.6 GB (63 MoE layers' wqkv, wo, router, shared expert, and layer 0's products), MXFP4 experts 18.0 GB, head 4.3 GB.
Floors at 16 threads: 0.395, 0.189 and 0.045 s. **The read-bandwidth floor of a whole token is 0.63 s at 16 threads (1.59 tok/s) and 5.0 s on one
thread**; turbo is at 1.21 and 6.59 s. Round 18's extrapolation was 1.88 s at 16 threads (0.532 tok/s); round 19's patches account for the change.

## Prefill: a 512-token chunk through layers 4-7 (seconds per group)

| threads | context | group, median of 5 (range) | input norm + wqkv | q/k + attention | wo + gate | router + shared | 8 routed experts | combine | first pass |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | **73.57** (73.47 to 74.81) | 5.25 | 1.05 | 4.26 | 8.61 | **54.13** | 0.23 | 92.8 |
| 1 | 32768 | **91.03** (90.74 to 91.58) | 5.21 | 18.29 | 4.29 | 8.60 | **54.47** | 0.23 | 97.0 |
| 8 | 512 | **13.57** (13.50 to 13.90) | 0.76 | 0.49 | 0.69 | 1.36 | **10.08** | 0.23 | 16.6 |
| 8 | 32768 | **17.75** (17.36 to 17.88) | 0.76 | 4.30 | 0.69 | 1.36 | **10.42** | 0.23 | 18.5 |
| 16 | 512 | **13.90** (13.65 to 14.06) | 0.75 | 0.47 | 0.68 | 1.34 | **10.42** | 0.23 | 16.5 |
| 16 | 32768 | **17.19** (17.09 to 17.66) | 0.74 | 3.83 | 0.68 | 1.33 | **10.44** | 0.23 | 18.2 |

Hashes the same in every run (`482cbe19db1d8f88` at 512, `f01e46c0b1101a3d` at 32768). Per token and layer that is 6.8 ms at 16 threads against 18 ms
for a decode token: a 512-token batch makes a layer only 2.7x cheaper per token than decoding. Estimated (not measured) for a whole 64-layer model:
63/4 x 13.9 s = 219 s per 512-token chunk at 16 threads, **2.3 prompt tokens/s**; 1,159 s (0.44 tokens/s) on one thread. The routing spreads the 4096
(token, slot) pairs of a layer over 217 to 237 of the 256 experts (most rows of one expert: 69 to 316; `LAYER` lines), about 18 rows an expert.

### Prefill kernel split (seconds per group, median of 3 kprof runs; share)

| kernel (launches per group) | 1 thr, ctx 512 | 8 thr, ctx 512 | 16 thr, ctx 512 | 16 thr, ctx 32768 |
| --- | ---: | ---: | ---: | ---: |
| `mxfp4_gemm` up (910) | 25.74 (35.2%) | 4.22 (30.8%) | 4.45 (32.1%) | 4.51 (26.0%) |
| `mxfp4_gemm` down (910) | 26.52 (36.3%) | 4.33 (31.7%) | 4.34 (31.3%) | 4.39 (25.3%) |
| cuDNN SDPA, global layer (1) | 0.25 | 0.11 | 0.10 (0.7%) | **3.36 (19.4%)** (1 thread 17.02, 8 threads 3.83) |
| `k_rms` after each expert (910) | 1.10 (1.5%) | 1.11 (8.1%) | **1.12 (8.1%)** | 1.11 (6.4%) |
| cuBLAS wqkv (4) | 5.14 (7.0%) | 0.70 (5.1%) | 0.68 (4.9%) | 0.70 (4.1%) |
| cuBLAS wo, shared up, shared down (4 each) | 12.39 (17.0%) | 1.72 (12.5%) | 1.70 (12.3%) | 1.69 (9.7%) |
| `k_relu2` of the experts (910) | 0.33 | 0.39 (2.8%) | 0.39 (2.8%) | 0.37 (2.2%) |
| cuDNN SDPA, local layers (3) | 0.73 (1.0%) | 0.32 (2.4%) | 0.31 (2.2%) | 0.39 (2.2%) |
| gated `k_rms` (8), `k_combine` per token (2048), other norms, `k_qk` per token (2048), shared relu^2 | 0.62 | 0.62 (4.5%) | 0.61 (4.4%) | 0.62 (3.6%) |
| per-row gathers and scatters (memcpy, 2 x 910 calls of up to 32 rows) | 0.11 | 0.10 | 0.11 (0.8%) | 0.11 (0.6%) |
| router product, host routing | 0.17 | 0.06 | 0.06 | 0.06 |
| sum (group) | 73.11 (73.26) | 13.68 (13.66) | 13.88 (13.87) | 17.30 (17.28) |

* **The MXFP4 prefill GEMM is 63% of a 16-thread prefill group and 71% of a one-thread one.** An `mxfp4_gemm` launch has on average 18 real rows padded to
  32 (at least 7,264 rows computed for 4,096 real ones per layer: **at least 43% of the rows are zeros**) and costs 4.8 ms at 8-16 threads, 28 ms on one:
  2.1 GFLOP per padded launch = 440 GFLOP/s at 16 threads, 75 on one. `perf` of the 16-thread prefill (`perf/prefill-t16.sym.txt`):
  `turbo_fp4::gemm_detail::block_dp<6>` (the vdpbf16ps product) 49% of all samples, `dequant_panel512` 10.5%, `block_dp<1>`/`<4>` 3.5%.
  8 threads equal 16: the product runs on 8 cores' worth of vdpbf16ps, so the second hardware thread gives nothing.
* **The host small kernels are single-threaded**: `k_rms` over 32-row tiles is 1.1 s per group at 1, 8 and 16 threads (1.2 ms a launch), and with the
  other 0037 kinds about 2.1 s, **15% of a 16-thread group**. Patch 0037's host path computes a launch on the calling thread (`small_direct.hpp`).
* bf16 products with n = 512 (`turbo_gemm16::rows4_bf16_dp`, 16% of the samples): wqkv 344 GFLOP in 0.68 s = 500 GFLOP/s at 16 threads, 67 on one.
* The global layer's attention at context 32768 (512 query rows over 32,768 keys, 550 GFLOP, patch 0026's single-precision path): 3.36 s at 16 threads
  (164 GFLOP/s), 17.0 s on one: **5.1x for 16 threads**.

## What to make faster next (ranked; shares are of the measured or composed totals above; "removes" is an estimate unless said)

Ranked by what the change would remove from a 16-thread decode token at context 512 (1.21 s) and 32768 (1.62 s) and from a 16-thread prefill group
(13.9 s at 512, 17.2 s at 32768). Nothing here was implemented or tried. (Items 1a, 2, 3, 4 and 5 were then implemented as patch 0052; see
"Patch 0052" below.)

1. **The MXFP4 prefill GEMM (patch 0038's host function).** 63% of prefill (8.8 s of 13.9 at 16 threads; 52 s of 74 on one). Two parts:
   (a) skip the padded zero rows (at least 43% of the rows; an all-zero row of X gives +0 in every output, bit for bit, unless the weights hold an
   infinite scale, where the NaN fallback already applies): **removes about 0.43 x 0.78 x 63% = 21% of prefill** if the time is per row as the
   perf split says (block_dp is 78% of the path); (b) the product runs at 440 GFLOP/s on 8 cores, about 15% of the vdpbf16ps peak of this CPU (an
   estimate from the instruction rate, not measured): a register-blocked product over more rows per weight panel, or AMX tiles where the
   summation order allows, is the larger lever. Bits: the host function must keep the simulator's turbo HMMA order (`turbo_fp4_gemm.hpp`).
2. **Global attention at long context (patch 0026, `gattn`).** Decode, context 32768: **30% of the token** (0.49 s of 1.62), 31 ms a layer at 16 threads
   and 58 ms on one (1.9x for 16 threads); the layer reads 134 MB of K and V, about 1.4 ms at the read bandwidth, and does 1.1 GFLOP. Prefill: 19% of
   a 32768 group (5.1x for 16 threads). Parallelising over keys (split-K softmax with the same combination order the path defines) instead of over the
   64 query rows would remove most of it: **up to about 28% of a 32768 decode token** (estimate: to the 1.4 ms floor plus the arithmetic).
3. **The MXFP4 decode GEMV (patch 0030).** 32% of a 16-thread token at context 512 (0.39 s), at 42-51 GB/s against 95 GB/s read bandwidth and 66-78
   GB/s for the bf16 GEMV beside it. At the bf16 GEMV's rate it would cost 0.24 s: **removes about 12% of the token** (17% to the floor). On one thread
   it is 8.8 against 11.9 GB/s (removes about 8%).
4. **Thread the small-kernel host path (patch 0037).** Prefill: 15% of a 16-thread group (2.1 s, single-threaded: rms 1.1 s, relu^2 0.4 s, the rest
   0.6 s). Splitting a launch's blocks over the pool would leave about 1/8 of it: **removes about 13% of prefill at 8-16 threads**. Decode: these are
   6% of the token (0.07 s, one block each); little to gain there.
5. **Local (windowed) decode attention (patch 0037 `sdpa-exact`).** 0.105 s of the 16-thread token (**9%**): 2.2 ms a launch at 16 threads and 5 ms on
   one for 64 rows over 512 keys (17 MFLOP, 2 MB). The exact path's per-launch cost, not the data, sets it; most of the 9% is removable if the path
   can keep its bits with less work per element (what it spends it on was not broken down here).
6. **The bf16 GEMVs (`turbo_gemv`, patch 0021).** 46% of the 16-thread token, at 65-71 GB/s for the layer products and 78 GB/s for the head, against
   95 GB/s. Bringing the layer products to the head's 78 GB/s **removes about 7%**; to the floor 14%. They are bandwidth-bound already (8 threads =
   16), so the gain is in the streaming (prefetch, page size, fewer passes over the vector), not the arithmetic.
7. **bf16 GEMM with n = 512 (`turbo_gemm16`, prefill).** 17% of a 16-thread prefill group, 24% of a one-thread one, at about 500 GFLOP/s on 8 cores.
   Same lever as 1(b); removes a share of those 17%, how much was not estimated.
8. **Not worth it now**: the embedding (0.0002 s), argmax (0.0015 s), host routing (0.0001 s per layer in decode, 6 ms per prefill layer), the
   per-row copies of this program's prefill (0.8%), the combine and q/k kernels (under 1% each).

On one thread every decode class is already at 74-84% of that thread's read bandwidth (the token's floor is 5.0 s against 6.6 s measured): the
one-thread decode has at most 24% left in total, most of it items 3 and 6.

## Patch 0052: items 1a, 4, 3, 2 and 5 of the ranking (round 23 follow-up)

Same rig, same weights and programs. A = main 4598a7f6, B = branch r23-ergoprof (the layer with 0052), A/A = A again. Every change is turbo only
(gated where 0026, 0030, 0037 and 0038 already are; simple mode does not reach any of it) and keeps the output bits; the switches below turn each
one off. Order of work as asked: 1a, 4, 3, 2, 5. Not done: 1b (a denser MXFP4 prefill product) and items 6 to 8.

### What changed and why the bits stay

1a. **MXFP4 prefill GEMM skips the zero rows** (`files/include/vgpu/simd/turbo_fp4_gemm.hpp`, `gemm`; the old loop is `gemm_all_rows`). Each
   output row depends only on its own row of X, so every all-zero row of X has the same output row: the non-zero rows and one zero row are
   multiplied, and that zero row's result is copied to the others. It is +0 for finite weights; with an infinite scale it is NaN, and a NaN
   result already sends the launch back to the simulator (0038). Off: `VGPU_TURBO_FP4_GEMM_ZROWS=0`. Test: `test_turbo_fp4_gemm`,
   `zero_rows_keep_the_bits` (trailing, interleaved, all and one zero row; flavours 0-3; 1, 3 and 16 threads; skip on and off; against the
   reference, 540 zero rows per target).
4. **Small-kernel host path vectorised and threaded** (`turbo_small_kernels.hpp` namespace `wide`, `sass/small_direct.hpp`). rms, relu^2 and the
   combine run with AVX-512 in the same per-element order as the scalar functions (`vfmadd` where the scalar code calls `std::fma`, separate
   multiply and add where it does not, `max(v, 0)` for `v > 0 ? v : 0`, bf16 rounding with NaN as 0x7fc0 as before), and a launch is cut over
   0024's pool: rms by whole blocks, relu^2 and combine by runs of `VGPU_TURBO_SMALL_RUN` elements (default 16384). Every element is computed by
   one function call whatever the cut, so the bits do not depend on the thread count. Off: `VGPU_TURBO_SMALL_MT=0` (threads), the AVX-512 part
   follows `VGPU_TURBO_CPU_LEVEL`. Tests: `test_turbo_ergo_attn`, `wide_and_ranges_are_the_scalar_functions` (744 cases);
   `scripts/r19/small_check.sh` now also runs with `VGPU_TURBO_CPU_LEVEL=avx2`, with `VGPU_TURBO_SMALL_MT=0` and with runs of 256, and requires the
   same checksum from all.
3. **MXFP4 decode GEMV** (`turbo_fp4_gemv.hpp`, `sums16`): the 16 weight dwords of a step are built two at a time from the two 64-byte loads
   instead of all at once, which removed the register spills of the AVX-512 loop. Same products in the same order. Test: `test_turbo_fp4_gemv`
   gained two shapes (7 x 4256, 40 x 4608). Cutting K into segments per thread was tried and was slower (8 threads 55 to 42 GB/s); not kept.
2. **Global attention (0026) cut across keys, K and V read in place** (`turbo_sdpa.hpp` `Shape::copy_anywhere`; new
   `nvidia/src/cudnn_gattn_view.inc`; `patches/0052-gattn-view.patch`, three lines in `nvidia/src/cudnn_backend.cpp`). See "Can the global
   attention be split across keys" below for the bits argument. K and V are held open with 0024's device view (both views nested under the
   recursive API lock); each piece of work copies its own 256-key block out of the view, and the product with V is computed per (batch, value
   head, 256-key block) with the float chains kept, then each row adds its blocks in double in block order, as 0026 does. Before, the calling
   thread copied all of K and V with `cudaMemcpy` (128 MiB at 32768 keys) and the product with V was cut by 16 query-row pieces. Off:
   `VGPU_TURBO_GATTN_VIEW=0` (0026's copies); `VGPU_TURBO_GATTN_TRACE=1` prints `[gattn-view] ... computed`. Tests: `test_turbo_sdpa`
   ("however cut" now with `copy_anywhere` on and off, 252 runs, and the failing-copy case with it); `scripts/ergo-swa/gattn_check.sh` runs once
   more with the view off and requires the view's trace line with it on and the same results both ways.
5. **Local windowed decode attention** (`turbo_sdpa_exact.hpp`, 0037's exact path). Same double-precision arithmetic in the same order; the cost
   was in getting there: K is widened to double 8 keys at a time with an 8 x 8 transposition (AVX-512, D a multiple of 8), V a row at a time
   with AVX-512, the finiteness test reads the exponent bits of the 16-bit values instead of converting, and the widened buffers are kept per
   thread up to 64 MiB instead of allocated per launch. Test: `scripts/r19/sdpa_exact_check.sh` (compares with simple mode's bits) and
   `test_turbo_ergo_attn`.

### Can the global attention be split across keys and keep 0026's bits? Yes, at 256-key blocks

0026 defines the result as: scores per (row, key), each its own float chain over D; the row maximum (order-free); `z` = the sum of the
exponentials in key order, in double; P = exp(score - max) / z rounded as 0026 rounds it; then for each 256-key block a float chain over its keys
of P times V, and the row's output is those block sums added in double in block order. Everything except the two sums is per key; the two sums
are per row in a fixed order. So any cut whose pieces are whole 256-key blocks, followed by a per-row pass that adds the pieces in block order,
gives the same bits; that is what 0052 does (score blocks in parallel, `z` and the probabilities per row, P V per block in parallel, block sums
per row). A cut inside a block would split a float chain and change bits; so would a flash-decoding style online softmax (a running maximum
with rescaled partial sums), which changes the arithmetic, not only the order. Neither was done.

### Proof (B, 16 threads, every turbo trace on)

Output hashes as on main: prefill 482cbe19db1d8f88 (512) and f01e46c0b1101a3d (32768), decode 0d80478fcfee5913 and 6a4107afdb257c3f. CHECK ok
in all four (prefill and decode, both contexts), every trace `mismatched=0`, 18 `[gattn-view] ... computed` lines. Unit tests on the rig:
`test_turbo_fp4_gemm` 4/4, `test_turbo_ergo_attn` 8/8, `test_turbo_sdpa` 4/4, `test_turbo_fp4_gemv` 5/5; `small_check.sh`, `fp4pre_check.sh`,
`fp4_check.sh`, `gattn_check.sh` (also after its new view-off run, `ab52/gattn_check.log`) and `sdpa_exact_check.sh` pass. Logs: `docs/ergo-profile-r23-data/ab52/`.

### A/B on the rig (scripts/r23/ab52.sh s2, tables by scripts/r23/ab52_table.py)

Prefill: ergo_prof, 512 tokens, 5 rounds at 8 and 16 threads with the order of A, B and A/A rotating each round; at 1 thread one run each of A
and B (a one-thread run takes about 6 minutes). Decode: scripts/r16/ergo_ab.py, 5 alternating pairs of A, B, A/A at 1, 8 and 16 threads, vCPUs
pinned. Kernel and stage splits: kprof=1 at 16 threads, 3 rounds of A and B. Median (min to max); the hash column lists every output hash of
the cell's runs (one hash = A, B and A/A gave the same bits).

#### Prefill (512 tokens): seconds per group of 4 layers

| threads | context | A (main) | B (0052) | A/A | B/A | AA/A | hashes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 512 | 73.11 | 50.56 | - | 0.692 | - | 482cbe19db1d8f88 |
| 1 | 32768 | 95.20 | 71.84 | - | 0.755 | - | f01e46c0b1101a3d |
| 8 | 512 | 14.13 (13.99 to 14.43) | 9.2010 (9.1345 to 9.2461) | 14.38 (14.21 to 14.41) | 0.651 | 1.018 | 482cbe19db1d8f88 |
| 8 | 32768 | 18.06 (17.73 to 18.21) | 13.15 (13.09 to 13.38) | 18.05 (17.83 to 18.28) | 0.728 | 0.999 | f01e46c0b1101a3d |
| 16 | 512 | 14.12 (14.00 to 14.44) | 9.3200 (9.2144 to 9.7671) | 14.17 (14.10 to 14.33) | 0.660 | 1.003 | 482cbe19db1d8f88 |
| 16 | 32768 | 17.54 (17.48 to 17.80) | 12.95 (12.84 to 13.19) | 17.65 (17.50 to 17.86) | 0.738 | 1.006 | f01e46c0b1101a3d |

#### Decode (one token): seconds per group of 4 layers

| threads | context | A (main) | B (0052) | A/A | B/A | AA/A | hashes | runs not ok |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 512 | 0.3784 (0.3769 to 0.3845) | 0.3613 (0.3602 to 0.3740) | 0.3777 (0.3753 to 0.3850) | 0.955 | 0.998 | 0d80478fcfee5913 | 0 |
| 1 | 32768 | 0.4390 (0.4353 to 0.4593) | 0.4147 (0.4116 to 0.4313) | 0.4430 (0.4347 to 0.4459) | 0.945 | 1.009 | 6a4107afdb257c3f | 0 |
| 8 | 512 | 0.0739 (0.0719 to 0.0753) | 0.0668 (0.0655 to 0.0680) | 0.0738 (0.0721 to 0.0811) | 0.904 | 0.999 | 0d80478fcfee5913 | 0 |
| 8 | 32768 | 0.0994 (0.0964 to 0.0995) | 0.0730 (0.0724 to 0.0732) | 0.0990 (0.0959 to 0.1002) | 0.734 | 0.996 | 6a4107afdb257c3f | 0 |
| 16 | 512 | 0.0738 (0.0692 to 0.0775) | 0.0638 (0.0623 to 0.0674) | 0.0709 (0.0696 to 0.0748) | 0.864 | 0.961 | 0d80478fcfee5913 | 0 |
| 16 | 32768 | 0.0975 (0.0953 to 0.1017) | 0.0695 (0.0683 to 0.0711) | 0.0983 (0.0962 to 0.1014) | 0.713 | 1.008 | 6a4107afdb257c3f | 0 |

#### prefill (512 tokens), 16 threads, kprof=1: seconds per group by stage, A and B, 3 rounds

| context | stage | A (main) | B (0052) | B/A |
| ---: | --- | ---: | ---: | ---: |
| 512 | experts | 10.54 (10.29 to 10.55) | 6.2316 (6.2044 to 6.3333) | 0.591 |
| 512 | router_shared | 1.4800 (1.4487 to 1.4833) | 1.2368 (1.1767 to 1.2467) | 0.836 |
| 512 | norm_qkv | 0.8323 (0.8307 to 0.8540) | 0.7060 (0.6916 to 0.7197) | 0.848 |
| 512 | wo_gate | 0.7515 (0.7488 to 0.7657) | 0.6387 (0.6343 to 0.6462) | 0.850 |
| 512 | qk_sdpa | 0.4724 (0.4680 to 0.4800) | 0.5066 (0.5060 to 0.5142) | 1.072 |
| 512 | combine | 0.2288 (0.2281 to 0.2288) | 0.0977 (0.0964 to 0.0983) | 0.427 |
| 32768 | experts | 10.50 (10.45 to 10.51) | 6.2662 (6.1639 to 6.3435) | 0.597 |
| 32768 | qk_sdpa | 3.7301 (3.7113 to 3.7460) | 3.8309 (3.8102 to 3.8893) | 1.027 |
| 32768 | router_shared | 1.4585 (1.4462 to 1.4810) | 1.2376 (1.1956 to 1.2650) | 0.849 |
| 32768 | norm_qkv | 0.8335 (0.8290 to 0.8436) | 0.7172 (0.7058 to 0.7250) | 0.860 |
| 32768 | wo_gate | 0.7423 (0.7217 to 0.7617) | 0.6550 (0.6361 to 0.6642) | 0.882 |
| 32768 | combine | 0.2276 (0.2270 to 0.2356) | 0.0989 (0.0989 to 0.0995) | 0.435 |

#### prefill (512 tokens), 16 threads, kprof=1: seconds per group by kernel (the ten largest under A)

| context | kernel | A (main) | B (0052) | B/A |
| ---: | --- | ---: | ---: | ---: |
| 512 | fp4_gemm_up | 4.5020 (4.3901 to 4.5132) | 2.9379 (2.9081 to 2.9834) | 0.653 |
| 512 | fp4_gemm_down | 4.4061 (4.2887 to 4.4090) | 2.7378 (2.7291 to 2.7708) | 0.621 |
| 512 | rms_expert | 1.1243 (1.1179 to 1.1300) | 0.3034 (0.2993 to 0.3111) | 0.270 |
| 512 | gemm_qkv | 0.7740 (0.7717 to 0.7965) | 0.6882 (0.6751 to 0.7025) | 0.889 |
| 512 | gemm_wo | 0.6494 (0.6471 to 0.6596) | 0.5739 (0.5706 to 0.5814) | 0.884 |
| 512 | gemm_shared_up | 0.6309 (0.6067 to 0.6371) | 0.5670 (0.5444 to 0.5675) | 0.899 |
| 512 | gemm_shared_down | 0.6225 (0.6224 to 0.6288) | 0.5625 (0.5286 to 0.5732) | 0.904 |
| 512 | relu2_expert | 0.3939 (0.3883 to 0.3950) | 0.1537 (0.1531 to 0.1576) | 0.390 |
| 512 | sdpa_local | 0.3114 (0.3105 to 0.3168) | 0.3372 (0.3369 to 0.3417) | 1.083 |
| 512 | rms_gate | 0.1872 (0.1872 to 0.1918) | 0.1094 (0.1088 to 0.1103) | 0.584 |
| 32768 | fp4_gemm_up | 4.4874 (4.4807 to 4.4981) | 2.9537 (2.8858 to 2.9849) | 0.658 |
| 32768 | fp4_gemm_down | 4.3818 (4.3816 to 4.3892) | 2.7532 (2.7189 to 2.7831) | 0.628 |
| 32768 | sdpa_global | 3.2774 (3.2638 to 3.2982) | 3.3338 (3.3273 to 3.4004) | 1.017 |
| 32768 | rms_expert | 1.1116 (1.1025 to 1.1255) | 0.3050 (0.3035 to 0.3125) | 0.274 |
| 32768 | gemm_qkv | 0.7753 (0.7710 to 0.7856) | 0.6999 (0.6880 to 0.7084) | 0.903 |
| 32768 | gemm_wo | 0.6371 (0.6192 to 0.6588) | 0.5898 (0.5690 to 0.6015) | 0.926 |
| 32768 | gemm_shared_down | 0.6245 (0.6191 to 0.6323) | 0.5650 (0.5420 to 0.5890) | 0.905 |
| 32768 | gemm_shared_up | 0.6132 (0.6057 to 0.6259) | 0.5649 (0.5455 to 0.5723) | 0.921 |
| 32768 | relu2_expert | 0.4029 (0.3687 to 0.4038) | 0.1484 (0.1469 to 0.1525) | 0.368 |
| 32768 | sdpa_local | 0.3914 (0.3904 to 0.3959) | 0.4313 (0.4259 to 0.4399) | 1.102 |

#### decode, 16 threads, kprof=1: seconds per group by stage, A and B, 3 rounds

| context | stage | A (main) | B (0052) | B/A |
| ---: | --- | ---: | ---: | ---: |
| 512 | experts | 0.0261 (0.0259 to 0.0284) | 0.0222 (0.0219 to 0.0224) | 0.851 |
| 512 | router_shared | 0.0177 (0.0175 to 0.0177) | 0.0166 (0.0164 to 0.0166) | 0.938 |
| 512 | norm_qkv | 0.0097 (0.0092 to 0.0099) | 0.0092 (0.0090 to 0.0092) | 0.948 |
| 512 | wo_gate | 0.0086 (0.0084 to 0.0087) | 0.0081 (0.0079 to 0.0083) | 0.942 |
| 512 | qk_sdpa | 0.0086 (0.0085 to 0.0090) | 0.0061 (0.0061 to 0.0064) | 0.709 |
| 512 | combine | 0.0006 (0.0006 to 0.0006) | 0.0003 (0.0003 to 0.0004) | 0.500 |
| 32768 | qk_sdpa | 0.0384 (0.0372 to 0.0388) | 0.0134 (0.0131 to 0.0139) | 0.349 |
| 32768 | experts | 0.0261 (0.0246 to 0.0266) | 0.0231 (0.0228 to 0.0236) | 0.885 |
| 32768 | router_shared | 0.0168 (0.0167 to 0.0175) | 0.0160 (0.0158 to 0.0165) | 0.952 |
| 32768 | norm_qkv | 0.0095 (0.0093 to 0.0097) | 0.0094 (0.0094 to 0.0095) | 0.989 |
| 32768 | wo_gate | 0.0081 (0.0081 to 0.0082) | 0.0078 (0.0076 to 0.0080) | 0.963 |
| 32768 | combine | 0.0006 (0.0006 to 0.0007) | 0.0003 (0.0003 to 0.0003) | 0.500 |

#### decode, 16 threads, kprof=1: seconds per group by kernel (the ten largest under A)

| context | kernel | A (main) | B (0052) | B/A |
| ---: | --- | ---: | ---: | ---: |
| 512 | fp4_gemv_up | 0.0128 (0.0125 to 0.0143) | 0.0110 (0.0110 to 0.0112) | 0.857 |
| 512 | fp4_gemv_down | 0.0109 (0.0107 to 0.0114) | 0.0096 (0.0096 to 0.0099) | 0.881 |
| 512 | gemm_qkv | 0.0095 (0.0091 to 0.0098) | 0.0091 (0.0089 to 0.0092) | 0.959 |
| 512 | gemm_wo | 0.0083 (0.0081 to 0.0084) | 0.0078 (0.0077 to 0.0080) | 0.948 |
| 512 | gemm_shared_down | 0.0080 (0.0079 to 0.0084) | 0.0078 (0.0078 to 0.0079) | 0.968 |
| 512 | gemm_shared_up | 0.0080 (0.0076 to 0.0080) | 0.0076 (0.0076 to 0.0077) | 0.955 |
| 512 | sdpa_local | 0.0062 (0.0062 to 0.0066) | 0.0044 (0.0044 to 0.0046) | 0.716 |
| 512 | sdpa_global | 0.0022 (0.0021 to 0.0022) | 0.0015 (0.0015 to 0.0016) | 0.683 |
| 512 | rms_expert | 0.0017 (0.0017 to 0.0018) | 0.0009 (0.0009 to 0.0010) | 0.538 |
| 512 | gemm_router | 0.0011 (0.0010 to 0.0012) | 0.0007 (0.0006 to 0.0009) | 0.632 |
| 32768 | sdpa_global | 0.0318 (0.0307 to 0.0325) | 0.0090 (0.0089 to 0.0094) | 0.282 |
| 32768 | fp4_gemv_up | 0.0124 (0.0117 to 0.0127) | 0.0115 (0.0114 to 0.0118) | 0.930 |
| 32768 | fp4_gemv_down | 0.0106 (0.0101 to 0.0113) | 0.0100 (0.0100 to 0.0103) | 0.947 |
| 32768 | gemm_qkv | 0.0093 (0.0092 to 0.0095) | 0.0093 (0.0093 to 0.0095) | 0.999 |
| 32768 | gemm_shared_down | 0.0078 (0.0077 to 0.0083) | 0.0075 (0.0075 to 0.0076) | 0.972 |
| 32768 | gemm_shared_up | 0.0077 (0.0076 to 0.0078) | 0.0074 (0.0073 to 0.0076) | 0.957 |
| 32768 | gemm_wo | 0.0077 (0.0077 to 0.0078) | 0.0076 (0.0074 to 0.0077) | 0.981 |
| 32768 | sdpa_local | 0.0063 (0.0061 to 0.0063) | 0.0042 (0.0039 to 0.0042) | 0.668 |
| 32768 | rms_expert | 0.0019 (0.0019 to 0.0019) | 0.0010 (0.0010 to 0.0010) | 0.545 |
| 32768 | relu2_expert | 0.0009 (0.0009 to 0.0010) | 0.0005 (0.0004 to 0.0005) | 0.489 |

Summary, 16 threads: prefill 14.1 to 9.3 s per group at context 512 (B/A 0.66) and 17.5 to 13.0 s at 32768 (0.74); decode 0.0738 to
0.0638 s at 512 (0.86) and 0.0975 to 0.0695 s at 32768 (0.71). One thread: prefill 0.69 and 0.76 (single runs), decode 0.955 and 0.945. The A/A
control stays within 0.96 to 1.02 of A. By kernel: the MXFP4 prefill GEMM 0.62 to 0.66 (zero rows), rms and relu^2 of the experts 0.27 and
0.37 to 0.39 (vectorised and threaded), decode global attention at 32768 0.28 (31.8 to 9.0 ms a group), decode local attention 0.67 to 0.72,
decode MXFP4 GEMV 0.86 to 0.95. Two prefill rows got slower: `sdpa_local` 1.08 to 1.10 (about +0.03 s of a 9.3 s group) and `sdpa_global` at
32768 1.017 (+0.06 s). The cause was not found (untested guesses: the prefill attention launches have 512 query rows, where the per-launch
costs item 5 removed do not dominate; gattn's kept block sums at 512 rows would be 2 GiB, over the 64 MiB budget, so its product with V falls
back to 0026's cut by rows and only the reading of K and V changed).

### The paths alone (scripts/r23/attn_bench.cpp and gemv_bench.cpp, medians, same output hash both ways)

| path | shape | threads | A | B |
| --- | --- | ---: | ---: | ---: |
| global attention (0026) | 64 query heads, 8 kv heads, D 128, 32768 keys | 16 | 26.9 ms | 7.9 ms |
| | | 8 | 26.5 ms | 8.6 ms |
| | | 1 | 63 ms | 57 ms |
| exact local attention (0037) | the same heads, 512 keys | 16 | 4.6 ms | 1.7 ms |
| | | 1 | 6.2 ms | 2.7 ms |
| MXFP4 GEMV (0030) | 4096 x 8192 (up) | 16 | 43 GB/s | 50 to 55 GB/s |
| | | 1 | 7.9 GB/s | 9.0 GB/s |
| | 8192 x 4096 (down) | 16 | 59 GB/s | 62.6 GB/s |

These were single runs of the median of 20 to 200 calls each, not alternated A/B; the bf16 GEMV beside them reads 65 to 71 GB/s, so item 3 has
closed part of that gap, not all of it.

### What 0052 does not cover

* 1b, a denser MXFP4 prefill product, was not implemented; it is still the largest single share of prefill (5.7 of 9.3 s at 16 threads).
  AMX cannot keep the bits: `scripts/r23/amx_probe.cpp` (rig, one vCPU) computes 16 x 16 outputs with `TDPBF16PS` and with block_dp's
  `vdpbf16ps` chain over the same bf16 pairs, and 87% of the elements differ at 2048 k pairs and 27% at a single 16-pair tile, the same counts
  with the pairs of both operands swapped (so it is not the order inside a pair: the tile instruction does not round after each product as
  vdpbf16ps does). The tiles were right (largest relative difference 5.6e-5 at 16 pairs on normal data). What is left is a denser `vdpbf16ps`
  loop (block_dp already keeps 6 rows x 64 columns in 24 accumulators), or fusing the dequantisation into it; not tried.
* The global-attention cut keeps 0026's 256-key blocks; one block per piece of work means a context under about 4096 keys has fewer pieces than
  16 threads (no gain there, no loss measured).
* The decode GEMV is still under the bf16 GEMV's read rate.
* Simple mode: not run here beyond the CI scripts' own simple runs (`small_check.sh`, `fp4pre_check.sh`, `sdpa_exact_check.sh`); every change is
  behind turbo's gates.
* One rig (Xeon 8488C, AVX-512 with bf16); the AVX2 paths were checked for bits (`small_check.sh` avx2 run, unit tests), not timed.

## What this does not cover

* Measured: everything in the tables except the rows and sentences marked estimate. Estimated: the whole-token and whole-model figures (composed
  from 8 layers and the ends), the "removes" column of the ranking, and the vdpbf16ps-peak comparison.
* The prefill program is this round's own: real weights and real routing, but the gather/scatter by per-row copies, the padding to 32 rows, and one
  `k_qk` and one `k_combine` launch per token are choices a framework would make differently (its own kernels, which turbo may not recognise at all).
  Only one 512-token chunk was timed per context; a whole 32768-token prompt is 64 chunks whose attention cost grows with the position.
* No simple-mode runs (the stage costs of simple are in `turbo/docs/final-stack.md`), no other profile than `nvidia/b200`, no card, one rig.
* Prefill has no independent double-precision chain (each stage of three tokens per layer is checked against its own device inputs).
* The `perf` profiles cover the whole process including the 36 GiB upload; only the relative sizes of the compute functions are used.
* Layers 8 to 63 were not loaded: the composition assumes layers 4-7 (and 1-3) are typical.
* AMX, a split-K attention, row skipping and the other levers of the ranking were not tried.

## Reproduce

```
# on the rig: ~/r23/main = git archive 4598a7f6; shards 1-9 in ~/r23/ergo (scripts/r18/dl.sh with ~/r23 paths)
bash ~/r23/build.sh                                     # scripts/r18/build.sh with ~/r23 paths, engine and shims only
python3 -I scripts/r16/ergo_prep.py ~/r23/ergo ~/r23/prep47 4 5 6 7     # and prep13 1 2 3; scripts/r18/ergo_prep_ends.py -> prep-ends
bash scripts/r23/run_all.sh bins check trace decode kdecode prefill kprefill ends l13
bash scripts/r23/perf_all.sh                            # perf reports and membw, on the idle rig
python3 -I scripts/r23/ergo_table.py ~/r23/out > tables.md; python3 -I scripts/r23/rank.py ~/r23/out > rank.md
# patch 0052: ~/r23/new = this branch, built the same way; A/B and tables
bash scripts/r23/ab52.sh s2 proof prefill decode kprefill kdecode prefill1; python3 -I scripts/r23/ab52_table.py ~/r23/ab52/s2
g++ -O2 -std=c++20 -mamx-tile -mamx-bf16 scripts/r23/amx_probe.cpp -o amx_probe && taskset -c 0 ./amx_probe 200 2048
```
