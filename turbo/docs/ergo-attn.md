# Ergo decode attention and the small kernels on host threads (round 19, part 1, patch 0037)

Branch `r19-ergoattn` (off `r15-ergo-fold` at 48eb98f2, patches 0001 to 0035), patch `turbo/patches/0037-ergo-attn.patch`, files
`turbo/files/include/vgpu/simd/turbo_sdpa_exact.hpp` and `turbo/files/nvidia/src/cudnn_sdpa_exact.inc` (attention),
`turbo/files/include/vgpu/simd/turbo_small_kernels.hpp` and `turbo/files/include/vgpu/sass/small_direct.hpp` (the small kernels), unit test
`turbo/files/tests/unit/test_turbo_ergo_attn.cpp`, launch-path checks `scripts/r19/sdpa_exact_check.sh` and `scripts/r19/small_check.sh`, programs and
drivers in `scripts/r19/`. Raw data: `docs/ergo-attn-data/`. Read first: `turbo/docs/ergo-swa.md` (patch 0022, the windowed attention planner),
`turbo/docs/ergo-gattn.md` (patch 0026, single-precision attention for large operations), `turbo/docs/ergo-fp4mt.md` (patch 0030, the recognise-and-verify pattern
this part copies for the small kernels).

Why: after patch 0030 the decode step of an Ergo layer group in turbo was 0.141 s at 16 threads, and 47% of it was the attention stage (q/k norm, rotary
and the cuDNN attention call at a short context), 0.066 s that did not go down with more threads. Most of the rest that did not scale was the small
launches around the MXFP4 experts (RMS norms, relu^2, the weighted combine). This part makes both run on host threads, with the bits they had.

**The tensors are synthetic** (`scripts/r19/ergo_synth.cu`: `scripts/r16/ergo_real.cu` with the manifest replaced by pseudo-random tensors of the real
sizes, one set of 256 experts shared by the four layers). The rig cannot hold real layers. The time profile of the synthetic group matches the published
real one (0.148 s against 0.141 s at 16 threads, context 512, before the patch: median of the A/B below).

## Result in short

Decode step of a 4-layer Ergo group (layers 4 to 7: three local layers with a window of 512 and one global layer), `nvidia/b200`, turbo, seconds per
group, median of 5 alternating pairs (range). "Before" is `r15-ergo-fold`; the control is a byte copy of before's libraries. Rig c7i.4xlarge (Sapphire
Rapids, 8 cores / 16 vCPUs, AVX-512), pinned with `taskset` (1 thread on vCPU 2, 8 on 0-7, 16 on 0-15).

| threads | context | before | control / before | with 0037 | speed-up | output hash (all 15 runs) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 512 | 0.4701 (0.4687 to 0.4744) | 1.014 | **0.4224** (0.4133 to 0.4232) | 1.11x | 350f59d13b9e28fd |
| 1 | 32768 | 0.5307 (0.5263 to 0.5327) | 0.990 | **0.4831** (0.4778 to 0.4892) | 1.10x | 69f967bf00a0c3e3 |
| 8 | 512 | 0.1512 (0.1492 to 0.1519) | 0.988 | **0.0799** (0.0789 to 0.0811) | 1.89x | 350f59d13b9e28fd |
| 8 | 32768 | 0.1612 (0.1590 to 0.1630) | 0.998 | **0.1055** (0.1034 to 0.1085) | 1.53x | 69f967bf00a0c3e3 |
| 16 | 512 | 0.1482 (0.1457 to 0.1508) | 0.989 | **0.0767** (0.0757 to 0.0775) | 1.93x | 350f59d13b9e28fd |
| 16 | 32768 | 0.1596 (0.1555 to 0.1613) | 0.997 | **0.1035** (0.1018 to 0.1066) | 1.54x | 69f967bf00a0c3e3 |

By stage, medians over the same runs, summed over the group's four layers (seconds; ranges in `docs/ergo-attn-data/stage_table.md`):

| threads | context | attention stage (q/k kernel + cuDNN call), before -> after | cuDNN call alone | experts' small kernels | combine | MXFP4 products (not this part) | everything else (not this part) |
| ---: | ---: | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0583 -> 0.0219 (2.7x) | 0.0549 -> 0.0215 | 0.0137 -> 0.0029 | 0.0040 -> 0.0007 | 0.1388 / 0.1401 | 0.2564 / 0.2542 |
| 8 | 512 | 0.0622 -> 0.0097 (6.4x) | 0.0601 -> 0.0095 | 0.0135 -> 0.0027 | 0.0026 -> 0.0007 | 0.0281 / 0.0257 | 0.0434 / 0.0404 |
| 16 | 512 | 0.0672 -> 0.0092 (7.3x) | 0.0656 -> 0.0089 | 0.0130 -> 0.0028 | 0.0026 -> 0.0006 | 0.0264 / 0.0282 | 0.0390 / 0.0361 |
| 1 | 32768 | 0.1171 -> 0.0887 | 0.1139 -> 0.0884 | 0.0139 -> 0.0031 | 0.0042 -> 0.0008 | 0.1398 / 0.1402 | 0.2552 / 0.2521 |
| 8 | 32768 | 0.0738 -> 0.0388 | 0.0719 -> 0.0386 | 0.0135 -> 0.0026 | 0.0026 -> 0.0004 | 0.0270 / 0.0237 | 0.0445 / 0.0396 |
| 16 | 32768 | 0.0741 -> 0.0388 | 0.0727 -> 0.0385 | 0.0137 -> 0.0032 | 0.0024 -> 0.0006 | 0.0282 / 0.0266 | 0.0407 / 0.0347 |

* The attention stage now goes down with threads (0.0219, 0.0097, 0.0092 s at 1, 8, 16 threads, context 512); before it went up (0.0583, 0.0622, 0.0672).
* At context 32768 the global layer's attention (64 rows of 32,768 keys) is still taken by patch 0026's single-precision path, about 0.033 s at 16 threads,
  unchanged; the three local layers fell from about 0.013 s each to about 0.002 s. That is why the 32768 column gains less.
* The q/k norm kernel, the experts' RMS norms and relu^2, and the combine: 0.0172 -> 0.0037 s per group at 16 threads (context 512), and 4 to 9x at one thread.
* Same output bits as before the patch in every run of every setting (the hash column), and as with the two paths switched off (section "Same bits").
* What is left at 16 threads (context 512, 0.077 s): the MXFP4 products 0.028 s (patch 0030; part 2 of this round), and 0.036 s "everything else",
  which is the bf16 GEMVs of the attention projections, the gate and the router and shared expert (cuBLAS in the simulator's library), outside this part.

`scripts/r17/fp4_layer.cu experts=256 layers=4 tokens=4` (the routed-expert stage alone, with its RMS norms, relu^2 and combine; same rig and method,
turbo, seconds per group, median of 5 alternating pairs, checksum a1f49f219324a0a9 in all 45 runs):

| threads | before | control / before | with 0037 | speed-up |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1565 (0.1536 to 0.1578) | 0.994 | **0.1362** (0.1348 to 0.1423) | 1.15x |
| 8 | 0.0449 (0.0415 to 0.0461) | 0.882 | **0.0258** (0.0254 to 0.0259) | 1.74x |
| 16 | 0.0443 (0.0438 to 0.0444) | 0.993 | **0.0273** (0.0265 to 0.0277) | 1.62x |

(The control at 8 threads was 12% faster than before; the before runs at 8 threads have the widest range of the table, 0.0415 to 0.0461. The 8-thread
gain is therefore 1.5x to 1.74x depending on which of the two is taken as the baseline.)

## 1. Attention: the exact path, threaded

Before, a cuDNN attention under the threshold of patch 0026 (65,536 scores; a decode step at short context, or every local layer with a window of 512)
went to `run_sdpa`, which builds the [batch, heads, rows, keys] score rectangle as vectors of doubles, computes every score as one double chain with
`vgpu::hostgemm` (no fused multiply-add, no reassociation), applies the band masks as minus infinity, runs `softmax_rows`, rounds the probabilities to
the I/O type and multiplies by V with another double chain per output. One thread, and most of its time is allocating, filling and walking those
vectors, which is why it was flat (or worse) with more simulator threads.

`try_sdpa_exact` (`cudnn_sdpa_exact.inc`, called in `run_op` right after patch 0026's `try_gattn`) takes the operation when it is plain attention
(half or bf16 Q, K, V and output; no padding or sequence lengths, pages, sink, dropout, FP8 descales, statistics or other extra outputs, no additive
bias; dense K and V; a score subgraph that is absent or only minus-infinity band masks, which patch 0022's planner turns into each row's key range and
checks against the masks' own predicate). It copies only the kept keys of K and V off the device, and `turbo_sdpa_exact::attention`:

1. widens K into blocks of [D][256] doubles and V into rows of doubles, once per key/value head (in parallel, one item per head and block);
2. runs one item per (batch, query head) on the turbo thread pool (`turbo_gemv::Pool`, sized by `hostpar::plan`): for each row, the scores of the kept
   keys, each the same double chain `run_sdpa` computes (`acc += q[d] * k[d]` for d = 0, 1, ..., D-1, then times the scale, then rounded to float), eight
   keys to an AVX-512 vector with separate `vmulpd` and `vaddpd` (the file is compiled with `fp-contract=off`; `docs/ergo-attn-data/no_fma.txt`: no FMA
   instruction in the compiled path); then the row's maximum, `exp(x - max)`, their sum in key order, each divided by the sum and rounded to the I/O
   type (`vc::round_to`), all as `softmax_rows` does them; then each output as the P V chain in key order;
3. writes the result with the same `store` call `run_sdpa` ends with.

Why the bits are the same: every score, probability and output is the same sequence of IEEE double operations on the same values. The one difference is
that keys outside a row's band are left out. In `run_sdpa` such a key has score minus infinity, so `exp(-inf - max)` is exactly +0: adding +0 to the
running sum of exponentials does not change it (it is positive), and in the P V chain the term is `+0 * v`, which is +0 for finite v (the path refuses
non-finite K or V) and does not change a sum that is not -0. A sum that is -0 cannot occur: the chain starts at +0.0 and +0 + -0 is +0. A row with no
kept key gives zeros, as `run_sdpa`'s `softmax_rows` does (maximum minus infinity). This is patch 0022's argument, applied to all keys rather than to
the blocks outside a window.

It refuses (and `run_sdpa` runs as before) when a Q, K or V value is not finite, when an output is not finite (a score that overflows float makes
`run_sdpa`'s row NaN; the unit test has that case), when the widened K and V would exceed 1 GiB, or on anything in the list above.
`VGPU_TURBO_SDPA_EXACT=0` turns it off; `VGPU_TURBO_CPU_LEVEL=avx2` lowers it to its scalar code (same bits).

With patch 0026 switched off (`VGPU_TURBO_GATTN=0`), the exact path also takes the global layer at context 32768 (64 rows of 32,768 keys): one run at
16 threads, 1.4592 s in `run_sdpa` before, 0.3429 s with 0037, same output hash 1902ae85f85b5798 (`docs/ergo-attn-data/verify.txt`). Patch 0026's path
does it in 0.033 s with last-bit differences (`turbo/docs/ergo-gattn.md`), so it stays first.

## 2. The small kernels, recognised and verified

`small_direct::Attempt` (in `Device::launch`'s SASS path, after patch 0030's `fp4_direct`) does for five kernels what 0030 does for the MXFP4 decode
kernel: `k_rms` (RMS norm of float, bf16 or bf16-rounded float input, float or bf16 output, optionally gated with a residual), `k_qk` (per-head RMS norm
of q and k, rotary, writing q and the k/v cache rows), `k_relu2`, and `k_combine` in two forms (with the shared expert added, and `fp4_layer.cu`'s
without). They are the kernels of `scripts/r16/ergo_real.cu`, `scripts/r19/ergo_synth.cu` and `scripts/r17/fp4_layer.cu`.

* Shape: the parameter sizes must be one of the five layouts, the grid and block one-dimensional, no dynamic shared memory, no cluster.
* Code screen (once per code hash): only the instructions these kernels compile to (float add, multiply, FMA, compare, MUFU and FCHK for the IEEE
  division and square root, integer and uniform address arithmetic, constant loads, branches); the two that reduce through shared memory must have BAR,
  LDS and STS, the others none. `mxfp4_gemv` has `k_combine`'s parameter sizes and is screened out by its `F2FP` (`docs/ergo-attn-data/ergo_trace16.txt`:
  `screened_out=1`).
* Learning: the first launch of each key (code hash, kind, grid, block, the scalars that steer control flow, the low bits of the pointers and which are
  null) runs in the simulator; the host function's result is compared with the simulator's, every output byte, and the simulator's launch must have
  written exactly those bytes (no atomics, no local stores). After one agreeing launch whose outputs changed (`VGPU_TURBO_SMALL_CHECK=<n>` for more,
  `all` to never trust) launches of that key run on the host: each output range is stored with `MemoryManager::store_run` and the learned launch
  statistics are returned. A disagreement turns that code off for the process.
* A trusted launch whose host result has a NaN goes back to the simulator. The path is off under `VGPU_COUNTERS`, `VGPU_COUNTERS_FILE`, `VGPU_MEMO`,
  any of the simulator's debug or failure-injection switches, `VGPU_TURBO_SMALL=0`, and in simple mode.

The host functions (`turbo_small_kernels.hpp`) are the kernels' statements in the kernels' order, single precision, with `std::fma` exactly where nvcc
contracts (`s += v * v` in `k_rms`; the kernels' `__fmul_rn` / `__fadd_rn` elsewhere), compiled with contraction off. A taken launch is computed on the
calling thread: in the simulator each of these launches was a launch's fixed cost plus a few thousand warp instructions on one host thread (one block),
0.1 to 0.3 ms; on the host it is microseconds, so this stage stops mattering rather than scaling (0.0026 to 0.0032 s per group at 1, 8 and 16 threads).

## Same bits

* `scripts/r19/ergo_synth.cu`, 16 threads, both contexts: with 0037, with 0037 and both paths off (`VGPU_TURBO_SDPA_EXACT=0 VGPU_TURBO_SMALL=0`), with every
  small launch checked (`VGPU_TURBO_SMALL_CHECK=all`) and before: 350f59d13b9e28fd and 69f967bf00a0c3e3 in all (`verify.txt`, `ergo_check_all.txt`).
  In the CHECK=all run 384 launches were compared with the simulator and none differed (`rms` 208, `relu2` 144, `combine` 16, `qk` 16; the 193 of them whose
  outputs already held the same bytes are counted as "unproven": they agree but do not count towards trust).
* All 90 timed runs of the A/B: the hash of their setting and context (`ergo_raw.jsonl`).
* `fp4_layer.cu`: checksum a1f49f219324a0a9 before and after, turbo and simple, and with CHECK=all (288 launches compared, 0 different; `fp4_check_all.txt`).
* Simple mode: `ergo_synth` 8094a9c2c553fb55 / 559074fa412e619f before and after (`verify.txt`). Both paths return at their first line when turbo is off.
* `scripts/r19/sdpa_exact_check.sh` (CI): the 17 cuDNN graphs of `scripts/ergo-swa/swa_same_bits.cu` (half and bf16; decode, prefill chunks, causal bands top-left
  and bottom-right, windows of 1 to 700, a window wider than the context, global attention masked and unmasked, batch 2, head dimension 40) in simple mode,
  in turbo with the path off, and on at 1 and 8 threads and in scalar code: the same bits in all, the path taken in 16 cases and declined in the additive-bias one.
* `scripts/r19/small_check.sh` (CI): `scripts/r19/small_kernels.cu` (every form of the five kernels, new inputs at every repeat, a kernel with relu^2's
  parameters and other arithmetic, a NaN into a trusted shape), sm_90 and sm_100a: the same checksum in simple mode, turbo on 1 and 3 threads, CHECK=all
  and off; every kind taken on the host; the swapped kernel found out at its first launch (`mismatched=1`) and its launches left to the simulator; the NaN
  launch given back.
* `test_turbo_ergo_attn` (CI, "CPU turbo tests"): `attention` against `run_sdpa`'s loops written out over the whole key range with the masks as minus
  infinity (Ergo's decode shapes, prefill bands, odd head dimensions, batches, more rows than keys, a single key, overflowing scores, refusals of NaN and
  infinity), scalar and AVX-512, on 1, 3 and 8 threads taking items in reverse order; the small kernels against their CUDA source run thread by thread
  over a shared array, with zeros of both signs, denormals, bf16 rounding ties, NaN and infinity. 7 of 7 pass on the rig (`unit_test.txt`).
* `scripts/ergo-swa/same_bits.sh` and `gattn_check.sh` still pass with 0037 (`swa_same_bits.txt`, `gattn_check.txt`); `same_bits.sh` now switches the exact
  path off in its turbo runs, since the exact path takes these operations before the windowed path it tests.

## Not tested, limits

* No real weights and no real Ergo program: the synthetic group only. The small-kernel path recognises the kernels of this repository's Ergo programs,
  not PyTorch's or any other framework's kernels for the same operations; a real PyTorch Ergo run gets the attention path (cuDNN) but not the small kernels.
* CI did not run (no pull request); every test named above was run on the rig only.
* Prefill was not timed. The attention path takes prefill chunks (the chunk and top-left graphs among the 17 above), with the same bits.
* AVX2-only hosts: the scalar code is checked for bits (unit test, `sdpa_exact_check.sh`), not timed.
* The global layer at long context keeps patch 0026's single-precision path and its last-bit differences (`turbo/docs/ergo-gattn.md`); with that path off, the
  exact path gives the same bits as simple mode in 0.34 s instead of 1.46 s (one run).
* The small kernels' IEEE division and square root (MUFU with FCHK in the simulator, `1.0f / sqrtf(...)` on the host) are proved equal only on the launches
  the simulator ran first and on CHECK=all; a launch of a trusted key with inputs that reach a case the checked launches did not is not compared.
  The unit test covers the host side against the source's arithmetic, including denormals and specials, but not the simulator's MUFU model.

## Reproduce

On the rig (CUDA 13.0 at `/usr/local/cuda-13.0`, cudnn-frontend from `engine/nvidia/tests/e2e/fetch_cudnn_frontend.sh`, the pip cuDNN only for linking):

    cmake -B build -DVGPU_LTO=OFF && CMAKE_BUILD_PARALLEL_LEVEL=16 cmake --build build --target vgpu-enterprise   # then the shims in build/engine-build
    nvcc -std=c++17 -O2 -gencode arch=compute_100a,code=sm_100a -cudart shared -I$CUDNN/include -I$FE scripts/r19/ergo_synth.cu -o ergo_synth -lcublas -L$CUDNN/lib -l:libcudnn.so.9
    python3 -I scripts/r19/ab.py --bin ergo_synth --pairs 5 --split 1 --ctx 512,32768 --threads 1:2 --threads 8:0-7 --threads 16:0-15 \
      --cfg before-turbo=<before>/build/engine-build/shim:turbo --cfg after-turbo=<after>/build/engine-build/shim:turbo --cfg aa-turbo=<copy of before>/shim:turbo --out raw.jsonl
    python3 -I scripts/r19/table.py raw.jsonl
    scripts/r19/fp4_ab.sh fp4_layer fp4.txt before=<before shim> after=<after shim> aa=<copy shim>
    scripts/r19/sdpa_exact_check.sh build/engine-build; scripts/r19/small_check.sh build/engine-build

The control is a copy of before's `shim/` directory together with the libraries its links point to (`../libcudart.so.13` and so on).
