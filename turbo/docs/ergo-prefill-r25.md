# Real Ergo, round 25 part C: patch 0056 (global attention in prefill, the bf16 GEMM at 16 threads, the MXFP4 decode GEMV)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r25-ergo3` (off main 1ce482ed, which carries round 24's 0054). **Patch 0056 has no patch file**: layer files only (`turbo/files/`),
no engine hunks, no shared file touched (interpreter.cpp, runtime.cpp, CMakeLists.txt and turbo.yml are as on main; the tests added are in
`test_turbo_sdpa` and `test_turbo_gemm16_view`, which turbo.yml's CPU turbo step already builds and runs). Work items (a) to (c) of ROUND25.md part
C, under the rule that turbo keeps the simulator's turbo bits. Scripts: `scripts/r25/`. Raw data: `docs/ergo-prefill-r25-data/` (`data/` below).

## Rig, build, weights

AWS r7i.4xlarge `i-0xxxxxxxxxxxxxxxx` (eu-central-1): Xeon Platinum 8488C (Sapphire Rapids, AVX-512 with BF16), 16 vCPU = 8 cores x 2
(vCPU i and i + 8 share a core), L2 2 MiB a core, no GPU (`data/meta/lscpu.txt`). Ubuntu 24.04, glibc 2.39, g++ 13.3, CUDA 13.0,
transparent huge pages `madvise`. Two Release builds by `scripts/r25/ergo_build.sh` (`scripts/r24/build.sh` with `~/r25` paths, `-DVGPU_LTO=OFF`,
engine and shims): **A** = `~/r25/main`, a `git archive` of 1ce482ed (main, with 0054); **B** = `~/r25/new`, the branch. A/A = A again.
Programs (`ergo_real`, `ergo_ends`, `ergo_prof`) built once for `sm_100a` against A's headers (`data/meta/bin-sha.txt`); the shim is chosen
per run by `LD_LIBRARY_PATH`. Profile `nvidia/b200`, turbo (`VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0`), `VGPU_JIT=1 VGPU_JIT_LINK=1
VGPU_JIT_FUSE=1`. 1 thread pinned to vCPU 2, 8 to vCPUs 0-7 (one per core), 16 to 0-15.

`Amazon-FMR/Ergo` revision 6c3135eb, shards 00001 to 00009 fetched again: **sha256 of the nine shards OK** against
`docs/real-models-data/meta/ergo_sha256.txt` (`data/meta/ergo_sha256_check.txt`); `config.json` was fetched but not checked. Manifests
by `scripts/r16/ergo_prep.py` (layers 4-7) and `scripts/r18/ergo_prep_ends.py`, unchanged.

## What changed and why the bits stay

### (a) Global attention in prefill (`turbo_sdpa.hpp`, 0026's `attention()`; new `turbo_vexp.hpp`)

0026 defines the result as three phases, each a fixed sequence of IEEE operations per (row, key) or per row:

1. score(i, j) = float(double(dots(q_i, k_j)) * scale), dots = a 16-lane float chain over the head dimension (lane l takes elements
   l, l + 16, ...; accumulator v mod 4 of the lane) and a fixed tree: t[l] = (a0 + a1) + (a2 + a3), u[l] = t[l] + t[l + 8], w[l] = u[l] + u[l + 4],
   (w0 + w2) + (w1 + w3);
2. the softmax: m = the row's float maximum, e_j = std::exp(double(score) - m), z = the double sum of the e_j in key order, the probability
   e_j / z rounded to float and to the I/O type;
3. the product with V: per 256-key block a float FMA chain over the block's keys (from +0), the blocks' sums added to the double output in
   block order.

**Where the bits do not allow a split.** Inside a 256-key block of phase 3 (one float chain per output element; cutting it changes the
roundings); the sum z of phase 2 over the keys of a row (one double chain); and any online (flash-style) softmax, which rescales partial sums
by exp(m_old - m_new) and so computes other numbers. The 16-lane tree of phase 1 is fixed too, but it is per score and needs no cut. **Where
they do:** every score is independent; the maximum is order-free except for +0/-0 and NaN (handled below); rows are independent in every
phase; phase 3's blocks may be computed in any order as long as their double additions happen in block order per row.

At 32768 keys and a 512-token chunk (64 query heads, 8 KV heads, d 128, bf16) the phases on round 24's code took 1353 / 748 / 1044 ms at
16 threads and 10481 / 7223 / 8055 ms at 1 thread (`gattn_bench`, phase timer, `data/phases.txt`). Phase 3 was the scaling problem: its
P buffer for the block cut (rows x blocks x Dv floats = 2 GiB here) does not fit 0052's 64 MiB cap, so it fell back to the cut by rows with
2 slabs a head, 16 pieces a chunk and 4 chunks with barriers. What 0056 changes, each the same operations in the same order:

* **Scores, packed** (`kt_pack`, `dots_rows`; used when a key head has 64 or more rows): the widened key block is packed 16 keys to a tile so
  that the 16 lanes of a vector are 16 keys. Lane l of the definition's four accumulators becomes four vectors, and the definition's
  lane-to-lane tree becomes additions of whole vectors in the same pairs (t[l], then t[l] + t[l + 8], then + (t[l + 4] + t[l + 12]),
  then (w0 + w2) + (w1 + w3)). Four rows share each loaded key vector; rows go in groups of 32 against one 8 KiB tile, so the tile and the
  group's queries stay in L1. The scale is applied in double on 8 lanes at a time (cvtps_pd, mul_pd, cvtpd_ps: the scalar's operations).
  One thread: 7.4 ns a score before, 3.5 after (`sdpa_kern_bench`, `data/kernels.txt`).
* **Product with V, more rows per V read** (`mix_rows`): up to 12 rows' chains in registers over 32 columns at a time, keys in runs of 128
  (a float stored and loaded between runs is the same float). Each element of V read serves 12 rows. One thread: 6.2 ns a (row, key)
  before, 2.4 after.
* **Product with V, a new cut where the block cut does not fit** (`copy_anywhere` and `rows x blocks x Dvp x 4 > block_cut_bytes`): a
  piece of work is a tile of 96 query rows of one (batch, value head); it goes through the blocks in key order, copies and widens each V
  block itself, and adds each row's block chain to the row's output in double. Per row these are the very float chains and double additions,
  in the same order, as the two older cuts; there are no barriers and 43 pieces a head (344 at this shape) instead of 16 a chunk. The decode
  shape still takes 0052's block cut (now with `mix_rows` for its rows).
* **Softmax, four rows a piece** (`kSoftmaxRows`): (i) the maximum with AVX-512 `vmaxps` where the result is a nonzero finite number and no
  element is NaN (then every order gives the same float); otherwise the old scalar loop (`std::max` order) for that row. (ii) The
  exponentials eight at a time with the bits of std::exp (`turbo_vexp.hpp`, below). (iii) Each row's z is still one double chain in key
  order; the four rows' chains are advanced side by side a 2048-key chunk at a time (four independent chains instead of one, so the adds
  overlap), and a row whose kept range does not cover the chunk falls back to its own loop. The probabilities are as before.
* **The score buffer** (4 GiB at this shape: rows x keys floats): allocated 2 MiB-aligned with `madvise(MADV_HUGEPAGE)`, and one such buffer
  is kept between calls (lent to one call at a time, up to `VGPU_TURBO_GATTN_KEEP_MB`, default 8192; 0 keeps none). Every page of a new
  buffer is zeroed by the kernel on first touch; at 16 threads that was about 0.43 s of each call (`kernel_init_pages` 18% of the samples).
  Every element read is written first, as before.

**The eight-lane exp** (`turbo_vexp.hpp`). glibc 2.28+ computes exp with a 128-entry table and a fixed polynomial; on a host with FMA the
ifunc runs the copy compiled with `-mfma` (`__exp_fma`). Its main path (2^-54 <= |x| < 512) was read off the disassembly of glibc 2.39's
libm (`scripts/r25/exp_fma.s`) and is done lane by lane with the same operations in the same order (the sequence is in the header). A lane
outside the main path (tiny, huge, infinite, NaN) is handed to std::exp itself. That the host's std::exp is this sequence is not assumed:
`enabled()` compares the two bit for bit on 1,417,120 arguments once per process (every table entry around and between the rounding
boundaries of k, random arguments over the main range and over attention's range) and the vector path is used only if all agree; a libm
with another algorithm or table, or glibc's non-FMA copy, fails at once and the scalar std::exp is used. `VGPU_TURBO_VEXP=0` turns it off.

All of (a) is on the AVX-512 table only; `VGPU_TURBO_GATTN_FAST=0` takes the table without the packed kernels, which also turns the vector
maximum and the eight-lane exp off (round 24's code paths, apart from the row-tile cut and the kept buffer, which are cuts and buffers only).
The AVX2 table is unchanged.

### (b) The bf16 GEMM with n = 512 (`turbo_gemm16.hpp` `gemm_tn`, `turbo_gemm16_view.hpp` `gemm_tn_view`)

On round 24's code the 8192 x 512 x 8192 product alone (`scripts/r23/gemm16_bench.cpp` via `paths_alone.sh gemm`) took 127 ms on 16
threads and 108 ms on 8 threads in the same 16-CPU mask. The cause is the row placement, not the threads: `new[]` puts the bench's weight rows
at a page + 16 bytes, so every 64-byte load of a row crosses a cache line. With the rows moved to offsets of 0 or 64 bytes the same product
took 96 ms at both 16 and 8 threads; at offsets of 16 or 32 bytes it took 127 and 108 again (`data/gemm-offsets.txt`). Split loads cost more when
both hardware threads of a core issue them, which is why 16 threads lost to 8.

0056 multiplies a block of rows that does not start on a 64-byte boundary (or whose row length is not a multiple of 64 bytes) from a copy
in a thread-local 64-byte aligned buffer (`detail::aligned_rows`, used by `gemm_tn_view` for row blocks of 4 or more rows), and `gemm_tn`'s
own row buffer is now aligned too. The copy holds the same values and each row's chains are unchanged, so the bits are the same. The
turbo trace counts the copies (`row blocks copied to a 64-byte boundary N`). Off: `VGPU_TURBO_GEMM16_ALIGN=0`.

A first version capped the FMA form at one thread per core (it brought the bench from 127 to 108 ms). It was removed: in the model it made
the bf16 GEMMs 2-3% slower (ab2's per-kernel timing, and `kcores`: 16 threads, ctx 32768, `gemm_qkv` median of 3 0.636 s on A, 0.657 with the cap, 0.641 with the cap
switched off in the same build; `data/ab3/tables.md`), and in the model 16 threads beat 8 for these GEMMs (A, ctx 512, one run each:
`gemm_qkv` 0.636 s at 16 threads, 0.653 at 8 on CPUs 0-7, 0.650 at 8 in the 16-CPU mask; `data/ab3/kthr-*`). The model's weights are already 64-byte aligned (the staging finds nothing to copy there:
see the proof's trace line), so in the model 0056's (b) changes nothing measurable: `kalign` (3 rounds in rotated order, ctx 32768,
16 threads) gives `gemm_qkv` 0.648 s (0.636 to 0.651) on A, 0.636 (0.635 to 0.640) on B and 0.636 (0.635 to 0.641) on B with `VGPU_TURBO_GEMM16_ALIGN=0`,
the other three bf16 GEMMs alike (`data/ab3/tables.md`): no difference beyond A's spread. The gain is for
callers whose rows are not aligned, as in the bench.

### (c) The MXFP4 decode GEMV (`turbo_fp4_gemv.hpp`): no change

The GEMV was measured alone (`scripts/r23/gemv_bench.cpp`, `paths_alone.sh gemv`, 5 rounds with A/A; table below): 4096 x 8192 weights at
47-48 GB/s on 16 threads and 49-50 on 8, 8192 x 4096 at 55 on 16 and 49-50 on 8. On one thread a set of matrices that fits in L2 (6 of
1024 x 1024) runs at 9.2 GB/s, about what one thread gets streaming from memory, so the kernel is bound by its instructions, not by memory.
`perf stat` of that run (`data/alone/gemv-perf.txt`; the counts include the bench's setup, so they are upper bounds): per 256 bytes of
weights (512 weights) at most 93 cycles, 71 uops on port 5 and 57 on port 0, port 1 nearly idle (10) as it is for 512-bit work. Port 5
is the busiest port.

Per 16 weights the kernel does a shift (port 0), a `vpermps` table lookup (port 5 only) and the FMA of the definition's chain (port 0 or 5),
plus a 4 x 16 dword transpose per 256 bytes: about 3 x 32 + 8 = 104 uops on the two vector ports per 256 bytes, so at best ~52 cycles if the
hardware split them evenly (an estimate). The FMA count is fixed by the bits (one product a weight, in the chain's order), and
`vpermps` reads only the low 4 bits of each index, so 7 of 8 nibbles need one shift and the first none: this is already the minimum of both.
Alternatives were worked through on paper and rejected, none removing a uop per 16 weights: `vpermw`/`vpermb` (also port 5, and give 16- or
8-bit values that still need widening), `vpmultishiftqb` (port 5), gathers (several uops a lane), a table indexed by two nibbles (256 entries,
a gather), pairing rows to share the lookup (each row has its own nibbles), and building the float from the nibble's bits with integer ops
(e2m1's subnormal 0.5 and zero need fixing up: more ops than the lookup). With the same bits there is no cheaper unpack on this core that
we found. What separates the measured count from that floor (setup in the counts, how the hardware assigns FMAs to ports, the loads) was
not taken apart further.
The 16-thread runs are faster than 8 here (the other hardware thread fills port slots the first leaves idle). Nothing was changed; `test_turbo_fp4_gemv` was run on B and passes.

## Proof (B, 16 threads, every turbo trace on; `scripts/r25/ab56.sh b2 proof`)

Output hashes as on main and in rounds 23 and 24: prefill **482cbe19db1d8f88** (context 512) and **f01e46c0b1101a3d** (32768), decode
**0d80478fcfee5913** and **6a4107afdb257c3f**. `CHECK` ok and `PASS` in both programs (each stage within its bound against ergo_prof's and
ergo_real's double-precision references; attention 0.412 and 0.386 of its bound in prefill), **every trace `mismatched=0`** (6 lines: the
every-launch checks of the MXFP4 prefill GEMM, the small kernels and the MXFP4 GEMV). The global attention of both contexts ran on the
host path (`[gattn] attention on avx512: 32768 query rows, keys 0 to 32768 of 32768`); the bf16 prefill products were all in 0054's FMA
form (`column quads in the FMA form 4462592, with vdpbf16ps 0; row blocks copied to a 64-byte boundary 0`): the model's weight rows are
already aligned, so (b)'s copy is never taken in the model. Logs: `data/b2/`. The same proof on the earlier build with the thread cap (`b1`)
gave the same four hashes, `CHECK` ok and every trace `mismatched=0` (`data/b1/`).

CI's own scripts (the cuDNN shim, in simple mode and turbo) on the earlier build with the cap, whose attention code is the final B's: `scripts/ergo-swa/same_bits.sh` PASS (17 cases),
`scripts/ergo-swa/gattn_check.sh` PASS (0026's path in 17 cases: the same bits at 1 and 8 threads and at AVX2, within the bound of simple
mode's), `scripts/r19/sdpa_exact_check.sh` PASS (simple mode's bits in 17 cases). Again on the final B's build: all three PASS (`data/ci/*-B2.txt`). Unit tests on the final B's build: `test_turbo_sdpa` 5/5, `test_turbo_gemm16` 6/6,
`test_turbo_gemm16_view` 4/4 (also with `VGPU_TURBO_GEMM16_ALIGN=0` and with 0054's FMA form off), `test_turbo_fp4_gemv` 5/5 (`data/unit/`).

**Simple mode keeps its bits.** Every change is in turbo layer headers reached only from turbo's gated paths (0026's `try_gattn`, 0027/0042's
`gemm_tn` and `gemm_tn_view`); simple mode does not call them. Measured: `sdpa_exact_check.sh` and `gattn_check.sh` compare B's turbo runs
with B's own simple-mode runs and pass. And A against B in simple mode (`scripts/r25/simple_ab.sh`, `data/simple/summary.txt`, final B):
the 17 cuDNN attention graphs of `gattn_check.sh` at 1 and 8 threads, every output element dumped and compared, **0 of 34 differ**; the
cuBLAS / cuBLASLt products of `ci_lt.sh` (4 shapes, simple mode at 1 thread and turbo at 16) **the same checksum on A and B in all 8**;
`fail=0`. Simple mode was not timed.

## A/B in the model (`scripts/r25/ab56.sh ab4 prefill decode prefill1 kprefill`, final B; tables: `data/ab4/tables.md`)

A = main 1ce482ed, B = this branch (final: aligned staging, no thread cap), A/A = A again. Prefill: `ergo_prof` 512 tokens, layers 4-7
(one group of 3 local + 1 global layer), 5 rounds with the order A, B, AA rotating by round, 8 threads on vCPUs 0-7 and 16 on 0-15; 1 thread
on vCPU 2 one round. Decode: `scripts/r16/ergo_ab.py`, 5 pairs, 1/8/16 threads. Medians (min to max). The same output hash in every run
of a cell, A and B alike.

Prefill (512 tokens), seconds per group of 4 layers:

| threads | context | A | B | A/A | B/A | AA/A |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 39.48 | 38.80 | - | 0.983 | - |
| 1 | 32768 | 63.74 | 47.82 | - | **0.750** | - |
| 8 | 512 | 7.749 (7.729 to 7.808) | 7.711 (7.616 to 8.511) | 7.763 (7.677 to 8.709) | 0.995 | 1.002 |
| 8 | 32768 | 11.80 (11.72 to 12.20) | 8.891 (8.859 to 9.922) | 11.88 (11.75 to 13.14) | **0.754** | 1.007 |
| 16 | 512 | 8.046 (7.973 to 9.150) | 7.967 (7.869 to 9.046) | 8.062 (8.037 to 9.099) | 0.990 | 1.002 |
| 16 | 32768 | 11.49 (11.34 to 12.63) | 9.105 (9.070 to 10.094) | 11.42 (11.40 to 12.48) | **0.793** | 0.994 |

Rounds 4 and 5 ran about 0.5-1.3 s slower in every arm (A, B and A/A alike; nothing else of ours was running on the rig: `ps` showed only the
chain), which is what the upper ends of the ranges are; with 5 rounds the medians are rounds 1-3's values, and the A/A control stays within 0.994-1.007.

Decode (one token), seconds per group of 4 layers (5 pairs):

| threads | context | A | B | A/A | B/A | AA/A |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 0.3395 (0.3361 to 0.3886) | 0.3325 (0.3278 to 0.3484) | 0.3366 | 0.979 | 0.991 |
| 1 | 32768 | 0.3983 (0.3938 to 0.4361) | 0.3720 (0.3701 to 0.3885) | 0.3959 | 0.934 | 0.994 |
| 8 | 512 | 0.0603 (0.0596 to 0.0701) | 0.0606 (0.0597 to 0.0622) | 0.0600 | 1.005 | 0.995 |
| 8 | 32768 | 0.0678 (0.0663 to 0.0721) | 0.0666 (0.0649 to 0.0682) | 0.0676 | 0.982 | 0.997 |
| 16 | 512 | 0.0556 (0.0546 to 0.0562) | 0.0575 (0.0566 to 0.0584) | 0.0549 | 1.034 | 0.987 |
| 16 | 32768 | 0.0650 (0.0618 to 0.0662) | 0.0630 (0.0626 to 0.0650) | 0.0647 | 0.969 | 0.995 |

Decode is not what 0056 targets. A decode step's 8 query rows a KV head (`Gk*Sq` = 8, under the 64 the packed scores need) keep the
old score kernel, but the softmax's vector maximum and eight-lane exp and the twelve-row product with V apply, so a small gain at ctx 32768
(0.934 at 1 thread, 0.97-0.98 at 8 and 16) fits; at 8 and 16 threads it is about the A/A spread. The paths alone
show the decode attention itself at 0.81 B/A (ctx 32768, 8 and 16 threads) and 0.73 (1 thread). The 16-thread ctx 512 cell (1.034, outside A/A's 0.987) was not looked into; round 25's earlier run on the build with the cap
gave 1.005 for the same cell (AA/A 1.017; `data/ab2/tables.md`).

Per stage and kernel (`kprof=1`, 16 threads, 3 rounds, A then B each round), the parts 0056 changes:

| context | kernel | A | B | B/A |
| ---: | --- | ---: | ---: | ---: |
| 32768 | `sdpa_global` | 3.362 (3.362 to 3.370) | 1.181 (1.172 to 1.238) | **0.351** |
| 32768 | `qk_sdpa` stage | 3.859 (3.838 to 3.867) | 1.556 (1.514 to 1.627) | 0.403 |
| 32768 | `sdpa_local` | 0.432 (0.405 to 0.442) | 0.312 (0.280 to 0.323) | 0.721 |
| 512 | `sdpa_global` | 0.111 (0.101 to 0.114) | 0.085 (0.075 to 0.086) | 0.767 |
| 512 | `sdpa_local` | 0.338 (0.303 to 0.343) | 0.229 (0.228 to 0.258) | 0.677 |
| 32768 | `gemm_qkv` (bf16) | 0.619 (0.619 to 0.633) | 0.623 (0.622 to 0.645) | 1.006 |

(The local layers' attention also goes through 0026's `attention()` with a 1024-key window, so the packed kernels speed it too.) Kernels
0056 does not touch read 1.001-1.07 B/A in this run (`fp4_gemm_up` 1.006 and 1.007, `rms_expert` 1.033 and 1.072); A always ran before B here,
so this is not separated from order. In `kalign` (rotated order, `data/ab3/tables.md`) the bf16 GEMMs of B equal A's.

The earlier A/B on the build with the thread cap (`data/ab2/tables.md`, same method, a slower period of the rig: A 12.19 s at 16 threads,
ctx 32768) gave 0.751 / 0.812 at 8 / 16 threads, ctx 32768, and 0.751 at 1 thread; its bf16 GEMMs were 1.023-1.035 (the cap), which the
final B no longer has. In its round 4 an fp4 bench of this round overlapped two runs (`prefill-r4-t8-AA` and `prefill-r4-t16-A`); both are
the maxima of their cells, so its medians are unaffected.

The ends (`ergo_ends`, the embedding, dense layer 0 and the head's bf16 GEMV; ab2 only): unchanged, the same hashes 057aaec9ddd24e04 and
fea07f1ffc7803f6 (`data/ab2/ends-table.md`).

## The paths alone (`scripts/r25/paths_alone.sh`; tables: `data/alone/tables.md`, `data/alone2/tables.md`)

Each bench built at the engine's -O3 against A's and B's headers, 5 rounds (gattn1: 3) with A, B, A/A rotating, pinned vCPUs. Median over
rounds of each run's median (min to max). A and B print the same output hash in every cell.

Global attention (`gattn_bench.cpp`, one Ergo global layer: 64 query heads, 8 KV heads, d 128, bf16, causal, K and V read in place), ms:

| threads | keys | query rows | A | B | B/A | AA/A |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 32768 | 512 | 3425.3 (3409.2 to 3431.8) | 1172.4 (1169.3 to 1179.0) | **0.342** | 0.998 |
| 8 | 32768 | 512 | 4324.5 (4309.0 to 4374.3) | 1262.1 (1254.1 to 1267.6) | **0.292** | 1.000 |
| 1 | 32768 | 512 | 25837 (25802 to 25854) | 10168 (10156 to 10173) | **0.394** | 0.998 |
| 16 | 512 | 512 | 67.9 (67.1 to 71.2) | 41.8 (41.0 to 42.9) | 0.616 | 1.017 |
| 8 | 512 | 512 | 77.3 (75.8 to 78.3) | 46.3 (45.7 to 47.5) | 0.599 | 0.996 |
| 16 | 32768 | 1 (decode) | 9.244 (9.119 to 9.485) | 7.519 (7.442 to 7.587) | 0.813 | 1.011 |
| 8 | 32768 | 1 (decode) | 9.999 (9.925 to 10.092) | 8.080 (7.946 to 8.119) | 0.808 | 0.990 |
| 1 | 32768 | 1 (decode) | 66.6 (66.1 to 66.7) | 48.8 (48.8 to 49.6) | 0.733 | 0.994 |
| 16 | 512 | 1 (decode) | 1.001 (0.999 to 1.001) | 0.661 (0.655 to 0.678) | 0.660 | 1.000 |
| 8 | 512 | 1 (decode) | 0.998 (0.992 to 1.001) | 0.662 (0.655 to 0.663) | 0.663 | 0.997 |

(The attention code of these runs is the final B's; the gattn runs were made on the build with the cap, which does not touch attention.)

bf16 GEMM (`gemm16_bench.cpp`, m 8192, n 512, k 8192, rows from `new[]`: 16 bytes past a line), ms, final B (`data/alone2/`):

| threads | A | B | B/A | AA/A |
| ---: | ---: | ---: | ---: | ---: |
| 16 (0-15) | 127.1 (127.0 to 127.2) | **95.1** (95.0 to 95.7) | 0.748 | 1.001 |
| 8 (0-7) | 106.6 (106.4 to 107.0) | 95.3 (95.1 to 95.5) | 0.894 | 0.999 |
| 1 (2) | 822.5 (822.2 to 823.4) | 739.6 (737.8 to 740.2) | 0.899 | 1.000 |

16 threads are no longer slower than 8 (95.1 against 95.3 ms; on A 127.1 against 106.6). The removed cap had given 108.7 at 16 threads
(`data/alone/tables.md`).

MXFP4 decode GEMV (`gemv_bench.cpp`, unchanged by 0056), GB/s: B/A 0.976 to 1.016, AA/A 0.998 to 1.025 (`data/alone/tables.md`).

## Tests

* `test_turbo_sdpa` (CI: turbo.yml CPU turbo step):
  * `turbo_sdpa_kernels_match_the_definition`: in addition, on the AVX-512 table, `kt_pack` + `dots_rows` against the definition's `dots`
    and scale, and `mix_rows` against `mix`, by memcmp: head dimensions 1 to 256 (every tail), blocks of 1 to 256 keys, 1 to 37 rows (every
    remainder of the four-row and 32-row groups), 1 to 25 rows for `mix_rows`, signed zeros, a zero row (2160 cases).
  * `turbo_sdpa_vexp_is_std_exp`: the eight-lane exp against std::exp by memcmp on 1,400,231 arguments (the self-check's, 200,000 random
    scores against seven maxima including plus and minus infinity, the special values: zeros, infinities, NaN, the denormal minimum,
    overflow and underflow edges; lengths that leave a tail).
  * `turbo_sdpa_operation_same_bits_however_cut`: three new problems (a 40-row causal prefill with 8 query and 2 KV heads, zero rows, two
    row tiles a head; a 70-row bf16 prefill over 2300 keys with a 2100-key window, past one softmax chunk; a 64-row bf16 prefill whose scores
    overflow to infinities and NaN), and a third way of cutting V (`block_cut_bytes = 0`: the row-tile cut): 540 runs, the scalar
    definition's bits in each (out, stats, max, sum).
  * A mutation check on the rig: swapping w1 and w2 in the packed tree fails both kernel and operation tests.
* `test_turbo_gemm16_view` `rows_off_a_line_are_multiplied_from_an_aligned_copy` (CI: turbo.yml CPU turbo step): weight rows at byte
  offsets 0, 2, 16, 32, 48 and 62 from a 64-byte line, given in one piece or in 64 KiB chunks, on 1 and 3 threads (144 products): the bits
  of `gemm_tn` in every one, and the trace counter shows a copy exactly when the offset is not a multiple of 64.

## Not tested, not done

* Only this rig's CPU (Sapphire Rapids, r7i.4xlarge). No AMD CPU, no AVX2-only CPU timed (the AVX2 table is unchanged; `gattn_check.sh` runs it
  for bits only), no machine with more than 16 vCPUs.
* Simple mode was compared with A only through `scripts/r25/simple_ab.sh` (17 cuDNN attention graphs and 4 cuBLAS/cuBLASLt products) and
  CI's own scripts; it was not timed, and the Ergo programs were not run in simple mode.
* The model's bf16 prefill GEMMs at 16 threads run at about 128 ms per 8192 rows (derived from `gemm_qkv`'s 0.636 s a group: an estimate), against 96 ms for the
  aligned bench product of the same shape alone: the gap was not explained. (b)'s staging does not act there (no copies in the trace).
* The MXFP4 prefill GEMM (`fp4_gemm_up`/`down`, the largest kernels) was not touched; whether it, too, loses from both hardware threads of a
  core was not measured.
* (c): no cheaper unpack with the same bits was found; the gap between the measured port counts and the estimated floor was not taken apart.
* `config.json` of the weights was fetched but not sha-checked.
* The `VGPU_TURBO_GATTN_KEEP_MB` kept buffer (8 GiB by default) was not tested under memory pressure; the trade (memory held between
  calls against ~0.43 s of page zeroing a call at ctx 32768) was measured only on this 128 GiB rig.
* A CI run of the branch (no PR is opened by this round): the new tests ran on the rig, built as turbo.yml's targets, not in GitHub Actions.

## Reproduce

On an r7i.4xlarge (or any AVX-512 BF16 machine) with CUDA 13.0 and the weights as in `turbo/docs/real-models.md`:

```
bash scripts/r25/ergo_build.sh                       # A = ~/r25/main (main 1ce482ed), B = ~/r25/new (this branch)
bash scripts/r25/ab56.sh setup prep bins prepends  # manifests and programs
bash scripts/r25/ab56.sh b2 proof                # hashes, CHECK, traces
bash scripts/r25/ab56.sh ab4 prefill decode prefill1 kprefill
bash scripts/r25/ab56.sh ab3 kcores kalign       # kcores needs the earlier build with the cap (commit efdaf650)
python3 -I scripts/r25/ab56_table.py ~/r25/ab56/ab4 > tables.md
bash scripts/r25/paths_alone.sh ~/r25/alone gattn gattn1 gemm gemv && python3 -I scripts/r25/alone_table.py ~/r25/alone
bash scripts/r25/simple_ab.sh ~/r25/simple
```
