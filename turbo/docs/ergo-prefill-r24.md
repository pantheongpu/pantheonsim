# Real Ergo, round 24 part F: patch 0054 (MXFP4 prefill GEMM, decode GEMVs, bf16 prefill GEMM)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r24-ergo2` (off `r23-ergoprof` 101dbd3a: main + patch 0052). **Patch 0054 has no patch file**: layer files only (`turbo/files/`),
no engine hunks. Work items (a) to (e) of round 23's ranking (`turbo/docs/ergo-profile-r23.md`, "What to make faster next" and "What 0052 does not
cover"), all under the rule that turbo keeps the simulator's turbo bits. Scripts: `scripts/r24/`. Raw data: `docs/ergo-prefill-r24-data/`.

## Rig, build, weights

AWS r7i.4xlarge `i-0xxxxxxxxxxxxxxxx` (us-west-1): Xeon Platinum 8488C (Sapphire Rapids, AVX-512 with BF16), 16 vCPU = 8 cores x 2, no GPU
(`meta/lscpu.txt`). CUDA 13.0, g++ 13. Two Release builds by `scripts/r24/build.sh` (`scripts/r18/build.sh` with `~/r24` paths, `-DVGPU_LTO=OFF`,
engine and shims): **A** = `~/r24/main`, a `git archive` of 101dbd3a; **B** = `~/r24/new`, the branch. A/A = A again. Programs (`ergo_real`,
`ergo_ends`, `ergo_prof`) built once for `sm_100a` against A's headers (`meta/bin-sha.txt`); the shim is chosen per run by `LD_LIBRARY_PATH`.
Profile `nvidia/b200`, turbo (`VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0`), `VGPU_JIT=1 VGPU_JIT_LINK=1 VGPU_JIT_FUSE=1`.
1 thread pinned to vCPU 2, 8 to vCPUs 0-7 (one per core), 16 to 0-15.

`Amazon-FMR/Ergo` revision 6c3135eb, shards 00001 to 00009 and `config.json` fetched again: **sha256 of all ten files OK** against round 16/18's
records (`meta/ergo_sha256_check.txt`). Manifests by `scripts/r16/ergo_prep.py` (layers 4-7) and `scripts/r18/ergo_prep_ends.py`, unchanged.

## What changed and why the bits stay

The same two facts carry (a) and (d):

* **vdpbf16ps is two FMAs.** Per lane, `vdpbf16ps` adds a bf16 pair into a float as `acc = fma(a.hi, b.hi, acc); acc = fma(a.lo, b.lo, acc)`,
  each rounded to nearest even, with denormal inputs read as zero and denormal results flushed. `scripts/r24/dp_order_probe.cpp` compared the two
  on 60 million lanes of normal operands, exact cancellations and signed zeros: no difference (the other order, low half first, differs in 23%).
  So where nothing can be denormal and no product can overflow, the two FMAs give the instruction's bits.
* **Two FMAs are faster than one vdpbf16ps on this core.** `scripts/r24/dp_peak.cpp` (24 independent accumulators, registers only): 512-bit
  `vdpbf16ps` 0.686 a TSC tick, `vfmadd231ps` 2.681 (about one every two cycles against two a cycle), and one `vdpbf16ps` does two FMAs'
  work, so the FMA form does the same products in about half the issue slots (an estimate), less the cost of splitting each bf16 pair.

The gates are exponent bounds checked before anything is computed; a launch, panel or column quad that fails them takes the old `vdpbf16ps`
path unchanged:

* every nonzero input is a normal number (no denormal, infinity or NaN);
* the smallest exponents add up so that every product is a multiple of 2^-126: then every partial sum is a multiple of 2^-126 too (a sum of such
  multiples rounded to a float is one), and a nonzero multiple of 2^-126 is normal, so the flush never acts;
* the largest exponents add up so that no product reaches 2^128 (a sum that overflows is infinity both ways).

(a) **MXFP4 prefill GEMM** (`turbo_fp4_gemm.hpp`, 0038's `block_dp` chain; `fma_twin_ok`). Gate: x's biased exponents E and the panel's scale
   bytes s with E_min + s_min >= 136 and E_max + s_max <= 378 (an E2M1 weight is a multiple of 0.5 times 2^(s - 127), at most 6 times it). Real
   Ergo prefill has E 107..140, s about 117..128: about 80 binades of margin. The FMA path also dequantises each panel chunk once into floats
   (the bf16 word's value exactly) that stay in L1, takes rows in runs of five with 4R accumulators over 64 columns, and pads x's row stride by a
   cache line. The chain of every output is the old one in k order. Off: `VGPU_TURBO_FP4_GEMM_FMA=0`. `VGPU_TURBO_FP4_TRACE=1` prints
   `fma_tasks` and `dp_tasks` (tasks = a panel and a run of rows). Tests (`test_turbo_fp4_gemm`): `fma_form_same_bits_as_the_turbo_hmma_kernel`
   (against the engine's own turbo HMMA kernel) and `fma_form_conditions` (gate edges each side).
(b) **MXFP4 decode GEMV** (`turbo_fp4_gemv.hpp`, `row_avx512`). The two lane sums were an array the compiler kept on the stack (each scale step
   waited for a store and a load) and the final 32-lane tree ran as scalar code. Now two named registers and a vector butterfly that adds the
   same pairs in the same steps. Test: `test_turbo_fp4_gemv` has two new shapes whose odd scale groups use the second register.
(c) **bf16 decode GEMV** (`turbo_gemv.hpp`, `rows_bf16_dp`): prefetches 2 KiB ahead of the row it reads (`VGPU_GEMV_AHEAD`), as the MXFP4
   GEMV does; the hardware prefetcher stops at each 4 KiB page. A prefetch names an address only, so the arithmetic is unchanged. Test:
   `test_turbo_gemv` `turbo_gemv_bf16_prefetch_past_the_end` (rows ending at an unmapped page, the bits of a heap copy).
(d) **bf16 GEMM with n = 512** (0027's `gemm_tn` and 0042's `gemm_tn_view`, `turbo_gemm16.hpp`):
   * `rows4_bf16_dp_blocked`: three rows of A against the four columns at a time, same chains (`VGPU_TURBO_GEMM16_BLOCKED=0` off);
   * `quads_bf16`: the two `vdpbf16ps` chains of `rows4_bf16_dp` (s over the even 32-element chunks, t over the odd ones and the masked tail,
     then `sum512(s, t)`) as two FMAs per pair. Gate per column quad and per block of rows (`twin16_ok`): no denormal, infinite or NaN input,
     Ea_min + Ex_min >= 142 and Ea_max + Ex_max <= 380 (bf16 biased exponents). Rows and columns are split into float halves in registers as
     they are read; k is cut into 16-step segments so the quad's columns stay in L1, with the sums kept between segments. A first version that
     split the column quad into a buffer first was slower than the blocked kernel (it waited on the columns' loads) and was dropped; with no
     segments it was 118 ms against 95-99 (8 threads). Off: `VGPU_TURBO_GEMM16_FMA=0`. `VGPU_TURBO_GEMM16_TRACE=1` counts the quads each way.
     Tests (`test_turbo_gemm16`): `turbo_gemm16_blocked_rows_same_bits_as_one_row_at_a_time` (858 cases) and
     `turbo_gemm16_fma_form_same_bits_as_vdpbf16ps` (1280 cases: gate edges at 142/141 and 380/381, a denormal in A, inf and NaN in a column,
     overflow; each compared with `rows4_bf16_dp` by memcmp, and the quad counts checked).
     As before 0054, a NaN result from `gemm_tn` keeps its class but may differ in sign or payload (the compiler commutes adds); the FMA form
     never sees a NaN (gated out).
(e) **sdpa slowdowns**: no change made. 0052 left prefill sdpa_local at 1.08 (512) and 1.10 (32768) and sdpa_global at 32768 at 1.017 of
   round 23's main. In this round's kprof A/B (16 threads, 3 rounds, table below) B's sdpa_local is 0.940 and 0.933 of A, sdpa_global 0.964 and
   0.990, with no attention code changed. Against round 23's pre-0052 numbers (0.3114 and 0.3914 s, another r7i.4xlarge, so not a controlled
   comparison) B's sdpa_local (0.3213 and 0.4032 s) is at 1.03. sdpa_local is about 4% of a prefill group; what is left of the gap was judged
   not worth another build and A/B cycle in this round.

## Proof (B, 16 threads, every turbo trace on; `scripts/r24/ab54.sh b1 proof`)

Output hashes as on main and in round 23: prefill **482cbe19db1d8f88** (context 512) and **f01e46c0b1101a3d** (32768), decode
**0d80478fcfee5913** and **6a4107afdb257c3f**. `CHECK` ok and `PASS` in both programs (each stage within its bound against ergo_prof's and
ergo_real's double-precision references), **every trace `mismatched=0`** (14 lines). The new paths were taken throughout:

* `vgpu turbo fp4 gemm: direct=7274 checked=14 mismatched=0 ... fma_tasks=699648 dp_tasks=0` (every MXFP4 prefill task in the FMA form);
* `[vgpu] turbo_gemm16: 64 products read in place ..., 0 not; column quads in the FMA form 4462592, with vdpbf16ps 0` (every bf16 prefill quad);
* decode: `[vgpu] turbo_gemv: 80 products read in place ... 0 copied`, `vgpu turbo fp4: direct=254 checked=2 mismatched=0`.

Embedding, layer 0 and head (`ends` step, check=1 on B at 16 threads first): `ok`, `argmax_device = argmax_reference = 229311`, hashes
057aaec9ddd24e04 (512) and fea07f1ffc7803f6 (32768), the hashes of round 23's `ends-ab.jsonl`; A, B and A/A gave them in every run below.

Unit tests on the rig (B's build): `test_turbo_fp4_gemm` 6/6, `test_turbo_fp4_gemv` 5/5, `test_turbo_gemv` 4/4, `test_turbo_gemm16` 6/6,
`test_turbo_gemv_mt` 4/4, `test_turbo_gemm16_view` 3/3; `test_turbo_gemm16` and `test_turbo_gemm16_view` pass again with
`VGPU_TURBO_GEMM16_FMA=0`. They are existing CI targets (`turbo.yml` builds and runs them), so no workflow change. Logs: `b1/`.

## A/B on the rig (`scripts/r24/ab54.sh ab2 prefill decode ends prefill1 kprefill kdecode`)

A = 101dbd3a (0052), B = the branch (0054), A/A = A again. Prefill: ergo_prof, 512 tokens, 5 rounds at 8 and 16 threads with the order of A,
B and A/A rotating each round; at 1 thread one run each of A and B. Decode and the ends: `scripts/r16/ergo_ab.py` and `scripts/r18/ends_ab.py`
unchanged, 5 alternating pairs of A, B, A/A at 1, 8 and 16 threads. Kernel and stage splits: kprof=1 at 16 threads, 3 rounds of A and B.
Median (min to max); the hash column lists every output hash of the cell's runs (one hash: A, B and A/A gave the same bits). Tables by
`scripts/r23/ab52_table.py` and `scripts/r24/ends_table.py`; data in `ab2/`.

#### Prefill (512 tokens): seconds per group of 4 layers

| threads | context | A (0052) | B (0054) | A/A | B/A | AA/A | hashes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 512 | 48.53 | 33.12 | - | 0.682 | - | 482cbe19db1d8f88 |
| 1 | 32768 | 65.92 | 54.92 | - | 0.833 | - | f01e46c0b1101a3d |
| 8 | 512 | 9.4782 (9.4635 to 9.5017) | 7.2870 (7.2139 to 7.3105) | 9.4780 (9.4617 to 9.5451) | 0.769 | 1.000 | 482cbe19db1d8f88 |
| 8 | 32768 | 13.35 (13.33 to 13.37) | 11.11 (11.08 to 11.18) | 13.34 (13.34 to 13.39) | 0.832 | 0.999 | f01e46c0b1101a3d |
| 16 | 512 | 9.6618 (9.6407 to 9.7651) | 7.6444 (7.5486 to 7.6650) | 9.6663 (9.6083 to 9.7116) | 0.791 | 1.000 | 482cbe19db1d8f88 |
| 16 | 32768 | 12.96 (12.91 to 13.06) | 10.90 (10.86 to 10.95) | 12.96 (12.92 to 13.01) | 0.841 | 1.000 | f01e46c0b1101a3d |

#### Decode (one token): seconds per group of 4 layers

| threads | context | A (0052) | B (0054) | A/A | B/A | AA/A | hashes | runs not ok |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 512 | 0.3522 (0.3496 to 0.3541) | 0.3198 (0.3190 to 0.3234) | 0.3536 (0.3506 to 0.3563) | 0.908 | 1.004 | 0d80478fcfee5913 | 0 |
| 1 | 32768 | 0.4076 (0.4062 to 0.4128) | 0.3748 (0.3744 to 0.3763) | 0.4067 (0.4053 to 0.4107) | 0.920 | 0.998 | 6a4107afdb257c3f | 0 |
| 8 | 512 | 0.0652 (0.0630 to 0.0690) | 0.0598 (0.0579 to 0.0608) | 0.0650 (0.0644 to 0.0663) | 0.917 | 0.997 | 0d80478fcfee5913 | 0 |
| 8 | 32768 | 0.0723 (0.0691 to 0.0742) | 0.0674 (0.0666 to 0.0694) | 0.0713 (0.0700 to 0.0726) | 0.932 | 0.986 | 6a4107afdb257c3f | 0 |
| 16 | 512 | 0.0634 (0.0629 to 0.0639) | 0.0588 (0.0561 to 0.0600) | 0.0634 (0.0630 to 0.0644) | 0.927 | 1.000 | 0d80478fcfee5913 | 0 |
| 16 | 32768 | 0.0698 (0.0690 to 0.0706) | 0.0677 (0.0638 to 0.0699) | 0.0694 (0.0688 to 0.0704) | 0.970 | 0.994 | 6a4107afdb257c3f | 0 |

#### prefill (512 tokens), 16 threads, kprof=1: seconds per group by stage, A and B, 3 rounds

| context | stage | A (0052) | B (0054) | B/A |
| ---: | --- | ---: | ---: | ---: |
| 512 | experts | 6.3655 (6.3255 to 6.3663) | 4.9080 (4.8709 to 4.9198) | 0.771 |
| 512 | router_shared | 1.4350 (1.4280 to 1.4505) | 1.0461 (1.0364 to 1.0484) | 0.729 |
| 512 | norm_qkv | 0.8475 (0.8449 to 0.8482) | 0.5948 (0.5934 to 0.6017) | 0.702 |
| 512 | wo_gate | 0.7498 (0.7434 to 0.7523) | 0.5133 (0.5114 to 0.5201) | 0.685 |
| 512 | qk_sdpa | 0.5129 (0.5077 to 0.5156) | 0.4877 (0.4853 to 0.4913) | 0.951 |
| 512 | combine | 0.0960 (0.0948 to 0.0968) | 0.0968 (0.0949 to 0.0978) | 1.008 |
| 32768 | experts | 6.4064 (6.3774 to 6.4081) | 4.9182 (4.9180 to 4.9308) | 0.768 |
| 32768 | qk_sdpa | 3.8207 (3.7934 to 3.9156) | 3.7657 (3.7496 to 3.7823) | 0.986 |
| 32768 | router_shared | 1.4351 (1.4277 to 1.4474) | 1.0471 (1.0447 to 1.0496) | 0.730 |
| 32768 | norm_qkv | 0.8409 (0.8365 to 0.8485) | 0.5948 (0.5920 to 0.6006) | 0.707 |
| 32768 | wo_gate | 0.7522 (0.7467 to 0.7527) | 0.5204 (0.5193 to 0.5245) | 0.692 |
| 32768 | combine | 0.0955 (0.0946 to 0.0972) | 0.0965 (0.0952 to 0.0966) | 1.010 |

#### prefill (512 tokens), 16 threads, kprof=1: seconds per group by kernel (the ten largest under A)

| context | kernel | A (0052) | B (0054) | B/A |
| ---: | --- | ---: | ---: | ---: |
| 512 | fp4_gemm_up | 2.9958 (2.9882 to 3.0017) | 2.2847 (2.2791 to 2.2883) | 0.763 |
| 512 | fp4_gemm_down | 2.8064 (2.7753 to 2.8139) | 2.0863 (2.0630 to 2.0912) | 0.743 |
| 512 | gemm_qkv | 0.8313 (0.8295 to 0.8321) | 0.5796 (0.5780 to 0.5859) | 0.697 |
| 512 | gemm_wo | 0.6874 (0.6820 to 0.6893) | 0.4703 (0.4687 to 0.4761) | 0.684 |
| 512 | gemm_shared_up | 0.6677 (0.6677 to 0.6740) | 0.4709 (0.4676 to 0.4732) | 0.705 |
| 512 | gemm_shared_down | 0.6656 (0.6571 to 0.6733) | 0.4708 (0.4667 to 0.4715) | 0.707 |
| 512 | sdpa_local | 0.3419 (0.3368 to 0.3427) | 0.3213 (0.3207 to 0.3241) | 0.940 |
| 512 | rms_expert | 0.3073 (0.3020 to 0.3093) | 0.3011 (0.2968 to 0.3038) | 0.980 |
| 512 | relu2_expert | 0.1520 (0.1498 to 0.1525) | 0.1402 (0.1390 to 0.1410) | 0.922 |
| 512 | sdpa_global | 0.1136 (0.1126 to 0.1162) | 0.1095 (0.1068 to 0.1100) | 0.964 |
| 32768 | sdpa_global | 3.3359 (3.3036 to 3.4125) | 3.3009 (3.2906 to 3.3217) | 0.990 |
| 32768 | fp4_gemm_up | 3.0126 (3.0063 to 3.0174) | 2.2873 (2.2842 to 2.2888) | 0.759 |
| 32768 | fp4_gemm_down | 2.8349 (2.8207 to 2.8356) | 2.0943 (2.0854 to 2.1047) | 0.739 |
| 32768 | gemm_qkv | 0.8254 (0.8214 to 0.8326) | 0.5792 (0.5765 to 0.5850) | 0.702 |
| 32768 | gemm_wo | 0.6897 (0.6842 to 0.6901) | 0.4725 (0.4708 to 0.4761) | 0.685 |
| 32768 | gemm_shared_down | 0.6690 (0.6636 to 0.6721) | 0.4708 (0.4698 to 0.4709) | 0.704 |
| 32768 | gemm_shared_up | 0.6624 (0.6614 to 0.6720) | 0.4720 (0.4711 to 0.4756) | 0.713 |
| 32768 | sdpa_local | 0.4322 (0.4275 to 0.4454) | 0.4032 (0.4021 to 0.4078) | 0.933 |
| 32768 | rms_expert | 0.3049 (0.3029 to 0.3089) | 0.3036 (0.3027 to 0.3061) | 0.996 |
| 32768 | relu2_expert | 0.1476 (0.1463 to 0.1477) | 0.1406 (0.1383 to 0.1437) | 0.953 |

#### decode, 16 threads, kprof=1: seconds per group by stage, A and B, 3 rounds

| context | stage | A (0052) | B (0054) | B/A |
| ---: | --- | ---: | ---: | ---: |
| 512 | experts | 0.0247 (0.0246 to 0.0253) | 0.0240 (0.0237 to 0.0243) | 0.972 |
| 512 | router_shared | 0.0172 (0.0161 to 0.0173) | 0.0142 (0.0138 to 0.0157) | 0.826 |
| 512 | norm_qkv | 0.0089 (0.0088 to 0.0090) | 0.0075 (0.0074 to 0.0076) | 0.843 |
| 512 | wo_gate | 0.0080 (0.0076 to 0.0086) | 0.0065 (0.0065 to 0.0067) | 0.812 |
| 512 | qk_sdpa | 0.0066 (0.0056 to 0.0069) | 0.0066 (0.0064 to 0.0071) | 1.000 |
| 512 | combine | 0.0003 (0.0003 to 0.0003) | 0.0003 (0.0003 to 0.0003) | 1.000 |
| 32768 | experts | 0.0234 (0.0230 to 0.0235) | 0.0229 (0.0225 to 0.0229) | 0.979 |
| 32768 | router_shared | 0.0152 (0.0151 to 0.0155) | 0.0130 (0.0125 to 0.0131) | 0.855 |
| 32768 | qk_sdpa | 0.0144 (0.0142 to 0.0144) | 0.0141 (0.0138 to 0.0144) | 0.979 |
| 32768 | norm_qkv | 0.0088 (0.0088 to 0.0088) | 0.0074 (0.0073 to 0.0075) | 0.841 |
| 32768 | wo_gate | 0.0073 (0.0072 to 0.0074) | 0.0063 (0.0061 to 0.0063) | 0.863 |
| 32768 | combine | 0.0003 (0.0003 to 0.0003) | 0.0003 (0.0003 to 0.0003) | 1.000 |

#### decode, 16 threads, kprof=1: seconds per group by kernel (the ten largest under A)

| context | kernel | A (0052) | B (0054) | B/A |
| ---: | --- | ---: | ---: | ---: |
| 512 | fp4_gemv_up | 0.0125 (0.0124 to 0.0127) | 0.0122 (0.0120 to 0.0123) | 0.975 |
| 512 | fp4_gemv_down | 0.0106 (0.0106 to 0.0110) | 0.0103 (0.0101 to 0.0104) | 0.962 |
| 512 | gemm_qkv | 0.0089 (0.0088 to 0.0089) | 0.0074 (0.0073 to 0.0075) | 0.831 |
| 512 | gemm_shared_down | 0.0080 (0.0076 to 0.0081) | 0.0065 (0.0063 to 0.0066) | 0.815 |
| 512 | gemm_shared_up | 0.0078 (0.0072 to 0.0078) | 0.0064 (0.0064 to 0.0082) | 0.829 |
| 512 | gemm_wo | 0.0077 (0.0073 to 0.0083) | 0.0063 (0.0063 to 0.0065) | 0.815 |
| 512 | sdpa_local | 0.0048 (0.0042 to 0.0048) | 0.0048 (0.0047 to 0.0052) | 0.998 |
| 512 | sdpa_global | 0.0016 (0.0012 to 0.0018) | 0.0015 (0.0015 to 0.0017) | 0.969 |
| 512 | rms_expert | 0.0010 (0.0010 to 0.0010) | 0.0010 (0.0010 to 0.0010) | 0.990 |
| 512 | gemm_router | 0.0010 (0.0009 to 0.0010) | 0.0008 (0.0006 to 0.0009) | 0.827 |
| 32768 | fp4_gemv_up | 0.0115 (0.0114 to 0.0116) | 0.0113 (0.0111 to 0.0113) | 0.982 |
| 32768 | fp4_gemv_down | 0.0103 (0.0100 to 0.0104) | 0.0100 (0.0099 to 0.0100) | 0.963 |
| 32768 | sdpa_global | 0.0095 (0.0092 to 0.0095) | 0.0095 (0.0093 to 0.0096) | 1.002 |
| 32768 | gemm_qkv | 0.0087 (0.0087 to 0.0087) | 0.0073 (0.0072 to 0.0074) | 0.839 |
| 32768 | gemm_shared_up | 0.0071 (0.0071 to 0.0072) | 0.0059 (0.0057 to 0.0060) | 0.833 |
| 32768 | gemm_shared_down | 0.0071 (0.0071 to 0.0074) | 0.0062 (0.0059 to 0.0062) | 0.865 |
| 32768 | gemm_wo | 0.0071 (0.0070 to 0.0072) | 0.0059 (0.0059 to 0.0060) | 0.834 |
| 32768 | sdpa_local | 0.0047 (0.0045 to 0.0050) | 0.0044 (0.0043 to 0.0045) | 0.938 |
| 32768 | rms_expert | 0.0010 (0.0010 to 0.0010) | 0.0010 (0.0010 to 0.0011) | 1.040 |
| 32768 | gemm_router | 0.0005 (0.0005 to 0.0006) | 0.0005 (0.0005 to 0.0006) | 0.963 |

Reading the kernel split: the MXFP4 prefill GEMM (a) is 0.74 to 0.76 of A, the four bf16 prefill GEMMs (d) 0.68 to 0.71, the bf16 decode
GEMVs (c) 0.82 to 0.87, the MXFP4 decode GEMV (b) only 0.96 to 0.98. The attention kernels were not changed; sdpa_local reads 0.93 to 0.94
of A and sdpa_global 0.96 to 1.00 in these 3 rounds, which is not a measured effect of 0054 (no A/A in the kprof step).

#### Embedding, dense layer 0, output head (seconds per token)

| threads | context | column | A | B | A/A | B/A | AA/A |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | total | 0.5529 (0.5452 to 0.5619) | 0.4709 (0.4704 to 0.4746) | 0.5445 (0.5444 to 0.5473) | 0.852 | 0.985 |
| 1 | 512 | layer0 | 0.1356 (0.1344 to 0.1421) | 0.1166 (0.1161 to 0.1180) | 0.1345 (0.1345 to 0.1358) | 0.860 | 0.992 |
| 1 | 512 | head | 0.4149 (0.4107 to 0.4197) | 0.3546 (0.3540 to 0.3568) | 0.4099 (0.4084 to 0.4126) | 0.855 | 0.988 |
| 1 | 512 | head_norm_gemv | 0.4134 (0.4092 to 0.4181) | 0.3531 (0.3525 to 0.3553) | 0.4084 (0.4070 to 0.4112) | 0.854 | 0.988 |
| 1 | 512 | mlp_up | 0.0514 (0.0510 to 0.0539) | 0.0443 (0.0441 to 0.0451) | 0.0510 (0.0510 to 0.0517) | 0.862 | 0.992 |
| 1 | 512 | mlp_down | 0.0519 (0.0514 to 0.0573) | 0.0441 (0.0438 to 0.0445) | 0.0514 (0.0512 to 0.0515) | 0.850 | 0.990 |
| 1 | 32768 | total | 0.5470 (0.5443 to 0.5532) | 0.4707 (0.4701 to 0.4726) | 0.5438 (0.5434 to 0.5481) | 0.861 | 0.994 |
| 1 | 32768 | layer0 | 0.1347 (0.1346 to 0.1355) | 0.1162 (0.1160 to 0.1165) | 0.1350 (0.1344 to 0.1355) | 0.863 | 1.002 |
| 1 | 32768 | head | 0.4117 (0.4095 to 0.4177) | 0.3545 (0.3539 to 0.3560) | 0.4090 (0.4085 to 0.4124) | 0.861 | 0.993 |
| 1 | 32768 | head_norm_gemv | 0.4102 (0.4080 to 0.4162) | 0.3531 (0.3525 to 0.3546) | 0.4076 (0.4070 to 0.4110) | 0.861 | 0.994 |
| 1 | 32768 | mlp_up | 0.0510 (0.0510 to 0.0513) | 0.0442 (0.0441 to 0.0445) | 0.0511 (0.0509 to 0.0515) | 0.867 | 1.002 |
| 1 | 32768 | mlp_down | 0.0515 (0.0512 to 0.0517) | 0.0436 (0.0435 to 0.0438) | 0.0516 (0.0512 to 0.0517) | 0.847 | 1.002 |
| 8 | 512 | total | 0.0801 (0.0797 to 0.0853) | 0.0699 (0.0691 to 0.0711) | 0.0798 (0.0796 to 0.0800) | 0.873 | 0.996 |
| 8 | 512 | layer0 | 0.0213 (0.0211 to 0.0219) | 0.0186 (0.0182 to 0.0188) | 0.0212 (0.0209 to 0.0215) | 0.873 | 0.995 |
| 8 | 512 | head | 0.0584 (0.0581 to 0.0640) | 0.0509 (0.0505 to 0.0522) | 0.0584 (0.0582 to 0.0586) | 0.872 | 1.000 |
| 8 | 512 | head_norm_gemv | 0.0570 (0.0567 to 0.0625) | 0.0495 (0.0491 to 0.0507) | 0.0570 (0.0567 to 0.0572) | 0.868 | 1.000 |
| 8 | 512 | mlp_up | 0.0075 (0.0074 to 0.0077) | 0.0066 (0.0064 to 0.0066) | 0.0075 (0.0074 to 0.0076) | 0.880 | 1.000 |
| 8 | 512 | mlp_down | 0.0073 (0.0072 to 0.0074) | 0.0062 (0.0061 to 0.0064) | 0.0072 (0.0072 to 0.0074) | 0.849 | 0.986 |
| 8 | 32768 | total | 0.0800 (0.0797 to 0.0812) | 0.0695 (0.0688 to 0.0734) | 0.0797 (0.0795 to 0.0803) | 0.869 | 0.996 |
| 8 | 32768 | layer0 | 0.0214 (0.0212 to 0.0217) | 0.0187 (0.0182 to 0.0201) | 0.0213 (0.0209 to 0.0215) | 0.874 | 0.995 |
| 8 | 32768 | head | 0.0585 (0.0580 to 0.0592) | 0.0509 (0.0503 to 0.0530) | 0.0583 (0.0580 to 0.0584) | 0.870 | 0.997 |
| 8 | 32768 | head_norm_gemv | 0.0570 (0.0566 to 0.0578) | 0.0495 (0.0489 to 0.0516) | 0.0569 (0.0566 to 0.0570) | 0.868 | 0.998 |
| 8 | 32768 | mlp_up | 0.0075 (0.0074 to 0.0076) | 0.0065 (0.0065 to 0.0071) | 0.0075 (0.0074 to 0.0075) | 0.867 | 1.000 |
| 8 | 32768 | mlp_down | 0.0073 (0.0073 to 0.0076) | 0.0062 (0.0062 to 0.0067) | 0.0073 (0.0072 to 0.0075) | 0.849 | 1.000 |
| 16 | 512 | total | 0.0718 (0.0717 to 0.0728) | 0.0610 (0.0608 to 0.0611) | 0.0736 (0.0725 to 0.0795) | 0.850 | 1.025 |
| 16 | 512 | layer0 | 0.0192 (0.0188 to 0.0195) | 0.0165 (0.0164 to 0.0166) | 0.0191 (0.0190 to 0.0196) | 0.859 | 0.995 |
| 16 | 512 | head | 0.0527 (0.0523 to 0.0531) | 0.0443 (0.0440 to 0.0445) | 0.0535 (0.0529 to 0.0602) | 0.841 | 1.015 |
| 16 | 512 | head_norm_gemv | 0.0512 (0.0508 to 0.0517) | 0.0428 (0.0426 to 0.0430) | 0.0520 (0.0514 to 0.0587) | 0.836 | 1.016 |
| 16 | 512 | mlp_up | 0.0068 (0.0067 to 0.0071) | 0.0057 (0.0057 to 0.0058) | 0.0069 (0.0066 to 0.0071) | 0.838 | 1.015 |
| 16 | 512 | mlp_down | 0.0065 (0.0064 to 0.0068) | 0.0056 (0.0055 to 0.0056) | 0.0066 (0.0065 to 0.0069) | 0.862 | 1.015 |
| 16 | 32768 | total | 0.0722 (0.0717 to 0.0728) | 0.0609 (0.0604 to 0.0615) | 0.0730 (0.0717 to 0.0771) | 0.843 | 1.011 |
| 16 | 32768 | layer0 | 0.0191 (0.0189 to 0.0196) | 0.0165 (0.0163 to 0.0166) | 0.0193 (0.0191 to 0.0194) | 0.864 | 1.010 |
| 16 | 32768 | head | 0.0528 (0.0524 to 0.0530) | 0.0440 (0.0439 to 0.0448) | 0.0534 (0.0523 to 0.0575) | 0.833 | 1.011 |
| 16 | 32768 | head_norm_gemv | 0.0513 (0.0511 to 0.0515) | 0.0426 (0.0424 to 0.0434) | 0.0520 (0.0509 to 0.0561) | 0.830 | 1.014 |
| 16 | 32768 | mlp_up | 0.0069 (0.0067 to 0.0071) | 0.0056 (0.0056 to 0.0058) | 0.0068 (0.0068 to 0.0069) | 0.812 | 0.986 |
| 16 | 32768 | mlp_down | 0.0065 (0.0065 to 0.0065) | 0.0055 (0.0055 to 0.0056) | 0.0067 (0.0065 to 0.0067) | 0.846 | 1.031 |

Output hashes per (threads, context), all configurations: 1/512: 057aaec9ddd24e04; 1/32768: fea07f1ffc7803f6; 8/512: 057aaec9ddd24e04; 8/32768: fea07f1ffc7803f6; 16/512: 057aaec9ddd24e04; 16/32768: fea07f1ffc7803f6. Failed runs: 0.

## The paths alone (`scripts/r24/paths_alone.sh`, quiet rig, 5 alternating rounds)

Each changed path on its own, old against new, at the Ergo shapes; old and new alternate within each round. Old = A's code: the MXFP4 prefill
GEMM bench carries round 23's product (`scripts/r24/old_fp4_gemm.hpp`) and runs both in one process, comparing every output bit; the bf16 GEMM
bench runs the branch with `VGPU_TURBO_GEMM16_FMA=0 VGPU_TURBO_GEMM16_BLOCKED=0` (0027's row kernel, as in A); the GEMV benches are built
twice, against A's and B's headers. Median over the 5 rounds of each round's median (min to max). Data in `paths/`.

| path | shape | threads | old | new | new/old | output |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| MXFP4 prefill GEMM, ms | 4096 x 8192 (19 of 32 rows) | 1 | 18.569 (18.329 to 18.799) | 10.714 (10.433 to 11.016) | 0.577 | same bits |
| MXFP4 prefill GEMM, ms | 8192 x 4096 (19 of 32 rows) | 1 | 20.595 (20.281 to 21.425) | 12.339 (12.151 to 12.436) | 0.599 | same bits |
| MXFP4 prefill GEMM, ms | 4096 x 8192 (19 of 32 rows) | 8 | 3.240 (3.206 to 3.325) | 2.009 (1.963 to 2.015) | 0.620 | same bits |
| MXFP4 prefill GEMM, ms | 8192 x 4096 (19 of 32 rows) | 8 | 3.763 (3.535 to 3.932) | 2.119 (2.064 to 2.128) | 0.563 | same bits |
| MXFP4 prefill GEMM, ms | 4096 x 8192 (19 of 32 rows) | 16 | 3.512 (3.451 to 3.522) | 2.428 (2.365 to 2.537) | 0.691 | same bits |
| MXFP4 prefill GEMM, ms | 8192 x 4096 (19 of 32 rows) | 16 | 3.498 (3.310 to 3.735) | 2.108 (2.070 to 2.138) | 0.603 | same bits |
| bf16 prefill GEMM (n 512), ms | 2048 x 8192 | 1 | 281.470 (280.600 to 282.960) | 167.350 (166.820 to 167.800) | 0.595 | same hash |
| bf16 prefill GEMM (n 512), ms | 8192 x 8192 | 8 | 160.740 (158.450 to 162.040) | 96.350 (95.610 to 98.710) | 0.599 | same hash |
| bf16 prefill GEMM (n 512), ms | 8192 x 8192 | 16 | 137.580 (135.280 to 141.780) | 119.180 (116.290 to 121.090) | 0.866 | same hash |
| bf16 decode GEMV, GB/s | 10240 x 8192 | 1 | 10.400 (10.300 to 10.400) | 12.100 (11.900 to 12.100) | 1.163 | same hash |
| bf16 decode GEMV, GB/s | 8192 x 8192 | 1 | 10.400 (10.100 to 10.400) | 12.100 (12.100 to 12.100) | 1.163 | same hash |
| bf16 decode GEMV, GB/s | 10240 x 8192 | 8 | 76.100 (75.400 to 76.500) | 88.400 (87.000 to 88.500) | 1.162 | same hash |
| bf16 decode GEMV, GB/s | 8192 x 8192 | 8 | 75.500 (74.000 to 75.900) | 88.300 (87.000 to 88.600) | 1.170 | same hash |
| bf16 decode GEMV, GB/s | 10240 x 8192 | 16 | 83.800 (83.300 to 84.200) | 101.400 (99.800 to 102.300) | 1.210 | same hash |
| bf16 decode GEMV, GB/s | 8192 x 8192 | 16 | 84.000 (82.900 to 84.300) | 101.900 (100.500 to 102.000) | 1.213 | same hash |
| MXFP4 decode GEMV, GB/s | 4096 x 8192 | 1 | 8.900 (8.600 to 9.000) | 9.400 (9.100 to 9.400) | 1.056 | same hash |
| MXFP4 decode GEMV, GB/s | 8192 x 4096 | 1 | 8.800 (8.800 to 9.000) | 9.500 (9.400 to 9.500) | 1.080 | same hash |
| MXFP4 decode GEMV, GB/s | 4096 x 8192 | 8 | 56.300 (55.300 to 57.600) | 58.600 (58.200 to 61.200) | 1.041 | same hash |
| MXFP4 decode GEMV, GB/s | 8192 x 4096 | 8 | 57.100 (56.000 to 57.300) | 60.100 (56.400 to 62.000) | 1.053 | same hash |
| MXFP4 decode GEMV, GB/s | 4096 x 8192 | 16 | 51.400 (50.300 to 53.100) | 54.800 (53.500 to 56.400) | 1.066 | same hash |
| MXFP4 decode GEMV, GB/s | 8192 x 4096 | 16 | 62.100 (60.200 to 62.400) | 65.000 (62.300 to 66.400) | 1.047 | same hash |

The MXFP4 GEMM rows use 19 nonzero rows padded to 32 (the bench's expert shape); the bf16 GEMM rows use k 8192, n 512.
The two probes behind (a) and (d), same rig, vCPU 2 (`paths/dp_peak.txt`, `paths/dp_order_probe.txt`):

* `dp_peak`: `vdpbf16ps` 0.686 per TSC tick, `vfmadd231ps` 2.681 per TSC tick (24 independent accumulators). One `vdpbf16ps` does the work of
  two FMAs, so the FMA form has about twice the multiply-add throughput (an estimate from these two rates; the split costs extra uops).
* `dp_order_probe 60`: 60,000,000 lanes; equal to fma(hi) then fma(lo) in all 60,000,000, to the other order in 46,246,329, to one rounding of
  the three-term sum in 54,443,219.

Where the bf16 GEMM gains least: 16 threads (0.87) against 8 (0.60), and with the FMA form 16 threads are slower than 8 (119 ms against 96;
68.7 GFLOP, so about 720 GFLOP/s at 8 threads). The likely reason (not measured separately): the two hyperthreads of a core share its two
FMA ports, which also do the splits' shifts and masks, so a second thread on a core adds contention and no issue slots.
The MXFP4 decode GEMV gains 4 to 8% alone and 2 to 4% in the model; it is bound by the arithmetic of unpacking (about 100 port-0/5 uops per 256
weight bytes, an estimate from the instruction count), not by the memory, and remains under the bf16 GEMV's read rate.

## What this does not cover

* (e): no attention change was made (see (e) above). The large attention item, sdpa_global at 32768 (3.30 s of a 10.90 s group at 16 threads,
  B), was outside this round's list and was not tried.
* The kprof (kernel split) step has no A/A control; its ratios for unchanged kernels (attention, rms, relu2) are not effects of 0054.
* The AVX2 paths (hosts without AVX-512 BF16) are unchanged by the FMA forms (they are gated on `avx512bf16`) and were not timed.
* Simple mode: not run beyond what CI's own scripts run; every change is behind turbo's gates.
* One rig (Xeon 8488C). On a core where `vdpbf16ps` issues as fast as two FMAs, the FMA forms would be slower; they are kept on by default
  because this is the class of host turbo targets, and can be turned off by environment variable.
* Measured: every table. Estimated: nothing in the tables; sentences that say "about" are estimates.

## Reproduce

```
# on the rig: ~/r24/main = git archive 101dbd3a, ~/r24/new = this branch; shards 1-9 in ~/r24/ergo (scripts/r18/dl.sh with ~/r24 paths)
bash scripts/r24/build.sh main; bash scripts/r24/build.sh new test_turbo_fp4_gemm test_turbo_fp4_gemv test_turbo_gemv test_turbo_gemm16 \
     test_turbo_gemv_mt test_turbo_gemm16_view
bash scripts/r24/ab54.sh setup prep bins prepends
bash scripts/r24/ab54.sh b1 proof
bash scripts/r24/ab54.sh ab2 prefill decode ends prefill1 kprefill kdecode
python3 -I scripts/r23/ab52_table.py ~/r24/ab54/ab2; python3 -I scripts/r24/ends_table.py ~/r24/ab54/ab2
bash scripts/r24/paths_alone.sh ~/r24/paths; python3 -I scripts/r24/paths_table.py ~/r24/paths
g++ -O2 -std=c++20 scripts/r24/dp_peak.cpp -o dp_peak && taskset -c 2 ./dp_peak dp && taskset -c 2 ./dp_peak fma
g++ -O2 -std=c++20 -mavx512f -mavx512bf16 -mfma scripts/r24/dp_order_probe.cpp -o dp_order_probe && ./dp_order_probe 60
```
