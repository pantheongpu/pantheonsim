# Ollama with no card: the K-quant kernels, and every host kernel under sm_120 (round 38 part K, patch 0228)

Turbo with no host card ("CPU offload") runs a kernel at speed only when it has host code for exactly that kernel. Under Ollama the models people
pull (`llama3.1:8b`, `qwen3.5:4b`) were barely faster than simple mode. This part finds which kernels were missed, and why, and covers the
heaviest.

Rig: 16 vCPUs of a Xeon Platinum 8488C (AVX-512, no GPU), 30 GB. Base: 53f9e0177. A native GPU row is not possible on this rig.

## 1. The answer

Decode and prefill in tokens a second, no card, one request of 65 to 82 prompt tokens and 24 (granite, smollm2: 16) new ones, medians:

| model (weights, Ollama) | simulated card | simple mode | turbo before | turbo now | prefill before | prefill now |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama3.1:8b (Q4_K_M, v0.40.21) | A10G | 0.021 | 0.098 | **9.05** | 1.28 | **14.1** |
| | RTX PRO 6000 | | 0.096 | **5.38** | 1.31 | **12.4** |
| qwen3.5:4b (Q4_K_M, v0.40.21) | A10G | 0.044 | 0.152 | **7.86** | 2.12 | **15.9** |
| | RTX PRO 6000 | | 0.152 | **7.04** | 2.13 | **14.1** |
| granite3.1-moe:1b (Q8_0, v0.21.0) | A10G | | 15.0 | 15.1 | 62.4 | 61.3 |
| | RTX PRO 6000 | | 0.891 | **14.4** | 7.63 | **50.5** |
| smollm2:135m (F16, v0.21.0) | A10G | | 25.9 | 26.0 | 78.0 | 78.4 |
| | RTX PRO 6000 | | 1.02 | **25.3** | 39.1 | **79.3** |

The text of every model under a profile is the same in every run and build (llama and qwen on the A10G profile: simple mode's too). Exact mode did
not change. On by default under turbo.

## 2. Why the kernels were missed

A host kernel is taken when the kernel's mangled name and its canonical print (a hash of its instructions with registers and labels renamed,
`ptx_kernel_match.inc`) are the ones the host code was written against. Any other body of the same name runs in the PTX interpreter: right, and
10 to 100 times slower. That happened silently in three ways:

1. **Another Ollama.** The host kernels of 0031, 0039, 0040, 0049, 0057 and 0076 were written for v0.21.0. In v0.40.21 the ggml kernels have other
   template arguments, parameters and bodies: of 2458 prints of its library that belong to such kernels, none is a known one.
2. **Another weight format.** Those files know Q8_0 and F16 weights. `ollama pull` gives Q4_K_M: Q4_K and Q6_K.
3. **Another architecture.** The library carries every kernel's PTX once per architecture. nvcc has two code generators: up to sm_90a most kernels
   have the sm_86 body, from sm_100 on every one has another. So `granite3.1-moe:1b` (Q8_0, v0.21.0) fell from 14 to 0.8 tok/s when the simulated
   card was an RTX PRO 6000 (sm_120): this is the cell `turbo/docs/retime-r35.md` dropped as untraced. The K-quant models showed no such drop only
   because they ran in the interpreter under both profiles.

Where the time was in the base build (one profiled run each, A10G profile, share of the wall time):

| | qwen3.5:4b | llama3.1:8b |
| --- | ---: | ---: |
| decode: `mul_mat_vec_q` over Q4_K and Q6_K | 96.4 % | 98.1 % |
| prefill: `mul_mat_q` and `mul_mat_q_few` | about 79 % | about 94 % |

## 3. What patch 0228 adds

Host code (`ptx_host_kernels_oll40*.inc`) for v0.40.21's `mul_mat_vec_q` (Q4_K, Q6_K, Q8_0, plain and fused), `mul_mat_q` (Q4_K, Q6_K; every tile
width; stream-k, tiled, fused), `mul_mat_q_few`, `quantize_q8_1`, `quantize_mmq_q8_1`, `rms_norm_f32<1024>`, `gated_delta_net_cuda<128>` and
`flash_attn_ext_f16<D, D, n, 4>` (heads of 64, 128, 256). Every one gives the interpreter's bytes; the arithmetic is written out at the top of each
file. Rules as in 0049 and 0057: the first launch of every (kernel, shape) is run by both and compared, a difference turns the kernel off for the
process, and a diagnostic, overlapping buffers or simple mode keep the interpreter.

`ptx_kernel_builds.inc` lists, per known print, the prints of the same entry for the library's other architectures, for the kernels of all these
files. **A row is there only if that architecture's own PTX gave the interpreter's bytes** in the same unit tests that prove the sm_86 body. The
host code itself did not change.

That condition is not a formality. These have the right name and the right parameters and are other kernels; the tests threw them out:

| kernel | what it is there |
| --- | --- |
| v0.40.21 `mul_mat_vec_q`, K-quants, sm_75 | 64 threads a block instead of 128: another order of additions |
| v0.40.21 `mul_mat_vec_q`, sm_87 | wider loads of the weights |
| v0.40.21 `mul_mat_vec_q`, sm_121 | 256 threads a block in half of the forms |
| `flash_attn_ext_f16`, sm_75 | other code (last digits differ), or an assert |
| `mul_mat_q_few`, sm_75 | an assert |

## 4. What is covered

By print alone (`scripts/r38-cpuollama/cover.py`), entries whose body is taken, of those that have host code:

| library | sm_75 (T4) | sm_86 (A10G) | sm_89 (L4, L40S) | sm_90 (H100) | sm_120 (RTX PRO 6000) |
| --- | --- | --- | --- | --- | --- |
| v0.21.0, 112 entries | all but `flash_attn_ext_f16` (0 of 4) | all | all | all | all |
| v0.40.21, 119 entries | all but `flash_attn_ext_f16` (0 of 12), `mul_mat_q_few` (0 of 2), K-quant `mul_mat_vec_q` (0 of 8) | all | all | all | all |

sm_80, sm_100, sm_103 and sm_110 are covered like sm_90; sm_87 and sm_121 lack v0.40.21's `mul_mat_vec_q`. So **a K-quant model on v0.40.21 under a
T4 profile still decodes in the interpreter** (qwen3.5:4b, one run: 0.17 tok/s; granite on v0.21.0 there: 11.2). "Covered" is about the entries that have host code. A kernel nobody wrote host code for is not
counted: under sm_120, v0.40.21 decodes with `flash_attn_ext_vec` where sm_86 uses `flash_attn_ext_f16`, and that one has none (section 7).

Before this part, by the same comparison, v0.21.0 was covered for sm_80 to sm_90a except `flash_attn_stream_k_fixup` (its 22 entries
were taken for sm_86 and sm_75 only), had no `mul_mat_q` for sm_75 and nothing for sm_100 and later; v0.40.21 had nothing.

## 5. Making a miss visible

A turbo process that left launches to the interpreter as another build says so once, at exit, on stderr, most launched first:

    [vgpu][turbo] ptx_other_build: 4112 launches of 7 kernels ran in the interpreter: host code has the kernel but not this build of it: mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0=1820(0x56d5ddf5b69b56b1) ...

(qwen3.5:4b under the T4 profile, from the Ollama server's log: the gap of section 4.)

`VGPU_TURBO_PTX_MISS=0` mutes it. It names kernels that have host code under the same name; a renamed kernel, or one with none, is not in it. A
process that is killed prints nothing.

## 6. Can the match be tolerant? Yes by trial, not by proof

`VGPU_TURBO_PTX_OTHER_BUILDS=1` (**off by default**) lets the host code of 0049, 0057 and 0228 try a body it does not know: name and parameter
sizes must match, the first four launches of every (print, shape) and every 64th after them are also run by the interpreter and compared, its
bytes are the ones kept, and one difference turns that print off for the process. It is not offered for 0031, 0039, 0040 and 0076, whose launches have no
such check.

Why it stays off: agreement on the launches that were compared is evidence, not proof.

- A body that differs only for some values passes until such values come. sm_75's `flash_attn_ext_f16<128, 128, 2, 4>` agreed with the host code in
  one of the five test cases tried on it and differed in the other four.
- The comparison covers the bytes the host code writes. A body that also stores somewhere else would go unseen.
- Between two sampled launches wrong bytes could be kept, and nothing afterwards would mark them.

So exact bytes are guaranteed only by the table. What the switch is for is finding candidates: run an unknown library with it, read which prints
survive, then add them the proved way, `archpr.py` (prints of every architecture), `mkarch.py` (the tests' PTX for an architecture), the tests,
`gentab.py` (the rows). A verdict file kept across processes would save the checks, not the doubt, and is not built.

## 7. Results

2 warm and 5 kept runs, the builds' order rotated, one process at a time on 16 CPUs; simple mode and the RTX rows of the base build for llama and
qwen 1 warm and 3 kept. Medians with [min, max]; all rows in `cpuollama-r38-data/rows.md`. The A10G profile:

| build | llama3.1:8b decode | prefill | qwen3.5:4b decode | prefill |
| --- | ---: | ---: | ---: | ---: |
| base | 0.0981 [0.0973, 0.0993] | 1.28 [1.25, 1.29] | 0.152 [0.151, 0.153] | 2.12 [2.10, 2.13] |
| base again (A/A) | 0.0980 [0.0974, 0.0997] | 1.26 [1.25, 1.28] | 0.149 [0.147, 0.152] | 2.11 [2.02, 2.13] |
| new | 9.05 [8.98, 9.15] | 14.1 [13.9, 14.2] | 7.86 [7.44, 7.89] | 15.9 [15.1, 16.2] |
| new again (A/A) | 9.08 [8.90, 9.22] | 14.1 [13.9, 14.2] | 7.79 [7.72, 7.83] | 15.8 [15.6, 15.9] |
| new, `VGPU_HOST_GPU_DEFAULTS=0` | 8.74 [8.69, 8.77] | 12.9 [12.8, 13.0] | 7.26 [7.17, 7.35] | 14.0 [14.0, 14.2] |
| new, `VGPU_TURBO_OLL40=0` (one run) | 0.0997 | 1.28 | 0.154 | 2.14 |
| simple mode (3 runs) | 0.0210 [0.0205, 0.0272] | 0.713 [0.705, 0.750] | 0.0442 [0.0441, 0.0442] | 1.11 [1.11, 1.12] |

The first request of a fresh server is what is measured, so it carries the check of every shape's first launch (most of what is left of the
products in prefill). The text can differ between the two profiles, before and after alike: ggml picks other tile splits and another attention kernel by architecture.

**llama3.1:8b is slower under the RTX PRO 6000 profile (5.4 against 9.1)** for one reason: v0.40.21 decodes there with
`flash_attn_ext_vec<128, 1, F16, F16>`, which has no host code: 43 % of the decode in a profiled run (qwen: `<256, 1, ...>`, 11 %).

## 8. Proofs

On commit db8bbcf4c (the code of this patch; later commits of the branch are documents and scripts), no card on the rig:

| proof | result |
| --- | --- |
| unit tests, the full CI list (simple, turbo, and the new tests at AVX-512, AVX2 and scalar) | 238 of 238 |
| exact mode, 140 output files against the base | 0 different |
| stand-in suites | 29 of 29 |
| `VGPU_TURBO_PTX_KERNELS=check`, whole llama and qwen runs under both profiles: every launch of this patch's kernels run by both | 51,148 the same, 0 different |
| every tile width and flash shape of v0.40.21, sm_86, at the three levels | 160 and 60 cases the same at each |

On the development tree just before that commit, turbo at AVX-512: the unit tests of all eight files on the PTX of sm_80, sm_87, sm_89, sm_90, sm_100, sm_103,
sm_110, sm_120 and sm_121, and every width of both libraries for each. All passed but v0.40.21's `mul_mat_vec_q` for sm_87 and sm_121, whose rows were then removed
(section 3), and on sm_75 the kernels of section 3. In CI only sm_86 and sm_120 run.

**Not run: the card rows** (no GPU here). The patch acts in the interpreter's launch path, with a card too, for launches that stay in the simulator.

## 9. What is left

Off by default: `VGPU_TURBO_PTX_OTHER_BUILDS` (section 6). Everything else is on under turbo.

What a decode step is made of now, A10G profile, one profiled run: llama: `mul_mat_vec_q` 70 % (near this machine's memory bandwidth), flash and its
fix-up 11 %, rope 5 %. qwen: `mul_mat_vec_q` 40 %, `concat_cont` 11 %, `gated_delta_net` 10 %, `cpy_scalar` 7 %, `ssm_conv` 5 %.

Not covered, by what it would give:

1. v0.40.21's `flash_attn_ext_vec` (sm_120 decode; llama from 5.4 to about 9, an estimate from its share).
2. v0.40.21's K-quant `mul_mat_vec_q` for sm_75: a T4 profile is still in the interpreter.
3. v0.40.21's `mul_mat_q` and flash fix-ups, rope, `silu`, `concat_cont`, `cpy_scalar`, `ssm_conv`.
4. K-quants other than Q4_K and Q6_K, and v0.21.0's Q6_K product.
