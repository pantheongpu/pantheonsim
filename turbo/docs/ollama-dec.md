# Ollama decode kernels as host code in turbo (round 25, patch 0057)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Why: `turbo/docs/ergo-flash.md` (0049) left three things in the interpreter on Ollama's decode: (a) granite3.1-moe:1b's decode attention
`flash_attn_ext_f16<64,64,4,2>`, and `<64,64,32,1>` (both with `np > 1` warps per column), (b) smollm2:135m's F16 matrix-vector products
`mul_mat_vec_f<half, half, 1, B>`, which are almost all of its decode, and (c) whatever a decode profile of the fold showed next. That
profile (below) put `rope_norm` next. This patch takes all three out of the interpreter. Patch `turbo/patches/0057-ollama-dec.patch`, code
`turbo/files/include/vgpu/exec/ptx_host_kernels_oll.inc`, test `turbo/files/tests/unit/test_turbo_oll.cpp` (kernels in
`ggml_mmvf_half.ptx.inc`, `ggml_flash_np.ptx.inc`, `ggml_rope.ptx.inc`), drivers `scripts/r25/oll_run.sh` (proof, check, A/B) and
`scripts/r25/oll_prof.py` + `ktime.py` (profile). Raw data: `docs/ollama-dec-data/`.

**Result in one line (turbo, 8 vCPUs, A/A control within 1.1%): Ollama decode is 22x faster on smollm2:135m (0.404 to 8.9 tokens/s),
1.48x on granite3.1-moe:1b (5.62 to 8.31) and 1.05x on smollm2:latest (4.40 to 4.63); prefill is 1.08x, 1.08x and 1.15x. Same bits:
simple mode unchanged (text, log-probabilities, counters), turbo gives the same text and log-probabilities with the path on, off and
refused, and every 0057 launch checked in turbo (1,707 at one thread, 6,399 at 8 threads) gave the interpreter's bytes. The flash kernels'
mma orders were measured per instance; rope follows the PTX frontend's mul/sub contraction.**

## Setup

AWS rig (us-east-1, c7i.2xlarge, Xeon Platinum 8488C, 8 vCPU, 15 GB). "Before" is the fold `1ce482ed` (main with rounds 23 and 24, so
0031, 0039, 0040 and 0049 in), "after" is the same tree plus patch 0057 (branch `r25-oll`), both built on the rig (g++ 13.3, CUDA 13.0
headers, `-DVGPU_LTO=OFF`; targets `vgpu-enterprise`, `sign-license` and the shims), a test license from `tests/keys`. Ollama v0.21.0
(`cuda_v13` backend), simulated card `nvidia/a10g`, the server started by `vgpu-enterprise --mode <mode> run`. Requests as in 0049: one-token
warm-up, a prefill request, a decode request of 16 tokens (4 in the one-thread proof), greedy, Ollama's own rates. smollm2:135m runs with
`GGML_CUDA_DISABLE_FUSION=1` everywhere (`turbo/docs/ergo-flash.md`, last section: without it the model stops after one token). Driver:
`scripts/r25/oll_run.sh <root> proof|check|ab`; tables by `scripts/r23/flash_table.py`.

## What the fold's decode still interpreted

`scripts/r25/oll_prof.py` over a profiling build of the fold (the fold plus a timer around every launch, `scripts/r25/ktime.py`, a
debugging change not in the patch): the wall time of each launch by kernel, host path or interpreter alike, inside the decode request (16
tokens, turbo, 8 threads, pinned to vCPUs 0-7), as a share of all launches' time (`docs/ollama-dec-data/prof-fold.txt`, `.jsonl`; launches
were 92.9% of granite's request wall time, 93.1% of smollm2:latest's and 98.9% of smollm2:135m's, 51.7 s for 16 tokens):

| Kernel | granite3.1-moe:1b | smollm2:latest | smollm2:135m |
| --- | ---: | ---: | ---: |
| `mul_mat_vec_f<half, half, 1, 160>` + `<.., 256>` (a; interpreted) | - | - | 79.9% + 16.3% |
| `flash_attn_ext_f16<64,64,4,2>` (a; interpreted) | 25.0% | - | - |
| `flash_attn_ext_f16<64,64,32,1>` (a; interpreted; the decode request's prompt) | - | 8.8% | <1% |
| `rope_norm<.., float, float>` + `<.., float, half>` (interpreted) | 4.6% + 2.3% | 3.6% + 3.5% | <1% |
| `k_set_rows<float, long, half>` (interpreted) | 1.2% | 2.9% | <1% |
| `unary_gated_op_kernel<silu>` (interpreted) | 1.8% | 2.2% | <1% |
| `mul_mat_vec_q<Q8_0>` (host since 0031; fused + unfused) | 30.0% | 38.6% | - |
| `flash_attn_ext_vec<64,1,F16,F16>` (host since 0049) | - | 14.4% | <1% |

After (a), `rope_norm` is the largest interpreted kernel of the two quantised models' decode and runs in all three, so it is (c).
`k_set_rows` and the gated silu (large in prefill: 9.1% of granite's and 11.6% of smollm2:latest's prefill launch time) are the next
candidates, not done here.

## What patch 0057 does (turbo only)

Kernels of Ollama v0.21.0's `cuda_v13` `libggml-cuda.so`, as its sm_86 PTX has them:

| Kernel | What it is | Used by |
| --- | --- | --- |
| `mul_mat_vec_f<half, half, 1, B, false>`, B = 32, 64, ..., 256 (8 instances) | `mmvf.cu`: F16 weights times an f32 vector with an **f16** accumulator (`half2` sums), one block per row | every projection and the output layer of smollm2:135m's decode (B = 160 and 256) |
| `flash_attn_ext_f16<64, 64, 4, 2, false, false>` | `fattn-mma-f16.cuh`, 8 columns a block, 4 warps share a column (`np = 4`), KV tiles of 128 rows | granite3.1-moe:1b's decode attention (with 0039's `<64,4,2>` fixup) |
| `flash_attn_ext_f16<64, 64, 32, 1, false, false>` | the same, 32 columns, `np = 2`, KV tiles of 64 | the short prompts of smollm2 (the decode request's prompt, 8.8% above) |
| `rope_norm<true, false, float, float>` and `<.., float, half>` | `rope.cu`: the rotary embedding; the half form writes K straight into the F16 cache (ROPE + VIEW + SET_ROWS fused) | every layer of every step, all three models |

Recognised, run and trusted with 0031's, 0039's and 0049's method, unchanged:

* **Recognised** by the mangled name and 0039's canonical print (a rebuild that renames registers or labels is the same kernel; a changed
  instruction is not). Prints: mmvf B = 32 ... 256 `0x13cacb770f9d6bee`, `0x7240e2e0ceb9c916`, `0x56f96d28a55ba660`, `0xced223271153a236`,
  `0xe50a4da24e3c25da`, `0xcec4a44b65b55e46`, `0x1561d8f49ac90220`, `0xf8d9979feccb4c54`; flash `<4,2>` `0x0c88c13b01973439`, `<32,1>`
  `0xe7dcff4f396beaaf`; rope float `0xbaf058188f34b068`, half `0x689d8226820a3347`.
* **Same bits**, written from the PTX in its order of operations with the interpreter's own float functions (the file's head and each
  kernel's section give the formulas):
  * **mmvf half.** Each thread keeps an `f16x2` sum from +0: `sum = add.f16x2(sum, mul.f16x2(x, half(y)))`, two separately rounded f16
    operations per half, no fma. The interpreter makes each as the double result rounded once to f16. The host makes them in f32 with F16C
    (a product of two halves is exact in f32; an f32 sum rounded again to f16 is the correctly rounded f16 sum, since 24 >= 2 x 11 + 2), so
    the bits are the same; eight halves at a time. Then `add.ftz(f32(lo), f32(hi))`, the warp butterflies of `add.ftz` and the cross-warp
    step through shared memory, as the PTX.
  * **flash `np > 1`.** 0049's per-warp formula on each warp's own KV rows (`16 (b np + p) + 0..15` of each tile), each warp's maximum,
    partial row sums in its lanes' order and f16 VKQ accumulator, then the block's combine as the PTX has it: `cmn = max`, `cms_p =
    ex2((M_p - cmn) log2 e)` (no -20 threshold here), the row sum as the butterfly of `mul.ftz(rowsum_p, cms_p)` (np = 4: `(s0 + s2) + (s1 +
    s3)`), `out = fma.ftz` chain over p from +0, `div.approx.ftz` or the raw result plus `(cmn, crs)` for the stream-k fixup. One quirk is
    the source's and is kept: `<32,1>`'s bound check for the maximum leaves out the warp's offset (`k0 + j < sup`, not `k0 + 16 p + j`), so
    warp 1 takes the zero scores of rows past the KV length into its maximum (the test has cases that fail without it: checked by mutation).
  * **rope.** Per (row, pair) in the kernel's 32-bit integer arithmetic; `theta` from `ex2.approx`, `lg2.approx` and `div.approx` as the
    PTX; `c, s` from `cos.approx.ftz`, `sin.approx.ftz` (the interpreter's model of the card's unit, `Interpreter::approx32`); the YaRN
    branch when `ext_factor != 0`. **Contraction:** the PTX has `sub.ftz(mul.ftz(c, x0), mul.ftz(s, x1))` without a rounding modifier; ptxas
    fuses the first product into the sub and the engine's PTX frontend does the same (`src/ptx/contract.cpp`), so the interpreter computes
    `fma(c, x0, -s x1)`. The first host version rounded the product separately and was 1 ulp off on some elements (the unit test caught it);
    the host now follows the frontend, `VGPU_PTX_CONTRACT=0` included (tested both ways).
* **The flash kernel's mma orders, measured per instance.** As in 0049, the bits of the two `mma.sync` sums depend on the order in which
  the interpreter adds the products, so the test measures them from the interpreter running each instance (`fa_order_probe`, 0049's
  probe adapted to `np > 1`: the other warps get no rows, so their weight in the combine is 0). Result, both instances: **KQ sums k = 0, 1,
  ..., 63 in order from +0; each VKQ mma sums its 16 rows in order**, consistent over every probe column. The path is taken only when the
  interpreter's mma is turbo's (`tc86::turbo_cpu()`).
* **Refused** (the launch is handed back to the interpreter untouched): another print; a diagnostic (0040's list); a launch that is not
  plain; a block shape that is not the kernel's; a directed rounding mode in the process; for mmvf and flash a host without AVX2 and F16C (flash also FMA; rope is scalar code); the
  MUFU model off (`VGPU_MUFU_EXACT=0`) for flash and rope; for flash: sinks, ALiBi, no mask with `ncols2 > 1`, `gridDim.y`/`.z > 1`; for
  rope: a block or grid z above 1, `ne1 <= 0`, a `div.s32` the kernel would trap on, a 32-bit index sum that would wrap within a row, a
  destination not 4-byte aligned; an address `load_run`/`store_run` does not serve; two threads storing one byte, or a store inside
  something the launch reads (an in-place rope is refused, not run). Nothing is written before the whole launch is computed. Simple mode never takes it.
* **Checked.** The first launch of every key (kernel print and shape) also runs in the interpreter and the bytes must be equal
  (`VGPU_TURBO_OLL_CHECK=<n>|all`, default 1); a difference turns the path off for that kernel build for the rest of the process.
  `VGPU_TURBO_PTX_KERNELS=check|force|0` as 0031's; `VGPU_TURBO_OLL=0` turns off only this patch; `VGPU_TURBO_OLL_TRACE=1` prints a tally at
  exit. Checks are logged to `VGPU_TURBO_PTX_KERNELS_LOG` (`check-same`, `CHECK-DIFFERENT`).
* **Not reproduced:** the launch's counters (blocks and warps only); a run that reads counters is a diagnostic.

Engine files touched (hunks of a few lines, `turbo/docs/upstream-sync.md`): `src/exec/interpreter.cpp` (the include after 0049's,
`namespace ptxol { struct Engine; }` after 0051's forward declaration, a friend line after 0051's, `ptxol::try_launch` after
`ptxfa::try_launch` in `launch_grid`, `ptxol::verify_pending` after `ptxfa::verify_pending` in `launch`) and `CMakeLists.txt` (the
`test_turbo_oll_on` twin). CI: `.github/workflows/turbo.yml`, "CPU turbo tests" (target and `ctest -R`).

### The unit test

`test_turbo_oll` (simple) and `test_turbo_oll_on` (turbo) run every kernel from the library's PTX: 48 mmvf cases (the eight block sizes in
smollm2:135m's shapes and others: a row shorter than the block, one that ends inside a pass, broadcast channels and samples, expert ids,
products and sums that are subnormal or overflow in f16), 18 flash cases (9 per instance: decode shapes with a GQA ratio of 2 and grids
that split a tile between blocks or give a block several; short-prompt shapes whose rows end inside the column tile and whose KV length
ends inside a KV tile, so the bound-check quirk matters; `KV_max`, two sequences) and 14 rope cases (7 shapes for each form: decode and
prefill, partial rotation, a view with padded rows, YaRN, large and zero positions, the half form writing cache rows through
`row_indices`), with NaN, infinities, signed zeros and subnormals. Each case runs in the interpreter (`VGPU_TURBO_PTX_KERNELS=0`) and with the
path on; the stored bytes must be equal, and in turbo every case must be taken. Then: the order probes; one host thread gives the same
bytes; a renamed build is taken and a changed instruction is not (each kernel); an output inside an input is refused; a diagnostic keeps
the interpreter and `force` overrides it; the first launch of a key is checked and `check` checks every launch; a host result made wrong on
purpose (`VGPU_TURBO_OLL_TEST_FLIP`) is caught and turns the path off (the one `CHECK-DIFFERENT` line on stderr is that flip). Rig result
(the applied tree with 0057, full build): 17 of 17 test functions pass in both registrations (and with `VGPU_PTX_CONTRACT=0` in turbo),
every turbo case taken (48, 18, 14); `test_turbo_flash`, `test_turbo_ptx_kernels`, `test_turbo_ptx_prefill` (all registrations) pass too.

## Same bits on Ollama

`scripts/r17/ptxjit_same_bits.py` through `oll_run.sh proof`, one simulator thread on vCPU 0, 4 decode tokens: the text, a SHA-256 of every
token's log-probabilities and top-5 alternatives, and a SHA-256 of every launch's counters (`docs/ollama-dec-data/proof.jsonl`,
`proof.log`):

| Model | simple: after vs before | turbo, path refused (counters on): after vs before, and after with `VGPU_TURBO_OLL=0` | turbo, path on (`NOCOUNTERS`), every 0057 launch checked | turbo, path on, default check |
| --- | --- | --- | --- | --- |
| granite3.1-moe:1b (144 + 4 tokens) | same text, log-probs, counters (4,776 launches) | same text, log-probs, counters | same text and log-probs; 360 `check-same` (72 mma `<4,2>`, 144 rope float, 144 rope half) | same; 9 checked |
| smollm2:latest (105 + 4) | same (3,618 launches) | same | same; 312 `check-same` (24 mma `<32,1>`, 144 + 144 rope) | same; 9 checked |
| smollm2:135m (106 + 4) | same (4,257 launches) | same | same; 1,035 `check-same` (552 mmvf `<160>`, 93 mmvf `<256>`, 30 mma `<32,1>`, 360 rope float) | same; 14 checked |

No `CHECK-DIFFERENT` anywhere. With counters on every host path refuses the launch as a diagnostic, so the middle column shows the patch
changes nothing else in turbo. (smollm2:135m runs without fusion, so its K rope is the float form followed by `k_set_rows`.)

At the timed runs' 8 threads, `oll_run.sh check` (every 0057 launch both ways, 16 decode tokens, `docs/ollama-dec-data/check.jsonl`,
per-kernel counts in `check-counts.txt`): granite3.1-moe:1b 1,224 launches (360 mma `<4,2>`, 432 rope float, 432 rope half), smollm2:latest
888 (24 mma `<32,1>`, 432 + 432 rope), smollm2:135m 4,287 (2,724 mmvf `<160>`, 453 mmvf `<256>`, 30 mma `<32,1>`, 1,080 rope float), all
`check-same`, with the same texts as the timed runs.

## Results

`oll_run.sh ab`: 5 runs of each variant in rotation, server pinned to vCPUs 0-7, `VGPU_THREADS=8`, turbo; `turbo-before` is the fold
`1ce482ed`, `turbo-after-control` is the A/A control (the same build and settings as `turbo-after`), `turbo-after-off` is the new build with
`VGPU_TURBO_OLL=0`. Median and range (`docs/ollama-dec-data/ab.jsonl`, `ab-table.md`):

| model | variant | runs | prefill tok/s median (range) | decode tok/s median (range) | decode tokens | distinct texts / logprob lists |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b | turbo-before | 5 | 56.6 (56-56.8) | 5.62 (5.6-5.65) | 16 | 2 / - |
| granite3.1-moe:1b | turbo-after | 5 | 61.2 (60.8-61.2) | 8.31 (8.23-8.34) | 16 | 2 / - |
| granite3.1-moe:1b | turbo-after-control | 5 | 61.1 (60.6-61.2) | 8.27 (8.13-8.41) | 16 | 1 / - |
| granite3.1-moe:1b | turbo-after-off | 5 | 56.5 (56.3-56.8) | 5.61 (5.54-5.66) | 16 | 3 / - |
| smollm2:latest | turbo-before | 5 | 35 (34.9-35.1) | 4.4 (4.39-4.42) | 16 | 1 / - |
| smollm2:latest | turbo-after | 5 | 40.1 (39.9-40.2) | 4.63 (4.59-4.67) | 16 | 1 / - |
| smollm2:latest | turbo-after-control | 5 | 40 (39.9-40.3) | 4.64 (4.6-4.66) | 16 | 1 / - |
| smollm2:latest | turbo-after-off | 5 | 34.9 (34.6-35) | 4.41 (4.37-4.42) | 16 | 1 / - |
| smollm2:135m | turbo-before | 5 | 83.9 (81.9-85.8) | 0.404 (0.403-0.408) | 16 | 1 / - |
| smollm2:135m | turbo-after | 5 | 90.3 (89.4-91) | 8.9 (8.72-8.97) | 16 | 1 / - |
| smollm2:135m | turbo-after-control | 5 | 89.3 (87.8-90.8) | 8.82 (8.56-8.89) | 16 | 1 / - |
| smollm2:135m | turbo-after-off | 5 | 84.6 (83.6-85.4) | 0.402 (0.399-0.405) | 16 | 1 / - |

* **Decode: smollm2:135m 0.404 to 8.9 tokens/s (22x)**, the F16 matrix-vector products (96% of its decode launch time before).
  **granite3.1-moe:1b 5.62 to 8.31 (1.48x)**, mostly its decode attention `<64,64,4,2>` (25% before) plus rope. **smollm2:latest 4.40 to
  4.63 (1.05x)**, rope only (its decode attention was already 0049's vec kernel; `<32,1>` runs for the decode request's prompt).
* **Prefill: 1.08x on granite (56.6 to 61.2), 1.15x on smollm2:latest (35.0 to 40.1), 1.08x on smollm2:135m (83.9 to 90.3)**: rope in every
  model, and `<64,64,32,1>` where a prompt chunk has 32 columns or fewer.
* The A/A control is within 1.1% of the run it controls on every rate (135m prefill 89.3 vs 90.3, the widest); the path turned off gives back
  the before rates within 1%.
* The "before" rates are not 0049's page's (granite prefill 56.6 here, 48.9 there): `1ce482ed` carries round 24's patches and this is
  another day on another rig of the same type; only ratios within this table are compared.
* granite's turbo text at 8 threads differs between runs in every variant, before and after alike (1 to 3 distinct texts in 5 runs): the
  thread dependence of Ollama's `topk_moe` launch (`turbo/docs/ergo-flash.md`, `turbo/docs/simple-thread-determinism.md`), not this patch; the one-thread
  proof and the every-launch check above show 0057's launches give the interpreter's bytes.

## Limits and what was not tested

- **One build, one head size.** Only the kernels above, of Ollama v0.21.0's `cuda_v13` library, sm_86 PTX, head size 64. Other builds have
  other prints and stay in the interpreter. Untested on other simulated cards.
- **flash:** only `<64,64,4,2>` and `<64,64,32,1>`; `<64,64,16,4>`, `<64,64,8,8>` and other head sizes stay in the interpreter. The mma sum
  order was measured on this rig's host (AVX-512, Sapphire Rapids); not on an AVX2-only host. Sinks and ALiBi are refused.
- **mmvf:** only `<half, half, 1, B, false>` (no fusion: the fused form is the gate/up kernel smollm2:135m needs
  `GGML_CUDA_DISABLE_FUSION=1` for, and stays in the interpreter); `mul_mat_vec_f<half, float, ...>` (f32 accumulator) and bf16 weights are
  other kernels, not covered. smollm2:135m was measured only without fusion.
- **rope:** only `rope_norm<true, false, ...>` (no freq factors); `rope_neox`, `rope_multi` and `rope_vision` (other models) and an in-place
  rope are not covered. `VGPU_MUFU_EXACT=0` keeps it in the interpreter.
- **Counters** are not reproduced by a taken launch (diagnostics keep the interpreter).
- **CI** (`turbo.yml`) has not run the new test yet; it was run on the rig's applied tree only.
- **Simple mode** was proved unchanged at one thread on the three models (counters included), not re-timed (0057 does nothing there).
- **Long prompts and batched decode** were not timed: prefills are 144 to 181 tokens, one sequence.
- Next candidates from the profile: `k_set_rows` and the gated silu (`unary_gated_op_kernel`), not done here.
