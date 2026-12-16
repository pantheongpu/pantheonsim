# Prefill regression in Simple mode between v0.2.1 and v0.2.2 (Step 0 MEASURED 2026-12-16, candidate 1 CONFIRMED)

Status: written by reading the diffs and the benchmark results only. Nothing was built or run for this note. Every cause below is a
hypothesis ranked by how well it fits the data; the section "Measurements that confirm or kill each" says how to settle it.

## The data (raw runs in `simbench-results/raw/releases.jsonl`, g5.xlarge A10G, Ollama 0.21.0, Simple mode, 3 runs each, spread under 1%)

| | v0.1.0 | v0.2.0 | v0.2.1 | v0.2.2 | main 2c9f0122 |
|---|---:|---:|---:|---:|---:|
| smollm2:135m prefill tok/s | 9.2 | 10.7 | 11.9 | 8.4 | 8.1 |
| smollm2:135m load_s | 11.0 | 9.7 | 8.0 | 10.2 | 10.4 |
| smollm2:135m short-prompt ttft_s | 6.3 | 5.7 | 5.2 | 6.7 | 6.8 |
| smollm2:135m decode tok/s | 0.113 | 0.117 | 0.134 | 0.132 | 0.134 |
| granite3.1-moe:1b prefill tok/s | 0.97 | 1.00 | 2.03 | 1.81 | 1.71 |
| granite3.1-moe:1b load_s | 139 | 135 | 65.6 | 71.8 | 75.4 |

What the shape says:

* Decode did not move (smollm2 0.134 to 0.132, within 2%). Decode in llama.cpp uses its own mat-vec kernels. Prefill uses batched
  matrix products (cuBLAS GemmEx for F16 weights, the tensor-core mma kernels for the quantized ones). So the slowdown is in the
  batched-GEMM / tensor-core part, not in general launch overhead, memory lookup or the interpreter's per-instruction cost.
* The model load also got slower (+2.2 s of 8 s on smollm2:135m, +6 s of 66 s on granite). Ollama runs a warm-up graph while loading,
  which also runs GEMMs. Same direction as prefill.
* smollm2:135m is the F16 model (270 MB for 135 M parameters), so almost all its prefill GEMMs are cuBLAS F16 calls: it loses 30%.
  granite (quantized, MoE) loses 11%: most of its work is custom quantized kernels, a smaller share is cuBLAS. Consistent.

## Step 0 result (measured 2026-12-16, one g5.xlarge A10G, us-east-1, Ollama 0.21.0, smollm2:135m, Simple mode, 3 runs per variant, rotated)

Both builds are the tagged public trees (Release, Ninja), built on the rig. Prompt 181 tokens, 4 decoded tokens (so decode tok/s here is
short-run and higher than the 16-token figure in the first table; compare rows with each other only). Raw records: `docs/data/prefill-step0-2026-12-16.jsonl`. Run spread is under 1% except all0 (11.65 to 12.18).

| variant | runs | prefill tok/s (median) | range | decode tok/s | load_s | short ttft_s |
|---|---:|---:|---|---:|---:|---:|
| v0.2.1 default | 3 | 11.83 | 11.82-11.88 | 0.167 | 8.0 | 5.16 |
| v0.2.2 default | 3 | 8.31 | 8.31-8.32 | 0.164 | 10.3 | 6.77 |
| v0.2.2 `VGPU_PTX_EXACT=0` | 3 | 8.90 | 8.89-8.91 | 0.167 | 9.8 | 6.54 |
| v0.2.2 `VGPU_MUFU_EXACT=0` | 3 | 8.41 | 8.39-8.42 | 0.165 | 10.2 | 6.76 |
| v0.2.2 `VGPU_TC_EXACT=0` | 3 | 10.95 | 10.91-10.95 | 0.165 | 8.5 | 5.41 |
| v0.2.2 all three `=0` | 3 | 12.14 | 11.65-12.18 | 0.166 | 8.0 | 5.16 |

Before trusting the TC result the source was read: `vgpu_tensor_sum_v1` (`nvidia/src/runtime_api.cpp`) returns `tc86::sum_model(profile)`, which
follows `VGPU_TC_EXACT` (`include/vgpu/exec/tc_ampere.hpp`, `parse_mode(getenv("VGPU_TC_EXACT"))`); with `=0` it returns model 0 (sequential),
and `vgpu_tensor_sum_v2` then also returns split-K 0, so GemmEx takes the old single-pass path. The variable reaches the Ollama runner (the
runner inherits the environment, and the load time and prefill moved). So the null results for PTX and MUFU are real nulls, not an ignored switch.

### Verdicts

* Candidate 1 (#743/#764, cuBLAS F16 float copies + Ampere tensor sum + a10g split-K table): CONFIRMED, the main cause.
  `VGPU_TC_EXACT=0` recovers prefill from 8.31 to 10.95 tok/s (+32%), which is 75% of the 3.5 tok/s gap, and load from 10.3 to 8.5 s.
  The stop rule (about 11 tok/s) is met, so the bisect was NOT run.
* Candidate 2 (#796 `VGPU_PTX_EXACT` trial): CONFIRMED, small. `=0` gives +0.59 tok/s (+7.1%), matching the PR's own 7% measurement; decode flat.
* Candidate 3 (MUFU model): essentially KILLED for this model. `=0` gives +0.10 tok/s (+1.2%). The #720 SASS bookkeeping was not separable
  with switches; it is bounded by what is left: 12.14 (all off) against 11.83 (v0.2.1) leaves nothing to explain, so it costs about 0 here.
* Sum check: 8.31 + 2.64 (TC) + 0.59 (PTX) + 0.10 (MUFU) = 11.64, within noise of the all-off 11.65 to 12.18 and of v0.2.1 (11.83): the
  three switches account for the whole regression, and nothing else on the default path needs bisecting.
* Decode did not move in any variant (0.164 to 0.167), as predicted.

### Exact next fix (not implemented)

Work only in `nvidia/src/cublas_api.cpp`, `nvidia/src/gemm_tensor_sum.hpp` (and `include/vgpu/exec/gemm_tensor_sum` kernels if shared):

1. In the F16/BF16 branch of `cublasGemmEx` (the `m >= 4 && n >= 2` path), do not build `std::vector<float>` copies of all of A and B per call.
   Either feed the half loaders straight to `product_epilogue`, or convert once and cache by (pointer, byte size, a generation counter bumped on
   cudaMemcpy/memset/free into that range). Weights are reused for every ubatch, so a cache removes most of the conversion and the heap churn.
2. Cache `plan_of` (the split-K `lower_bound`) per (m, n, k, dtype) in a small hash map: prefill repeats the same shapes for 30 layers.
3. Send every f16-accumulator tile that cannot reach a subnormal to the AVX2 kernel instead of the scalar chunk code (`tiny_products()` should
   stop scanning A and B on every call: remember it with the weight cache).
4. Keep the bits identical: gate with the existing `e2e_cublas_tc_gemm` vectors, then re-run this Step 0 table (target: default v0.2.2 >= 11 tok/s).
5. Separately, for #796: the per-trial setup (`spec_begin`/`spec_end`, page-state clearing) is the part to shrink; it is worth about 7% and is a second PR.
6. Until then, tell speed-minded users in the README next to the speed numbers that `VGPU_TC_EXACT=0` recovers about 30% prefill on A10G models
   (and `VGPU_PTX_EXACT=0` another 7%), at the cost of the card-exact tensor sums.

Rig: g5.xlarge i-007db17aa66fc3003, ~74 min, about $1.3, terminated; ledger `~/tools/pantheon/prefill-ledger.md`.

## Is it just the removal of host-GPU offload (#702)?

No, and the data shows why. (1) The runs are `--mode simple`, which never used a card, in v0.2.1 either. (2) #702 only deletes code:
in `src/core/memory.cpp` it removes `CardGate` checks (an atomic load in `resolve()`, a field in `Allocation`, a check in `free()`), in
`launch.hpp` the `LaunchPart` sample, in the SASS runner the `probe_block` code. The remaining path does strictly less work per access.
(3) Decode, the part with the most launches and memory lookups per second, is unchanged. If the removal cost something it would be
visible there. So this is a real slowdown of code that stayed, plus code that was added in the 157 commits between the tags.
To confirm without a build: v0.2.1 in Simple mode vs v0.2.2 in Simple mode already is that comparison; no turbo run is needed.

## Top 3 candidates

### 1. #743 and #764: tensor-core model for cuBLAS GemmEx on sm_86 (82816c4b, a63adb1d). Most likely.

`nvidia/src/cublas_api.cpp` (GemmEx F16/BF16 path and the FP32 TF32 path). Before: one `run(HalfLoader...)` loop, a single pass over the
operands. After, for an A10G profile (it has `numerics.tensor_sum: ampere` and `cublas_splitk: a10g`, new in this range): for every call
with `m >= 4 && n >= 2` it converts all of A and all of B to `std::vector<float>` (heap allocations plus an element-by-element loader
call), builds `Cold` when beta is nonzero, looks the product up in the 2076-row split-K table (`plan_of`, a `lower_bound` per call),
and runs `product_epilogue` in `gemm_tensor_sum.hpp`: the chunked tensor-core sum, with the AVX2 kernel only if no tile can hold a
tiny product, otherwise the scalar chunk code (`tiny_products()` scans A and B first for bf16 and tf32; the f16-accumulator tiles are always scalar).
It is a numerics-faithful, slower path by construction ("same bits" work, not speed work), and nothing in the PR cost-checks sm_86.
Why it ranks first: it is the only change on the hot path that is specific to prefill (decode never calls GemmEx), it applies to the
A10G profile in use, it explains the larger loss on the F16-only model and the smaller one on granite, and it also adds to load
(warm-up GEMMs). Cost on many small kernels: not a per-launch cost but a per-GemmEx cost of roughly 2 to 4 extra passes over A and B
plus a slower inner sum; for the prefill GEMMs of a 135 M model (K 576, N up to 1536 per layer, 30 layers, ~7 GEMMs per layer per
ubatch) that is the size of the observed +6 s over 181 tokens.

### 2. #796: VGPU_PTX_EXACT trial on by default (55a2148a). Real but too small alone.

Every multi-thread launch of a PTX-engine kernel without atomics runs under the shadow of device memory (per-page and per-word notes,
undo log for first writes, a retry in order after a stop). The PR text measured it on Ollama 0.21.0 on an A10G: smollm2:135m prefill
7% slower (23.1 to 21.5), decode 1%; granite prefill 7% to 16%. Applies only if Ollama's CUDA 13 libraries run as PTX on sm_86, which is what that
note measured on `nvidia/a10g`. Fit: decode flat (1%) matches. Size: 7% of the 30% observed on smollm2:135m, so it is a contributor, not the cause.
Per launch it adds the note on every global access plus clearing the page states; with many tiny launches the fixed per-trial setup
(`spec_begin`/`spec_end`, plan, clearing) matters more than the per-access note.

### 3. MUFU unit model on by default (#669, #680, #683; `VGPU_MUFU_EXACT`), and the SASS bookkeeping of #720.

`include/vgpu/exec/mufu_model.hpp` (new in this range): `ex2`, `lg2`, `rcp`, `rsq`, `sin`, `cos`, `sqrt`, `tanh` approx forms go through a
table-plus-polynomial evaluation (`mufu::eval`) instead of a host `expf`/`1/x`, and PTX `approx32` adds multiplies (`mul_rz32`) around it.
Prefill runs more of these (softmax over the prompt, silu, RMS-norm, rope) than a one-token decode does, but the instruction count is
small next to the GEMMs, so it is a plausible few percent. Also in the SASS runner from #720 (db32d71a): `Warp` grew from 2520 to
2792 bytes (reset per warp), `note_yield` hashes every register of the lane on each YIELD, and misaligned-access checks
(`check_aligned`) were added to the shared and tier memory paths. Each is small per instruction; together they could be a few percent.
Lower confidence than 1 and 2; listed because they are the remaining default-on changes in the hot paths.

Not suspected: the interpreter/memory/launch diffs (`src/core/memory.cpp`, `launch.hpp`, `launch_env.cpp`, `worker_pool.cpp`) are
mostly deletions or small; the #794 vector kernels apply to cc 12.0 and 9.0 only; #756 device limits touch the API, not the loop.

## Measurements that confirm or kill each

Cheapest first. All on one g5.xlarge (A10G, Ubuntu 24.04, 4 vCPU), the same rig image as the benchmark (`simbench-results/ud.sh`,
`buildpub.sh`). Cost is about $1.0 per hour on demand. Nothing here needs a new idea in the harness: `bench.py` takes
`--variant name,public,<bindir>,simple,KEY=VALUE` and `--decode 1` shortens a run to about 35 s on smollm2:135m.

**Step 0, no build (about 30 min, about $0.5).** Use the existing v0.2.2 build with environment switches, three runs each, same rotation:

```
for v in "v022-base" "v022-ptxexact0,VGPU_PTX_EXACT=0" "v022-mufu0,VGPU_MUFU_EXACT=0" "v022-tc0,VGPU_TC_EXACT=0" "v022-all0,VGPU_PTX_EXACT=0,VGPU_MUFU_EXACT=0,VGPU_TC_EXACT=0"; do
  name=${v%%,*}; extra=${v#*,}; [ "$extra" = "$v" ] && extra=
  python3 bench.py --model smollm2:135m --runs 3 --decode 1 --out raw/step0.jsonl --logdir raw/logs \
    --variant pub-$name,public,$H/pub/v0.2.2/build,simple${extra:+,$extra}
done
```
Expected 5 variants x 3 runs x ~40 s = about 10 minutes plus start-up. Reading it: if `VGPU_TC_EXACT=0` returns prefill toward 11 tok/s, candidate 1
is confirmed (it switches `vgpu_tensor_sum_v1` to the sequential model, so GemmEx takes the old `run(...)` path; I did not read
`vgpu_tensor_sum_v1`, so check it honors the variable before trusting a null result). If only `VGPU_PTX_EXACT=0` gains about 7%, candidate 2 is real and small.
If `VGPU_MUFU_EXACT=0` gains a few percent, candidate 3. If `all0` does not reach v0.2.1 (11.9), the cause is none of the switches
and Step 1 is needed. A switch that moves nothing is killed for this model.

**Step 1, bisect (only if Step 0 does not explain it): 2 to 2.5 hours, about $2.5.** The 157 commits need log2(157) = 8 builds. Each
public build is about 4 min on this rig (Release, Ninja, no ccache), plus one 3-run measurement of about 3 minutes with `--decode 1`: 8 x 7 min = about 1 hour of machine
time, so budget 2 hours with set-up. Use the merge-ordered first-parent list to stay on commits that built (the turbo-round merge commits are in the range):

```
git bisect start v0.2.2 v0.2.1 --first-parent      # bad = v0.2.2, good = v0.2.1
git bisect run ./bisect_step.sh                    # builds, runs bench.py smollm2:135m --runs 3 --decode 1,
                                                   # exits 0 (good) if median prefill_tps > 10.3, 1 (bad) otherwise
```
`bisect_step.sh` does `./buildpub.sh $(git rev-parse HEAD)` and reads the median `prefill_tps`; threshold 10.3 is halfway between
8.4 and 11.9 (run spread is under 1%, so the threshold is safe). Skip with exit 125 if a commit does not build. The answer is one
merge or squash commit; compare it with the candidates above. If it lands on a merge of `turbo-round9` (#698), the cause is in that
branch's non-offload changes, so repeat the bisect inside it.

**Step 2, confirm the fix:** the same three-run measurement on the suspect commit with and without the one change reverted.

## A fix, if candidate 1 is confirmed (described, not implemented)

Small and safe in spirit, but not to be written before the measurement: in the F16/BF16 branch of `cublasGemmEx`, avoid the full float
copies (feed the loaders to `product_epilogue` directly or cache the converted weight matrix by pointer, size and a generation
counter), and take the vector kernel for all f16-accumulator tiles that cannot reach a subnormal. Keep the bits the same, which the existing
`e2e_cublas_tc_gemm` vectors check. If the numerics-faithful path is a deliberate default, an opt-out for people who want speed
(`VGPU_TC_EXACT=0` already is one) should be named in the README next to the speed numbers.

## Step 3: GemmEx reads A and B in place (MEASURED 2026-12-17, speed-up below 10%, not claimed)

Change (same bits, no arithmetic touched): the F16/BF16 branch of `cublasGemmEx` no longer widens whole A and B into float vectors; `gemm_tensor_sum.hpp`
now takes the operands as a source type (`Half16Src` reads the raw 16-bit bytes and widens per element while the product packs its panels, the float
array form is unchanged). Same chunked tensor-core sum, same split-K table, same summation order. New test `test_cublas_tc_same_bits` (A10G profile, 79
cases: every 29th row of the A10G split-K table, a K sweep 1..4096 for F16 and BF16, small-model prefill shapes, both output types, beta 0 and not 0):
the FNV checksums in `nvidia/tests/unit/test_cublas_tc_same_bits.inc` were recorded from the pre-change tree (main a0d86ae5) on the rig and the new tree
reproduces all 79 bit for bit. No existing digest changed.

One g5.xlarge A10G, Ollama 0.21.0, smollm2:135m, Simple mode, Release/Ninja builds of each tree on the rig, 3 runs each, 8 decoded tokens. Raw:
`docs/data/prefill-step3-2026-12-17.jsonl`.

| variant | prefill tok/s (median, runs) | decode tok/s | load_s | short ttft_s |
|---|---|---:|---:|---:|
| v0.2.2 | 8.35 (8.35-8.38) | 0.141 | 10.2 | 6.75 |
| main a0d86ae5 (before this change) | 8.14 (8.13-8.14) | 0.145 | 10.3 | 6.75 |
| this change | 8.33 (8.32-8.35) | 0.144 | 10.0 | 6.46 |
| v0.2.2 `VGPU_TC_EXACT=0` (ceiling) | 10.97 (10.92-10.99) | 0.142 | 8.4 | 5.40 |
| v0.2.1 (Step 0, not re-run) | 11.83 | | 8.0 | 5.16 |

Text output is identical across all four variants (first token `A`, then `Once upon a time in the land of`).

Reading: the change gives +2.3% prefill over main (8.14 to 8.33), well under the 10% bar, so no speed-up is claimed; it only removes two full float copies
per call (memory, not time). MEASURED: the table above. INFERRED: the remaining gap to the ceiling (about 2.6 tok/s) is the chunked tensor-core sum itself
(`mma` decode and tile loop), not the copies or the split-K lookup, since removing the copies moved little. Closing it needs either decoding each operand
once per product instead of once per tile (an interface change to `mma`, to be proved bit-identical with the new test) or the default-off opt-out
(`VGPU_TC_EXACT=0`). Weight caching by pointer was not done: device memory has no generation counter, so a cache could return stale bits.
