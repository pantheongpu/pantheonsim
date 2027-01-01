# Qwen4-35B-A3B decode on the simulator: where the time goes

Measured 2026-12-07 on PR #24 at `da63b454` (main + the 0031 memo fix + patches 0037, 0038, 0040-0043; 0039 does not touch the PyTorch path).
Rig: AWS r7i.4xlarge (Xeon 8488C, 16 vCPU, 123 GiB, no GPU). Model `Qwen/Qwen4-35B-A3B-FP8` (revision in `qwen4-profile-data/qwen_rev.txt`), the whole model on
the simulated `nvidia/h100`, PyTorch 2.14.1+cu130, transformers fbdb715c, triton 3.8.0. Script `scripts/q4prof/q4_prof.py`, driver `scripts/q4prof/run.sh`.

Method: load, an uncounted 2-token generation (compilation), a prefill of the fixed prompt (34 tokens), one uncounted decode step, then 4 timed decode steps
(model forward with the cache, greedy, one token each). `VGPU_ASYNC_LAUNCH=0` so every launch runs inside its call, which lets the PyTorch profiler charge each
kernel's simulation to the op that launched it. 16 simulator threads (the default). One process per row: this is a profile, not an A/B (no alternating pairs).
All rows print the same tokens ("The sky appears blue because molecules"). Raw: `qwen4-profile-data/`.

| run | decode s/token (4 steps) | decode tok/s | prefill s (34 tokens) |
| --- | ---: | ---: | ---: |
| simple, Hub kernels off (2 steps) | 10.79, 10.79 | 0.093 | 77.1 |
| turbo, Hub kernels off | 6.43, 5.82, 5.71, 5.61 | 0.170 | 38.0 |
| turbo, Hub kernels on (0043 lets them load) | 5.40, 5.42, 5.47, 5.36 | 0.185 | 35.8 |

These are not comparable with `turbo/docs/real-models.md`'s 0.219 tok/s (`generate()` with asynchronous launches, a different build and engine).

## Split by operation (turbo, Hub kernels on; `turbo-def-torch.ops.txt`)

| op | share of decode | per call | calls per token |
| --- | ---: | ---: | ---: |
| `finegrained_fp8::w8a8_block_dynamic_fp8_matmul_grouped` (Triton, the routed experts) | **86.1%** (4.63 s/token) | 58.1 ms | 80 (2 per layer) |
| `aten::mm` (dense BF16 products, turbo host GEMV) | 3.0% | 0.25 ms | 645 |
| `aten::mul` | 1.9% | 0.13 ms | 811 |
| `aten::copy_` | 1.6% | 0.08 ms | 1065 |
| fla `FusedRecurrentFunction` (linear attention, Triton) | 1.3% | 2.3 ms | 30 |
| everything else | about 6% | | |

With the Hub kernels off the expert kernel is the same 18.0 s over 4 steps (79%); the reference linear-attention code then costs about 0.35 s/token more in
small element-wise ops, which is the whole on/off difference.

## Where the expert kernel spends it (`turbo-def-perf.top.txt`, perf at 499 Hz over the 4 steps)

86.7% of samples are in the simulator's PTX interpreter (`libcudart`): `Interpreter::dispatch` 26.6%, `double_to_f16` 7.5%, `MemoryManager::load_scalar` 5.6%,
`exec_ldmatrix` 5.0%, `run_warp_until_yield` 4.1%, `sq19` 2.9%, `shared_loaded` 2.7%, `exec_cp_async` 2.3%, `double_to_fp8` 1.7%. Turbo's own host paths
(`turbo_gemv` rows, `frag512`) are a few percent. So the Triton FP8 grouped matmul (cp.async tiles, ldmatrix, mma with FP8 inputs, per-block scales, dynamic
activation quantisation) runs instruction by instruction: turbo has no host path for it, which is why turbo is only 2.0x simple here.

## What this says

- One kernel is the gap. Everything that is not the expert kernel costs about 0.75 s/token in turbo.
- The fix is the same kind as 0030 (MXFP4 GEMV) and 0038 (MXFP4 prefill): recognise `w8a8_block_dynamic_fp8_matmul_grouped`, run it on the host
  (FP8 E4M3 with 128 x 128 block scales, the activation quantised per 128 the way the kernel does), check the first launch of each shape against the
  simulator, then trust it. Its bits depend on the kernel's mma sum order, which turbo already models for FP8 tensor-core instructions.
- Not measured, an estimate: a host path at memory speed reads about 3 GB of FP8 expert weights per token, so roughly 0.1 to 0.2 s/token on this host,
  which would put turbo decode near 1 s/token (about 1 tok/s) against PyTorch on the CPU alone at 0.32 s/token (`turbo/docs/real-models.md`).
