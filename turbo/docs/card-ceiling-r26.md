# The card's ceiling and where the time goes (round 26, part A)

Turbo mode with a host GPU, measured against the same programs run natively on the same card with no PantheonSim. Rig: g7e.4xlarge, NVIDIA RTX PRO 6000
Blackwell Server Edition (sm_120, 96 GB), driver 620.70.10, us-east-2 (i-0xxxxxxxxxxxxxxxx), 16 vCPUs. `fin` is `r25-fold` at `cb96636c` (PR #26:
main + patches 0055-0058), built on the rig with `scripts/r26/build_ceil.sh`. This part is docs and scripts only: no turbo patch, `engine/` untouched.
Scripts: `scripts/r26/`. Raw data: `docs/card-ceiling-r26-data/`.

## Summary

- **Ollama is 20x to 33x below native in warm decode, and only one model gets much from the card at all.** granite3.1-moe:1b warm decode is 20.4 tok/s
  with the card, 19.2 on the host alone and 671 natively. smollm2:latest is 24.4 (card), 9.5 (host), 506 (native), and smollm2:135m 28.7, 24.2 and 849.
  Warm prefill is 9x to 74x below native.
- **On Ollama the gap is the per-launch protocol, not the card and not the simulator.** One warm granite token under nsys is 58.3 ms against 1.58 ms
  native. The card runs 608 launches per token, and each is a synchronous round trip of about 96 us. The split per token: host-GPU bookkeeping on the
  CPU 30.5 ms (reading the write map back and scanning it: `read_wmap`, `Residency::card_prepare`, map walks, `update_slot`, `ensure_range`), driver
  copies 13.9 ms (a write-map clear and two device-to-host copies per launch), `cuCtxSynchronize` 5.2 ms, `cuLaunchKernel` 1.6 ms. The simulator takes
  0.4 ms and the write watch under 0.1 ms. smollm2 has the same shape (section 3).
- **mini-Ergo's ceiling is low, because native PyTorch eager is CPU-bound itself.** Native decode is 65 to 81 tok/s for every width from h1024 to
  h8192: 1,233 to 2,259 kernels per step, with the card busy only 1.7 to 4.0 ms of a 17 to 34 ms step. Turbo with the card is 1.6x to 4.8x below that.
  **No mini-Ergo kernel ran on the card** ("0 launches ran on the card" on every row, for example 19,688 launches in the simulator for h2048 decode).
  Only the cuBLAS products went to the card: 12 per decode step at h2048, 101 at h8192, about 1 at mini-B. The rest of a step is the simulator, turbo's
  CPU host paths (gemv), PyTorch's own overhead under the shims, and Python.
- **Where the card helps today, it is through the products alone.** mini-h4096 and h8192 decode are 2.2x and 4.8x over the host alone. That is the
  host's matrix-vector products moved to the card; at h8192, 101 products per step cost 16.9 ms of `cuCtxSynchronize`, about 0.17 ms each.
- **CUDA programs.** fp4x is 4.9x (16 experts) and 9.7x (4 experts) below native, swa decode 9x to 17x, bench_fp4 gemv about 34x. moe_ergo is not a
  usable ceiling: its native loop is 0.45 s of one-time first-use work (section 2.3).
- **Qwen4-35B-A3B-FP8 generate()**: decode 1.85 tok/s with the card, 1.88 host only, 10.64 native (5.75x gap, card/host 0.99x); prefill 8.9 against 254 tok/s. No Qwen kernel ran on the card (61k launches in the simulator, 4 cuBLAS products on the card). Same tokens on all 20 runs. The first attempts crashed under turbo, with or without the card. The cause is Triton's
  ptxas under the wrapper and on this rig's CUDA 13.5, not PR #26 (section 2.4). The fix (`bin/vgpu-ptxas` in the wrapper build dir) is on r25-fold 7a68ff29; the runs here set `TRITON_PTXAS_PATH` by hand.
- Correctness: on Ollama warm decode the card writes the same text as native for all three models. The host alone differs on granite, and gives the
  same text on both smollm2 models. The mini-Ergo hashes of `card` and `card_again` match on every row (section 5).

## 1. Method

- Variants (`scripts/r26/vars-ceil.sh`): `native`, the program on the card with no PantheonSim. `card`, turbo with the card, `fin`. `card_again`, the same
  again (the A/A control). `host`, turbo with the card hidden (`VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`). The CPU host paths of rounds 12-25 run in
  `host`, as they do in `card` for what does not go to the card.
- `scripts/r26/table26.sh`: the rows of `scripts/r18/table_runs.sh` (the r18/r23/r25 card tables) plus smollm2:latest. 5 alternating rounds of the 4
  variants plus one unrecorded warm-up round (mini-Ergo and CUDA programs, `scripts/r26/ab26.py` = `scripts/r18/ab.py` with a native variant). Ollama
  has no warm-up round (`scripts/r26/oll26.py` = `scripts/r15/r15_ollama.py` with a native variant and every server pinned), so its first round
  carries the driver's first compile of Ollama's PTX on the card (`card` run 0: load 32 s, first decode 1.4 tok/s). Medians absorb it. Every process
  is pinned to vCPUs 0-15, one at a time. Simple mode was not run.
- Simulated GPUs as in earlier rounds: nvidia/l40s (mini-Ergo), nvidia/a10g (Ollama), nvidia/h100 (moe, swa, Qwen4), nvidia/rtx5090 (fp4).
  `VGPU_MEMO=0` in every PantheonSim variant.
- Native programs: mini-Ergo with the torch venv (PyTorch 2.14.1+cu130, sm_120 in its arch list) and `--device cuda`. Ollama 0.21.0's own CUDA
  back end. The CUDA programs built by `scripts/r18/setup_bins.sh`, except moe_ergo and swa_decode. Those are linked against the shims' sonames
  with symbol versions the real libraries lack (`undefined symbol ... version libcublas.so.13` in `table-r1-nativefail/`), so
  `scripts/r26/native_bins.sh` builds copies against the real cuBLAS 13.2 and the venv's cuDNN 9, and those two rows were run again in full
  (all 4 variants).
- Table script: `scripts/r26/table26.py` (`docs/card-ceiling-r26-data/table/TABLE.md` has every metric). Each cell is the median of 5, with the lowest
  and highest in brackets. In every ratio, more than 1.00x means the numerator is faster.

## 2. The table

### 2.1 Ollama (tok/s; "warm" = prefill2/decode2 of r15_ollama.py, "first" = the first request of its kind in a fresh server)

| model | metric | native | card | host | card_again/card | native/card | card/host |
|---|---|---:|---:|---:|---:|---:|---:|
| granite3.1-moe:1b | warm decode | 671 (651 to 679) | 20.41 (20.18 to 20.6) | 19.21 (18.88 to 19.28) | 1.00x | **32.9x** | 1.06x |
| granite3.1-moe:1b | warm prefill | 26,470 (26,040 to 26,710) | 1,298 (1,259 to 1,399) | 101.2 (100.7 to 101.6) | 0.98x | 20.4x | 12.8x |
| granite3.1-moe:1b | first decode | 547 (463 to 611) | 12.77 (1.41 to 13.02) | 19.08 (19.0 to 19.19) | 1.02x | 42.8x | **0.67x** |
| granite3.1-moe:1b | first prefill | 20,810 (20,620 to 21,310) | 135.9 (134.4 to 137.1) | 91.13 (90.67 to 91.38) | 0.99x | 153x | 1.49x |
| granite3.1-moe:1b | load s | 1.38 (1.38 to 38.1) | 3.30 (3.29 to 32.07) | 2.23 (2.22 to 2.48) | 1.01x | 2.39x | 0.68x |
| smollm2:latest | warm decode | 505.7 (502.7 to 520.9) | 24.41 (24.32 to 24.8) | 9.54 (9.46 to 9.55) | 0.99x | **20.7x** | 2.56x |
| smollm2:latest | warm prefill | 21,720 (21,550 to 21,830) | 2,398 (2,351 to 2,424) | 72.72 (72.57 to 73.16) | 0.99x | 9.1x | 33.0x |
| smollm2:latest | first decode | 480.6 (460.9 to 489.1) | 16.35 (1.81 to 16.49) | 9.55 (9.51 to 9.60) | 0.99x | 29.4x | 1.71x |
| smollm2:latest | first prefill | 18,790 (18,710 to 19,130) | 98.93 (98.43 to 99.75) | 62.49 (62.2 to 63.08) | 1.00x | 190x | 1.58x |
| smollm2:latest | load s | 1.13 (1.13 to 10.4) | 3.30 (3.29 to 12.53) | 2.44 (2.43 to 2.45) | 1.00x | 2.92x | 0.74x |
| smollm2:135m (fusion off) | warm decode | 849.3 (805.7 to 865.6) | 28.72 (28.71 to 28.87) | 24.19 (24.09 to 24.29) | 1.01x | **29.6x** | 1.19x |
| smollm2:135m (fusion off) | warm prefill | 48,690 (47,170 to 49,300) | 656.4 (636.3 to 663.4) | 212.4 (211.9 to 213.3) | 1.01x | 74.2x | 3.09x |
| smollm2:135m (fusion off) | first decode | 754.9 (679 to 761.9) | 18.44 (18.37 to 18.48) | 23.71 (23.47 to 23.85) | 1.00x | 40.9x | **0.78x** |
| smollm2:135m (fusion off) | first prefill | 3,372 (3,341 to 3,456) | 169.2 (166.5 to 171.9) | 145.1 (144.3 to 145.9) | 1.00x | 19.9x | 1.17x |
| smollm2:135m (fusion off) | load s | 0.93 (0.93 to 2.93) | 1.91 (1.90 to 2.39) | 1.61 (1.61 to 1.61) | 0.99x | 2.05x | 0.84x |

All decode requests produced 8 tokens (`--decode 8`). Token counts: granite 244/263 prompt tokens (first/warm), smollm2 the same prompts.

Three things the host column shows that earlier tables did not. Since round 25, turbo on the host alone decodes granite at 19.2 tok/s, so the
card adds only 6 % in warm decode. In first decode the card loses to the host on granite (0.67x) and smollm2:135m (0.78x), because each first-seen
kernel pays its module work (card image, verdict). And loading is 0.7 s to 1.1 s longer with the card.

### 2.2 mini-Ergo (tok/s)

| row | metric | native | card | host | native/card | card/host |
|---|---|---:|---:|---:|---:|---:|
| mini-A | decode | 64.75 (25.01 to 65.38) | 30.65 (30.33 to 30.76) | 32.62 (31.83 to 32.9) | 2.11x | 0.94x |
| mini-B | decode | 39.79 (38.41 to 39.97) | 10.43 (10.36 to 10.47) | 10.93 (10.9 to 11.1) | 3.82x | 0.95x |
| h1024 decode | decode | 77.61 (76.08 to 78.08) | 47.94 (47.33 to 48.59) | 49.76 (48.62 to 49.93) | 1.62x | 0.96x |
| h2048 decode | decode | 78.03 (76.65 to 78.09) | 33.42 (32.73 to 33.75) | 31.71 (30.3 to 32.33) | 2.33x | 1.05x |
| h4096 decode | decode | 69.02 (68.19 to 69.64) | 24.51 (24.28 to 24.76) | 11.23 (10.99 to 11.59) | 2.82x | 2.18x |
| h8192 decode | decode | 80.6 (78.55 to 80.81) | 16.82 (16.58 to 16.87) | 3.543 (3.537 to 3.609) | **4.79x** | 4.75x |
| h1024 p256 | decode | 30.27 (29.99 to 30.31) | 24.15 (23.81 to 24.24) | 24.96 (24.57 to 25.27) | 1.25x | 0.97x |
| h2048 p256 | decode | 30.11 (29.9 to 30.24) | 15.88 (15.71 to 15.97) | 15.71 (15.64 to 15.96) | 1.90x | 1.01x |
| h4096 p256 | decode | 21.94 (21.86 to 22.05) | 12.95 (12.9 to 13.05) | 7.858 (7.806 to 7.969) | 1.69x | 1.65x |
| h8192 p256 | decode | 21.6 (21.53 to 21.73) | 8.509 (8.493 to 8.576) | 3.054 (3.037 to 3.064) | 2.54x | 2.79x |
| larger | decode | 37.83 (37.55 to 38.05) | 20.35 (20.32 to 20.67) | 10.31 (10.23 to 10.61) | 1.86x | 1.97x |
| h4096 p256 | prefill | 146 (145.8 to 146.8) | 114.4 (113.6 to 114.7) | 86.41 (85.95 to 86.95) | 1.28x | 1.32x |
| h8192 p256 | prefill | 145.6 (145.2 to 146.3) | 63.36 (63.13 to 63.63) | 40.34 (40.18 to 40.46) | 2.30x | 1.57x |

The A/A control (`card_again`/`card`) is 0.99x to 1.01x on every mini row. The p256 rows decode only 2 tokens, so their decode rate is one step,
and the first decode step pays one-time work too.

**Native prefill is not a ceiling.** It is the first forward of a fresh process: lazy module loading and cuBLAS's first calls. With a 32-token
prompt, native "prefill" is 17.8 to 18.8 tok/s at every width, which is slower than turbo (`TABLE.md`, native/card 0.43x to 0.95x). With 256 tokens
it is about 145 tok/s at every width, which is the same fixed cost spread over more tokens. Only the h4096 and h8192 p256 prefill rows say anything
(1.28x and 2.30x), and even those include that cost. A real prefill ceiling needs a warm second forward in the same process; the program does not
have one, and I did not add one.

### 2.3 CUDA programs (seconds; less is faster; ratios inverted so that more than 1.00x = faster)

| row | metric | native | card | host | native/card | card/host |
|---|---|---:|---:|---:|---:|---:|
| fp4x-4 | kernel_s | 0.00552 (0.00536 to 0.00556) | 0.0535 (0.0534 to 0.0537) | 0.0537 (0.0533 to 0.0542) | 9.70x | 1.00x |
| fp4x-16 | kernel_s | 0.0209 (0.0208 to 0.0210) | 0.1016 (0.1009 to 0.1036) | 0.1023 (0.1006 to 0.1039) | 4.87x | 1.01x |
| swa-4096 | local_s / global_s | 0.0006 / 0.0007 | 0.0099 / 0.0099 | 0.0210 / 0.0157 | 16.5x / 14.1x | 2.12x / 1.59x |
| swa-32768 | local_s / global_s | 0.0006 / 0.0049 | 0.0103 / 0.0452 | 0.0212 / 0.0406 | 17.2x / 9.2x | 2.06x / **0.90x** |
| bench_fp4 gemv | kernel_s | 0.001 | 0.034 (0.034 to 0.037) | 0.032 | ~34x | 0.94x |
| bench_fp4 gemm | kernel_s | 0.000 | 0.030 | 0.029 | (below the program's ms resolution) | 0.97x |
| moe-cublas | kernel_loop_s | 0.446 | 0.0425 | 0.0418 | (not a ceiling, below) | 0.98x |
| moe-cublas-grouped | kernel_loop_s | 0.457 | 0.0429 | 0.0416 | (not a ceiling) | 0.97x |

- The card does nothing for fp4x or bench_fp4 (card/host 0.94x to 1.01x). Their launches stay in the simulator / host paths.
- swa: the card helps the local (window) layers 2.1x. On the 32k global layers it is 0.90x of the host.
- moe_ergo's native `kernel_loop_s` (0.45 s) is one-time first-use work inside the timed loop. It stays at 0.44 s with an sm_120 build and with
  `CUDA_MODULE_LOADING=EAGER`, and it grows only from 0.444 s (4 layers) to 0.462 s (40 layers), about 0.5 ms per layer (`/tmp` builds on the rig, one
  run each, not in the data). From that slope, a native 4-layer loop would be about 2 ms against turbo's 42 ms, roughly 20x. That is an estimate,
  not a measured row.

### 2.4 Qwen4-35B-A3B-FP8 generate()

5 alternating rounds, `--gpu nvidia/h100 --new 8 --warm 2 --use-kernels off`, `VGPU_MEMO=0` and Triton pointed at the engine's `vgpu-ptxas` on
every PantheonSim variant, `HF_DEACTIVATE_ASYNC_LOAD=1`, CUDA 13.0 first on `PATH` (`scripts/r26/qwen_ab.sh`). Medians (range), 5/5/5/5 runs.

| metric | native | card | card_again | host | native/card | card/host | A/A |
|---|---:|---:|---:|---:|---:|---:|---:|
| decode tok/s | 10.64 (10.59 to 10.67) | 1.85 (1.79 to 1.87) | 1.80 (1.80 to 1.85) | 1.88 (1.86 to 1.88) | 5.75x | **0.99x** | 0.97x |
| prefill tok/s | 254.1 (252.8 to 255.0) | 8.94 (8.73 to 9.07) | 8.79 (8.69 to 9.09) | 8.93 (8.91 to 8.94) | 28.4x | 1.00x | 0.98x |
| load s | 67.4 | 86.3 | 85.8 | 85.6 | 1.28x | 0.99x | 1.01x |
| wall s | 81.0 | 133.9 | 133.3 | 132.9 | 1.65x | 0.99x | 1.00x |

- **The card does nothing for Qwen4 today.** Every card run logs "0 launches ran on the card, 61,098 to 61,192 in the simulator"; only 4 cuBLAS
  products reach the card. Card and host are the same speed (0.99x decode, 1.00x prefill).
- The output is the same on all 20 runs, native included: ids `01d6575edd1e50e8`, "The sky appears blue because molecules in Earth".
- Decode is 5.75x below native; prefill 28x. The native decode (10.6 tok/s) is itself far below the card's capability: eager PyTorch, no CUDA graphs,
  `--use-kernels off`.
- The wrapper turns `VGPU_MEMO=1` on when no card is in use (`src/mode.cpp`). With memo on, the host variant fell to 0.37 tok/s decode
  (`docs/card-ceiling-r26-data/qwen/memo-on/`), so every PantheonSim variant here runs with `VGPU_MEMO=0`.
- Raw records: `docs/card-ceiling-r26-data/qwen/gen.jsonl`; the crashed tries in `h100-try-crash/`, the first fixed run in `fixed-try7.jsonl`.

**The first attempts crashed, with or without the card. The cause is the invocation and the rig's toolchain, not patches 0055-0058.** The crash:

    [vgpu] cuLaunchKernelEx: VirtualGPU error [out-of-bounds]: SASS kernel w8a8_block_dynamic_fp8_matmul_batched_kernel, warp 0 lane 0, at 0x9f0
    (VirtualGPU error [unsupported-ptx]: SASS: unknown opcode 0x247 (sm_90)) -> torch.AcceleratorError: an illegal memory access

- The open CLI (`engine/src/cli/run.cpp`, around line 464) sets `TRITON_PTXAS_PATH` and `TRITON_PTXAS_BLACKWELL_PATH` to `<dir of vgpu>/bin/vgpu-ptxas`.
  That tool hands Triton's PTX through, so the module is PTX and turbo's FP8 host paths (0046/0047, hooked in the PTX interpreter) see the launches.
- Through the wrapper (`build/vgpu-enterprise` execs `build/vgpu`) that directory is `build/`, which has no `bin/vgpu-ptxas` in a build tree. It is in
  `build/engine-build/bin/`. Nothing is set (checked: under `vgpu-enterprise ... run --preload python`, Triton reports `TRITON_PTXAS_PATH=None`
  and its bundled ptxas 12.9). Triton then loads a real sm_90 cubin, and the SASS engine runs it. No PTX was noted for that cubin, so there is
  no PTX fallback, and 0047 never sees the launch: no `fp8 batched` trace line at all. The engine's SASS decoder has no opcode 0x247 on sm_90.
  **That is an engine decoder gap** (`engine/src/sass/decode.cpp`'s "unknown opcode"). It is not reached when Triton's PTX is handed through.
- Round 25's `scripts/r25/q4.sh` ran `build/engine-build/vgpu` directly, which finds `vgpu-ptxas`. On this rig (a Deep Learning AMI) `PATH` starts
  with `/usr/local/cuda-13.5/bin`, and `vgpu-ptxas --version` passes through the first ptxas in `PATH` ("release 13.5"). Triton then writes PTX
  `.version 9.5`, and the front end refuses it: `cuModuleLoadData: VirtualGPU error [ptx-version]: Unsupported .version 9.5; current version is '9.3'`.
- Transformers' asynchronous weight loader also runs the simulated 80 GiB device out of memory at 48 of 1,389 tensors (round 23 saw the same,
  `turbo/docs/qwen4-qgen.md`). `HF_DEACTIVATE_ASYNC_LOAD=1` avoids it.
- With `PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin`, both Triton variables pointing at `build/engine-build/bin/vgpu-ptxas` and the synchronous
  loader, `fin` runs generate() (host alone, `--new 2`: ids [760, 12515], "The sky"), and 0047 recognises the batched builds (its trace prints
  their canonical prints). `scripts/r26/qwen_ab.sh` is the A/B with these settings.

So three gaps stand, none of them in the patches: (a) the wrapper sets no Triton ptxas in a build tree; (b) `vgpu-ptxas --version` reports
the ptxas in `PATH`, so a newer CUDA toolkit makes Triton write PTX the front end refuses; (c) the SASS decoder's opcode 0x247 (sm_90), and no
PTX fallback for a cubin loaded without noted PTX. Whether a release install puts `bin/vgpu-ptxas` next to the `vgpu` the wrapper runs was
not checked.

## 3. Where one decode step goes (nsys)

**How.** nsys cannot trace CUDA on the card under PantheonSim. Its CUPTI asks the simulated driver for the export table (the shim prints "Nsight
Systems loads its own bundled CUPTI and cannot collect CUDA data here"), so no card kernels or driver calls are recorded. A profiling-only build
`prof` (`scripts/r26/prof_build.sh`) applies `scripts/r26/prof_patch.py` to `build/engine-src`'s `host_gpu.cpp` (not to `turbo/`). It wraps every
real-driver call in the host-GPU path's `Api` table (33 calls, `cuLaunchKernel`, `cuCtxSynchronize`, `cuMemcpy*`, `cuEvent*`, ...) in an NVTX range
`drv:<call>`, which nsys does record. Then `scripts/r26/nsys_run.sh` (mini-Ergo, with NVTX ranges per decode step from `scripts/r26/mk_nvtx.py`) and
`scripts/r26/oll_nsys.py` (Ollama: the window is the warm decode request's last `eval_duration`, per token) record CUDA (native only), NVTX, OS
runtime calls and CPU samples with frame-pointer backtraces. `scripts/r26/steps.py` splits the launching thread's wall time as follows. Driver calls
first, by class. Then ioctls outside the driver (the write watch's userfaultfd and PAGEMAP_SCAN calls), then blocking waits. The rest is shared out
by that thread's CPU samples outside those intervals. The first 2 decode steps are left out. Natively, CUPTI gives the card's busy time and the
kernels per step.

nsys slows the runs: granite card 58.3 ms per token under nsys against 49 ms in the table (20.4 tok/s), mini-A card 35.9 ms against 32.6 ms. Read the
splits as shares. One run each (`docs/card-ceiling-r26-data/nsys/*.steps.json`).

### 3.1 Ollama warm decode, per token (ms)

| | granite card | granite native | smollm2:latest card | native | smollm2:135m card | native |
|---|---:|---:|---:|---:|---:|---:|
| wall per token | **58.26** | **1.58** | **50.18** | **2.07** | **43.11** | **1.27** |
| card launches per token (drv `cuLaunchKernel`) | 608 | | 424 | | 555 | |
| driver: launch | 1.60 | | 1.14 | | 1.72 | |
| driver: synchronize | 5.18 | | 4.53 | | 4.56 | |
| driver: copies (memset + DtoH + HtoD) | 13.92 | | 10.99 | | 12.02 | |
| driver: other | 0.36 | | 0.25 | | 0.38 | |
| write watch (ioctl + its code) | 0.03 | | 0.06 | | 0.45 | |
| waiting (cond/poll) | 0.34 | | 0.10 | | 0.15 | |
| CPU: host-GPU bookkeeping | **30.46** | | **28.14** | | **16.88** | |
| CPU: simulator | 0.40 | | 0.50 | | 0.47 | |
| CPU: real driver library (outside the calls) | 0.98 | | 1.09 | | 1.14 | |
| CPU: other (libc, the shim's graph replay, ...) | 4.98 | | 3.37 | | 5.35 | |
| host alone, same split | 63.4: simulator 40.5, waiting for its workers 16.3, other 6.0 | | 123.9: sim 54.8, wait 63.2 | | 53.7: sim 19.2, wait 33.7 | |

What one card launch costs (granite, per launch): about 96 us of wall. It breaks down as 50 us of host-GPU bookkeeping, 23 us of copies, 8.5 us of
synchronize, 2.6 us of launch and 8 us of the rest. The driver calls per token are `cuLaunchKernel` 608, `cuCtxSynchronize` 608, `cuModuleGetFunction`
608, `cuMemsetD8` 608, `cuMemcpyDtoH` 1,220 and `cuCtxSetCurrent` 611 (16 tokens: 9,735 / 9,735 / 9,735 / 9,735 / 19,512 / 9,777). So every launch
clears the write map, launches, synchronizes and copies two things back. The top CPU leaves are `Runtime::Impl::read_wmap` (399 samples) and
`Residency::card_prepare` (345), then `std::_Rb_tree_increment` (116), `Runtime::Impl::launch`, `update_slot`, `Backing::ensure_range` and
`Residency::host_chunks`. The card kernels themselves are inside the 5.2 ms of synchronize, so at most 8.5 us each. Natively the whole token takes 1.58 ms.

Ollama's decode is a CUDA graph replay (`run_graph` / `topological_order` in the runtime shim are among the leaves). PantheonSim replays it
node by node, one synchronous card launch per kernel node.

Native Ollama recorded no CUDA activity: the runner (a child of `ollama serve`) was sampled but not CUDA-traced. So there are no native kernel
counts or card busy time per token for Ollama. The native column is the wall per token only, and it agrees with the table: 1.58 ms = 633 tok/s,
the table has 671.

### 3.2 mini-Ergo decode step (ms)

| | A card | A native | B card | B native | h2048 card | h2048 native | h8192 card | h8192 native | h8192 host |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wall per step | 35.86 | 21.48 | 97.19 | 33.68 | 29.83 | 17.13 | 58.48 | 17.97 | 297.3 |
| launches on the card per step | 0 | 1,458 | 1.0 | 2,259 | 12.0 | 1,233 | 100.6 | 1,310 | |
| card busy (CUPTI, native) | | 2.13 | | 3.96 | | 1.71 | | 3.76 | |
| driver: launch / sync / copies | 0 | (CUDA API: 5.5 / 0.7 / 0.6) | 0.01 / 0.02 / 0.05 | (8.7 / 1.1 / 0.9) | 0.11 / 0.41 / 0.38 | (4.6 / 1.3 / 0.6) | 0.58 / **16.92** / 2.46 | | |
| write watch ioctl + code | 0 | | 0.10 | | 0.20 | | 1.38 | | |
| CPU: simulator | 9.59 | | 18.21 | | 6.63 | | 10.22 | | 10.89 |
| CPU: turbo host paths (gemv etc.) | 8.73 | | **41.54** | | 8.42 | | 7.85 | | **262.4** |
| CPU: PyTorch | 10.79 | 9.24 | 20.66 | 13.81 | 7.30 | 6.39 | 8.24 | 6.56 | 12.83 |
| CPU: Python | 1.73 | 1.68 | 3.78 | 2.73 | 1.57 | 1.20 | 1.79 | 1.17 | 1.47 |
| CPU: real driver library | | 10.26 | | 16.54 | 0.10 | 9.38 | 0.13 | 9.90 | |
| CPU: host-GPU bookkeeping | 0.57 | | 1.33 | | 0.80 | | 1.66 | | |
| CPU: other | 4.43 | 0.25 | 11.11 | 0.52 | 3.78 | 0.16 | 6.28 | 0.35 | 9.44 |

- **Native mini-Ergo is launch-bound.** The card is busy 1.7 to 4.0 ms of a 17 to 34 ms step. The rest is PyTorch (6.4 to 13.8 ms) and the driver's
  own launch path (9.4 to 16.5 ms of CPU in libcuda for 1,233 to 2,259 launches, about 7 us per launch). That is why native decode is about 78 tok/s at
  every width from h1024 to h8192.
- **Turbo with the card runs none of mini-Ergo's kernels on the card.** The 1,233 to 2,259 kernels of a step run in the simulator (about 7 to 18 ms)
  or in turbo's host paths (8 to 42 ms). Only the cuBLAS products go to the card. At h8192 that is 101 per step, each a synchronous launch costing
  0.17 ms of `cuCtxSynchronize` (kernel included) and 0.02 ms of copies.
- PyTorch's own CPU work under the shims is 1.1x to 1.5x its native time (A 10.8 against 9.2 ms, B 20.7 against 13.8). "other" (libc, allocator,
  the runtime shim's dispatch) is 4 to 11 ms per step with PantheonSim against under 0.5 ms native.
- The write watch costs 0.2 ms per step at h2048 and 1.4 ms at h8192: 39 and 308 ioctls per step.

### 3.3 The gap per workload, by cause

From 3.1 and 3.2 (per decode step, under nsys). "Not on the card" is the simulator plus turbo's host paths. "Card protocol" is the driver calls plus
host-GPU bookkeeping plus the write watch. "Framework" is PyTorch, Python and other; under it, the native framework time is the floor that
PantheonSim does not add.

| workload | step, card | step, native | not on the card | card protocol | framework above native | how many launches each side |
|---|---:|---:|---:|---:|---:|---|
| Ollama granite | 58.3 | 1.58 | 0.4 | **51.6** | about 5 | card 608 / sim few; native 1 graph |
| Ollama smollm2:latest | 50.2 | 2.07 | 0.5 | **45.1** | about 2.5 | card 424 |
| Ollama smollm2:135m | 43.1 | 1.27 | 0.5 | **36.0** | about 5.5 | card 555 |
| mini-A | 35.9 | 21.5 | **18.3** | 0.6 | about 6 | card 0 / sim ~1,230; native 1,458 |
| mini-B | 97.2 | 33.7 | **59.8** | 1.5 | about 18 | card 1 / sim ~1,940; native 2,259 |
| h2048 | 29.8 | 17.1 | **15.1** | 1.9 | about 5 | card 12 (products) / sim ~1,160; native 1,233 |
| h8192 | 58.5 | 18.0 | **18.1** | **23.1** | about 8 | card 101 (products) / sim ~1,180; native 1,310 |

(The simulator's launches per step are the whole program's launches divided by the tokens, `host_gpu: 0 launches ran on the card, N in the
simulator` / (prompt pass + 16 steps). They are approximate, which is why they carry a "~".)

## 4. What this says for parts B to F

- **Ollama (B, E):** the card's time is negligible. Every card launch pays a synchronous round trip and a write-map readback with a CPU scan, about
  96 us per launch at roughly 600 launches per token. Removing the synchronize and the per-launch write-map readback and scan (B), or replaying the
  graph on the card in one launch (E), goes at 52 of granite's 58 ms. The simulator and the write watch are not where the time is.
- **mini-Ergo (C, D):** first the kernels have to go to the card at all. Today none do, and the step's 15 to 60 ms of simulator and host paths is the
  gap. After that, the ceiling is PyTorch eager's own 17 to 34 ms per step. The product path (D) matters at h8192, where 101 synchronous products cost
  about 23 ms of driver and watch time per step.
- **The size policy:** in Ollama nearly every launch already goes to the card (608 of a token's launches). The remaining cost is the protocol, not
  the policy.

## 5. Results and errors

- Ollama warm decode text (8 tokens), all 5 runs of each variant: granite card = native = " began to read. The first recipe was", host " began to
  read. He was ama". smollm2:latest is " began to read. \"Ah, a" and smollm2:135m " began to read. \"Ah, yes" on all four variants.
- mini-Ergo `sha` (token ids + final logits): `card` = `card_again` on every row in all 10 runs. Native and host each give another hash (different
  arithmetic). The h1024-p256 card hash was `01a35393…` in all 10 runs; round 25 saw two values there.
- CUDA programs: bench_fp4 gemv checksum is the same on all 4 variants. bench_fp4 gemm native differs (`1c3d01cc…` against `3b098745…`). All runs PASS.
- The card's error, one run per row (`scripts/r26/acc.sh`, `acc.py`): final logits (float32 dump of bf16 values) of `card` and `native`, each against
  `host` (turbo with the card hidden). Data in `docs/card-ceiling-r26-data/acc/acc.jsonl`.

| row | ref max abs | card max abs err | card tokens = host | native max abs err | native tokens = host |
|---|---:|---:|---|---:|---|
| A | 1.61 | 0.00195 | yes | 0.00232 | yes |
| B | 2.49 | 0.00293 | yes | 0.00269 | yes |
| h1024-decode | 2.39 | 0.0156 | yes | 0.0156 | yes |
| h2048-decode | 3.39 | 0.0156 | yes | 0.0781 | yes |
| h4096-decode | 5 | 0.0547 | yes | 5.58 | **no** |
| h8192-decode | 6.75 | 0.125 | yes | 9.34 | **no** |
| h1024-p256 | 2.69 | 0.00977 | yes | 0.0156 | yes |
| h2048-p256 | 3.28 | 0.0234 | yes | 0.0312 | yes |
| h4096-p256 | 4.78 | 0.0547 | yes | 0.121 | yes |
| h8192-p256 | 7.12 | 0.172 | yes | 0.383 | yes |
| larger | 5.5 | 0.0498 | yes | 4.89 | **no** |

  The card writes the same tokens as the host on all 11 rows, with a largest absolute logit error of 0.17 (h8192-p256, logits up to 7.1), a few bf16
  steps. The relative errors in `acc.jsonl` are large (up to 11.8) only because some reference logits are near zero. Native differs from the host
  more than the card does on 9 of 11 rows, and picks different tokens on h4096-decode, h8192-decode and larger (random-weight model, so one early
  flip changes every later token). The card's answers sit between the simulator's and native, closer to the simulator.

## 6. Not tested, or limits

- No native prefill ceiling for mini-Ergo (section 2.2). Ollama's native kernel counts per token were not recorded (section 3.1).
- The nsys splits are one run each, under profiling overhead (15 to 25 %), on the `prof` build (`fin` + NVTX ranges per driver call). They were not
  repeated with an A/A.
- The card's kernel time under turbo is not separated from `cuCtxSynchronize` (no CUPTI under PantheonSim).
- Simple mode was not run. No proof runs (prove36.sh) were made, since nothing in the turbo overlay changed.
- Only the RTX PRO 6000 (sm_120). Ollama simulates nvidia/a10g, mini-Ergo nvidia/l40s, as in earlier tables.
