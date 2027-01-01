# Current models end to end with the card (round 28 part N, patch 0070)

DRAFT: tables are filled in as the runs finish.

Question (the user, 2026-12-11): how much does GPU offload speed up real, current models end to end? It is measured against turbo on the CPU
alone and against the same model run natively on the card.

## Rig and method

- **Rig.** g7e.4xlarge in us-east-2 (i-0xxxxxxxxxxxxxxxx). It has an NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB), driver
  620.70.10, 16 vCPUs (Intel Xeon Platinum 8559C, AVX-512 and AMX), 124 GiB RAM and CUDA 13.0 from the user data. The AMI also has CUDA 13.2-13.5,
  with 13.5 first on PATH.
- **Builds.**
  - `base`: r28-base 5fe1a74e, used for step 0.
  - `pre`: r25-fold fc40461f, used for the 140-file proof.
  - `fix`: 30cbb516, which is r28-base plus patch 0070. Every timed row in this document ran on `fix`.

  Each tree was built with `scripts/r28-models/build.sh` (Release, `-DVGPU_LTO=OFF`).
- **Simulated profile.** The card's own, `nvidia/rtx-pro-6000-server`, is used for every row. Ollama 0.40's CUDA backend is PTX only for
  compute_75 to compute_120a. With an sm_90 profile, only PTX that the card cannot load would be chosen, which is not what a user wants.
- **Variants** (`scripts/r28-models/campaign.sh`):
  - `cpu`: turbo with no card (`VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`).
  - `cold`: turbo with the card, the router on, and a fresh, empty `VGPU_HOST_GPU_ROUTE_DIR` for every run.
  - `warm`: turbo with the card and the router, reading and writing the model's own route directory after 3 training runs. The training runs are
    in `train-*.jsonl` and are not in the table.
  - `native`: Ollama on the card with no PantheonSim.

  Every simulator variant sets `VGPU_MEMO=0` (the wrapper turns the result cache on when no card is used: turbo/docs/card-ceiling-r26.md) and
  `VGPU_QUIET=0` (the summary lines at exit). Every process is pinned to vCPUs 0-15.
- **One run** (`scripts/r28-models/oll28.py`) does the following:
  1. starts a fresh `ollama serve`;
  2. loads the model with an empty request (`load_s`);
  3. sends one raw-mode request: a fixed English prompt of 66 tokens and 32 new tokens, greedy (temperature 0, top_k 1, seed 1, num_ctx 2048),
     streamed.

  It records the following. The text is compared with the `cpu` variant's.
  - Prefill tok/s and decode tok/s: Ollama's `prompt_eval` and `eval` counts and durations.
  - Whole-run time: from server start to the last token.
  - The text.

  The runner (`llama-server` in Ollama 0.40) is ended with SIGINT, so that the simulator prints its summary.
- **Ordering.** Rounds alternate, and the order rotates and reverses each round. Each model gets 5 rounds below 10 GB and 3 above. A native run
  that is not kept comes first, to warm the page cache.
- **Ollama.** The newest release, v0.40.21 (2026-12-04, sha256 checked). Version 0.21.0, which earlier rounds used, predates qwen3.5 and gemma4.

## Two things found before any table

### Ollama 0.40 reaches the real card past the simulator, through Vulkan

Ollama 0.40 loads a Vulkan backend (`lib/ollama/vulkan`) beside CUDA. Under the simulator it listed both "Vulkan0" (the real card) and "CUDA0" (the
simulated device), and it **chose Vulkan0**. The first "CPU-only" smoke run therefore decoded 191 tok/s on the real card, with no simulation at all.

Every run here sets `OLLAMA_VULKAN=0` and `GGML_VK_VISIBLE_DEVICES=-1`, and each record keeps the device Ollama used. A user who runs a current Ollama
under PantheonSim without those variables is not simulating anything.

### Patch 0070: every ggml kernel was refused on the card (griddepcontrol)

With the card visible, qwen3.5:4b decoded at 0.14 tok/s, the same as on the CPU alone (0.145). `VGPU_HOST_GPU_ALL=1` gave the same (0.15).

`VGPU_HOST_GPU_LOG=1` showed every ggml kernel refused with "an instruction the card cannot run for the simulator (class never)". The reason it gave
was "the PTX uses an sm_90 or later form (griddepcontrol.wait)": 29 kernels refused this way, and 17 more for `griddepcontrol.launch_dependents`.
ggml's sm_90+ PTX has programmatic dependent launch in nearly every kernel. `include/vgpu/host_gpu_source.hpp` refused these forms with TMA,
wgmma and clusters, as having "no card evidence".

**Fix (patch `turbo/patches/0070-griddepcontrol.patch`, plus `files/include/vgpu/host_gpu_r27_jit.hpp`).** `griddepcontrol` orders a grid after the
grids before it in its stream. The card path launches a grid only once everything before it, on either side, has finished. So `.wait` has nothing to
wait for and `.launch_dependents` has nothing to release, on the card just as in the simulator; the engine's PTX parser already makes both a no-op.

They are now admitted for a card of the PTX's architecture or newer. A module retargeted to an older card still refuses them, because ptxas lacks
them below sm_90. Both retarget paths do this: `scan_ptx_for_card`'s list and 0065's wide retarget (`r27_retarget_refusal`).

Tests:
- `test_host_gpu_logic`: `griddepcontrol_reaches_a_card_that_has_it_and_not_an_older_one`.
- `test_turbo_card_jit_r27`: the wide retarget below sm_90.
- Stand-in step 49b in `run_host_gpu_stub.sh`: a `host_gpu_fit.cu` kernel with both forms, built as compute_90 PTX (`fit90g`). It is loaded and
  launched on an sm_90 stand-in card with the mode-off output, and refused on an sm_86 one.

TODO: before/after table, verify error, unit/stub/proof on 0070.
