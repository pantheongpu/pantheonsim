# Round 34 part A: does patch 0125 (WARMLOCK) keep real workloads right?

Branch `r34-verify` off origin/main 95d6eb76 (round 33 merged). Data only: no engine or overlay change, no patch 0128 (section 4 says why).
Scripts: `scripts/r34-verify/` (`prep.sh` rig layout, `run.sh` the campaign, `pv34.py` one Ollama run, `summary.py` the tables). Data:
`docs/verify-r34-data/`.

Question (ROUND34.md part A): allids-r33 proved WARMLOCK on mini-B only. Do the Ollama rows (llama3.1:8b, qwen3.5:4b, granite, gemma4:e4b),
Qwen4 and ResNet-50 give native's ids/text under the defaults with a trained route directory, on the RTX's own profile and the a10g profile,
with `WARMLOCK=0` as the control?

## 1. Rig, build, method

- Rig a: g7e.4xlarge eu-central-1 (i-0xxxxxxxxxxxxxxxx), RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GiB), driver 620.70.10, 16 vCPUs,
  124 GiB, CUDA 13.0, torch 2.14.1+cu130, transformers 5.27.0.dev0. Ollama 0.21.0 (granite3.1-moe:1b) and 0.40.21 (the other three, with
  `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`). Qwen/Qwen4-35B-A3B-FP8 on the instance-store NVMe.
- Build `m34` = origin/main 95d6eb76 (`scripts/r29-ergo2/build.sh`, Release, LTO off). Every variant runs this one build.
- `run.sh`: per workload and simulated profile, each variant has its own route directory, trained by 2 runs (not counted), then N counted runs,
  the order rotated and reversed each round. Native runs (the program on the card, no simulator) are the reference; n1 is the reference output.
  - `dflt`: the 0090 defaults (WARMLOCK on). `wl0`: `VGPU_HOST_GPU_WARMLOCK=0`. `d0`: `VGPU_HOST_GPU_DEFAULTS=0` (the control; the lock stays
    on; granite also `GGML_CUDA_DISABLE_FUSION=1` as the folds do). `nowarm`: `VGPU_HOST_GPU_LIBS_WARM=0` (no warm thread: race-free by
    construction, the control for "is a variation the warm?").
- Two streams share the card, each pinned to its own 8 vCPUs: Ollama rows on 0-7, ResNet-50 then Qwen4 on 8-15 (verify only; nothing timed).
- One run:
  - Ollama (`pv34.py` = scripts/r28-prefill2/pf28.py + an unload at the end): a fresh server, the model loaded, two raw greedy requests
    (66a = the lighthouse prompt, 483a = a 483-token prompt; 48 new tokens each, num_ctx 4096). Output = the two texts.
  - Qwen4 (`scripts/r28-models/q28.py` + `scripts/r16/qwen_run.py`): 89-token prompt, 1 warm token, 8 new tokens, greedy. Output = ids sha.
  - ResNet-50 (`scripts/r28-libs2/decide.py resnet50 5` with `DECIDE_DUMP`): output compared with native by scripts/r29-timing/cmp_pt.py.
- bad: Ollama = either text differs from native n1's; Qwen4 = ids differ from native n1's; ResNet-50 = worst |diff| / largest > 1e-2.
  "off" = runs whose output differs from the cell's most common output (a race shows as variation inside a cell; a route or profile
  difference shows as a fixed output).

TODO tables
