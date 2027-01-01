# Round 36 wave 6 part S6: the sm_100+ cut on by the driver's version

Machine: AWS g7e.4xlarge, RTX PRO 6000 Blackwell 96 GB (sm_120), us-east-2, torch 2.14.1+cu130, nothing else on it. Patch 0182, rule in
`turbo/files/include/vgpu/host_gpu_r36_cutver.hpp`, scripts `scripts/r36-w6-cutver/`, numbers `docs/cutver-r36-data/`. Background: `turbo/docs/cutdrv-r36.md` (part B4),
`turbo/docs/cut120-r36.md` (part N).

**Results**

1. New switch **`VGPU_HOST_GPU_CUTVER=1`, off by default.** On sm_100 and newer it turns on the cut (`VGPU_HOST_GPU_FIRSTFWD_MERC`) and `VGPU_HOST_GPU_ROUTE_ENDCOST`, but only with a
   driver at most 620.85.02, the newest one tested.
2. **To make it the default, add the one name `VGPU_HOST_GPU_CUTVER` to 0090's list**, and to the list in `test_turbo_defaults_r28.cpp`. A tree with that change was proved too (section 4).
3. With the rule on, 7 runs from an empty cache take 52.6 s instead of 64.1 (mini-B), 40.9 instead of 45.2 (mini-h2048) and 21.0 instead of 25.5 (resnet50). Outputs pass.
4. Told that the driver is one version newer, the rule says off and the times are those without it.
5. Recommendation: on by default.

## 1. The rule

For what is not set in the environment:

| simulated card | driver library | cut and ENDCOST | `rule=` |
|---|---|---|---|
| sm_90 and older | any | off, as before | `older_card` |
| sm_100 and newer | at most 620.85.02 | **on** | `driver_tested` |
| sm_100 and newer | newer | off | `driver_too_new` |
| sm_100 and newer | version not readable | off | `driver_unknown` |

- **Override:** `VGPU_HOST_GPU_FIRSTFWD_MERC=1` or `=0` wins on any driver (`rule=set`), and ENDCOST follows it. `VGPU_HOST_GPU_ROUTE_ENDCOST=1` or `=0` sets ENDCOST alone.
- `VGPU_HOST_GPU_CUTVER=0`, or `VGPU_HOST_GPU_DEFAULTS=0` with nothing else set, gives the behaviour before this patch.
- Summary line, printed while the switch is on: `host_gpu_cutver: on=1 rule=driver_tested cut=1 endcost=1 driver=620.70.10 newest_tested=620.85.02 sm=120`.

**What is read: the driver library's own version**, from the name of the file `libcuda.so.1` leads to (`libcuda.so.620.70.10`).

- **Not `cuDriverGetVersion`.** It answers 13.5 for every 620 driver, so a later 620 that nobody has tried would pass. A driver that dislikes a cut may crash, and the fallback cannot catch a
  crash. It also needs the library loaded, while the first cut and the router's plan are decided before the driver is started.
- **Not `/sys/module/nvidia/version`.** The code that rejects or crashes on a cut is in the library, which can be newer than the kernel module (NVIDIA's cuda-compat packages).
- WSL's library is named `libcuda.so.1.1`. A first number of fewer than three digits is not taken for a driver version, so WSL is `driver_unknown`: off.

**To raise the bound:** run `scripts/r36-w4-cutdrv/loadertest.sh` on the new driver (about 4 minutes), then change `kNewestTested`.

**There is no lower bound.** Drivers before 580.196.11, and versions between the six tested, count as tested although nobody ran them.

## 2. On the card

**Every kernel** (`loadertest.sh`, `loader.txt`): 22,667 of 22,667 cuts of torch's sm_120 kernels load on 620.70.10 and on 620.85.02. 0 refused, 0 crashed.

**7-run series from an empty cache** (`series.sh`, `series.jsonl`), wall seconds of the whole series. 620.70.10: 3 rounds, median [min, max]. 620.85.02: 1 round. `newer` is the rule told
620.85.03 through the test-only `VGPU_HOST_GPU_CUTVER_DRIVER`. Native was run once, first run only.

| driver | program | native, run 1 | off | off2 (A/A) | on | newer |
|---|---|---|---|---|---|---|
| 620.70.10 | mini-B | 19.7 | 64.1 [63.9, 64.4] | 64.0 [63.8, 64.1] | **52.6 [48.7, 52.8]** | 63.8 [63.6, 64.0] |
| 620.70.10 | mini-h2048 | 19.6 | 45.2 [45.2, 45.6] | 45.2 [45.1, 45.2] | **40.9 [40.7, 41.1]** | 45.4 [44.9, 45.6] |
| 620.70.10 | resnet50 | 11.5 | 25.5 [25.3, 25.7] | 25.5 [25.4, 25.8] | **21.0 [20.8, 21.0]** | 25.5 [25.5, 25.5] |
| 620.85.02 | mini-B | 19.7 | 64.4 | 64.3 | **48.4** | 64.4 |
| 620.85.02 | mini-h2048 | 19.5 | 45.1 | 45.1 | **41.2** | 45.9 |
| 620.85.02 | resnet50 | 11.2 | 25.9 | 25.5 | **21.1** | 25.4 |

- All 84 `on` runs report `driver_tested`, all 84 `newer` runs `driver_too_new`. Cuts per run: 51 (mini-B, mini-h2048) and 5 (resnet50) with `on`, 0 with the others.
  0 refused, 0 fallbacks, 0 failed loads, 0 non-zero exits.
- mini-h2048's run 3 is 3.65 s [3.63, 3.70] with `on`: ENDCOST does its part (4.77 s with the cut alone in part B4).
- Against native, tie-aware: 0 BAD in 112 mini-B runs (3 of them ties) and 112 mini-h2048 runs. resnet50 gives the same bytes in every turbo run, 1.0e-4 relative from native.

**No driver above the bound could be installed:** 620.85.02 was the newest in NVIDIA's download directory on 2026-12-23. "Off on a newer driver" is shown with the faked version only.

## 3. Programs the rule should not change

3 rounds each, driver 620.70.10.

| program | | native | off | on |
|---|---|---|---|---|
| Qwen3.5 4B, Ollama 0.40.21 (`ollama.jsonl`) | decode tok/s | 210.5, 214.0, 212.6 | 174.3, 177.8, 171.6 | 173.5, 178.4, 175.6 |
| | prefill tok/s | 5421, 5614, 5604 | 1255, 2677, 2808 | 1276, 2701, 2800 |
| resnet50, simulated `nvidia/h100-pcie`, sm_90 (`sm90.jsonl`) | run 1, s | 11.3 [11.2, 11.4] | 10.2 [10.2, 10.2] | 10.2 [10.2, 10.2] |
| | runs 2-3, s | 2.05 [2.02, 2.10] | 2.64 [2.61, 3.54] | 2.65 [2.60, 2.75] |

- Qwen3.5 4B gives native's text in all 9 runs. **It has nothing to cut:** the CUDA 13 library Ollama loads here holds PTX only, and none of the 153 sm_120a cubins of its CUDA 12 library
  can be cut (module variables, or a single kernel). Its runner is killed at the end and prints no summary, so the `rule=` line was not seen there.
- resnet50 on sm_90 reports `older_card` in all 9 runs, with the same 3 cuts and the same launch counts on and off.
- **One of the 9 sm_90 runs with the switch off gave other output bytes** (round 3, run 2: hash 8a1dc47c, the other 17 turbo runs 9aed5fad). In that run the cost rule kept 321 of 546 library
  calls on the host, in the others none, and it took 3.54 s. The switch was off, so it is not this patch's; its distance from native was not measured.

## 4. Proofs

On the rig, driver 620.85.02. "Rule on" is `VGPU_HOST_GPU_CUTVER=1` with the driver named as 620.85.02, because the stand-in's library has no version. r36-pr2 moved during this part, so each
merge was proved again against that r36-pr2. "Name in the list" is the same tree with `VGPU_HOST_GPU_CUTVER` added to 0090's list and to its unit test.

| tree | base | unit: unset, rule on | stand-in: unset, rule on | 140 files: unset, `DEFAULTS=0`, rule on |
|---|---|---|---|---|
| dac8b15ef | 33e889e14 | 184 of 184, **182 of 184** | 18 ok, 18 ok | 0, 0, 0 different |
| 06674e2e3 | b254f3675 | 186 of 186, 186 of 186 | 19 ok, 19 ok | 0, 0, 0 different |
| 06674e2e3, name in the list | - | 186 of 186, 186 of 186 | 19 ok, 19 ok | not run |
| **69fe501f7 (final code)** | b11b5c918 | 188 of 188, 188 of 188 | 19 ok, 19 ok | 0, 0, 0 different |

- The two failures were this part's own ctest variants (`_unknown`, `_defaults0`): they took the switch and the driver from the environment the proof itself had set. They now unset them.
- `apply.sh`, `check.sh` (615 files) and `turbo-lint.sh` pass on the final tree.

**With the name in the list and nothing set in the environment** (merge d2c82b1f5, 1 round, `default-list.jsonl`), seconds over 7 runs:

| program | native | list as it is | name in the list | name in the list, `DEFAULTS=0` |
|---|---|---|---|---|
| mini-B | 78.0 | 63.9 | **48.5** | 131.1 |
| mini-h2048 | 75.9 | 45.6 | **40.8** | 673.6 |
| resnet50 | 23.5 | 25.7 | **21.1** | 36.3 |

- Tokens pass against native, 0 BAD, and resnet50 has the same bytes with the name and without.
- `DEFAULTS=0` printed no `host_gpu_cutver:` line and made no cut. Its slow second run (mini-h2048 634 s) was there before this part: part N saw 654 s (`turbo/docs/cut120-r36.md`).

On the final code (1 round, `final-tree.jsonl`): mini-B 65.0 -> 52.8 s, mini-h2048 46.9 -> 41.2 s.

## 5. TORCHFIRST on this card

Asked for by main: part L5's `VGPU_HOST_GPU_TORCHFIRST` (0176, off by default) with an older card simulated on this one. Runs 1-4 from empty caches, `torchfirst.jsonl`, driver 620.85.02.
Whole-run seconds added over runs 1-4, medians; 2 series, T4 one.

| simulated card | CUTVER | program | unset | TORCHFIRST=1 | went back to a cold run |
|---|---|---|---|---|---|
| a10g | unset | mini-B | 47.7 | 61.1 | 2 of 2 |
| a10g | unset | mini-h2048 | 33.9 | 48.1 | 2 of 2 |
| a10g | unset | resnet18 | 20.3 | 20.0 | did not act |
| t4 | unset | mini-B | 50.8 | 63.3 | 1 of 1 |
| t4 | unset | mini-h2048 | 35.1 | 49.2 | 1 of 1 |
| t4 | unset | resnet18 | 20.1 | 20.3 | did not act |
| rtx-pro-6000-server | unset | mini-B | 47.0 | 68.4 | no |
| rtx-pro-6000-server | unset | mini-h2048 | 34.1 | 64.7 | no |
| rtx-pro-6000-server | unset | resnet18 | 20.3 | 20.2 | did not act |
| rtx-pro-6000-server | **1** | mini-B | 37.7 | **34.9** | no |
| rtx-pro-6000-server | **1** | mini-h2048 | 30.0 | 30.4 | no |

- **An older card simulated here loses 12-14 s.** Two kernels are refused for ENDCOLLECTIVE (5,724 launches in mini-B's run 1, 3,267 in mini-h2048's, on a10g). The going-back rule fired after
  65-71 changes of side, when 23-24 GiB had come back from the card.
- **On sm_120 the loss of 21-31 s is gone with CUTVER on.** Without it each of the first three runs takes about 20 s.
- 0 failed launches, 0 failed module loads, 0 non-zero exits. Tokens pass the tie-aware check in all 112 mini runs (4 through a tie), and resnet18 is within 3.5e-4 of native.

## 6. Not tested

- A real driver above the bound, drivers below 580.196.11, and the rule on the drivers part B4 tested other than 620.70.10 and 620.85.02.
- Other sm_100+ cards, other torch versions, and cuttable cubins of other libraries or of user programs. A cut that crashes the driver is still not caught.
- WSL and the cuda-compat packages: the first is covered by the unit test only, the second by reasoning only.
- ENDCOST without the cut on a slower card, several cards, large models.
