# Ergo proxy on a real A10G: simple vs turbo (round 11)

Repeats the round-9 proxy tables (`turbo/docs/ergo-proxy.md`) on a machine with a real NVIDIA card, where turbo sends kernels to the card
(`docs/modes.md`, `turbo/docs/turbo-card-run.md`). **The proxies are not Ergo**; read `turbo/docs/ergo-proxy.md` for what they stand for and their limits.
Raw data: `docs/ergo-proxy-a10g-data/`. Scripts: `scripts/ergo-proxy/` (paths changed to `~/r11` and the simulated GPU `nvidia/a10g`).

## Setup

| | |
| --- | --- |
| Rig | AWS g5.4xlarge, us-west-2, 16 vCPU, 62 GB RAM, one NVIDIA A10G (sm_86, 23028 MiB), driver 620.70.06, Ubuntu 24.04 |
| Build | this repository at branch `r9-ergo-proxy` (8b432135, same engine as round 9), built natively on the rig: nvcc 13.2, gcc 13.3, `-DVGPU_LTO=OFF`, Release; `vgpu-enterprise` and the shims. The `vgpucupti` shim target failed to build (not needed here) |
| License | test key, `--machines any`, expires 2026-12-30 |
| Simulated GPU | `nvidia/a10g` for Ollama and PyTorch (the card's own architecture; round 9 used `nvidia/rtx5090` for PyTorch) |
| Ollama / PyTorch | v0.21.0 with simulator shims preloaded; torch 2.14.1+cu130 |
| Method | as round 9: 5 alternating simple/turbo runs, medians, threads at default, text greedy. Simple vs turbo, same machine, one process at a time |

## Did turbo use the card?

Yes for PyTorch; not confirmed for Ollama.

* A 2048x2048 fp16 matmul under `--mode turbo`: "3 launches ran on the card, 0 in the simulator", device name `NVIDIA A10G` (the card model).
* mini-Ergo A: **2792 launches on the card, 8457 in the simulator** (8273 too small for the card, 112 unsupported launch shapes); 310 MiB to the card, 509 MiB back; card time 0.48 s, simulator time 0.32 s. Config B: 8076 on the card, 9362 in the simulator; 1.5 GiB to the card, 3.3 GiB back. No kernel failed on the card.
  Files: `card-use-mini-A.txt`, `card-use-mini-B.txt`.
* Ollama: the runner is a child process and printed no `host_gpu` counters before it was ended (it is stopped by a signal, so its exit summary never prints). `nvidia-smi` during one request showed only the `ollama serve` process holding 250 MiB (0 % utilisation) in a 16 s window that probably covered model load only, so it is inconclusive. The only indication is that smollm2 prefill is 1.53x faster in turbo (below), the same size as on the CPU host in round 9 (1.47x), where no card existed; so that gain may come from the CPU-native arithmetic and not the card. **I did not show Ollama kernels running on the card.**

## 1. Ollama (median tokens/s, range in brackets, 5 alternating runs)

| Model | | simple | turbo | turbo / simple |
| --- | --- | --- | --- | --- |
| granite3.1-moe:1b | prefill (244 tokens) | 6.54 (6.39 to 6.82) | 6.77 (6.52 to 6.94) | 1.04 |
| granite3.1-moe:1b | decode (16 tokens) | 0.279 (0.268 to 0.290) | 0.278 (0.264 to 0.292) | 1.00 |
| smollm2:135m (control) | prefill (181 tokens) | 25.3 (25.3 to 25.5) | 38.7 (38.1 to 39.2) | 1.53 |
| smollm2:135m (control) | decode (2 tokens) | 1.150 (1.136 to 1.165) | 1.155 (1.139 to 1.177) | 1.00 |

Model load: granite 21.4 s simple, 21.9 s turbo; smollm2 4.4 s both. All layers offloaded to the simulated GPU in every run (`size == size_vram`).
Text: smollm2 "Once" in all 10 runs. granite: all 5 simple runs and 4 of 5 turbo runs gave "Once upon a time, in the vast and mystical realm of Eldoria"; turbo run 0 gave "In the vast expanse of the ancient world, there existed a realm". (In round 9 simple also varied against itself; here it did not.) The one turbo difference is consistent with turbo's allowed last-bit differences, but one sample does not show the cause.
This host is slower than the round-9 CPU host for granite (6.5 vs 8.2 prefill, 0.28 vs 0.35 decode): also 16 vCPUs but a different instance type than round 9 (c7i, Sapphire Rapids); I did not profile why.

## 2. mini-Ergo (decode tokens/s, 5 alternating runs)

Configs A and B as round 9 (A: hidden 512, 8 layers; B: hidden 1024, 12 layers, 16 q heads, expert ff 512, prompt 128), fp16, 8 new tokens.

| | Config A simple | Config A turbo | Config B simple | Config B turbo |
| --- | --- | --- | --- | --- |
| decode tokens/s | 8.19 (8.06 to 8.26) | 1.53 (1.49 to 1.54) | 2.75 (2.73 to 2.75) | 0.719 (0.718 to 0.723) |
| turbo / simple | | **0.19** | | **0.26** |
| prefill tokens/s (first pass, includes start-up) | 24.9 | 20.5 | 15.9 | 26.6 |
| generated ids | identical in both modes | | identical | |
| sha of ids + final logits | `2d39ef81...` | `f338eba7...` (differs) | `d5a3929...` | `a8646ff1...` (differs) |

**Turbo is 4 to 5 times slower in decode here, with the card in use.** Decode is a loop of thousands of tiny kernels (about 10,000 launches for config A), most of which the engine keeps in the simulator ("too small"); the ones that go to the card move data across the PCIe link (A: 310 MiB there, 509 MiB back for 8 tokens). I did not break the cost down further; the counters show only that each card launch carries copy cost and that the card computes for 0.48 s of the run. The generated ids are the same and the logits differ in the last bits, as `docs/modes.md` says. (Ids are degenerate with random weights, so the logits hash is the real check.)

## 3. Larger mini-Ergo (one run each, not 5)

hidden 4096, 4 layers, 32 q / 4 kv heads, head dim 128, 64 experts top-8, expert ff 512, dense ff 4096, vocab 4096, window 64, prompt 32, 4 new tokens, **bf16**. About 2.4 GB of expert weights. (Expert ff was kept at 512 so the weights stay near the 2048 MiB default card-memory cap of `VGPU_HOST_GPU_MAX_MIB`; this is not Ergo's expert size.) File: `mini-ergo-big.txt`.

| Mode | prefill tokens/s | decode tokens/s | launches on card / simulator | data to / from card |
| --- | --- | --- | --- | --- |
| simple | 2.23 | 1.88 | n/a | n/a |
| turbo (default) | 6.38 | 0.62 | 2003 / 4471 | 5.7 GiB / 7.8 GiB |
| turbo, `VGPU_HOST_GPU_MAX_MIB=16384` | 6.38 | 0.62 | 2003 / 4471 (same) | same |

Prefill is 2.9x faster in turbo, decode 3.0x slower. Ids are the same in all three; the logits hash differs in turbo (`6348327d...` vs `16a47a88...`, both turbo runs equal). Raising the card-memory cap changed nothing here. Single runs: no spread is known.

## What this does and does not say

* On this rig the card helps the first, larger pass (prefill-like work: mini-Ergo B prefill 1.7x, large config 2.9x, smollm2 prefill 1.5x) and hurts token-by-token decode of small kernels (0.19x to 0.33x). Granite (Ollama) is unchanged in both phases.
* Not shown: that Ollama's kernels reach the card; a decode speed-up from the card for any proxy; anything for the real Ergo (55B active, MXFP4, 256 experts). Round 9's extrapolation (about 400 s per token in the simulator) does not use this data and is not improved by it.
* Single rig, one A10G, 5 runs per cell except section 3 (1 run). Ranges, not confidence intervals. Rig is idle apart from the run; no pinning.

Follow-up (round 12): `turbo/docs/ergo-proxy-offload.md` finds the cause of the decode slowdown (the per-launch bookkeeping of the card's memory, not the copies) and fixes it with an offload policy; decode is then no slower than simple mode on every proxy.
