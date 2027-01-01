# Ergo proxy on a real card: NVIDIA L40S, simple vs turbo (round 11)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Repeats the round-9 proxy tables (`turbo/docs/ergo-proxy.md`) on a rig that has a real NVIDIA card, so turbo sends kernels to it
(`docs/modes.md`). **The proxies are not Ergo.** Raw data: `docs/ergo-proxy-l40s-data/`. Scripts: `scripts/ergo-proxy/`
(`run_mini_ergo_card.sh` is new; `ollama_bench.py` and `mini_ergo.py` are the round-9 ones, unchanged).

## Setup

| | |
| --- | --- |
| Rig | AWS g6e.4xlarge (us-east-1), 16 vCPU, 124 GB RAM, Deep Learning base AMI, Ubuntu 24.04 |
| Card | `nvidia-smi`: **NVIDIA L40S**, 46068 MiB, driver 620.70.06 (sm_89) |
| Build | this branch (`r9-ergo-proxy` tree, `engine/` untouched), built on the rig with nvcc 13.5, gcc 13.3, `-DVGPU_LTO=OFF`. The `vgpucupti` and `vgpunccl` shims did not build (no `cupti.h`; nccl error); neither is used here |
| License | test key, `--machines any` (round-11 rig only) |
| Ollama | v0.21.0, `granite3.1-moe:1b` and `smollm2:135m`, simulated profile `nvidia/a10g`, same prompts and options as round 9 |
| PyTorch | 2.14.1+cu130, simulated profile `nvidia/rtx5090`, as round 9 |
| Runs | 5 alternating simple/turbo runs per cell, medians (range); threads at the default (16) |

## Did turbo use the card?

Measured with `VGPU_HOST_GPU_LOG=1` (single runs, `logs-counters/`, `logs-big/`) and an `nvidia-smi` poll.

| Workload | Launches on the card | In the simulator | Notes |
| --- | --- | --- | --- |
| mini-Ergo A | 107 | 11,142 (10,845 too small, 211 unsupported launch shapes) | 326 MiB to the card, 322 back; sim 0.87 s vs card 0.20 s in the engine's own tally |
| mini-Ergo B | 119 | 17,319 (16,951 too small, 282 unsupported shapes) | 1,433 MiB to the card |
| mini-Ergo large (below) | 95 | 6,631 | 12,753 MiB to the card |
| Ollama smollm2 / granite | **0** | **all** (2,553 logged "stays in the simulator" for smollm2) | reason on every line: "virtual memory mappings (cuMemMap) hold device memory the card copy would lack". `nvidia-smi` showed 434 MiB (driver context) and 0 % utilisation for the whole turbo run; the card ran no Ollama kernel. The runner is killed by the harness, so no end-of-run summary was printed; the count comes from the per-kernel lines |

So for PyTorch turbo did use the card, for a small share of launches (about 1 % by count: the rest are below the size rule), and
for Ollama it did not at all.

## 1. Ollama (tokens/s, medians, range in brackets)

| Model | | simple | turbo | turbo / simple |
| --- | --- | --- | --- | --- |
| granite3.1-moe:1b | prefill (244 tokens) | 8.14 (8.09 to 8.22) | 8.39 (8.26 to 8.46) | 1.03 |
| granite3.1-moe:1b | decode (16 tokens) | 0.367 (0.363 to 0.376) | 0.373 (0.362 to 0.377) | 1.02 |
| smollm2:135m | prefill (181 tokens) | 32.5 (27.3 to 32.6) | 50.2 (46.9 to 50.9) | 1.54 |
| smollm2:135m | decode (2 tokens) | 1.47 (1.36 to 1.49) | 1.48 (1.36 to 1.48) | 1.00 |

Both models fully offloaded (`size == size_vram`). The text was identical in all 20 runs ("Once upon a time, in the vast and mystical
realm of Eldoria"; "Once"). These numbers equal round 9's CPU-only host within noise (granite prefill 8.2 vs 8.1, smollm2 prefill 1.5x), as
expected because no kernel went to the card: the smollm2 prefill gain is turbo's CPU path, not the L40S.

## 2. mini-Ergo (decode tokens/s, medians, range)

| | Config A (512 / 8 layers, 16 experts top-8) | Config B (1024 / 12 layers, 16 experts top-8) |
| --- | --- | --- |
| simple | 8.16 (8.13 to 8.23) | 2.91 (2.88 to 2.91) |
| turbo (card) | 5.52 (5.48 to 5.75) | 1.91 (1.90 to 1.93) |
| turbo / simple | **0.68** | **0.66** |
| generated ids | identical | identical |
| sha of ids + final logits | simple `f16a3445...`, turbo `95b96981...` (differ) | simple `a9301eaf...`, turbo `8a9e3174...` (differ) |

Turbo is **slower** with the card here. First-pass prefill (not a result, includes start-up) went from 0.95 s to 2.5 s for A and from 2.2 s
to 4.1 s for B: a start-up cost of the real driver and card (the docs say 0.2 to 0.5 s per process; this is larger), and in decode every
kernel that does run on the card pays a transfer (326 MiB each way for A). The remaining kernels stay in the simulator, whose CPU-native
path in turbo has no gain on the CPU-only rig either (round 9: 1.04). Decode is dominated by thousands of tiny launches (a Python loop over
experts), which the size rule keeps in the simulator. Note: the CPU here (16 vCPU) differs from round 9's c7i.4xlarge, so the simple
column is not compared across rigs. The cause given for the slowdown is read from the counters above, not profiled further.

Tensor sums differ in turbo (logit hashes differ), as `docs/modes.md` says.

## 3. Larger mini-Ergo that fits the card

`hidden 4096, 4 layers (3 MoE after the dense first block), 64 experts top-8, expert ff 1024, 32 q / 8 kv heads of 128, bf16, prompt 64, 4 new
tokens`. Single measurement per cell (two simple runs, one turbo at the default 2048 MiB card-memory limit, one with
`VGPU_HOST_GPU_MAX_MIB=40000`), not five.

| | prefill tok/s | decode tok/s | ids |
| --- | --- | --- | --- |
| simple (2 runs) | 24.9, 25.2 | 1.81, 1.82 | `[951, 1134, 632, 1422]` |
| turbo | 8.64 | 1.14 | same ids, same hash `4e801038...` as simple |
| turbo, `MAX_MIB=40000` | 8.55 | 1.13 | same |

Turbo is again slower (0.63x decode) and the memory limit changed nothing: 95 launches ran on the card either way, 12.7 GB moved to it. The
logits hash is equal to simple's in this bf16 run. The Python loop's GEMMs go to cuBLAS, which the simulator computes on the host ("cuBLAS
handle created (host-computed)" in the log, `nvidia/docs/cublas.md`), so the card never sees the expert matrix multiplies; that is the
likely reason the card does not help, not tested by removing cuBLAS.

## Limits

* Four decode tokens in the large run and 8 in A/B: short, rates include fixed per-launch costs. One run for counters and for the large config.
* Ollama on turbo did not exercise the card (cuMemMap). The L40S was only used by the PyTorch proxy.
* Simulated profiles were `a10g` and `rtx5090`, not `l40s`; the card ran the simulator's sm_86 cubin ("card image sm_86 cubin" in the log), not an sm_89 build.
* No exact-mode (`VGPU_HOST_GPU=exact`) runs, no `--profile`, no `VGPU_THREADS=1`.
* Extrapolation to the real Ergo from `turbo/docs/ergo-proxy.md` still applies; nothing here makes turbo faster on an MoE decode proxy.
