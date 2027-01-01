# Round 31 part D: Ollama prefill on the RTX PRO 6000. Profile only (no patch 0115)

Branch `r31-prefill`, off `origin/r30-extras` 1f1c4f4e. **No code change.** Main cut the part short because credits were low: the
profile only, on qwen3.5:4b and llama3.1:8b under the round 30 defaults, and a ranked fix list. Scripts: `scripts/r31-prefill/`
(`sync.sh`, `prof31.sh`). Data: `docs/prefill-r31-data/`.

Rig: g7e.4xlarge eu-central-1 (i-0xxxxxxxxxxxxxxxx). RTX PRO 6000 Blackwell Server (sm_120), 16 vCPU, 124 GiB, driver 620.70.10,
CUDA 13.0. Ollama 0.40.21 with `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`, simulated `nvidia/rtx-pro-6000-server`. Build: `base` =
1f1c4f4e (`scripts/r29-ergo2/build.sh`).

## What ran

Every number here is **one run**. There are no medians, no A/A pair and no DEFAULTS=0 control: those were cut with the rest of the part.
- **Reference runs** (`ref/`, no perf). `pf28.py` with a fresh server and requests 66a, 66b, 483a, 1899a, 32 new tokens each.
  - `native`: the real card.
  - `dflt`: the 0090 defaults with `VGPU_HOST_GPU_ROUTE_DIR=off`, so there is no LOAD record (a first run).
- **Profiles** (`p0/`, `p2/`, `p3/`). `scripts/r30-ollbig/prof.sh ... first` with `dflt`, the same four requests. perf (999 Hz, dwarf)
  runs over request 0 (66a), 2 (483a) or 3 (1899a), read by `phases.py` and `layers.py`.
  - The perf recording did not attach on qwen3.5:4b in any of the three runs: no `.perf` file and no message. The qwen profiles are
    therefore missing; only the timings of those runs are in their json. The cause was not traced. So the profile below is llama3.1:8b's.

## Timings: prefill tok/s (one run each)

| model | row | 66a (first request) | 66b | 483a | 1899a | text = native |
|---|---|---:|---:|---:|---:|---|
| llama3.1:8b | native | 567 | 5847 | 12692 | 13863 | - |
| llama3.1:8b | dflt (ref) | 25.0 | 398 | 559 | 5179 | yes, all 4 |
| qwen3.5:4b | native | (1.2: cold driver cache, see below) | 2021 | (855: cold) | 12910 | - |
| qwen3.5:4b | dflt (ref) | 16.2 | 436 | 143 | 3858 | yes, all 4 |
| qwen3.5:4b | dflt (profile run p0, no perf attached) | 61.9 | 441 | 986 | 3959 | - |

Notes:
- qwen's native run was the first CUDA program on the fresh rig. The driver JIT-compiled ggml's PTX for sm_120 (66a: 55.5 s), so its
  66a and 483a numbers are not native's steady figures. The round 30 rig measured 336 and 8676 tok/s for them (turbo/docs/ollbig-r30.md).
- qwen's two dflt runs disagree a lot: 16.2 against 61.9 on 66a, and 143 against 986 on 483a. The ref run came right after the
  cold-cache native run. A shared-cache or router effect is possible, but with one run of each this is not settled.
- The 1899a row is the closest to native: llama is 2.7x off, qwen 3.3x. The first request is the furthest: llama is 23x off.

## Where the time goes: llama3.1:8b, dflt (busiest thread, ms)

| request | tokens | prefill wall | module | launch | copy_out | stack | program | driver |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 66a (first) | 65 | 710 | **545** | 82 | 15 | 49 | 16 | 0 |
| 483a | 459 | 348 | **165** | **152** | 17 | 1 | 8 | 1 |
| 1899a | 1767 | 348 | 1 | **277** | 51 (+51 "before") | 3 | 15 | 1 |

By layer (`*.layers`):
- **66a.** The 545 ms of `module` is the simulator's own front end on first use of each kernel:
  - `Device::load_module` 43 ms;
  - page faults in `parse1_keep_ptx` 29 ms and in zstd decompress 19 ms;
  - `analyze_registers` 30 ms;
  - PTX `lex`/`intern` (`lazy_function`);
  - `read_wmap` 27 ms.

  LOAD and LOADALL already did all the card-side text work ahead of time: `host_gpu_load: ahead=153 prepared=153 ... scans_ahead=14
  rewrites_ahead=14`, `worker_s=15.0`. `host_gpu_jit: ptx_loads=36 jit_s=3.06`: the driver spends 3.06 s JIT-compiling 36 PTX modules
  over the run. That was not split by request.
- **483a.** `module` 165 ms is the kernels a long batch uses for the first time (mmq). Of the stack, `analyze_registers` is 44 ms and
  `lex`/`intern` the rest. `launch` is 152 ms, and `read_wmap` is 25 ms of it.
- **1899a.** No front end is left. Of the 277 ms of `launch`, **`Runtime::Impl::read_wmap` is 100 ms**, gate reads and writes 72 ms,
  and `update_slot` 5 ms. copy_out is 51 ms before the prefill and 51 ms inside it.
- Router: `route2 plan=cold policy=default`, `route3 first_push_mib=5055.9`, `refused=0`, `refused_image=0`. Nothing was refused on
  the card. The card ran every kernel.

## Ranked fix list (not built)

1. **Parse ahead in the simulator's front end** (the largest item: 545 of 710 ms on the first request, 165 of 348 on 483a). On the LOADALL
   workers that already hold each fatbin, run `lazy_function`'s parse and `analyze_registers` for every kernel ahead of time. The launching
   thread then takes the result only when the text is the same byte for byte, under 0074's Store rule. A cheaper alternative: skip
   `analyze_registers` for kernels the card runs, since the card's own count is what matters there. This was turbo/docs/ollbig-r30.md s.9's
   "next step". It is not small: the parse would have to be made thread-safe, and kernels never used cost memory.
2. **`read_wmap` per launch** (100 ms of 277 ms on the 1899-token prefill, about 25 ms on every request). It walks an `_Rb_tree` of the
   write map on each launch. Caching it by the window's generation, or reading only the window the launch can touch, looks small. It still
   needs a careful look at what invalidates the map. This is the best candidate for a small patch 0115.
3. **Gate reads and writes and copy_out around long prompts** (72 + 102 ms at 1899a). These are what THIN/PASSTHRU leave under dflt
   (ALL is off).
4. **The driver's PTX JIT** (`jit_s=3.06`, 36 modules). Ollama 0.40 ships PTX for sm_120 only. Warming `CUDA_CACHE_PATH` is native's
   cost too, so it is not a gap to native once both caches are warm.

## Not done

- The qwen3.5:4b profile (perf did not attach), gemma4:e4b and gpt-oss:20b.
- Medians, A/A, DEFAULTS=0 control, warm-prefill rows.
- Any build, proof or test beyond the base build. Step 0's unit tests, stand-in suites and 140-file proof were not run.
