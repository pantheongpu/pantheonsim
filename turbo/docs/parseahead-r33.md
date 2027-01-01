# Round 33 part B: the simulator's front end for card-run kernels (patch 0122, `VGPU_HOST_GPU_PARSEAHEAD`)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r33-parseahead`, off origin/main 1683816d. This was item 2 of turbo/docs/prefill-r31.md's fix list: the parse ahead, or skipping
`analyze_registers` for kernels the card runs. Scripts: `scripts/r33-parseahead/` (`sync.sh`, `step0.sh`, `decide.sh`, `ab.sh`, `table.py`,
`post.sh`). Data: `docs/parseahead-r33-data/`.

Rig: g7e.4xlarge eu-north-1 (i-0xxxxxxxxxxxxxxxx). RTX PRO 6000 Blackwell Server (sm_120), 16 vCPU, 124 GiB, driver 620.70.10, CUDA 13.0.
Ollama 0.40.21 with `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`, simulated `nvidia/rtx-pro-6000-server`. Builds (all `scripts/r29-ergo2/build.sh`):
- `base` = 1683816d;
- `pa` = 598e2c4e (base + the timers only);
- `pa2` = 3d9e65ad (the A/B build: `_POOL` on with the switch);
- `pa3` = 6be5258c (the branch head differs from it only in a comment and the docs) (the final tree: `_POOL` only by name, and drained at exit). PICK's code is the same in pa2 and pa3.

## Step 0

On base: unit lists 125/125 (turbo) and 11/11 (host_gpu); all ten stand-in suites PASS (`CHECKS base: PASS`).

## The decides measurement (timers, before building anything else)

`decide.sh` on build `pa`. `VGPU_HOST_GPU_PARSEAHEAD_STATS=1` times each part of the front end (wall time, outermost call, any thread) and
prints it at exit. Each run is a fresh server with `ROUTE_DIR=off` (no LOAD record), the 0090 defaults, the requests 66a, 66b, 483a and 1899a.
Medians of 3 runs, seconds over the whole run:

| model | extract_registered_ptx | Device::load_module | lazy_function parse (kernels) | analyze_registers | check_launch |
|---|---:|---:|---:|---:|---:|
| llama3.1:8b | 0.705 (14 modules) | 0.156 | 0.493 (36) | 0.162 | 0.108 |
| qwen3.5:4b | 0.864 (23 modules) | 0.221 | 0.640 (63) | 0.173 | 0.099 |

With 0120 on (`WMAPSCAN=1`) the parts are the same within noise. llama's 14 lazy modules hold 1,594 kernels, and the run uses 36.

What this decided:
- **Skipping `analyze_registers` is worth at most ~0.17 s a run, and it is read on the card path.** Turbo's `check_launch` refuses, before the
  card is asked, any launch the simulated profile refuses ("too many resources"), and that check is the register estimate. Skipping it would
  change which launches are refused. Not built.
- **The largest part is `extract_registered_ptx`, not the parse.** Each fatbin of Ollama's `libggml-cuda.so` (153 of them) carries 12
  zstd-compressed PTX images: sm_75, 80, 86, 87, 89, 90, 90a, 100, 103, 110, 120a, 121, each 0.1-5 MB. To pick the one it runs, the simulator
  decompressed all twelve (`extract_ptx`, then `pick_ptx`). PARSE1's hand-over from LOADALL's workers almost never lands: the workers keep every
  image that runs on the card's architecture for all 153 fatbins, its 1 GiB store pushes the oldest out, and `host_gpu_parse1:` shows `taken=2`.
- The parse is the second part. Every kernel's parse also parses the module's declarations (about 100 KB of text a kernel).

## The change (off unless `VGPU_HOST_GPU_PARSEAHEAD=1`, read through r28_env)

**`_PICK` (on with the switch unless `VGPU_HOST_GPU_PARSEAHEAD_PICK=0`).** In turbo mode, `extract_registered_ptx` calls
`extract_ptx_picked` (`nvidia/src/fatbin.cpp`):
- It walks the entry headers and decompresses the first 16 KiB of each PTX image (zstd's streaming API), enough for the `.target` line.
- It runs `pick_ptx` on those prefixes and decompresses only the picked image.
- The picked image is byte for byte what `pick_ptx(extract_ptx(fatbin))` gives. `pick_ptx` reads only the first `.target` line and the header's
  architecture. The prefix is used only when that line ends inside it, or when the prefix is the whole image.
- It declines, and the old way runs, for anything else: an LZ4 image, a `.target` past the prefix, no PTX, no streaming API in libzstd, or a
  header it does not trust.
- Nothing is kept for the card's fill (`parse1_keep_ptx`). LOAD/LOADALL's workers have made it ahead, or the fill decompresses for itself.
- One difference from the old way: a corrupt image the pick does not choose is no longer decompressed, so it no longer fails the registration.

**`_POOL` (only with `VGPU_HOST_GPU_PARSEAHEAD_POOL=1` as well; not recommended, see the A/B).** When a lazily parsed module is loaded in turbo
mode, each of its kernels is offered to worker threads:
- `_THREADS` sets the count (default: half the cores, at most 4). `_MIB` sets a source budget (default 256 MiB).
- A worker parses the same text `lazy_function` would parse (`lazy_want` and `lazy_source`, shared templates) and makes its register estimate.
  That estimate is the value `kernel_resources` memoizes on the kernel, from the same function of the same kernel.
- `lazy_function` takes a finished parse, waits for one a worker has in hand, and parses a queued one itself.
- A worker never takes the module's lock. The results sit under their own mutex.
- A forked copy (the sampled launches) has no workers. There, the lookup is skipped and nothing is submitted.
- At exit, the queue is dropped and the job in hand is waited for. This needs an exit handler registered after every job: see "Correctness".

**`VGPU_HOST_GPU_PARSEAHEAD_STATS=1`** prints `host_gpu_parseahead:` (the timers above) with the switch off, plus `host_gpu_parseahead_pool:`
when the switch is on. `=2` adds one `r33pa_ev` line per extract, load and parse call, stamped on CLOCK_MONOTONIC, which places each call in
the request it fell in.

Files:
- `turbo/patches/0122-parseahead.patch`: hooks in `src/runtime/runtime.cpp`, `src/exec/interpreter.cpp`, `nvidia/src/runtime_api.cpp`,
  `nvidia/src/fatbin.cpp/.hpp`, `src/runtime/host_gpu.cpp`, `CMakeLists.txt`.
- New overlay file: `turbo/files/include/vgpu/host_gpu_r33_parseahead.hpp`.
- Unit tests `test_turbo_parseahead_r33` and `test_turbo_pick_r33`, wired in turbo.yml.

## A/B (`ab.sh`, build pa2)

Each run is a fresh server with `ROUTE_DIR=off` (no LOAD record, a first run), the model loaded, then 66a, 66b, 483a and 1899a with 32 new
tokens each, greedy. 7 alternating rounds, order rotated and reversed each round. Rounds 0-1 are warm-up, and the table keeps 5. Variants:
- `off` and `off2`: the 0090 defaults (the A/A pair);
- `pick`: `PARSEAHEAD=1` with `_POOL=0` (= pa3's `PARSEAHEAD=1`);
- `all`: `PARSEAHEAD=1` with the workers (= pa3's `_POOL=1`);
- `d0`: `VGPU_HOST_GPU_DEFAULTS=0`, the control;
- `wm*`: the same rows with 0120 on (`WMAPSCAN=1`).

Prefill is in tok/s (Ollama's prompt_eval). Each cell is the median [min, max] of the 5 kept runs. "front end in 66a" is extract, load and parse
seconds whose calls started inside the first request. Peak RSS is the runner's VmHWM, sampled every 0.5 s.

### llama3.1:8b

| variant | 66a | 66b | 483a | 1899a | whole s | extract s | load s | parse s | regs s | front end in 66a s | peak RSS MiB | text = native | kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| all | 148 [137, 149] | 396 [382, 397] | 1507 [1332, 1978] | 4752 [4675, 5004] | 7.171 [7.112, 7.498] | 0.033 [0.029, 0.037] | 0.214 [0.162, 0.220] | 0.512 [0.456, 0.519] | 0.177 [0.147, 0.203] | 0.263 [0.254, 0.287] | 15192 [14899, 16086] | yes | 5 |
| d0 | 41.9 [41.5, 42.0] | 389 [387, 397] | 1364 [1315, 1399] | 5033 [4985, 5087] | 9.734 [9.521, 9.779] | 0.483 [0.477, 0.489] | 0.149 [0.149, 0.151] | 0.503 [0.500, 0.508] | 0.153 [0.151, 0.158] | 0.434 [0.431, 0.441] | 9453 [9453, 9453] | yes | 5 |
| native | 503 [499, 504] | 5919 [5902, 5936] | 12679 [12661, 12725] | 13618 [13607, 13628] | 5.428 [5.279, 5.472] | - | - | - | - | - | 5108 [5108, 5108] | - | 5 |
| off | 94.3 [92.6, 99.2] | 396 [375, 403] | 1336 [1324, 1378] | 5069 [5032, 5117] | 7.727 [7.582, 8.018] | 0.675 [0.579, 0.691] | 0.152 [0.150, 0.160] | 0.506 [0.499, 0.516] | 0.164 [0.159, 0.180] | 0.553 [0.519, 0.562] | 15493 [14883, 16102] | yes | 5 |
| off2 | 94.3 [90.6, 96.9] | 398 [396, 406] | 1349 [1325, 1449] | 5068 [5033, 5107] | 7.633 [7.613, 7.982] | 0.663 [0.593, 0.761] | 0.152 [0.151, 0.161] | 0.500 [0.498, 0.508] | 0.162 [0.156, 0.175] | 0.552 [0.536, 0.571] | 15015 [14901, 16023] | yes | 5 |
| pick | 146 [142, 154] | 387 [384, 400] | 1364 [1318, 1366] | 5055 [4965, 5135] | 7.125 [7.098, 7.226] | 0.033 [0.031, 0.035] | 0.182 [0.167, 0.207] | 0.530 [0.516, 0.558] | 0.183 [0.170, 0.194] | 0.278 [0.263, 0.287] | 15165 [14795, 15556] | yes | 5 |
| wm | 95.7 [94.4, 97.7] | 477 [461, 484] | 1435 [1409, 1501] | 6607 [6594, 6638] | 7.469 [7.221, 7.618] | 0.686 [0.599, 0.761] | 0.155 [0.151, 0.163] | 0.503 [0.498, 0.521] | 0.169 [0.159, 0.182] | 0.557 [0.542, 0.574] | 15236 [14782, 15494] | yes | 5 |
| wmall | 156 [145, 166] | 469 [461, 472] | 1644 [1594, 1675] | 6308 [6284, 6522] | 6.870 [6.769, 6.953] | 0.031 [0.029, 0.037] | 0.217 [0.192, 0.229] | 0.504 [0.488, 0.519] | 0.175 [0.169, 0.193] | 0.269 [0.241, 0.284] | 15114 [14782, 15170] | yes | 5 |
| wmpick | 158 [153, 161] | 481 [474, 484] | 1448 [1429, 1467] | 6626 [6594, 6636] | 6.919 [6.834, 7.300] | 0.034 [0.030, 0.038] | 0.194 [0.164, 0.203] | 0.534 [0.522, 0.546] | 0.181 [0.178, 0.193] | 0.267 [0.261, 0.278] | 15113 [14781, 16259] | yes | 5 |

### qwen3.5:4b

| variant | 66a | 66b | 483a | 1899a | whole s | extract s | load s | parse s | regs s | front end in 66a s | peak RSS MiB | text = native | kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| all | 98.4 [96.5, 99.0] | 412 [409, 417] | 964 [919, 1007] | 3720 [3528, 3760] | 7.293 [7.153, 7.552] | 0.049 [0.049, 0.049] | 0.266 [0.266, 0.266] | 0.592 [0.592, 0.592] | 0.183 [0.183, 0.183] | 0.374 [0.364, 0.381] | 14444 [14275, 14493] | yes | 5 |
| d0 | 27.0 [26.1, 27.1] | 418 [412, 420] | 920 [910, 939] | 3543 [3487, 3616] | 11.9 [11.8, 12.0] | 0.614 [0.612, 0.618] | 0.205 [0.204, 0.210] | 0.630 [0.626, 0.670] | 0.159 [0.151, 0.167] | 0.685 [0.680, 0.703] | 6154 [6144, 6158] | yes | 5 |
| native | 331 [329, 333] | 2103 [2082, 2108] | 9073 [8973, 9125] | 12979 [12967, 13016] | 5.725 [5.659, 5.770] | - | - | - | - | - | 2964 [2964, 2964] | - | 5 |
| off | 64.3 [61.3, 65.3] | 430 [416, 433] | 963 [936, 967] | 3850 [3777, 3890] | 7.938 [7.783, 8.235] | 0.793 [0.774, 0.981] | 0.229 [0.211, 0.234] | 0.651 [0.643, 0.662] | 0.176 [0.165, 0.186] | 0.790 [0.788, 0.871] | 12356 [12179, 12430] | yes | 5 |
| off2 | 64.0 [60.6, 65.3] | 426 [421, 433] | 956 [939, 976] | 3861 [3768, 3884] | 7.864 [7.792, 7.956] | 0.810 [0.687, 0.846] | 0.216 [0.211, 0.223] | 0.652 [0.645, 0.659] | 0.176 [0.158, 0.189] | 0.809 [0.782, 0.848] | 12167 [12031, 12242] | yes | 5 |
| pick | 95.4 [93.3, 97.0] | 433 [418, 434] | 969 [963, 970] | 3874 [3812, 3887] | 7.261 [7.164, 7.601] | 0.049 [0.044, 0.053] | 0.243 [0.227, 0.259] | 0.685 [0.667, 0.687] | 0.181 [0.178, 0.191] | 0.426 [0.422, 0.431] | 11708 [11688, 11830] | yes | 5 |
| wm | 66.2 [61.5, 66.3] | 526 [516, 534] | 1006 [994, 1019] | 4591 [4582, 4606] | 7.728 [7.642, 8.050] | 0.825 [0.768, 0.961] | 0.217 [0.213, 0.238] | 0.648 [0.642, 0.657] | 0.179 [0.160, 0.193] | 0.797 [0.774, 0.850] | 12188 [12070, 12413] | yes | 5 |
| wmall | 101 [100, 110] | 493 [487, 503] | 1016 [988, 1036] | 4403 [4259, 4517] | 7.126 [7.065, 7.287] | 0.045 [0.044, 0.046] | 0.247 [0.247, 0.247] | 0.580 [0.571, 0.589] | 0.168 [0.153, 0.183] | 0.378 [0.361, 0.384] | 14530 [14416, 14574] | yes | 5 |
| wmpick | 98.3 [97.3, 99.8] | 528 [513, 530] | 1007 [977, 1018] | 4575 [4552, 4618] | 7.133 [7.025, 7.406] | 0.043 [0.040, 0.047] | 0.237 [0.223, 0.258] | 0.687 [0.660, 0.692] | 0.183 [0.177, 0.191] | 0.428 [0.418, 0.432] | 11829 [11660, 11924] | yes | 5 |

qwen's `all` and `wmall` front-end columns come from the 1 and 2 kept runs that printed their summary (the exit fault, below); their prefill columns are from every kept run.

Verify: every row (native, every variant, both models, all 7 rounds) gave one text per request, and it is native's text on all four requests.
The A/A pair (off, off2) differs by at most 1% on any prefill median.

Reading the table:
- **pick: the first request's prefill is +55% on llama (94.3 to 146 tok/s) and +48% on qwen (64.3 to 95.4).**
  - With 0120: +65% (95.7 to 158) and +48% (66.2 to 98.3).
  - extract falls from 0.68 to 0.033 s (llama) and from 0.79 to 0.049 s (qwen).
  - The front-end seconds inside 66a halve: 0.553 to 0.278 s (llama) and 0.790 to 0.426 s (qwen).
  - The whole run is 0.6 s shorter on both models.
  - The later requests move within the A/A spread. llama's 66b under pick is 387 against 396/398. Its range [384, 400] overlaps off's
    [375, 403], and with 0120 it is +0.8%.
  - qwen's peak RSS is 0.6 GB lower (the copies kept for the card's fill are gone).
- **The workers (`all`) do not pay.**
  - They take only 8-10 of llama's 36 kernels (`taken=8 self=28`). The queue is in the module's order, and the kernels a request wants are
    anywhere in it.
  - They burn 16.5 CPU-s (llama) and 19.6 CPU-s (qwen) over 1,594 and 1,952 kernels, and their 4 threads are still parsing during the long
    prompts. 1899a is 6.3% slower on llama (5069 to 4752), 3.4% on qwen, and 4.1-4.5% with 0120.
  - qwen's peak RSS is +2 GB.
  - On pa2, qwen's runner faulted at exit (SIGSEGV or GPF in the shim, workers still parsing; 11 in dmesg) in 6 of 7 `all` runs and 5 of 7 `wmall` runs. The timed
    requests had all ended, and their text is native's, but the summary was lost. Fixed in pa3 (see "Correctness").
  - To pay, the workers would need the kernels in the order the program uses them: a record of the used kernels per program, as LOAD keeps
    for modules. Not built.

## Correctness

- `test_turbo_pick_r33`, two cases:
  - On 60 random fatbins (1-8 images of plain, `a` and `f` targets, zstd and stored, some longer than the prefix, some with long comment
    headers) and 12 device architectures, the picked image is `pick_ptx(extract_ptx(...))`'s, byte for byte, and none is declined.
  - It declines a `.target` past 16 KiB, LZ4, an ELF-only fatbin, junk and null. A short image held whole loses its trailing NULs as
    extract_ptx's does.
- `test_turbo_parseahead_r33`, three cases:
  - The switch (r28_env, `DEFAULTS=0`), the thread and budget parsing.
  - A lazy module whose kernels were all parsed by workers. It has the module's global, a device function and its address, and a kernel the
    simulator cannot parse (still `UnsupportedPtx` at lookup). The register estimate equals `analyze_registers` of the kernel. `kernel_resources`
    at 32, 256 and 1024 threads equals a whole parse's. The kernels run and give the right values.
  - 20 rounds of lookups racing the workers.
- Exit: on pa2, qwen's `all` runs ended in SIGSEGV/GPF in the shim at exit. Workers were still parsing while exit destroyed function-local
  statics that the parser makes the first time it meets an instruction, on a worker, after the one exit handler that drained the pool. In pa3, each job
  registers the drain as an exit handler when it ends, so the last one (run first) waits for the job in hand before those statics go.
  On pa3, 8 more qwen runs with the workers (`all` and `wmall`, 4 each, `poolexit/`, while the checks ran, so their timings are not compared):
  every one printed its summary, no fault was added to dmesg (11 before and after), and the drain dropped 34-96 queued kernels at exit.

## Proofs (build pa3)

- Unit lists with `VGPU_HOST_GPU_PARSEAHEAD=1` exported: turbo 127/127 (125 + the two new tests), host_gpu 11/11. All ten stand-in suites
  PASS (`CHECKS pa3: PASS`, `checks_on.out`). The new tests also passed on pa2 (3/3 and 2/2).
- 140-file same-bits proof, base against pa3, each program in simple and turbo mode (`prove.txt`): switch unset, `=1`, and `=1` with `_POOL=1`.
  All three: `files=140 different=0`, no non-zero exit codes.
- `turbo/tools/check.sh`: the layer reproduces public resolved (615 files). `apply.sh`'s tree is the tree the patch was made from.

## Recommendation

- **Make `VGPU_HOST_GPU_PARSEAHEAD` a 0090 default.** With `_POOL` off unless named, the switch is the picked-image extract. It gives the first
  request +48-65% prefill and the whole run -0.6 s. No text changes, and no row is worse beyond the A/A spread. Folding it in needs one line
  in 0090's list and a case in test_turbo_defaults_r28. It is not done here (new switches stay off this round).
- Leave `_POOL` off.

## Not done

- gemma4:e4b, gpt-oss:20b, warm prefill (thin_oll), runs with a route directory (LOAD's record present), the A10G.
- Skipping `analyze_registers` (see the decides measurement: small, and read by the card path's checks).
- A record of used kernels to order the workers.
- The parse itself: each kernel's parse re-parses its module's ~100 KB of declarations (0.5-0.65 s a run). Caching the parsed
  declarations would need the parser to take them as a starting point. Not attempted.
- The card's own fill (LOADALL's workers, `worker_s` 16 s) still decompresses every image of every fatbin. It is off the launching
  thread, but it is CPU spent while the model loads.
