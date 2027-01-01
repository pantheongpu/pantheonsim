# Card run of the ported turbo (one A10G, 2026-11-18)

> Scope of this run: the first layer, which restored turbo and kept exact mode in `engine/` (tree `e41b1914`). The layer now also
> restores exact mode and its shared machinery; that version has not been run on a card yet (needs the owner's approval).

What was run, on what, with what result. The aim: show that turbo works from the overlay in `turbo/` (the public engine no
longer has it), that exact mode is unchanged, and that a build without the layer has no turbo.

| | |
| --- | --- |
| Machine | AWS g5.xlarge, one NVIDIA A10G (sm_86, 23 GB), 4 vCPU, 15 GB RAM, Ubuntu 24.04.5, driver 595.112.07 |
| Toolchain | nvcc 13.2 (cuda_13.2.r13.2), gcc 13.3.0, cmake 3.28.3, Makefile generator, `-DVGPU_LTO=OFF`, Release |
| Tree | this repository at `e41b1914` (branch `port-turbo`; later commits only merged `main` and changed workflow labels). `engine/` = public removal commit `fdbdf970` (public 82b0edb0 without turbo) |
| Time | about 40 minutes of wall time for the run itself; build with the layer 10 minutes, build without 10 minutes (4 vCPU, `nice`) |
| Not launched | nothing else on AWS; no BAR0 access; every test under `timeout -s KILL` |

All commands are in `turbo/card-run/run.sh` (the program is `turbo_demo.cu`, next to it) and in the existing recipes of the
public engine (`ctest`, `tools/probes/hostgpu_turbo_card_probes.sh`). `VGPU_ENTERPRISE_MODE=turbo` is exported for the engine's own
turbo tests, because the enterprise hook (`turbo/patches/0002`) refuses turbo without it.

## Results

| # | Item | Command | Result |
| --- | --- | --- | --- |
| 1 | The layer rebuilds public turbo exactly, on the rig | `turbo/tools/check.sh` | PASS: 130 files checked, equal to public `82b0edb0` |
| 1b | The layered engine builds | `cmake -B build -DVGPU_LTO=OFF`, `cmake --build build --target vgpu-enterprise`, then in `build/engine-build`: the shims, 11 unit tests, `turbo_census` | PASS (8 + 2 minutes) |
| 2a | Host-GPU unit tests, turbo included | `ctest -R '^(test_host_gpu_logic\|_ref\|_idiom\|_track\|test_card_gate\|test_host_gpu_tol\|_cards\|_history\|test_turbo_census\|test_hostmap_cache\|test_enterprise_turbo_gate)$'` | PASS 11 of 11 (the new `test_enterprise_turbo_gate` is the hook's test) |
| 2b | End to end on the card: exact and turbo steps of the engine's own script | `ctest -R '^e2e_host_gpu$'` (`run_host_gpu.sh`: exact steps 1 to 4, 12, 13; turbo steps 5 to 11, including MUFU, printf, variables, textures, rdc and graph launches, with `VERIFY` by tolerance) | PASS, 110 s, no SKIP |
| 2c | End to end with the stand-in driver | `ctest -R '^e2e_host_gpu_stub$'` | PASS, 439 s |
| 2d | Several cards, stand-in driver | `ctest -R '^e2e_host_gpu_multi_stub$'` | One failure, then PASS 18 of 18 (see below) |
| 2e | Benchmark harness self-test | `ctest -R '^hostgpu_bench_selftest$'` | PASS |
| 2f | Tensor-core kernels, turbo against the simulator, by tolerance | `hostgpu_turbo_card_probes.sh tensor` (wmma_gemm, wmma_types, mma_forms, three tolerances each) | PASS: 394 launches on the card per setting, 0 words different, 0 outside tolerance, program output the same |
| 2g | A real CUDA program under turbo, simulated H100 on the A10G | `run.sh`: 12 integer launches, 12 `expf`/`__sinf` launches, a wmma launch, a 150 KiB shared-memory launch | PASS: 25 launches ran on the card, 1 in the simulator; checksums equal to the simulator's (rtol 1e-5); the 150 KiB kernel stayed in the simulator ("does not fit the card", an A10G allows 99 KiB) and still gave its answer |
| 2h | Turbo verify (card and simulator on every launch) | `VGPU_HOST_GPU_VERIFY=1` | PASS: 25 launches compared, 104,858,112 words, 0 different (the expf results of the card equal the simulator's math-unit model on this data), output equal to the simulator's byte for byte |
| 2i | Through the wrapper | `vgpu-enterprise --mode turbo --license <test license> run ./demo big` | PASS: prints the turbo notice, 25 launches on the card, same output |
| 2j | The hook | `VGPU_HOST_GPU=turbo` without `VGPU_ENTERPRISE_MODE=turbo` | PASS: "is a PantheonSim Enterprise mode: run vgpu-enterprise --mode turbo; mode off", run simulated, output equal to the simulator's |
| 3a | Exact mode unchanged | `run.sh`, simulated A10G with `VGPU_HOST_GPU=exact` | PASS: output equal to the simulator's byte for byte; the MUFU kernel stays in the simulator as before |
| 3b | Exact verify | `VGPU_HOST_GPU=exact VGPU_HOST_GPU_VERIFY=1` | PASS: `in_set_identical=12 in_set_different=0` |
| 3c | Exact steps of 2b | as 2b | PASS |
| 4 | A build without the layer has no turbo | `cmake -B buildB -DVGPU_TURBO=OFF`, shims built from `engine/` alone, same program with `VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU=turbo` | PASS: "VGPU_HOST_GPU=turbo is not a mode (off or exact); mode off", output equal to the simulator's, no turbo strings in the `vgpu` binary, `Mode::Turbo` count in `engine/` is 0 |

### The one failure

`e2e_host_gpu_multi_stub` failed once ("the driver was never told 'module_load on 0'", case `dp4`, 1.4 s) when it ran straight
after `e2e_host_gpu` while the second build was starting, and then passed 3 of 3 and 15 of 15 reruns, with the build still running. It
is a test of the stand-in driver with queued launches on several simulated cards; the failing check looks at what the stand-in
logged before the process ended. I take it for a timing flake of the public test (the code is the public code, byte for byte), but
one failure in 19 runs is not proof; it is worth a look when someone owns the multi-card path.

## Not run, and why

* The SFU and division exhaustive checks (`run-card-ci.sh` steps 4 and 5) and the atomics and `sin`/`cos`/`tanh` probes: they
  characterise the card, not the port, and take minutes each; the public measurements (docs in `turbo/files/docs/`) still apply.
* PolyBench, Rodinia and HeCBench programs with `tools/bench/hostgpu/run.py`: the corpora are not on the rig. The speed-ups in the design
  note are the public A10G figures, not remeasured here.
* The CPU-only `turbo-census` tool was built and unit tested, not run on a corpus.
* No timing was taken of turbo against the simulator: the rig is a 4 vCPU instance and the demo launches are small.

## Leftovers on the rig

`~/ent` (this tree and both builds, 521 MB), `~/probes`. Nothing else was installed; the instance shuts itself down about 240
minutes after launch and is terminated by its owner.
