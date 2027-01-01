# The AMD card path, closer to the NVIDIA one (round 37 part V, patch 0214)

Three switches for `VGPU_HOST_GPU_AMD=1`, all off unless set to `1`, read through `r28_env`, in no defaults list, and without effect in a verify run
(`VGPU_HOST_GPU_AMD_VERIFY`). No NVIDIA code is touched. One change needs no switch: a deadlock of the page-delta path is fixed (section 5).

**Measured on an MI350X (gfx950), ROCm 7.2.4, PyTorch 2.14.1; nothing here was checked on an MI300X.** With ADMIT and RESIDENT every launch of the three
test programs runs on the card. A 6-layer training loop takes 0.12 s instead of 137 s (native 0.073 s), a 12-layer decode loop 0.54 s instead of 26 s (native
0.20 s). Small programs gain in their loop but not as a whole: the 2-layer training program takes 4.0 s with the gate off, 3.3 s in the simulator.

| switch | what it does |
|---|---|
| `VGPU_HOST_GPU_AMD_ADMIT` | launches the path refused go to the card: those of a program with pinned, registered or managed host memory, and those of kernels that can print or assert |
| `VGPU_HOST_GPU_AMD_RESIDENT` | what a launch wrote stays on the card until the simulator or the program reads it; the program's copies and fills are made on the card |
| `VGPU_HOST_GPU_AMD_QUEUE` | with RESIDENT: a launch is queued on the card and not waited for |

Code: `turbo/files/include/vgpu/amdcard_r37.hpp` (rules, no card), `turbo/files/amd/src/amdcard_r37_admit.inc`, `amdcard_r37_resident.inc`, the shim's hooks in
`turbo/patches/0214-amdfeat.patch`.

## 1. The gap to the NVIDIA card path

| NVIDIA card path | AMD card path before this part | now |
|---|---|---|
| router, per-program history, gate, GEMM pricing | has it (`amdcard_r33_delta.inc`, `amdcard_r33.hpp`, `amdcard_r34_route.hpp`), its own copy | unchanged |
| time limit on every card call | has it (`amdcard_r36_watch.hpp`) | the same limit covers the new calls |
| memory kept on the card (residency, MEMTRACK's lazy copy back) | lacked it: write-through or page deltas around every launch | RESIDENT |
| card-side copies and fills | lacked them | part of RESIDENT |
| pinned, registered and managed memory | refused every launch of the program | ADMIT |
| kernels that print or assert | refused | ADMIT |
| queued launches | lacked them | QUEUE |
| launch-path cache (0196) | lacks it (module and kernel lookups are cached per module; the shape rules run every time) | not done |
| helper process | lacks it | not done |
| first-run windows | lacks them (the route record starts after a whole run) | not done; RESIDENT weighs the card's start against the whole program |
| several cards, peers, profiler | refused | not done |
| routed library calls (cuBLAS, cuFFT, cuSPARSE, cuDNN) | not needed: the program's own rocBLAS, hipBLASLt, rocFFT run on the shim, and their kernels are ordinary launches | - |

ROCm PyTorch had never been run on this path. Counted on the stand-in card (`scripts/r37-amdfeat/decode.py`, `train.py`), before this part:

| program | launches | refused: host memory | refused: processor | could go |
|---|---|---|---|---|
| decode, 32 tokens | 3222 | 3103 | 17 (544 once host memory is admitted) | 102 |
| training, 6 steps | 798 | 711 | 23 (162 once host memory is admitted) | 64 |

The processor refusals are hipBLASLt's GEMM kernels (no target in their metadata; fixed by part U, 07780593a). With that and ADMIT, no launch of either program
is refused by the path's rules.

## 2. ADMIT

A kernel can hold the address of any host buffer the program made visible to the device, so a buffer is usable only if the card sees it at the program's own
address. What the shim allocates (`hipHostMalloc`, `hipMallocManaged`) therefore comes from the card's `hipHostMalloc`, whose memory has one address for both
sides; this starts the card at the first such allocation. The program's own memory that it registers, and `__managed__` variables, are registered with the card's
HIP and used only if `hipHostGetDevicePointer` gives the same address (the same on round 32's MI300X host, another one on its MI350X host). While any buffer is
not usable, launches stay in the simulator as before (`host_memory`).

Pinned memory has no second copy. If a launch that may write it hangs or fails, the simulator cannot run the launch again from the state before it: the program
ends with one message and status 124.

A kernel that can print gets its hostcall buffer from the card's HIP, which prints from its own link namespace's C library: the program's stdout is flushed before
such a launch and the namespace's after it, so lines keep their order. Kernels with OpenCL's printf buffer, the device heap or the multi-grid argument stay refused.

**Modules with string constants.** The simulator's parser lists a module's private constants (`.str`) with its variables. The card's loader exports no such name,
so asking for one failed and every kernel of the module was refused (`card_load`): any module with a string literal. The stand-in card gave every name an address
and hid it. With ADMIT or RESIDENT, local and hidden objects in a section nothing can write are skipped (`private_constants`); a private variable that can be
written still refuses its module, since the two sides could differ.

## 3. RESIDENT: the chunk states

Every live allocation is cut in 64 KiB chunks. Each chunk is in exactly one of three states:

| state | whose bytes are right |
|---|---|
| Host | only the simulator's (a new allocation; written by the host or the simulator since the card last had it) |
| Both | the two are the same |
| Card | only the card's |

| from | host reads | host writes | before a card launch | after it | card copy or fill into it | card copy out of it |
|---|---|---|---|---|---|---|
| Host | Host | Host | pushed, Both | Card | Card (a chunk covered in part is pushed first) | pushed, Both |
| Both | Both | Host | Both | Card | Card | Both |
| Card | pulled, Both | Host (a chunk covered in part is pulled first) | Card | Card | Card | Card |

* A launch does not say what it writes, so every chunk of every allocation is Card after one.
* Before a launch of the simulator's, every Card chunk is pulled, and every chunk is Host from then on. While one runs, nothing else goes to the card.
* A freed allocation's chunks are forgotten. One made at its address again starts as Host and reads zero until written, whatever the card has there.
* An allocation that holds a module is never Card. The module's variables are one group with one of the same three states.
* Host accesses are seen through the memory manager's `CardGate`, the hook the NVIDIA path uses, so any reader gets the right bytes.

**A hang now ends the program.** Without RESIDENT the simulator has every byte and a hung or failed launch is run again there (`turbo/docs/amdwatch-r36.md`). With it, once
the card holds bytes of its own, a hang, a failed launch or a failed copy ends the program with one message and status 124, as on the NVIDIA path. A failure before
that point is still recovered.

**Gate.** With RESIDENT the card's start is paid once and later launches copy nothing back, so it is weighed against the program and not one launch: the card starts
once the simulator has spent as long on launches as the start takes (`VGPU_HOST_GPU_AMD_GATE_START_S`). From then on launches go to the card, except a shape the
route record says never finished there.

## 4. QUEUE

Launches go to the card's default stream without a synchronize; later copies on that stream come after them. A launch is still waited for when the program has
pinned memory (it could read it at once) or the kernel can print. At most 1024 launches are outstanding. The time limit of the next call that waits includes the
limits of the launches queued before it, up to 600 s more. Since a launch returns at once, times the program takes with `hipEvent`s are not the kernels' times.

## 5. A deadlock in the page-delta path, fixed (no switch)

The memory manager reports an allocation to the delta records with its own lock held; a launch being prepared holds the records' lock and asks for the memory
manager's. A program that allocated memory or loaded a module just behind a queued launch stopped for ever. PyTorch's decode did on the card once ADMIT let its
launches through; without ADMIT few launches of such a program got that far. Now the report never waits: what cannot be applied at once is applied, in order, by
the next holder (`DeltaLock`). `resident_test` with the flag `l` (40 allocations behind every launch) on the stand-in card: 16 of 16 runs hung before, 16 of 16
pass now. It is row `v_alloc` of suite `amd-stub`.

## 6. On the card

RunPod SECURE, 1x MI350X, 27 CPUs of an EPYC 9755, 2026-12-26 06:21Z to 07:24Z, 63 minutes, about **$5.96** by the balance; destroyed. RunPod had no MI300X.
Scripts: `scripts/r37-amdfeat/`; data: `docs/amdfeat-r37-data/`. "Before" is this build with the switches unset; "gate off" is `VGPU_HOST_GPU_AMD_GATE=0`.
Every run of the tables ended with status 0.

Small programs: rotated order, 2 warm-up runs, median of 5 [min, max]. Outputs were native's in all 210 runs.

| loop, seconds | decode, 4 layers | training, 2 layers | rocBLAS loop, 512 |
|---|---|---|---|
| native ROCm | 0.050 [0.046, 0.189] | 0.0155 [0.0152, 0.0197] | 0.0037 [0.0037, 0.0046] |
| simulator, no card | 1.31 [0.98, 1.43] | 0.361 [0.343, 0.370] | 0.680 [0.622, 0.799] |
| before | 1.34 [1.03, 1.37] | 0.359 [0.351, 0.366] | 0.678 [0.674, 0.690] |
| before, gate off | 1.30 [0.99, 1.48] | 0.460 [0.442, 0.483] | 0.0376 [0.0371, 0.0380] |
| ADMIT, gate off | 1.88 [1.78, 2.95] | 0.671 [0.663, 0.693] | 0.0375 [0.0373, 0.0417] |
| ADMIT + RESIDENT, gate off | **0.176** [0.158, 0.180] | **0.0194** [0.0182, 0.0202] | **0.0059** [0.0057, 0.0063] |
| all three, gate off | 0.174 [0.162, 1.706] | 0.0181 [0.0174, 0.0198] | 0.0051 [0.0047, 0.0053] |
| the same again (A-A) | 0.175 [0.164, 0.186] | 0.0186 [0.0173, 0.0192] | 0.0048 [0.0047, 0.0060] |
| all three, gate on | 0.194 [0.190, 0.627] | 0.362 [0.353, 0.961] | 0.439 [0.435, 0.442] |

| whole program, seconds | decode | training | rocBLAS loop |
|---|---|---|---|
| native ROCm | 4.72 [4.50, 6.94] | 4.52 [4.46, 7.65] | 0.309 [0.305, 0.329] |
| simulator, no card | 4.93 [4.63, 5.20] | 3.34 [3.33, 3.40] | 0.771 [0.711, 0.891] |
| before | 4.91 [4.74, 5.13] | 3.46 [3.40, 3.65] | 0.771 [0.760, 0.790] |
| ADMIT + RESIDENT, gate off | 6.66 [4.47, 7.10] | 4.04 [3.91, 4.18] | 0.322 [0.319, 0.333] |
| all three, gate on | 4.38 [4.33, 4.44] | 4.33 [4.27, 4.43] | 0.564 [0.556, 0.565] |

Larger programs: 3 runs, no warm-up (the simulator and "before": 1 run).

| | loop, s | whole program, s | output |
|---|---|---|---|
| decode, 12 layers: native | 0.205 [0.204, 0.208] | 12.1 [11.3, 12.2] | |
| simulator / before | 26.1 / 26.2 | 37.1 / 36.7 | native's tokens; logits' sum differs in the 6th digit |
| ADMIT + RESIDENT, gate off | **0.539** [0.509, 0.546] | 12.3 [10.0, 13.0] | native's tokens; logits' sum -4670.036, native -4670.040 |
| all three, gate on | 0.516 [0.512, 0.543] | 10.3 [10.0, 10.4] | the same |
| training, 6 layers: native | 0.073 [0.071, 0.073] | 4.68 [4.65, 4.87] | |
| simulator / before | 137.6 / 136.6 | 153.9 / 153.0 | losses differ from the 5th decimal, then the 4th and 3rd |
| ADMIT + RESIDENT, gate off | **0.121** [0.119, 0.124] | 4.24 [4.18, 4.40] | **native's losses** |
| all three, gate on | 0.123 [0.121, 0.125] | 4.23 [4.23, 4.31] | between the two (9 launches in the simulator) |
| rocBLAS loop, 4096: native | 0.060 [0.059, 0.060] | 0.438 [0.435, 0.441] | |
| before, gate off | 1.41 [1.37, 1.83] | 1.93 [1.88, 2.33] | native's |
| ADMIT + RESIDENT, gate off | 0.062 [0.061, 0.062] | 0.491 [0.483, 0.506] | native's |
| all three, gate off | (0.005) | 0.464 [0.460, 0.468] | native's |

What they say:

* RESIDENT is the gain. **ADMIT alone is slower than before**: each launch then goes to the card and is compared and copied back.
* **QUEUE is not a measured gain** in decode or training. In the library loops its loop time means nothing: the program's synchronize does not wait for the card, so
  the clock stops early (0.005 s, less than native). By whole-program time it saves 0.014 s of 0.322 s and 0.027 s of 0.491 s.
* The gate is too careful for the small training program and library loop, and for training it still started the card near the end: 4.33 s against 3.46 s.
* `VGPU_HOST_GPU_DEFAULTS=0` copies all memory around each launch (114 GB in the small training program, 31.8 s); that was so before this part.
* The 12-layer decode's logits differ from native's in the 7th digit though every launch ran on the card. The cause was not looked for.
* One of the three "before, gate off" runs of the large training program gave other losses than the other two: 239 of its launches went to the card, against 205,
  because the number refused for host memory varies from run to run. With ADMIT it does not: every launch goes to the card.

The bytes: `resident_test`, 300 pseudo-random operations a run, on the real card. Every run passed its own check and printed what the simulator prints.

| runs | switches | launches on the card / in the simulator |
|---|---|---|
| 40 | RESIDENT | 5068 / 0 |
| 40 | all three | 5068 / 0 |
| 40 | all three, kernels that print | 5437 / 0 |
| 40 | all three, two threads | 9964 / 0 |
| 40 | ADMIT, allocations behind each launch | 5068 / 0 |
| 60 | all three, pinned and registered memory | 3182 / 5128 (57 runs used both) |
| 60 | ADMIT + RESIDENT, the same | 3182 / 5128 (57) |
| 60 | all three, the same, two threads | 2384 / 13229 (45) |

The first build taken to the pod passed the same test with **no launch on the card** (the string constants above). The table counts launches for that reason.

## 7. Proofs without a card

AWS CPU rig, this branch with r37-pr 63ba63434 merged: unit tests 211 of 211, stand-in suites 23 of 23. 140-file proof against r37-pr 63ba63434: 0 files
differ, unset and with `VGPU_HOST_GPU_DEFAULTS=0`; it runs NVIDIA programs, so for this part it shows that nothing else changed.

On the stand-in card, 712 random interleavings of simulator and card launches passed before the two fixes of the pod session, and suite `amd-stub` after them. Of
7 deliberate mistakes in RESIDENT the test caught 6; the one it missed is a host write that leaves the module variables' state alone.

## 8. Limits

* **Open, older than this part:** without RESIDENT, two threads that launch at once can lose bytes or fail when one launch runs in the simulator while the other's
  results are copied back. On the stand-in card `resident_test` with two threads fails with only `VGPU_HOST_GPU_AMD=1` and the gate off (12 of 12). RESIDENT
  keeps the two apart (12 of 12 pass). Not fixed here.
* Registered memory: this MI350X host gives it another address, so launches of programs that hold any stay in the simulator, as in round 32.
* A kernel that writes a module's variable through an address the host passed it (`hipModuleGetGlobal`, not the variable itself) loses that write with RESIDENT.
* The route record is shared with runs without RESIDENT, whose launches cost more. The rows above ran without a record.
