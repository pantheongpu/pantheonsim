# AMD's rocjitsu as a second opinion

Run on 2026-12-08. rocjitsu is AMD's own CPU emulator of AMD GPUs (`ROCm/rocm-systems`, directory `emulation/rocjitsu`, packaged on Arch as
`rocjitsu`). This document says what it is, how it was built and run, and where it and PantheonSim disagree on the same unmodified HIP
programs, with each disagreement sorted by who the evidence says is wrong. Nothing here was run on a development machine: one AWS CPU
instance did all of it (end of the document).

**The short version.** rocjitsu is a useful second opinion for three things and a poor one for a fourth.

* Host-side runtime behaviour: it runs AMD's real `libamdhip64.so.7` (ROCm 7.2.0) over an emulated kernel driver, so every HIP call that
  never reaches the device answers as AMD's library answers it. That found one real bug of ours (below, fixed).
* Instruction forms we refuse: it executes seven forms the CDNA parts list calls "left refused" (listed below). It is a candidate oracle for
  what each does, not proof of it.
* Differences to look at by hand: 66 checked-in programs and 84 AMD example runs; 22 of the 66 programs fail a check or crash on rocjitsu
  where ours passes, and none fails on ours alone.
* **Not** an oracle for numerics. On the RX 6800 and RX 6700 XT we hold card data for, rocjitsu is wrong where we are right (dot2: 1,339 of
  4,931 card rows; reciprocal, reciprocal square root, exponent and logarithm on the card's vectors and hash chunks), and wrong on
  signalling NaNs. Its own default arithmetic is not bit-exact (`--bit-exact` exists for that and is used below). Everywhere else it
  has no card behind it either: AMD's own pull requests say some CDNA behaviour is unverified, and nothing on the MI300 side here was
  measured on a card by anyone in this comparison.

## Licence

`emulation/rocjitsu/LICENSE.md` is the **MIT licence**, "Copyright (c) 2025-2026 Advanced Micro Devices, Inc." The `rocm-systems` root says it
"does not define a unified license across all components" and each project keeps its own, so the licence of a file under another directory
is that directory's. The Arch package lists MIT for rocjitsu. Findings:

* MIT permits copying with the notice. Nothing was copied. The default stays black-box use plus citation: run it, record its answers, cite
  `ROCm/rocm-systems` at the commit below.
* `amd/README.md` already names rocjitsu's source twice (the stochastic-rounding bits, "rocjitsu (`f32_to_fp8_e4m3_sr`, `seed >> 12`)", and
  `tests/hip_cvt_narrow_test.cpp`). Reading is not copying; if a table or function is ever taken from it, the MIT notice has to travel with it
  into a file that says so, and `THIRD_PARTY_NOTICES.md` gets a line.
* `shared/machine-readable-isa` in the same repository (AMD's ISA XML, from `gpuopen.com/download/AMD_GPU_MR_ISA_XML_2026_08_06.zip`) is
  not rocjitsu's and its licence was not checked. It was read for one description sentence per instruction and nothing was copied.

## How to build and run it

Commit `5e73c0fa68dfc656bf77fded22b2ddc167b90eb1` (2026-12-08). Ubuntu 24.04, GCC 13, CMake, Ninja, Python 3; Google Test and FlatBuffers are
fetched by CMake. Only `emulation`, `runtimes/api-headers` and `shared` are needed:

```
git clone --depth 1 --filter=blob:none --sparse https://github.com/ROCm/rocm-systems.git
cd rocm-systems && git sparse-checkout set emulation runtimes/api-headers shared
cd emulation/rocjitsu
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_C_COMPILER=gcc-13
cmake --build build                      # 2,246 steps, about 9 minutes on 16 vCPUs; no ROCm needed to build
```

Effort: one command, no patches, no failures. What running needs is a real ROCm install, because rocjitsu interposes the *kernel driver*
(an `LD_PRELOAD` of a simulated `/dev/kfd`) and leaves AMD's HIP and HSA libraries in place:

```
apt install hipcc hip-dev hip-runtime-amd rocm-llvm rocm-device-libs hsa-rocr rocminfo rocm-core   # AMD's apt repo, ROCm 7.2.0
LD_LIBRARY_PATH=/opt/rocm/lib build/tools/rocjitsu/rocjitsu [--bit-exact] \
    --config configs/gfx942_cdna3_kmd.json -- ./program
```

Configs used: `gfx942_cdna3_kmd` (MI300X), `gfx950_mi350x_kmd`, `gfx90a_mi210_kmd`, `gfx1030_rx6800xt`, `gfx1100_w7900`, `gfx1201_r9700`. Things
to know:

* There is no RX 6800 or RX 6700 XT config: the gfx1030 one is a 6800 XT (72 CUs, HIP reports 36), ours is a 6800 (60 CUs, 30). gfx1031 has none.
* gfx1250 does not run: with ROCm 7.2.0's runtime `hipGetDeviceCount` answers `no ROCm-capable device is detected` for the MI455X config
  (AMD's README lists gfx1250 as Beta; it needs a newer ROCm than the one used, not tried).
* A fatal instruction ends the whole simulation ("unimplemented instruction"), and with ROCm 7.2.0 the HIP queue-error callback then aborts
  the program.
* Programs built against ROCm 5 or 6 (`memtest.*`, `workgroup.*`, `chevron.O0.gfx942`) need `libamdhip64.so.5` and `.so.6`; a directory of
  symlinks to `.so.7` on `LD_LIBRARY_PATH` is enough.
* The first run of everything below was in rocjitsu's default arithmetic mode; the second used `--bit-exact`. Differences between the two are
  marked.
* The rocjitsu build, the ROCm 7.2.0 install and a build of PantheonSim at `473a47eb` (this branch's base) were all on the one instance.

## What was run

All on rocjitsu (ROCm 7.2.0 runtime) and on PantheonSim (our shim) with the same binaries, one target each, `VGPU_GPU` chosen to match.

| Set | Programs | Targets | Runs |
|---|---|---|---|
| Our checked-in hipcc programs, `amd/tests/hipcc/*.gfx*` (gfx1031 and gfx1250 ones left out) | 66 | gfx942, gfx950, gfx90a, gfx1030, gfx1100, gfx1201 | 66, twice (default and `--bit-exact`) |
| AMD's `rocm-examples` HIP-Basic (bit_extract, cooperative_groups, device_globals, device_query, dynamic_shared, events, gpu_arch, hello_world, inline_assembly, moving_average, occupancy, saxpy, shared_memory, streams, warp_shuffle; 5 more failed to build for want of a header) | 14 | the six above | 84 |
| rocBLAS (`tools/rocjitsu-eval/rocblas_smoke.cpp`: sgemm, dgemm, hgemm_ex, sdot, saxpy, snrm2, sasum, sgemv) | 1 | the six above | 6 |
| BabelStream (UoB-HPC, HIP model, own validation) | 1 | the six above | 6 |
| Our numerics probes on gfx1030 against the card files: `tools/numerics/amd_dot2_probe.cpp` (4,931 rows), a vector probe (77 rows), `amd_trans_probe` hash chunks | 3 | gfx1030 | 3 + 15 hash chunks |
| `amd/tools/characterize-hip.cpp` against the RX 6800's `characterize-hip.txt` | 1 | gfx1030 | 1 |
| Instructions listed as refused in `amd/README.md` (`tools/rocjitsu-eval/amd_refused_probe.cpp`) | 8 kernels | gfx942, gfx950 | 16 |

About 90 distinct programs, roughly 190 program-by-target runs on each side. The rocBLAS driver and BabelStream **agree on every target on
both sides** (same hashes for sgemm, dgemm, hgemm_ex including the MFMA path on gfx942 and gfx950). Of the 84 example runs 70 are
byte-identical and 14 differ only in modelled timings, printf block order or device names.

The 66 hipcc programs, `--bit-exact` pass: 24 identical output; 18 exit 0 on both with text that differs (device marketing names, the PCI bus
id, modelled times); 17 where rocjitsu fails one or more of the program's own checks and ours passes; 2 where `mad_f16` fails (exit code 3); 3 where
rocjitsu's own process segfaults (`exports`, `graphs`, `memory`); 2 where both exit non-zero (`api`, `modules`).

## The table

Class key: **O** = ours wrong, with the evidence named; **T** = theirs wrong; **U** = unknown, needs a card; **G** = a gap of ours or theirs
that is not a wrong answer. "Card" means the RX 6800 / RX 6700 XT data under `tools/numerics/amd/`, `amd/registers/measurements/` and
`amd/tests/data/*.card*`. Row numbers are for reference in the register candidates below.

### Ours wrong

| # | What | rocjitsu (real ROCm 7.2.0 library) | PantheonSim | Evidence | Status |
|---|---|---|---|---|---|
| O1 | `hipGetErrorName` / `hipGetErrorString` / the driver forms for 911 and 912 | `hipErrorInvalidChannelDescriptor` "invalid resource description of texture passed to the api"; `hipErrorInvalidTexture` "invalid texture object passed to the api" | answered "unknown error" on purpose (a ROCm 7.1 rule), and the texts in `hip_errors.inc` were our own | AMD's `libamdhip64.so.7` 7.2.0, a host-side table lookup the device never touches; the shim presents itself as 7.2 (`hipDriverGetVersion` 70253211) | **Fixed** (below) |
| O2 | `hipDeviceProp_t.memoryClockRate` of the RX 6800 | 1,000,000 kHz (for its 6800 XT config) | 2,000,000 kHz | the RX 6800's own `characterize-hip.txt`: `mem_clock_max_mhz: 1000`; `amd/profiles/rx6800.yaml` sets 2000 on purpose ("16 Gbps GDDR6, as the other GDDR6 profiles give it (the card's mclk table tops out at 1000 MHz)") | Not changed: the profile's author chose it and the same field feeds amd-smi and rocm-smi's clock list. A program reading HIP's property sees a value the card does not give. Decision for the profile's owner |
| O3 | `v_sin_f32`, `v_log_f32`, `v_cos_f32` low bits on gfx1030 | also wrong | wrong on 30 of 77 sin, 5 of 77 log, 4 of 77 cos card vectors | the card hashes, `docs/accuracy/amd-cross-arch.md` #729 | Already open. rocjitsu does not help: of four hash chunks tried (operands from 0, 3c00_0000, 4000_0000 and f000_0000, 2^26 each) its sine equals the card's on the lowest and the highest and differs on the two in the middle where ours differs too; its log and cosine are no closer than ours on any chunk. Not a source for the missing tables |

### Theirs wrong

| # | What | rocjitsu | PantheonSim | Evidence |
|---|---|---|---|---|
| T1 | `v_dot2_f32_f16`, `v_dot2c_f32_f16`, gfx1030 | 1,339 of 4,931 card rows differ | 0 differ | card, `tools/numerics/amd/gfx1030.dot2.txt` (the exact sum rounded once; rocjitsu rounds the products or the sum a step too early) |
| T2 | `v_rcp_f32`, `v_rsq_f32`, `v_exp_f32`, `v_log_f32`, gfx1030, 77 card vectors | differs from the card on 5, 11, 11 and 34 rows (`v_sqrt_f32`: none) | differs on 0, 0, 0 and 5 | card, `gfx1030.vectors.txt`. Hash chunks: for the lowest 2^26 operands the rcp, rsq and sqrt hashes differ from the card (ours equal); the exp hash differs on both of two further chunks (3c00_0000, 4000_0000) where ours equals the card; exp and cos equal the card on the lowest chunk on both sides |
| T3 | Signalling NaN through `v_exp_f32` and `v_log_f32`, gfx1030 | `v_exp_f32(0x7f800001)` is `0x7f800001` (not quieted); `v_log_f32` returns `0x7fc00000` (payload lost) | `0x7fc00001` for both | card (`gfx1030.vectors.txt`, rows 7f800001 to 7f800003) |
| T4 | Default arithmetic mode is not IEEE | `--bit-exact` off: compiled f32 and f64 division is wrong in the denormal-result cases (364 mismatches on every CDNA target and gfx1100, gfx1201: for example `0x1.fffffep-126 / 0x1.000002p+1` gives `0x1.fffff8p-127`), and `MODE`'s round-toward-zero and round-toward-infinity are ignored by add, mul and fma (5 wrong in `numerics`) | correct | the ISA guides and the `MODE` register, AMD's compiler's division sequence being IEEE-exact; with `--bit-exact` all of these pass. rocjitsu's own help says numerics may differ without it. A policy, not a bug, but anyone using it as an oracle must use `--bit-exact` |
| T5 | `mad_f16` family, rounding the product first | gfx90a and gfx942 fuse in both modes (48 of 64 wrong in each of three forms) but **gfx950 does not** under `--bit-exact` | rounds the product first on all three, as the guides' "1ULP accuracy" text and LLVM's `FMAD` say | internal inconsistency in rocjitsu across CDNA2, 3, 4 (gfx950 rounds first only under `--bit-exact`); the guides' text is identical for the three |
| T6 | `lockstep.gfx942` locks (RXMesh's patch locks) | 1 to 3 of 60 rounds have two winners or none in four of five runs (default mode); passes once under `--bit-exact` | 0 of 60 | scheduling or atomic ordering inside rocjitsu: the protocol allows exactly one winner on any timing |
| T7 | `exports`, `graphs`, `memory` hipcc programs | the process segfaults (`dumped core`) after 0, 0 and 68 lines of output | pass | not diagnosed further (no debug symbols run); `memory` fails `hipMemsetD2D32` and an imported pool pointer before it |
| T8 | `image_store` on gfx1030, gfx1100, gfx1201 (`images.*`: surface writes) | "could not execute image_store ... unimplemented instruction", then the program aborts | works | rocjitsu README: RDNA2 to 4 are "Beta" |
| T9 | `s_getreg_b32`/`s_setreg_b32` of hwreg id 26 (`SCHED_MODE`), gfx1201 | "unsupported hwreg=unknown id=26"; the read-back is wrong (2 of 3 wrong in `rdna4`) | works | RDNA4's register list; ours was written from the guide |
| T10 | Device store past an allocation (`atomics`: "a store past the end of an allocation is refused") | `hipSuccess`; no detection | refused with a named fault | a feature of ours (`VirtualGPU error [out-of-bounds]`), not a disagreement about a card |
| T11 | HIP IPC between processes (`ipc`, `memory`) | "IPC Attach: Invalid IPC handle!" and the checks fail | works | rocjitsu's own docs say the default dma-buf IPC path fails at handle creation; `HSA_ENABLE_IPC_MODE_LEGACY=1` is needed (not tried) |

### Unknown, needs a card

Each row is a check of ours that rocjitsu fails (or the other way round). Our expected value comes from a guide in every case; no MI-class or
gfx11/gfx12 card has measured any of them. With `--bit-exact` unless marked.

| # | What | rocjitsu | PantheonSim | What would settle it |
|---|---|---|---|---|
| U1 | `v_cvt_rpi_i32_f32` of a NaN (gfx942, gfx950) | `0x7fffffff` | `0` (the sibling `v_cvt_i32_f32` gives 0 for a NaN) | MI300X  **Measured, MI350X 2026-12-17:** a positive NaN gives `0x7fffffff` and a negative NaN `0x80000000` (14 NaNs); gfx950 now does that (`card_scalar.hpp`); gfx942 still 0, unmeasured. |
| U2 | `s_max_i32`/`s_max_u32` on equal operands: SCC | 0 | 1 (guide: "set SCC iff the first value is selected"; a tie selects the first) | MI300X; the guide's one sentence does not settle a tie |
| U3 | `v_mfma_f64_4x4x4_4b_f64` lane layout (gfx950) | 48 of 64 lanes differ | the guide's section 7.1.4 layout | MI350X  **Measured, MI350X 2026-12-17:** the card's D layout is lane `j + 4b + 16i`, neither ours nor the guide's; gfx950 takes it (rocjitsu's differing lanes were the right ones to doubt). gfx942 unmeasured. |
| U4 | `MODE.FP16_OVFL` with `v_cvt_pk_fp8_f32` / `_bf8_f32` (gfx950): clamp to the largest finite value | gives 0x7f / 0x7c | 0x7e / 0x7b (the largest finite) | MI350X |
| U5 | `v_mfma_f32_16x16x4_f32` honouring `MODE`'s input-denormal flag | ignored on gfx942 in both modes; honoured on gfx950 only under `--bit-exact` | honoured (guide 7.3) | MI300X |
| U6 | `v_smfmac_*` index sets: `CBSZ`/`ABID` (gfx942 and gfx950) | every `abid` / `cbsz` case differs, 144 to 352 of 256 or 1,024 elements per form | the guide's "ABID picks a set when CBSZ is zero" | MI300X and MI350X  **Measured, MI350X 2026-12-17 (f16 16x16x32 and 32x32x16 only):** the card agrees with the guide and with ours, byte ABID when CBSZ is 0 and byte 0 otherwise, on every vector: rocjitsu's disagreement is rocjitsu's. An MI300X (gfx942) agrees on every vector of the same two forms. The i8, bf16, fp8 and bf8 forms and gfx950's wide ones agree on an MI350X (2026-12-24). |
| U7 | gfx950 block-scaled MFMA (`16x16x128`, `32x32x64`) | default mode: 1 to 2 elements of 256 or 1,024 off by a few ulps; `--bit-exact`: most elements differ (150 to 219 of 256, 742 to 872 of 1,024) | `gfx950.gfx950` expected values | MI350X |
| U8 | `v_wmma_f32_16x16x16_f16`/`bf16` (gfx1100), **`--bit-exact` only** | 100 of 256 elements differ (default mode matches ours) | host fp32 accumulate | RX 7900 XTX |
| U9 | FP8 and BF8 float conversion at the top of the range and for NaN | gfx942 (FNUZ): 7 of 4,096 values at or just above 240 give `0x7f` where AMD's own HIP-header reference gives the NaN `0x80`; stochastic: 558 of 4,096. gfx950 (OCP): NaN in gives `0xff` (header: `0x7f`), values just under the next step give one step lower | follows the HIP header's host reference | AMD's header and AMD's emulator disagree; a card settles it  **Measured, MI350X 2026-12-17 (48,011 inputs each):** the card gives NaN as `0xff` (fp8) / `0xfe` (bf8), and decides overflow on the rounded value (448 < x < 464 gives `0x7e`); both now ours on gfx950. gfx942's 241-248 case unmeasured. |
| U10 | Device `printf` format `"%s|%10s|%-10s|%.3s"` with "text","right","left","truncated" | `[s] text| right|truncated |` then the newline lost, i.e. an argument slipped | the right text | either AMD's host printf decoder or rocjitsu's emulation of the argument packing (byte stores); a card on ROCm 7.2.0 |
| U11 | A handful of HIP API checks of ours (`api.gfx942`: scratch limit read-back, `SYNC_MEMOPS` waiting for a copy, an empty CU mask giving every unit, UUID from the properties against the agent's; `memory.gfx942`: advice read-back `1 -2 0 1` against our `1 -2 0 0`, `hipMemsetD2D32`) | fails or differs | passes | these ran AMD's real library over rocjitsu's emulated driver, so the library is right and the emulated driver may not be: a card |
| U13 | `v_dot2_f32_f16` and `v_dot2c_f32_f16` flushing denormal inputs and addends on gfx942, gfx950 (guide: whatever `MODE` says) | 64 of 64 and 43 of 64 lanes differ: it does not flush | flushes. On gfx1030 the card shows the same flush of a denormal addend (T1), which makes ours the likelier on CDNA too | MI300X |
| U12 | `v_exp_legacy_f32`, `v_log_legacy_f32` (what "legacy" changes) | executes as plain exp2 and log2 | refused | the guides do not say; MI300X |

### Gaps that are not wrong answers

| # | Gap | Where |
|---|---|---|
| G1 | gfx1250 (MI455X): rocjitsu does not enumerate it with ROCm 7.2.0 (no device); we run it | theirs |
| G2 | gfx1031 and the RX 6800 and RX 6700 XT as such: no config | theirs |
| G3 | Textures and surfaces on gfx942: `hipErrorNotSupported` on both, as the card | agree |
| G4 | `hipGetDeviceProperties.maxTexture3D[2]` on the MI300X config: 18 from rocjitsu (an uninitialised or unmodelled field), 0 from us | theirs, curiosity |
| G5 | `hipDriverGetVersion`: 70226015 (7.2.0 library) against our 70253211 (7.2.1) | ours is a newer point release; correct if that is intended |

### Instructions one runs and the other refuses

We refuse (README "What the CDNA parts still refuse") and rocjitsu executes on gfx942 and gfx950 (its outputs are recorded, not verified):

| Instruction | rocjitsu result on `{0, 1, 2.5, -1, 1e30, 3e-39, NaN, -0}` or the stated operands |
|---|---|
| `v_exp_legacy_f32` | `1, 2, 5.657, 0.5, +inf, 1, NaN, 1` (plain `2^x`) |
| `v_log_legacy_f32` | `-inf, 0, 1.322, NaN, 99.7, -inf, NaN, -inf` (plain `log2`) |
| `v_screen_partition_4se_b32` (VOP1 0x37, "not decoded yet" here) | small values 1 and 15 |
| `v_cvt_sr_f16_f32` (gfx950) | runs, deterministic for a seed |
| `v_cvt_sr_bf16_f32` (gfx950) | runs |
| `v_cvt_scalef32_sr_fp8_f32` (gfx950) | runs |
| `ds_read_b96_tr_b6` (gfx950) | runs but returned zeros for a pre-filled LDS: not trusted, the probe may be wrong |

`v_minimum3_f32` (gfx950) gives identical results on both. No instruction was found that rocjitsu refuses and we run except
`image_store` (T8) and the `SCHED_MODE` register (T9).

## The fix

One, in `amd/`, because the evidence is a real AMD library on the same lookup a card's host would do:

* `amd/src/hip_api.cpp`, `amd/src/hip_errors.inc`: `hipGetErrorName`, `hipGetErrorString`, `hipDrvGetErrorName` and `hipDrvGetErrorString`
  answer 911 and 912 with ROCm 7.2.0's names and texts instead of "unknown error".
* `amd/tests/hipcc/rocm/errors.expected` gains the two lines (the file is diffed against the checked-in `errors.gfx942` by ctest
  `amd_hipcc`, in `amd/tests/e2e/run_hipcc.sh`). The test failed with the new lines before the change and passes after (on the instance).

Not fixed, with the reason: O2 (the profile author's explicit choice), O3 (open already, rocjitsu does not have the answer), and everything
under U (the card would have to say).

## Candidate gaps for `gap-register.md`

1. O2: HIP `memoryClockRate` of the RX 6800 and RX 6700 XT against the cards' own value; decide whether HIP and rocm-smi should differ.
2. U1, U2, U12 and the stochastic conversions: four instructions rocjitsu executes that we refuse; a card would settle which bits.
3. `v_screen_partition_4se_b32` (VOP1 0x37) is not decoded here; rocjitsu decodes it.
4. `ds_read_b96_tr_b6` is refused here; rocjitsu runs it (unverified output).
5. U6: sparse MFMA index sets are the largest single disagreement (every form); worth a card before anyone trusts either.
6. U5: gfx942 against gfx950 in rocjitsu differ on the input-denormal flag and on the MAD rounding; ours treat the two alike. Either the guides
   differ between CDNA3 and CDNA4 or rocjitsu has a bug.
7. U8: a gfx11 WMMA accumulation order, the only point where rocjitsu's `--bit-exact` and default modes both gave answers and one is ours.
8. U10: device `printf` string arguments through the real hostcall (clr) are worth a second look once a card is available.
9. G1: rerun on gfx1250 with a ROCm that knows it, to compare the MI455X's many unmeasured forms.
10. The checks in `amd/tests/hipcc/api.cpp` and `memory.cpp` that real ROCm 7.2.0 fails over rocjitsu (U11) are the cheapest list of API
    behaviours to confirm on any card.

## How to repeat

`tools/rocjitsu-eval/` holds our own scripts, not wired into CI (they need ROCm and a rocjitsu build):

* `diff_run.sh <exe>...` runs each program from `amd/tests/hipcc` on both, with `RJFLAGS=--bit-exact` if wanted.
* `numerics_vs_card.sh` runs the dot2 and the transcendental vector probes against the card files.
* `trans_hash_chunk0.sh` compares one 2^26-operand hash chunk per transcendental with the card.
* `amd_trans_vectors.cpp`, `amd_refused_probe.cpp`, `rocblas_smoke.cpp` are the probe programs.

## The instance

One AWS Spot `c7a.4xlarge` in us-east-1, Ubuntu 24.04, 120 GB gp3, tagged `Owner=claude-rocjitsu`, a key pair and a security group open to one
address on port 22. The on-demand vCPU quotas of us-east-1 (32) and us-east-2 (16) were full of other work, and Spot `c7i` had no capacity.
Another job (`rocmnew`) was found running commands on the same instance for a few minutes because a script path in a shared scratch directory
was overwritten; it was left alone, and all of the evidence above was produced after switching to a private directory. Cost and
termination: see the report that came with this branch.
