# Round 36 part T: AMD card offload on consumer RDNA2 (RX 6800, gfx1030)

Branch `r36-rdna2` off origin/main b5ac3f111. File-only: patch number 0156 is unused. Run on server2 (Ryzen 9 9950X, RX 6800 16 GB on PCIe Gen4 x8,
ROCm 7.2.0), the first AMD card run of this path that is not an MI350X or MI300X. Only the RX 6800 was visible to any program
(`HIP_VISIBLE_DEVICES=0`, `ROCR_VISIBLE_DEVICES=0`). Scripts: `scripts/r36-rdna2/`. Data: `docs/rdna2-r36-data/`.

## Answer

* **The path works on RDNA2 and pays for GEMM-sized work.** With `VGPU_HOST_GPU_AMD=1` alone: tiled SGEMM 4096 takes 0.404 s against 28.540 s card-less
  (71x), rocBLAS sgemm 4096 0.315 against 9.788 (31x), SGEMM 2048 0.122 against 3.693 (30x). Eight small programs stay in the simulator and tie with it (rocBLAS
  512 and vadd among them).
* **Most of that gain is round 34's code.** This round's gate change moves two programs beyond the noise once a record exists: gemm512 0.099 -> 0.064 s
  and rbgemm1024 0.231 -> 0.165 s, and on a first run (no record) gemm1024 0.507 -> 0.245 s and rbgemm2048 0.560 -> 0.192 s.
* **One bug found and fixed**: growing the card's memory window after the first launch failed intermittently (below).
* **`VGPU_HOST_GPU_AMD` should stay opt-in** (Recommendation).

## Decides (before any code change)

* VMM probe: `vmm_supported=1`; `hipMemAddressReserve` gives 0x2000'0000'0000 at the address asked for, for 64 MiB and 1 TiB; a kernel writes the mapped
  memory and it reads back right. Registered host memory keeps its address too (on the MI350X it did not).
* Native against card-less (3 reps, `decides.tsv`): 86x at gemm4096 and 39x at rbgemm4096, down to card-less being faster than native for rbgemm512, softmax,
  rope_fast, gelu_tanh, stencil and kernel_sums.
* rocBLAS's gfx1030 sgemm kernels name their sizes in the packed form (`SizesFree` + `SizesSum`, all 555 kernels of the Ailk_Bljk library), which round 34's
  gate reads. The page-signature kernel was already built for gfx1030.

## What changed

1. **The window is mapped in equal pieces (64 MiB).** ROCm's `hipMemSetAccess` adds up the mapped pieces of the *whole reservation*, first in its list
   first, and returns `hipErrorInvalidValue` unless some prefix is exactly the size asked for (read in AMD's public clr source, `hip_vm.cpp`, 7.1.0
   tag; the failing call was confirmed here on 7.2.0). The old code mapped [end, new end) as one piece of any size, so a program that allocated after its
   first card launch could be refused (`kept={memory}`), depending on list order.
   * Before: 9 of 10 verify runs of delta_test lost one or two launches. The launch ran in the simulator, so results were right.
   * After: 10 of 10 kept all 15 launches.
   * Nothing in this is specific to RDNA2, so the MI300X and MI350X are probably exposed; that was not tested.
   * Copies and clears are split at piece edges. A piece that fails is not retried or mapped over.
   * `VGPU_HOST_GPU_AMD_CHUNK_MIB` sets a smaller piece for tests.
2. **`VGPU_HOST_GPU_AMD_GATE_CARDSTART`** (on with `VGPU_HOST_GPU_AMD=1`; "0" or `VGPU_HOST_GPU_DEFAULTS=0` turns it off): the gate prices the card's start at
   0.04 s for gfx103x instead of the MI350X pod's 0.25 s. Measured here: 0.024-0.036 s. Other processors keep 0.25 s.
3. **A guess is weighed against the long start.** A kernel the simulator never ran and that is no known GEMM has only a static estimate. For softmax 2048 it
   is far too high, and with (2) alone softmax went to the card and lost (0.047 -> 0.070 s, `rows-before-guess-rule.tsv`). The simulator would then never measure it, so the
   record could not correct it. Such a launch must now beat 0.25 s; after one simulator run its measured time meets the card's own start.

## Rows (seconds, whole process, median (min-max) of 5 kept runs after 2 warm, `VGPU_THREADS=16`, profile amd/rx6800; `rows.tsv`)

* `sim_turbo`, `sim_turbo_aa` (A/A), `turbo_d0` (`DEFAULTS=0`): card-less turbo.
* `amd_nogate`: AMD=1, every launch to the card. `amd_gate`: no record (= a program's first run). `amd_def`: AMD=1 alone. `amd_def_aa`: its A/A.
* `amd_old`, `amd_old_gate`: the same two with `GATE_CARDSTART=0` (round 34's gate).
* `amd_d0`: AMD=1 with `DEFAULTS=0` (write-through).

| program | native | sim_turbo | sim_turbo_aa | turbo_d0 | amd_nogate | amd_old_gate | amd_gate | amd_old | amd_def | amd_def_aa | amd_d0 | sim_turbo / amd_def | amd_old / amd_def | on card (def) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vadd64m | 0.317 (0.315-0.322) | 0.822 (0.793-0.833) | 0.824 (0.783-0.832) | 0.835 (0.813-0.848) | 0.550 (0.549-0.588) | 0.551 (0.546-0.571) | 0.552 (0.549-0.570) | 0.550 (0.547-0.576) | 0.551 (0.546-0.576) | 0.550 (0.547-0.577) | 1.929 (1.921-1.996) | 1.49x | 1.00x | 5/5 |
| gemm1024 | 0.059 (0.058-0.073) | 0.571 (0.508-0.617) | 0.509 (0.471-0.536) | 0.556 (0.540-0.581) | 0.072 (0.070-0.074) | 0.507 (0.479-0.557) | 0.245 (0.239-0.282) | 0.070 (0.066-0.071) | 0.068 (0.066-0.069) | 0.072 (0.070-0.074) | 0.079 (0.077-0.080) | 8.40x | 1.03x | 3/3 |
| gemm2048 | 0.100 (0.095-0.109) | 3.693 (3.593-3.761) | 3.692 (3.556-3.814) | 3.656 (3.617-3.673) | 0.124 (0.123-0.125) | 0.119 (0.117-0.120) | 0.121 (0.120-0.122) | 0.121 (0.118-0.124) | 0.122 (0.120-0.124) | 0.123 (0.122-0.126) | 0.164 (0.162-0.166) | 30.27x | 0.99x | 3/3 |
| gemm4096 | 0.356 (0.328-0.359) | 28.540 (28.529-28.705) | 28.590 (28.576-28.801) | 28.736 (28.629-28.870) | 0.412 (0.408-0.430) | 0.406 (0.403-0.409) | 0.407 (0.403-0.407) | 0.404 (0.401-0.413) | 0.404 (0.402-0.406) | 0.410 (0.408-0.412) | 0.614 (0.609-0.617) | 70.64x | 1.00x | 3/3 |
| rbgemm1024 | 0.166 (0.161-0.166) | 0.244 (0.196-0.248) | 0.233 (0.212-0.246) | 0.226 (0.171-0.237) | 0.167 (0.163-0.171) | 0.240 (0.210-0.249) | 0.222 (0.186-0.235) | 0.231 (0.194-0.244) | 0.165 (0.162-0.165) | 0.166 (0.164-0.169) | 0.236 (0.233-0.239) | 1.48x | 1.40x | 3/3 |
| rbgemm2048 | 0.159 (0.155-0.164) | 1.151 (1.106-1.225) | 1.214 (1.162-1.282) | 1.252 (1.240-1.266) | 0.194 (0.192-0.199) | 0.560 (0.540-0.640) | 0.192 (0.190-0.195) | 0.189 (0.188-0.192) | 0.191 (0.189-0.193) | 0.194 (0.191-0.199) | 0.291 (0.287-0.296) | 6.03x | 0.99x | 3/3 |
| rbgemm4096 | 0.237 (0.234-0.270) | 9.788 (9.412-9.929) | 9.676 (9.436-10.403) | 9.729 (9.460-10.509) | 0.321 (0.320-0.323) | 0.313 (0.312-0.317) | 0.318 (0.313-0.321) | 0.318 (0.314-0.321) | 0.315 (0.313-0.319) | 0.327 (0.322-0.331) | 0.573 (0.568-0.592) | 31.07x | 1.01x | 3/3 |
| vadd | 0.084 (0.080-0.084) | 0.192 (0.177-0.193) | 0.185 (0.158-0.194) | 0.172 (0.161-0.172) | 0.101 (0.100-0.101) | 0.163 (0.137-0.173) | 0.150 (0.123-0.167) | 0.157 (0.140-0.187) | 0.149 (0.143-0.183) | 0.161 (0.137-0.183) | 0.359 (0.356-0.367) | 1.29x | 1.05x | 0/20 |
| gemm512 | 0.055 (0.053-0.058) | 0.094 (0.080-0.106) | 0.106 (0.094-0.115) | 0.107 (0.078-0.111) | 0.064 (0.063-0.067) | 0.103 (0.080-0.111) | 0.103 (0.098-0.115) | 0.099 (0.092-0.119) | 0.064 (0.061-0.068) | 0.063 (0.060-0.065) | 0.066 (0.062-0.066) | 1.47x | 1.55x | 3/3 |
| rbgemm512 | 0.140 (0.132-0.161) | 0.094 (0.083-0.099) | 0.082 (0.080-0.093) | 0.091 (0.076-0.096) | 0.161 (0.157-0.165) | 0.091 (0.076-0.096) | 0.093 (0.082-0.094) | 0.095 (0.089-0.104) | 0.094 (0.092-0.101) | 0.088 (0.077-0.097) | 0.218 (0.214-0.223) | 1.00x | 1.01x | 0/3 |
| stencil | 0.054 (0.052-0.057) | 0.013 (0.013-0.014) | 0.013 (0.011-0.013) | 0.013 (0.011-0.014) | 0.061 (0.060-0.065) | 0.013 (0.012-0.014) | 0.013 (0.012-0.015) | 0.013 (0.013-0.013) | 0.014 (0.013-0.014) | 0.014 (0.013-0.014) | 0.071 (0.067-0.073) | 0.93x | 0.93x | 0/20 |
| softmax | 0.057 (0.057-0.077) | 0.054 (0.050-0.062) | 0.046 (0.043-0.051) | 0.052 (0.048-0.055) | 0.073 (0.072-0.079) | 0.053 (0.045-0.057) | 0.053 (0.052-0.056) | 0.053 (0.052-0.055) | 0.043 (0.039-0.056) | 0.053 (0.049-0.055) | 0.080 (0.079-0.081) | 1.26x | 1.23x | 0/2 |
| rope_fast | 0.057 (0.056-0.059) | 0.032 (0.027-0.032) | 0.031 (0.030-0.031) | 0.030 (0.029-0.032) | 0.069 (0.068-0.073) | 0.033 (0.031-0.033) | 0.030 (0.027-0.032) | 0.032 (0.028-0.032) | 0.031 (0.026-0.033) | 0.032 (0.028-0.033) | 0.089 (0.086-0.096) | 1.03x | 1.03x | 0/4 |
| kernel_sums | 0.053 (0.052-0.057) | 0.012 (0.011-0.013) | 0.011 (0.011-0.012) | 0.011 (0.011-0.011) | 0.059 (0.055-0.061) | 0.011 (0.011-0.013) | 0.011 (0.011-0.012) | 0.011 (0.011-0.012) | 0.012 (0.011-0.013) | 0.012 (0.011-0.012) | 0.061 (0.059-0.064) | 1.00x | 0.92x | 0/1 |
| gelu_tanh | 0.055 (0.053-0.056) | 0.031 (0.026-0.032) | 0.030 (0.028-0.032) | 0.029 (0.026-0.031) | 0.064 (0.061-0.068) | 0.031 (0.029-0.031) | 0.031 (0.029-0.032) | 0.030 (0.028-0.032) | 0.030 (0.025-0.033) | 0.028 (0.025-0.032) | 0.073 (0.071-0.077) | 1.03x | 1.00x | 0/4 |
| delta_test | 0.100 (0.095-0.100) | 0.109 (0.104-0.115) | 0.109 (0.102-0.112) | 0.107 (0.105-0.113) | 0.138 (0.134-0.141) | 0.109 (0.100-0.112) | 0.109 (0.108-0.112) | 0.105 (0.102-0.110) | 0.109 (0.102-0.112) | 0.107 (0.106-0.112) | 0.213 (0.208-0.223) | 1.00x | 0.96x | 0/15 |

All 1,232 runs returned 0 and printed PASS. No run ended beside a CI job. Rows are interleaved per rep.

How to read it:
* The A/A pairs differ by up to 12-17% on rows under 0.6 s (gemm1024 0.571 / 0.509, softmax 0.054 / 0.046, rbgemm512 0.094 / 0.082). softmax's "1.26x" and
  the 0.92x-0.96x rows are inside that; they are ties.
* No program is slower under `amd_def` than card-less beyond that noise.
* vadd is a missed win: 0.149 s by default against 0.101 s with every launch on the card. The gate charges each kept launch for all live memory, which a
  started card would not copy again. Not changed here.
* rbgemm512's second run went to the card once (0.156 s against 0.094) and the record then kept it in the simulator: one bad run while it learned.

## Verify (every launch on both sides, `verify.tsv`)

* Bit-identical: vadd, vadd64m, tiled SGEMM 512-4096, stencil, delta_test, and rocBLAS sgemm 512-4096 (on the MI350X rocBLAS was not: MFMA rounding).
* Within tolerance: softmax (max_abs 2.8e-9), kernel_sums (max_rel 3.0e-7).
* Outside tolerance, with the programs' own checks passing: rope_fast, 4,888 of 17,056,364 words (max_rel 0.029); gelu_tanh, 88 of 8,667,756 (max_rel 6.5e-4).
  The same two were outside on the MI350X. By default both stay in the simulator at these sizes.

## Proofs

* Unit tests: `test_turbo_amdcard_r30` 10/10, `_r33` 11/11, `test_turbo_amdroute_r34` 5/5, `test_turbo_defaults_r28` 15/15 (4 new cases).
* Stand-in card (`run_stub.sh`): PASS. It now applies ROCm's piece rule and refuses a copy that crosses two pieces; new row `chunk` (2 MiB pieces).
* `turbo/tools/check.sh`: 615 files.
* 140-file proof: b5ac3f111 against this branch on server2 (CUDA 13.0, `scripts/r36-rdna2/proof.sh`): files=140 different=0 with switches unset, and files=140
  different=0 with `VGPU_HOST_GPU_DEFAULTS=0`; all 280 runs returned 0. (A first try compared a build without the CUDA shims and was thrown away.)
* GPU health: no fault, reset or hang. The kernel logged `svm_range_restore_work [amdgpu] hogged CPU for >10000us` three times during the first timed run; it is a
  scheduling warning. Two safety stops of the script were false (a text match, and systemd in a momentary D state).

## Recommendation

* `VGPU_HOST_GPU_AMD_GATE_CARDSTART` and the guess rule: on with `VGPU_HOST_GPU_AMD=1` (done here).
* **`VGPU_HOST_GPU_AMD`: keep it opt-in on RDNA2.** Speed and correctness support turning it on; two things do not yet:
  * a kernel that hangs has no time limit (`hipDeviceSynchronize` waits for good), and on this machine a hung card has needed a reboot. In the simulator
    the same bug costs nothing. On a desktop the card may also drive the display.
  * only 16 small programs ran, on one card. No PyTorch, no Ollama-ROCm.

## Not tested

* The 12 NVIDIA stand-in suites (only the AMD stand-in card ran; no NVIDIA file changed) and the AMD ctest subset.
* Any other RDNA2 card (the RX 6700 XT was off limits; gfx1031-1036 get the 0.04 s start by family, not by measurement), RDNA3 and RDNA4.
* The mapping fix on the MI300X or MI350X.
* PyTorch, Ollama-ROCm, multi-device, programs near the card's 16 GB.
* A cold ROCm start (libraries not in the page cache): the 0.024-0.036 s are warm.
