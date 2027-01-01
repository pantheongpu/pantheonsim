# Round 28 part AC: Qwen4's last simulator kernel (CALL.ABS.NOINC), patch 0085, and the router on Qwen4

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r28-qwen4call` off `origin/r28-foldn` 63a86703 (the fold, 0070, bigcard as 0081). Patch `turbo/patches/0085-qwen4-call.patch`, switch
`VGPU_HOST_GPU_CALLABS` (off by default). Rig: AWS g7e.4xlarge eu-central-1 (RTX PRO 6000 Blackwell Server Edition 96 GB, sm_120, driver 620.70.10,
16 vCPU, 124 GiB), torch 2.14.1+cu130, transformers 5.27.0.dev0, CUDA 13.0 first on PATH. Model `Qwen/Qwen4-35B-A3B-FP8` through `generate()`
(`scripts/r16/qwen_run.py` via part N's `q28.py`): the 89-token lighthouse prompt, a 1-token warm generation, then 8 new tokens, greedy, simulated
profile `nvidia/rtx-pro-6000-server` (the card's own image). Data: `docs/qwen4call-r28-data/`; scripts: `scripts/r28-qwen4call/`.

All numbers below are measured on this rig. Rounds are few (1-2 per variant: one simulator run is 2-15 minutes), so ranges are given, not medians.

## 1. Reproducing b2 (task 1)

b2 = route off, ALL + BIGCARD + MEMTRACK(+USER) + LAUNCHQ + PASSTHRU + LIBS2 + SETTLE2 (part N's `chainb.sh`), on foldn as built here.

| run | whole s | load s | warm s | prefill tok/s | decode tok/s | first decode step s | steady s/token | card / sim launches | side changes, MiB moved | text |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| b2 (first run, cold driver cache) | 198.7 | 95.1 | 46.5 | 46.9 | 0.144 | 26.1 | 3.77 | 230,881 / 460 | 920, 33,431 | "Elise Marchand, who had buried" |
| b2 A/A | 179.7 | 81.0 | 43.3 | 48.2 | 0.148 | 25.0 | 3.70 | 232,506 / 460 | 920, 33,431 | same token ids |
| part N's b2 (us-east-2 rig) | 166.7 | 71.6 | 42.7 | 48.2 | 0.157 | - | ~3.4 | 266,047 / 460 | 920, 33.4 GiB | same token ids |

The token ids are the same run to run (`ids_sha` 6ec06586f5afee40 in every b2 and b2+CALLABS run here, and N's). The number of card launches is not
(230,881 to 266,047 across runs with the same output): see section 7.

## 2. What CALL.ABS.NOINC R14 calls (task 2)

`at::native::reduce_kernel<128,4,ReduceOp<float, func_wrapper_t<float, sum_functor<float,float,float>>, unsigned, float, 4, 4>>` is in
libtorch_cuda.so's sm_120 cubin number 1984 (`cuobjdump --extract-elf`; md5s in `sass/md5.txt`). Its 5,976 instructions hold 17 calls, every one
`CALL.ABS.NOINC Rt` through a register (`sass/red-calls.sass`). Each target register is the 64-bit load `LDC.64 Rt, c[0x4][Rx]` with Rx set by
`MOV Rx, 0x0`. Slot 0 of constant bank 4 is filled by the relocation `.rela.nv.constant4` offset 0 -> `__assertfail` (`sass/reloc-constant4.txt`; the
module's only undefined function). So every call is a failed-assert call (torch's CUDA_KERNEL_ASSERT). `__assertfail` touches nothing on the card that the
simulator keeps in its own format. Turbo has admitted it since section 20 of docs/perf-design/12-host-gpu-turbo.md: a failed assert ends the
kernel with error 710 on the card, as in the simulator, and `VGPU_HOST_GPU_TURBO_OFF=assert` keeps such kernels out.

So the refusal was not about the callee. It was the scan that bounds a register call, `register_call_to_admitted_extern` (vgpu/host_gpu_regcall.hpp)
and its pure walk `register_call_slot` (vgpu/host_gpu.hpp). `scripts/r28-qwen4call/rcprobe.cpp` runs that very function on the engine's own decode of
the section (`sass/probe-reduce-sm120.txt`). It bounds 9 of the 17 calls and refuses 8, and all 8 have one shape, two failed-assert calls back to back:

```
/*159c0*/ MOV R30, 0x0 ;              ... /*15a10*/ LDC.64 R2, c[0x4][R30] ; ... /*15a90*/ LEPC R20, 0x15ab0 ; /*15aa0*/ CALL.ABS.NOINC R2 ;    <- bounded
/*15ab0*/ (return point) ...          ... /*15ad0*/ LDC.64 R14, c[0x4][R30] ; ... /*15bb0*/ LEPC R20, 0x15bd0 ; /*15bc0*/ CALL.ABS.NOINC R14 ;  <- refused
```

The second load's index register was set before the first call. Walking back from the load, the scan crosses the first call's return point, which it
counts as a join (another path could arrive there with any R30) and refuses. nvcc 13.0 emits the same shape for two asserts in one block of a
small kernel, on sm_86 and sm_120 (`scripts/r28-qwen4call/a3.cu`, `sass/probe-a3-sm86.txt`, `probe-a3-sm120.txt`). It is a common form, not torch's own.

**Why admitting it is safe.** When no branch names the instruction after a call (LEPC aside: that is the call's own return address), the only way to
arrive there is the return of that very call. The compiler then reads R30 after the call without writing it, so by the calling convention R30 holds
after the call what it held before. If the crossed call is itself a bounded call to an admitted external function, the second call's slot is known
as surely as the first's. The rule (vgpu/host_gpu_r28_callabs.hpp `r28callabs_slot`):
- clear the join mark at a return point when (a) the instruction before it is a register call that the same rule bounds to an admitted external
  function (`__assertfail`, or `vprintf` with printf admitted), and (b) no branch target other than an LEPC's names it;
- process in code order, then run `register_call_slot` unchanged. That is, it still requires a MOV-immediate index, a 64-bit bank-4 load, no other
  write and no other join.

It is used only when register_call_to_admitted_extern refused the call, and only when the card runs the simulator's own SASS (`mcard.same_as_sim &&
!is_ptx && !use_own`, 0069's condition). The bound is read from the simulator's cubin and its relocations, which describe the card's code only then.
The rule itself does not depend on the architecture. The restriction follows 0069's way and costs nothing on this card (Qwen4 runs the card's own
image).

**How general.** A census with the same functions over every cubin of torch 2.14.1's libtorch_cuda (`rccensus.cpp`):

| | kernels with register calls | register calls | bounded before | bounded with 0085 | kernels fully bounded before | with 0085 |
|---|---:|---:|---:|---:|---:|---:|
| sm_120 cubins (476) | 8,860 | 61,920 | 51,772 | 57,587 | 8,160 | 8,482 |
| sm_86 cubins (475) | 8,679 | 53,264 | 46,538 | 46,976 | 8,361 | 8,475 |
| cubin 1984 alone (sm_120) | 93 | 930 | 642 | 930 | 45 | 93 |

## 3. Patch 0085 and its tests

- `turbo/files/include/vgpu/host_gpu_r28_callabs.hpp`: the switch, the pure rule, the view, and the bank-4 relocation check (a copy of
  register_call_to_admitted_extern's tail).
- `turbo/files/src/runtime/host_gpu_r28_callabs_members.inc`: the hook and the summary line `host_gpu_callabs: on=1 admitted_calls=N kernels=K`.
- `host_gpu.cpp`: 4 lines (two includes, one `else if` after the existing register-call branch, one summary call).
- Unit test `tests/unit/test_turbo_callabs_r28.cpp` (wired in turbo.yml's target list and -R regex). It covers reduce_kernel's shape, the old walk
  refusing it, the crossed call that must itself be bounded, a branch-named return point, the unchanged rest of the walk, a chain of three, the sm_86
  form and the switch.
- Stand-in step 59b of `run_host_gpu_stub.sh`, with new modes `assert2ok` / `assert2fire` of `host_gpu_trap.cu` (two asserts in one block, sm_86):
  - without the switch the kernel is refused (class never, CALL.ABS.NOINC);
  - with it the kernel reaches the stand-in card with the mode-off output;
  - a card failing it with 710 gives the simulator's lines and [device-assert];
  - TURBO_OFF=assert still keeps it out.

Proofs on the rig: `test_turbo_callabs_r28` and `test_host_gpu_logic` pass. `run_host_gpu_stub.sh` on the 0085 tree: rc=0, no FAIL line (default
profile rtx3060, cc 86, so step 59b runs). check.sh: 615 files. 140-file proof: section 6.

## 4. A/B on Qwen4 (task 3)

Same 0085 tree (`call`); b2 = the switch off, b2call = b2 + `VGPU_HOST_GPU_CALLABS=1`; 2 alternating rounds (`ab85.sh`), route off.

| variant | round | whole s | load s | warm s | prefill tok/s | decode tok/s (8 tokens) | first decode step s | steady s/token (tok/s) | card / sim launches | side changes | MiB moved | MiB to card / back | text |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| b2 | 1 | 175.2 | 83.6 | 40.0 | 48.4 | 0.161 | 22.2 | 3.54 (0.28) | 261,458 / 460 | 920 | 33,431 | 114,194 / 36,329 | "Elise Marchand, who had buried" |
| b2call | 1 | 128.1 | 79.5 | 28.5 | 47.9 | 0.532 | 12.2 | 0.165 (6.05) | 231,695 / 0 | 0 | 0 | 113,322 / 3,800 | same token ids |
| b2 | 2 | 153.6 | 77.1 | 24.7 | 47.5 | 0.160 | 22.0 | 3.63 (0.28) | 259,840 / 460 | 920 | 33,431 | 114,194 / 36,329 | same token ids |
| b2call | 2 | 114.0 | 72.3 | 24.4 | 48.4 | 0.668 | 9.5 | 0.160 (6.24) | 259,912 / 0 | 0 | 0 | 113,322 / 3,800 | same token ids |
| b2call (profiled, py-spy attached during step 2) | - | 118.9 | 72.1 | 26.6 | 46.9 | 0.522 | 12.5 | 0.159 (6.28) | 265,628 / 0 | 0 | 0 | 113,322 / 3,800 | same token ids |
| native (torch on the card) | - | 109.9 | 66.6 | 27.6 | 656 | 0.743 | 8.9 | 0.094 (10.6) | - | - | - | - | "Elise Halvorsen, who had" |
| cpu (0085 tree, no card) | - | 931.0 | 125.9 | 561.7 | 0.61 | 0.075 | - | - | 0 / all | - | - | - | "Elise Marchand, who had lost" |

(First decode step = TOKEN 2 - TOKEN 1; steady = (TOKEN 8 - TOKEN 2) / 6, from the TOKEN lines, `steady.py`.)

What it says:
- With CALLABS nothing is left in the simulator: refused_never 460 -> 0, `host_gpu_callabs: admitted_calls=8 kernels=1`. The 920 side changes and
  33.4 GiB moved are gone, and 32.5 GiB less comes back from the card.
- Whole run 175.2 / 153.6 -> 128.1 / 114.0 s (27% and 26% less, the same round's pairs).
- Steady decode 3.54-3.63 -> 0.160-0.165 s/token: **22x**. Over the 8 tokens with the first step included, 0.16 -> 0.53-0.67 tok/s.
- Prefill unchanged (47.5-48.4 tok/s): the 460 launches were all in decode.
- Text: CALLABS gives b2's token ids in every run. b2 and cpu differ at the 8th token ("buried" / "lost"); native differs from both at the name.
  This round has no verify-switch figure for Qwen4 (section 8).
- Against native: steady decode 0.160 vs 0.094 s/token (native 1.7x faster), whole run 114-128 vs 110 s, prefill 48 vs 656 tok/s (14x).

**What the first decode step spends (9.5-12.5 s, most of decode now).** py-spy dumps every 0.5 s between TOKEN 1 and TOKEN 2 (`step2/`,
`dumps.py`):
- b2call: 12 of 12 samples are in `triton.testing.do_bench` under `Autotuner.run` (synchronize, Event.elapsed_time). That is the autotuner of
  `_w8a8_block_dynamic_fp8_matmul_batched` timing its configs for the decode shape, which the 1-token warm generation never ran.
- Native: 7 of 8 samples are the same autotuner (one is a Triton compile), and its first decode step is 8.9 s.

So it is the workload's own autotuning, paid natively too. It is not module loads, library start or memory placement (`host_gpu_jit jit_s` 0.015 s,
0 side changes). The autotune results do not persist between processes. Triton's autotune result cache (TRITON_CACHE_AUTOTUNING) or a warm-up that
reaches a decode step would move it out of the timed part: not tested.

## 5. Recommendation

Default VGPU_HOST_GPU_CALLABS=1 at fold time. It only turns refusals into admissions of a callee turbo already admits (`__assertfail`), only on the
card's own image. Every Qwen4 row is faster with it, with the same text, and the 140-file proof is unchanged (section 6). The census says it also
helps other torch reductions (322 more sm_120 kernels fully bounded). It is also what lets route2 learn the card for Qwen4: without it a refused kernel rules the card out for good
(section 7).

## 6. 140-file proof

`scripts/r28-qwen4call/prove85.sh` (scripts/r27/prove65.sh's way: scripts/r6prove/prove.sh, 16 whole programs and the 19 bench_turbo kernels,
simple and turbo, D2H hashes and counters, no card): foldn (base) against the 0085 tree with the switch unset and with `VGPU_HOST_GPU_CALLABS=1`.

    RESULT base against off: files=140 different=0 empty_hash_files=0 rc_nonzero_base=0 rc_nonzero_off=0
    RESULT base against on: files=140 different=0 empty_hash_files=0 rc_nonzero_base=0 rc_nonzero_on=0

(`prove85/`.)

## 7. Router on Qwen4 (task 4)

Tree `route-tree` = this branch's 0085 tree plus origin/r28-route2 6affc138's files (the route2 header, members and test, and its changes to
host_gpu_r27_route.hpp, the two members files and test_turbo_ptx_card). Its 0078 does not apply after the fold (0071-0081 moved its host_gpu.cpp
hunks). It was regenerated after 0085 as a local `0099-route2-after-fold.patch` (kept as data in `scripts/r28-qwen4call/`, not in this branch's
turbo/patches): its include and its library-rule hunk placed by hand next to 0080's `r28torchk_no_rule`, and its stand-in step left out. Part AB's
crash fix (origin/r28-trialcost 0bdf36e9: `r26_thread_enter()` after `start_ready`) is already in this tree: the fold's 0071 makes the same call at
the same place. No run crashed. `test_turbo_route2_r28` and `test_turbo_callabs_r28` pass on this tree.

Series (`route85.sh`, `route85x.sh`): `VGPU_HOST_GPU_ROUTE2=1`, a fresh `VGPU_HOST_GPU_ROUTE_DIR` per series kept across its runs, **no ALL**, with
b2's other switches (BIGCARD MEMTRACK(+USER) LAUNCHQ PASSTHRU LIBS2 SETTLE2). Series `nocall` has CALLABS off, series `call` has
`VGPU_HOST_GPU_CALLABS=1`. One run at a time on the whole rig. The tables after every run are in `route85/routedir-*`.

| run | series nocall: plan, policy | whole s | decode tok/s | text | series call: plan, policy | whole s | decode tok/s | text |
|---|---|---:|---:|---|---|---:|---:|---|
| 1 | cold (explores, settles on cpu) | 920.3 | 0.075 | cpu's ("...lost") | cold (explores, settles on cpu) | 913.1 | 0.074 | cpu's |
| 2 | steady cpu | 890.5 | 0.075 | cpu's | steady cpu | 887.9 | 0.076 | cpu's |
| 3 | trial default; **reduce_kernel refused: card ruled out** | 893.1 | 0.075 | cpu's | trial default | 889.4 | 0.075 | b2's ("...buried") |
| 4 | trial cpu (second price) | 890.2 | 0.075 | cpu's | **trial card**: 228,917 card / 63 sim launches, 0 side changes | **123.6** | 0.535 (steady 6.15 tok/s) | b2's |
| 5 | **choice default** (settled: cpu 888.0 s, default 884.9 s, card out) | 887.2 | 0.075 | cpu's | trial default again (ref card), not ended | 886.9 | 0.076 | cpu's |
| 6 | - | | | | trial cpu (ref card): **ended at unit 512**, 9.4 s behind; rest on the card (225,573 card / 511 sim) | 134.9 | 0.538 (steady 6.01 tok/s) | b2's |
| 7 | - | | | | **choice card** (230,376 card / 63 sim, 0 side changes) | **122.9** | 0.529 (steady 6.09 tok/s) | b2's |

(Run 1's prefill is 0.53 tok/s in both series against 0.62 in the steady runs: its exploring windows.)

**Without CALLABS the router can never learn the card for Qwen4.** route2 rules the card policy out for good when turbo refuses a kernel of the
program (`Session::refused`, `kLostRefused`; round 28 part M's case of a 652 s card trial against 4.2 s). Qwen4's one refused kernel (460 of
~260k launches) is seen in run 3, the first run that asks the card about reduce_kernel; runs 1-2 under cpu never do. The record then holds card
`lost=2`, and the plan goes on to price cpu again. Yet b2 (the card policy with that kernel in the simulator, 920 side changes) is 154-199 s against
888-893 s for cpu and default. The rule that is missing is a price for the refusal instead of a ban: try the card once, priced with its side
changes (0067's SideChanges), and rule it out only when that run loses. Or, as here, admit the kernel.

**With CALLABS the card is found at run 4 but not yet chosen at run 5.** After run 4 the record prices card 122.2 s, default 887.1 s, cpu 885.7 s
(each n=1). route2's plan then prices "once more each policy whose one priced run lost" (a first run pays cold caches), in the order default, card,
cpu: run 5 is the default's second run, and "the default's second run is never ended" (Session::take, `again`), so it is a whole 887 s run
although it is 7x behind the card's profile from its first checkpoint. Run 6 is cpu's second trial (bounded against the card), and run 7 is the
first choice. Measured: run 6's cpu trial ended at unit 512 (9.4 s behind the card's profile) and finished on the card in 134.9 s, which
counts cpu as ended (`aborted=1`, out). Run 7 is `plan=choice policy=card` at 122.9 s, the same as b2+CALLABS with the router off (114-128 s).
The final table: card n=2 wall 121.6 s, default n=2 884.6 s, cpu n=1 ended. **So with CALLABS route2 learns the all-card policy, at run 7.**
Training cost 5 x ~890 s + 123.6 + 134.9 s = about 79 min.

The text of a default run is not fixed: series call's run 3 (default) gave b2's text ("...buried", 6ec06586f5afee40) and its run 5 (default)
gave cpu's ("...lost", 098d3dadb8dc25b6). Series nocall's default runs 3 and 5 both gave cpu's. Default moves ~5.1 GiB to the card and 1.2 GiB back
in these runs, so some products run on the card; which ones is not fixed run to run. Not looked into further.

**Run 4 itself** (the card trial, 123.6 s) is as fast as b2+CALLABS route-off (114-128 s). The order is fixed by
route2's plan: a cold run, then the steady policy the cold run settled on, then default, card, cpu trials in that order. Two 890 s runs (steady cpu,
trial default) come before the card is ever tried, because the cold run explores no card window (score_card=0.000 in both series: its windows
compare default, cpu and mix). A cold first run that tried one card window, or a trial order that puts the card before a second slow policy when
the cold run's units are mostly simulator time, would reach it at run 2.

Rules missing for Qwen4, in the order they cost: (1) a refused kernel bans the card instead of pricing it (without CALLABS: never learned);
(2) the default's second run is never bounded (run 5: 887 s while 7x behind the card from the first checkpoint); (3) the cold run explores no
card window, and the steady policy and default are priced before the card (runs 2-3: 2 x ~890 s). Without (2) and (3) the card would be
chosen at run 3 or 4, not at run 7.

**TORCHK's no_rule (part N's b3: engaged=0 no_rule=1).** `no_rule=1` is the switch's value, not a count. Engagement (`r28torchk_lib`) is asked only
from `Runtime::lib2_call`, the library families of patch 0073 (cuDNN, cuFFT, cuSOLVER, cuSPARSE). Qwen4's library calls are all cuBLAS / cuBLASLt
products through 0061's `lib_call` (`host_gpu_gemm: card=5805`), which never asks it. So TORCHK cannot engage on this model. The missing rule is
the same engagement after the first 0061 product the card computed.

## 8. Not tested

- The verify switch on Qwen4 with CALLABS (no words-compared figure); text and token ids are the only output check. One b2+CALLABS run under
  `VGPU_HOST_GPU_VERIFY=1` was started (`verify85.sh`) and stopped by hand after 3.5 min: weight loading had slowed to 7.3 s per tensor
  (21 of 1,389 tensors), a projected load of over 2 h; its log is `logs/verify85/`.
- More than 2 rounds per variant; the whole-run figures move 10-20 s run to run (load 72-95 s).
- A card that is not the simulated profile's own generation (0085 does nothing there by its rule).
- The census counts calls bounded, not launches: only reduce_kernel<128,4,sum_float> was measured in a program.
- Why the card launch count varies run to run with identical output (230,881-265,628).
