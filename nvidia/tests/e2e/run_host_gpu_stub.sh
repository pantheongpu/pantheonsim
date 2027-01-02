#!/usr/bin/env bash
# The host-GPU mode's start-up (include/vgpu/host_gpu.hpp should_offload_with_start; src/runtime/host_gpu.cpp await_start), tested with a stand-in driver
# (host_gpu_stub_driver.c) so that it runs on every machine, card or not. What it pins:
#   1. a program with no launch worth a card (a kernel outside the exact set, or a launch of a few warps) never loads the driver: no call reaches it;
#   2. the driver starts only when a launch has been decided to go to the card: the simulated launches before it do not wait for a driver start (the stub
#      sleeps STUB_INIT_MS in cuInit, as the real driver's context creation takes ~150 ms). VGPU_HOST_GPU_START_COST=0 (no start charged in the decision) is
#      what steps 2 to 5 use to reach the card path in a program that runs for a fraction of a second; step 7 pins the charge itself;
#   3. the card path is reached later (the stub's module load is called), and the program's output is the one it prints with the mode off;
#   4. the division idiom (include/vgpu/host_gpu.hpp division_idiom_only, on the SASS nvcc really emits for a / b): with VGPU_HOST_GPU_DIV=1 a kernel that is
#      a division reaches the card path; without it, or with a bare rcp.approx or an EX2 beside the division, it never does (not even the driver's start);
#   6. device memory outside the allocation table (a block of the kernel heap in use) keeps every launch off the card, not even the driver starts (the
#      card holds only the table, so a pointer into that memory would read what it never got);
#   5. a driver that cannot start says "mode off" once, the program's output is unchanged and no later launch calls the driver again;
#   7. the decision charges the driver start (sp43): with a start cost no launch can repay, a program whose every launch is in the exact set and big enough to
#      be a candidate never calls the driver, and its output is the mode-off output;
#   8. ... and buys it once the program has spent as much simulating as the start costs (the ski-rental account): with a start cost of half the first launch's
#      time, no single launch can repay it (the estimate is at most the first launch's time, the rule needs it above the cost plus the card path, twice over) but the
#      time already spent can, so the driver starts at the first launch that has an estimate;
#   9. VGPU_QUIET=1 silences the end-of-run summary only when nobody asked for it: with VGPU_HOST_GPU_VERIFY or VGPU_HOST_GPU_LOG set the summary lines
#      ("host_gpu: N launches ran on the card", "host_gpu_verify: in_set_identical=...") still reach stderr, and with neither set nothing is printed.
# Turbo mode (VGPU_HOST_GPU=turbo, docs/perf-design/12-host-gpu-turbo.md), with the same stand-in driver:
#  10. the kernels exact mode keeps for their numerics (expf, a bare rcp.approx, a division beside an expf) reach the card path in turbo mode, and the
#      output is unchanged (the stand-in refuses the module, so the simulator runs them);
#  11. turbo mode prints the two lines for scripts (host_gpu_turbo:, host_gpu_refusals:); exact mode prints them only with VGPU_HOST_GPU_LOG;
#  12. a float atomic with a returned value and a compare-and-swap reach the card path (Round sp66: admitted by default), and stay in the simulator (one
#      host_gpu_refused line, class=atomics) with VGPU_HOST_GPU_ATOMICS=0; an integer atomic is admitted, and VGPU_HOST_GPU_TURBO_OFF=atomics / =mufu
#      keep their classes out (class=off);
#  13. a tolerance, an off-list or a mode that cannot be read turns the mode off with a message, and nothing reaches the driver;
#  14. VGPU_HOST_GPU_VERIFY=1 in turbo mode compares by tolerance: with a stand-in card that computes nothing (STUB_CARD_OK=1) the compare reports words
#      outside tolerance, per kernel and in the summary, lists at most three launches of a kernel without VGPU_HOST_GPU_LOG, and the program's output is the
#      simulator's;
#  15. a launch that does not come back from the card (STUB_SYNC_MS) ends the process with status 124 and a message after VGPU_HOST_GPU_TIMEOUT seconds.
#  16. the simulator's launch of a verify run is not disturbed by the card copy of the launch before it: an integer reduction onto 64 contended words gives
#      the mode-off sums under VGPU_HOST_GPU_VERIFY=1 with 4 host threads, in both modes, five times over (the card copy used to stay valid through the
#      simulator's launch, whose atomics then went through the gate and lost updates).
#  17. the first blocks of a launch, timed in a forked copy of the process (Round sp60b): a launch they say is long is sent to the card; when the card
#      refuses it the simulator runs it and the output is the mode-off output (nothing the copy did is in the program's memory);
#  18. ... and when the card takes it, the card is sent the memory as it was before the launch: against a stand-in that keeps memory and computes nothing
#      (STUB_CARD_OK=1 STUB_KEEP_MEMORY=1) the program prints what the program that launches nothing prints;
#  19. a launch its first blocks say is short stays in the simulator and the driver is never touched;
#  20. a process too young to afford a sample is not sampled (VGPU_HOST_GPU_FIRST_BIG=0; by default only a launch of 65,536 threads or more is, once), and VGPU_HOST_GPU_SAMPLE=log sends nothing.
#  21. progress inside the blocks (Round sp61): a launch on 8 blocks whose threads loop long is sampled inside its blocks (its line says inside=1) and
#      sent; the stand-in refuses it and the output is the mode-off output;
#  22. ... against a stand-in that keeps memory and computes nothing, the program prints what the program that launches nothing prints;
#  23. the same kernel with a short loop is sampled inside its blocks and stays, and the driver is never touched.
#  24. a launch while the card holds the live memory (Round sp65, include/vgpu/host_gpu.hpp streak_offload): against a stand-in that keeps memory and
#      computes nothing, `streak`'s short `bump` launches after the first two follow `scramble` to the card (the counters read 2, not 8; the log says why, and
#      host_gpu_streak counts them), in both modes;
#  25. ... and with VGPU_HOST_GPU_STREAK=0 they stay in the simulator (the counters read 8, nothing is counted);
#  26. when the program reads the memory back between the two (`streakread`), the card holds nothing the simulator does not and `bump` stays.
#  27. a launch on a grid of 0 blocks while the card holds the memory gets the simulator's error, as with the mode off, and never reaches the card.
#  28. (Round sp67) a verify run pushes again only the chunks whose card bytes differed from the simulator's after the last launch, and the chunks the host
#      wrote since: an allocation no kernel touches goes to the card once, a host memset of part of it goes again, and the output is the mode-off output.
#  29. (Round sp68) the square root idiom (include/vgpu/host_gpu_idiom.hpp, on the SASS nvcc emits for sqrtf): with VGPU_HOST_GPU_SQRT=1 a kernel that is a
#      square root reaches the card path, and one with a square root and a division only with VGPU_HOST_GPU_DIV=1 as well; without the switch, or with a
#      bare rsqrtf, the driver is never touched; the output is the mode-off output.
# What the mode costs a program whose launches stay in the simulator (pantheonsim #662, #660; host_gpu_overhead.cu):
#  45. 50 large kernels launched once each, and one kernel launched 5000 times, in both modes: nothing reaches the driver, the program prints what it prints
#      with the mode off, and the scan says the same of the code as before it was made cheaper (no loop in any of the 50 kernels; a loop in `acct`).
# What a module holds besides code (Round sp66; host_gpu_vars.cu, one module with __device__ and __constant__ variables, string literals, vprintf,
# malloc/free and assert):
#  30. kernels that use the module's variables (by name, and through a pointer from cudaGetSymbolAddress) reach the card path in both modes, and the
#      image the card is given has no relocation left against a variable (the mode applied them with the simulator's addresses); the output is unchanged;
#  31. ... and on a stand-in card that loads it (a verify run), the card's constant bank is looked up (cuModuleGetGlobal) and filled from the window
#      (cuMemcpyDtoD) before the first launch, and the output is the simulator's;
#  32. a kernel that prints reaches the card path in turbo mode, not in exact mode nor with VGPU_HOST_GPU_TURBO_OFF=printf; the output is unchanged;
#  33. a live texture object no longer keeps the device's launches off the card; the kernel that fetches through it stays (class never);
#  34. a kernel that calls malloc, free and assert never reaches the driver, in either mode;
#  35. a kernel that calls a device function of another section (host_gpu_rdc.cu, -rdc=true: an absolute call) reaches the card path in turbo mode,
#      whose scan follows the call into the callee's code, and not in exact mode; the output is unchanged;
#  36. a kernel launched from a CUDA graph reaches the card path in both modes; the output is unchanged.
# The driver start of a program of many short launches (Round sp69; include/vgpu/host_gpu.hpp start_share_launches):
#  37. `many` launches one kernel 400 times, each launch about a hundredth of the start cost it is given (read from a run whose cost is never repaid):
#      no launch saves the share of the start a launch must save by itself (a 50th), but once the simulator has run the kernel 200 times the start
#      must only be repaid within as many launches again, and the driver starts; with VGPU_HOST_GPU_START_REPEATS=0 (the rule before) it is never
#      touched, nor is it by `manyfew`, the same program with 150 launches (which would repay the start as well, but are too few to say that as many
#      follow); the output is the mode-off output in each.
# Bounded blocks (Round sp75; include/vgpu/host_gpu.hpp kSampleBlockSeconds, vgpu/exec/launch.hpp part_block_limit):
#  38. `slow` launches one kernel once on 256 blocks, each of which takes longer than the whole wait for a sample's copy (the rounds are set from a
#      timed run so that a block takes about 80 ms): the copy stops its first block at the limit and answers (the sample's line says unfinished=1),
#      the launch is sent, and against a stand-in that keeps memory and computes nothing the program prints what `slownone`, which launches nothing,
#      prints;
#  39. ... and with VGPU_HOST_GPU_SAMPLE_BLOCK=0 (the rule before) the copy does not answer, the driver is never touched and the output is the
#      mode-off output;
#  40. `slowfew`, the same work on 96 blocks in a kernel whose loop counts by a parameter (a grid the sample of whole blocks does not take, of
#      a kernel with no loop the sample inside the blocks follows), is sampled by bounded blocks (small=1) and sent, the memory left as it was; with VGPU_HOST_GPU_SAMPLE_BLOCK=0 it is not
#      sampled at all and the driver is never touched.
# A sample once the driver is up (Round sp76; include/vgpu/host_gpu.hpp sample_allowed, src/runtime/host_gpu.cpp sample_plan and sample_copy_begin):
#  41. `two` launches two kernels once each, both on blocks that outlast the wait, beside 64 MiB no kernel touches. The first is sampled and sent
#      and starts the driver; the second is sampled with the driver up (after_driver=1): what only the card held is pulled before the fork, the
#      copy answers, and the launch is sent. Against a stand-in that keeps memory and computes nothing the program prints what `twonone`, which
#      launches nothing, prints;
#  42. ... and with VGPU_HOST_GPU_SAMPLE_STARTED=0 (the rule before) the second kernel is not sampled ("the driver has been started"), the
#      simulator runs it on the memory the card left, and the program prints what `twob`, which launches the second kernel alone, prints;
#  43. `twoshort`, whose second kernel runs two rounds, is sampled with the driver up and kept (its estimate is far under the card path of 64 MiB):
#      one launch reaches the card, and the program prints what `twoshortb` prints;
#  44. against the stand-in that refuses every module, `two` is sampled twice, the second time with the driver up, and prints the mode-off output.
# The program history (Round 9; include/vgpu/host_gpu_history.hpp), steps 58 to 62:
#  58. without VGPU_HOST_GPU_HISTORY nothing is read or written; 59. run 1 (no record) uses the card and leaves a candidate, run 2 stays in the simulator and leaves tiny, run 3 keeps off the
#      driver; 60. a hold gives up at its budget and the record says long; 61. a kernel that failed on the card is kept in the simulator from its first launch, the driver unstarted;
#      62. a corrupt, truncated, foreign or directory-shaped file is no history, and exact mode and FIT=0 never read it. The output is the mode-off output in each;
#  63. turbo mode asks the driver for one work queue (CUDA_DEVICE_MAX_CONNECTIONS=1) and, with a history directory, keeps the driver's compile cache beside it, each unless the user set the
#      variable (the stand-in driver writes what it reads at cuInit to $STUB_LOG.env); exact mode does neither;
#  64. ... and takes it out of the environment again once the driver has read it (docs section 27), so a child of the program does not inherit it; a user's value, an empty one too, is kept.
# Every kernel the card can run (round 26 part C, patch 0060):
#  65. with the wrapper's size policy, a small launch reaches the card path with VGPU_HOST_GPU_ALL=1; without it (the default) the policy keeps it and it counts as too small.
#  77. (round 28 part U) pass-through (VGPU_HOST_GPU_PASSTHRU=1 with VGPU_HOST_GPU_ALL=1): entered after a run of card launches, the later launches sent by
#      the state itself, left when a launch is the simulator's; the driver's launches and the program's output are the ones without the switch.
#  83. (round 28 part AA) VGPU_HOST_GPU_PREFILL120=1: a device-to-host copy of memory the card alone holds is read from the card into the program's
#      buffer (nothing comes back into the simulator's memory for it); the output is the one without the switch, also when the card's read fails.
#  93. (round 29 part C) VGPU_HOST_GPU_THIN=1: a host-to-device copy and a device-to-device copy into memory the card holds are queued on the card
#      (no wait, no pull, no push); the output is the one without the switch, also when the card refuses the queued copy.
#  67. the router (round 27 part J): VGPU_HOST_GPU_ROUTE=card / cpu / the default / VGPU_HOST_GPU_ALL set; the output unchanged.
#  69. the card-local sm_90 forms (round 28 part M): with VGPU_HOST_GPU_BIGCARD=1 the sm_90 ELECT kernel of step 47, whose image the card runs as the simulator's own,
#      is admitted and reaches the card; without the switch it stays class never; the output unchanged.
#  86. (round 28 part AD) under VGPU_HOST_GPU_ALL=1 the MXFP4 decode kernel is kept in the simulator by round 18's order switch and the census names
#      it (host_gpu_ergocard: order_fp4); with VGPU_HOST_GPU_ERGOCARD=1 every launch goes to the card; without ALL the switch is not engaged.
#  75. the cold start (round 28 part S): with VGPU_HOST_GPU_COLD=1 a PTX module is given to the driver a kernel at a time, on a worker; a launch whose
#      kernel is not compiled yet stays in the simulator without waiting (VGPU_HOST_GPU_COLD_WAIT=0) or waits for that one kernel (=1); a kernel's text
#      the driver refuses is tried again as the whole module; without the switch the module is loaded whole, as before; the output unchanged.
set -uo pipefail
export VGPU_HOST_GPU_DEFAULTS="${VGPU_HOST_GPU_DEFAULTS:-0}"   # (round 28 fold, patch 0090: each step pins its switches against the old defaults; step 90 of run_host_gpu_stub.sh runs the new ones)
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
[[ -n "$cc" && -n "$mp" ]] || { echo "FAIL: cannot read the compute capability and SM count of $yaml"; exit 1; }
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} )) || { echo "SKIP: libvgpucudart not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
nvv="$("$nvcc_bin" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1\2/p')"
# Nine checks below were written against the code the CUDA 13 toolkit makes (the PTX version it writes, how an assert is compiled, what a fatbin holds).
# With an older nvcc they are printed and not counted (issue 849).
tk13_fail() { if (( nvv >= 130 )); then fails=1; else echo "  (not counted with nvcc $nvv: this check is written for the CUDA 13 toolkit)"; fi; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
# The simulator loads the card driver with RTLD_DEEPBIND, which the sanitizer runtimes refuse to dlopen.
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-stub.XXXXXX")"
export VGPU_HOST_GPU_ROUTE_DIR=off   # (round 27 part J: no route table under $HOME; step 67 gives its own)
trap 'rm -rf "$work"' EXIT
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_lazy.cu" "$root/nvidia/tests/e2e/host_gpu_lazy_heap.cu" -o "$work/prog" || { echo "FAIL: does not compile"; exit 1; }
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_vars.cu" -o "$work/vars" || { echo "FAIL: host_gpu_vars.cu does not compile"; exit 1; }
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -rdc=true -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_rdc.cu" "$root/nvidia/tests/e2e/host_gpu_rdc_fn.cu" -o "$work/rdc" || { echo "FAIL: host_gpu_rdc.cu does not compile"; exit 1; }
# (turbo fit, steps 45 to 52: the same program built for the architectures the stand-in card is told to be, and as PTX only)
if [[ "$cc" == 86 ]]; then
  fitsrc="$root/nvidia/tests/e2e/host_gpu_fit.cu"
  nvf=(-std=c++17 -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim"))
  "$nvcc_bin" "${nvf[@]}" -arch=sm_86 "$fitsrc" -o "$work/fit" || { echo "FAIL: host_gpu_fit.cu does not compile for sm_86"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -arch=sm_90 "$fitsrc" -o "$work/fit90" || { echo "FAIL: host_gpu_fit.cu does not compile for sm_90"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 "$root/nvidia/tests/e2e/host_gpu_vars.cu" -o "$work/vars80" || { echo "FAIL: host_gpu_vars.cu does not compile for sm_80 and sm_86"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -arch=sm_86 "$root/nvidia/tests/e2e/host_gpu_coop.cu" -o "$work/coop" || { echo "FAIL: host_gpu_coop.cu does not compile for sm_86"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -arch=sm_89 "$fitsrc" -o "$work/fit89" || { echo "FAIL: host_gpu_fit.cu does not compile for sm_89"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -DFIT_NO_ELECT -gencode arch=compute_90,code=compute_90 "$fitsrc" -o "$work/fit90p" || { echo "FAIL: host_gpu_fit.cu does not compile as PTX for compute_90"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -DFIT_NO_ELECT -DFIT_GDC -gencode arch=compute_90,code=compute_90 "$fitsrc" -o "$work/fit90g" || { echo "FAIL: host_gpu_fit.cu does not compile as PTX for compute_90 with griddepcontrol"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -DFIT_NO_ELECT -DFIT_STM -gencode arch=compute_90,code=compute_90 "$fitsrc" -o "$work/fit90s" || { echo "FAIL: host_gpu_fit.cu does not compile as PTX for compute_90 with stmatrix"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -arch=sm_80 "$fitsrc" -o "$work/fit80" || { echo "FAIL: host_gpu_fit.cu does not compile for sm_80"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -gencode arch=compute_75,code=compute_75 "$fitsrc" -o "$work/fit75p" || { echo "FAIL: host_gpu_fit.cu does not compile as PTX for compute_75"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -DFIT_NO_ATOM -gencode arch=compute_75,code=compute_75 "$fitsrc" -o "$work/fit75r" || { echo "FAIL: host_gpu_fit.cu does not compile as PTX for compute_75 without the float atomic"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -gencode arch=compute_86,code=compute_86 "$root/nvidia/tests/e2e/host_gpu_vars.cu" -o "$work/varsp" || { echo "FAIL: host_gpu_vars.cu does not compile as PTX"; exit 1; }
  trapsrc="$root/nvidia/tests/e2e/host_gpu_trap.cu"
  "$nvcc_bin" "${nvf[@]}" -arch=sm_86 "$trapsrc" -o "$work/trap" || { echo "FAIL: host_gpu_trap.cu does not compile"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -gencode arch=compute_86,code=compute_86 "$trapsrc" -o "$work/trapall" || { echo "FAIL: host_gpu_trap.cu does not compile as PTX"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -DNO_ASSERT -gencode arch=compute_86,code=compute_86 "$trapsrc" -o "$work/trapp" || { echo "FAIL: host_gpu_trap.cu does not compile as PTX"; exit 1; }
  "$nvcc_bin" "${nvf[@]}" -DNO_ASSERT -DREFERENCE_VAR -gencode arch=compute_86,code=compute_86 "$trapsrc" -o "$work/trappr" || { echo "FAIL: host_gpu_trap.cu does not compile as PTX with a referenced variable"; exit 1; }
fi
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_overhead.cu" -o "$work/ovh" || { echo "FAIL: host_gpu_overhead.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$root/nvidia/tests/e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
init_ms=2000
fails=0
run() {   # <tag> <program argument> [env...]: stdout in $work/<tag>.out, stderr in $work/<tag>.err, driver calls in $work/<tag>.log
  local tag=$1 arg=$2
  shift 2
  : > "$work/$tag.log"
  rm -f "$work/$tag.log.env"
  # (VGPU_HOST_GPU_SAMPLE=0: steps 1 to 16 pin the rules that decide BEFORE a launch runs, as they were before launches were sampled; steps 17 to 20
  # switch the sampling back on, their own assignment coming later on the command line.)
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=$init_ms \
      VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_SAMPLE=0 "$@" "$work/${PROG:-prog}" "$arg" > "$work/$tag.out" 2> "$work/$tag.err"
}
calls() { sort "$work/$1.log" | uniq -c | tr -s ' ' | tr '\n' ';'; }
for arg in big small mufu; do
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" "$arg" > "$work/off_$arg.out" 2> "$work/off_$arg.err" || { echo "FAIL: the $arg run with the mode off failed"; tail -5 "$work/off_$arg.err"; exit 1; }
done
# 1. nothing worth a card: the driver is never touched.
for arg in small mufu; do
  run "on_$arg" "$arg" VGPU_HOST_GPU=exact || { echo "FAIL: the $arg run with the mode on failed"; tail -5 "$work/on_$arg.err"; fails=1; }
  [[ ! -s "$work/on_$arg.log" ]] || { echo "FAIL: the $arg program (nothing worth a card) reached the driver: $(calls "on_$arg")"; fails=1; }
  diff -q "$work/off_$arg.out" "$work/on_$arg.out" > /dev/null || { echo "FAIL: the mode changes the output of $arg"; fails=1; }
  grep -q "mode off" "$work/on_$arg.err" && { echo "FAIL: $arg: the mode said it was off: $(grep 'mode off' "$work/on_$arg.err" | head -1)"; fails=1; }
done
# 2 and 3. a launch worth a card: the driver starts, and the simulator does not wait for it.
# (VGPU_HOST_GPU_NO_FIRST_LAUNCH=1: the first-launch rule would send the very first launch of this looping kernel to the card, which has to wait for the driver by
# definition; what this test pins is that the simulated launches before the history rule sends one do not wait for it.)
run on_big big VGPU_HOST_GPU=exact VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 || { echo "FAIL: the big run with the mode on failed"; tail -5 "$work/on_big.err"; fails=1; }
diff -q "$work/off_big.out" "$work/on_big.out" > /dev/null || { echo "FAIL: the mode changes the output of the big program"; fails=1; }
grep -q '^cuInit$' "$work/on_big.log" || { echo "FAIL: a launch worth a card did not start the driver: $(calls on_big)"; fails=1; }
grep -q '^cuModuleLoadData$' "$work/on_big.log" || { echo "FAIL: no launch reached the card path (the stand-in's module load): $(calls on_big)"; fails=1; }
first="$(sed -n 's/^first_launch_ms=\([0-9]*\).*/\1/p' "$work/on_big.err" | head -1)"
[[ -n "$first" ]] || { echo "FAIL: the program printed no first_launch_ms"; fails=1; first=0; }
(( first < init_ms / 2 )) || { echo "FAIL: the first launch took $first ms: it waited for a driver start of $init_ms ms"; fails=1; }
# 4. the division idiom.
for arg in div rcp divexp; do
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" "$arg" > "$work/off_$arg.out" 2> "$work/off_$arg.err" || { echo "FAIL: the $arg run with the mode off failed"; exit 1; }
  run "div0_$arg" "$arg" VGPU_HOST_GPU=exact VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 || { echo "FAIL: the $arg run failed"; fails=1; }
  [[ ! -s "$work/div0_$arg.log" ]] || { echo "FAIL: $arg reached the driver without VGPU_HOST_GPU_DIV: $(calls "div0_$arg")"; fails=1; }
  run "div1_$arg" "$arg" VGPU_HOST_GPU=exact VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_DIV=1 || { echo "FAIL: the $arg run with the idiom on failed"; fails=1; }
  diff -q "$work/off_$arg.out" "$work/div1_$arg.out" > /dev/null || { echo "FAIL: the idiom changes the output of $arg"; fails=1; }
  if [[ $arg == div ]]; then
    grep -q '^cuModuleLoadData$' "$work/div1_div.log" || { echo "FAIL: a plain division did not reach the card path with VGPU_HOST_GPU_DIV=1: $(calls div1_div)"; fails=1; }
  else
    [[ ! -s "$work/div1_$arg.log" ]] || { echo "FAIL: $arg (not only a division) reached the driver with VGPU_HOST_GPU_DIV=1: $(calls "div1_$arg")"; fails=1; }
  fi
done
# 5. a driver that cannot start.
run on_bad big VGPU_HOST_GPU=exact VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 STUB_FAIL_INIT=1 || { echo "FAIL: the run with a failing driver failed"; tail -5 "$work/on_bad.err"; fails=1; }
diff -q "$work/off_big.out" "$work/on_bad.out" > /dev/null || { echo "FAIL: a driver that cannot start changes the output"; fails=1; }
n="$(grep -c 'cuInit failed; mode off' "$work/on_bad.err")"
(( n == 1 )) || { echo "FAIL: expected exactly one 'cuInit failed; mode off' line, got $n"; fails=1; }
! grep -q '^cuModuleLoadData$' "$work/on_bad.log" || { echo "FAIL: a launch reached the card after the driver failed to start"; fails=1; }
# 6. the kernel heap in use: the same program as `big` after a kernel that leaks a heap block.
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" heap > "$work/off_heap.out" 2> "$work/off_heap.err" || { echo "FAIL: the heap run with the mode off failed"; tail -5 "$work/off_heap.err"; exit 1; }
run on_heap heap VGPU_HOST_GPU=exact VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 || { echo "FAIL: the heap run with the mode on failed"; tail -5 "$work/on_heap.err"; fails=1; }
diff -q "$work/off_heap.out" "$work/on_heap.out" > /dev/null || { echo "FAIL: the mode changes the output of the heap program"; fails=1; }
[[ ! -s "$work/on_heap.log" ]] || { echo "FAIL: a launch went to the card while the kernel heap held a block: $(calls on_heap)"; fails=1; }
# 7. the decision charges the driver start: a cost of 1000 s is never repaid, so neither the history rule nor the first-launch rule may start the driver.
for arg in big; do
  run "cost_$arg" "$arg" VGPU_HOST_GPU=exact VGPU_HOST_GPU_START_COST=1000 || { echo "FAIL: the $arg run with a start cost of 1000 s failed"; tail -5 "$work/cost_$arg.err"; fails=1; }
  [[ ! -s "$work/cost_$arg.log" ]] || { echo "FAIL: $arg reached the driver although the start could never be repaid: $(calls "cost_$arg")"; fails=1; }
  diff -q "$work/off_$arg.out" "$work/cost_$arg.out" > /dev/null || { echo "FAIL: the start cost changes the output of $arg"; fails=1; }
done
# 8. the account: `acct` is `big` with 32 times the work per thread. A cost of half its first launch's time (read from a run whose cost is never repaid).
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" acct > "$work/off_acct.out" 2> "$work/off_acct.err" || { echo "FAIL: the acct run with the mode off failed"; exit 1; }
run cost_acct acct VGPU_HOST_GPU=exact VGPU_HOST_GPU_START_COST=1000 || { echo "FAIL: the acct run with a start cost of 1000 s failed"; fails=1; }
[[ ! -s "$work/cost_acct.log" ]] || { echo "FAIL: acct reached the driver although the start could never be repaid: $(calls cost_acct)"; fails=1; }
first_cost="$(sed -n 's/^first_launch_ms=\([0-9]*\).*/\1/p' "$work/cost_acct.err" | head -1)"
if [[ -n "$first_cost" ]] && (( first_cost >= 8 )); then
  half="$(awk -v ms="$first_cost" 'BEGIN { printf "%.6f", ms / 2000 }')"
  run acct_run acct VGPU_HOST_GPU=exact VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST="$half" || { echo "FAIL: the account run failed"; tail -5 "$work/acct_run.err"; fails=1; }
  grep -q '^cuInit$' "$work/acct_run.log" || { echo "FAIL: a program that had spent more than the start cost ($half s) in the simulator did not start the driver: $(calls acct_run)"; fails=1; }
  diff -q "$work/off_acct.out" "$work/acct_run.out" > /dev/null || { echo "FAIL: the account changes the output of acct"; fails=1; }
else
  echo "FAIL: the first launch of acct took ${first_cost:-?} ms: too short to halve (the program does 32 times the work of big)"; fails=1
fi
# 9. the summary under VGPU_QUIET=1.
run q_none big VGPU_QUIET=1 VGPU_HOST_GPU=exact VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 || { echo "FAIL: the quiet run failed"; fails=1; }
grep -q 'launches ran on the card\|host_gpu_verify:' "$work/q_none.err" && { echo "FAIL: VGPU_QUIET=1 alone printed the summary"; fails=1; }
run q_log big VGPU_QUIET=1 VGPU_HOST_GPU=exact VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 || { echo "FAIL: the quiet run with VGPU_HOST_GPU_LOG failed"; fails=1; }
grep -Eq '^host_gpu: [0-9]+ launches ran on the card' "$work/q_log.err" || { echo "FAIL: VGPU_QUIET=1 with VGPU_HOST_GPU_LOG=1 printed no 'launches ran on the card' line"; fails=1; }
run q_ver big VGPU_QUIET=1 VGPU_HOST_GPU=exact VGPU_HOST_GPU_VERIFY=1 STUB_CARD_OK=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 || { echo "FAIL: the quiet verify run failed"; fails=1; }
grep -Eq '^host_gpu_verify: in_set_identical=[0-9]+ in_set_different=[0-9]+ other_identical=[0-9]+ other_different=[0-9]+$' "$work/q_ver.err" || { echo "FAIL: VGPU_QUIET=1 with VGPU_HOST_GPU_VERIFY=1 printed no host_gpu_verify summary line"; fails=1; }
grep -Eq '^host_gpu: [0-9]+ launches ran on the card' "$work/q_ver.err" || { echo "FAIL: VGPU_QUIET=1 with VGPU_HOST_GPU_VERIFY=1 printed no 'launches ran on the card' line"; fails=1; }
diff -q "$work/off_big.out" "$work/q_ver.out" > /dev/null || { echo "FAIL: verify under VGPU_QUIET changes the output"; fails=1; }
# ---- turbo mode ----
# (VGPU_HOST_GPU_FIT=0: steps 10 to 44 pin what turbo mode does with its performance rules on, which is what VGPU_HOST_GPU_FIT=0 keeps; exact mode does not read
# the variable. The default, FIT=1, sends every kernel that fits the card, and is pinned by steps 45 to 52.)
reach=(VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_FIT=0)
reachx=(VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0)
for arg in iatom fatom cas; do
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" "$arg" > "$work/off_$arg.out" 2> "$work/off_$arg.err" || { echo "FAIL: the $arg run with the mode off failed"; tail -5 "$work/off_$arg.err"; exit 1; }
done
# 10. what exact keeps for its numerics goes to the card in turbo.
for arg in mufu rcp divexp; do
  run "rel_$arg" "$arg" VGPU_HOST_GPU=turbo "${reach[@]}" || { echo "FAIL: the turbo $arg run failed"; tail -5 "$work/rel_$arg.err"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/rel_$arg.log" || { echo "FAIL: $arg did not reach the card path in turbo mode: $(calls "rel_$arg"); $(grep -m2 'host_gpu' "$work/rel_$arg.err")"; fails=1; }
  diff -q "$work/off_$arg.out" "$work/rel_$arg.out" > /dev/null || { echo "FAIL: turbo mode with a card that refuses the module changes the output of $arg"; fails=1; }
  grep -q '^host_gpu_refused:' "$work/rel_$arg.err" && { echo "FAIL: turbo mode refused a kernel of $arg: $(grep -m1 '^host_gpu_refused:' "$work/rel_$arg.err")"; fails=1; }
done
run ex_mufu mufu VGPU_HOST_GPU=exact "${reach[@]}" || { echo "FAIL: the exact mufu run failed"; fails=1; }
[[ ! -s "$work/ex_mufu.log" ]] || { echo "FAIL: exact mode sent the expf kernel to the card: $(calls ex_mufu)"; fails=1; }
# 11. the lines for scripts.
rl='^host_gpu_turbo: mode=turbo launches_card=[0-9]+ launches_sim=[0-9]+ card_s=[0-9.]+ sim_s=[0-9.]+ words_compared=[0-9]+ words_different=[0-9]+ words_outside=[0-9]+ words_subnormal=[0-9]+ kernels_outside=[0-9]+ max_abs=[^ ]+ max_rel=[^ ]+ bits_different=[0-9]+$'
fl='^host_gpu_refusals: refused_never=[0-9]+ refused_atomics=[0-9]+ refused_off=[0-9]+ refused_exact=[0-9]+ refused_safety=[0-9]+ too_small=[0-9]+ failed=[0-9]+$'
grep -Eq "$rl" "$work/rel_mufu.err" || { echo "FAIL: turbo mode printed no host_gpu_turbo line: $(grep '^host_gpu_turbo' "$work/rel_mufu.err")"; fails=1; }
grep -Eq "$fl" "$work/rel_mufu.err" || { echo "FAIL: turbo mode printed no host_gpu_refusals line: $(grep '^host_gpu_refusals' "$work/rel_mufu.err")"; fails=1; }
grep -Eq '^host_gpu: [0-9]+ launches ran on the card, [0-9]+ in the simulator \([0-9]+ kernels not admitted by turbo mode' "$work/rel_mufu.err" || { echo "FAIL: turbo mode's summary line is missing"; fails=1; }
grep -q '^host_gpu_turbo:\|^host_gpu_refusals:\|^host_gpu_refused:' "$work/on_big.err" "$work/ex_mufu.err" && { echo "FAIL: exact mode without VGPU_HOST_GPU_LOG printed turbo mode's lines"; fails=1; }
grep -Eq '^host_gpu: [0-9]+ launches ran on the card, [0-9]+ in the simulator \([0-9]+ kernels not in the exact set, [0-9]+ too small, [0-9]+ unsupported launch shapes, [0-9]+ failed on the card\)$' "$work/ex_mufu.err" || { echo "FAIL: exact mode's summary line changed: $(grep 'launches ran' "$work/ex_mufu.err")"; fails=1; }
grep -Eq '^host_gpu_turbo: mode=exact ' "$work/q_log.err" || { echo "FAIL: exact mode with VGPU_HOST_GPU_LOG=1 printed no host_gpu_turbo line"; fails=1; }
run exl_mufu mufu VGPU_HOST_GPU=exact VGPU_HOST_GPU_LOG=1 "${reach[@]}" || { echo "FAIL: the exact mufu run with the log failed"; fails=1; }
rx="$(sed -n 's/^host_gpu_refusals: .* refused_exact=\([0-9]*\) .*/\1/p' "$work/exl_mufu.err" | tail -1)"
(( ${rx:-0} >= 1 )) || { echo "FAIL: exact mode did not count the expf launches as ones turbo mode would take: $(grep '^host_gpu_refusals' "$work/exl_mufu.err")"; fails=1; }
# 12. atomics: on by default (Round sp66), VGPU_HOST_GPU_ATOMICS=0 keeps them out, and the off list.
for arg in fatom cas; do
  run "rel_$arg" "$arg" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ATOMICS=0 "${reach[@]}" || { echo "FAIL: the turbo $arg run failed"; tail -5 "$work/rel_$arg.err"; fails=1; }
  [[ ! -s "$work/rel_$arg.log" ]] || { echo "FAIL: $arg reached the driver with VGPU_HOST_GPU_ATOMICS=0: $(calls "rel_$arg")"; fails=1; }
  n="$(grep -c '^host_gpu_refused: kernel=[^ ]* class=atomics insn=.' "$work/rel_$arg.err")"
  (( n == 1 )) || { echo "FAIL: $arg: expected one host_gpu_refused line with class=atomics, got $n: $(grep -m2 '^host_gpu_refused' "$work/rel_$arg.err")"; fails=1; }
  ra="$(sed -n 's/^host_gpu_refusals: .* refused_atomics=\([0-9]*\) .*/\1/p' "$work/rel_$arg.err" | tail -1)"
  (( ${ra:-0} == 4 )) || { echo "FAIL: $arg: refused_atomics is ${ra:-missing}, not the 4 launches"; fails=1; }
  diff -q "$work/off_$arg.out" "$work/rel_$arg.out" > /dev/null || { echo "FAIL: turbo mode changes the output of $arg"; fails=1; }
  run "rela_$arg" "$arg" VGPU_HOST_GPU=turbo "${reach[@]}" || { echo "FAIL: the turbo $arg run with the default atomics failed"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/rela_$arg.log" || { echo "FAIL: $arg did not reach the card path by default: $(calls "rela_$arg")"; fails=1; }
  grep -q '^host_gpu_refused:' "$work/rela_$arg.err" && { echo "FAIL: $arg was refused by default: $(grep -m1 '^host_gpu_refused:' "$work/rela_$arg.err")"; fails=1; }
  diff -q "$work/off_$arg.out" "$work/rela_$arg.out" > /dev/null || { echo "FAIL: the default atomics change the output of $arg"; fails=1; }
done
run rel_iatom iatom VGPU_HOST_GPU=turbo "${reach[@]}" || { echo "FAIL: the turbo iatom run failed"; fails=1; }
grep -q '^cuModuleLoadData$' "$work/rel_iatom.log" || { echo "FAIL: an integer atomic did not reach the card path in turbo mode: $(calls rel_iatom); $(grep -m1 '^host_gpu_refused' "$work/rel_iatom.err")"; fails=1; }
diff -q "$work/off_iatom.out" "$work/rel_iatom.out" > /dev/null || { echo "FAIL: turbo mode changes the output of iatom"; fails=1; }
for pair in iatom:atomics mufu:mufu; do
  arg="${pair%%:*}"; cls="${pair##*:}"
  run "cls_$cls" "$arg" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_TURBO_OFF="call,$cls" "${reach[@]}" || { echo "FAIL: the run with VGPU_HOST_GPU_TURBO_OFF=$cls failed"; fails=1; }
  [[ ! -s "$work/cls_$cls.log" ]] || { echo "FAIL: $arg reached the driver with its class switched off: $(calls "cls_$cls")"; fails=1; }
  grep -q '^host_gpu_refused: kernel=[^ ]* class=off insn=.' "$work/cls_$cls.err" || { echo "FAIL: no host_gpu_refused line with class=off for $arg"; fails=1; }
  diff -q "$work/off_$arg.out" "$work/cls_$cls.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_TURBO_OFF=$cls changes the output of $arg"; fails=1; }
done
# 13. values that cannot be read: the mode is off, said once, and the driver is never touched.
bad() {   # <tag> <the message's text> [env...]
  local tag=$1 text=$2
  shift 2
  run "$tag" mufu VGPU_QUIET=1 "${reach[@]}" "$@" || { echo "FAIL: the $tag run failed"; fails=1; }
  [[ ! -s "$work/$tag.log" ]] || { echo "FAIL: $tag: the driver was reached: $(calls "$tag")"; fails=1; }
  local n
  n="$(grep -c "$text" "$work/$tag.err")"
  (( n == 1 )) || { echo "FAIL: $tag: expected one line with '$text', got $n: $(grep -m2 host_gpu "$work/$tag.err")"; fails=1; }
  grep -q 'mode off$' "$work/$tag.err" || { echo "FAIL: $tag: no 'mode off'"; fails=1; }
  diff -q "$work/off_mufu.out" "$work/$tag.out" > /dev/null || { echo "FAIL: $tag changes the output"; fails=1; }
}
bad bad_atol 'VGPU_HOST_GPU_ATOL=-1e-6 is not a number' VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ATOL=-1e-6
bad bad_rtol 'VGPU_HOST_GPU_RTOL=1e-5x is not a number' VGPU_HOST_GPU=turbo VGPU_HOST_GPU_RTOL=1e-5x
bad bad_off 'VGPU_HOST_GPU_TURBO_OFF: sfu is not a class' VGPU_HOST_GPU=turbo VGPU_HOST_GPU_TURBO_OFF=mufu,sfu
bad bad_time 'VGPU_HOST_GPU_TIMEOUT=soon is not a number' VGPU_HOST_GPU=turbo VGPU_HOST_GPU_TIMEOUT=soon
bad bad_type 'VGPU_HOST_GPU_TOL_TYPE=half is not auto, f32, f64 or f16' VGPU_HOST_GPU=turbo VGPU_HOST_GPU_TOL_TYPE=half
bad bad_mode 'VGPU_HOST_GPU=approx is not a mode (off, exact or turbo)' VGPU_HOST_GPU=approx
# (exact mode does not read turbo mode's tolerances: a bad one there is nobody's)
run ex_atol big VGPU_HOST_GPU=exact VGPU_HOST_GPU_ATOL=-1 "${reach[@]}" || { echo "FAIL: the exact run with a turbo-only variable failed"; fails=1; }
grep -q '^cuModuleLoadData$' "$work/ex_atol.log" || { echo "FAIL: exact mode was switched off by VGPU_HOST_GPU_ATOL"; fails=1; }
# 14. verify by tolerance, against a card that computes nothing.
run rel_ver mufu VGPU_QUIET=1 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_VERIFY=1 STUB_CARD_OK=1 "${reach[@]}" || { echo "FAIL: the turbo verify run failed"; tail -5 "$work/rel_ver.err"; fails=1; }
diff -q "$work/off_mufu.out" "$work/rel_ver.out" > /dev/null || { echo "FAIL: turbo verify changes the output (the simulator's result is the program's)"; fails=1; }
line="$(grep '^host_gpu_turbo:' "$work/rel_ver.err" | tail -1)"
field() { echo "$line" | sed -n "s/.* $1=\([^ ]*\).*/\1/p"; }
wc_="$(field words_compared)"; wd="$(field words_different)"; wo="$(field words_outside)"; ko="$(field kernels_outside)"; lc="$(field launches_card)"
(( ${lc:-0} == 4 && ${wc_:-0} >= 4 * 262144 )) || { echo "FAIL: turbo verify compared ${wc_:-no} words over ${lc:-no} card launches: $line"; fails=1; }
(( ${wo:-0} > 0 && ${wd:-0} >= ${wo:-0} && ${ko:-0} == 1 )) || { echo "FAIL: a card that computed nothing was not reported outside tolerance: $line"; fails=1; }
n="$(grep -c '^host_gpu: verify .* outside tolerance' "$work/rel_ver.err")"
(( n == 3 )) || { echo "FAIL: expected the first three launches outside tolerance to be listed without the log, got $n"; fails=1; }
grep -Eq '^host_gpu: verify .*: [0-9]+ words compared, [0-9]+ different, [1-9][0-9]* outside tolerance, .* first outside at 0x[0-9a-f]+: card 0x[0-9a-f]{8} sim 0x[0-9a-f]{8}' "$work/rel_ver.err" || { echo "FAIL: the per-launch report has no first address: $(grep -m1 '^host_gpu: verify' "$work/rel_ver.err")"; fails=1; }
grep -Eq '^host_gpu_outside: kernel=[^ ]+ words_compared=[0-9]+ words_different=[0-9]+ words_outside=[1-9][0-9]* max_abs=[^ ]+ max_rel=[^ ]+ first=0x[0-9a-f]+:card=0x[0-9a-f]{8}:sim=0x[0-9a-f]{8}$' "$work/rel_ver.err" || { echo "FAIL: no host_gpu_outside line"; fails=1; }
grep -Eq '^host_gpu_verify: in_set_identical=0 in_set_different=4 other_identical=0 other_different=0$' "$work/rel_ver.err" || { echo "FAIL: turbo verify's host_gpu_verify line: $(grep '^host_gpu_verify' "$work/rel_ver.err")"; fails=1; }
# ... and exact mode's verify of a kernel of its set is what it was: the stand-in's empty card differs, in 64 KiB chunks, with no tolerance report.
run ex_ver big VGPU_HOST_GPU=exact VGPU_HOST_GPU_VERIFY=1 STUB_CARD_OK=1 "${reach[@]}" || { echo "FAIL: the exact verify run failed"; fails=1; }
grep -Eq '^host_gpu: verify [^ ]+ \(in the exact set\): DIFFERENT, 64 KiB chunks: [0-9]+$' "$work/ex_ver.err" || { echo "FAIL: exact verify's per-launch line changed: $(grep -m1 '^host_gpu: verify' "$work/ex_ver.err")"; fails=1; }
grep -q 'outside tolerance\|^host_gpu_turbo:\|^host_gpu_outside:' "$work/ex_ver.err" && { echo "FAIL: exact verify printed turbo mode's report"; fails=1; }
# 15. a kernel that does not come back.
t0=$SECONDS
run hang mufu VGPU_HOST_GPU=turbo VGPU_HOST_GPU_TIMEOUT=1 STUB_CARD_OK=1 STUB_SYNC_MS=20000 "${reach[@]}"
rc=$?
(( rc == 124 )) || { echo "FAIL: a launch that hung on the card ended with status $rc, not 124"; tail -3 "$work/hang.err"; fails=1; }
(( SECONDS - t0 < 15 )) || { echo "FAIL: the hung launch was waited for ($(( SECONDS - t0 )) s)"; fails=1; }
grep -q 'has been on the card for more than 1 s (VGPU_HOST_GPU_TIMEOUT)' "$work/hang.err" || { echo "FAIL: no message for the hung launch"; fails=1; }
# (a verify run, so that the launches do reach the stand-in's wait and the output is still the simulator's)
run nohang mufu VGPU_HOST_GPU=turbo VGPU_HOST_GPU_VERIFY=1 VGPU_HOST_GPU_TIMEOUT=30 STUB_CARD_OK=1 STUB_SYNC_MS=50 "${reach[@]}" || { echo "FAIL: a launch inside its time limit ended the process"; tail -3 "$work/nohang.err"; fails=1; }
grep -q '^cuLaunchKernel$' "$work/nohang.log" || { echo "FAIL: the run inside the time limit launched nothing on the stand-in card"; fails=1; }
diff -q "$work/off_mufu.out" "$work/nohang.out" > /dev/null || { echo "FAIL: the time limit changes the output"; fails=1; }
# 16. verify with contended atomics in the simulator.
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" hist > "$work/off_hist.out" 2> "$work/off_hist.err" || { echo "FAIL: the hist run with the mode off failed"; exit 1; }
for m in exact turbo; do
  for i in 1 2 3 4 5; do
    run "hist_$m" hist VGPU_HOST_GPU=$m VGPU_HOST_GPU_VERIFY=1 STUB_CARD_OK=1 "${reach[@]}" || { echo "FAIL: the $m verify run of hist failed"; fails=1; }
    diff -q "$work/off_hist.out" "$work/hist_$m.out" > /dev/null || { echo "FAIL: $m verify changes the sums of an integer reduction (run $i): the simulator lost updates"; fails=1; break; }
  done
  grep -q '^cuLaunchKernel$' "$work/hist_$m.log" || { echo "FAIL: the $m verify run of hist launched nothing on the stand-in card"; fails=1; }
done
# 17 to 20. the first blocks of a launch, timed (include/vgpu/host_gpu.hpp "The first blocks of a launch, timed"). VGPU_HOST_GPU_SAMPLE=always: this
# program launches within milliseconds of its start, and by default a process that young is not delayed by a sample (step 20).
sampled_of() { sed -n 's/^host_gpu_sampled: sampled=\([0-9]*\) sent=\([0-9]*\) .*/\1 \2/p' "$work/$1.err" | head -1; }
smp=(VGPU_HOST_GPU=exact VGPU_HOST_GPU_SAMPLE=always VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 STUB_INIT_MS=50)
# 17. a launch that its first blocks say is long is sent; the stand-in refuses the module, the simulator runs the launch, and the output is the mode-off
# output (the kernel reads what it writes: a block the copy ran that showed in the program's memory would change the hashes).
run smp_acct acct "${smp[@]}" VGPU_HOST_GPU_START_COST=0 || { echo "FAIL: the sampled run of acct failed"; tail -5 "$work/smp_acct.err"; fails=1; }
read -r smp_n smp_sent <<< "$(sampled_of smp_acct)"
(( ${smp_n:-0} >= 1 )) || { echo "FAIL: no launch of acct was sampled: $(grep host_gpu_sampled "$work/smp_acct.err")"; fails=1; }
grep -q '^cuModuleLoadData$' "$work/smp_acct.log" || { echo "FAIL: the sampled launch of acct did not reach the card path: $(calls smp_acct)"; fails=1; }
diff -q "$work/off_acct.out" "$work/smp_acct.out" > /dev/null || { echo "FAIL: a sampled launch that the card refused changes the output of acct"; fails=1; }
# 18. the same against a card that keeps memory and computes nothing: the launch is sent, and the program reads the memory as it was before the launch:
# the output of the program that launches nothing.
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" none > "$work/off_none.out" 2> "$work/off_none.err" || { echo "FAIL: the none run with the mode off failed"; exit 1; }
run smp_nop acct "${smp[@]}" VGPU_HOST_GPU_START_COST=0 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: the sampled run of acct on a card that computes nothing failed"; tail -5 "$work/smp_nop.err"; fails=1; }
read -r smp_n smp_sent <<< "$(sampled_of smp_nop)"
(( ${smp_sent:-0} >= 1 )) || { echo "FAIL: the sampled launch of acct was not sent: $(grep host_gpu_sampled "$work/smp_nop.err")"; fails=1; }
diff -q "$work/off_none.out" "$work/smp_nop.out" > /dev/null || { echo "FAIL: a sampled launch sent to a card that computes nothing does not leave the memory as it was before the launch"; fails=1; }
diff -q "$work/off_acct.out" "$work/smp_nop.out" > /dev/null && { echo "FAIL: the run on a card that computes nothing printed the simulator's results: nothing was sent"; fails=1; }
# 19. a launch that its first blocks say is short stays, and the driver is never touched (a start cost nothing here repays: the default 0.25 s is
# repaid by the time the simulator spent once the machine is slow enough, docs/stubflake-r36.md).
run smp_big big "${smp[@]}" VGPU_HOST_GPU_START_COST=1000 || { echo "FAIL: the sampled run of big failed"; tail -5 "$work/smp_big.err"; fails=1; }
read -r smp_n smp_sent <<< "$(sampled_of smp_big)"
(( ${smp_n:-0} >= 1 && ${smp_sent:-1} == 0 )) || { echo "FAIL: big: expected a sampled launch and none sent: $(grep host_gpu_sampled "$work/smp_big.err")"; fails=1; }
[[ ! -s "$work/smp_big.log" ]] || { echo "FAIL: a short launch reached the driver after its sample: $(calls smp_big)"; fails=1; }
diff -q "$work/off_big.out" "$work/smp_big.out" > /dev/null || { echo "FAIL: sampling changes the output of big"; fails=1; }
# 20. by default a process this young is not sampled at all; and `log` samples but sends nothing, even a launch worth sending.
run smp_young acct VGPU_HOST_GPU=exact VGPU_HOST_GPU_SAMPLE=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=1000 VGPU_HOST_GPU_FIRST_BIG=0 || { echo "FAIL: the default run of acct failed"; fails=1; }
read -r smp_n smp_sent <<< "$(sampled_of smp_young)"
[[ "${smp_n:-x}" == 0 ]] || { echo "FAIL: a process a few milliseconds old was sampled: $(grep host_gpu_sampled "$work/smp_young.err")"; fails=1; }
# 20b. (#659) ... unless its launch is big (acct: 262,144 threads): the process's first sample is taken whatever its age, and not the second (the sample of a
# short launch spends the excuse); VGPU_HOST_GPU_FIRST_BIG=0 is the rule above, and a threshold over the launch is too.
run smp_bigyoung acct VGPU_HOST_GPU=exact VGPU_HOST_GPU_SAMPLE=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=1000 || { echo "FAIL: the default run of acct failed"; fails=1; }
read -r smp_n smp_sent <<< "$(sampled_of smp_bigyoung)"
[[ "${smp_n:-x}" == 1 ]] || { echo "FAIL: the big launch of a young process was not sampled exactly once: $(grep host_gpu_sampled "$work/smp_bigyoung.err")"; fails=1; }
[[ ! -s "$work/smp_bigyoung.log" ]] || { echo "FAIL: the sample of a big launch started the driver: $(calls smp_bigyoung)"; fails=1; }
run smp_bigabove acct VGPU_HOST_GPU=exact VGPU_HOST_GPU_SAMPLE=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=1000 VGPU_HOST_GPU_FIRST_BIG=262145 || { echo "FAIL: the run of acct failed"; fails=1; }
read -r smp_n smp_sent <<< "$(sampled_of smp_bigabove)"
[[ "${smp_n:-x}" == 0 ]] || { echo "FAIL: a launch under the threshold was sampled: $(grep host_gpu_sampled "$work/smp_bigabove.err")"; fails=1; }
diff -q "$work/smp_young.out" "$work/smp_bigyoung.out" > /dev/null || { echo "FAIL: the sample of a big launch changes the output of acct"; fails=1; }
run smp_log acct VGPU_HOST_GPU=exact VGPU_HOST_GPU_SAMPLE=log VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=1000 || { echo "FAIL: the log run of acct failed"; fails=1; }
grep -q '^host_gpu_sample: ' "$work/smp_log.err" || { echo "FAIL: VGPU_HOST_GPU_SAMPLE=log printed no host_gpu_sample line"; fails=1; }
[[ ! -s "$work/smp_log.log" ]] || { echo "FAIL: a log run reached the driver: $(calls smp_log)"; fails=1; }
diff -q "$work/off_acct.out" "$work/smp_log.out" > /dev/null || { echo "FAIL: the log run changes the output of acct"; fails=1; }
# 21 to 23. progress inside the blocks (include/vgpu/host_gpu.hpp "progress inside a block"): `few` is 8 blocks of 256 threads, each looping 32,768 times.
inside_of() { grep '^host_gpu_sample: ' "$work/$1.err" | grep -c ' inside=1 '; }
for arg in few fewshort fewnone; do
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" "$arg" > "$work/off_$arg.out" 2> "$work/off_$arg.err" || { echo "FAIL: the $arg run with the mode off failed"; exit 1; }
done
run in_few few "${smp[@]}" VGPU_HOST_GPU_START_COST=0 || { echo "FAIL: the sampled run of few failed"; tail -5 "$work/in_few.err"; fails=1; }
read -r smp_n smp_sent <<< "$(sampled_of in_few)"
(( ${smp_n:-0} >= 1 && $(inside_of in_few) >= 1 )) || { echo "FAIL: no launch of few was sampled inside its blocks: $(grep -E 'host_gpu_sampled|host_gpu_sample:' "$work/in_few.err" | head -3)"; fails=1; }
grep -q '^cuModuleLoadData$' "$work/in_few.log" || { echo "FAIL: the launch of few sampled inside its blocks did not reach the card path: $(calls in_few)"; fails=1; }
diff -q "$work/off_few.out" "$work/in_few.out" > /dev/null || { echo "FAIL: a launch sampled inside its blocks that the card refused changes the output of few"; fails=1; }
run in_nop few "${smp[@]}" VGPU_HOST_GPU_START_COST=0 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: the run of few on a card that computes nothing failed"; tail -5 "$work/in_nop.err"; fails=1; }
read -r smp_n smp_sent <<< "$(sampled_of in_nop)"
(( ${smp_sent:-0} >= 1 )) || { echo "FAIL: the launch of few sampled inside its blocks was not sent: $(grep host_gpu_sampled "$work/in_nop.err")"; fails=1; }
diff -q "$work/off_fewnone.out" "$work/in_nop.out" > /dev/null || { echo "FAIL: a launch sampled inside its blocks and sent to a card that computes nothing does not leave the memory as it was"; fails=1; }
run in_short fewshort "${smp[@]}" || { echo "FAIL: the sampled run of fewshort failed"; tail -5 "$work/in_short.err"; fails=1; }
read -r smp_n smp_sent <<< "$(sampled_of in_short)"
(( ${smp_n:-0} >= 1 && ${smp_sent:-1} == 0 && $(inside_of in_short) >= 1 )) || { echo "FAIL: fewshort: expected a launch sampled inside its blocks and none sent: $(grep -E 'host_gpu_sampled|host_gpu_sample:' "$work/in_short.err" | head -3)"; fails=1; }
[[ ! -s "$work/in_short.log" ]] || { echo "FAIL: a short launch sampled inside its blocks reached the driver: $(calls in_short)"; fails=1; }
diff -q "$work/off_fewshort.out" "$work/in_short.out" > /dev/null || { echo "FAIL: sampling inside the blocks changes the output of fewshort"; fails=1; }
# 24 to 26. a launch while the card holds the live memory. The counters are what a card that computes nothing leaves: 2 when every bump after the
# first two (the history) went to the card, 8 when none did.
streak_of() { sed -n 's/^host_gpu_streak: sent=\([0-9]*\) card_only_mib=[0-9.]* rule=\([01]\)$/\1 \2/p' "$work/$1.err" | head -1; }
str=(VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_FIT=0 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_INIT_MS=50)   # (FIT=0: the streak rule is one of the performance rules)
for arg in streak streakread; do
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" "$arg" > "$work/off_$arg.out" 2> "$work/off_$arg.err" || { echo "FAIL: the $arg run with the mode off failed"; exit 1; }
  grep -q '^bumps 8 to 8, ' "$work/off_$arg.out" || { echo "FAIL: $arg with the mode off: $(cat "$work/off_$arg.out")"; fails=1; }
done
# On a busy host two measured times can take `bump` out of the streak rule's hands: both of its first two launches took 40 us or more (4 to 14 is usual), and the size
# rule of #660 sends it; or a card launch of it took milliseconds (0.014 ms is usual), and the rule keeps the next ones or a ban ends its offloading. The log names
# each, and only such a run is made again (0.2 to 0.6% of 480 runs beside 7 others: docs/cardmem-120-r37.md).
str_busy() { awk '/bump/ && /offloading it ends/ {b = 1} /bump/ && match($0, /sim estimate [0-9.]+/) && substr($0, RSTART + 13, RLENGTH - 13) + 0 >= 0.040 {b = 1} /bump/ && match($0, /total [0-9.]+ ms/) && substr($0, RSTART + 6, RLENGTH - 9) + 0 >= 0.5 {b = 1} END {exit !b}' "$work/$1.err"; }
for m in exact turbo; do
  for st_try in 1 2 3 4 5; do
    run "str_$m" streak VGPU_HOST_GPU=$m "${str[@]}" || { echo "FAIL: the $m run of streak failed"; tail -5 "$work/str_$m.err"; fails=1; }
    str_busy "str_$m" || break
  done
  grep -q '^bumps 2 to 2, ' "$work/str_$m.out" || { echo "FAIL: $m: the bumps after the first two did not follow scramble to the card: $(cat "$work/str_$m.out"); $(grep -m3 'bump' "$work/str_$m.err")"; fails=1; }
  read -r st_n st_rule <<< "$(streak_of "str_$m")"
  [[ "${st_n:-x} ${st_rule:-x}" == "6 1" ]] || { echo "FAIL: $m: host_gpu_streak says ${st_n:-nothing} sent (rule ${st_rule:-?}), not 6: $(grep '^host_gpu_streak' "$work/str_$m.err")"; fails=1; }
  n="$(grep -c 'bump.*: sent because the card holds the memory' "$work/str_$m.err")"
  (( n == 6 )) || { echo "FAIL: $m: expected 6 lines saying why bump was sent, got $n"; fails=1; }
done
# (VGPU_HOST_GPU_SHORT=0, as step 26: with the rule of #660 a busy host sends `bump` by its size)
run str_off streak VGPU_HOST_GPU=exact VGPU_HOST_GPU_SHORT=0 VGPU_HOST_GPU_STREAK=0 "${str[@]}" || { echo "FAIL: the run of streak with VGPU_HOST_GPU_STREAK=0 failed"; fails=1; }
grep -q '^bumps 8 to 8, ' "$work/str_off.out" || { echo "FAIL: with VGPU_HOST_GPU_STREAK=0 a bump went to the card: $(cat "$work/str_off.out")"; fails=1; }
[[ "$(streak_of str_off)" == "0 0" ]] || { echo "FAIL: with VGPU_HOST_GPU_STREAK=0: $(grep '^host_gpu_streak' "$work/str_off.err")"; fails=1; }
diff -q "$work/off_streak.out" "$work/str_off.out" > /dev/null && { echo "FAIL: scramble did not go to the card in the streak runs (the hash is the simulator's)"; fails=1; }
# (VGPU_HOST_GPU_SHORT=0, the size rule this step was written for: under #660 a launch whose simulator time reaches 40 us on a loaded machine is sent, and 4 to 14 us is the usual figure here)
run str_read streakread VGPU_HOST_GPU=exact VGPU_HOST_GPU_SHORT=0 "${str[@]}" || { echo "FAIL: the run of streakread failed"; fails=1; }
grep -q '^bumps 8 to 8, ' "$work/str_read.out" || { echo "FAIL: a bump went to the card although the program had read the memory back: $(cat "$work/str_read.out")"; fails=1; }
[[ "$(streak_of str_read)" == "0 1" ]] || { echo "FAIL: streakread: $(grep '^host_gpu_streak' "$work/str_read.err")"; fails=1; }
# 27. a zero grid while the card holds the memory (Round sp65: PolyBench LU's last lu_kernel1).
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" zerogrid > "$work/off_zerogrid.out" 2> "$work/off_zerogrid.err" || { echo "FAIL: the zerogrid run with the mode off failed"; exit 1; }
# (cudaErrorInvalidValue: what the A10G answered with the CUDA 13.0 runtime, driver 595.112.07, at the integration of sp64-sp68; sp65 wrote
# cudaErrorInvalidConfiguration here, a CUDA 12 runtime's answer, and the step had not run)
grep -q '^zero grid: cudaErrorInvalidValue$' "$work/off_zerogrid.out" || { echo "FAIL: zerogrid with the mode off: $(cat "$work/off_zerogrid.out")"; fails=1; }
for m in exact turbo; do
  run "zg_$m" zerogrid VGPU_HOST_GPU=$m "${str[@]}" || { echo "FAIL: the $m run of zerogrid failed"; tail -5 "$work/zg_$m.err"; fails=1; }
  diff -q "$work/off_zerogrid.out" "$work/zg_$m.out" > /dev/null || { echo "FAIL: $m: a zero grid did not get the simulator's answer: $(cat "$work/zg_$m.out")"; fails=1; }
  grep -q 'a grid or block dimension is 0' "$work/zg_$m.err" || { echo "FAIL: $m: no line saying the zero grid stayed in the simulator"; fails=1; }
  grep -q '^cuLaunchKernel$' "$work/zg_$m.log" || { echo "FAIL: $m: nothing went to the card before the zero grid, so the step proves nothing: $(calls "zg_$m")"; fails=1; }
done
# 28. (Round sp67; 24 to 27 are Round sp65's) a verify run gives the card back the chunks whose bytes agreed after a launch, and pushes only the others
# before the next one. `keep` is `big` (1 MiB, every chunk written by every launch) beside 8 MiB no kernel touches, with a host memset of the first 64 KiB of
# those after the second launch. Against a card that keeps memory and computes nothing, every chunk of the 1 MiB differs after every launch (16 chunks) and every
# chunk of the 8 MiB agrees: the 9 MiB go once, then the 1 MiB before each launch, and the memset chunk once more: 12.1 MiB in all (it was 36.0: every byte
# before every launch). The memset chunk must reach the card before the third launch (else the compare finds a 17th chunk different), and the output is the
# mode-off output.
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" keep > "$work/off_keep.out" 2> "$work/off_keep.err" || { echo "FAIL: the keep run with the mode off failed"; exit 1; }
for m in exact turbo; do
  run "keep_$m" keep VGPU_HOST_GPU=$m VGPU_HOST_GPU_VERIFY=1 VGPU_HOST_GPU_LOG=1 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 "${reach[@]}" || { echo "FAIL: the $m verify run of keep failed"; tail -5 "$work/keep_$m.err"; fails=1; }
  diff -q "$work/off_keep.out" "$work/keep_$m.out" > /dev/null || { echo "FAIL: $m verify changes the output of keep"; fails=1; }
  pushed="$(sed -n 's/^host_gpu: \([0-9.]*\) MiB went to the card.*/\1/p' "$work/keep_$m.err" | tail -1)"
  [[ "$pushed" == 12.1 ]] || { echo "FAIL: $m verify of keep pushed ${pushed:-?} MiB, not 12.1 (9 once, 1 per later launch, the memset chunk once)"; fails=1; }
  grep -q '^host_gpu_verify: in_set_identical=0 in_set_different=4 ' "$work/keep_$m.err" || { echo "FAIL: $m verify of keep: $(grep '^host_gpu_verify' "$work/keep_$m.err")"; fails=1; }
done
# (exact mode names the chunks: the 16 of the 1 MiB after every launch, never a 17th: the memset chunk reached the card before the third launch)
n="$(grep -c '^host_gpu: verify [^ ]* (in the exact set): DIFFERENT, 64 KiB chunks: 16$' "$work/keep_exact.err")"
(( n == 4 )) || { echo "FAIL: exact verify of keep: expected 4 launches with the 16 chunks of the 1 MiB different, got $n: $(grep '^host_gpu: verify' "$work/keep_exact.err" | head -4)"; fails=1; }
# 29. (Round sp68) the square root idiom: `sqrt` (sqrtf on both of its paths), `rsqrt` (a bare rsqrtf), `sqrtdiv` (sqrtf, then a division).
for arg in sqrt rsqrt sqrtdiv; do
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" "$arg" > "$work/off_$arg.out" 2> "$work/off_$arg.err" || { echo "FAIL: the $arg run with the mode off failed"; exit 1; }
  run "sq0_$arg" "$arg" VGPU_HOST_GPU=exact VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_DIV=1 || { echo "FAIL: the $arg run failed"; fails=1; }
  [[ ! -s "$work/sq0_$arg.log" ]] || { echo "FAIL: $arg reached the driver without VGPU_HOST_GPU_SQRT: $(calls "sq0_$arg")"; fails=1; }
  for both in 0 1; do
    run "sq1_${arg}_$both" "$arg" VGPU_HOST_GPU=exact VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SQRT=1 VGPU_HOST_GPU_DIV=$both \
      VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the $arg run with the square root idiom on failed"; fails=1; }
    diff -q "$work/off_$arg.out" "$work/sq1_${arg}_$both.out" > /dev/null || { echo "FAIL: the square root idiom changes the output of $arg"; fails=1; }
    want=no
    [[ $arg == sqrt || ( $arg == sqrtdiv && $both == 1 ) ]] && want=yes
    if [[ $want == yes ]]; then
      grep -q '^cuModuleLoadData$' "$work/sq1_${arg}_$both.log" || { echo "FAIL: $arg did not reach the card path with VGPU_HOST_GPU_SQRT=1 DIV=$both: $(calls "sq1_${arg}_$both")"; fails=1; }
      grep -q 'in the exact set by the square root idiom (1 site)' "$work/sq1_${arg}_$both.err" || { echo "FAIL: $arg: no log line for the idiom: $(grep 'host_gpu: ' "$work/sq1_${arg}_$both.err" | head -3)"; fails=1; }
    else
      [[ ! -s "$work/sq1_${arg}_$both.log" ]] || { echo "FAIL: $arg reached the driver with VGPU_HOST_GPU_SQRT=1 DIV=$both: $(calls "sq1_${arg}_$both")"; fails=1; }
    fi
  done
done
# 30 to 34. what a module holds besides code (host_gpu_vars.cu).
for arg in vars printf tex heap graph; do
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/vars" "$arg" > "$work/off_v$arg.out" 2> "$work/off_v$arg.err" || { echo "FAIL: the $arg run of host_gpu_vars with the mode off failed"; tail -5 "$work/off_v$arg.err"; exit 1; }
done
grep -q '^vars 5: ' "$work/off_vvars.out" || { echo "FAIL: host_gpu_vars vars printed: $(head -2 "$work/off_vvars.out")"; fails=1; }
for m in exact turbo; do
  PROG=vars run "v_$m" vars VGPU_HOST_GPU=$m VGPU_HOST_GPU_LOG=1 "${reach[@]}" || { echo "FAIL: the $m vars run failed"; tail -5 "$work/v_$m.err"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/v_$m.log" || { echo "FAIL: $m: kernels using module variables did not reach the card path: $(calls "v_$m"); $(grep -m2 'stays in the simulator' "$work/v_$m.err")"; fails=1; }
  grep -q '^relocs_to_variables 0$' "$work/v_$m.log" || { echo "FAIL: $m: the card's image still has relocations against the module's variables: $(grep relocs_to "$work/v_$m.log" | head -1)"; fails=1; }
  diff -q "$work/off_vvars.out" "$work/v_$m.out" > /dev/null || { echo "FAIL: $m changes the output of host_gpu_vars vars"; fails=1; }
  PROG=vars run "vv_$m" vars VGPU_HOST_GPU=$m VGPU_HOST_GPU_VERIFY=1 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 "${reach[@]}" || { echo "FAIL: the $m vars verify run failed"; tail -5 "$work/vv_$m.err"; fails=1; }
  order="$(grep -E '^(cuModuleGetGlobal|cuMemcpyDtoD|cuLaunchKernel)$' "$work/vv_$m.log" | uniq | head -3 | tr '\n' ' ')"
  [[ "$order" == "cuModuleGetGlobal cuMemcpyDtoD cuLaunchKernel " ]] || { echo "FAIL: $m: the constant bank was not looked up and filled before the first launch on the card: $order"; fails=1; }
  diff -q "$work/off_vvars.out" "$work/vv_$m.out" > /dev/null || { echo "FAIL: $m verify changes the output of host_gpu_vars vars"; fails=1; }
done
PROG=vars run vp_turbo printf VGPU_HOST_GPU=turbo "${reach[@]}" || { echo "FAIL: the turbo printf run failed"; tail -5 "$work/vp_turbo.err"; fails=1; }
# (nvcc 13.0 calls vprintf through a register, which the scan does not follow: then the kernel is refused as class never; Round sp66)
grep -q '^cuModuleLoadData$' "$work/vp_turbo.log" || grep -q '^host_gpu_refused: kernel=[^ ]*prints[^ ]* class=never insn=CALL.ABS.NOINC R' "$work/vp_turbo.err" \
  || { echo "FAIL: a kernel that prints neither reached the card path in turbo mode nor was refused for a call through a register: $(calls vp_turbo); $(grep -m2 'host_gpu' "$work/vp_turbo.err")"; fails=1; }
diff -q "$work/off_vprintf.out" "$work/vp_turbo.out" > /dev/null || { echo "FAIL: turbo mode changes the output of host_gpu_vars printf"; fails=1; }
PROG=vars run vp_exact printf VGPU_HOST_GPU=exact "${reach[@]}" || { echo "FAIL: the exact printf run failed"; fails=1; }
[[ ! -s "$work/vp_exact.log" ]] || { echo "FAIL: exact mode sent a kernel that prints to the card: $(calls vp_exact)"; fails=1; }
PROG=vars run vp_off printf VGPU_HOST_GPU=turbo VGPU_HOST_GPU_TURBO_OFF=printf "${reach[@]}" || { echo "FAIL: the turbo printf run with printf off failed"; fails=1; }
[[ ! -s "$work/vp_off.log" ]] || { echo "FAIL: VGPU_HOST_GPU_TURBO_OFF=printf did not keep the kernel that prints in the simulator: $(calls vp_off)"; fails=1; }
diff -q "$work/off_vprintf.out" "$work/vp_off.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_TURBO_OFF=printf changes the output"; fails=1; }
for m in exact turbo; do
  PROG=vars run "vt_$m" tex VGPU_HOST_GPU=$m "${reach[@]}" || { echo "FAIL: the $m tex run failed"; tail -5 "$work/vt_$m.err"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/vt_$m.log" || { echo "FAIL: $m: a live texture object kept a plain kernel off the card: $(calls "vt_$m")"; fails=1; }
  diff -q "$work/off_vtex.out" "$work/vt_$m.out" > /dev/null || { echo "FAIL: $m changes the output of host_gpu_vars tex"; fails=1; }
  PROG=vars run "vh_$m" heap VGPU_HOST_GPU=$m "${reach[@]}" || { echo "FAIL: the $m heap run failed"; tail -5 "$work/vh_$m.err"; fails=1; }
  [[ ! -s "$work/vh_$m.log" ]] || { echo "FAIL: $m: a kernel that calls malloc reached the driver: $(calls "vh_$m")"; fails=1; }
  diff -q "$work/off_vheap.out" "$work/vh_$m.out" > /dev/null || { echo "FAIL: $m changes the output of host_gpu_vars heap"; fails=1; }
done
grep -q '^host_gpu_refused: kernel=[^ ]*fetch[^ ]* class=never insn=T\(EX\|LD\)' "$work/vt_turbo.err" || { echo "FAIL: the texture fetch was not refused as class never: $(grep -m2 '^host_gpu_refused' "$work/vt_turbo.err")"; fails=1; }
# 36. a graph's launches.
for m in exact turbo; do
  PROG=vars run "vg_$m" graph VGPU_HOST_GPU=$m "${reach[@]}" || { echo "FAIL: the $m graph run failed"; tail -5 "$work/vg_$m.err"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/vg_$m.log" || { echo "FAIL: $m: a kernel launched from a graph did not reach the card path: $(calls "vg_$m")"; fails=1; }
  diff -q "$work/off_vgraph.out" "$work/vg_$m.out" > /dev/null || { echo "FAIL: $m changes the output of host_gpu_vars graph"; fails=1; }
done
# 35. a call into another section.
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/rdc" > "$work/off_rdc.out" 2> "$work/off_rdc.err" || { echo "FAIL: host_gpu_rdc with the mode off failed"; tail -5 "$work/off_rdc.err"; exit 1; }
PROG=rdc run rdc_turbo x VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 "${reach[@]}" || { echo "FAIL: the turbo rdc run failed"; tail -5 "$work/rdc_turbo.err"; fails=1; }
grep -q '^cuModuleLoadData$' "$work/rdc_turbo.log" || { echo "FAIL: a kernel that calls a function of another section did not reach the card path in turbo mode: $(calls rdc_turbo); $(grep -m2 'calls_out' "$work/rdc_turbo.err")"; fails=1; }
grep -q '^host_gpu_refused:' "$work/rdc_turbo.err" && { echo "FAIL: turbo refused a kernel of host_gpu_rdc: $(grep -m1 '^host_gpu_refused:' "$work/rdc_turbo.err")"; fails=1; }
diff -q "$work/off_rdc.out" "$work/rdc_turbo.out" > /dev/null || { echo "FAIL: turbo mode changes the output of host_gpu_rdc"; fails=1; }
PROG=rdc run rdc_exact x VGPU_HOST_GPU=exact "${reach[@]}" || { echo "FAIL: the exact rdc run failed"; fails=1; }
[[ ! -s "$work/rdc_exact.log" ]] || { echo "FAIL: exact mode sent a kernel with a call to the card: $(calls rdc_exact)"; fails=1; }
# 37. (Round sp69) many short launches of one kernel. The cost: 40 times the shortest launch, and START_LAUNCHES=0.01, so before the 200th launch the start
# needs a launch that repays it by itself (an estimate 80 times the shortest launch) and from the 200th on one that saves a 200th of it (a 5th of the shortest launch): room for a machine
# whose speed changes between the runs (with 100 times and the default 50 the room was 2 times each way, docs/stubflake-r36.md). From the 200th launch on, the launches so far would repay it if the card path took up to half
# the launch (it takes 0.1 ms by the estimate, so the launch must take 0.3 ms or more: see the check).
for arg in many manyfew; do
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" "$arg" > "$work/off_$arg.out" 2> "$work/off_$arg.err" || { echo "FAIL: the $arg run with the mode off failed"; tail -5 "$work/off_$arg.err"; exit 1; }
done
run many_never many VGPU_HOST_GPU=exact VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=1000 || { echo "FAIL: the many run with a start cost of 1000 s failed"; fails=1; }
[[ ! -s "$work/many_never.log" ]] || { echo "FAIL: many reached the driver although the start could never be repaid: $(calls many_never)"; fails=1; }
many_us="$(sed -n 's/^min_launch_us=\([0-9]*\).*/\1/p' "$work/many_never.err" | head -1)"
if [[ -n "$many_us" ]] && (( many_us >= 300 )); then
  many_cost="$(awk -v us="$many_us" 'BEGIN { printf "%.6f", us * 40 / 1e6 }')"
  many=(VGPU_HOST_GPU=exact VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST="$many_cost" VGPU_HOST_GPU_START_LAUNCHES=0.01 STUB_INIT_MS=50)
  run many_run many "${many[@]}" || { echo "FAIL: the many run failed"; tail -5 "$work/many_run.err"; fails=1; }
  grep -q '^cuInit$' "$work/many_run.log" || { echo "FAIL: 400 launches of one kernel, of $many_us us each, did not start a driver that costs $many_cost s: $(calls many_run); $(grep -c 'stays in the simulator' "$work/many_run.err") launches stayed"; fails=1; }
  many_at="$(sed -n 's/.*starts the driver: size rule .* \([0-9]*\) of this kernel).*/\1/p' "$work/many_run.err" | head -1)"
  [[ -n "$many_at" ]] && (( many_at >= 200 && many_at < 400 )) || { echo "FAIL: many started the driver after ${many_at:-?} launches of its kernel, not after 200 to 399: $(grep 'starts the driver' "$work/many_run.err" | head -1)"; fails=1; }
  diff -q "$work/off_many.out" "$work/many_run.out" > /dev/null || { echo "FAIL: the start changes the output of many"; fails=1; }
  run many_old many "${many[@]}" VGPU_HOST_GPU_START_REPEATS=0 || { echo "FAIL: the many run with VGPU_HOST_GPU_START_REPEATS=0 failed"; fails=1; }
  [[ ! -s "$work/many_old.log" ]] || { echo "FAIL: with VGPU_HOST_GPU_START_REPEATS=0 many reached the driver: $(calls many_old)"; fails=1; }
  diff -q "$work/off_many.out" "$work/many_old.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_START_REPEATS=0 changes the output of many"; fails=1; }
  run many_few manyfew "${many[@]}" || { echo "FAIL: the manyfew run failed"; fails=1; }
  [[ ! -s "$work/many_few.log" ]] || { echo "FAIL: 150 launches of one kernel reached the driver: $(calls many_few)"; fails=1; }
  diff -q "$work/off_manyfew.out" "$work/many_few.out" > /dev/null || { echo "FAIL: the mode changes the output of manyfew"; fails=1; }
else
  echo "FAIL: the shortest launch of many took ${many_us:-?} us: too short for the test (under 300 us)"; fails=1
fi
# 38 to 40. (Round sp75) bounded blocks. The rounds: from a timed run of `slow` with 1,024, so that one block of 256 threads takes about 80 ms on
# one host thread here (the wait for a copy is 50 ms, the limit of a block 15 ms).
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" HOST_GPU_LAZY_ROUNDS=1024 "$work/prog" slow > /dev/null 2> "$work/slow_cal.err" || { echo "FAIL: the timed run of slow failed"; tail -5 "$work/slow_cal.err"; exit 1; }
# (processor time, not elapsed: a busy machine must not make the rounds too few)
slow_cal_ms="$(sed -n 's/^first_launch_cpu_ms=\([0-9]*\).*/\1/p' "$work/slow_cal.err" | head -1)"
slow_rounds="$(awk -v ms="${slow_cal_ms:-0}" 'BEGIN { if (ms < 1) ms = 1; r = int(1024 * 80 * 256 / ms); if (r < 4096) r = 4096; if (r > 4000000) r = 4000000; print r }')"
export HOST_GPU_LAZY_ROUNDS="$slow_rounds"
for arg in slow slownone slowfew slowfewnone; do
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" "$arg" > "$work/off_$arg.out" 2> "$work/off_$arg.err" || { echo "FAIL: the $arg run with the mode off failed"; tail -5 "$work/off_$arg.err"; exit 1; }
done
slow_ms="$(sed -n 's/^first_launch_ms=\([0-9]*\).*/\1/p' "$work/off_slow.err" | head -1)"
unfinished_of() { grep -E '^host_gpu_sample: ' "$work/$1.err" | grep -c ' unfinished=1 '; }
small_of() { grep -E '^host_gpu_sample: ' "$work/$1.err" | grep -c ' small=1 '; }
timeouts_of() { sed -n 's/^host_gpu_sampled: .* timeouts=\([0-9]*\) .*/\1/p' "$work/$1.err" | head -1; }
if (( ${slow_ms:-0} * 4 / 256 >= 40 )); then   # (a block takes 40 ms or more: its two runs outlast the wait, and it is stopped at the limit)
  # 38. sent on a block stopped at the limit; the memory the card gets is the memory before the launch.
  # (the copy must be given 30 ms of processor within the 50 ms the process waits: on a busy machine it may not be, and the launch then stays, as
  # before the round. Tried up to three times.)
  # (No start charged, as in the other runs that must send. With the default 0.25 s the timed run had to last 10.4 ms of the 15 ms limit: a copy preempted
  # in its first run does fewer rounds before the limit, and the estimate, a lower bound, then fell under the bar. docs/stubflake-r36.md.)
  for try in 1 2 3; do
    run blk_nop slow "${smp[@]}" VGPU_HOST_GPU_START_COST=0 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: the run of slow on a card that computes nothing failed"; tail -5 "$work/blk_nop.err"; fails=1; }
    [[ "$(timeouts_of blk_nop)" == 0 ]] && break
  done
  read -r smp_n smp_sent <<< "$(sampled_of blk_nop)"
  (( ${smp_n:-0} == 1 && ${smp_sent:-0} == 1 && $(unfinished_of blk_nop) == 1 )) || { echo "FAIL: slow: expected one sample, of a block stopped at the limit, and the launch sent: $(grep -E 'host_gpu_sampled|host_gpu_sample:|sampled' "$work/blk_nop.err" | head -3)"; fails=1; }
  [[ "$(timeouts_of blk_nop)" == 0 ]] || { echo "FAIL: slow: the copy did not answer although its blocks are bounded: $(grep host_gpu_sampled "$work/blk_nop.err")"; fails=1; }
  diff -q "$work/off_slownone.out" "$work/blk_nop.out" > /dev/null || { echo "FAIL: a launch sent on a block stopped at the limit does not leave the memory as it was before the launch"; fails=1; }
  diff -q "$work/off_slow.out" "$work/blk_nop.out" > /dev/null && { echo "FAIL: the run of slow on a card that computes nothing printed the simulator's result: nothing was sent"; fails=1; }
  # 39. the rule before: the copy runs its first block whole, does not answer in time, and the launch is the simulator's.
  run blk_old slow "${smp[@]}" VGPU_HOST_GPU_SAMPLE_BLOCK=0 || { echo "FAIL: the run of slow with VGPU_HOST_GPU_SAMPLE_BLOCK=0 failed"; tail -5 "$work/blk_old.err"; fails=1; }
  read -r smp_n smp_sent <<< "$(sampled_of blk_old)"
  (( ${smp_n:-0} == 1 && ${smp_sent:-1} == 0 )) && [[ "$(timeouts_of blk_old)" == 1 ]] || { echo "FAIL: slow with VGPU_HOST_GPU_SAMPLE_BLOCK=0: expected one sample whose copy did not answer: $(grep host_gpu_sampled "$work/blk_old.err")"; fails=1; }
  [[ ! -s "$work/blk_old.log" ]] || { echo "FAIL: slow with VGPU_HOST_GPU_SAMPLE_BLOCK=0 reached the driver: $(calls blk_old)"; fails=1; }
  diff -q "$work/off_slow.out" "$work/blk_old.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_SAMPLE_BLOCK=0 changes the output of slow"; fails=1; }
  # 40. a grid of 96 blocks with no followed loop: sampled by bounded blocks and sent; not sampled under the rule before.
  run few_nop slowfew "${smp[@]}" VGPU_HOST_GPU_START_COST=0 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: the run of slowfew on a card that computes nothing failed"; tail -5 "$work/few_nop.err"; fails=1; }
  read -r smp_n smp_sent <<< "$(sampled_of few_nop)"
  (( ${smp_n:-0} == 1 && ${smp_sent:-0} == 1 && $(small_of few_nop) == 1 && $(unfinished_of few_nop) == 1 )) || { echo "FAIL: slowfew: expected one sample by bounded blocks of a small grid, and the launch sent: $(grep -E 'host_gpu_sampled|host_gpu_sample:|sampled' "$work/few_nop.err" | head -3)"; fails=1; }
  diff -q "$work/off_slowfewnone.out" "$work/few_nop.out" > /dev/null || { echo "FAIL: a launch of a small grid sent on a stopped block does not leave the memory as it was before the launch"; fails=1; }
  run few_old slowfew "${smp[@]}" VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SAMPLE_BLOCK=0 || { echo "FAIL: the run of slowfew with VGPU_HOST_GPU_SAMPLE_BLOCK=0 failed"; tail -5 "$work/few_old.err"; fails=1; }
  read -r smp_n smp_sent <<< "$(sampled_of few_old)"
  [[ "${smp_n:-x}" == 0 ]] || { echo "FAIL: slowfew with VGPU_HOST_GPU_SAMPLE_BLOCK=0 was sampled: $(grep host_gpu_sampled "$work/few_old.err")"; fails=1; }
  [[ ! -s "$work/few_old.log" ]] || { echo "FAIL: slowfew with VGPU_HOST_GPU_SAMPLE_BLOCK=0 reached the driver: $(calls few_old)"; fails=1; }
  diff -q "$work/off_slowfew.out" "$work/few_old.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_SAMPLE_BLOCK=0 changes the output of slowfew"; fails=1; }
  # 41 to 44. (Round sp76) a kernel's first launch once the driver is up. (The start costs nothing here, so that the first launch is sent whatever
  # the 64 MiB add to its card path; the second launch has no start to repay either way.)
  for arg in two twonone twob twoshort twoshortb; do
    env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" "$arg" > "$work/off_$arg.out" 2> "$work/off_$arg.err" || { echo "FAIL: the $arg run with the mode off failed"; tail -5 "$work/off_$arg.err"; exit 1; }
  done
  after_of() { sed -n 's/^host_gpu_sampled: .* after_driver=\([0-9]*\) .*/\1/p' "$work/$1.err" | head -1; }
  launches_of() { grep -c '^cuLaunchKernel$' "$work/$1.log"; }
  up=("${smp[@]}" VGPU_HOST_GPU_START_COST=0)
  # 41. both launches sent, the second on a sample taken with the driver up.
  for try in 1 2 3; do
    run two_nop two "${up[@]}" STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: the run of two on a card that computes nothing failed"; tail -5 "$work/two_nop.err"; fails=1; }
    [[ "$(timeouts_of two_nop)" == 0 ]] && break
  done
  read -r smp_n smp_sent <<< "$(sampled_of two_nop)"
  (( ${smp_n:-0} == 2 && ${smp_sent:-0} == 2 )) && [[ "$(after_of two_nop)" == 1 && "$(launches_of two_nop)" == 2 ]] || { echo "FAIL: two: expected two samples, the second with the driver up, and both launches sent: $(grep -E 'host_gpu_sampled|host_gpu_nosample|sampled' "$work/two_nop.err" | head -4); $(calls two_nop)"; fails=1; }
  grep -q 'MiB only the card held pulled before a sample' "$work/two_nop.err" || { echo "FAIL: two: nothing was pulled before the sample taken with the driver up, although the card held the memory"; fails=1; }
  diff -q "$work/off_twonone.out" "$work/two_nop.out" > /dev/null || { echo "FAIL: two launches sent to a card that computes nothing do not leave the memory as it was"; fails=1; }
  diff -q "$work/off_two.out" "$work/two_nop.out" > /dev/null && { echo "FAIL: the run of two on a card that computes nothing printed the simulator's result"; fails=1; }
  # 42. the rule before: no sample once the driver has been started; the simulator runs the second launch on what the card left.
  for try in 1 2 3; do
    run two_old two "${up[@]}" VGPU_HOST_GPU_SAMPLE_STARTED=0 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: the run of two with VGPU_HOST_GPU_SAMPLE_STARTED=0 failed"; tail -5 "$work/two_old.err"; fails=1; }
    [[ "$(timeouts_of two_old)" == 0 ]] && break
  done
  read -r smp_n smp_sent <<< "$(sampled_of two_old)"
  (( ${smp_n:-0} == 1 && ${smp_sent:-0} == 1 )) && [[ "$(after_of two_old)" == 0 && "$(launches_of two_old)" == 1 ]] || { echo "FAIL: two with VGPU_HOST_GPU_SAMPLE_STARTED=0: expected one sample and one launch sent: $(grep -E 'host_gpu_sampled|host_gpu_nosample' "$work/two_old.err" | head -3); $(calls two_old)"; fails=1; }
  grep -q '^host_gpu_nosample: .*reason=the driver has been started' "$work/two_old.err" || { echo "FAIL: two with VGPU_HOST_GPU_SAMPLE_STARTED=0: the second kernel was not kept for the driver's start: $(grep '^host_gpu_nosample' "$work/two_old.err" | head -2)"; fails=1; }
  diff -q "$work/off_twob.out" "$work/two_old.out" > /dev/null || { echo "FAIL: with VGPU_HOST_GPU_SAMPLE_STARTED=0 the second launch of two did not run in the simulator on the memory the card left"; fails=1; }
  # 43. a short second launch: sampled with the driver up, kept, run by the simulator on what the card left.
  for try in 1 2 3; do
    run two_short twoshort "${up[@]}" STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: the run of twoshort failed"; tail -5 "$work/two_short.err"; fails=1; }
    [[ "$(timeouts_of two_short)" == 0 ]] && break
  done
  read -r smp_n smp_sent <<< "$(sampled_of two_short)"
  (( ${smp_n:-0} == 2 && ${smp_sent:-0} == 1 )) && [[ "$(after_of two_short)" == 1 && "$(launches_of two_short)" == 1 ]] || { echo "FAIL: twoshort: expected two samples, the second with the driver up and kept: $(grep -E 'host_gpu_sampled|host_gpu_nosample|sampled' "$work/two_short.err" | head -4); $(calls two_short)"; fails=1; }
  diff -q "$work/off_twoshortb.out" "$work/two_short.out" > /dev/null || { echo "FAIL: a launch sampled with the driver up and kept did not run in the simulator on the memory the card left"; fails=1; }
  # 44. a driver that refuses every module: both launches come back to the simulator, and the output is the mode-off output.
  for try in 1 2 3; do
    run two_ref two "${up[@]}" || { echo "FAIL: the run of two against a driver that refuses modules failed"; tail -5 "$work/two_ref.err"; fails=1; }
    [[ "$(timeouts_of two_ref)" == 0 ]] && break
  done
  read -r smp_n smp_sent <<< "$(sampled_of two_ref)"
  (( ${smp_n:-0} == 2 )) && [[ "$(after_of two_ref)" == 1 ]] || { echo "FAIL: two against a driver that refuses modules: expected two samples, the second with the driver up: $(grep -E 'host_gpu_sampled|host_gpu_nosample' "$work/two_ref.err" | head -3)"; fails=1; }
  diff -q "$work/off_two.out" "$work/two_ref.out" > /dev/null || { echo "FAIL: a sample taken with the driver up changes the output of two"; fails=1; }
else
  echo "FAIL: a block of slow took $(( ${slow_ms:-0} * 4 / 256 )) ms with $slow_rounds rounds (a timed run of 1,024 took ${slow_cal_ms:-?} ms): too short for the test (under 40 ms)"; fails=1
fi
unset HOST_GPU_LAZY_ROUNDS
# ---- turbo fit (docs/perf-design/12-host-gpu-turbo.md "Turbo fit") ----
# Turbo mode sends every kernel the card can run (VGPU_HOST_GPU_FIT=1, the default), from the image the CARD runs, whatever the simulated profile is. The stand-in
# card is told what it is (STUB_SM, STUB_MP) and what its limits are (STUB_MAX_THREADS, STUB_SHARED_OPTIN, STUB_MAX_GRID_X, STUB_FUNC_REGS ...).
#  45. a launch of one warp, far under the size rule, goes to the card in turbo mode, and stays in the simulator with VGPU_HOST_GPU_FIT=0 (and in exact mode);
#      a value of the switch that is neither 0 nor 1 turns the mode off with a message;
#  46. a launch that does not fit the card stays in the simulator and the mode goes on: more threads than the card allows a block, than the kernel can run, more
#      registers for the block than the card has, more shared memory, a longer grid, more simulated memory than the card has; the same launch with the card's
#      limits wide enough is sent;
#  47. a kernel with an instruction no turbo class names (ELECT, sm_90) is sent in turbo mode, not in exact mode, and not with
#      VGPU_HOST_GPU_TURBO_OFF=unlisted (class=off);
#  48. a profile of another architecture than the card's (a simulated H100 on an sm_86 card): turbo mode runs, on the card's own cubin (the stand-in says which
#      image it was given); exact mode is off, with its message;
#  49. the image follows the card: sm_86 and sm_80 cubins for an sm_86 card, PTX when no cubin of the card's major runs (an sm_90 card given an sm_86 build),
#      nothing when no image runs (an sm_80 card given an sm_86 build, an sm_86 card given an sm_90 build);
#  50. PTX is given to the card only when its module holds no variable;
#  51. a launch the card refuses after the fit check says so, the simulator runs it, and the output is the mode-off output;
#  52. turbo mode says once that its results may differ from the simulator's; exact mode says nothing of the kind.
if [[ "$cc" == 86 ]]; then
  fitoff() { env VGPU_GPU="${2:-$profile}" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/${PROG:-fit}" "$1" > "$work/off_f_$1.out" 2> "$work/off_f_$1.err" || { echo "FAIL: the $1 run of ${PROG:-fit} with the mode off failed"; tail -5 "$work/off_f_$1.err"; exit 1; }; }
  fitline() { sed -n "s/^host_gpu_fit:\(.*\) $2=\([0-9a-z]*\).*/\2/p" "$work/$1.err" | tail -1; }
  for arg in tiny wide shared grid mem; do fitoff "$arg"; done
  # 45.
  PROG=fit run fit_tiny tiny VGPU_HOST_GPU=turbo || { echo "FAIL: the turbo tiny run failed"; tail -5 "$work/fit_tiny.err"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/fit_tiny.log" || { echo "FAIL: a launch of one warp did not reach the card in turbo mode: $(calls fit_tiny); $(grep -m2 host_gpu "$work/fit_tiny.err")"; fails=1; }
  diff -q "$work/off_f_tiny.out" "$work/fit_tiny.out" > /dev/null || { echo "FAIL: turbo mode with a card that refuses the module changes the output of fit tiny"; fails=1; }
  [[ "$(fitline fit_tiny policy)" == fit ]] || { echo "FAIL: no 'host_gpu_fit: policy=fit' line: $(grep '^host_gpu_fit' "$work/fit_tiny.err")"; fails=1; }
  PROG=fit run fit_rules tiny VGPU_HOST_GPU=turbo VGPU_HOST_GPU_FIT=0 || { echo "FAIL: the turbo tiny run with VGPU_HOST_GPU_FIT=0 failed"; fails=1; }
  [[ ! -s "$work/fit_rules.log" ]] || { echo "FAIL: VGPU_HOST_GPU_FIT=0 sent a launch of one warp to the card: $(calls fit_rules)"; fails=1; }
  [[ "$(fitline fit_rules policy)" == rules ]] || { echo "FAIL: no 'host_gpu_fit: policy=rules' line with VGPU_HOST_GPU_FIT=0: $(grep '^host_gpu_fit' "$work/fit_rules.err")"; fails=1; }
  PROG=fit run fit_exact tiny VGPU_HOST_GPU=exact || { echo "FAIL: the exact tiny run failed"; fails=1; }
  [[ ! -s "$work/fit_exact.log" ]] || { echo "FAIL: exact mode sent a launch of one warp to the card: $(calls fit_exact)"; fails=1; }
  PROG=fit run fit_badsw tiny VGPU_HOST_GPU=turbo VGPU_HOST_GPU_FIT=2 || { echo "FAIL: the run with VGPU_HOST_GPU_FIT=2 failed"; fails=1; }
  [[ ! -s "$work/fit_badsw.log" ]] || { echo "FAIL: VGPU_HOST_GPU_FIT=2 reached the driver: $(calls fit_badsw)"; fails=1; }
  [[ "$(grep -c 'VGPU_HOST_GPU_FIT=2 is not 0 or 1; mode off' "$work/fit_badsw.err")" == 1 ]] || { echo "FAIL: VGPU_HOST_GPU_FIT=2 was not said once to be bad: $(grep -m2 host_gpu "$work/fit_badsw.err")"; fails=1; }
  run fit_exact_sw big VGPU_HOST_GPU=exact VGPU_HOST_GPU_FIT=2 "${reachx[@]}" || { echo "FAIL: the exact run with VGPU_HOST_GPU_FIT=2 failed"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/fit_exact_sw.log" || { echo "FAIL: exact mode was switched off by VGPU_HOST_GPU_FIT (a turbo-only variable)"; fails=1; }
  # 46.
  lim() {   # <tag> <program argument> <expected: refused|sent> [env...]
    local tag=$1 arg=$2 want=$3
    shift 3
    if [[ $want == refused ]]; then
      PROG=fit run "$tag" "$arg" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 STUB_CARD_OK=1 "$@" || { echo "FAIL: the $tag run failed"; tail -5 "$work/$tag.err"; fails=1; }
      ! grep -q '^cuLaunchKernel$' "$work/$tag.log" || { echo "FAIL: $tag: a launch that does not fit the card was sent to it: $(calls "$tag")"; fails=1; }
      (( $(fitline "$tag" refused_fit) >= 1 )) || { echo "FAIL: $tag: refused_fit is not counted: $(grep '^host_gpu_fit' "$work/$tag.err")"; fails=1; }
      grep -q 'does not fit the card' "$work/$tag.err" || { echo "FAIL: $tag: the log does not say that the launch does not fit: $(grep -m2 host_gpu "$work/$tag.err")"; fails=1; }
      grep -q 'failed on the card (error\|; mode off' "$work/$tag.err" && { echo "FAIL: $tag: a launch that does not fit ended the mode: $(grep -m1 'failed on the card (error\|; mode off' "$work/$tag.err")"; fails=1; }
      diff -q "$work/off_f_$arg.out" "$work/$tag.out" > /dev/null || { echo "FAIL: $tag changes the output of fit $arg"; fails=1; }
    else   # (a verify run: the card computes nothing, the program's output is the simulator's)
      PROG=fit run "$tag" "$arg" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_VERIFY=1 STUB_CARD_OK=1 "$@" || { echo "FAIL: the $tag run failed"; tail -5 "$work/$tag.err"; fails=1; }
      grep -q '^cuLaunchKernel$' "$work/$tag.log" || { echo "FAIL: $tag: a launch that fits the card was not sent: $(calls "$tag"); $(grep -m2 host_gpu "$work/$tag.err")"; fails=1; }
      (( $(fitline "$tag" refused_fit) == 0 )) || { echo "FAIL: $tag: a launch that fits was counted as not fitting"; fails=1; }
      diff -q "$work/off_f_$arg.out" "$work/$tag.out" > /dev/null || { echo "FAIL: $tag changes the output of fit $arg"; fails=1; }
    fi
  }
  lim fl_threads wide refused STUB_MAX_THREADS=512
  lim fl_threads_ok wide sent
  lim fl_blockx wide refused STUB_MAX_BLOCK_X=512
  lim fl_kernel wide refused STUB_FUNC_MAX_THREADS=512
  lim fl_regs wide refused STUB_FUNC_REGS=100
  lim fl_regs_ok wide sent STUB_FUNC_REGS=64
  lim fl_shared shared refused STUB_SHARED_OPTIN=49152
  lim fl_shared_ok shared sent STUB_SHARED_OPTIN=65536
  lim fl_shared_static shared refused STUB_FUNC_SHARED=40000
  lim fl_grid grid refused STUB_MAX_GRID_X=1000
  lim fl_grid_ok grid sent STUB_MAX_GRID_X=4096
  lim fl_mem mem refused STUB_TOTAL_MIB=4
  lim fl_mem_ok mem sent STUB_TOTAL_MIB=4096
  # 46b. a cooperative launch goes to the card as one, when the card can hold the grid at once (#661); VGPU_HOST_GPU_COOP=0 and exact mode keep it
  # in the simulator. A launch with an argument into mapped host memory goes with the memory registered at its own address; VGPU_HOST_GPU_HOSTMAP=0,
  # exact mode, a registration the driver refuses, and a device pointer that is not the host pointer keep it in the simulator.
  PROG=coop fitoff coop
  fitoff hostmap
  turbo_field() { grep -m1 '^host_gpu_turbo:' "$work/$1.err" | grep -o "$2=[0-9]*" | cut -d= -f2; }
  coop_case() {   # <tag> <sent|kept> [env...]
    local tag=$1 want=$2
    shift 2
    PROG=coop run "$tag" coop VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_VERIFY=1 STUB_CARD_OK=1 "$@" || { echo "FAIL: the $tag run failed"; tail -5 "$work/$tag.err"; fails=1; }
    ! grep -q '^cuLaunchKernel$' "$work/$tag.log" || { echo "FAIL: $tag: a cooperative launch was made with cuLaunchKernel: $(calls "$tag")"; fails=1; }
    if [[ $want == sent ]]; then
      grep -q '^cuLaunchCooperativeKernel$' "$work/$tag.log" || { echo "FAIL: $tag: a cooperative launch that fits the card was not sent: $(calls "$tag"); $(grep -m2 host_gpu "$work/$tag.err")"; fails=1; }
    else
      ! grep -q '^cuLaunchCooperativeKernel$' "$work/$tag.log" || { echo "FAIL: $tag: a cooperative launch that must stay was sent: $(calls "$tag")"; fails=1; }
    fi
    grep -q 'launch=0' "$work/$tag.out" || { echo "FAIL: $tag: the simulator did not run the launch: $(cat "$work/$tag.out")"; fails=1; }
    grep -q '; mode off\|failed on the card (error' "$work/$tag.err" && { echo "FAIL: $tag: the mode ended: $(grep -m1 '; mode off\|failed on the card (error' "$work/$tag.err")"; fails=1; }
  }
  coop_case co_sent sent
  coop_case co_off kept VGPU_HOST_GPU_COOP=0
  coop_case co_exact kept VGPU_HOST_GPU=exact
  coop_case co_fits sent FIT_COOP_BLOCKS=40 STUB_OCC=2
  coop_case co_big kept FIT_COOP_BLOCKS=40 STUB_OCC=1
  coop_case co_nocoop kept STUB_COOP=0
  grep -q 'cooperative grid that the card cannot hold' "$work/co_big.err" || { echo "FAIL: co_big: the log does not say the grid is too large for the card: $(grep -m2 host_gpu "$work/co_big.err")"; fails=1; }
  (( $(fitline co_big refused_fit) >= 1 )) || { echo "FAIL: co_big: refused_fit is not counted"; fails=1; }
  hostmap_case() {   # <tag> <sent|kept> [env...]
    local tag=$1 want=$2
    shift 2
    PROG=fit run "$tag" hostmap VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_VERIFY=1 STUB_CARD_OK=1 "$@" || { echo "FAIL: the $tag run failed"; tail -5 "$work/$tag.err"; fails=1; }
    diff -q "$work/off_f_hostmap.out" "$work/$tag.out" > /dev/null || { echo "FAIL: $tag changes the output of fit hostmap: $(cat "$work/$tag.out")"; fails=1; }
    if [[ $want == sent ]]; then
      grep -q '^cuLaunchKernel$' "$work/$tag.log" && grep -q '^cuMemHostRegister$' "$work/$tag.log" || { echo "FAIL: $tag: a launch with a mapped host argument was not sent with its memory registered: $(calls "$tag"); $(grep -m2 host_gpu "$work/$tag.err")"; fails=1; }
      # (the stand-in card computes nothing, so the card's bytes of the host buffer are zeros and the simulator's are not: the compare must have seen the buffer)
      (( $(turbo_field "$tag" words_different) >= 32 )) || { echo "FAIL: $tag: the verify compare did not include the mapped host buffer: $(grep -m1 '^host_gpu_turbo' "$work/$tag.err")"; fails=1; }
    else
      ! grep -q '^cuLaunchKernel$' "$work/$tag.log" || { echo "FAIL: $tag: a launch with a mapped host argument that must stay was sent: $(calls "$tag")"; fails=1; }
    fi
    grep -q '; mode off\|failed on the card (error' "$work/$tag.err" && { echo "FAIL: $tag: the mode ended: $(grep -m1 '; mode off\|failed on the card (error' "$work/$tag.err")"; fails=1; }
  }
  hostmap_case hm_sent sent
  hostmap_case hm_off kept VGPU_HOST_GPU_HOSTMAP=0
  ! grep -q '^cuMemHostRegister$' "$work/hm_off.log" || { echo "FAIL: hm_off: memory was registered with the switch off"; fails=1; }
  hostmap_case hm_exact kept VGPU_HOST_GPU=exact
  hostmap_case hm_regfail kept STUB_HOSTREG_FAIL=1
  (( $(fitline hm_regfail refused_fit) >= 1 )) && grep -q 'mapped host memory at its own address' "$work/hm_regfail.err" || { echo "FAIL: hm_regfail: the refusal is not counted and said: $(grep -m2 host_gpu "$work/hm_regfail.err")"; fails=1; }
  hostmap_case hm_shift kept STUB_HOSTPTR_SHIFT=4096
  grep -q '^cuMemHostUnregister$' "$work/hm_shift.log" || { echo "FAIL: hm_shift: a registration whose device pointer is not the host pointer was kept: $(calls hm_shift)"; fails=1; }
  # 47.
  # (QMMA below needs nvcc 12.4 or later: ptxas 12.0 has no FP8 mma. The ELECT and the PTX atomic steps run on every toolchain: nvcc 12.4 spells ELECT with a register-mask
  # operand and a float atomic with an unused result as `red`; the decoder reads the first and host_gpu_fit.cu's fatom uses its result, so the second is `atom` everywhere)
  if (( nvv >= 124 )); then
    # (QMMA, FP8 tensor cores, sm_89: no class names it, and a card that has it runs it)
    PROG=fit89 fitoff qmma nvidia/rtx4090
    for m in turbo exact; do
      PROG=fit89 run "fe_$m" qmma VGPU_GPU=nvidia/rtx4090 STUB_SM=89 STUB_MP=128 VGPU_HOST_GPU=$m VGPU_HOST_GPU_LOG=1 "${reachx[@]}" || { echo "FAIL: the $m qmma run failed"; tail -5 "$work/fe_$m.err"; fails=1; }
      diff -q "$work/off_f_qmma.out" "$work/fe_$m.out" > /dev/null || { echo "FAIL: $m changes the output of fit89 qmma"; fails=1; }
    done
    grep -q '^cuModuleLoadData$' "$work/fe_turbo.log" && grep -q '^image elf sm_89$' "$work/fe_turbo.log" || { echo "FAIL: a kernel with an instruction no class names did not reach the card in turbo mode: $(calls fe_turbo); $(grep -m3 host_gpu "$work/fe_turbo.err")"; fails=1; }
    grep -q '^host_gpu_refused:' "$work/fe_turbo.err" && { echo "FAIL: turbo refused a kernel with an unlisted instruction: $(grep -m1 '^host_gpu_refused' "$work/fe_turbo.err")"; fails=1; }
    grep -q 'classes: .*unlisted' "$work/fe_turbo.err" || { echo "FAIL: the kernel's classes do not include unlisted: $(grep -m2 'classes:' "$work/fe_turbo.err")"; fails=1; }
    ! grep -q '^cuModuleLoadData$' "$work/fe_exact.log" || { echo "FAIL: exact mode sent a kernel with an unlisted instruction to the card: $(calls fe_exact)"; fails=1; }
    PROG=fit89 run fe_off qmma VGPU_GPU=nvidia/rtx4090 STUB_SM=89 STUB_MP=128 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_TURBO_OFF=unlisted "${reachx[@]}" || { echo "FAIL: the qmma run with unlisted off failed"; fails=1; }
    ! grep -q '^cuModuleLoadData$' "$work/fe_off.log" || { echo "FAIL: VGPU_HOST_GPU_TURBO_OFF=unlisted did not keep the kernel in the simulator: $(calls fe_off)"; fails=1; }
    grep -q '^host_gpu_refused: kernel=[^ ]* class=off insn=QMMA' "$work/fe_off.err" || { echo "FAIL: no class=off line for QMMA: $(grep -m2 '^host_gpu_refused' "$work/fe_off.err")"; fails=1; }
  fi
  # (ELECT, sm_90: a form no card run has shown safe: class never in turbo, exact refuses it too)
  PROG=fit90 fitoff elect nvidia/h100
  grep -q '^mode=elect sum=1$' "$work/off_f_elect.out" || { echo "FAIL: the sm_90 build of fit elect printed: $(cat "$work/off_f_elect.out")"; fails=1; }
  PROG=fit90 run fe_elect elect VGPU_GPU=nvidia/h100 STUB_SM=90 STUB_MP=132 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 "${reachx[@]}" || { echo "FAIL: the turbo elect run failed"; fails=1; }
  ! grep -q '^cuModuleLoadData$' "$work/fe_elect.log" && grep -q '^host_gpu_refused: kernel=[^ ]* class=never insn=ELECT' "$work/fe_elect.err" || { echo "FAIL: ELECT (an sm_90 form no card run has shown safe) was not refused as class never: $(calls fe_elect); $(grep -m2 '^host_gpu_refused' "$work/fe_elect.err")"; fails=1; }
  diff -q "$work/off_f_elect.out" "$work/fe_elect.out" > /dev/null || { echo "FAIL: the elect refusal changes the output"; fails=1; }
  # 48. a simulated H100 (sm_90) on an sm_86 card: turbo mode runs the card's own sm_86 cubin; exact mode is off.
  fitoff tiny nvidia/h100
  PROG=fit run h_turbo tiny VGPU_GPU=nvidia/h100 STUB_SM=86 STUB_MP=28 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the turbo run of an H100 profile on an sm_86 card failed"; tail -5 "$work/h_turbo.err"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/h_turbo.log" && grep -q '^image elf sm_86$' "$work/h_turbo.log" || { echo "FAIL: an H100 profile on an sm_86 card did not give the card its sm_86 cubin: $(calls h_turbo); $(grep -m3 host_gpu "$work/h_turbo.err")"; fails=1; }
  grep -q 'is not the simulated device\|mode off' "$work/h_turbo.err" && { echo "FAIL: turbo mode went off for a profile of another architecture: $(grep -m1 'mode off' "$work/h_turbo.err")"; fails=1; }
  [[ "$(fitline h_turbo card_sm)" == 86 && "$(fitline h_turbo card_sms)" == 28 ]] || { echo "FAIL: the card's architecture is not in the host_gpu_fit line: $(grep '^host_gpu_fit' "$work/h_turbo.err")"; fails=1; }
  diff -q "$work/off_f_tiny.out" "$work/h_turbo.out" > /dev/null || { echo "FAIL: turbo mode changes the output of fit tiny under an H100 profile"; fails=1; }
  # ... the same two gates in exact mode, which keeps them: a card of another architecture, and a card with another SM count, than the profile's
  run gate_sm big VGPU_HOST_GPU=exact STUB_SM=90 STUB_MP=132 "${reachx[@]}" || { echo "FAIL: the exact run on an sm_90 card failed"; fails=1; }
  grep -q 'the card (sm_90, 132 SMs) is not the simulated device (sm_86, 28 SMs); mode off' "$work/gate_sm.err" && ! grep -q '^cuModuleLoadData$' "$work/gate_sm.log" || { echo "FAIL: exact mode ran on a card of another architecture than the profile's: $(calls gate_sm); $(grep -m2 host_gpu "$work/gate_sm.err")"; fails=1; }
  run gate_mp big VGPU_HOST_GPU=exact STUB_MP=80 "${reachx[@]}" || { echo "FAIL: the exact run on a card of 80 SMs failed"; fails=1; }
  grep -q 'the card (sm_86, 80 SMs) is not the simulated device (sm_86, 28 SMs); mode off' "$work/gate_mp.err" && ! grep -q '^cuModuleLoadData$' "$work/gate_mp.log" || { echo "FAIL: exact mode ran on a card with another SM count than the profile's: $(calls gate_mp); $(grep -m2 host_gpu "$work/gate_mp.err")"; fails=1; }
  # ... and turbo mode runs on both (the program is `big`: launches that the performance rules send)
  run gate_t_sm big VGPU_HOST_GPU=turbo STUB_SM=90 STUB_MP=132 "${reachx[@]}" || { echo "FAIL: the turbo run on an sm_90 card failed"; fails=1; }
  grep -q 'is not the simulated device\|; mode off' "$work/gate_t_sm.err" && { echo "FAIL: turbo mode went off for a card of another architecture: $(grep -m1 'mode off' "$work/gate_t_sm.err")"; fails=1; }
  grep -q '^image ptx$' "$work/gate_t_sm.log" || { echo "FAIL: an sm_90 card was not given the PTX of an sm_86 build: $(calls gate_t_sm); $(grep -m2 host_gpu "$work/gate_t_sm.err")"; fails=1; }
  run gate_t_mp big VGPU_HOST_GPU=turbo STUB_MP=80 "${reachx[@]}" || { echo "FAIL: the turbo run on a card of 80 SMs failed"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/gate_t_mp.log" && ! grep -q '; mode off' "$work/gate_t_mp.err" || { echo "FAIL: turbo mode did not run on a card with another SM count than the profile's: $(calls gate_t_mp); $(grep -m2 host_gpu "$work/gate_t_mp.err")"; fails=1; }
  for t in gate_sm gate_mp gate_t_sm gate_t_mp; do diff -q "$work/off_big.out" "$work/$t.out" > /dev/null || { echo "FAIL: $t changes the output of big"; fails=1; }; done
  # 49. the image follows the card.
  img() {   # <tag> <program> <card sm> <expected image line, or none> [env...]
    local tag=$1 prog=$2 sm=$3 want=$4
    shift 4
    PROG=$prog run "$tag" tiny STUB_SM="$sm" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 "$@" || { echo "FAIL: the $tag run failed"; tail -5 "$work/$tag.err"; fails=1; }
    diff -q "$work/off_f_tiny.out" "$work/$tag.out" > /dev/null || { echo "FAIL: $tag changes the output of tiny"; fails=1; }
    if [[ $want == none ]]; then
      ! grep -q '^cuModuleLoadData$' "$work/$tag.log" || { echo "FAIL: $tag: an image that does not run on sm_$sm was given to the card: $(calls "$tag")"; fails=1; }
      (( $(fitline "$tag" refused_image) >= 1 )) || { echo "FAIL: $tag: no image refusal counted: $(grep '^host_gpu_fit' "$work/$tag.err")"; fails=1; }
      grep -q 'no image of the module runs on the card' "$work/$tag.err" || { echo "FAIL: $tag: the reason is not said: $(grep -m2 host_gpu "$work/$tag.err")"; fails=1; }
    else
      grep -q "^$want\$" "$work/$tag.log" || { echo "FAIL: $tag: the card was not given '$want': $(grep '^image' "$work/$tag.log" | head -2)"; fails=1; }
    fi
  }
  img im_86 fit 86 "image elf sm_86"
  img im_80 fit80 86 "image elf sm_80"                      # the same major, a lower minor
  img im_ptx fit 90 "image ptx" STUB_MP=132                   # an sm_90 card: the sm_86 cubin does not run, its PTX does
  img im_75p fit75p 86 "image ptx"                            # a build that holds PTX for compute_75 only: the driver compiles it
  img im_none fit 80 none STUB_MP=108 VGPU_HOST_GPU_JIT_WIDE=0  # an sm_80 card, an sm_86 build: no cubin and no PTX that runs (before round 27)
  img im_wide80 fit 80 "image ptx" STUB_MP=108                # round 27 (patch 0065): the compute_86 PTX is given to it with its target rewritten
  grep -q '^ptx_target sm_80$' "$work/im_wide80.log" || { echo "FAIL: im_wide80: the PTX's target was not rewritten: $(calls im_wide80)"; fails=1; }
  fitoff tiny nvidia/h100
  PROG=fit90 fitoff tiny nvidia/h100
  img_h() { PROG=fit90 run "$1" tiny VGPU_GPU=nvidia/h100 STUB_SM="$2" STUB_MP=28 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the $1 run failed"; fails=1; }; }
  # (the sm_90 build holds an ELECT kernel, so its PTX is refused for the card; the reason is the form, not a missing image)
  img_h im_90_on_86 86
  ! grep -q '^cuModuleLoadData$' "$work/im_90_on_86.log" && grep -q 'compute_90 PTX could be retargeted to sm_86 but the PTX uses an sm_90 or later form (elect' "$work/im_90_on_86.err" || { echo "FAIL: an sm_90 build with an ELECT kernel reached an sm_86 card: $(calls im_90_on_86); $(grep -m2 host_gpu "$work/im_90_on_86.err")"; fails=1; }
  diff -q "$work/off_f_tiny.out" "$work/im_90_on_86.out" > /dev/null || { echo "FAIL: the sm_90 build under an H100 profile changes its output on an sm_86 card"; fails=1; }
  # ... and the one without it (PTX for compute_90 only) is retargeted: the driver is given `.target sm_86`, and the card path is reached; not on an sm_90 card (the PTX is its own),
  # not on sm_75 or sm_89 (the rule is for sm_80, 86 and 87), and VGPU_HOST_GPU_FIT=0 does the same (the rule is the image's, not the size rule's)
  PROG=fit90p fitoff tiny nvidia/h100
  rt90() { PROG=fit90p run "$1" tiny VGPU_GPU=nvidia/h100 STUB_SM="$2" STUB_MP=28 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 STUB_CARD_OK=1 VGPU_HOST_GPU_VERIFY=1 "${@:3}" || { echo "FAIL: the $1 run failed"; fails=1; }; }
  rt90 rt_86 86
  grep -q '^image ptx$' "$work/rt_86.log" && grep -q '^ptx_target sm_86$' "$work/rt_86.log" || { echo "FAIL: plain sm_90 PTX was not given to an sm_86 card with its target rewritten: $(grep -E '^image|^ptx_target' "$work/rt_86.log" | tr '\n' ' ')"; fails=1; }
  [[ "$(fitline rt_86 retargeted)" == 1 ]] || { echo "FAIL: no retargeted module counted: $(grep '^host_gpu_fit' "$work/rt_86.err")"; fails=1; }
  diff -q "$work/off_f_tiny.out" "$work/rt_86.out" > /dev/null || { echo "FAIL: a retargeted module changes the output"; fails=1; }
  rt90 rt_80 80
  grep -q '^ptx_target sm_80$' "$work/rt_80.log" || { echo "FAIL: not retargeted to an sm_80 card: $(grep -E '^image|^ptx_target' "$work/rt_80.log" | tr '\n' ' ')"; fails=1; }
  rt90 rt_90 90 STUB_MP=132
  grep -q '^ptx_target sm_90$' "$work/rt_90.log" && [[ "$(fitline rt_90 retargeted)" == 0 ]] || { echo "FAIL: an sm_90 card was given a retargeted module: $(grep -E '^image|^ptx_target' "$work/rt_90.log" | tr '\n' ' ')"; fails=1; }
  # (round 27, patch 0065, docs/card-eligible-r27.md: the rule before it is VGPU_HOST_GPU_JIT_WIDE=0, which keeps sm_75 and sm_89 cards out)
  for sm in 75 89; do
    rt90 rt_old_$sm $sm VGPU_HOST_GPU_JIT_WIDE=0
    ! grep -q '^cuModuleLoadData$' "$work/rt_old_$sm.log" || { echo "FAIL: plain sm_90 PTX was retargeted for an sm_$sm card with VGPU_HOST_GPU_JIT_WIDE=0"; fails=1; }
  done
  # 49b. (round 27) the wider retarget: an sm_89 or sm_75 card is given the sm_90 PTX with its target rewritten (host_gpu_jit: counts it); the output is
  # the mode-off output. A driver older than the PTX's .version is given the text with the driver's .version (STUB_DRIVER_VERSION=12040: 8.4); without
  # the lowering (a driver that says no version) it refuses the module (222) and the module stays in the simulator.
  jitline() { sed -n "s/^host_gpu_jit:.* $2=\([0-9]*\).*/\1/p" "$work/$1.err" | tail -1; }
  for sm in 75 89; do
    rt90 rt_$sm $sm
    grep -q '^image ptx$' "$work/rt_$sm.log" && grep -q "^ptx_target sm_$sm\$" "$work/rt_$sm.log" || { echo "FAIL: plain sm_90 PTX was not given to an sm_$sm card with its target rewritten: $(grep -E '^image|^ptx_target' "$work/rt_$sm.log" | tr '\n' ' '); $(grep -m2 host_gpu "$work/rt_$sm.err")"; fails=1; }
    [[ "$(fitline rt_$sm retargeted)" == 1 && "$(jitline rt_$sm wide_retargeted)" == 1 ]] || { echo "FAIL: rt_$sm: the wider retarget was not counted: $(grep -E '^host_gpu_(fit|jit)' "$work/rt_$sm.err")"; fails=1; }
    diff -q "$work/off_f_tiny.out" "$work/rt_$sm.out" > /dev/null || { echo "FAIL: a module retargeted to sm_$sm changes the output"; fails=1; }
  done
  rt90 rt_ver 89 STUB_PTX_ISA=84 STUB_DRIVER_VERSION=12040
  grep -q '^ptx_version 8.4$' "$work/rt_ver.log" && [[ "$(jitline rt_ver lowered)" == 1 ]] && ! grep -q 'cuModuleLoadData failed' "$work/rt_ver.err" || { echo "FAIL: the PTX .version was not lowered to the driver's: $(grep -E '^ptx_version' "$work/rt_ver.log" | tr '\n' ' '); $(grep -E '^host_gpu_jit|cuModuleLoadData failed' "$work/rt_ver.err")"; tk13_fail; }
  diff -q "$work/off_f_tiny.out" "$work/rt_ver.out" > /dev/null || { echo "FAIL: a lowered .version changes the output"; fails=1; }
  rt90 rt_ver_no 89 STUB_PTX_ISA=84
  grep -q 'cuModuleLoadData failed (222)' "$work/rt_ver_no.err" && [[ "$(jitline rt_ver_no lowered)" == 0 ]] || { echo "FAIL: with no driver version the PTX was lowered or loaded: $(grep -E '^host_gpu_jit|cuModuleLoadData failed' "$work/rt_ver_no.err")"; tk13_fail; }
  diff -q "$work/off_f_tiny.out" "$work/rt_ver_no.out" > /dev/null || { echo "FAIL: a refused .version changes the output"; fails=1; }
  # a card that refuses the compiled module (the driver's JIT fails): the module stays in the simulator, the mode goes on, the output is the mode-off output
  rt90 rt_jit 86 STUB_CARD_OK=0
  [[ "$(grep -c '^cuModuleLoadData$' "$work/rt_jit.log")" == 1 ]] && grep -q 'cuModuleLoadData failed (1) for the card.s compute_90 PTX retargeted to sm_86' "$work/rt_jit.err" || { echo "FAIL: a failed JIT of a retargeted module was not said once or was retried: $(calls rt_jit); $(grep -m3 host_gpu "$work/rt_jit.err")"; fails=1; }
  ! grep -q 'mode off' "$work/rt_jit.err" || { echo "FAIL: a failed JIT ended turbo mode: $(grep -m1 'mode off' "$work/rt_jit.err")"; fails=1; }
  # 49b. (round 28, docs/models-r28.md) griddepcontrol, programmatic dependent launch, as ggml's CUDA kernels hold it: PTX for compute_90 with both forms
  # reaches an sm_90 card (its own architecture) and runs there (the launch is sent, verify keeps the output the mode-off output); retargeted for an sm_86
  # card it is refused for the form, which ptxas lacks there.
  PROG=fit90g fitoff gdc nvidia/h100
  grep -q '^mode=gdc sum=' "$work/off_f_gdc.out" || { echo "FAIL: the griddepcontrol build of fit gdc printed: $(cat "$work/off_f_gdc.out")"; fails=1; }
  gdc() { PROG=fit90g run "$1" gdc VGPU_GPU=nvidia/h100 STUB_SM="$2" STUB_MP=28 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 STUB_CARD_OK=1 VGPU_HOST_GPU_VERIFY=1 "${reachx[@]}" "${@:3}" || { echo "FAIL: the $1 run failed"; tail -5 "$work/$1.err"; fails=1; }; }
  gdc gd_90 90 STUB_MP=132
  grep -q '^cuModuleLoadData$' "$work/gd_90.log" && grep -q '^cuLaunchKernel$' "$work/gd_90.log" || { echo "FAIL: PTX with griddepcontrol did not run on an sm_90 card: $(calls gd_90); $(grep -m3 host_gpu "$work/gd_90.err")"; fails=1; }
  ! grep -q 'griddepcontrol' "$work/gd_90.err" || { echo "FAIL: griddepcontrol was refused for an sm_90 card: $(grep -m1 griddepcontrol "$work/gd_90.err")"; fails=1; }
  diff -q "$work/off_f_gdc.out" "$work/gd_90.out" > /dev/null || { echo "FAIL: griddepcontrol on the card changes the output of fit gdc"; fails=1; }
  gdc gd_86 86
  ! grep -q '^cuLaunchKernel$' "$work/gd_86.log" && grep -q 'griddepcontrol, which the card.s architecture lacks' "$work/gd_86.err" || { echo "FAIL: griddepcontrol reached an sm_86 card retargeted: $(calls gd_86); $(grep -m3 host_gpu "$work/gd_86.err")"; fails=1; }
  diff -q "$work/off_f_gdc.out" "$work/gd_86.out" > /dev/null || { echo "FAIL: the griddepcontrol refusal changes the output of fit gdc"; fails=1; }
  # 49c. (round 28, docs/models-r28.md) stmatrix, as Triton's FP8 block matmuls for sm_90+ hold it: PTX for compute_90 reaches an sm_90 card and runs there
  # (verify keeps the output the mode-off output); retargeted for an sm_86 card it is refused for the form.
  PROG=fit90s fitoff stm nvidia/h100
  grep -q '^mode=stm sum=' "$work/off_f_stm.out" || { echo "FAIL: the stmatrix build of fit stm printed: $(cat "$work/off_f_stm.out")"; fails=1; }
  stmr() { PROG=fit90s run "$1" stm VGPU_GPU=nvidia/h100 STUB_SM="$2" STUB_MP=28 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 STUB_CARD_OK=1 VGPU_HOST_GPU_VERIFY=1 "${reachx[@]}" "${@:3}" || { echo "FAIL: the $1 run failed"; tail -5 "$work/$1.err"; fails=1; }; }
  stmr sm_90s 90 STUB_MP=132
  grep -q '^cuModuleLoadData$' "$work/sm_90s.log" && grep -q '^cuLaunchKernel$' "$work/sm_90s.log" || { echo "FAIL: PTX with stmatrix did not run on an sm_90 card: $(calls sm_90s); $(grep -m3 host_gpu "$work/sm_90s.err")"; fails=1; }
  ! grep -q 'stmatrix' "$work/sm_90s.err" || { echo "FAIL: stmatrix was refused for an sm_90 card: $(grep -m1 stmatrix "$work/sm_90s.err")"; fails=1; }
  diff -q "$work/off_f_stm.out" "$work/sm_90s.out" > /dev/null || { echo "FAIL: stmatrix on the card changes the output of fit stm"; fails=1; }
  stmr sm_86s 86
  ! grep -q '^cuLaunchKernel$' "$work/sm_86s.log" && grep -q 'stmatrix, which the card.s architecture lacks' "$work/sm_86s.err" || { echo "FAIL: stmatrix reached an sm_86 card retargeted: $(calls sm_86s); $(grep -m3 host_gpu "$work/sm_86s.err")"; fails=1; }
  diff -q "$work/off_f_stm.out" "$work/sm_86s.out" > /dev/null || { echo "FAIL: the stmatrix refusal changes the output of fit stm"; fails=1; }
  # 50. PTX with module variables is not given to the card.
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/varsp" vars > "$work/off_varsp.out" 2> "$work/off_varsp.err" || { echo "FAIL: the PTX build of host_gpu_vars with the mode off failed"; tail -5 "$work/off_varsp.err"; exit 1; }
  PROG=varsp run vp_ptx vars STUB_SM=90 STUB_MP=132 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the PTX-only vars run failed"; tail -5 "$work/vp_ptx.err"; fails=1; }
  ! grep -q '^cuModuleLoadData$' "$work/vp_ptx.log" || { echo "FAIL: PTX with module variables was given to the card: $(calls vp_ptx)"; fails=1; }
  grep -q 'the PTX declares a module variable' "$work/vp_ptx.err" || { echo "FAIL: the PTX's variables were not the reason: $(grep -m3 host_gpu "$work/vp_ptx.err")"; fails=1; }
  diff -q "$work/off_varsp.out" "$work/vp_ptx.out" > /dev/null || { echo "FAIL: turbo mode changes the output of the PTX build of host_gpu_vars"; fails=1; }
  # 51. a card that takes the module and refuses the launch (error 701): the mode ends, the simulator runs it, the output is the mode-off output.
  PROG=fit run lf_run wide VGPU_HOST_GPU=turbo STUB_CARD_OK=1 STUB_LAUNCH_FAIL=701 || { echo "FAIL: the run against a card that refuses the launch failed (exit $?): $(tail -3 "$work/lf_run.err")"; fails=1; }
  grep -q 'wide.* failed on the card (error 701); mode off, the simulator runs it' "$work/lf_run.err" || { echo "FAIL: a launch the card refused was not said: $(grep -m2 host_gpu "$work/lf_run.err")"; fails=1; }
  diff -q "$work/off_f_wide.out" "$work/lf_run.out" > /dev/null || { echo "FAIL: a launch the card refused changes the output of fit wide"; fails=1; }
  # 54. a module the card compiles from PTX obeys the turbo switches as a cubin does: a float atomic in it is kept out by VGPU_HOST_GPU_ATOMICS=0 and TURBO_OFF=atomics
  # (the class of a PTX module is that of all its kernels: its first kernel's launch is refused for the atomic of another)
  FIT_ATOM=1 PROG=fit75p run pa_on tiny VGPU_HOST_GPU=turbo || { echo "FAIL: the PTX atomic run failed"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/pa_on.log" && grep -q '^image ptx$' "$work/pa_on.log" || { echo "FAIL: PTX with a float atomic did not reach the card by default: $(calls pa_on)"; fails=1; }
  for sw in VGPU_HOST_GPU_ATOMICS=0 VGPU_HOST_GPU_TURBO_OFF=atomics; do
    FIT_ATOM=1 PROG=fit75p run pa_off tiny VGPU_HOST_GPU=turbo "$sw" || { echo "FAIL: the PTX atomic run with $sw failed"; fails=1; }
    ! grep -q '^cuModuleLoadData$' "$work/pa_off.log" || { echo "FAIL: $sw did not keep a PTX module with a float atomic out of the card: $(calls pa_off)"; fails=1; }
    grep -q '^host_gpu_refused: kernel=[^ ]* class=\(atomics\|off\) insn=PTX' "$work/pa_off.err" || { echo "FAIL: $sw: no class line for the PTX module: $(grep -m2 '^host_gpu_refused' "$work/pa_off.err")"; fails=1; }
  done
  # (a float reduction with no returned value, `red.global.add.f32`, is its own class, float-red: the atomics switches leave it to the card and only TURBO_OFF=red keeps it out.
  # nvcc 12.4 writes an atomic with an unused result as `red`, 12.8 and later as `atom`: fit75r has the reduction by inline asm and no atomic, so the PTX is the same on every nvcc)
  for sw in VGPU_HOST_GPU_ATOMICS=0 VGPU_HOST_GPU_TURBO_OFF=atomics; do
    FIT_RED=1 PROG=fit75r run pr_on tiny VGPU_HOST_GPU=turbo "$sw" || { echo "FAIL: the PTX reduction run with $sw failed"; fails=1; }
    grep -q '^cuModuleLoadData$' "$work/pr_on.log" && grep -q '^image ptx$' "$work/pr_on.log" || { echo "FAIL: $sw kept a PTX module with a float reduction (class float-red) out of the card: $(calls pr_on); $(grep -m2 '^host_gpu_refused' "$work/pr_on.err")"; fails=1; }
  done
  FIT_RED=1 PROG=fit75r run pr_off tiny VGPU_HOST_GPU=turbo VGPU_HOST_GPU_TURBO_OFF=red || { echo "FAIL: the PTX reduction run with TURBO_OFF=red failed"; fails=1; }
  ! grep -q '^cuModuleLoadData$' "$work/pr_off.log" || { echo "FAIL: TURBO_OFF=red did not keep a PTX module with a float reduction out of the card: $(calls pr_off)"; fails=1; }
  grep -q '^host_gpu_refused: kernel=[^ ]* class=off insn=PTX' "$work/pr_off.err" || { echo "FAIL: TURBO_OFF=red: no class line for the PTX module: $(grep -m2 '^host_gpu_refused' "$work/pr_off.err")"; fails=1; }
  # 55. variables in a card image that is not the simulator's: host_gpu_vars built for sm_80 and sm_86, an sm_80 card, the simulator on sm_86 (it runs the sm_86 image): the card's own
  # sm_80 cubin has the same layout, is given the simulator's addresses (no relocation left against a variable) and the kernels reach the card.
  PROG=vars80 run va_80 vars STUB_SM=80 STUB_MP=108 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the sm_80 card vars run failed"; tail -3 "$work/va_80.err"; fails=1; }
  grep -q '^image elf sm_80$' "$work/va_80.log" && grep -q '^relocs_to_variables 0$' "$work/va_80.log" || { echo "FAIL: the sm_80 cubin of a module with variables was not given to the sm_80 card with the simulator's addresses: $(calls va_80); $(grep -m3 host_gpu "$work/va_80.err")"; fails=1; }
  diff -q "$work/off_vvars.out" "$work/va_80.out" > /dev/null || { echo "FAIL: the sm_80 card changes the output of host_gpu_vars vars"; fails=1; }
  # 56. the driver starts while the program sets up (VGPU_HOST_GPU_FIT=1): a program that allocates and launches nothing has touched the stand-in driver by exit; with
  # VGPU_HOST_GPU_FIT=0, VGPU_HOST_GPU_PRESTART=0 or in exact mode it has not. The output is the mode-off output in each. The first launch of `tiny` finds the driver up.
  fitoff none
  PROG=fit run ps_on none VGPU_HOST_GPU=turbo || { echo "FAIL: the prestart run failed"; fails=1; }
  grep -q '^cuInit$' "$work/ps_on.log" || { echo "FAIL: turbo with FIT=1 did not start the driver while the program set up: $(calls ps_on)"; fails=1; }
  for sw in "VGPU_HOST_GPU=turbo VGPU_HOST_GPU_FIT=0" "VGPU_HOST_GPU=turbo VGPU_HOST_GPU_PRESTART=0" "VGPU_HOST_GPU=exact"; do
    PROG=fit run ps_off none $sw || { echo "FAIL: the run with $sw failed"; fails=1; }
    [[ ! -s "$work/ps_off.log" ]] || { echo "FAIL: $sw started the driver without a launch worth a card: $(calls ps_off)"; fails=1; }
    diff -q "$work/off_f_none.out" "$work/ps_off.out" > /dev/null || { echo "FAIL: $sw changes the output of fit none"; fails=1; }
  done
  diff -q "$work/off_f_none.out" "$work/ps_on.out" > /dev/null || { echo "FAIL: the prestart changes the output of fit none"; fails=1; }
  # ... a driver that cannot start (cuInit fails): said once, the mode is off, the output is the mode-off output, and no launch is held up
  PROG=fit run ps_bad tiny VGPU_HOST_GPU=turbo STUB_FAIL_INIT=1 || { echo "FAIL: the run with a driver that cannot start failed"; fails=1; }
  [[ "$(grep -c 'cuInit failed; mode off' "$work/ps_bad.err")" == 1 ]] || { echo "FAIL: a prestarted driver that fails was not said once: $(grep -m2 host_gpu "$work/ps_bad.err")"; fails=1; }
  ! grep -q '^cuModuleLoadData$' "$work/ps_bad.log" || { echo "FAIL: a launch reached the card after the prestarted driver failed"; fails=1; }
  diff -q "$work/off_f_tiny.out" "$work/ps_bad.out" > /dev/null || { echo "FAIL: a prestarted driver that fails changes the output"; fails=1; }
  # 57. what the SIMULATED profile and the kernel refuse is the simulator's to refuse, whatever the card would take (the stand-in card accepts any shape its limits allow): a kernel compiled
  # with __launch_bounds__(128) launched with 256 threads, which the simulator's launch validation refuses (launch-config), is refused by turbo mode the same way, with the same error, before
  # the card is asked, and the launch of 128 threads goes to the card; a shared-memory launch the T4 profile refuses (64 KiB a block at most) and the stand-in card (99 KiB) would take is refused
  # by the runtime API's check in both; and the reverse (an H100 profile, 227 KiB, on the card's 99 KiB: 120 KiB) is the simulator's to run, with the plain simulator's result.
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/fit" bounds > "$work/off_lb.out" 2> "$work/off_lb.err"; echo $? > "$work/off_lb.rc"
  grep -q 'launch=[1-9]' "$work/off_lb.out" && grep -q 'VirtualGPU error \[launch-config\]' "$work/off_lb.err" || { echo "FAIL: the plain simulator accepted 256 threads of a __launch_bounds__(128) kernel: $(cat "$work/off_lb.out") $(head -2 "$work/off_lb.err")"; fails=1; }
  PROG=fit run lb_t bounds VGPU_HOST_GPU=turbo STUB_CARD_OK=1 VGPU_HOST_GPU_LOG=1; echo $? > "$work/lb_t.rc"
  ! grep -q '^cuLaunchKernel$' "$work/lb_t.log" || { echo "FAIL: turbo mode sent a launch the simulator's validation refuses to the card: $(calls lb_t)"; fails=1; }
  diff -q "$work/off_lb.rc" "$work/lb_t.rc" > /dev/null && diff -q "$work/off_lb.out" "$work/lb_t.out" > /dev/null && diff <(grep 'VirtualGPU error' "$work/off_lb.err") <(grep 'VirtualGPU error' "$work/lb_t.err") > /dev/null || { echo "FAIL: turbo mode does not refuse the launch as the plain simulator does: rc $(cat "$work/off_lb.rc") against $(cat "$work/lb_t.rc"); $(grep 'VirtualGPU error' "$work/off_lb.err") against $(grep 'VirtualGPU error' "$work/lb_t.err")"; fails=1; }
  env FIT_THREADS=128 VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/fit" bounds > "$work/off_lb128.out" 2> "$work/off_lb128.err" || { echo "FAIL: the plain simulator refused 128 threads"; fails=1; }
  FIT_THREADS=128 PROG=fit run lb_ok bounds VGPU_HOST_GPU=turbo VGPU_HOST_GPU_VERIFY=1 STUB_CARD_OK=1 || { echo "FAIL: the turbo run of 128 threads failed"; fails=1; }
  grep -q '^cuLaunchKernel$' "$work/lb_ok.log" || { echo "FAIL: a launch inside the kernel's bounds did not reach the card: $(calls lb_ok)"; fails=1; }
  diff -q "$work/off_lb128.out" "$work/lb_ok.out" > /dev/null || { echo "FAIL: turbo mode changes the output of the 128-thread launch"; fails=1; }
  env FIT_SHARED_KB=30 VGPU_GPU=nvidia/t4 VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/fit75p" shared2 > "$work/off_t4.out" 2> "$work/off_t4.err"
  FIT_SHARED_KB=30 PROG=fit75p run sh_t4 shared2 VGPU_GPU=nvidia/t4 STUB_SM=75 STUB_MP=40 VGPU_HOST_GPU=turbo STUB_CARD_OK=1 VGPU_HOST_GPU_LOG=1
  grep -q 'launch=[1-9]' "$work/off_t4.out" && ! grep -q '^cuLaunchKernel$' "$work/sh_t4.log" && diff -q "$work/off_t4.out" "$work/sh_t4.out" > /dev/null && diff <(grep 'VirtualGPU error' "$work/off_t4.err") <(grep 'VirtualGPU error' "$work/sh_t4.err") > /dev/null || { echo "FAIL: 70 KiB of shared memory on a T4 profile is not refused alike by the plain simulator and turbo mode: $(cat "$work/off_t4.out" "$work/sh_t4.out" | tr '\n' ' ')"; fails=1; }
  env FIT_SHARED_KB=120 VGPU_GPU=nvidia/h100 VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/fit" shared > "$work/off_h120.out" 2> "$work/off_h120.err" || { echo "FAIL: the plain simulator refused 120 KiB on an H100 profile: $(head -2 "$work/off_h120.err")"; fails=1; }
  FIT_SHARED_KB=120 PROG=fit run sh_h120 shared VGPU_GPU=nvidia/h100 STUB_SM=86 STUB_MP=28 VGPU_HOST_GPU=turbo STUB_CARD_OK=1 VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the turbo run of 120 KiB on an H100 profile failed"; fails=1; }
  ! grep -q '^cuLaunchKernel$' "$work/sh_h120.log" && diff -q "$work/off_h120.out" "$work/sh_h120.out" > /dev/null || { echo "FAIL: 120 KiB on an H100 profile (over the card's 99 KiB) was not the simulator's: $(calls sh_h120)"; fails=1; }
  # 52. the notice.
  grep -q '^host_gpu: VGPU_HOST_GPU=turbo runs the kernels it can on the host GPU.*results may differ from the simulator' "$work/fit_tiny.err" || { echo "FAIL: turbo mode did not say that its results may differ: $(grep -m2 host_gpu "$work/fit_tiny.err")"; fails=1; }
  [[ "$(grep -c 'may differ from the simulator' "$work/fit_tiny.err")" == 1 ]] || { echo "FAIL: the notice was not said exactly once"; fails=1; }
  grep -q 'may differ from the simulator' "$work/fit_exact.err" && { echo "FAIL: exact mode said that its results may differ"; fails=1; }
  PROG=fit run fit_quiet tiny VGPU_QUIET=1 VGPU_HOST_GPU=turbo || { echo "FAIL: the quiet turbo run failed"; fails=1; }
  grep -q 'may differ from the simulator' "$work/fit_quiet.err" && { echo "FAIL: VGPU_QUIET=1 did not silence the notice"; fails=1; }
  # 53. WSL2: turbo with FIT=1 is off at once (the driver is never touched); FIT=0 and exact are not asked.
  echo "Linux version 6.18.0-microsoft-standard-WSL2" > "$work/wslver"
  PROG=fit run wsl_fit tiny VGPU_HOST_GPU=turbo VGPU_HOST_GPU_PROC_VERSION="$work/wslver" || { echo "FAIL: the turbo run on a WSL host failed"; fails=1; }
  [[ ! -s "$work/wsl_fit.log" ]] && grep -q 'this host is WSL2.*mode off' "$work/wsl_fit.err" || { echo "FAIL: turbo with FIT=1 on a WSL host was not turned off at once: $(calls wsl_fit); $(grep -m2 host_gpu "$work/wsl_fit.err")"; fails=1; }
  diff -q "$work/off_f_tiny.out" "$work/wsl_fit.out" > /dev/null || { echo "FAIL: the WSL notice changes the output"; fails=1; }
  PROG=fit run wsl_rules tiny VGPU_HOST_GPU=turbo VGPU_HOST_GPU_FIT=0 VGPU_HOST_GPU_PROC_VERSION="$work/wslver" "${reachx[@]}" || { echo "FAIL: the FIT=0 run on a WSL host failed"; fails=1; }
  ! grep -q 'this host is WSL2' "$work/wsl_rules.err" || { echo "FAIL: FIT=0 was turned off for WSL"; fails=1; }
  PROG=fit run wsl_exact tiny VGPU_HOST_GPU=exact VGPU_HOST_GPU_PROC_VERSION="$work/wslver" || { echo "FAIL: the exact run failed"; fails=1; }
  ! grep -q 'this host is WSL2' "$work/wsl_exact.err" || { echo "FAIL: exact mode was turned off for WSL"; fails=1; }
  # 58 to 62. the program history (docs/perf-design/12-host-gpu-turbo.md section 17; include/vgpu/host_gpu_history.hpp), against the stand-in driver. A card of the stand-in's making
  # (VGPU_HOST_GPU_HISTORY_CARD) stands for the model sysfs would name; STUB_CARD_OK=1 is a card whose launches come back at once.
  hh=(VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_HISTORY_CARD=stub-card STUB_CARD_OK=1 STUB_INIT_MS=100)
  hline() { sed -n "s/^host_gpu_history: key=[0-9a-f]* \(before=.*\)/\1/p" "$work/$1.err" | tail -1; }
  # 58. with no VGPU_HOST_GPU_HISTORY nothing is read or written: the directory is never made.
  PROG=fit run hi_off tiny "${hh[@]}" || { echo "FAIL: the run without a history failed"; fails=1; }
  [[ ! -e "$work/hist_off" ]] && ! grep -q '^host_gpu_history:' "$work/hi_off.err" || { echo "FAIL: a history appeared without VGPU_HOST_GPU_HISTORY"; fails=1; }
  # 59. the first run (no record) starts the driver and sends its launches; it was short on the card, so it is a candidate. The second runs in the simulator (a trial: the driver is not
  # started) and observes the simulator's seconds: tiny. The third does the same on the record. The output is the mode-off output in each.
  rm -rf "$work/hist"
  for n in 1 2 3; do
    PROG=fit run hi_$n tiny "${hh[@]}" VGPU_HOST_GPU_HISTORY="$work/hist" || { echo "FAIL: history run $n failed"; tail -3 "$work/hi_$n.err"; fails=1; }
    # (run 1 is on the stand-in card, which computes nothing: its output is the card's. The runs in the simulator print the mode-off output.)
    (( n == 1 )) || diff -q "$work/off_f_tiny.out" "$work/hi_$n.out" > /dev/null || { echo "FAIL: history run $n changes the output of fit tiny"; fails=1; }
  done
  grep -q '^cuInit$' "$work/hi_1.log" && grep -q '^cuLaunchKernel$' "$work/hi_1.log" && [[ "$(hline hi_1)" == before=none\ after=candidate* ]] || { echo "FAIL: the first run was not a card run that left a candidate: $(calls hi_1); $(hline hi_1)"; fails=1; }
  [[ ! -s "$work/hi_2.log" && "$(hline hi_2)" == before=candidate\ after=tiny\ held=1\ released=0* ]] || { echo "FAIL: the trial run touched the driver or did not leave tiny: $(calls hi_2); $(hline hi_2)"; fails=1; }
  [[ ! -s "$work/hi_3.log" && "$(hline hi_3)" == before=tiny\ after=tiny\ held=1\ released=0* ]] || { echo "FAIL: a run of a tiny program touched the driver: $(calls hi_3); $(hline hi_3)"; fails=1; }
  # 60. a hold gives up when the simulator has spent its budget (START_COST=0.00001 s: the budget is that, so the second launch of `tiny` ends it): the driver starts, the later launches reach
  # the card, the record says long, and the next run starts the driver with the device again.
  rm -rf "$work/hist2"
  for n in 1 2 3; do
    PROG=fit run hr_$n tiny "${hh[@]}" VGPU_HOST_GPU_START_COST=0.00001 VGPU_HOST_GPU_HISTORY="$work/hist2" || { echo "FAIL: release run $n failed"; fails=1; }
    (( n == 2 )) || diff -q "$work/hi_1.out" "$work/hr_$n.out" > /dev/null || { echo "FAIL: release run $n changes the output (the card's, as in run 1 of step 59)"; fails=1; }
  done
  grep -q '^cuInit$' "$work/hr_2.log" && grep -q '^cuLaunchKernel$' "$work/hr_2.log" && [[ "$(hline hr_2)" == before=candidate\ after=long\ held=1\ released=1* ]] || { echo "FAIL: the hold was not given up at its budget: $(calls hr_2); $(hline hr_2)"; fails=1; }
  grep -q '^cuInit$' "$work/hr_3.log" && [[ "$(hline hr_3)" == before=long* ]] || { echo "FAIL: a long program did not start the driver again: $(calls hr_3); $(hline hr_3)"; fails=1; }
  # 61. a kernel that failed on the card (STUB_LAUNCH_FAIL=700, an illegal address) is kept in the simulator from its first launch in the next run, and with nothing known to run on the card the
  # driver does not start with the device; the output is the mode-off output in each.
  rm -rf "$work/hist3"
  PROG=fit run hf_1 tiny "${hh[@]}" STUB_LAUNCH_FAIL=700 VGPU_HOST_GPU_HISTORY="$work/hist3" || { echo "FAIL: the faulting run failed"; fails=1; }
  grep -q 'failed on the card (error 700)' "$work/hf_1.err" || { echo "FAIL: the stand-in card's fault was not seen: $(grep -m3 host_gpu "$work/hf_1.err")"; fails=1; }
  diff -q "$work/off_f_tiny.out" "$work/hf_1.out" > /dev/null || { echo "FAIL: the fault changes the output"; fails=1; }
  PROG=fit run hf_2 tiny "${hh[@]}" VGPU_HOST_GPU_HISTORY="$work/hist3" || { echo "FAIL: the run after a fault failed"; fails=1; }
  [[ ! -s "$work/hf_2.log" ]] && grep -q 'history: this kernel failed on the card in an earlier run' "$work/hf_2.err" || { echo "FAIL: a kernel known to fault reached the card or the driver started: $(calls hf_2)"; fails=1; }
  diff -q "$work/off_f_tiny.out" "$work/hf_2.out" > /dev/null || { echo "FAIL: the run after a fault changes the output"; fails=1; }
  # 62. a history in any state is no history: junk in the file, a truncated file, a file of another key moved into place, a directory where the file is. The run is the one without a history
  # (the driver starts, the launches reach the card), the output is the mode-off output, and the file is a good record afterwards (unless a directory is in the way).
  key="$(sed -n 's/^host_gpu_history: key=\([0-9a-f]*\) .*/\1/p' "$work/hi_3.err" | head -1)"
  [[ -n "$key" ]] || { echo "FAIL: no key in the history line"; fails=1; }
  for bad in junk trunc other; do
    case $bad in
      junk) head -c 3000 /dev/urandom > "$work/hist/$key.hist" ;;
      trunc) head -c 40 "$work/hist/$key.hist" > "$work/hist/$key.t" && mv "$work/hist/$key.t" "$work/hist/$key.hist" ;;
      other) cp "$work/hist2/"*.hist "$work/hist/$key.hist" ;;
    esac
    PROG=fit run hc_$bad tiny "${hh[@]}" VGPU_HOST_GPU_HISTORY="$work/hist" || { echo "FAIL: the run with a $bad history failed"; fails=1; }
    grep -q '^cuInit$' "$work/hc_$bad.log" && [[ "$(hline hc_$bad)" == before=none* ]] || { echo "FAIL: a $bad history was not read as no history: $(calls hc_$bad); $(hline hc_$bad)"; fails=1; }
    diff -q "$work/hi_1.out" "$work/hc_$bad.out" > /dev/null || { echo "FAIL: a $bad history changes the output"; fails=1; }
  done
  rm -rf "$work/hist/$key.hist"; mkdir "$work/hist/$key.hist"
  PROG=fit run hc_dir tiny "${hh[@]}" VGPU_HOST_GPU_HISTORY="$work/hist" || { echo "FAIL: the run with a directory in place of the history failed"; fails=1; }
  diff -q "$work/hi_1.out" "$work/hc_dir.out" > /dev/null && grep -q '^cuInit$' "$work/hc_dir.log" || { echo "FAIL: a directory in place of the history was not no history"; fails=1; }
  # ... and a history never reaches exact mode or FIT=0
  rm -rf "$work/hist4"
  for sw in "VGPU_HOST_GPU=exact" "VGPU_HOST_GPU_FIT=0"; do
    PROG=fit run hx tiny "${hh[@]}" $sw VGPU_HOST_GPU_HISTORY="$work/hist4" || { echo "FAIL: the run with $sw and a history failed"; fails=1; }
    [[ ! -e "$work/hist4" ]] && ! grep -q '^host_gpu_history:' "$work/hx.err" || { echo "FAIL: $sw read or wrote a history"; fails=1; }
  done
  # 63. what the driver is told (section 17.2, 17.3): turbo mode asks for one work queue (CUDA_DEVICE_MAX_CONNECTIONS=1: half the driver's start, measured) unless the user has set the variable;
  # exact mode does not touch it. With a history directory the driver's compile cache is kept beside it (CUDA_CACHE_PATH=<dir>/cuda-cache), unless the user has set CUDA_CACHE_PATH or CUDA_CACHE_DISABLE.
  denv() { sed -n 's/^connections=\(.*\) cache=\(.*\)$/\1 \2/p' "$work/$1.log.env" | head -1; }
  PROG=fit run de_turbo tiny VGPU_HOST_GPU=turbo || { echo "FAIL: the turbo run failed"; fails=1; }
  [[ "$(denv de_turbo)" == "1 (unset)" ]] || { echo "FAIL: turbo mode did not ask for one work queue, or touched the compile cache: '$(denv de_turbo)'"; fails=1; }
  PROG=fit run de_user tiny VGPU_HOST_GPU=turbo CUDA_DEVICE_MAX_CONNECTIONS=4 || { echo "FAIL: the run with a queue count of the user's failed"; fails=1; }
  [[ "$(denv de_user)" == "4 (unset)" ]] || { echo "FAIL: turbo mode overrode the user's CUDA_DEVICE_MAX_CONNECTIONS: '$(denv de_user)'"; fails=1; }
  PROG=prog run de_exact big VGPU_HOST_GPU=exact "${reachx[@]}" || { echo "FAIL: the exact run failed"; fails=1; }
  [[ -s "$work/de_exact.log.env" && "$(denv de_exact)" == "(unset) (unset)" ]] || { echo "FAIL: exact mode did not start the driver, or set CUDA_DEVICE_MAX_CONNECTIONS: '$(denv de_exact)'"; fails=1; }
  rm -rf "$work/hist5"
  PROG=fit run de_hist tiny "${hh[@]}" VGPU_HOST_GPU_HISTORY="$work/hist5" || { echo "FAIL: the history run for the cache failed"; fails=1; }
  [[ "$(denv de_hist)" == "1 $work/hist5/cuda-cache" && -d "$work/hist5/cuda-cache" ]] || { echo "FAIL: the compile cache did not go beside the history: '$(denv de_hist)'"; fails=1; }
  PROG=fit run de_hist_user tiny "${hh[@]}" VGPU_HOST_GPU_HISTORY="$work/hist6" CUDA_CACHE_PATH="$work/mycache" || { echo "FAIL: the run with a cache path of the user's failed"; fails=1; }
  [[ "$(denv de_hist_user)" == "1 $work/mycache" ]] || { echo "FAIL: the user's CUDA_CACHE_PATH was overridden: '$(denv de_hist_user)'"; fails=1; }
  PROG=fit run de_hist_off tiny "${hh[@]}" VGPU_HOST_GPU_HISTORY="$work/hist7" CUDA_CACHE_DISABLE=1 || { echo "FAIL: the run with the cache disabled failed"; fails=1; }
  [[ "$(denv de_hist_off)" == "1 (unset)" ]] || { echo "FAIL: CUDA_CACHE_DISABLE=1 was not respected: '$(denv de_hist_off)'"; fails=1; }
  PROG=fit run de_nohist tiny "${hh[@]}" || { echo "FAIL: the run without a history failed"; fails=1; }
  [[ "$(denv de_nohist)" == "1 (unset)" ]] || { echo "FAIL: the compile cache moved without a history directory: '$(denv de_nohist)'"; fails=1; }
  # 63b. (round 36 part X7, patch 0187, docs/queues-r36.md) VGPU_HOST_GPU_QUEUES: a count, `driver` (nothing asked for), `auto` (1 for a program without cuDNN), a value that is none of
  # them (1); the user's CUDA_DEVICE_MAX_CONNECTIONS wins; a count a parent process in turbo mode left under the idle name is not this program's; a child sees nothing.
  for q in 4:4 32:32 driver:"(unset)" auto:1 33:1 x:1; do
    PROG=fit run dq_${q%%:*} tiny VGPU_HOST_GPU=turbo STUB_CARD_OK=1 STUB_INIT_MS=100 FIT_CHILD=1 VGPU_HOST_GPU_QUEUES=${q%%:*} || { echo "FAIL: step 63b, the run with VGPU_HOST_GPU_QUEUES=${q%%:*} failed"; fails=1; }
    [[ "$(denv dq_${q%%:*})" == "${q#*:} (unset)" ]] || { echo "FAIL: step 63b: VGPU_HOST_GPU_QUEUES=${q%%:*}: the driver read '$(denv dq_${q%%:*})', not '${q#*:} (unset)'"; fails=1; }
    grep -q '^child_connections=\[unset\]$' "$work/dq_${q%%:*}.err" || { echo "FAIL: step 63b: VGPU_HOST_GPU_QUEUES=${q%%:*}: a child process inherits a queue count: $(grep -m1 child_connections "$work/dq_${q%%:*}.err")"; fails=1; }
  done
  PROG=fit run dq_user tiny VGPU_HOST_GPU=turbo VGPU_HOST_GPU_QUEUES=4 CUDA_DEVICE_MAX_CONNECTIONS=7 || { echo "FAIL: step 63b, the run with the user's count and the switch failed"; fails=1; }
  [[ "$(denv dq_user)" == "7 (unset)" ]] || { echo "FAIL: step 63b: VGPU_HOST_GPU_QUEUES overrode the user's CUDA_DEVICE_MAX_CONNECTIONS: '$(denv dq_user)'"; fails=1; }
  for q in 4 1 16; do
    PROG=fit run dq_inh$q tiny VGPU_HOST_GPU=turbo VGPU_HOST_GPU_QUEUES=$q cUDA_DEVICE_MAX_CONNECTIONS=2 || { echo "FAIL: step 63b, the run with an inherited idle count failed"; fails=1; }
    [[ "$(denv dq_inh$q)" == "$q (unset)" ]] || { echo "FAIL: step 63b: a parent's idle count of 2 against $q: the driver read '$(denv dq_inh$q)'"; fails=1; }
  done
  # 64. (section 27) the queue count is the driver's setting, not the program's: it is out of the environment once the driver has read it, so a child process of the program (the shell
  # popen runs, FIT_CHILD=1) does not inherit it. The driver itself still sees 1 (step 63). The user's own value, an empty one too, reaches the driver and the child alike. Where the driver
  # is never started (history, mode off, a driver that fails, FIT=0, PRESTART=0, exact) the variable is never left behind either.
  cenv() { sed -n 's/^child_connections=\[\(.*\)\]$/\1/p' "$work/$1.err" | head -1; }
  PROG=fit run ce_turbo tiny VGPU_HOST_GPU=turbo FIT_CHILD=1 STUB_CARD_OK=1 STUB_INIT_MS=100 || { echo "FAIL: the turbo child run failed"; fails=1; }
  [[ "$(denv ce_turbo)" == "1 (unset)" && "$(cenv ce_turbo)" == "unset" ]] || { echo "FAIL: the driver should have read 1 and the child inherited nothing: driver '$(denv ce_turbo)', child '$(cenv ce_turbo)'"; fails=1; }
  PROG=fit run ce_user tiny VGPU_HOST_GPU=turbo FIT_CHILD=1 STUB_CARD_OK=1 STUB_INIT_MS=100 CUDA_DEVICE_MAX_CONNECTIONS=4 || { echo "FAIL: the user-value child run failed"; fails=1; }
  [[ "$(denv ce_user)" == "4 (unset)" && "$(cenv ce_user)" == "4" ]] || { echo "FAIL: the user's queue count was changed: driver '$(denv ce_user)', child '$(cenv ce_user)'"; fails=1; }
  PROG=fit run ce_empty tiny VGPU_HOST_GPU=turbo FIT_CHILD=1 STUB_CARD_OK=1 STUB_INIT_MS=100 CUDA_DEVICE_MAX_CONNECTIONS= || { echo "FAIL: the empty-value child run failed"; fails=1; }
  [[ "$(denv ce_empty)" == " (unset)" && "$(cenv ce_empty)" == "" ]] || { echo "FAIL: an empty CUDA_DEVICE_MAX_CONNECTIONS (the opt-out) was not kept: driver '$(denv ce_empty)', child '$(cenv ce_empty)'"; fails=1; }
  PROG=fit run ce_bad tiny VGPU_HOST_GPU=turbo FIT_CHILD=1 STUB_FAIL_INIT=1 STUB_INIT_MS=100 || { echo "FAIL: the failed-driver child run failed"; fails=1; }
  [[ "$(denv ce_bad)" == "1 (unset)" && "$(cenv ce_bad)" == "unset" ]] || { echo "FAIL: a driver that failed at cuInit left the queue count behind: driver '$(denv ce_bad)', child '$(cenv ce_bad)'"; fails=1; }
  rm -rf "$work/hist8"
  PROG=fit run ce_h1 tiny "${hh[@]}" VGPU_HOST_GPU_HISTORY="$work/hist8" FIT_CHILD=1 || { echo "FAIL: the first history child run failed"; fails=1; }
  PROG=fit run ce_h2 tiny "${hh[@]}" VGPU_HOST_GPU_HISTORY="$work/hist8" FIT_CHILD=1 || { echo "FAIL: the second history child run failed"; fails=1; }
  [[ ! -s "$work/ce_h2.log" && "$(cenv ce_h1)" == "unset" && "$(cenv ce_h2)" == "unset" ]] || { echo "FAIL: with the history keeping the driver down, the queue count was left in the environment: first '$(cenv ce_h1)', second '$(cenv ce_h2)', calls: $(calls ce_h2)"; fails=1; }
  for sw in "VGPU_HOST_GPU=turbo VGPU_HOST_GPU_FIT=0" "VGPU_HOST_GPU=turbo VGPU_HOST_GPU_PRESTART=0" "VGPU_HOST_GPU=turbo VGPU_HOST_GPU_FIT=2" "VGPU_HOST_GPU=exact"; do
    PROG=fit run ce_off tiny $sw FIT_CHILD=1 STUB_CARD_OK=1 STUB_INIT_MS=100 || { echo "FAIL: the run with $sw and a child failed"; fails=1; }
    [[ "$(cenv ce_off)" == "unset" ]] || { echo "FAIL: $sw left CUDA_DEVICE_MAX_CONNECTIONS in a child's environment: '$(cenv ce_off)'"; fails=1; }
  done
else
  echo "NOTE: turbo fit steps 45 to 52 need the rtx3060 profile (sm_86); skipped for $profile"
fi
# 59. (section 20) a kernel that can assert or trap, and a PTX module whose variables no instruction names. The stand-in card computes nothing, so the failure is the stand-in's
# (STUB_LAUNCH_FAIL=710 for an assert, 719 for a trap): the program has to print what the plain simulator, which fires the assert or the trap itself, makes it print.
if [[ "$cc" == 86 ]]; then
  for m in assertok assertfire trapok trapfire plain; do
    env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/trap" "$m" > "$work/off_trap_$m.out" 2> "$work/off_trap_$m.err" || { echo "FAIL: the $m run of host_gpu_trap with the mode off failed"; exit 1; }
  done
  grep -q 'sync=710 copy=710 later_call=710' "$work/off_trap_assertfire.out" && grep -q 'sync=719 copy=719 later_call=719' "$work/off_trap_trapfire.out" && grep -q 'sync=0 copy=0 later_call=0' "$work/off_trap_assertok.out" \
    || { echo "FAIL: the plain simulator does not print the codes this step is written against: $(cat "$work"/off_trap_*.out | tr '\n' ' ')"; fails=1; }
  # (a) a kernel that asserts is sent in turbo mode (it was refused before), not in exact mode, not with VGPU_HOST_GPU_TURBO_OFF=assert
  PROG=trap run tr_ok assertok VGPU_HOST_GPU=turbo STUB_CARD_OK=1 || { echo "FAIL: the turbo run of assertok failed"; tail -5 "$work/tr_ok.err"; fails=1; }
  grep -q '^cuLaunchKernel$' "$work/tr_ok.log" || { echo "FAIL: a kernel that asserts did not reach the card in turbo mode: $(calls tr_ok); $(grep -m3 host_gpu "$work/tr_ok.err")"; tk13_fail; }
  diff -q "$work/off_trap_assertok.out" "$work/tr_ok.out" > /dev/null || { echo "FAIL: turbo mode changes the output of assertok"; fails=1; }
  PROG=trap run tr_exact assertok VGPU_HOST_GPU=exact STUB_CARD_OK=1 || { echo "FAIL: the exact run of assertok failed"; fails=1; }
  ! grep -q '^cuLaunchKernel$' "$work/tr_exact.log" || { echo "FAIL: exact mode sent a kernel that asserts to the card: $(calls tr_exact)"; fails=1; }
  PROG=trap run tr_off assertok VGPU_HOST_GPU=turbo VGPU_HOST_GPU_TURBO_OFF=assert VGPU_HOST_GPU_LOG=1 STUB_CARD_OK=1 || { echo "FAIL: the turbo run of assertok with assert off failed"; fails=1; }
  ! grep -q '^cuLaunchKernel$' "$work/tr_off.log" && grep -q 'the kernel calls __assertfail (VGPU_HOST_GPU_TURBO_OFF=assert)' "$work/tr_off.err" || { echo "FAIL: VGPU_HOST_GPU_TURBO_OFF=assert did not keep the kernel in the simulator, with the reason: $(calls tr_off); $(grep -m3 host_gpu "$work/tr_off.err")"; fails=1; }
  diff -q "$work/off_trap_assertok.out" "$work/tr_off.out" > /dev/null || { echo "FAIL: TURBO_OFF=assert changes the output of assertok"; fails=1; }
  # (b) a card that fails the launch with the assert's or the trap's error: the program sees what the simulator makes it see, whether or not the card held data
  for pair in assertfire:710:device-assert trapfire:719:trap; do
    m=${pair%%:*}; rest=${pair#*:}; code=${rest%%:*}; kind=${rest#*:}
    PROG=trap run "tr_$m" "$m" VGPU_HOST_GPU=turbo STUB_CARD_OK=1 STUB_LAUNCH_FAIL=$code || { echo "FAIL: the turbo run of $m failed (exit $?): $(tail -3 "$work/tr_$m.err")"; fails=1; }
    grep -q '^cuLaunchKernel$' "$work/tr_$m.log" || { echo "FAIL: $m did not reach the card: $(calls "tr_$m")"; if [[ $m == assertfire ]]; then tk13_fail; else fails=1; fi; }
    diff -q "$work/off_trap_$m.out" "$work/tr_$m.out" > /dev/null || { echo "FAIL: a card that fails $m with $code changes the program's lines: $(cat "$work/off_trap_$m.out") against $(cat "$work/tr_$m.out")"; fails=1; }
    grep -q "VirtualGPU error \[$kind\]" "$work/tr_$m.err" || { echo "FAIL: $m: the launch did not fail with the simulator's error [$kind]: $(grep -m3 'VirtualGPU error\|host_gpu' "$work/tr_$m.err")"; fails=1; }
    grep -q "on the card (error $code); the launch fails as it does in the simulator" "$work/tr_$m.err" || { echo "FAIL: $m: the failure on the card was not said: $(grep -m3 host_gpu "$work/tr_$m.err")"; tk13_fail; }
    # ... the other error codes of a card launch that fails are not taken for the program's own failure
    PROG=trap run "tr_${m}_other" "$m" VGPU_HOST_GPU=turbo STUB_CARD_OK=1 STUB_LAUNCH_FAIL=701 || { echo "FAIL: the turbo run of $m against a card that fails with 701 failed"; fails=1; }
    grep -q "failed on the card (error 701); mode off, the simulator runs it" "$work/tr_${m}_other.err" || { echo "FAIL: $m: an error 701 was not handled as any card failure: $(grep -m2 host_gpu "$work/tr_${m}_other.err")"; tk13_fail; }
    diff -q "$work/off_trap_$m.out" "$work/tr_${m}_other.out" > /dev/null || { echo "FAIL: error 701 on a kernel that can fire changes the program's lines"; fails=1; }
  done
  # (c) PTX only: a module that declares a variable no instruction names (only the host writes it) is given to the card; one whose kernel reads it is not
  PROG=trapp run tp_un plain VGPU_HOST_GPU=turbo STUB_CARD_OK=1 VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the PTX run with an unreferenced variable failed"; tail -5 "$work/tp_un.err"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/tp_un.log" && grep -q '^image ptx$' "$work/tp_un.log" || { echo "FAIL: PTX whose only variable no instruction names was not given to the card: $(calls tp_un); $(grep -m3 'host_gpu' "$work/tp_un.err")"; fails=1; }
  diff -q "$work/off_trap_plain.out" "$work/tp_un.out" > /dev/null || { echo "FAIL: an unreferenced variable changes the output"; fails=1; }
  PROG=trapp run tp_all plain VGPU_HOST_GPU=turbo STUB_CARD_OK=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_PTX_VARIABLES=all || { echo "FAIL: the PTX run with VGPU_HOST_GPU_PTX_VARIABLES=all failed"; fails=1; }
  ! grep -q '^cuModuleLoadData$' "$work/tp_all.log" && grep -q 'the PTX declares a module variable' "$work/tp_all.err" || { echo "FAIL: VGPU_HOST_GPU_PTX_VARIABLES=all did not bring back the rule that any variable refuses: $(calls tp_all); $(grep -m3 host_gpu "$work/tp_all.err")"; fails=1; }
  PROG=trappr run tp_ref plain VGPU_HOST_GPU=turbo STUB_CARD_OK=1 VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the PTX run with a referenced variable failed"; fails=1; }
  ! grep -q '^cuModuleLoadData$' "$work/tp_ref.log" && grep -q 'the PTX declares a module variable (.global) that the module can reach' "$work/tp_ref.err" || { echo "FAIL: PTX whose kernel reads a variable was given to the card: $(calls tp_ref); $(grep -m3 host_gpu "$work/tp_ref.err")"; fails=1; }
  diff -q "$work/off_trap_plain.out" "$work/tp_ref.out" > /dev/null || { echo "FAIL: a referenced variable changes the output"; fails=1; }
  # ... a PTX module with a trap is given to the card (turbo only), and its failure is told as the simulator tells it
  PROG=trapp run tp_trap trapfire VGPU_HOST_GPU=turbo STUB_CARD_OK=1 STUB_LAUNCH_FAIL=719 VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the PTX trapfire run failed"; tail -3 "$work/tp_trap.err"; fails=1; }
  grep -q '^cuLaunchKernel$' "$work/tp_trap.log" && grep -q "VirtualGPU error \[trap\]" "$work/tp_trap.err" || { echo "FAIL: a PTX trap was not sent, or its failure was not the simulator's: $(calls tp_trap); $(grep -m3 'host_gpu\|VirtualGPU' "$work/tp_trap.err")"; fails=1; }
  diff -q "$work/off_trap_trapfire.out" "$work/tp_trap.out" > /dev/null || { echo "FAIL: a trap in PTX on a failing card changes the program's lines"; fails=1; }
  PROG=trapp run tp_trap_off trapok VGPU_HOST_GPU=turbo VGPU_HOST_GPU_TURBO_OFF=assert STUB_CARD_OK=1 VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the PTX trapok run with assert off failed"; fails=1; }
  ! grep -q '^cuLaunchKernel$' "$work/tp_trap_off.log" || { echo "FAIL: TURBO_OFF=assert did not keep a PTX trap in the simulator: $(calls tp_trap_off)"; fails=1; }
  # ... and the PTX of a kernel that asserts keeps its message strings, which the kernel reaches: not given to the card
  PROG=trapall run tp_as assertok VGPU_HOST_GPU=turbo STUB_CARD_OK=1 VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the PTX run of assertok failed"; fails=1; }
  ! grep -q '^cuModuleLoadData$' "$work/tp_as.log" || { echo "FAIL: PTX of a kernel that asserts (its message strings are variables the kernel reads) was given to the card: $(calls tp_as)"; fails=1; }
  diff -q "$work/off_trap_assertok.out" "$work/tp_as.out" > /dev/null || { echo "FAIL: the PTX assert changes the output"; fails=1; }
fi
# 59b. (round 28 part AC, patch 0085, vgpu/host_gpu_r28_callabs.hpp) two asserts one after the other (host_gpu_trap.cu assert2ok/assert2fire): nvcc loads the second
# __assertfail call's target with an index register set before the first call. Refused (class never, CALL.ABS.NOINC) without VGPU_HOST_GPU_CALLABS; with it the kernel
# reaches the card on its own sm_86 image and prints the mode-off lines, a card that fails it with 710 gives the simulator's lines, TURBO_OFF=assert still keeps it out.
if [[ "$cc" == 86 ]]; then
  for m in assert2ok assert2fire; do
    env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/trap" "$m" > "$work/off_trap_$m.out" 2> "$work/off_trap_$m.err" || { echo "FAIL: the $m run of host_gpu_trap with the mode off failed"; exit 1; }
  done
  grep -q 'sync=0 copy=0 later_call=0' "$work/off_trap_assert2ok.out" && grep -q 'sync=710 copy=710 later_call=710' "$work/off_trap_assert2fire.out" \
    || { echo "FAIL: the plain simulator does not print the codes step 59b is written against: $(cat "$work"/off_trap_assert2*.out | tr '\n' ' ')"; fails=1; }
  PROG=trap run ca_off assert2ok VGPU_HOST_GPU=turbo STUB_CARD_OK=1 VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the turbo run of assert2ok failed"; tail -5 "$work/ca_off.err"; fails=1; }
  ! grep -q '^cuLaunchKernel$' "$work/ca_off.log" && grep -q 'host_gpu_refused: kernel=_Z9k_assert2Pii class=never insn=CALL.ABS.NOINC' "$work/ca_off.err" \
    || { echo "FAIL: without VGPU_HOST_GPU_CALLABS the second assert call was not refused: $(calls ca_off); $(grep -m3 host_gpu_refused "$work/ca_off.err")"; fails=1; }
  diff -q "$work/off_trap_assert2ok.out" "$work/ca_off.out" > /dev/null || { echo "FAIL: turbo mode changes the output of assert2ok"; fails=1; }
  PROG=trap run ca_on assert2ok VGPU_HOST_GPU=turbo STUB_CARD_OK=1 VGPU_HOST_GPU_CALLABS=1 || { echo "FAIL: the CALLABS run of assert2ok failed"; tail -5 "$work/ca_on.err"; fails=1; }
  grep -q '^cuLaunchKernel$' "$work/ca_on.log" && grep -q 'host_gpu_callabs: on=1 admitted_calls=1 kernels=1' "$work/ca_on.err" \
    || { echo "FAIL: with VGPU_HOST_GPU_CALLABS=1 the two-assert kernel did not reach the card: $(calls ca_on); $(grep -m3 'host_gpu_callabs\|host_gpu_refused' "$work/ca_on.err")"; tk13_fail; }
  diff -q "$work/off_trap_assert2ok.out" "$work/ca_on.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_CALLABS=1 changes the output of assert2ok"; fails=1; }
  PROG=trap run ca_fire assert2fire VGPU_HOST_GPU=turbo STUB_CARD_OK=1 STUB_LAUNCH_FAIL=710 VGPU_HOST_GPU_CALLABS=1 || { echo "FAIL: the CALLABS run of assert2fire failed: $(tail -3 "$work/ca_fire.err")"; fails=1; }
  grep -q '^cuLaunchKernel$' "$work/ca_fire.log" && grep -q 'VirtualGPU error \[device-assert\]' "$work/ca_fire.err" \
    || { echo "FAIL: assert2fire on a card that fails with 710 was not sent or not told as the simulator tells it: $(calls ca_fire); $(grep -m3 'host_gpu\|VirtualGPU' "$work/ca_fire.err")"; tk13_fail; }
  diff -q "$work/off_trap_assert2fire.out" "$work/ca_fire.out" > /dev/null || { echo "FAIL: a card that fails assert2fire with 710 changes the program's lines"; fails=1; }
  PROG=trap run ca_aoff assert2ok VGPU_HOST_GPU=turbo STUB_CARD_OK=1 VGPU_HOST_GPU_CALLABS=1 VGPU_HOST_GPU_TURBO_OFF=assert || { echo "FAIL: the CALLABS run with assert off failed"; fails=1; }
  ! grep -q '^cuLaunchKernel$' "$work/ca_aoff.log" || { echo "FAIL: VGPU_HOST_GPU_TURBO_OFF=assert did not keep the two-assert kernel in the simulator under CALLABS: $(calls ca_aoff)"; fails=1; }
fi
# 59c. (round 29 part B, patch 0092, vgpu/host_gpu_r29_verify.hpp) VGPU_HOST_GPU_VERIFY_NARROW: a verify run that copies back and compares only the launch's own
# allocations, the others keeping their card copy through the simulator's run (the gate makes what it writes there its own). Against a stand-in card that
# computes nothing: the output is the mode-off output, the card's empty results are still reported outside tolerance (mufu), the contended atomics of hist
# lose no update (five runs), and `check` (the full compare after the narrow one) finds no chunk the rule missed.
run nv_mufu mufu VGPU_QUIET=1 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_VERIFY=1 VGPU_HOST_GPU_VERIFY_NARROW=1 STUB_CARD_OK=1 "${reach[@]}" || { echo "FAIL: the narrow verify run of mufu failed"; tail -5 "$work/nv_mufu.err"; fails=1; }
diff -q "$work/off_mufu.out" "$work/nv_mufu.out" > /dev/null || { echo "FAIL: narrow verify changes the output of mufu"; fails=1; }
line="$(grep '^host_gpu_turbo:' "$work/nv_mufu.err" | tail -1)"
wo="$(field words_outside)"; ko="$(field kernels_outside)"; lc="$(field launches_card)"
(( ${lc:-0} == 4 && ${wo:-0} > 0 && ${ko:-0} == 1 )) || { echo "FAIL: narrow verify did not report the empty card's results: $line"; fails=1; }
grep -Eq '^host_gpu_verify_narrow: on=1 check=0 launches=4 ' "$work/nv_mufu.err" || { echo "FAIL: narrow verify's summary: $(grep host_gpu_verify_narrow "$work/nv_mufu.err")"; fails=1; }
for prog in mufu big hist; do
  [[ -f "$work/off_$prog.out" ]] || env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" $prog > "$work/off_$prog.out" 2> /dev/null
  run "nvc_$prog" $prog VGPU_HOST_GPU=turbo VGPU_HOST_GPU_VERIFY=1 VGPU_HOST_GPU_VERIFY_NARROW=check STUB_CARD_OK=1 "${reach[@]}" || { echo "FAIL: the narrow check run of $prog failed"; tail -5 "$work/nvc_$prog.err"; fails=1; }
  diff -q "$work/off_$prog.out" "$work/nvc_$prog.out" > /dev/null || { echo "FAIL: narrow verify (check) changes the output of $prog"; fails=1; }
  grep -Eq '^host_gpu_verify_narrow: on=1 check=1 launches=[1-9][0-9]* .* missed=0 ' "$work/nvc_$prog.err" || { echo "FAIL: narrow verify missed a chunk of $prog or did not run: $(grep host_gpu_verify_narrow "$work/nvc_$prog.err")"; fails=1; }
done
for i in 1 2 3 4 5; do
  run nv_hist hist VGPU_HOST_GPU=turbo VGPU_HOST_GPU_VERIFY=1 VGPU_HOST_GPU_VERIFY_NARROW=1 STUB_CARD_OK=1 "${reach[@]}" || { echo "FAIL: the narrow verify run of hist failed"; fails=1; }
  diff -q "$work/off_hist.out" "$work/nv_hist.out" > /dev/null || { echo "FAIL: narrow verify changes the sums of an integer reduction (run $i): the simulator lost updates"; fails=1; break; }
done
# 59d. (round 30 part I, patch 0108, vgpu/host_gpu_r30_simnames.hpp) VGPU_HOST_GPU_SIM_NAMES: a kernel named in the list stays in the simulator (the
# mode-off output, no card launch, the summary's count and the log's reason); "!name" keeps every kernel but the one named, which goes to the card as without the list.
run sn_keep mufu VGPU_HOST_GPU=turbo VGPU_HOST_GPU_SIM_NAMES=nothing_by_this_name,use_expf VGPU_HOST_GPU_LOG=1 STUB_CARD_OK=1 "${reach[@]}" || { echo "FAIL: the SIM_NAMES run of mufu failed"; tail -5 "$work/sn_keep.err"; fails=1; }
diff -q "$work/off_mufu.out" "$work/sn_keep.out" > /dev/null || { echo "FAIL: SIM_NAMES changes the output of mufu"; fails=1; }
line="$(grep '^host_gpu_turbo:' "$work/sn_keep.err" | tail -1)"; lc="$(field launches_card)"
(( ${lc:-1} == 0 )) || { echo "FAIL: a kernel SIM_NAMES names reached the card: $line"; fails=1; }
grep -Eq '^host_gpu_simnames: invert=0 names=2 kept=4$' "$work/sn_keep.err" || { echo "FAIL: SIM_NAMES's summary: $(grep host_gpu_simnames "$work/sn_keep.err")"; fails=1; }
grep -q 'use_expf.* stays in the simulator: VGPU_HOST_GPU_SIM_NAMES$' "$work/sn_keep.err" || { echo "FAIL: SIM_NAMES's log line is missing"; fails=1; }
run sn_none mufu VGPU_HOST_GPU=turbo STUB_CARD_OK=1 "${reach[@]}" || { echo "FAIL: the turbo run of mufu failed"; tail -5 "$work/sn_none.err"; fails=1; }
line="$(grep '^host_gpu_turbo:' "$work/sn_none.err" | tail -1)"; lc0="$(field launches_card)"
run sn_inv mufu VGPU_HOST_GPU=turbo VGPU_HOST_GPU_SIM_NAMES='!use_expf' STUB_CARD_OK=1 "${reach[@]}" || { echo "FAIL: the inverted SIM_NAMES run of mufu failed"; tail -5 "$work/sn_inv.err"; fails=1; }
line="$(grep '^host_gpu_turbo:' "$work/sn_inv.err" | tail -1)"; lc="$(field launches_card)"
(( ${lc0:-0} > 0 && ${lc:-0} == ${lc0:-0} )) && grep -Eq '^host_gpu_simnames: invert=1 names=1 kept=0$' "$work/sn_inv.err" || { echo "FAIL: '!use_expf' kept use_expf from the card ($lc card launches, $lc0 without the list): $line $(grep host_gpu_simnames "$work/sn_inv.err")"; fails=1; }
! grep -q '^host_gpu_simnames' "$work/sn_none.err" || { echo "FAIL: a run without SIM_NAMES printed its summary line"; fails=1; }
# 58. (#660, #662) what a kernel kept in the simulator costs the mode: 50 kernels of one launch each and a looping kernel stay in the simulator and say so. These pin the size rules, which
# turbo mode asks with VGPU_HOST_GPU_FIT=0 (the default FIT=1 would send every one of them to the card).
for arg in kernels repeat; do
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/ovh" "$arg" > "$work/off_ovh_$arg.out" 2> /dev/null || { echo "FAIL: the $arg run with the mode off failed"; fails=1; }
  for mode in exact turbo; do
    PROG=ovh run "ovh_${mode}_$arg" "$arg" VGPU_HOST_GPU=$mode VGPU_HOST_GPU_FIT=0 VGPU_HOST_GPU_LOG=1 || { echo "FAIL: the $mode $arg run failed"; fails=1; }
    [[ ! -s "$work/ovh_${mode}_$arg.log" ]] || { echo "FAIL: $mode $arg reached the driver: $(calls "ovh_${mode}_$arg")"; fails=1; }
    diff -q "$work/off_ovh_$arg.out" "$work/ovh_${mode}_$arg.out" > /dev/null || { echo "FAIL: $mode changes the output of $arg"; fails=1; }
    grep -q '^host_gpu: 0 launches ran on the card, ' "$work/ovh_${mode}_$arg.err" || { echo "FAIL: $mode $arg: a launch went to the card: $(grep '^host_gpu: ' "$work/ovh_${mode}_$arg.err" | head -1)"; fails=1; }
  done
done
n="$(grep -c '^host_gpu_overhead: kept_launches=50 .* kernels=50$' "$work/ovh_turbo_kernels.err")"
(( n == 1 )) || { echo "FAIL: turbo kernels: expected 50 kept launches of 50 kernels: $(grep '^host_gpu_overhead' "$work/ovh_turbo_kernels.err")"; fails=1; }
n="$(grep -c '^host_gpu: _Z3k[0-9]*Pf: card image [^;]*; classes: exact; admitted' "$work/ovh_turbo_kernels.err")"
(( n == 50 )) || { echo "FAIL: turbo kernels: expected 50 kernels classed exact and admitted, got $n"; fails=1; }
n="$(grep -c '^host_gpu_nosample: kernel=_Z3k[0-9]*Pf .* loop=0 ' "$work/ovh_turbo_kernels.err")"
(( n == 50 )) || { echo "FAIL: turbo kernels: expected 50 kernels without a loop, got $n"; fails=1; }
run ovh_loop acct VGPU_HOST_GPU=turbo VGPU_HOST_GPU_FIT=0 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=1000 || { echo "FAIL: the turbo acct run failed"; fails=1; }
grep -q '^host_gpu_nosample: .* loop=1 ' "$work/ovh_loop.err" || { echo "FAIL: acct, whose kernel loops, was not seen to loop: $(grep -m2 'host_gpu_nosample' "$work/ovh_loop.err")"; fails=1; }
# 65. (round 26 part C, patch 0060, docs/card-all-r26.md) with the wrapper's size policy set, `small` (64 threads, a few instructions) stays in the simulator with
#     VGPU_HOST_GPU_ALL=0, the default (the policy keeps it, and the summary's "too small" counts that keep) and reaches the card path with the switch on; the
#     output is the mode-off output either way.
pol=(VGPU_HOST_GPU_MIN_THREADS=16384 VGPU_HOST_GPU_MIN_WORK=67108864)
run all_on small VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ALL=1 || { echo "FAIL: the turbo small run with the policy failed"; tail -5 "$work/all_on.err"; fails=1; }
grep -q '^cuModuleLoadData$' "$work/all_on.log" || { echo "FAIL: VGPU_HOST_GPU_ALL=1 did not send a small launch past the policy: $(calls all_on); $(grep -m3 'host_gpu' "$work/all_on.err")"; fails=1; }
grep -q '^host_gpu_split: all=1 ' "$work/all_on.err" || { echo "FAIL: no host_gpu_split line with all=1: $(grep -m1 '^host_gpu_split' "$work/all_on.err")"; fails=1; }
diff -q "$work/off_small.out" "$work/all_on.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_ALL changes the output of small"; fails=1; }
run all_off small VGPU_HOST_GPU=turbo "${pol[@]}" || { echo "FAIL: the turbo small run with VGPU_HOST_GPU_ALL=0 failed"; tail -5 "$work/all_off.err"; fails=1; }
# (the driver may start, as it does before the policy's decision with a card present; what must not happen is a module load: no launch reached the card)
! grep -q '^cuModuleLoadData$' "$work/all_off.log" || { echo "FAIL: VGPU_HOST_GPU_ALL=0: the policy did not keep a small launch: $(calls all_off)"; fails=1; }
grep -Eq '^host_gpu: 0 launches ran on the card, [0-9]+ in the simulator \([0-9]+ kernels not admitted by turbo mode, [1-9][0-9]* too small,' "$work/all_off.err" || { echo "FAIL: VGPU_HOST_GPU_ALL=0: the policy's keep is not counted as too small: $(grep -m1 'launches ran' "$work/all_off.err")"; fails=1; }
grep -q '^host_gpu_split: all=0 card=0 ' "$work/all_off.err" || { echo "FAIL: VGPU_HOST_GPU_ALL=0: $(grep -m1 '^host_gpu_split' "$work/all_off.err")"; fails=1; }
diff -q "$work/off_small.out" "$work/all_off.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_ALL=0 changes the output of small"; fails=1; }
# 74. (round 28 part R, patch 0074, docs/load-r28.md) the card's PTX text prepared ahead, on the PTX-only build of host_gpu_fit.cu (fit75p): with
#     VGPU_HOST_GPU_LOAD=1 a run leaves a record of the fatbins the card was given as PTX; the next run prepares their text on a worker when they are
#     registered and the launching thread takes it; a foreign record is ignored; the driver gets the same calls and the output is unchanged.
if [[ -x "$work/fit75p" ]]; then
  ld=(STUB_SM=86 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 VGPU_HOST_GPU_ROUTE=card VGPU_HOST_GPU_ROUTE_DIR="$work/ld")
  loadline() { sed -n "s/^host_gpu_load:.* $2=\([0-9a-z.-]*\).*/\1/p" "$work/$1.err" | tail -1; }
  rm -rf "$work/ld"; mkdir -p "$work/ld"
  # (a) the switch off: no line, no record
  PROG=fit75p run load_off tiny "${ld[@]}" || { echo "FAIL: the PTX run with VGPU_HOST_GPU_LOAD unset failed"; tail -5 "$work/load_off.err"; fails=1; }
  ! grep -q '^host_gpu_load:' "$work/load_off.err" || { echo "FAIL: host_gpu_load printed with the switch off"; fails=1; }
  ! ls "$work"/ld/load-*.r28 > /dev/null 2>&1 || { echo "FAIL: a load record was written with the switch off"; fails=1; }
  grep -q '^cuLaunchKernel$' "$work/load_off.log" || { echo "FAIL: step 74 needs a PTX run that reaches the card: $(calls load_off)"; fails=1; }
  # (b) the first run with the switch: nothing to prepare, the calls made by the launching thread, a record of one module left
  PROG=fit75p run load_1 tiny "${ld[@]}" VGPU_HOST_GPU_LOAD=1 || { echo "FAIL: the first VGPU_HOST_GPU_LOAD run failed"; tail -5 "$work/load_1.err"; fails=1; }
  [[ "$(loadline load_1 record)" == 0 && "$(loadline load_1 ahead)" == 0 && "$(loadline load_1 ptxscans)" == 1 && "$(loadline load_1 ptxscans_ahead)" == 0 ]] || { echo "FAIL: first load run: $(grep '^host_gpu_load' "$work/load_1.err")"; fails=1; }
  [[ "$(head -1 "$work"/ld/load-*.r28 2>/dev/null)" == "r28load 1" && "$(grep -c '^m ' "$work"/ld/load-*.r28)" == 1 ]] || { echo "FAIL: the load record: $(cat "$work"/ld/load-*.r28 2>&1 | head -5)"; fails=1; }
  ! grep -q "$work\|fit75p\|tiny" "$work"/ld/load-*.r28 || { echo "FAIL: the load record names the program"; fails=1; }
  # (c) the second run: the module is prepared when it is registered (VGPU_HOST_GPU_LOAD_WAIT=1: before anything else runs) and every call takes
  #     the worker's result; the driver sees the calls of the run without the switch, and the output is the same
  PROG=fit75p run load_2 tiny "${ld[@]}" VGPU_HOST_GPU_LOAD=1 VGPU_HOST_GPU_LOAD_WAIT=1 || { echo "FAIL: the second VGPU_HOST_GPU_LOAD run failed"; tail -5 "$work/load_2.err"; fails=1; }
  [[ "$(loadline load_2 record)" == 1 && "$(loadline load_2 ahead)" == 1 && "$(loadline load_2 prepared)" == 1 && "$(loadline load_2 ptxscans_ahead)" == 1 ]] || { echo "FAIL: second load run: $(grep '^host_gpu_load' "$work/load_2.err")"; fails=1; }
  [[ "$(loadline load_2 scans)" == "$(loadline load_2 scans_ahead)" && "$(loadline load_2 rewrites)" == "$(loadline load_2 rewrites_ahead)" ]] || { echo "FAIL: a call of the second load run was not the worker's: $(grep '^host_gpu_load' "$work/load_2.err")"; fails=1; }
  for t in load_1 load_2; do
    diff -q "$work/load_off.out" "$work/$t.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_LOAD changes the output of tiny ($t)"; fails=1; }
    [[ "$(calls $t)" == "$(calls load_off)" ]] || { echo "FAIL: VGPU_HOST_GPU_LOAD changes the driver's calls ($t): $(calls $t) against $(calls load_off)"; fails=1; }
  done
  #     ... and without the wait the run is right whoever gets there first (the worker's result taken, waited for, or its job dropped)
  PROG=fit75p run load_3 tiny "${ld[@]}" VGPU_HOST_GPU_LOAD=1 || { echo "FAIL: the third VGPU_HOST_GPU_LOAD run failed"; tail -5 "$work/load_3.err"; fails=1; }
  [[ "$(loadline load_3 ahead)" == 1 && $(( $(loadline load_3 prepared) + $(loadline load_3 dropped) )) == 1 ]] || { echo "FAIL: third load run: $(grep '^host_gpu_load' "$work/load_3.err")"; fails=1; }
  diff -q "$work/load_off.out" "$work/load_3.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_LOAD changes the output of tiny (no wait)"; fails=1; }
  # (d) a record that is not one is ignored, and replaced
  for f in "$work"/ld/load-*.r28; do printf 'r28load 1\nparams sm=86\nm zz 0\n' > "$f"; done
  PROG=fit75p run load_4 tiny "${ld[@]}" VGPU_HOST_GPU_LOAD=1 || { echo "FAIL: the VGPU_HOST_GPU_LOAD run over a bad record failed"; tail -5 "$work/load_4.err"; fails=1; }
  [[ "$(loadline load_4 record)" == 0 && "$(loadline load_4 ahead)" == 0 ]] || { echo "FAIL: a bad load record was used: $(grep '^host_gpu_load' "$work/load_4.err")"; fails=1; }
  [[ "$(grep -c '^m ' "$work"/ld/load-*.r28)" == 1 ]] || { echo "FAIL: the bad load record was not replaced"; fails=1; }
  diff -q "$work/load_off.out" "$work/load_4.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_LOAD changes the output of tiny (bad record)"; fails=1; }
  # (e) no route directory: the switch does nothing but count
  PROG=fit75p run load_5 tiny "${ld[@]}" VGPU_HOST_GPU_LOAD=1 VGPU_HOST_GPU_ROUTE_DIR=off || { echo "FAIL: the VGPU_HOST_GPU_LOAD run without a route directory failed"; fails=1; }
  [[ "$(loadline load_5 record)" == 0 && "$(loadline load_5 written)" == 0 ]] || { echo "FAIL: load without a route directory: $(grep '^host_gpu_load' "$work/load_5.err")"; fails=1; }
fi
# 67. (round 27 part J, patch 0067, docs/route-r27.md) the router: VGPU_HOST_GPU_ROUTE=card sends `small` past the policy as VGPU_HOST_GPU_ALL=1 does,
#     =cpu keeps every unit off the card (no module load), the default prints its host_gpu_route line, VGPU_HOST_GPU_ALL set turns it off; the output is the
#     mode-off output every way.
run route_card small VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ROUTE=card || { echo "FAIL: the turbo small run with VGPU_HOST_GPU_ROUTE=card failed"; tail -5 "$work/route_card.err"; fails=1; }
grep -q '^cuModuleLoadData$' "$work/route_card.log" || { echo "FAIL: VGPU_HOST_GPU_ROUTE=card did not send a small launch to the card: $(calls route_card)"; fails=1; }
grep -Eq '^host_gpu_route: on=1 policy=card .* card_units=[1-9]' "$work/route_card.err" || { echo "FAIL: VGPU_HOST_GPU_ROUTE=card: $(grep -m1 '^host_gpu_route' "$work/route_card.err")"; fails=1; }
diff -q "$work/off_small.out" "$work/route_card.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_ROUTE=card changes the output of small"; fails=1; }
run route_cpu small VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ROUTE=cpu VGPU_HOST_GPU_MIN_THREADS=1 VGPU_HOST_GPU_MIN_WORK=1 || { echo "FAIL: the turbo small run with VGPU_HOST_GPU_ROUTE=cpu failed"; tail -5 "$work/route_cpu.err"; fails=1; }
! grep -q '^cuModuleLoadData$' "$work/route_cpu.log" || { echo "FAIL: VGPU_HOST_GPU_ROUTE=cpu loaded a module on the card: $(calls route_cpu)"; fails=1; }
grep -Eq '^host_gpu_route: on=1 policy=cpu .* card_units=0 cpu_units=[1-9]' "$work/route_cpu.err" || { echo "FAIL: VGPU_HOST_GPU_ROUTE=cpu: $(grep -m1 '^host_gpu_route' "$work/route_cpu.err")"; fails=1; }
diff -q "$work/off_small.out" "$work/route_cpu.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_ROUTE=cpu changes the output of small"; fails=1; }
grep -q '^host_gpu_route: on=1 policy=default ' "$work/all_off.err" || { echo "FAIL: the router's line is missing by default: $(grep -m1 '^host_gpu_route' "$work/all_off.err")"; fails=1; }
! grep -q '^host_gpu_route:' "$work/all_on.err" || { echo "FAIL: VGPU_HOST_GPU_ALL set did not turn the router off"; fails=1; }
#     The route table (VGPU_HOST_GPU_ROUTE_DIR): a first run leaves a versioned record, a second run of the same program reads it, a corrupt file is
#     ignored; the output is the mode-off output every time.
rt=(VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ROUTE_DIR="$work/rt")
for i in 1 2; do run route_t$i small "${rt[@]}" || { echo "FAIL: route table run $i failed"; tail -5 "$work/route_t$i.err"; fails=1; }; done
grep -q '^host_gpu_route_table: on=1 learned=0 ' "$work/route_t1.err" || { echo "FAIL: route table, first run: $(grep -m1 '^host_gpu_route_table' "$work/route_t1.err")"; fails=1; }
grep -q '^host_gpu_route_table: on=1 learned=1 ' "$work/route_t2.err" || { echo "FAIL: route table, second run: $(grep -m1 '^host_gpu_route_table' "$work/route_t2.err")"; fails=1; }
[[ $(head -1 "$work"/rt/*.route 2>/dev/null) == "pantheonsim-route 2" ]] || { echo "FAIL: route table file: $(ls "$work/rt" 2>&1)"; fails=1; }
for f in "$work"/rt/*.route; do printf 'pantheonsim-route 2
not a record
' > "$f"; done
run route_t3 small "${rt[@]}" || { echo "FAIL: route table run 3 failed"; fails=1; }
grep -q '^host_gpu_route_table: on=1 learned=0 ' "$work/route_t3.err" || { echo "FAIL: route table, a corrupt file was not ignored: $(grep -m1 '^host_gpu_route_table' "$work/route_t3.err")"; fails=1; }
for i in 1 2 3; do diff -q "$work/off_small.out" "$work/route_t$i.out" > /dev/null || { echo "FAIL: route table run $i changes the output of small"; fails=1; }; done
# 69. (round 28 part M, patch 0069, docs/bigcard-r28.md) VGPU_HOST_GPU_BIGCARD=1: the sm_90 ELECT kernel (step 47's fit90 elect, the simulated H100 and an sm_90
#     stand-in card: the card is given the simulator's own cubin) is admitted as a card-local form and reaches the card; verify keeps the simulator's result.
if [[ -x "$work/fit90" ]]; then
  PROG=fit90 run bc_elect elect VGPU_GPU=nvidia/h100 STUB_SM=90 STUB_MP=132 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_BIGCARD=1 VGPU_HOST_GPU_VERIFY=1 STUB_CARD_OK=1 "${reachx[@]}" || { echo "FAIL: the turbo elect run with VGPU_HOST_GPU_BIGCARD=1 failed"; tail -5 "$work/bc_elect.err"; fails=1; }
  grep -q '^cuModuleLoadData$' "$work/bc_elect.log" && grep -q '^cuLaunchKernel$' "$work/bc_elect.log" || { echo "FAIL: VGPU_HOST_GPU_BIGCARD=1 did not send the ELECT kernel to the card: $(calls bc_elect); $(grep -m2 '^host_gpu_refused' "$work/bc_elect.err")"; fails=1; }
  ! grep -q '^host_gpu_refused: kernel=[^ ]* class=never insn=ELECT' "$work/bc_elect.err" || { echo "FAIL: VGPU_HOST_GPU_BIGCARD=1 still refused ELECT"; fails=1; }
  grep -Eq '^host_gpu_bigcard: on=1 admitted_insns=[1-9][0-9]* kernels=1$' "$work/bc_elect.err" || { echo "FAIL: VGPU_HOST_GPU_BIGCARD=1: $(grep -m1 '^host_gpu_bigcard' "$work/bc_elect.err")"; fails=1; }
  diff -q "$work/off_f_elect.out" "$work/bc_elect.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_BIGCARD=1 changes the output of fit90 elect"; fails=1; }
  ! grep -q '^host_gpu_bigcard:' "$work/fe_elect.err" || { echo "FAIL: a host_gpu_bigcard line without the switch"; fails=1; }
fi
# 75. (round 28 part S, patch 0075, docs/cold-r28.md) the cold start of a PTX module, on the PTX-only build of host_gpu_fit.cu (fit75p, several kernels;
#     `tiny` launches one of them three times, and the float atomic's kernel once with FIT_ATOM).
if [[ -x "$work/fit75p" ]]; then
  cold=(STUB_SM=86 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_COLD=1)
  coldline() { sed -n "s/^host_gpu_cold:.* $2=\([0-9a-z.-]*\).*/\1/p" "$work/$1.err" | tail -1; }
  # (a) the switch off: the module goes to the driver whole, on the launching thread, and no host_gpu_cold line is printed
  all_k=$(sed -n 's/^ptx_entries //p' "$work/im_75p.log" | head -1)
  (( ${all_k:-0} > 1 )) || { echo "FAIL: step 75 needs a PTX module of several kernels, the driver was given ${all_k:-none}"; fails=1; }
  ! grep -q '^host_gpu_cold:' "$work/im_75p.err" || { echo "FAIL: host_gpu_cold printed with the switch off"; fails=1; }
  # (b) never wait: the three launches run in the simulator while the compile runs, and the process ends only after the compile has. (round 36 part K,
  #     patch 0160, docs/stubflake-r36.md) The compile lasts until the launches are over (cold_ev: the program says so with a file, once the compile has
  #     begun: one that is still queued at the exit is dropped) and 1.5 s more, whatever the host's load.
  cold_ev() { rm -f "$work/$1.rel"; ev=(STUB_PTX_HOLD=1 STUB_PTX_RELEASE="$work/$1.rel" FIT_WAIT_LOG="$work/$1.log" STUB_PTX_LOAD_MS=1500); }
  cold_ev cold_bg
  PROG=fit75p run cold_bg tiny "${cold[@]}" VGPU_HOST_GPU_COLD_WAIT=0 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 "${ev[@]}" || { echo "FAIL: the cold run that never waits failed"; tail -5 "$work/cold_bg.err"; fails=1; }
  diff -q "$work/off_f_tiny.out" "$work/cold_bg.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_COLD changes the output of tiny (never wait)"; fails=1; }
  ! grep -q '^cuLaunchKernel$' "$work/cold_bg.log" || { echo "FAIL: a launch reached the card before its kernel was compiled: $(calls cold_bg)"; fails=1; }
  [[ "$(sed -n 's/^ptx_entries //p' "$work/cold_bg.log" | tr '\n' ' ')" == "1 " ]] || { echo "FAIL: the driver was not given one kernel's text once: $(grep '^ptx_entries' "$work/cold_bg.log" | tr '\n' ' ')"; fails=1; }
  grep -q '^ptx_loaded$' "$work/cold_bg.log" || { echo "FAIL: the process ended under a running compile: $(calls cold_bg)"; fails=1; }
  [[ "$(coldline cold_bg kept_launches)" == 3 && "$(coldline cold_bg waited_launches)" == 0 && "$(coldline cold_bg compiles)" == 1 ]] || { echo "FAIL: never wait: $(grep '^host_gpu_cold' "$work/cold_bg.err")"; fails=1; }
  grep -q "stays in the simulator: cold: the card's module is being compiled" "$work/cold_bg.err" || { echo "FAIL: the kept launches do not say why: $(grep -m3 'host_gpu: ' "$work/cold_bg.err")"; fails=1; }
  # (c) always wait: each kernel launched is compiled alone (two of the module's kernels with FIT_ATOM), the launches wait for it and reach the card
  FIT_ATOM=1 PROG=fit75p run cold_wait tiny "${cold[@]}" VGPU_HOST_GPU_COLD_WAIT=1 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_PTX_LOAD_MS=100 || { echo "FAIL: the cold run that waits failed"; tail -5 "$work/cold_wait.err"; fails=1; }
  [[ "$(sed -n 's/^ptx_entries //p' "$work/cold_wait.log" | tr '\n' ' ')" == "1 1 " ]] || { echo "FAIL: two kernels were not compiled one at a time: $(grep '^ptx_entries' "$work/cold_wait.log" | tr '\n' ' ')"; fails=1; }
  [[ "$(grep -c '^cuLaunchKernel$' "$work/cold_wait.log")" == 4 ]] || { echo "FAIL: the four launches did not reach the card after their compiles: $(calls cold_wait)"; fails=1; }
  [[ "$(coldline cold_wait waited_launches)" == 2 && "$(coldline cold_wait kept_launches)" == 0 && "$(coldline cold_wait ready)" == 2 ]] || { echo "FAIL: always wait: $(grep '^host_gpu_cold' "$work/cold_wait.err")"; fails=1; }
  #     ... and with the split off the whole module is compiled once, in the background
  PROG=fit75p run cold_whole tiny "${cold[@]}" VGPU_HOST_GPU_COLD_WAIT=1 VGPU_HOST_GPU_COLD_SPLIT=0 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: the cold run without the split failed"; fails=1; }
  [[ "$(sed -n 's/^ptx_entries //p' "$work/cold_whole.log" | tr '\n' ' ')" == "$all_k " ]] && [[ "$(grep -c '^cuLaunchKernel$' "$work/cold_whole.log")" == 3 ]] || { echo "FAIL: VGPU_HOST_GPU_COLD_SPLIT=0: $(grep '^ptx_entries' "$work/cold_whole.log" | tr '\n' ' '); $(calls cold_whole)"; fails=1; }
  # (d) a kernel's text the driver refuses (STUB_PTX_ONE_FAILS: any text of one kernel) is tried again as the whole module, which loads
  PROG=fit75p run cold_again tiny "${cold[@]}" VGPU_HOST_GPU_COLD_WAIT=1 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_PTX_ONE_FAILS=1 || { echo "FAIL: the cold run with a refused kernel text failed"; fails=1; }
  [[ "$(sed -n 's/^ptx_entries //p' "$work/cold_again.log" | tr '\n' ' ')" == "1 $all_k " ]] && [[ "$(grep -c '^cuLaunchKernel$' "$work/cold_again.log")" == 3 ]] || { echo "FAIL: a refused kernel text was not followed by the whole module: $(grep '^ptx_entries' "$work/cold_again.log" | tr '\n' ' '); $(calls cold_again)"; fails=1; }
  [[ "$(coldline cold_again whole_fallback)" == 1 ]] || { echo "FAIL: the fallback is not counted: $(grep '^host_gpu_cold' "$work/cold_again.err")"; fails=1; }
  # (e) a driver that refuses both: the kernels stay in the simulator, said once, and the output is the mode-off output
  PROG=fit75p run cold_fail tiny "${cold[@]}" VGPU_HOST_GPU_COLD_WAIT=1 || { echo "FAIL: the cold run on a card that loads nothing failed"; tail -5 "$work/cold_fail.err"; fails=1; }
  diff -q "$work/off_f_tiny.out" "$work/cold_fail.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_COLD changes the output of tiny (a card that loads nothing)"; fails=1; }
  [[ "$(sed -n 's/^ptx_entries //p' "$work/cold_fail.log" | tr '\n' ' ')" == "1 $all_k " ]] && ! grep -q '^cuLaunchKernel$' "$work/cold_fail.log" || { echo "FAIL: a card that loads nothing: $(grep '^ptx_entries' "$work/cold_fail.log" | tr '\n' ' '); $(calls cold_fail)"; fails=1; }
  [[ "$(grep -c 'cuModuleLoadData failed' "$work/cold_fail.err")" == 2 ]] || { echo "FAIL: the two refusals were not said once each: $(grep -c 'cuModuleLoadData failed' "$work/cold_fail.err")"; fails=1; }
  # (f) VGPU_HOST_GPU_COLD_WAIT=auto: these launches are short (a lower bound far under any compile) and the card holds nothing, so none waits
  cold_ev cold_auto
  PROG=fit75p run cold_auto tiny "${cold[@]}" VGPU_HOST_GPU_COLD_WAIT=auto STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 "${ev[@]}" || { echo "FAIL: the cold run with the default wait rule failed"; fails=1; }
  diff -q "$work/off_f_tiny.out" "$work/cold_auto.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_COLD changes the output of tiny (auto)"; fails=1; }
  [[ "$(coldline cold_auto waited_launches)" == 0 && "$(coldline cold_auto kept_launches)" == 3 ]] || { echo "FAIL: auto: $(grep '^host_gpu_cold' "$work/cold_auto.err")"; fails=1; }
  # (g) the default waits: as (c) with nothing said about waiting
  PROG=fit75p run cold_dflt tiny "${cold[@]}" STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_PTX_LOAD_MS=100 || { echo "FAIL: the cold run with the default wait failed"; fails=1; }
  [[ "$(coldline cold_dflt waited_launches)" == 1 && "$(coldline cold_dflt kept_launches)" == 0 && "$(grep -c '^cuLaunchKernel$' "$work/cold_dflt.log")" == 3 ]] || { echo "FAIL: the default does not wait: $(grep '^host_gpu_cold' "$work/cold_dflt.err")"; fails=1; }
fi
# 77. (round 28 part U, patch 0077, docs/passthru-r28.md) pass-through, against a stand-in that keeps memory and computes nothing, with card-first admission
#     (the wrapper's size policy and VGPU_HOST_GPU_ALL=1, as step 65): `streak` (16 launches of two kernels) enters the state after VGPU_HOST_GPU_PASSTHRU_N launches the card took and the state
#     sends the later ones itself; the driver sees the same launches and the program prints the same line as without the switch. `streakread` (the host
#     reads between the launches: the gate pulls, the next launch is the ordinary path's) prints the same line too. With a card whose blocks are too
#     small for `scramble`, every `scramble` is the simulator's: the state is left each time (what the card alone held comes back) and the output is
#     again the one without the switch. Without the switch there is no host_gpu_passthru line.
pt=(VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ALL=1 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_INIT_MS=50)
pt_line() { grep -m1 '^host_gpu_passthru:' "$work/$1.err"; }
for arg in streak streakread; do
  run "pt_ref_$arg" $arg "${pt[@]}" || { echo "FAIL: the $arg run with VGPU_HOST_GPU_ALL=1 failed"; tail -5 "$work/pt_ref_$arg.err"; fails=1; }
  run "pt_on_$arg" $arg "${pt[@]}" VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_PASSTHRU_N=4 || { echo "FAIL: the $arg run with VGPU_HOST_GPU_PASSTHRU=1 failed"; tail -5 "$work/pt_on_$arg.err"; fails=1; }
  diff -q "$work/pt_ref_$arg.out" "$work/pt_on_$arg.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_PASSTHRU changes the output of $arg: $(cat "$work/pt_ref_$arg.out") / $(cat "$work/pt_on_$arg.out")"; fails=1; }
  [[ "$(grep -c '^cuLaunchKernel$' "$work/pt_ref_$arg.log")" == 16 && "$(grep -c '^cuLaunchKernel$' "$work/pt_on_$arg.log")" == 16 ]] || { echo "FAIL: pass-through, $arg: the card was not given 16 launches both ways: $(calls pt_ref_$arg) / $(calls pt_on_$arg)"; fails=1; }
  pt_line "pt_on_$arg" | grep -Eq '^host_gpu_passthru: on=1 need=4 in_state=1 enters=1 leaves=0 fast=[1-9]' || { echo "FAIL: pass-through, $arg: $(pt_line pt_on_$arg)"; fails=1; }
  ! grep -q '^host_gpu_passthru:' "$work/pt_ref_$arg.err" || { echo "FAIL: a host_gpu_passthru line without the switch"; fails=1; }
done
pt_line pt_on_streak | grep -q ' fast=12 ordinary_in_state=0 ' || { echo "FAIL: pass-through, streak: the state did not send the 12 launches after its entry: $(pt_line pt_on_streak)"; fails=1; }
grep -q '^bumps 0 to 0, ' "$work/pt_on_streak.out" || { echo "FAIL: pass-through, streak: the launches did not all go to the stand-in card: $(cat "$work/pt_on_streak.out")"; fails=1; }
run pt_ref_leave streak "${pt[@]}" STUB_MAX_THREADS=64 || { echo "FAIL: the streak run with a small-block card failed"; tail -5 "$work/pt_ref_leave.err"; fails=1; }
run pt_on_leave streak "${pt[@]}" STUB_MAX_THREADS=64 VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_PASSTHRU_N=1 || { echo "FAIL: the streak run with a small-block card and VGPU_HOST_GPU_PASSTHRU=1 failed"; tail -5 "$work/pt_on_leave.err"; fails=1; }
diff -q "$work/pt_ref_leave.out" "$work/pt_on_leave.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_PASSTHRU changes the output when the state is left: $(cat "$work/pt_ref_leave.out") / $(cat "$work/pt_on_leave.out")"; fails=1; }
pt_line pt_on_leave | grep -Eq '^host_gpu_passthru: on=1 need=1 in_state=[01] enters=8 leaves=[78] ' || { echo "FAIL: pass-through was not entered and left around each scramble: $(pt_line pt_on_leave); $(grep -m1 'launches ran' "$work/pt_on_leave.err")"; fails=1; }
# 78. (round 28 part V, patch 0078, docs/route2-r28.md) VGPU_HOST_GPU_ROUTE2=1: one policy per run from the record. A first run is today's default and
#     leaves a record in a table of its own (<hex>.route2); the second is the card's trial (a module is loaded), the third cpu's (none is); a trial whose
#     reference took no time at all (the record edited so) ends at once and the run goes back to the reference's policy; a corrupt file is ignored;
#     without the switch no line is printed. The output is the mode-off output every time.
#     (round 36 part K, patch 0160, docs/stubflake-r36.md) A trial is ended by measured time: here the reference is a run of about the stand-in's 2 s
#     driver start, and the card's trial waits for the same 2 s, so on a loaded host its one-time cost came out above the reference's whole run and the
#     trial ended, as it should. The runs that pin the plans and the record switch those bounds off (r2w: the one-time bound, the gap, the predicted
#     price); the runs that pin the end of a trial set them to nothing (r2z) against a reference edited to nothing. Neither depends on the clock.
r2w=(VGPU_HOST_GPU_ROUTE2_TRIAL_ONETIME=0 VGPU_HOST_GPU_ROUTE2_TRIAL_FLOOR_S=1000 VGPU_HOST_GPU_ROUTE2_TRIAL_RATIO=1000000)
r2z=(VGPU_HOST_GPU_ROUTE2_TRIAL_HARD=0 VGPU_HOST_GPU_ROUTE2_TRIAL_SHARE=0 VGPU_HOST_GPU_ROUTE2_TRIAL_FLOOR_S=0)
r2=(VGPU_HOST_GPU=turbo "${pol[@]}" "${r2w[@]}" VGPU_HOST_GPU_ROUTE2=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rt2")
for i in 1 2 3; do run route2_$i small "${r2[@]}" || { echo "FAIL: route2 run $i failed"; tail -5 "$work/route2_$i.err"; fails=1; }; done
grep -q '^host_gpu_route2: on=1 plan=cold policy=default ref=- record=0 ' "$work/route2_1.err" || { echo "FAIL: route2, first run: $(grep -m1 '^host_gpu_route2:' "$work/route2_1.err")"; fails=1; }
[[ $(head -1 "$work"/rt2/*.route2 2>/dev/null) == "pantheonsim-route2 1" ]] || { echo "FAIL: route2 table file: $(ls "$work/rt2" 2>&1)"; fails=1; }
! ls "$work"/rt2/*.route > /dev/null 2>&1 || { echo "FAIL: route2 wrote 0067's table too"; fails=1; }
grep -q '^host_gpu_route2: on=1 plan=trial policy=card ref=default record=1 runs=1 pure=1 ended=0 ' "$work/route2_2.err" || { echo "FAIL: route2, second run: $(grep -m1 '^host_gpu_route2:' "$work/route2_2.err")"; fails=1; }
grep -q '^cuModuleLoadData$' "$work/route2_2.log" || { echo "FAIL: route2: the card's trial loaded no module: $(calls route2_2)"; fails=1; }
grep -q '^host_gpu_route2: on=1 plan=trial policy=cpu ref=[a-z]* record=1 runs=2 pure=1 ended=0 ' "$work/route2_3.err" || { echo "FAIL: route2, third run: $(grep -m1 '^host_gpu_route2:' "$work/route2_3.err")"; fails=1; }
! grep -q '^cuModuleLoadData$' "$work/route2_3.log" || { echo "FAIL: route2: cpu's trial loaded a module on the card: $(calls route2_3)"; fails=1; }
#     A trial that ends: a fresh table, a first run, then its record's default price set to nothing: the card's trial is behind at its first unit.
r2e=(VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ROUTE2=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rt2e" "${r2z[@]}")
run route2_e1 small "${r2e[@]}" || { echo "FAIL: route2 run e1 failed"; fails=1; }
for f in "$work"/rt2e/*.route2; do sed -i -E 's/^(P [0-9a-f]+ 0 1 1) [^ ]+ /\1 0.000001 /' "$f"; done
run route2_e2 small "${r2e[@]}" || { echo "FAIL: route2 run e2 failed"; tail -5 "$work/route2_e2.err"; fails=1; }
grep -q '^host_gpu_route2: on=1 plan=trial policy=card ref=default record=1 runs=1 pure=0 ended=1 ' "$work/route2_e2.err" || { echo "FAIL: route2: the trial did not end: $(grep -m1 '^host_gpu_route2:' "$work/route2_e2.err")"; fails=1; }
grep -Eq '^P [0-9a-f]+ 1 0 0 0 0 0 1 0 0$' "$work"/rt2e/*.route2 || { echo "FAIL: route2: the ended trial is not in the record: $(cat "$work"/rt2e/*.route2 2>&1 | head -5)"; fails=1; }
#     A corrupt file is ignored (a first run again), and without the switch nothing of this patch runs.
for f in "$work"/rt2/*.route2; do printf 'pantheonsim-route2 1\nnot a record\n' > "$f"; done
run route2_4 small "${r2[@]}" || { echo "FAIL: route2 run 4 failed"; fails=1; }
grep -q '^host_gpu_route2: on=1 plan=cold policy=default ref=- record=0 ' "$work/route2_4.err" || { echo "FAIL: route2: a corrupt file was not ignored: $(grep -m1 '^host_gpu_route2:' "$work/route2_4.err")"; fails=1; }
! grep -q '^host_gpu_route2' "$work/route_t2.err" || { echo "FAIL: route2 ran without its switch"; fails=1; }
for t in route2_1 route2_2 route2_3 route2_4 route2_e1 route2_e2; do diff -q "$work/off_small.out" "$work/$t.out" > /dev/null || { echo "FAIL: $t changes the output of small"; fails=1; }; done
#     (round 28 part AB, docs/trialcost-r28.md) A run planned on the host alone (a cpu trial: no prestart, the driver not loaded) whose trial ends and
#     hands the run to a policy that uses the card: the driver starts at that launch, on the launching thread, and the module's load must find the
#     driver's namespace's C library set up on that thread (STUB_CTYPE=1: the stand-in's module load reads isspace there, as the real driver's PTX
#     compiler does; before the fix this was the SIGSEGV of Ollama granite3.1-moe:1b's second ROUTE2 run). The card's price is set to
#     nothing, so the cpu trial is behind at its first unit.
r2c=(VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ROUTE2=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rt2c" STUB_CTYPE=1)
for i in 1 2; do run route2_c$i small "${r2c[@]}" "${r2w[@]}" || { echo "FAIL: route2 run c$i failed"; tail -5 "$work/route2_c$i.err"; fails=1; }; done
for f in "$work"/rt2c/*.route2; do sed -i -E 's/^(P [0-9a-f]+ 1 [1-9][0-9]* [1-9][0-9]*) [^ ]+ /\1 0.000001 /' "$f"; done
run route2_c3 small "${r2c[@]}" "${r2z[@]}" || { echo "FAIL: route2 run c3 (a cpu trial that ends on the card) failed: $(tail -3 "$work/route2_c3.err" | tr '\n' ' ')"; fails=1; }
grep -q '^host_gpu_route2: on=1 plan=trial policy=cpu ref=card record=1 runs=2 pure=0 ended=1 ' "$work/route2_c3.err" || { echo "FAIL: route2: the cpu trial did not end: $(grep -m1 '^host_gpu_route2:' "$work/route2_c3.err")"; fails=1; }
grep -q '^cuModuleLoadData$' "$work/route2_c3.log" || { echo "FAIL: route2: the ended cpu trial loaded no module on the card: $(calls route2_c3)"; fails=1; }
for t in route2_c1 route2_c2 route2_c3; do diff -q "$work/off_small.out" "$work/$t.out" > /dev/null || { echo "FAIL: $t changes the output of small"; fails=1; }; done
# 91. (round 29 part A, patch 0091, docs/router3-r29.md) VGPU_HOST_GPU_ROUTE3=1: route2 with its four missing rules, in a table of its own (<hex>.route3,
#     with the cold run's own record, an X line); no <hex>.route2 and no <hex>.route is written; the summary says on=3 and prints a host_gpu_route3 line;
#     the second run is a planned one (a trial or a choice); a route3 table is not read as a route2 one. And VGPU_HOST_GPU_ROUTE_GATEBOUND=1 (0067's gate
#     bound) prints its line. The output is the mode-off output every time.
r3=(VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ROUTE3=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rt3")
for i in 1 2; do run route3_$i small "${r3[@]}" || { echo "FAIL: route3 run $i failed"; tail -5 "$work/route3_$i.err"; fails=1; }; done
grep -q '^host_gpu_route2: on=3 plan=cold policy=default ref=- record=0 ' "$work/route3_1.err" || { echo "FAIL: route3, first run: $(grep -m1 '^host_gpu_route2:' "$work/route3_1.err")"; fails=1; }
grep -q '^host_gpu_route3: on=1 first_push_s=' "$work/route3_1.err" || { echo "FAIL: route3: no host_gpu_route3 line"; fails=1; }
[[ $(head -1 "$work"/rt3/*.route3 2>/dev/null) == "pantheonsim-route3 1" ]] || { echo "FAIL: route3 table file: $(ls "$work/rt3" 2>&1)"; fails=1; }
grep -Eq '^X [0-9a-f]+ ' "$work"/rt3/*.route3 || { echo "FAIL: route3: no cold record in the table: $(head -3 "$work"/rt3/*.route3 2>&1)"; fails=1; }
! ls "$work"/rt3/*.route2 "$work"/rt3/*.route > /dev/null 2>&1 || { echo "FAIL: route3 wrote route2's or 0067's table: $(ls "$work/rt3")"; fails=1; }
grep -Eq '^host_gpu_route2: on=3 plan=(trial|choice|steady) .* record=1 runs=1 ' "$work/route3_2.err" || { echo "FAIL: route3, second run: $(grep -m1 '^host_gpu_route2:' "$work/route3_2.err")"; fails=1; }
mkdir -p "$work/rt3x"; for f in "$work"/rt3/*.route3; do cp "$f" "$work/rt3x/$(basename "${f%.route3}").route2"; done
run route3_x small VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ROUTE2=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rt3x" || { echo "FAIL: route2 on a route3 table failed"; fails=1; }
grep -q '^host_gpu_route2: on=1 plan=cold ' "$work/route3_x.err" || { echo "FAIL: route2 read a route3 table: $(grep -m1 '^host_gpu_route2:' "$work/route3_x.err")"; fails=1; }
run gate91 small VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ROUTE_GATEBOUND=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rt91g" || { echo "FAIL: step 91, the gate bound's run failed"; fails=1; }
grep -q '^host_gpu_route_gatebound: on=1 cut=0 ' "$work/gate91.err" || { echo "FAIL: step 91: no gate bound line: $(grep -m1 '^host_gpu_route_gatebound' "$work/gate91.err")"; fails=1; }
! grep -q '^host_gpu_route3\|^host_gpu_route_gatebound' "$work/route_t2.err" || { echo "FAIL: route3 or the gate bound ran without its switch"; fails=1; }
for t in route3_1 route3_2 route3_x gate91; do diff -q "$work/off_small.out" "$work/$t.out" > /dev/null || { echo "FAIL: $t changes the output of small"; fails=1; }; done
# 106. (round 30 part G, patch 0106, docs/router-r30.md) VGPU_HOST_GPU_ROUTE3_ASFIXED=1 with route3: its summary line in both runs (the library free, the
#     late key's looks on), the second run still planned from the table; ASFIXED alone (no route3) and route3 alone print no such line; the output is the
#     mode-off output every time.
rf=(VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ROUTE3=1 VGPU_HOST_GPU_ROUTE3_ASFIXED=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rt106")
for i in 1 2; do run asfixed_$i small "${rf[@]}" || { echo "FAIL: step 106, run $i failed"; tail -5 "$work/asfixed_$i.err"; fails=1; }; done
for i in 1 2; do grep -q '^host_gpu_route3_asfixed: on=1 lib_free=1 probe=1 ' "$work/asfixed_$i.err" || { echo "FAIL: step 106, run $i: $(grep -m1 '^host_gpu_route3_asfixed' "$work/asfixed_$i.err")"; fails=1; }; done
grep -Eq '^host_gpu_route2: on=3 plan=(trial|choice|steady) .* record=1 runs=1 ' "$work/asfixed_2.err" || { echo "FAIL: step 106, second run: $(grep -m1 '^host_gpu_route2:' "$work/asfixed_2.err")"; fails=1; }
run asfixed_alone small VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ROUTE3_ASFIXED=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rt106a" || { echo "FAIL: step 106, ASFIXED alone failed"; fails=1; }
! grep -q '^host_gpu_route3_asfixed' "$work/asfixed_alone.err" "$work/route3_1.err" "$work/route3_2.err" || { echo "FAIL: step 106: the line without both switches"; fails=1; }
for t in asfixed_1 asfixed_2 asfixed_alone; do diff -q "$work/off_small.out" "$work/$t.out" > /dev/null || { echo "FAIL: $t changes the output of small"; fails=1; }; done
# 83. (round 28 part AA, patch 0083, docs/prefill120-r28.md) a program's device-to-host copy answered by the card, against the stand-in that keeps memory
#     and computes nothing, with card-first admission and pass-through (no write map: after a launch every chunk is the card's alone). `streakread`
#     copies its 4 MiB buffer back after each of 8 launches and once at the end: with VGPU_HOST_GPU_PREFILL120=1 those nine copies are the card's own
#     (36 MiB, none of it pulled into the simulator's memory), the 128-byte copies beside them go the old way (below the smallest size), and the
#     program prints the line it prints without the switch. With VGPU_HOST_GPU_PREFILL120_MIN=1 the small copies are the card's too. A card that
#     answers no read (STUB_DTOH_FAIL_AFTER=0) ends the program the way it ends without the switch (same exit code, same output). Without the switch there is no summary line.
pf=("${pt[@]}" VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_PASSTHRU_N=4 VGPU_HOST_GPU_LAUNCHPATH=0)   # (LAUNCHPATH, patch 0184, has the small copies answered by the card too: step 184)
pf_line() { grep -m1 '^host_gpu_prefill120:' "$work/$1.err"; }
pf_back() { sed -nE 's/^host_gpu: .* MiB went to the card, ([0-9.]+) MiB came back.*/\1/p' "$work/$1.err" | head -1; }
run pf_ref streakread "${pf[@]}" || { echo "FAIL: the streakread run for step 83 failed"; tail -5 "$work/pf_ref.err"; fails=1; }
run pf_on streakread "${pf[@]}" VGPU_HOST_GPU_PREFILL120=1 || { echo "FAIL: the streakread run with VGPU_HOST_GPU_PREFILL120=1 failed"; tail -5 "$work/pf_on.err"; fails=1; }
run pf_min1 streakread "${pf[@]}" VGPU_HOST_GPU_PREFILL120=1 VGPU_HOST_GPU_PREFILL120_MIN=1 || { echo "FAIL: the streakread run with VGPU_HOST_GPU_PREFILL120_MIN=1 failed"; tail -5 "$work/pf_min1.err"; fails=1; }
for t in pf_on pf_min1; do
  diff -q "$work/pf_ref.out" "$work/$t.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_PREFILL120 changes the output of streakread ($t): $(cat "$work/pf_ref.out") / $(cat "$work/$t.out")"; fails=1; }
done
grep -q '^bumps 8 to 8, \|^bumps 0 to 0, ' "$work/pf_on.out" || { echo "FAIL: step 83: streakread printed $(cat "$work/pf_on.out")"; fails=1; }
pf_line pf_on | grep -Eq '^host_gpu_prefill120: on=1 min=65536 direct=9 direct_mib=36\.0 largest=4194304 left_small=9 left_state=0 failed=0 ' || { echo "FAIL: step 83: the nine 4 MiB copies were not the card's: $(pf_line pf_on)"; fails=1; }
pf_line pf_min1 | grep -Eq '^host_gpu_prefill120: on=1 min=1 direct=1[0-8] .* left_small=0 .* failed=0 ' || { echo "FAIL: step 83, MIN=1: $(pf_line pf_min1)"; fails=1; }
awk -v a="$(pf_back pf_ref)" -v b="$(pf_back pf_on)" 'BEGIN { exit !(a >= 36 && b <= a - 36) }' || { echo "FAIL: step 83: $(pf_back pf_ref) MiB came back without the switch, $(pf_back pf_on) with it (36 MiB less expected)"; fails=1; }
! grep -q '^host_gpu_prefill120:' "$work/pf_ref.err" || { echo "FAIL: a host_gpu_prefill120 line without the switch"; fails=1; }
run pf_ref_fail streakread "${pf[@]}" STUB_DTOH_FAIL_AFTER=0; pf_rc_ref=$?
run pf_on_fail streakread "${pf[@]}" STUB_DTOH_FAIL_AFTER=0 VGPU_HOST_GPU_PREFILL120=1; pf_rc_on=$?
[[ $pf_rc_on == "$pf_rc_ref" ]] || { echo "FAIL: step 83: a card that answers no read ended the program with $pf_rc_ref without the switch and $pf_rc_on with it"; fails=1; }
diff -q "$work/pf_ref_fail.out" "$work/pf_on_fail.out" > /dev/null || { echo "FAIL: step 83: the failed-read runs print different lines"; fails=1; }
grep -q "reading the card's memory back failed" "$work/pf_on_fail.err" || { echo "FAIL: step 83: the failed read is not reported as the gate's pull reports it: $(tail -2 "$work/pf_on_fail.err")"; fails=1; }
# 86. (round 28 part AD, patch 0086, docs/ergocard-r28.md) host_gpu_r28_ergocard.cu (sm_120a: scale, mxfp4_gemv, bump, four times) on a simulated RTX PRO 6000
#     and a stand-in sm_120 card that keeps memory and computes nothing, with card-first admission (the wrapper's size policy and VGPU_HOST_GPU_ALL=1, as
#     step 65). Without the switch the four mxfp4_gemv launches stay in the simulator, kept by round 18's order switch (VGPU_HOST_GPU_FP4_ORDER=host,
#     the default), which no refusal counter saw before: the census line says order_fp4=4 and names the kernel. With VGPU_HOST_GPU_ERGOCARD=1 all
#     twelve launches reach the card (fp4_to_card=4). With the switch and no ALL it is not engaged (engaged=0, nothing changes). Needs nvcc 12.8+.
ec_yaml="$root/nvidia/profiles/rtx-pro-6000-server.yaml"
if (( nvv >= 128 )) && [[ -f "$ec_yaml" ]]; then
  "$nvcc_bin" -std=c++17 -cudart shared -w -Wno-deprecated-gpu-targets -gencode arch=compute_120a,code=sm_120a "$root/nvidia/tests/e2e/host_gpu_r28_ergocard.cu" -o "$work/ergocard" ||
    { echo "FAIL: host_gpu_r28_ergocard.cu does not compile for sm_120a"; fails=1; }
  ec=(VGPU_GPU=nvidia/rtx-pro-6000-server STUB_SM=120 STUB_MP=188 VGPU_HOST_GPU=turbo "${pol[@]}" STUB_CARD_OK=1 STUB_KEEP_MEMORY=1)
  ec_line() { grep -m1 '^host_gpu_ergocard:' "$work/$1.err"; }
  PROG=ergocard run ec_off x "${ec[@]}" VGPU_HOST_GPU_ALL=1 || { echo "FAIL: the ergocard run with VGPU_HOST_GPU_ALL=1 failed"; tail -5 "$work/ec_off.err"; fails=1; }
  PROG=ergocard run ec_on x "${ec[@]}" VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_ERGOCARD=1 || { echo "FAIL: the ergocard run with VGPU_HOST_GPU_ERGOCARD=1 failed"; tail -5 "$work/ec_on.err"; fails=1; }
  PROG=ergocard run ec_noall x "${ec[@]}" VGPU_HOST_GPU_ERGOCARD=1 || { echo "FAIL: the ergocard run with VGPU_HOST_GPU_ERGOCARD=1 and no ALL failed"; tail -5 "$work/ec_noall.err"; fails=1; }
  grep -q '^host_gpu: 8 launches ran on the card, 4 in the simulator ' "$work/ec_off.err" || { echo "FAIL: ergocard off: $(grep -m1 'launches ran' "$work/ec_off.err")"; fails=1; }
  ec_line ec_off | grep -Eq '^host_gpu_ergocard: on=0 engaged=0 sim=4 route=0 fast_keep=0 order_fp4=4 .* other=0 fp4_to_card=0 .*kernels: _Z10mxfp4_gemv[^ ]*:order_fp4=4' ||
    { echo "FAIL: ergocard off, the census: $(ec_line ec_off)"; fails=1; }
  grep -q '^host_gpu: 12 launches ran on the card, 0 in the simulator ' "$work/ec_on.err" || { echo "FAIL: ergocard on: $(grep -m1 'launches ran' "$work/ec_on.err"); $(ec_line ec_on)"; fails=1; }
  ec_line ec_on | grep -Eq '^host_gpu_ergocard: on=1 engaged=1 sim=0 .* fp4_to_card=4 ' || { echo "FAIL: ergocard on, the census: $(ec_line ec_on)"; fails=1; }
  ec_line ec_noall | grep -Eq '^host_gpu_ergocard: on=1 engaged=0 .* fp4_to_card=0 ' || { echo "FAIL: ergocard without ALL engaged: $(ec_line ec_noall)"; fails=1; }
  diff -q "$work/ec_off.out" "$work/ec_on.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_ERGOCARD changes the output against the stand-in: $(cat "$work/ec_off.out") / $(cat "$work/ec_on.out")"; fails=1; }
else
  echo "(step 86 skipped: nvcc $nvv has no sm_120a, or no profile rtx-pro-6000-server)"
fi
# 90. (round 28 fold, patch 0090, docs/fold-r28.md section 8) the switches that are on when not set (LAUNCHQ, PASSTHRU, LOAD, COLD, FUSION, PARSE_ONCE,
#     PARSE1, GRAPHSHAPE, LIBS2, SETTLE2, TORCHK, CALLABS; LEAN from round 29): with VGPU_HOST_GPU_DEFAULTS=1 and none of them set, `streak` under card-first admission enters pass-through as with
#     VGPU_HOST_GPU_PASSTHRU=1 and prints the line it prints with the old defaults; a switch that is set (PASSTHRU=0) is its value; with
#     VGPU_HOST_GPU_DEFAULTS=0 nothing of this patch runs. `small` under the size policy prints the mode-off output with the new defaults.
dflt_pt=(VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_ALL=1 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_INIT_MS=50 VGPU_HOST_GPU_PASSTHRU_N=4 VGPU_HOST_GPU_ROUTE_DIR="$work/rt90")
run d90_old streak "${dflt_pt[@]}" VGPU_HOST_GPU_DEFAULTS=0 || { echo "FAIL: step 90, the old defaults' streak run failed"; tail -5 "$work/d90_old.err"; fails=1; }
run d90_new streak "${dflt_pt[@]}" VGPU_HOST_GPU_DEFAULTS=1 || { echo "FAIL: step 90, the new defaults' streak run failed"; tail -5 "$work/d90_new.err"; fails=1; }
run d90_set streak "${dflt_pt[@]}" VGPU_HOST_GPU_DEFAULTS=1 VGPU_HOST_GPU_PASSTHRU=0 || { echo "FAIL: step 90, the streak run with PASSTHRU=0 failed"; tail -5 "$work/d90_set.err"; fails=1; }
for t in d90_new d90_set; do diff -q "$work/d90_old.out" "$work/$t.out" > /dev/null || { echo "FAIL: step 90: $t changes the output of streak: $(cat "$work/d90_old.out") / $(cat "$work/$t.out")"; fails=1; }; done
grep -Eq '^host_gpu_passthru: on=1 need=4 in_state=1 enters=1 ' "$work/d90_new.err" || { echo "FAIL: step 90: pass-through is not on by default: $(grep -m1 '^host_gpu_passthru' "$work/d90_new.err")"; fails=1; }
! grep -q '^host_gpu_passthru:' "$work/d90_old.err" || { echo "FAIL: step 90: pass-through ran with VGPU_HOST_GPU_DEFAULTS=0"; fails=1; }
! grep -q '^host_gpu_passthru:' "$work/d90_set.err" || { echo "FAIL: step 90: VGPU_HOST_GPU_PASSTHRU=0 did not turn the default off"; fails=1; }
run d90_small small VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_HOST_GPU_DEFAULTS=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rt90s" || { echo "FAIL: step 90, small with the new defaults failed"; tail -5 "$work/d90_small.err"; fails=1; }
diff -q "$work/off_small.out" "$work/d90_small.out" > /dev/null || { echo "FAIL: step 90: the new defaults change the output of small"; fails=1; }
# 93. (round 29 part C, patch 0093, docs/thin-r29.md) copies into memory the card holds, queued on the card, against the stand-in that keeps memory and
#     computes nothing, with card-first admission (after a launch every chunk is the card's alone). `thin` writes 4 KiB from the host and copies 64 KiB
#     within its buffer after each of 8 launches, then reads the buffer back: with VGPU_HOST_GPU_THIN=1 the 8 writes are cuMemcpyHtoDAsync and the 8
#     copies cuMemcpyDtoD, the gate pulls nothing for them (less comes back from the card than without the switch) and the program prints the line it prints without
#     the switch. A card that refuses the queued copy (STUB_HTOD_ASYNC_FAIL=1) leaves the writes to the old way, same output. No summary line without the switch.
th=("${pt[@]}")
th_line() { grep -m1 '^host_gpu_thin:' "$work/$1.err"; }
th_n() { grep -c "^$2\$" "$work/$1.log"; }
run th_ref thin "${th[@]}" || { echo "FAIL: the thin run for step 93 failed"; tail -5 "$work/th_ref.err"; fails=1; }
run th_on thin "${th[@]}" VGPU_HOST_GPU_THIN=1 || { echo "FAIL: the thin run with VGPU_HOST_GPU_THIN=1 failed"; tail -5 "$work/th_on.err"; fails=1; }
run th_fail thin "${th[@]}" VGPU_HOST_GPU_THIN=1 STUB_HTOD_ASYNC_FAIL=1 || { echo "FAIL: the thin run with a failing queued copy failed"; tail -5 "$work/th_fail.err"; fails=1; }
grep -q '^thin [0-9a-f]\{16\}$' "$work/th_ref.out" || { echo "FAIL: step 93: thin printed $(cat "$work/th_ref.out")"; fails=1; }
for t in th_on th_fail; do
  diff -q "$work/th_ref.out" "$work/$t.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_THIN changes the output of thin ($t): $(cat "$work/th_ref.out") / $(cat "$work/$t.out")"; fails=1; }
done
th_line th_on | grep -Eq '^host_gpu_thin: on=1 writes=8 write_mib=0\.03 copies=8 copy_mib=0\.50 .* failed=0 print_queued=0 left_pulled=0 pulled_back=[0-9]+( let_go=[0-9]+)?$' || { echo "FAIL: step 93: the copies were not queued on the card: $(th_line th_on)"; fails=1; }
[[ $(th_n th_on cuMemcpyHtoDAsync) == 8 ]] || { echo "FAIL: step 93: $(th_n th_on cuMemcpyHtoDAsync) queued host-to-device copies, 8 expected: $(calls th_on)"; fails=1; }
th_back() { sed -nE 's/^host_gpu: .* MiB went to the card, ([0-9.]+) MiB came back.*/\1/p' "$work/$1.err" | head -1; }
awk -v a="$(th_back th_ref)" -v b="$(th_back th_on)" 'BEGIN { exit !(a != "" && b != "" && b < a) }' || { echo "FAIL: step 93: as much came back from the card with the switch ($(th_back th_on) MiB) as without ($(th_back th_ref) MiB)"; fails=1; }
th_line th_fail | grep -Eq '^host_gpu_thin: on=1 writes=0 .* failed=8 print_queued=0 left_pulled=0 pulled_back=[0-9]+( let_go=[0-9]+)?$' || { echo "FAIL: step 93: the refused copies were not counted: $(th_line th_fail)"; fails=1; }
! grep -q '^host_gpu_thin:' "$work/th_ref.err" || { echo "FAIL: a host_gpu_thin line without the switch"; fails=1; }
# 94. (round 29 part D, patch 0094, docs/ergo2-r29.md) host_gpu_r29_ergo2.cu (sm_120a: a kernel writes Q, K and V, cuDNN's graph SDPA attends one query row
#     of 8 heads over 256 keys, a kernel folds O) on a simulated RTX PRO 6000 and the stand-in sm_120 card (keeps memory, computes nothing), card-first.
#     With VGPU_HOST_GPU_ERGO2=1 the shim hands the attention over with its device operands and the runtime takes it (host_gpu_ergo2: card=1, through
#     the round-29 kernels); without the switch the line says on=0 asked=0; with the switch and no ALL the runtime declines (declined_off) and the
#     output is the switch-off output. Needs nvcc 12.8+ and the cudnn-frontend headers (fetch_cudnn_frontend.sh).
e2fe=$(bash "$root/nvidia/tests/e2e/fetch_cudnn_frontend.sh" 2>/dev/null)
e2inc="${VGPU_BUILD_DIR:-$root/build}/cudnn_include"
if (( nvv >= 128 )) && [[ -f "$ec_yaml" && -n "$e2fe" && -d "$e2inc" ]]; then
  "$nvcc_bin" -std=c++17 -cudart shared -w -Wno-deprecated-gpu-targets -gencode arch=compute_120a,code=sm_120a -I"$e2inc" -I"$e2fe" "$root/nvidia/tests/e2e/host_gpu_r29_ergo2.cu" \
    -o "$work/ergo2" -ldl || { echo "FAIL: host_gpu_r29_ergo2.cu does not compile for sm_120a"; fails=1; }
  # (The frontend opens libcudart.so.12 before .13: on a machine with Ubuntu's CUDA 12 as well that is NVIDIA's own runtime, and the plan fails. Name the
  # shim's, as run_lib_check.sh does.)
  e2=(CUDNN_FRONTEND_CUDART_LIB_NAME="$(basename "${carts[0]}")" VGPU_GPU=nvidia/rtx-pro-6000-server STUB_SM=120 STUB_MP=188 VGPU_HOST_GPU=turbo "${pol[@]}" STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 VGPU_HOST_GPU_ROUTE_DIR=off)
  e2_line() { grep -m1 '^host_gpu_ergo2:' "$work/$1.err"; }
  PROG=ergo2 run e2_off x "${e2[@]}" VGPU_HOST_GPU_ALL=1 || { echo "FAIL: step 94, the run with VGPU_HOST_GPU_ALL=1 failed"; tail -5 "$work/e2_off.err"; tail -5 "$work/e2_off.out"; fails=1; }
  PROG=ergo2 run e2_on x "${e2[@]}" VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_ERGO2=1 || { echo "FAIL: step 94, the run with VGPU_HOST_GPU_ERGO2=1 failed"; tail -5 "$work/e2_on.err"; tail -5 "$work/e2_on.out"; fails=1; }
  PROG=ergo2 run e2_noall x "${e2[@]}" VGPU_HOST_GPU_ERGO2=1 || { echo "FAIL: step 94, the run with VGPU_HOST_GPU_ERGO2=1 and no ALL failed"; tail -5 "$work/e2_noall.err"; tail -5 "$work/e2_noall.out"; fails=1; }
  PROG=ergo2 run e2_plain x "${e2[@]}" || { echo "FAIL: step 94, the run without ALL or the switch failed"; tail -5 "$work/e2_plain.err"; tail -5 "$work/e2_plain.out"; fails=1; }
  e2_line e2_off | grep -Eq '^host_gpu_ergo2: on=0 asked=0 card=0 ' || { echo "FAIL: step 94, switch off: $(e2_line e2_off)"; fails=1; }
  e2_line e2_on | grep -Eq '^host_gpu_ergo2: on=1 asked=1 card=1 .* failed=0 ' || { echo "FAIL: step 94, switch on: $(e2_line e2_on)"; fails=1; }
  e2_line e2_noall | grep -Eq '^host_gpu_ergo2: on=1 asked=[0-9]+ card=0 ' || { echo "FAIL: step 94, switch on without ALL took it: $(e2_line e2_noall)"; fails=1; }
  diff -q "$work/e2_plain.out" "$work/e2_noall.out" > /dev/null || { echo "FAIL: step 94: the switch without ALL changes the output: $(cat "$work/e2_plain.out") / $(cat "$work/e2_noall.out")"; fails=1; }
else
  echo "(step 94 skipped: nvcc $nvv has no sm_120a, no profile rtx-pro-6000-server, or no cudnn-frontend headers)"
fi
# 101. (round 30 part B, patch 0101, docs/ollbig-r30.md) VGPU_HOST_GPU_LOADALL=1: with no record of the program (here VGPU_HOST_GPU_ROUTE_DIR=off,
#      where 0074 keeps none), every fatbin the program registers is prepared by a worker with the arguments the runtime gives at its start; the
#      launching thread takes every call's result, the driver gets the calls of the run without the switch, and the output is unchanged. Step 74's
#      run without a route directory (load_5) is the switch-off row: nothing ahead.
if [[ -x "$work/fit75p" ]]; then
  la=(STUB_SM=86 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 VGPU_HOST_GPU_ROUTE=card VGPU_HOST_GPU_ROUTE_DIR=off VGPU_HOST_GPU_LOAD=1)
  laline() { sed -n "s/^host_gpu_loadall:.* $2=\([0-9a-z.-]*\).*/\1/p" "$work/$1.err" | tail -1; }
  ldl() { sed -n "s/^host_gpu_load:.* $2=\([0-9a-z.-]*\).*/\1/p" "$work/$1.err" | tail -1; }
  PROG=fit75p run la_off tiny "${la[@]}" || { echo "FAIL: step 101, the run without VGPU_HOST_GPU_LOADALL failed"; tail -5 "$work/la_off.err"; fails=1; }
  PROG=fit75p run la_on tiny "${la[@]}" VGPU_HOST_GPU_LOADALL=1 VGPU_HOST_GPU_LOAD_WAIT=1 || { echo "FAIL: step 101, the VGPU_HOST_GPU_LOADALL=1 run failed"; tail -5 "$work/la_on.err"; fails=1; }
  PROG=fit75p run la_nowait tiny "${la[@]}" VGPU_HOST_GPU_LOADALL=1 || { echo "FAIL: step 101, the VGPU_HOST_GPU_LOADALL=1 run without the wait failed"; tail -5 "$work/la_nowait.err"; fails=1; }
  ! grep -q '^host_gpu_loadall:' "$work/la_off.err" || { echo "FAIL: step 101: a host_gpu_loadall line without the switch"; fails=1; }
  [[ "$(ldl la_off ahead)" == 0 && "$(ldl la_off ptxscans_ahead)" == 0 ]] || { echo "FAIL: step 101, switch off: $(grep '^host_gpu_load:' "$work/la_off.err")"; fails=1; }
  [[ "$(laline la_on record)" == 0 && "$(laline la_on offered)" -ge 1 && "$(laline la_on waiting)" == 0 ]] || { echo "FAIL: step 101: $(grep '^host_gpu_loadall' "$work/la_on.err")"; fails=1; }
  [[ "$(ldl la_on ahead)" -ge 1 && "$(ldl la_on prepared)" -ge 1 && "$(ldl la_on ptxscans)" == 1 && "$(ldl la_on ptxscans_ahead)" == 1 ]] || { echo "FAIL: step 101, nothing prepared ahead: $(grep '^host_gpu_load:' "$work/la_on.err")"; fails=1; }
  [[ "$(ldl la_on scans)" == "$(ldl la_on scans_ahead)" && "$(ldl la_on rewrites)" == "$(ldl la_on rewrites_ahead)" ]] || { echo "FAIL: step 101, a call was not the worker's (the runtime's arguments differ from the launching thread's): $(grep '^host_gpu_load:' "$work/la_on.err")"; fails=1; }
  for t in la_on la_nowait; do
    diff -q "$work/la_off.out" "$work/$t.out" > /dev/null || { echo "FAIL: step 101: VGPU_HOST_GPU_LOADALL changes the output of tiny ($t)"; fails=1; }
    [[ "$(calls $t)" == "$(calls la_off)" ]] || { echo "FAIL: step 101: VGPU_HOST_GPU_LOADALL changes the driver's calls ($t): $(calls $t) against $(calls la_off)"; fails=1; }
  done
fi
# 101b. (round 30 fold, docs/fold-r30.md) a fatbin with no PTX image is not offered to the workers (r30ollbig::fatbin_has_ptx on the entry headers): vars80
#      (SASS for sm_80 and sm_86 only) gives host_gpu_loadall offered=0 no_ptx>=1 and nothing ahead, and prints what it prints without the switch;
#      fit75p (PTX only) gives no_ptx=0.
if [[ -x "$work/vars80" && -x "$work/fit75p" ]]; then
  [[ "$(laline la_on no_ptx)" == 0 ]] || { echo "FAIL: step 101b: a PTX fatbin counted as no_ptx: $(grep '^host_gpu_loadall' "$work/la_on.err")"; tk13_fail; }
  PROG=vars80 run la_sass_off vars "${la[@]}" || { echo "FAIL: step 101b, vars80 without VGPU_HOST_GPU_LOADALL failed"; tail -5 "$work/la_sass_off.err"; fails=1; }
  PROG=vars80 run la_sass vars "${la[@]}" VGPU_HOST_GPU_LOADALL=1 VGPU_HOST_GPU_LOAD_WAIT=1 || { echo "FAIL: step 101b, vars80 with VGPU_HOST_GPU_LOADALL=1 failed"; tail -5 "$work/la_sass.err"; fails=1; }
  [[ "$(laline la_sass offered)" == 0 && "$(laline la_sass no_ptx)" -ge 1 && "$(ldl la_sass ahead)" == 0 ]] || { echo "FAIL: step 101b: a SASS-only fatbin was offered: $(grep '^host_gpu_load' "$work/la_sass.err" | tr '\n' ' ')"; fails=1; }
  diff -q "$work/la_sass_off.out" "$work/la_sass.out" > /dev/null || { echo "FAIL: step 101b: VGPU_HOST_GPU_LOADALL changes the output of vars80"; fails=1; }
fi
# 104. (round 30 part E, patch 0104, docs/load-r30.md) a weight load (`wload`: two large host-to-device copies, one that leaves pieces of its first and last
#      chunks unwritten), against the stand-in that keeps memory and computes nothing, every kernel on the card. With VGPU_HOST_GPU_WLOAD=1 both copies go
#      straight to the card (host_gpu_wload: direct=2, the pieces at the ends into the simulator's memory) and the program prints what it prints without the
#      switch, whether it reads the buffers back before any launch (`wloadread`: the gate pulls the card's chunks) or after two. With =par and no card copy yet,
#      the 8 MiB copy is written by two threads (the 6 MiB one is under two 4 MiB slices and stays whole); the same output. No summary line without the switch.
wl=("${pt[@]}" VGPU_MEMO=0 VGPU_HOST_GPU_ROUTE_DIR=off)
wl_line() { grep -m1 '^host_gpu_wload:' "$work/$1.err"; }
for m in wload wloadread; do
  run "wl_ref_$m" $m "${wl[@]}" || { echo "FAIL: step 104, $m without the switch failed"; tail -5 "$work/wl_ref_$m.err"; fails=1; }
  run "wl_on_$m" $m "${wl[@]}" VGPU_HOST_GPU_WLOAD=1 || { echo "FAIL: step 104, $m with VGPU_HOST_GPU_WLOAD=1 failed"; tail -5 "$work/wl_on_$m.err"; fails=1; }
  grep -q '^wload [0-9a-f]\{16\} [0-9a-f]\{16\}$' "$work/wl_ref_$m.out" || { echo "FAIL: step 104: $m printed $(cat "$work/wl_ref_$m.out")"; fails=1; }
  diff -q "$work/wl_ref_$m.out" "$work/wl_on_$m.out" > /dev/null || { echo "FAIL: step 104: VGPU_HOST_GPU_WLOAD=1 changes the output of $m: $(cat "$work/wl_ref_$m.out") / $(cat "$work/wl_on_$m.out")"; fails=1; }
  wl_line "wl_on_$m" | grep -Eq '^host_gpu_wload: direct_on=1 par_on=1 threads=[0-9]+ direct=2 direct_mib=13\.9 edge_mib=0\.1 .* failed=0 ' || { echo "FAIL: step 104: $m: the copies did not go to the card: $(wl_line "wl_on_$m")"; fails=1; }
  ! grep -q '^host_gpu_wload:' "$work/wl_ref_$m.err" || { echo "FAIL: step 104: a host_gpu_wload line without the switch"; fails=1; }
done
run wl_par wload VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_MEMO=0 VGPU_HOST_GPU_ROUTE_DIR=off VGPU_HOST_GPU_WLOAD=par || { echo "FAIL: step 104, wload with =par failed"; tail -5 "$work/wl_par.err"; fails=1; }
run wl_parref wload VGPU_HOST_GPU=turbo "${pol[@]}" VGPU_MEMO=0 VGPU_HOST_GPU_ROUTE_DIR=off || { echo "FAIL: step 104, wload (the =par reference) failed"; tail -5 "$work/wl_parref.err"; fails=1; }
diff -q "$work/wl_parref.out" "$work/wl_par.out" > /dev/null || { echo "FAIL: step 104: =par changes the output of wload: $(cat "$work/wl_parref.out") / $(cat "$work/wl_par.out")"; fails=1; }
wl_line wl_par | grep -Eq '^host_gpu_wload: direct_on=0 par_on=1 .* direct=0 .* par=1 par_mib=8\.0 ' || { echo "FAIL: step 104: =par did not split the copies: $(wl_line wl_par)"; fails=1; }
# 104b. (round 30 fold, docs/fold-r30.md) VGPU_HOST_GPU_WLOAD unset under the 0090 defaults (VGPU_HOST_GPU_DEFAULTS=1) with VGPU_HOST_GPU_ALL=1: on
#       (kR29DefaultWith), both copies to the card, the same output; VGPU_HOST_GPU_WLOAD=0 there: no summary line.
run wl_dflt wload "${wl[@]}" VGPU_HOST_GPU_DEFAULTS=1 || { echo "FAIL: step 104b, wload under the defaults failed"; tail -5 "$work/wl_dflt.err"; fails=1; }
diff -q "$work/wl_ref_wload.out" "$work/wl_dflt.out" > /dev/null || { echo "FAIL: step 104b: the defaults change the output of wload: $(cat "$work/wl_dflt.out")"; fails=1; }
wl_line wl_dflt | grep -Eq '^host_gpu_wload: direct_on=1 par_on=1 threads=[0-9]+ direct=2 ' || { echo "FAIL: step 104b: WLOAD not on with ALL under the defaults: $(wl_line wl_dflt)"; fails=1; }
run wl_dflt0 wload "${wl[@]}" VGPU_HOST_GPU_DEFAULTS=1 VGPU_HOST_GPU_WLOAD=0 || { echo "FAIL: step 104b, wload with WLOAD=0 failed"; tail -5 "$work/wl_dflt0.err"; fails=1; }
! grep -q '^host_gpu_wload:' "$work/wl_dflt0.err" || { echo "FAIL: step 104b: a host_gpu_wload line with VGPU_HOST_GPU_WLOAD=0"; fails=1; }
# 129. (round 34 part B, patch 0129, docs/coldlock-r34.md) patch 0075's COLD worker gives the driver a kernel's PTX without the runtime's lock `mu`.
#      With the default wait (VGPU_HOST_GPU_COLD_WAIT=1) the launch that asked for the compile waits for it inside try_launch, with mu held, so no card
#      call of the program runs beside a compile: `coldpair` (tiny twice, the atomic's kernel: a second compile, tiny twice) under the 0090
#      defaults, the stand-in's compile 400 ms, has two compiles, both waited for, and no call logged as "during_ptx_load". With COLD_WAIT=0
#      COLD_HOLD=0 (the overlap 0075 allows when asked; =auto waits here, as the card holds the program's memory) the second compile runs while tiny,
#      compiled by then, goes on to the card: the stand-in logs it, which shows the check sees an overlap when there is one. (round 36 part K, patch
#      0160, docs/stubflake-r36.md) Both sides wait for each other's event, not for a time: the program launches tiny again once the second compile has
#      begun (FIT_WAIT_LOG), and that compile ends once a launch has come (STUB_PTX_HOLD=2). A launch that waited for the compile leaves
#      "ptx_hold_end expired" and fails here.
if [[ -x "$work/fit75p" ]]; then
  cl=(STUB_SM=86 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_ROUTE_DIR=off STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_PTX_LOAD_MS=400)
  clline() { sed -n "s/^host_gpu_cold:.* $2=\([0-9a-z.-]*\).*/\1/p" "$work/$1.err" | tail -1; }
  PROG=fit75p run cl_dflt coldpair "${cl[@]}" VGPU_HOST_GPU_DEFAULTS=1 || { echo "FAIL: step 129, coldpair under the defaults failed"; tail -5 "$work/cl_dflt.err"; fails=1; }
  [[ "$(clline cl_dflt on)" == 1 && "$(clline cl_dflt compiles)" == 2 && "$(clline cl_dflt waited_launches)" == 2 && "$(clline cl_dflt kept_launches)" == 0 ]] || { echo "FAIL: step 129: the defaults did not compile and wait twice: $(grep '^host_gpu_cold:' "$work/cl_dflt.err")"; fails=1; }
  ! grep -q '^during_ptx_load ' "$work/cl_dflt.log" || { echo "FAIL: step 129: a card call ran beside a compile under the defaults: $(grep '^during_ptx_load ' "$work/cl_dflt.log" | sort | uniq -c | tr -s ' ' | tr '\n' ';')"; fails=1; }
  PROG=fit75p run cl_w0 coldpair "${cl[@]}" VGPU_HOST_GPU_DEFAULTS=1 VGPU_HOST_GPU_COLD_WAIT=0 VGPU_HOST_GPU_COLD_HOLD=0 STUB_PTX_HOLD=2 FIT_WAIT_LOG="$work/cl_w0.log" || { echo "FAIL: step 129, coldpair with COLD_WAIT=0 failed"; tail -5 "$work/cl_w0.err"; fails=1; }
  grep -q '^during_ptx_load cuLaunchKernel$' "$work/cl_w0.log" || { echo "FAIL: step 129: with COLD_WAIT=0 COLD_HOLD=0 no launch was seen beside the second compile: $(calls cl_w0)"; fails=1; }
fi
# 205. (round 37 part K, patch 0205, docs/helpkeep-r37.md) run 2 of a program is planned on the card from its start: MEMTRACK, which VGPU_HOST_GPU_CARDHELP turns on with that plan, is still
#      on after its own setup (its summary line is there). Not in run 1, whose plan is no card's, and not where the user set the variable.
if [[ -n "${hh+x}" ]]; then
  kk=("${hh[@]}" "${pol[@]}" STUB_INIT_MS=0 VGPU_HOST_GPU_DEFAULTS=1 VGPU_MEMO=0)
  for v in "kk VGPU_K=1" "ku VGPU_HOST_GPU_MEMTRACK=0"; do read -r kt ke <<< "$v"
    PROG=fit run ${kt}_1 tiny "${kk[@]}" VGPU_HOST_GPU_ROUTE_DIR="$work/rt205$kt" && PROG=fit run ${kt}_2 tiny "${kk[@]}" VGPU_HOST_GPU_ROUTE_DIR="$work/rt205$kt" "$ke" || { echo "FAIL: step 205: the $kt runs failed"; fails=1; }
    grep -q '^host_gpu_route2: on=3 plan=[a-z]* policy=card ' "$work/${kt}_2.err" && grep -q '^host_gpu_cardhelp: ' "$work/${kt}_2.err" || { echo "FAIL: step 205: ${kt}_2 was not planned on the card: $(grep -m1 '^host_gpu_route2:' "$work/${kt}_2.err")"; fails=1; }
  done
  grep -q '^host_gpu_cardhelp: .* memtrack=1 memtrack_user=1' "$work/kk_2.err" && grep -q '^host_gpu_memtrack: ' "$work/kk_2.err" || { echo "FAIL: step 205: a run planned on the card has no MEMTRACK: $(grep -E '^host_gpu_(cardhelp|memtrack):' "$work/kk_2.err")"; fails=1; }
  ! grep -q '^host_gpu_memtrack: ' "$work/kk_1.err" "$work/ku_2.err" || { echo "FAIL: step 205: MEMTRACK in the first run, or although the user turned it off"; fails=1; }
  # ... and a steady run on the card (its record edited: the card settled on, nothing priced), which no reference bounds, is ended by its copies back: here by the first ones, with the
  #      bound set to nothing; by none with the bound off, nor with the bound as it is.
  #      (The stand-in's launches compute nothing, so only the two runs that stay on it are compared.)
  cb=("${kk[@]}" STUB_KEEP_MEMORY=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rtcb")
  run cb_ref streakread "${cb[@]}" || { echo "FAIL: step 205: the streakread first run failed"; fails=1; }
  for f in "$work"/rtcb/*.route3; do awk '$1=="P"||$1=="Q"{next} $1=="R"{$4=1;$5=-1} $1=="X"{$3=1;$4=0.001;$5=16;$6=1;$7=0;$8=0;$9=0;$10=0;$11=0;$12=0;NF=12} {print}' "$f" > "$work/cb.rec"; done
  for v in "end 1e-9 0" "none 0 0" "dflt 1 2"; do set -- $v
    rm -rf "$work/rtcb"/*; cp "$work/cb.rec" "$f"
    run cb_$1 streakread "${cb[@]}" VGPU_HOST_GPU_ROUTE3_CARDBACK=$2 VGPU_HOST_GPU_ROUTE3_CARDBACK_FLOOR_S=$3 || { echo "FAIL: step 205: the cb_$1 run failed"; fails=1; }
    grep -q '^host_gpu_route2: on=3 plan=steady policy=card ' "$work/cb_$1.err" || { echo "FAIL: step 205: cb_$1 was not a steady card run: $(grep -m1 '^host_gpu_route2:' "$work/cb_$1.err")"; fails=1; }
  done
  grep -q '^host_gpu_cardback: left the card ' "$work/cb_end.err" || { echo "FAIL: step 205: copies back past the bound did not end the steady card run: $(grep -E '^host_gpu_(route2|copyov):' "$work/cb_end.err")"; fails=1; }
  diff -q "$work/cb_none.out" "$work/cb_dflt.out" > /dev/null || { echo "FAIL: step 205: the bound changes the output of a run it does not end"; fails=1; }
  ! grep -q '^host_gpu_cardback: ' "$work/cb_none.err" "$work/cb_dflt.err" || { echo "FAIL: step 205: the run left the card without its bound"; fails=1; }
  # ... and a card trial that ends early (its reference edited to nothing) takes MEMTRACK off with the card policy: the rest of the run is in the simulator and on the card by turns, and
  #      every launch of `bump` there would leave the card's chunks where they are and take them back (a flip each). The same trial that is not ended has them all.
  tr=("${kk[@]}" STUB_KEEP_MEMORY=1 VGPU_HOST_GPU_SIM_NAMES=bump VGPU_HOST_GPU_ROUTE_DIR="$work/rttr")
  run tr_ref streak "${tr[@]}" || { echo "FAIL: step 205: the streak first run failed"; fails=1; }
  for f in "$work"/rttr/*.route3; do awk '$1=="P"||$1=="Q"{next} $1=="R"{$4=-1;$5=-1} $1=="X"{$3=0.001;$4=0.0001;$5=16;$6=0;$7=1;$8=0;$9=0;$10=0;$11=0;$12=0;NF=12} {print}' "$f" > "$work/tr.rec"; done
  for v in "end 0" "stay 1000"; do set -- $v
    rm -rf "$work/rttr"/*; cp "$work/tr.rec" "$f"
    run tr_$1 streak "${tr[@]}" VGPU_HOST_GPU_ROUTE2_TRIAL_ONETIME=0 VGPU_HOST_GPU_ROUTE2_TRIAL_HARD=0 VGPU_HOST_GPU_ROUTE2_TRIAL_SHARE=0 VGPU_HOST_GPU_ROUTE2_TRIAL_FLOOR_S=$2 || { echo "FAIL: step 205: the tr_$1 run failed"; fails=1; }
    diff -q "$work/tr_ref.out" "$work/tr_$1.out" > /dev/null || { echo "FAIL: step 205: tr_$1 changes the output of streak"; fails=1; }
  done
  flips() { sed -n 's/^host_gpu_memtrack: .* flips=\([0-9]*\) .*/\1/p' "$work/$1.err"; }
  grep -q '^host_gpu_route2: on=3 plan=trial policy=card .* ended=1 end_unit=1 ' "$work/tr_end.err" && grep -q '^host_gpu_route2: on=3 plan=trial policy=card .* ended=0 ' "$work/tr_stay.err" || { echo "FAIL: step 205: not one ended card trial and one whole: $(grep -h '^host_gpu_route2:' "$work/tr_end.err" "$work/tr_stay.err")"; fails=1; }
  f0=$(flips tr_end); f1=$(flips tr_stay)
  (( ${f1:-0} >= 8 )) || { echo "note: step 205: no lazy pulls here (flips=${f1:-none}), the ended trial's flips say nothing"; }
  (( ${f0:-0} <= 1 )) || { echo "FAIL: step 205: a card trial that ended at its first unit left MEMTRACK on for the rest of the run: $f0 flips"; fails=1; }
fi
# 141. (round 34 part U, patch 0141, docs/copyoverlap-r34.md) VGPU_HOST_GPU_PULLPIPE / VGPU_HOST_GPU_PUSHFILL against the stand-in that keeps memory and
#      computes nothing, with pinned memory (STUB_PINNED=1): `copyov` pushes four buffers the kernel never touches (written, cudaMemset 0x5A, untouched,
#      half written) and reads them back after one launch on the card. Every run prints what the simulator alone prints. With both switches the
#      uniform chunks are set on the card (fill_mib = 6 + 4 + 4.9 MiB: b, c and the unwritten whole chunks of d; nothing refused) and the reads come
#      back through the pinned buffers (piped_mib > 0); without them no host_gpu_copyov line. Both are 0090 defaults: VGPU_HOST_GPU_DEFAULTS=1 with
#      neither set does the same. A queued copy back that fails (STUB_DTOH_ASYNC_FAIL=1) ends
#      the program as a refused synchronous one does without the switch (STUB_DTOH_FAIL_AFTER=0): the same exit code, the same output, the gate's message.
co=("${pt[@]}" VGPU_MEMO=0 VGPU_HOST_GPU_ROUTE_DIR=off STUB_PINNED=1)
coline() { grep -m1 '^host_gpu_copyov:' "$work/$1.err"; }
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" copyov > "$work/co_sim.out" 2> "$work/co_sim.err" || { echo "FAIL: step 141, copyov in the simulator failed"; fails=1; }
grep -q '^copyov [0-9a-f]\{16\} [0-9a-f]\{16\} [0-9a-f]\{16\} [0-9a-f]\{16\}$' "$work/co_sim.out" || { echo "FAIL: step 141: copyov printed $(cat "$work/co_sim.out")"; fails=1; }
run co_ref copyov "${co[@]}" || { echo "FAIL: step 141, copyov without the switches failed"; tail -5 "$work/co_ref.err"; fails=1; }
run co_on copyov "${co[@]}" VGPU_HOST_GPU_PULLPIPE=1 VGPU_HOST_GPU_PUSHFILL=1 || { echo "FAIL: step 141, copyov with the switches failed"; tail -5 "$work/co_on.err"; fails=1; }
for t in co_ref co_on; do
  diff -q "$work/co_sim.out" "$work/$t.out" > /dev/null || { echo "FAIL: step 141: $t printed $(cat "$work/$t.out") against the simulator's $(cat "$work/co_sim.out")"; fails=1; }
done
grep -Eq '^host_gpu: [1-9][0-9]* launches ran on the card' "$work/co_on.err" || { echo "FAIL: step 141: no launch on the card: $(grep -m1 'launches ran' "$work/co_on.err")"; fails=1; }
! grep -q '^host_gpu_copyov:' "$work/co_ref.err" || { echo "FAIL: step 141: a host_gpu_copyov line without the switches"; fails=1; }
coline co_on | grep -Eq '^host_gpu_copyov: pullpipe=1 pushfill=1 pulls=[1-9][0-9]* .* piped_mib=[1-9][0-9.]* .* fill_mib=14\.9 .* view_refused=0$' || { echo "FAIL: step 141: $(coline co_on)"; fails=1; }
run co_dflt copyov "${co[@]}" VGPU_HOST_GPU_DEFAULTS=1 || { echo "FAIL: step 141, copyov under the 0090 defaults failed"; tail -5 "$work/co_dflt.err"; fails=1; }
diff -q "$work/co_sim.out" "$work/co_dflt.out" > /dev/null || { echo "FAIL: step 141: under the defaults copyov printed $(cat "$work/co_dflt.out")"; fails=1; }
coline co_dflt | grep -Eq '^host_gpu_copyov: pullpipe=1 pushfill=1 .* piped_mib=[1-9][0-9.]* .* fill_mib=14\.9 ' || { echo "FAIL: step 141: the 0090 defaults do not turn both on: $(coline co_dflt)"; fails=1; }
run co_fail_ref copyov "${co[@]}" STUB_DTOH_FAIL_AFTER=0; co_rc_ref=$?
run co_fail copyov "${co[@]}" VGPU_HOST_GPU_PULLPIPE=1 STUB_DTOH_ASYNC_FAIL=1; co_rc=$?
[[ $co_rc == "$co_rc_ref" ]] || { echo "FAIL: step 141: a card that answers no read ended the program with $co_rc_ref without the switch and $co_rc with PULLPIPE"; fails=1; }
diff -q "$work/co_fail_ref.out" "$work/co_fail.out" > /dev/null || { echo "FAIL: step 141: the failed-read runs print different lines: $(cat "$work/co_fail_ref.out") / $(cat "$work/co_fail.out")"; fails=1; }
grep -q "reading the card's memory back failed" "$work/co_fail.err" || { echo "FAIL: step 141: the failed copy back gave: $(tail -2 "$work/co_fail.err")"; fails=1; }
# 198. (round 37 part C, patch 0198, docs/settle-r37.md) a run the router planned on the CPU never starts the driver, by the router's choice: the program's history takes it for a short
#      program only by its own work. Runs 1 to 3 are the router's own cold run, card trial and cpu trial; the history is given from run 3 on. fl: a bound for a tiny program (half of
#      VGPU_HOST_GPU_START_COST) that `tiny` exceeds: nothing is noted and run 4 is not held. fs: the usual bound: run 3 leaves a candidate, and run 4 is held and leaves tiny.
#      (STUB_INIT_MS=0: a driver start longer than the program's launches gives the card's record a score below 0, which the table's reader refuses.)
if [[ -n "${hh+x}" ]]; then
  for w in "fl 0.0000002 unknown 0" "fs 0.25 candidate 1"; do read -r ft fc fv fe <<< "$w"
    fu=("${hh[@]}" "${pol[@]}" STUB_INIT_MS=0 VGPU_HOST_GPU_DEFAULTS=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rt198$ft" VGPU_MEMO=0 VGPU_HOST_GPU_START_COST=$fc)
    for n in 1 2 3 4; do
      fh=(); (( n < 3 )) || fh=(VGPU_HOST_GPU_HISTORY="$work/hist198$ft")
      PROG=fit run ${ft}_$n tiny "${fu[@]}" "${fh[@]}" || { echo "FAIL: step 198, run $n of $ft failed"; tail -5 "$work/${ft}_$n.err"; fails=1; }
    done
    grep -q '^host_gpu_route2: on=3 plan=trial policy=cpu .* ended=0 ' "$work/${ft}_3.err" || { echo "FAIL: step 198, $ft: the third run was not a whole one planned on the CPU: $(grep -m1 '^host_gpu_route2:' "$work/${ft}_3.err")"; fails=1; }
    [[ ! -s "$work/${ft}_3.log" && "$(hline ${ft}_3)" == before=none\ after=$fv\ held=0* ]] || { echo "FAIL: step 198, $ft: a run planned on the CPU left: $(hline ${ft}_3); $(calls ${ft}_3)"; fails=1; }
    [[ "$(hline ${ft}_4)" == before=$fv\ *held=$fe* ]] || { echo "FAIL: step 198, $ft: the run after a run planned on the CPU: $(hline ${ft}_4)"; fails=1; }
  done
fi
# 236. (round 38 part U, patch 0236, docs/trial-r38.md) VGPU_HOST_GPU_HISTROUTE: step 198's fs with the switch on. Run 3, planned on the CPU, leaves a candidate as there; run 4 is planned on
#      the card and gives the hold up: it is not held, it runs on the card, and it prints what run 2, the router's trial of the card without a history, prints
#      (the stand-in card computes nothing). Run 4 reads the route record run 1 left, at the same path, so that its plan is run 2's and not a matter of a few
#      milliseconds.
if [[ -n "${hh+x}" ]]; then
  hr=("${hh[@]}" "${pol[@]}" STUB_INIT_MS=0 VGPU_HOST_GPU_DEFAULTS=1 VGPU_HOST_GPU_ROUTE_DIR="$work/rt236" VGPU_MEMO=0 VGPU_HOST_GPU_START_COST=0.25 VGPU_HOST_GPU_HISTROUTE=1)
  for n in 1 2 3 4; do
    fh=(); (( n < 3 )) || fh=(VGPU_HOST_GPU_HISTORY="$work/hist236")
    (( n != 4 )) || { rm -rf "$work/rt236"; cp -r "$work/rt236.1" "$work/rt236"; }
    PROG=fit run hr_$n tiny "${hr[@]}" "${fh[@]}" || { echo "FAIL: step 236, run $n failed"; tail -5 "$work/hr_$n.err"; fails=1; }
    (( n != 1 )) || cp -r "$work/rt236" "$work/rt236.1"
  done
  [[ ! -s "$work/hr_3.log" && "$(hline hr_3)" == before=none\ after=candidate\ held=0* ]] || { echo "FAIL: step 236: a run planned on the CPU left: $(hline hr_3); $(calls hr_3)"; fails=1; }
  grep -q '^host_gpu_route2: on=3 plan=[a-z]* policy=card ' "$work/hr_4.err" || { echo "FAIL: step 236: the fourth run was not planned on the card: $(grep -m1 '^host_gpu_route2:' "$work/hr_4.err")"; fails=1; }
  [[ -s "$work/hr_4.log" && "$(hline hr_4)" == before=candidate\ *held=0*kept_launches=0* ]] || { echo "FAIL: step 236: the router's run on the card after a run planned on the CPU: $(hline hr_4); $(calls hr_4)"; fails=1; }
  grep -q '^host_gpu_histroute: on=1 before=candidate gave_up=1 held=0$' "$work/hr_4.err" || { echo "FAIL: step 236: $(grep -m1 '^host_gpu_histroute:' "$work/hr_4.err")"; fails=1; }
  diff -q "$work/hr_2.out" "$work/hr_4.out" > /dev/null || { echo "FAIL: step 236: the run on the card printed $(cat "$work/hr_4.out"), run 2 $(cat "$work/hr_2.out")"; fails=1; }
fi
# 184. (round 36 part U7, patch 0184, docs/launchpath-r36.md) VGPU_HOST_GPU_LAUNCHPATH=1 under the new defaults, with pass-through from the 4th launch: the same lines, the same 16
#      launches on the card, some of them by a launch site, and in `streakread` the 128-byte copies answered by the card. Without the switch there is no summary line.
lp=("${dflt_pt[@]}" VGPU_HOST_GPU_DEFAULTS=1 VGPU_HOST_GPU_PASSTHRU_N=4 VGPU_HOST_GPU_LAUNCHPATH=0)   # (the new defaults: a site needs VGPU_HOST_GPU_LAUNCHCOST, which is one of them)
lp_line() { grep -m1 '^host_gpu_launchpath:' "$work/$1.err"; }
for arg in streak streakread; do
  run "lp_off_$arg" $arg "${lp[@]}" || { echo "FAIL: step 184: the $arg run without the switch failed"; tail -5 "$work/lp_off_$arg.err"; fails=1; }
  run "lp_on_$arg" $arg "${lp[@]}" VGPU_HOST_GPU_LAUNCHPATH=1 || { echo "FAIL: step 184: the $arg run with VGPU_HOST_GPU_LAUNCHPATH=1 failed"; tail -5 "$work/lp_on_$arg.err"; fails=1; }
  diff -q "$work/lp_off_$arg.out" "$work/lp_on_$arg.out" > /dev/null || { echo "FAIL: step 184: VGPU_HOST_GPU_LAUNCHPATH changes the output of $arg: $(cat "$work/lp_off_$arg.out") / $(cat "$work/lp_on_$arg.out")"; fails=1; }
  [[ "$(grep -c '^cuLaunchKernel$' "$work/lp_off_$arg.log")" == 16 && "$(grep -c '^cuLaunchKernel$' "$work/lp_on_$arg.log")" == 16 ]] || { echo "FAIL: step 184, $arg: the card was not given 16 launches both ways: $(calls lp_off_$arg) / $(calls lp_on_$arg)"; fails=1; }
  lp_line "lp_on_$arg" | grep -Eq ' sent=[1-9]' || { echo "FAIL: step 184, $arg: no launch went by a site: $(lp_line "lp_on_$arg")"; fails=1; }
  ! grep -q '^host_gpu_launchpath:' "$work/lp_off_$arg.err" || { echo "FAIL: step 184: a host_gpu_launchpath line without the switch"; fails=1; }
done
# (round 37 part A, docs/launchpath-a10g-r37.md: the switch is in the default list: nothing set sends by the sites too, VGPU_HOST_GPU_DEFAULTS=0 does not)
run lp_dflt streak "${dflt_pt[@]}" VGPU_HOST_GPU_DEFAULTS=1 || { echo "FAIL: step 184: the streak run with the defaults failed"; tail -5 "$work/lp_dflt.err"; fails=1; }
lp_line lp_dflt | grep -Eq ' sent=[1-9]' || { echo "FAIL: step 184: the launch sites are not on by default: $(lp_line lp_dflt)"; fails=1; }
diff -q "$work/lp_off_streak.out" "$work/lp_dflt.out" > /dev/null || { echo "FAIL: step 184: the defaults change the output of streak"; fails=1; }
[ -n "${VGPU_HOST_GPU_LAUNCHPATH:-}" ] || ! grep -q '^host_gpu_launchpath:' "$work/d90_old.err" || { echo "FAIL: step 184: launch sites with VGPU_HOST_GPU_DEFAULTS=0"; fails=1; }   # (a switch the caller exports is its value)
lp_line lp_on_streakread | grep -Eq ' reads=[1-9]' || { echo "FAIL: step 184: no small copy was answered by the card: $(lp_line lp_on_streakread)"; fails=1; }
(( fails == 0 )) && { echo "PASS: first launch $first ms against a driver start of $init_ms ms; driver calls in the big run: $(calls on_big); many launches of ${many_us:-?} us started the driver after ${many_at:-?} of them"; exit 0; }
exit 1
