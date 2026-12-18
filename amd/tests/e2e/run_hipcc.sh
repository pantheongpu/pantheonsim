#!/usr/bin/env bash
# A program built by hipcc, run unmodified on a simulated AMD GPU.
#
# The executable carries its device code inside itself and reaches the
# runtime the way hipcc arranges: it registers the code before main, launches
# kernels with the chevron syntax, and reads the device through the real HIP
# headers' structures. It was built by amd/tests/hipcc/build.sh, which needs
# ROCm; running it needs only VirtualGPU's libamdhip64.
set -uo pipefail
build="${VGPU_BUILD_DIR:-build}"
root="$(cd "$(dirname "$0")/../../.." && pwd)"
shim="$build/shim"
exe="$root/amd/tests/hipcc/chevron.gfx942"
[[ -e "$shim/libamdhip64.so.7" ]] || { echo "SKIP: no HIP shim in $shim"; exit 0; }
fail=0
expect() {  # expect <name> <expected> <actual>
  if [[ "$3" == "$2" ]]; then echo "ok    $1"; else
    echo "FAIL  $1"; echo "      expected: $2"; echo "      actual:   $3"; fail=1; fi
}

# The executable has to be the one in the repository: a fixture only present
# where it was built passes here and fails for everyone who clones.
if git -C "$root" rev-parse --git-dir >/dev/null 2>&1; then
  expect "the hipcc-built executable is in the repository" "yes" \
    "$(git -C "$root" ls-files --error-unmatch amd/tests/hipcc/chevron.gfx942 >/dev/null 2>&1 && echo yes || echo no)"
fi

# A sanitizer-instrumented shim needs its runtime loaded before anything else,
# and this program was built long before, without it -- so the runtime the
# shim was linked against is preloaded, by the exact name the shim asks for.
preload=""
if command -v objdump >/dev/null; then
  preload=$(objdump -p "$shim/libamdhip64.so.7" 2>/dev/null | awk '/NEEDED/ && /lib(asan|tsan)\.so/ {print $2}')
fi
export LD_PRELOAD="$preload"

# The shim is loaded under the name ROCm 7 gives the library, and the program
# binds each call to the version the real library defines it with.
need=$(readelf -d "$exe" | sed -n 's/.*Shared library: \[\(libamdhip64[^]]*\)\].*/\1/p')
expect "the program asks for the ROCm 7 library" "libamdhip64.so.7" "$need"

out=$(VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=2 LD_LIBRARY_PATH="$shim" "$exe" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "it runs to the end" "0" "$status"
expect "it reads the device through the real headers' layout, named as HIP names it" \
  "device AMD Instinct MI300X gfx942:sramecc+:xnack- warp 64 CUs 304 threads/CU 2048 L2 4194304" \
  "$(grep -o '^device .*' <<< "$out")"
expect "a chevron launch computes every element" "chevron launch wrong 0 of 3000" \
  "$(grep -o 'chevron launch wrong .*' <<< "$out")"
expect "a capture runs nothing and each replay runs the launch once" "graph captured 0 replayed 6" \
  "$(grep -o 'graph captured .*' <<< "$out")"
expect "a peer is reachable, once, and a copy to it arrives intact" \
  "peer can 1, enabling twice says hipErrorPeerAccessAlreadyEnabled, copy intact 1" \
  "$(grep -o 'peer can .*' <<< "$out")"

# The same program built unoptimized (-O0, what CMake builds HIP with when no
# build type is set) computes the same answers. Its device library calls are
# real calls, it spills scalars into lanes and reads them back with every lane
# off, and nearly every vector instruction is in its long form.
out=$(VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=2 LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/chevron.O0.gfx942" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "unoptimized, it runs to the end" "0" "$status"
expect "unoptimized, a chevron launch computes every element" "chevron launch wrong 0 of 3000" \
  "$(grep -o 'chevron launch wrong .*' <<< "$out")"
expect "unoptimized, a capture runs nothing and each replay runs the launch once" "graph captured 0 replayed 6" \
  "$(grep -o 'graph captured .*' <<< "$out")"
expect "unoptimized, a copy to a peer arrives intact" \
  "peer can 1, enabling twice says hipErrorPeerAccessAlreadyEnabled, copy intact 1" \
  "$(grep -o 'peer can .*' <<< "$out")"

# Device-side printf: three lanes print through the hostcall buffer -- one of
# them a string that takes several packets -- and a __constant__ table is read
# from the program's own code object. printf's return value is checked by the
# program against the host's own snprintf.
out=$(VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/printf.gfx942" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "a kernel that prints runs to the end" "0" "$status"
expect "each lane's printf comes out whole, in lane order" \
  "lane 0 of 64: short, beef,  0.00, 2.500000e-03, a, 1099511627776, 100%, prime 7|lane 1 of 64: a string long enough that it takes more than one packet to carry it, bef0,  1.50, 2.500000e-03, b, 1099511627776, 100%, prime 11|lane 2 of 64: short, bef1,  3.00, 2.500000e-03, c, 1099511627776, 100%, prime 13" \
  "$(grep '^lane ' <<< "$out" | paste -sd'|')"
expect "and printf returns what it printed" "printf returned what it printed for 3 of 3 lanes" \
  "$(grep -o 'printf returned .*' <<< "$out")"

# What a kernel asks of the host (hipcc/hostcall.cpp): a host function it names
# (the device library's function call service), malloc and free (the device
# memory service, over the heap the runtime provides), printf's conversions and
# the fprintf interface -- on a wave64 MI300X, an MI250X and a wave32 RX 7900 XTX.
for run in "gfx942 mi300x" "gfx90a mi250x" "gfx1100 rx7900xtx"; do
  set -- $run
  out=$(VGPU_QUIET=1 VGPU_GPU=amd/$2 LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/hostcall.$1" 2>&1)
  status=$?
  echo "$out" | sed 's/^/      /'
  expect "the $1 hostcall program runs to the end" "0" "$status"
  expect "every $1 hostcall check holds (function call, malloc and free, printf, fprintf)" "7 of 7" \
    "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out") of 7"
done

# A cooperative launch: sixteen work-groups each publish a value, wait at a
# grid barrier, and sum what all of them published, then wait again before
# clearing it -- right only if no group got past a barrier early. A grid one
# work-group larger than the device holds at once is refused.
out=$(VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/cooperative.gfx942" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "a cooperative kernel runs to the end" "0" "$status"
expect "the device says it launches cooperatively, and how many groups a compute unit holds" \
  "cooperative launch 1, 16 work-groups of 128 a compute unit" "$(grep -o '^cooperative launch .*' <<< "$out")"
expect "no work-group passes the grid barrier before every one reaches it" \
  "after the grid barrier, 16 of 16 groups saw every group's value" "$(grep -o '^after the grid barrier.*' <<< "$out")"
expect "a grid too large to be resident at once is refused" \
  "a grid too large to be resident at once: hipErrorCooperativeLaunchTooLarge" "$(grep -o '^a grid too large.*' <<< "$out")"

# Occupancy, as ROCm's runtime works it out (clr's hip_platform.cpp) from each
# kernel's metadata. A gfx942 SIMD holds 8 waves, 512 vector registers in
# steps of 8, and a compute unit 64 KB of LDS; 4 SIMDs, waves of 64. So:
#   plain (4 VGPRs), 256 threads:   8 waves x 4 x 64 = 2048 threads, 8 groups
#   of 65 threads, a group of 2 waves:                  2048 / 128  = 16
#   with 20000 bytes of LDS:        65536 / 20000                   = 3
#   tiled (24576 bytes of LDS):     65536 / 24576                   = 2
#   wide (129 VGPRs, so 136):       512 / 136 = 3 waves, 768 / 256  = 3
# and the grid that fills the 304 compute units: plain at 1024 threads, 2 a
# compute unit, 608; wide held to 256 threads, 3 a compute unit, 912.
out=$(VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=2 LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/runtime.gfx942" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "a program asking about its device and kernels runs to the end" "0" "$status"
expect "work-groups a compute unit holds come from the kernel's registers and LDS" \
  "work-groups a compute unit holds: plain 8, of 65 threads 16, with 20000 bytes of LDS 3, tiled 2, wide 3" \
  "$(grep -o '^work-groups a compute unit holds.*' <<< "$out")"
expect "the block size that fills the device" "filling the device: plain 608 of 1024, wide 912 of 256" \
  "$(grep -o '^filling the device.*' <<< "$out")"
expect "each device attribute is the property it names" "30 of 30 attributes agree with the properties" \
  "$(grep -o '^[0-9]* of [0-9]* attributes agree.*' <<< "$out")"
expect "an attribute of a device that is not there is refused" "a device that is not there: hipErrorInvalidDevice" \
  "$(grep -o '^a device that is not there.*' <<< "$out")"
expect "the last error is kept until it is read, past a call that succeeds" \
  "the last error outlives a call that succeeds: hipErrorInvalidDevice, hipErrorInvalidDevice, then hipSuccess" \
  "$(grep -o '^the last error outlives.*' <<< "$out")"
expect "a kernel reads and writes a peer's memory once peer access is enabled" \
  "a kernel on device 0 read and wrote device 1's memory right for 256 of 256 elements" \
  "$(grep -o '^a kernel on device 0.*' <<< "$out")"
expect "peer access disabled twice says it is not enabled" "disabling it again: hipErrorPeerAccessNotEnabled" \
  "$(grep -o '^disabling it again.*' <<< "$out")"
expect "a kernel that failed is reported by the blocking copy after it, once" \
  "a failed launch is reported by the copy after it: hipErrorLaunchFailure, then hipSuccess" \
  "$(grep -o '^a failed launch is reported.*' <<< "$out")"

# gfx942's 8-bit floats (fp8 and bf8, without infinities or a negative zero):
# floats narrowed by the device's instructions, rounded to nearest and
# stochastically, and all 256 bytes widened, each checked in the program
# against HIP's software conversion, which is what AMD says the hardware does.
out=$(VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/fp8.gfx942" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "the 8-bit float program runs to the end" "0" "$status"
# (The executable is the one built 2026-12-16, which checks against the header's own software conversion; hipcc/fp8.cpp's card_narrow, the
# MI300X's recorded overflow-on-the-rounded-value rule, has no executable yet. Until build.sh is run on a ROCm host, the six ways that are not
# saturating, which differ from the header only in the band just past the largest value, are the ones expected wrong: 7 of 4096 for fp8, 6 for bf8.)
expect "every float narrows to the header's fp8 and bf8, but in the overflow band the cards' rule differs (rounded value tested)" \
  "6 of 12 ways right, wrong only to nearest and in pairs: 7 7 7 6 6 6" \
  "$(grep -c '^floats to .*: 0 of 4096 wrong$' <<< "$out") of 12 ways right, wrong only to nearest and in pairs: $(grep -oE '^floats to (fp|bf)8, (to nearest|the low of a pair|the high of a pair): [1-9][0-9]* of' <<< "$out" | grep -oE '[0-9]+ of' | cut -d' ' -f1 | tr '\n' ' ' | sed 's/ $//')"
expect "every fp8 and bf8 widens to the float HIP's header gives" "4 of 4 ways right" \
  "$(grep -c '^[bf][fp]8 to floats.*: 0 of 256 wrong$' <<< "$out") of 4 ways right"

# gfx950's (MI350X), which are the OCP formats: E4M3 with a negative zero and
# no infinity, E5M2 with both. The same instructions, meaning these.
out=$(VGPU_GPU=amd/mi350x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/fp8.gfx950" 2>&1)
status=$?
expect "gfx950's 8-bit float program runs to the end" "0" "$status"
# (Likewise: the executable predates the cards' rules for gfx950, the NaN bytes 0xff / 0xfe and the rounded-value overflow test; 4 of 12 ways
# agree with the header until it is rebuilt with build.sh on a ROCm host.)
expect "every float narrows to the header's OCP fp8 and bf8 except where the cards' rules differ (NaN byte, rounded-value overflow)" \
  "4 of 12 ways right" "$(grep -c '^floats to .*: 0 of 4096 wrong$' <<< "$out") of 12 ways right"
expect "every OCP fp8 and bf8 widens to the float HIP's header gives" "4 of 4 ways right" \
  "$(grep -c '^[bf][fp]8 to floats.*: 0 of 256 wrong$' <<< "$out") of 4 ways right"

# gfx950's block-scaled matrix instructions (fp8, bf8, fp6, bf6 and fp4, each
# lane's scale byte chosen), v_prng_b32 and v_permlane32_swap_b32, against what
# the CDNA4 ISA guide says they compute (hipcc/gfx950.cpp).
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi350x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/gfx950.gfx950" 2>&1)
status=$?
expect "the gfx950 program runs to the end" "0" "$status"
expect "each block-scaled product, of every format pairing, is what the ISA says" "15 of 15" \
  "$(grep -c '^[0-9x]* formats .*: 0 of [0-9]* wrong$' <<< "$out") of 15"
expect "v_prng_b32 steps the ISA's LFSR" "v_prng_b32: 0 of 64 wrong" "$(grep -o '^v_prng_b32:.*' <<< "$out")"
expect "v_permlane32_swap_b32 trades the halves of two registers" "v_permlane32_swap_b32: 0 of 128 wrong" \
  "$(grep -o '^v_permlane32_swap_b32:.*' <<< "$out")"

# The sparse matrix instructions (v_smfmac_*): A 2:4 sparse, its indices'
# set chosen by CBSZ and ABID, against what the CDNA3 and CDNA4 ISA guides
# say they compute (hipcc/smfmac.cpp) -- gfx942's on an MI300X, gfx950's (and
# some of gfx942's, with the OCP 8-bit floats) on an MI350X.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/smfmac.gfx942" 2>&1)
status=$?
expect "the gfx942 sparse matrix program runs to the end" "0" "$status"
expect "each gfx942 sparse product is what the ISA says" "12 of 12" \
  "$(grep -c '^[fi]32_.* cbsz:.*: 0 of [0-9]* wrong$' <<< "$out") of 12"
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi350x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/smfmac.gfx950" 2>&1)
status=$?
expect "the gfx950 sparse matrix program runs to the end" "0" "$status"
expect "each gfx950 sparse product is what the ISA says" "22 of 22" \
  "$(grep -c '^[fi]32_.* cbsz:.*: 0 of [0-9]* wrong$' <<< "$out") of 22"

# What the CDNA3 and CDNA4 guides say beyond the core matrix instructions
# (hipcc/mfma_modes.cpp, gfx9_added.cpp, gfx9_semantics.cpp, gfx9_decode.cpp): the matrix modes,
# instructions the two chips added, and ALU rules that differ from older chips.
# gfx9_added, gfx9_semantics and gfx9_decode: their executables (2026-12-16) predate three card-recorded rules, so each reports exactly one check
# failed until build.sh is run on a ROCm host with the sources as they are now: v_cvt_rpi_i32_f32 of a NaN is 0x7fffffff (gfx9_added),
# s_max_i32 / s_max_u32 on a tie leave SCC clear (gfx9_semantics, measured in this job's log), the f64 4x4x4_4b output layout (gfx9_decode).
declare -A stale=([mfma_modes]=0 [gfx9_added]=1 [gfx9_semantics]=1 [gfx9_decode]=1)
for t in mfma_modes gfx9_added gfx9_semantics gfx9_decode; do
  for chip in gfx942:mi300x gfx950:mi350x; do
    out=$(VGPU_QUIET=1 VGPU_GPU=amd/${chip#*:} LD_LIBRARY_PATH="$shim" timeout 300 "$(dirname "$exe")/$t.${chip%%:*}" 2>&1)
    status=$?
    # A program that stops early leaves its reason in this output (a sanitizer's report, a refused instruction): show the end of it.
    # (A sanitizer's report: its first lines say what was touched and where; its last say where the thread was made.)
    [[ $status -eq 0 ]] || { printf '%s\n' "$out" | awk '/ERROR: (Address|Leak|Thread|UndefinedBehavior)Sanitizer|runtime error:/ { p = 1 } p' | head -70
                           printf '%s\n' "$out" | tail -8; } | sed 's/^/      /'
    expect "the $t program runs to the end on ${chip%%:*}" "$([[ ${stale[$t]} -eq 0 ]] && echo 0 || echo 1)" "$status"
    expect "every $t check holds on ${chip%%:*} but the ${stale[$t]} rule(s) its executable predates" "$t: ${stale[$t]} failed" "$(grep -E "^$t: [0-9]+ failed" <<< "$out")"
  done
done

# gfx950's scaled narrowing conversions (hipcc/scalef32_narrow.cpp): fp8, bf8, fp4, fp6 and bf6 from f32, f16 and bf16, the pair, byte and
# 32-value layouts, v_cvt_scalef32_f16_fp8 / _bf8's half choice, each against HIP's host reference (fcbx) over a sweep and against the cases
# Composable Kernel's tests run on the device (the scale divides; overflow to NaN, infinity or the largest value as the format has it).
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi350x LD_LIBRARY_PATH="$shim" timeout 600 "$(dirname "$exe")/scalef32_narrow.gfx950" 2>&1)
status=$?
echo "$out" | grep -v ': 0 of ' | sed 's/^/      /'
expect "the gfx950 narrowing conversion program runs to the end" "0" "$status"
expect "every scaled narrowing conversion is what HIP's host reference and CK's tests say" "scalef32_narrow: 0 failed" "$(grep -E '^scalef32_narrow: [0-9]+ failed' <<< "$out")"
expect "all 33 of its checks ran" "33" "$(grep -c ' of [0-9]* wrong$' <<< "$out")"

# MODE's floating-point modes (hipcc/numerics.cpp): what a kernel's
# descriptor starts it with -- denormals kept by default, single-precision
# ones flushed when built with -fgpu-flush-denormals-to-zero -- and each
# round mode a kernel sets, against the host's IEEE arithmetic.
for b in numerics numerics.flush; do
  out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/$b.gfx942" 2>&1)
  status=$?
  expect "the $b program runs to the end" "0" "$status"
  expect "every $b check holds (MODE, denormals, the four round modes)" "23 of 23" \
    "$(grep -c '^ok ' <<< "$out") of 23"
done

# RDNA3 on a simulated Radeon RX 7900 XTX (hipcc/rdna3.cpp): VOPD reading
# both halves' sources first, WMMA in each type against the host, sin() in
# double (whose reduction takes 64-bit literals), and -- built wave64 -- DPP
# with bank masks, row mirrors and output modifiers.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/rx7900xtx LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/rdna3.gfx1100" 2>&1)
status=$?
expect "the RDNA3 wave32 program runs to the end" "0" "$status"
expect "every RDNA3 wave32 check holds (VOPD, WMMA, double literals)" "6 of 6" \
  "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out") of 6"
out=$(VGPU_QUIET=1 VGPU_GPU=amd/rx7900xtx LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/rdna3.w64.gfx1100" 2>&1)
status=$?
expect "the RDNA3 wave64 program runs to the end" "0" "$status"
expect "every RDNA3 wave64 check holds (DPP, output modifiers, double literals)" "2 of 2" \
  "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out") of 2"

# Arrays, texture objects and surfaces on each Radeon generation
# (hipcc/images.cpp): samples, filtering, address modes, gathers, linear,
# pitched, 3D and layered textures, surfaces, the copies to and from arrays
# and the API's answers -- the same program built for gfx1030, gfx1100 and
# gfx1201, whose image resources are laid out differently, and for gfx90a.
# The MI250X (gfx90a) has one sample instruction, image_sample, so the checks of an explicit level of detail and
# of gathers do not run there: 19 checks.
for run in "gfx1030 rx6900xt 21" "gfx1030 rx6800 21" "gfx1031 rx6700xt 21" "gfx1100 rx7900xtx 21" "gfx1201 rx9070xt 21" "gfx90a mi250x 19"; do
  set -- $run
  out=$(VGPU_QUIET=1 VGPU_GPU=amd/$2 LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/images.$1" 2>&1)
  status=$?
  expect "the $1 image program runs to the end" "0" "$status"
  expect "every $1 texture and surface check holds" "$3 of $3" \
    "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out") of $3"
done

# RDNA4 on a simulated Radeon RX 9070 XT (hipcc/rdna4.cpp): WMMA in gfx12's
# layout (f16, bf16, OCP fp8, iu8), the scalar float unit and its
# transcendentals, and the split barrier.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/rx9070xt LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/rdna4.gfx1201" 2>&1)
status=$?
expect "the RDNA4 program runs to the end" "0" "$status"
expect "every RDNA4 check holds (WMMA, scalar floats, split barrier, SCHED_MODE)" "8 of 8" \
  "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out") of 8"

# RDNA2 on a simulated Radeon RX 6900 XT (hipcc/rdna2.cpp): SDWA's partial
# reads and writes, registers indexed through M0, permlane16 and permlanex16,
# DPP's row_share and row_xmask, the stack reached through a flat pointer
# (FLAT_SCRATCH set first), and a cooperative grid sync (the GWS barrier) --
# in wave32 and wave64.
# The RX 6800 and RX 6700 XT run it too, and the real cards give the same
# answers (gfx1031 is built for the RX 6700 XT).
for run in "gfx1030 rx6900xt" "gfx1030 rx6800" "gfx1031 rx6700xt"; do
  set -- $run
  for w in "" .w64; do
    out=$(VGPU_QUIET=1 VGPU_GPU=amd/$2 LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/rdna2$w.$1" 2>&1)
    status=$?
    expect "the $2 RDNA2${w:+ wave64} program runs to the end" "0" "$status"
    expect "every $2 RDNA2${w:+ wave64} check holds (SDWA, M0, permlane16, DPP, FLAT_SCRATCH, GWS)" "13 of 13" \
      "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out") of 13"
  done
done

# A gfx1031 card refuses code built for gfx1030, as the real card's runtime does, until
# HSA_OVERRIDE_GFX_VERSION=10.3.0 makes it report itself as gfx1030 (what PyTorch's wheels, which carry no
# gfx1031 kernels, need on an RX 6700 XT). Any other value is ignored.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/rx6700xt LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/rdna2.gfx1030" 2>&1)
expect "an RX 6700 XT is refused code built for gfx1030 (no check of the program's passes)" "0" \
  "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out")"
out=$(VGPU_QUIET=1 VGPU_GPU=amd/rx6700xt HSA_OVERRIDE_GFX_VERSION=11.0.0 LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/rdna2.gfx1030" 2>&1)
expect "another override changes nothing" "0" \
  "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out")"
out=$(VGPU_QUIET=1 VGPU_GPU=amd/rx6700xt HSA_OVERRIDE_GFX_VERSION=10.3.0 LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/rdna2.gfx1030" 2>&1)
expect "HSA_OVERRIDE_GFX_VERSION=10.3.0 runs gfx1030 code on it" "13 of 13" \
  "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out") of 13"
out=$(VGPU_QUIET=1 VGPU_GPU=amd/rx6700xt HSA_OVERRIDE_GFX_VERSION=10.3.0 LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/smid.all" 2>&1)
expect "and HIP then names the device gfx1030" "gfx1030: 20 of 20 multiprocessors" "$(cut -d, -f1 <<< "$out")"

# Streams that run at once, as a card's do (hipcc/streams.cpp). Each waiting
# kernel gives up after a bounded time, so a runtime that ran the streams one
# after another fails these rather than hanging.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" timeout 300 "$(dirname "$exe")/streams.gfx942" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "the streams program runs to the end" "0" "$status"
for line in \
  "two kernels on two streams run at once 1" \
  "a stream is busy while its kernel waits, and done after 1" \
  "a stream waits for another's event 1" \
  "the null stream waits for the blocking streams, not a non-blocking one 1" \
  "a host function runs in stream order 1" \
  "an asynchronous copy takes its bytes when it is called 1" \
  "a kernel's fault is told at the synchronization after it 1"; do
  expect "$line" "$line" "$(grep -Fo "$line" <<< "$out")"
done

# HIP's calls beyond the everyday ones (hipcc/api.cpp): device flags and
# UUIDs, contexts, the legacy and per-thread default streams, callbacks,
# waiting on memory in a stream, every launch form. Each is held to what
# ROCm's HIP answers, and the program counts the checks that did not hold.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=2 LD_LIBRARY_PATH="$shim" timeout 300 \
      "$(dirname "$exe")/api.gfx942" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "the API program runs to the end" "0" "$status"
expect "every one of its checks holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# HIP's copies, fills and allocations of every shape (hipcc/memory.cpp):
# pitched memory, 2D and 3D copies with offsets, the driver API's forms,
# memsets of each width, who waits for what, peer copies, managed memory's
# advice, pools (exported and imported through a file descriptor), virtual
# memory at page granularity and graph memory's counters.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=2 LD_LIBRARY_PATH="$shim" timeout 300 \
      "$(dirname "$exe")/memory.gfx942" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "the memory program runs to the end" "0" "$status"
expect "every one of its checks holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# Graphs and stream capture (hipcc/graphs.cpp): graphs built node by node and
# captured across streams, executable graphs and what changes them, capture
# modes and what they refuse, event and memory nodes, user objects. It
# writes a drawing of a graph into the working directory, so it runs in one
# of its own.
graph_dir=$(mktemp -d)
graph_shim=$(cd "$shim" && pwd)
out=$(cd "$graph_dir" && VGPU_QUIET=1 VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=2 LD_LIBRARY_PATH="$graph_shim" timeout 300 \
      "$(dirname "$exe")/graphs.gfx942" 2>&1)
status=$?
rm -rf "$graph_dir"
echo "$out" | sed 's/^/      /'
expect "the graphs program runs to the end" "0" "$status"
expect "every one of its graph checks holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# The rest of what ROCm's library exports (hipcc/exports.cpp): __managed__
# variables, a code object loaded as a library, a fat binary and a link's
# input, HCC's launch by its C and C++ names, half conversions, and what a
# device with no OpenGL and no dma-bufs answers.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=2 LD_LIBRARY_PATH="$shim" timeout 300 \
      "$(dirname "$exe")/exports.gfx942" "$(dirname "$exe")/exports_kernel.gfx942.co" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "the exports program runs to the end" "0" "$status"
expect "every one of its export checks holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# Modules (hipcc/modules.cpp): generic code (gfx9-4-generic) loaded and run on
# gfx942, and the module calls' answers to hip-tests' negative cases.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=2 LD_LIBRARY_PATH="$shim" timeout 300 \
      "$(dirname "$exe")/modules.gfx942" "$(dirname "$exe")/modules_kernel.generic.co" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "the modules program runs to the end" "0" "$status"
expect "every one of its module checks holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# Atomics (hipcc/atomics.cpp): a flat atomic landing in LDS, a kernel's and a
# host thread's atomics on one pinned counter, and a float max.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" timeout 300 "$(dirname "$exe")/atomics.gfx942" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "the atomics program runs to the end" "0" "$status"
expect "every one of its atomic checks holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# Work-groups that wait on one another (hipcc/lockstep.cpp): a grid barrier made of atomics, a chain of flags run from the
# last group to the first, a producer in the last group, locks taken by groups that all start together (exactly one wins
# them all) and a chain across a grid larger than the device holds. A card keeps a grid that fits resident, so all of these
# work there; the simulator runs the groups of a kernel with a polling loop together, taking turns (README: "Blocks that
# wait on one another"). With the old behaviour (VGPU_LOCKSTEP=0, one thread) the locks fail, so the test would not
# pass whatever the run did. Each wait is bounded, so a failure is a count, not a hang.
for gpu_prog in "amd/mi300x lockstep.gfx942" "amd/mi455x lockstep.gfx1250"; do
  read -r gpu prog <<< "$gpu_prog"
  for threads in "" 1; do
    out=$(env VGPU_QUIET=1 VGPU_GPU=$gpu LD_LIBRARY_PATH="$shim" ${threads:+VGPU_THREADS=$threads} timeout 300 \
          "$(dirname "$exe")/$prog" 2>&1)
    expect "$prog on $gpu${threads:+ with $threads thread}: every wait is satisfied" "PASS" "$(grep -x 'PASS\|FAIL' <<< "$out")"
  done
  out=$(VGPU_QUIET=1 VGPU_GPU=$gpu LD_LIBRARY_PATH="$shim" VGPU_LOCKSTEP=0 VGPU_THREADS=1 timeout 300 "$(dirname "$exe")/$prog" locks 2>&1)
  expect "$prog on $gpu: with one group after another the locks fail" "FAIL" "$(grep -x 'PASS\|FAIL' <<< "$out")"
  log=$(mktemp)
  VGPU_QUIET=1 VGPU_GPU=$gpu LD_LIBRARY_PATH="$shim" VGPU_LOCKSTEP_LOG="$log" timeout 300 "$(dirname "$exe")/$prog" >/dev/null 2>&1
  expect "$prog on $gpu: the barrier, chain, queue, lock and forward kernels are all found to poll" "5" \
    "$(grep -o 'lockstep: kernel [^,]*' "$log" | sort -u | wc -l)"
  rm -f "$log"
  # A grid of fewer than 16 groups: waits on loads only (the 10-group producer/consumer) give the same answer in any order, so it uses
  # the host threads, two groups to a thread at least; a kernel that takes locks (the 12-group patch locks) keeps one thread and a
  # fixed order.
  for scenario_kernel in "queue producer_consumer" "locks lock_kernel"; do
    read -r scenario kernel <<< "$scenario_kernel"
    log=$(mktemp)
    out=$(VGPU_QUIET=1 VGPU_GPU=$gpu LD_LIBRARY_PATH="$shim" VGPU_THREADS=4 VGPU_LOCKSTEP_LOG="$log" timeout 300 \
          "$(dirname "$exe")/$prog" "$scenario" 2>&1)
    expect "$prog on $gpu, 4 threads: $scenario passes" "PASS" "$(grep -x 'PASS\|FAIL' <<< "$out")"
    host=$(sed -n "/kernel [^,]*$kernel[^,]*,/s/.* \([0-9][0-9]*\) host thread.*/\1/p" "$log" | head -n 1)
    rm -f "$log"
    if [[ $scenario == queue ]]; then
      expect "$prog on $gpu: the 10-group grid that waits on loads uses the host threads" "yes" "$([[ -n "$host" && "$host" -ge 2 ]] && echo yes || echo "no (${host:-none})")"
    else
      expect "$prog on $gpu: the 12-group lock grid stays on one host thread" "1" "$host"
    fi
  done
done

# The MI455X (gfx1250, CDNA 5; wave32): the same self-checking programs built for it by ROCm 7.2's hipcc and run on a
# simulated one. Its compiler output reaches memory with a scalar base and a scaled offset register, takes the wave's
# number from IB_STS2, finds globals and functions by 64-bit PC-relative relocations, and issues dual-issue pairs of
# three words. No card has run these: the programs hold themselves to what HIP's API and the C++ say.
for prog in atomics memory graphs cooperative streams; do
  mi455_dir=$(mktemp -d)
  mi455_shim=$(cd "$shim" && pwd)
  out=$(cd "$mi455_dir" && VGPU_QUIET=1 VGPU_GPU=amd/mi455x VGPU_DEVICE_COUNT=2 LD_LIBRARY_PATH="$mi455_shim" timeout 300 \
        "$(dirname "$exe")/$prog.gfx1250" 2>&1)
  status=$?
  rm -rf "$mi455_dir"
  expect "the gfx1250 $prog program runs to the end" "0" "$status"
  if [[ "$prog" != cooperative && "$prog" != streams ]]; then
    expect "every one of its gfx1250 $prog checks holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"
  fi
done

# And gfx1250's own instructions against the host (hipcc/gfx1250.cpp): 64-bit integer arithmetic, the clamped
# adds, packed saturating shifts, tanh, bfloat16 functions, 8-bit floats to half and an f64 atomic.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi455x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/gfx1250.gfx1250" 2>&1)
status=$?
expect "the gfx1250 instruction program runs to the end" "0" "$status"
expect "every gfx1250 instruction check holds" "8 of 8" "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out") of 8"

# gfx1250's matrix instructions (hipcc/wmma1250.cpp): dense WMMA in half, bfloat16, float and 8-bit float and integer,
# sparse SWMMAC, the mixed 8-, 6- and 4-bit forms and the block-scaled forms, each against the host. The dense checks
# do not depend on the order of K; the sparse, mixed-width and scaled ones use the layouts in AMD's CDNA 5 ISA document.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi455x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/wmma1250.gfx1250" 2>&1)
status=$?
expect "the gfx1250 matrix program runs to the end" "0" "$status"
expect "every gfx1250 matrix check holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# gfx1250's transposing loads (hipcc/trload1250.cpp): global_load_tr and ds_load_tr of 16- and 8-bit elements, loaded
# into the operands of a WMMA and checked by its product.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi455x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/trload1250.gfx1250" 2>&1)
status=$?
expect "the gfx1250 transposing-load program runs to the end" "0" "$status"
expect "every gfx1250 transposing-load check holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# gfx1250's asynchronous copies between global memory and LDS (hipcc/async1250.cpp), in each width.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi455x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/async1250.gfx1250" 2>&1)
status=$?
expect "the gfx1250 asynchronous-copy program runs to the end" "0" "$status"
expect "every gfx1250 asynchronous-copy check holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# gfx1250's cross-lane permutes (hipcc/permlane1250.cpp): the _var forms, bcast, up, down, xor, idx_gen and the swap.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi455x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/permlane1250.gfx1250" 2>&1)
status=$?
expect "the gfx1250 permlane program runs to the end" "0" "$status"
expect "every gfx1250 permlane check holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# gfx1250's named barriers (hipcc/barrier1250.cpp): init, join, signal (with a member count in M0), wait, the state read,
# and the error for a wait no wave can end.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi455x LD_LIBRARY_PATH="$shim" timeout 120 "$(dirname "$exe")/barrier1250.gfx1250" 2>&1)
status=$?
expect "the gfx1250 named-barrier program runs to the end" "0" "$status"
expect "every gfx1250 named-barrier check holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# gfx1250's arithmetic the compiler seldom emits (hipcc/alu1250.cpp): the IEEE minimum and maximum families, the _num
# three-operand forms, 16-bit integer, half and packed operations, DX9 multiplies, scalar float and bit operations and the
# EXEC-writing scalar operations, each against the ISA's pseudocode written out again for the host.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi455x LD_LIBRARY_PATH="$shim" timeout 300 "$(dirname "$exe")/alu1250.gfx1250" 2>&1)
status=$?
expect "the gfx1250 arithmetic program runs to the end" "0" "$status"
expect "every gfx1250 arithmetic check holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# gfx1250's scaled narrowing conversions (hipcc/scalef32_narrow1250.cpp): 8 values to fp8, bf8 or fp4 and 16 to fp6 or bf6, from f32, f16 and
# bf16, each against HIP's host reference (fcbx) over a sweep.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi455x LD_LIBRARY_PATH="$shim" timeout 300 "$(dirname "$exe")/scalef32_narrow1250.gfx1250" 2>&1)
status=$?
echo "$out" | grep -v ': 0 of ' | sed 's/^/      /'
expect "the gfx1250 narrowing conversion program runs to the end" "0" "$status"
expect "every gfx1250 scaled narrowing conversion is what HIP's host reference says" "scalef32_narrow1250: 0 failed" "$(grep -E '^scalef32_narrow1250: [0-9]+ failed' <<< "$out")"
expect "all 15 of its checks ran" "15" "$(grep -c ' of [0-9]* wrong$' <<< "$out")"

# gfx1250's vector registers past v255 (hipcc/vgprs1250.cpp): s_set_vgpr_msb, and 600 values live at once.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi455x LD_LIBRARY_PATH="$shim" timeout 300 "$(dirname "$exe")/vgprs1250.gfx1250" 2>&1)
status=$?
expect "the gfx1250 high-register program runs to the end" "0" "$status"
expect "every gfx1250 high-register check holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# gfx1250's block loads and stores and cluster loads (hipcc/block1250.cpp), its Tensor Data Mover (hipcc/tensor1250.cpp: tiles of
# one to five dimensions between memory and LDS, with padding, gather, iteration and the out-of-bounds rules) and its LDS atomics
# and exchanges (hipcc/ds1250.cpp), and operand forms of ordinary instructions (hipcc/forms1250.cpp: CLAMP, OMOD, OPSEL, DPP).
for prog in block1250 tensor1250 ds1250 forms1250 cluster1250 preload1250.3 preload1250.16; do
  out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi455x LD_LIBRARY_PATH="$shim" timeout 300 "$(dirname "$exe")/$prog.gfx1250" 2>&1)
  status=$?
  expect "the gfx1250 $prog program runs to the end" "0" "$status"
  expect "every gfx1250 $prog check holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"
done

# Events and memory shared between processes (hipcc/ipc.cpp): an interprocess
# event's handle opened in a process it forks, whose wait waits for the record
# made here; and two handles asked for one allocation, both opened there, read
# and written through there.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" timeout 120 "$(dirname "$exe")/ipc.gfx942" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "the interprocess events program runs to the end" "0" "$status"
expect "every one of its interprocess checks holds" "0 failed" "$(grep -o '[0-9]* failed$' <<< "$out")"

# Every error code's name and text, from both the runtime's and the driver's
# forms, as ROCm 7.2.0's own library gives them, line for line.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/errors.gfx942" 2>&1)
expect "every error's name and text are ROCm's" "same" \
  "$(diff -q <(echo "$out") "$(dirname "$exe")/rocm/errors.expected" >/dev/null && echo same ||
     diff <(echo "$out") "$(dirname "$exe")/rocm/errors.expected" | head -4 | tr '\n' ' ')"

# The devices a program is shown: ROCR_VISIBLE_DEVICES picks from four, then
# HIP_VISIBLE_DEVICES from those, each read up to its first bad entry; none
# shown is no device.
visible() { env "$@" VGPU_QUIET=1 VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=4 LD_LIBRARY_PATH="$shim" \
            "$(dirname "$exe")/visible.gfx942" 2>&1 | head -1; }
# Which machine device each shown one is: its bus and UUID are the machine
# device's, in the order the list gives.
visible_ids() { env "$@" VGPU_QUIET=1 VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=4 LD_LIBRARY_PATH="$shim" \
                "$(dirname "$exe")/visible.gfx942" 2>&1 | tail -n +2 | tr '\n' ';'; }
expect "HIP_VISIBLE_DEVICES=2,0 shows the machine's devices 2 and 0, in that order" \
  "device 0: bus 0000:03:00.0 uuid ...02;device 1: bus 0000:01:00.0 uuid ...00;" "$(visible_ids HIP_VISIBLE_DEVICES=2,0)"
expect "HIP's list numbers ROCr's: ROCR_VISIBLE_DEVICES=3,1 with HIP_VISIBLE_DEVICES=1 is the machine's device 1" \
  "device 0: bus 0000:02:00.0 uuid ...01;" "$(visible_ids ROCR_VISIBLE_DEVICES=3,1 HIP_VISIBLE_DEVICES=1)"
expect "HIP_VISIBLE_DEVICES=0,2 shows two devices" "hipSuccess 2" "$(visible HIP_VISIBLE_DEVICES=0,2)"
expect "ROCR_VISIBLE_DEVICES=3 shows one" "hipSuccess 1" "$(visible ROCR_VISIBLE_DEVICES=3)"
expect "a list stops at its first device that is not there" "hipSuccess 1" "$(visible HIP_VISIBLE_DEVICES=1,9,0)"
expect "HIP's list picks from ROCr's" "hipSuccess 1" "$(visible ROCR_VISIBLE_DEVICES=1,2 HIP_VISIBLE_DEVICES=1)"
expect "an empty list shows none" "hipErrorNoDevice 0" "$(visible HIP_VISIBLE_DEVICES=)"
# A device named by its UUID: the HSA agent's, or KFD's unique_id in hex,
# which is how Ollama names a ROCm GPU in ROCR_VISIBLE_DEVICES. unique_id is
# the 64-bit FNV-1a of the device's UUID string (amd/src/kfd.cpp), and that
# string comes from the profile's id (describe_device, src/core/telemetry.cpp).
kfd_id=$(python3 - <<'PY'
h = 2166136261
for c in b"amd/mi300x": h = ((h ^ c) * 16777619) & 0xFFFFFFFF
u = "GPU-%08x-%04x-%04x-%04x-%08x%04x" % (h, (h >> 16) & 0xFFFF, 0x4000 | (h & 0x0FFF),
                                          0x8000 | ((h >> 4) & 0x3FFF), (h * 2654435761) & 0xFFFFFFFF, 2)
f = 1469598103934665603
for c in u.encode(): f = ((f ^ c) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
print("GPU-%016x" % f)
PY
)
expect "ROCR_VISIBLE_DEVICES names a device by its HSA UUID" "hipSuccess 1" "$(visible ROCR_VISIBLE_DEVICES=GPU-5647505500000002)"
expect "ROCR_VISIBLE_DEVICES names a device by KFD's unique_id, as Ollama does" "hipSuccess 1" "$(visible ROCR_VISIBLE_DEVICES=$kfd_id)"
expect "a UUID no device has shows none" "hipErrorNoDevice 0" "$(visible ROCR_VISIBLE_DEVICES=GPU-00000000deadbeef)"
# CUDA_VISIBLE_DEVICES stands in for HIP_VISIBLE_DEVICES when that is unset,
# as ROCm's HIP reads it: -1 hides every GPU, unless HIP_VISIBLE_DEVICES says.
expect "CUDA_VISIBLE_DEVICES=-1 hides every GPU from HIP" "hipErrorNoDevice 0" "$(visible CUDA_VISIBLE_DEVICES=-1)"
expect "HIP_VISIBLE_DEVICES comes before CUDA_VISIBLE_DEVICES" "hipSuccess 1" \
  "$(visible HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=-1)"

# hipCUB's device-wide, block and warp algorithms and rocThrust's
# (hipcc/prim.cpp), compiled into the program, on a wave64 GPU and a wave32
# one, each checked against the host.
for gpu in mi300x rx7900xtx; do
  out=$(VGPU_QUIET=1 VGPU_GPU=amd/$gpu LD_LIBRARY_PATH="$shim" timeout 600 "$(dirname "$exe")/prim.all" 2>&1)
  expect "hipCUB and rocThrust on the $gpu" "hipCUB and rocThrust: 20 of 20 match the host's" \
    "$(grep -o '^hipCUB and rocThrust: .*' <<< "$out" || echo "$out" | tail -3 | tr '\n' ' ')"
done

# Which compute unit each work-group runs on (hipcc/smid.cpp): HIP's __smid
# from the hardware registers that say, or on gfx12 HW_ID1 itself. Four groups
# to a multiprocessor find every one, and a group's waves all the same one (on
# gfx1030 and gfx1031 the same workgroup processor: the waves of a group sit on
# its SIMDs, as on the real cards, and __smid's lowest bit is the SIMD's).
for gpu in mi300x:304 mi350x:256 mi250x:110 rx6900xt:40 rx6800:30 rx6700xt:20 rx7900xtx:48 rx9070xt:32; do
  out=$(VGPU_QUIET=1 VGPU_GPU=amd/${gpu%%:*} LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/smid.all" 2>&1)
  expect "__smid tells each multiprocessor of the ${gpu%%:*} apart" \
    "${gpu#*:} of ${gpu#*:} multiprocessors, 0 work-items disagree" "$(sed -n 's/^gfx[^ ]*: //p' <<< "$out")"
done

# The same program on a device of another target is told so by name rather
# than handed code it cannot run.
out=$(VGPU_GPU=amd/mi350x LD_LIBRARY_PATH="$shim" "$exe" 2>&1)
expect "a device of another target is refused by name" "yes" \
  "$(grep -q 'carries device code for gfx942, and this device is gfx950' <<< "$out" && echo yes || echo no)"
# The texture API on a GPU with no texture units: what ROCm's HIP answers,
# line for line (the same file run_hip_on_hsa.sh holds ROCm's HIP to).
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/textures.gfx942" 2>&1)
expect "the texture API answers as ROCm's HIP does on a GPU without texture units" "same" \
  "$(diff -q <(echo "$out") "$(dirname "$exe")/rocm/textures.expected" >/dev/null && echo same ||
     diff <(echo "$out") "$(dirname "$exe")/rocm/textures.expected" | head -4 | tr '\n' ' ')"
# The waves of a work-group read a word right after a barrier before any of them overwrites it, as they do on a card
# where they leave the barrier within a few cycles of one another (hipcc/wave_race.cpp): rocSOLVER's Cholesky kernel
# depends on it, and returned a wrong factor for every matrix of order 66 or more when wave 0 ran on to its overwrite
# before wave 1 read.
out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/wave_race.gfx942" 2>&1)
status=$?
echo "$out" | sed 's/^/      /'
expect "the wave-order program runs to the end" "0" "$status"
expect "every wave reads the word before thread 0 overwrites it, in a kernel's first round and in later ones" \
  "10 of 10 wave-order checks hold" "$(grep -o '^[0-9]* of [0-9]* wave-order checks hold' <<< "$out")"
# Division as the compiler writes it (v_div_scale, v_rcp, fused multiply-adds, v_div_fmas, v_div_fixup): float and double quotients
# of edge operands (zeros, denormals, infinities, NaNs, both signs) and of random ones whose exponents differ by up to the whole
# range, each against the host's own IEEE division, bit for bit (hipcc/divide.cpp). A denominator whose significand is all ones is
# allowed to be one unit in the last place off.
for run in "gfx942 mi300x" "gfx950 mi350x" "gfx90a mi250x" "gfx1100 rx7900xtx" "gfx1201 rx9070xt"; do
  set -- $run
  out=$(VGPU_QUIET=1 VGPU_GPU=amd/$2 LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/divide.$1" 2>&1)
  status=$?
  expect "$1: the division program runs to the end" "0" "$status"
  expect "$1: every float and double quotient is the IEEE one" \
    "divide float: 141681 quotients, 0 differ from IEEE division (0 of the 1681 edge pairs)
divide double: 141681 quotients, 0 differ from IEEE division (0 of the 1681 edge pairs)" \
    "$(grep '^divide \(float\|double\):' <<< "$out")"
done
# The half-precision multiply-adds of the CDNA chips: v_mad_f16, v_mad_legacy_f16 and v_mac_f16 round the product to a half before the
# add ("1ULP accuracy"), v_fma_f16 and v_fma_legacy_f16 are fused (CDNA2/3/4 guides, V_MAD_F16 and V_FMA_F16), checked on operands
# where the two differ against the host's own arithmetic (hipcc/mad_f16.cpp).
for run in "gfx942 mi300x" "gfx950 mi350x" "gfx90a mi250x"; do
  set -- $run
  out=$(VGPU_QUIET=1 VGPU_GPU=amd/$2 LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/mad_f16.$1" 2>&1)
  status=$?
  expect "$1: the half multiply-add program runs to the end" "0" "$status"
  expect "$1: the MAD forms round the product, the FMA forms are fused" "5 of 5" "$(grep -c ': 0 of 64 wrong$' <<< "$out") of 5"
done
# MFMA A-matrix broadcast: for the 2-, 4- and 16-block f32 and f16 shapes, every CBSZ and a spread of ABIDs, each product's A is the element
# AMD's Matrix Instruction Calculator says the broadcast reads (its tables are in hipcc/mfma_broadcast_golden.h; within each contiguous group of
# 2^CBSZ blocks, block ABID's A feeds the whole group).
for run in "gfx942 mi300x" "gfx950 mi350x" "gfx90a mi250x"; do
  set -- $run
  out=$(VGPU_QUIET=1 VGPU_GPU=amd/$2 LD_LIBRARY_PATH="$shim" "$(dirname "$exe")/mfma_broadcast.$1" 2>&1)
  status=$?
  expect "$1: the MFMA broadcast program runs to the end" "0" "$status"
  expect "$1: every CBSZ and ABID reads the A the calculator says" "50 of 50" \
    "$(grep -c ' cbsz:[0-9]* abid:[0-9]*: 0 of [0-9]* wrong$' <<< "$out") of $(grep -c ' cbsz:[0-9]* abid:[0-9]*:' <<< "$out")"
done
exit $fail
