#!/usr/bin/env bash
# Framework-free tests for the vgpu-enterprise wrapper.
# Usage: tests/run_tests.sh <build-dir>   (contains vgpu-enterprise, vgpu and sign-license; test public key)
#
# Most tests run the wrapper beside a stub `vgpu` that prints its arguments and
# the mode it was given, so they check the wrapper alone. `mode_simple_matches_vgpu` and
# `args_passthrough` use the real open `vgpu` to prove simple mode changes no output.
set -u
dir=${1:?usage: run_tests.sh <build-dir>}
ent="$dir/vgpu-enterprise"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fail=0

# A copy of the wrapper next to a stub vgpu.
cp "$ent" "$work/vgpu-enterprise"
cat > "$work/vgpu" <<'STUB'
#!/bin/sh
echo "mode=$VGPU_ENTERPRISE_MODE"
echo "memo=${VGPU_MEMO-unset}"
echo "memodir=${VGPU_MEMO_DIR-unset}"
echo "tcexact=${VGPU_TC_EXACT-unset}"
echo "hostgpu=${VGPU_HOST_GPU-unset}"
echo "history=${VGPU_HOST_GPU_HISTORY-unset}"
echo "minthreads=${VGPU_HOST_GPU_MIN_THREADS-unset}"
echo "minwork=${VGPU_HOST_GPU_MIN_WORK-unset}"
echo "jit=${VGPU_JIT-unset}"
echo "jitlink=${VGPU_JIT_LINK-unset}"
echo "jitfuse=${VGPU_JIT_FUSE-unset}"
echo "mufu=${VGPU_MUFU_EXACT-unset}"
echo "contract=${VGPU_PTX_CONTRACT-unset}"
echo "mutants=${VGPU_MEMO_TEST_MUTANT-unset},${VGPU_JIT_MUTANT-unset}"
echo "threads=${VGPU_THREADS-unset}"
for a in "$@"; do echo "arg=$a"; done
STUB
chmod +x "$work/vgpu"
stub="$work/vgpu-enterprise"

# Turbo mode needs a license (tests/license_tests.sh covers that): give every test a valid one.
"$dir/sign-license" --key "$(dirname "$0")/keys/test-private-key.hex" --id T-1 --customer Tests --expires 2099-12-31 --machines any -o "$work/license" || exit 1
export VGPU_ENTERPRISE_LICENSE="$work/license"
export XDG_STATE_HOME="$work/state"   # the license check's last-seen date: keep it out of the real home

check() { # name, function
  if "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi
}

t_default()  { [ "$("$stub" x | head -1)" = "mode=simple" ]; }
t_parity()   { [ "$("$ent" --mode simple list-gpus)" = "$("$dir/vgpu" list-gpus)" ]; }
t_bogus()    { "$stub" --mode bogus >"$work/out" 2>&1; [ $? -eq 2 ] && grep -q bogus "$work/out"; }
t_novalue()  { "$stub" --mode >"$work/out" 2>&1; [ $? -eq 2 ] && grep -q 'needs a value' "$work/out"; }
# The wrapper's options count only before the first vgpu argument. After it, --mode and --license belong to vgpu or the wrapped program.
args()       { grep '^arg=' "$work/out" | tr '\n' ' '; }
t_after_first() { "$stub" run ./train --mode eval --license x --mode=fast --license=y --mode >"$work/out" 2>&1 && has mode=simple &&
                  [ "$(args)" = "arg=run arg=./train arg=--mode arg=eval arg=--license arg=x arg=--mode=fast arg=--license=y arg=--mode " ] &&
                  "$stub" --mode simple run --mode turbo >"$work/out" 2>&1 && has mode=simple && [ "$(args)" = "arg=run arg=--mode arg=turbo " ]; }
# Both flags before it, in either order, with the license named by the flag alone.
nolicense()  { VGPU_ENTERPRISE_LICENSE='' cleanenv HOME="$work/nohome" "$@"; }
t_flag_order()  { nolicense "$stub" --license "$work/license" --mode turbo x >"$work/out" 2>/dev/null && has mode=turbo && [ "$(args)" = "arg=x " ] &&
                  nolicense "$stub" --mode=turbo --license="$work/license" x >"$work/out" 2>/dev/null && has mode=turbo && [ "$(args)" = "arg=x " ]; }
t_flag_repeat() { "$stub" --mode turbo --mode simple x >"$work/out" 2>&1 && has mode=simple && [ "$(args)" = "arg=x " ] &&
                  nolicense "$stub" --license /nonexistent --mode simple --license="$work/license" --mode=turbo x >"$work/out" 2>/dev/null && has mode=turbo && [ "$(args)" = "arg=x " ]; }
t_equals()   { [ "$("$stub" --mode=simple x | head -1)" = "mode=simple" ]; }
t_empty()    { "$stub" --mode= >"$work/out" 2>&1; [ $? -eq 2 ]; }
t_old_names(){ "$stub" --mode accuracy >/dev/null 2>&1; [ $? -eq 2 ] && "$stub" --mode speed >/dev/null 2>&1; [ $? -eq 2 ]; }

# A clean environment for the mode tests: none of the switches set, a cache under $work, no card unless asked.
cleanenv()   { env -u VGPU_MUFU_EXACT -u VGPU_PTX_CONTRACT -u VGPU_MEMO_TEST_MUTANT -u VGPU_JIT_MUTANT -u VGPU_THREADS -u VGPU_MEMO -u VGPU_MEMO_DIR -u VGPU_TC_EXACT -u VGPU_JIT -u VGPU_JIT_LINK -u VGPU_JIT_FUSE -u VGPU_HOST_GPU -u VGPU_HOST_GPU_HISTORY -u VGPU_HOST_GPU_MIN_THREADS -u VGPU_HOST_GPU_MIN_WORK -u VGPU_QUIET \
                   XDG_CACHE_HOME="$work/cache" VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent "$@"; }
has()        { grep -q "^$1\$" "$work/out"; }

# simple: the bit-exact accelerators, nothing that changes bits, no license, no notice.
t_simple_env() { VGPU_ENTERPRISE_LICENSE='' cleanenv "$stub" --mode simple >"$work/out" 2>"$work/err"; \
                 has mode=simple && has memo=1 && has jit=1 && has jitlink=1 && has jitfuse=1 && has tcexact=unset && has hostgpu=unset \
                 && has "memodir=$work/cache/pantheonsim-turbo/memo" && [ -d "$work/cache/pantheonsim-turbo/memo" ] && [ ! -s "$work/err" ]; }
t_simple_card() { VGPU_ENTERPRISE_LICENSE='' cleanenv VGPU_ENTERPRISE_NVIDIA_DEV=/dev/null "$stub" --mode simple >"$work/out"; has hostgpu=unset && has tcexact=unset; }
# turbo with a card: the host GPU instead of the cache (the engine drops the cache under VGPU_HOST_GPU), tensor-core sums, a notice.
t_turbo_card() { cleanenv VGPU_ENTERPRISE_NVIDIA_DEV=/dev/null "$stub" --mode turbo >"$work/out" 2>"$work/err"; \
                 has mode=turbo && has tcexact=0 && has hostgpu=turbo && has history=1 && has minthreads=16384 && has minwork=67108864 && has memo=unset && has memodir=unset && has jit=1 && has jitlink=1 && has jitfuse=1 \
                 && grep -q 'turbo mode: results may differ from simple mode' "$work/err" && grep -q 'host GPU' "$work/err" && grep -q 'native CPU instructions' "$work/err"; }
# the offload policy's defaults are the wrapper's (the engine's own default is none); the user's value wins, and 0 stays 0.
t_policy_user_wins() { cleanenv VGPU_HOST_GPU_MIN_THREADS=0 VGPU_HOST_GPU_MIN_WORK=5 VGPU_ENTERPRISE_NVIDIA_DEV=/dev/null "$stub" --mode turbo >"$work/out" 2>"$work/err"; \
                 has hostgpu=turbo && has minthreads=0 && has minwork=5; }
# turbo with no card: simple plus the tensor-core change, and the notice says so.
t_turbo_nocard() { cleanenv "$stub" --mode turbo >"$work/out" 2>"$work/err"; \
                 has mode=turbo && has tcexact=0 && has hostgpu=unset && has history=unset && has minthreads=unset && has minwork=unset && has memo=1 && has jit=1 \
                 && grep -q 'results may differ from simple mode' "$work/err" && grep -q 'no NVIDIA card found' "$work/err" && grep -q 'native CPU instructions' "$work/err"; }
t_turbo_equals() { cleanenv "$stub" --mode=turbo >"$work/out" 2>/dev/null; has mode=turbo; }
t_turbo_quiet()  { cleanenv VGPU_QUIET=1 VGPU_ENTERPRISE_NVIDIA_DEV=/dev/null "$stub" --mode turbo >"$work/out" 2>"$work/err"; has hostgpu=turbo && [ ! -s "$work/err" ]; }
t_turbo_license(){ VGPU_ENTERPRISE_LICENSE='' cleanenv HOME="$work/nohome" "$stub" --mode turbo >"$work/out" 2>&1; [ $? -eq 3 ] && ! has mode=turbo; }
t_user_wins()    { cleanenv VGPU_MEMO=0 VGPU_TC_EXACT=1 VGPU_JIT=0 VGPU_HOST_GPU=off VGPU_ENTERPRISE_NVIDIA_DEV=/dev/null "$stub" --mode turbo >"$work/out" 2>"$work/err"; \
                   has memo=0 && has tcexact=1 && has jit=0 && has hostgpu=off; }
# simple is bit accurate whatever the caller exported: the switches that change results do not reach vgpu, and one line says which were dropped.
# What cannot change a result (JIT, cache, threads) is left as the caller set it. Turbo passes them all on.
t_simple_clears() { cleanenv VGPU_TC_EXACT=0 VGPU_MUFU_EXACT=0 VGPU_PTX_CONTRACT=0 VGPU_HOST_GPU=turbo VGPU_MEMO_TEST_MUTANT=a VGPU_JIT_MUTANT=b VGPU_JIT=0 VGPU_THREADS=4 \
                      "$stub" --mode simple >"$work/out" 2>"$work/err" &&
                    has tcexact=unset && has mufu=unset && has contract=unset && has hostgpu=unset && has mutants=unset,unset && has memo=1 && has jit=0 && has threads=4 &&
                    [ "$(wc -l < "$work/err")" = 1 ] &&
                    grep -q 'simple mode is bit accurate: ignoring VGPU_TC_EXACT, VGPU_MUFU_EXACT, VGPU_PTX_CONTRACT, VGPU_HOST_GPU, VGPU_MEMO_TEST_MUTANT, VGPU_JIT_MUTANT from' "$work/err" &&
                    cleanenv VGPU_QUIET=1 VGPU_TC_EXACT=0 VGPU_MUFU_EXACT=0 "$stub" >"$work/out" 2>"$work/err" && has tcexact=unset && has mufu=unset && [ ! -s "$work/err" ]; }
t_turbo_passes()  { cleanenv VGPU_MUFU_EXACT=0 VGPU_PTX_CONTRACT=0 VGPU_HOST_GPU=exact "$stub" --mode turbo >"$work/out" 2>"$work/err" &&
                    has mufu=0 && has contract=0 && has hostgpu=exact && has tcexact=0 && ! grep -q ignoring "$work/err"; }
t_user_wins_simple() { cleanenv VGPU_MEMO=0 VGPU_JIT_FUSE=0 "$stub" --mode simple >"$work/out"; has memo=0 && has jitfuse=0 && has jit=1; }
t_nocache()  { env -u XDG_CACHE_HOME -u HOME -u VGPU_MEMO_DIR -u VGPU_MEMO VGPU_ENTERPRISE_LICENSE='' "$stub" --mode simple >"$work/out" 2>&1; \
               [ $? -eq 0 ] && has memo=1 && has memodir=unset; }
t_env()      { [ "$("$stub" --mode simple | head -1)" = "mode=simple" ]; }
# The mode variable is the wrapper's alone: turbo in the caller's environment asks the engine for nothing in simple mode.
t_env_forced() { VGPU_ENTERPRISE_LICENSE='' cleanenv VGPU_ENTERPRISE_MODE=turbo HOME="$work/nohome" "$stub" --mode simple >"$work/out" 2>"$work/err" &&
                 has mode=simple && has tcexact=unset && has hostgpu=unset && [ ! -s "$work/err" ] &&
                 [ "$(VGPU_ENTERPRISE_MODE=turbo "$stub" x | head -1)" = "mode=simple" ]; }
# A relative XDG_CACHE_HOME is ignored: the cache goes under HOME, nothing under the current directory.
t_cache_relative() { mkdir -p "$work/cwd"; ( cd "$work/cwd" && cleanenv XDG_CACHE_HOME=rel HOME="$work/h" "$stub" --mode simple >"$work/out" ) &&
                 has "memodir=$work/h/.cache/pantheonsim-turbo/memo" && [ -z "$(ls -A "$work/cwd")" ]; }
# The cache of an install from before the rename (<cache>/pantheonsim-enterprise/memo) is moved to the new place once, with its entries;
# when the new one exists the old one is left alone.
t_cache_old_moved() { rm -rf "$work/cache"; mkdir -p "$work/cache/pantheonsim-enterprise/memo"; echo kept > "$work/cache/pantheonsim-enterprise/memo/entry"
                 VGPU_ENTERPRISE_LICENSE='' cleanenv "$stub" --mode simple >"$work/out" 2>"$work/err" &&
                 has "memodir=$work/cache/pantheonsim-turbo/memo" && [ "$(cat "$work/cache/pantheonsim-turbo/memo/entry")" = kept ] &&
                 [ ! -e "$work/cache/pantheonsim-enterprise/memo" ] && [ ! -s "$work/err" ]; }
t_cache_new_first() { rm -rf "$work/cache"; mkdir -p "$work/cache/pantheonsim-enterprise/memo" "$work/cache/pantheonsim-turbo/memo"
                 echo old > "$work/cache/pantheonsim-enterprise/memo/entry"
                 VGPU_ENTERPRISE_LICENSE='' cleanenv "$stub" --mode simple >"$work/out" 2>"$work/err" &&
                 has "memodir=$work/cache/pantheonsim-turbo/memo" && [ ! -e "$work/cache/pantheonsim-turbo/memo/entry" ] &&
                 [ "$(cat "$work/cache/pantheonsim-enterprise/memo/entry")" = old ]; local r=$?; rm -rf "$work/cache"; return $r; }
# Run through a link (the tarball's bin/ links, vgpu-enterprise and its vgpu-turbo alias): vgpu is the one beside the real file, never one beside the link.
t_symlink()  { mkdir -p "$work/bin"; ln -sf ../vgpu-enterprise "$work/bin/vgpu-enterprise"; ln -sf ../vgpu-enterprise "$work/bin/vgpu-turbo"
               printf '#!/bin/sh\necho wrong\n' > "$work/bin/vgpu"; chmod +x "$work/bin/vgpu"
               [ "$("$work/bin/vgpu-enterprise" x | head -1)" = "mode=simple" ] && [ "$(cd "$work/bin" && ./vgpu-enterprise x | head -1)" = "mode=simple" ] &&
               [ "$("$work/bin/vgpu-turbo" x | head -1)" = "mode=simple" ]; }
t_order()    { [ "$("$stub" --mode simple a --b 'c d' e | grep '^arg=' | tr '\n' ' ')" = "arg=a arg=--b arg=c d arg=e " ]; }
t_real()     { [ "$("$ent" info --gpu nvidia/h100 --json)" = "$("$dir/vgpu" info --gpu nvidia/h100 --json)" ]; }
t_real_turbo(){ mkdir -p "$work/c2"; [ "$(XDG_CACHE_HOME="$work/c2" VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent "$ent" --mode turbo info --gpu nvidia/h100 --json 2>/dev/null)" = "$("$dir/vgpu" info --gpu nvidia/h100 --json)" ]; }
# `vgpu run` points Triton at bin/vgpu-ptxas beside the vgpu it runs from; the wrapper's directory must have it, or Triton under the
# wrapper assembles real cubins (round 26: Qwen4's FP8 kernels then missed their host paths and hit an undecoded SASS opcode).
# bin/vgpu-ptxas must be there in every build; `vgpu run` is checked too where the build has the simulator's libcuda (./shim),
# which the CI build does not.
t_ptxas()    { local want; want="$(readlink -f "$dir")/bin/vgpu-ptxas"; \
               [ -x "$want" ] || { echo "     no executable $want" >&2; return 1; }; \
               [ -e "$dir/shim/libcuda.so.1" ] || { echo "     (no shim/libcuda.so.1 in this build: vgpu run not checked)" >&2; return 0; }; \
               env -u TRITON_PTXAS_PATH -u TRITON_PTXAS_BLACKWELL_PATH "$ent" --mode simple run --gpu nvidia/a10 --print-env /bin/true >"$work/out" 2>&1; \
               if grep -qF "TRITON_PTXAS_PATH=$want" "$work/out" && grep -qF "TRITON_PTXAS_BLACKWELL_PATH=$want" "$work/out"; then return 0; fi; \
               { echo "want $want"; grep -i ptxas "$work/out" || tail -5 "$work/out"; } | sed 's/^/     /' >&2; return 1; }
# The version is written once, in project() of CMakeLists.txt; a release is named after it (docs/release.md).
t_version()  { local v; v=$(sed -nE 's/^project\(.* VERSION ([0-9.]+).*/\1/p' "$(dirname "$0")/../CMakeLists.txt"); \
               [ -n "$v" ] && [ "$("$stub" --version | head -1)" = "vgpu-enterprise $v" ] && "$stub" --version | grep -q '^arg=--version$'; }
t_missing()  { local d; d=$(mktemp -d); cp "$ent" "$d/"; "$d/vgpu-enterprise" x >"$work/out" 2>&1; local r=$?; rm -rf "$d"; [ $r -ne 0 ] && grep -q vgpu "$work/out"; }

check mode_default t_default
check mode_simple_matches_vgpu t_parity
check mode_bogus_rejected t_bogus
check mode_missing_value t_novalue
check flags_after_first_argument_passed_on t_after_first
check flags_in_either_order t_flag_order
check flags_repeated_last_wins t_flag_repeat
check mode_equals_form t_equals
check mode_empty_value t_empty
check mode_old_names_rejected t_old_names
check simple_env_and_no_license t_simple_env
check simple_ignores_card t_simple_card
check turbo_env_with_card t_turbo_card
check turbo_policy_keeps_user_settings t_policy_user_wins
check turbo_env_without_card t_turbo_nocard
check turbo_equals_form t_turbo_equals
check turbo_quiet t_turbo_quiet
check turbo_needs_license t_turbo_license
check turbo_keeps_user_settings t_user_wins
check simple_keeps_user_settings t_user_wins_simple
check simple_clears_result_switches t_simple_clears
check turbo_passes_result_switches_on t_turbo_passes
check simple_without_cache_location t_nocache
check mode_env t_env
check mode_variable_from_caller_ignored t_env_forced
check cache_relative_path_ignored t_cache_relative
check cache_old_dir_moved_to_new t_cache_old_moved
check cache_new_dir_beats_old t_cache_new_first
check runs_through_a_link t_symlink
check args_order_and_spacing t_order
check args_passthrough_real t_real
check args_passthrough_real_turbo t_real_turbo
check version_from_cmake t_version
check missing_vgpu t_missing
check triton_ptxas_beside_wrapper t_ptxas
exit $fail
