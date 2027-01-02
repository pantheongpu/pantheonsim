#!/usr/bin/env bash
# `vgpu --mode simple|turbo`: the flag is taken off the command line, the engine sees the mode, and no --mode leaves the
# environment alone.   tests/cli/run_mode.sh <vgpu>
set -u
vgpu=${1:?path of vgpu}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
export HOME="$tmp/home" XDG_CACHE_HOME="$tmp/cache" VGPU_ENTERPRISE_NVIDIA_DEV="$tmp/no-card"
unset VGPU_ENTERPRISE_MODE VGPU_TC_EXACT VGPU_MEMO VGPU_JIT VGPU_HOST_GPU VGPU_QUIET
show='echo "mode=${VGPU_ENTERPRISE_MODE-unset} tc=${VGPU_TC_EXACT-unset} memo=${VGPU_MEMO-unset} host=${VGPU_HOST_GPU-unset} args=$*"'
fail=0
check() { # name expected-substring rc-expected command...
  local name=$1 want=$2 rc_want=$3; shift 3
  "$@" > "$tmp/out" 2> "$tmp/err"; local rc=$?
  if [[ $rc -ne $rc_want ]] || ! grep -qF -- "$want" "$tmp/out" "$tmp/err"; then
    echo "FAIL $name: rc $rc (want $rc_want), wanted '$want'"; sed 's/^/    /' "$tmp/out" "$tmp/err"; fail=1
  else echo "ok   $name"; fi
}
check no_mode        "mode=unset tc=unset memo=unset host=unset args=a b" 0 "$vgpu" run sh -c "$show" sh a b
check simple         "mode=simple tc=unset memo=1 host=unset args=a" 0 "$vgpu" --mode simple run sh -c "$show" sh a
check turbo          "mode=turbo tc=0 memo=1 host=unset args=a" 0 "$vgpu" --mode turbo run sh -c "$show" sh a
check turbo_equals   "mode=turbo tc=0" 0 "$vgpu" --mode=turbo run sh -c "$show" sh
check turbo_notice   "vgpu: turbo mode: results may differ from simple mode" 0 "$vgpu" --mode turbo run sh -c "$show" sh
check later_is_the_programs "mode=unset tc=unset memo=unset host=unset args=--mode turbo" 0 "$vgpu" run sh -c "$show" sh --mode turbo
check simple_clears  "mode=simple tc=unset" 0 env VGPU_TC_EXACT=0 "$vgpu" --mode simple run sh -c "$show" sh
check bad_value      "--mode must be simple or turbo, got 'fast'" 2 "$vgpu" --mode fast run true
check no_value       "--mode needs a value" 2 "$vgpu" --mode
VGPU_QUIET=1 "$vgpu" --mode turbo run sh -c "$show" sh > "$tmp/out" 2> "$tmp/err"
grep -q 'turbo mode' "$tmp/err" && { echo "FAIL quiet: the notice was printed under VGPU_QUIET=1"; fail=1; } || echo "ok   quiet"
# Where the card is looked for: Linux's /dev/nvidiactl, or under WSL2 /dev/dxg with the Windows driver's libcuda.
fit='echo "host=${VGPU_HOST_GPU-unset} fit=${VGPU_HOST_GPU_FIT-unset}"'
unset VGPU_HOST_GPU_FIT
under() { local root="$tmp/root-$1"; shift; mkdir -p "$root"; local f; for f in "$@"; do mkdir -p "$root${f%/*}"; : > "$root$f"; done; echo "$root"; }
on() { env -u VGPU_ENTERPRISE_NVIDIA_DEV VGPU_ENTERPRISE_DEV_ROOT="$@" "$vgpu" --mode turbo run sh -c "$fit"; }
check card_none      "host=unset fit=unset" 0 on "$(under none)"
check card_linux     "host=turbo fit=unset" 0 on "$(under linux /dev/nvidiactl)"
check card_wsl       "host=turbo fit=0"     0 on "$(under wsl /dev/dxg /usr/lib/wsl/lib/libcuda.so.1)"
check card_wsl_other "host=unset fit=unset" 0 on "$(under wslamd /dev/dxg)"
check card_wsl_said  "kernels run on the host GPU" 0 on "$(under wsl2 /dev/dxg /usr/lib/wsl/lib/libcuda.so.1)"
check card_own_fit   "host=turbo fit=1"     0 env VGPU_HOST_GPU_FIT=1 bash -c "$(declare -f on); vgpu='$vgpu' fit='$fit'; on '$(under wsl3 /dev/dxg /usr/lib/wsl/lib/libcuda.so.1)'"
exit $fail
