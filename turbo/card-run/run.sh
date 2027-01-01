#!/usr/bin/env bash
# The card run of the ported turbo on one A10G (docs/turbo-card-run.md). Usage: turbo/card-run/run.sh <enterprise-build-dir> [<no-layer-build-dir>]
# Needs: an NVIDIA card, nvcc, the enterprise build (shims in <build>/engine-build/shim, vgpu-enterprise, sign-license). Prints PASS/FAIL per item.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd)
build=$(cd "${1:?enterprise build dir}" && pwd); nolayer=${2:-}
shim=$build/engine-build/shim
work=$(mktemp -d /tmp/turbo-card-run.XXXXXX); trap 'rm -rf "$work"' EXIT
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
nvcc -std=c++17 -w -cudart shared -gencode arch=compute_90,code=compute_90 -gencode arch=compute_$cap,code=sm_$cap "$here/turbo_demo.cu" -o "$work/demo" || { echo "FAIL compile"; exit 1; }
fail=0; say() { echo "--- $*"; }
run() { # name, profile, extra env..., -- args
  local name=$1 gpu=$2; shift 2; local envs=(); while [[ $1 != -- ]]; do envs+=("$1"); shift; done; shift
  env VGPU_GPU=$gpu LD_LIBRARY_PATH=$shim "${envs[@]}" timeout -s KILL 900 "$work/demo" "$@" > "$work/$name.out" 2> "$work/$name.err"; echo "rc=$?" >> "$work/$name.out"
}
same() { diff -q "$work/$1.out" "$work/$2.out" > /dev/null; }
close() { python3 - "$work/$1.out" "$work/$2.out" "${3:-1e-5}" <<'PY'
import re,sys
a=open(sys.argv[1]).read().splitlines(); b=open(sys.argv[2]).read().splitlines(); tol=float(sys.argv[3]); bad=0
if len(a)!=len(b): sys.exit(1)
for x,y in zip(a,b):
    fx=re.findall(r'[-+0-9.eE]+',x); fy=re.findall(r'[-+0-9.eE]+',y)
    if re.sub(r'[-+0-9.eE]+','#',x)!=re.sub(r'[-+0-9.eE]+','#',y): bad+=1; continue
    for u,v in zip(fx,fy):
        try:
            u=float(u); v=float(v)
        except ValueError: continue
        if abs(u-v)>tol*max(1.0,abs(u)): bad+=1
sys.exit(1 if bad else 0)
PY
}
line() { grep -h "$2" "$work/$1.err" | head -${3:-3}; }

say "baseline: simulator only, simulated H100 (mode off)"
run sim nvidia/h100 -- big
cat "$work/sim.out"
say "turbo, simulated H100 on the A10G (any profile is allowed)"
run turbo nvidia/h100 VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 -- big
cat "$work/turbo.out"; grep -h -E '^host_gpu:|host_gpu_summary|host_gpu_turbo|host_gpu_fit|host_gpu_refusals|does not fit|launches ran' "$work/turbo.err" | head -14
ran=$(sed -n 's/^host_gpu: \([0-9]*\) launches ran on the card.*/\1/p' "$work/turbo.err" | tail -1)
if [[ ${ran:-0} -ge 10 ]]; then echo "PASS turbo offloads: $ran launches on the card"; else echo "FAIL turbo did not offload (ran=${ran:-0})"; fail=1; fi
if close sim turbo; then echo "PASS turbo output within tolerance of the simulator (rtol 1e-5)"; else echo "FAIL turbo output outside tolerance"; diff "$work/sim.out" "$work/turbo.out"; fail=1; fi
if grep -q 'does not fit the card' "$work/turbo.err" && grep -q 'big checksum' "$work/turbo.out"; then echo "PASS the 150 KiB shared-memory kernel stayed in the simulator ('does not fit the card') and still ran"; else echo "FAIL no fit fallback seen"; fail=1; fi

say "turbo verify: every launch on the card AND in the simulator, compared by tolerance"
run verify nvidia/h100 VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU=turbo VGPU_HOST_GPU_VERIFY=1 VGPU_HOST_GPU_LOG=1 -- big
grep -h -E 'host_gpu_turbo|host_gpu_outside|verify ' "$work/verify.err" | head -8
if same sim verify; then echo "PASS verify run output equals the simulator's to the byte"; else echo "FAIL verify run output differs"; fail=1; fi

say "turbo without the wrapper's mode: the gate"
run gate nvidia/h100 VGPU_HOST_GPU=turbo -- big
grep -h 'host_gpu:' "$work/gate.err" | head -2
if grep -q 'is a PantheonSim Enterprise feature' "$work/gate.err" && same sim gate; then echo "PASS turbo refused outside vgpu-enterprise --mode turbo, run simulated, output equals the simulator's"; else echo "FAIL gate"; fail=1; fi

say "exact mode, simulated A10G = the card (no 'big': it cannot run on this card)"
run simexact nvidia/a10g --; run exact nvidia/a10g VGPU_HOST_GPU=exact VGPU_HOST_GPU_LOG=1 --
grep -h -E '^host_gpu:|host_gpu_summary|host_gpu_turbo' "$work/exact.err" | head -6
cat "$work/exact.out"
if same simexact exact; then echo "PASS exact mode output identical to the simulator's (to the byte)"; else echo "FAIL exact differs"; diff "$work/simexact.out" "$work/exact.out"; fail=1; fi
run exactv nvidia/a10g VGPU_HOST_GPU=exact VGPU_HOST_GPU_VERIFY=1 --
line exactv 'host_gpu_verify' 1
if grep -q 'in_set_different=0' "$work/exactv.err"; then echo "PASS exact verify: no kernel of the exact set differs"; else echo "FAIL exact verify"; fail=1; fi

say "through the wrapper: vgpu-enterprise --mode turbo (test license)"
"$build/sign-license" --key "$root/tests/keys/test-private-key.hex" --id cardrun-1 --customer cardrun --expires 2099-12-31 --machines any --modes simple,turbo -o "$work/license" 2>&1
env VGPU_GPU=nvidia/h100 LD_LIBRARY_PATH=$shim VGPU_HOST_GPU_LOG=1 "$build/vgpu-enterprise" --mode turbo --license "$work/license" run "$work/demo" big > "$work/wrap.out" 2> "$work/wrap.err"; echo "rc=$?" >> "$work/wrap.out"
head -3 "$work/wrap.err"; grep -h 'launches ran on the card' "$work/wrap.err" | head -1
tail -4 "$work/wrap.out"

if [[ -n $nolayer ]]; then
  say "a build WITHOUT the turbo layer (-DVGPU_TURBO=OFF)"
  nl=$(cd "$nolayer" && pwd)
  env VGPU_GPU=nvidia/h100 VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU=turbo LD_LIBRARY_PATH=$nl/engine-build/shim "$work/demo" big > "$work/nolayer.out" 2> "$work/nolayer.err"; echo "rc=$?" >> "$work/nolayer.out"
  grep -h 'host_gpu' "$work/nolayer.err" | head -3
  if grep -q 'is not a mode (off or exact)' "$work/nolayer.err" && same sim nolayer; then echo "PASS without the layer VGPU_HOST_GPU=turbo is an unknown value: mode off, output equals the simulator's"; else echo "FAIL no-layer build did not refuse turbo"; fail=1; fi
  if strings "$nl/engine-build/vgpu" 2>/dev/null | grep -q -E 'host_gpu_turbo|TURBO_OFF'; then echo "FAIL turbo strings in the no-layer binary"; fail=1; else echo "PASS no turbo strings in the no-layer vgpu binary"; fi
fi
echo "result: $([[ $fail == 0 ]] && echo PASS || echo FAIL)"
exit $fail
