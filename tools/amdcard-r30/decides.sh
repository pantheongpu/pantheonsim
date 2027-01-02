#!/usr/bin/env bash
# decides.sh <reps>: each program native on the RX 6800, simulated (rx6800 profile, simple), simulated turbo card-less, and with
# VGPU_HOST_GPU_AMD=1 when ROW_AMD=1. Wall seconds per run; one line per run in results.tsv. VGPU_THREADS=8 (a shared box).
set -u
R=~/r30-amdcard; P=$R/probe/bin; V=$R/build/vgpu
reps=${1:-3}; out=${OUT:-$R/results.tsv}
export VGPU_THREADS=${VGPU_THREADS:-8}
progs=(
 "vadd|$P/vadd 4194304 20"
 "gemm512|$P/gemm 512 3"
 "rbgemm512|$P/rbgemm 512 3"
 "stencil|$P/stencil 256 20"
 "softmax|$P/softmax 2048 2"
 "rope_fast|$P/rope_fast 16 4"
 "kernel_sums|$P/kernel_sums 2048 1024"
 "gelu_tanh|$P/gelu_tanh 1048576 4"
)
[[ -n ${ONLY:-} ]] && progs=($(printf '%s\n' "${progs[@]}" | grep -E "^(${ONLY})\|" | tr ' ' '#'))
run() {  # run <row> <name> <cmd...>
  local row=$1 name=$2; shift 2
  local t0=$(date +%s.%N)
  local o; o=$(timeout -s KILL ${TMO:-1800} "$@" 2>$R/last.err); local rc=$?
  local t1=$(date +%s.%N)
  local s=$(grep -h "^amdcard:" $R/last.err | tail -1)
  printf '%s\t%s\t%.3f\t%s\t%s\t%s\n' "$name" "$row" "$(echo "$t1 - $t0" | bc)" "$rc" "$(echo "$o" | tail -1)" "$s" | tee -a "$out"
}
for i in $(seq 1 $reps); do
  for pg in "${progs[@]}"; do
    pg=${pg//#/ }; name=${pg%%|*}; cmd=${pg#*|}
    [[ ${SKIP_NATIVE:-0} == 1 ]] || HIP_VISIBLE_DEVICES=0 run native "$name" $cmd
    [[ ${SKIP_SIM:-0} == 1 ]] || LD_LIBRARY_PATH=/opt/rocm-7.2.0/lib run sim_simple "$name" $V run --preload --gpu amd/rx6800 $cmd
    [[ ${SKIP_SIM:-0} == 1 ]] || VGPU_ENTERPRISE_MODE=turbo LD_LIBRARY_PATH=/opt/rocm-7.2.0/lib run sim_turbo "$name" $V run --preload --gpu amd/rx6800 $cmd
    [[ ${AA:-0} == 1 ]] && VGPU_ENTERPRISE_MODE=turbo LD_LIBRARY_PATH=/opt/rocm-7.2.0/lib run sim_turbo_aa "$name" $V run --preload --gpu amd/rx6800 $cmd
    [[ ${ROW_AMD:-0} == 1 ]] && VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_AMD=1 LD_LIBRARY_PATH=/opt/rocm-7.2.0/lib run turbo_amdcard "$name" $V run --preload --gpu amd/rx6800 $cmd
    [[ ${ROW_VERIFY:-0} == 1 ]] && VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_VERIFY=1 LD_LIBRARY_PATH=/opt/rocm-7.2.0/lib run amdcard_verify "$name" $V run --preload --gpu amd/rx6800 $cmd
  done
done
