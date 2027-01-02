#!/usr/bin/env bash
# stage1: health check, probes, programs, engine build. Each step waits for an idle box (idle.sh, every 5 min). Stops on any amdgpu error.
R=~/r30-amdcard; cd $R/probe
log() { echo "$(date -u +%H:%M:%S) $*"; }
waitidle() { until ./idle.sh; do log "busy, waiting 5 min"; sleep 300; done; }
dm0=$(sudo -n dmesg | wc -l)
gpucheck() { local e; e=$(sudo -n dmesg | tail -n +$((dm0+1)) | grep -iE "amdgpu.*(fault|error|timeout|hang|reset|fail)|kfd.*(fault|error)"); if [[ -n $e ]]; then log "AMDGPU ERROR: $e"; log STOP; exit 3; fi; }
waitidle
log "health: compiling vadd"
nice -n 10 /opt/rocm-7.2.0/bin/hipcc -O2 --offload-arch=gfx1030 --offload-arch=gfx1031 vadd.cpp -o bin_vadd_health || { log "hipcc failed"; exit 1; }
for d in 0 1; do HIP_VISIBLE_DEVICES=$d timeout -s KILL 60 ./bin_vadd_health 1048576 1; log "vadd dev $d rc=$?"; done
gpucheck
log "building programs"; bash ./build-progs.sh 2>&1 | tail -3; gpucheck
log "vmmprobe dev0"; HIP_VISIBLE_DEVICES=0 timeout -s KILL 120 ./bin/vmmprobe; log "rc=$?"; gpucheck
log "vmmprobe dev0 1TiB window"; HIP_VISIBLE_DEVICES=0 VMM_SIZE=1 timeout -s KILL 120 ./bin/vmmprobe 0x200000000000 big; log "rc=$?"; gpucheck
waitidle
log "engine build start"; bash ./build-engine.sh; log "engine build rc=$?"
log DONE
