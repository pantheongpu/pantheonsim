#!/usr/bin/env bash
# stage2: after stage1's DONE, the decides measurement (native / sim simple / sim turbo / A-A), one rep at a time, each after an idle check.
R=~/r30-amdcard; cd $R/probe
log() { echo "$(date -u +%H:%M:%S) $*"; }
until grep -q "DONE\|STOP" $R/stage1.log; do sleep 60; done
grep -q STOP $R/stage1.log && { log "stage1 stopped"; exit 1; }
[[ -x $R/build/vgpu ]] || { log "no vgpu binary"; exit 1; }
dm0=$(sudo -n dmesg | wc -l)
for rep in 1 2 3; do
  until ./idle.sh; do log "busy, waiting 5 min"; sleep 300; done
  log "rep $rep"; OUT=$R/decides.tsv AA=1 TMO=900 bash ./decides.sh 1
  e=$(sudo -n dmesg | tail -n +$((dm0+1)) | grep -iE "amdgpu.*(fault|error|timeout|hang|reset|fail)")
  [[ -n $e ]] && { log "AMDGPU ERROR: $e"; log STOP; exit 3; }
done
log DONE2
