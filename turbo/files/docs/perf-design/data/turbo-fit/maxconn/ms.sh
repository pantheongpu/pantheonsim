# multi-stream samples: turbo with the queue count old (1 set by the user, as turbo kept it before), new, none (empty); 3 runs each, medians; output with numbers normalised compared
cd ~/ent-maxconn/corp/ms
B=$HOME/ent-maxconn/engine/build
for p in 0_Introduction/simpleStreams 0_Introduction/simpleHyperQ 0_Introduction/asyncAPI 3_CUDA_Features/StreamPriorities 0_Introduction/simpleMultiCopy 0_Introduction/cudaOpenMP 2_Concepts_and_Techniques/streamOrderedAllocation 0_Introduction/UnifiedMemoryStreams 0_Introduction/simpleCallback; do
  n=$(basename $p); declare -A T
  for f in old new none; do T[$f]=""; done
  for rep in 1 2 3; do
    for f in old new none; do
      case $f in old) E="CUDA_DEVICE_MAX_CONNECTIONS=1";; new) E="X_=1";; none) E="CUDA_DEVICE_MAX_CONNECTIONS=";; esac
      s=$(date +%s.%N)
      env $E VGPU_GPU=nvidia/a10g VGPU_THREADS=4 VGPU_QUIET=1 VGPU_HOST_GPU=turbo LD_LIBRARY_PATH=$B/shim timeout 300 ./$p/$n > /tmp/ms_$n.$f.$rep.out 2>&1; rc=$?
      e=$(date +%s.%N)
      T[$f]="${T[$f]} $(echo "$e - $s" | bc)"
      sed -E 's/[0-9]+(\.[0-9]+)?//g' /tmp/ms_$n.$f.$rep.out > /tmp/ms_$n.$f.$rep.norm
      echo $rc > /tmp/ms_$n.$f.$rep.rc
    done
  done
  med() { echo $1 | tr ' ' '\n' | sort -n | sed -n 2p; }
  same_on=$(cmp -s /tmp/ms_$n.old.1.norm /tmp/ms_$n.new.1.norm && echo yes || echo NO); same_on2=$(cmp -s /tmp/ms_$n.old.1.norm /tmp/ms_$n.none.1.norm && echo yes || echo NO)
  echo "$n rc=$(cat /tmp/ms_$n.old.1.rc)/$(cat /tmp/ms_$n.new.1.rc)/$(cat /tmp/ms_$n.none.1.rc) wall old $(med "${T[old]}") new $(med "${T[new]}") none $(med "${T[none]}") same_text_old_new=$same_on old_none=$same_on2"
done
