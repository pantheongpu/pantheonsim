#!/bin/bash
# run_m1.sh -- M1 end to end, driven from the WSL side (text work only here; every compile and run is remote):
#   1. regenerate the shim's generated code from table/xv_table.tsv
#   2. A10G (nvcc 13.2): build the CUDA tests with `-cudart shared`, run them natively -> results/native/*.out
#   3. server2 (RX 6800): build libcudart.so.13 + libcuda.so.1 with g++ against ROCm 7.2, check the exports against
#      the table, run the same binaries with LD_LIBRARY_PATH=shim -> results/amd/*.out, compare with the native output
#   4. delete /tmp/xvendor-int/m1 on server2 (KEEP=1 keeps it) and the scratch copy of the binaries
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
AWS_INSTANCE=${AWS_INSTANCE:-i-0xxxxxxxxxxxxxxxx}
IP=${NVIP:-$(aws --profile pantheon ec2 describe-instances --region us-east-1 --instance-ids $AWS_INSTANCE --query "Reservations[0].Instances[0].PublicIpAddress" --output text)}
NV="ssh -i $HOME/.ssh/id_rsa -o StrictHostKeyChecking=no ubuntu@$IP"
NVSCP="scp -q -i $HOME/.ssh/id_rsa"
R=user@server2
D=/tmp/xvendor-int/m1
STAGE=$(mktemp -d /tmp/xvm1stage.XXXXXX)
mkdir -p "$HERE/results/native" "$HERE/results/amd"
TESTS="vectorAdd streams_events reduce props errors partial unsupported driver_vadd args misc vectorAdd_static vectorAdd_sass probe_run printf_test timers"
fail=0

echo "== 1. generate"
python3 "$HERE/table/xvtable.py" gen -o "$HERE/shim/xv_gen_rt.inc" --api rt
python3 "$HERE/table/xvtable.py" gen -o "$HERE/shim/xv_gen_drv.inc" --api drv

echo "== 2. A10G: build and run natively ($IP)"
$NV 'mkdir -p ~/xv-int/m1' && $NVSCP "$HERE"/cuda_tests/* ubuntu@$IP:xv-int/m1/
$NV 'cd ~/xv-int/m1 && export PATH=/usr/local/cuda-13.2/bin:$PATH && for t in vectorAdd streams_events reduce props errors partial unsupported args misc probe_run printf_test timers; do nice nvcc -O3 -cudart shared -gencode arch=compute_80,code=[sm_80,compute_80] $t.cu -o $t || exit 1; done; nvcc -O3 -gencode arch=compute_80,code=[sm_80,compute_80] vectorAdd.cu -o vectorAdd_static || exit 1; nvcc -O3 -cudart shared -gencode arch=compute_80,code=sm_80 vectorAdd.cu -o vectorAdd_sass || exit 1; ldd vectorAdd_static | grep -c cudart | sed "s/^/vectorAdd_static links libcudart.so: /"; gcc -O1 driver_vadd.c -I/usr/local/cuda-13.2/include -L/usr/local/cuda-13.2/lib64/stubs -lcuda -o driver_vadd || exit 1; for t in vectorAdd streams_events reduce; do echo "$t ldd: $(ldd $t | grep -E "cudart|libcuda")"; done' | tee "$HERE/results/build_a10g.log"
for t in $TESTS; do
  $NVSCP ubuntu@$IP:xv-int/m1/$t "$STAGE/$t"
  $NV "cd ~/xv-int/m1 && timeout -s KILL 60 ./$t" > "$HERE/results/native/$t.out" 2> "$HERE/results/native/$t.err"; echo "rc=$?" >> "$HERE/results/native/$t.err"
done
$NV "cd ~/xv-int/m1 && timeout -s KILL 60 ./reduce 64" > "$HERE/results/native/reduce_64.out" 2>&1
$NV "cd ~/xv-int/m1 && timeout -s KILL 60 ./reduce 32" > "$HERE/results/native/reduce_32.out" 2>&1
$NV nvidia-smi -L | head -1 > "$HERE/results/native/device.txt"

echo "== 3. server2: build shim, run on the RX 6800"
ssh $R "uptime; free -m | sed -n 2p; rm -rf $D; mkdir -p $D/{shim,translator,scripts,table,bin}"
scp -q "$HERE"/shim/* $R:$D/shim/ && scp -q -r "$HERE/ptx2gcn.py" "$HERE/ptxtrans" $R:$D/translator/ && scp -q "$HERE"/scripts/*.sh "$HERE"/scripts/*.py $R:$D/scripts/ && scp -q "$HERE/table/xv_table.tsv" $R:$D/table/ && scp -q "$HERE/results/vocab_hipcc.txt" $R:$D/scripts/ && scp -q "$STAGE"/* $R:$D/bin/
ssh $R "cd $D && ./scripts/build_shim.sh shim lib 2>&1 | grep -v '^-rwx'; ./scripts/check_exports.sh lib" 2>&1 | tee "$HERE/results/build_amd.log"
ssh $R "cd $D && echo 'ldd vectorAdd (LD_LIBRARY_PATH=lib):' && LD_LIBRARY_PATH=$D/lib ldd bin/vectorAdd | grep -E 'cudart|amdhip'; rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -3" | tee "$HERE/results/ldd_amd.txt"
for t in $TESTS; do
  ssh $R "cd $D && ./scripts/on_amd.sh ./bin/$t" > "$HERE/results/amd/$t.out" 2> "$HERE/results/amd/$t.err"; echo "rc=$?" >> "$HERE/results/amd/$t.err"
done
ssh $R "cd $D && ./scripts/on_amd.sh ./bin/reduce 64" > "$HERE/results/amd/reduce_64.out" 2>&1
ssh $R "cd $D && ./scripts/on_amd.sh ./bin/reduce 32" > "$HERE/results/amd/reduce_32.out" 2>&1
# timing measured on the AMD box itself: cold = empty translation cache (python + opt + llc + lld), warm = cache hit
ssh $R "cd $D && rm -rf cache && for i in cold warm; do /usr/bin/time -f \"vectorAdd \$i cache: %es\" ./scripts/on_amd.sh ./bin/vectorAdd > /dev/null; done; rm -rf cache; /usr/bin/time -f \"streams_events cold cache: %es\" ./scripts/on_amd.sh ./bin/streams_events > /dev/null" 2>&1 | tee "$HERE/results/timing.txt"

# which exported calls did each test make? (XV_TRACE prints one "xvendor: <name>" line per call) -> table `tests` column
mkdir -p "$HERE/results/trace"; rm -f "$HERE/results/trace"/*.calls
for t in vectorAdd streams_events reduce props errors partial unsupported driver_vadd args misc vectorAdd_static; do
  ssh $R "cd $D && XV_TRACE=1 ./scripts/on_amd.sh ./bin/$t 2>&1 >/dev/null" | sed -n 's/^xvendor: \([A-Za-z_][A-Za-z_0-9]*\)$/\1/p' | sort -u > "$HERE/results/trace/$t.calls"
done

echo "== compare (stdout, native A10G vs shim on the RX 6800)"
{
for t in vectorAdd streams_events reduce errors driver_vadd args misc reduce_64 reduce_32 printf_test timers; do
  if diff -q "$HERE/results/native/$t.out" "$HERE/results/amd/$t.out" > /dev/null; then echo "IDENTICAL  $t"; else echo "DIFFERENT  $t"; diff "$HERE/results/native/$t.out" "$HERE/results/amd/$t.out"; fail=1; fi
done
echo "--- props (device-specific by design): native vs shim"; diff -y -W 120 "$HERE/results/native/props.out" "$HERE/results/amd/props.out"
echo "--- unsupported: shim must return 801 for both calls and print each name once on stderr"
grep -q 'cudaGraphCreate -> 801 801' "$HERE/results/amd/unsupported.out" && grep -q 'cudaStreamBeginCapture -> 801' "$HERE/results/amd/unsupported.out" && echo "OK  stdout" || { echo "FAIL stdout"; fail=1; }
[ "$(grep -c 'unsupported CUDA call cudaGraphCreate' "$HERE/results/amd/unsupported.err")" = 1 ] && echo "OK  name printed once" || { echo "FAIL stderr"; fail=1; }
echo "--- negative results (expected to fail on the shim; native passes)"
echo "--- static cudart (nvcc default, M1b merged): must now RUN and match the A10G byte for byte (this was a negative result before m1-static-cudart was merged)"
diff -q "$HERE/results/native/vectorAdd_static.out" "$HERE/results/amd/vectorAdd_static.out" > /dev/null && grep -q 'Test PASSED' "$HERE/results/amd/vectorAdd_static.out" && echo "OK  static cudart (nvcc default): runs through the shim, output identical to the A10G" || { echo "FAIL static check"; fail=1; }
grep -q 'no PTX entry' "$HERE/results/amd/vectorAdd_sass.err" && grep -q 'cudaErrorNoKernelImageForDevice' "$HERE/results/amd/vectorAdd_sass.err" && echo "OK  SASS-only fatbin: reported as no kernel image, not run" || { echo "FAIL sass check"; fail=1; }
echo "--- partial: vadd must pass, the %gridid kernel must be reported not supported"
grep -q 'vadd: launch=0 sync=0 mismatches=0' "$HERE/results/amd/partial.out" && grep -q 'counter: launch error=801' "$HERE/results/amd/partial.out" && echo "OK" || { echo "FAIL"; fail=1; }
cat "$HERE/results/amd/partial.err"
echo "--- probe_run: the 15 typical nvcc kernels (results/translator_probe.txt: 5 of 15 translated before the merge), native A10G vs shim on the RX 6800"
python3 "$HERE/scripts/probe_compare.py" "$HERE/results/native/probe_run.out" "$HERE/results/amd/probe_run.out" "$HERE/results/amd/probe_run.err"
} > "$HERE/results/compare.txt"; cat "$HERE/results/compare.txt"
grep -qE "^(DIFFERENT|FAIL)" "$HERE/results/compare.txt" && fail=1

echo "== 4. cleanup"
[ "${KEEP:-0}" = 1 ] || { ssh $R "rm -rf $D; ls /tmp/xvendor-int/m1 2>&1 | head -1"; rm -rf "$STAGE"; }
echo "fail=$fail"
exit $fail
