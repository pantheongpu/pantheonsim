#!/bin/bash
# run_m1b.sh -- M1b end to end: default-built (static cudart) nvcc binaries on the RX 6800 through the shim, compared
# byte for byte with the same binaries on the A10G. Driven from the WSL side (text work only; every compile and run is remote).
#   1. regenerate the shim's generated code from table/xv_table.tsv
#   2. A10G (nvcc 13.2): build every test with nvcc's DEFAULT (static cudart, no -cudart shared) and run it natively
#      -> results/native_static/*.out ; also the M1 shared-runtime builds, as a regression for the other path
#   3. server2 (RX 6800): build libcudart.so.13 + libcuda.so.1, run the same binaries with LD_LIBRARY_PATH=shim
#      -> results/amd_static/*.out, compare
#   4. delete /tmp/xvendor-m1b on server2 (KEEP=1 keeps it)
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
AWS_INSTANCE=${AWS_INSTANCE:-i-0xxxxxxxxxxxxxxxx}
IP=${NVIP:-$(aws --profile pantheon ec2 describe-instances --region us-east-1 --instance-ids $AWS_INSTANCE --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)}
NV="ssh -i $HOME/.ssh/id_rsa -o StrictHostKeyChecking=no ubuntu@$IP"
NVSCP="scp -q -i $HOME/.ssh/id_rsa"
R=user@server2
D=/tmp/xvendor-m1b
NVD=xv-m1b
STAGE=$(mktemp -d /tmp/xvm1bstage.XXXXXX)
RES=$HERE/results
mkdir -p "$RES/native_static" "$RES/amd_static" "$RES/native_shared" "$RES/amd_shared"
STATIC="vectorAdd streams_events reduce args misc props errors partial unsupported reset_reuse threads symbol"
SHARED="vectorAdd streams_events reduce args misc errors"
fail=0

echo "== 1. generate"
python3 "$HERE/table/xvtable.py" gen -o "$HERE/shim/xv_gen_rt.inc" --api rt
python3 "$HERE/table/xvtable.py" gen -o "$HERE/shim/xv_gen_drv.inc" --api drv

echo "== 2. A10G: build (nvcc default = static cudart) and run natively ($IP)"
$NV "mkdir -p ~/$NVD" && $NVSCP "$HERE"/cuda_tests/* ubuntu@$IP:$NVD/
$NV "cd ~/$NVD && export PATH=/usr/local/cuda-13.2/bin:\$PATH && for t in $STATIC; do nice nvcc -O3 -gencode arch=compute_80,code=[sm_80,compute_80] \$t.cu -o \${t}_static -Xcompiler -pthread || exit 1; done; nice nvcc vectorAdd.cu -o vectorAdd_nvccdefault || exit 1; for t in $SHARED; do nice nvcc -O3 -cudart shared -gencode arch=compute_80,code=[sm_80,compute_80] \$t.cu -o \${t}_shared || exit 1; done; gcc -O1 driver_vadd.c -I/usr/local/cuda-13.2/include -L/usr/local/cuda-13.2/lib64/stubs -lcuda -o driver_vadd || exit 1; for t in vectorAdd_static reduce_static vectorAdd_nvccdefault; do echo \"\$t libcudart in ldd: \$(ldd \$t | grep -c cudart)\"; done" | tee "$RES/build_a10g_static.log"
for t in $STATIC vectorAdd_nvccdefault; do
  b=${t}_static; [ "$t" = vectorAdd_nvccdefault ] && b=$t
  $NVSCP ubuntu@$IP:$NVD/$b "$STAGE/$b"
  $NV "cd ~/$NVD && timeout -s KILL 60 ./$b" > "$RES/native_static/$t.out" 2> "$RES/native_static/$t.err"; echo "rc=$?" >> "$RES/native_static/$t.err"
done
for t in $SHARED; do
  $NVSCP ubuntu@$IP:$NVD/${t}_shared "$STAGE/${t}_shared"
  $NV "cd ~/$NVD && timeout -s KILL 60 ./${t}_shared" > "$RES/native_shared/$t.out" 2> "$RES/native_shared/$t.err"
done
$NV "cd ~/$NVD && gcc -O1 dark_tables.c -o dark_tables -ldl" && $NVSCP ubuntu@$IP:$NVD/dark_tables "$STAGE/dark_tables" && $NV "cd ~/$NVD && timeout -s KILL 60 ./dark_tables" > "$RES/native_shared/dark_tables.out" 2>&1
$NVSCP ubuntu@$IP:$NVD/driver_vadd "$STAGE/driver_vadd"
$NV "cd ~/$NVD && timeout -s KILL 60 ./driver_vadd" > "$RES/native_shared/driver_vadd.out" 2>&1

echo "== 3. server2: build shim, run on the RX 6800"
ssh $R "uptime; free -m | sed -n 2p; rm -rf $D; mkdir -p $D/{shim,translator,scripts,table,bin,out}"
scp -q "$HERE"/shim/* $R:$D/shim/ && scp -q -r "$HERE/ptx2gcn.py" "$HERE/ptxtrans" $R:$D/translator/ && scp -q "$HERE"/scripts/*.sh "$HERE"/scripts/*.py $R:$D/scripts/ && scp -q "$HERE/results/vocab_hipcc.txt" $R:$D/scripts/ && scp -q "$HERE/table/xv_table.tsv" $R:$D/table/ && scp -q "$STAGE"/* $R:$D/bin/
ssh $R "cd $D && ./scripts/build_shim.sh shim lib 2>&1 | grep -v '^-rwx'; ./scripts/check_exports.sh lib" 2>&1 | tee "$RES/build_amd_static.log"
ssh $R "cd $D && echo 'ldd vectorAdd_static (LD_LIBRARY_PATH=lib):' && LD_LIBRARY_PATH=$D/lib ldd bin/vectorAdd_static | grep -E 'cudart|cuda|amdhip' ; echo '(no libcudart/libcuda in the static binary: it dlopens libcuda.so.1 and finds the shim through LD_LIBRARY_PATH)'; rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -3" | tee "$RES/ldd_amd_static.txt"
for t in $STATIC; do
  ssh $R "cd $D && XV_ROOT=$D ./scripts/on_amd.sh ./bin/${t}_static" > "$RES/amd_static/$t.out" 2> "$RES/amd_static/$t.err"; echo "rc=$?" >> "$RES/amd_static/$t.err"
done
ssh $R "cd $D && XV_ROOT=$D ./scripts/on_amd.sh ./bin/vectorAdd_nvccdefault" > "$RES/amd_static/vectorAdd_nvccdefault.out" 2> "$RES/amd_static/vectorAdd_nvccdefault.err"; echo "rc=$?" >> "$RES/amd_static/vectorAdd_nvccdefault.err"
for t in $SHARED; do
  ssh $R "cd $D && XV_ROOT=$D ./scripts/on_amd.sh ./bin/${t}_shared" > "$RES/amd_shared/$t.out" 2> "$RES/amd_shared/$t.err"
done
ssh $R "cd $D && XV_ROOT=$D ./scripts/on_amd.sh ./bin/driver_vadd" > "$RES/amd_shared/driver_vadd.out" 2>&1
ssh $R "cd $D && XV_ROOT=$D ./scripts/on_amd.sh ./bin/dark_tables" > "$RES/amd_shared/dark_tables.out" 2> "$RES/amd_shared/dark_tables.err"
# which export-table slots / driver calls did the static runs touch? (XV_TRACE lines)
mkdir -p "$RES/trace_static"
for t in vectorAdd streams_events reduce args misc props errors reset_reuse threads; do
  ssh $R "cd $D && XV_TRACE=1 XV_ROOT=$D ./scripts/on_amd.sh ./bin/${t}_static 2>&1 >/dev/null" | grep -v 'cuGetProcAddress' | sed -n 's/^xvendor: \([A-Za-z_][A-Za-z_0-9]*\)$/\1/p; s/^xvendor: dark: \([a-z_0-9]*\).*/dark: \1/p' | sort | uniq -c | sort -rn > "$RES/trace_static/$t.calls"
done

echo "== compare (stdout, native A10G vs shim on the RX 6800)"
{
echo "--- static cudart (nvcc default): byte-identical stdout expected"
for t in vectorAdd vectorAdd_nvccdefault streams_events reduce args misc errors reset_reuse threads; do
  if diff -q "$RES/native_static/$t.out" "$RES/amd_static/$t.out" > /dev/null && grep -q 'rc=0' "$RES/amd_static/$t.err"; then echo "IDENTICAL  $t"; else echo "DIFFERENT  $t"; diff "$RES/native_static/$t.out" "$RES/amd_static/$t.out" | head -20; fail=1; fi
done
echo "--- props (device-specific by design): native vs shim"; diff -y -W 130 "$RES/native_static/props.out" "$RES/amd_static/props.out"
echo "--- unsupported (graphs): native 0/0/900, shim must answer 801 and say so on stderr"
cat "$RES/amd_static/unsupported.out"; cat "$RES/amd_static/unsupported.err"
echo "--- partial: vadd must pass, the atomic kernel is a translator gap (801), native computes both"
cat "$RES/amd_static/partial.out"; cat "$RES/amd_static/partial.err"
echo "--- symbol (cudaMemcpyToSymbol + __constant__): expected NOT to work; must be an error, not a wrong answer"
echo "native:"; cat "$RES/native_static/symbol.out"; echo "shim:"; cat "$RES/amd_static/symbol.out"; cat "$RES/amd_static/symbol.err"
echo "--- regression, shared runtime (M1 path) and driver-only program"
for t in $SHARED driver_vadd dark_tables; do
  if diff -q "$RES/native_shared/$t.out" "$RES/amd_shared/$t.out" > /dev/null; then echo "IDENTICAL  $t (shared)"; else echo "DIFFERENT  $t (shared)"; diff "$RES/native_shared/$t.out" "$RES/amd_shared/$t.out" | head -10; fi
done
} > "$RES/compare_static.txt"; cat "$RES/compare_static.txt"
grep -qE "^DIFFERENT" "$RES/compare_static.txt" && fail=1

echo "== 4. cleanup"
[ "${KEEP:-0}" = 1 ] || { ssh $R "rm -rf $D; ls $D 2>&1 | head -1"; rm -rf "$STAGE"; }
echo "fail=$fail"
exit $fail
