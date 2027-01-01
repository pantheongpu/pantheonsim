#!/bin/bash
# run_blas.sh -- M3 step 1 from WSL: headers -> table -> shim build on server2 -> test programs built on the A10G -> run on both -> compare.
#   usage: [DET=1] [STATIC=1] [CLEAN=1] scripts/run_blas.sh
# Rules kept: no build or run on WSL (text scripting only); server2 build with g++ and runs under flock + timeout 60 + nice, HIP_VISIBLE_DEVICES=0
# (the RX 6800), files in /tmp/xvendor-blas; A10G work in ~/xv-blas, timeout on every launch. DET=1 also runs the A10G numeric test twice (determinism),
# STATIC=1 also builds the default (static cudart) binaries and runs them with the libcuda.so.1 / libcublas.so.13 of the same (merged) shim build.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); R=user@server2; D=/tmp/xvendor-blas
IP=${NVIP:-$(aws --profile pantheon ec2 describe-instances --region us-east-1 --instance-ids ${AWS_INSTANCE:-i-0xxxxxxxxxxxxxxxx} --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)}
NV=ubuntu@$IP; SSHN="ssh -i $HOME/.ssh/id_rsa -o StrictHostKeyChecking=no"; SCPN="scp -q -i $HOME/.ssh/id_rsa -o StrictHostKeyChecking=no"
W=/tmp/xvblas-work; mkdir -p $W/hdr/cuda $W/hdr/hip $W/nv $W/nv2 $W/amd $HERE/results
PROGS="blas_api blas_extra blas_variants blas_unsup blas_trsv blas_lt blas_more blas_lt_gemm blas_legacy blas_cplx blas_xt"
echo "== headers + table"
for f in cublas_api.h cublas_v2.h cublas.h cublasLt.h cublasXt.h; do $SCPN $NV:/usr/local/cuda-13.2/include/$f $W/hdr/cuda/; done
scp -q "$R:/opt/rocm-7.2.0/include/hipblas/*.h" $W/hdr/hip/; scp -q $R:/opt/rocm-7.2.0/include/hipblas-common/hipblas-common.h $W/hdr/hip/
python3 $HERE/table/xvblas.py build --cuda-hdr $W/hdr/cuda --hip-hdr $W/hdr/hip
python3 $HERE/table/xvblas.py gen -o $HERE/shim/xv_gen_blas.inc --lt $HERE/shim/xv_gen_blaslt.inc
echo "== shim build on server2"
ssh $R "mkdir -p $D/src $D/lib $D/tr"
scp -q $HERE/shim/*.cpp $HERE/shim/*.hpp $HERE/shim/*.h $HERE/shim/*.inc $HERE/shim/*.map $HERE/scripts/build_shim.sh $HERE/scripts/build_blas.sh $R:$D/src/
ssh $R "cd $D && bash src/build_shim.sh src lib >/dev/null && bash src/build_blas.sh src lib && cat > run.sh <<'EOS'
#!/bin/bash
export LD_LIBRARY_PATH=/tmp/xvendor-blas/lib HIP_VISIBLE_DEVICES=0
exec flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice \"\$@\"
EOS
chmod +x run.sh"
echo "== A10G: build and run"
$SSHN $NV 'mkdir -p ~/xv-blas'
$SCPN $HERE/cuda_tests/blas_*.cu $NV:xv-blas/
$SSHN $NV "cd ~/xv-blas && for p in blas_num $PROGS; do L=-lcublas; case \$p in blas_lt) L=-lcublasLt;; blas_lt_gemm) L='-lcublasLt -lcublas';; esac; nvcc -O2 -cudart shared -gencode arch=compute_86,code=sm_86 -o \$p \$p.cu \$L 2>&1 | grep -E 'error' || true; done
  rm -rf out_nv out_nv2; mkdir out_nv out_nv2
  timeout -s KILL 300 ./blas_num out_nv > run_nv.log 2>&1; ${DET:+timeout -s KILL 300 ./blas_num out_nv2 > run_nv2.log 2>&1;} 
  for p in blas_api blas_extra blas_variants blas_more blas_lt_gemm blas_legacy blas_cplx blas_xt; do timeout -s KILL 60 stdbuf -oL ./\$p > \$p.nv.txt 2>&1; done
  timeout -s KILL 60 ./blas_unsup > blas_unsup.nv.txt 2>&1; timeout -s KILL 60 ./blas_trsv > blas_trsv.nv.txt 2>&1; timeout -s KILL 60 ./blas_lt > blas_lt.nv.txt 2>&1"
$SCPN "$NV:xv-blas/out_nv/*" $W/nv/; [ -n "${DET:-}" ] && $SCPN "$NV:xv-blas/out_nv2/*" $W/nv2/ || true
for p in blas_num $PROGS; do $SCPN $NV:xv-blas/$p $W/; $SCPN $NV:xv-blas/$p.nv.txt $W/ 2>/dev/null || true; done
echo "== server2: run on the RX 6800"
for p in blas_num $PROGS; do scp -q $W/$p $R:$D/; done
ssh $R "cd $D && rm -rf out_amd && mkdir out_amd && XV_NOREF=1 ./run.sh ./blas_num out_amd > run_amd.log 2>&1; for p in $PROGS; do ./run.sh ./\$p > \$p.amd.txt 2> \$p.amd.err; done
  for p in blas_num $PROGS; do XV_TRACE=1 XV_NOREF=1 ./run.sh ./\$p \$([ \$p = blas_num ] && echo out_amd) > /dev/null 2> tr/\$p.err; grep -ohE 'xvendor: (cublas[A-Za-z0-9_]+|unsupported cuBLAS(Lt)? call cublas[A-Za-z0-9_]+)' tr/\$p.err | sed -E 's/xvendor: (unsupported cuBLAS(Lt)? call )?//' | sort -u | sed \"s/^/\$p\t/\"; done > calls.tsv"
scp -q "$R:$D/out_amd/*" $W/amd/; scp -q $R:$D/calls.tsv $HERE/results/blas_traced_calls.tsv; for p in $PROGS; do scp -q $R:$D/$p.amd.txt $R:$D/$p.amd.err $W/; done
echo "== compare"
python3 $HERE/scripts/blas_compare.py $W/nv $W/amd ${DET:+$W/nv2} --cases $HERE/results/blas_numerics_cases.tsv > $HERE/results/blas_numerics_summary.md
for p in blas_api blas_extra blas_variants blas_trsv blas_more blas_lt_gemm blas_legacy blas_cplx blas_xt; do cp $W/$p.nv.txt $HERE/results/${p}_a10g.txt; cp $W/$p.amd.txt $HERE/results/${p}_rx6800.txt; diff $HERE/results/${p}_a10g.txt $HERE/results/${p}_rx6800.txt > $HERE/results/$p.diff || true; echo "$p: $(wc -l < $HERE/results/$p.diff) diff lines"; done
cp $W/blas_unsup.nv.txt $HERE/results/blas_unsup_a10g.txt; cp $W/blas_unsup.amd.txt $HERE/results/blas_unsup_rx6800.txt; cat $W/blas_unsup.amd.err > $HERE/results/blas_unsup_rx6800.stderr
cp $W/blas_lt.amd.txt $HERE/results/blas_lt_rx6800.txt; cp $W/blas_lt.amd.err $HERE/results/blas_lt_rx6800.stderr
python3 $HERE/table/xvblas.py tests -o $HERE/results/blas_traced_calls.tsv
python3 $HERE/table/xvblas.py report | tee $HERE/results/blas_gap_table.md
if [ -n "${STATIC:-}" ]; then
  echo "== static cudart (nvcc default) with the M1b libcuda shim"
  # merged tree (xv-final): the libcuda.so.1 with the cuGetExportTable tables is built from the same shim directory as libcublas.so.13
  ssh $R "mkdir -p $D/libstatic && cp $D/lib/libcuda.so.1 $D/lib/libcublas.so.13 $D/libstatic/"
  $SSHN $NV "cd ~/xv-blas && for p in blas_num blas_api; do nvcc -O2 -gencode arch=compute_86,code=sm_86 -o \${p}_static \$p.cu -lcublas 2>&1 | grep error || true; done; timeout -s KILL 60 stdbuf -oL ./blas_api_static > api_static.nv.txt 2>&1"
  for p in blas_num_static blas_api_static; do $SCPN $NV:xv-blas/$p $W/; scp -q $W/$p $R:$D/; done
  ssh $R "cd $D && export LD_LIBRARY_PATH=$D/libstatic HIP_VISIBLE_DEVICES=0 && flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice ./blas_api_static > api_static.amd.txt 2>/dev/null; mkdir -p out_amd_s && XV_NOREF=1 flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice ./blas_num_static out_amd_s >/dev/null 2>&1; cmp out_amd/out.bin out_amd_s/out.bin && echo static-numeric-identical-to-dynamic; diff blas_api.amd.txt api_static.amd.txt && echo static-api-identical-to-dynamic"
fi
if [ -n "${CLEAN:-}" ]; then ssh $R "rm -rf $D"; $SSHN $NV 'rm -rf ~/xv-blas'; rm -rf $W; echo cleaned; fi
