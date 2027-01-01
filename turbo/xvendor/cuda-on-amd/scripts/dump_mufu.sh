#!/bin/bash
# dump_mufu.sh FORM T...  -- result words of the 1024 inputs of each listed thread, A10G vs RX 6800; prints mismatches with ulp
set -uo pipefail
R=user@server2; D=/tmp/xvendor-int; NV=ubuntu@${NVIP:?}; W=/tmp/xvmufu; mkdir -p $W; F=$1; shift
ssh -i ~/.ssh/id_rsa $NV "cd ~/xv-int/mufu && timeout -s KILL 60 ./mufu_sweep $F 0 0 DUMP d_nv.bin $*"; scp -q -i ~/.ssh/id_rsa $NV:xv-int/mufu/d_nv.bin $W/d_nv.bin
ssh $R "cd $D/mufu && export LD_LIBRARY_PATH=$D/m1/lib XV_TRANSLATE=$D/m1/scripts/xv_translate.sh XV_TRANSLATOR_DIR=$D/m1/translator XV_CACHE_DIR=$D/m1/cache_mufu${CSUF:-} XV_VOCAB=$D/m1/scripts/vocab_hipcc.txt HIP_VISIBLE_DEVICES=0 ${XVENV:-} && flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice ./mufu_sweep $F 0 0 DUMP d_amd.bin $*"; scp -q $R:$D/mufu/d_amd.bin $W/d_amd.bin
python3 - $W/d_nv.bin $W/d_amd.bin $F "$@" <<'P'
import sys, struct, array
a=array.array('I'); a.frombytes(open(sys.argv[1],'rb').read()); b=array.array('I'); b.frombytes(open(sys.argv[2],'rb').read())
form=sys.argv[3]; ids=[int(x,0) for x in sys.argv[4:]]
def mix(x):
    x&=0xffffffff; x^=x>>16; x=(x*0x7feb352d)&0xffffffff; x^=x>>15; x=(x*0x846ca68b)&0xffffffff; x^=x>>16; return x
def f(u): return struct.unpack('<f',struct.pack('<I',u))[0]
def key(u): return (0x80000000-u) if u&0x80000000 else u+0x80000000
bad=0
for j,t in enumerate(ids):
    for k in range(1024):
        n,m=a[j*1024+k],b[j*1024+k]
        if n!=m:
            bad+=1
            if bad<=int(__import__('os').environ.get('SHOW','6')):
                i=t*1024+k
                inp = (hex(mix(i)),hex(mix(i^0x9e3779b9)),hex(mix(i^0x85ebca6b))) if (form.startswith('div') or form.endswith('x2') or form.endswith('2')) else (hex(i&0xffff),hex(i>>16),hex(mix(i)&0xffff)) if ('f16' in form or 'bf16' in form or form.startswith('cvt_h')) else hex(i)
                print('MISMATCH',form,inp,'nv',hex(n),'amd',hex(m))
print('mismatches',bad,'of',len(ids)*1024)
mx=0;nn=0;cnt=0
for j,t in enumerate(ids):
    for k in range(1024):
        n,m=a[j*1024+k],b[j*1024+k]
        if n!=m:
            fn,fm=f(n),f(m)
            if fn!=fn and fm!=fm: nn+=1; continue          # both NaN (payload only)
            cnt+=1
            if (n&0x7f800000)==0x7f800000 or (m&0x7f800000)==0x7f800000: mx=max(mx,1<<40); continue   # inf vs finite or NaN vs number
            mx=max(mx,abs(key(n)-key(m)))
print(f'non-NaN mismatches {cnt}, NaN-payload-only {nn}, max ulp {mx if mx<(1<<40) else "inf/NaN-vs-number"}')
P
