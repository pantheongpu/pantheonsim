#!/bin/bash
# xv_translate.sh in.ptx out.co [KERNEL] -- what the shim runs the first time it sees a (PTX text, kernel) pair.
# PTX -> LLVM IR (ptx2gcn.py --kernel KERNEL: only that entry and the .funcs it calls) -> opt/llc/ld.lld -> gfx code object,
# then the launch gate (below). The translator dir is $XV_TRANSLATOR_DIR (holds ptx2gcn.py and ptxtrans/).
# Failure contract: the LAST line of the output is the reason (ptx2gcn prints one line; the gate prints one line).
#
# Launch gate (r1, after the 2026-11-14 ds_read_b96 wedge of the RX 6700 XT): the code object is not handed back when
#   1. the assembly has any ds_*b96 / ds_*dwordx3 instruction, or
#   2. it has a memory-family mnemonic (ds_/global_/buffer_/flat_/scratch_) that is not in $XV_VOCAB (default
#      scripts/vocab_hipcc.txt: the mnemonics hipcc's own code ran on the card). XV_ALLOW_NEW_MEM=1 turns rule 2 off (rule 1 stays).
# New plain ALU mnemonics (s_*/v_*) are logged and allowed.
set -euo pipefail
PTX=$1; CO=$2; KERNEL=${3:-}
HERE=$(cd "$(dirname "$0")" && pwd)
TR=${XV_TRANSLATOR_DIR:-$HERE/../translator}
VOCAB=${XV_VOCAB:-$HERE/vocab_hipcc.txt}
LL=${CO%.co}.ll
KARG=(); [ -n "$KERNEL" ] && KARG=(--kernel "$KERNEL")
# KERNEL=* : every kernel that translates, in one module (modules with __device__/__constant__ variables); the per-kernel verdicts go to
# CO.kernels, one line each: "ok NAME" or "fail NAME reason"
[ "$KERNEL" = "*" ] && KARG=(--keep-going --report "${CO%.co}.json")
nice python3 "$TR/ptx2gcn.py" "$PTX" -o "$LL" --membermask "${XV_MEMBERMASK:-strict}" --mufu "${XV_MUFU:-exact}" --nan "${XV_NAN:-canonical}" "${KARG[@]}"
if [ "$KERNEL" = "*" ]; then
  python3 -c 'import json,sys
for k in json.load(open(sys.argv[1]))["kernels"]: print(("ok " if k["ok"] else "fail ") + k["name"] + ("" if k["ok"] else " " + k["reason"]))' "${CO%.co}.json" > "${CO%.co}.kernels"
fi
CPU=${XV_GPU_ARCH:-gfx1030} "$HERE/build_co.sh" "$LL" "$CO"
S=${CO%.co}.s
rm -f "${CO%.co}.opt.ll" "${CO%.co}.o"
if grep -E '^\s+ds_[a-z0-9_]*(b96|dwordx3)' "$S" > /dev/null; then
  rm -f "$CO"; echo "xv_translate: launch gate: ds_*b96 in the translated code (wedged a GPU once), kernel not run"; exit 3
fi
mn() { grep -E '^\s+[sv]_|^\s+(ds|global|buffer|flat|scratch)_' "$1" | awk '{print $1}' | sort -u; }
if [ -f "$VOCAB" ]; then
  NEW=$(mn "$S" | comm -23 - <(sort -u "$VOCAB") || true)
  NEWMEM=$(echo "$NEW" | grep -E '^(ds|global|buffer|flat|scratch)_' | tr '\n' ' ' || true)
  NEWALU=$(echo "$NEW" | grep -vE '^(ds|global|buffer|flat|scratch)_' | grep . | tr '\n' ' ' || true)
  [ -n "$NEWALU" ] && echo "xv_translate: note: new ALU mnemonics (allowed): $NEWALU" >&2
  if [ -n "$NEWMEM" ] && [ "${XV_ALLOW_NEW_MEM:-0}" != 1 ]; then
    rm -f "$CO"; echo "xv_translate: launch gate: memory mnemonic(s) hipcc has not produced on this card: $NEWMEM"; exit 3
  fi
fi
