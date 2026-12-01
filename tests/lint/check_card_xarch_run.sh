#!/usr/bin/env bash
# nvidia/tools/card-xarch-run.sh is run once on a rented Hopper or Blackwell card (a billed hour each): a typo found there costs money. This
# lint, run on any host, checks that the script parses, that every program and file it names exists in the repository, that cublas_tc_gemm
# still takes --sweep (the script calls it) and that the SDPA probe compiles.
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
script="$root/nvidia/tools/card-xarch-run.sh"
fail=0
bad() { echo "FAIL  $*"; fail=1; }
ok() { echo "ok    $*"; }

bash -n "$script" && ok "card-xarch-run.sh parses" || bad "card-xarch-run.sh does not parse"

# every e2e program and tcpapers tool the script builds
for f in $(grep -o '"\$e2e/[A-Za-z0-9_]*\.cu"' "$script" | tr -d '"' | sed "s|\$e2e|$root/nvidia/tests/e2e|"); do
  [[ -f "$f" ]] && ok "$(basename "$f") exists" || bad "$f is named by the script and missing"
done
for f in $(grep -o '"\$tool/[A-Za-z0-9_]*\.[a-z]*"' "$script" | tr -d '"' | sed "s|\$tool|$root/tools/tcpapers|"); do
  [[ -f "$f" ]] && ok "$(basename "$f") exists" || bad "$f is named by the script and missing"
done
[[ -f "$root/nvidia/tests/pytorch/sdpa_backend_probe.py" ]] && [[ -f "$root/nvidia/tests/pytorch/app_smoke.py" ]] \
  && ok "app_smoke.py and sdpa_backend_probe.py exist" || bad "PyTorch probes missing"
grep -q -- '--sweep' "$root/nvidia/tests/e2e/cublas_tc_gemm.cu" && grep -q -- 'cublas_tc_gemm" --sweep' "$script" \
  && ok "cublas_tc_gemm takes --sweep and the script uses it" || bad "--sweep missing from cublas_tc_gemm.cu or the script"

if command -v python3 >/dev/null 2>&1; then
  python3 -I -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$root/nvidia/tests/pytorch/sdpa_backend_probe.py" \
    && ok "sdpa_backend_probe.py parses" || bad "sdpa_backend_probe.py does not parse"
fi
exit $fail
