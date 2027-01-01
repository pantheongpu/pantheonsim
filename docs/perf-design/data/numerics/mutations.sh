#!/bin/bash
# mutations.sh: damages a copy of each comparison script in a named way; selftest.py must fail on every one.
set -u
H=$(cd "$(dirname "$0")" && pwd); fail=0
t() {  # name file sed-expression
  d=$(mktemp -d); cp "$H"/*.py "$d"/
  sed -i -E "$3" "$d/$2"; cmp -s "$d/$2" "$H/$2" && { echo "mutation $1: sed changed nothing"; fail=1; return; }
  if python3 -I "$d/selftest.py" >/dev/null 2>&1; then echo "mutation $1: SURVIVED"; fail=1; else echo "mutation $1: killed"; fi
  rm -rf "$d"
}
t hcmp-skip-hash-compare   hcmp.py  's/if a\[k\] != b\[k\]\]/if a[k][0] != b[k][0]]/'
t hcmp-drop-only-in-b      hcmp.py  's/len\(set\(b\) - set\(a\)\)/0/'
t wcmp-bits-wrong          wcmp.py  's/bin\(wa\[i\] \^ wb\[i\]\)/bin(wa[i] | wb[i])/'
t wcmp-f64-uses-words      wcmp.py  's/ds = \[i for i in range\(len\(da\)\) if struct.pack\(.<d., da\[i\]\) != struct.pack\(.<d., db\[i\]\)\]/ds = [i for i in range(len(da)) if abs(da[i]-db[i]) > 1e-3]/'
t sfu-pass-range           sfu_cmp.py 's/for p in \(0, 1, 2\):/for p in (0, 1):/'
t sfu-function-count       sfu_cmp.py 's/^NF = 16;/NF = 15;/'
exit $fail
