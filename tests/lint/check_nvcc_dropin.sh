#!/usr/bin/env bash
# The drop-in nvcc (nvidia/tools/nvcc), driven with stand-in compilers: it must not loop
# with a project's own nvcc wrapper (setup-pantheonsim#8), and VGPU_NVCC_PTX_ONLY=1 must
# rewrite the architecture options and nothing else (setup-pantheonsim#9). No CUDA needed.
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/dropin" "$tmp/wrapper" "$tmp/real"
cp "$here/../../nvidia/tools/nvcc" "$tmp/dropin/nvcc"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@"\n' > "$tmp/real/nvcc"
# A wrapper that looks for "the next nvcc" on PATH, as the drop-in does.
cat > "$tmp/wrapper/nvcc" <<'W'
#!/usr/bin/env bash
IFS=: read -ra parts <<< "$PATH"
for d in "${parts[@]}"; do
  [[ -x "$d/nvcc" && "$(readlink -f "$d/nvcc")" != "$(readlink -f "$0")" ]] && exec "$d/nvcc" "$@"
done
exit 127
W
chmod +x "$tmp"/*/nvcc
fail=0
check() {  # name, expected, actual
  [[ "$2" == "$3" ]] && { echo "ok: $1"; return; }
  echo "FAIL: $1"; echo "  expected: $2"; echo "  actual:   $3"; fail=1
}
run() { timeout 20 env -u VGPU_NVCC_TRIED -u VGPU_NVCC_PASSTHROUGH "$@" 2>&1 | paste -sd' '; }
base="/usr/bin:/bin"
check "adds the shared runtime" "-cudart shared x.cu" "$(run PATH="$tmp/dropin:$tmp/real:$base" nvcc x.cu)"
check "wrapper before the drop-in" "-cudart shared x.cu" "$(run PATH="$tmp/wrapper:$tmp/dropin:$tmp/real:$base" nvcc x.cu)"
check "wrapper after the drop-in" "-cudart shared x.cu" "$(run PATH="$tmp/dropin:$tmp/wrapper:$tmp/real:$base" nvcc x.cu)"
check "machine code is left alone by default" "-cudart shared -arch=sm_90 x.cu" "$(run PATH="$tmp/dropin:$tmp/real:$base" nvcc -arch=sm_90 x.cu)"
check "PTX only" "-cudart shared -arch=compute_90 -arch compute_86 -gencode arch=compute_80,code=compute_80 --generate-code=arch=compute_90a,code=[compute_90a,compute_90a] -o sm_90 -DNAME=sm_90 x_sm_90.cu" \
  "$(run PATH="$tmp/dropin:$tmp/real:$base" VGPU_NVCC_PTX_ONLY=1 nvcc -arch=sm_90 -arch sm_86 -gencode arch=compute_80,code=sm_80 '--generate-code=arch=compute_90a,code=[compute_90a,sm_90a]' -o sm_90 -DNAME=sm_90 x_sm_90.cu)"
exit $fail
