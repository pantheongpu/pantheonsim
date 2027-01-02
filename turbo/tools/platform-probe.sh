#!/usr/bin/env bash
# Platform probe: one line per kernel/OS behaviour the simulator or the turbo core depends on.
#   turbo/tools/platform-probe.sh            prints "ok|WARN|NO|n/a  <name>  <detail>" lines, exits 0
#   turbo/tools/platform-probe.sh --strict   exits 1 if any line starts with NO (a behaviour the simulator needs is missing)
# It runs anywhere (a shared runner, a workstation, any container image), changes nothing outside a private temp
# directory it removes, and reads no device. Why each line matters is in docs/testing-and-ci.md ("Platform probe").
# NO = the simulator cannot work as designed there; WARN = it works with a documented fallback or a slower path; n/a = not applicable.
set -u
strict=0; [ "${1:-}" = "--strict" ] && strict=1
py=""; for c in python3 /usr/libexec/platform-python python; do command -v "$c" >/dev/null 2>&1 && { py=$c; break; }; done
tmp=$(mktemp -d 2>/dev/null) || { echo "NO   tmpdir  mktemp failed"; exit 1; }
trap 'rm -rf "$tmp"' EXIT
bad=0
line() { printf '%-5s %-22s %s\n' "$1" "$2" "$3"; [ "$1" = NO ] && bad=1; }

# --- identity -------------------------------------------------------------------------------------------------
kern=$(uname -r); arch=$(uname -m)
os=$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown}")
glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
line ok identity "kernel $kern $arch; $os; glibc ${glibc:-unknown}; in-container=$([ -f /.dockerenv ] && echo yes || echo no)"
kmaj=${kern%%.*}; krest=${kern#*.}; kmin=${krest%%[!0-9]*}

# --- CPU features the turbo core selects on ---------------------------------------------------------------------
flags=$(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null)
has() { case " $flags " in *" $1 "*) return 0;; esac; return 1; }
if [ -z "$flags" ]; then line n/a cpu-flags "no /proc/cpuinfo flags"; else
  line ok cpu-flags "avx2=$(has avx2 && echo 1 || echo 0) fma=$(has fma && echo 1 || echo 0) f16c=$(has f16c && echo 1 || echo 0) avx512f=$(has avx512f && echo 1 || echo 0) avx512_bf16=$(has avx512_bf16 && echo 1 || echo 0)"
  has avx2 || line WARN avx2 "no AVX2: the simulator runs its base table (slow), turbo adds nothing"
fi

# --- memory model: file-backed sparse device memory -------------------------------------------------------------
if [ -z "$py" ]; then line WARN python "no python3: the syscall probes below are skipped"; else
"$py" -I - "$tmp" "$kmaj" "$kmin" <<'PY'
import os, sys, mmap, ctypes, errno
tmp, kmaj, kmin = sys.argv[1], int(sys.argv[2] or 0), int(sys.argv[3] or 0)
def line(s, n, d): print("%-5s %-22s %s" % (s, n, d))
libc = ctypes.CDLL(None, use_errno=True)

# O_TMPFILE: an unnamed file in a directory (device memory backing).
for d in (tmp, "/dev/shm"):
    if not os.path.isdir(d): continue
    try:
        fd = os.open(d, os.O_TMPFILE | os.O_RDWR, 0o600); os.close(fd)
        line("ok", "o_tmpfile", d)
    except OSError as e:
        line("WARN", "o_tmpfile", "%s: %s (the engine falls back to a named, unlinked file)" % (d, os.strerror(e.errno)))

# Sparse file: ftruncate to 1 TiB must not allocate; fallocate PUNCH_HOLE must work.
try:
    fd = os.open(tmp + "/sparse", os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, 1 << 40)
    os.pwrite(fd, b"x" * 4096, 1 << 30)
    used = os.fstat(fd).st_blocks * 512
    line("ok" if used < (64 << 20) else "NO", "sparse-file", "1 TiB file uses %d KiB on this filesystem" % (used // 1024))
    FALLOC_FL_KEEP_SIZE, FALLOC_FL_PUNCH_HOLE = 1, 2
    libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
    r = libc.fallocate(fd, FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE, 1 << 30, 4096)
    line("ok" if r == 0 else "WARN", "fallocate-punch", "ok" if r == 0 else os.strerror(ctypes.get_errno()) + " (freed memory stays allocated)")
    # MAP_SHARED slices of that file, two views of one page.
    a = mmap.mmap(fd, 1 << 20, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=1 << 30)
    b = mmap.mmap(fd, 1 << 20, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=1 << 30)
    a[0:1] = b"Z"
    line("ok" if b[0:1] == b"Z" else "NO", "map-shared-slices", "two MAP_SHARED views of one file page agree")
    a.close(); b.close(); os.close(fd)
except Exception as e:
    line("NO", "sparse-file", repr(e))

# memfd_create (device-memory handles, VMM, pools).
try:
    fd = os.memfd_create("probe", os.MFD_CLOEXEC); os.ftruncate(fd, 1 << 20); os.close(fd)
    line("ok", "memfd", "memfd_create works")
except Exception as e:
    line("NO", "memfd", repr(e))

# Large address-space reservation (the device address space is reserved up front).
try:
    sz = 1 << 40
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    p = libc.mmap(None, sz, 0, 0x22 | 0x4000, -1, 0)   # PROT_NONE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE
    ok = p not in (None, ctypes.c_void_p(-1).value)
    line("ok" if ok else "NO", "reserve-1TiB", "PROT_NONE|NORESERVE 1 TiB reservation " + ("works" if ok else os.strerror(ctypes.get_errno())))
    if ok: libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; libc.munmap(p, sz)
except Exception as e:
    line("NO", "reserve-1TiB", repr(e))

# perf_event_open (the engine's own profiling hooks; absent means those are skipped, never fatal).
try:
    SYS_perf_event_open = 298 if os.uname().machine == "x86_64" else 241
    attr = ctypes.create_string_buffer(128)
    ctypes.memmove(attr, (ctypes.c_uint32 * 2)(1, 128), 8)   # type=PERF_TYPE_SOFTWARE(1), size=128
    ctypes.memmove(ctypes.addressof(attr) + 8, (ctypes.c_uint64 * 1)(9), 8)  # config=PERF_COUNT_SW_DUMMY
    libc.syscall.restype = ctypes.c_long
    fd = libc.syscall(SYS_perf_event_open, attr, 0, -1, -1, 0)
    e = ctypes.get_errno()
    if fd >= 0: os.close(fd); line("ok", "perf-events", "perf_event_open works")
    else: line("WARN", "perf-events", "%s (profiling hooks that read counters are skipped)" % os.strerror(e))
except Exception as e:
    line("WARN", "perf-events", repr(e))

# AMX: turbo does not use it and never asks for the tile permission (docs/turbo-cpu.md, "AMX: measured, not built"), so there is nothing to probe.
# (Requesting it here would change this process: the kernel then refuses a sigaltstack under about 12 KB.)
PY
fi

# --- kernel and container policy --------------------------------------------------------------------------------
sec=$(awk '/^Seccomp:/{print $2}' /proc/self/status 2>/dev/null)
case "${sec:-}" in 0) s="none";; 1) s="strict";; 2) s="filter (container or sandbox default profile)";; *) s="unknown";; esac
line ok seccomp "$s"
thp=$(sed -n 's/.*\[\(.*\)\].*/\1/p' /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)
line ok thp "enabled=${thp:-not visible}; defrag=$(sed -n 's/.*\[\(.*\)\].*/\1/p' /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null)"
if [ -r /sys/fs/cgroup/cgroup.controllers ]; then
  cg=v2; lim=$(cat /sys/fs/cgroup/memory.max 2>/dev/null)
elif [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
  cg=v1; lim=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
else cg=none; lim=""; fi
line ok cgroup "$cg memory limit: ${lim:-none visible} (the engine sizes its jobs from it, ci/jobs.sh)"
if command -v unshare >/dev/null 2>&1 && unshare --user --map-root-user true >/dev/null 2>&1; then line ok user-namespaces "unprivileged user namespace works (vgpu shell isolates)"
else line WARN user-namespaces "not available: vgpu shell runs with --no-isolate (documented fallback)"; fi
line ok vm-limits "overcommit=$(cat /proc/sys/vm/overcommit_memory 2>/dev/null) max_map_count=$(cat /proc/sys/vm/max_map_count 2>/dev/null) ulimit-v=$(ulimit -v) nofile=$(ulimit -n)"
[ "$(ulimit -v)" != unlimited ] && line WARN ulimit-v "an address-space limit stops the device-memory reservation"
shm=$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2{print int($2/1024)}')
line ok dev-shm "${shm:-?} MiB"
# ASLR and ptrace scope: the sanitizer and debugger legs of the engine's suite need them; informational here.
line ok aslr-ptrace "randomize_va_space=$(cat /proc/sys/kernel/randomize_va_space 2>/dev/null) yama_ptrace_scope=$(cat /proc/sys/kernel/yama/ptrace_scope 2>/dev/null || echo none)"
[ "$strict" = 1 ] && [ "$bad" = 1 ] && exit 1
exit 0
