#!/usr/bin/env bash
# CPU-turbo benchmark: each bench_turbo workload under two switch settings, alternating, pinned. See cpu-bench.py (--help).
#   cpu-bench.sh --build build/engine-build --cpu 3 --a exact --b interim --pairs 5 --out table.md
#   cpu-bench.sh --a exact --b exact ...      A/A control: the noise floor, before any difference is believed
# Take the lock (flock -w 1800 /tmp/turbo-cpu.lock) around it on the shared machines.
exec python3 -I "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/cpu-bench.py" "$@"
