#!/usr/bin/env bash
# Run a command (ctest) with the per-test peak memory sampler beside it (ci/peak_rss_sampler.py), keeping the command's exit status.
#
#   ci/with_peak_sampler.sh OUT.tsv COMMAND [ARGS...]
#
# Never makes the command fail: no python3 or no /proc means the command runs without the sampler.
set -uo pipefail
out=${1:?usage: ci/with_peak_sampler.sh OUT.tsv COMMAND [ARGS...]}
shift
here="$(cd "$(dirname "$0")" && pwd)"
if command -v python3 >/dev/null 2>&1 && [[ -d /proc/self ]]; then
  exec python3 -I "$here/peak_rss_sampler.py" run "$out" -- "$@"
fi
echo "peak sampler: python3 or /proc is missing; running without it"
exec "$@"
