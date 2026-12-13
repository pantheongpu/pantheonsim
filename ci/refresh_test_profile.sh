#!/usr/bin/env bash
# Refresh the measured columns of tests/ci/test-profile.tsv (wall seconds per job, which jobs ran and skipped each test, the ASan shard balance)
# from the ctest lines of CI runs, and the peak memory from their per-test memory artifacts.
#
#   ci/refresh_test_profile.sh RUN_ID [RUN_ID...]      (needs gh, logged in with read access to the repository's Actions)
#
# Use the nightly schedule runs of ci.yml: they run every test under both sanitizers, so every ASan and TSan column is refreshed (a pull request
# run covers only its labelled tests and leaves the rest of the columns as they were). More than one run gives the median. The balance of the
# shards is then recomputed (tests/ci/ci_profile.py rebalance is part of `durations`), so commit the file and the new shard columns together;
# tests/lint/check_ci_profile.py fails when they disagree.
set -euo pipefail
(( $# )) || { sed -n '2,/^set -/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2; }
root="$(cd "$(dirname "$0")/.." && pwd)"
repo=${GITHUB_REPOSITORY:-pantheongpu/pantheonsim}
dir="$(mktemp -d "${TMPDIR:-/tmp}/profile-logs.XXXXXX")"
trap 'rm -rf "$dir"' EXIT
n=0
for run in "$@"; do
  n=$((n + 1))
  gh api --paginate "repos/$repo/actions/runs/$run/jobs" --jq '.jobs[] | select(.conclusion == "success") | [.id, .name] | @tsv' |
  while IFS=$'\t' read -r id name; do
    case $name in
      "build + unit tests") job=unit ;;
      "ASan + UBSan ("*)    job="asan${name#*(}"; job=${job%%/*} ;;
      ThreadSanitizer)      job=tsan ;;
      "PyTorch, ROCm and the rest"*) job=ml ;;
      "AMD code objects"*)  job=amdco ;;
      *) continue ;;
    esac
    gh api "repos/$repo/actions/jobs/$id/logs" --allow-escape-sequences > "$dir/r$n-$job.log" || echo "no log for job $id ($name)" >&2
  done
done
python3 -I "$root/tests/ci/ci_profile.py" durations --logs "$dir"
echo "peak memory: download the peaks-* artifacts of the runs and run  python3 -I tests/ci/ci_profile.py peaks peaks-*.tsv"
