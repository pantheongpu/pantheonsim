#!/usr/bin/env bash
# Does a change need the heavy CI jobs, or only the cheap lint job?
#
#   ci/changed_paths.sh classify            file names on stdin (one per line); prints "heavy=true" or "heavy=false" and the reason
#   ci/changed_paths.sh pull REPO NUMBER    the pull request's files from the GitHub API (GH_TOKEN), then classify
#   ci/changed_paths.sh step                what the workflow's `changes` job runs: heavy unless this is a pull request whose files are all
#                                           light; writes heavy=... to $GITHUB_OUTPUT
#
# The rule is the other way round from a list of source directories: a change is light only when EVERY file it touches is one of the kinds
# below, and anything else (src/, include/, nvidia/, amd/, tests/, ci/, cmake/, CMakeLists.txt, .github/workflows/ci.yml, a new top-level
# directory, a file this script has never heard of) is heavy. A change that cannot be listed is heavy too: an unreadable answer must not skip
# a test. Pushes to main, the nightly schedule and manual runs are always heavy (the `step` mode does not look at files for them).
#
# Light files (what the lint-only job covers: docs links, doc drift, README commands, version and workflow checks):
#   docs/**                  except the two files tests read, docs/config.md and docs/cli.md (tests/e2e/run_config_cli.sh checks the CLI against them)
#   *.md in the top directory, LICENSE, .github/ISSUE_TEMPLATE/**, .github/PULL_REQUEST_TEMPLATE.md, .github/FUNDING.yml,
#   .github/release-notes-template.md
#   .github/workflows/*.yml  except ci.yml and ci-image-ref.yml (ci.yml is this workflow; it calls ci-image-ref.yml), which have their own triggers
set -uo pipefail

classify() {
  local f heavy=0 why="" n=0
  while IFS= read -r f; do
    [[ -n $f ]] || continue
    n=$((n + 1))
    case $f in
      docs/config.md|docs/cli.md) heavy=1; why=$f ;;
      docs/*) ;;
      */*.md) case $f in .github/*|docs/*) ;; *) heavy=1; why=$f ;; esac ;;
      *.md|LICENSE) ;;
      .github/ISSUE_TEMPLATE/*|.github/PULL_REQUEST_TEMPLATE.md|.github/FUNDING.yml|.github/release-notes-template.md) ;;
      .github/workflows/ci.yml|.github/workflows/ci-image-ref.yml) heavy=1; why=$f ;;
      .github/workflows/*.yml) ;;
      *) heavy=1; why=$f ;;
    esac
    (( heavy )) && break
  done
  if (( n == 0 )); then echo "heavy=true"; echo "reason: no files listed" >&2; return; fi
  if (( heavy )); then echo "heavy=true"; echo "reason: $why is not a docs, issue-template or other-workflow file" >&2
  else echo "heavy=false"; echo "reason: $n file(s), all docs, templates or other workflows" >&2; fi
}

pull() {   # REPO NUMBER: every file name (and the old name of a renamed file), or fails
  local repo=$1 num=$2 page=1 api=${GITHUB_API_URL:-https://api.github.com} out
  while :; do
    out=$(curl -fsS -m 30 -H "Authorization: Bearer ${GH_TOKEN:-}" -H "Accept: application/vnd.github+json" \
          "$api/repos/$repo/pulls/$num/files?per_page=100&page=$page") || return 1
    python3 -I -c '
import json, sys
files = json.load(sys.stdin)
for f in files:
    print(f["filename"])
    if f.get("previous_filename"):
        print(f["previous_filename"])
sys.exit(0 if len(files) < 100 else 3)' <<<"$out"
    case $? in 0) return 0 ;; 3) page=$((page + 1)); (( page > 30 )) && return 1 ;; *) return 1 ;; esac
  done
}

case ${1:-} in
  classify) classify ;;
  pull) pull "${2:?repo}" "${3:?number}" | classify ;;
  step)
    result="heavy=true"
    if [[ ${EVENT_NAME:-} == pull_request ]]; then
      if files=$(pull "${REPO:?}" "${PR_NUMBER:?}"); then result=$(classify <<<"$files")
      else echo "could not list the pull request's files: running everything" >&2; fi
    else
      echo "reason: ${EVENT_NAME:-this event} runs everything" >&2
    fi
    echo "$result"
    [[ -z ${GITHUB_OUTPUT:-} ]] || echo "$result" >> "$GITHUB_OUTPUT"
    ;;
  *) sed -n '2,/^set -u/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2 ;;
esac
