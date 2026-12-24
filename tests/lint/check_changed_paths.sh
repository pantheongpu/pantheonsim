#!/usr/bin/env bash
# ci/changed_paths.sh decides which pull requests skip the heavy CI jobs, so a wrong answer silently drops tests: this pins it.
# Docs, other workflows and templates are light; anything under src/, include/, nvidia/, amd/, tests/, ci/, cmake/, CMakeLists.txt or
# .github/workflows/ci.yml is heavy, and so is anything it does not know and an empty list.
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
script="$root/ci/changed_paths.sh"
fail=0
expect() {   # EXPECTED NAME FILE...
  local want=$1 name=$2; shift 2
  local got
  got=$(printf '%s\n' "$@" | bash "$script" classify 2>/dev/null)
  if [[ $got == "heavy=$want" ]]; then echo "ok: $name"; else echo "FAIL: $name: wanted heavy=$want, got '$got'"; fail=1; fi
}
expect false "docs only"                       docs/ci/ci.md docs/ci/ci-test-audit.md
expect false "README and LICENSE"              README.md LICENSE CONTRIBUTING.md
expect false "another workflow"                .github/workflows/fuzz.yml
expect false "issue templates"                 .github/ISSUE_TEMPLATE/bug.yml .github/PULL_REQUEST_TEMPLATE.md
expect false "docs and another workflow"       docs/install.md .github/workflows/version-matrix.yml
expect true  "the CI workflow itself"          .github/workflows/ci.yml
expect true  "the reusable image workflow"     .github/workflows/ci-image-ref.yml
expect true  "docs and the CI workflow"        docs/ci/ci.md .github/workflows/ci.yml
for p in src/a.cpp include/vgpu/x.hpp nvidia/src/y.cpp amd/src/z.cpp CMakeLists.txt tests/unit/t.cpp tests/lint/x.py ci/jobs.sh cmake/x.cmake; do
  expect true "$p"                             "$p"
  expect true "$p beside docs"                 docs/ci/ci.md "$p"
done
expect true  "a file the script has never heard of"   something/new.txt
expect true  "a markdown file under tests/"    tests/README.md
expect true  "the two docs the CLI test reads" docs/config.md
expect true  "docs/cli.md"                     docs/cli.md
expect true  "an empty list"                   ""
# The step mode: a push, the schedule and a manual run are heavy without looking at any file.
for ev in push schedule workflow_dispatch; do
  out=$(EVENT_NAME=$ev bash "$script" step 2>/dev/null)
  [[ $out == "heavy=true" ]] && echo "ok: $ev is heavy" || { echo "FAIL: $ev gave '$out'"; fail=1; }
done
# A pull request whose files cannot be listed (no network here, a bad token) is heavy, never skipped.
out=$(EVENT_NAME=pull_request REPO=pantheongpu/pantheonsim PR_NUMBER=1 GITHUB_API_URL=http://127.0.0.1:9 bash "$script" step 2>/dev/null)
[[ $out == "heavy=true" ]] && echo "ok: an unreadable pull request is heavy" || { echo "FAIL: unreadable pull request gave '$out'"; fail=1; }
exit $fail
