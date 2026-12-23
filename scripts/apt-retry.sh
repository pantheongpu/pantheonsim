#!/usr/bin/env bash
# apt-get that survives a bad mirror. Runs `apt-get <args>` with apt's own retries and a time limit; when it fails or
# stalls (a 503 from security.ubuntu.com, a hung unpack), it finishes any half-configured package, moves apt to the
# next full Ubuntu mirror (scripts/apt-mirror-fallback.sh --next), refreshes the package lists and tries again.
#
# An `update` also fails when a repository nobody here installs from is down or refuses us (the hosted runners list
# packages.microsoft.com, which has answered 403), and no other Ubuntu mirror helps with that. When every error of an
# update is about such a repository, the other lists have been refreshed, so it warns and succeeds. apt's sources are
# not edited.
#
#   scripts/apt-retry.sh install -y -qq --no-install-recommends build-essential cmake
#   scripts/apt-retry.sh update -qq
#
#   APT_ATTEMPTS  tries before giving up (default 4: the image's mirror, then up to three others)
#   APT_TIMEOUT   seconds one try may take (default 600)
#   SUDO          prefix for the commands that need root (default: sudo unless already root)
set -u
here=$(cd "$(dirname "$0")" && pwd)
if [[ -n ${SUDO+x} ]]; then sudo=$SUDO; elif [[ $(id -u) == 0 ]]; then sudo=; else sudo=sudo; fi
attempts=${APT_ATTEMPTS:-4}
log=$(mktemp); trap 'rm -f "$log"' EXIT
# Hosts a job may need packages from: the distribution and its mirrors, NVIDIA and AMD.
needed='ubuntu|debian|nvidia|radeon|(^|\.)amd\.com|mirrors\.edge\.kernel\.org|mirror\.math\.princeton\.edu|mirrors\.xtom\.com|leaseweb'

# True when the output in $log has errors and all of them are about repositories outside $needed.
only_unneeded_repos_failed() {
  local line url host seen=
  while IFS= read -r line; do
    case $line in
      "E: Some index files failed to download."*) continue ;;
      "E: Failed to fetch http"* | "E: The repository 'http"*) ;;
      *) return 1 ;;
    esac
    url=${line#*http}; host=${url#*://}; host=${host%%[/: \']*}
    [[ -n $host ]] && ! [[ $host =~ $needed ]] || return 1
    seen="$seen $host"
  done < <(grep '^E: ' "$log")
  [[ -n $seen ]] || return 1
  echo "::warning::apt-get update could not read$(printf '%s\n' $seen | sort -u | sed 's/^/ /' | tr -d '\n'); nothing is installed from there, so continuing"
}
for ((n = 1; n <= attempts; n++)); do
  $sudo env DEBIAN_FRONTEND=noninteractive INITRD=No LC_ALL=C timeout "${APT_TIMEOUT:-600}" \
    apt-get -o Acquire::Retries=3 -o DPkg::Lock::Timeout=300 \
    -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 "$@" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  [[ $rc == 0 ]] && exit 0
  # 124 is the time limit: a stall, which is retried whatever the log says.
  [[ $1 == update && $rc != 124 ]] && only_unneeded_repos_failed && exit 0
  [[ $n == "$attempts" ]] && break
  echo "::warning::apt-get $1 failed or timed out (attempt $n of $attempts); trying another mirror"
  $sudo dpkg --configure -a || true
  # A hosted runner image also lists Microsoft's repository, which nothing here installs from: when it answers 403,
  # every update fails on it whatever the Ubuntu mirror. Set it aside, on those throwaway machines only.
  if [[ ${RUNNER_ENVIRONMENT:-} == github-hosted ]]; then
    for f in $(grep -l packages.microsoft.com /etc/apt/sources.list.d/* 2>/dev/null); do
      $sudo mv "$f" "$f.disabled"
    done
  fi
  "$here/apt-mirror-fallback.sh" --next || echo "::warning::no other mirror; retrying the same one"
  if [[ $1 != update ]]; then
    $sudo env DEBIAN_FRONTEND=noninteractive timeout 300 apt-get -o Acquire::Retries=3 -o DPkg::Lock::Timeout=300 update -qq || true
  fi
done
echo "::error::apt-get $* did not succeed in $attempts attempts"
exit 1
