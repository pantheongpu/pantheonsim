#!/usr/bin/env bash
# Prints the name of a docker image with a CUDA toolchain (nvcc, cmake, g++, python3) on stdout, pulling it or, if that fails, building it
# from the public engine's own Dockerfile (engine/.github/ci-image/Dockerfile). Usage: scripts/toolchain-image.sh cuda12.0|cuda13.0
#
# Why: the shared self-hosted runners have no CUDA toolkit on the host (docs/testing-and-ci.md, "Toolchains"). The public repository publishes
# exactly this image to GHCR (tag <flavor>-<sha256 of the Dockerfile, 12 hex>); whether this repository's token may pull it is not guaranteed,
# so a failed pull is not an error: the same Dockerfile is built here (a few minutes; NVIDIA's apt repository is the only network it needs).
set -euo pipefail
flavor=${1:?usage: toolchain-image.sh cuda12.0|cuda13.0}
root="$(cd "$(dirname "$0")/.." && pwd)"
df="$root/engine/.github/ci-image/Dockerfile"
hash=$(sha256sum "$df" | cut -c1-12)
ref="ghcr.io/pantheongpu/pantheonsim-ci:$flavor-$hash"
log() { echo "$*" >&2; }
echo "${GITHUB_TOKEN:-}" | docker login ghcr.io -u "${GITHUB_ACTOR:-x}" --password-stdin >/dev/null 2>&1 || true
if docker image inspect "$ref" >/dev/null 2>&1 || timeout 900 docker pull -q "$ref" >/dev/null 2>&1; then
  log "image: $ref (pulled)"; echo "$ref"; exit 0
fi
log "no $ref for this token; building it from engine/.github/ci-image/Dockerfile"
local_tag="pantheonsim-turbo-ci:$flavor-$hash"
if ! docker image inspect "$local_tag" >/dev/null 2>&1; then
  case "$flavor" in
    cuda12.0) args=(--target cuda12.0) ;;
    cuda*)    args=(--target cuda --build-arg "CUDA_VERSION=${flavor#cuda}") ;;
    *) log "unknown flavor $flavor"; exit 2 ;;
  esac
  docker build -q "${args[@]}" -t "$local_tag" -f "$df" "$root/engine/.github/ci-image" >&2
fi
log "image: $local_tag (built)"; echo "$local_tag"
