# Plan

Done: repo, pinned open engine, `--mode` switch, tests and manual CI on the
org self-hosted runners, the two modes `simple` and `turbo` as sets of the open engine's own
switches (`docs/modes.md`), the offline license check (`docs/license.md`)
and `scripts/bench-modes.sh`. The `build` workflow builds and runs the license tests. The `parity` and
`turbo-vs-simple` workflows were removed without ever running (`turbo/docs/testing-and-ci.md`, "Decisions").

Next, in this order:

1. **First runs.** `build` has run. The comparison of the two modes on real programs is now the
   `workloads` workflow (`turbo/docs/testing-and-ci.md`).
2. **Measure turbo mode on the pinned engine.** Run `scripts/bench-modes.sh` on a quiet host and put the
   table in `docs/performance.md`. Until then the gains quoted there are the open
   project's figures, not ours.
3. **Something only Enterprise has.** Turbo mode today is reproducible by anyone
   with the same environment variables and a card, so it is a convenience, not a moat.
   Candidates: a faster JIT (block compilation is where the open project says
   it has to go next), host-GPU offload made production-grade, a shared team result cache, an
   approximate-function tier with proven error bounds. Each needs a design and a
   measurement first; the design, ranking and first milestone are in `turbo/docs/turbo-enterprise-features.md`. This needs a seam in the open engine, or linking it as a
   library.
4. **Real license key.** Generate the production Ed25519 key pair off this repository, keep the private key
   offline, build releases with `-DVGPU_LICENSE_PUBLIC_KEY`, and ship `third_party/monocypher/LICENCE.md`
   beside the binary.
5. **Gate:** no sale before the employment-law check on paid work. The license code does not authorise
   a sale or the issue of a license to anyone.
6. **Cross-vendor (`xvendor/`):** re-run the card suites on the merged tree, decide the product shape
   (a `--target amd|nvidia` option on `vgpu-enterprise`), check ZLUDA's licence for the ported hash, then
   the open items in `xvendor/README.md` and `turbo/docs/xvendor-scope.md`.

Turbo support now lives in this repository and the public repo is dropping it: from now on the public
repo supports simple only (`docs/modes.md`). Bit-exact speed work still lands in the open repo. The pin
(`ENGINE_UPSTREAM`) moves on purpose: subtree pull, run CI, merge. Since 2026-11-18 the engine is in `engine/`.

## Porting from the open repo

Fixes and engine enhancements arrive by a subtree pull (`turbo/docs/upstream-sync.md`). Each pull:
read the open repo's log since the last pin, list new switches in
`engine/docs/cli.md` and decide whether simple or turbo should set them, run `build`, merge.
The pin is in `ENGINE_UPSTREAM` (`14b9570a` today). The pull of 2026-11-11 (`a6103441`) brought 55 commits,
including a WMMA fragment-layout fix, cuBLAS tensor-core input rounding, cuFFT
in-place real transforms and the JIT linking and fusing switches.
