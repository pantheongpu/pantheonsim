# Issue #4 (simulation speed-up list): audit of every open item (round 36, part W)

2026-12-22. Checked against `origin/main` 5b92e55dc of this repository, the public repository's main 34de3bb8b and `ENGINE_UPSTREAM` 4321d945c.
Rounds named "sp" are in `engine/docs/perf-design/rounds/11-rounds-sp36-sp41.md`. The work that followed from this audit is in `turbo/docs/issue4-r36.md`.

## The open list

| item | verdict | evidence |
|---|---|---|
| #587 turbo mode, hotspot | done | public #645 (67642f70b): Rodinia hotspot 1.06 s to 0.57 s, 1.85x, A10G. The public repository dropped host-GPU offload on 2026-11-18 (#702); it lives in `turbo/` here |
| Exact threads: a line record that is free where it saves nothing | built twice, not kept | rounds sp58 and sp62: LU 13 to 14 %, backprop 16 to 24 %, ADI 7 to 9 %, s3d 6 to 7 % faster; gaussian, lavaMD, bh, perplexity, SYRK 3 to 6 % slower. The code as measured is public commit 9bb9c37b (the branch `sp62-exact-lines` is gone from the remotes). Two ideas are named there and unbuilt: a page that starts by word, a record chosen per allocation |
| JIT on by default | on in this product's wrapper, off in the public engine | `src/mode.cpp`; the public blockers are in rounds sp57, sp63, sp64. The wrapper's choice had never been measured on against off: item 1 of `turbo/docs/issue4-r36.md` |
| JIT: register-allocating block compiler | not built, weak case | generated code is 0 to 42 % of samples over 22 programs (`turbo/docs/turbo-jit-r27.md`); if all of it were free the geometric mean would be 1.125x (arithmetic on that table) |
| 512-bit binary64 kernel: Zen 5 and Intel | open | merged with Zen 4 numbers only (round sp54); item 2 of `turbo/docs/issue4-r36.md` |
| JIT: 512-bit form | superseded for binary64 | `jit_gen.cpp` has no case for binary64 arithmetic, so it goes through the tier's handler and its 512-bit kernel; round sp50 found at most 2.6 % from 16-lane forms of the other kernels on five of six programs. 16-lane fused runs were not measured |
| AMD PyTorch: time in hipBLASLt and MIOpen | open | no profile in either repository; item 3 of `turbo/docs/issue4-r36.md` |
| Fewer, larger `rocblas-test` shards | done | public c4d955c27: 25 shards instead of 100, about 1.6x faster; in `engine/` |
| inq: profile and rank the causes | done as worded | rounds sp70 (CPU of eight tests 1080 s to 547 s, wall 255 s to 247 s), sp71 (warm hiprtc cache: wall of six tests 217 s to 64 s), sp74 (three tests 5 to 18 % less CPU, and the ranked shares of what is left). The ratio to inq's CPU build was not measured again |

## Under the turbo entry (comment of 2026-11-16, public issue numbers)

| item | verdict | evidence |
|---|---|---|
| #656 rest | done for two programs, superseded for two | public #697: MC_EstimatePiInlineP 4.09 s to 0.29 s, MC_SingleAsianOptionP 4.09 s to 0.77 s. lavaMD and warpAggregatedAtomicsCG are missed by the size rules, which default turbo (`VGPU_HOST_GPU_FIT=1`) does not ask; the two were not timed again |
| #658 persistent helper | open | this repository's issue #3 |
| #660 very short launches | done | public #694: JACOBI1D 2.28 s to 1.45 s, sc_gpu 0.96 s to 0.85 s; what is left is the driver's start (#3) |
| #661 refused kernels | done but for textures | cooperative launches and mapped host memory are sent (#697); textures cost 0.36 s over 23 programs, less than the driver starts they would need (`turbo/files/docs/perf-design/12-host-gpu-turbo.md`, section 17) |
| #662 silu, s3d | done | silu 1.09x; s3d 0.93x to 1.01x (#694) |
