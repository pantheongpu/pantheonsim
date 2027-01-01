# Integration round (branch `xv-integrate`)

Base `r1-coverage` (acaf51f) + `r2-warp` + `m1-forwarder`, merged, then wired and measured. Nothing pushed.

## 1. Merge

* `git merge r2-warp`: only `DESIGN.md` conflicted (both sections kept, r1 first). `ptx_parse.py`, `ir.py`, `emit_llvm.py`, `ptx2gcn.py` merged
  without conflicts: r1's parser and emitter, r2's `warp.py` and its hooks (`dst2` for `d|p`, warp specials, `bar.warp`, `--membermask`, `--wave`).
  `%laneid`, `%warpid`, `%nwarpid`, `%lanemask_*` are accepted; `%smid` and the rest stay in the unsupported list.
* `git merge m1-forwarder`: no conflicts (it only added files outside the translator).
* Text unit tests: r1 7, r2 12, M1 4 before; 13 after the merge; now 31 (added `test_cli.py`, `test_fmad.py`).
* Test dirs: the on-card work dirs are now `~/xv-int` on the A10G and `/tmp/xvendor-int` on server2 (the three old scripts used `xv-a`, `xv-a2`, `xv-m1`).

## 2. Single error form, per-kernel translation

* `ptx2gcn.py`: every failure (parse-time, kernel selection, emitter, internal exception, unreadable file) is ONE stderr line
  `ptx2gcn: unsupported: <reason>` and exit status 2. No traceback (`--debug` re-raises). `tests/test_cli.py`.
* `--kernel NAME` now isolates parse failures too: `parse(text, only=[...])` records a kernel (or `.func`) that does not parse in
  `Module.failed` instead of raising, and `select_kernels` raises only if a selected kernel, or a `.func` it calls, is one of them.
  Before, one `%smid` anywhere in the module stopped every `--kernel` run.
* The shim (`shim/xv_rt.cpp`, `xv_core.hpp`) translates per launched kernel: `ptx2gcn --kernel NAME`, one code object per kernel, cache key
  = sha256(PTX + kernel name). The crude `.entry` text splitter is gone. The driver API (`cuModuleLoadData`) still translates the whole
  module (no kernel name at load time).
* `__cudaRegisterVar` no longer returns a stub error: that error stayed in `cudaGetLastError` and made the first launch of the next kernel
  look failed (found by `probe_run`). Variables are recorded only; `cudaMemcpyToSymbol` is still not supported.

## 3. Launch gate in the shim path

`scripts/xv_translate.sh` applies r1's gate to every translated kernel before the shim may load it: any `ds_*b96`/`ds_*dwordx3` blocks it;
every memory-family mnemonic (`ds_/global_/buffer_/flat_/scratch_`) must be in `results/vocab_hipcc.txt`. The vocabulary only had what r1's
23 tests produced, so real programs were blocked by `ds_read2_b32`, `ds_write2st64_b32`, `ds_bpermute_b32`, ... `scripts/vocab_seed.sh`
compiles `host/vocab_seed.hip` (paired LDS ops, shuffles, ballots, byte/short/double/vector global access, atomics, no 96-bit access) with
hipcc, refuses if its own assembly has a b96, runs it once on the RX 6800 and adds its mnemonics. Rule kept: only mnemonics hipcc's own code ran.

## 4. FMA contraction (found by the benchmarks)

PTX `mul.f32`/`add.f32`/`sub.f32` without a rounding modifier may be contracted by ptxas (`--fmad=true`, the default); the translator
did not, and LUD and Gaussian elimination (Rodinia) differed from the A10G in most elements. `cuda_tests/contract_probe.cu` measured ptxas
on the A10G (CUDA 13.2, sm_86): `results/contract_probe_a10g.txt`. Rules: plain mul whose result is read only by plain add/sub is fused (either
operand position, sub too, f64 too, `.ftz` too, also when two adds read it); a mul that is also read by anything else is not; explicit `.rn`
on either side is not; `a*b + c*d` fuses the first product. The emitter now does exactly that (`emit_llvm.contract_prepare`), emitting
explicit `llvm.fma` (the LLVM `contract` flag was tried first and is defeated by CSE merging flags of identical multiplies).
`--fmad off` restores the old behaviour. Not done: contraction across basic blocks (ptxas does it). On the RX 6800 through the shim all 18
patterns now classify as on the A10G (`results/contract_probe_amd_shim.txt`).

## 5. One module for programs with `__device__`/`__constant__` variables; `--keep-going`

* `ptx2gcn.py --keep-going [--report F.json]`: translates every `.entry` that can be translated into ONE module and writes
  `{"wave_size", "kernels": [{"name","ok","reason"}]}` (the NEEDS.md item 2 report). It fails (the one error form) only when no entry translates.
* The shim uses it only for modules that registered variables (`__cudaRegisterVar`): all their kernels share one code object, so each variable
  exists once. `cudaMemcpyToSymbol`, `cudaMemcpyFromSymbol`, `cudaGetSymbolAddress`, `cudaGetSymbolSize` find it with `hipModuleGetGlobal`. The launch
  gate then judges the whole object. Modules without variables keep the per-kernel path. Not done: the `...Async` symbol copies, graphs.

## 6. The 15 typical nvcc kernels (M1's `translator_probe`)

| | before (m1-forwarder) | now |
|---|---|---|
| translate (`results/translator_probe.txt`) | 5 of 15 | 14 of 15 (`k_printf`: `vprintf` call) |
| run through the shim on the RX 6800, byte-identical to the A10G (`cuda_tests/probe_run.cu`, `results/compare.txt`) | not runnable | 13 of 15 |

Not identical: `k_math` (`expf`/`sinf`: AMD `v_exp_f32`/`v_sin_f32` against NVIDIA's `ex2.approx`/range-reduced sine; r1 measured exp/exp2 at up to 2 ulp and sin/cos far larger near zeros: `results/int_r1_tests.md`) and
`k_printf` (device `printf`, translator rejects `vprintf`).

## 7. Real benchmarks: build on the A10G, run the same binary 3 ways

Built on the A10G with nvcc 13.2 `-O3 -cudart shared -gencode arch=compute_86,code=[sm_86,compute_86]`, unmodified kernels and host code. The binary is
copied byte for byte (md5 checked) to server2 and run with `LD_LIBRARY_PATH` = the shim (RX 6800 only), and run on the pantheonsim v0.2.1 simulator
(`vgpu run --gpu nvidia/a10g`, on the A10G host CPU, 8 GB cap). Every artefact is compared by sha256: normalised stdout, stderr, exit status and every file
the program wrote. Normalisation (`bench/norm.sed`, `norm.sh`) drops only device-name lines, the device-property block of Rodinia gaussian, and wall-clock
timer lines. `bench/compare3.py` makes the table (`results/bench_3way.md`); two A10G runs are compared first to see that the program is deterministic.

* PolyBench/GPU, 11 programs x 3 variants. `_sc`: as shipped (runs its own CPU reference and prints the self check; default sizes). `_dump`: same host code
  with only the two config `#define`s removed (`POLYBENCH_TIME`, `RUN_ON_CPU`) so it prints the whole GPU result array to stderr as hex floats (`%a`, exact
  bits); default sizes. `_dumpS`: `_dump` at small sizes (only the dataset `#define`s in the program's own `.cuh`), the variant the simulator also runs.
* Rodinia, 8 programs as shipped (`rod_X`) and for gaussian, lud, nw, pathfinder, srad_v2 a second build `rod_X_out` that turns the program's own result
  printing on (`verbose`, `print_matrix`, `-DTRACEBACK`, `-DBENCH_PRINT`, `-DOUTPUT`) with exact `%a` formats. Backprop's `output.dat` is compared on its first
  1,114,183 bytes only (its `bpnn_save` writes about 4x more floats than the network has; the rest is heap garbage that differs between two A10G runs).
* Host heap: PolyBench's `polybench_alloc_data` uses `posix_memalign`, and GESUMMV and CORR read host arrays that `init()` never writes. Their output
  therefore depends on the process heap, not on the GPU (shown: two A10G runs with different `MALLOC_PERTURB_` differ in every element; with zeroed
  memory the A10G, the simulator and the RX 6800 agree). The canonical pass runs every program on every machine with `MALLOC_PERTURB_=255` and
  `bench/zmem.so` (an LD_PRELOAD that zeroes `posix_memalign`/`aligned_alloc`/`memalign`). The un-poisoned pass is kept (`results/bench_digest_*`) and differs
  from the canonical one only for those programs.

Result (`results/bench_3way.md`, canonical pass, A10G run1 = run2 for every program):

| program | what runs | RX 6800 via shim vs A10G | simulator vs A10G |
|---|---|---|---|
| 2DCONV, 3MM, GEMM, JACOBI2D, GESUMMV, MVT, SYRK, CORR, ATAX, BICG, 2MM | `_sc`, `_dump` (default sizes), `_dumpS` | all 33 byte-identical | 11 `_dumpS` byte-identical |
| backprop, bfs, hotspot, pathfinder (+`_out`), nw (+`_out`), gaussian (+`_out`), lud (+`_out`) | as shipped / output on | all identical | all identical |
| srad_v2, srad_v2_out | | `srad_cuda_1` faults on the RX 6800 ("illegal memory access", program killed by the 60 s timeout in the `_out` build) | `srad_v2` identical (it prints nothing of the result); `srad_v2_out` differs in every element |

Why srad_v2 does not match: the program reads one row above its image (an out-of-bounds read of device memory). The A10G tolerates it (run to run the same
bytes), the simulator reports it exactly (`device memory read at 0x1fffffffff00: address is not inside any device allocation`, seen without `--quiet`), the RX
6800 raises a memory fault. No missing PTX op or API; it is a benchmark bug (also noted in the earlier sim runs). Its `_out` result depends on what lies in memory
before the buffer, so the simulator and the A10G disagree too.

What the matches are worth, honestly: one GPU (RX 6800, gfx1030, wave32), one fixed problem size per variant, one nvcc and one arch target; kernels were translated
from the PTX nvcc embeds (no SASS). 55 translated code objects (one per kernel and binary) ran. Each match needed the pieces above: with the first merged translator
alone 5 programs did not run (backprop, hotspot, lud, nw, srad_v2: launch gate vocabulary) and gaussian/lud were wrong in most elements (FMA contraction).

## 8. What is left (sized in rounds of this kind)

* `vprintf` (device printf), textures/surfaces, `%smid`/`%clock*`, `.f16/.bf16`, `mma`/`wmma`, `cp.async`: each 0.5 to 1 round; mma/wmma the largest (layout maps).
* The `...Async` symbol copies and everything graph-related in the shim (0.5 round). Static cudart (nvcc's default) needs `cuGetExportTable`: spike-m1b.
* Launch gate: its vocabulary only grows by compiling and running hipcc code on the card (`scripts/vocab_seed.sh`); every new real kernel family may be blocked until
  a seed example exists (ongoing; 0.5 round per family). Gate granularity is per code object, so a gated kernel in a module with variables blocks that module.
* FMA contraction across basic blocks, and non-`.rn` divides/sqrt in fast-math builds, are untested against more than the probe (`contract_probe`) and the benchmarks.
* Approximate transcendentals (`ex2/lg2/sin/cos/rcp/rsqrt .approx`) differ from NVIDIA's (exp/exp2 up to 2 ulp, sin/cos and log much more near zeros and range-reduction limits, r1's `fp_ops` table): a decision, not a fix
  (bit-exact NVIDIA polynomials would have to be reimplemented; 1 round).
* Wave64 through the shim (the translator has `--wave 64`, r2 tested it on RDNA wave64; the shim always asks for wave32) and CDNA: needs MI hardware.
* Library forwarding (cuBLAS to rocBLAS, ...), M3: step 1 (cuBLAS on hipBLAS) is on branch `m3-cublas`, see `M3_BLAS.md`; cuFFT and cuRAND not started (about 1 round each).
* More boards: only the RX 6800 was used (the RX 6700 XT is off limits since the ds_read_b96 wedge).
