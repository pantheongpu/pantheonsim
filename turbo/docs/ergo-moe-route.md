# A PyTorch MoE expert loop's routing on the host, and turbo_gemm16 in place (round 19, part torchmoe)

Branch `r19-torchmoe` (off `r15-ergo-fold` 48eb98f2, patches 0001 to 0035), patches `turbo/patches/0041-moe-route.patch` and
`turbo/patches/0042-gemm16-view.patch`, code `turbo/files/include/vgpu/runtime/turbo_route.hpp` and `turbo/files/include/vgpu/simd/turbo_gemm16_view.hpp`,
tests `turbo/files/tests/unit/test_turbo_route.cpp` and `test_turbo_gemm16_view.cpp` (both in the CPU turbo tests step of `.github/workflows/turbo.yml`).
Scripts `scripts/r19/`: `moe_prove.sh` and `moe_torch_sweep.py` (bits), `moe_ab_all.sh` (timing, through `scripts/r17/ri_ab.py`), `mutate_route.sh`
(mutation check of the route test). Raw data `docs/ergo-moe-route-data/`. Earlier pages: `turbo/docs/ergo-ri.md` (patch 0033, which named what this round takes:
`nonzero`'s kernels and `index_add_` as most of the rest of the decode, and `MemoryManager::read_chunks` from `turbo_gemm16`), `turbo/docs/ergo-combined.md`,
`turbo/docs/real-models.md`.

## Result in one paragraph

Under `--mode turbo`, PyTorch's `nonzero` (four kernels: cub's count, init and one-tile select, and `write_indices`) and `index_add_` (two kernels: the
sm_90+ `tma_scatter_add_kernel`, and the elementwise scatter kernel with `ReduceAdd`) are worked out on the host from device memory and written with the
bytes the simulator would leave (0041), and `turbo_gemm16`'s 16-bit products read their operator in place instead of a `cudaMemcpy` per product (0042).
**Turbo decode, one host thread: mini-Ergo A 16.91 to 22.16 tokens/s (1.31x), B' 6.58 to 7.45 (1.13x), the larger bf16 config 5.62 to 7.44 (1.32x), A with
a 512-token context 6.64 to 7.19 (1.08x); four host threads 1.17x to 1.37x; turbo prefill 1.11x to 1.19x. Simple mode is unchanged** (0.97x to 1.03x
over 16 rows, inside the A/A control's spread). Same bits: the generated ids and final logits are the same as the base build with both patches on, with every
routing launch simulated and compared, and with each patch off, in four configs; 0042 is bit-identical to the copying products by construction and by test.
Most of the gain is 0041 (route only: A 1.33x, larger 1.17x decode); 0042 alone is 1.01x on A and 1.07x on the larger config. The proxies are small
hand-written models with random weights, not Ergo (`turbo/docs/ergo-proxy.md`, "Limits").

## Setup

Rig `i-0xxxxxxxxxxxxxxxx` (us-east-2), c7i.2xlarge: 8 vCPU Xeon Platinum 8488C (4 cores x 2 threads; vCPU n and n + 4 are one core), Ubuntu 24.04 (kernel
7.0.0-1021-aws), no GPU. Engine built natively with g++ 13 and the CUDA 13.0 packages, `-DVGPU_LTO=OFF`. A = `r15-ergo-fold` 48eb98f2, B = this branch (the
rig's tree is an rsync of the commits; the timing sets were run on da05c38a, the proof on 2ee2e07b, see "Builds measured"). License: test key,
`--machines any`. PyTorch 2.14.1+cu130, simulated GPU `nvidia/rtx5090`, `scripts/ergo-proxy/mini_ergo.py` with the four configs of `turbo/docs/ergo-ri.md`:
A (`--new 16`), B' (`--hidden 1024 --layers 12 --q-heads 16 --kv-heads 2 --head-dim 64 --expert-ff 512 --prompt 128 --new 8`), larger (`--hidden 4096
--layers 4 --q-heads 32 --kv-heads 4 --head-dim 128 --experts 64 --topk 8 --expert-ff 512 --dense-ff 4096 --vocab 4096 --window 64 --prompt 32 --new 4
--dtype bfloat16`) and P512 (`--prompt 512 --new 2`). Timing: 5 alternating pairs per set (the order flips every pair and between modes), a result cache
of its own per build and mode, one host thread pinned to vCPU 2 or four host threads on vCPUs 0 to 3 (one per core); medians with the lowest and highest.

## Step 1: what the decode launches (base build, config A)

`VGPU_COUNTERS_FILE` over `--new 1` and `--new 9`, the difference (`scripts/r10/decode_kernels.py`; the host paths are off with counters, so this is the
simulator's view): 1,210 launches a token. The routing kernels: cub's select sweep 14.9% of the decode's warp instructions (112 launches a token),
the elementwise `ReduceAdd` scatter 4.3% (56), cub's reduce 3.4% (112), `write_indices` 1.1% (56), cub's init 0.5% (112): 448 of the 1,210 launches. A decode
step's `index_add_` of one token takes the elementwise kernel; the prefill's (several tokens an expert, rows a multiple of 16 bytes) takes
`tma_scatter_add_kernel`, which `index_add_` reaches through `scatter_add_` (PyTorch 2.14.1 `Indexing.cu`, "Fast path ... alpha == 1"). The largest
single kernel left is an `elementwise_kernel` at 49% (128 launches); it is not this part's.

## Step 2: the patches

**0041 (`turbo_route.hpp`)**, as patch 0033 does it: a kernel is taken by its mangled name, its arguments are read by the layout PyTorch's source gives
them (layouts read off this PyTorch's launches with `VGPU_HOSTGPU_CAPTURE`), every launch must pass checks that admit only a closed form that does not
depend on the order of the threads, and the result is worked out from device memory before the launch as byte runs to write. Taken:

| family | kernel | closed form | declined when |
| --- | --- | --- | --- |
| `nz_count` | cub `DeviceReduceSingleTileKernel` over `NonZeroOp<T>` | `*out = init + the number of non-zero flags` | float flags (their `!= 0` depends on flushing), a bool byte other than 0 or 1, more than one block |
| `nz_init` | cub `DeviceCompactInitKernel<ScanTileState<int>>` | 32 padding descriptors {OOB, 0}, the tiles' {INVALID, 0}, `*num_selected = 0` | a grid that does not cover the tiles |
| `nz_select` | cub `DeviceSelectSweepKernel`, counting iterator, flags | one tile, one partition: the positions of the set flags and their count | more than one tile (the 512-token prefill: 112 launches) |
| `nz_indices` | `write_indices<long>` | the flat positions to one coordinate per dimension | a shape the launcher would not make |
| `scatter_add` | `_scatter_gather_elementwise_kernel<128, 8>` with `ReduceAdd`, half, bf16, float, double | each element `fastAtomicAdd`: packed pair add (with a zero in the other half), or the compare-and-swap add, or the plain f32/f64 add, by the simulator's own atomic rules | two values for one place, an index out of range, overlap, a 32-bit offset that could wrap, a CAS-path sum that is a NaN (below) |
| `tma_add` | `tma_scatter_add_kernel<T, I>`, T half, bf16, float, double, I int or long | row `idx[e]` += row `e` element by element (`cp.reduce.async.bulk`), `exec::reduce_value` | repeated or overlapping rows, misalignment (the bulk copies need 16 bytes), a launch shape not the launcher's, rows meeting `src` or `idx` |

The first two launches of every kernel are simulated and compared (`VGPU_TURBO_ROUTE_VERIFY=<n>|all`); a difference turns that kernel off for the
process. Off with `VGPU_COUNTERS`/`VGPU_COUNTERS_FILE`, with a card in the loop and while launches are captured; `VGPU_TURBO_ROUTE=0` opts out and
`VGPU_TURBO_ROUTE_TRACE=1` prints per kernel what was taken, verified, declined, the host time and the bytes written. The hook is in `Device::launch`
directly after 0033's (`check_launch` first, then the write, the telemetry note and `digest_launch`, as for a simulated launch).

Two things the verification found, both fixed before the measurements below:

* `tma_scatter_add_kernel` added a 512-token prefill's 14.7 million half elements through `exec::reduce_value` one at a time: 539 ms, slower than four
  simulator threads (turbo prefill at four threads fell to 0.88x on P512 and 0.91x on B'). The half and bfloat16 rows are now added eight at a time with
  AVX2 and F16C (the float sum of two halves or two bfloat16 values rounded once to the format is the correctly rounded sum: 24 >= 2 x 11 + 2), 16 ms for
  the same prefill, NaN still the canonical 0x7FFF; the 112 such launches of P512 compared equal with `VERIFY=all`.
* The compare-and-swap add of a half (element 0 of a row in a high half, or the tensor's last element) is `HADD2` on the card, which turbo runs with its
  own packed kernel (`hfma2_m` of the turbo table), and that kernel's NaN keeps the payload the host leaves (0x7E00 for NaN plus a number), not 0x7FFF
 . The sweep's seed 0 case `index_add[41]` showed it. Such a launch (a NaN sum on that path) is now
  declined; the packed and plain adds go through the atomics' rules, which agree.

**0042 (`turbo_gemm16_view.hpp`)**: `cublasGemmEx` and `cublasLtMatmul` products that patch 0027 runs as `gemm_tn` (rows of op(A)) or `gemm_nn` (columns of
op(A)) now hand the operator's pieces from 0024's `vgpu_turbo_with_device_view_v1` (under the API lock a copy would hold) to `gemm_tn_view` / `gemm_nn_view`:
every line that lies whole inside one 64 KiB chunk with bytes of its own, on an even address, is read where it is; the others are assembled first. Same
kernels, same lines, same order: `gemm_tn`'s output is a per-row dot product; `gemm_nn`'s is a chain of fused multiply-adds in the order of p, and
`gemm_nn_view` calls the kernel on `gemm_nn`'s own segments of columns, because the axpy kernel takes its columns in fours and two NaNs meeting in one
FMA keep the payload of the operand the instruction form names first (the unit test found that with its random NaN operands). If the view declines (a
range it does not serve), the copying path runs as before. `VGPU_TURBO_GEMM16_VIEW=0` goes back to copying; `VGPU_TURBO_GEMM16_TRACE=1` counts. In config A
4,788 products (1.07 GB of operator) were read in place and none declined.

## Step 3: before and after

Turbo, tokens/s, median (lowest to highest), base `r15-ergo-fold` against this branch (da05c38a), 5 pairs. Raw: `docs/ergo-moe-route-data/ab/`.

| config, threads | turbo decode before | after | after / before | turbo prefill after / before | simple decode after / before |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, 1 | 16.912 (16.310 to 17.596) | 22.164 (19.722 to 22.868) | 1.311 | 1.138 | 0.996 |
| B', 1 | 6.577 (6.468 to 6.644) | 7.446 (7.301 to 7.579) | 1.132 | 1.192 | 1.001 |
| larger, 1 | 5.616 (5.578 to 5.715) | 7.439 (7.068 to 7.450) | 1.325 | 1.151 | 1.034 |
| P512, 1 | 6.639 (6.479 to 6.751) | 7.193 (6.890 to 7.500) | 1.083 | 1.147 | 1.019 |
| A, 4 | 16.754 (16.666 to 17.185) | 22.985 (22.275 to 23.390) | 1.372 | 1.112 | 1.003 |
| B', 4 | 6.747 (6.617 to 6.841) | 7.925 (7.824 to 7.974) | 1.175 | 1.161 | 0.981 |
| larger, 4 | 5.761 (5.675 to 5.970) | 7.444 (7.377 to 7.608) | 1.292 | 1.152 | 0.997 |
| P512, 4 | 8.809 (8.012 to 9.249) | 10.312 (9.657 to 10.532) | 1.171 | 1.107 | 0.989 |

A/A control (base against itself, config A): one thread 1.009 turbo decode, 1.002 simple decode, 0.992 turbo prefill; four threads 0.995, 1.003, 1.006.
Simple prefill after / before: 0.967 to 1.010 over the 8 rows. The same hash in A and B in every row and mode.

Which patch (turbo, one thread, the other switched off in B):

| config | 0041 only (`VGPU_TURBO_GEMM16_VIEW=0`): decode, prefill | 0042 only (`VGPU_TURBO_ROUTE=0`): decode, prefill |
| --- | ---: | ---: |
| A | 1.330, 1.145 | 1.007, 0.995 |
| larger | 1.165, 1.111 | 1.072, 1.030 |

0042 pays where the operators are large (the larger config's hidden 4096); on A its products are small and the copy was cheap.

## Same bits

`scripts/r19/moe_prove.sh` (four threads, vCPUs 0 to 3; logs and verdict in `docs/ergo-moe-route-data/prove/`): for each config, seven runs: turbo base,
turbo new, turbo new with `VGPU_TURBO_ROUTE_VERIFY=all`, turbo new with `VGPU_TURBO_ROUTE=0`, turbo new with `VGPU_TURBO_GEMM16_VIEW=0`, simple base,
simple new; the hash of the ids and final logits and the dumped final logits bit for bit must match base in each mode; with `VERIFY=all` every routing
launch is compared (none differed, none was turned off), simple mode and the route-off run take no routing launch, simple mode and the view-off run read
no product in place.

| config | turbo hash | simple hash | routing launches on the host | compared with VERIFY=all | products read in place |
| --- | --- | --- | ---: | ---: | ---: |
| A | 6cdec9ec0c3ac9b4 | 39b2056f7e636513 | 7,702 | 7,714 | 4,788 |
| B' | b91bcf761e9e5d0e | a9301eaf8a4c32fb | 6,478 | 6,490 | 4,459 |
| larger | e426ad42eeaacb61 | 16a47a888b971ca9 | 3,354 | 3,366 | 1,285 |
| P512 | bdd4faa083b403ca | 2ae8aa9ac97016a1 | 1,332 (112 declined: multi-tile select) | 1,344 | 596 |

`scripts/r19/moe_torch_sweep.py`, seeds 0 and 1, 272 cases each (`nonzero` of bool, integer and float flags of 1 to 4 dimensions; `index_add_` of half,
bf16, float and double with NaN, both zeros, infinities and subnormals, repeated rows included; the router mask and expert-row shapes of the proxies):
`nonzero` equal to the CPU in every case, and one checksum of every result as is, with `VERIFY=all` and with the path off. Repeated rows get small integers:
their adds come in the threads' order, and with random values the base build itself gave a different checksum from run to run at four threads.

## The tests

`test_turbo_route` (9 cases): the kernels written out from their source (PyTorch 2.14.1 `Nonzero.cu`, `ScatterGatherKernel.cu`, `TmaScatterAddKernel.cu`,
`fastSpecializedAtomicAdd`, CCCL's tile-state init) with their own half and bfloat16 arithmetic, run thread by thread in shuffled orders over a
MemoryManager, against the host path: the same bytes or a decline, never other bytes; names exactly as a mini-Ergo run launched them; the launches the
closed form does not cover; a kernel turned off on a mismatch. Mutation check (`scripts/r19/mutate_route.sh`, run on ec9d754f): an add made a max, the high half of a
packed add put in the low half, a count off by one, select positions without their start, and the overlap check removed: each fails the test.
`test_turbo_gemm16_view` (3 cases): every product made both ways over random piece layouts (64 KiB and odd chunks, fill pieces, odd host addresses, a
pitch wider than a line), every instruction-set target the host has, one and three threads, bit for bit with random NaNs among the operands. Both pass on
the rig with `test_turbo_copy` and `test_turbo_gemm16`.

## Builds measured

The timing sets ran on da05c38a. After them one change went in (2ee2e07b): the compare-and-swap NaN decline above, a branch taken only for a NaN sum,
which the proxies never produce. The proof was run again on 2ee2e07b (`VERDICT: PASS`, `docs/ergo-moe-route-data/prove/verdict.txt`), with a
confirmation A/B at one thread, turbo (`docs/ergo-moe-route-data/ab3/`): A decode 16.679 to 21.812 (1.308), prefill 1.151; the larger config decode
5.657 to 7.443 (1.316), prefill 1.187; same hashes. `docs/ergo-moe-route-data/ab-run1/` is the first full A/B, before the eight-wide `tma_add` (the
four-thread prefill losses of Step 2 are there, with the split that found them: `route-only-P512-t4` 0.899, `view-only-P512-t4` 1.026).

## Not done, and why

* **A card in the loop** (`VGPU_HOST_GPU=turbo`): 0041 is off there, as 0033 is; nothing was run with a card. 0042 is turbo CPU only.
* **A multi-tile `nonzero`** (the 512-token prefill's router mask) is simulated: the decoupled look-back between tiles is the
  part of cub not to take by name.
* **`index_add_` with repeated rows** (two tokens adding into one row) is simulated: the order of the adds is the threads'.
* **The CAS-path NaN** of a half `index_add_` is simulated (above); matching turbo's `hfma2_m` payload would tie this file to that kernel's NaN rule.
* **The remaining decode**: the largest kernel is an `elementwise_kernel` at 49% of the base decode's warp instructions; not this part's.
* **Counters for launches done on the host**: none are reported (the path is off with counters).
* **Host threads inside the host operations**: one thread (P512's whole prefill is 16 ms of `tma_add` and under 10 ms for the rest).
* Not run: any card, Ollama, the engine's full unit and e2e suites (only `test_turbo_route`, `test_turbo_gemm16_view`, `test_turbo_copy`,
  `test_turbo_gemm16` on this rig), AMD, a PyTorch other than 2.14.1+cu130 (a build that lays the arguments out differently fails the first verification
  and is simulated, by design; not tried), `perf` profiles after the patches.
