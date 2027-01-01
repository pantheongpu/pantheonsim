# PyTorch's pure copy kernels as host memory operations (round 17, part ri)

Branch `r17-ri` (off `r15-ergo-fold` bffc61fc), patch `turbo/patches/0033-turbo-copy.patch`, code `turbo/files/include/vgpu/runtime/turbo_copy.hpp`,
test `turbo/files/tests/unit/test_turbo_copy.cpp`. Scripts: `scripts/r17/ri_ab.py` and `ri_ab_all.sh` (timing), `ri_prove.sh` and `ri_torch_sweep.py` (bits).
Raw data: `docs/ergo-ri-data/`. Earlier pages: `turbo/docs/ergo-launch.md` (which found that one kernel, the `repeat_interleave` of the KV cache, is 49% of the
mini-Ergo decode's warp instructions), `turbo/docs/ergo-proxy.md`, `turbo/docs/ergo-combined.md`.

## Result in one paragraph

Under `--mode turbo`, a launch of one of three PyTorch kernels that only move elements is no longer simulated: the bytes are moved on the host, and device
memory ends with the bytes the kernel would have left. The three are TensorIterator's same-dtype copy with a non-contiguous side (`repeat_interleave`,
`expand().clone()`, `transpose().reshape()`), the index gather `x[idx]`, and `torch.cat`'s vectorized kernel. **Turbo decode, one host thread: 14.06 to 18.94 tokens/s (1.35x) on
mini-Ergo A, 4.31 to 7.05 (1.64x) on B', 5.30 to 6.44 (1.22x) on the larger config and 4.11 to 7.43 (1.81x) with a 512-token context; prefill 1.02x to 1.03x; with eight host threads the decode gains 1.12x to 1.25x. Simple mode is unchanged** (the path is turbo
only; A/A control 0.998 on turbo decode, 1.001 on simple decode, one thread). Same bits: the generated ids and final logits are the same with the path on, off, and with every such launch simulated and compared
(5,274 launches over four configs, none differing). The proxies are small hand-written models with random weights, not Ergo (`turbo/docs/ergo-proxy.md`, "Limits").

## Setup

Rig `i-0xxxxxxxxxxxxxxxx` (us-east-2), c7i.4xlarge: 16 vCPU Xeon Platinum 8488C (Sapphire Rapids, 8 cores x 2 threads; vCPU n and n + 8 are one core), 30 GB,
Ubuntu 24.04.5 (kernel 7.0.0-1021-aws), no GPU. Engine built natively (`cmake -B build -DVGPU_LTO=OFF`, g++ 13.3, CUDA 13.0 packages from NVIDIA's apt
repository, as the CI toolchain image installs them). A = `r15-ergo-fold` bffc61fc (patches 0001 to 0029: **this is the first build of that stacked tree; it
built and ran with no change**, and gave the two hashes `turbo/docs/ergo-launch.md` records for config A). B = this branch (the rig's tree is an rsync of the commit; the
header the build compiled has the same sha256 as the committed one). License: test key, `--machines any`. PyTorch 2.14.1+cu130, simulated GPU `nvidia/rtx5090`,
`scripts/ergo-proxy/mini_ergo.py`:

* **A**: defaults (hidden 512, 8 layers, 16 experts top-8, prompt 64), `--new 16`;
* **B'**: `--hidden 1024 --layers 12 --q-heads 16 --kv-heads 2 --head-dim 64 --expert-ff 512 --prompt 128 --new 8`;
* **larger**: `--hidden 4096 --layers 4 --q-heads 32 --kv-heads 4 --head-dim 128 --experts 64 --topk 8 --expert-ff 512 --dense-ff 4096 --vocab 4096 --window 64 --prompt 32 --new 4 --dtype bfloat16` (the larger config of `turbo/docs/ergo-combined.md`);
* **P512**: A with `--prompt 512 --new 2` (a longer prefill, and decode steps over a 512-token cache).

Timing: `scripts/r17/ri_ab.py` (round 15's `launch_ab.py` with the prefill reported and a result-cache directory per build and mode, emptied before the first
pair), 5 alternating pairs, the order flipping every pair and between the modes, `taskset`. **One host thread** (`VGPU_THREADS=1`, vCPU 2, its sibling idle) and
**eight host threads** (`VGPU_THREADS=8`, vCPUs 0 to 7, one per core). Nothing else ran on the rig during a set. The first pair of every set has a slower
prefill than the others (the caches of that set are empty); it is the low end of each prefill range, on both sides alike.

## Step 1: where the decode's instructions go (base build, config A)

Per-kernel counters of the decode steps alone (`VGPU_COUNTERS_FILE`, 9 tokens minus 1; `docs/ergo-ri-data/prof/base-turbo-A.decode-kernels.txt`). A token is 1,210
launches and 1.87 million warp instructions:

| Kernel | launches a token | warp instructions a token | share |
| --- | ---: | ---: | ---: |
| `elementwise_kernel` of `direct_copy_kernel_cuda` (half): the `repeat_interleave` of K and V in each of the 8 layers | 16 | 925,184 | 49.4% |
| cub `DeviceSelectSweepKernel` (the `nonzero` of the expert loop) | 112 | 278,432 | 14.9% |
| `_scatter_gather_elementwise_kernel`, `ReduceAdd` (`index_add_`) | 56 | 79,968 | 4.3% |
| `index_elementwise_kernel` of `index_kernel_impl` (`xf[rows]`, `gate[rows, slot]`, `emb[ids]`) | 113 | 78,004 | 4.2% |
| cub `DeviceReduceSingleTileKernel` | 112 | 64,176 | 3.4% |
| `CatArrayBatchedCopy_vectorized` (the KV cache grows by a token) | 16 | 56,408 | 3.0% |
| everything else (31 kernels, none over 3.0%) | | | 20.8% |

The first, fourth and sixth rows move elements and do nothing else: 56.6% of the decode's warp instructions and 145 of its 1,210 launches a token.

## Step 2: the patch (`0033-turbo-copy.patch`; turbo only)

Nothing is inferred from machine code. `turbo_copy.hpp` knows three kernel templates of PyTorch's source ("families"):

| Family | Kernel (by mangled name) | Arguments read | Host operation |
| --- | --- | --- | --- |
| copy | `at::native::elementwise_kernel<nt, vt, gpu_kernel_impl_nocast<direct_copy_kernel_cuda's [](T x) { return x; }>::lambda(int)>`, T one of half, bfloat16, the float, integer and complex types (**not bool**: the kernel loads a bool through `c10::load<bool>`, which makes any non-zero byte 1) | `N`; the lambda: an `OffsetCalculator<2, uint32_t>` (dims, 25 `IntDivider`s, 25 x 2 byte strides) and the two data pointers | a gather: runs of the input, by its strides, into a contiguous output |
| index | `at::native::index_elementwise_kernel<nt, vt, gpu_index_kernel<index_kernel_impl<OpaqueType<es>>'s lambda>::lambda(int)>` (`index_put` is another function and is not taken) | `N`; the lambda: an `OffsetCalculator<3>`, output, input, the number of index tensors, their pointers, the sizes and strides of the indexed dimensions | every index read (int64), checked against its size, wrapped if negative; one element copied |
| cat | `at::native::(anonymous)::CatArrayBatchedCopy_vectorized<OpaqueType<es>, unsigned, Dims, batch, 1, alignment, elems_per_vec>` | output, the per-input metadata (pointer, offset, size and element count of up to `batch` inputs), the output's sizes and strides, the concat dimension, the trailing size | each input's 8- or 16-byte vectors to the places the kernel's own 32-bit index arithmetic gives |

A launch is done on the host only when all of this holds; anything else is simulated as before, and the simulator then also raises whatever error the launch deserves:

* the launch has the shape the template's launcher gives it (`block = nt`, `grid = ceil(N / (nt * vt))` for the first two; one block row per input for cat) and
  the launch checks the simulator makes pass (they are made first);
* copy and index: every `IntDivider` is the one PyTorch makes for its divisor (then its multiply-and-shift is the quotient), the output is contiguous in the
  iterator's order, `N` is inside the shape, and no offset can wrap in 32 bits; index: every index is inside its dimension (the kernel asserts otherwise);
  cat: no size the kernel divides by is zero, every pointer is aligned to a vector, and the vectors' destinations are one run of places, each written once;
* nothing the launch reads overlaps what it writes (then the order of the kernel's stores does not matter, and the closed form is the result);
* both ranges are what `MemoryManager::view_run` (patch 0024) accepts: wholly inside one ordinary allocation, no fault armed, no host mapping, no trial in
  progress. The bytes are written with `MemoryManager::write`, so the result cache's record of device memory sees the write.

**The first launches of every kernel are checked against the simulator.** Two by default (`VGPU_TURBO_COPY_VERIFY=<n>`, or `all`): the launch is simulated as
before, then the host result is computed and compared with what the simulator wrote. One differing byte turns the path off for that kernel for the rest of
the process and prints one line. This is the guard against a PyTorch build whose kernel of that name is not the source this page read (the argument layout
is the compiler's, and was read from PyTorch 2.14.1+cu130's launches).

The hook is in `Device::launch` (`src/runtime/runtime.cpp`), before the result cache. It is **off when a card is in the loop** (`VGPU_HOST_GPU`: not tested, see
"Not done"), while launches are captured, and with `VGPU_COUNTERS` or `VGPU_COUNTERS_FILE` set: a launch done on the host reports no counters (as a launch
that turbo runs on the card reports none), so a profile run simulates every kernel and is whole. `VGPU_TURBO_COPY=0` opts out; `VGPU_TURBO_COPY_TRACE=1` prints,
at exit, the launches taken, verified and declined per kernel.

## Step 3: before and after

Tokens/s, median (range) of 5 alternating pairs; before = `r15-ergo-fold`, after = this branch (all three families). The hashes are the same before and after
in every row. **One host thread, pinned to vCPU 2** (`docs/ergo-ri-data/ab/*-t1.*`):

| config | mode | phase | before | after | after / before | hash (both) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| A | simple | decode | 10.270 (10.111 to 10.339) | 10.259 (10.136 to 10.305) | 0.999x | `39b2056f7e636513` |
| A | simple | prefill | 58.980 (41.490 to 59.050) | 58.850 (40.790 to 59.210) | 0.998x | `39b2056f7e636513` |
| A | turbo | decode | 14.056 (13.772 to 14.141) | 18.944 (18.556 to 19.031) | **1.348x** | `6cdec9ec0c3ac9b4` |
| A | turbo | prefill | 64.550 (44.060 to 64.800) | 65.840 (44.430 to 66.220) | 1.020x | `6cdec9ec0c3ac9b4` |
| B' | simple | decode | 2.709 (2.693 to 2.716) | 2.709 (2.688 to 2.720) | 1.000x | `a9301eaf8a4c32fb` |
| B' | simple | prefill | 29.600 (26.520 to 29.610) | 29.600 (26.540 to 29.630) | 1.000x | `a9301eaf8a4c32fb` |
| B' | turbo | decode | 4.310 (4.290 to 4.318) | 7.049 (6.948 to 7.078) | **1.635x** | `b91bcf761e9e5d0e` |
| B' | turbo | prefill | 34.470 (30.370 to 34.510) | 35.620 (31.310 to 35.700) | 1.033x | `b91bcf761e9e5d0e` |
| larger | simple | decode | 1.954 (1.949 to 1.956) | 1.949 (1.941 to 1.962) | 0.997x | `16a47a888b971ca9` |
| larger | simple | prefill | 14.090 (11.620 to 14.250) | 14.110 (11.530 to 14.230) | 1.001x | `16a47a888b971ca9` |
| larger | turbo | decode | 5.296 (5.288 to 5.305) | 6.441 (6.336 to 6.456) | **1.216x** | `e426ad42eeaacb61` |
| larger | turbo | prefill | 18.230 (14.440 to 18.330) | 18.760 (14.820 to 18.830) | 1.029x | `e426ad42eeaacb61` |
| P512 | simple | decode | 2.957 (2.838 to 3.007) | 2.993 (2.910 to 3.026) | 1.012x | `2ae8aa9ac97016a1` |
| P512 | simple | prefill | 75.310 (70.590 to 75.650) | 75.350 (70.550 to 75.550) | 1.001x | `2ae8aa9ac97016a1` |
| P512 | turbo | decode | 4.114 (3.984 to 4.136) | 7.429 (7.032 to 7.465) | **1.806x** | `bdd4faa083b403ca` |
| P512 | turbo | prefill | 91.540 (84.660 to 91.730) | 94.220 (86.830 to 94.390) | 1.029x | `bdd4faa083b403ca` |
| A, control (before against before) | simple | decode | 10.260 (10.141 to 10.301) | 10.272 (10.176 to 10.307) | 1.001x | `39b2056f7e636513` |
| A, control (before against before) | simple | prefill | 58.950 (41.690 to 59.280) | 58.780 (41.160 to 59.240) | 0.997x | `39b2056f7e636513` |
| A, control (before against before) | turbo | decode | 14.094 (13.811 to 14.157) | 14.061 (13.865 to 14.148) | 0.998x | `6cdec9ec0c3ac9b4` |
| A, control (before against before) | turbo | prefill | 64.410 (43.430 to 64.920) | 64.650 (44.220 to 64.740) | 1.004x | `6cdec9ec0c3ac9b4` |

**Eight host threads, pinned to vCPUs 0 to 7** (`ab/*-t8.*`):

| config | mode | phase | before | after | after / before | hash (both) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| A | simple | decode | 11.638 (10.684 to 11.729) | 11.674 (11.058 to 11.741) | 1.003x | `39b2056f7e636513` |
| A | simple | prefill | 71.070 (51.060 to 72.280) | 71.060 (51.460 to 71.580) | 1.000x | `39b2056f7e636513` |
| A | turbo | decode | 15.812 (14.937 to 16.017) | 19.682 (18.133 to 19.705) | **1.245x** | `6cdec9ec0c3ac9b4` |
| A | turbo | prefill | 73.300 (52.790 to 73.750) | 74.160 (52.590 to 74.260) | 1.012x | `6cdec9ec0c3ac9b4` |
| B' | simple | decode | 3.427 (3.393 to 3.472) | 3.444 (3.302 to 3.468) | 1.005x | `a9301eaf8a4c32fb` |
| B' | simple | prefill | 78.670 (62.750 to 79.600) | 77.500 (62.450 to 78.020) | 0.985x | `a9301eaf8a4c32fb` |
| B' | turbo | decode | 5.914 (5.772 to 5.945) | 7.195 (7.078 to 7.267) | **1.217x** | `b91bcf761e9e5d0e` |
| B' | turbo | prefill | 82.920 (65.380 to 83.910) | 84.840 (66.940 to 85.480) | 1.023x | `b91bcf761e9e5d0e` |
| larger | simple | decode | 2.506 (2.484 to 2.520) | 2.493 (2.474 to 2.504) | 0.995x | `16a47a888b971ca9` |
| larger | simple | prefill | 19.130 (15.810 to 19.610) | 19.270 (15.420 to 19.400) | 1.007x | `16a47a888b971ca9` |
| larger | turbo | decode | 5.742 (5.545 to 5.869) | 6.445 (6.267 to 6.591) | **1.122x** | `e426ad42eeaacb61` |
| larger | turbo | prefill | 25.340 (19.260 to 25.850) | 25.560 (19.350 to 25.740) | 1.009x | `e426ad42eeaacb61` |
| P512 | simple | decode | 6.607 (6.353 to 6.677) | 6.523 (6.369 to 6.657) | 0.987x | `2ae8aa9ac97016a1` |
| P512 | simple | prefill | 285.070 (235.940 to 288.880) | 283.050 (234.940 to 288.900) | 0.993x | `2ae8aa9ac97016a1` |
| P512 | turbo | decode | 8.182 (7.654 to 8.399) | 10.121 (9.892 to 10.837) | **1.237x** | `bdd4faa083b403ca` |
| P512 | turbo | prefill | 302.680 (243.590 to 310.790) | 313.200 (249.130 to 317.020) | 1.035x | `bdd4faa083b403ca` |
| A, control (before against before) | simple | decode | 10.688 (10.495 to 11.700) | 11.126 (10.713 to 11.646) | 1.041x | `39b2056f7e636513` |
| A, control (before against before) | simple | prefill | 71.120 (51.400 to 72.330) | 71.120 (51.380 to 72.420) | 1.000x | `39b2056f7e636513` |
| A, control (before against before) | turbo | decode | 15.802 (13.731 to 15.942) | 15.736 (14.411 to 15.992) | 0.996x | `6cdec9ec0c3ac9b4` |
| A, control (before against before) | turbo | prefill | 73.310 (51.840 to 74.730) | 73.050 (52.280 to 74.310) | 0.996x | `6cdec9ec0c3ac9b4` |

Reading the tables:

* Simple mode: 0.985x to 1.012x over the sixteen simple rows, around 1.000, with the same hashes. The one-thread control reads 0.997x to 1.004x; the
  eight-thread control is noisier (its simple decode reads 1.041x, before against before), so an eight-thread ratio is good to about 4%.
* Turbo decode gains most where the cache is long against the rest of the step: 1.81x with a 512-token context, 1.64x on B' (128-token prompt, 12 layers),
  1.35x on A, 1.22x on the larger config (4 layers, a 32-token prompt, and matrix products that are most of its step).
* With eight host threads the gain is smaller (1.12x to 1.25x): the likely reason (not measured apart) is that the simulator spread the copy kernel's blocks over the eight threads before, and the host operation is
  one thread; what the other kernels cost does not change.
* Prefill: 1.02x to 1.03x in turbo at one thread, 1.01x to 1.04x at eight (inside the eight-thread noise). A prefill makes the same copies once, over a
  forward pass that is mostly matrix products.

The step from two families to three, one host thread (`docs/ergo-ri-data/ab-two-families/`: the same method on the build before the cat family was added):

| config | turbo decode, before | two families (copy, index) | ratio | before (final set) | three families (with cat) | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 14.072 | 18.722 | 1.330x | 14.056 | 18.944 | 1.348x |
| B' | 4.312 | 6.927 | 1.606x | 4.310 | 7.049 | 1.635x |
| larger | 5.269 | 6.324 | 1.200x | 5.296 | 6.441 | 1.216x |
| P512 | 4.044 | 7.205 | 1.782x | 4.114 | 7.429 | 1.806x |

## Where the decode goes after the patch

`perf record -F 1999 --call-graph dwarf` of the decode loop only, config A, turbo, one thread, every sample put in one bucket by its call chain
(`scripts/r15/launch_overhead.py`; `docs/ergo-ri-data/prof/`):

| bucket | before (`r15-ergo-fold`) | after |
| --- | ---: | ---: |
| `run` (simulating kernels) | 55.2% | 40.9% |
| `other` (PyTorch, Python, the CUDA library shims outside a launch, copies between host and device) | 33.0% | 42.4% |
| `launch` (per-launch work around a kernel) | 7.0% | 10.5% |
| `gemm` (host matrix products) | 4.8% | 6.3% |

The shares are of a decode that is 1.35x shorter, so `run` fell from 55 to about 30 on the old scale and the other three moved little (31, 8 and 5). One thing in
`other` is worth a look by whoever owns patch 0027: `MemoryManager::read_chunks` is 7.0% of the decode after the patch (8.8% measured on the two-family
build with a `cudaMemcpy` interposer: about 66 MB a token, device to host). It is `turbo_gemm16` reading its 16-bit operators out of device memory on
every product; patch 0024's in-place view would remove it. Not touched here (`cublas_api.cpp` belongs to other parts of this round).

## Same bits

`scripts/r17/ri_prove.sh` on the rig, eight host threads (`docs/ergo-ri-data/prove/verdict.txt`): PASS.

* **mini-Ergo, turbo, four configs**: the hash of the generated ids and the final logits, and the dumped final logits bit for bit, are the same for the base
  build, this branch, this branch with `VGPU_TURBO_COPY_VERIFY=all` (every copy, index and cat launch simulated and its bytes compared with the host
  result: 2,439 launches on A, 1,980 on B', 445 on the larger config, 410 on P512; none differed, none was turned off) and this branch with
  `VGPU_TURBO_COPY=0`. With the default setting 2,433, 1,974, 439 and 404 of those launches ran on the host.
* **mini-Ergo, simple**: base against this branch, the same hash and logits; the path's trace is empty (it is never asked in simple mode).
* **PyTorch operations against the CPU** (`ri_torch_sweep.py`, two seeds, 304 cases each): permuted, expanded, stepped and transposed copies, `repeat_interleave`,
  `copy_` into a permuted view, and `x[idx]` with one, two and broadcast index tensors and negative indices, over eleven element types (half, bfloat16, float,
  double, four integer widths, uint8, bool, complex64), with NaN, infinity and minus zero among the values: every result equal to PyTorch's CPU result, with
  the path on, with every launch verified, and with the path off.
* **Every A/B run above** printed the same hash before and after, in both modes.

`scripts/r6prove/prove.sh` was **not run**: it sets `VGPU_COUNTERS=1`, with which this path is off, and its programs are not PyTorch, so it cannot reach
the new code. What stands for it: the hook sits behind `simd::turbo::cpu_turbo_enabled()`, the simple-mode runs above, and a run of config A with
`VGPU_COUNTERS_FILE` set (the trace is empty, every launch is simulated, same hash `6cdec9ec0c3ac9b4`).

## The test (`test_turbo_copy`, in the `turbo` workflow)

Framework-free, no nvcc, no driver. The kernels' meaning is written out in the test from PyTorch's source (`elementwise_kernel`, `index_elementwise_kernel` and
`gpu_index_kernel`, `CatArrayBatchedCopy_vectorized` and `CatArrIndexToOffset`, `OffsetCalculator::get`, `IntDivider`) and run thread by thread, block by block,
over a `MemoryManager`; the host path must leave the same bytes, or decline having written nothing.

* Names: the three templates are taken, with their element sizes; kernels of the same templates that compute, cast or store through an index (a multiply, a
  masked fill, the casting copies, `neg_conj`, `index_put`, scatter/gather, the bool copy, the non-vectorized cat) are not.
* Copy: 1,500 random views (1 to 5 dimensions, permuted, stepped and expanded strides, five element sizes, a source with a uniform chunk), and the launch of
  the first measurement (`repeat_interleave(4)` of a [2, 64, 64] half cache).
* Declined: a grid or block that is not the launcher's, more elements than the shape, zero or negative `N`, a non-contiguous output, input and output that
  overlap, an offset that would wrap, a range that leaves its allocation, an address that is not device memory, a dimension count outside 1 to 25, a divider
  that is not PyTorch's for its divisor, short or extra arguments.
* Index: 600 random gathers with one and two index tensors, negative indices, five element sizes, a table with uniform and untouched chunks; a launch with one
  index out of range is declined and nothing is written.
* Cat: 400 random concatenations (1 to 4 dimensions, any concat dimension, 1 to 5 inputs, empty inputs, 8- and 16-byte vectors, any grid width), and the
  declined cases (an input over the output, a misaligned pointer, two inputs for one place, a zero size, more inputs than the batch).
* A kernel whose host result differs from the "simulator's" by one byte is turned off, and other kernels are not.

Mutation check on the rig (the build's copy of the header edited, the test rebuilt, then restored; the restored header has the committed sha256): with the
overlap check of the copy family removed the test fails (5 of 6); with the divider check removed it fails (5 of 6); with the wrap of a negative index
changed by one the test crashes. Unmutated: 6 of 6.

## Not done, and why

* **The rest of the decode's instructions.** After the patch the largest kernels of config A are the three of `nonzero` (cub's select sweep and reduce, and
  `write_indices`: 45% of what is left), `index_add_` (`ReduceAdd`, 10%: it adds, and its order matters), the elementwise multiplies, compares and SiLU (each
  5% to 8%), and the casting copies (`unrolled_elementwise_kernel` with `LoadWithCast`, `float16_copy`: 5% together; they convert, so they are not moves).
  `nonzero` is a compaction, not a gather, and the scan state of cub's kernels is not something to take by name; it is the next thing to look at for a
  PyTorch decode with an expert loop.
* **`CatArrayBatchedCopy` (not vectorized), `CatArrayBatchedCopy_alignedK_contig`, `vectorized_gather_kernel`, `torch.gather` (`TensorAssign`)**: pure moves
  too, not taken. The first was launched 16 times in a run of config A and never in a steady decode step; `vectorized_gather_kernel` was not launched in the decode steps either, and
  `TensorAssign` is 0.09% of them.
* **A copy with a non-contiguous output** (`x.permute(...).copy_(y)`): declined (the sweep exercises it; it is simulated).
* **With a card** (`VGPU_HOST_GPU=turbo`): the path is off. Its reads come after `before_simulated` and its writes go through `MemoryManager::write`, as a
  host-to-device copy's do, so it should be safe to turn on, but this rig has no card and nothing was run. Whoever has a card rig: remove `!hg &&` from the
  hook and run `scripts/r17/ri_prove.sh`.
* **Counters for launches done on the host**: none are reported. They are a closed form of the launch for these kernels, but the sector and request counts
  depend on addresses warp by warp, and nothing here needed them.
* **Host threads inside the host operation**: one thread; every copy in these runs is under 1 MB.
* Not run: any card, Ollama (its kernels are PTX and none is one of these), the engine's full unit and e2e suites (see "Tests run"), `--profile`, AMD,
  a PyTorch other than 2.14.1+cu130 (a build that lays the lambda out differently fails the first verification and is simulated, by design; not tried).

## Tests run on this tree

On the rig, this branch, `-DVGPU_LTO=OFF`, Ninja; the lists are the ones `.github/workflows/turbo.yml` builds and runs:

* host-GPU logic and gate list: 11 of 11 pass;
* CPU-turbo list (with `test_turbo_copy`): 27 of 27 pass. `test_turbo_bf16` had to be built by name: the workflow finds it with `--target help | grep`, which
  prints nothing for it under Ninja (the workflow uses Makefiles; not changed);
* tier and exact-thread list: 16 of 16; memory-path list: 17 of 17.

**Not run**: the workflow itself on GitHub (no PR, as the round's rules say), the engine's full unit suite, e2e suites, sanitizers, any card test.

## What this means

A PyTorch decode step that broadcasts its KV heads with `repeat_interleave`, grows its cache with `torch.cat` and picks rows by index spent half of its
simulated instructions moving bytes. Those launches now cost what a host copy costs, in turbo, with the simulator's bits. The gain grows with the context
(the copies are proportional to the cache; everything else in a decode step is not). What is left of such a decode is the expert loop's bookkeeping
(`nonzero`, small elementwise kernels), the host matrix products and the framework.
