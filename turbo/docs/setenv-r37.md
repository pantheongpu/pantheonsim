# A program that sets variables while the simulator works

Round 37 part M, patch 0207. A10G (driver 620.70.10), Ubuntu 24.04 (glibc 2.39), PyTorch 2.14.1+cu130, base `9b78cfb09`. No switch: a bug fix.

- **The crash was ours.** Part A7 of round 36 saw 8 of 30 runs die when a second thread of the program calls `setenv` (`addmm-r36.md`, section 5). The engine's and turbo's own `getenv` calls
  read an array of variables that `setenv` had just freed. Of the 37 crashes with a stack on the base, 36 are in our code and one is in PyTorch's own `getenv`.
- **It is not only the router on the CPU.** Exact mode crashes more (17 of 60) and the card path crashes too (4 of 60).
- **After 0207 none of our code crashes in 480 runs.** 5 runs still died, every one in PyTorch's own `getenv`. The same program on the card without the simulator died in 8 of 60 runs,
  in cuBLAS, cuBLASLt and the driver. Such a program is unsafe on glibc 2.39 whatever runs under it; 0207 removes our share.
- **A program whose only readers are ours** (section 5) died in 28 of 60 runs before and 0 of 60 after.
- **It costs next to nothing**: a set variable is read in the same time as before, a run is about 0.2 ms longer, and an exact-mode launch 0.03 to 0.16 us dearer (section 4).

## 1. How often, and where

`scripts/r37-setenv/rate.sh`, A7's program (`host_gpu_r36_setenv.py thread`), all on one rig. "After" is two rounds of 60 runs, on two builds of the patch whose readers are the same:

| how | base: died, of 60 | after: died, of 120 | base: who was reading | after: who was reading |
|---|---|---|---|---|
| turbo, one route table for all runs (A7's "8 of 30") | 7 | 0 | engine 6, PyTorch 1 | |
| turbo, router held on the CPU (`VGPU_HOST_GPU_ROUTE=cpu`) | 9 | 1 | engine 9 | PyTorch 1 |
| turbo, router held on the card (`=card`) | 4 | 3 | turbo 3, engine 1 | PyTorch 3 |
| exact mode | 17 | 1 | engine and turbo 17 | PyTorch 1 |
| native, no simulator | 8 | not run again | cuBLAS 6, cuBLASLt 1, the driver 1 | |

On the card the total hardly moves (4 of 60 against 3 of 120 proves little by itself); there the stacks are the evidence, not the count.

Every stack is in `setenv-r37-data/stacks.tsv`. The most frequent on the CPU path are in the SASS engine's compiler (`VGPU_JIT_DUMP`, `sass/jit.cpp`) and its executor (`VGPU_SASS_TRACE`, `sass/exec_ops.inc`),
which run on a kernel's first use. That code never runs for a kernel the card takes, which fits A7 seeing the crash when the router had learned the CPU. In exact mode one crash was not in
`getenv` but in a walk over `environ` (`runtime/memo.cpp`).

AddressSanitizer names the two sides (base, the unit test of section 5): a read in `read_launch_env`, inside a block that `setenv`'s `__add_to_environ` had passed to `realloc`. So the cause is certain, not inferred:
glibc's `getenv` takes no lock, and `setenv` of a new name moves the array and frees the old one.

## 2. Why not "read once"

The plan was to read the environment once at a safe point. That would change what programs may do:

- A program may set `CUDA_VISIBLE_DEVICES` after our library is loaded and before its first CUDA call. Python programs do.
- `read_launch_env` promises that a variable may change between two launches, and the engine's tests use that.
- There is no safe point after the library's constructor: any later moment can fall inside a `setenv` on another thread.

So 0207 makes the reading itself safe instead, at every place at once:

- **One reader** (`vgpu/env_r37.hpp`, `src/core/env_r37.cpp`). Each thread keeps the list of entries it last checked. A call compares the live array with that list, which reads the array but
  follows no pointer in it. If it is the same, the checked entries are searched.
- **When the array changed**, it is read through the kernel (`process_vm_readv`), which answers a bad address with an error instead of a fault, until two readings agree. A new entry is looked at the same way
  before it is followed. This is what 0189 does for the driver's copy.
- **Entries stay valid**: glibc never frees a string that `setenv` made, and a program must keep what it gave `putenv`.
- **Put in by the linker.** `--wrap=getenv` on the static library `vgpu` sends every `getenv` of the engine and of turbo there, including calls written later. The 16 shim libraries that do not link `vgpu` are named in `CMakeLists.txt`.
- **Walks over `environ`** now use the reader's list: the launch variables, the memo's key, the compiler's child process, the persistent helper, the history's hash, LAUNCHPATH's test and the hipRTC cache.

What a program sees is unchanged: the same pointers as `getenv`, and variables set later are still found.

## 3. Every use

`setenv-r37-data/uses.tsv` lists each use in the resolved tree with the reason it is safe (`scripts/r37-setenv/uses.py`):

| use | how many | why it is safe |
|---|---|---|
| `getenv` in the engine, the shims and turbo | 709 | the reader, put in by the linker |
| `entries()`, `generation()` | 10 | the reader, called by name |
| `environ` | 12 | 7 in the reader, 3 in the checked copies for the drivers (0189's, and the same for AMD) or their declarations, 2 in a declaration and a default argument no caller uses |
| `posix_spawn` | 3 | given an environment of its own |
| `popen`, `system`, `execv` | 11 | see below |
| `setenv`, `putenv` | 5 | writers; `putenv` in a library constructor (0035) |
| the `vgpu` command (`src/cli`) | 74 | a process of its own, one thread at that point |

There is no `secure_getenv`.

Left as it is:

- **`popen` and `system`** (NVRTC and nvJitLink looking for or running `nvcc`) give `environ` to a child inside the C library. A bad entry then makes the start of the child fail; it does not crash this process. The compile would report an error.
- **Writers**: `nvshmem_init` and `rsmi_init` call `setenv` themselves, as the real libraries are described to do. Our reader is safe against them; a `getenv` of the program is not.
- **The program's side**: `getenv` in PyTorch, in the C library and in the driver when it is not in its own namespace (`VGPU_HOST_GPU_LIBS=0`). Native CUDA has the same crash.
- **AMD**: the real HIP library's namespace started with the program's array, as the NVIDIA one did before 0189. 0207 gives it the same private copy. No AMD card was available; only the stand-in suite ran it.

Two limits of the reader:

- The comparison reads the array directly. If the C library gave that memory back to the kernel in the nanoseconds between, it would fault. Not seen in any run. Using the kernel there too would cost every launch a system call.
- Where a container forbids `process_vm_readv` the old plain read is used, with the old race.

## 4. Cost

Nanoseconds a call with 22 variables, median of 10 (`envcost.tsv`, idle rig):

| | base | 0207 |
|---|---|---|
| `getenv`, not set | 31.0 | 26.7 |
| `getenv`, set | 23.5 | 23.7 |
| the launch's variables | 24.0 | 22.9 |
| the launch's variables, `VGPU_HOST_GPU_DEFAULTS=0` | 62.7 | 87.6 |
| first `getenv` on a thread after a new variable | about 31 | 4,830 |

The two dearer rows are real. The fourth is a control nobody ships: 25 ns a launch. The last is paid once for each thread that reads after a change.

Whole programs, 2 warm and 5 kept rounds, order rotated, median [min, max] (`rows.tsv`, `rows.py`); A/A is the base again:

| workload | native | base | A/A | 0207 | base, `DEFAULTS=0` | 0207, `DEFAULTS=0` |
|---|---|---|---|---|---|---|
| 300,000 card launches, us each | 2.795 [2.788, 2.847] | 4.221 [4.114, 4.315] | 4.105 [4.100, 4.163] | 4.112 [4.069, 4.272] | 6.788 [6.696, 6.830] | 6.775 [6.671, 6.924] |
| the same, LAUNCHPATH on, us each | 2.770 [2.755, 2.780] | 3.137 [3.118, 3.165] | 3.104 [3.087, 3.175] | 3.148 [3.103, 3.221] | 6.789 [6.742, 6.863] | 6.796 [6.670, 7.112] |
| small GPT training, ms a step once warm | 5.77 [5.69, 5.95] | 8.12 [8.03, 8.34] | 8.19 [8.03, 8.72] | 8.29 [7.92, 8.38] | 221.5 [220.5, 257.7] | 223.8 [222.1, 225.7] |
| 5,000 launches in turbo's simulator, whole run, ms | 266 [261, 273] | 41 [41, 42] | 40 [38, 41] | 41 [41, 42] | 217 [209, 223] | 216 [206, 224] |
| 5,000 launches in exact mode, whole run, ms | 268 [265, 277] | 27 [26, 27] | 27 [27, 27] | 28 [28, 28] | 30 [30, 30] | 31 [31, 31] |

All within the A/A spread but the last, so that one was measured again, 60 runs a tree in turn (`exact-wall.tsv`, whole run in ms, median):

| exact mode | base | A/A | 0207 | `origin/r37-pr` | the same with 0207 |
|---|---|---|---|---|---|
| one launch | 9.99 | 9.96 | 10.21 | 9.97 | 10.15 |
| 5,000 launches | 24.63 | 24.55 | 25.63 | 24.30 | 24.61 |

So a program pays about 0.2 ms once, for the readers' first lists. The rest is 0.16 us a launch on main and 0.03 us on `origin/r37-pr`; the difference between the two is not explained.

A ResNet-18 row was planned and did not run: the rig's PyTorch has no torchvision.

## 5. Tests and proofs

`test_turbo_setenv_r37` (unit) has a child process set new variables on one thread while three threads ask for others and read the launch's variables for 3 s; it also checks that the last value set is
the one read, that the reader is in place, and arrays that a program replaced or emptied. `run_host_gpu_r37_setenv_stub.sh` (stand-in suite `setenv`, no card) runs a CUDA program with a setter thread in exact mode and in
turbo, and fails when any library we ship still takes `getenv` from the C library. That check found 12 libraries the first versions of the patch had missed.

| check | base | 0207 |
|---|---|---|
| unit test | fails: the child ends with 139 | 4 of 4 |
| stand-in program, 30 runs, exact mode | 21 died | 0 |
| stand-in program, 30 runs, turbo | 7 died | 0 |
| unit test, AddressSanitizer | heap-use-after-free | clean |
| unit test, ThreadSanitizer | fault in `getenv` | clean |
| exact-mode program, AddressSanitizer | fault in `getenv` | clean |
| exact-mode program, ThreadSanitizer | heap-use-after-free, main thread against `setenv`'s `free` | clean |

The AddressSanitizer runs were on `w3`, the ThreadSanitizer ones on `w4`; they differ only in the ThreadSanitizer marks. "Clean" has a limit. Both sanitizers are told to ignore the reader's comparison with the live array and its search through the checked entries, and ThreadSanitizer also the walks over `entries()`: the C library gives a reader of
strings nothing to pair with, which ThreadSanitizer first reported as a race. So the sanitizers cover everything that uses the reader, not the reader itself. For that the evidence is the runs of section 1 and the stress tests above.

Proofs, before the merge of `origin/r37-pr` (tree `w4` against main `9b78cfb09`): 208 of 208 unit tests; 22 of 22 stand-in suites; the 140 files with 0 different, with the switches unset and with `VGPU_HOST_GPU_DEFAULTS=0`.

After merging `origin/r37-pr`, twice:

| tree | against | unit | stand-in suites | 140 files, unset and `DEFAULTS=0` | other |
|---|---|---|---|---|---|
| `m1`, merge of `2cf8caec3` | `2cf8caec3` | 209 of 209 | 23 of 23 | 0 different, both | A7's card test (`run_host_gpu_r36_setenv_card.sh`): 0 of 10 failed, the driver started in 10 |
| `m2`, merge of `7bb03ca8b` | | 209 of 209 | 23 of 23 | not run again | |

`m2` differs from `m1` in what `origin/r37-pr` brought and in one build line. With link-time optimisation on, which is the default of `CMakeLists.txt` and off in every build above, `m1` did not link: the optimiser dropped the reader,
which nothing but the linker calls. The reader is now always compiled to machine code. A build of `m2` with link-time optimisation on links, and passes the unit test and the stand-in program (0 of 12 runs died).

Not tested: other cards, a real AMD card, a container that forbids `process_vm_readv`, ARM, and the other proofs with link-time optimisation on (the rig's builds have it off).

Scripts: `scripts/r37-setenv/`. Data: `docs/setenv-r37-data/`.
