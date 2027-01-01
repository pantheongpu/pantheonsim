# cuGetExportTable: what a static CUDA runtime needs, and what the shim does about it

Branch `m1-static-cudart` (on `m1-forwarder`). Code: `shim/xv_dark.inc` (tables), `shim/xv_dark_hash.hpp` (integrity value),
`shim/xv_drv_more.inc` (driver calls and `cuLibrary*`), `shim/xv_drv.cpp` (current-context tracking, attributes, exit handling).
Tools that produced the observations: `tools/etrace.cpp`, `tools/probe_*.c(pp)`. Test: `scripts/run_m1b.sh`.

## Why this exists

`nvcc`'s default links the CUDA runtime statically. That runtime has no `libcudart` dependency: it `dlopen`s `libcuda.so.1`, resolves
474 driver functions through `cuGetProcAddress_v2` (the shim already answered those from its own exports), and then asks `cuGetExportTable`
for seven UUID-keyed tables of function pointers that NVIDIA does not document. Without all seven (and a correct answer from one of them)
the runtime fails with `cudaErrorSoftwareValidityNotEstablished` (103) or `cudaErrorNotSupported` and no program starts.

## How the slots were found (and what was not done)

1. **Observation on the real driver (A10G, driver 595.112.07, CUDA 13.2 toolkit).** `tools/etrace.cpp` is a fake `libcuda.so.1` placed in front of the
   real one with `LD_LIBRARY_PATH`. It hands the runtime its own `cuGetProcAddress`/`cuGetExportTable`, patches every function pointer of every
   returned table in place with a tracing trampoline (six integer register arguments, eight stack words, 32 bytes behind every pointer-looking
   argument before and after the call, the return value, call order, nesting), and optionally traces the driver functions too (`XV_ETRACE_DRV=1`).
   Nine test programs were traced (the M1 set: vectorAdd, streams_events, reduce, args, misc, props, errors, partial, unsupported).
   Two traps found on the way: the runtime fetches `cuGetProcAddress` and `cuGetExportTable` *through* `cuGetProcAddress` (so both have to be
   intercepted there), and the integrity slot cannot be wrapped (see below), nor can the tables be copied: they must be patched in place.
2. **Black-box probes** of single slots on the real driver (`tools/probe_t6.c`, `probe_t6b.c`, `probe_hooks.c`, `probe_tables.c`): call a slot
   with controlled arguments and look at what it returns and writes.
3. **Public prior art:** ZLUDA's `dark_api` crate (https://github.com/vosen/ZLUDA, MIT OR Apache-2.0) names most slots and gives the integrity
   algorithm; pantheonsim's `nvidia/docs/dark-api.md` lists which tables are mandatory. Every slot below says which of the three it rests on.
4. **No NVIDIA code was disassembled or read.** A heap crash was debugged using only a backtrace (`XV_BACKTRACE=1`) and a dump of the runtime's own
   process memory; no instruction of NVIDIA's runtime or driver is quoted or reproduced here. The integrity hash is ZLUDA's port, validated
   against the real driver (below), not derived from NVIDIA code.

Real-driver call counts over the nine programs (one process each): T1 slot 2 x9; T2 slots 2 and 6 x9 each; T4 put x9, delete x8, get x136;
T5 slot 2 x18, slot 3 x9; T6 slot 1 x3 per process; T0 slot 1 x1 (errors test only). T3 was never called by the real driver in any program.

## The seven tables

Every table has the size the real driver reports (word 0 = size in bytes, except T4). A slot nobody implemented points to a stub that prints
`xvendor: export table <name>: slot N was called and is not implemented (returning CUDA_ERROR_NOT_SUPPORTED); first arguments ...` once on stderr and
returns 801. Nothing is silently "successful" unless the real driver was observed to do nothing.

### T0 `f8cff951-2146-8b4e-b9e2-fb469e7c0dd9`, 3 words (size 0x18), "log sink"

| slot | what | basis | shim |
|---|---|---|---|
| 1 | error-log hook: `(component "CUDA", 0, format string, va_list*, ...)`. Called by the runtime for user errors, e.g. `"Invalid device number %d provided"` (seen in the errors test, `cudaSetDevice(99)`). Returns 0. | observed | no-op returning 0. The real driver writes the message to `CUDA_LOG_FILE` or a registered callback only when error logging is switched on; the shim has no logging facility. |
| 2 | never called | - | loud stub |

### T1 `6bd5fb6c-5bf4-e74a-8987-d93912fd9df9`, 13 words (size 0x68), "cudart interface"

| slot | what | basis | shim |
|---|---|---|---|
| 1 | `get_module_from_cubin(CUmodule*, fatbin wrapper*)` | ZLUDA | `load_image` (same as `cuModuleLoadData`); not called by CUDA 13.2 (it loads kernels with `cuLibraryLoadData`) |
| 2 | `(CUcontext* out, CUdevice dev)`: the primary context of `dev`, available before `cuDevicePrimaryCtxRetain`. Called right after `cuDeviceGet`, 9 of 9 programs | observed + ZLUDA | `hipDevicePrimaryCtxRetain` once per device, handle cached |
| 4 | `primary_ctx_retain_with_flags(dev, flags)` | ZLUDA | retain + `hipDevicePrimaryCtxSetFlags`; not called, untested |
| 6 | `get_module_from_cubin_ext1(CUmodule*, wrapper, 0, 0, 0)` | ZLUDA | as slot 1 (loud 801 if the extra arguments are non-zero); not called, untested |
| 7 | void, one integer argument | ZLUDA | no-op, as ZLUDA; not called, untested |
| 8 | `get_module_from_cubin_ext2(fatbin header*, CUmodule*, 0, 0, 0)` | ZLUDA | as slot 6; not called, untested |
| 12 | `load_compilers()`; the real driver loads its PTX compiler, libnvvm, tileir | ZLUDA | returns 0 (nothing to load); not called, untested |
| 3, 5, 9, 10, 11 | unknown | - | loud stubs |

### T2 `a094798c-2e74-2e74-93f2-0800200c0a66`, 7 words (size 0x38), "tools runtime callback hooks"

| slot | what | basis | shim |
|---|---|---|---|
| 2 | `(void** buf, size_t* size)` -> a driver-owned 1024-byte buffer. All zero on the real driver, and it never changes during a run (checked, `BUFCHANGE` events in etrace) | observed + ZLUDA | static zero buffer |
| 6 | same, 14 bytes | observed + ZLUDA | static zero buffer |
| 1 | `(long api_id, void*)`: returns 0, writes nothing (probed with ids 0x1b8 and 5, no tool attached) | probe | returns 0 |
| 4 | `(long api_id, void** out)`: returns 0 and stores NULL (probed) | probe | returns 0, stores NULL |
| 3, 5 | unknown | - | loud stubs |

Slots 1 and 4 (and T3 slot 2) were called in the shim's run of the props test (`cudaGetDeviceProperties`, once) but **not** in the real driver's
trace of the same program. Why the runtime takes this path against the shim and not against the real driver was not found; the black-box
behaviour above is what the real driver does when asked, and with it the program's output is identical.

### T3 `42d85a81-23f6-cb47-8298-f6e78a3aecdc`, 3 words (size 0x18), "tools TLS"

Mandatory: the process aborts before `main` if the table is refused (pantheonsim notes). ZLUDA gives it only a size word.

| slot | what | basis | shim |
|---|---|---|---|
| 2 | `(void** out, void* key, long size 0x38)`: returns 0, stores NULL (probed, nothing attached) | probe + shim-run observation | returns 0, stores NULL |
| 1 | unknown | - | loud stub |

### T4 `c693336e-1121-df11-a8c3-68f355d89593`, no size word, 3 functions, "context-local storage"

The runtime keeps its per-context state here. `ctx == NULL` means the thread's current context. The key is the address of a manager
structure in the runtime.

| slot | signature | observed behaviour on the real driver | shim |
|---|---|---|---|
| 0 | `put(ctx, key, value, dtor_cb)` | binds `value` to (ctx, key); `dtor_cb(ctx, key, value)` is called when the primary context is reset (`cuDevicePrimaryCtxReset`). Called once per process | map keyed (ctx, key); the destructors are run by `cuDevicePrimaryCtxReset_v2` before `hipDevicePrimaryCtxReset` |
| 1 | `delete(ctx, key)` | removes the entry without calling the destructor, rc 0. At process exit the real driver answers 4 (`CUDA_ERROR_DEINITIALIZED`): it is already torn down | rc 0 / 400 if absent; 4 after the shim's atexit hook (see below) |
| 2 | `get(void** value, ctx, key)` | 201 (`INVALID_CONTEXT`) when ctx is NULL and the thread has no live current context; 400 (`INVALID_HANDLE`) for an unknown key; 0 otherwise. After `cuDevicePrimaryCtxReset` it answers 201 again until `cuDevicePrimaryCtxRetain` (then 400); 136 calls in the nine programs | same rules (`dark_tables.c` checks them against the real driver, identical output) |

### T5 `263e8860-7cd2-6143-92f6-bbd5006dfa7e`, 17 words (size 0x88), "context checks"

Mandatory (pantheonsim: the process aborts without it).

| slot | what | basis | shim |
|---|---|---|---|
| 2 | `context_check(CUcontext, unsigned* r1, void** r2)`: rc 0, `*r1 = 0`, `r2` untouched. Called around context-bound calls such as `cuCtxSynchronize` and `cuMemGetInfo` (18 calls) | observed + ZLUDA | same |
| 3 | `check_fn3()`: returns 0 | observed + ZLUDA | returns 0 |
| 1, 4..16 | unknown | - | loud stubs |

### T6 `d4082055-bde6-704b-8d34-ba123c66e1f2`, 3 words (size 0x18), "integrity check"

| slot | what | basis | shim |
|---|---|---|---|
| 1 | `integrity_check(u32 version, u64 unix_seconds, u64 result[2])`. The runtime calls it three times at start-up with `version` = 13020, 13021, 13022 (the CUDA version number plus 0, 1, 2) and compares the 16 bytes with its own computation; a mismatch latches `cudaErrorSoftwareValidityNotEstablished` (103) for the whole process | observed + ZLUDA | `xv_dark::integrity` |
| 2 | unknown | - | loud stub |

The value: `version % 10 == 0` -> constant `3341181c03cb675c 8ed383aa1f4cd1e8`; `== 1` -> constant `1841181c03cb675c 8ed383aa1f4cd1e8`; otherwise an
MD2-style mixing (66-byte state, MD2's S-box) over: the driver version, `version`, process id, thread id (`pthread_self()` truncated to 32 bits), the
**address of the cudart table, the address of the integrity table and the address of the slot's own function pointer** as the runtime received them, the
Unix time, and the UUID and PCI domain/bus/device of every device as `cuDeviceGetUuid` and `cuDeviceGetAttribute` report them. Consequences:

* the tables cannot be copied or wrapped (any change of an address changes the value): the tracer patches them in place and leaves slot 1 of T6 alone;
* the shim must hash the same device identity it reports (`integrity_check` calls its own `cuDeviceGetUuid_v2` / `cuDeviceGetAttribute`).

Validated against the real driver (`tools/probe_hash.cpp`, A10G, main thread and a second thread, versions 13020 to 13039 with varying time
stamps): 40 of 40 equal, including the thread id and the table addresses. The port is `shim/xv_dark_hash.hpp`; the algorithm is ZLUDA's.

### Tables the CUDA 13.2 static runtime did not ask for

Probed on the real driver with `tools/probe_tables.c`; the shim refuses them loudly (801, once on stderr, naming the table).

| UUID | ZLUDA name | real driver 595 |
|---|---|---|
| `0ca50b8c-1004-929a-89a7-d0df10e77286` | CTX_CREATE_BYPASS | served, 2 words |
| `195bcbf4-d67d-024a-acc5-1d29cea631ae` | HEAP_ACCESS | not served (rc 1) |
| `b10541e1-f7c7-c74a-9f64-f223be99f1e2` | DEVICE_EXTENDED_RT | served, 33 words |
| `dd9e98a4-f410-4844-99b0-e2aeb7b432b5` | HYBRID_CUDART (Windows) | served, 3 words |

An UUID that is in no list gets `CUDA_ERROR_INVALID_VALUE` (1) with a NULL table, which is what the real driver answers (checked).

## Process exit

The real driver is already torn down when the runtime's static destructor runs: `delete` (T4 slot 1), `cuLibraryUnload` and
`cuDevicePrimaryCtxRelease` all answer 4 there (observed). Answering 0 to `delete` while the driver is "alive" sends the runtime down its own
state-destruction path, which crashed in `free()` in every program that does not call `cudaDeviceReset` (reproduced with both the plain and the
destructor-calling variant of `delete`; cause inside the runtime not investigated). So `xv_drv.cpp` registers an `atexit` handler when libcuda is
loaded (after the program's own static destructors, so it runs before them) that flips a flag, and those three entry points answer 4 afterwards.
The runtime's per-context state is therefore leaked at exit (the process is ending; the real driver presumably frees it, we did not check).

## Driver-API changes needed by the static runtime

Same file set; `table/xv_table.tsv` rows changed from `stub`/`direct` to `custom` (30 functions, notes in the table):

* `cuLibraryLoadData`, `cuLibraryGetKernel`, `cuLibraryUnload`, `cuKernelGetFunction`: the CUDA 13.2 runtime loads every kernel image through
  them. The library keeps the fatbin's PTX; `cuLibraryGetKernel` translates lazily (whole module, else the one kernel alone, as the shared-runtime
  path does) and returns the `hipFunction_t` as the `CUkernel`, which `cuLaunchKernel` takes as a `CUfunction`. A kernel the translator rejects
  fails *there* with a message on stderr and error 801 (visible to the program as `cudaErrorNotSupported`).
* current context: HIP makes a context current implicitly, CUDA does not. The shim tracks its own per-thread current context
  (`cuCtxSetCurrent`/`cuCtxGetCurrent`) because the runtime branches on it (a first context-local-storage `get` that answers 400 instead of 201 sends
  it down a tools-callback detour). A reset primary context is "dead" until `cuDevicePrimaryCtxRetain` (observed rule, above).
* `cuDeviceGetAttribute`: the runtime asks 111 attributes at start-up and fails if one errors. HIP lacks 76 of the CUDA attributes; the shared
  runtime answered `INVALID_VALUE` for those. Now: HIP's value (with the constant-memory and unified-addressing adjustments of `cudaGetDeviceProperties`); else the
  field of `hipDeviceProp_t` (texture/surface limits, bus width, opt-in shared memory, ...); else "not available" (0, or -1 for the NUMA id: sparse arrays,
  deferred mapping, MPS, NVIDIA PCI ids, ...); `XV_TRACE_ATTR=1` prints every query. `hipDeviceAttributeTccDriver` is refused by this ROCm: taken from the property struct.
* the rest (`cuModuleGetLoadingMode` = lazy, `cuDeviceGetUuid_v2`, primary-context calls, `cuCtxGet*`, `cuMemcpyAsync`, `cuMemset*`, 2-D copies without arrays,
  `cuMemHostAlloc`, `cuMemAllocPitch_v2`, `cuMemAllocManaged`, stream priority/flags, `cuDeviceCanAccessPeer`): thin mappings, see `shim/xv_drv_more.inc`.
  `cuCtxGetFlags` always reports `CU_CTX_MAP_HOST` (8), like the real driver (`hipCtxGetFlags` answers "not supported" on ROCm 7.2).
  `cuDevicePrimaryCtxSetFlags_v2` accepts unchanged scheduling flags on an active context (the real driver does; HIP says "already in use").

## What could not be done, and why

* **Slots nobody calls.** T0 slot 2, T1 slots 3/5/9/10/11, T2 slots 3/5, T3 slot 1, T5 slots 1 and 4..16, T6 slot 2: no program in the test set
  reaches them, so there is nothing to observe; they stay loud stubs. Probing them blind with invented arguments could crash the driver.
* **T1 slots 1/4/6/7/8/12 are implemented from ZLUDA's description only**; CUDA 13.2 does not call them (older runtimes do), so they are untested.
* **Tools and profiling.** The hook tables report "no tool attached". A runtime talking to Nsight/CUPTI through them is out of scope.
* **`delete` on a live context.** See "Process exit": the observed crash means the shim cannot claim to support a runtime that destroys its context
  state while the context is alive, other than through `cuDevicePrimaryCtxReset`.
* **`cuGetProcAddress_v2` ignores its version argument** (it returns the highest `_vN` export), as in M1. For `cuCtxGetDevice` a request for the
  old signature gets the 13.0 one (extra argument ignored, harmless). Other pairs with changed signatures would not be.
* **Other CUDA versions.** Everything above is for the CUDA 13.2 runtime. 12.x runtimes differ (they pass different `version` values to the integrity
  slot, and use `cuModuleLoadData` or T1 slot 1 instead of `cuLibrary*`); the integrity algorithm is version independent, the rest is untested.
* **Translator-bound programs stay bound:** `__constant__`/`__device__` variables and `cudaMemcpyToSymbol` (`cuLibraryGetGlobal` is a stub, and the
  translator has no `.const` support), atomics, dynamic shared memory (see `NEEDS.md`). `symbol.cu` shows the shim answering errors, not wrong results.
