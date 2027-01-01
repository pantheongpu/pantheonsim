# Translator needs found by the M1 forwarder (the translator files were not edited)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Status after the integration round (branch xv-integrate): items 1, 2 and most of 3 are DONE (see INTEGRATION.md). Still open: the JSON module report
of item 2, `__device__`/`__constant__` symbols and `vprintf` from item 3, launch bounds (item 4), wave size in a report (item 5), and
the contraction/ftz notes in item 6 (plain `mul`+`add` now contracts like ptxas; `.ftz` pairs too). Original text follows.


Evidence for each item is in `results/translator_probe.txt` (15 typical nvcc 13.2 kernels, translated one by one; 5 work) and
`results/amd/partial.err`. The shim works around 1 and 2; the rest block real programs.

1. **Error contract.** `Unsupported` raised in the parser (`.local`, struct `.param`, nested scope braces, vector operands) escapes
   `ptx2gcn.py` as a Python traceback with exit status 1, while one raised in the emitter prints `ptx2gcn: unsupported: ...` and exits 2.
   One form, always: a single line `ptx2gcn: unsupported: <reason>` on stderr, exit 2. The shim reads the last log line.
2. **Per-kernel isolation.** `emit_module` fails the whole module when one kernel is unsupported. The shim now retries the requested
   kernel alone by splitting the PTX text at `.entry` lines (crude: refuses modules with `.func`). Better in the translator:
   translate every kernel it can, report the ones it cannot (JSON: `{kernels: [{name, ok, reason, params:[{name,size}], static_shared}]}`),
   and emit a code object with the ones that worked. Then the shim can also check argument counts before launch.
3. **Constructs missing for ordinary CUDA programs** (all hit by the probe):
   * dynamic shared memory: `.extern .shared .align N .b8 name[]` (`operand Sym`), plus the launch's `sharedMem` as the LDS size;
   * `atom` / `red` (atomicAdd is in nearly every histogram, reduction and counter);
   * `shfl.sync`, `vote`, `bar.warp.sync`, `activemask` (r2-warp branch is on it);
   * `.local` depot (`.local .align 4 .b8 __local_depot[N]`): nvcc emits one for any `expf`, `sinf`, `powf`, local arrays, and for spills;
   * struct and array kernel parameters (`.param .align 4 .b8 name[N]`), common in real code;
   * module-scope `.global` / `.const` symbols (`__device__`, `__constant__`), which need the shim to call hipModuleGetGlobal and a
     registration path for `__cudaRegisterVar` (M2 for the shim);
   * `ld/st.v2/.v4` vector accesses (`float4`);
   * `vprintf` call sequences (nested `{ }` parameter scopes) and non-inlined `call` of `.func`.
4. **Launch bounds** (not tested, from reading the PTX the probe produced): `.maxntid` / `.reqntid` / `.minnctapersm` should become
   `amdgpu-flat-work-group-size`; today the kernels get LLVM's default range, so a launch above what the register allocation allows would be
   rejected by hipModuleLaunchKernel without saying why.
5. **Target selection is the caller's job today** (`--cpu gfx1030`, `build_co.sh CPU=`): the shim passes `XV_GPU_ARCH`. When the
   translator learns wave64 (CDNA) the warp size is the one property the shim cannot paper over, so please expose
   it in the JSON of item 2 (`wave_size` the code object was built for).
6. **Rounding / ftz modes**: the translator rejects `.ftz` and non-`.rn` rounding (loudly, which is right). nvcc emits `.ftz` variants
   for `-use_fast_math` / `-ftz=true` (expected, not run here), so those programs are out until a decision is made on denormal handling.
