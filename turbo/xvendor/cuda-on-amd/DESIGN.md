# spike-a: PTX to AMDGCN (gfx1030), milestone M0

Pipeline (text-only on the dev box, everything else on the AMD box):

    kernel.ptx --ptx_parse--> ir.Module --lower_guards--> --emit_llvm--> kernel.ll
    kernel.ll --opt(default<O2>)--> llc (gfx1030, wave32) --> ld.lld -shared --> kernel.co
    kernel.co --hipModuleLoadData / hipModuleLaunchKernel--> RX 6800

The translator (`ptx2gcn.py`, `ptxtrans/`) is dependency-free Python. It emits
LLVM IR, not AMDGCN text: the AMDGPU backend does instruction selection, register
allocation, EXEC masking, s_waitcnt insertion, kernarg s_loads and the code-object
metadata. A direct AMDGCN emitter is left for M1 (see below).

## IR (ptxtrans/ir.py)

* Typed, non-SSA virtual registers, as in PTX (`pred`, `b16/b32/b64`, `f32/f64`).
  Storage type comes from the `.reg` declaration; an instruction may read a register
  as another type of the same width (bitcast), anything else is rejected.
* Instr(op, mods, ty, dst, srcs, guard). `op` is the PTX opcode with the type
  stripped; `mods` keep all other dotted suffixes (`lo`, `wide`, `global`, `ge`, ...).
  Unknown modifiers raise `Unsupported`, so a silently wrong translation is not
  possible (`.ftz`, rounding modes other than `.rn`, unsupported `cvt`s all raise).
* Operands: Reg, Imm (raw bit pattern + literal kind), Special (tid/ntid/ctaid/nctaid
  x/y/z: a source-operand kind, not a register, so each target maps it to its own ABI),
  Sym (shared-memory symbol), Addr(base, const offset).
* Explicit CFG: Blocks end in exactly one Term (`br`, `cbr(cond, neg, target, fall)`,
  `ret`). Unreachable blocks are pruned.
* Explicit predication: instructions may carry `guard=(pred, negate)`. Pass
  `lower_guards` rewrites guarded instructions into guarded regions
  (`cbr` + then-block + continuation), so after the pass the only lane-divergent
  construct is `Term.cbr`. A native AMDGCN emitter maps a `cbr` region to
  `s_mov saved, exec; v_cmpx...; s_cbranch_execz; ...; s_or exec, exec, saved`
  (this is what LLVM produces, see results/vadd.s). A PTX emitter maps it to
  `@p bra`. The IR carries no wave size: warp/wave width only matters for
  shuffles/ballots/votes (M4), which are not in the IR yet.
* Shared memory: module- or kernel-scope arrays (`SharedVar`), addressed as 32-bit
  offsets, which is exactly what AMD LDS (addrspace 3) uses.

## LLVM emitter choices (ptxtrans/emit_llvm.py)

* Each PTX register is an `alloca` in addrspace(5); `opt` mem2reg rebuilds SSA. This
  keeps the emitter trivially correct for PTX's multiple-assignment registers
  (the reduction loop reassigns %r19).
* Kernel arguments: PTX `.param` scalars become LLVM arguments of an `amdgpu_kernel`.
  The backend lays out the kernarg segment and the `.args` metadata; the HIP runtime
  packs `kernelParams` using that metadata.
* `%tid.*` = `llvm.amdgcn.workitem.id.*`, `%ctaid.*` = `llvm.amdgcn.workgroup.id.*`,
  `%ntid.*` / `%nctaid.*` = loads from `llvm.amdgcn.implicitarg.ptr` (code object v5+
  hidden args: block counts i32 @0/4/8, group sizes i16 @12/14/16).
* `bar.sync 0` = `fence workgroup release; s.barrier; fence workgroup acquire`, the
  same lowering clang uses for `__syncthreads()` (gives the `s_waitcnt lgkmcnt(0)`,
  `s_barrier`, `buffer_gl0_inv` sequence).
* `cvta.to.global` is the identity (flat and global addresses of device memory agree).
* f32 math: no fast-math flags, `denormal-fp-math-f32=ieee` (PTX without `.ftz`), and
  separate `fmul`/`fadd` are never contracted into FMA.
* Shifts follow PTX (count >= width gives 0 / sign fill), not LLVM (poison).

## Covered PTX (M0)

ld.param, mov (reg/imm/special/shared-symbol), ld/st global + shared (+ `.nc` on ld),
cvta.to.global, add, sub, mul (lo/hi/wide, int + f32/f64), mad (lo/wide), fma.rn,
div (int, f32 `.rn`), rem, and/or/xor/not, neg, min/max, shl/shr, setp (all int and
float compares, no boolean-combine form), selp, cvt (int<->int, int<->float,
float<->float, float->int `.rzi`), bra (guarded or not), ret, bar.sync 0,
`@p`/`@!p` guards on any of the above.

Skipped (all raise `Unsupported`): atomics/red, `.ftz` and non-`.rn` rounding,
approx/sqrt/rcp/transcendentals, vector loads (`.v2/.v4`), generic<->shared cvta,
`.local`/`.const`/`.param` structs, `%laneid` and friends, shfl/vote/ballot/match,
mma/wmma, texture, `call`, indirect branches, `brx.idx`, named barriers, half types.

## Not done / next

M1: native AMDGCN emitter (own register allocation, waitcnt, EXEC lowering) so the
LLVM dependency is optional, then atomics, warp ops, local memory, calls.

---

# r1: coverage round (branch `r1-coverage`)

## Parser / IR additions
* The parser handles the whole shape of nvcc output: `.entry` and `.func` (scalar params, `.ptr .global .align`
  attributes, byte-array params), module-scope `.global`/`.const` variables with initialisers, `.extern .shared` (dynamic
  shared memory), kernel-scope `.local`/`.param` declarations, `{ }` scopes, `call.uni`, vector operands `{a,b,c,d}`,
  register names without `%`.  `parse(text, tolerant=True)` collects diagnostics instead of raising (used by
  `tools/coverage.py`).
* Scopes matter: a `.reg` in a nested `{ }` shadows the outer register of the same name (nvcc does this for `mov.b64 {lo,hi}`
  and carry sequences).  Inner declarations get unique names (`%r1@s3`), so flattening cannot clobber a live outer value.
* New IR nodes: `VecOp`, `GlobalVar`, `Param.array`, `Kernel.local/pvars/rets/is_func`, `Module.globals`.
* `ptx2gcn.py` keeps its command line; `--kernel NAME` (repeatable) translates only that entry plus the `.func`s it calls, so
  one unsupported kernel in a module does not stop the others.

## Emitter decisions (all verified on the card, see results/r1_tests.md)
* **Memory spaces** map to AMDGPU address spaces: global = 1, shared (LDS) = 3, local = 5 (scratch), const = 4, generic = flat.
  Shared/local addresses are 32-bit offsets; a 64-bit register holding one is truncated.  `cvta.*` becomes `addrspacecast`.
  `.const` variables are emitted as `addrspace(4) externally_initialized global` (writable by `cudaMemcpyToSymbol`), `.global`
  variables as `addrspace(1)` globals with their PTX initialiser; the host finds both with `hipModuleGetGlobal`.
* **Local memory** (`__local_depot`) is an `alloca` in addrspace 5; the backend turns it into scratch (`buffer_*` with the private
  resource on gfx1030) or registers.  `cvta.local` is an addrspacecast to flat.
* **Atomics**: `atom`/`red` -> `atomicrmw` (add/min/max/and/or/xor/xchg/inc/dec, f32/f64 add) and `cmpxchg`; PTX scopes map to
  `syncscope`, orderings to LLVM orderings (relaxed = monotonic).  `inc`/`dec` are exactly `uinc_wrap`/`udec_wrap`.  float
  add on gfx1030 is a CAS loop chosen by the backend.
* **`.ftz`** is emulated per instruction (flush inputs and result: `fabs(x) < 2^-126 ? copysign(0,x) : x`) so mixed ftz/non-ftz
  code in one kernel is right; the function attribute stays at IEEE denormals.
* **Directed rounding** (`add/sub/mul/fma` `.rz/.rm/.rp`, `cvt.rz/rm/rp` to f32) has no hardware mode we can use safely, so it is
  built from error-free transforms: RN result `r` plus the sign of the exact residual (TwoSum for add; exact f64 product for f32 mul;
  exact f64 `a*b+c` with TwoSum for f32 fma), then `r` is moved by one ulp by integer bit arithmetic.  Overflow to +-max-finite instead of
  inf and the "exact zero is -0 when rounding down" rule are handled.  f64 `fma` with directed rounding is not implemented.
* **Approximate math** (`rcp/sqrt/rsqrt/ex2/lg2/sin/cos .approx`) uses the matching AMD hardware instructions through
  `llvm.amdgcn.{rcp,sqrt,rsq,exp2,log,sin,cos}` (sin/cos scaled by 1/2pi: v_sin_f32 takes revolutions).  These are *not* bit-identical to
  NVIDIA's; the test reports the max ulp and max absolute error.  `div.approx/full` use a correctly rounded `fdiv`.
* **Device functions** become `internal alwaysinline` LLVM functions; `.param` variables are allocas; `st.param`/`ld.param` are
  loads/stores on them.  Aggregate returns and recursion are not supported.
* **By-value struct kernel params** (`.param .align 8 .b8 p[N]`) become `byref([N x i8])` arguments in the kernarg segment.
* **Carry chain** (`add.cc/addc/sub.cc/subc/mad.cc/madc`): one hidden i1 register models CC.CF.
* Sub-word loads extend into the destination register width (`ld.u8` into a b32 register, `ld.s32` into b64).

## The oracle (tools/xvrun.py, host/runner.cpp)
One C++ runner source drives both vendors (HIP module API on the RX 6800, CUDA driver API on the A10G).  A test is
`tests/cases/NAME.spec` (launch config, buffer init, args, outputs, per-buffer compare policy) plus a CUDA source.  Per test:
nvcc -> PTX + cubin; cubin runs on the A10G (reference); PTX -> ptx2gcn -> opt/llc/ld.lld -> code object runs on the RX 6800;
the same source goes through `hipcc --genco` and runs natively on the RX 6800 (informational: it exposes hipcc-vs-nvcc differences such as
ftz and directed-rounding intrinsics).  `tools/models.py` holds CPU models where an exact one exists.  Policies: `exact` (bytes; NaN
payload differences are reported separately as EQUIV), `ulp` (max ulp and max abs error printed), `invariant` (order-dependent outputs
such as `atomicExch` results are checked by an identity instead).

## Launch gates (the 2026-11-14 ds_read_b96 wedge)
Before any translated code object is launched: (1) any `ds_*b96`/`ds_*dwordx3` in the assembly blocks the launch; (2) every memory-family
mnemonic (`ds_/global_/buffer_/flat_/scratch_`) must already be in `results/vocab_hipcc.txt`, the set of mnemonics that hipcc's own code
for the same tests produced *and ran* on the card (the native run goes first and grows the vocabulary); new plain ALU mnemonics
(`s_*`/`v_*`) are printed as `NOTE_NEWALU` and allowed because the backend selects them for ordinary integer/float IR.  Every GPU launch is
`flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice`.

## Still not supported
Texture/surface ops, `tex`, indirect calls and `brx`, recursion, aggregate-returning `.func`, `.f16/.bf16` types, `mma`/`wmma`, `shfl`/vote/
ballot/`%laneid` (branch r2-warp), `bar.sync N, count` and named barriers, directed-rounding f64 fma, `div/sqrt` with directed
rounding, `cvt` from 64-bit integers with directed rounding, 128-bit/`.v2.u64` shared accesses are untested, `cp.async`, `sm_90`+ features.

---

# Round 2: warp-level primitives (ptxtrans/warp.py)

Added on top of M0 (branch r2-warp): `%laneid`, `%warpid`, `%nwarpid`, `%lanemask_{eq,lt,le,gt,ge}`,
`activemask`, `shfl.sync.{up,down,bfly,idx}.b32` (with `d|p`, clamp, segmask), `vote.sync.{all,any,uni,ballot}`,
`match.{any,all}.sync.b32`, `redux.sync.{add,min,max,and,or,xor}.{u32,s32,b32}`, `bar.warp.sync`, `bfind`.
Command line additions (defaults keep the old behaviour): `--membermask {strict,check,trust}`, `--wave {32,64}`.

## Mapping (wave32; lane i of a PTX warp = lane i of the wave, EXEC = active threads)

| PTX | AMDGCN (through LLVM) |
|---|---|
| `%laneid` | `llvm.amdgcn.mbcnt.hi(-1, mbcnt.lo(-1, 0))` = `v_mbcnt_lo_u32_b32` |
| `%lanemask_*` | shifts of `1 << laneid` (same arithmetic nvcc leaves unfolded) |
| `%warpid` | linear thread id >> 5 (NVIDIA's is a hardware slot, see limits) ; `%nwarpid` = per-`.target` table (sm_86 = 48) |
| `activemask` | `llvm.amdgcn.ballot.i32(true)` = `s_mov_b32 s, exec_lo` |
| `vote.sync.ballot` | `ballot.i32(p) & membermask` |
| `vote.sync.all/any/uni` | from `B = ballot(p) & M` and `E = ballot(true) & M`: all = (B == E), any = (B != 0), uni = (B == 0 or B == E) |
| `shfl.sync.*` | PTX pseudo-code (`maxLane/minLane/j/pval`) in i32 arithmetic, then `llvm.amdgcn.ds.bpermute(4*j, a)` = `ds_bpermute_b32`; `p` = pval |
| `match.any/all.sync` | 32 x (`v_readlane_b32`, compare, select), masked by `M & EXEC` |
| `redux.sync.*` | 32 x (`v_readlane_b32`, op, select), masked by `M & EXEC` |
| `bar.warp.sync` | `fence syncscope("wavefront") release; llvm.amdgcn.wave.barrier; fence ... acquire` (what hipcc emits for `__syncwarp`) |

All warp intrinsics are declared `convergent` (attribute #2) without a `memory()` attribute, so LLVM neither
CSEs them across control flow nor moves them past memory operations.

PTX detail that the ISA text gets wrong and the hardware settles: `shfl.sync.up` tests `j >= maxLane`
(measured on sm_86 with 1024 random (b, c) pairs; scripts/model_shfl.py is the reference model).

## membermask

PTX makes the mask a *precondition*: every thread named in the mask executes the instruction together, no thread
outside it does, otherwise undefined.  A wave has no per-instruction convergence barrier, so a legal program
has EXEC = membermask minus exited threads at every warp-sync instruction.  Policy:

* `vote/ballot/match/redux`: computed over `M & EXEC` for any mask, per lane (half-warp groups with different
  masks work).
* `shfl.sync` / `bar.warp.sync`: result does not depend on M for legal programs.  `strict` (default) accepts only
  a mask that is the constant 0xffffffff or the `activemask` of the same basic block and raises `Unsupported`
  otherwise; `check` instruments *every* such instruction (executing lane not in M, source lane not in M, source
  lane not active) and records violations in the device global `__xv_warp_violation` (the host reads it);
  `trust` assumes the precondition.
* Full-mask shuffles in lane-divergent code (two different `shfl.sync` instructions, one per branch, each
  expecting the other branch's lanes) are undefined in PTX and **deadlock on the A10G** (case `hang_div_full`, only
  run when named); on AMD the translation terminates with zeros and `check` flags it.

## Wave64 (`--wave 64`)

A wave64 holds two PTX warps (lanes 0-31 and 32-63).  Mapping: `laneid = wave_lane & 31`; ballot =
`ballot.i64` shifted by the warp's base lane and truncated; shuffle source = `(wave_lane & 32) | j`;
`readlane` of lane j or 32+j selected per half.  Warp-uniform divergence between the two warps of a wave is
serialised by EXEC and handled by the same `M & EXEC` rule (test `div_warp`).  RDNA2 can execute wave64, so the
mapping runs on the RX 6800 (`.amdhsa_wavefront_size32 0`); CDNA hardware is not available here.

## Tests (scripts/run_matrix.sh; results/matrix.txt)

`cuda/warp_tests.cu` (nvcc -> kernels/warp_tests.ptx) and `kernels/raw.ptx` (hand-written PTX for the operand space
CUDA's intrinsics do not reach).  The same PTX is JIT'd by the CUDA driver on the A10G (oracle) and translated for
the RX 6800; `host/xvhost.cpp` runs 74 cases through the driver API on both and writes each output buffer;
`scripts/compare.py` compares them byte for byte.

---

# Integration round (branch `xv-integrate`)

See INTEGRATION.md: r1 + r2 + M1 merged, one error form, per-kernel and per-module shim translation, ptxas-style FMA contraction, launch-gate vocabulary seed, benchmark 3-way comparison.
