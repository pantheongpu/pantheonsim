# spike-b: AMDGCN (gfx1030, wave32) code object lifted to PTX, milestone M0, direction B

Pipeline (nothing but ssh/scp/rsync runs on the dev box):

    kernels.hip --hipcc --offload-arch=gfx1030 --cuda-device-only --no-gpu-bundle-output (server2)--> kernels.co (ELF)
    kernels.co --amd2ptx.elfco--> .text, .kd kernel descriptors, NT_AMDGPU_METADATA (MessagePack) 
               --amd2ptx.decode--> binary decode (checked word for word against llvm-objdump)
               --amd2ptx.lift--> IR (basic blocks, explicit lane masks)
               --amd2ptx.emit_ptx--> PTX (.version 8.7, .target sm_86)
    kernels.ptx --cuModuleLoadDataEx (driver JIT)--> A10G, compared byte for byte with the same .co run
                  natively (hipModuleLoad/hipModuleLaunchKernel) on the RX 6800.

Reproduce everything: `tools/run_m0.sh` (needs ssh to server2 and the A10G rig).

## What is deliberately *not* used
No LLVM, no ROCm and no CUDA on the lifting path: the lifter is dependency-free Python that reads the
ELF itself. llvm-objdump is only the *oracle* for the decoder test (`tools/check_decode.py`), and the
opcode-number-to-name table is generated from AMD's machine-readable ISA spec through pantheonsim's
`rdna_ops_rdna2.inc` (MIT) by `tools/gen_opnames.py`. Field layouts and all semantics are hand written.

## The machine model that makes wave32 -> warp work

One PTX thread = one wave32 lane; one warp = one wave. Everything a wave owns is represented as follows.

| AMDGCN state | PTX representation |
|---|---|
| VGPR `vN` (per lane) | `.b32 %vN`, one per thread. Zero-initialised at entry (hardware leaves garbage). |
| SGPR `sN` (wave-uniform) | `.b32 %sN`, computed redundantly by every thread. All threads of the warp always hold the same value, because every input is uniform (kernargs, workgroup id, masks). |
| EXEC / VCC / any SGPR holding a lane mask | a plain `.b32` whose bit *i* belongs to lane *i* (`%exec`, `%vcc`, `%sN`). They are ordinary uniform integers, so `s_or_b32 s4, vcc_lo, s4` and `s_andn2_b32 exec_lo, exec_lo, s4` need no special casing. |
| SCC | `.pred %scc` (uniform) |
| "execute only if EXEC bit set" | `%pe` = `(%exec & (1<<laneid)) != 0`, recomputed after every write to `%exec`; every VALU/VMEM/DS op is emitted `@%pe`. |
| `v_cmp*` writing a mask | `setp` (per lane) then `vote.sync.ballot.b32 %mask, (pred && %pe), %full`. Inactive lanes contribute 0, exactly like hardware. |
| `v_cmpx*` | same, destination is `%exec`. |
| mask bit used per lane (`v_cndmask`, carry-in of `v_add_co_ci`) | `testbit`: `(%mask & lanebit) != 0` |
| initial EXEC | `activemask.b32`: partial last warps (blockDim not a multiple of 32) get exactly the existing lanes, like a partial wave. `%full` (= that mask) is the membermask of every vote. |
| `s_cbranch_{execz,execnz,vccz,vccnz,scc0,scc1}` | `@p bra`; the condition is uniform by construction, so the warp never splits and `vote.sync`/`bar.sync` stay convergent. Divergence exists only as EXEC masks, which is the AMD model, not PTX's. |
| `s_barrier` | `bar.sync 0` (barrier.sync.aligned). `buffer_gl0_inv` after it is dropped: the bar already orders shared and global memory for the CTA. |
| `s_waitcnt`, `s_clause`, `s_nop` | kept in the IR as `note`, **not translated**. They are scheduling/ordering hints for AMD's non-scoreboarded memory pipe. PTX loads are register-scoreboarded, so dropping them is sound for compiler-generated code (which never reads a destination before its waitcnt on purpose). An AMDGCN emitter must *recompute* waitcnt, never copy it. |
| LDS (`ds_*`) | one `.shared .b8 lds[group_segment_fixed_size]`, base address in `%ldsb`; LDS byte addresses are offsets from it. `ds_read2[st64]` -> two loads (into temps first, so dst/addr overlap is safe). |
| kernarg segment (`s_load` from `s[4:5]`) | there is no kernarg memory. `s_load_dwordN s, kernarg_ptr, imm` is resolved *statically* against the `.args` metadata: explicit `global_buffer`/`by_value` -> `ld.param` (size 4 or 8), `hidden_block_count_*` -> `%nctaid.*`, `hidden_group_size_*` -> `%ntid.*` (u16 fields packed into the dword with shl/or exactly as the hardware layout), `hidden_remainder_*`/`global_offset_*` -> 0, `hidden_grid_dims` -> 3. Anything else (printf/hostcall/heap/queue pointers, a non-constant kernarg address) raises `LiftError`. The PTX kernel therefore takes only the *explicit* arguments, so the host side forwards `kernelParams` unchanged. |
| initial registers from the kernel descriptor | `rsrc2`: user SGPR count, `TGID_{X,Y,Z}_EN` (workgroup ids go in the SGPRs after the user SGPRs), `TIDIG_COMP_CNT` (v0..v2 = tid.x..z); `kernel_code_properties` bit 10 must be wavefront32; `rsrc1` float denorm mode 3 = no `.ftz`, rounding mode must be RNE. |
| 64-bit register pairs | `mov.b64 %d, {%lo,%hi}` to read, `mov.b64 {%lo,%hi}, %d` (guarded) to write; ptxas folds them. |
| carries (`v_add_co_u32`, `v_add_co_ci_u32`, `s_add_u32`, `s_addc_u32`) | explicit `add` + `setp.lt` (+ `selp` for carry-in); carry-out of the VALU form is a ballot into VCC/SGPR (skipped if the destination is `null`). |

## IR (amd2ptx/ir.py), shared-emitter oriented

Level "L1: mask-explicit, register form". A Kernel has: name, arch, wave size (32), explicit args,
LDS size, basic blocks. A Block has ops and one terminator (`br`, `cbr cond`, `ret`).

* Variables: architectural names (`s5`, `v3`, `vcc`, `exec`, `scc`, ...), mutable, plus single-assignment
  temporaries `tN`. Not SSA yet: SSA construction (mem2reg style, phi on loop headers) is a pass for M1.
  Inside a block the lifter already creates temps for every intermediate.
* Operands: `V` (32-bit variable), `P(lo,hi)` (64-bit pair), `K` (immediate bit pattern).
* Types are on the op: `b32 u32 s32 f32 b64 pred mask`. Classes are implied by the variable name:
  `v*` is per-lane, everything else is wave-uniform.
* `guard=True` on an op means "only in lanes where `exec` is set". EXEC is therefore an explicit part of the
  semantics of every per-lane op, not hidden machine state. That is the property an AMDGCN emitter and a PTX
  emitter both need: AMDGCN just keeps `exec` as the real register, PTX turns it into `%pe`.
* Lane predicate (`pred`, per lane) -> uniform mask only through `ballot`; mask -> lane predicate only through
  `testbit`. All branches are wave-uniform.
* Ops: `mov bin(op=add sub mul and or xor andn orn shl shr sar min max) un(neg abs) mad.wide fma cvt cmp sel addc
  scalar_add scalar_addc flag ballot testbit sysval param ld.global st.global ld.lds st.lds bar note exec_init`.
* Waitcnt/clause/nop are `note` ops (see table above).

How this fits direction A (spike-a, PTX -> AMDGCN via LLVM): spike-a's IR is one level *above* this one
(PTX-like registers, structured guards, no EXEC; its `lower_guards` pass turns guards into `cbr` regions).
The two meet at L1: A's direct AMDGCN emitter (its M1) would lower its `cbr` regions to explicit
`exec` save/restore ops, which is the same representation this lifter produces; and a raising pass
L1 -> L0 (recognise `v_cmpx; s_cbranch_execz; ...; s_or exec` regions, turn mask-valued SGPRs back into
predicates) would let B emit real structured PTX branches instead of "everything predicated" code.
M0 needed neither: L1 -> PTX is a direct, mechanical lowering.

## Covered AMDGCN (RDNA2 / gfx10.3, wave32)

Decoded (binary): SOP1 SOP2 SOPC SOPK SOPP SMEM VOP1 VOP2 VOPC VOP3 DS FLAT/GLOBAL MUBUF layouts and the
literal-constant dword; names for all 1331 RDNA2 opcodes. 209/209 instructions of the three test kernels
match llvm-objdump word for word.

Lifted: s_load_dword/x2/x4/x8 (kernarg only), s_mov_b32/b64, s_and/or/xor/andn2/orn2_b32, s_lshl/lshr_b32,
s_ashr_i32, s_lshl/lshr/ashr_b64, s_and_saveexec_b32, s_add_u32/s_addc_u32/s_sub_u32/s_subb_u32, s_mul_i32,
s_cmp_{eq,lg,lt,le,gt,ge}_{i32,u32}, s_branch, s_cbranch_{scc0,scc1,vccz,vccnz,execz,execnz}, s_barrier,
s_endpgm, s_waitcnt/s_clause/s_nop/s_code_end/buffer_gl0_inv (hints), v_mov_b32, v_add/sub/subrev_nc_u32,
v_mul_lo_u32, v_and/or/xor_b32, v_lshlrev/lshrrev_b32, v_ashrrev_i32, v_lshl_add_u32, v_lshlrev_b64,
v_mad_u64_u32 (carry-out must be null), v_add_co_u32, v_add_co_ci_u32 (e32 and e64), v_cndmask_b32,
v_add/sub/subrev/mul/min/max_f32, v_fmac_f32, v_fma_f32, v_min/max_{i32,u32}, v_cvt_f32_{ubyte0,u32,i32},
v_cmp[x]_{lt,eq,le,gt,ne,lg,ge}_{i32,u32,f32} (e32 and e64), VOP3 neg/abs on f32 sources,
global_load_{dword,dwordx2,dwordx4,ubyte,sbyte,ushort,sshort}, global_store_{dword,dwordx2,dwordx4,byte,short}
(vaddr 64-bit or saddr+voffset, 12-bit signed immediate offset), ds_read_b32, ds_write_b32, ds_read2[st64]_b32,
ds_write2[st64]_b32.

*Exercised by a real run on the A10G* (the rest of that list is written but untested, treat it as untested):
the instructions in the three kernels `vector_add`, `block_sum`, `mix` in `src/kernels.hip`
(see data/kernels.objdump.txt).

Skipped, all raising `LiftError` (never a silent mistranslation): VOP3 omod/clamp/opsel, packed/16-bit ops,
f64, transcendentals (v_rcp/sqrt/exp/log...), integer 64-bit mul/div beyond mad_u64, `v_cmp` with other types,
readlane/readfirstlane/DPP/permlane/swizzle, ballot-style `s_*_b64` mask ops (wave64 forms), atomics (global,
ds), flat/scratch/buffer memory, ds b8/b16/b64/b128, LDS dynamic size, s_setpc/s_swappc/calls, s_sleep,
s_trap, hostcall/printf/heap hidden arguments, GWS, images, MFMA/WMMA, sub-dword VGPR operands.

## Known limits and things worth knowing

* Literal operands of 64-bit integer ops are sign-extended from 32 bits; AMD documents this for inline
  constants and the lifter assumes it for literals as well (not exercised: only positive literals were seen).
* v_cvt_f32_ubyte0 etc. are untested against edge values; float->int conversions are not lifted.
* Performance was not measured. The lowering is naive: every `v_add_co_u32` ballots its carry into VCC even
  though VCC is dead, ptxas keeps what it cannot prove dead. A carry-chain fusion (`add_co` + `add_co_ci`
  -> one 64-bit add) and a liveness/DCE pass on masks come before any speed claim.
* Convergence: `vote.sync` with membermask `%full` is only legal if all lanes of the warp reach it together.
  That holds because every branch tests a uniform value. A lifter bug that made a branch condition
  lane-dependent would be a divergent `vote.sync`, i.e. undefined behaviour on sm_70+.
* The code object is ELF ABI version 4 (code object v6) with `amdhsa.version 1.2`. ROCm 7.2's `hipcc --genco`
  still writes a clang offload *bundle* ("__CLANG_OFFLOAD_BUNDLE__" header): pass `--no-gpu-bundle-output`
  to get the bare ELF, or unbundle first. The loader here rejects bundles with a hint.

## Wave64 (gfx9 / CDNA) - what would break

1. Every mask is 64 bits, i.e. two warps. `vote.ballot` only sees 32 lanes, so `v_cmp`, `v_cmpx`, carry
   masks, `s_and_saveexec_b64`, `v_readlane`, `v_readfirstlane` and DPP need *cross-warp* communication
   (shared-memory exchange plus a barrier scoped to the two warps, e.g. `bar.sync id, 64`).
2. Scalar state must stay consistent across the two warps. It is today for free (redundant uniform
   computation); with two warps each warp computes its own copy, which is only correct if the masks they
   consume are the exchanged 64-bit ones. `s_cbranch_execz` needs both halves.
3. A block must be a whole number of 64-thread waves, or the last wave's exec comes from an `activemask`
   that is only half of it.
4. gfx90a/gfx942 pack the workitem ids into v0 (x | y<<10 | z<<20); RDNA2 does not. SGPR/VGPR counts,
   `buffer_*` vs `global_*`, MFMA and AGPRs also differ; only RDNA (gfx10+, wave32) is covered here.
5. With 64 lanes per wave and 32 per warp the mapping `s_barrier` -> `bar.sync` is unchanged only if the
   whole block is launched; waves that already ended (s_endpgm) no longer count, which also matches PTX.

---

# M1 (branch b-m1)

## 1. HIP-on-NVIDIA shim (`shim/`, `libamdhip64.so.7`)

`shim/shim.cpp` implements the HIP runtime API on the CUDA *driver* API. It is built on the NVIDIA box against copies of the ROCm
headers (`shim/hip_include`, gitignored) so struct layouts (`hipDeviceProp_tR0600`, `dim3`) are exactly the real ones, with a
version script generated from the real library's export table (`shim/real_exports.txt`, 525 symbols across versions hip_4.2 ... hip_7.2),
so binaries linked against stock `libamdhip64.so.7` resolve every symbol and run unmodified with `LD_LIBRARY_PATH=shim/build`.

* Implemented (54): init/device/version/error calls, `hipGetDevicePropertiesR0600` (warpSize 32, gcnArchName gfx1030, major/minor 10.3),
  `hipDeviceGetAttribute` (subset), malloc/free/host-malloc, memcpy (all directions through `cuMemcpy` on unified addressing, async), memset,
  streams, events (timing), `hipModuleLoad/LoadData/LoadDataEx/GetFunction/Unload/LaunchKernel`, and the compiled-in kernel path
  (`__hipRegisterFatBinary`, `__hipRegisterFunction`, `__hipPush/PopCallConfiguration`, `hipLaunchKernel`).
* Every other exported symbol (472) is a generated stub: prints `[hip-shim] <name> is not supported` once, sets the last error and returns
  `hipErrorNotSupported` (801). Tested with `hipMallocPitch`, `hipDeviceEnablePeerAccess`, `hipHostRegister`.
* Loading: the clang offload bundle is parsed, the gfx1030/gfx1031 code object is extracted, hashed together with the lifter sources
  (so a lifter change never serves stale PTX), lifted with `python3 -m amd2ptx --keep-going` into `~/.cache/amd2ptx/<hash>.ptx`, and
  `cuModuleLoadDataEx`ed. A kernel the lifter refuses becomes `// AMD2PTX-UNSUPPORTED name: reason`; launching only that kernel returns
  `hipErrorNotSupported` and prints the reason once, the rest of the module still works.
* Launch: explicit arguments only. `hipLaunchKernel` / `hipModuleLaunchKernel` pass `args` straight to `cuLaunchKernel` (HIP and CUDA both use
  an array of pointers); hidden arguments are synthesised inside the PTX from `%ntid/%nctaid`. The `extra` launch form is translated
  (HIP_LAUNCH_PARAM_END 3 -> CU_LAUNCH_PARAM_END 0) but untested.
* Not covered: `__device__`/`__constant__` globals (`__hipRegisterVar`), texture, graphs, peer access, cooperative launch, dynamic LDS
  (`sharedMemBytes` is passed but the PTX has only the fixed LDS), managed memory, `hipMalloc` of host-visible pitched memory, multiple devices.

## 2. Passes (`amd2ptx/passes.py`)

Order: `unguard_if_exec_constant` -> `forward_masks` -> `dce` -> `fuse_carry` -> `dce`.

* `unguard_if_exec_constant`: if nothing but `exec_init` writes EXEC, all lanes that exist are always active; per-lane guards are dropped.
* `forward_masks`: `testbit(ballot(p))` -> `p` inside a block when EXEC and `p` are unchanged and all consumers are exec-guarded.
* `dce`: backward liveness over the CFG on architectural variables + temporaries, plus a within-block "shadowed guarded write" rule
  (an earlier guarded write is dead if a later guarded write under the same EXEC value overwrites the same lanes with no read in between).
  Plain liveness cannot kill a guarded write (inactive lanes keep the old value), so without the shadow rule nearly nothing is dead in
  exec-masked code.
* `fuse_carry`: adjacent `v_add_co_u32` + `v_add_co_ci_u32` -> one 64-bit add.
* **SSA is not constructed.** Variables stay architectural and mutable; liveness/shadowing gives the DCE result, ptxas does its own SSA.
  Real SSA (phi insertion at loop headers, out-of-SSA copies) is deferred; it is only needed once the IR is raised to structured control flow.

## 3. Kernarg pointer dataflow

Compilers re-use s[4:5] after the kernarg loads (needle: `s_add_u32 s4, s18, s4` makes it a *global* pointer) and form the implicit-argument
base with `s_add_u32 s0, s4, 40; s_addc_u32 s1, s5, 0`. M0 assumed s[4:5] was the kernarg pointer for the whole kernel: that silently
turned needle's global loads into kernarg reads (wrong results) and made the implicit-arg loads null pointers (Xid 31 faults in gaussian and
JACOBI2D). The lifter now runs a forward dataflow over the CFG that tracks SGPR pairs holding "kernarg + constant"; s_load through any other
base becomes a real uniform global load (`ld.global`). A scalar load's destination SGPRs invalidate the tracker only after the next
non-SMEM instruction (back-to-back loads still read the old base, as hardware does).

## 4. Idioms that need care

* f32/f64 division: LLVM's expansion (`v_div_scale`, `v_rcp`, fma chain, `v_div_fmas`, `v_div_fixup`) is lifted instruction by instruction as
  harmless moves, and `v_div_fixup(.., den, num)` becomes `div.rn` (IEEE). The lifter checks that a `div_fmas` feeds the fixup, otherwise it refuses.
  The dead scale/rcp/fma chain is mostly *not* removed (see perf), because DCE is conservative.
* `sqrtf`/`expf`/`logf`/`sinf` library expansions are lifted instruction by instruction on top of hardware approximations mapped to PTX
  `sqrt.rn`, `rcp.rn`, `ex2.approx`, `lg2.approx`, `sin/cos.approx` (AMD sin/cos take revolutions, so the lowering multiplies by 2*pi). Results are
  **not** bit-identical for `v_exp/v_log/v_sin/v_cos` (see the ulp table in the report); correctly-rounded `sqrtf` and `/` are identical.
* SDWA (`src_sel` byte/word extraction, dword destination only), VOP3P `v_fma_mix_f32`, f16 VOP2/VOP3 ops (upper half of the destination zeroed -
  untested which way hardware goes), v_readlane/readfirstlane (`shfl.sync`), atomics (`atom.global/shared`), LDS wide ops, f64 subset.

## 5. Test corpus and how to run it

| what | where | command (on the A10G rig unless noted) |
|---|---|---|
| M0 kernels + native byte compare | `data/kernels.co` | `harness/run_nv.py` |
| unmodified HIP programs through the shim | `src/hip_app.cpp`, `src/run_native.cpp`, `src/hip_unsupported.cpp` | `tools/run_shim_tests.sh` |
| directed instruction coverage (14 kernels, 28 dumped buffers) | `src/kernels2.hip`, `src/casesrun.cpp` | server2: `tools/build_k2.sh`; rig: `tools/run_k2.sh`, `tools/ulp_report.py` |
| PolyBench/GPU (hipified, 19 programs) | `tools/build_polybench.sh` (server2) | `tools/run_pb.sh` |
| Rodinia (hipified, 9 apps) | `tools/build_rodinia.sh` (server2) | `tools/run_rod_cmp.sh` |
| perf vs hand-written CUDA | `bench/` | `tools/run_bench.sh`, `tools/run_bench3.sh` |

---

# M2 (branch b-m2)

## M2a: structured raising, unrolling, uniform-branch check

Pass order (`amd2ptx/passes.py`): unguard-if-exec-constant, forward_masks, dce, libm idioms, dce, sext-shift fusion, carry fusion (now also
mixed const/var operand pairs), dce, **unroll_uniform_loops**, **raise_divergent_loops**, **raise_exec_regions**, dce.

* `unroll_uniform_loops`: a single-block do-while loop driven by a uniform SGPR counter (`c = c +- 1; scc = (c == K)`; found *after* DCE, because
  `s_add_i32` also writes an overflow SCC that is dead) is replaced by guard / unrolled body (x8, x4 or x2 by body size) / remainder check /
  original loop. Equivalent to the original for any trip count (the guard tests `remaining >= U`). nvcc unrolls such loops in its front end; ptxas does not.
* `raise_exec_regions`: after `cbr execz -> X else R` with EXEC narrowed, if the region R..X contains no EXEC read/write and no warp-wide op
  (ballot, readlane, readfirstlane, bar), the region runs per thread: lanes with a clear EXEC bit take a divergent `@!%pe bra X`, every op in the
  region loses its guard, and X starts with `bar.warp.sync` so the warp reconverges before the next warp-wide op. This is the "ifs as PTX branches" form.
* `raise_divergent_loops`: AMD's exit-mask loop (`vcc = ballot(p); sA |= vcc; exec &= ~sA; cbr execnz`) becomes a per-thread loop that continues
  while `pe && !p` (new terminator `tbr`); the per-iteration vote disappears, the restore `exec |= sA` is deleted (EXEC no longer narrows inside the loop),
  and the loop exit is a `warp_sync`. Refused unless vcc and the accumulator are dead afterwards.
* SSA was **not** built: liveness plus the shadowed-write rule gave the same dead-code result and the raising passes work on regions, not on values.
* `--check-uniform` / `AMD2PTX_CHECK_UNIFORM=1` (also part of the shim cache key): before every uniform branch the PTX does
  `activemask; vote.sync.uni.pred; @!u trap`. Uniform means "equal across the lanes currently executing" so it stays valid inside raised regions.
  Negative control: a branch condition replaced by `%lane == 0` traps (CUDA error 719). The whole suite passes with the switch on.
* A latent bug fixed on the way: atomics whose return value was unused could be removed by DCE (they are side-effecting; they are now pinned).

## M2b

* `libm_idioms`: f32/f64 division (`v_div_scale..v_div_fixup`) and f32 sqrt (`2^32 scaling select, v_sqrt, +-1ulp fixups, class(0x260) select`) collapse to `div.rn` / `sqrt.rn`
  (both IEEE correctly rounded, so identical to the AMD sequence; verified on 10,000 ordinary and 10,000 special-value (NaN/inf/denormal/negative/zero) inputs: only NaN payload/sign bits differ).
  The dead chain is removed by a forward slice from the `div_scale`/scaling-select ops with a "nobody outside the slice reads its registers" check.
  **Cannot be collapsed bit-identically:** exp, log, sin, cos (the AMD core is `v_exp/v_log/v_sin/v_cos`, whose results are not reproducible by any PTX op; the lifted core is
  `ex2.approx` or a range-reduced polynomial, 1-2 ulp from the true value, 1-8 ulp from the AMD value) and rsqrt/rcp-based fast paths.
* Dynamic LDS: kernels with the `hidden_dynamic_lds_size` argument use one `.extern .shared` array; `%dynamic_smem_size` minus the static part is the hidden size; the shim adds the
  static part to `sharedMemBytes` (`// AMD2PTX-DYNLDS name fixed` in the PTX).
* Device globals: compilers address `__device__`/`__constant__` data pc-relatively (`s_getpc_b64; s_add_u32 LO; s_addc_u32 HI`, resolved at link time, **no relocations**), so the lifter
  resolves the address statically against the dynamic symbol table (`symaddr` op, `.global` declaration with the initial bytes from `.rodata`/`.data`). The shim implements `__hipRegisterVar`,
  `hipMemcpyToSymbol/FromSymbol`, `hipGetSymbolAddress/Size`, `hipModuleGetGlobal` through `cuModuleGetGlobal`.
* `extra` launch form: the shim sends only the explicit-argument bytes (size parsed from the PTX entry) to `cuLaunchKernel`'s buffer form.
* 16-bit VALU results **preserve the destination's upper half** (measured on the RX 6800 with inline-asm `v_add_f16/v_mul_f16/v_max_f16/v_add_nc_u16/v_mul_lo_u16/v_sub_nc_u16`
  into registers pre-loaded with 0xAAAA.... patterns); M1 zeroed it. Lowering is read-modify-write. `v_pk_add/mul/fma/min/max_f16` are lifted with op_sel/op_sel_hi/neg/neg_hi.
* `s_subb_u32` was lowered as a plain subtract (the name test looked for `c_`): found only because the M2b test finally ran it. Fixed. `s_lshr_b64`, `s_xor_b64`, plain `ds_write2_b32` now run too.

---

# M3 (branch b-m3, Round 1)

* **Unrolling generalised** (`passes.unroll_uniform_loops`): any constant power-of-two counter step (remaining iterations = distance >> log2 step) and loop bodies of several
  contiguous blocks with internal ifs (only the header is entered from outside, the latch is the only exit; barrier loops are left alone). divsqrt, whose AMD code was already
  unrolled by 4, is unrolled again; the 0.97 to 1.00 ratios of M2 are unchanged.
* **LICM / induction strength reduction: not implemented.** The AMD code is LLVM output, loop invariants are already hoisted and the measured ratios are at parity; the only
  strength reduction is the existing `sext+shl` fusion and 64-bit carry fusion. A real pass needs SSA first.
* **A lifter bug the HeCBench sweep found:** a scalar load through a global pointer whose destination overlaps its own base register (`s_load_dwordx2 s[14:15], s[14:15]`) was
  lowered as two dependent 32-bit loads, so the second one used the already overwritten base. It faulted (Xid 31, address with a zero low word) in every FP64 kernel that
  loads a pointer or a double constant from memory. All dwords are now loaded into temporaries first.
* New instruction coverage from the sweep: v_frexp_mant/exp (f32/f64), v_cmp_class_f64, v_bfrev_b32, s/v_mul_hi, v_bfi_b32, v_xad_u32, v_cvt_f32_ubyteN, v_perm_b32 (constant selector),
  64-bit global atomics, v_lshrrev_b64/ashrrev_i64, v_sub(rev)_co(_ci)_u32, v_mad_i64_i32, s_not_b64, 16-bit compares, SDWA destination select, global *_d16 loads,
  LDS u8/u16 reads and b8/b16 writes, ds_add_f32, aggregate by-value kernel arguments (`.b8` param arrays), and symbol-name sanitising for clang's `__const.kernel.table` globals.
* `AMD2PTX_DISABLE=name,...` (unguard, forward, idioms, sext, fuse, unroll, divloops, raise) disables passes by name for bisecting miscompiles.
* Sweep tooling: `tools/hec_server2.sh` (hipify + hipcc + native run with dumps on server2), `tools/hec_pull.sh`, `tools/hec_rig.py` (shim run, byte comparison, classification,
  kernel-time ratio via `HIP_SHIM_KTIME=1` and the `tools/ktime_cuda.cpp` interposer for the CUDA original), `tools/hec_report.py`.
