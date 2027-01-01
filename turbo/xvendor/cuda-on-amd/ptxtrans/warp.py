"""PTX warp-level primitives -> AMDGCN wave32 (LLVM IR for the AMDGPU backend).

Mixed into emit_llvm.KernelEmitter.  Everything here assumes wave32 (RDNA, gfx10+): a PTX warp
is exactly one AMD wave, lane i of the warp is lane i of the wave, and EXEC is the set of
threads that are *active* at the instruction.  Wave64/CDNA needs a different mapping (DESIGN.md).

PTX semantics being implemented (PTX ISA, "Parallel Synchronization and Communication"):

  shfl.sync.{up,down,bfly,idx}.b32 d[|p], a, b, c, membermask
      lane = %laneid; bval = b[4:0]; cval = c[4:0]; segmask = c[12:8]
      maxLane = (lane & segmask) | (cval & ~segmask);  minLane = lane & segmask
      up:   j = lane - bval;            pval = (j >= maxLane)    (sm_86 hardware; the ISA text is ambiguous)
      down: j = lane + bval;            pval = (j <= maxLane)
      bfly: j = lane ^ bval;            pval = (j <= maxLane)
      idx:  j = minLane | (bval & ~segmask); pval = (j <= maxLane)
      d = pval ? a[j] : a[lane];  p = pval              (j is a signed value: lane - bval < 0 is out of range)
  vote.sync.{all,any,uni}.pred p, [!]q, membermask / vote.sync.ballot.b32 d, [!]q, membermask
      evaluated over the threads in membermask (that are not exited), ballot bits of other threads are 0
  activemask.b32 d        = the set of threads active at this instruction
  match.{any,all}.sync.b32 d[|p], a, membermask
  redux.sync.{add,min,max,and,or,xor}.{u32,s32,b32} d, a, membermask
  bar.warp.sync membermask

membermask.  PTX requires every thread named in membermask to execute the instruction together
(otherwise the behaviour is undefined) and only threads in membermask to execute it.  So for a
well-defined program the set of executing threads is membermask minus the threads that already
exited.  AMD has no per-instruction convergence barrier: the instruction runs with EXEC = the
threads that reached it.  The translator therefore does this with the mask operand:

  * vote / ballot / match / redux compute over `membermask & EXEC` exactly, for any constant or
    per-lane mask (so half-warp groups with different masks work);
  * shfl / bar.warp.sync only *use* the mask as a precondition.  The mask is accepted statically when
    it is the constant 0xffffffff or the activemask of the same basic block ("full" / "active": for a
    legal program it equals EXEC); anything else raises Unsupported in the default `strict` mode;
  * `--membermask=check` instruments every one of these instructions and records a violation in the
    device global `__xv_warp_violation` when the PTX preconditions fail (executing thread not in the
    mask, source lane not in the mask, source lane not active) - the host reads it back;
  * `--membermask=trust` assumes the precondition holds, without a check.
"""
import re
from .ir import Reg, Imm, Special, TYPES
from .ptx_parse import Unsupported

OPTS = {'membermask': 'strict', 'wave': 32, 'fmad': True, 'mufu': 'exact', 'nan': 'canonical'}   # membermask: strict | check | trust; wave: 32 | 64  (set by ptx2gcn.py)
FULL = 0xffffffff

WARP_SPECIALS = {'smid', 'nsmid', 'clock', 'clock64', 'globaltimer', 'globaltimer_lo', 'globaltimer_hi', 'laneid', 'warpid', 'nwarpid', 'lanemask_eq', 'lanemask_le', 'lanemask_lt',
                 'lanemask_ge', 'lanemask_gt'}

# %nwarpid = number of warp slots per SM on the PTX target (sm_86 on the A10G reports 48)
NWARPID = {'sm_50': 64, 'sm_52': 64, 'sm_53': 64, 'sm_60': 64, 'sm_61': 64, 'sm_62': 64,
           'sm_70': 64, 'sm_72': 64, 'sm_75': 32, 'sm_80': 64, 'sm_86': 48, 'sm_87': 48,
           'sm_89': 48, 'sm_90': 64, 'sm_100': 64, 'sm_101': 48, 'sm_103': 64, 'sm_120': 48}

VIOL_GLOBAL = '@__xv_warp_violation = addrspace(1) global i32 0, align 4'


class WarpOps:
    # ---- declarations / small helpers ----------------------------------------------
    def _decl(self, s):
        self.intr.add(s)

    def _call(self, ret, name, args, conv=True):
        """Call an llvm.amdgcn intrinsic; `args` = [(llty, value)]; convergent ones get attr #2."""
        sig = ', '.join(t for t, _ in args)
        self._decl(f'declare {ret} @{name}({sig}) #{2 if conv else 1}')
        t = self.t()
        self.w(f'{t} = call {ret} @{name}({", ".join(f"{ty} {v}" for ty, v in args)})')
        return t

    def _icmp(self, pred, a, b, ty='i32'):
        t = self.t()
        self.w(f'{t} = icmp {pred} {ty} {a}, {b}')
        return t

    def _sel(self, c, a, b, ty='i32'):
        t = self.t()
        self.w(f'{t} = select i1 {c}, {ty} {a}, {ty} {b}')
        return t

    def _bin(self, op, a, b, ty='i32'):
        return self.binop(op, ty, a, b)

    def _pred_in(self, op):
        if isinstance(op, Reg) and op.name.startswith('!'):          # `!%p` source (parser keeps the bang in the name)
            return self.binop('xor', 'i1', self.get(Reg(op.name[1:]), 'pred'), 'true')
        return self.get(op, 'pred')

    def wave_lane(self):
        """lane index within the AMD wave (0..31 on wave32, 0..63 on wave64)"""
        lo = self._call('i32', 'llvm.amdgcn.mbcnt.lo', [('i32', '-1'), ('i32', '0')], conv=False)
        return self._call('i32', 'llvm.amdgcn.mbcnt.hi', [('i32', '-1'), ('i32', lo)], conv=False)

    def lane_id(self):
        """PTX %laneid: lane within the 32-thread warp.  On wave64 a wave holds two warps (low/high half)."""
        wl = self.wave_lane()
        return wl if OPTS['wave'] == 32 else self._bin('and', wl, '31')

    def _wave_base(self):
        """first wave lane of this thread's warp (0, or 32 for the high warp of a wave64)"""
        return '0' if OPTS['wave'] == 32 else self._bin('and', self.wave_lane(), '32')

    def ballot_wave(self, p):
        """raw ballot over the whole wave, as i32 (wave32) or i64 (wave64)"""
        if OPTS['wave'] == 32:
            return self._call('i32', 'llvm.amdgcn.ballot.i32', [('i1', p)])
        return self._call('i64', 'llvm.amdgcn.ballot.i64', [('i1', p)])

    def ballot(self, p):
        """PTX-style 32-bit ballot of *this warp's* active threads"""
        b = self.ballot_wave(p)
        if OPTS['wave'] == 32:
            return b
        sh = self.cast('zext', 'i32', self._wave_base(), 'i64')
        return self.cast('trunc', 'i64', self._bin('lshr', b, sh, 'i64'), 'i32')

    def readlane(self, a, j):
        """value of `a` in warp lane j (the lane of this thread's own warp)"""
        lo = self._call('i32', 'llvm.amdgcn.readlane.i32', [('i32', a), ('i32', str(j))])
        if OPTS['wave'] == 32:
            return lo
        hi = self._call('i32', 'llvm.amdgcn.readlane.i32', [('i32', a), ('i32', str(32 + j))])
        return self._sel(self._icmp('ne', self._wave_base(), '0'), hi, lo)

    def exec_mask(self):
        return self.ballot('true')

    # ---- special registers ----------------------------------------------------------
    # ---- %smid, %nsmid, %clock, %clock64, %globaltimer: values with NVIDIA's meaning and no NVIDIA-identical value (nondeterministic on the card too).
    #  %nsmid = 30 (the WGP count the shim reports as multiProcessorCount); %smid = linear workgroup id mod %nsmid (a valid, stable id: the card's
    #  is also a scheduler's choice); %clock/%clock64 = s_memtime (what hipcc's clock64() uses), core clock cycles; %globaltimer = s_memrealtime
    #  (100 MHz reference clock) * 10 = nanoseconds, with 10 ns granularity (the card's has about 1 us).
    NSMID = 30

    def _timer64(self, name):
        if name == 'clock64':
            self.decl('i64', 'llvm.readcyclecounter', [])
            return self.call('i64', 'llvm.readcyclecounter', [])
        self.decl('i64', 'llvm.amdgcn.s.memrealtime', [])
        t = self.call('i64', 'llvm.amdgcn.s.memrealtime', [])
        return self._bin('mul', t, '10', ty='i64')

    def special64(self, name):
        if name in ('clock64', 'globaltimer'):
            return self._timer64(name)
        raise Unsupported(f'special register %{name} as a 64-bit value')

    def warp_special(self, name):
        if name == 'nsmid':
            return str(self.NSMID)
        if name == 'smid':
            nx, ny = self.special('nctaid.x'), self.special('nctaid.y')
            bx, by, bz = (self.special(f'ctaid.{a}') for a in 'xyz')
            lin = self._bin('add', bx, self._bin('add', self._bin('mul', by, nx), self._bin('mul', bz, self._bin('mul', nx, ny))))
            return self._bin('urem', lin, str(self.NSMID))
        if name in ('clock', 'globaltimer_lo', 'globaltimer_hi'):
            t = self.special64('clock64' if name == 'clock' else 'globaltimer')
            if name == 'globaltimer_hi':
                t = self._bin('lshr', t, '32', ty='i64')
            return self.cast('trunc', 'i64', t, 'i32')
        if name == 'laneid':
            return self.lane_id()
        if name in ('warpid',):
            # %warpid is a hardware warp *slot* on NVIDIA (it differs from tid/32 and from run to run);
            # the only portable meaning is "the warp's index in the block" = linear thread id / 32.
            return self._bin('lshr', self._linear_tid(), '5')
        if name == 'nwarpid':
            return str(NWARPID.get(re.sub(r'[^a-z0-9_]', '', (self.mod.target or '').split(',')[0].strip()), 64))
        lane = self.lane_id()
        eq = self._bin('shl', '1', lane)
        lt = self._bin('add', eq, '-1')
        if name == 'lanemask_eq':
            return eq
        if name == 'lanemask_lt':
            return lt
        if name == 'lanemask_le':
            return self._bin('add', self._bin('shl', eq, '1'), '-1')       # 2*eq - 1 (lane 31 wraps to all ones)
        if name == 'lanemask_ge':
            return self._bin('xor', lt, '-1')
        if name == 'lanemask_gt':
            return self._bin('xor', self._bin('add', self._bin('shl', eq, '1'), '-1'), '-1')
        raise Unsupported(f'special register %{name}')

    def _linear_tid(self):
        tx, ty, tz = (self.special(f'tid.{a}') for a in 'xyz')
        nx, ny = self.special('ntid.x'), self.special('ntid.y')
        return self._bin('add', tx, self._bin('add', self._bin('mul', ty, nx), self._bin('mul', tz, self._bin('mul', nx, ny))))

    # ---- membermask analysis / policy ------------------------------------------------
    def warp_prepare(self):
        """Classify the membermask operand of every warp-sync instruction: 'full', 'active', 'other'."""
        defs = {}
        for b in self.k.blocks:
            for i, ins in enumerate(b.instrs):
                for d in (ins.dst, ins.dst2):
                    if isinstance(d, Reg):
                        defs.setdefault(d.name, []).append((b, i, ins))
        self._wmeta = {}

        def const_of(r):
            ds = defs.get(r.name, [])
            vals = set()
            for _, _, ins in ds:
                if ins.op == 'mov' and ins.dst == r and len(ins.srcs) == 1 and isinstance(ins.srcs[0], Imm) \
                        and not ins.srcs[0].is_float_lit:
                    vals.add(ins.srcs[0].value & FULL)
                else:
                    return None
            return vals.pop() if len(vals) == 1 else None

        for b in self.k.blocks:
            for i, ins in enumerate(b.instrs):
                mop = self._mask_operand(ins)
                if mop is None:
                    continue
                cls = 'other'
                if isinstance(mop, Imm):
                    cls = 'full' if (mop.value & FULL) == FULL else 'other'
                elif isinstance(mop, Reg):
                    c = const_of(mop)
                    if c == FULL:
                        cls = 'full'
                    else:
                        for j in range(i - 1, -1, -1):          # nearest earlier def in this block
                            prev = b.instrs[j]
                            if prev.dst == mop or prev.dst2 == mop:
                                if prev.op == 'activemask':
                                    cls = 'active'
                                break
                self._wmeta[id(ins)] = cls

    @staticmethod
    def _mask_operand(ins):
        """The membermask operand of a warp-sync instruction, or None."""
        if ins.op == 'shfl' and len(ins.srcs) == 4:
            return ins.srcs[3]
        if ins.op in ('vote', 'redux', 'match') and ins.srcs:
            return ins.srcs[-1]
        if ins.op == 'bar' and 'warp' in ins.mods and ins.srcs:
            return ins.srcs[0]
        return None

    def _policy(self, ins, exact):
        cls = self._wmeta.get(id(ins), 'other')
        mode = OPTS['membermask']
        if mode not in ('strict', 'check', 'trust'):
            raise Unsupported(f'--membermask={mode}')
        if not exact and cls == 'other' and mode == 'strict':
            raise Unsupported(
                f'line {ins.line}: `{ins.text}`: membermask is neither 0xffffffff nor the activemask of this basic '
                f'block, so the translator cannot show it equals the active threads; rerun with --membermask=check '
                f'(instrument and report violations) or --membermask=trust')
        return cls

    def _viol(self, bad):
        """Record a violation (and keep going) if any lane has `bad` set."""
        self._decl(VIOL_GLOBAL)
        anyb = self.ballot_wave(bad)
        c = self._icmp('ne', anyb, '0', 'i32' if OPTS['wave'] == 32 else 'i64')
        n = self.t()[2:]
        self.w(f'br i1 {c}, label %xv.v{n}, label %xv.c{n}')
        self.out.append(f'xv.v{n}:')
        self.w('store i32 1, ptr addrspace(1) @__xv_warp_violation, align 4')
        self.w(f'br label %xv.c{n}')
        self.out.append(f'xv.c{n}:')

    def _bit(self, mask, idx):
        """(mask >> idx) & 1 as i1."""
        sh = self._bin('lshr', mask, idx)
        return self._icmp('ne', self._bin('and', sh, '1'), '0')

    def _check_self(self, mv, lane):
        """executing thread must be in its membermask"""
        return self.binop('xor', 'i1', self._bit(mv, lane), 'true')

    # ---- instructions ----------------------------------------------------------------
    def i_activemask(self, ins):
        self.need(ins, set())
        self.put(ins.dst, self.exec_mask(), 'b32')

    def i_shfl(self, ins):
        self.need(ins, {'sync', 'up', 'down', 'bfly', 'idx'})
        modes = [m for m in ins.mods if m in ('up', 'down', 'bfly', 'idx')]
        if 'sync' not in ins.mods or len(modes) != 1 or ins.ty != 'b32' or len(ins.srcs) != 4:
            raise Unsupported(f'line {ins.line}: shfl form `{ins.text}`')
        mode = modes[0]
        self._policy(ins, exact=False)
        a = self.get(ins.srcs[0], 'b32')
        b = self.get(ins.srcs[1], 'b32')
        c = self.get(ins.srcs[2], 'b32')
        lane = self.lane_id()
        bval = self._bin('and', b, '31')
        cval = self._bin('and', c, '31')
        msk = self._bin('and', self._bin('lshr', c, '8'), '31')
        nmsk = self._bin('xor', msk, '-1')
        min_l = self._bin('and', lane, msk)
        max_l = self._bin('or', min_l, self._bin('and', cval, nmsk))
        if mode == 'up':
            j = self._bin('sub', lane, bval)
            pval = self._icmp('sge', j, max_l)       # measured on sm_86: the clamp (maxLane) applies to .up too
        elif mode == 'down':
            j = self._bin('add', lane, bval)
            pval = self._icmp('sle', j, max_l)
        elif mode == 'bfly':
            j = self._bin('xor', lane, bval)
            pval = self._icmp('sle', j, max_l)
        else:
            j = self._bin('or', min_l, self._bin('and', bval, nmsk))
            pval = self._icmp('sle', j, max_l)
        j2 = self._sel(pval, j, lane)
        src = self._bin('and', j2, '31')
        if OPTS['wave'] == 64:
            src = self._bin('or', src, self._wave_base())
        addr = self._bin('shl', src, '2')
        r = self._call('i32', 'llvm.amdgcn.ds.bpermute', [('i32', addr), ('i32', a)])
        if OPTS['membermask'] == 'check':
            mv = self.get(ins.srcs[3], 'b32')
            ev = self.exec_mask()
            bad = self._check_self(mv, lane)
            src_bad = self.binop('or', 'i1', self.binop('xor', 'i1', self._bit(mv, j2), 'true'),
                                 self.binop('xor', 'i1', self._bit(ev, j2), 'true'))
            bad = self.binop('or', 'i1', bad, self.binop('and', 'i1', pval, src_bad))
            self._viol(bad)
        self.put(ins.dst, r, 'b32')
        if ins.dst2 is not None:
            self.put(ins.dst2, pval, 'pred')

    def i_vote(self, ins):
        self.need(ins, {'sync', 'all', 'any', 'uni', 'ballot'})
        modes = [m for m in ins.mods if m in ('all', 'any', 'uni', 'ballot')]
        if 'sync' not in ins.mods or len(modes) != 1 or len(ins.srcs) != 2:
            raise Unsupported(f'line {ins.line}: vote form `{ins.text}`')
        mode = modes[0]
        if (mode == 'ballot') != (ins.ty == 'b32'):
            raise Unsupported(f'line {ins.line}: vote type `{ins.text}`')
        self._policy(ins, exact=True)
        q = self._pred_in(ins.srcs[0])
        mv = self.get(ins.srcs[1], 'b32')
        bm = self._bin('and', self.ballot(q), mv)
        em = self._bin('and', self.exec_mask(), mv)
        if OPTS['membermask'] == 'check':
            self._viol(self._check_self(mv, self.lane_id()))
        if mode == 'ballot':
            self.put(ins.dst, bm, 'b32')
            return
        if mode == 'all':
            r = self._icmp('eq', bm, em)
        elif mode == 'any':
            r = self._icmp('ne', bm, '0')
        else:  # uni: the predicate has the same value in all threads of the mask
            r = self.binop('or', 'i1', self._icmp('eq', bm, '0'), self._icmp('eq', bm, em))
        self.put(ins.dst, r, 'pred')

    def _lane_loop(self, a, mv, init, step):
        """acc = fold over lanes j in (membermask & EXEC) of step(acc, readlane(a, j), cond)."""
        me = self._bin('and', self.exec_mask(), mv)
        acc = init
        for j in range(32):
            rl = self.readlane(a, j)
            cond = self._icmp('ne', self._bin('and', self._bin('lshr', me, str(j)), '1'), '0')
            acc = step(acc, rl, cond, j)
        return acc, me

    def i_match(self, ins):
        self.need(ins, {'sync', 'any', 'all'})
        modes = [m for m in ins.mods if m in ('any', 'all')]
        if 'sync' not in ins.mods or len(modes) != 1 or ins.ty != 'b32' or len(ins.srcs) != 2:
            raise Unsupported(f'line {ins.line}: match form `{ins.text}`')
        self._policy(ins, exact=True)
        a = self.get(ins.srcs[0], 'b32')
        mv = self.get(ins.srcs[1], 'b32')

        def step(acc, rl, cond, j):
            eq = self.binop('and', 'i1', self._icmp('eq', a, rl), cond)
            return self._bin('or', acc, self._sel(eq, str(1 << j if j < 31 else -(1 << 31)), '0'))
        anym, me = self._lane_loop(a, mv, '0', step)
        if OPTS['membermask'] == 'check':
            self._viol(self._check_self(mv, self.lane_id()))
        if modes[0] == 'any':
            self.put(ins.dst, anym, 'b32')
            return
        allq = self._icmp('eq', anym, me)
        self.put(ins.dst, self._sel(allq, me, '0'), 'b32')
        if ins.dst2 is not None:
            self.put(ins.dst2, allq, 'pred')

    _REDUX = {'add': ('add', '0'), 'and': ('and', '-1'), 'or': ('or', '0'), 'xor': ('xor', '0'),
              'umin': (None, '-1'), 'umax': (None, '0'), 'smin': (None, '2147483647'),
              'smax': (None, '-2147483648')}

    def i_redux(self, ins):
        self.need(ins, {'sync', 'add', 'min', 'max', 'and', 'or', 'xor'})
        ops = [m for m in ins.mods if m in ('add', 'min', 'max', 'and', 'or', 'xor')]
        if 'sync' not in ins.mods or len(ops) != 1 or ins.ty not in ('u32', 's32', 'b32') or len(ins.srcs) != 2:
            raise Unsupported(f'line {ins.line}: redux form `{ins.text}`')
        op = ops[0]
        if op in ('min', 'max'):
            if ins.ty == 'b32':
                raise Unsupported(f'line {ins.line}: redux.{op}.b32')
            op = ('s' if ins.ty == 's32' else 'u') + op
        elif op in ('and', 'or', 'xor') and ins.ty != 'b32':
            raise Unsupported(f'line {ins.line}: redux.{op} needs .b32')
        elif op == 'add' and ins.ty == 'b32':
            raise Unsupported(f'line {ins.line}: redux.add.b32')
        self._policy(ins, exact=True)
        a = self.get(ins.srcs[0], 'b32')
        mv = self.get(ins.srcs[1], 'b32')
        llop, ident = self._REDUX[op]

        def step(acc, rl, cond, j):
            if llop:
                nv = self._bin(llop, acc, rl)
            else:
                nm = {'umin': 'umin', 'umax': 'umax', 'smin': 'smin', 'smax': 'smax'}[op]
                nv = self._call('i32', f'llvm.{nm}.i32', [('i32', acc), ('i32', rl)], conv=False)
            return self._sel(cond, nv, acc)
        acc, _ = self._lane_loop(a, mv, ident, step)
        if OPTS['membermask'] == 'check':
            self._viol(self._check_self(mv, self.lane_id()))
        self.put(ins.dst, acc, 'b32')

    def w_bar_warp(self, ins):
        """bar.warp.sync membermask: wave barrier with the same fences hipcc puts around __syncwarp()."""
        if ins.mods != ['warp', 'sync'] or len(ins.srcs) != 1:
            raise Unsupported(f'line {ins.line}: bar form `{ins.text}`')
        self._policy(ins, exact=False)
        if OPTS['membermask'] == 'check':
            self._viol(self._check_self(self.get(ins.srcs[0], 'b32'), self.lane_id()))
        self.w('fence syncscope("wavefront") release')
        self._decl('declare void @llvm.amdgcn.wave.barrier() #2')
        self.w('call void @llvm.amdgcn.wave.barrier()')
        self.w('fence syncscope("wavefront") acquire')

    def i_bfind(self, ins):
        """bfind.[shiftamt.]u32/u64: position of the most significant set bit, 0xffffffff when the input is 0."""
        self.need(ins, {'shiftamt'})
        if ins.ty not in ('u32', 'u64'):
            raise Unsupported(f'line {ins.line}: bfind.{ins.ty} (only unsigned)')
        n = TYPES[ins.ty][1]
        lt = f'i{n}'
        a = self.get(ins.srcs[0], ins.ty)
        self._decl(f'declare {lt} @llvm.ctlz.{lt}({lt}, i1) #1')
        lz = self.t()
        self.w(f'{lz} = call {lt} @llvm.ctlz.{lt}({lt} {a}, i1 false)')
        if n == 64:
            lz = self.cast('trunc', 'i64', lz, 'i32')
        zero = self._icmp('eq', a, '0', lt)
        if 'shiftamt' in ins.mods:
            r = self._sel(zero, '-1', lz)
        else:
            r = self._sel(zero, '-1', self._bin('sub', str(n - 1), lz))
        self.put(ins.dst, r, 'b32')
