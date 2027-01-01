"""AMDGCN (gfx10.3 wave32) code object -> IR.  See DESIGN.md."""
import struct, re
from .elfco import CodeObject
from .decode import decode, DecodeError, Opd, Inst, _sdst
from .ir import V, P, K, Op, Term, Block, Arg, Kernel

class LiftError(Exception): pass

M32 = 0xffffffff
def sext32(v): return v - (1 << 32) if v & 0x80000000 else v

# --------------------------------------------------------------------------------------
class Lifter:
    def __init__(self, co: CodeObject, name: str):
        self.co, self.name = co, name
        self.ki = co.kernel(name)
        if co.arch not in ('gfx1030', 'gfx1031'):
            raise LiftError(f"only gfx10.3 wave32 is lifted, got {co.arch}")
        md = self.ki['md']
        if md.get('.wavefront_size', 64) != 32:
            raise LiftError("wave64 kernel: not supported (see DESIGN.md, wave64 section)")
        self.args = md['.args']
        self.ntemp = 0
        self.cur = None; self.cur_pc = -1; self.div_pending = set(); self.kpair = {}; self.kpend = {}; self.pcvals = {}; self.pcpend = {}; self.syms_used = set()
        self._parse_kd()
        text = co.sections['.text']
        self.text_base = text['addr']
        self.code = co.data[text['off']:text['off'] + text['size']]

    # ---- kernel descriptor -------------------------------------------------------------
    def _parse_kd(self):
        rsrc1, rsrc2, props = self.ki['rsrc1'], self.ki['rsrc2'], self.ki['props']
        self.user_sgprs = (rsrc2 >> 1) & 31
        self.tgid = [(rsrc2 >> 7) & 1, (rsrc2 >> 8) & 1, (rsrc2 >> 9) & 1]
        self.tid_comps = (rsrc2 >> 11) & 3
        if (props >> 10) & 1 == 0: raise LiftError("kernel_code_properties: not wavefront size 32")
        # user SGPR layout (AMD docs): private seg buf(4), dispatch ptr(2), queue ptr(2), kernarg ptr(2), ...
        order = [(0, 4, 'private_buf'), (1, 2, 'dispatch_ptr'), (2, 2, 'queue_ptr'), (3, 2, 'kernarg_ptr'),
                 (4, 2, 'dispatch_id'), (5, 2, 'flat_scratch_init'), (6, 1, 'private_size')]
        self.user = {}; i = 0
        for bit, n, nm in order:
            if (props >> bit) & 1: self.user[nm] = i; i += n
        if i != self.user_sgprs: raise LiftError(f"user SGPR count mismatch {i} vs {self.user_sgprs}")
        if 'kernarg_ptr' not in self.user: raise LiftError("no kernarg segment pointer")
        self.kernarg_base = self.user['kernarg_ptr']
        den = (rsrc1 >> 16) & 3
        self.ftz = den != 3      # float_denorm_mode_32: 3 = preserve src+dst denormals
        if (rsrc1 >> 12) & 3 != 0: raise LiftError("non-default f32 rounding mode")

    # ---- helpers -----------------------------------------------------------------------
    def temp(self): self.ntemp += 1; return V(f"t{self.ntemp}")
    def emit(self, opc, ty='b32', dst=(), src=(), guard=False, **attrs):
        op = Op(opc, ty, list(dst), list(src), guard, attrs, self.cur_pc); self.cur.ops.append(op); return op
    def rv(self, o):
        if isinstance(o, V): return o
        k = o.kind
        if k == 's': return V(f"s{o.idx}")
        if k == 'v': return V(f"v{o.idx}")
        if k == 'imm': return K(o.idx)
        if k == 'null': return K(0)
        return V(k)                        # vcc exec m0
    def wv(self, o: Opd):
        if o.kind == 'null': return None
        return self.rv(o)
    def rv64(self, o: Opd):
        if o.kind in ('s', 'v'): return P(V(f"{o.kind}{o.idx}"), V(f"{o.kind}{o.idx + 1}"))
        if o.kind == 'imm': return K(sext32(o.idx) & ((1 << 64) - 1))
        raise LiftError(f"64-bit operand {o}")
    def wv64(self, o: Opd):
        if o.kind in ('s', 'v'): return P(V(f"{o.kind}{o.idx}"), V(f"{o.kind}{o.idx + 1}"))
        if o.kind == 'null': return None
        raise LiftError(f"64-bit destination {o}")
    def set_scc_nz(self, res): self.emit('flag', 'b32', [V('scc')], [res], kind='nz')

    # ---- decode + CFG ------------------------------------------------------------------
    def decode_all(self):
        entry = self.ki['entry'] - self.text_base
        insts = {}; leaders = {entry}; work = [entry]
        while work:
            pc = work.pop()
            while pc not in insts:
                try: I = decode(self.code, pc, self.text_base)
                except DecodeError as e: raise LiftError(f"decode: {e}")
                insts[pc] = I
                n = I.name
                if n == 's_endpgm': break
                if I.enc == 'Sopp' and n.startswith('s_cbranch') or n == 's_branch':
                    off = struct.unpack('<h', struct.pack('<H', I.f['simm16']))[0]
                    tgt = pc + 4 + off * 4
                    leaders.add(tgt); work.append(tgt)
                    if n != 's_branch':
                        leaders.add(pc + 4); work.append(pc + 4)
                    break
                pc += I.size
        return insts, sorted(leaders)

    def lift(self) -> Kernel:
        insts, leaders = self.decode_all()
        self.kin = self.kernarg_pair_dataflow(insts, leaders)
        lab = lambda pc: f"BB{pc:04x}"
        blocks = []
        pro = Block("prologue"); self.cur = pro; self.cur_pc = -1
        self.prologue(); blocks.append(pro)
        lset = set(leaders)
        for L in leaders:
            b = Block(lab(L)); self.cur = b; pc = L; self.kpair = dict(self.kin.get(L, {})); self.kpend = {}
            while True:
                I = insts[pc]; self.cur_pc = I.pc
                t = self.lift_inst(I, pc, lab)
                if t is not None: b.term = t; break
                pc += I.size
                if pc in lset: b.term = Term('br', target=lab(pc)); break
            blocks.append(b)
        pro.term = Term('br', target=lab(self.ki['entry'] - self.text_base))
        args = []
        i = 0
        for a in self.args:
            if a['.value_kind'] in ('global_buffer', 'by_value'):
                args.append(Arg(i, a['.offset'], a['.size'], a['.value_kind'])); i += 1
        kern = Kernel(self.name, self.co.arch, 32, args, self.ki['lds_bytes'], blocks, self.ftz)
        kern.private_bytes = max(self.ki['private_bytes'], self.ki['md'].get('.private_segment_fixed_size', 0))
        kern.dyn_lds = any(a['.value_kind'] == 'hidden_dynamic_lds_size' for a in self.args)
        kern.globals_used = set(self.syms_used)
        return kern

    def sgpr_writes(self, I):
        w = set(); f = I.f; n = I.name
        sd = f.get('sdst')
        if sd is not None and sd.kind == 's':
            w.add(sd.idx)
            if n.endswith('_b64') or n.endswith('_x2'): w.add(sd.idx + 1)
        if I.enc == 'Smem':
            nw = {'dword': 1, 'dwordx2': 2, 'dwordx4': 4, 'dwordx8': 8, 'dwordx16': 16}.get(n.rsplit('_', 1)[-1], 16)
            w |= set(range(f['sdata'], f['sdata'] + nw))
        if I.enc == 'Vop3':
            if n.startswith('v_cmp') or n == 'v_readlane_b32': w.add(f['vdst'] & 0x7f)        # these put an SGPR number in the vdst field
            if '_co_' in n or n.startswith('v_mad_u64') or n.startswith('v_mad_i64') or n.startswith('v_div_scale'): w.add(f['sdst_field'])
        if I.enc == 'Vop1' and n == 'v_readfirstlane_b32': w.add(f['vdst'])           # v_readfirstlane
        return w

    def kernarg_pair_dataflow(self, insts, leaders):
        """Forward dataflow over the CFG: which SGPR pairs hold (kernarg pointer + constant) at the start of each block."""
        kb = self.kernarg_base; lset = sorted(leaders)
        # instructions per block
        blocks = {}
        for i, L in enumerate(lset):
            pcs = []; pc = L
            while pc in insts and (not pcs or pc not in lset[i + 1:i + 2] and pc != (lset[i + 1] if i + 1 < len(lset) else -1)):
                pcs.append(pc); I = insts[pc]
                if I.name == 's_endpgm' or (I.enc == 'Sopp' and I.name.startswith('s_cbranch')) or I.name == 's_branch': break
                pc += I.size
            blocks[L] = pcs
        def succs(L):
            pcs = blocks[L]
            if not pcs: return []
            I = insts[pcs[-1]]
            if I.name == 's_endpgm': return []
            if I.name == 's_branch' or I.name.startswith('s_cbranch'):
                off = struct.unpack('<h', struct.pack('<H', I.f['simm16']))[0]; t = pcs[-1] + 4 + off * 4
                return [t] if I.name == 's_branch' else [t, pcs[-1] + 4]
            return [pcs[-1] + I.size]
        entry = self.ki['entry'] - self.text_base
        state_in = {entry: {kb: 0}}; work = [entry]
        def transfer(L, st):
            st = dict(st); pend = {}
            for pc in blocks[L]: self.kstep(insts[pc], st, pend)
            self._kdrop(st, pend, pend.get('defer', set()))
            return st
        while work:
            L = work.pop()
            if L not in blocks: continue
            out = transfer(L, state_in[L])
            for t in succs(L):
                if t not in state_in: state_in[t] = dict(out); work.append(t)
                else:
                    merged = {k: v for k, v in state_in[t].items() if out.get(k) == v}
                    if merged != state_in[t]: state_in[t] = merged; work.append(t)
        return state_in

    # ---- prologue: initial machine state per the kernel descriptor ----------------------
    def prologue(self):
        self.emit('exec_init', 'mask', [V('exec')])
        comps = ['x', 'y', 'z']
        for c in range(self.tid_comps + 1):
            self.emit('sysval', 'u32', [V(f"v{c}")], name=f"tid.{comps[c]}")
        s = self.user_sgprs
        for c in range(3):
            if self.tgid[c]:
                self.emit('sysval', 'u32', [V(f"s{s}")], name=f"ctaid.{comps[c]}"); s += 1
        self.kernarg_base = self.user['kernarg_ptr']

    # ---- kernarg segment ------------------------------------------------------------------
    HIDDEN32 = {'hidden_block_count_x': 'nctaid.x', 'hidden_block_count_y': 'nctaid.y', 'hidden_block_count_z': 'nctaid.z', 'hidden_dynamic_lds_size': 'dyn_lds_size'}
    HIDDEN16 = {'hidden_group_size_x': 'ntid.x', 'hidden_group_size_y': 'ntid.y', 'hidden_group_size_z': 'ntid.z',
                'hidden_remainder_x': None, 'hidden_remainder_y': None, 'hidden_remainder_z': None,
                'hidden_grid_dims': 'const3'}
    ZERO = ('hidden_global_offset_x', 'hidden_global_offset_y', 'hidden_global_offset_z')

    def kernarg_dword(self, off, dst: V):
        """dst = the 32-bit word of the kernarg segment at byte offset `off`, built from
        explicit parameters, launch-geometry special registers, or constants."""
        assert off % 4 == 0
        pieces = []                          # (value operand, shift)
        explicit_idx = -1
        for a in self.args:
            vk = a['.value_kind']
            if vk in ('global_buffer', 'by_value'): explicit_idx += 1
            lo, sz = a['.offset'], a['.size']
            if lo + sz <= off or lo >= off + 4: continue
            if vk in ('global_buffer', 'by_value'):
                if sz in (4, 8) and (lo == off or (sz == 8 and lo + 4 == off)):
                    t = self.temp()
                    self.emit('param', 'u32', [t], arg=explicit_idx, part=(off - lo) // 4, size=sz)
                    pieces.append((t, 0))
                else:                                   # aggregate / sub-dword by-value argument: read it byte by byte from a .b8 param array
                    for bi in range(max(lo, off), min(lo + sz, off + 4)):
                        t = self.temp(); self.emit('param', 'u32', [t], arg=explicit_idx, mode='byte', byteoff=bi - lo, size=sz)
                        pieces.append((t, 8 * (bi - off)))
            elif vk in self.HIDDEN32:
                t = self.temp(); self.emit('sysval', 'u32', [t], name=self.HIDDEN32[vk]); pieces.append((t, 0))
            elif vk in self.HIDDEN16:
                nm = self.HIDDEN16[vk]
                if nm is None: continue                      # remainder = 0 (uniform work-group size)
                t = self.temp()
                if nm == 'const3': self.emit('mov', 'b32', [t], [K(3)])
                else: self.emit('sysval', 'u32', [t], name=nm)
                pieces.append((t, 8 * (lo - off)))
            elif vk in self.ZERO: continue
            else:
                raise LiftError(f"kernarg field {vk} at +{lo} is not supported by the lifter")
        if not pieces: self.emit('mov', 'b32', [dst], [K(0)]); return
        acc = None
        for t, sh in pieces:
            if sh:
                t2 = self.temp(); self.emit('bin', 'b32', [t2], [t, K(sh)], op='shl'); t = t2
            if acc is None: acc = t
            else:
                t3 = self.temp(); self.emit('bin', 'b32', [t3], [acc, t], op='or'); acc = t3
        self.emit('mov', 'b32', [dst], [acc])

    # ---- per-instruction lifting ----------------------------------------------------------
    def lift_inst(self, I: Inst, pc, lab):
        r = self._lift_inst(I, pc, lab)
        self._track_kernarg_ptr(I)
        return r
    def _track_kernarg_ptr(self, I):
        self.kstep(I, self.kpair, self.kpend)
    def kstep(self, I, st, pend):
        """One instruction of the kernarg-pointer tracker: `st` maps the low SGPR of a pair to its (kernarg pointer + constant) offset;
        compilers form the implicit-argument base with s_add_u32 sX, s4, C ; s_addc_u32 sY, s5, 0 and then s_load through it.
        A scalar load reads its base when it issues but its result lands later, so SGPRs written by s_load invalidate the tracker only
        once a non-SMEM instruction has issued (back-to-back loads may still use the old base)."""
        n, f = I.name, I.f; sd = f.get('sdst')
        defer = pend.setdefault('defer', set())
        if I.enc != 'Smem' and not (I.enc == 'Sopp' and n in ('s_clause', 's_nop')):
            self._kdrop(st, pend, defer); defer.clear()
        if n == 's_add_u32' and f['src0'].kind == 's' and f['src1'].kind == 'imm' and sd is not None and sd.kind == 's':
            off = st.get(f['src0'].idx)
            if off is not None: pend[sd.idx] = off + sext32(f['src1'].idx); return
        if n == 's_addc_u32' and f['src0'].kind == 's' and f['src1'].kind == 'imm' and f['src1'].idx == 0 and sd is not None and sd.kind == 's':
            lo = sd.idx - 1
            if lo in pend and (f['src0'].idx - 1) in st: st[lo] = pend.pop(lo); return
        ws = self.sgpr_writes(I)
        if I.enc == 'Smem': defer |= ws
        else: self._kdrop(st, pend, ws)
    def _kdrop(self, st, pend, ws):
        for w in ws:
            for k in [k for k in list(st) + [k for k in pend if k != 'defer'] if w in (k, k + 1)]: st.pop(k, None); pend.pop(k, None)
    def _lift_inst(self, I: Inst, pc, lab):
        n = I.name
        h = getattr(self, 'h_' + n, None)
        if h is None:
            g = self.generic(I)
            if g is not None: return g[0] if g[0] is not False else None
            raise LiftError(f"unsupported instruction {n} ({I.enc}) at {I.pc:#x}: {[hex(w) for w in I.words]}")
        return h(I, pc, lab)

    # -- SOPP
    def h_s_endpgm(self, I, pc, lab): return Term('ret')
    def h_s_barrier(self, I, pc, lab): self.emit('bar', 'b32'); return None
    def _note(self, I, pc, lab): self.emit('note', 'b32', text=f"{I.name} {I.f.get('simm16', '')}"); return None
    h_s_waitcnt = h_s_clause = h_s_nop = h_s_code_end = h_buffer_gl0_inv = h_s_waitcnt_vscnt = h_s_waitcnt_vmcnt = h_s_waitcnt_lgkmcnt = h_s_denorm_mode = h_s_inst_prefetch = _note
    def _br(cond):
        def h(self, I, pc, lab):
            off = struct.unpack('<h', struct.pack('<H', I.f['simm16']))[0]
            tgt = pc + 4 + off * 4
            if cond == 'always': return Term('br', target=lab(tgt))
            return Term('cbr', cond=cond, target=lab(tgt), fall=lab(pc + 4))
        return h
    h_s_branch = _br('always'); h_s_cbranch_scc0 = _br('scc0'); h_s_cbranch_scc1 = _br('scc1')
    h_s_cbranch_vccz = _br('vccz'); h_s_cbranch_vccnz = _br('vccnz')
    h_s_cbranch_execz = _br('execz'); h_s_cbranch_execnz = _br('execnz')

    # -- SMEM: only kernarg-segment loads
    def _sload(nd):
        def h(self, I, pc, lab):
            f = I.f
            kbase_off = self.kpair.get(f['sbase'])
            if kbase_off is not None: f = dict(f, offset=f['offset'] + kbase_off)
            if kbase_off is None:
                # scalar load through a uniform global pointer: every lane loads the same address
                base = P(V(f"s{f['sbase']}"), V(f"s{f['sbase']+1}"))
                so = f['soffset']; tmps = []
                for i in range(nd):                      # load everything into temporaries first: the destination may overlap the base pair
                    t = self.temp(); tmps.append(t)
                    if so.kind in ('null',) or (so.kind == 'imm' and so.idx == 0):
                        self.emit('ld.global', 'u32', [t], [base], off=f['offset'] + 4 * i, size=4)
                    elif so.kind == 's':
                        self.emit('ld.global', 'u32', [t], [base, self.rv(so)], off=f['offset'] + 4 * i, size=4)
                    else: raise LiftError("s_load soffset form")
                for i, t in enumerate(tmps): self.emit('mov', 'b32', [V(f"s{f['sdata'] + i}")], [t])
                return None
            if f['soffset'].kind not in ('null',) and not (f['soffset'].kind == 'imm' and f['soffset'].idx == 0):
                raise LiftError("s_load with register soffset")
            for i in range(nd):
                self.kernarg_dword(f['offset'] + 4 * i, V(f"s{f['sdata'] + i}"))
            return None
        return h
    h_s_load_dword = _sload(1); h_s_load_dwordx2 = _sload(2); h_s_load_dwordx4 = _sload(4)
    h_s_load_dwordx8 = _sload(8); h_s_load_dwordx16 = _sload(16)

    # -- pc-relative addressing of device globals:  s_getpc_b64 s[a:b] ; s_add_u32 sa, sa, LO ; s_addc_u32 sb, sb, HI   (resolved at link time, no relocations)
    def h_s_getpc_b64(self, I, pc, lab):
        d = I.f['sdst']
        if d.kind != 's': raise LiftError("s_getpc_b64 destination")
        self.pcvals[d.idx] = I.pc + I.size; self.pcpend.pop(d.idx, None)
        return None
    def pc_relative(self, I):
        """Called for s_add_u32 / s_addc_u32 on a pc-holding pair; returns True if handled (an IR op may have been emitted)."""
        n, f = I.name, I.f; sd = f['sdst']
        if sd.kind != 's' or f['src0'].kind != 's': return False
        if n == 's_add_u32' and sd.idx == f['src0'].idx and sd.idx in self.pcvals and f['src1'].kind == 'imm':
            v = self.pcvals[sd.idx]; lit = f['src1'].idx & M32
            tot = (v & M32) + lit
            self.pcpend[sd.idx] = (v, tot & M32, tot >> 32)
            return True
        if n == 's_addc_u32' and sd.idx == f['src0'].idx and (sd.idx - 1) in self.pcpend and f['src1'].kind == 'imm':
            lo = sd.idx - 1; v, lo_val, carry = self.pcpend.pop(lo)
            hi = ((v >> 32) + (f['src1'].idx & M32) + carry) & M32
            addr = (hi << 32) | lo_val
            sym = self.co.data_symbol_at(addr)
            if sym is None: raise LiftError(f"pc-relative address {addr:#x} is not inside a device global")
            name, delta = sym
            self.syms_used.add(name)
            self.emit('symaddr', 'b64', [P(V(f"s{lo}"), V(f"s{lo + 1}"))], [], sym=name, delta=delta)
            self.pcvals.pop(lo, None)
            return True
        return False

    # -- SOP1 / SOP2 / SOPC (uniform)
    def h_s_mov_b32(self, I, pc, lab): self.emit('mov', 'b32', [self.wv(I.f['sdst'])], [self.rv(I.f['src0'])]); return None
    def h_s_mov_b64(self, I, pc, lab): self.emit('mov', 'b64', [self.wv64(I.f['sdst'])], [self.rv64(I.f['src0'])]); return None
    def h_s_and_saveexec_b32(self, I, pc, lab):
        f = I.f
        t = self.temp()
        self.emit('bin', 'b32', [t], [self.rv(f['src0']), V('exec')], op='and')   # read src before sdst is written
        self.emit('mov', 'b32', [self.wv(f['sdst'])], [V('exec')])
        self.emit('mov', 'b32', [V('exec')], [t])
        self.set_scc_nz(V('exec')); return None

    def generic(self, I):
        """Table-driven families.  Returns (None,) when handled (fall through), None if unknown."""
        n, f = I.name, I.f
        # ---- scalar ALU
        S2 = {'s_and_b32': 'and', 's_or_b32': 'or', 's_xor_b32': 'xor', 's_andn2_b32': 'andn', 's_orn2_b32': 'orn',
              's_lshl_b32': 'shl', 's_lshr_b32': 'shr', 's_ashr_i32': 'sar'}
        if n in S2 and I.enc == 'Sop2':
            self.emit('bin', 'b32', [self.wv(f['sdst'])], [self.rv(f['src0']), self.rv(f['src1'])], op=S2[n])
            if f['sdst'].kind != 'null': self.set_scc_nz(self.wv(f['sdst']))
            return (False,)
        S2_64 = {'s_lshl_b64': 'shl', 's_lshr_b64': 'shr', 's_ashr_i64': 'sar', 's_and_b64': 'and', 's_or_b64': 'or', 's_xor_b64': 'xor'}
        if n in S2_64:
            if n in ('s_and_b64', 's_or_b64', 's_xor_b64') and any(o.kind in ('exec', 'vcc') for o in (f['sdst'], f['src0'], f['src1'])):
                raise LiftError("wave64 lane-mask op in a wave32 kernel")
            self.emit('bin', 'b64', [self.wv64(f['sdst'])], [self.rv64(f['src0']), self.rv64(f['src1']) if S2_64[n] in ('and', 'or', 'xor') else self.rv(f['src1'])], op=S2_64[n])
            self.emit('flag', 'b64', [V('scc')], [self.wv64(f['sdst'])], kind='nz')
            return (False,)
        if n in ('s_add_u32', 's_addc_u32') and I.enc == 'Sop2' and self.pc_relative(I): return (False,)
        if n in ('s_add_u32', 's_sub_u32', 's_addc_u32', 's_subb_u32') and I.enc == 'Sop2':
            self.emit('scalar_addc' if ('addc' in n or 'subb' in n) else 'scalar_add', 'u32', [self.wv(f['sdst'])],
                      [self.rv(f['src0']), self.rv(f['src1'])], sub=('sub' in n))
            return (False,)
        if n in ('s_mul_i32',):
            self.emit('bin', 'b32', [self.wv(f['sdst'])], [self.rv(f['src0']), self.rv(f['src1'])], op='mul'); return (False,)
        r = self.scalar_extra(I)
        if r: return (False,)
        if I.enc == 'Sopc' and n.startswith('s_cmp_'):
            _, _, c, ty = n.split('_')
            self.emit('cmp', ty.replace('i32', 's32'), [V('scc')], [self.rv(f['src0']), self.rv(f['src1'])], cmp=CMPS[c])
            return (False,)
        # ---- vector ALU
        if I.enc in ('Vop1', 'Vop2', 'Vop3', 'Vopc', 'Vop3p'):
            r = self.valu(I)
            if r: return (False,)
        # ---- memory
        if I.enc == 'Mubuf' and I.name.startswith(('buffer_load_dword', 'buffer_store_dword')): return self.scratch_mem(I)
        if I.enc == 'Flat' and I.f['seg'] == 1: return self.global_mem(I)
        if I.enc == 'Ds': return self.ds(I)
        return None

    # ---- more scalar ALU ---------------------------------------------------------------
    def bin(self, op, a, b, ty='b32', dst=None):
        t = dst or self.temp(); self.emit('bin', ty, [t], [a, b], op=op); return t
    def scalar_extra(self, I):
        n, f = I.name, I.f
        if I.enc == 'Sopk':
            d = self.wv(f['sdst']); imm = f['simm16']; sx = imm - 0x10000 if imm & 0x8000 else imm
            if n == 's_movk_i32': self.emit('mov', 'b32', [d], [K(sx & M32)]); return True
            if n in ('s_addk_i32',):
                a = self.rv(f['sdst']); t = self.bin('add', a, K(sx & M32)); self._ovf_add(a, K(sx & M32), t); self.emit('mov', 'b32', [d], [t]); return True
            if n == 's_mulk_i32': self.emit('bin', 'b32', [d], [self.rv(f['sdst']), K(sx & M32)], op='mul'); return True
            if n.startswith('s_cmpk_'):
                _, _, c, ty = n.split('_')
                kv = K(sx & M32) if ty == 'i32' else K(imm)
                self.emit('cmp', 's32' if ty == 'i32' else 'u32', [V('scc')], [self.rv(f['sdst']), kv], cmp=CMPS[c]); return True
            return False
        if n in ('s_add_i32', 's_sub_i32'):
            a, b = self.rv(f['src0']), self.rv(f['src1']); sub = n == 's_sub_i32'
            t = self.bin('sub' if sub else 'add', a, b, 'u32')
            if sub:
                x1 = self.bin('xor', a, b); x2 = self.bin('xor', a, t)
            else:
                x1 = self.bin('xor', a, t); x2 = self.bin('xor', b, t)
            x = self.bin('and', x1, x2); self.emit('cmp', 's32', [V('scc')], [x, K(0)], cmp='lt')
            if f['sdst'].kind != 'null': self.emit('mov', 'b32', [self.wv(f['sdst'])], [t])
            return True
        if n == 's_cselect_b32':
            self.emit('sel', 'b32', [self.wv(f['sdst'])], [self.rv(f['src1']), self.rv(f['src0']), V('scc')]); return True
        if n == 's_cselect_b64':
            d = self.wv64(f['sdst']); a, b = f['src0'], f['src1']
            for half, dv in enumerate((d.lo, d.hi)):
                sa = self._half(a, half); sb = self._half(b, half)
                self.emit('sel', 'b32', [dv], [sb, sa, V('scc')])
            return True
        if n in ('s_bitcmp0_b32', 's_bitcmp1_b32'):
            t = self.bin('shr', self.rv(f['src0']), self.rv(f['src1']), 'u32'); t = self.bin('and', t, K(1))
            self.emit('cmp', 'u32', [V('scc')], [t, K(0)], cmp='ne' if n.endswith('1_b32') else 'eq'); return True
        if n in ('s_bfe_i32', 's_bfe_u32'):
            s1 = self.rv(f['src1']); pos = self.bin('and', s1, K(31)); ln = self.bin('shr', s1, K(16), 'u32'); ln = self.bin('and', ln, K(0x7f))
            d = self.wv(f['sdst']); self.emit('bfe', 's32' if n.endswith('i32') else 'u32', [d], [self.rv(f['src0']), pos, ln]); self.set_scc_nz(d); return True
        if n == 's_ff1_i32_b32':
            self.emit('ffs', 'b32', [self.wv(f['sdst'])], [self.rv(f['src0'])]); return True
        if n in ('s_min_i32', 's_max_i32', 's_min_u32', 's_max_u32'):
            ty = 's32' if 'i32' in n else 'u32'; d = self.wv(f['sdst']); a = self.rv(f['src0'])
            self.emit('bin', ty, [d], [a, self.rv(f['src1'])], op='min' if 'min' in n else 'max')
            self.emit('cmp', ty, [V('scc')], [d, a], cmp='eq'); return True
        if n == 's_brev_b32': self.emit('brev', 'b32', [self.wv(f['sdst'])], [self.rv(f['src0'])]); return True
        if n in ('s_mul_hi_u32', 's_mul_hi_i32'):
            self.emit('mulhi', 'u32' if n.endswith('u32') else 's32', [self.wv(f['sdst'])], [self.rv(f['src0']), self.rv(f['src1'])]); return True
        if n == 's_not_b64':
            d = self.wv64(f['sdst']); self.emit('bin', 'b64', [d], [self.rv64(f['src0']), K((1 << 64) - 1)], op='xor'); self.emit('flag', 'b64', [V('scc')], [d], kind='nz'); return True
        if n in ('s_nor_b32', 's_nand_b32', 's_xnor_b32'):
            d = self.wv(f['sdst']); t = self.temp(); op = {'s_nor_b32': 'or', 's_nand_b32': 'and', 's_xnor_b32': 'xor'}[n]
            self.emit('bin', 'b32', [t], [self.rv(f['src0']), self.rv(f['src1'])], op=op); self.emit('bin', 'b32', [d], [t, K(M32)], op='xor'); self.set_scc_nz(d); return True
        if n in ('s_bcnt1_i32_b32', 's_bcnt0_i32_b32'):
            d = self.wv(f['sdst']); a = self.rv(f['src0'])
            if n == 's_bcnt0_i32_b32':
                t = self.temp(); self.emit('bin', 'b32', [t], [a, K(M32)], op='xor'); a = t
            self.emit('popc', 'b32', [d], [a]); self.set_scc_nz(d); return True
        if n == 's_flbit_i32_b32':
            self.emit('clzm1', 'b32', [self.wv(f['sdst'])], [self.rv(f['src0'])]); return True
        if n == 's_abs_i32':
            d = self.wv(f['sdst']); a = self.rv(f['src0']); ng = self.temp()
            self.emit('bin', 'u32', [ng], [K(0), a], op='sub'); self.emit('bin', 's32', [d], [a, ng], op='max'); self.set_scc_nz(d); return True
        if n == 's_not_b32':
            d = self.wv(f['sdst']); self.emit('bin', 'b32', [d], [self.rv(f['src0']), K(M32)], op='xor'); self.set_scc_nz(d); return True
        if n in ('s_or_b32',) : return False
        SV = {'s_andn2_saveexec_b32': 'andn2', 's_or_saveexec_b32': 'or', 's_orn2_saveexec_b32': 'orn2', 's_xor_saveexec_b32': 'xor'}
        if n in SV:
            src = self.rv(f['src0']); t = self.temp()
            op = SV[n]
            if op == 'andn2': ne = self.temp(); self.emit('bin', 'b32', [ne], [V('exec'), K(M32)], op='xor'); self.emit('bin', 'b32', [t], [src, ne], op='and')
            elif op == 'orn2': ne = self.temp(); self.emit('bin', 'b32', [ne], [V('exec'), K(M32)], op='xor'); self.emit('bin', 'b32', [t], [src, ne], op='or')
            else: self.emit('bin', 'b32', [t], [src, V('exec')], op=op)
            self.emit('mov', 'b32', [self.wv(f['sdst'])], [V('exec')])
            self.emit('mov', 'b32', [V('exec')], [t]); self.set_scc_nz(V('exec')); return True
        return False
    def _ovf_add(self, a, b, t):
        x1 = self.bin('xor', a, t); x2 = self.bin('xor', b, t); x = self.bin('and', x1, x2)
        self.emit('cmp', 's32', [V('scc')], [x, K(0)], cmp='lt')
    def _half(self, o, half):
        if o.kind in ('s',): return V(f"s{o.idx + half}")
        if o.kind == 'imm': return K(((sext32(o.idx) & ((1 << 64) - 1)) >> (32 * half)) & M32)
        if o.kind == 'exec': raise LiftError("64-bit exec operand (wave64)")
        raise LiftError(f"64-bit operand {o}")

    # ---- VALU -------------------------------------------------------------------------
    def valu(self, I):
        sd = I.f.get('sdwa') if I.enc in ('Vop1', 'Vop2') else None
        if not sd or sd['dst_sel'] == 6: return self._valu(I)
        # SDWA destination select: run the op into a temporary, then merge it into the destination's byte/word
        vd = I.f['vdst']; tmp = self.temp(); start = len(self.cur.ops)
        I.f['sdwa'] = dict(sd, dst_sel=6)
        try: r = self._valu(I)
        finally: I.f['sdwa'] = sd
        if not r: return r
        for o in self.cur.ops[start:]:
            o.dst = [tmp if (isinstance(d, V) and d.name == f"v{vd}") else d for d in o.dst]
        self.emit('sdwa_dst', 'b32', [V(f"v{vd}")], [tmp], guard=True, sel=sd['dst_sel'], unused=sd['dst_unused'])
        return r
    def _valu(self, I):
        n, f = I.name, I.f
        base = n
        e = I.enc
        if e == 'Vop3':
            sdst_form = n in ('v_add_co_u32', 'v_sub_co_u32', 'v_subrev_co_u32', 'v_add_co_ci_u32', 'v_sub_co_ci_u32',
                              'v_subrev_co_ci_u32', 'v_mad_u64_u32', 'v_mad_i64_i32', 'v_div_scale_f32', 'v_div_scale_f64')   # bits [14:8] hold sdst, not abs/opsel
            fmods_ok = n.endswith('_f32') or n.endswith('_f64') or n == 'v_cndmask_b32'      # neg/abs are float source modifiers
            if f['omod'] or f['clamp'] or (not sdst_form and f['opsel']) or \
               (not fmods_ok and (f['neg'] or (not sdst_form and f['abs']))):
                raise LiftError(f"{n}: VOP3 modifiers (neg/abs/omod/clamp/opsel) not lifted")
        srcs = []
        if e == 'Vop1': srcs = [f['src0']]; dst = Opd('v', f['vdst'])
        elif e == 'Vop2': srcs = [f['src0'], f['src1']]; dst = Opd('v', f['vdst'])
        elif e == 'Vopc': srcs = [f['src0'], f['src1']]; dst = Opd('vcc')
        else: srcs = [f['src0'], f['src1'], f['src2']]; dst = Opd('v', f['vdst'])
        if e == 'Vop3p' and n != 'v_fma_mix_f32' and n not in self.PK16: raise LiftError(f"{n}: packed math not lifted")
        if f.get('sdwa'):
            sd = f['sdwa']
            if sd['dst_sel'] != 6 and e != 'Vopc': raise LiftError(f"{n}: SDWA destination select {sd['dst_sel']} not lifted")
            if sd['clamp'] or any(sd['neg']) or any(sd['abs']): raise LiftError(f"{n}: SDWA neg/abs/clamp not lifted")
            srcs = list(srcs)
            for i in range(min(2, len(srcs))):
                sel = sd['sel'][i]
                if sel != 6:                                   # BYTE_0..3 = 0..3, WORD_0/1 = 4/5, DWORD = 6
                    t = self.temp(); src = self.rv(srcs[i])
                    pos, ln = ({0: (0, 8), 1: (8, 8), 2: (16, 8), 3: (24, 8), 4: (0, 16), 5: (16, 16)})[sel]
                    self.emit('bfe', 's32' if sd['sext'][i] else 'u32', [t], [src, K(pos), K(ln)], guard=True)
                    srcs[i] = t
        if e == 'Vop3' and n.endswith('_f64') and (f['neg'] or f['abs']):
            srcs = list(srcs)
            for i in range(3):
                if (f['abs'] >> i) & 1 or (f['neg'] >> i) & 1:
                    cur = self.rvd(srcs[i])
                    for opn, bit in (('abs', (f['abs'] >> i) & 1), ('neg', (f['neg'] >> i) & 1)):
                        if bit:
                            t = P(self.temp(), self.temp()); self.emit('un', 'f64', [t], [cur], op=opn); cur = t
                    srcs[i] = cur
        elif e == 'Vop3' and (f['neg'] or (f['abs'] and not sdst_form)):
            srcs = list(srcs)
            for i in range(3):
                if (f['abs'] >> i) & 1 or (f['neg'] >> i) & 1:
                    t = self.temp(); cur = self.rv(srcs[i])
                    if (f['abs'] >> i) & 1: self.emit('un', 'f32', [t], [cur], op='abs'); cur = t
                    if (f['neg'] >> i) & 1:
                        t2 = self.temp(); self.emit('un', 'f32', [t2], [cur], op='neg'); cur = t2
                    srcs[i] = cur            # a V temp used directly as an operand
        # compares: v_cmp[x]_<c>_<ty>
        if n.startswith('v_cmp'):
            x = n.startswith('v_cmpx_'); parts = n.split('_'); c, ty = parts[-2], parts[-1]
            if ty == 'f64' and (c in CMPS or c in FCMPS):
                out = _sdst(f['vdst'] & 0x7f) if e == 'Vop3' else Opd('vcc')
                if x: out = Opd('exec')
                p = self.temp(); self.emit('cmp', 'f64', [p], [self.rvd(srcs[0]), self.rvd(srcs[1])], cmp=(FCMPS[c] if c in FCMPS else CMPS[c]))
                self.emit('ballot', 'pred', [self.wv(out)], [p], guard=True); return True
            if c == 'class' and ty == 'f64':
                out = _sdst(f['vdst'] & 0x7f) if e == 'Vop3' else Opd('vcc')
                if x: out = Opd('exec')
                p = self.temp(); self.emit('fclass', 'f64', [p], [self.rvd(srcs[0]), self.rv(srcs[1])])
                self.emit('ballot', 'pred', [self.wv(out)], [p], guard=True); return True
            if c == 'class' and ty == 'f32':
                out = _sdst(f['vdst'] & 0x7f) if e == 'Vop3' else Opd('vcc')
                if x: out = Opd('exec')
                p = self.temp(); self.emit('fclass', 'f32', [p], [self.rv(srcs[0]), self.rv(srcs[1])])
                self.emit('ballot', 'pred', [self.wv(out)], [p], guard=True); return True
            if ty in ('i16', 'u16') and c in CMPS:
                out = _sdst(f['vdst'] & 0x7f) if e == 'Vop3' else Opd('vcc')
                if x: out = Opd('exec')
                def lo16(o):
                    t = self.temp(); self.emit('bfe', 's32' if ty == 'i16' else 'u32', [t], [self.rv(o), K(0), K(16)], guard=True); return t
                p = self.temp(); self.emit('cmp', 's32' if ty == 'i16' else 'u32', [p], [lo16(srcs[0]), lo16(srcs[1])], cmp=CMPS[c])
                self.emit('ballot', 'pred', [self.wv(out)], [p], guard=True); return True
            if ty in ('i64', 'u64') and c in CMPS:
                out = _sdst(f['vdst'] & 0x7f) if e == 'Vop3' else Opd('vcc')
                if x: out = Opd('exec')
                p = self.temp(); self.emit('cmp', 's64' if ty == 'i64' else 'u64', [p], [self.rv64(srcs[0]), self.rv64(srcs[1])], cmp=CMPS[c])
                self.emit('ballot', 'pred', [self.wv(out)], [p], guard=True); return True
            if ty not in ('i32', 'u32', 'f32') or (c not in CMPS and not (ty == 'f32' and c in FCMPS)): raise LiftError(f"unsupported compare {n}")
            if e == 'Vop3':
                if f['src2'].kind != 'imm' or f['src2'].idx != 0: pass
                out = _sdst(f['vdst'] & 0x7f)
            else: out = Opd('exec') if x else Opd('vcc')
            if x and e == 'Vop3': out = Opd('exec')
            ct = {'i32': 's32', 'u32': 'u32', 'f32': 'f32'}[ty]
            p = self.temp()
            self.emit('cmp', ct, [p], [self.rv(srcs[0]), self.rv(srcs[1])], cmp=(FCMPS[c] if ty == 'f32' and c in FCMPS else CMPS[c]))
            self.emit('ballot', 'pred', [self.wv(out)], [p], guard=True)
            return True
        # 64-bit forms
        if n in ('v_lshrrev_b64', 'v_ashrrev_i64'):
            self.emit('bin', 'b64', [P(V(f"v{f['vdst']}"), V(f"v{f['vdst']+1}"))], [self.rv64(srcs[1]), self.rv(srcs[0])], guard=True, op='shr' if n == 'v_lshrrev_b64' else 'sar'); return True
        if n == 'v_lshlrev_b64':
            self.emit('bin', 'b64', [P(V(f"v{f['vdst']}"), V(f"v{f['vdst']+1}"))], [self.rv64(srcs[1]), self.rv(srcs[0])], guard=True, op='shl')
            return True
        if n == 'v_mad_i64_i32':
            sd = _sdst(f['sdst_field'])
            if sd.kind != 'null': raise LiftError("v_mad_i64_i32 with carry-out SGPR not lifted")
            self.emit('mad.wide', 's32', [P(V(f"v{f['vdst']}"), V(f"v{f['vdst']+1}"))], [self.rv(srcs[0]), self.rv(srcs[1]), self.rv64(srcs[2])], guard=True); return True
        if n == 'v_mad_u64_u32':
            sd = _sdst(f['sdst_field'])
            if sd.kind != 'null': raise LiftError("v_mad_u64_u32 with carry-out SGPR not lifted")
            self.emit('mad.wide', 'u32', [P(V(f"v{f['vdst']}"), V(f"v{f['vdst']+1}"))],
                      [self.rv(srcs[0]), self.rv(srcs[1]), self.rv64(srcs[2])], guard=True)
            return True
        if n in ('v_add_co_u32', 'v_sub_co_u32', 'v_add_co_ci_u32', 'v_sub_co_ci_u32', 'v_subrev_co_ci_u32', 'v_subrev_co_u32'):
            ci = 'ci' in n; sub = 'sub' in n; rev = 'subrev' in n
            if e == 'Vop3': sd = _sdst(f['sdst_field']); cin = srcs[2] if ci else None
            else: sd = Opd('vcc'); cin = Opd('vcc') if ci else None
            d = self.rv(dst); cout = self.temp() if sd.kind != 'null' else None
            ops_src = [self.rv(srcs[0]), self.rv(srcs[1])]
            if rev: ops_src = ops_src[::-1]
            if ci:
                cp = self.temp(); self.emit('testbit', 'pred', [cp], [self.rv(cin)])
                ops_src.append(cp)
            self.emit('subb' if sub else 'addc', 'u32', [d] + ([cout] if cout else []), ops_src, guard=True)
            if cout: self.emit('ballot', 'pred', [self.wv(sd)], [cout], guard=True)
            return True
        if n in ('v_cvt_f32_ubyte0', 'v_cvt_f32_u32', 'v_cvt_f32_i32'):
            sty = {'v_cvt_f32_ubyte0': 'u8', 'v_cvt_f32_u32': 'u32', 'v_cvt_f32_i32': 's32'}[n]
            self.emit('cvt', 'f32', [self.rv(dst)], [self.rv(srcs[0])], guard=True, sty=sty); return True
        if n == 'v_cndmask_b32':
            m = Opd('vcc') if e != 'Vop3' else srcs[2]
            p = self.temp(); self.emit('testbit', 'pred', [p], [self.rv(m)])
            self.emit('sel', 'b32', [self.rv(dst)], [self.rv(srcs[0]), self.rv(srcs[1]), p], guard=True); return True
        if self.valu_extra(I, dst, srcs): return True
        # simple 32-bit ALU table: name -> (ir op, type, reversed operands)
        T = {'v_mov_b32': ('mov', 'b32', 0), 'v_add_nc_u32': ('add', 'u32', 0), 'v_sub_nc_u32': ('sub', 'u32', 0),
             'v_subrev_nc_u32': ('sub', 'u32', 1), 'v_mul_lo_u32': ('mul', 'u32', 0),
             'v_and_b32': ('and', 'b32', 0), 'v_or_b32': ('or', 'b32', 0), 'v_xor_b32': ('xor', 'b32', 0),
             'v_lshlrev_b32': ('shl', 'b32', 1), 'v_lshrrev_b32': ('shr', 'u32', 1), 'v_ashrrev_i32': ('sar', 's32', 1),
             'v_add_f32': ('add', 'f32', 0), 'v_sub_f32': ('sub', 'f32', 0), 'v_subrev_f32': ('sub', 'f32', 1),
             'v_mul_f32': ('mul', 'f32', 0),
             'v_min_f32': ('min', 'f32', 0), 'v_max_f32': ('max', 'f32', 0),
             'v_min_i32': ('min', 's32', 0), 'v_max_i32': ('max', 's32', 0), 'v_min_u32': ('min', 'u32', 0), 'v_max_u32': ('max', 'u32', 0)}
        if n in T:
            opn, ty, rev = T[n]
            if opn == 'mov': self.emit('mov', 'b32', [self.rv(dst)], [self.rv(srcs[0])], guard=True); return True
            a, b = self.rv(srcs[0]), self.rv(srcs[1])
            if rev: a, b = b, a
            self.emit('bin', ty, [self.rv(dst)], [a, b], guard=True, op=opn); return True
        if n == 'v_lshl_add_u32':
            t = self.temp()
            self.emit('bin', 'b32', [t], [self.rv(srcs[0]), self.rv(srcs[1])], guard=True, op='shl')
            self.emit('bin', 'u32', [self.rv(dst)], [t, self.rv(srcs[2])], guard=True, op='add'); return True
        if n in ('v_fmac_f32', 'v_fma_f32'):
            if n == 'v_fmac_f32': self.emit('fma', 'f32', [self.rv(dst)], [self.rv(srcs[0]), self.rv(srcs[1]), self.rv(dst)], guard=True)
            else: self.emit('fma', 'f32', [self.rv(dst)], [self.rv(s) for s in srcs], guard=True)
            return True
        return False

    def valu_extra(self, I, dst, srcs):
        n, f = I.name, I.f
        R = self.rv
        d = lambda: self.rv(dst)
        # three-input integer ops
        TERN = {'v_add3_u32': ('add', 'add'), 'v_xor3_b32': ('xor', 'xor'), 'v_or3_b32': ('or', 'or'),
                'v_and_or_b32': ('and', 'or'), 'v_lshl_or_b32': ('shl', 'or'), 'v_add_lshl_u32': ('add', 'shl')}
        if n in TERN:
            o1, o2 = TERN[n]; t = self.temp()
            self.emit('bin', 'b32', [t], [R(srcs[0]), R(srcs[1])], guard=True, op=o1)
            self.emit('bin', 'b32', [d()], [t, R(srcs[2])], guard=True, op=o2); return True
        M3 = {'v_min3_i32': ('min', 's32'), 'v_max3_i32': ('max', 's32'), 'v_min3_u32': ('min', 'u32'), 'v_max3_u32': ('max', 'u32'),
              'v_min3_f32': ('min', 'f32'), 'v_max3_f32': ('max', 'f32')}
        if n in M3:
            o1, ty = M3[n]; t = self.temp()
            self.emit('bin', ty, [t], [R(srcs[0]), R(srcs[1])], guard=True, op=o1)
            self.emit('bin', ty, [d()], [t, R(srcs[2])], guard=True, op=o1); return True
        if n in ('v_med3_i32', 'v_med3_u32'):
            ty = 's32' if n.endswith('i32') else 'u32'; a, b, c = R(srcs[0]), R(srcs[1]), R(srcs[2])
            lo, hi, t1, t2 = self.temp(), self.temp(), self.temp(), self.temp()
            self.emit('bin', ty, [lo], [a, b], guard=True, op='min'); self.emit('bin', ty, [hi], [a, b], guard=True, op='max')
            self.emit('bin', ty, [t1], [lo, c], guard=True, op='max'); self.emit('bin', ty, [d()], [t1, hi], guard=True, op='min'); return True
        if n == 'v_not_b32': self.emit('bin', 'b32', [d()], [R(srcs[0]), K(M32)], guard=True, op='xor'); return True
        if n in ('v_mul_u32_u24', 'v_mul_i32_i24'):
            self.emit('mul24', 'u32' if 'u24' in n else 's32', [d()], [R(srcs[0]), R(srcs[1])], guard=True); return True
        if n in ('v_mad_u32_u24', 'v_mad_i32_i24'):
            t = self.temp(); self.emit('mul24', 'u32' if 'u24' in n else 's32', [t], [R(srcs[0]), R(srcs[1])], guard=True)
            self.emit('bin', 'u32', [d()], [t, R(srcs[2])], guard=True, op='add'); return True
        if n in ('v_bfe_u32', 'v_bfe_i32'):
            pos = self.temp(); ln = self.temp()
            self.emit('bin', 'b32', [pos], [R(srcs[1]), K(31)], guard=True, op='and'); self.emit('bin', 'b32', [ln], [R(srcs[2]), K(31)], guard=True, op='and')
            self.emit('bfe', 'u32' if n.endswith('u32') else 's32', [d()], [R(srcs[0]), pos, ln], guard=True); return True
        if n == 'v_xad_u32':
            t = self.temp(); self.emit('bin', 'b32', [t], [R(srcs[0]), R(srcs[1])], guard=True, op='xor'); self.emit('bin', 'u32', [d()], [t, R(srcs[2])], guard=True, op='add'); return True
        if n in ('v_cvt_f32_ubyte1', 'v_cvt_f32_ubyte2', 'v_cvt_f32_ubyte3'):
            sh = int(n[-1]) * 8; t = self.temp(); self.emit('bin', 'b32', [t], [R(srcs[0]), K(sh)], guard=True, op='shr')
            self.emit('cvt', 'f32', [d()], [t], guard=True, sty='u8'); return True
        if n == 'v_perm_b32':
            if not isinstance(R(srcs[2]), K) or any(((R(srcs[2]).val >> (8 * i)) & 0xff) >= 8 for i in range(4)): raise LiftError("v_perm_b32 with a register or special selector")
            sel = R(srcs[2]).val; nib = sum(((sel >> (8 * i)) & 7) << (4 * i) for i in range(4))
            self.emit('prmt', 'b32', [d()], [R(srcs[1]), R(srcs[0])], guard=True, sel=nib); return True
        if n == 'v_bfi_b32':        # (s0 & s1) | (~s0 & s2)
            t1, t2, t3 = self.temp(), self.temp(), self.temp()
            self.emit('bin', 'b32', [t1], [R(srcs[0]), R(srcs[1])], guard=True, op='and'); self.emit('bin', 'b32', [t2], [R(srcs[0]), K(M32)], guard=True, op='xor')
            self.emit('bin', 'b32', [t3], [t2, R(srcs[2])], guard=True, op='and'); self.emit('bin', 'b32', [d()], [t1, t3], guard=True, op='or'); return True
        if n == 'v_bcnt_u32_b32':
            t = self.temp(); self.emit('popc', 'b32', [t], [R(srcs[0])], guard=True)
            self.emit('bin', 'u32', [d()], [t, R(srcs[1])], guard=True, op='add'); return True
        if n in ('v_mul_hi_u32', 'v_mul_hi_i32'): self.emit('mulhi', 'u32' if n.endswith('u32') else 's32', [d()], [R(srcs[0]), R(srcs[1])], guard=True); return True
        if n == 'v_bfrev_b32': self.emit('brev', 'b32', [d()], [R(srcs[0])], guard=True); return True
        if n in ('v_frexp_mant_f32', 'v_frexp_exp_i32_f32'): self.emit('un', 'f32', [d()], [R(srcs[0])], guard=True, op='frexp_mant' if 'mant' in n else 'frexp_exp'); return True
        if n == 'v_alignbit_b32': self.emit('alignbit', 'b32', [d()], [R(srcs[0]), R(srcs[1]), R(srcs[2])], guard=True); return True
        if n == 'v_ffbh_u32': self.emit('clzm1', 'b32', [d()], [R(srcs[0])], guard=True); return True
        if n == 'v_mbcnt_lo_u32_b32': self.emit('mbcnt', 'b32', [d()], [R(srcs[0]), R(srcs[1])], guard=True); return True
        if n in ('v_fmamk_f32', 'v_fmaak_f32', 'v_madmk_f32', 'v_madak_f32'):
            k = K(f['kimm'])
            a, b = R(srcs[0]), R(srcs[1])
            args = [a, k, b] if n.endswith('mk_f32') else [a, b, k]          # mk: s0*K+s1 ; ak: s0*s1+K
            self.emit('fma' if n.startswith('v_fma') else 'madf', 'f32', [d()], args, guard=True); return True
        if self.f64_ops(I, dst, srcs): return True
        if self.half_ops(I, dst, srcs): return True
        # float unary
        U = {'v_floor_f32': 'floor', 'v_ceil_f32': 'ceil', 'v_trunc_f32': 'trunc', 'v_rndne_f32': 'rndne', 'v_rcp_f32': 'rcp', 'v_rcp_iflag_f32': 'rcp',
             'v_sqrt_f32': 'sqrt', 'v_rsq_f32': 'rsq', 'v_exp_f32': 'exp', 'v_log_f32': 'log', 'v_sin_f32': 'sin', 'v_cos_f32': 'cos',
             'v_fract_f32': 'fract'}
        if n in U: self.emit('un', 'f32', [d()], [R(srcs[0])], guard=True, op=U[n]); return True
        if n in ('v_cvt_i32_f32', 'v_cvt_u32_f32'):
            self.emit('cvtf2i', 's32' if 'i32' in n else 'u32', [d()], [R(srcs[0])], guard=True); return True
        if n == 'v_ldexp_f32': self.emit('ldexp', 'f32', [d()], [R(srcs[0]), R(srcs[1])], guard=True); return True
        # lane ops (uniform results, not exec masked)
        if n == 'v_readlane_b32':
            sd = _sdst(f['vdst']) if I.enc == 'Vop3' else None
            self.emit('readlane', 'b32', [self.wv(sd)], [R(srcs[0]), R(srcs[1])]); return True
        if n == 'v_readfirstlane_b32':
            sd = _sdst(f['vdst']) if I.enc == 'Vop3' else Opd('s', f['vdst'])
            self.emit('readfirstlane', 'b32', [self.wv(sd)], [R(srcs[0])]); return True
        # division idiom: only v_div_fixup carries the result; scale/fmas are consumed by it
        if n == 'v_div_scale_f32':
            # only meaningful as part of LLVM's f32 division expansion, whose result is v_div_fixup(.., den, num) = num/den
            sd = _sdst(f['sdst_field'])
            self.emit('mov', 'b32', [d()], [R(srcs[0])], guard=True, idiom='div_scale')
            if sd.kind != 'null': self.emit('mov', 'b32', [self.wv(sd)], [K(0)], idiom='div_scale')
            self.div_pending.add(('scale', dst.idx)); return True
        if n == 'v_div_fmas_f32':
            self.emit('mov', 'b32', [d()], [R(srcs[2])], guard=True, idiom='div_fmas'); self.div_pending.add(('fmas', dst.idx)); return True
        if n == 'v_div_fixup_f32':
            if ('fmas', srcs[0].idx if srcs[0].kind == 'v' else -1) not in self.div_pending:
                raise LiftError("v_div_fixup_f32 outside the recognised f32 division expansion (div_scale ... div_fmas)")
            self.emit('bin', 'f32', [d()], [R(srcs[2]), R(srcs[1])], guard=True, op='div'); return True
        return False

    F64_CONST = {240: 0x3FE0000000000000, 241: 0xBFE0000000000000, 242: 0x3FF0000000000000, 243: 0xBFF0000000000000, 244: 0x4000000000000000,
                 245: 0xC000000000000000, 246: 0x4010000000000000, 247: 0xC010000000000000, 248: 0x3FC45F306DC9C883}
    def rvd(self, o):
        """64-bit float source: register pair, or a constant (inline float codes are doubles; a 32-bit literal is the high dword)."""
        if isinstance(o, (P, K)): return o
        if o.kind in ('s', 'v'): return self.rv64(o)
        if o.kind == 'imm':
            if o.code in self.F64_CONST: return K(self.F64_CONST[o.code])
            return K(o.idx << 32) if o.code == 255 else K(sext32(o.idx) & ((1 << 64) - 1))
        raise LiftError(f"64-bit float operand {o}")
    def f64_ops(self, I, dst, srcs):
        n, f = I.name, I.f
        if not (n.endswith('_f64') or n.endswith('_f32_f64') or 'f64_' in n): return False
        dP = lambda: self.wv64(dst)
        B = {'v_add_f64': 'add', 'v_mul_f64': 'mul', 'v_min_f64': 'min', 'v_max_f64': 'max'}
        if n in B:
            self.emit('bin', 'f64', [dP()], [self.rvd(srcs[0]), self.rvd(srcs[1])], guard=True, op=B[n]); return True
        if n == 'v_fma_f64': self.emit('fma', 'f64', [dP()], [self.rvd(x) for x in srcs[:3]], guard=True); return True
        if n == 'v_ldexp_f64': self.emit('ldexp64', 'f64', [dP()], [self.rvd(srcs[0]), self.rv(srcs[1])], guard=True); return True
        U = {'v_floor_f64': 'floor', 'v_ceil_f64': 'ceil', 'v_trunc_f64': 'trunc', 'v_rndne_f64': 'rndne', 'v_rcp_f64': 'rcp', 'v_sqrt_f64': 'sqrt', 'v_rsq_f64': 'rsq'}
        if n in U: self.emit('un', 'f64', [dP()], [self.rvd(srcs[0])], guard=True, op=U[n]); return True
        if n == 'v_cvt_f64_f32': self.emit('cvt64', 'f64', [dP()], [self.rv(srcs[0])], guard=True, mode='f2d'); return True
        if n == 'v_cvt_f32_f64': self.emit('cvt64', 'f32', [self.rv(dst)], [self.rvd(srcs[0])], guard=True, mode='d2f'); return True
        if n in ('v_cvt_f64_i32', 'v_cvt_f64_u32'): self.emit('cvt64', 'f64', [dP()], [self.rv(srcs[0])], guard=True, mode='i2d' if n.endswith('i32') else 'u2d'); return True
        if n in ('v_cvt_i32_f64', 'v_cvt_u32_f64'): self.emit('cvt64', 'b32', [self.rv(dst)], [self.rvd(srcs[0])], guard=True, mode='d2i' if 'i32' in n else 'd2u'); return True
        if n in ('v_frexp_mant_f64', 'v_frexp_exp_i32_f64'):
            self.emit('frexp64', 'f64' if 'mant' in n else 'b32', [dP() if 'mant' in n else self.rv(dst)], [self.rvd(srcs[0])], guard=True, mode='mant' if 'mant' in n else 'exp'); return True
        if n == 'v_div_scale_f64':
            sd = _sdst(f['sdst_field'])
            self.emit('mov', 'b64', [dP()], [self.rvd(srcs[0])], guard=True, idiom='div_scale')
            if sd.kind != 'null': self.emit('mov', 'b32', [self.wv(sd)], [K(0)], idiom='div_scale')
            self.div_pending.add(('scale', dst.idx)); return True
        if n == 'v_div_fmas_f64':
            self.emit('mov', 'b64', [dP()], [self.rvd(srcs[2])], guard=True, idiom='div_fmas'); self.div_pending.add(('fmas', dst.idx)); return True
        if n == 'v_div_fixup_f64':
            if ('fmas', srcs[0].idx if srcs[0].kind == 'v' else -1) not in self.div_pending: raise LiftError("v_div_fixup_f64 outside the recognised division expansion")
            self.emit('bin', 'f64', [dP()], [self.rvd(srcs[2]), self.rvd(srcs[1])], guard=True, op='div'); return True
        return False

    HALF_CONST = {0x3f000000: 0x3800, 0xbf000000: 0xb800, 0x3f800000: 0x3c00, 0xbf800000: 0xbc00, 0x40000000: 0x4000, 0xc0000000: 0xc000,
                  0x40800000: 0x4400, 0xc0800000: 0xc400, 0x3e22f983: 0x3118}
    def h16(self, o):
        """A source operand used as a 16-bit float: register (its low half is used) or a constant in f16 encoding."""
        if o.kind == 'imm':
            if o.code in range(240, 249): return K(self.HALF_CONST[o.idx])
            return K(o.idx & 0xffff)
        return self.rv(o)
    PK16 = {'v_pk_add_f16': ('add', 2), 'v_pk_mul_f16': ('mul', 2), 'v_pk_fma_f16': ('fma', 3), 'v_pk_min_f16': ('min', 2), 'v_pk_max_f16': ('max', 2)}
    def h16i(self, o):
        if o.kind == 'imm': return K(o.idx & 0xffff) if o.code == 0 or o.code == 255 else K(sext32(o.idx) & 0xffff)
        return self.rv(o)
    def half_ops(self, I, dst, srcs):
        n, f = I.name, I.f
        H = {'v_add_f16': 'add', 'v_sub_f16': 'sub', 'v_mul_f16': 'mul', 'v_min_f16': 'min', 'v_max_f16': 'max'}
        if I.enc == 'Vop3' and (f['neg'] or f['abs'] or f['omod'] or f['clamp']) and n.endswith('f16'): raise LiftError(f"{n}: modifiers on f16 ops not lifted")
        if n in H:
            self.emit('hbin', 'f16', [self.rv(dst)], [self.h16(srcs[0]), self.h16(srcs[1])], guard=True, op=H[n]); return True
        if n == 'v_subrev_f16':
            self.emit('hbin', 'f16', [self.rv(dst)], [self.h16(srcs[1]), self.h16(srcs[0])], guard=True, op='sub'); return True
        if n == 'v_fmac_f16':
            self.emit('hfma', 'f16', [self.rv(dst)], [self.h16(srcs[0]), self.h16(srcs[1]), self.rv(dst)], guard=True); return True
        if n == 'v_fma_f16':
            self.emit('hfma', 'f16', [self.rv(dst)], [self.h16(s_) for s_ in srcs], guard=True); return True
        if n == 'v_cvt_f16_f32': self.emit('cvt_f2h', 'f16', [self.rv(dst)], [self.rv(srcs[0])], guard=True); return True
        if n == 'v_cvt_f32_f16': self.emit('cvt_h2f', 'f32', [self.rv(dst)], [self.h16(srcs[0])], guard=True); return True
        I16 = {'v_add_nc_u16': 'add', 'v_sub_nc_u16': 'sub', 'v_mul_lo_u16': 'mul', 'v_max_u16': 'maxu', 'v_min_u16': 'minu', 'v_max_i16': 'maxs', 'v_min_i16': 'mins',
               'v_lshlrev_b16': 'shl', 'v_lshrrev_b16': 'shru', 'v_ashrrev_i16': 'shrs'}
        if n in I16:
            if I.enc == 'Vop3' and (f['opsel'] or f['neg'] or f['clamp']): raise LiftError(f"{n}: opsel/clamp on 16-bit integer op not lifted")
            a, b = self.h16i(srcs[0]), self.h16i(srcs[1])
            self.emit('ibin16', 'u16', [self.rv(dst)], [a, b], guard=True, op=I16[n]); return True
        if n in self.PK16:
            op, ns = self.PK16[n]
            if f['clamp']: raise LiftError("pk f16 clamp")
            ops = []
            for i in range(ns):
                o = f['src%d' % i]
                if o.kind not in ('s', 'v'): raise LiftError("packed f16 op with a constant operand")
                ops.append(self.rv(o))
            self.emit('pk16', 'f16', [self.rv(dst)], ops, guard=True, pkop=op, sel=[(f['op_sel'] >> i) & 1 for i in range(ns)],
                      sel_hi=[(f['op_sel_hi'] >> i) & 1 for i in range(ns)], neg=[(f['neg'] >> i) & 1 for i in range(ns)], neg_hi=[(f['neg_hi'] >> i) & 1 for i in range(ns)])
            return True
        if n == 'v_fma_mix_f32':
            if f['clamp']: raise LiftError("fma_mix clamp")
            ops = []
            for i, sname in enumerate(('src0', 'src1', 'src2')):
                o = f[sname]
                if (f['op_sel_hi'] >> i) & 1:
                    ops.append(self.h16(o) if (f['op_sel'] >> i) & 1 == 0 else None)
                    if ops[-1] is None:
                        if o.kind == 'imm': ops[-1] = K((o.idx >> 16) & 0xffff)
                        else: ops[-1] = self.rv(o)
                else: ops.append(self.rv(o))
            self.emit('fma_mix', 'f32', [self.rv(dst)], ops, guard=True, sel_hi=[(f['op_sel_hi'] >> i) & 1 for i in range(3)],
                      sel=[(f['op_sel'] >> i) & 1 for i in range(3)], neg=[(f['neg'] >> i) & 1 for i in range(3)], absv=[(f['neg_hi'] >> i) & 1 for i in range(3)])
            return True
        return False

    # ---- scratch (private) memory: buffer_{load,store}_dword* through the private-segment buffer ----
    def scratch_mem(self, I):
        """Per-lane private memory.  Each PTX thread owns a .local array, so the swizzled wave layout of AMD scratch is irrelevant: the
        address is voffset (offen) + soffset + immediate, in the lane's own array."""
        f, n = I.f, I.name
        if f['idxen']: raise LiftError("scratch access with idxen")
        if self.ki['private_bytes'] == 0 and self.ki['md'].get('.private_segment_fixed_size', 0) == 0: raise LiftError("buffer access without a private segment")
        if f['srsrc'] != 0: raise LiftError("buffer access through a descriptor other than the private-segment buffer")
        cnt = {'dword': 1, 'dwordx2': 2, 'dwordx3': 3, 'dwordx4': 4}.get(n.split('_', 2)[2])
        if cnt is None: raise LiftError(f"{n} not lifted")
        off = [K(f['offset'])]
        base = [self.rv(f['soffset'])] if f['soffset'].kind in ('s', 'imm') else []
        va = [V(f"v{f['vaddr']}")] if f['offen'] else []
        if n.startswith('buffer_load'):
            ts = [self.temp() for _ in range(cnt)]
            for i, t in enumerate(ts): self.emit('ld.local', 'u32', [t], va + base, guard=True, off=f['offset'] + 4 * i, have_v=bool(va), have_s=bool(base))
            for i, t in enumerate(ts): self.emit('mov', 'b32', [V(f"v{f['vdata'] + i}")], [t], guard=True)
        else:
            for i in range(cnt): self.emit('st.local', 'u32', [], va + base + [V(f"v{f['vdata'] + i}")], guard=True, off=f['offset'] + 4 * i, have_v=bool(va), have_s=bool(base))
        return (False,)

    # ---- global memory ----------------------------------------------------------------
    GLOAD = {'global_load_dword': (4, 1, 'u'), 'global_load_dwordx2': (4, 2, 'u'), 'global_load_dwordx4': (4, 4, 'u'),
             'global_load_dwordx3': (4, 3, 'u'), 'global_load_ubyte': (1, 1, 'u'), 'global_load_sbyte': (1, 1, 's'),
             'global_load_ushort': (2, 1, 'u'), 'global_load_sshort': (2, 1, 's')}
    GSTORE = {'global_store_dword': (4, 1), 'global_store_dwordx2': (4, 2), 'global_store_dwordx4': (4, 4), 'global_store_dwordx3': (4, 3),
              'global_store_byte': (1, 1), 'global_store_short': (2, 1)}
    def global_mem(self, I):
        f, n = I.f, I.name
        sad = f['saddr']
        if sad == 0x7d:   base = None
        elif sad < 106:   base = P(V(f"s{sad}"), V(f"s{sad+1}"))
        else: raise LiftError("global saddr %d" % sad)
        # sad==0x7d (null) = "off": 64-bit address in vaddr pair; else vaddr is a 32-bit offset
        va = f['addr']
        src_addr = [base, V(f"v{va}")] if base else [P(V(f"v{va}"), V(f"v{va+1}"))]
        if n in self.GLOAD:
            sz, cnt, sg = self.GLOAD[n]
            dsts = [V(f"v{f['vdst'] + i}") for i in range(cnt)]
            self.emit('ld.global', f"{sg}{sz*8}", dsts, src_addr, guard=True, off=f['offset'], size=sz)
            return (False,)
        AT = {'add': ('add', 'u32'), 'sub': None, 'smin': ('min', 's32'), 'smax': ('max', 's32'), 'umin': ('min', 'u32'), 'umax': ('max', 'u32'),
              'and': ('and', 'b32'), 'or': ('or', 'b32'), 'xor': ('xor', 'b32'), 'swap': ('exch', 'b32'), 'inc': ('inc', 'u32'), 'dec': ('dec', 'u32'),
              'cmpswap': ('cas', 'b32')}
        m = re.fullmatch(r'global_atomic_(\w+)', n)
        m64 = re.fullmatch(r'global_atomic_(\w+)_x2', n)
        if m64 and m64.group(1) in ('add', 'smin', 'smax', 'umin', 'umax', 'and', 'or', 'xor', 'swap', 'cmpswap'):
            aop, _ = AT[m64.group(1)]; aty = {'add': 'u64', 'smin': 's64', 'smax': 's64', 'umin': 'u64', 'umax': 'u64', 'and': 'b64', 'or': 'b64', 'xor': 'b64', 'swap': 'b64', 'cmpswap': 'b64'}[m64.group(1)]
            nd = 4 if aop == 'cas' else 2
            data = [P(V(f"v{f['data']}"), V(f"v{f['data'] + 1}"))] + ([P(V(f"v{f['data'] + 2}"), V(f"v{f['data'] + 3}"))] if aop == 'cas' else [])
            dsts = [P(V(f"v{f['vdst']}"), V(f"v{f['vdst'] + 1}"))] if f['glc'] else []
            self.emit('atom.global', aty, dsts, src_addr + data, guard=True, off=f['offset'], aop=aop, nsrc_addr=len(src_addr), w64=True); return (False,)
        if m and m.group(1) in AT and AT[m.group(1)]:
            aop, aty = AT[m.group(1)]
            ret = f['glc']
            dsts = [V(f"v{f['vdst']}")] if ret else []
            data = [V(f"v{f['data']}")] + ([V(f"v{f['data'] + 1}")] if aop == 'cas' else [])
            self.emit('atom.global', aty, dsts, src_addr + data, guard=True, off=f['offset'], aop=aop, nsrc_addr=len(src_addr)); return (False,)
        if n in ('global_load_short_d16', 'global_load_short_d16_hi', 'global_load_ubyte_d16', 'global_load_ubyte_d16_hi', 'global_load_sbyte_d16', 'global_load_sbyte_d16_hi'):
            t = self.temp(); sz = 2 if 'short' in n else 1
            self.emit('ld.global', 'u16' if sz == 2 else ('s8' if 'sbyte' in n else 'u8'), [t], src_addr, guard=True, off=f['offset'], size=sz)
            self.emit('d16merge', 'b32', [V(f"v{f['vdst']}")], [t], guard=True, hi=n.endswith('_hi'), signed='sbyte' in n); return (False,)
        if n in self.GSTORE:
            sz, cnt = self.GSTORE[n]
            data = [V(f"v{f['data'] + i}") for i in range(cnt)]
            self.emit('st.global', f"u{sz*8}", [], src_addr + data, guard=True, off=f['offset'], size=sz, nsrc_addr=len(src_addr))
            return (False,)
        return None

    # ---- LDS --------------------------------------------------------------------------
    def ds(self, I):
        f, n = I.f, I.name
        if f['gds']: raise LiftError("GDS")
        addr = V(f"v{f['addr']}")
        off16 = f['off0'] | (f['off1'] << 8)
        if n == 'ds_write_b32':
            self.emit('st.lds', 'u32', [], [addr, V(f"v{f['data0']}")], guard=True, off=off16); return (False,)
        if n == 'ds_read_b32':
            self.emit('ld.lds', 'u32', [V(f"v{f['vdst']}")], [addr], guard=True, off=off16); return (False,)
        DA = {'add_u32': ('add', 'u32'), 'min_i32': ('min', 's32'), 'max_i32': ('max', 's32'), 'min_u32': ('min', 'u32'), 'max_u32': ('max', 'u32'),
              'and_b32': ('and', 'b32'), 'or_b32': ('or', 'b32'), 'xor_b32': ('xor', 'b32'), 'wrxchg_b32': ('exch', 'b32'), 'inc_u32': ('inc', 'u32'), 'dec_u32': ('dec', 'u32')}
        core = n[3:].replace('_rtn', '')
        if core in DA:
            aop, aty = DA[core]
            dsts = [V(f"v{f['vdst']}")] if ('_rtn' in n) else []
            self.emit('atom.lds', aty, dsts, [addr, V(f"v{f['data0']}")], guard=True, off=off16, aop=aop); return (False,)
        DM = {'ds_read_b64': 2, 'ds_read_b128': 4, 'ds_write_b64': 2, 'ds_write_b128': 4}
        if n in DM:
            cnt = DM[n]
            if n.startswith('ds_read'):
                ts = [self.temp() for _ in range(cnt)]
                for i, t in enumerate(ts): self.emit('ld.lds', 'u32', [t], [addr], guard=True, off=off16 + 4 * i)
                for i, t in enumerate(ts): self.emit('mov', 'b32', [V(f"v{f['vdst'] + i}")], [t], guard=True)
            else:
                for i in range(cnt): self.emit('st.lds', 'u32', [], [addr, V(f"v{f['data0'] + i}")], guard=True, off=off16 + 4 * i)
            return (False,)
        if n in ('ds_read2_b64', 'ds_read2st64_b64'):
            mul = 512 if 'st64' in n else 8
            ts = [self.temp() for _ in range(4)]
            for j, off in enumerate((f['off0'] * mul, f['off1'] * mul)):
                for i in range(2): self.emit('ld.lds', 'u32', [ts[2 * j + i]], [addr], guard=True, off=off + 4 * i)
            for i, t in enumerate(ts): self.emit('mov', 'b32', [V(f"v{f['vdst'] + i}")], [t], guard=True)
            return (False,)
        if n in ('ds_write2_b64', 'ds_write2st64_b64'):
            mul = 512 if 'st64' in n else 8
            for j, (off, dk) in enumerate(((f['off0'] * mul, 'data0'), (f['off1'] * mul, 'data1'))):
                for i in range(2): self.emit('st.lds', 'u32', [], [addr, V(f"v{f[dk] + i}")], guard=True, off=off + 4 * i)
            return (False,)
        SM = {'ds_read_u8': ('u8', 1), 'ds_read_i8': ('s8', 1), 'ds_read_u16': ('u16', 2), 'ds_read_i16': ('s16', 2)}
        if n in SM:
            self.emit('ld.lds', SM[n][0], [V(f"v{f['vdst']}")], [addr], guard=True, off=off16, sz=SM[n][1]); return (False,)
        if n in ('ds_write_b8', 'ds_write_b16'):
            self.emit('st.lds', 'u8' if n.endswith('b8') else 'u16', [], [addr, V(f"v{f['data0']}")], guard=True, off=off16); return (False,)
        if n == 'ds_add_f32' or n == 'ds_add_rtn_f32':
            self.emit('atom.lds', 'f32', [V(f"v{f['vdst']}")] if 'rtn' in n else [], [addr, V(f"v{f['data0']}")], guard=True, off=off16, aop='add'); return (False,)
        if n in ('ds_read2_b32', 'ds_read2st64_b32'):
            mul = 256 if 'st64' in n else 4
            t0, t1 = self.temp(), self.temp()
            self.emit('ld.lds', 'u32', [t0], [addr], guard=True, off=f['off0'] * mul)
            self.emit('ld.lds', 'u32', [t1], [addr], guard=True, off=f['off1'] * mul)
            self.emit('mov', 'b32', [V(f"v{f['vdst']}")], [t0], guard=True)
            self.emit('mov', 'b32', [V(f"v{f['vdst'] + 1}")], [t1], guard=True)
            return (False,)
        if n in ('ds_write2_b32', 'ds_write2st64_b32'):
            mul = 256 if 'st64' in n else 4
            self.emit('st.lds', 'u32', [], [addr, V(f"v{f['data0']}")], guard=True, off=f['off0'] * mul)
            self.emit('st.lds', 'u32', [], [addr, V(f"v{f['data1']}")], guard=True, off=f['off1'] * mul)
            return (False,)
        return None

FCMPS = {'nlt': 'geu', 'ngt': 'leu', 'nle': 'gtu', 'nge': 'ltu', 'neq': 'neu', 'nlg': 'equ', 'o': 'num', 'u': 'nan'}
CMPS = {'lt': 'lt', 'eq': 'eq', 'le': 'le', 'gt': 'gt', 'ne': 'ne', 'lg': 'ne', 'ge': 'ge'}

def lift_kernel(co_bytes, name):
    co = CodeObject(co_bytes)
    return Lifter(co, name).lift()
