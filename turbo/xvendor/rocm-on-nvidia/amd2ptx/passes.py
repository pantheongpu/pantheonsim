"""IR clean-up passes: mask forwarding, liveness-based dead-code elimination, carry fusion.

The lifter is deliberately naive (every v_cmp/carry ballots into VCC/SGPR, every scalar ALU op writes SCC).
These passes remove what is provably dead *without changing any lane's result*:

  forward_masks  testbit(ballot(p)) -> p inside a block, when exec and p have not changed in between and
                 every consumer is exec-guarded (inactive lanes never read the value).
  dce            backward liveness over the CFG on architectural variables and temporaries; removes ops whose
                 destinations are dead and that have no side effect.  Guarded (per-lane) writes do not kill.
  fuse_carry     add_co + add_co_ci pair -> one 64-bit add.

SSA is not constructed: the variables are architectural and mutable and PTX is non-SSA anyway; liveness gives the
same dead-code result, and ptxas does its own SSA-based optimisation afterwards.
"""
import copy
from .ir import V, P, K, Op, Term, Block

SIDE_EFFECT = {'st.local', 'st.global', 'st.lds', 'bar', 'exec_init', 'note', 'pred_skip', 'warp_sync', 'atom.global', 'atom.lds'}

def _vars(x):
    if isinstance(x, V): return [x.name]
    if isinstance(x, P): return [x.lo.name, x.hi.name]
    return []

def _uses(o: Op):
    u = []
    for s in o.src: u += _vars(s)
    if o.guard or o.opc in ('ballot',): u.append('exec')
    if o.guard:                                   # a guarded write keeps the old value in inactive lanes
        for d in o.dst: u += _vars(d)
    if o.opc in ('scalar_addc',): u.append('scc')
    if o.opc in ('hbin', 'hfma', 'cvt_f2h', 'ibin16'):            # 16-bit results preserve the destination's upper half: read-modify-write
        for d in o.dst: u += _vars(d)
    if o.opc in ('addc',) and False: pass
    return u

def _defs(o: Op):
    d = []
    for x in o.dst: d += _vars(x)
    if o.opc in ('scalar_add', 'scalar_addc'): d.append('scc')
    return d

def _kills(o: Op):
    return [] if o.guard else _defs(o)

def _term_uses(t: Term):
    if t.kind == 'tbr': return [t.cond, 'exec']
    if t.kind != 'cbr': return []
    return {'scc0': ['scc'], 'scc1': ['scc'], 'vccz': ['vcc'], 'vccnz': ['vcc'], 'execz': ['exec'], 'execnz': ['exec']}[t.cond]

def _succs(b, byname):
    t = b.term
    if t.kind == 'br': return [t.target]
    if t.kind in ('cbr', 'tbr'): return [t.target, t.fall]
    return []

def forward_masks(k):
    n = 0
    for b in k.blocks:
        alias = {}          # ballot-destination variable name -> (pred operand, ballot index)
        subst = {}          # testbit temp name -> pred operand
        ops = b.ops
        # find forwardable testbits
        for i, o in enumerate(ops):
            for d in _defs(o):
                for m in [m for m, (p, _) in alias.items() if m == d or d == 'exec' or (isinstance(p, V) and p.name == d)]:
                    alias.pop(m, None)
            if o.opc == 'ballot' and o.dst[0] is not None and isinstance(o.dst[0], V):
                alias[o.dst[0].name] = (o.src[0], i)
            if o.opc == 'testbit' and isinstance(o.src[0], V) and o.src[0].name in alias:
                subst[o.dst[0].name] = alias[o.src[0].name][0]
        if not subst: continue
        # every use of such a temp must be an exec-guarded consumer (addc / sel)
        ok = {}
        for name in subst: ok[name] = True
        for o in ops:
            for s in o.src:
                if isinstance(s, V) and s.name in subst and not (o.guard and o.opc in ('addc', 'sel')):
                    ok[s.name] = False
        for o in ops:
            o.src = [subst[s.name] if isinstance(s, V) and s.name in subst and ok[s.name] else s for s in o.src]
        n += sum(ok.values())
    return n

def dce(k):
    byname = {b.label: b for b in k.blocks}
    live_in = {b.label: set() for b in k.blocks}
    changed = True
    removed = 0
    def block_live_out(b):
        out = set()
        for s in _succs(b, byname): out |= live_in[s]
        return out
    while changed:
        changed = False
        for b in reversed(k.blocks):
            live = block_live_out(b) | set(_term_uses(b.term))
            for o in reversed(b.ops):
                if o.opc not in SIDE_EFFECT and not (set(_defs(o)) & live) and _defs(o):
                    continue
                live -= set(_kills(o)); live |= set(_uses(o))
            if live != live_in[b.label]: live_in[b.label] = live; changed = True
    # now remove.  `shadow` = variables that a *later* guarded write in this block, under the same exec value, overwrites on exactly
    # the lanes an earlier guarded write touches, with no read in between: that earlier write is dead even though the variable is live.
    for b in k.blocks:
        live = block_live_out(b) | set(_term_uses(b.term)); keep = []; shadow = set()
        for o in reversed(b.ops):
            ds = set(_defs(o))
            if o.opc not in SIDE_EFFECT and ds and (not (ds & live) or (o.guard and ds <= shadow)):
                removed += 1; continue
            if any(isinstance(d, V) and d.name == 'exec' for d in o.dst): shadow.clear()
            us = set(_uses(o)) - ({d for d in ds} if o.guard else set())
            live -= set(_kills(o)); live |= set(_uses(o)); keep.append(o)
            shadow -= set(_uses(o))
            if o.guard: shadow |= (ds - set(_uses(o)))
        b.ops = keep[::-1]
    return removed

def fuse_carry(k):
    n = 0
    for b in k.blocks:
        ops = b.ops; i = 0; out = []
        while i < len(ops):
            o = ops[i]
            if (o.opc == 'addc' and len(o.dst) == 2 and len(o.src) == 2 and i + 1 < len(ops)):
                p = ops[i + 1]
                if (p.opc == 'addc' and len(p.src) == 3 and isinstance(p.src[2], V) and p.src[2].name == o.dst[1].name
                        and o.guard and p.guard and len(p.dst) == 1):
                    d1, d2 = o.dst[0], p.dst[0]
                    a1, b1 = o.src; a2, b2 = p.src[0], p.src[1]
                    reads = set(_vars(a2)) | set(_vars(b2))
                    # the pair is only a 64-bit add if the second add does not read the first's result
                    pa = pb = None
                    for (l1, l2), (h1, h2) in (((a1, b1), (a2, b2)), ((a1, b1), (b2, a2)), ((b1, a1), (a2, b2)), ((b1, a1), (b2, a2))):
                        pa, pb = _pair(l1, h1), _pair(l2, h2)               # operand A = (lo1, hi1), operand B = (lo2, hi2): addition is commutative per word
                        if pa is not None and pb is not None: break
                    if pa is not None and pb is not None and d1.name not in reads:
                        out.append(Op('add64', 'u64', [P(d1, d2)], [pa, pb], True, {}, o.src_pc)); i += 2; n += 1; continue
            out.append(o); i += 1
        b.ops = out
    return n

def _pair(lo, hi):
    if isinstance(lo, V) and isinstance(hi, V): return P(lo, hi)
    if isinstance(lo, K) and isinstance(hi, K): return K((hi.val << 32) | lo.val)
    return None

def unguard_if_exec_constant(k):
    """If nothing but exec_init ever writes EXEC, every lane that exists is always active: drop the per-lane guards
    (the guard predicate is constant true), which also lets liveness treat those writes as kills."""
    for b in k.blocks:
        for o in b.ops:
            if o.opc != 'exec_init' and any(isinstance(d, V) and d.name == 'exec' for d in o.dst): return 0
    n = 0
    for b in k.blocks:
        for o in b.ops:
            if o.guard and o.opc != 'ballot': o.guard = False; n += 1
    return n

def _find_counter_loop(b, head_label=None):
    """Recognise the uniform-counter latch in block b (the last block of a loop whose header is head_label, default b itself):
         t = c + STEP ; c = mov t ; scc = cmp.u32 c, LIMIT eq   with  cbr scc0 -> head      (or  cmp ne / cbr scc1)
       STEP is any constant +-2^k.  Returns (c, step, limit, cmp_op_index) or None."""
    head_label = head_label or b.label
    t = b.term
    if t.kind != 'cbr' or t.target != head_label: return None
    want = {'scc0': 'eq', 'scc1': 'ne'}.get(t.cond)
    if want is None: return None
    cmps = [i for i, o in enumerate(b.ops) if o.opc == 'cmp' and o.ty == 'u32' and o.dst and isinstance(o.dst[0], V) and o.dst[0].name == 'scc']
    if len(cmps) != 1: return None
    ci = cmps[0]; cop = b.ops[ci]
    if cop.attrs.get('cmp') != want or not isinstance(cop.src[0], V) or cop.src[0].name[0] != 's': return None
    c = cop.src[0].name; lim = cop.src[1]
    for i, o in enumerate(b.ops):
        if i == ci: continue
        if 'scc' in [v for x in list(o.dst) + list(o.src) for v in _vars(x)] or o.opc in ('scalar_add', 'scalar_addc', 'flag'): return None
    defs = [i for i, o in enumerate(b.ops) if c in [v for x in o.dst for v in _vars(x)]]
    if len(defs) != 1: return None
    mi = defs[0]; mo = b.ops[mi]
    if mo.opc != 'mov' or mo.guard or not isinstance(mo.src[0], V) or not mo.src[0].temp or mi > ci: return None
    tn = mo.src[0].name
    adds = [o for o in b.ops[:mi] if o.opc == 'bin' and o.dst and isinstance(o.dst[0], V) and o.dst[0].name == tn]
    if len(adds) != 1 or adds[0].attrs.get('op') != 'add' or adds[0].guard: return None
    a = adds[0]
    if not (isinstance(a.src[0], V) and a.src[0].name == c and isinstance(a.src[1], K)): return None
    sv = a.src[1].val & 0xffffffff; step = sv - (1 << 32) if sv & 0x80000000 else sv
    if step == 0 or (abs(step) & (abs(step) - 1)): return None
    if isinstance(lim, V) and any(lim.name in [v for x in o.dst for v in _vars(x)] for o in b.ops): return None
    return c, step, lim, ci

def unroll_uniform_loops(k, stats=None):
    """Unroll uniform-counter do-while loops whose body is one block or a contiguous run of blocks (internal ifs allowed, no exits except the latch)."""
    byname = {b.label: b for b in k.blocks}; labels = [b.label for b in k.blocks]
    preds = {b.label: [] for b in k.blocks}
    for b in k.blocks:
        for sname in _succs(b, byname): preds[sname].append(b.label)
    done = set(); plans = []
    for it, tb in enumerate(k.blocks):
        if tb.term.kind != 'cbr' or tb.term.target not in labels: continue
        ih = labels.index(tb.term.target)
        if ih > it: continue
        body = k.blocks[ih:it + 1]; names = {x.label for x in body}
        if names & done: continue
        info = _find_counter_loop(tb, tb.term.target)
        if info is None or sum(len(x.ops) for x in body) > 400: continue
        X = tb.term.fall
        if X in names: continue
        ok = all(all(sn in names for sn in _succs(x, byname)) for x in body[:-1])
        ok = ok and all(p in names for x in body[1:] for p in preds[x.label])         # only the header is entered from outside
        ok = ok and not any(o.opc in ('bar',) for x in body for o in x.ops)         # keep barrier loops as they are
        if not ok: continue
        plans.append((ih, it, info)); done |= names
    n = 0
    for ih, it, info in sorted(plans, reverse=True):
        c, step, lim, ci = info
        body = k.blocks[ih:it + 1]; tb = body[-1]; h = body[0].label
        total = sum(len(x.ops) for x in body)
        U = 8 if total <= 40 else 4 if total <= 200 else 2
        X = tb.term.fall; sh = abs(step).bit_length() - 1
        nt = V("t%d" % (900000 + 5 * (n + len(plans) * 0) + ih))
        def remaining():
            ops = [Op('bin', 'u32', [nt], [lim, V(c)] if step > 0 else [V(c), lim], False, {'op': 'sub'})]
            if sh: ops.append(Op('bin', 'u32', [nt], [nt, K(sh)], False, {'op': 'shr'}))
            return ops
        guard = Block(h); guard.ops = remaining() + [Op('cmp', 'u32', [V('scc')], [nt, K(U)], False, {'cmp': 'ge'})]
        guard.term = Term('cbr', cond='scc1', target=h + "_u0", fall=h + "_o")
        def rename(lab, sfx): return lab + sfx if lab in {x.label for x in body} else lab
        unrolled = []
        for i in range(U):
            for x in body:
                nb = Block(x.label + f"_u{i}"); nb.ops = [copy.deepcopy(o) for j, o in enumerate(x.ops) if not (x is tb and j == ci)]
                if x is tb:
                    if i < U - 1: nb.term = Term('br', target=h + f"_u{i + 1}")
                    else:
                        nb.ops += remaining() + [Op('cmp', 'u32', [V('scc')], [nt, K(U)], False, {'cmp': 'ge'})]
                        nb.term = Term('cbr', cond='scc1', target=h + "_u0", fall=h + "_c")
                else:
                    t = x.term
                    nb.term = Term(t.kind, cond=t.cond, target=rename(t.target, f"_u{i}") if t.target else '', fall=rename(t.fall, f"_u{i}") if t.fall else '')
                unrolled.append(nb)
        chk = Block(h + "_c"); chk.ops = [Op('cmp', 'u32', [V('scc')], [nt, K(0)], False, {'cmp': 'eq'})]
        chk.term = Term('cbr', cond='scc1', target=X, fall=h + "_o")
        orig = []
        for x in body:
            x.label = x.label + "_o"
        for x in body:
            t = x.term
            x.term = Term(t.kind, cond=t.cond, target=(t.target + "_o" if t.target and (t.target in {y.label[:-2] for y in body}) else t.target),
                          fall=(t.fall + "_o" if t.fall and (t.fall in {y.label[:-2] for y in body}) else t.fall))
        k.blocks[ih:it + 1] = [guard] + unrolled + [chk] + body
        n += 1
    if stats is not None: stats['unrolled'] = n
    return n

def _reads(o):
    """Variables an op explicitly reads (source operands), not the implicit keep-old-value read of a guarded destination."""
    r = []
    for x in o.src: r += _vars(x)
    if o.opc == 'scalar_addc': r.append('scc')
    return r

def _slice_forward(ops, start_idx, seeds, end_idx):
    """Indices of ops in (start_idx, end_idx) that transitively read a variable defined by a seed op (forward closure)."""
    dirty = set(); inslice = set(seeds)
    for i in seeds: dirty |= set(_defs(ops[i]))
    for i in range(start_idx, end_idx):
        if i in inslice: continue
        o = ops[i]
        if set(_reads(o)) & dirty:
            inslice.add(i); dirty |= set(_defs(o))
        else:
            dirty -= set(_kills(o))          # a non-slice unconditional redefinition cuts the dependence
    return inslice

def _safe_removal(ops, inslice, final_idx):
    """No op outside the slice may read a variable whose most recent definition is a slice op (other than the final result)."""
    cur = {}                                  # var -> 'slice' | 'other'
    lo = min(inslice)
    for i in range(lo, len(ops)):
        o = ops[i]
        if i not in inslice:
            for v in _reads(o):
                if cur.get(v) == 'slice': return False
        tag = 'slice' if (i in inslice and i != final_idx) else 'other'
        for v in _defs(o): cur[v] = tag
    return True

def _find(ops, rng, pred):
    for j in rng:
        if pred(ops[j]): return j
    return None

_tmp = [0]

def _sqrt_idiom(b):
    """X' = sel(X, X*2^32, X < 2^-96) ; sqrt(X') + one-ulp fixups ; final sel(.., X', class(X', 0x260))  ==>  sqrt.rn(X)"""
    n = 0; ops = b.ops
    changed = True
    while changed:
        changed = False
        for i, o in enumerate(ops):
            if o.opc != 'sel' or len(o.src) != 3 or not isinstance(o.src[1], V) or not isinstance(o.src[2], V): continue
            fc = _find(ops, range(i), lambda q: q.opc == 'fclass' and q.dst[0].name == o.src[2].name and isinstance(q.src[1], K) and q.src[1].val == 0x260)
            if fc is None: continue
            v1 = ops[fc].src[0]
            if not isinstance(v1, V) or v1.name != o.src[1].name: continue
            s1 = _find(ops, range(fc - 1, -1, -1), lambda q: q.opc == 'sel' and q.dst and q.dst[0].name == v1.name)
            if s1 is None: continue
            so = ops[s1]
            if not (isinstance(so.src[0], V) and isinstance(so.src[1], V) and isinstance(so.src[2], V)): continue
            x = so.src[0]
            mulj = _find(ops, range(s1 - 1, -1, -1), lambda q: q.opc == 'bin' and q.attrs.get('op') == 'mul' and q.dst and q.dst[0].name == so.src[1].name
                         and any(isinstance(y, K) and y.val == 0x4f800000 for y in q.src) and any(isinstance(y, V) and y.name == x.name for y in q.src))
            cmpj = _find(ops, range(s1 - 1, -1, -1), lambda q: q.opc == 'cmp' and q.dst and q.dst[0].name == so.src[2].name and q.attrs.get('cmp') == 'gt'
                         and isinstance(q.src[0], K) and q.src[0].val == 0x0f800000)
            sq = _find(ops, range(i - 1, s1, -1), lambda q: q.opc == 'un' and q.attrs.get('op') == 'sqrt' and any(isinstance(y, V) and y.name == v1.name for y in q.src))
            if None in (mulj, cmpj, sq): continue
            seeds = [mulj, cmpj, s1]
            sl = _slice_forward(ops, min(seeds), seeds, i) | set(seeds)
            if any(x.name in _defs(ops[j]) for j in range(min(seeds), s1) if j not in sl): continue     # X unchanged up to the scaling select
            if not _safe_removal(ops, sl | {i}, i): continue
            # the scaling select usually overwrites X's own register: keep a copy of the original X
            _tmp[0] += 1; tx = V("t%d" % (800000 + _tmp[0]))
            ops[i] = Op('un', 'f32', [o.dst[0]], [tx], o.guard, {'op': 'sqrt'}, o.src_pc)
            keep = [y for j, y in enumerate(ops) if j not in sl or j == s1]
            pos = next(j for j, y in enumerate(keep) if y is ops[s1])
            keep[pos] = Op('mov', 'b32', [tx], [x], False, {}, ops[s1].src_pc)
            ops = keep
            b.ops = ops; n += 1; changed = True; break
    return n

def libm_idioms(k, stats=None):
    """Collapse LLVM's correctly-rounded f32/f64 division and f32 sqrt expansions to one PTX op each (div.rn / sqrt.rn).
    Both are IEEE correctly rounded, so the result equals the AMD sequence bit for bit; the dead intermediate chain is removed.
    exp/log/sin/cos expansions are NOT collapsed: their hardware-approximation core (v_exp/v_log/v_sin) has no bit-identical PTX counterpart."""
    ndiv = nsqrt = 0
    for b in k.blocks:
        ops = b.ops
        # ---- division
        again = True
        while again:
            again = False
            for i, o in enumerate(ops):
                if o.opc == 'bin' and o.attrs.get('op') == 'div' and o.ty in ('f32', 'f64'):
                    seeds = [j for j in range(i) if ops[j].attrs.get('idiom') in ('div_scale',)]
                    if not seeds: continue
                    j0 = min(seeds)
                    sl = _slice_forward(ops, j0, seeds, i)
                    srcs_vars = {v for x in o.src for v in _vars(x)}
                    if any(set(_defs(ops[j])) & srcs_vars for j in sl): continue          # den/num must be the original operands
                    sl |= set(seeds)
                    if not _safe_removal(ops, sl | {i}, i): continue
                    b.ops = ops = [x for j, x in enumerate(ops) if j not in sl]
                    ndiv += 1; again = True; break
        nsqrt += _sqrt_idiom(b)
    if stats is not None: stats['div_idioms'] = ndiv; stats['sqrt_idioms'] = nsqrt
    return ndiv + nsqrt

def fuse_sext_shift(k):
    """hi = sar x, 31 ; (lo, hi') = shl.b64 (x, hi), K   ==>  (lo, hi') = shl.b64 (sext32 x), K     (index -> byte offset: one cvt + shl)"""
    n = 0
    for b in k.blocks:
        ops = b.ops
        for i, o in enumerate(ops):
            if o.opc != 'bin' or o.ty != 'b64' or o.attrs.get('op') != 'shl' or not isinstance(o.src[0], P) or not isinstance(o.src[1], K): continue
            x, h = o.src[0].lo, o.src[0].hi
            j = next((j for j in range(i - 1, -1, -1) if h.name in _defs(ops[j])), None)
            if j is None: continue
            q = ops[j]
            if q.opc == 'bin' and q.ty == 's32' and q.attrs.get('op') == 'sar' and isinstance(q.src[0], V) and q.src[0].name == x.name and isinstance(q.src[1], K) and q.src[1].val == 31 and q.guard == o.guard:
                if any(x.name in _defs(ops[m]) for m in range(j + 1, i)): continue
                ops[i] = Op('shl_sext', 'b64', o.dst, [x, o.src[1]], o.guard, {}, o.src_pc); n += 1
    return n

WARP_SYNC_OPS = {'ballot', 'readlane', 'readfirstlane', 'bar'}

def _live_in(k):
    byname = {b.label: b for b in k.blocks}
    live_in = {b.label: set() for b in k.blocks}
    changed = True
    while changed:
        changed = False
        for b in reversed(k.blocks):
            live = set()
            for sn in _succs(b, byname): live |= live_in[sn]
            live |= set(_term_uses(b.term))
            for o in reversed(b.ops):
                if o.opc not in SIDE_EFFECT and not (set(_defs(o)) & live) and _defs(o): continue
                live -= set(_kills(o)); live |= set(_uses(o))
            if live != live_in[b.label]: live_in[b.label] = live; changed = True
    return live_in

def raise_divergent_loops(k):
    """AMD's divergent-loop idiom (exit-mask accumulation):
           body @exec ; vcc = ballot(p) ; sA |= vcc ; exec &= ~sA ; cbr execnz -> body else X       X: exec |= sA
       becomes a per-thread loop `continue = pe && !p`: no vote per iteration, lanes leave individually, the warp reconverges at X."""
    byname = {b.label: b for b in k.blocks}; n = 0
    live = _live_in(k)
    for B in k.blocks:
        t = B.term
        if t.kind != 'cbr' or t.cond != 'execnz' or t.target != B.label: continue
        ops = B.ops
        if not ops or not (isinstance(ops[-1].dst[0] if ops[-1].dst else None, V) and ops[-1].dst[0].name == 'exec' and ops[-1].opc == 'bin' and ops[-1].attrs.get('op') == 'andn'): continue
        an = ops[-1]; sA = an.src[1]
        if not isinstance(sA, V) or an.src[0] != V('exec'): continue
        orj = next((i for i, o in enumerate(ops) if o.opc == 'bin' and o.attrs.get('op') == 'or' and o.dst and o.dst[0] == sA and sA in o.src), None)
        if orj is None: continue
        vcc_src = [x for x in ops[orj].src if x != sA]
        if len(vcc_src) != 1 or vcc_src[0] != V('vcc'): continue
        balj = next((i for i, o in enumerate(ops) if o.opc == 'ballot' and o.dst and o.dst[0] == V('vcc')), None)
        if balj is None: continue
        p = ops[balj].src[0]
        # nothing else in the loop may touch exec, vcc or the accumulator
        other = [o for i, o in enumerate(ops) if i not in (balj, orj, len(ops) - 1)]
        names = {'exec', 'vcc', sA.name}
        if any(names & set(_vars(x)) for o in other for x in list(o.dst) + list(o.src)) or any(o.opc in WARP_SYNC_OPS for o in other): continue
        X = byname[t.fall]
        rst = next((i for i, o in enumerate(X.ops) if o.opc == 'bin' and o.attrs.get('op') == 'or' and o.dst and o.dst[0] == V('exec') and set(o.src) == {V('exec'), sA}), None)
        if rst is None: continue
        if any((names - {'exec'}) & set(_uses(o)) for i, o in enumerate(X.ops) if i != rst): continue
        if 'vcc' in live[X.label] and not any(o.dst and o.dst[0] == V('vcc') for o in X.ops[:rst]): pass
        succ_live = set()
        for sn in _succs(X, byname): succ_live |= live[sn]
        if 'vcc' in succ_live or sA.name in succ_live: continue
        B.ops = [o for i, o in enumerate(ops) if i not in (balj, orj, len(ops) - 1)]
        B.term = Term('tbr', cond=p.name, target=B.label, fall=t.fall)
        del X.ops[rst]
        X.ops.insert(0, Op('warp_sync', 'b32', [], [], False, {}))
        n += 1
    return n

def raise_exec_regions(k):
    """Structured-if raising.  A region entered through `cbr execz -> X else R` after EXEC was narrowed, whose blocks never write or read EXEC
    and contain no warp-wide op, runs per-thread: lanes whose EXEC bit is clear branch straight to X (a divergent PTX branch), so the region
    needs no per-lane guard on any op.  X gets a `warp_sync` so the warp reconverges before the next warp-wide instruction."""
    byname = {b.label: b for b in k.blocks}
    preds = {b.label: [] for b in k.blocks}
    for b in k.blocks:
        for sname in _succs(b, byname): preds[sname].append(b.label)
    n = 0
    for E in list(k.blocks):
        t = E.term
        if t.kind != 'cbr' or t.cond != 'execz': continue
        if not any(isinstance(d, V) and d.name == 'exec' for o in E.ops for d in o.dst): continue
        X, R = t.target, t.fall
        region = []; seen = {X}; work = [R]; ok = True
        while work and ok:
            lab = work.pop()
            if lab in seen: continue
            seen.add(lab); B = byname[lab]; region.append(B)
            for o in B.ops:
                if o.opc in WARP_SYNC_OPS or any(isinstance(d, V) and d.name == 'exec' for d in o.dst) or 'exec' in _reads(o): ok = False
            if B.term.kind == 'cbr' and B.term.cond in ('execz', 'execnz'): ok = False
            for sname in _succs(B, byname): work.append(sname)
        if not ok or not region: continue
        inside = {B.label for B in region} | {E.label}
        if any(p not in inside for B in region for p in preds[B.label]): continue          # region entered only from E
        if byname[R].label != region[0].label: continue
        skip = Op('pred_skip', 'b32', [], [], False, {'target': X})
        region[0].ops.insert(0, skip)
        for B in region:
            for o in B.ops:
                if o.guard and o.opc != 'ballot': o.guard = False
        byname[X].ops.insert(0, Op('warp_sync', 'b32', [], [], False, {}))
        n += 1
    return n

def optimize(k, stats=None, unroll=True):
    import os
    off = set(filter(None, os.environ.get('AMD2PTX_DISABLE', '').split(',')))      # debug: bisect a miscompile by disabling passes by name
    s = {}
    if 'unguard' not in off: s['unguarded'] = unguard_if_exec_constant(k)
    if 'forward' not in off: s['forwarded'] = forward_masks(k)
    s['dce1'] = dce(k)
    if 'idioms' not in off: s['idioms'] = libm_idioms(k)
    s['dce_idioms'] = dce(k)
    if 'sext' not in off: s['sext'] = fuse_sext_shift(k)
    if 'fuse' not in off: s['fused'] = fuse_carry(k)
    s['dce2'] = dce(k)
    if unroll and 'unroll' not in off: s['unrolled'] = unroll_uniform_loops(k)
    if 'divloops' not in off: s['divloops'] = raise_divergent_loops(k)
    if 'raise' not in off: s['raised'] = raise_exec_regions(k)
    s['dce3'] = dce(k)
    if stats is not None: stats.update(s)
    return k
