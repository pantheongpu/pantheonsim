"""PTX subset parser: text -> ir.Module.

Handles what nvcc emits for compute kernels: `.entry` kernels and `.func` device
functions (scalar and byte-array `.param`s, `.ptr .global .align` attributes),
module-scope `.global/.const/.shared` variables (with initializers, `.extern`
dynamic shared), kernel-scope `.reg/.shared/.local/.param` declarations, nested
`{ }` scopes (flattened), labels, `@p`/`@!p` guards, `call`, vector operands.

Anything else raises Unsupported with the line, so gaps are loud.  With
tolerant=True failures are collected in Kernel.issues / Module.issues instead
(used by the coverage tool); the caller must not emit such a module.
"""
import re
import struct
from .ir import (Module, Kernel, Param, Block, Instr, Term, Reg, Imm, Special,
                 Sym, Addr, VecOp, SharedVar, GlobalVar, TYPES)


class Unsupported(Exception):
    pass


_SPECIALS = re.compile(r'^%(tid|ntid|ctaid|nctaid)\.([xyz])$')
_LABEL = re.compile(r'^\s*([$A-Za-z_][\w$]*)\s*:')
_BASETYPES = set(TYPES)
_WARP_SPECIAL = re.compile(r'^%(laneid|warpid|nwarpid|lanemask_(?:eq|le|lt|ge|gt)|smid|nsmid|clock|clock64|globaltimer|globaltimer_lo|globaltimer_hi)$')
_UNSUP_SPECIAL = re.compile(r'^%(gridid|'
                            r'lanemask_\w+|envreg\d+|total_smem_size|dynamic_smem_size|aggr_smem_size|'
                            r'pm\d+|cluster_\w+|is_explicit_cluster)$')


def _strip_comments(t):
    t = re.sub(r'/\*.*?\*/', ' ', t, flags=re.S)
    return re.sub(r'//[^\n]*', '', t)


def _parse_imm(tok):
    tok = tok.strip()
    m = re.fullmatch(r'(-?)0[fF]([0-9a-fA-F]{8})', tok)
    if m:
        v = int(m.group(2), 16)
        if m.group(1):
            v ^= 0x80000000
        return Imm(v, True, 32)
    m = re.fullmatch(r'(-?)0[dD]([0-9a-fA-F]{16})', tok)
    if m:
        v = int(m.group(2), 16)
        if m.group(1):
            v ^= 1 << 63
        return Imm(v, True, 64)
    m = re.fullmatch(r'[-+]?0[xX][0-9a-fA-F]+[Uu]?', tok)
    if m:
        return Imm(int(tok.rstrip('uU'), 16))
    m = re.fullmatch(r'[-+]?0[0-7]+[Uu]?', tok)
    if m:
        return Imm(int(tok.rstrip('uU'), 8))
    m = re.fullmatch(r'[-+]?\d+[Uu]?', tok)
    if m:
        return Imm(int(tok.rstrip('uU'), 10))
    m = re.fullmatch(r'[-+]?(\d+\.\d*|\.\d+)([eE][-+]?\d+)?', tok)
    if m:
        return Imm(struct.unpack('<Q', struct.pack('<d', float(tok)))[0], True, 64)
    return None


def _split_top(s, sep=','):
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch in '[{(':
            depth += 1
        elif ch in ']})':
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return [o.strip() for o in out]


def _operand(tok, line):
    tok = tok.strip()
    if tok.startswith('{') and tok.endswith('}'):
        return VecOp([_operand(t, line) for t in _split_top(tok[1:-1])])
    if tok.startswith('[') and tok.endswith(']'):
        inner = tok[1:-1].strip()
        m = re.fullmatch(r'([%\w$.]+)\s*(?:\+\s*(-?\w+)|(-\d+))?', inner)
        if not m:
            raise Unsupported(f'line {line}: address {tok}')
        base = m.group(1)
        off = m.group(2) or m.group(3)
        off = int(off, 0) if off else 0
        if base.startswith('%'):
            return Addr(Reg(base), off)
        return Addr(Sym(base), off)
    if tok.startswith('!%'):
        return Reg(tok)  # negated predicate source; checked by the consumer
    if tok.startswith('%'):
        m = _SPECIALS.match(tok)
        if m:
            return Special(f'{m.group(1)}.{m.group(2)}')
        if _WARP_SPECIAL.match(tok):
            return Special(tok[1:])
        if _UNSUP_SPECIAL.match(tok):
            raise Unsupported(f'line {line}: special register {tok}')
        return Reg(tok)
    imm = _parse_imm(tok)
    if imm is not None:
        return imm
    return Sym(tok)


def _parse_param(p, line):
    p = p.strip()
    m = re.fullmatch(r'\.param\s+(?:\.align\s+(\d+)\s+)?\.(\w+)\s+(?:\.ptr\s+(?:\.(?:global|const|shared|local)\s+)?'
                     r'(?:\.align\s+\d+\s+)?)?([\w$]+)(?:\[(\d+)\])?', p)
    if not m:
        raise Unsupported(f'line {line}: param {p!r}')
    align, ty, name, arr = m.groups()
    if ty not in _BASETYPES:
        raise Unsupported(f'line {line}: param type .{ty}')
    if arr is not None:
        return Param(name, ty, array=int(arr), align=int(align or 1))
    return Param(name, ty)


def _paren_group(rest):
    depth, i = 0, 0
    while True:
        depth += (rest[i] == '(') - (rest[i] == ')')
        i += 1
        if depth == 0:
            return rest[1:i - 1], rest[i:].strip()


def _parse_header(h, line):
    """Return (kind, name, ret_params, params)."""
    h = h.strip()
    m = re.search(r'\.(entry|func)\b\s*(.*)', h, re.S)
    if not m:
        raise Unsupported(f'line {line}: header {h[:60]!r}')
    kind, rest = m.group(1), m.group(2).strip()
    rets = []
    if kind == 'func' and rest.startswith('('):
        inner, rest = _paren_group(rest)
        rets = [_parse_param(p, line) for p in _split_top(inner)]
    m = re.match(r'([\w$.]+)\s*(.*)', rest, re.S)
    if not m:
        raise Unsupported(f'line {line}: header {h[:60]!r}')
    name, rest = m.group(1), m.group(2).strip()
    params = []
    if rest.startswith('('):
        inner, rest = _paren_group(rest)
        params = [_parse_param(p, line) for p in _split_top(inner)]
    return kind, name, rets, params


def _pack_init(ty, items, line):
    bits = TYPES[ty][1]
    out = b''
    for it in items:
        imm = _parse_imm(it)
        if imm is None or (TYPES[ty][0] == 'f') != imm.is_float_lit:
            raise Unsupported(f'line {line}: initializer element {it!r} for .{ty}')
        out += (imm.value & ((1 << bits) - 1)).to_bytes(bits // 8, 'little')
    return out


def _parse_var(stmt, line):
    m = re.fullmatch(r'((?:\.(?:visible|extern|weak|common|managed)\s+)*)\.(global|const|shared|local)\s+'
                     r'(?:\.align\s+(\d+)\s+)?\.(\w+)\s+([\w$]+)\s*(?:\[(\d*)\])?\s*(?:=\s*(.*))?', stmt.strip(), re.S)
    if not m:
        raise Unsupported(f'line {line}: variable declaration {stmt.strip()[:70]!r}')
    quals, space, align, ty, name, count, init = m.groups()
    if ty not in _BASETYPES:
        raise Unsupported(f'line {line}: variable type .{ty} ({space})')
    eb = TYPES[ty][1] // 8
    extern = '.extern' in (quals or '')
    n = int(count) if count else (0 if count == '' else 1)
    data = None
    if init is not None:
        init = init.strip()
        items = [x for x in re.split(r'[\s,]+', init.strip('{} \n\t')) if x]
        data = _pack_init(ty, items, line)
        data = data + b'\x00' * (n * eb - len(data))
    return GlobalVar(space=space, name=name, size=n * eb, align=int(align or eb), init=data, extern=extern,
                     dynamic=(count == ''))


def _stmt_split(body, base_line):
    """List of ('label'|'stmt'|'scope', text, line). `{`/`}` at statement start are scopes."""
    line = base_line
    buf = body
    out = []
    while True:
        st = buf.lstrip()
        line += buf[:len(buf) - len(st)].count('\n')
        buf = st
        if not buf:
            break
        if buf[0] in '{}':
            out.append(('scope', buf[0], line))
            buf = buf[1:]
            continue
        ml = _LABEL.match(buf)
        if ml:
            out.append(('label', ml.group(1), line))
            buf = buf[ml.end():]
            continue
        j = buf.find(';')
        if j < 0:
            raise Unsupported(f'trailing text without ; : {buf[:40]!r}')
        out.append(('stmt', buf[:j], line))
        line += buf[:j + 1].count('\n')
        buf = buf[j + 1:]
    return out


def _parse_instr(stmt, line):
    stmt = stmt.strip()
    guard = None
    m = re.match(r'@(!?)(%[\w$]+)\s+(.*)', stmt, re.S)
    if m:
        guard = (Reg(m.group(2)), m.group(1) == '!')
        stmt = m.group(3)
    parts = stmt.split(None, 1)
    opfull = parts[0]
    rest = parts[1] if len(parts) > 1 else ''
    segs = opfull.split('.')
    op, sfx = segs[0], segs[1:]
    if op == 'call':
        return _parse_call(sfx, rest, guard, line, stmt)
    tys = [s for s in sfx if s in _BASETYPES]
    ty = tys[-1] if tys else None
    raw = _split_top(rest)
    dst2 = None
    if raw and '|' in raw[0]:      # `d|p` two-destination form (shfl, match.all)
        d1, d2 = raw[0].split('|', 1)
        raw[0], dst2 = d1.strip(), Reg(d2.strip())
    ops = [_operand(o, line) for o in raw]
    return Instr(op=op, mods=sfx, ty=ty, srcs=ops, guard=guard, line=line, text=stmt, dst2=dst2)


def _parse_call(sfx, rest, guard, line, text):
    # call.uni (ret0, ...), name, (arg0, ...);   |   call.uni name, (args);
    rest = rest.strip()
    rets = []
    if rest.startswith('('):
        inner, rest = _paren_group(rest)
        rets = [x.strip() for x in inner.split(',') if x.strip()]
        rest = rest.lstrip(' ,')
    parts = _split_top(rest)
    if not parts:
        raise Unsupported(f'line {line}: call form {text!r}')
    callee = parts[0]
    args = []
    if len(parts) > 1:
        a = parts[1].strip()
        if not (a.startswith('(') and a.endswith(')')):
            raise Unsupported(f'line {line}: call form {text!r}')
        args = [x.strip() for x in a[1:-1].split(',') if x.strip()]
    if len(parts) > 2 or callee.startswith('%'):
        raise Unsupported(f'line {line}: indirect call {text!r}')
    return Instr(op='call', mods=sfx, ty=None, srcs=[Sym(callee), VecOp([Sym(r) for r in rets]),
                                                      VecOp([Sym(a) for a in args])],
                 guard=guard, line=line, text=text)


_NODST = {'st', 'bar', 'barrier', 'bra', 'ret', 'exit', 'membar', 'fence', 'red', 'call', 'prefetch', 'prefetchu',
          'trap', 'brkpt', 'pmevent'}


def parse(text, tolerant=False, only=None):
    """only: names of the entries the caller will translate. A kernel or .func that fails to parse is then recorded in
    Module.failed (name -> reason) instead of raising, so one unsupported kernel does not block the others;
    ptx2gcn.select_kernels raises if a selected kernel (or a .func it calls) is one of them."""
    text = _strip_comments(text)
    mod = Module(kernels=[])
    m = re.search(r'\.target\s+([\w, ]+)', text)
    mod.target = m.group(1).strip() if m else ''
    # these directives carry no ';' terminator
    text = re.sub(r'(?m)^[ \t]*\.(version|target|address_size)\b[^\n]*$', '', text)
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        j, depth = i, 0
        while j < n:
            c = text[j]
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
            elif depth == 0 and c in ';{':
                if c == '{' and text[i:j].rstrip().endswith('='):  # `= { ... }` initializer, not a body
                    d2 = 0
                    while j < n:
                        d2 += (text[j] == '{') - (text[j] == '}')
                        j += 1
                        if d2 == 0:
                            break
                    continue
                break
            j += 1
        head = text[i:j]
        line = text[:i].count('\n') + 1
        if j >= n:
            break
        if text[j] == ';':
            i = j + 1
            _top_directive(mod, head.strip(), line, tolerant)
            continue
        k, d = j + 1, 1
        while d:
            c = text[k]
            d += (c == '{') - (c == '}')
            k += 1
        body = text[j + 1:k - 1]
        i = k
        try:
            kind, name, rets, params = _parse_header(head, line)
            kern = _parse_body(name, params, body, text[:j].count('\n') + 1, tolerant)
            kern.is_func = (kind == 'func')
            kern.rets = rets
            mod.kernels.append(kern)
        except Unsupported as e:
            if only is not None:
                mn = re.search(r'(?:\.entry|\.func)\s+(?:\([^)]*\)\s*)?([$\w]+)', head)
                if mn:
                    mod.failed[mn.group(1)] = str(e)
                    if '.entry' in head[:mn.start(1)]:
                        mod.failed_entries.append(mn.group(1))
                    continue
            if not tolerant:
                raise
            mod.issues.append(f'parse:{e}')
    if not mod.kernels and not tolerant and only is None:
        raise Unsupported('no .entry found')
    return mod


def _top_directive(mod, st, line, tolerant):
    if not st or re.match(r'\.(version|target|address_size|pragma|file|loc)\b', st):
        return
    try:
        if re.match(r'(\.(visible|extern|weak)\s+)*\.func', st):
            return  # prototype only
        if re.match(r'(\.(visible|extern|weak|common|managed)\s+)*\.(global|const|shared|local)\b', st):
            v = _parse_var(st, line)
            if v.space == 'shared':
                mod.shared.append(SharedVar(v.name, v.size, v.align, extern=v.extern, dynamic=v.dynamic))
            else:
                mod.globals.append(v)
            return
        raise Unsupported(f'line {line}: directive {st[:60]!r}')
    except Unsupported as e:
        if not tolerant:
            raise
        mod.issues.append(f'parse:{e}')


def _parse_decl_reg(stmt, regs, line, scopes):
    m = re.fullmatch(r'\.reg\s+(?:\.align\s+\d+\s+)?\.(\w+)\s+(.*)', stmt.strip(), re.S)
    if not m:
        raise Unsupported(f'line {line}: {stmt}')
    ty = m.group(1)
    if ty not in _BASETYPES:
        raise Unsupported(f'line {line}: reg type .{ty}')
    sc = scopes[-1]
    for item in m.group(2).split(','):
        item = item.strip()
        mm = re.fullmatch(r'(%?[\w$]+?)<(\d+)>', item)
        names = [f'{mm.group(1)}{i}' for i in range(int(mm.group(2)))] if mm else [item]
        for nm in names:
            # a declaration in a nested scope gets a unique name so it cannot clobber an outer register
            uniq = nm if len(scopes) == 1 else f'{nm}@s{sc["$id"]}'
            if uniq in regs and regs[uniq] != ty:
                raise Unsupported(f'line {line}: register {nm} redeclared with another type')
            regs[uniq] = ty
            sc[nm] = uniq


def _lookup(name, regs, scopes):
    bang = name.startswith('!')
    base = name[1:] if bang else name
    for sc in reversed(scopes):
        if base in sc:
            return ('!' if bang else '') + sc[base]
    return name


def _fix_regs(o, regs, scopes):
    """Resolve register names through the `{ }` scope stack (inner `.reg` declarations shadow outer ones and get
    unique names); register names without a leading % (legal PTX) were parsed as symbols and are resolved too."""
    if isinstance(o, Reg):
        return Reg(_lookup(o.name, regs, scopes))
    if isinstance(o, Sym):
        n = _lookup(o.name, regs, scopes)
        if n != o.name or n in regs:
            return Reg(n)
        return o
    if isinstance(o, VecOp):
        return VecOp([_fix_regs(x, regs, scopes) for x in o.items])
    if isinstance(o, Addr):
        b = _fix_regs(o.base, regs, scopes)
        return Addr(b, o.offset) if b is not o.base else o
    return o


def _parse_body(name, params, body, base_line, tolerant):
    regs, shared, local, pvars, issues = {}, [], [], {}, []
    scopes = [{}]          # innermost last: declared name -> unique register name
    nscope = 0
    blocks = []
    cur = Block(label=f'{name}$entry')
    blocks.append(cur)

    def new_block(label):
        nonlocal cur
        b = Block(label=label)
        if cur.term is None:
            cur.term = Term('br', target=label)
        blocks.append(b)
        cur = b

    for kind, s, ln in _stmt_split(body, base_line):
        try:
            if kind == 'scope':
                if s == '{':
                    nscope += 1
                    scopes.append({'$id': nscope})
                else:
                    scopes.pop()
                    if not scopes:
                        raise Unsupported(f'line {ln}: unbalanced }}')
                continue
            if kind == 'label':
                new_block(s)
                continue
            st = s.strip()
            if st.startswith('.reg'):
                _parse_decl_reg(st, regs, ln, scopes)
                continue
            if re.match(r'\.(pragma|loc|file|callprototype)\b', st):
                continue
            if st.startswith('.param'):
                p = _parse_param(st, ln)
                pvars[p.name] = p
                continue
            if st.startswith('.shared'):
                v = _parse_var(st, ln)
                shared.append(SharedVar(v.name, v.size, v.align, extern=v.extern, dynamic=v.dynamic))
                continue
            if st.startswith('.local'):
                local.append(_parse_var(st, ln))
                continue
            if st.startswith('.'):
                raise Unsupported(f'line {ln}: directive {st[:50]}')
            ins = _parse_instr(st, ln)
            ins.srcs = [_fix_regs(o, regs, scopes) for o in ins.srcs]
            if ins.dst2 is not None:
                ins.dst2 = _fix_regs(ins.dst2, regs, scopes)
            if ins.guard is not None:
                ins.guard = (_fix_regs(ins.guard[0], regs, scopes), ins.guard[1])
            if ins.op == 'bra':
                tgt = ins.srcs[0]
                if ins.guard is None:
                    cur.term = Term('br', target=tgt.name)
                else:
                    cur.term = Term('cbr', target=tgt.name, fall=None, cond=ins.guard[0], neg=ins.guard[1])
                new_block(f'{name}$after{ln}')
                continue
            if ins.op in ('ret', 'exit'):
                if ins.guard is None:
                    cur.term = Term('ret')
                    new_block(f'{name}$after{ln}')
                else:  # `@p ret;` -> cbr to a fresh ret block
                    rb = f'{name}$ret{ln}'
                    cur.term = Term('cbr', target=rb, fall=None, cond=ins.guard[0], neg=ins.guard[1])
                    new_block(f'{name}$after{ln}')
                    nb = Block(label=rb)
                    nb.term = Term('ret')
                    blocks.append(nb)
                continue
            if ins.op not in _NODST and ins.srcs:
                d = ins.srcs[0]
                if isinstance(d, VecOp):
                    pass  # vector destination (ld .v2/.v4, mov unpack): kept in srcs[0], dst stays None
                elif not isinstance(d, Reg) or '|' in d.name:
                    raise Unsupported(f'line {ln}: destination {d}')
                else:
                    ins.dst = d
                    ins.srcs = ins.srcs[1:]
            cur.instrs.append(ins)
        except Unsupported as e:
            if not tolerant:
                raise
            issues.append(str(e))
            m = re.search(r'line \d+: (.*)', str(e))
            cur.instrs.append(Instr(op='$unparsed', mods=[], ty=None, line=ln, text=m.group(1) if m else str(e)))

    if cur.term is None:
        cur.term = Term('ret')
    for i, b in enumerate(blocks):
        if b.term.kind == 'cbr':
            b.term.fall = blocks[i + 1].label if i + 1 < len(blocks) else None
            if b.term.fall is None:
                raise Unsupported(f'{name}: conditional branch at end of function')
    kept = _prune(blocks, tolerant, issues)
    return Kernel(name=name, params=params, regs=regs, shared=shared, blocks=kept, local=local, pvars=pvars,
                  issues=issues)


def _prune(blocks, tolerant=False, issues=None):
    """Drop blocks unreachable from the entry (e.g. empty after-ret blocks)."""
    by = {b.label: b for b in blocks}
    seen, work = set(), [blocks[0].label]
    while work:
        l = work.pop()
        if l in seen:
            continue
        seen.add(l)
        t = by[l].term
        for x in (t.target, t.fall):
            if x:
                if x not in by:
                    if tolerant:
                        issues.append(f'branch to unknown label {x}')
                        continue
                    raise Unsupported(f'branch to unknown label {x}')
                work.append(x)
    return [b for b in blocks if b.label in seen]
