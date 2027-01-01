"""IR passes."""
from .ir import Block, Term, Kernel


def lower_guards(k: Kernel) -> Kernel:
    """Turn guarded non-branch instructions into explicit guarded regions.

    `@p add ...` becomes   pre: cbr(!p -> cont, fall -> then) ; then: add ; br cont
    Consecutive instructions with the same guard share one region.  After this
    pass the only lane-predicated construct left is Term.cbr.
    """
    out, n = [], 0
    for b in k.blocks:
        cur = Block(label=b.label)
        out.append(cur)
        i = 0
        ins = b.instrs
        while i < len(ins):
            g = ins[i].guard
            if g is None:
                cur.instrs.append(ins[i])
                i += 1
                continue
            j = i
            while j < len(ins) and ins[j].guard == g:
                j += 1
            n += 1
            then = Block(label=f'{b.label}$g{n}')
            cont = Block(label=f'{b.label}$c{n}')
            cur.term = Term('cbr', target=cont.label, fall=then.label, cond=g[0], neg=not g[1])
            for x in ins[i:j]:
                x.guard = None
                then.instrs.append(x)
            then.term = Term('br', target=cont.label)
            out.extend([then, cont])
            cur = cont
            i = j
        cur.term = b.term
    k.blocks = out
    return k
