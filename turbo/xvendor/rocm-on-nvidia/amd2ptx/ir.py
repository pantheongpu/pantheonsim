"""Vendor-neutral kernel IR shared by lifters (AMDGCN -> IR) and emitters (IR -> PTX / AMDGCN).

Model
  * A Kernel has a wave size (32 here; 64 is a different mask width), explicit arguments,
    a fixed LDS size and a list of basic blocks.
  * State is a set of *architectural variables*: s<N> (wave-uniform), v<N> (per-lane),
    vcc / exec / s<N> used as lane MASKS (wave-uniform, one bit per lane), scc (uniform bool).
    Variables are mutable inside the IR (SSA construction is an M1 pass); IR temporaries t<N>
    are single-assignment within a block.
  * Every per-lane op carries guard=True: it takes effect only in lanes whose bit in `exec`
    is set (EXEC is an *explicit* operand of the semantics, not hidden state).
  * A lane predicate (type pred, per-lane) becomes a wave-uniform mask only through the
    explicit `ballot` op; a mask bit becomes a lane predicate through `testbit`.
  * All branches are wave-uniform (they test scc / vcc / exec, which are wave-uniform by
    construction), so a wave never splits: divergence exists only as exec masks.
  * waitcnt / clause / nop are kept as `note` ops: they are scheduling hints a target
    re-derives, never semantics to copy.
"""
from dataclasses import dataclass, field

@dataclass(frozen=True)
class V:                       # architectural variable (32-bit) or temp
    name: str
    @property
    def lane(self): return self.name.startswith('v') and self.name[1:].isdigit()
    @property
    def temp(self): return self.name.startswith('t')
    def __str__(self): return self.name

@dataclass(frozen=True)
class P:                       # 64-bit register pair (lo, hi)
    lo: V
    hi: V
    def __str__(self): return f"{self.lo.name}:{self.hi.name}"

@dataclass(frozen=True)
class K:                       # immediate (32-bit pattern, or 64-bit for 64-bit ops)
    val: int
    def __str__(self): return hex(self.val)

@dataclass
class Op:
    opc: str
    ty: str = 'b32'
    dst: list = field(default_factory=list)
    src: list = field(default_factory=list)
    guard: bool = False
    attrs: dict = field(default_factory=dict)
    src_pc: int = -1
    def __str__(self):
        a = ' '.join(f"{k}={v}" for k, v in self.attrs.items())
        d = ', '.join(map(str, self.dst)); s = ', '.join(map(str, self.src))
        g = ' @exec' if self.guard else ''
        return f"{d + ' = ' if d else ''}{self.opc}.{self.ty} {s}{g} {a}".rstrip()

@dataclass
class Term:                    # terminator
    kind: str                  # br | cbr | ret
    cond: str = ''             # scc0 scc1 vccz vccnz execz execnz  (cbr)
    target: str = ''
    fall: str = ''
    def __str__(self):
        if self.kind == 'br': return f"br {self.target}"
        if self.kind == 'cbr': return f"cbr {self.cond} -> {self.target} else {self.fall}"
        if self.kind == 'tbr': return f"tbr per-thread !{self.cond} -> {self.target} else {self.fall}"
        return "ret"

@dataclass
class Block:
    label: str
    ops: list = field(default_factory=list)
    term: Term = None

@dataclass
class Arg:
    index: int
    offset: int
    size: int
    kind: str                  # global_buffer | by_value

@dataclass
class Kernel:
    name: str
    arch: str
    wave_size: int
    args: list
    lds_bytes: int
    blocks: list
    ftz: bool = False
    notes: list = field(default_factory=list)
    dyn_lds: bool = False
    private_bytes: int = 0
    globals_used: set = field(default_factory=set)

    def dump(self):
        out = [f"kernel {self.name} arch={self.arch} wave={self.wave_size} lds={self.lds_bytes} ftz={self.ftz}"]
        for a in self.args: out.append(f"  arg{a.index} off={a.offset} size={a.size} {a.kind}")
        for b in self.blocks:
            out.append(f" {b.label}:")
            for o in b.ops: out.append(f"    {o}")
            out.append(f"    {b.term}")
        return '\n'.join(out)
