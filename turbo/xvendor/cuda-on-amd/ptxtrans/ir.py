"""Vendor-neutral kernel IR (spike).

Design points (see DESIGN.md):
  * Typed, non-SSA virtual registers (PTX style).  SSA is rebuilt by the emitter
    (alloca + mem2reg for the LLVM emitter; a native emitter would do its own).
  * Explicit control-flow graph of basic blocks; every block ends in one Term.
  * Explicit predication: an Instr may carry a guard (pred reg, negate).  The
    pass `lower_guards` turns guarded non-branch instrs into guarded regions, so
    after lowering only Term.cbr carries a lane predicate.  An EXEC-mask emitter
    maps a cbr to "save exec; v_cmpx; ...; restore exec"; the LLVM emitter leaves
    it to the AMDGPU backend (SIAnnotateControlFlow / si_if / si_else).
  * Operands are Reg / Imm / Special (hardware ids) / Sym (shared symbol) /
    Addr (base + const offset).  Special registers are a *source operand kind*, not
    ordinary registers, so each target maps them to its own ABI.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Union

# PTX base types -> (kind, bits).  kind in {'p','i','f'}; signedness is carried by
# the instruction type string, storage is just bits.
TYPES = {
    'pred': ('p', 1),
    'u8': ('i', 8), 's8': ('i', 8), 'b8': ('i', 8),
    'u16': ('i', 16), 's16': ('i', 16), 'b16': ('i', 16),
    'u32': ('i', 32), 's32': ('i', 32), 'b32': ('i', 32),
    'u64': ('i', 64), 's64': ('i', 64), 'b64': ('i', 64),
    'f32': ('f', 32), 'f64': ('f', 64),
    'f16': ('f', 16), 'bf16': ('f', 16), 'f16x2': ('f', 32), 'bf16x2': ('f', 32),   # packed: two halves in one 32-bit register
}


@dataclass(frozen=True)
class Reg:
    name: str


@dataclass(frozen=True)
class Imm:
    # raw bit pattern (for floats: IEEE bits) plus the literal's own kind
    value: int
    is_float_lit: bool = False
    bits: int = 0  # 32/64 for float literals


@dataclass(frozen=True)
class Special:
    name: str  # 'tid.x', 'ctaid.y', 'ntid.x', 'nctaid.x', ...


@dataclass(frozen=True)
class Sym:
    name: str  # a shared-memory symbol


@dataclass(frozen=True)
class Addr:
    base: Union[Reg, Sym]
    offset: int = 0


@dataclass(frozen=True)
class VecOp:
    items: tuple   # {%a, %b, ...} vector operand (ld/st .v2/.v4, mov.b64 {lo,hi}); also call arg/ret lists

    def __init__(self, items):
        object.__setattr__(self, 'items', tuple(items))


@dataclass
class Instr:
    op: str                 # 'add', 'ld', 'setp', ...
    mods: List[str]         # remaining dotted suffixes, e.g. ['lo', 's32']
    ty: Optional[str]       # primary data type (last type suffix), e.g. 's32'
    dst: Optional[Reg] = None
    srcs: list = field(default_factory=list)
    guard: Optional[tuple] = None   # (Reg, negate)
    line: int = 0
    text: str = ''
    dst2: Optional[Reg] = None      # second destination of the `d|p` form (shfl, match.all, ...)


@dataclass
class Term:
    kind: str                       # 'br' | 'cbr' | 'ret'
    target: Optional[str] = None    # taken label (br / cbr)
    fall: Optional[str] = None      # fallthrough label (cbr)
    cond: Optional[Reg] = None
    neg: bool = False


@dataclass
class Block:
    label: str
    instrs: List[Instr] = field(default_factory=list)
    term: Optional[Term] = None


@dataclass
class SharedVar:
    name: str
    size: int
    align: int
    extern: bool = False
    dynamic: bool = False   # `.extern .shared .b8 x[];` sized by the launch


@dataclass
class GlobalVar:
    space: str              # 'global' | 'const' | 'local'
    name: str
    size: int
    align: int
    init: Optional[bytes] = None
    extern: bool = False
    dynamic: bool = False


@dataclass
class Param:
    name: str
    ty: str
    array: Optional[int] = None   # byte-array param (by-value struct): element count of .ty
    align: int = 1


@dataclass
class Kernel:
    name: str
    params: List[Param]
    regs: dict                      # name -> ptx type string ('f32', 'b32', 'pred', ...)
    shared: List[SharedVar]
    blocks: List[Block]
    local: list = field(default_factory=list)     # GlobalVar(space='local')
    pvars: dict = field(default_factory=dict)     # call-site .param variables: name -> Param
    rets: list = field(default_factory=list)      # .func return params
    is_func: bool = False
    issues: list = field(default_factory=list)    # tolerant-parse diagnostics


@dataclass
class Module:
    kernels: List[Kernel]
    shared: List[SharedVar] = field(default_factory=list)  # module-scope
    target: str = ''
    globals: list = field(default_factory=list)   # GlobalVar (.global/.const)
    issues: list = field(default_factory=list)
    failed: dict = field(default_factory=dict)   # name -> reason, kernels that did not parse (parse(only=...))
    failed_entries: list = field(default_factory=list)   # the subset of `failed` that are .entry kernels
