"""Binary decoder for the RDNA2 (gfx10.3) instruction encodings that the lifter handles.
Instruction *names* come from the generated opnames table; field layouts are the gfx10
encodings (SOP1/SOP2/SOPC/SOPK/SOPP, SMEM, VOP1/2/C/3, DS, FLAT/global, MUBUF)."""
from dataclasses import dataclass, field
import struct
from .opnames_rdna2 import OPNAMES

class DecodeError(Exception): pass

@dataclass(frozen=True)
class Opd:
    """Source/destination operand.  kind: s v vcc exec m0 null imm"""
    kind: str
    idx: int = 0          # register index or immediate value (32-bit pattern)
    code: int = 0         # for inline float constants: the source-operand code (240..248), whose meaning depends on operand width
    def __str__(self):
        if self.kind in ('s', 'v'): return f"{self.kind}{self.idx}"
        if self.kind == 'imm': return hex(self.idx & 0xffffffff)
        return self.kind

def ssrc(code, lit):
    """8/9-bit scalar-or-vector source field -> Opd (lit = literal dword or None)."""
    if code <= 105: return Opd('s', code)
    if code == 106: return Opd('vcc', 0)
    if code == 107: raise DecodeError("vcc_hi (wave64 state) not supported in wave32 lift")
    if code == 124: return Opd('m0')
    if code == 125: return Opd('null')
    if code == 126: return Opd('exec', 0)
    if code == 127: raise DecodeError("exec_hi (wave64 state) not supported in wave32 lift")
    if code == 128: return Opd('imm', 0)
    if 129 <= code <= 192: return Opd('imm', code - 128)
    if 193 <= code <= 208: return Opd('imm', (-(code - 192)) & 0xffffffff)
    f32 = {240: 0x3f000000, 241: 0xbf000000, 242: 0x3f800000, 243: 0xbf800000, 244: 0x40000000,
           245: 0xc0000000, 246: 0x40800000, 247: 0xc0800000, 248: 0x3e22f983}
    if code in f32: return Opd('imm', f32[code], code)
    if code == 255:
        if lit is None: raise DecodeError("literal missing")
        return Opd('imm', lit, 255)         # code 255 marks a 32-bit literal
    if 256 <= code <= 511: return Opd('v', code - 256)
    raise DecodeError("source operand code %d" % code)

@dataclass
class Inst:
    pc: int
    size: int
    words: tuple
    enc: str
    name: str
    f: dict = field(default_factory=dict)
    def __str__(self):
        fs = ' '.join(f"{k}={v}" for k, v in self.f.items())
        return f"{self.pc:#06x}: {self.name} {fs}"

def _sext(v, bits): return v - (1 << bits) if v & (1 << (bits - 1)) else v

def decode(code, pc, base_pc=0):
    """Decode one instruction at byte offset `pc` of `code`.  Returns Inst."""
    w0, = struct.unpack_from('<I', code, pc)
    def lit():
        return struct.unpack_from('<I', code, pc + 4 + extra)[0]
    extra = 0
    def mk(enc, name, size, **f):
        return Inst(pc + base_pc, size, tuple(struct.unpack_from('<%dI' % (size // 4), code, pc)), enc, name, f)
    def nm(enc, seg, op):
        n = OPNAMES.get((enc, seg, op))
        if n is None: raise DecodeError(f"{enc} seg={seg} opcode {op} (word {w0:#010x}) not in RDNA2 table")
        return n
    top9 = w0 >> 23
    if top9 == 0x17D:                                   # SOP1
        op = (w0 >> 8) & 0xff; s0 = w0 & 0xff; need = s0 == 255
        l = struct.unpack_from('<I', code, pc + 4)[0] if need else None
        return mk('Sop1', nm('Sop1', 0, op), 8 if need else 4, sdst=_sdst((w0 >> 16) & 0x7f), src0=ssrc(s0, l))
    if top9 == 0x17E:                                   # SOPC
        op = (w0 >> 16) & 0x7f; s0 = w0 & 0xff; s1 = (w0 >> 8) & 0xff; need = 255 in (s0, s1)
        l = struct.unpack_from('<I', code, pc + 4)[0] if need else None
        return mk('Sopc', nm('Sopc', 0, op), 8 if need else 4, src0=ssrc(s0, l), src1=ssrc(s1, l))
    if top9 == 0x17F:                                   # SOPP
        op = (w0 >> 16) & 0x7f; imm = w0 & 0xffff
        return mk('Sopp', nm('Sopp', 0, op), 4, simm16=imm)
    if (w0 >> 28) == 0xB:                               # SOPK
        op = (w0 >> 23) & 0x1f
        return mk('Sopk', nm('Sopk', 0, op), 4, sdst=_sdst((w0 >> 16) & 0x7f), simm16=w0 & 0xffff)
    if (w0 >> 30) == 0b10:                              # SOP2
        op = (w0 >> 23) & 0x7f; s0 = w0 & 0xff; s1 = (w0 >> 8) & 0xff; need = 255 in (s0, s1)
        l = struct.unpack_from('<I', code, pc + 4)[0] if need else None
        return mk('Sop2', nm('Sop2', 0, op), 8 if need else 4, sdst=_sdst((w0 >> 16) & 0x7f),
                  src0=ssrc(s0, l), src1=ssrc(s1, l))
    if (w0 >> 26) == 0b111101:                          # SMEM
        w1, = struct.unpack_from('<I', code, pc + 4)
        op = (w0 >> 18) & 0xff
        return mk('Smem', nm('Smem', 0, op), 8, sdata=(w0 >> 6) & 0x7f, sbase=(w0 & 0x3f) * 2,
                  offset=_sext(w1 & 0x1fffff, 21), soffset=ssrc(w1 >> 25, None), glc=(w0 >> 16) & 1)
    if (w0 >> 23) == 0x198:                             # VOP3P (packed math, v_fma_mix_*)
        w1, = struct.unpack_from('<I', code, pc + 4)
        op = (w0 >> 16) & 0x7f
        s = [(w1 >> 0) & 0x1ff, (w1 >> 9) & 0x1ff, (w1 >> 18) & 0x1ff]
        need = 255 in s
        l = struct.unpack_from('<I', code, pc + 8)[0] if need else None
        return mk('Vop3p', nm('Vop3p', 0, op), 12 if need else 8, vdst=w0 & 0xff, neg_hi=(w0 >> 8) & 7, op_sel=(w0 >> 11) & 7,
                  op_sel_hi=((w1 >> 27) & 3) | (((w0 >> 14) & 1) << 2), clamp=(w0 >> 15) & 1, neg=(w1 >> 29) & 7,
                  src0=ssrc(s[0], l), src1=ssrc(s[1], l), src2=ssrc(s[2], l))
    if (w0 >> 26) == 0b110101:                          # VOP3 / VOP3A
        w1, = struct.unpack_from('<I', code, pc + 4)
        op = (w0 >> 16) & 0x3ff
        s = [(w1 >> 0) & 0x1ff, (w1 >> 9) & 0x1ff, (w1 >> 18) & 0x1ff]
        need = 255 in s
        l = struct.unpack_from('<I', code, pc + 8)[0] if need else None
        name = nm('Vop3', 0, op)
        return mk('Vop3', name, 12 if need else 8, vdst=w0 & 0xff, sdst_field=(w0 >> 8) & 0x7f,
                  abs=(w0 >> 8) & 7, opsel=(w0 >> 11) & 15, clamp=(w0 >> 15) & 1,
                  src0=ssrc(s[0], l), src1=ssrc(s[1], l), src2=ssrc(s[2], l),
                  omod=(w1 >> 27) & 3, neg=(w1 >> 29) & 7, op=op)
    if (w0 >> 31) == 0:                                 # VOP2 / VOP1 / VOPC (e32)
        hi7 = w0 >> 25
        s0 = w0 & 0x1ff; need = s0 == 255
        l = struct.unpack_from('<I', code, pc + 4)[0] if need else None
        if s0 == 249:                                   # SDWA: next dword selects sub-dword operands
            w1, = struct.unpack_from('<I', code, pc + 4)
            sd = dict(dst_sel=(w1 >> 8) & 7, dst_unused=(w1 >> 11) & 3, clamp=(w1 >> 13) & 1,
                      sel=[(w1 >> 16) & 7, (w1 >> 24) & 7], sext=[(w1 >> 19) & 1, (w1 >> 27) & 1],
                      neg=[(w1 >> 20) & 1, (w1 >> 28) & 1], abs=[(w1 >> 21) & 1, (w1 >> 29) & 1])
            s0opd = Opd('s' if (w1 >> 23) & 1 else 'v', w1 & 0xff)
            if hi7 == 0x3F:
                return mk('Vop1', nm('Vop1', 0, (w0 >> 9) & 0xff), 8, vdst=(w0 >> 17) & 0xff, src0=s0opd, sdwa=sd)
            if hi7 == 0x3E:
                return mk('Vopc', nm('Vopc', 0, (w0 >> 17) & 0xff), 8, src0=s0opd, src1=Opd('v', (w0 >> 9) & 0xff), sdwa=sd)
            return mk('Vop2', nm('Vop2', 0, (w0 >> 25) & 0x3f), 8, vdst=(w0 >> 17) & 0xff, src0=s0opd, src1=Opd('v', (w0 >> 9) & 0xff), sdwa=sd)
        if hi7 == 0x3F:                                 # VOP1
            op = (w0 >> 9) & 0xff
            return mk('Vop1', nm('Vop1', 0, op), 8 if need else 4, vdst=(w0 >> 17) & 0xff, src0=ssrc(s0, l))
        if hi7 == 0x3E:                                 # VOPC
            op = (w0 >> 17) & 0xff
            return mk('Vopc', nm('Vopc', 0, op), 8 if need else 4, src0=ssrc(s0, l), src1=Opd('v', (w0 >> 9) & 0xff))
        op = (w0 >> 25) & 0x3f
        name2 = nm('Vop2', 0, op)
        if name2 in ('v_fmamk_f32', 'v_fmaak_f32', 'v_madmk_f32', 'v_madak_f32', 'v_fmamk_f16', 'v_fmaak_f16', 'v_madmk_f16', 'v_madak_f16'):
            k = struct.unpack_from('<I', code, pc + 4)[0]          # these always carry a trailing literal K
            return mk('Vop2', name2, 8, vdst=(w0 >> 17) & 0xff, src0=ssrc(s0, None) if s0 != 255 else ssrc(s0, k),
                      src1=Opd('v', (w0 >> 9) & 0xff), kimm=k)
        return mk('Vop2', name2, 8 if need else 4, vdst=(w0 >> 17) & 0xff, src0=ssrc(s0, l),
                  src1=Opd('v', (w0 >> 9) & 0xff))
    if (w0 >> 26) == 0b110110:                          # DS
        w1, = struct.unpack_from('<I', code, pc + 4)
        op = (w0 >> 18) & 0xff
        return mk('Ds', nm('Ds', 0, op), 8, off0=w0 & 0xff, off1=(w0 >> 8) & 0xff, gds=(w0 >> 17) & 1,
                  addr=w1 & 0xff, data0=(w1 >> 8) & 0xff, data1=(w1 >> 16) & 0xff, vdst=(w1 >> 24) & 0xff)
    if (w0 >> 26) == 0b110111:                          # FLAT / GLOBAL / SCRATCH
        w1, = struct.unpack_from('<I', code, pc + 4)
        hw = (w0 >> 14) & 3                            # 0 flat, 1 scratch, 2 global
        seg = {0: 0, 1: 2, 2: 1}[hw]
        op = (w0 >> 18) & 0x7f
        return mk('Flat', nm('Flat', seg, op), 8, seg=seg, offset=_sext(w0 & 0xfff, 12), glc=(w0 >> 16) & 1,
                  slc=(w0 >> 17) & 1, dlc=(w0 >> 12) & 1, lds=(w0 >> 13) & 1,
                  addr=w1 & 0xff, data=(w1 >> 8) & 0xff, saddr=(w1 >> 16) & 0x7f, vdst=(w1 >> 24) & 0xff)
    if (w0 >> 26) == 0b111000:                          # MUBUF
        w1, = struct.unpack_from('<I', code, pc + 4)
        op = (w0 >> 18) & 0x7f
        return mk('Mubuf', nm('Mubuf', 0, op), 8, offset=w0 & 0xfff, offen=(w0 >> 12) & 1, idxen=(w0 >> 13) & 1, glc=(w0 >> 14) & 1,
                  vaddr=w1 & 0xff, vdata=(w1 >> 8) & 0xff, srsrc=((w1 >> 16) & 0x1f) * 4, soffset=ssrc(w1 >> 24, None))
    raise DecodeError(f"unknown encoding, word {w0:#010x} at {pc + base_pc:#x}")

def _sdst(code):
    if code <= 105: return Opd('s', code)
    if code == 106: return Opd('vcc', 0)
    if code == 124: return Opd('m0')
    if code == 125: return Opd('null')
    if code == 126: return Opd('exec', 0)
    raise DecodeError("sdst code %d" % code)
