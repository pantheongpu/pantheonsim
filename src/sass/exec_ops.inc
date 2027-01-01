// Instruction semantics for the SASS executor (included into exec.cpp,
// inside its anonymous namespace). What each Instr::f[] field holds is set by
// the op's decoder in decode.cpp.

template <class F>
void each_lane(Mask m, F&& f) {
  while (m) {
    const unsigned l = static_cast<unsigned>(std::countr_zero(m));
    f(l);
    m &= m - 1;
  }
}

uint32_t Runner::ival(Warp& w, const Operand& o, unsigned lane) {
  uint32_t v = read32(w, o, lane);
  if (o.neg) v = 0u - v;
  if (o.bnot) v = ~v;
  return v;
}

// ---- dispatch ------------------------------------------------------------------

// The profiler's instruction classes, by SASS op.
// Whether the executor runs an instruction: what a cubin must hold for the
// runtime to prefer it over the fatbin's PTX (sass::unsupported).
// SR_PM0-SR_PM7 (0x64, 0x66, ... 0x72, each with its high half after it),
// which ptxas reads for %pm0-%pm7 and %pm0_64-%pm7_64.
bool reads_pm_counter(const Instr& ins) {
  return (ins.op == Op::S2R || ins.op == Op::S2UR || ins.op == Op::CS2R) && ins.f[0] >= 0x64 &&
         ins.f[0] <= 0x73;
}

bool executes(const Instr& ins) {
  // The performance-monitor counters are refused, as the PTX path refuses
  // their registers by name: so a fatbin falls back to its PTX, which says so.
  if (reads_pm_counter(ins)) return false;
  switch (ins.op) {
    case Op::HMMA: case Op::IMMA:
      return true;
    case Op::F2FP:
      // A narrow form (merging into C, or unpacking a narrow source) whose
      // format the decoder did not recognise would run as some other one.
      if (ins.f[5] == 1 && ins.f[3] < 10) return false;
      if (ins.f[5] == 4 && ins.f[4] != 0 && ins.f[4] < 10) return false;
      // MERGE_C to f16/bf16 merges Rc above the converted half; only the RZ ptxas always passes is modelled.
      if (ins.f[5] == 2 && !(ins.src.size() > 1 && ins.src[1].kind == Kind::Reg && ins.src[1].reg == kRZ)) return false;
      return true;
    case Op::LDSM: {
      // ldmatrix's forms: 16-bit 8x8, either way; packed 4- or 6-bit 8x16;
      // 8-bit or packed 16x16, transposed. Anything else is not one.
      const unsigned fmt = ins.f[2], shape = ins.f[3];
      if (shape == 0 || shape == 2) return fmt == 0;
      if (shape == 5) return fmt == 1 || fmt == 2;
      if (shape == 9) return fmt != 0;
      return false;
    }
    case Op::TEX: case Op::TLD: case Op::TLD4: case Op::TXD: {
      const Word& w = ins.w;
      const bool bw = ins.sm >= 100;   // Blackwell moves the LOD's low bit to 59
      const unsigned lod = ins.op == Op::TLD4 || ins.op == Op::TXD ? 0
                           : bw               ? static_cast<unsigned>(w.field(59, 1) | (w.field(87, 2) << 1))
                                              : static_cast<unsigned>(w.field(87, 3));
      if (lod == 4 || lod == 5 || (ins.op == Op::TEX && lod == 2)) return false;   // LOD clamps, bias
      return ins.f[3] != 2;   // per-texel offsets (PTP) are not run; AOFFI and DC are
    }
    case Op::BMSK: case Op::BREV: case Op::CS2R: case Op::FLO: case Op::IABS: case Op::IADD3: case Op::IDP:
    case Op::IMAD: case Op::IMNMX: case Op::ISETP: case Op::LEA: case Op::LOP3: case Op::MOV: case Op::P2R:
    case Op::PLOP3: case Op::POPC: case Op::PRMT: case Op::R2P: case Op::S2R: case Op::S2UR:
    case Op::SEL: case Op::SGXT: case Op::SHF: case Op::UFLO: case Op::UIADD3: case Op::UIMAD: case Op::UISETP:
    case Op::ULDC: case Op::ULEA: case Op::ULOP3: case Op::UMOV: case Op::UPLOP3: case Op::UPOPC: case Op::UPRMT:
    case Op::USEL: case Op::USHF: case Op::VABSDIFF: case Op::VABSDIFF4: case Op::VIADD: case Op::VIMNMX: case Op::VIADDMNMX:
    case Op::VIMNMX3: case Op::IADD: case Op::UP2UR: case Op::ELECT: case Op::USETMAXREG: case Op::WARPGROUP:
    case Op::FMNMX3: case Op::STSM: case Op::RPCMOV: case Op::HGMMA: case Op::IGMMA: case Op::BGMMA: case Op::QGMMA:
      return true;
    case Op::FFMA2: case Op::FMUL2: case Op::FADD2:
      return !ins.f[4];   // all but the forms whose meaning is unknown (decode.cpp, dec_f32x2)
    case Op::UTMALDG:
      return !ins.f[6];   // not im2col::w or ::w::128, which the PTX engine does not run either
    case Op::SYNCS: case Op::ARRIVES: case Op::UTMASTG: case Op::UTMAREDG: case Op::UBLKCP:
    case Op::UBLKRED: case Op::LDTM: case Op::STTM: case Op::UTCMMA: case Op::UTCBAR: case Op::UTCCP:
    case Op::UTCSHIFT: case Op::UTCATOMSWS: case Op::STAS: case Op::REDAS: case Op::UGETNEXTWORKID:
    case Op::DADD: case Op::DFMA: case Op::DMUL: case Op::DSETP: case Op::F2F: case Op::F2I:
    case Op::FADD: case Op::FCHK: case Op::FFMA: case Op::FMNMX: case Op::FMUL: case Op::FRND: case Op::FSEL: case Op::FSWZADD:
    case Op::FSET: case Op::FSETP: case Op::HADD2: case Op::HFMA2: case Op::HMUL2: case Op::HSET2: case Op::HSETP2: case Op::HMNMX2:
    case Op::VHMNMX:
    case Op::I2F: case Op::I2FP: case Op::I2I: case Op::I2IP: case Op::MUFU:
    case Op::ATOM: case Op::ATOMG: case Op::ATOMS: case Op::LD: case Op::LDC: case Op::LDG: case Op::LDGDEPBAR:
    case Op::LDGSTS: case Op::LDL: case Op::LDS: case Op::RED: case Op::ST: case Op::STG:
    case Op::STL: case Op::STS:
    case Op::MATCH: case Op::REDUX: case Op::SHFL: case Op::VOTE: case Op::VOTEU: case Op::MOVM:
      return true;
    case Op::BMMA: case Op::DMMA: case Op::QMMA: case Op::SULD: case Op::SUST:
    case Op::BAR: case Op::BMOV: case Op::BPT: case Op::BRA: case Op::BREAK: case Op::BRX: case Op::BSSY:
    case Op::BSYNC: case Op::CALL: case Op::CCTL: case Op::DEPBAR: case Op::ERRBAR: case Op::EXIT: case Op::MEMBAR:
    case Op::NANOSLEEP: case Op::NOP: case Op::RET: case Op::YIELD:
      return true;
    case Op::WARPSYNC: case Op::ENDCOLLECTIVE: case Op::UCGABAR:
      return true;
    case Op::R2UR:
      return true;
    default:
      return false;
  }
}

exec::InstClass inst_class(Op op) {
  using C = exec::InstClass;
  switch (op) {
    case Op::FADD: case Op::FMUL: case Op::FFMA: case Op::FMNMX: case Op::FSETP: case Op::FSET: case Op::FSEL:
    case Op::FCHK: case Op::MUFU: case Op::FSWZADD: case Op::FFMA2: case Op::FMUL2: case Op::FADD2:   // (the PTX engine's f32x2 is Fp32 too)
      return C::Fp32;
    case Op::DADD: case Op::DMUL: case Op::DFMA: case Op::DSETP: return C::Fp64;
    case Op::HADD2: case Op::HMUL2: case Op::HFMA2: case Op::HSETP2: case Op::HMNMX2: case Op::VHMNMX: return C::Fp16;
    case Op::I2F: case Op::I2FP: case Op::F2I: case Op::F2IP: case Op::F2F: case Op::F2FP: case Op::FRND:
    case Op::I2I: case Op::I2IP: case Op::PRMT: case Op::UPRMT:
      return C::BitConvert;
    case Op::BRA: case Op::BRX: case Op::JMP: case Op::CALL: case Op::RET: case Op::EXIT: case Op::BSSY:
    case Op::BSYNC: case Op::BREAK: case Op::WARPSYNC: case Op::BAR: case Op::BPT: case Op::YIELD:
    case Op::NANOSLEEP:
      return C::Control;
    case Op::LDG: case Op::STG: case Op::LDS: case Op::STS: case Op::LDL: case Op::STL: case Op::LD: case Op::ST:
    case Op::LDC: case Op::ATOM: case Op::ATOMG: case Op::ATOMS: case Op::RED: case Op::LDGSTS: case Op::LDSM:
    case Op::SULD: case Op::SUST: case Op::TEX: case Op::TLD: case Op::TLD4: case Op::TXD: case Op::MEMBAR: case Op::CCTL:
      return C::Memory;
    case Op::HMMA: case Op::IMMA: case Op::BMMA: case Op::DMMA: case Op::QMMA: case Op::MOVM:
    case Op::HGMMA: case Op::IGMMA: case Op::BGMMA: case Op::QGMMA:
      return C::Tensor;
    case Op::IMAD: case Op::IADD3: case Op::LOP3: case Op::SHF: case Op::LEA: case Op::IMNMX: case Op::IABS:
    case Op::VIADD: case Op::VIMNMX: case Op::VIADDMNMX: case Op::VIMNMX3:
    case Op::POPC: case Op::FLO: case Op::BREV: case Op::BMSK: case Op::SGXT: case Op::IDP: case Op::VABSDIFF: case Op::VABSDIFF4: case Op::ISETP:
    case Op::UIMAD: case Op::UIADD3: case Op::ULOP3: case Op::USHF: case Op::ULEA: case Op::UISETP:
    case Op::UPOPC: case Op::UFLO:
      return C::Integer;
    default: return C::Misc;
  }
}

void Runner::execute(Block& blk, Warp& w, const Instr& ins, Mask group, bool advance) {
  // After BMOV.PQUAD MACTIVE every thread of a quad that has one running takes part (see dec_bmov_active); the
  // ones outside the issuing group run as helpers and keep their own program counters.
  const Mask ex = guard_mask(w, ins, w.mactive_force ? w.mactive_force : group);
  {
    exec::LaunchStats& st = blk.st;
    const uint64_t lanes = popc(ex);
    ++st.instructions;
    st.thread_instructions += lanes;
    st.inst_by_class[ins.cls] += lanes;
    if (ins.tensor) ++st.tensor_instructions;
    if (ins.op == Op::BAR && ins.mnemonic == "BAR" && ex) ++st.barriers;
    if (ins.op == Op::BRA && ex && ex != group) ++st.divergent_branches;
  }
  bool pcs_set = false;
  try {
    if (!ex && ins.straight) {
      // predicated off on every lane: an ALU or memory instruction does nothing
    } else if (fast_ && fast_alu(w, ins, ex)) {
      // done: the fast path computed exactly what the general one does
    } else switch (ins.op) {
      case Op::Unknown:
        fault(w, ins, static_cast<unsigned>(std::countr_zero(group)), "instruction not decodable: " + ins.mnemonic);
      case Op::BRA: case Op::BRX: case Op::JMP: case Op::CALL: case Op::RET: case Op::EXIT:
      case Op::BSSY: case Op::BSYNC: case Op::BREAK: case Op::WARPSYNC: case Op::BAR:
      case Op::NOP: case Op::YIELD: case Op::NANOSLEEP: case Op::BPT: case Op::DEPBAR:
      case Op::MEMBAR: case Op::ERRBAR: case Op::CCTL: case Op::BMOV: case Op::ENDCOLLECTIVE: case Op::UCGABAR:
        pcs_set = exec_control(blk, w, ins, ex, group);
        break;
      case Op::LDG: case Op::STG: case Op::LDS: case Op::STS: case Op::LDL: case Op::STL:
      case Op::LD: case Op::ST: case Op::LDC: case Op::ATOM: case Op::ATOMG: case Op::ATOMS:
      case Op::RED: case Op::LDGSTS: case Op::LDGDEPBAR: case Op::LDSM: case Op::STSM:
        exec_mem(blk, w, ins, ex);
        break;
      case Op::TEX: case Op::TLD: case Op::TLD4: case Op::TXD: case Op::SULD: case Op::SUST:
        exec_tex(blk, w, ins, ex);
        break;
      case Op::SHFL: case Op::VOTE: case Op::VOTEU: case Op::MATCH: case Op::REDUX:
        exec_warp(blk, w, ins, ex, group);
        break;
      case Op::HMMA: case Op::IMMA: case Op::BMMA: case Op::DMMA: case Op::QMMA: case Op::MOVM:
        exec_mma(blk, w, ins, ex);
        break;
      case Op::HGMMA: case Op::IGMMA: case Op::BGMMA: case Op::QGMMA:
        exec_gmma(blk, w, ins, ex);
        break;
      case Op::SYNCS: case Op::ARRIVES:
        exec_syncs(blk, w, ins, ex);
        break;
      case Op::UTMALDG: case Op::UTMASTG: case Op::UTMAREDG: case Op::UBLKCP: case Op::UBLKRED:
        exec_tma(blk, w, ins, ex);
        break;
      case Op::LDTM: case Op::STTM: case Op::UTCMMA: case Op::UTCBAR: case Op::UTCCP: case Op::UTCSHIFT:
      case Op::UTCATOMSWS:
        exec_tcgen05(blk, w, ins, ex);
        break;
      case Op::STAS: case Op::REDAS:
        exec_async_store(blk, w, ins, ex);
        break;
      case Op::UGETNEXTWORKID:
        exec_clc(blk, w, ins, ex);
        break;
      case Op::FADD: case Op::FMUL: case Op::FFMA: case Op::FMNMX: case Op::FSETP: case Op::FSET:
      case Op::FSEL: case Op::FCHK: case Op::FSWZADD: case Op::MUFU: case Op::DADD: case Op::DMUL: case Op::DFMA:
      case Op::DSETP: case Op::HADD2: case Op::HMUL2: case Op::HFMA2: case Op::HSETP2: case Op::HMNMX2:
      case Op::VHMNMX:
      case Op::I2F: case Op::I2FP: case Op::F2I: case Op::F2IP: case Op::F2F: case Op::F2FP:
      case Op::FRND: case Op::I2I: case Op::I2IP: case Op::HSET2: case Op::FMNMX3: case Op::FFMA2: case Op::FMUL2: case Op::FADD2:
        exec_float(blk, w, ins, ex);
        break;
      default:
        exec_int(blk, w, ins, ex);
        break;
    }
  } catch (const Fault& f) {
    fault(w, ins, static_cast<unsigned>(std::countr_zero(group ? group : 1u)), f.what());
  } catch (const std::out_of_range& f) {   // a register past the warp's file
    fault(w, ins, static_cast<unsigned>(std::countr_zero(group ? group : 1u)), f.what(), Err::Internal);
  } catch (const Error& e) {
    // An error from the device (an address out of bounds, a trap), kept as
    // what it is with the instruction's place added (once).
    if (e.message().rfind("SASS kernel ", 0) == 0) throw;
    fault(w, ins, static_cast<unsigned>(std::countr_zero(group ? group : 1u)), e.message(), e.code());
  }
  if (!pcs_set && advance) each_lane(group, [&](unsigned l) { w.pc[l] += 16; });
  // VGPU_SASS_TRACE=<warp>: every instruction that warp of block (0,0,0)
  // runs, with the lane group and the first active lane's results;
  // VGPU_SASS_TRACE_KERNEL=<text> keeps it to kernels whose name holds it;
  // VGPU_SASS_TRACE_BLOCK=<x> picks block (x,0,0) instead.
  static const int trace = [] { const char* v = std::getenv("VGPU_SASS_TRACE"); return v && *v ? std::atoi(v) : -1; }();
  static const unsigned trace_block = [] { const char* v = std::getenv("VGPU_SASS_TRACE_BLOCK"); return v && *v ? static_cast<unsigned>(std::atoi(v)) : 0u; }();
  static const char* const trace_kernel = std::getenv("VGPU_SASS_TRACE_KERNEL");
  if (trace >= 0 && static_cast<int>(w.index) == trace && blk.ctaid[0] == trace_block && blk.ctaid[1] == 0 && blk.ctaid[2] == 0 &&
      (!trace_kernel || !*trace_kernel || k_.name.find(trace_kernel) != std::string::npos)) {
    const unsigned l = static_cast<unsigned>(std::countr_zero(ex ? ex : group));
    const unsigned urz = m_.sm >= 100 ? 255u : 63u;
    std::string vals;
    for (const Operand& d : ins.dst)
      for (unsigned i = 0; i < std::max(1u, static_cast<unsigned>(d.width)); ++i) {
        char b[48];
        const unsigned n = d.reg + i;
        if (d.kind == Kind::Reg && d.reg != kRZ && n < w.nregs) std::snprintf(b, sizeof b, " R%u=%08x", n, w.reg(n, l));
        else if (d.kind == Kind::UReg && n < urz) std::snprintf(b, sizeof b, " UR%u=%08x", n, w.ur[n]);
        else if (d.kind == Kind::Pred && d.reg != kPT && i == 0) std::snprintf(b, sizeof b, " P%u=%d", d.reg, (w.p[d.reg] >> l) & 1);
        else b[0] = 0;
        vals += b;
      }
    // After a convergence-barrier instruction, the barriers' lane masks: what each Bx now waits for.
    if (ins.op == Op::BSSY || ins.op == Op::BSYNC || ins.op == Op::BREAK || ins.op == Op::BMOV) {
      char b[96];
      std::snprintf(b, sizeof b, "  b0..5=%08x %08x %08x %08x %08x %08x", w.b[0], w.b[1], w.b[2], w.b[3], w.b[4], w.b[5]);
      vals += b;
    }
    // VGPU_SASS_TRACE_RAW=1 adds the instruction's 128 bits (high word first), for finding where a field is encoded.
    static const bool raw = [] { const char* v = std::getenv("VGPU_SASS_TRACE_RAW"); return v && v[0] == '1'; }();
    if (raw) {
      char b[48];
      std::snprintf(b, sizeof b, "  raw=%016llx%016llx", static_cast<unsigned long long>(ins.w.hi),
                    static_cast<unsigned long long>(ins.w.lo));
      vals += b;
    }
    std::fprintf(stderr, "  [%08x %08x] %04llx  %-50s%s\n", group, ex, static_cast<unsigned long long>(ins.pc),
                 to_text(ins).c_str(), vals.c_str());
  }
}

// ---- integer ------------------------------------------------------------------

namespace {
// 32 lanes of zero and of all ones, for comparing a result against.
constexpr std::array<uint32_t, 32> make_ones32() {
  std::array<uint32_t, 32> a{};
  for (uint32_t& v : a) v = ~0u;
  return a;
}
constexpr std::array<uint32_t, 32> kZeros32{};
constexpr std::array<uint32_t, 32> kOnes32 = make_ones32();
uint32_t lop3(uint32_t a, uint32_t b, uint32_t c, uint32_t lut) {
  uint32_t r = 0;
  for (int i = 0; i < 8; ++i)
    if ((lut >> i) & 1) r |= ((i & 4) ? a : ~a) & ((i & 2) ? b : ~b) & ((i & 1) ? c : ~c);
  return r;
}
template <class T>
bool int_cmp(unsigned cmp, T a, T b) {
  switch (cmp) {
    case 0: return false;
    case 1: return a < b;
    case 2: return a == b;
    case 3: return a <= b;
    case 4: return a > b;
    case 5: return a != b;
    case 6: return a >= b;
    default: return true;
  }
}
bool bool_op(unsigned op, bool a, bool b) {
  switch (op) {
    case 0: return a && b;
    case 1: return a || b;
    default: return a != b;
  }
}
uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel, unsigned mode) {
  const uint64_t x = (static_cast<uint64_t>(b) << 32) | a;
  const auto byte = [&](unsigned i) { return static_cast<uint32_t>((x >> (8 * (i & 7))) & 0xff); };
  uint32_t r = 0;
  switch (mode) {
    case 0:
      for (unsigned i = 0; i < 4; ++i) {
        const unsigned s = (sel >> (4 * i)) & 0xf;
        uint32_t v = byte(s & 7);
        if (s & 8) v = (v & 0x80) ? 0xff : 0;   // replicate the sign bit
        r |= v << (8 * i);
      }
      return r;
    // (The modes take their selector from its low two bits, as the PTX instruction's c[1:0] does: an RTX 3060's PRMT.F4E with
    // a selector of 5 starts at byte 1, not byte 5.)
    case 1: {   // F4E: forward 4 extract: bytes s, s+1, s+2, s+3 of the eight
      const unsigned s = sel & 3;
      for (unsigned i = 0; i < 4; ++i) r |= byte(s + i) << (8 * i);
      return r;
    }
    case 2: {   // B4E: backward 4 extract: bytes s, s-1, s-2, s-3, wrapping in the eight
      const unsigned s = sel & 3;
      for (unsigned i = 0; i < 4; ++i) r |= byte(s - i) << (8 * i);
      return r;
    }
    case 3: {   // RC8: replicate one byte
      const uint32_t v = byte(sel & 3);
      return v * 0x01010101u;
    }
    case 4: {   // ECL: edge clamp left: byte i is byte max(i, s)
      const unsigned s = sel & 3;
      for (unsigned i = 0; i < 4; ++i) r |= byte(std::max(i, s)) << (8 * i);
      return r;
    }
    case 5: {   // ECR: edge clamp right: byte i is byte min(i, s)
      const unsigned s = sel & 3;
      for (unsigned i = 0; i < 4; ++i) r |= byte(std::min(i, s)) << (8 * i);
      return r;
    }
    case 6: {   // RC16: replicate one half
      const uint32_t v = (sel & 1) ? (a >> 16) : (a & 0xffff);
      return v | (v << 16);
    }
    default: return 0;
  }
}
}  // namespace

void Runner::exec_int(Block& blk, Warp& w, const Instr& ins, Mask ex) {
  const bool uniform = ins.guard_uniform || (!ins.dst.empty() && ins.dst[0].kind == Kind::UReg);
  // Uniform ops compute once for the warp; run them on one lane.
  if (uniform && ex) ex = Mask{1} << std::countr_zero(ex);
  switch (ins.op) {
    case Op::MOV: case Op::UMOV:
      if (ins.mnemonic == "LEPC") {   // the lane's own program counter
        each_lane(ex, [&](unsigned l) { write64(w, ins.dst[0], l, w.pc[l]); });
        return;
      }
      if (ins.f[1]) {   // MOV.64
        each_lane(ex, [&](unsigned l) { write64(w, ins.dst[0], l, read64(w, ins.src[0], l)); });
        return;
      }
      // MOV Rd, Rs, mask (bits 72-75): only the threads whose place in their quad (lane & 3) is in the mask write
      // (ptxas gathers the four threads' results of tex.grad's quad of fetches with it: 1, 2, 4, 8).
      if (!uniform && ins.f[0] != 0xf) {
        each_lane(ex, [&](unsigned l) {
          if ((ins.f[0] >> (l & 3)) & 1) write32(w, ins.dst[0], l, read32(w, ins.src[0], l));
        });
        return;
      }
      each_lane(ex, [&](unsigned l) { write32(w, ins.dst[0], l, read32(w, ins.src[0], l)); });
      return;
    case Op::IMAD: case Op::UIMAD: {
      const unsigned kind = ins.f[0];
      const bool sgn = ins.f[1], x = ins.f[2];
      each_lane(ex, [&](unsigned l) {
        const uint32_t a = ival(w, ins.src[0], l), b = ival(w, ins.src[1], l);
        const bool cin = x && pred(w, ins.src[3], l);
        if (kind == 0x25) {   // WIDE: a 64-bit product plus a 64-bit addend
          const uint64_t prod = sgn ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(a)) *
                                                            static_cast<int32_t>(b))
                                    : static_cast<uint64_t>(a) * b;
          uint64_t c = read64(w, ins.src[2], l);
          if (ins.src[2].neg) c = 0 - c;
          if (ins.src[2].bnot) c = ~c;
          const unsigned __int128 full = static_cast<unsigned __int128>(prod) + c + cin;
          write64(w, ins.dst[0], l, static_cast<uint64_t>(full));
          // The carry out of the 64-bit sum, which the next IMAD.WIDE.X of a
          // 64-bit multiply (ptxas's division by a constant) adds in.
          if (ins.dst.size() > 1) set_pred(w, ins.dst[1], l, (full >> 64) != 0);
        } else if (kind == 0x27) {
          // HI: the high word of the product plus a 64-bit addend -- c is a
          // register pair (ptxas's division by a constant puts n in the high
          // half to add it there).
          const uint64_t prod = sgn ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(a)) *
                                                            static_cast<int32_t>(b))
                                    : static_cast<uint64_t>(a) * b;
          uint64_t c = ins.src[2].kind == Kind::Reg || ins.src[2].kind == Kind::UReg
                           ? read64(w, ins.src[2], l)
                           : static_cast<uint64_t>(sgn ? static_cast<int64_t>(static_cast<int32_t>(ival(w, ins.src[2], l)))
                                                       : ival(w, ins.src[2], l));
          if (ins.src[2].neg && (ins.src[2].kind == Kind::Reg || ins.src[2].kind == Kind::UReg)) c = 0 - c;
          // .X's carry comes in at bit 0 of the 64-bit sum, not into the
          // high word: hi(a*b + c + carry) (mad.hi.u64's last step is
          // IMAD.HI.U32.X, which was one too high when the low half did not
          // carry).
          const unsigned __int128 sum = static_cast<unsigned __int128>(prod) + c + cin;
          write32(w, ins.dst[0], l, static_cast<uint32_t>(sum >> 32));
          if (ins.dst.size() > 1) set_pred(w, ins.dst[1], l, (sum >> 64) != 0);
        } else {
          const uint32_t c = ival(w, ins.src[2], l);
          const uint64_t full = static_cast<uint64_t>(a * b) + c + cin;
          write32(w, ins.dst[0], l, static_cast<uint32_t>(full));
          if (ins.dst.size() > 1) set_pred(w, ins.dst[1], l, (full >> 32) != 0);
        }
      });
      return;
    }
    case Op::IADD3: case Op::UIADD3: {
      const bool x = ins.f[0];
      if (ins.f[1]) {   // UIADD3.64
        each_lane(ex, [&](unsigned l) {
          uint64_t sum = 0;
          for (int i = 0; i < 3; ++i) {
            uint64_t v = read64(w, ins.src[i], l);
            if (ins.src[i].neg) v = 0 - v;
            if (ins.src[i].bnot) v = ~v;
            sum += v;
          }
          write64(w, ins.dst[0], l, sum);
        });
        return;
      }
      each_lane(ex, [&](unsigned l) {
        // Each operand is added as its bits, a negated one as its complement
        // plus one: that is what makes the carries come out right.
        uint64_t sum = 0;
        for (int i = 0; i < 3; ++i) {
          const Operand& o = ins.src[i];
          uint32_t v = read32(w, o, l);
          if (o.neg) {
            sum += static_cast<uint32_t>(~v);
            sum += 1;
          } else {
            if (o.bnot) v = ~v;
            sum += v;
          }
        }
        if (x) sum += pred(w, ins.src[3], l) + pred(w, ins.src[4], l);
        write32(w, ins.dst[0], l, static_cast<uint32_t>(sum));
        // The two carry-outs count the overflow (0 to 2) between them, each
        // worth one to the IADD3.X that adds both: a - b - c overflows twice.
        const uint64_t over = sum >> 32;
        if (ins.dst.size() > 1) set_pred(w, ins.dst[1], l, over >= 1);
        if (ins.dst.size() > 2) set_pred(w, ins.dst[2], l, over >= 2);
      });
      return;
    }
    case Op::LOP3: case Op::ULOP3: {
      const bool has_p = ins.dst.size() > 1;
      const Operand& d = has_p ? ins.dst[1] : ins.dst[0];
      each_lane(ex, [&](unsigned l) {
        const uint32_t r = lop3(read32(w, ins.src[0], l), read32(w, ins.src[1], l), read32(w, ins.src[2], l), ins.f[0]);
        write32(w, d, l, r);
        // The last operand is a predicate the answer is ORed with: ptxas chains the low and
        // high words of a 64-bit "(a & b) != 0" as
        //   LOP3.LUT P0, RZ, lo_a, lo_b, RZ, 0xc0, !PT
        //   LOP3.LUT P0, RZ, hi_a, hi_b, RZ, 0xc0,  P0
        // and !PT, the usual value, is false, which leaves the answer alone. (.PAND is
        // left as it was: no compiled code that sets it has been checked against a card.)
        if (has_p) {
          const bool in = pred(w, ins.src[4], l);
          set_pred(w, ins.dst[0], l, ins.f[1] ? r == kAll : (r != 0 || in));
        }
      });
      return;
    }
    case Op::SHF: case Op::USHF: {
      const unsigned type = ins.f[0];   // 0 S64, 1 U64, 2 S32, 3 U32
      const bool wrap = ins.f[1], right = ins.f[2], hi = ins.f[3];
      const bool is64 = type < 2, sgn = type == 0 || type == 2;
      each_lane(ex, [&](unsigned l) {
        const uint64_t v = read32(w, ins.src[0], l) | (static_cast<uint64_t>(read32(w, ins.src[2], l)) << 32);
        uint32_t n = read32(w, ins.src[1], l);
        const uint32_t width = is64 ? 64 : 32;
        n = wrap ? n % width : std::min(n, width);
        uint64_t r;
        if (!right) r = n >= 64 ? 0 : v << n;
        else if (sgn) r = static_cast<uint64_t>(static_cast<int64_t>(v) >> std::min(n, 63u));
        else r = n >= 64 ? 0 : v >> n;
        write32(w, ins.dst[0], l, static_cast<uint32_t>(hi ? r >> 32 : r));
      });
      return;
    }
    case Op::ISETP: case Op::UISETP: {
      const unsigned cmp = ins.f[0], bop = ins.f[2];
      const bool sgn = ins.f[1], exf = ins.f[3];
      if (ins.f[4]) {   // sm_120's 64-bit compare
        each_lane(ex, [&](unsigned l) {
          const uint64_t a = read64(w, ins.src[0], l), b = read64(w, ins.src[1], l);
          const bool acc = pred(w, ins.src[2], l);
          const bool r = sgn ? int_cmp(cmp, static_cast<int64_t>(a), static_cast<int64_t>(b)) : int_cmp(cmp, a, b);
          set_pred(w, ins.dst[0], l, bool_op(bop, r, acc));
          set_pred(w, ins.dst[1], l, bool_op(bop, !r, acc));
        });
        return;
      }
      each_lane(ex, [&](unsigned l) {
        const uint32_t a = read32(w, ins.src[0], l), b = read32(w, ins.src[1], l);
        const bool acc = pred(w, ins.src[2], l);
        bool r;
        if (!exf) {
          r = sgn ? int_cmp(cmp, static_cast<int32_t>(a), static_cast<int32_t>(b)) : int_cmp(cmp, a, b);
        } else {
          // The high words of a 64-bit compare; the low words' answer comes
          // in as a predicate and decides when the high words are equal.
          const bool low = pred(w, ins.src[3], l);
          const bool hi = sgn ? int_cmp(cmp, static_cast<int32_t>(a), static_cast<int32_t>(b)) : int_cmp(cmp, a, b);
          if (cmp == 2) r = a == b && low;
          else if (cmp == 5) r = a != b || low;
          else r = a == b ? low : hi;
        }
        set_pred(w, ins.dst[0], l, bool_op(bop, r, acc));
        set_pred(w, ins.dst[1], l, bool_op(bop, !r, acc));
      });
      return;
    }
    case Op::LEA: case Op::ULEA: {
      const bool hi = ins.f[0], x = ins.f[1], sx32 = ins.f[2];
      const unsigned s = ins.f[3];
      const bool has_p = ins.dst.size() > 1;
      each_lane(ex, [&](unsigned l) {
        const uint32_t a = read32(w, ins.src[0], l);
        const uint32_t an = ins.src[0].neg ? 0u - a : a;
        const uint32_t b = ival(w, ins.src[1], l);
        uint32_t shifted;
        if (!hi) {
          shifted = s >= 32 ? 0 : an << s;
        } else {
          const uint32_t top = sx32 ? static_cast<uint32_t>(static_cast<int32_t>(an) >> 31) : read32(w, ins.src[2], l);
          const uint64_t v = an | (static_cast<uint64_t>(top) << 32);
          shifted = static_cast<uint32_t>((v << s) >> 32);
        }
        const size_t pidx = (hi && !sx32) ? 4 : 3;
        const bool cin = x && pred(w, ins.src[pidx], l);
        uint64_t sum = static_cast<uint64_t>(shifted) + b + cin;
        // LEA Rd, P, -Ra, Rb: the adder takes ~(Ra << s) + 1, so negating 0
        // carries out -- the carry ptxas feeds a 64-bit negate's high word.
        if (!hi && ins.src[0].neg)
          sum = static_cast<uint64_t>(static_cast<uint32_t>(~(s >= 32 ? 0 : a << s))) + 1 + b + cin;
        // LEA Rd, P, Ra, -Rb: likewise the adder takes ~Rb + 1, so a zero Rb carries out. ival() has already
        // negated b (0 stays 0), which loses that carry, and the carry feeds the next LEA.HI.X / IADD3.X of a
        // 64-bit index (im2col's `h_im * width - pad`); with pad 0 the high word came out 0xffffffff.
        if (ins.src[1].neg && b == 0) sum += uint64_t{1} << 32;
        write32(w, ins.dst[0], l, static_cast<uint32_t>(sum));
        if (has_p) set_pred(w, ins.dst[1], l, (sum >> 32) != 0);
      });
      return;
    }
    case Op::PRMT: case Op::UPRMT:
      each_lane(ex, [&](unsigned l) {
        write32(w, ins.dst[0], l, prmt(read32(w, ins.src[0], l), read32(w, ins.src[2], l), read32(w, ins.src[1], l), ins.f[0]));
      });
      return;
    case Op::SEL: case Op::USEL:
      each_lane(ex, [&](unsigned l) {
        const bool p = pred(w, ins.src[2], l);
        if (ins.f[0]) write64(w, ins.dst[0], l, p ? read64(w, ins.src[0], l) : read64(w, ins.src[1], l));   // SEL.64
        else write32(w, ins.dst[0], l, p ? read32(w, ins.src[0], l) : read32(w, ins.src[1], l));
      });
      return;
    case Op::IMNMX:
      if (ins.f[1]) {   // sm_120's 64-bit form: preds out, the register third
        each_lane(ex, [&](unsigned l) {
          const uint64_t a = read64(w, ins.src[0], l), b = read64(w, ins.src[1], l);
          const bool mn = pred(w, ins.src[2], l);
          uint64_t r;
          if (ins.f[0]) {
            const int64_t x = static_cast<int64_t>(a), y = static_cast<int64_t>(b);
            r = static_cast<uint64_t>(mn ? std::min(x, y) : std::max(x, y));
          } else {
            r = mn ? std::min(a, b) : std::max(a, b);
          }
          write64(w, ins.dst[2], l, r);
        });
        return;
      }
      each_lane(ex, [&](unsigned l) {
        const uint32_t a = read32(w, ins.src[0], l), b = read32(w, ins.src[1], l);
        const bool mn = pred(w, ins.src[2], l);
        uint32_t r;
        if (ins.f[0]) r = mn ? static_cast<uint32_t>(std::min<int32_t>(a, b)) : static_cast<uint32_t>(std::max<int32_t>(a, b));
        else r = mn ? std::min(a, b) : std::max(a, b);
        write32(w, ins.dst[0], l, r);
      });
      return;
    case Op::IABS:
      each_lane(ex, [&](unsigned l) {
        const int32_t v = static_cast<int32_t>(read32(w, ins.src[0], l));
        write32(w, ins.dst[0], l, static_cast<uint32_t>(v < 0 ? 0u - static_cast<uint32_t>(v) : static_cast<uint32_t>(v)));
      });
      return;
    case Op::POPC: case Op::UPOPC:
      each_lane(ex, [&](unsigned l) { write32(w, ins.dst[0], l, popc(ival(w, ins.src[0], l))); });
      return;
    case Op::FLO: case Op::UFLO: {
      const bool sgn = ins.f[0], sh = ins.f[1];
      const Operand& d = ins.dst.back();
      each_lane(ex, [&](unsigned l) {
        uint32_t v = ival(w, ins.src[0], l);
        if (sgn && (v >> 31)) v = ~v;   // signed: the first bit unlike the sign
        uint32_t r = v ? 31 - static_cast<uint32_t>(std::countl_zero(v)) : kAll;
        if (sh && r != kAll) r = 31 - r;
        write32(w, d, l, r);
      });
      return;
    }
    case Op::BREV:
      each_lane(ex, [&](unsigned l) {
        uint32_t v = read32(w, ins.src[0], l), r = 0;
        for (int i = 0; i < 32; ++i) r |= ((v >> i) & 1u) << (31 - i);
        write32(w, ins.dst[0], l, r);
      });
      return;
    case Op::IDP: {
      const bool two = ins.f[0], sa = ins.f[1], sb = ins.f[2], hi = ins.f[3];
      each_lane(ex, [&](unsigned l) {
        const uint32_t a = read32(w, ins.src[0], l), b = read32(w, ins.src[1], l);
        uint32_t acc = read32(w, ins.src[2], l);
        const auto byte = [](uint32_t v, unsigned i, bool s) {
          const uint32_t x = (v >> (8 * i)) & 0xff;
          return s ? static_cast<int32_t>(static_cast<int8_t>(x)) : static_cast<int32_t>(x);
        };
        for (unsigned i = 0; i < (two ? 2u : 4u); ++i) {
          int32_t x;
          if (two) {
            const uint32_t h = (a >> (16 * i)) & 0xffff;
            x = sa ? static_cast<int32_t>(static_cast<int16_t>(h)) : static_cast<int32_t>(h);
          } else {
            x = byte(a, i, sa);
          }
          acc += static_cast<uint32_t>(x) * static_cast<uint32_t>(byte(b, i + (two && hi ? 2 : 0), sb));
        }
        write32(w, ins.dst[0], l, acc);
      });
      return;
    }
    case Op::VABSDIFF: {   // |a - b| + c, the difference at full width and the sum wrapped at 32 bits
      const bool sgn = ins.f[0];
      each_lane(ex, [&](unsigned l) {
        const uint32_t a = ival(w, ins.src[0], l), b = ival(w, ins.src[1], l), c = ival(w, ins.src[2], l);
        const int64_t x = sgn ? static_cast<int64_t>(static_cast<int32_t>(a)) : static_cast<int64_t>(a);
        const int64_t y = sgn ? static_cast<int64_t>(static_cast<int32_t>(b)) : static_cast<int64_t>(b);
        write32(w, ins.dst[0], l, static_cast<uint32_t>((x > y ? x - y : y - x) + c));
      });
      return;
    }
    case Op::VABSDIFF4: {
      const bool accum = ins.f[0], sgn = ins.f[1];
      each_lane(ex, [&](unsigned l) {
        const uint32_t a = read32(w, ins.src[0], l), b = read32(w, ins.src[1], l), c = read32(w, ins.src[2], l);
        uint32_t packed = 0, sum = 0;
        for (unsigned i = 0; i < 4; ++i) {
          int32_t x = (a >> (8 * i)) & 0xff, y = (b >> (8 * i)) & 0xff;
          if (sgn) {
            x = static_cast<int8_t>(x);
            y = static_cast<int8_t>(y);
          }
          const uint32_t d = static_cast<uint32_t>(x > y ? x - y : y - x);
          packed |= (d & 0xff) << (8 * i);
          sum += d;
        }
        write32(w, ins.dst[0], l, accum ? sum + c : packed);
      });
      return;
    }
    case Op::VIADD:
      each_lane(ex, [&](unsigned l) {
        const uint32_t a = read32(w, ins.src[0], l), b = ival(w, ins.src[1], l);
        // ins.f[2]: 0 U32, 1 .16x2, 2 .S32, 3 .S16x2, 4 .U8x4, 5 .S8x4; f[1] saturating (.ISAT)
        const unsigned mode = ins.f[2];
        uint32_t r;
        if (mode >= 3 || mode == 1 || mode == 4) {
          // Packed: each lane of the registers on its own, a negated source negated lane by lane,
          // saturating to the lane's range with .ISAT (sm_120's add and sub .u8x4/.s8x4/.u16x2/.s16x2).
          const unsigned bits = mode >= 4 ? 8 : 16, nl = 32 / bits;
          const bool sgn = mode == 3 || mode == 5;
          const uint32_t mask = (1u << bits) - 1, braw = read32(w, ins.src[1], l);
          const int64_t lo = sgn ? -(int64_t{1} << (bits - 1)) : 0, hi = sgn ? (int64_t{1} << (bits - 1)) - 1 : (int64_t{1} << bits) - 1;
          r = 0;
          for (unsigned k = 0; k < nl; ++k) {
            const auto part = [&](uint32_t v) -> int64_t {
              const uint32_t u = (v >> (bits * k)) & mask;
              return sgn ? static_cast<int64_t>(static_cast<int32_t>(u << (32 - bits)) >> (32 - bits)) : u;
            };
            int64_t x = part(a), y = part(braw);
            if (ins.src[0].neg) x = -x;
            if (ins.src[1].neg) y = -y;
            int64_t v = x + y;
            if (ins.f[1]) v = std::clamp(v, lo, hi);
            r |= (static_cast<uint32_t>(v) & mask) << (bits * k);
          }
        } else if (mode == 2 && ins.f[1]) {   // .S32.ISAT: saturating
          // A negated source is negated in 64 bits: sub.sat.s32 of INT_MIN is a sum that saturates, not one that wraps.
          int64_t x = static_cast<int32_t>(read32(w, ins.src[0], l)), y = static_cast<int32_t>(read32(w, ins.src[1], l));
          if (ins.src[0].neg) x = -x;
          if (ins.src[1].neg) y = -y;
          r = static_cast<uint32_t>(std::clamp<int64_t>(x + y, INT32_MIN, INT32_MAX));
        } else {
          r = (ins.src[0].neg ? 0u - a : a) + b;
        }
        write32(w, ins.dst[0], l, r);
      });
      return;
    case Op::IADD:   // sm_120: a + b, 32 or 64 bits
      each_lane(ex, [&](unsigned l) {
        // As IADD3: a negated operand is its complement plus one, so that the carry out is the sum's overflow;
        // .X adds the carry in (src[2]); dst[1], when there is one, takes the carry out.
        const bool wide = ins.f[0];
        unsigned __int128 sum = 0;
        for (int i = 0; i < 2; ++i) {
          const Operand& o = ins.src[i];
          uint64_t v = wide ? read64(w, o, l) : read32(w, o, l);
          if (o.bnot) v = wide ? ~v : static_cast<uint32_t>(~v);
          if (o.neg) {
            sum += wide ? ~v : static_cast<uint32_t>(~v);
            sum += 1;
          } else {
            sum += v;
          }
        }
        if (ins.f[1]) sum += pred(w, ins.src[2], l);
        if (wide) write64(w, ins.dst[0], l, static_cast<uint64_t>(sum));
        else write32(w, ins.dst[0], l, static_cast<uint32_t>(sum));
        if (ins.dst.size() > 1) set_pred(w, ins.dst[1], l, (sum >> (wide ? 64 : 32)) != 0);
      });
      return;
    case Op::UP2UR:   // the uniform predicates (masked) into a register
      if (ex) {
        uint32_t bits = 0;
        for (unsigned i = 0; i < 7; ++i) bits |= (w.up[i] ? 1u : 0u) << i;
        const uint32_t mask = static_cast<uint32_t>(ins.src[2].imm);
        write32(w, ins.dst[0], 0, (read32(w, ins.src[1], 0) & ~mask) | (bits & mask));
      }
      return;
    case Op::VIMNMX: case Op::VIADDMNMX: case Op::VIMNMX3: {
      const bool sgn = ins.f[0], s16x2 = ins.f[1];
      const unsigned n = ins.op == Op::VIMNMX ? 2 : 3;
      const auto pick = [&](uint32_t x, uint32_t y, bool mn) -> uint32_t {
        if (sgn) {
          const int32_t a = static_cast<int32_t>(x), b = static_cast<int32_t>(y);
          return static_cast<uint32_t>(mn ? std::min(a, b) : std::max(a, b));
        }
        return mn ? std::min(x, y) : std::max(x, y);
      };
      each_lane(ex, [&](unsigned l) {
        const bool mn = pred(w, ins.src[n], l);
        uint32_t a = read32(w, ins.src[0], l);
        const uint32_t b = ival(w, ins.src[1], l);
        const auto relu = [&](uint32_t r) { return ins.f[2] && static_cast<int32_t>(r) < 0 ? 0u : r; };
        if (ins.op == Op::VIADDMNMX && s16x2) {
          // min/max(a + b, c) on each 16-bit half, the sum wrapping in its half (add.s16x2 / add.u16x2
          // then min/max{.relu}.s16x2, as __viaddmax_s16x2 and the others are written), a negated b
          // negating each half.
          const uint32_t c = read32(w, ins.src[2], l), braw = read32(w, ins.src[1], l);
          uint32_t r = 0;
          for (unsigned h = 0; h < 2; ++h) {
            const auto part = [&](uint32_t v) -> int32_t {
              const uint32_t u = (v >> (16 * h)) & 0xffffu;
              return sgn ? static_cast<int32_t>(static_cast<int16_t>(u)) : static_cast<int32_t>(u);
            };
            const uint32_t bh = ins.src[1].neg ? 0u - ((braw >> (16 * h)) & 0xffffu) : (braw >> (16 * h)) & 0xffffu;
            const uint32_t sum = (((a >> (16 * h)) & 0xffffu) + bh) & 0xffffu;
            const int32_t x = sgn ? static_cast<int32_t>(static_cast<int16_t>(sum)) : static_cast<int32_t>(sum);
            const int32_t y = part(c);
            int32_t m = mn ? std::min(x, y) : std::max(x, y);
            if (ins.f[2] && m < 0) m = 0;   // .RELU: a negative lane becomes 0
            r |= (static_cast<uint32_t>(m) & 0xffffu) << (16 * h);
          }
          write32(w, ins.dst[0], l, r);
        } else if (ins.op == Op::VIADDMNMX) {
          write32(w, ins.dst[0], l, relu(pick(a + b, read32(w, ins.src[2], l), mn)));
        } else if (!s16x2) {
          const uint32_t r = pick(a, b, mn);
          write32(w, ins.dst[0], l, relu(ins.op == Op::VIMNMX ? r : pick(r, read32(w, ins.src[2], l), mn)));
        } else {   // per 16-bit half or per byte, signed or not
          const uint32_t c = ins.op == Op::VIMNMX3 ? read32(w, ins.src[2], l) : b;
          const unsigned bits = ins.f[1] == 2 ? 8 : 16, lanes = 32 / bits;
          const uint32_t mask = (1u << bits) - 1;
          uint32_t r = 0;
          for (unsigned h = 0; h < lanes; ++h) {
            const auto part = [&](uint32_t v) {
              const uint32_t u = (v >> (bits * h)) & mask;
              return sgn ? static_cast<int32_t>(u << (32 - bits)) >> (32 - bits) : static_cast<int32_t>(u);
            };
            int32_t m = mn ? std::min({part(a), part(b), part(c)}) : std::max({part(a), part(b), part(c)});
            if (ins.f[2] && m < 0) m = 0;   // .RELU: a negative lane becomes 0
            r |= (static_cast<uint32_t>(m) & mask) << (bits * h);
            // The packed minimum or maximum that also reports its choice: dst[1] for the low half, dst[2] for
            // the high one (__vibmax_s16x2: a >= b, __vibmin_s16x2: a <= b), PT where it is not wanted.
            if (ins.dst.size() == 3 && lanes == 2) {
              const bool chose_a = mn ? part(a) <= part(b) : part(a) >= part(b);
              set_pred(w, ins.dst[1 + h], l, chose_a);
            }
          }
          write32(w, ins.dst[0], l, r);
        }
      });
      return;
    }
    case Op::ELECT: {   // elect.sync: the lowest thread with the predicate leads (f[0] = 1: the threads in the register's mask, the sm_90 form of ptxas 12.4)
      Mask cand = 0;
      each_lane(ex, [&](unsigned l) {
        if (ins.f[0] ? ((ival(w, ins.src[0], l) >> l) & 1u) != 0 : pred(w, ins.src[0], l)) cand |= Mask{1} << l;
      });
      const unsigned leader = cand ? static_cast<unsigned>(std::countr_zero(cand)) : 32;
      each_lane(ex, [&](unsigned l) { set_pred(w, ins.dst[0], l, l == leader); });
      if (ex && leader < 32) write32(w, ins.dst[1], static_cast<unsigned>(std::countr_zero(ex)), leader);
      return;
    }
    case Op::USETMAXREG: {
      // setmaxnreg: a warpgroup gives registers back (.DEALLOC) or takes more
      // (.TRY_ALLOC), past the count the kernel was compiled for -- a
      // warp-specialized GEMM's consumers go from 168 to 232 while its
      // producer drops to 40. The allocation always succeeds; the warp's file
      // grows to the count, keeping what it holds, and a release leaves it be.
      const unsigned n = static_cast<unsigned>(ins.src[0].imm);
      if (ins.mods[0] == "TRY_ALLOC" && n > w.nregs) {
        w.nregs = std::min(n, 256u);
        w.r.resize(static_cast<size_t>(w.nregs) * 32, 0);
      }
      if (!ins.dst.empty() && ex) set_pred(w, ins.dst[0], static_cast<unsigned>(std::countr_zero(ex)), true);
      return;
    }
    case Op::WARPGROUP:   // the warpgroup MMAs complete as they issue: nothing to fence or wait for
      return;
    case Op::RPCMOV:   // RPCMOV.32 to or from the return-address register
      each_lane(ex, [&](unsigned l) {
        const unsigned sh = ins.f[1] ? 32 : 0;
        if (ins.f[0]) write32(w, ins.dst[0], l, static_cast<uint32_t>(w.rare().rpc[l] >> sh));
        else w.rare().rpc[l] = (w.rare().rpc[l] & ~(uint64_t{0xffffffff} << sh)) | (static_cast<uint64_t>(read32(w, ins.src[0], l)) << sh);
      });
      return;
    case Op::SGXT:
      each_lane(ex, [&](unsigned l) {
        const uint32_t a = read32(w, ins.src[0], l), b = read32(w, ins.src[1], l);
        const uint32_t n = ins.f[1] ? b & 31 : std::min(b, 32u);
        uint32_t r;
        if (n == 0) r = 0;
        else if (n >= 32) r = a;
        else if (ins.f[0]) r = static_cast<uint32_t>(static_cast<int32_t>(a << (32 - n)) >> (32 - n));
        else r = a & ((1u << n) - 1);
        write32(w, ins.dst[0], l, r);
      });
      return;
    case Op::BMSK:
      each_lane(ex, [&](unsigned l) {
        const uint32_t pos = read32(w, ins.src[0], l), width = read32(w, ins.src[1], l);
        const uint32_t p = ins.f[0] ? pos & 31 : std::min(pos, 32u), n = ins.f[0] ? width & 31 : std::min(width, 32u);
        const uint64_t mask = n >= 32 ? 0xffffffffull : ((uint64_t{1} << n) - 1);
        write32(w, ins.dst[0], l, static_cast<uint32_t>((mask << p) & 0xffffffffull));
      });
      return;
    case Op::PLOP3: case Op::UPLOP3:
      each_lane(ex, [&](unsigned l) {
        const auto in = [&](const Operand& o) { return ins.f[2] ? (read32(w, o, l) >> 31) != 0 : pred(w, o, l); };
        const bool a = in(ins.src[0]), b = in(ins.src[1]), c = in(ins.src[2]);
        const unsigned idx = (a << 2) | (b << 1) | static_cast<unsigned>(c);
        set_pred(w, ins.dst[0], l, (ins.f[0] >> idx) & 1);
        set_pred(w, ins.dst[1], l, (ins.f[1] >> idx) & 1);
      });
      return;
    case Op::P2R: {
      const unsigned shift = 8 * ins.f[0];
      each_lane(ex, [&](unsigned l) {
        uint32_t bits = 0;
        for (unsigned i = 0; i < 7; ++i) bits |= ((w.p[i] >> l) & 1u) << i;
        const uint32_t mask = read32(w, ins.src[2], l) << shift;
        const uint32_t base = read32(w, ins.src[1], l);
        write32(w, ins.dst[0], l, (base & ~mask) | ((bits << shift) & mask));
      });
      return;
    }
    case Op::R2P: {
      const unsigned shift = 8 * ins.f[0];
      each_lane(ex, [&](unsigned l) {
        const uint32_t v = read32(w, ins.src[0], l) >> shift, mask = read32(w, ins.src[1], l);
        for (unsigned i = 0; i < 7; ++i)
          if ((mask >> i) & 1) {
            if ((v >> i) & 1) w.p[i] |= Mask{1} << l;
            else w.p[i] &= ~(Mask{1} << l);
          }
      });
      return;
    }
    case Op::S2R: case Op::S2UR: case Op::CS2R:
      if (reads_pm_counter(ins))
        throw Error(Err::UnsupportedPtx, "SASS kernel " + k_.name + " reads " + ins.src[0].text +
                                             ", a performance-monitor counter; VirtualGPU has no timing "
                                             "model, so it has nothing to count");
      // Reading the global timer takes a card's time (vgpu/clock_model.hpp), once for the instruction, not once per lane.
      if (ex && ins.f[0] == 0x52) w.timer_extra += kGlobalTimerReadNs;
      each_lane(ex, [&](unsigned l) {
        const unsigned idx = ins.f[0];
        if (ins.op == Op::CS2R) {
          const uint32_t v = idx == 0xff ? 0 : sreg(blk, w, idx, l);
          if (ins.dst[0].width == 2) write64(w, ins.dst[0], l, idx == 0xff ? 0 : sreg(blk, w, idx, l) | (static_cast<uint64_t>(sreg(blk, w, idx + 1, l)) << 32));
          else write32(w, ins.dst[0], l, v);
        } else if (ins.mnemonic == "CS2UR" && ins.f[3]) {   // a 64-bit special register
          write64(w, ins.dst[0], l, sreg(blk, w, idx, l) | (static_cast<uint64_t>(sreg(blk, w, idx + 1, l)) << 32));
        } else {
          write32(w, ins.dst[0], l, sreg(blk, w, idx, l));
        }
      });
      return;
    case Op::R2UR:
      // R2UR [Pd,] URd, Ra: the value of the first active lane into a
      // uniform register, and in each active lane's Pd whether its own value
      // differs from it (.OR: or'd into Pd). ptxas's "waterfall" for a
      // uniform-only instruction fed per-lane values (a TMA store's
      // coordinates): R2UR, then R2UR.OR for each further value, runs the
      // instruction once, and goes round again while any lane's Pd is set --
      // which ends only if Pd marks the lanes still to do.
      if (ex) {
        const unsigned l = static_cast<unsigned>(std::countr_zero(ex));
        const uint32_t v = read32(w, ins.src[0], l);
        write32(w, ins.dst.back(), l, v);
        if (ins.f[0]) {
          const bool accumulate = ins.w.bit(84);
          each_lane(ex, [&](unsigned k) {
            const bool differs = read32(w, ins.src[0], k) != v;
            set_pred(w, ins.dst[0], k, differs || (accumulate && pred(w, ins.dst[0], k)));
          });
        }
      }
      return;
    case Op::ULDC: {
      if (!ex) return;
      const unsigned size = ins.f[0];
      const Operand& c = ins.src[0];
      if (ins.f[1]) {   // c[bank][URa + offset] (ULDC's indexed form; LDCU)
        // The indexed ULDC's offset is signed and the address wraps in the 64 KiB bank (as LDC's does); LDCU's is not.
        uint64_t o = (c.reg == static_cast<unsigned>(m_.sm >= 100 ? 255 : 63) ? 0 : w.ur[c.reg]) +
                     static_cast<uint64_t>(c.imm);
        if (ins.f[1] == 1) o &= 0xffff;
        const unsigned words = size == 6 ? 4 : size == 5 ? 2 : 1;
        if (words > 1) {
          Operand d = ins.dst[0];
          for (unsigned i = 0; i < words; ++i, ++d.reg) write32(w, d, 0, cbank32(ins.f[2], o + 4 * i));
          return;
        }
        uint32_t v = cbank32(ins.f[2], o & ~3ull) >> (8 * (o & 3));
        switch (size) {
          case 0: v &= 0xff; break;
          case 1: v = static_cast<uint32_t>(static_cast<int8_t>(v)); break;
          case 2: v &= 0xffff; break;
          case 3: v = static_cast<uint32_t>(static_cast<int16_t>(v)); break;
          default: break;
        }
        write32(w, ins.dst[0], 0, v);
        return;
      }
      if (size == 5) {
        write64(w, ins.dst[0], 0, read64(w, c, 0));
      } else {
        // A narrow load (.U8 .S8 .U16 .S16) takes its bytes out of the aligned word, as the indexed
        // form above does: c[0x3][0x59] is a byte of the word at 0x58, not a 4-byte load at 0x59.
        uint32_t v = size < 4 ? cbank32(c.reg, static_cast<uint64_t>(c.imm) & ~3ull) >> (8 * (static_cast<uint64_t>(c.imm) & 3))
                              : read32(w, c, 0);
        switch (size) {
          case 0: v &= 0xff; break;
          case 1: v = static_cast<uint32_t>(static_cast<int8_t>(v)); break;
          case 2: v &= 0xffff; break;
          case 3: v = static_cast<uint32_t>(static_cast<int16_t>(v)); break;
          default: break;
        }
        write32(w, ins.dst[0], 0, v);
      }
      return;
    }
    default:
      fault(w, ins, 0, std::string("SASS: ") + op_name(ins.op) + " is not implemented yet", Err::UnsupportedPtx);
  }
}

// ---- float -------------------------------------------------------------------

namespace {

// Runs `f` with the host's rounding mode set to SASS's (0 RN, 1 RM, 2 RP, 3 RZ).
template <class F>
auto rounded(unsigned rnd, F&& f) {
  static const int modes[] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
  if (rnd == 0) return f();
  const int old = std::fegetround();
  std::fesetround(modes[rnd & 3]);
  auto r = f();
  std::fesetround(old);
  return r;
}

float ftz(float f) { return std::fpclassify(f) == FP_SUBNORMAL ? std::copysign(0.0f, f) : f; }

// A float comparison by its 4-bit code: F, LT, EQ, LE, GT, NE, GE, NUM, NAN,
// then LT..GE again unordered (true when either side is NaN), T.
bool float_cmp(unsigned cmp, double a, double b) {
  const bool un = a != a || b != b;
  switch (cmp) {
    case 0: return false;
    case 1: return !un && a < b;
    case 2: return !un && a == b;
    case 3: return !un && a <= b;
    case 4: return !un && a > b;
    case 5: return !un && a != b;
    case 6: return !un && a >= b;
    case 7: return !un;
    case 8: return un;
    case 9: return un || a < b;
    case 10: return un || a == b;
    case 11: return un || a <= b;
    case 12: return un || a > b;
    case 13: return un || a != b;
    case 14: return un || a >= b;
    default: return true;
  }
}
// (.SAT clamps to [0, 1] and a NaN is 0; a negative zero is +0 too -- an RTX 3060: FMUL.FTZ.SAT of a product that flushes to -0 writes +0.)
float sat(float f) { return f != f ? 0.0f : f <= 0.0f ? 0.0f : f > 1.0f ? 1.0f : f; }

// Half and bfloat16 conversions, round to nearest even.
// (On the bits, bit for bit what the compiler's _Float16 conversions give -- which on a baseline x86-64 build are
// libgcc calls; see vgpu/simd/fp16.hpp and tests/unit/test_simd.cpp.)
float half_to_f32(uint16_t h) { return simd::f16_to_f32(h); }
uint16_t f32_to_half(float f) { return simd::f32_to_f16_bits(f); }
uint16_t f64_to_half(double d) { return simd::f64_to_f16_bits(d); }
float bf16_to_f32(uint16_t h) { return std::bit_cast<float>(static_cast<uint32_t>(h) << 16); }
uint16_t f32_to_bf16(float f) {
  uint32_t b = std::bit_cast<uint32_t>(f);
  if (f != f) return static_cast<uint16_t>((b >> 16) | 0x40);
  b += 0x7fff + ((b >> 16) & 1);
  return static_cast<uint16_t>(b >> 16);
}
// An f32 narrowed to f16 or bf16 in a directed rounding mode (rnd as F2FP's field: 1 RM, 2 RP, 3 RZ), from the nearest-even
// result: when that lies on the wrong side of the value it is moved one step (an RTX 3060, e2e ptx_half_forms: cvt.rz.f16.f32 of
// 70000.0 is 0x7bff, of a value just under a half's next step is the one below). A NaN is the caller's.
uint16_t f32_to_narrow_directed(float f, bool bf, unsigned rnd) {
  uint16_t n = bf ? f32_to_bf16(f) : f32_to_half(f);
  if (rnd == 0) return n;
  const bool down = rnd == 1 || (rnd == 3 && !std::signbit(f));
  const float v = bf ? bf16_to_f32(n) : half_to_f32(n);
  const bool neg = (n & 0x8000) != 0;
  if (down && v > f) return n == 0x0000 ? uint16_t{0x8001} : neg ? static_cast<uint16_t>(n + 1) : static_cast<uint16_t>(n - 1);
  if (!down && v < f) return n == 0x8000 ? uint16_t{0x0001} : neg ? static_cast<uint16_t>(n - 1) : static_cast<uint16_t>(n + 1);
  return n;
}
uint16_t f64_to_bf16(double d) {
  // Rounded once, from the double: HFMA2.BF16_V2's fused result is a single rounding of the exact product and sum (an RTX 3060: going through
  // a float first rounded twice and differed in the last place).
  if (d != d) return 0x7fff;
  return static_cast<uint16_t>(simd::narrow_from_double(d, 4, 0));
}


// ---- conversions between the float formats and the integers, as an RTX 3060 does them ----
// Probed element by element with conv_forms (nvidia/tests/e2e/sass_fastpath.cu) and float_half_forms.cu:
//   * a NaN source is not touched by the instruction's |x| and -x: its sign and payload are the register's;
//   * F2I of a NaN is 0, except 1 << (bits - 1) when the source is an f64 or the result is 64 bits wide;
//   * F2I saturates at both ends of every integer range (a signed 64-bit result at or past 2^63 is 0x7fff...f);
//   * a NaN to f16 or bf16 is 0x7fff (from an f64 to f16: sign, 0x7e00 and the payload's top ten bits); a NaN to f32 from f16 is
//     0x7fffffff, from f64 the narrowed payload; a NaN to f64 keeps its sign and payload, quieted; FRND of a NaN is 0x7fffffff /
//     0x7fff, or for an f64 the NaN quieted;
//   * F2F to f16 or bf16, and I2F to f16 or bf16, honour the rounding mode, and round once (I2F from the integer itself).
// `raw` is the source's bits in its own width (an f16's 16, taken from the half the instruction selects), `ssize` 1 f16, 2 f32, 3 f64.

// A half (or bf16) with a subnormal flushed to the zero of its sign, if `fz`.
inline uint16_t fz_half(uint16_t h, bool bf, bool fz) {
  return fz && (h & (bf ? 0x7f80u : 0x7c00u)) == 0 ? static_cast<uint16_t>(h & 0x8000u) : h;
}
inline double cv_value(uint64_t raw, unsigned ssize, bool ab, bool ng) {
  double x = ssize == 3 ? as_f64(raw) : ssize == 1 ? static_cast<double>(simd::f16_to_f32(static_cast<uint16_t>(raw))) : static_cast<double>(as_f32(static_cast<uint32_t>(raw)));
  if (x == x) {
    if (ab) x = std::fabs(x);
    if (ng) x = -x;
  }
  return x;
}

using simd::narrow_core;
using simd::narrow_from_double;
// A 64-bit integer magnitude to f16 or bf16, once, in mode `rnd`.
inline uint32_t narrow_from_int(bool neg, uint64_t mag, unsigned dsize, unsigned rnd) {
  const unsigned mb = dsize == 1 ? 10 : 7, eb = dsize == 1 ? 5 : 8;
  if (mag == 0) return 0;   // +0 (an integer zero has no sign)
  const int z = std::countl_zero(mag);
  return narrow_core(neg, mag << z, 63 - z, mb, eb, rnd);
}

inline uint64_t cv_f2i(uint64_t raw, unsigned ssize, bool ab, bool ng, bool fz, unsigned dsize, bool sgn, unsigned rnd) {
  if (fz && ssize == 2) raw = f32_bits(ftz(as_f32(static_cast<uint32_t>(raw))));
  double x = cv_value(raw, ssize, ab, ng);
  const unsigned bits = 8u << dsize;
  if (x != x) return (ssize == 3 || dsize == 3) ? uint64_t{1} << (bits - 1) : 0;
  switch (rnd) {
    case 0: x = std::nearbyint(x); break;
    case 1: x = std::floor(x); break;
    case 2: x = std::ceil(x); break;
    default: x = std::trunc(x); break;
  }
  if (sgn) {
    const double lim = std::ldexp(1.0, static_cast<int>(bits) - 1);
    const int64_t imax = bits == 64 ? INT64_MAX : (int64_t{1} << (bits - 1)) - 1;   // (2^63 - 1 is not a double)
    if (x <= -lim) return static_cast<uint64_t>(-imax - 1);
    if (x >= lim) return static_cast<uint64_t>(imax);
    return static_cast<uint64_t>(static_cast<int64_t>(x));
  }
  if (x <= 0) return 0;
  const double lim = std::ldexp(1.0, static_cast<int>(bits));
  if (x >= lim) return bits == 64 ? ~uint64_t{0} : (uint64_t{1} << bits) - 1;
  return static_cast<uint64_t>(x);
}

// F2F: the result's bits (a 64-bit pair for dsize 3). `dsize` 1 f16, 2 f32, 3 f64, 4 bf16.
inline uint64_t cv_f2f(uint64_t raw, unsigned ssize, bool ab, bool ng, unsigned dsize, unsigned rnd) {
  double x = cv_value(raw, ssize, ab, ng);
  if (x != x) {
    const uint64_t sign = ssize == 3 ? raw >> 63 : ssize == 2 ? (raw >> 31) & 1 : (raw >> 15) & 1;
    const uint64_t mant52 = ssize == 3 ? raw & ((uint64_t{1} << 52) - 1) : ssize == 2 ? (raw & 0x7fffff) << 29 : (raw & 0x3ff) << 42;
    switch (dsize) {
      case 3: return (sign << 63) | 0x7ff8000000000000ull | mant52;
      case 2: return ssize == 3 ? f32_bits(static_cast<float>(as_f64(raw))) : 0x7fffffffu;
      case 1: return ssize == 3 ? static_cast<uint64_t>((sign << 15) | 0x7e00u | (mant52 >> 42)) : 0x7fffu;
      default: return 0x7fffu;
    }
  }
  switch (dsize) {
    case 3: return f64_bits(x);
    case 2: return f32_bits(rounded(ssize == 3 ? rnd : 0u, [&] { return static_cast<float>(x); }));
    case 1: return rnd ? narrow_from_double(x, 1, rnd) : f64_to_half(x);
    default: return rnd ? narrow_from_double(x, 4, rnd) : f32_to_bf16(static_cast<float>(x));
  }
}

inline uint64_t cv_frnd(uint64_t raw, unsigned ssz, bool ab, bool ng, bool fz, unsigned dsz, unsigned rnd) {
  if (fz && ssz == 2) raw = f32_bits(ftz(as_f32(static_cast<uint32_t>(raw))));
  double x = cv_value(raw, ssz, ab, ng);
  if (x != x) {
    if (dsz == 3) {
      const uint64_t sign = ssz == 2 ? (raw >> 31) & 1 : (raw >> 15) & 1;
      const uint64_t b = ssz == 3 ? raw : (sign << 63) | (ssz == 2 ? (raw & 0x7fffff) << 29 : (raw & 0x3ff) << 42);
      return b | 0x7ff8000000000000ull;
    }
    return dsz == 1 ? 0x7fffu : 0x7fffffffu;
  }
  switch (rnd) {
    case 1: x = std::floor(x); break;
    case 2: x = std::ceil(x); break;
    case 3: x = std::trunc(x); break;
    default: x = std::nearbyint(x); break;
  }
  if (dsz == 3) return f64_bits(x);
  if (dsz == 1) return f64_to_half(x);
  const float f = static_cast<float>(x);
  return f32_bits(fz ? ftz(f) : f);
}

}  // namespace

// ---- fast paths -----------------------------------------------------------------
//
namespace {
// The host's rounding mode set to SASS's (0 RN, 1 RM, 2 RP, 3 RZ) for the life of the object: for a kernel's arithmetic, once for the 32
// lanes (the kernel is called through a pointer, so the compiler keeps its arithmetic between the constructor and the destructor).
//
// On x86-64 the arithmetic obeys the SSE control register (MXCSR) alone, so the scope reads and writes its rounding field (bits 13 and 14,
// which are exactly SASS's 0 RN, 1 RM, 2 RP, 3 RZ) and nothing else: libc's fesetround also loads the x87 control word and costs
// four times as much (interval: 23% of the program in fesetround/fegetround). The sticky flags and the x87 word are left as they are.
struct RoundingScope {
#if defined(__x86_64__)
  unsigned saved;
  explicit RoundingScope(unsigned rnd) : saved(_mm_getcsr()) {
    _mm_setcsr((saved & ~0x6000u) | ((rnd & 3u) << 13));
    asm volatile("" ::: "memory");
  }
  ~RoundingScope() {
    asm volatile("" ::: "memory");
    _mm_setcsr((_mm_getcsr() & ~0x6000u) | (saved & 0x6000u));
  }
#else
  int saved;
  explicit RoundingScope(unsigned rnd) : saved(std::fegetround()) {
    static const int modes[] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    std::fesetround(modes[rnd & 3]);
    asm volatile("" ::: "memory");
  }
  ~RoundingScope() {
    asm volatile("" ::: "memory");
    std::fesetround(saved);
  }
#endif
};

// FFMA2/FMUL2/FADD2 over the lanes in `ex`: the arithmetic of the PTX engine's f32x2 (vgpu/exec/f32x2.hpp), out of line so that
// nothing is hoisted past the RoundingScope of the caller.
[[gnu::noinline]] void f32x2_loop(exec::F32x2Op op, bool ftz, Mask ex, const uint64_t (*s)[32], uint64_t* r) {
  for (unsigned l = 0; l < 32; ++l)
    if ((ex >> l) & 1) r[l] = exec::f32x2_pair(op, ftz, s[0][l], s[1][l], s[2][l]);
}

// The conversion loops that depend on the host's rounding mode, out of line so that nothing is hoisted past the RoundingScope
// of their caller (the callee is opaque to it): the 32 lanes of an I2F, and a double narrowed to a float.
// I2F as exec_float computes it, lane by lane: the source is `v64[l]` (a 64-bit source) or `row[l]` (shifted down by
// `part_shift` for .H1/.B1-.B3), taken as a signed or unsigned integer of `ssize` (0 8 bits ... 3 64 bits), and converted to
// binary64 (dsize 3), binary16 (1), bfloat16 (4) or binary32 in the host's current rounding mode (the narrow formats from the
// float, as the general rule does).
[[gnu::noinline]] void i2f_wide_loop(unsigned dsize, unsigned ssize, bool sgn, unsigned part_shift, unsigned rnd, const uint64_t* v64,
                                     const uint32_t* row, uint32_t* lo, uint32_t* hi) {
  for (unsigned l = 0; l < 32; ++l) {
    uint64_t v = ssize == 3 ? v64[l] : row[l];
    v >>= part_shift;
    int64_t sv;
    switch (ssize) {
      case 0: sv = sgn ? static_cast<int8_t>(v) : static_cast<int64_t>(v & 0xff); break;
      case 1: sv = sgn ? static_cast<int16_t>(v) : static_cast<int64_t>(v & 0xffff); break;
      case 2: sv = sgn ? static_cast<int32_t>(v) : static_cast<int64_t>(v & 0xffffffff); break;
      default: sv = static_cast<int64_t>(v); break;
    }
    const bool u64 = ssize == 3 && !sgn;
    if (dsize == 3) {
      const double d = u64 ? static_cast<double>(v) : static_cast<double>(sv);
      const uint64_t b = f64_bits(d);
      lo[l] = static_cast<uint32_t>(b);
      hi[l] = static_cast<uint32_t>(b >> 32);
    } else if (dsize == 1 || dsize == 4) {   // f16 and bf16: once, from the integer, in the mode (an RTX 3060)
      const bool neg = !u64 && sv < 0;
      lo[l] = narrow_from_int(neg, u64 ? v : neg ? 0 - static_cast<uint64_t>(sv) : static_cast<uint64_t>(sv), dsize, rnd);
    } else {
      const float f = u64 ? static_cast<float>(v) : static_cast<float>(sv);
      lo[l] = f32_bits(f);
    }
  }
}

}  // namespace

// The instructions compiled kernels spend their time in -- IADD3, IMAD, LOP3,
// MOV and the f32 FFMA/FADD/FMUL -- in their plain forms: register, RZ,
// immediate or constant sources, a register destination, no carries, no
// rounding mode, no flush or saturation. Each source is resolved once per
// instruction (a register's 32 lanes, or one value for every lane) instead of
// once per lane, and the operation is decided once. Every other form returns
// false and takes the general path, which computes the same bits; the SASS
// suite runs both through every program.

bool Runner::fast_alu(Warp& w, const Instr& ins, Mask ex) {
  switch (ins.op) {
    case Op::IADD3: case Op::IMAD: case Op::LOP3: case Op::MOV: case Op::ISETP: case Op::FSETP:
    case Op::FSEL: case Op::FFMA: case Op::FADD: case Op::FMUL: case Op::LEA: case Op::SHF:
    case Op::DADD: case Op::DMUL: case Op::DFMA: break;
    case Op::PLOP3: case Op::SEL: case Op::POPC: case Op::BREV: case Op::FLO: case Op::IMNMX: case Op::IABS: case Op::P2R: return fast_wide(w, ins, ex);
    case Op::FMNMX: case Op::MUFU: case Op::I2FP: case Op::I2F: case Op::F2I: case Op::HADD2: case Op::HMUL2: case Op::HFMA2:
      return fast_float(w, ins, ex);
    case Op::PRMT: return fast_wide(w, ins, ex);
    case Op::DSETP: case Op::F2FP: case Op::F2F: case Op::FRND: case Op::HSETP2: case Op::HSET2: case Op::FCHK:
      return fast_float(w, ins, ex);
    default: return false;
  }
  if (ins.dst.empty()) return false;
  // Predicates as the warp holds them, one bit a lane: a source (PT, !Pn,
  // and a uniform one as all or nothing), and a destination written for the
  // executing lanes only. A uniform destination takes the general path.
  const auto pmask = [&](const Operand& o) -> Mask {
    Mask v;
    if (o.kind == Kind::UPred) v = (o.reg == kPT || w.up[o.reg]) ? kAll : 0;
    else v = o.reg == kPT ? kAll : w.p[o.reg];
    return o.neg ? ~v : v;
  };
  const auto pdst_ok = [&](const Operand& o) { return o.kind == Kind::Pred; };
  const auto setp = [&](const Operand& o, Mask v) {
    if (o.reg != kPT) w.p[o.reg] = (w.p[o.reg] & ~ex) | (v & ex);
  };
  const auto combine = [](unsigned bop, Mask r, Mask acc) -> Mask {
    return bop == 0 ? (r & acc) : bop == 1 ? (r | acc) : (r ^ acc);
  };
  if (ins.op == Op::ISETP) {
    const unsigned cmp = ins.f[0], bop = ins.f[2];
    const bool sgn = ins.f[1];
    if (ins.f[3]) return fast_wide(w, ins, ex);   // .EX
    if (ins.f[4] || ins.dst.size() < 2 || !pdst_ok(ins.dst[0]) || !pdst_ok(ins.dst[1]) || ins.src.size() < 3)
      return false;
    for (int i = 0; i < 2; ++i) {
      const Operand& o = ins.src[i];
      if (!(o.kind == Kind::Reg || o.kind == Kind::Imm || o.kind == Kind::CBank || o.kind == Kind::UReg)) return false;
    }
    Mask r = 0;
    if (simd::enabled() && cmp >= 1 && cmp <= 6) {
      // The SIMD kernel (vgpu/simd/simd.hpp: icmp_mask) over the sources as 32 lanes: a register's own, or the one
      // value an immediate, constant, uniform register or RZ is for every lane. SASS's LT EQ LE GT NE GE.
      alignas(32) uint32_t buf[2][32];
      const auto src32 = [&](const Operand& o, uint32_t* tmp) -> const uint32_t* {
        if (o.kind == Kind::Reg && o.reg != kRZ) return &w.reg(o.reg, 0);
        const uint32_t v = read32(w, o, 0);
        for (unsigned l = 0; l < 32; ++l) tmp[l] = v;
        return tmp;
      };
      static const unsigned kIntCmp[] = {0, 2, 0, 3, 4, 1, 5};   // simd::IntCmp of cmp 1..6: Lt Eq Le Gt Ne Ge
      r = simd::kernels().icmp_mask(kIntCmp[cmp], sgn, src32(ins.src[0], buf[0]), src32(ins.src[1], buf[1]), 32) & ex;
    } else {
      for (Mask m = ex; m; m &= m - 1) {
        const unsigned l = static_cast<unsigned>(std::countr_zero(m));
        const uint32_t a = read32(w, ins.src[0], l), b = read32(w, ins.src[1], l);
        if (sgn ? int_cmp(cmp, static_cast<int32_t>(a), static_cast<int32_t>(b)) : int_cmp(cmp, a, b)) r |= Mask{1} << l;
      }
    }
    const Mask acc = pmask(ins.src[2]);
    setp(ins.dst[0], combine(bop, r, acc));
    setp(ins.dst[1], combine(bop, ~r, acc));
    return true;
  }
  if (ins.op == Op::FSETP) {
    if (fast_float(w, ins, ex)) return true;   // the SIMD compare, if the form is one it takes
    const unsigned cmp = ins.f[0], bop = ins.f[1];
    const bool fz = ins.f[2];
    if (ins.dst.size() < 2 || !pdst_ok(ins.dst[0]) || !pdst_ok(ins.dst[1]) || ins.src.size() < 3) return false;
    for (int i = 0; i < 2; ++i) {
      const Operand& o = ins.src[i];
      if (!(o.kind == Kind::Reg || o.kind == Kind::Imm || o.kind == Kind::FImm || o.kind == Kind::CBank ||
            o.kind == Kind::UReg) || o.bnot)
        return false;
    }
    const auto fv = [&](const Operand& o, unsigned l) {
      float f = as_f32(read32(w, o, l));
      if (fz) f = ftz(f);
      if (o.abs) f = std::fabs(f);
      if (o.neg) f = -f;
      return f;
    };
    Mask r = 0;
    for (Mask m = ex; m; m &= m - 1) {
      const unsigned l = static_cast<unsigned>(std::countr_zero(m));
      if (float_cmp(cmp, fv(ins.src[0], l), fv(ins.src[1], l))) r |= Mask{1} << l;
    }
    const Mask acc = pmask(ins.src[2]);
    setp(ins.dst[0], combine(bop, r, acc));
    setp(ins.dst[1], combine(bop, ~r, acc));
    return true;
  }
  if (ins.op == Op::DADD || ins.op == Op::DMUL || ins.op == Op::DFMA) {
    // Double arithmetic, round to nearest, on a register pair: the operands as exec_float's f64src reads them
    // (a register's 32 lanes, or one value for every lane), then the operation over all lanes. The arithmetic is
    // simd::Kernels::dop_m (vgpu/simd/simd.hpp), the one implementation of these three operations: it also decides
    // which NaN a NaN operand gives. VGPU_SIMD=off sends them down exec_float's lane loop instead.
    if (!simd::enabled()) return false;
    const unsigned nsrc = ins.op == Op::DFMA ? 3 : 2;
    if (ins.guard_uniform || ins.dst[0].kind != Kind::Reg || ins.src.size() < nsrc) return false;
    for (unsigned i = 0; i < nsrc; ++i) {
      const Kind k = ins.src[i].kind;
      if (!(k == Kind::Reg || k == Kind::UReg || k == Kind::CBank || k == Kind::Imm || k == Kind::FImm)) return false;
    }
    // The sources that are one value for every lane, as 32 lanes (not cleared: only the ones filled below are read, and
    // the third is not read by DADD and DMUL).
    alignas(32) uint32_t tlo[3][32], thi[3][32];
    const uint32_t* lo[3] = {tlo[0], tlo[1], tlo[2]};
    const uint32_t* hi[3] = {thi[0], thi[1], thi[2]};
    unsigned mods = 0;   // dop_m's: bit 2i is |source i|, bit 2i + 1 is -source i
    for (unsigned i = 0; i < nsrc; ++i) {
      const Operand& o = ins.src[i];
      if (o.kind == Kind::Reg && o.reg != kRZ) {
        // The pair's two halves as 32-lane rows (the bounds are checked once, on both).
        lo[i] = &w.reg(o.reg, 0);
        hi[i] = &w.reg(o.reg + 1, 0);
      } else {
        // RZ, or an operand that is the same for every lane: its value, copied to all lanes (the modifiers are applied by the
        // kernel, as for a register, which keeps a NaN operand as it is).
        const uint64_t bits = o.kind == Kind::FImm && o.fwidth == 64 ? static_cast<uint64_t>(o.fbits) << 32 : read64(w, o, 0);
        for (unsigned l = 0; l < 32; ++l) {
          tlo[i][l] = static_cast<uint32_t>(bits);
          thi[i][l] = static_cast<uint32_t>(bits >> 32);
        }
      }
      mods |= (o.abs ? 1u : 0u) << (2 * i) | (o.neg ? 1u : 0u) << (2 * i + 1);
    }
    const Operand& d = ins.dst[0];
    if (d.reg == kRZ) return true;   // nothing is written to RZ
    uint32_t sink[32];   // R254's partner is RZ: its half of the result goes nowhere
    uint32_t* dlo = &w.reg(d.reg, 0);
    uint32_t* dhi = d.reg + 1 == kRZ ? sink : &w.reg(d.reg + 1, 0);
    if (ins.f[0]) {   // a directed rounding mode: the host's, around the call (the NaN rule is the same)
      RoundingScope scope(ins.f[0]);
      simd::kernels().dop_m(ins.op == Op::DADD ? 0 : ins.op == Op::DMUL ? 1 : 2, mods, dlo, dhi, lo[0], hi[0], lo[1], hi[1],
                            lo[2], hi[2], ex);
    } else {
      simd::kernels().dop_m(ins.op == Op::DADD ? 0 : ins.op == Op::DMUL ? 1 : 2, mods, dlo, dhi, lo[0], hi[0], lo[1], hi[1],
                            lo[2], hi[2], ex);
    }
    return true;
  }
  if (ins.dst[0].kind != Kind::Reg && !(ins.op == Op::LOP3 && ins.dst.size() == 2)) return false;
  const auto plain = [&](const Operand& o) {
    return o.kind == Kind::Reg || o.kind == Kind::Imm || o.kind == Kind::FImm || o.kind == Kind::CBank ||
           o.kind == Kind::UReg;
  };
  // Each source as 32 lanes: the register's own, or a copy -- a value
  // broadcast, or the register with its modifier applied -- so the loops
  // below have no branches in them.
  alignas(64) uint32_t buf[3][32];
  // (always_inline: called out of line, the modifier struct -- three bools, stored a byte at a time -- was read back
  // as one word, a store-forwarding stall that took a third of the time of the plain forms.)
  const auto lanes = [&](unsigned i, const Operand& o, auto modify) __attribute__((always_inline)) -> const uint32_t* {
    if (o.kind == Kind::Reg && o.reg != kRZ && !modify.active) return &w.reg(o.reg, 0);
    if (o.kind == Kind::Reg) {
      const uint32_t* r = o.reg == kRZ ? nullptr : &w.reg(o.reg, 0);
      for (unsigned l = 0; l < 32; ++l) buf[i][l] = modify(r ? r[l] : 0u);
    } else {
      const uint32_t v = modify(read32(w, o, 0));   // the same for every lane
      for (unsigned l = 0; l < 32; ++l) buf[i][l] = v;
    }
    return buf[i];
  };
  struct Same {
    bool active = false;
    uint32_t operator()(uint32_t v) const { return v; }
  };
  struct IntMod {   // -x as 0 - x, ~x, as ival applies them
    bool neg, bnot, active;
    uint32_t operator()(uint32_t v) const { if (neg) v = 0u - v; if (bnot) v = ~v; return v; }
  };
  struct FMod {     // |x| and -x on an f32's bits
    bool abs, neg, active;
    uint32_t operator()(uint32_t v) const { if (abs) v &= 0x7fffffffu; if (neg) v ^= 0x80000000u; return v; }
  };
  alignas(64) uint32_t r[32];
  // The lane loops below are SIMD kernels (vgpu/simd/simd.hpp) unless VGPU_SIMD=off; each gives the bits of the loop it
  // replaces, which stays as the other branch (tests/unit/test_simd.cpp).
  const simd::Kernels* const sk = simd::enabled() ? &simd::kernels() : nullptr;
  // Register `reg`'s executing lanes from `v`: all 32 as they are, else the others kept (a masked blend).
  const auto store_row = [&](unsigned reg, const uint32_t* v) {
    uint32_t* d = &w.reg(reg, 0);
    if (ex == kAll) {
      std::memcpy(d, v, 32 * sizeof(uint32_t));
    } else if (sk) {
      sk->blend_m(d, v, ex);
    } else {
      for (unsigned l = 0; l < 32; ++l)
        if ((ex >> l) & 1) d[l] = v[l];
    }
  };
  const auto store = [&](const Operand& dst) {
    if (dst.reg == kRZ) return;
    store_row(dst.reg, r);
  };
  switch (ins.op) {
    case Op::MOV: {
      if (ins.mnemonic != "MOV" || ins.f[1] || ins.f[0] != 0xf || ins.src.empty() || !plain(ins.src[0])) return false;
      const uint32_t* a = lanes(0, ins.src[0], Same{});
      for (unsigned l = 0; l < 32; ++l) r[l] = a[l];
      store(ins.dst[0]);
      return true;
    }
    case Op::IADD3: {
      if (ins.f[1] || ins.src.size() < 3) return false;
      if (ins.f[0]) return fast_wide(w, ins, ex);   // .X
      for (size_t i = 1; i < ins.dst.size(); ++i)   // carry-outs other than PT
        if (!(ins.dst[i].kind == Kind::Pred && ins.dst[i].reg == kPT)) return fast_wide(w, ins, ex);
      const uint32_t* s[3];
      for (unsigned i = 0; i < 3; ++i) {
        const Operand& o = ins.src[i];
        if (!plain(o)) return false;
        // As its bits are added: a negated source as its complement plus one
        // (the one added below), a ~ one as its complement.
        s[i] = lanes(i, o, IntMod{false, o.neg || o.bnot, o.neg || o.bnot});
      }
      const uint32_t add = (ins.src[0].neg ? 1u : 0u) + (ins.src[1].neg ? 1u : 0u) + (ins.src[2].neg ? 1u : 0u);
      if (sk) sk->iadd3(r, s[0], s[1], s[2], add);
      else for (unsigned l = 0; l < 32; ++l) r[l] = s[0][l] + s[1][l] + s[2][l] + add;
      store(ins.dst[0]);
      return true;
    }
    case Op::IMAD: {
      const unsigned kind = ins.f[0];
      if (kind == 0x25 || kind == 0x27) return fast_wide(w, ins, ex);   // IMAD.WIDE, IMAD.HI
      if (ins.f[2] || ins.dst.size() > 1) return fast_wide(w, ins, ex);   // .X, a carry out
      if (ins.src.size() < 3) return false;
      // IMAD.MOV (RZ * RZ + c) and the like: a zero factor leaves the addend.
      const auto zero = [](const Operand& o) {
        return !o.bnot && ((o.kind == Kind::Reg && o.reg == kRZ) || (o.kind == Kind::Imm && o.imm == 0));
      };
      if ((zero(ins.src[0]) || zero(ins.src[1])) && plain(ins.src[2])) {
        const Operand& o = ins.src[2];
        const uint32_t* c = lanes(2, o, IntMod{o.neg, o.bnot, o.neg || o.bnot});
        for (unsigned l = 0; l < 32; ++l) r[l] = c[l];
        store(ins.dst[0]);
        return true;
      }
      const uint32_t* s[3];
      for (unsigned i = 0; i < 3; ++i) {
        const Operand& o = ins.src[i];
        if (!plain(o)) return false;
        s[i] = lanes(i, o, IntMod{o.neg, o.bnot, o.neg || o.bnot});
      }
      if (sk) sk->imad(r, s[0], s[1], s[2]);
      else for (unsigned l = 0; l < 32; ++l) r[l] = s[0][l] * s[1][l] + s[2][l];
      store(ins.dst[0]);
      return true;
    }
    case Op::LOP3: {
      const bool has_p = ins.dst.size() > 1;
      if (has_p && (ins.dst.size() != 2 || !pdst_ok(ins.dst[0]) || ins.dst[1].kind != Kind::Reg)) return false;
      if (ins.src.size() < (has_p ? 5u : 3u)) return false;
      const uint32_t* s[3];
      for (unsigned i = 0; i < 3; ++i) {
        if (!plain(ins.src[i])) return false;
        s[i] = lanes(i, ins.src[i], Same{});
      }
      const unsigned lut = ins.f[0];
      if (sk) {
        sk->lop3(r, s[0], s[1], s[2], lut);
      } else {
        for (unsigned l = 0; l < 32; ++l) r[l] = 0;
        for (unsigned t = 0; t < 8; ++t) {   // each minterm of the table, over every lane
          if (!((lut >> t) & 1)) continue;
          const uint32_t ma = (t & 4) ? 0u : ~0u, mb = (t & 2) ? 0u : ~0u, mc = (t & 1) ? 0u : ~0u;
          for (unsigned l = 0; l < 32; ++l) r[l] |= (s[0][l] ^ ma) & (s[1][l] ^ mb) & (s[2][l] ^ mc);
        }
      }
      if (has_p) {
        Mask pm = 0;
        if (sk) {   // the lanes whose result is not zero, or is all ones (.PAND)
          pm = static_cast<Mask>(sk->icmp_mask(ins.f[1] ? 0 : 1, false, r, ins.f[1] ? kOnes32.data() : kZeros32.data(), 32));
        } else {
          for (unsigned l = 0; l < 32; ++l)
            if (ins.f[1] ? r[l] == kAll : r[l] != 0) pm |= Mask{1} << l;
        }
        if (!ins.f[1]) pm |= pmask(ins.src[4]);   // ORed with the predicate operand, as the general path does
        setp(ins.dst[0], pm);
      }
      store(has_p ? ins.dst[1] : ins.dst[0]);
      return true;
    }
    case Op::LEA: {   // (a << s) + b, with .HI, .SX32, .X and the carry out as the general rule has them
      const bool hi = ins.f[0], x = ins.f[1], sx32 = ins.f[2];
      const unsigned sh = ins.f[3];
      const bool three = hi && !sx32;   // the third source is the high word
      const size_t pidx = three ? 4 : 3;
      if (ins.src.size() < (x ? pidx + 1 : pidx) || ins.dst.size() > 2) return false;
      if (ins.dst.size() == 2 && !pdst_ok(ins.dst[1])) return false;
      if (!plain(ins.src[0]) || !plain(ins.src[1]) || ins.src[0].neg || ins.src[0].bnot) return false;
      if (three && (!plain(ins.src[2]) || ins.src[2].neg || ins.src[2].bnot)) return false;
      const Mask cin = x ? pmask(ins.src[pidx]) : 0;
      const uint32_t* a = lanes(0, ins.src[0], Same{});
      const uint32_t* b = lanes(1, ins.src[1], IntMod{ins.src[1].neg, ins.src[1].bnot, ins.src[1].neg || ins.src[1].bnot});
      const uint32_t* top = three ? lanes(2, ins.src[2], Same{}) : nullptr;
      Mask carry = 0;
      if (sk) {
        // The shift by the funnel-shift kernel (a left shift of the word, or of the 64-bit (top:a) with the high word kept),
        // then the sum and its carry out by the three-way add.
        alignas(32) uint32_t nsh[32], shifted[32], sign[32];
        for (unsigned l = 0; l < 32; ++l) nsh[l] = sh;
        if (!hi) {
          sk->shf(shifted, a, nsh, kZeros32.data(), 3, false, false, false);
        } else {
          if (!three)
            for (unsigned l = 0; l < 32; ++l) sign[l] = static_cast<uint32_t>(static_cast<int32_t>(a[l]) >> 31);
          sk->shf(shifted, a, nsh, three ? top : sign, 1, false, false, true);
        }
        if (!x && ins.dst.size() == 1) {
          sk->iadd3(r, shifted, b, kZeros32.data(), 0);
        } else {
          uint32_t g1, g2;
          sk->iadd3x(r, shifted, b, kZeros32.data(), 0, static_cast<uint32_t>(cin), 0, &g1, &g2);
          carry = g1;
          // -0 is ~0 + 1: it carries out (see the general rule).
          if (ins.src[1].neg) carry |= static_cast<Mask>(sk->icmp_mask(0, false, b, kZeros32.data(), 32));
        }
        store(ins.dst[0]);
        if (ins.dst.size() == 2) setp(ins.dst[1], carry);
        return true;
      }
      for (unsigned l = 0; l < 32; ++l) {
        uint32_t shifted;
        if (!hi) {
          shifted = sh >= 32 ? 0 : a[l] << sh;
        } else {
          const uint32_t t = three ? top[l] : static_cast<uint32_t>(static_cast<int32_t>(a[l]) >> 31);
          shifted = static_cast<uint32_t>(((a[l] | (static_cast<uint64_t>(t) << 32)) << sh) >> 32);
        }
        uint64_t sum = static_cast<uint64_t>(shifted) + b[l] + ((cin >> l) & 1);
        if (ins.src[1].neg && b[l] == 0) sum += uint64_t{1} << 32;   // -0 is ~0 + 1: it carries out (see the general rule)
        r[l] = static_cast<uint32_t>(sum);
        carry |= static_cast<Mask>(sum >> 32 != 0) << l;
      }
      store(ins.dst[0]);
      if (ins.dst.size() == 2) setp(ins.dst[1], carry);
      return true;
    }
    case Op::SHF: {   // a funnel shift of (src2:src0) by src1, as the general rule computes it
      if (ins.dst.size() != 1 || ins.src.size() < 3) return false;
      for (int i = 0; i < 3; ++i)
        if (!plain(ins.src[i]) || ins.src[i].neg || ins.src[i].bnot) return false;
      const unsigned type = ins.f[0];   // 0 S64, 1 U64, 2 S32, 3 U32
      const bool wrap = ins.f[1], right = ins.f[2], hi = ins.f[3];
      const bool is64 = type < 2, sgn = type == 0 || type == 2;
      const uint32_t width = is64 ? 64 : 32;
      const uint32_t* lo = lanes(0, ins.src[0], Same{});
      const uint32_t* n = lanes(1, ins.src[1], Same{});
      const uint32_t* top = lanes(2, ins.src[2], Same{});
      if (sk) {
        sk->shf(r, lo, n, top, type, wrap, right, hi);
        store(ins.dst[0]);
        return true;
      }
      for (unsigned l = 0; l < 32; ++l) {
        const uint64_t v = lo[l] | (static_cast<uint64_t>(top[l]) << 32);
        const uint32_t k = wrap ? n[l] % width : std::min(n[l], width);
        uint64_t x;
        if (!right) x = k >= 64 ? 0 : v << k;
        else if (sgn) x = static_cast<uint64_t>(static_cast<int64_t>(v) >> std::min(k, 63u));
        else x = k >= 64 ? 0 : v >> k;
        r[l] = static_cast<uint32_t>(hi ? x >> 32 : x);
      }
      store(ins.dst[0]);
      return true;
    }
    case Op::FSEL: {
      if (ins.src.size() < 3 || ins.dst.size() != 1) return false;
      if (!plain(ins.src[0]) || !plain(ins.src[1]) || ins.src[0].bnot || ins.src[1].bnot) return false;
      const uint32_t* a = lanes(0, ins.src[0], FMod{ins.src[0].abs, ins.src[0].neg, ins.src[0].abs || ins.src[0].neg});
      const uint32_t* b = lanes(1, ins.src[1], FMod{ins.src[1].abs, ins.src[1].neg, ins.src[1].abs || ins.src[1].neg});
      const Mask p = pmask(ins.src[2]);
      for (unsigned l = 0; l < 32; ++l) r[l] = ((p >> l) & 1) ? a[l] : b[l];
      store(ins.dst[0]);
      return true;
    }
    case Op::FFMA: case Op::FADD: case Op::FMUL: {
      const unsigned nsrc = ins.op == Op::FFMA ? 3 : 2;
      if (ins.f[0] || ins.f[1] || ins.f[2]) return fast_float(w, ins, ex);   // a rounding mode, .FTZ, .SAT
      if (ins.f[0] || ins.f[1] || ins.f[2] || (ins.op == Op::FMUL && ins.f[4] != 4) || ins.src.size() < nsrc)
        return false;
      const uint32_t* s[3];
      for (unsigned i = 0; i < nsrc; ++i) {
        const Operand& o = ins.src[i];
        if (!plain(o) || o.bnot) return false;
        s[i] = lanes(i, o, FMod{o.abs, o.neg, o.abs || o.neg});
      }
      const auto out = [](float v) { return v != v ? 0x7fffffffu : f32_bits(v); };
      if (sk) {
        if (ins.op == Op::FFMA) sk->ffma(r, s[0], s[1], s[2]);
        else if (ins.op == Op::FADD) sk->fadd(r, s[0], s[1]);
        else sk->fmul(r, s[0], s[1]);
      } else if (ins.op == Op::FFMA)
        for (unsigned l = 0; l < 32; ++l) r[l] = out(std::fma(as_f32(s[0][l]), as_f32(s[1][l]), as_f32(s[2][l])));
      else if (ins.op == Op::FADD)
        for (unsigned l = 0; l < 32; ++l) r[l] = out(as_f32(s[0][l]) + as_f32(s[1][l]));
      else
        for (unsigned l = 0; l < 32; ++l) r[l] = out(as_f32(s[0][l]) * as_f32(s[1][l]));
      store(ins.dst[0]);
      return true;
    }
    default: return false;
  }
}

// The forms of fast_alu that take more than 32 bits or more than one predicate: IADD3 with carries in or out, IMAD.WIDE,
// ISETP.EX, PLOP3. (Apart from fast_alu so that the plain forms keep the code they had: it is entered once per
// instruction.) Each computes what the general rule of exec_int does, over the 32 lanes at once with the kernels of
// vgpu/simd/simd.hpp (iadd3x, imad_wide, icmp_mask) or on the predicates' bit masks; a form not handled here returns
// false and takes the general path. VGPU_SIMD=off sends all of them there.
bool Runner::fast_wide(Warp& w, const Instr& ins, Mask ex) {
  if (ins.dst.empty()) return false;
  const auto pmask = [&](const Operand& o) -> Mask {
    Mask v;
    if (o.kind == Kind::UPred) v = (o.reg == kPT || w.up[o.reg]) ? kAll : 0;
    else v = o.reg == kPT ? kAll : w.p[o.reg];
    return o.neg ? ~v : v;
  };
  const auto is_pred = [](const Operand& o) { return o.kind == Kind::Pred || o.kind == Kind::UPred; };
  const auto setp = [&](const Operand& o, Mask v) {
    if (o.reg != kPT) w.p[o.reg] = (w.p[o.reg] & ~ex) | (v & ex);
  };
  const auto plain = [&](const Operand& o) {
    return o.kind == Kind::Reg || o.kind == Kind::Imm || o.kind == Kind::FImm || o.kind == Kind::CBank ||
           o.kind == Kind::UReg;
  };
  const simd::Kernels* const sk = simd::enabled() ? &simd::kernels() : nullptr;
  // Register `reg`'s executing lanes from `v`; the others are kept.
  const auto store_row = [&](unsigned reg, const uint32_t* v) {
    uint32_t* d = &w.reg(reg, 0);
    if (ex == kAll) std::memcpy(d, v, 32 * sizeof(uint32_t));
    else sk->blend_m(d, v, ex);
  };
  // A source as 32 lanes: the register's own, or its value for every lane -- with the modifiers applied as ival applies them
  // (negated, then complemented) if `mods`, else as read32 gives it.
  alignas(32) uint32_t buf[3][32];
  const auto lanes = [&](unsigned i, const Operand& o, bool mods = true) -> const uint32_t* {
    const bool reg = o.kind == Kind::Reg && o.reg != kRZ;
    const bool neg = mods && o.neg, bnot = mods && o.bnot;
    if (reg && !neg && !bnot) return &w.reg(o.reg, 0);
    const uint32_t* row = reg ? &w.reg(o.reg, 0) : nullptr;
    const uint32_t one = reg || o.kind == Kind::Reg ? 0u : read32(w, o, 0);   // (RZ is zero, the rest the same for every lane)
    const uint32_t negm = neg ? ~0u : 0u, notm = bnot ? ~0u : 0u;
    uint32_t* const out = buf[i];
    for (unsigned l = 0; l < 32; ++l) {
      const uint32_t v = row ? row[l] : one;
      out[l] = (((0u - v) & negm) | (v & ~negm)) ^ notm;   // -v where negated
    }
    return out;
  };
  switch (ins.op) {
    case Op::P2R: {
      // The seven predicates of each lane (P0 in bit 0) merged into a byte of a register under a mask: Rd = (Ra & ~m) | (bits & m),
      // m = mask << (8 * byte).
      if (!sk || ins.guard_uniform || ins.dst.size() != 1 || ins.dst[0].kind != Kind::Reg || ins.src.size() < 3 || !plain(ins.src[1]) ||
          !plain(ins.src[2]))
        return false;
      const uint32_t* base = lanes(0, ins.src[1], false);
      const uint32_t* msk = lanes(1, ins.src[2], false);
      const unsigned shift = 8 * ins.f[0];
      alignas(32) uint32_t r[32];
      for (unsigned l = 0; l < 32; ++l) {
        uint32_t bits = 0;
        for (unsigned i = 0; i < 7; ++i) bits |= ((w.p[i] >> l) & 1u) << i;
        const uint32_t m = msk[l] << shift;
        r[l] = (base[l] & ~m) | ((bits << shift) & m);
      }
      if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
      return true;
    }
    case Op::IMNMX: {
      // 32-bit min / max, the predicate choosing the minimum per lane (sm_120's 64-bit form, with three results, is left to the
      // general rule). The operands as read32 gives them: their modifiers do not apply.
      if (!sk || ins.guard_uniform || ins.f[1] || ins.dst.size() != 1 || ins.dst[0].kind != Kind::Reg || ins.src.size() < 3 || !plain(ins.src[0]) ||
          !plain(ins.src[1]) || !is_pred(ins.src[2]))
        return false;
      const uint32_t* a = lanes(0, ins.src[0], false);
      const uint32_t* b = lanes(1, ins.src[1], false);
      const uint64_t p = pmask(ins.src[2]);
      alignas(32) uint32_t r[32];
      sk->ibin_m(static_cast<unsigned>(simd::IntBin::Min), ins.f[0] != 0, r, a, b, p, 32);
      sk->ibin_m(static_cast<unsigned>(simd::IntBin::Max), ins.f[0] != 0, r, a, b, ~p & 0xffffffffull, 32);
      if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
      return true;
    }
    case Op::IABS: {
      if (!sk || ins.guard_uniform || ins.dst.size() != 1 || ins.dst[0].kind != Kind::Reg || ins.src.empty() || !plain(ins.src[0]))
        return false;
      const uint32_t* a = lanes(0, ins.src[0], false);
      alignas(32) uint32_t r[32];
      for (unsigned l = 0; l < 32; ++l) {
        const int32_t v = static_cast<int32_t>(a[l]);
        r[l] = static_cast<uint32_t>(v < 0 ? 0u - static_cast<uint32_t>(v) : static_cast<uint32_t>(v));
      }
      if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
      return true;
    }
    case Op::SEL: {   // a where the predicate holds, else b (the 32-bit form)
      if (!sk || ins.f[0] || ins.dst[0].kind != Kind::Reg || ins.src.size() < 3 || !plain(ins.src[0]) || !plain(ins.src[1]) ||
          !is_pred(ins.src[2]))
        return false;
      const uint32_t* a = lanes(0, ins.src[0], false);
      const uint32_t* b = lanes(1, ins.src[1], false);
      alignas(32) uint32_t r[32];
      std::memcpy(r, b, sizeof r);
      sk->blend_m(r, a, pmask(ins.src[2]));
      if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
      return true;
    }
    case Op::PRMT: {
      // Byte permute: Rd = bytes of (Rc : Ra) picked by the nibbles of Rb. The default mode is a SIMD kernel, the other modes the
      // executor's rule lane by lane (without the operand reads of the general path).
      if (!sk || ins.src.size() < 3 || ins.dst.size() != 1 || ins.dst[0].kind != Kind::Reg || !plain(ins.src[0]) ||
          !plain(ins.src[1]) || !plain(ins.src[2]))
        return false;
      const uint32_t* a = lanes(0, ins.src[0], false);
      const uint32_t* sel = lanes(1, ins.src[1], false);
      const uint32_t* b = lanes(2, ins.src[2], false);
      alignas(32) uint32_t r[32];
      if (ins.f[0] == 0) {
        sk->prmt0(r, a, b, sel);
      } else {
        for (unsigned l = 0; l < 32; ++l) r[l] = prmt(a[l], b[l], sel[l], ins.f[0]);
      }
      if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
      return true;
    }
    case Op::POPC: case Op::BREV: case Op::FLO: {
      // The population count, the bit reversal, the index of the highest set bit: POPC and FLO take their operand as ival
      // gives it (negated or complemented), BREV as it is.
      const Operand& d = ins.dst.back();
      if (!sk || ins.src.empty() || !plain(ins.src[0]) || d.kind != Kind::Reg || (ins.op != Op::FLO && ins.dst.size() != 1))
        return false;
      const unsigned kind = ins.op == Op::POPC ? 0 : ins.op == Op::BREV ? 1 : 2 + (ins.f[0] ? 1u : 0u) + (ins.f[1] ? 2u : 0u);
      const uint32_t* a = lanes(0, ins.src[0], ins.op != Op::BREV);
      alignas(32) uint32_t r[32];
      sk->lane_unary(kind, r, a);
      if (d.reg != kRZ) store_row(d.reg, r);
      return true;
    }
    case Op::PLOP3: {
      // Two predicates from a truth table over three: the lanes as bit masks, one minterm of the table at a time. Both
      // answers are worked out before either is written (a destination may be a source).
      if (ins.f[2] || ins.dst.size() < 2 || ins.src.size() < 3 || ins.dst[0].kind != Kind::Pred || ins.dst[1].kind != Kind::Pred)
        return false;
      Mask in[3];
      for (int i = 0; i < 3; ++i) {
        if (!is_pred(ins.src[i])) return false;
        in[i] = pmask(ins.src[i]);
      }
      Mask r0 = 0, r1 = 0;
      for (unsigned t = 0; t < 8; ++t) {
        const bool b0 = (ins.f[0] >> t) & 1, b1 = (ins.f[1] >> t) & 1;
        if (!b0 && !b1) continue;
        const Mask term = ((t & 4) ? in[0] : ~in[0]) & ((t & 2) ? in[1] : ~in[1]) & ((t & 1) ? in[2] : ~in[2]);
        if (b0) r0 |= term;
        if (b1) r1 |= term;
      }
      setp(ins.dst[0], r0);
      setp(ins.dst[1], r1);
      return true;
    }
    case Op::ISETP: {
      // .EX: the high words of a 64-bit compare; the low words' answer is the predicate in src[3]. Where the high words are
      // equal the answer is the low words'; where they differ it is the high words' own compare (for == that is false,
      // for != true, so the rule needs no case of its own).
      const unsigned cmp = ins.f[0], bop = ins.f[2];
      const bool sgn = ins.f[1];
      if (!sk || !ins.f[3] || ins.f[4] || cmp < 1 || cmp > 6 || ins.dst.size() < 2 || ins.dst[0].kind != Kind::Pred ||
          ins.dst[1].kind != Kind::Pred || ins.src.size() < 4 || !is_pred(ins.src[2]) || !is_pred(ins.src[3]))
        return false;
      for (int i = 0; i < 2; ++i) {
        const Operand& o = ins.src[i];
        if (!(o.kind == Kind::Reg || o.kind == Kind::Imm || o.kind == Kind::CBank || o.kind == Kind::UReg)) return false;
      }
      alignas(32) uint32_t tmp[2][32];
      const auto src32 = [&](const Operand& o, uint32_t* t) -> const uint32_t* {
        if (o.kind == Kind::Reg && o.reg != kRZ) return &w.reg(o.reg, 0);
        const uint32_t v = read32(w, o, 0);
        for (unsigned l = 0; l < 32; ++l) t[l] = v;
        return t;
      };
      static const unsigned kIntCmp[] = {0, 2, 0, 3, 4, 1, 5};   // simd::IntCmp of cmp 1..6: Lt Eq Le Gt Ne Ge
      const uint32_t* const sa = src32(ins.src[0], tmp[0]);
      const uint32_t* const sb = src32(ins.src[1], tmp[1]);
      const Mask hi = static_cast<Mask>(sk->icmp_mask(kIntCmp[cmp], sgn, sa, sb, 32));
      const Mask eq = static_cast<Mask>(sk->icmp_mask(0, sgn, sa, sb, 32));
      const Mask r = (eq & pmask(ins.src[3])) | (~eq & hi);
      const Mask acc = pmask(ins.src[2]);
      const auto combine = [](unsigned b, Mask x, Mask a) -> Mask { return b == 0 ? (x & a) : b == 1 ? (x | a) : (x ^ a); };
      setp(ins.dst[0], combine(bop, r, acc));
      setp(ins.dst[1], combine(bop, ~r, acc));
      return true;
    }
    case Op::IADD3: {
      // .X adds two carries in (src[3], src[4]); the carry-outs (dst[1], dst[2]) count the overflow, 0 to 3, between them.
      const bool x = ins.f[0];
      if (!sk || ins.f[1] || ins.src.size() < (x ? 5u : 3u) || ins.dst.size() > 3 || ins.dst[0].kind != Kind::Reg) return false;
      if (x && !(is_pred(ins.src[3]) && is_pred(ins.src[4]))) return false;
      for (size_t i = 1; i < ins.dst.size(); ++i)
        if (ins.dst[i].kind != Kind::Pred) return false;
      for (unsigned i = 0; i < 3; ++i)
        if (!plain(ins.src[i])) return false;
      // Each operand is added as its bits, a negated one as its complement plus one.
      const uint32_t* s[3];
      uint32_t add = 0;
      for (unsigned i = 0; i < 3; ++i) {
        const Operand& o = ins.src[i];
        Operand m = o;   // (complemented for a negated or ~ source, the one added below)
        m.neg = false;
        m.bnot = o.neg || o.bnot;
        s[i] = lanes(i, m);
        if (o.neg) ++add;
      }
      alignas(32) uint32_t r[32];
      uint32_t ge1, ge2;
      sk->iadd3x(r, s[0], s[1], s[2], add, x ? static_cast<uint32_t>(pmask(ins.src[3])) : 0u,
                 x ? static_cast<uint32_t>(pmask(ins.src[4])) : 0u, &ge1, &ge2);
      if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
      if (ins.dst.size() > 1) setp(ins.dst[1], ge1);
      if (ins.dst.size() > 2) setp(ins.dst[2], ge2);
      return true;
    }
    case Op::IMAD: {
      // IMAD.WIDE[.X] (0x25): a 64-bit register pair = a * b + a 64-bit addend (+ a carry in), the carry out of the 64-bit sum
      // in dst[1]. IMAD.HI[.X] (0x27): the same sum, only its high word is written. Taken here for an addend that is a
      // register pair as it is, or the same for every lane.
      const unsigned kind = ins.f[0];
      const bool sgn = ins.f[1], x = ins.f[2];
      if (!sk || ins.dst.size() > 2 || ins.dst[0].kind != Kind::Reg || ins.src.size() < (x ? 4u : 3u)) return false;
      if (kind != 0x25 && kind != 0x27) {
        // IMAD[.X]: a * b + c (+ a carry in) in 32 bits, the carry out of the 33-bit sum in dst[1]: the low product, then the three-way add.
        if (ins.dst.size() == 2 && ins.dst[1].kind != Kind::Pred) return false;
        if (x && !is_pred(ins.src[3])) return false;
        for (int i = 0; i < 3; ++i)
          if (!plain(ins.src[i])) return false;
        const uint32_t* ia = lanes(0, ins.src[0]);
        const uint32_t* ib = lanes(1, ins.src[1]);
        const uint32_t* ic = lanes(2, ins.src[2]);
        alignas(32) uint32_t prod[32], r[32];
        sk->imad(prod, ia, ib, kZeros32.data());
        uint32_t ge1, ge2;
        sk->iadd3x(r, prod, ic, kZeros32.data(), 0, x ? static_cast<uint32_t>(pmask(ins.src[3])) : 0u, 0, &ge1, &ge2);
        if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
        if (ins.dst.size() == 2) setp(ins.dst[1], ge1);
        return true;
      }
      if (kind != 0x25 && kind != 0x27) return false;
      if (ins.dst.size() == 2 && ins.dst[1].kind != Kind::Pred) return false;
      if (x && !is_pred(ins.src[3])) return false;
      for (int i = 0; i < 3; ++i)
        if (!plain(ins.src[i])) return false;
      const Operand& co = ins.src[2];
      if (co.kind == Kind::Reg && co.reg != kRZ && (co.neg || (kind == 0x25 && co.bnot))) return false;
      const uint32_t* s[2] = {lanes(0, ins.src[0]), lanes(1, ins.src[1])};
      alignas(32) uint32_t clo_b[32], chi_b[32];
      const uint32_t *clo, *chi;
      if (co.kind == Kind::Reg && co.reg != kRZ) {
        clo = &w.reg(co.reg, 0);
        chi = &w.reg(co.reg + 1, 0);
      } else {
        uint64_t c;   // the same for every lane
        if (kind == 0x25) {
          c = read64(w, co, 0);
          if (co.neg) c = 0 - c;
          if (co.bnot) c = ~c;
        } else if (co.kind == Kind::Reg || co.kind == Kind::UReg) {
          c = read64(w, co, 0);
          if (co.neg) c = 0 - c;
        } else {   // a 32-bit addend, extended to 64 bits as the product is
          uint32_t v = read32(w, co, 0);
          if (co.neg) v = 0u - v;
          if (co.bnot) v = ~v;
          c = sgn ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v))) : v;
        }
        for (unsigned l = 0; l < 32; ++l) {
          clo_b[l] = static_cast<uint32_t>(c);
          chi_b[l] = static_cast<uint32_t>(c >> 32);
        }
        clo = clo_b;
        chi = chi_b;
      }
      alignas(32) uint32_t rlo[32], rhi[32];
      uint32_t carry;
      sk->imad_wide(rlo, rhi, s[0], s[1], clo, chi, sgn, x ? static_cast<uint32_t>(pmask(ins.src[3])) : 0u, &carry);
      const Operand& d = ins.dst[0];
      if (kind == 0x27) {
        if (d.reg != kRZ) store_row(d.reg, rhi);
      } else if (d.reg != kRZ) {
        store_row(d.reg, rlo);
        if (d.reg + 1 != kRZ) store_row(d.reg + 1, rhi);   // (R254's partner is RZ)
      }
      if (ins.dst.size() == 2) setp(ins.dst[1], carry);
      return true;
    }
    default: return false;
  }
}

// The float forms of the 32-lane path that fast_alu does not take itself: FFMA, FADD and FMUL with .FTZ or .SAT, FSETP,
// FMNMX, MUFU, the conversions (I2F/I2FP from 8 to 64 bits, F2I to 8 to 64 bits, F2F, FRND, in any rounding mode the general rule
// honours), HSET2/HSETP2 and the bfloat16 HFMA2. The same rules as exec_float's, over the 32 lanes at once with the kernels of
// vgpu/simd/simd.hpp (ffma_x, fadd_x, fmul_x, fcmp_mask, fmnmx, mufu, i2f, f2i, hfma2_bf_m) or in plain loops over the registers' rows
// (the wide conversions: the work is the operand decoding the general rule repeats a lane at a time); a form not handled here returns
// false and takes the general path. Where the general rule departs from an RTX 3060 (see the comments at the returns), the form is
// left to it, so that a change to the rule is made in one place. A source's |x| and -x are applied to the bits before the kernel flushes: a flush keeps the sign of
// a subnormal, so flush-then-modify and modify-then-flush give the same bits.
bool Runner::fast_float(Warp& w, const Instr& ins, Mask ex) {
  const simd::Kernels* const sk = simd::enabled() ? &simd::kernels() : nullptr;
  if (!sk || ins.dst.empty() || ins.guard_uniform) return false;
  const auto pmask = [&](const Operand& o) -> Mask {
    Mask v;
    if (o.kind == Kind::UPred) v = (o.reg == kPT || w.up[o.reg]) ? kAll : 0;
    else v = o.reg == kPT ? kAll : w.p[o.reg];
    return o.neg ? ~v : v;
  };
  const auto is_pred = [](const Operand& o) { return o.kind == Kind::Pred || o.kind == Kind::UPred; };
  const auto setp = [&](const Operand& o, Mask v) {
    if (o.reg != kPT) w.p[o.reg] = (w.p[o.reg] & ~ex) | (v & ex);
  };
  const auto plain = [](const Operand& o) {
    return o.kind == Kind::Reg || o.kind == Kind::Imm || o.kind == Kind::FImm || o.kind == Kind::CBank || o.kind == Kind::UReg;
  };
  const auto store_row = [&](unsigned reg, const uint32_t* v) {
    uint32_t* d = &w.reg(reg, 0);
    if (ex == kAll) std::memcpy(d, v, 32 * sizeof(uint32_t));
    else sk->blend_m(d, v, ex);
  };
  // A source as 32 lanes of float bits: the register's own, or its value for every lane, with |x| and -x applied if `mods`.
  alignas(32) uint32_t buf[3][32];
  const auto lanes = [&](unsigned i, const Operand& o, bool mods) -> const uint32_t* {
    const bool reg = o.kind == Kind::Reg && o.reg != kRZ;
    const bool ab = mods && o.abs, ng = mods && o.neg;
    if (reg && !ab && !ng) return &w.reg(o.reg, 0);
    const uint32_t* row = reg ? &w.reg(o.reg, 0) : nullptr;
    const uint32_t one = reg || o.kind == Kind::Reg ? 0u : read32(w, o, 0);
    const uint32_t absm = ab ? 0x7fffffffu : ~0u, negm = ng ? 0x80000000u : 0u;
    uint32_t* const out = buf[i];
    for (unsigned l = 0; l < 32; ++l) out[l] = ((row ? row[l] : one) & absm) ^ negm;
    return out;
  };
  // 64-bit sources and results (binary64 and 64-bit integers as register pairs, for F2F, F2I, I2F and FRND): a source as 32
  // 64-bit lanes -- a register pair's own two rows, or the one value (read64, or an FImm of 64 bits as exec_float's f64src reads
  // it) for every lane -- with |x| and -x on the sign bit if `mods`; a result as the two rows of its pair (R254's partner is RZ).
  const auto wide_ok = [](const Operand& o) {
    return o.kind == Kind::Reg || o.kind == Kind::UReg || o.kind == Kind::CBank || o.kind == Kind::Imm || o.kind == Kind::FImm;
  };
  const auto pair64 = [&](const Operand& o, bool mods, uint64_t* out) {
    if (o.kind == Kind::Reg && o.reg != kRZ) {
      const uint32_t* lo = &w.reg(o.reg, 0);
      const uint32_t* hi = &w.reg(o.reg + 1, 0);
      for (unsigned l = 0; l < 32; ++l) out[l] = lo[l] | (static_cast<uint64_t>(hi[l]) << 32);
    } else {
      const uint64_t bits = o.kind == Kind::FImm && o.fwidth == 64 ? static_cast<uint64_t>(o.fbits) << 32 : read64(w, o, 0);
      for (unsigned l = 0; l < 32; ++l) out[l] = bits;
    }
    if (mods && (o.abs || o.neg)) {
      const uint64_t absm = o.abs ? 0x7fffffffffffffffull : ~0ull, negm = o.neg ? 0x8000000000000000ull : 0ull;
      for (unsigned l = 0; l < 32; ++l) out[l] = (out[l] & absm) ^ negm;
    }
  };
  const auto store64 = [&](const Operand& d, const uint32_t* lo, const uint32_t* hi) {
    if (d.reg == kRZ) return;
    store_row(d.reg, lo);
    if (d.reg + 1 != kRZ) store_row(d.reg + 1, hi);
  };
  // A conversion's source in its own width, 32 lanes (cvt_raw of exec_float, over the rows): an f64's 64 bits, an f32's, or the half an
  // f16 source selects; no |x| or -x yet (the conversion applies them, except to a NaN).
  const auto load_cvt_raw = [&](const Operand& o, unsigned ssize, unsigned part, uint64_t* out) {
    if (ssize == 3) {
      pair64(o, false, out);
    } else {
      const uint32_t* row = lanes(0, o, false);
      for (unsigned l = 0; l < 32; ++l) out[l] = ssize == 1 ? (row[l] >> (16 * part)) & 0xffffu : row[l];
    }
  };
  // `body` with the host's rounding mode set to SASS's `rnd` (the executor's `rounded`, once for the 32 lanes).
  const auto in_mode = [&](unsigned rnd, auto&& body) {
    if (rnd) {
      RoundingScope scope(rnd);
      body();
    } else {
      body();
    }
  };
  alignas(32) uint32_t r[32];
  switch (ins.op) {
    case Op::FFMA: case Op::FADD: case Op::FMUL: {
      const unsigned nsrc = ins.op == Op::FFMA ? 3 : 2;
      if ((ins.op == Op::FMUL && ins.f[4] != 4) || ins.src.size() < nsrc || ins.dst[0].kind != Kind::Reg) return false;
      const unsigned flags = (ins.f[1] ? 1u : 0u) | (ins.f[2] ? 2u : 0u);
      const uint32_t* s[3];
      for (unsigned i = 0; i < nsrc; ++i) {
        if (!plain(ins.src[i]) || ins.src[i].bnot) return false;
        s[i] = lanes(i, ins.src[i], true);
      }
      if (ins.f[0]) {
        RoundingScope scope(ins.f[0]);
        if (ins.op == Op::FFMA) sk->ffma_x(r, s[0], s[1], s[2], flags);
        else if (ins.op == Op::FADD) sk->fadd_x(r, s[0], s[1], flags);
        else sk->fmul_x(r, s[0], s[1], flags);
      } else if (ins.op == Op::FFMA) {
        sk->ffma_x(r, s[0], s[1], s[2], flags);
      } else if (ins.op == Op::FADD) {
        sk->fadd_x(r, s[0], s[1], flags);
      } else {
        sk->fmul_x(r, s[0], s[1], flags);
      }
      if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
      return true;
    }
    case Op::FSETP: {
      const unsigned cmp = ins.f[0], bop = ins.f[1];
      if (ins.dst.size() < 2 || ins.dst[0].kind != Kind::Pred || ins.dst[1].kind != Kind::Pred || ins.src.size() < 3 ||
          !is_pred(ins.src[2]))
        return false;
      for (int i = 0; i < 2; ++i)
        if (!plain(ins.src[i]) || ins.src[i].bnot) return false;
      const Mask res = sk->fcmp_mask(cmp, ins.f[2] != 0, lanes(0, ins.src[0], true), lanes(1, ins.src[1], true)) & ex;
      const Mask acc = pmask(ins.src[2]);
      const auto combine = [](unsigned b, Mask x, Mask a) -> Mask { return b == 0 ? (x & a) : b == 1 ? (x | a) : (x ^ a); };
      setp(ins.dst[0], combine(bop, res, acc));
      setp(ins.dst[1], combine(bop, ~res, acc));
      return true;
    }
    case Op::FMNMX: {
      if (ins.f[2] || ins.src.size() < 3 || !plain(ins.src[0]) || !plain(ins.src[1]) || ins.src[0].bnot || ins.src[1].bnot ||
          !is_pred(ins.src[2]) || ins.dst[0].kind != Kind::Reg)
        return false;   // (.XORSIGN takes the general path)
      sk->fmnmx(r, lanes(0, ins.src[0], true), lanes(1, ins.src[1], true), static_cast<uint32_t>(pmask(ins.src[2])), ins.f[0] != 0,
                ins.f[1] != 0);
      if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
      return true;
    }
    case Op::MUFU: {
      const unsigned op = ins.f[0];
      if (op > 9 || ins.src.empty() || !plain(ins.src[0]) || ins.src[0].bnot || ins.dst[0].kind != Kind::Reg)
        return false;
      if ((ins.f[1] || ins.f[2]) && vgpu::mufu::enabled() && vgpu::mufu::has_f16(op)) return false;   // the half-precision forms (.F16, .BF16): exec_float (below) computes them
      if (!ins.f[1] && !ins.f[2] && vgpu::mufu::has_turbo(op) && vgpu::mufu::turbo()) {
        sk->mufu(vgpu::mufu::kTurboKind + op, r, lanes(0, ins.src[0], true));   // turbo: the host's vector instructions, a few ulp from the unit
      } else if (!ins.f[1] && !ins.f[2] && vgpu::mufu::has(op) && vgpu::mufu::enabled()) {
        // The card's unit (vgpu/exec/mufu_model.hpp), unless VGPU_MUFU_EXACT=0: the operand's bits with |x| and -x applied (to the
        // upper word's sign in the 64H forms too: an RTX 3060's MUFU.RCP64H R, -|R|), the result's bits as the unit gives them.
        const uint32_t* a = lanes(0, ins.src[0], true);
        for (unsigned l = 0; l < 32; ++l) r[l] = vgpu::mufu::eval(op, a[l]);
      } else if (op == 6 || op == 7) {
        // RCP64H / RSQ64H: the high word of the reciprocal (root) of the double whose high word is the source (the low word zero);
        // the source's modifiers, the flush and the result's flush do not apply.
        const uint32_t* raw = lanes(0, ins.src[0], false);
        for (unsigned l = 0; l < 32; ++l) {
          const double d = as_f64(static_cast<uint64_t>(raw[l]) << 32);
          const double v = op == 6 ? 1.0 / d : 1.0 / std::sqrt(d);
          r[l] = static_cast<uint32_t>(f64_bits(v) >> 32);
        }
      } else if (op == 4 || op == 5 || op == 8) {
        sk->mufu(op, r, lanes(0, ins.src[0], true));
      } else {
        // The functions the host's libm gives (no SIMD form has the same bits): the input flushed, then |x| and -x, as f32src(.., true)
        // does; the answer in double, rounded once to float and flushed.
        const Operand& o = ins.src[0];
        const uint32_t* raw = lanes(0, o, false);
        const bool flush = op != 9;   // (MUFU.TANH reads and writes subnormals as they are: an RTX 3060's tanh of 2^-149 is 2^-149)
        for (unsigned l = 0; l < 32; ++l) {
          float f = as_f32(raw[l]);
          if (flush) f = ftz(f);
          if (o.abs) f = std::fabs(f);
          if (o.neg) f = -f;
          const double x = flush ? ftz(f) : f;
          float v;
          switch (op) {
            case 0: v = static_cast<float>(std::cos(x * 6.28318530717958647692)); break;   // the argument is in turns
            case 1: v = static_cast<float>(std::sin(x * 6.28318530717958647692)); break;
            case 2: v = static_cast<float>(std::exp2(x)); break;
            case 3: v = static_cast<float>(std::log2(x)); break;
            default: v = static_cast<float>(std::tanh(x)); break;
          }
          r[l] = v != v ? 0x7fffffffu : f32_bits(flush ? ftz(v) : v);   // (a NaN is the canonical one, as in exec_float)
        }
      }
      if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
      return true;
    }
    case Op::DSETP: {
      // A double comparison (or MIN/MAX: whether a is the answer, and whether both are NaN) of two register pairs or values the same for
      // every lane, as the DFMA path reads its sources.
      const unsigned cmp = ins.f[0], bop = ins.f[1];
      if (ins.dst.size() < 2 || ins.dst[0].kind != Kind::Pred || ins.dst[1].kind != Kind::Pred || ins.src.size() < 3 ||
          !is_pred(ins.src[2]))
        return false;
      for (int i = 0; i < 2; ++i) {
        const Kind k = ins.src[i].kind;
        if (!(k == Kind::Reg || k == Kind::UReg || k == Kind::CBank || k == Kind::Imm || k == Kind::FImm)) return false;
      }
      alignas(32) uint32_t tlo[2][32], thi[2][32];
      const uint32_t *lo[2], *hi[2];
      unsigned mods = 0;
      for (unsigned i = 0; i < 2; ++i) {
        const Operand& o = ins.src[i];
        if (o.kind == Kind::Reg && o.reg != kRZ) {
          lo[i] = &w.reg(o.reg, 0);
          hi[i] = &w.reg(o.reg + 1, 0);
          mods |= (o.abs ? 1u : 0u) << (2 * i) | (o.neg ? 1u : 0u) << (2 * i + 1);
        } else {
          uint64_t bits = o.kind == Kind::FImm && o.fwidth == 64 ? static_cast<uint64_t>(o.fbits) << 32 : read64(w, o, 0);
          if (o.abs) bits &= 0x7fffffffffffffffull;
          if (o.neg) bits ^= 0x8000000000000000ull;
          for (unsigned l = 0; l < 32; ++l) {
            tlo[i][l] = static_cast<uint32_t>(bits);
            thi[i][l] = static_cast<uint32_t>(bits >> 32);
          }
          lo[i] = tlo[i];
          hi[i] = thi[i];
        }
      }
      uint32_t res, both_nan;
      sk->dcmp(cmp, mods, lo[0], hi[0], lo[1], hi[1], &res, &both_nan);
      const Mask acc = pmask(ins.src[2]);
      const auto combine = [](unsigned b, Mask x, Mask a) -> Mask { return b == 0 ? (x & a) : b == 1 ? (x | a) : (x ^ a); };
      if (cmp == 0 || cmp == 15) {
        setp(ins.dst[0], combine(bop, res, acc));
        setp(ins.dst[1], both_nan);
      } else {
        setp(ins.dst[0], combine(bop, res, acc));
        setp(ins.dst[1], combine(bop, ~res, acc));
      }
      return true;
    }
    case Op::HADD2: case Op::HMUL2: case Op::HFMA2: {
      // Packed f16 arithmetic: each half the fused multiply-add of its three inputs in double, rounded once to f16 (the PTX engine's
      // rule, and the SIMD kernel hfma2_m's). A sum is a * 1 + b and a product a * b + (-0), both exactly the same in double. The
      // sources as the general rule reads them: a register's halves (swapped or copied by .H0_H0 / .H1_H1, |.| and - on both), a
      // value the same for every lane, a split immediate (one half for both lanes), or a pair of immediates for b or c.
      const bool bf = ins.f[0], f32out = ins.f[1], st = ins.f[3];
      const unsigned need = ins.op == Op::HFMA2 ? 3u : 2u;
      // (The f32 result is taken for HADD2, the half-to-float conversion, with no flush or saturation: the forms ptxas emits.)
      // (.FTZ on an f16 result and .RELU are the general rule's: it flushes and clamps the halves.)
      if (st || ins.f[5] || (ins.f[2] && !f32out && !bf) || (bf && (f32out || ins.op != Op::HFMA2)) || (f32out && (ins.op != Op::HADD2 || ins.f[2])) ||
          ins.dst[0].kind != Kind::Reg || ins.src.size() < need)
        return false;
      alignas(32) uint32_t pk[3][32];
      bool ok = true;
      const auto packed = [&](unsigned slot, const Operand& o) -> const uint32_t* {
        uint32_t* out = pk[slot];
        if (o.kind == Kind::FImm) {   // (the general rule ignores |.| and - on an immediate)
          const uint32_t v = (o.fbits & 0xffffu) * 0x10001u;
          for (unsigned l = 0; l < 32; ++l) out[l] = v;
          return out;
        }
        if (!plain(o) || o.kind == Kind::Imm || o.suffix == ".F32") {
          ok = false;
          return out;
        }
        const bool reg = o.kind == Kind::Reg && o.reg != kRZ;
        const uint32_t* row = reg ? &w.reg(o.reg, 0) : nullptr;
        const uint32_t one = reg || o.kind == Kind::Reg ? 0u : read32(w, o, 0);
        const int mode = o.suffix == ".H0_H0" ? 1 : o.suffix == ".H1_H1" ? 2 : 0;
        const uint32_t absm = o.abs ? 0x7fff7fffu : ~0u, negm = o.neg ? 0x80008000u : 0u;
        for (unsigned l = 0; l < 32; ++l) {
          uint32_t v = row ? row[l] : one;
          if (mode == 1) v = (v & 0xffffu) * 0x10001u;
          else if (mode == 2) v = (v >> 16) * 0x10001u;
          out[l] = (v & absm) ^ negm;
        }
        return out;
      };
      const auto splat = [&](unsigned slot, uint32_t v) -> const uint32_t* {
        for (unsigned l = 0; l < 32; ++l) pk[slot][l] = v;
        return pk[slot];
      };
      const uint32_t* a = packed(0, ins.src[0]);
      size_t next = 1;
      const uint32_t* b;
      if (ins.src.size() > next + 1 && ins.src[next].kind == Kind::FImm && ins.src[next + 1].kind == Kind::FImm) {
        b = splat(1, (ins.src[next].fbits & 0xffffu) << 16 | (ins.src[next + 1].fbits & 0xffffu));   // the second printed half is the low lane
        next += 2;
      } else {
        b = packed(1, ins.src[next]);
        next += 1;
      }
      const uint32_t* c = nullptr;
      if (ins.op == Op::HFMA2) {
        if (ins.src.size() > next + 1 && ins.src[next].kind == Kind::FImm && ins.src[next + 1].kind == Kind::FImm)
          c = splat(2, (ins.src[next].fbits & 0xffffu) << 16 | (ins.src[next + 1].fbits & 0xffffu));
        else
          c = packed(2, ins.src[next]);
      }
      if (!ok) return false;
      if (f32out) {
        // The result is lane 0 of the pair, as an f32: the sum of the first halves in double, rounded once to float -- for the usual
        // a = -RZ (the half to float conversion) exactly the half's value. The general rule's arithmetic on the same values; a NaN among
        // the operands (which of two NaNs the host's arithmetic keeps depends on how the compiler ordered the operands) takes that
        // general path.
        alignas(32) uint16_t h16[2][32];
        alignas(32) float f[2][32];
        uint32_t nan_seen = 0;
        for (unsigned l = 0; l < 32; ++l) {
          h16[0][l] = static_cast<uint16_t>(a[l]);
          h16[1][l] = static_cast<uint16_t>(b[l]);
          nan_seen |= ((h16[0][l] & 0x7fffu) > 0x7c00u) | ((h16[1][l] & 0x7fffu) > 0x7c00u);
        }
        if (nan_seen) return false;
        if (ins.dst[0].reg == kRZ) return true;
        sk->f16_to_f32(h16[0], f[0], 32);
        sk->f16_to_f32(h16[1], f[1], 32);
        alignas(32) uint32_t out[32];
        for (unsigned l = 0; l < 32; ++l) out[l] = f32_bits(static_cast<float>(static_cast<double>(f[0][l]) + f[1][l]));
        store_row(ins.dst[0].reg, out);
        return true;
      }
      if (ins.dst[0].reg == kRZ) return true;   // (nothing to write)
      uint32_t* const d = &w.reg(ins.dst[0].reg, 0);
      alignas(32) uint32_t fixed[32];
      // (bfloat16 pairs, HFMA2 only -- ptxas lowers a bf16 sum and product to HFMA2.BF16_V2 for sm_80 and sm_86 -- go to hfma2_bf_m.)
      const auto fma2 = [&](const uint32_t* x, const uint32_t* y, const uint32_t* z) {
        if (bf) sk->hfma2_bf_m(d, x, y, z, ex, 32);
        else sk->hfma2_m(d, x, y, z, ex, 32, 2);
      };
      if (ins.op == Op::HADD2) {   // a * 1 + b
        for (unsigned l = 0; l < 32; ++l) fixed[l] = 0x3c003c00u;
        fma2(a, fixed, b);
      } else if (ins.op == Op::HMUL2) {   // a * b + (-0)
        for (unsigned l = 0; l < 32; ++l) fixed[l] = 0x80008000u;
        fma2(a, b, fixed);
      } else {
        fma2(a, b, c);
      }
      return true;
    }
    case Op::F2FP: {
      // Turbo: F2FP.<F16|BF16>.E2M1.UNPACK_B, the MXFP4 dequantisation's conversion, as a table of the 256 bytes: the bits of the general rule below
      // (turbo/files/include/vgpu/exec/fp4_turbo.hpp builds the table with that rule's own functions).
      if (ins.f[5] == 4 && ins.f[4] == 14) {
        if (ins.src.empty() || ins.dst[0].kind != Kind::Reg || !plain(ins.src[0]) || ins.src[0].bnot || !vgpu::simd::turbo::cpu_turbo_enabled()) return false;
        vgpu::exec::fp4_unpack_warp(lanes(0, ins.src[0], false), ins.f[7] ? 16u : 0u, ins.f[0] != 0, ins.f[2] != 0, r);
        if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
        return true;
      }
      // Two f32 packed into the halves of a register -- f16 or bf16, to nearest even, .RELU first sending a negative value to 0 (not
      // the narrow formats, TF32 packs or the unpacks, which take the general path).
      // (A directed rounding mode (ins.f[1]) and the MERGE_C form (f[5] == 2) are the general rule's.)
      if (ins.src.size() < 2 || ins.dst[0].kind != Kind::Reg || ins.f[5] == 4 || ins.f[5] == 2 || ins.f[1] != 0 || ins.f[6] != 0 || ins.f[3] >= 6 || !plain(ins.src[0]) ||
          !plain(ins.src[1]) || ins.src[0].bnot || ins.src[1].bnot)
        return false;
      alignas(32) float fa[32], fb[32];
      const uint32_t* ra = lanes(0, ins.src[0], true);
      const uint32_t* rb = lanes(1, ins.src[1], true);
      if (simd::turbo::f2fp_pack) {   // CPU turbo (lanes_turbo_bf16.cpp): both formats and .RELU in vector registers
        simd::turbo::f2fp_pack(r, ra, rb, ins.f[0] != 0, ins.f[2] != 0);
        if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
        return true;
      }
      for (unsigned l = 0; l < 32; ++l) {
        fa[l] = as_f32(ra[l]);
        fb[l] = as_f32(rb[l]);
      }
      if (ins.f[2]) {   // .RELU: a negative value or -0 becomes +0 (an RTX 3060); a NaN stays one
        for (unsigned l = 0; l < 32; ++l) {
          if (fa[l] == fa[l] && std::signbit(fa[l])) fa[l] = 0;
          if (fb[l] == fb[l] && std::signbit(fb[l])) fb[l] = 0;
        }
      }
      // (A NaN packs to 0x7fff in either format, whatever its sign and payload: an RTX 3060, as the PTX engine's cvt.)
      if (ins.f[0]) {   // bf16
        for (unsigned l = 0; l < 32; ++l)
          r[l] = (static_cast<uint32_t>(fa[l] != fa[l] ? uint16_t{0x7fff} : f32_to_bf16(fa[l])) << 16) |
                 (fb[l] != fb[l] ? uint16_t{0x7fff} : f32_to_bf16(fb[l]));
      } else {
        alignas(32) uint16_t ha[32], hb[32];
        sk->f32_to_f16(fa, ha, 32);
        sk->f32_to_f16(fb, hb, 32);
        for (unsigned l = 0; l < 32; ++l)
          r[l] = (static_cast<uint32_t>(fa[l] != fa[l] ? uint16_t{0x7fff} : ha[l]) << 16) | (fb[l] != fb[l] ? uint16_t{0x7fff} : hb[l]);
      }
      if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
      return true;
    }
    case Op::I2F: case Op::I2FP: {
      // An integer to a float: from 8 to 64 bits, to f16, bf16, f32 or f64, in any of the four rounding modes. (The source's
      // modifiers do not apply: read32 is all the general rule reads.)
      const unsigned dsize = ins.op == Op::I2FP ? 2 : ins.f[0], ssize = ins.op == Op::I2FP ? 2 : ins.f[1];
      const bool sgn = ins.op == Op::I2FP ? ins.f[0] != 0 : ins.f[2] != 0;
      const unsigned rnd = ins.op == Op::I2FP ? ins.f[1] : ins.f[3];
      if (ins.src.empty() || ins.dst[0].kind != Kind::Reg || !(ssize == 3 ? wide_ok(ins.src[0]) : plain(ins.src[0]))) return false;
      if (dsize == 2 && ssize <= 2) {
        const uint32_t* src = lanes(0, ins.src[0], false);
        in_mode(rnd, [&] {
          if (ssize < 2) {
            // A byte or a half of the register (I2F's .B1-.B3, .H1 move it down), sign- or zero-extended to 32 bits: it converts as
            // a signed 32-bit integer.
            alignas(32) uint32_t ext[32];
            const unsigned shift = ins.op == Op::I2F ? (ssize == 1 ? 16u : 8u) * ins.f[4] : 0u;
            for (unsigned l = 0; l < 32; ++l) {
              const uint32_t v = shift >= 32 ? 0u : src[l] >> shift;
              ext[l] = ssize == 0 ? (sgn ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(v))) : (v & 0xffu))
                                  : (sgn ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v))) : (v & 0xffffu));
            }
            sk->i2f(true, r, ext);
          } else {
            sk->i2f(sgn, r, src);
          }
        });
        if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
        return true;
      }
      if (dsize == 3 && ssize == 2) {   // a 32-bit integer to f64: exact, the SIMD kernel
        alignas(32) uint32_t lo[32], hi[32];
        sk->i2d(sgn, lanes(0, ins.src[0], false), lo, hi);
        store64(ins.dst[0], lo, hi);
        return true;
      }
      // The other sizes, lane by lane over the rows: a 64-bit source, or a result that is not an f32.
      alignas(32) uint64_t v64[32];
      const uint32_t* row = nullptr;
      if (ssize == 3) pair64(ins.src[0], false, v64);
      else row = lanes(0, ins.src[0], false);
      alignas(32) uint32_t lo[32], hi[32];
      const unsigned part_shift = ins.op == Op::I2F && ssize < 2 ? (ssize == 1 ? 16u : 8u) * ins.f[4] : 0u;
      in_mode(rnd, [&] { i2f_wide_loop(dsize, ssize, sgn, part_shift, rnd, v64, row, lo, hi); });
      if (dsize == 3) store64(ins.dst[0], lo, hi);
      else if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, lo);
      return true;
    }
    case Op::F2I: {
      // A float (f32, or the low half of the register as an f16, or an f64 pair) to an integer of 8 to 64 bits.
      const unsigned dsize = ins.f[0], ssize = ins.f[1], rnd = ins.f[3];
      const bool sgn = ins.f[2] != 0, fz = ins.f[4] != 0;
      if (ins.src.empty() || ins.dst[0].kind != Kind::Reg) return false;
      if (dsize == 2 && ssize == 2) {
        if (!plain(ins.src[0]) || ins.src[0].bnot) return false;
        sk->f2i(sgn, rnd, fz, r, lanes(0, ins.src[0], true));
        if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
        return true;
      }
      if (!(ssize == 3 ? wide_ok(ins.src[0]) : plain(ins.src[0]))) return false;
      alignas(32) uint64_t raw64[32];
      load_cvt_raw(ins.src[0], ssize, ins.f[5], raw64);
      alignas(32) uint32_t lo[32] = {}, hi[32] = {};
      for (unsigned l = 0; l < 32; ++l) {
        const uint64_t res = cv_f2i(raw64[l], ssize, ins.src[0].abs, ins.src[0].neg, fz, dsize, sgn, rnd);
        lo[l] = static_cast<uint32_t>(res);
        hi[l] = static_cast<uint32_t>(res >> 32);
      }
      if (dsize == 3) store64(ins.dst[0], lo, hi);
      else if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, lo);
      return true;
    }
    case Op::FCHK: {
      // Whether a / b must take the slow path: always (see exec_float), so the predicate is true on every executing lane. Turbo: from
      // the operands' exponents (vgpu/exec/fchk_turbo.hpp).
      if (ins.dst[0].kind != Kind::Pred) return false;
      if (!vgpu::mufu::turbo()) {
        setp(ins.dst[0], kAll);
        return true;
      }
      if (ins.src.size() < 2 || !plain(ins.src[0]) || !plain(ins.src[1])) return false;
      setp(ins.dst[0], vgpu::mufu::fchk_slow_mask(lanes(0, ins.src[0], false), lanes(1, ins.src[1], false)));
      return true;
    }
    case Op::F2F: {
      // Float to float among f16, bf16, f32 and f64, lane by lane with the general rule's own functions (cv_f2f): the half select, the
      // rounding mode of a narrowing, a NaN as an RTX 3060 writes it.
      const unsigned dsize = ins.f[0], ssize = ins.f[1], rnd = ins.f[3];
      if (ins.src.empty() || ins.dst[0].kind != Kind::Reg || !(ssize == 3 ? wide_ok(ins.src[0]) : plain(ins.src[0]))) return false;
      const unsigned mods = (ins.src[0].abs ? 1u : 0u) | (ins.src[0].neg ? 2u : 0u);
      if (dsize == 3 && ssize == 2) {   // f32 to f64: the SIMD kernel (|x| and -x applied to everything but a NaN, as cv_f2f does)
        alignas(32) uint32_t lo[32], hi[32];
        sk->f2f_widen(lanes(0, ins.src[0], false), mods, lo, hi);
        store64(ins.dst[0], lo, hi);
        return true;
      }
      if (dsize == 2 && ssize == 3) {   // f64 to f32, in the rounding mode of the instruction
        alignas(32) uint32_t slo[32], shi[32];
        const Operand& so = ins.src[0];
        if (so.kind == Kind::Reg && so.reg != kRZ && so.reg + 1 != kRZ) {
          std::memcpy(slo, &w.reg(so.reg, 0), sizeof slo);
          std::memcpy(shi, &w.reg(so.reg + 1, 0), sizeof shi);
        } else {
          alignas(32) uint64_t v64[32];
          pair64(so, false, v64);
          for (unsigned l = 0; l < 32; ++l) slo[l] = static_cast<uint32_t>(v64[l]), shi[l] = static_cast<uint32_t>(v64[l] >> 32);
        }
        in_mode(rnd, [&] { sk->f2f_narrow(slo, shi, mods, r); });
        if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
        return true;
      }
      // CPU turbo (lanes_turbo_bf16.cpp): f32 to f16/bf16 in the instruction's rounding mode, and f16 to f32, in vector registers. Both give
      // the bits of the loop below.
      if (simd::turbo::f2f_narrow32 && ssize == 2 && (dsize == 1 || dsize == 4)) {
        simd::turbo::f2f_narrow32(r, lanes(0, ins.src[0], false), mods, dsize == 4, rnd);
        if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
        return true;
      }
      if (simd::turbo::f2f_widen16 && ssize == 1 && dsize == 2 && ins.f[5] <= 1) {
        simd::turbo::f2f_widen16(r, lanes(0, ins.src[0], false), ins.f[5], mods);
        if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, r);
        return true;
      }
      alignas(32) uint64_t raw64[32];
      load_cvt_raw(ins.src[0], ssize, ins.f[5], raw64);
      alignas(32) uint32_t lo[32], hi[32];
      for (unsigned l = 0; l < 32; ++l) {
        const uint64_t res = cv_f2f(raw64[l], ssize, ins.src[0].abs, ins.src[0].neg, dsize, rnd);
        lo[l] = static_cast<uint32_t>(res);
        hi[l] = static_cast<uint32_t>(res >> 32);
      }
      if (dsize == 3) store64(ins.dst[0], lo, hi);
      else if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, lo);
      return true;
    }
    case Op::FRND: {
      // Round to an integral value: f32, f16 or f64 in, f32, f16 or f64 out (cv_frnd, lane by lane).
      const unsigned rnd = ins.f[0], dsz = ins.f[2], ssz = ins.f[3];
      const bool fz = ins.f[1] != 0;
      if (ins.src.empty() || ins.dst[0].kind != Kind::Reg || !(ssz == 3 ? wide_ok(ins.src[0]) : plain(ins.src[0]))) return false;
      alignas(32) uint64_t raw64[32];
      load_cvt_raw(ins.src[0], ssz, ins.f[5], raw64);
      alignas(32) uint32_t lo[32], hi[32];
      for (unsigned l = 0; l < 32; ++l) {
        const uint64_t res = cv_frnd(raw64[l], ssz, ins.src[0].abs, ins.src[0].neg, fz, dsz, rnd);
        lo[l] = static_cast<uint32_t>(res);
        hi[l] = static_cast<uint32_t>(res >> 32);
      }
      if (dsz == 3) store64(ins.dst[0], lo, hi);
      else if (ins.dst[0].reg != kRZ) store_row(ins.dst[0].reg, lo);
      return true;
    }
    case Op::HSETP2: case Op::HSET2: {
      // A comparison of two f16 (or bf16) lanes at once: two predicates, or a word of 16-bit masks (or 1.0s), with the operands'
      // swizzles, |.| and - as the general rule applies them (after the conversion).
      const bool is_setp = ins.op == Op::HSETP2;
      const unsigned cmp = ins.f[0], bop = ins.f[1];
      const bool bf_result = ins.f[2] != 0, bf16 = ins.f[3] != 0, fz = ins.f[4] != 0;
      if (ins.src.size() < 3 || !plain(ins.src[0])) return false;
      if (is_setp ? (ins.dst.size() < 2 || ins.dst[0].kind != Kind::Pred || ins.dst[1].kind != Kind::Pred)
               : ins.dst[0].kind != Kind::Reg)
        return false;
      const bool imm_pair = ins.src.size() > 3 && ins.src[1].kind == Kind::FImm && ins.src[2].kind == Kind::FImm;
      const size_t next = imm_pair ? 3 : 2;
      if (!imm_pair && !plain(ins.src[1])) return false;
      if (ins.src.size() <= next || !is_pred(ins.src[next])) return false;
      // (.FTZ flushes the subnormal HALVES of the operands -- an RTX 3060 -- not the float they convert to, which is never subnormal.)
      const auto conv = [&](uint16_t h) { return bf16 ? bf16_to_f32(fz_half(h, true, fz)) : half_to_f32(fz_half(h, false, fz)); };
      // The swizzle of a source: 0 none, 1 .H0_H0, 2 .H1_H1, 3 .F32.
      const auto mode_of = [](const Operand& o) { return o.suffix == ".H0_H0" ? 1 : o.suffix == ".H1_H1" ? 2 : o.suffix == ".F32" ? 3 : 0; };
      const auto halves = [&](uint32_t v, const Operand& o, int mode, float out[2]) {
        float lo = conv(static_cast<uint16_t>(v)), hi = conv(static_cast<uint16_t>(v >> 16));
        if (mode == 1) hi = lo;
        else if (mode == 2) lo = hi;
        else if (mode == 3) lo = hi = as_f32(v);
        out[0] = lo;
        out[1] = hi;
        for (int i = 0; i < 2; ++i) {
          if (o.abs) out[i] = std::fabs(out[i]);
          if (o.neg) out[i] = -out[i];
        }
      };
      const uint32_t* ra = lanes(0, ins.src[0], false);
      const uint32_t* rb = imm_pair ? nullptr : lanes(1, ins.src[1], false);
      const int ma = mode_of(ins.src[0]), mb = imm_pair ? 0 : mode_of(ins.src[1]);
      float bimm[2] = {0, 0};
      if (imm_pair) {
        bimm[1] = conv(static_cast<uint16_t>(ins.src[1].fbits));   // the high half prints first
        bimm[0] = conv(static_cast<uint16_t>(ins.src[2].fbits));
      }
      const Mask acc = pmask(ins.src[next]);
      Mask m0 = 0, m1 = 0;
      uint32_t out[32];
      const uint32_t one = bf16 ? 0x3f80u : 0x3c00u;
      for (unsigned l = 0; l < 32; ++l) {
        float a[2], b[2];
        halves(ra[l], ins.src[0], ma, a);
        if (imm_pair) {
          b[0] = bimm[0];
          b[1] = bimm[1];
        } else {
          halves(rb[l], ins.src[1], mb, b);
        }
        const bool accl = ((acc >> l) & 1) != 0;
        const bool r0 = bool_op(bop, float_cmp(cmp, a[0], b[0]), accl), r1 = bool_op(bop, float_cmp(cmp, a[1], b[1]), accl);
        m0 |= Mask{r0} << l;
        m1 |= Mask{r1} << l;
        uint32_t v = 0;
        if (r0) v |= bf_result ? one : 0xffffu;
        if (r1) v |= (bf_result ? one : 0xffffu) << 16;
        out[l] = v;
      }
      if (is_setp) {
        setp(ins.dst[0], m0);
        setp(ins.dst[1], m1);
      } else if (ins.dst[0].reg != kRZ) {
        store_row(ins.dst[0].reg, out);
      }
      return true;
    }
    default: return false;
  }
}

void Runner::exec_float(Block&, Warp& w, const Instr& ins, Mask ex) {
  // sm_120's uniform float ops compute once for the warp: on one lane, or
  // one in place (UI2FP UR4, UR4) would convert its own result again.
  if (ins.guard_uniform && ex) ex = Mask{1} << std::countr_zero(ex);
  const auto f32src = [&](const Operand& o, unsigned l, bool flush) {
    float f = as_f32(read32(w, o, l));
    if (flush) f = ftz(f);
    if (o.abs) f = std::fabs(f);
    if (o.neg) f = -f;
    return f;
  };
  // A conversion's source in its own width: the bits of an f64 (an FImm's are its top 32), an f32, or the half of an f16 the instruction
  // selects (`part`, .H1). The |x| and -x modifiers are applied by the conversion (cv_value), not to a NaN.
  const auto cvt_raw = [&](const Operand& o, unsigned l, unsigned ssize, unsigned part) -> uint64_t {
    if (ssize == 3) return o.kind == Kind::FImm && o.fwidth == 64 ? static_cast<uint64_t>(o.fbits) << 32 : read64(w, o, l);
    const uint32_t v = read32(w, o, l);
    return ssize == 1 ? (v >> (16 * part)) & 0xffffu : v;
  };
  const auto f64src = [&](const Operand& o, unsigned l) {
    double d = as_f64(o.kind == Kind::FImm && o.fwidth == 64 ? static_cast<uint64_t>(o.fbits) << 32 : read64(w, o, l));
    if (o.kind == Kind::FImm && o.fwidth == 64) {
      // The immediate is the double's top 32 bits.
    }
    if (o.abs) d = std::fabs(d);
    if (o.neg) d = -d;
    return d;
  };
  switch (ins.op) {
    case Op::FSWZADD: {
      // Rd = (the thread's pattern pair says Ra goes in ? Ra + Rb : Rb), a single-precision add (ptxas builds the
      // coordinates of tex.grad's quad on 3D and cube textures with it: P, P + dPdx, P + dPdy, ...). A thread
      // that leaves Ra out takes Rb as it is, NaN or not.
      const uint32_t pattern = ins.f[0];
      each_lane(ex, [&](unsigned l) {
        const float a = as_f32(read32(w, ins.src[0], l)), b = as_f32(read32(w, ins.src[1], l));
        const bool with_a = ((pattern >> (2 * (l & 3))) & 3) == 3;
        float r = b;
        if (with_a) r = a + b;
        write32(w, ins.dst[0], l, r != r ? 0x7fffffffu : f32_bits(r));
      });
      return;
    }
    case Op::FADD: case Op::FMUL: case Op::FFMA: {
      const unsigned rnd = ins.f[0];
      const bool fz = ins.f[1], st = ins.f[2];
      each_lane(ex, [&](unsigned l) {
        const float a = f32src(ins.src[0], l, fz), b = f32src(ins.src[1], l, fz);
        float r;
        if (ins.op == Op::FADD) r = rounded(rnd, [&] { return a + b; });
        else if (ins.op == Op::FMUL && ins.f[4] != 4) {
          // .D8/.D4/.D2/.M2/.M4/.M8: the product times 2^(f - 4), rounded once.
          const int k = static_cast<int>(ins.f[4]) - 4;
          r = rounded(rnd, [&] { return static_cast<float>(std::ldexp(static_cast<double>(a) * b, k)); });
        } else if (ins.op == Op::FMUL) r = rounded(rnd, [&] { return a * b; });
        else {
          const float c = f32src(ins.src[2], l, fz);
          r = rounded(rnd, [&] { return std::fma(a, b, c); });
        }
        if (fz) r = ftz(r);
        if (st) r = sat(r);
        // A NaN result is the card's canonical one, whatever made it (inf *
        // 0 here is 0xffc00000 on the host), as the PTX engine's canon32.
        write32(w, ins.dst[0], l, r != r ? 0x7fffffffu : f32_bits(r));
      });
      return;
    }
    case Op::FFMA2: case Op::FMUL2: case Op::FADD2: {
      // Two f32 lanes per 64-bit operand. Source i has its swizzle in f[3] (4 bits each: 0 pair as it is, 1 halves swapped,
      // 2 one 32-bit register for both; +4 .NP) and |.| and - in the operand: the swizzle first, then the sign changes of the
      // lanes that come out (.NP: the second lane's - is the opposite of the first's).
      const unsigned nsrc = ins.op == Op::FFMA2 ? 3 : 2;
      const exec::F32x2Op kind = ins.op == Op::FFMA2 ? exec::F32x2Op::Fma : ins.op == Op::FADD2 ? exec::F32x2Op::Add : exec::F32x2Op::Mul;
      uint64_t s[3][32] = {};
      uint64_t r[32] = {};
      each_lane(ex, [&](unsigned l) {
        for (unsigned i = 0; i < nsrc; ++i) {
          const Operand& o = ins.src[i];
          const unsigned mode = (ins.f[3] >> (4 * i)) & 3, np = (ins.f[3] >> (4 * i + 2)) & 1;
          uint32_t lo, hi;
          if (mode == 2) {
            lo = hi = read32(w, o, l);
          } else {
            const uint64_t v = read64(w, o, l);
            lo = static_cast<uint32_t>(v);
            hi = static_cast<uint32_t>(v >> 32);
            if (mode == 1) std::swap(lo, hi);
          }
          if (o.abs) lo &= 0x7fffffffu, hi &= 0x7fffffffu;
          if (o.neg) lo ^= 0x80000000u;
          if (o.neg != (np != 0)) hi ^= 0x80000000u;
          s[i][l] = lo | static_cast<uint64_t>(hi) << 32;
        }
      });
      if (ins.f[0]) {
        RoundingScope scope(ins.f[0]);
        f32x2_loop(kind, ins.f[1], ex, s, r);
      } else {
        f32x2_loop(kind, ins.f[1], ex, s, r);
      }
      each_lane(ex, [&](unsigned l) { write64(w, ins.dst[0], l, r[l]); });
      return;
    }
    case Op::FMNMX:
      each_lane(ex, [&](unsigned l) {
        const bool fz = ins.f[0];
        const float a = f32src(ins.src[0], l, fz), b = f32src(ins.src[1], l, fz);
        const bool mn = pred(w, ins.src[2], l);
        float r;
        if (ins.f[1] && (a != a || b != b)) {   // .NAN: NaN in, the canonical NaN out
          write32(w, ins.dst[0], l, 0x7fffffffu);
          return;
        }
        if (a != a && b != b) {   // two NaNs: the canonical one (an RTX 3060), not either operand
          write32(w, ins.dst[0], l, 0x7fffffffu);
          return;
        }
        if (a != a) r = b;
        else if (b != b) r = a;
        else if (a == 0 && b == 0) r = mn ? (std::signbit(a) ? a : b) : (std::signbit(a) ? b : a);
        else r = mn ? std::min(a, b) : std::max(a, b);
        uint32_t bits = f32_bits(r);
        // .XORSIGN: the smaller or larger magnitude (the operands carry |.|), signed by the XOR of the operands' own signs.
        if (ins.f[2]) bits = (bits & 0x7fffffffu) | ((read32(w, ins.src[0], l) ^ read32(w, ins.src[1], l)) & 0x80000000u);
        write32(w, ins.dst[0], l, bits);
      });
      return;
    case Op::MUFU: {
      const unsigned op = ins.f[0];
      // The card's unit (vgpu/exec/mufu_model.hpp: measured on an RTX 3060, every input), which the PTX engine's .approx forms
      // go through too. VGPU_MUFU_EXACT=0 and the half-precision forms: the function at the host's precision, below.
      const bool model = !ins.f[1] && !ins.f[2] && vgpu::mufu::has(op) && vgpu::mufu::enabled();
      // MUFU.<op>.F16 (the F16 bit): the half of the source register that the instruction selects (.H1), |x| and -x on the half's sign
      // bit, the card's result (include/vgpu/exec/mufu_model.hpp, eval_f16: the single-precision unit on the exact float, cut toward
      // zero to a half) in the low 16 bits and zeros above. With VGPU_MUFU_EXACT=0 the register is read as a float, as before.
      // MUFU.<op>.BF16 (sm_90 and later, f[2]): the same with eval_bf16 (the unit on the bfloat16 widened by a shift, the upper 16 bits
      // of its result; measured on an H100 over every register, include/vgpu/exec/mufu_model.hpp).
      const bool model16 = (ins.f[1] || ins.f[2]) && vgpu::mufu::has_f16(op) && vgpu::mufu::enabled();
      each_lane(ex, [&](unsigned l) {
        if (model16) {
          uint32_t h = (read32(w, ins.src[0], l) >> (16 * ins.f[5])) & 0xffffu;
          if (ins.src[0].abs) h &= 0x7fffu;
          if (ins.src[0].neg) h ^= 0x8000u;
          write32(w, ins.dst[0], l, ins.f[2] ? vgpu::mufu::eval_bf16(op, h) : vgpu::mufu::eval_f16(op, h));
          return;
        }
        if (model) {
          const uint32_t raw = read32(w, ins.src[0], l);
          const uint32_t bits = (ins.src[0].abs ? raw & 0x7fffffffu : raw) ^ (ins.src[0].neg ? 0x80000000u : 0u);   // (the 64H forms too, on the card)
          write32(w, ins.dst[0], l, vgpu::mufu::eval(op, bits));
          return;
        }
        // Computed in double and rounded once.
        const double x = op == 9 ? f32src(ins.src[0], l, false) : ftz(f32src(ins.src[0], l, true));   // (TANH does not flush)
        float r;
        switch (op) {
          case 0: r = static_cast<float>(std::cos(x * 6.28318530717958647692)); break;   // the argument is in turns
          case 1: r = static_cast<float>(std::sin(x * 6.28318530717958647692)); break;
          case 2: r = static_cast<float>(std::exp2(x)); break;
          case 3: r = static_cast<float>(std::log2(x)); break;
          case 4: r = static_cast<float>(1.0 / x); break;
          case 5: r = static_cast<float>(1.0 / std::sqrt(x)); break;
          case 8: r = static_cast<float>(std::sqrt(x)); break;
          case 9: r = static_cast<float>(std::tanh(x)); break;
          case 6: case 7: {
            // RCP64H/RSQ64H: the high word of a double's reciprocal (root).
            const double d = as_f64(static_cast<uint64_t>(read32(w, ins.src[0], l)) << 32);
            const double v = op == 6 ? 1.0 / d : 1.0 / std::sqrt(d);
            write32(w, ins.dst[0], l, static_cast<uint32_t>(f64_bits(v) >> 32));
            return;
          }
          default: fault(w, ins, l, "MUFU op " + std::to_string(op));
        }
        // (A NaN result -- a root or log of a negative, an infinity through sin or cos -- is the canonical one, 0x7fffffff,
        // as on an RTX 3060 and as the PTX engine writes it.)
        write32(w, ins.dst[0], l, r != r ? 0x7fffffffu : f32_bits(op == 9 ? r : ftz(r)));
      });
      return;
    }
    case Op::DADD: case Op::DMUL: case Op::DFMA: {
      const unsigned rnd = ins.f[0];
      // (The operands as the registers hold them, for the NaN rule of simd::dop_nan: the |x| and -x modifiers change the arithmetic
      // and not a NaN that is the answer.)
      const auto f64raw = [&](const Operand& o, unsigned l) {
        return o.kind == Kind::FImm && o.fwidth == 64 ? static_cast<uint64_t>(o.fbits) << 32 : read64(w, o, l);
      };
      each_lane(ex, [&](unsigned l) {
        const double a = f64src(ins.src[0], l), b = f64src(ins.src[1], l);
        double r, c = 0;
        if (ins.op == Op::DADD) r = rounded(rnd, [&] { return a + b; });
        else if (ins.op == Op::DMUL) r = rounded(rnd, [&] { return a * b; });
        else {
          c = f64src(ins.src[2], l);
          r = rounded(rnd, [&] { return std::fma(a, b, c); });
        }
        if (r != r && (a != a || b != b || (ins.op == Op::DFMA && c != c))) {
          write64(w, ins.dst[0], l,
                  simd::dop_nan(ins.op == Op::DADD ? 0 : ins.op == Op::DMUL ? 1 : 2, f64raw(ins.src[0], l), f64raw(ins.src[1], l),
                                ins.op == Op::DFMA ? f64raw(ins.src[2], l) : 0));
          return;
        }
        write64(w, ins.dst[0], l, simd::f64_result(r, a, b, c));
      });
      return;
    }
    case Op::I2F: case Op::I2FP: {
      const unsigned dsize = ins.op == Op::I2FP ? 2 : ins.f[0], ssize = ins.op == Op::I2FP ? 2 : ins.f[1];
      const bool sgn = ins.op == Op::I2FP ? ins.f[0] != 0 : ins.f[2] != 0;
      const unsigned rnd = ins.op == Op::I2FP ? ins.f[1] : ins.f[3];
      each_lane(ex, [&](unsigned l) {
        uint64_t v = ssize == 3 ? read64(w, ins.src[0], l) : read32(w, ins.src[0], l);
        if (ins.op == Op::I2F && ssize < 2) v >>= (ssize == 1 ? 16 : 8) * ins.f[4];   // .H1, .B1-.B3
        int64_t sv;
        switch (ssize) {
          case 0: sv = sgn ? static_cast<int8_t>(v) : static_cast<int64_t>(v & 0xff); break;
          case 1: sv = sgn ? static_cast<int16_t>(v) : static_cast<int64_t>(v & 0xffff); break;
          case 2: sv = sgn ? static_cast<int32_t>(v) : static_cast<int64_t>(v & 0xffffffff); break;
          default: sv = static_cast<int64_t>(v); break;
        }
        const bool u64 = ssize == 3 && !sgn;
        if (dsize == 1 || dsize == 4) {   // f16 and bf16: once, from the integer, in the mode
          const bool neg = !u64 && sv < 0;
          const uint64_t mag = u64 ? v : neg ? 0 - static_cast<uint64_t>(sv) : static_cast<uint64_t>(sv);
          write32(w, ins.dst[0], l, narrow_from_int(neg, mag, dsize, rnd));
        } else if (dsize == 3) {
          const double d = rounded(rnd, [&] { return u64 ? static_cast<double>(v) : static_cast<double>(sv); });
          write64(w, ins.dst[0], l, f64_bits(d));
        } else {
          const float f = rounded(rnd, [&] { return u64 ? static_cast<float>(v) : static_cast<float>(sv); });
          if (dsize == 1) write32(w, ins.dst[0], l, f32_to_half(f));
          else if (dsize == 4) write32(w, ins.dst[0], l, f32_to_bf16(f));
          else write32(w, ins.dst[0], l, f32_bits(f));
        }
      });
      return;
    }
    case Op::F2I: {
      const unsigned dsize = ins.f[0], ssize = ins.f[1], rnd = ins.f[3];
      const bool sgn = ins.f[2];
      each_lane(ex, [&](unsigned l) {
        const uint64_t r = cv_f2i(cvt_raw(ins.src[0], l, ssize, ins.f[5]), ssize, ins.src[0].abs, ins.src[0].neg, ins.f[4] != 0, dsize, sgn, rnd);
        if (dsize == 3) write64(w, ins.dst[0], l, r);
        else write32(w, ins.dst[0], l, static_cast<uint32_t>(r));
      });
      return;
    }
    case Op::F2F: {
      const unsigned dsize = ins.f[0], ssize = ins.f[1], rnd = ins.f[3];
      each_lane(ex, [&](unsigned l) {
        const uint64_t r = cv_f2f(cvt_raw(ins.src[0], l, ssize, ins.f[5]), ssize, ins.src[0].abs, ins.src[0].neg, dsize, rnd);
        if (dsize == 3) write64(w, ins.dst[0], l, r);
        else write32(w, ins.dst[0], l, static_cast<uint32_t>(r));
      });
      return;
    }
    case Op::F2FP:
      if (ins.f[5] == 4 && ins.f[4] == 0) {   // PACK_B: F32 to TF32 (to nearest, ties away)
        each_lane(ex, [&](unsigned l) {
          uint32_t v = read32(w, ins.src[0], l);
          if ((v & 0x7f800000u) != 0x7f800000u) v = (v + 0x1000u) & 0xffffe000u;
          write32(w, ins.dst[0], l, v);
        });
        return;
      }
      if (ins.f[3] >= 6 || ins.f[5] == 4) {   // the narrow forms: FP8, FP6, FP4, UE8M0
        // The format, as the decoder names it (10 E4M3, 11 E5M2, 12 E3M2,
        // 13 E2M3, 14 E2M1, 15 UE8M0); before sm_100 only 6 (E5M2) and 7.
        const bool unpack = ins.f[5] == 4, sat = ins.f[6], relu = ins.f[2];
        unsigned fmt = unpack ? ins.f[4] : ins.f[3];
        if (fmt == 7 || (unpack && fmt == 3)) fmt = 10;
        else if (fmt == 6 || (unpack && fmt == 2)) fmt = 11;
        const unsigned width = fmt == 14 ? 4 : 8;   // bits a value takes in the pair
        // One value of the format, as the PTX engine's cvt reads and writes it
        // (vgpu/exec/numerics.hpp).
        const auto decode = [&](uint32_t code) -> double {
          switch (fmt) {
            case 10: return exec::fp8_value(code, false);
            case 11: return exec::fp8_value(code, true);
            case 12: return exec::mx_float_value(code & 0x3F, 3, 2, 3);
            case 13: return exec::mx_float_value(code & 0x3F, 2, 3, 1);
            case 14: return exec::mx_float_value(code & 0xF, 2, 1, 1);
            default: return code == 0xFF ? std::numeric_limits<double>::quiet_NaN() : std::ldexp(1.0, int(code) - 127);
          }
        };
        const auto encode = [&](double v, unsigned l) -> uint32_t {
          if (relu && !std::isnan(v) && std::signbit(v)) v = 0.0;   // .relu sends -0 and negatives to +0 (measured)
          switch (fmt) {
            case 10: return exec::fp8_bits(v, false, sat);
            case 11: return exec::fp8_bits(v, true, sat);
            case 12: return exec::small_float_bits(v, 3, 2, 3);
            case 13: return exec::small_float_bits(v, 2, 3, 1);
            case 14: return exec::small_float_bits(v, 2, 1, 1);
            default: {
              const uint32_t c = exec::ue8m0_bits(v, ins.f[1] == 2, sat);   // .RZ, or .RP
              if (c == ~0u) fault(w, ins, l, "F2FP to UE8M0 of a negative value, which the ISA does not define", Err::UnsupportedPtx);
              return c;
            }
          }
        };
        each_lane(ex, [&](unsigned l) {
          if (unpack) {   // b's pair (low first, or its upper half's) to two halves
            const uint32_t v = read32(w, ins.src[0], l) >> (ins.f[7] ? 16 : 0);
            uint32_t r = 0;
            for (unsigned h = 0; h < 2; ++h) {
              double x = decode((v >> (width * h)) & ((1u << width) - 1));
              uint32_t half;
              if (relu && std::isnan(x)) {
                half = 0x7FFF;   // canonical NaN
              } else {
                if (relu && x < 0) x = 0.0;
                half = ins.f[0] ? exec::bf16_bits(x) : exec::f16_bits(x);
              }
              r |= half << (16 * h);
            }
            write32(w, ins.dst[0], l, r);
            return;
          }
          const double a = f32src(ins.src[0], l, false), b = f32src(ins.src[1], l, false);
          uint32_t r = (encode(a, l) << width) | encode(b, l);
          // MERGE_C: C moves up past the new pair, which is how ptxas builds a
          // word of pairs -- each conversion's C the one before it (four FP4
          // bytes, two FP6/FP8 halves).
          if (ins.f[5] == 1) r |= read32(w, ins.src[2], l) << (2 * width);
          write32(w, ins.dst[0], l, r);
        });
        return;
      }
      each_lane(ex, [&](unsigned l) {
        // MERGE_C (f[5] == 2): the one source (src[0]) into the low half and the merged-in register (src[1], RZ: see executes()) above.
        const bool merge = ins.f[5] == 2;
        float a = merge ? 0.0f : f32src(ins.src[0], l, false), b = f32src(ins.src[merge ? 0 : 1], l, false);
        if (ins.f[2]) {   // .RELU: a negative value or -0 becomes +0 (an RTX 3060); a NaN stays one
          if (a == a && std::signbit(a)) a = 0;
          if (b == b && std::signbit(b)) b = 0;
        }
        // A NaN packs to 0x7fff in either format, whatever its sign and payload (an RTX 3060, as the PTX engine's cvt). The rounding
        // mode (ins.f[1]: 0 nearest even, 1 RM, 2 RP, 3 RZ) applies to both values.
        // .SATFINITE (f[6]) turns an infinity the conversion made, or one it was given, into the largest finite value of its sign.
        const auto half = [&](float v) -> uint32_t {
          if (v != v) return 0x7fffu;
          uint32_t h = f32_to_narrow_directed(v, ins.f[0], ins.f[1]);
          if (ins.f[6] && (h & 0x7fffu) == (ins.f[0] ? 0x7f80u : 0x7c00u)) h = (h & 0x8000u) | (ins.f[0] ? 0x7f7fu : 0x7bffu);
          return h;
        };
        write32(w, ins.dst[0], l, merge ? half(b) : (half(a) << 16) | half(b));
      });
      return;
    case Op::I2IP:
      each_lane(ex, [&](unsigned l) {
        const unsigned t = ins.f[0], bits = t < 2 ? 8 : 16;
        const bool sgn = t & 1;
        const int64_t lo = sgn ? -(int64_t{1} << (bits - 1)) : 0, hi = sgn ? (int64_t{1} << (bits - 1)) - 1 : (int64_t{1} << bits) - 1;
        const auto sat = [&](uint32_t v) {
          return static_cast<uint32_t>(std::clamp<int64_t>(static_cast<int32_t>(v), lo, hi)) & ((1u << bits) - 1);
        };
        uint64_t d = sat(read32(w, ins.src[1], l)) | (static_cast<uint64_t>(sat(read32(w, ins.src[0], l))) << bits);
        d |= static_cast<uint64_t>(read32(w, ins.src[2], l)) << (2 * bits);
        write32(w, ins.dst[0], l, static_cast<uint32_t>(d));
      });
      return;
    case Op::I2I:
      each_lane(ex, [&](unsigned l) {
        const int32_t v = static_cast<int32_t>(read32(w, ins.src[0], l));
        int32_t lo, hi;
        switch (ins.f[0]) {
          case 0: lo = 0; hi = 255; break;
          case 1: lo = -128; hi = 127; break;
          case 2: lo = 0; hi = 65535; break;
          default: lo = -32768; hi = 32767; break;
        }
        write32(w, ins.dst[0], l, static_cast<uint32_t>(std::clamp(v, lo, hi)));
      });
      return;
    case Op::HADD2: case Op::HMUL2: case Op::HFMA2: {
      const bool bf = ins.f[0], f32out = ins.f[1], fz = ins.f[2], st = ins.f[3];
      // The plain HFMA2 Rd, Ra, Rb, Rc of f16 halves (registers, no swizzle, no |.| or -) is one SIMD kernel
      // (vgpu/simd/simd.hpp: hfma2_m); it gives the bits the lane loop below gives (tests/unit/test_simd.cpp).
      if (ins.op == Op::HFMA2 && !bf && !f32out && !st && !fz && !ins.f[5] && simd::enabled() && ins.src.size() >= 3 &&
          ins.dst[0].kind == Kind::Reg) {
        const auto plain = [](const Operand& o) { return o.kind == Kind::Reg && !o.abs && !o.neg && o.suffix.empty(); };
        if (plain(ins.src[0]) && plain(ins.src[1]) && plain(ins.src[2])) {
          static const uint32_t kZero[32] = {};
          const auto lanes_of = [&](const Operand& o) -> const uint32_t* { return o.reg == kRZ ? kZero : &w.reg(o.reg, 0); };
          const uint32_t *a = lanes_of(ins.src[0]), *b = lanes_of(ins.src[1]), *c = lanes_of(ins.src[2]);
          if (ins.dst[0].reg != kRZ) simd::kernels().hfma2_m(&w.reg(ins.dst[0].reg, 0), a, b, c, ex, 32, 2);
          return;
        }
      }
      // A source's two lanes (low, high) as floats, after its swizzle.
      const auto halves = [&](const Operand& o, unsigned l, float out[2]) {
        if (o.kind == Kind::FImm) {   // split immediates: each is one half, for both lanes
          const float v = bf ? bf16_to_f32(static_cast<uint16_t>(o.fbits)) : half_to_f32(static_cast<uint16_t>(o.fbits));
          out[0] = out[1] = v;
          return;
        }
        const uint32_t v = read32(w, o, l);
        if (o.suffix == ".F32") {
          out[0] = out[1] = as_f32(v);
        } else {
          const auto conv = [&](uint16_t h) { return bf ? bf16_to_f32(h) : half_to_f32(h); };
          float lo = conv(static_cast<uint16_t>(v)), hi = conv(static_cast<uint16_t>(v >> 16));
          if (o.suffix == ".H0_H0") hi = lo;
          else if (o.suffix == ".H1_H1") lo = hi;
          out[0] = lo;
          out[1] = hi;
        }
        for (int i = 0; i < 2; ++i) {
          if (o.abs) out[i] = std::fabs(out[i]);
          if (o.neg) out[i] = -out[i];
        }
      };
      // .FTZ on an f16 result: the inputs' subnormal halves are signed zeros first, and so is a subnormal result (the PTX engine's
      // half_post; an RTX 3060, e2e ptx_half_forms). The f32 result's flush is its own, below.
      const bool hftz = fz && !bf && !f32out;
      const auto flush_half = [&](float v) { return std::fabs(v) < 6.103515625e-05f && v != 0.0f ? std::copysign(0.0f, v) : v; };   // below 2^-14: an f16 subnormal
      // The immediate pair: the second printed half is the low lane.
      each_lane(ex, [&](unsigned l) {
        float a[2], b[2], c[2] = {0, 0};
        halves(ins.src[0], l, a);
        size_t next = 1;
        if (ins.src.size() > next + 1 && ins.src[next].kind == Kind::FImm && ins.src[next + 1].kind == Kind::FImm) {
          const auto conv = [&](uint32_t h) { return bf ? bf16_to_f32(static_cast<uint16_t>(h)) : half_to_f32(static_cast<uint16_t>(h)); };
          b[1] = conv(ins.src[next].fbits);
          b[0] = conv(ins.src[next + 1].fbits);
          next += 2;
        } else {
          halves(ins.src[next], l, b);
          next += 1;
        }
        if (ins.op == Op::HFMA2) {
          if (ins.src.size() > next + 1 && ins.src[next].kind == Kind::FImm && ins.src[next + 1].kind == Kind::FImm) {
            const auto conv = [&](uint32_t h) { return bf ? bf16_to_f32(static_cast<uint16_t>(h)) : half_to_f32(static_cast<uint16_t>(h)); };
            c[1] = conv(ins.src[next].fbits);
            c[0] = conv(ins.src[next + 1].fbits);
          } else {
            halves(ins.src[next], l, c);
          }
        }
        if (hftz) {
          for (int i = 0; i < 2; ++i) { a[i] = flush_half(a[i]); b[i] = flush_half(b[i]); c[i] = flush_half(c[i]); }
        }
        double r[2];
        for (int i = 0; i < 2; ++i) {
          if (ins.op == Op::HADD2) r[i] = static_cast<double>(a[i]) + b[i];
          else if (ins.op == Op::HMUL2) r[i] = static_cast<double>(a[i]) * b[i];
          else r[i] = bf ? simd::fma_round_odd(static_cast<double>(a[i]), static_cast<double>(b[i]), static_cast<double>(c[i]))   // (rounded once to bf16 below)
                         : std::fma(static_cast<double>(a[i]), static_cast<double>(b[i]), static_cast<double>(c[i]));
          if (st && f32out) r[i] = r[i] != r[i] ? 0.0 : std::clamp(r[i], 0.0, 1.0);
        }
        if (f32out) {
          float f = static_cast<float>(r[0]);
          if (fz) f = ftz(f);
          // (A NaN half widens to the canonical f32 NaN, 0x7fffffff, not to the half's sign and payload: an RTX 3060, as the PTX
          // engine's cvt.f32.f16.)
          write32(w, ins.dst[0], l, f != f ? 0x7fffffffu : f32_bits(f));
          return;
        }
        // A NaN result is the canonical 0x7fff, as the PTX engine writes it.
        uint16_t h[2];
        for (int i = 0; i < 2; ++i) {
          h[i] = r[i] != r[i] ? uint16_t{0x7fff} : bf ? f64_to_bf16(r[i]) : f64_to_half(r[i]);
          // The modifiers on the rounded half, as the PTX engine's half_post applies them: .FTZ a subnormal result to a signed zero,
          // .RELU (HMUL2 and HFMA2) a negative one, -0 included, to +0 (a NaN stays), .SAT a NaN, a negative or -0 to +0 and
          // anything above 1 to 1.
          const bool nan = bf ? (h[i] & 0x7fff) > 0x7f80 : (h[i] & 0x7fff) > 0x7c00;
          if (hftz && (h[i] & 0x7c00) == 0) h[i] &= 0x8000;
          if (ins.f[5] && !nan && (h[i] & 0x8000)) h[i] = 0;
          if (st) {
            if (nan || (h[i] & 0x8000)) h[i] = 0;
            else if (h[i] > (bf ? 0x3f80 : 0x3c00)) h[i] = bf ? 0x3f80 : 0x3c00;
          }
        }
        write32(w, ins.dst[0], l, h[0] | (static_cast<uint32_t>(h[1]) << 16));
      });
      return;
    }
    case Op::HMNMX2: case Op::VHMNMX: {
      // Reduce each half independently, as a chain of PTX min/max ops: skip NaNs unless .NAN, prefer -0 for min and +0 for max,
      // and flush subnormals to signed zeros with .FTZ. HMNMX2.XORSIGN applies the XOR of the original input signs to the magnitude.
      const bool bf = ins.f[0], fz = ins.f[1], nanp = ins.f[2], xs = ins.f[3];
      const bool three = ins.op == Op::VHMNMX;
      const bool imm_pair = ins.src[1].kind == Kind::FImm;
      const size_t next = imm_pair ? 3 : 2;
      each_lane(ex, [&](unsigned l) {
        const bool mn = pred(w, ins.src.back(), l);
        // A source's two halves, after its swizzle: the raw bits, and with |.| and - applied.
        const auto halves = [&](const Operand& o, uint16_t raw[2], uint16_t val[2]) {
          const uint32_t v = read32(w, o, l);
          raw[0] = static_cast<uint16_t>(v);
          raw[1] = static_cast<uint16_t>(v >> 16);
          if (o.suffix == ".H0_H0") raw[1] = raw[0];
          else if (o.suffix == ".H1_H1") raw[0] = raw[1];
          for (int i = 0; i < 2; ++i) {
            val[i] = raw[i];
            if (o.abs) val[i] &= 0x7fffu;
            if (o.neg) val[i] ^= 0x8000u;
          }
        };
        uint16_t ar[2], av[2], br[2], bv[2], cr[2], cv[2];
        halves(ins.src[0], ar, av);
        if (imm_pair) {
          br[1] = bv[1] = static_cast<uint16_t>(ins.src[1].fbits);   // the high half prints first
          br[0] = bv[0] = static_cast<uint16_t>(ins.src[2].fbits);
        } else {
          halves(ins.src[1], br, bv);
        }
        if (three) halves(ins.src[next], cr, cv);
        uint32_t out = 0;
        for (int i = 0; i < 2; ++i) {
          const auto value = [&](uint16_t bits) -> double {
            const uint16_t h = fz_half(bits, bf, fz);
            return bf ? bf16_to_f32(h) : half_to_f32(h);
          };
          const auto reduce = [&](double x, double y) {
            if (x == 0 && y == 0) {
              const bool sx = std::signbit(x), sy = std::signbit(y);
              return (mn ? sx || sy : sx && sy) ? -0.0 : 0.0;
            }
            return mn ? std::fmin(x, y) : std::fmax(x, y);
          };
          const double x = value(av[i]), y = value(bv[i]);
          double v = reduce(x, y);
          bool any_nan = x != x || y != y;
          if (three) {
            const double z = value(cv[i]);
            any_nan = any_nan || z != z;
            v = reduce(v, z);
          }
          if (nanp && any_nan) v = std::numeric_limits<double>::quiet_NaN();
          uint16_t h = v != v ? uint16_t{0x7fff} : bf ? f64_to_bf16(v) : f64_to_half(v);
          const bool h_nan = bf ? (h & 0x7fffu) > 0x7f80u : (h & 0x7fffu) > 0x7c00u;
          if (xs && !h_nan) h = static_cast<uint16_t>((h & 0x7fffu) | ((ar[i] ^ br[i]) & 0x8000u));
          out |= static_cast<uint32_t>(fz_half(h, bf, fz)) << (16 * i);
        }
        write32(w, ins.dst[0], l, out);
      });
      return;
    }
    case Op::FMNMX3:   // the min (p) or max of three, NaN losing unless .NAN
      each_lane(ex, [&](unsigned l) {
        const bool fz = ins.f[0], mn = pred(w, ins.src[3], l);
        float r = f32src(ins.src[0], l, fz);
        bool nan = r != r;
        for (int i = 1; i < 3; ++i) {
          const float b = f32src(ins.src[i], l, fz);
          nan = nan || b != b;
          if (r != r) r = b;
          else if (b != b) continue;
          else if (r == 0 && b == 0) r = mn ? (std::signbit(r) ? r : b) : (std::signbit(r) ? b : r);
          else r = mn ? std::min(r, b) : std::max(r, b);
        }
        // (Three NaNs give the canonical NaN, as FMNMX does for two -- measured on an RTX 3060; not measured on an sm_100 part.)
        write32(w, ins.dst[0], l, (ins.f[1] && nan) || r != r ? 0x7fffffffu : f32_bits(r));
      });
      return;
    case Op::FSETP: case Op::FSET: {
      const unsigned cmp = ins.f[0], bop = ins.f[1];
      const bool fz = ins.f[2];
      each_lane(ex, [&](unsigned l) {
        const float a = f32src(ins.src[0], l, fz), b = f32src(ins.src[1], l, fz);
        const bool acc = pred(w, ins.src[2], l), r = float_cmp(cmp, a, b);
        if (ins.op == Op::FSET) {
          write32(w, ins.dst[0], l, bool_op(bop, r, acc) ? f32_bits(1.0f) : 0u);
        } else {
          set_pred(w, ins.dst[0], l, bool_op(bop, r, acc));
          set_pred(w, ins.dst[1], l, bool_op(bop, !r, acc));
        }
      });
      return;
    }
    case Op::FSEL:
      each_lane(ex, [&](unsigned l) {
        const Operand& o = pred(w, ins.src[2], l) ? ins.src[0] : ins.src[1];
        uint32_t v = read32(w, o, l);
        if (o.abs) v &= 0x7fffffffu;
        if (o.neg) v ^= 0x80000000u;
        write32(w, ins.dst[0], l, v);
      });
      return;
    case Op::DSETP: {
      const unsigned cmp = ins.f[0], bop = ins.f[1];
      each_lane(ex, [&](unsigned l) {
        const double a = f64src(ins.src[0], l), b = f64src(ins.src[1], l);
        const bool acc = pred(w, ins.src[2], l);
        if (cmp == 0 || cmp == 15) {
          // MIN/MAX: whether a is the answer (a NaN loses; of two zeros MIN
          // takes the negative one), and whether both are NaN -- what fmin
          // and fmax need to pick a register pair and quiet the NaN.
          const bool an = a != a, bn = b != b;
          bool pick_a;
          if (an || bn) pick_a = !an;
          else if (a == b) pick_a = cmp == 0 ? std::signbit(a) : !std::signbit(a);
          else pick_a = cmp == 0 ? a < b : a > b;
          set_pred(w, ins.dst[0], l, bool_op(bop, pick_a, acc));
          set_pred(w, ins.dst[1], l, an && bn);
          return;
        }
        const bool r = float_cmp(cmp, a, b);
        set_pred(w, ins.dst[0], l, bool_op(bop, r, acc));
        set_pred(w, ins.dst[1], l, bool_op(bop, !r, acc));
      });
      return;
    }
    case Op::FRND: {
      const unsigned rnd = ins.f[0], dsz = ins.f[2], ssz = ins.f[3];
      const bool fz = ins.f[1];
      each_lane(ex, [&](unsigned l) {
        const uint64_t r = cv_frnd(cvt_raw(ins.src[0], l, ssz, ins.f[5]), ssz, ins.src[0].abs, ins.src[0].neg, fz, dsz, rnd);
        if (dsz == 3) write64(w, ins.dst[0], l, r);
        else write32(w, ins.dst[0], l, static_cast<uint32_t>(r));
      });
      return;
    }
    case Op::FCHK:
      // Whether a / b must take the division's slow path. Saying yes always
      // is exact: the slow path is correctly rounded for every input, the
      // fast one only for the inputs this check lets through.
      // (Turbo: from the operands' exponents, vgpu/exec/fchk_turbo.hpp.)
      each_lane(ex, [&](unsigned l) {
        set_pred(w, ins.dst[0], l,
                 !vgpu::mufu::turbo() || vgpu::mufu::fchk_slow(read32(w, ins.src[0], l), read32(w, ins.src[1], l)));
      });
      return;
    case Op::HSETP2: case Op::HSET2: {
      const unsigned cmp = ins.f[0], bop = ins.f[1];
      const bool bf_result = ins.f[2], bf16 = ins.f[3], fz = ins.f[4];
      // (.FTZ flushes the subnormal HALVES of the operands -- an RTX 3060 -- not the float they convert to, which is never subnormal.)
      const auto conv = [&](uint16_t h) { return bf16 ? bf16_to_f32(fz_half(h, true, fz)) : half_to_f32(fz_half(h, false, fz)); };
      const auto halves = [&](const Operand& o, unsigned l, float out[2]) {
        const uint32_t v = read32(w, o, l);
        float lo = conv(static_cast<uint16_t>(v)), hi = conv(static_cast<uint16_t>(v >> 16));
        if (o.suffix == ".H0_H0") hi = lo;
        else if (o.suffix == ".H1_H1") lo = hi;
        else if (o.suffix == ".F32") lo = hi = as_f32(v);
        out[0] = lo;
        out[1] = hi;
        for (int i = 0; i < 2; ++i) {
          if (o.abs) out[i] = std::fabs(out[i]);
          if (o.neg) out[i] = -out[i];
        }
      };
      each_lane(ex, [&](unsigned l) {
        float a[2], b[2];
        halves(ins.src[0], l, a);
        size_t next;
        if (ins.src.size() > 3 && ins.src[1].kind == Kind::FImm && ins.src[2].kind == Kind::FImm) {
          b[1] = conv(static_cast<uint16_t>(ins.src[1].fbits));   // the high half prints first
          b[0] = conv(static_cast<uint16_t>(ins.src[2].fbits));
          next = 3;
        } else {
          halves(ins.src[1], l, b);
          next = 2;
        }
        const bool acc = pred(w, ins.src[next], l);
        bool r[2];
        for (int i = 0; i < 2; ++i) r[i] = bool_op(bop, float_cmp(cmp, a[i], b[i]), acc);
        if (ins.op == Op::HSETP2) {
          set_pred(w, ins.dst[0], l, r[0]);
          set_pred(w, ins.dst[1], l, r[1]);
        } else {
          const uint32_t one = bf16 ? 0x3f80u : 0x3c00u;
          uint32_t v = 0;
          for (int i = 0; i < 2; ++i)
            if (r[i]) v |= (bf_result ? one : 0xffffu) << (16 * i);
          write32(w, ins.dst[0], l, v);
        }
      });
      return;
    }
    default:
      fault(w, ins, 0, std::string("SASS: ") + op_name(ins.op) + " is not implemented yet", Err::UnsupportedPtx);
  }
}

// ---- memory ------------------------------------------------------------------

// A warp's shared-memory access of `n` lanes of `bytes` bytes, taking `passes` passes through the banks.
inline void count_shared(exec::LaunchStats& st, bool store, uint64_t n, uint32_t bytes, uint64_t passes) {
  if (st.skip_memory_counts) return;   // turbo, nothing reads them (patch 0066)
  (store ? st.shared_stores : st.shared_loads) += n;
  (store ? st.shared_bytes_written : st.shared_bytes_read) += n * bytes;
  ++st.shared_requests;
  ++(store ? st.shared_requests_st : st.shared_requests_ld);
  st.shared_bank_conflicts += passes - 1;
  (store ? st.shared_bank_conflicts_st : st.shared_bank_conflicts_ld) += passes - 1;
}

// A warp's global access of `n` lanes of `bytes` bytes touching `distinct` sectors.
inline void count_global(exec::LaunchStats& st, bool store, uint64_t n, uint32_t bytes, uint64_t distinct) {
  if (st.skip_memory_counts) return;   // turbo, nothing reads them (patch 0066)
  (store ? st.global_stores : st.global_loads) += n;
  (store ? st.global_bytes_written : st.global_bytes_read) += n * bytes;
  st.global_sectors += distinct;
  ++st.global_requests;
  (store ? st.global_sectors_st : st.global_sectors_ld) += distinct;
  ++(store ? st.global_requests_st : st.global_requests_ld);
  (store ? st.global_bytes_st : st.global_bytes_ld) += n * bytes;
}

// Counts one warp-level access: per-lane operations and bytes, the 32-byte
// sectors the lanes' addresses touch, and shared-memory bank conflicts.
void count_access(exec::LaunchStats& st, int space /* 0 global, 1 shared, 2 local */, bool store,
                  const uint64_t* addr, Mask lanes, uint32_t bytes) {
  if (st.skip_memory_counts) return;   // turbo, nothing reads them (patch 0066)
  const uint64_t n = popc(lanes);
  if (!n) return;
  switch (space) {
    case 0: {
      count_global(st, store, n, bytes, exec::memcount::distinct_sectors_uncapped(addr, lanes, 32, bytes));
      break;
    }
    case 1: {
      // 32 banks of 4 bytes: lanes on different words of one bank take a
      // pass each; lanes on the same word share one.
      count_shared(st, store, n, bytes, exec::memcount::sass_bank_passes(addr, lanes, 32, bytes));
      break;
    }
    default: {
      const uint64_t distinct = exec::memcount::distinct_sectors_uncapped(addr, lanes, 32, bytes);
      (store ? st.local_stores : st.local_loads) += n;
      (store ? st.local_bytes_written : st.local_bytes_read) += n * bytes;
      st.local_sectors += distinct;
      ++st.local_requests;
      break;
    }
  }
}

// count_access of a shared-memory access, with the host thread's table of bank passes by shape (a table in the Block would
// be the same thing, but it moves the heap blocks that follow it, and the tensor-core tile kernels are sensitive to where
// their buffers sit; made by the thread's first shared access).
exec::memcount::BankMemo& thread_bank_memo() {
  thread_local std::unique_ptr<exec::memcount::BankMemo> memo;
  if (!memo) memo = std::make_unique<exec::memcount::BankMemo>();
  return *memo;
}

void count_shared_access(exec::LaunchStats& st, bool store, const uint64_t* addr, Mask lanes, uint32_t bytes) {
  if (st.skip_memory_counts) return;   // turbo, nothing reads them (patch 0066)
  const uint64_t n = popc(lanes);
  if (!n) return;
  exec::memcount::BankMemo* const memo = &thread_bank_memo();
  count_shared(st, store, n, bytes, exec::memcount::sass_bank_passes_memo(*memo, addr, lanes, 32, bytes));
}

// count_shared_access for a warp given as 32-bit offsets (the tier's shared-memory handler): the same counts, without widening them.
// (`hint`: the instruction's own place to look first in the table, MOp::way; `fast`: VGPU_FASTCOUNT is not off.)
void count_shared_offsets(exec::LaunchStats& st, bool store, const uint32_t* offs, Mask lanes, uint32_t bytes, uint8_t* hint, bool fast) {
  if (st.skip_memory_counts) return;   // turbo, nothing reads them (patch 0066)
  const uint64_t n = popc(lanes);
  if (!n) return;
  exec::memcount::BankMemo* const memo = &thread_bank_memo();
  // (The AVX2 form of the same function: the table's first look made in registers; null below AVX2, and not used when VGPU_FASTCOUNT is off, which `fast` says.)
  const simd::BankOffsetsFn avx2 = fast ? simd::bank_offsets_kernel() : nullptr;
  count_shared(st, store, n, bytes, avx2 ? avx2(*memo, offs, lanes, bytes, hint) : exec::memcount::sass_bank_passes_offsets(*memo, offs, lanes, bytes, hint));
}

// count_access for a coalesced run: the lanes of `ex`, which are the `count` consecutive ones from `first`, made their
// accesses of `bytes` bytes at g0, g0 + bytes, ... in global memory. The lanes' sectors are those from the first
// byte's to the last's (memcount::run_sectors), so no address array is built; when that closed form does not apply
// (VGPU_FASTCOUNT=0, or a run that would wrap) the addresses are built and counted as count_access does.
void count_run(exec::LaunchStats& st, bool store, uint64_t g0, unsigned first, unsigned count, Mask ex, uint32_t bytes) {
  if (st.skip_memory_counts) return;   // turbo, nothing reads them (patch 0066)
  uint64_t distinct;
  if (!exec::memcount::run_sectors(g0, uint64_t{count} * bytes, distinct)) {
    uint64_t addrs[32] = {};
    for (unsigned i = 0; i < count; ++i) addrs[first + i] = g0 + uint64_t{i} * bytes;
    count_access(st, 0, store, addrs, ex, bytes);
    return;
  }
  count_global(st, store, count, bytes, distinct);
}

// count_access of a full warp's global access whose 32 addresses are known to be a0 + l * stride (modulo 2^64): counted by the closed forms of a
// progression without a pass over the addresses (memcount::full_warp_progression_sectors). False, with nothing counted, when they do not apply (the
// caller then counts the addresses as count_access does).
// (Inlined into the tier's global-access handler: as a function of its own it saved and restored six registers for a dozen operations, and asked
// VGPU_FASTCOUNT through the GOT; the caller asks `fast` of the launch's own copy.)
[[gnu::always_inline]] inline bool count_global_progression(exec::LaunchStats& st, bool store, uint64_t a0, uint64_t stride, uint32_t bytes, bool fast) {
  if (st.skip_memory_counts) return true;   // turbo, nothing reads them (patch 0066): counted, as far as the caller is concerned
  uint64_t distinct;
  if (!fast || !exec::memcount::detail::full_warp_progression_sectors(a0, stride, bytes, distinct)) return false;
  count_global(st, store, 32, bytes, distinct);
  return true;
}

// One lane's access to shared or local memory moves `B` bytes (1, 2, 4, 8 or 16) between the register file and an array.
// The words are copied one at a time, each with a copy whose size is known at compile time (a move, not a call into
// libc): the first versions put the words in a four-word temporary and copied it with a copy of `bytes` bytes, which
// was a library call per lane, and, for 8 and 16 bytes, a load that had to wait for the four narrow stores that made
// the temporary (store forwarding cannot join them). What lands in memory and in the registers is the same bytes.
template <unsigned B, class Word>
inline void store_lane_bytes(uint8_t* dst, Word&& word) {
  if constexpr (B < 4) {
    const uint32_t v = word(0u);
    std::memcpy(dst, &v, B);
  } else {
    for (unsigned i = 0; i < B / 4; ++i) {
      const uint32_t v = word(i);
      std::memcpy(dst + 4 * i, &v, 4);
    }
  }
}
template <unsigned B>
inline uint32_t load_lane_word(const uint8_t* src, unsigned i = 0) {   // (the i-th word; for B < 4, the low B bytes)
  uint32_t v = 0;
  std::memcpy(&v, src + 4 * i, B < 4 ? B : 4);
  return v;
}
// Calls f with the width as a std::integral_constant, for the widths above; false for any other (the caller's general code).
template <class F>
inline bool with_lane_width(unsigned bytes, F&& f) {
  switch (bytes) {
    case 1: f(std::integral_constant<unsigned, 1>{}); return true;
    case 2: f(std::integral_constant<unsigned, 2>{}); return true;
    case 4: f(std::integral_constant<unsigned, 4>{}); return true;
    case 8: f(std::integral_constant<unsigned, 8>{}); return true;
    case 16: f(std::integral_constant<unsigned, 16>{}); return true;
    default: return false;
  }
}

void Runner::exec_mem(Block& blk, Warp& w, const Instr& ins, Mask ex) {
  if (race_) g_race_ins = &ins;   // (a race report names the instruction)
  const unsigned size = ins.f[0];
  const uint32_t bytes = size <= 1 ? 1 : size <= 3 ? 2 : size == 4 ? 4 : size == 5 ? 8 : size == 8 ? 32 : 16;
  // A loaded byte or half to 32 bits: zero- or sign-extended (sizes 0 to 3: u8, s8, u16, s16), or the word as it is. (As shifts, not
  // a switch: it is made for every lane.)
  const unsigned ext_shift = size <= 1 ? 24u : size <= 3 ? 16u : 0u;
  const bool ext_signed = size == 1 || size == 3;
  const auto extend = [=](uint32_t v) -> uint32_t {
    const uint32_t t = v << ext_shift;
    return ext_signed ? static_cast<uint32_t>(static_cast<int32_t>(t) >> ext_shift) : t >> ext_shift;
  };
  // The address of a memory operand for one lane: the register (64-bit for
  // .E and the .64 forms), the uniform register when there is one, and the
  // offset. Operand::text holds the printed form; its parts are re-read here.
  const auto address = [&](const Operand& a, unsigned l, bool wide, bool with_ur, unsigned ur_pos, unsigned stride) {
    uint64_t v = 0;
    // Turing's global forms (a register beside a 64-bit uniform base).
    if (m_.sm < 80 && !stride && ins.w.bit(72) && ins.op != Op::LDS && ins.op != Op::STS && ins.op != Op::LDL &&
        ins.op != Op::STL && ins.op != Op::ATOMS) {
      const unsigned ra = static_cast<unsigned>(ins.w.field(24, 8));
      if (ra != kRZ) v = ins.w.bit(90) || !ins.w.bit(91) ? (w.reg(ra, l) | (static_cast<uint64_t>(w.reg(ra + 1, l)) << 32))
                                                         : w.reg(ra, l);
      if (ins.w.bit(91)) {
        const unsigned u = static_cast<unsigned>(ins.w.field(ur_pos, 6));
        if (u != 63) v += w.ur[u] | (static_cast<uint64_t>(w.ur[u + 1]) << 32);
      }
      return v + static_cast<uint64_t>(a.imm);
    }
    const unsigned ra = static_cast<unsigned>(ins.w.field(24, 8));
    if (ra != kRZ) v = wide ? (w.reg(ra, l) | (static_cast<uint64_t>(w.reg(ra + 1, l)) << 32)) : w.reg(ra, l);
    if (stride) v *= stride;
    if (with_ur) {
      const unsigned u = static_cast<unsigned>(ins.w.field(ur_pos, m_.sm >= 100 ? 8 : 6));
      if (u != (m_.sm >= 100 ? 255u : 63u)) v += w.ur[u];
    }
    return v + static_cast<uint64_t>(a.imm);
  };
  // The same addresses for all the lanes of `lanes` at once, the instruction's fields decoded once: base + each lane's register
  // (a pair if `wide`). For the forms of sm_80 and later; Turing's global forms (above) take `address`.
  const auto row_addresses = [&](const Operand& a, bool wide, bool with_ur, unsigned ur_pos, Mask lanes, uint64_t* out,
                                 unsigned stride = 0) {
    const unsigned ra = static_cast<unsigned>(ins.w.field(24, 8));
    uint64_t base = static_cast<uint64_t>(a.imm);
    if (with_ur) {
      const unsigned u = static_cast<unsigned>(ins.w.field(ur_pos, m_.sm >= 100 ? 8 : 6));
      if (u != (m_.sm >= 100 ? 255u : 63u)) base += w.ur[u];
    }
    if (ra == kRZ) {
      for (Mask m = lanes; m; m &= m - 1) out[std::countr_zero(m)] = base;
      return;
    }
    const uint32_t* lo = &w.reg(ra, 0);
    if (lanes == kAll) {   // a full warp (the usual case): all 32 in a counted loop, which needs no lane-by-lane bit search
      const uint32_t mul = stride ? stride : 1;
      if (wide) {
        const uint32_t* hi = &w.reg(ra + 1, 0);
        for (unsigned l = 0; l < 32; ++l) out[l] = (lo[l] | (static_cast<uint64_t>(hi[l]) << 32)) * mul + base;
      } else {
        for (unsigned l = 0; l < 32; ++l) out[l] = uint64_t{lo[l]} * mul + base;
      }
      return;
    }
    if (wide) {
      const uint32_t* hi = &w.reg(ra + 1, 0);
      for (Mask m = lanes; m; m &= m - 1) {
        const unsigned l = static_cast<unsigned>(std::countr_zero(m));
        out[l] = (lo[l] | (static_cast<uint64_t>(hi[l]) << 32)) * (stride ? stride : 1) + base;
      }
    } else {
      for (Mask m = lanes; m; m &= m - 1) {
        const unsigned l = static_cast<unsigned>(std::countr_zero(m));
        out[l] = uint64_t{lo[l]} * (stride ? stride : 1) + base;
      }
    }
  };
  switch (ins.op) {
    case Op::LDG: case Op::LD: case Op::STG: case Op::ST: {
      const bool store = ins.op == Op::STG || ins.op == Op::ST;
      const bool generic = ins.op == Op::LD || ins.op == Op::ST;
      // A store is progress for a warp that waits on another's (Runner::mem_write says so). The coalesced and scattered fast paths below
      // write without it, and a warp that was doing nothing but storing then counted as idle, which let break_spin_wait release lanes
      // parked at a BSYNC before the others had arrived (group_ballot_barrier built for sm_75: ballots over part of a group, with
      // VGPU_FASTPATH=1 only).
      if (store) w.idle_yields = 0;
      const bool e = ins.w.bit(72);
      const bool wide = e || ins.w.bit(90);
      const bool ur = ins.w.bit(91) && !e;
      const Operand& a = ins.src[0];   // the address (a store's data is src[1])
      uint64_t addrs[32] = {};
      int space = 0;
      // A coalesced access -- consecutive lanes on consecutive elements of 1, 2, 4 or 8 bytes -- in plain
      // global memory moves as one run: MemoryManager::load_run / store_run do what the loop below does
      // element by element (each element one relaxed atomic access) with one allocation lookup, and decline
      // (return false, having done nothing) whenever the two could differ; then the loop runs as before.
      if (fast_ && !generic && (bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8) && ex && ((ex + (ex & -ex)) & ex) == 0) {
        const unsigned first = static_cast<unsigned>(std::countr_zero(ex));
        const unsigned count = popc(ex);
        uint64_t g0;
        bool run;
        if (m_.sm >= 80) {
          // (the addresses of all the lanes, then compared with a run of consecutive elements)
          uint64_t ra[32];
          row_addresses(a, wide, ur, store ? 64 : 32, ex, ra);
          g0 = ra[first];
          uint64_t diff = 0;
          for (unsigned i = 0; i < count; ++i) diff |= ra[first + i] ^ (g0 + uint64_t{i} * bytes);
          run = diff == 0 && !(g0 >= kConstWindow && g0 < kConstWindow + (uint64_t{1} << 32));
        } else {
          g0 = address(a, first, wide, ur, store ? 64 : 32, 0);
          run = !(g0 >= kConstWindow && g0 < kConstWindow + (uint64_t{1} << 32));
          for (unsigned i = 0; run && i < count; ++i) {
            const uint64_t g = address(a, first + i, wide, ur, store ? 64 : 32, 0);
            run = g == g0 + uint64_t{i} * bytes;
          }
        }
        if (run && (g0 + uint64_t{count} * bytes - 1 < kConstWindow || g0 >= kConstWindow + (uint64_t{1} << 32))) {
          uint8_t buf[32 * 16];
          const uint32_t unit = bytes > 8 ? 8 : bytes;   // (a 16-byte access moves as two 8-byte elements)
          bool done = false;
          if (store) {
            const Operand& d = ins.src[1];
            if (bytes == 4 && d.kind == Kind::Reg) {   // (a word a lane: the register's lanes as they are)
              if (d.reg == kRZ) std::memset(buf, 0, count * 4);
              else std::memcpy(buf, &w.reg(d.reg, first), count * 4);
            } else {
              for (unsigned i = 0; i < count; ++i) {
                if (bytes <= 4) {
                  const uint32_t v = read32(w, d, first + i);
                  std::memcpy(buf + i * bytes, &v, bytes);
                } else {
                  uint32_t v[4];
                  for (unsigned k = 0; k < bytes / 4; ++k) v[k] = d.reg == kRZ ? 0 : w.reg(d.reg + k, first + i);
                  std::memcpy(buf + i * bytes, v, bytes);
                }
              }
            }
            done = mem_.store_run(g0, buf, uint64_t{count} * bytes, unit);
            // (A run in one host-mapped buffer: the lanes' atomic accesses made together; a store is progress for a warp that spins.)
            if (!done && mem_.store_host_run(g0, buf, uint64_t{count} * bytes, unit)) {
              w.idle_yields = 0;
              done = true;
            }
          } else {
            done = mem_.load_run(g0, buf, uint64_t{count} * bytes, unit) || mem_.load_host_run(g0, buf, uint64_t{count} * bytes, unit);
            if (done) {
              const Operand& d = ins.dst[0];
              if (bytes == 4 && d.kind == Kind::Reg) {
                if (d.reg != kRZ) std::memcpy(&w.reg(d.reg, first), buf, count * 4);
              } else {
                for (unsigned i = 0; i < count; ++i) {
                  if (bytes <= 4) {
                    uint32_t v = 0;
                    std::memcpy(&v, buf + i * bytes, bytes);
                    write32(w, d, first + i, extend(v));
                  } else {
                    uint32_t v[4];
                    std::memcpy(v, buf + i * bytes, bytes);
                    if (d.reg != kRZ)
                      for (unsigned k = 0; k < bytes / 4; ++k) w.reg(d.reg + k, first + i) = v[k];
                  }
                }
              }
            }
          }
          if (done) {
            count_run(blk.st, store, g0, first, count, ex, bytes);
            return;
          }
        }
      }
      // A scattered access (a gather, a scatter) of 1 to 8 bytes in plain global memory: the lanes' accesses are made
      // together by MemoryManager::load_batch / store_batch, which do what load_scalar / store_scalar would lane by lane,
      // in this order, or decline (return false, having done nothing) whenever the two could differ -- a fault armed, a
      // host mapping in range, a misaligned access, an address outside the allocation the first is in; the loop below
      // then makes them one at a time and meets any error where it always did.
      if (fast_ && !generic && m_.sm >= 80 && (bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8) && ex) {
        uint64_t ga[32], dense_buf[32], vals[32];
        row_addresses(a, wide, ur, store ? 64 : 32, ex, ga);
        const bool all = ex == kAll;
        // The active lanes in order (all 32 as a counted loop): f(lane, index among the active).
        const auto each_active = [&](auto&& f) {
          if (all) {
            for (unsigned l = 0; l < 32; ++l) f(l, l);
          } else {
            unsigned i = 0;
            for (Mask m = ex; m; m &= m - 1, ++i) f(static_cast<unsigned>(std::countr_zero(m)), i);
          }
        };
        const uint64_t* dense = ga;   // the addresses of the active lanes in order
        unsigned count = 32;
        uint64_t in_const = 0, differ = 0;   // (a lane in the constant window, which the loop below reads through its bank; an address unlike the first's)
        if (all) {
          for (unsigned l = 0; l < 32; ++l) {
            in_const |= (ga[l] - kConstWindow) < (uint64_t{1} << 32);
            differ |= ga[l] ^ ga[0];
          }
        } else {
          count = 0;
          const uint64_t first = ga[std::countr_zero(ex)];
          for (Mask m = ex; m; m &= m - 1) {
            const uint64_t g = ga[std::countr_zero(m)];
            in_const |= (g - kConstWindow) < (uint64_t{1} << 32);
            differ |= g ^ first;
            dense_buf[count++] = g;
          }
          dense = dense_buf;
        }
        if (!in_const) {
          bool done;
          if (store) {
            const Operand& d = ins.src[1];
            each_active([&](unsigned l, unsigned i) {
              if (bytes <= 4) {
                vals[i] = read32(w, d, l) & (bytes == 4 ? 0xffffffffu : (1u << (8 * bytes)) - 1);
              } else {
                vals[i] = d.reg == kRZ ? 0 : (w.reg(d.reg, l) | (static_cast<uint64_t>(w.reg(d.reg + 1, l)) << 32));
              }
            });
            // The lanes all in one host-mapped buffer (zero-copy, managed): their atomic accesses made together; a store is progress
            // for a warp that spins (as mem_write has it). Asked first where the first address may be in a host mapping: store_batch
            // declines every such access, after a lookup in the allocation table under a shared lock.
            if (mem_.host_map_possible(dense[0]) && mem_.host_store_batch(dense, count, bytes, vals)) {
              w.idle_yields = 0;
              done = true;
            } else {
              done = mem_.store_batch(dense, count, bytes, vals);
            }
          } else {
            // Every active lane loading the same address (a broadcast) is one load.
            const bool same = differ == 0;
            done = mem_.host_map_possible(dense[0]) ? mem_.host_load_batch(dense, same ? 1 : count, bytes, vals) ||
                                                          mem_.load_batch(dense, same ? 1 : count, bytes, vals)
                                                    : mem_.load_batch(dense, same ? 1 : count, bytes, vals);
            if (done) {
              const Operand& d = ins.dst[0];
              each_active([&](unsigned l, unsigned i) {
                const uint64_t v = vals[same ? 0 : i];
                if (bytes <= 4) {
                  write32(w, d, l, extend(static_cast<uint32_t>(v)));
                } else if (d.reg != kRZ) {
                  w.reg(d.reg, l) = static_cast<uint32_t>(v);
                  w.reg(d.reg + 1, l) = static_cast<uint32_t>(v >> 32);
                }
              });
            }
          }
          if (done) {
            count_access(blk.st, 0, store, ga, ex, bytes);   // (only the active lanes' addresses are read)
            return;
          }
        }
      }
      each_lane(ex, [&](unsigned l) {
        const uint64_t g = address(a, l, wide, ur, store ? 64 : 32, 0);
        uint64_t off;
        // A global load reads the constant window too (see kConstWindow); the other windows are for generic accesses.
        const bool in_const = g >= kConstWindow && g < kConstWindow + (uint64_t{1} << 32);
        const Space sp = generic || in_const ? classify(g, &off) : (off = g, Space::Global);
        addrs[l] = off;
        check_aligned(w, ins, l, off, bytes, store ? "store" : "load");
        space = sp == Space::Global || sp == Space::Param ? 0 : sp == Space::Shared ? 1 : 2;
        // A 32-byte access (ENL2.256) moves two register quads: a store's low
        // 16 bytes from the first printed, a load's into the second.
        const auto quad = [&](const Operand& d, unsigned i) { return i < 4 ? d.reg + i : 0; };
        if (store) {
          const Operand& d = ins.src[1];
          if (bytes <= 4) {
            const uint32_t v = read32(w, d, l);
            mem_write(blk, w, l, sp, off, &v, bytes);
          } else {
            uint32_t v[8];
            for (unsigned i = 0; i < bytes / 4; ++i) {
              const Operand& q = i < 4 ? d : ins.src[2];
              const unsigned r = quad(q, i % 4);
              v[i] = q.reg == kRZ ? 0 : w.reg(r, l);
            }
            mem_write(blk, w, l, sp, off, v, bytes);
          }
        } else {
          const Operand& d = ins.dst[0];
          if (bytes <= 4) {
            uint32_t v = 0;
            mem_read(blk, w, l, sp, off, &v, bytes);
            write32(w, d, l, extend(v));
          } else {
            uint32_t v[8];
            mem_read(blk, w, l, sp, off, v, bytes);
            for (unsigned i = 0; i < bytes / 4; ++i) {
              const Operand& q = bytes == 32 ? (i < 4 ? ins.dst[1] : d) : d;
              if (q.reg != kRZ) w.reg(quad(q, i % 4), l) = v[i];
            }
          }
        }
      });
      if (space == 1) count_shared_access(blk.st, store, addrs, ex, bytes);
      else count_access(blk.st, space, store, addrs, ex, bytes);
      return;
    }
    case Op::LDS: case Op::STS: case Op::LDL: case Op::STL: {
      const bool store = ins.op == Op::STS || ins.op == Op::STL;
      const bool shared = ins.op == Op::LDS || ins.op == Op::STS;
      if (store) w.idle_yields = 0;   // (see LDG: a store is progress on every path)
      const unsigned strides[] = {0, 4, 8, 16};
      const unsigned stride = shared ? strides[ins.f[3]] : 0;
      const bool ur = ins.w.bit(91);
      const Operand& a = ins.src[0];   // the address (a store's data is src[1])
      uint64_t addrs[32] = {};
      if (shared && fast_) {
        // The common case, taken when every active lane's access is inside the block's own shared memory:
        // the bytes move straight between the register file and the block's array. The addresses are worked
        // out first (they only read registers); if any lane's is another block's or out of range, the loop
        // below runs instead and finds the lane that faults, exactly as it always did.
        const uint64_t ssize = blk.shared.size();
        uint64_t sa[32];
        row_addresses(a, false, ur, store ? 64 : 32, ex, sa, stride);
        // (Every lane in this block's window and its last byte inside the array, with no branch per lane: see window_check.hpp.)
        exec::SharedWindowCheck window;
        uint64_t odd = 0;   // (the addresses' low bits: a misaligned access is the loop's to fault)
        for (Mask m = ex; m; m &= m - 1) {
          const unsigned l = static_cast<unsigned>(std::countr_zero(m));
          const uint64_t off = static_cast<uint32_t>(sa[l]);
          addrs[l] = off;
          odd |= off;
          window.add(off, blk.rank);
        }
        const bool inside = window.inside(ssize, bytes, ex != 0) && (odd & (bytes - 1)) == 0 && !race_;
        if (inside) {
          uint8_t* sh = blk.shared.data();
          const bool moved = with_lane_width(bytes, [&](auto width) {
            constexpr unsigned B = decltype(width)::value;
            if (store) {
              const Operand& d = ins.src[1];
              each_lane(ex, [&](unsigned l) {
                store_lane_bytes<B>(sh + (addrs[l] & 0xffffff),
                                    [&](unsigned i) -> uint32_t { return d.reg == kRZ ? 0u : w.reg(d.reg + i, l); });
              });
            } else {
              const Operand& d = ins.dst[0];
              each_lane(ex, [&](unsigned l) {
                const uint8_t* at = sh + (addrs[l] & 0xffffff);
                if constexpr (B <= 4) {
                  write32(w, d, l, extend(load_lane_word<B>(at)));
                } else if (d.reg != kRZ) {
                  for (unsigned i = 0; i < B / 4; ++i) w.reg(d.reg + i, l) = load_lane_word<B>(at, i);
                }
              });
            }
          });
          if (!moved) {   // (a width the code above is not made for: the general copy, as it always was)
            if (store) {
              const Operand& d = ins.src[1];
              each_lane(ex, [&](unsigned l) {
                uint32_t v[4] = {};
                for (unsigned i = 0; i < std::max(1u, bytes / 4); ++i) v[i] = d.reg == kRZ ? 0 : w.reg(d.reg + i, l);
                std::memcpy(sh + (addrs[l] & 0xffffff), v, bytes);
              });
            } else {
              const Operand& d = ins.dst[0];
              each_lane(ex, [&](unsigned l) {
                uint32_t v[4] = {};
                std::memcpy(v, sh + (addrs[l] & 0xffffff), bytes);
                if (bytes <= 4) write32(w, d, l, extend(v[0]));
                else if (d.reg != kRZ)
                  for (unsigned i = 0; i < bytes / 4; ++i) w.reg(d.reg + i, l) = v[i];
              });
            }
          }
          count_shared_access(blk.st, store, addrs, ex, bytes);
          return;
        }
      }
      if (!shared && fast_ && ex && bytes <= 16) {
        // Local memory, when every active lane's access is inside its own window: the bytes move between the register file and
        // the window directly. (The window is made on first use, as mem_read / mem_write make it. If any lane is outside it
        // the loop below runs and finds the one that faults, as it always did.)
        uint64_t la[32];
        row_addresses(a, false, ur, store ? 64 : 32, ex, la);
        exec::LocalWindowCheck window;
        uint64_t odd = 0;
        for (Mask m = ex; m; m &= m - 1) {
          const unsigned l = static_cast<unsigned>(std::countr_zero(m));
          const uint64_t off = static_cast<uint32_t>(la[l]);
          addrs[l] = off;
          odd |= off;
          window.add(off);
        }
        const bool inside = window.inside(w.local_size, bytes, ex != 0) && (odd & (bytes - 1)) == 0;
        if (inside) {
          if (w.local.empty()) w.local.assign(size_t{w.local_size} * 32, 0);
          const Operand& d = store ? ins.src[1] : ins.dst[0];
          const bool moved = with_lane_width(bytes, [&](auto width) {
            constexpr unsigned B = decltype(width)::value;
            for (Mask m = ex; m; m &= m - 1) {
              const unsigned l = static_cast<unsigned>(std::countr_zero(m));
              uint8_t* const at = &w.local[size_t{l} * w.local_size + addrs[l]];
              if (store) {
                store_lane_bytes<B>(at, [&](unsigned i) -> uint32_t { return d.reg == kRZ ? 0u : w.reg(d.reg + i, l); });
              } else if constexpr (B <= 4) {
                write32(w, d, l, extend(load_lane_word<B>(at)));
              } else if (d.reg != kRZ) {
                for (unsigned i = 0; i < B / 4; ++i) w.reg(d.reg + i, l) = load_lane_word<B>(at, i);
              }
            }
          });
          if (!moved) {   // (bytes <= 16 here, and 3, 5, 6, 7, 9..15 do not occur: kept as it was)
            for (Mask m = ex; m; m &= m - 1) {
              const unsigned l = static_cast<unsigned>(std::countr_zero(m));
              uint8_t* const at = &w.local[size_t{l} * w.local_size + addrs[l]];
              uint32_t v[4] = {};
              if (store) {
                for (unsigned i = 0; i < std::max(1u, bytes / 4); ++i) v[i] = d.reg == kRZ ? 0 : w.reg(d.reg + i, l);
                std::memcpy(at, v, bytes);
              } else {
                std::memcpy(v, at, bytes);
                if (bytes <= 4) write32(w, d, l, extend(v[0]));
                else if (d.reg != kRZ)
                  for (unsigned i = 0; i < bytes / 4; ++i) w.reg(d.reg + i, l) = v[i];
              }
            }
          }
          count_access(blk.st, 2, store, addrs, ex, bytes);
          return;
        }
      }
      each_lane(ex, [&](unsigned l) {
        const uint64_t off = static_cast<uint32_t>(address(a, l, false, ur, store ? 64 : 32, stride));
        addrs[l] = off;
        check_aligned(w, ins, l, off, bytes, store ? "store" : "load");
        const Space sp = shared ? Space::Shared : Space::Local;
        if (store) {
          const Operand& d = ins.src[1];
          uint32_t v[4] = {};
          for (unsigned i = 0; i < std::max(1u, bytes / 4); ++i) v[i] = d.reg == kRZ ? 0 : w.reg(d.reg + i, l);
          mem_write(blk, w, l, sp, off, v, bytes);
        } else {
          uint32_t v[4] = {};
          mem_read(blk, w, l, sp, off, v, bytes);
          const Operand& d = ins.dst[0];
          if (bytes <= 4) write32(w, d, l, extend(v[0]));
          else if (d.reg != kRZ)
            for (unsigned i = 0; i < bytes / 4; ++i) w.reg(d.reg + i, l) = v[i];
        }
      });
      if (shared) count_shared_access(blk.st, store, addrs, ex, bytes);
      else count_access(blk.st, 2, store, addrs, ex, bytes);
      return;
    }
    case Op::LDGDEPBAR:
      return;   // the copies are done when LDGSTS runs
    case Op::LDGSTS: {
      // The copy happens now; the DEPBAR that waits for it has nothing to
      // wait for.
      const bool zfill = ins.f[1];
      const bool has_p = ins.src.size() > 2;
      uint64_t gaddr[32] = {}, saddr[32] = {};
      each_lane(ex, [&](unsigned l) {
        const unsigned rs = static_cast<unsigned>(ins.w.field(16, 8));
        const uint64_t sh = static_cast<uint32_t>((rs == kRZ ? 0u : w.reg(rs, l)) + static_cast<uint32_t>(ins.src[0].imm));
        uint64_t g = address(ins.src[1], l, true, false, 0, 0);
        saddr[l] = sh;
        gaddr[l] = g;
        uint8_t buf[16] = {};
        uint32_t keep = bytes;   // bytes read; the rest are zero
        if (has_p && !pred(w, ins.src[2], l)) keep = 0;
        else if (zfill) {
          const uint32_t fill = static_cast<uint32_t>(g & (bytes - 1));
          g -= fill;
          keep = bytes - fill;
        }
        if (keep) mem_read(blk, w, l, Space::Global, g, buf, keep);
        mem_write(blk, w, l, Space::Shared, sh, buf, bytes);
      });
      count_access(blk.st, 0, false, gaddr, ex, bytes);
      count_shared_access(blk.st, true, saddr, ex, bytes);
      return;
    }
    case Op::LDSM: {
      // ldmatrix: matrix i's rows come from the addresses lanes 8i..8i+7
      // hold; lane t gets row t/4's 32-bit word t%4 (.MT88: column t/4's
      // halves from rows 2(t%4) and 2(t%4)+1).
      const unsigned nmat = ins.f[0];
      const bool trans = ins.f[1];
      uint64_t rows[32] = {};
      Mask have = 0;
      each_lane(ex, [&](unsigned l) {
        rows[l] = static_cast<uint32_t>(address(ins.src[0], l, false, ins.w.bit(91), 32, 0));
        have |= Mask{1} << l;
      });
      const auto row = [&](unsigned r) {
        if (!(have >> r & 1)) fault(w, ins, r, "LDSM: the lane holding a row address is not active");
        return rows[r];
      };
      if (ins.f[3] == 5 || ins.f[3] == 9) {
        // The 8-bit forms, as the PTX engine's ldmatrix (exec/ldmatrix.hpp):
        // .M816 eight rows of sixteen values, .MT1616 sixteen transposed,
        // matrix i's rows from lanes R*i.., each row unpacked to a byte a
        // value (.U4x16P64TO8, .U6x16P32TO8) or taken as it is (.8).
        const unsigned R = ins.f[3] == 9 ? 16 : 8, regs = R / 8;
        exec::LdmRow fmt;
        fmt.bits = ins.f[2] == 1 ? 4 : ins.f[2] == 2 ? 6 : 8;
        const unsigned d = ins.dst[0].reg;
        // Rows are read by the lane that names them, as LDSM's own reads are.
        for (unsigned i = 0; i < nmat; ++i) {
          uint8_t tile[16][16] = {};
          for (unsigned r = 0; r < R; ++r) {
            const unsigned src = R * i + r;
            uint8_t raw[16] = {};
            mem_read(blk, w, src, Space::Shared, row(src), raw, fmt.bytes());
            exec::ldm_unpack_row(raw, fmt, tile[r]);
          }
          for (unsigned rr = 0; rr < regs; ++rr)
            each_lane(ex, [&](unsigned t) {
              if (d != kRZ) w.reg(d + i * regs + rr, t) = exec::ldm_word(tile, t, rr, trans);
            });
        }
        blk.st.shared_loads += static_cast<uint64_t>(std::popcount(ex));
        blk.st.shared_bytes_read += static_cast<uint64_t>(std::popcount(ex)) * 4 * nmat * regs;
        return;
      }
      uint32_t out[4][32] = {};
      each_lane(ex, [&](unsigned t) {
        for (unsigned i = 0; i < nmat; ++i) {
          if (!trans) {
            mem_read(blk, w, t, Space::Shared, row(8 * i + t / 4) + 4 * (t % 4), &out[i][t], 4);
          } else {
            uint16_t lo = 0, hi = 0;
            mem_read(blk, w, t, Space::Shared, row(8 * i + 2 * (t % 4)) + 2 * (t / 4), &lo, 2);
            mem_read(blk, w, t, Space::Shared, row(8 * i + 2 * (t % 4) + 1) + 2 * (t / 4), &hi, 2);
            out[i][t] = lo | (static_cast<uint32_t>(hi) << 16);
          }
        }
      });
      const unsigned d = ins.dst[0].reg;
      each_lane(ex, [&](unsigned t) {
        for (unsigned i = 0; i < nmat; ++i)
          if (d != kRZ) w.reg(d + i, t) = out[i][t];
      });
      blk.st.shared_loads += static_cast<uint64_t>(std::popcount(ex));
      blk.st.shared_bytes_read += static_cast<uint64_t>(std::popcount(ex)) * 4 * nmat;
      return;
    }
    case Op::STSM: {
      // stmatrix: LDSM's layout stored -- matrix i's rows at the addresses
      // lanes 8i..8i+7 hold, lane t's register i the row t/4's word t%4
      // (.MT88: column t/4 of rows 2(t%4) and 2(t%4)+1).
      const unsigned nmat = ins.f[0];
      const bool trans = ins.f[1];
      uint64_t rows[32] = {};
      Mask have = 0;
      each_lane(ex, [&](unsigned l) {
        rows[l] = static_cast<uint32_t>(address(ins.src[0], l, false, ins.w.bit(91), 64, 0));
        have |= Mask{1} << l;
      });
      const auto row = [&](unsigned r) {
        if (!(have >> r & 1)) fault(w, ins, r, "STSM: the lane holding a row address is not active");
        return rows[r];
      };
      const unsigned d = ins.src[1].reg;
      each_lane(ex, [&](unsigned t) {
        for (unsigned i = 0; i < nmat; ++i) {
          const uint32_t v = d == kRZ ? 0 : w.reg(d + i, t);
          if (!trans) {
            mem_write(blk, w, t, Space::Shared, row(8 * i + t / 4) + 4 * (t % 4), &v, 4);
          } else {
            const uint16_t lo = static_cast<uint16_t>(v), hi = static_cast<uint16_t>(v >> 16);
            mem_write(blk, w, t, Space::Shared, row(8 * i + 2 * (t % 4)) + 2 * (t / 4), &lo, 2);
            mem_write(blk, w, t, Space::Shared, row(8 * i + 2 * (t % 4) + 1) + 2 * (t / 4), &hi, 2);
          }
        }
      });
      blk.st.shared_stores += static_cast<uint64_t>(std::popcount(ex));
      blk.st.shared_bytes_written += static_cast<uint64_t>(std::popcount(ex)) * 4 * nmat;
      return;
    }
    case Op::LDC: {
      const unsigned bank = ins.f[4];
      const unsigned ra = static_cast<unsigned>(ins.w.field(24, 8));
      const int64_t off = ins.w.sfield(38, 16);
      each_lane(ex, [&](unsigned l) {
        // A bank is 64 KiB, and the address wraps in it: parameters past
        // 4 KiB (CUDA 12.1+) reach 0x8000 and beyond, which the 16-bit
        // offset holds as a negative number. ptxas relies on the wrap:
        // sm_100's c[0x0][-0x7fa8] (RZ) is 0x8058, and c[0x0][R7+-0x7f84]
        // with R7 = -4*i is parameter byte 0x807c - 4*i.
        const uint64_t o = static_cast<uint64_t>((ra == kRZ ? 0 : static_cast<int64_t>(static_cast<int32_t>(w.reg(ra, l)))) + off) & 0xffff;
        if (bytes == 8) write64(w, ins.dst[0], l, cbank32(bank, o) | (static_cast<uint64_t>(cbank32(bank, o + 4)) << 32));
        else write32(w, ins.dst[0], l, extend(cbank32(bank, o & ~3ull) >> (8 * (o & 3))));
      });
      return;
    }
    case Op::ATOMS: case Op::ATOMG: case Op::ATOM: case Op::RED: {
      if (ins.op == Op::ATOMS && ins.f[2] == 2) {   // ATOMS.ARRIVE.64: an mbarrier
        exec_syncs(blk, w, ins, ex);
        return;
      }
      const bool shared = ins.op == Op::ATOMS;
      const bool red = ins.op == Op::RED;
      const unsigned type = ins.f[4];   // 0 U32, 1 S32, 2 U64, 3 F32, 4 F16x2, 5 S64, 6 F64
      const bool is64 = type == 2 || type == 5 || type == 6;
      const unsigned n = is64 ? 8 : 4;
      const bool cas = ins.f[5] || (shared && ins.mods[0].rfind("CAS", 0) == 0);
      const bool popc_inc = shared && ins.f[2] == 1;
      MemoryManager::PeerAtomicScope peer_scope(cas, !red);
      const Operand& a = red ? ins.src[0] : ins.src[shared ? 0 : 0];
      // Whether any lane changed a word: an atomic that finds what it leaves (a CAS that lost, an exchange of the same
      // value) writes nothing a spinning peer could be waiting for (see Warp::idle_yields).
      bool changed = false;
      const uint32_t idle0 = w.idle_yields;
      // The value the atomic stores, given the one it finds (old), the operand (v) and the exchange value (swap) of lane l
      // (vgpu/exec/sass_atomics.hpp has the rules).
      const auto apply = [&](unsigned l, const uint64_t old, const uint64_t v, const uint64_t swap) -> uint64_t {
        uint64_t nw;
        if (!exec::sassatom::apply(ins.f[0], type, cas, popc_inc, old, v, swap, nw)) fault(w, ins, l, "atomic op " + std::to_string(ins.f[0]));
        if (nw != old) changed = true;
        return nw;
      };
      // What a lane's atomic gives back: the old value in the destination (the vector forms' word `word` in the register `word`
      // on), the predicate ATOM and ATOMG set, and CAST.SPIN's flag.
      const auto emit = [&](unsigned l, unsigned word, uint64_t old, uint64_t v) {
        Operand dtmp;
        const Operand* dp = ins.op == Op::ATOMS ? &ins.dst[0] : &ins.dst[1];
        if (word) { dtmp = *dp; if (dtmp.reg != kRZ) dtmp.reg += word; dp = &dtmp; }
        const Operand& d = *dp;
        // ATOM/ATOMG's predicate: done in hardware (a generic CAS of a
        // shared address included, so no software path is needed).
        if (ins.op != Op::ATOMS) set_pred(w, ins.dst[0], l, true);
        if (is64) write64(w, d, l, old);
        else write32(w, d, l, static_cast<uint32_t>(old));
        // CAST.SPIN: whether it stored (ATOMS keeps the mode in f[1], ATOM in f[6]).
        // The .64 form's flag is the whole register pair: ptxas's loop
        // after it (sm_86's atomicAdd of a double in shared memory, as
        // CUDA Samples' jacobiCudaGraphs does) tests Rd == 1 and Rd+1 == 0,
        // so leaving the old value's high word in Rd+1 spun forever.
        if (cas && (ins.op == Op::ATOMS ? ins.f[1] == 3 : ins.f[6] != 0)) {
          if (d.kind == Kind::Pred) set_pred(w, d, l, old == v);   // sm_100's ATOMS.CAST.SPIN P
          else if (is64) write64(w, d, l, old == v ? 1 : 0);
          else write32(w, d, l, old == v ? 1 : 0);
        }
      };
        // The operands of the lanes that run: a register's own lanes, or the one value every lane has.
        const auto fetch = [&](const Operand& o, bool wide, uint64_t* out) {
          if (o.kind == Kind::Reg && o.reg != kRZ) {
            const uint32_t* lo = &w.reg(o.reg, 0);
            if (wide) {
              const uint32_t* hi = &w.reg(o.reg + 1, 0);
              for (Mask m = ex; m; m &= m - 1) {
                const unsigned l = static_cast<unsigned>(std::countr_zero(m));
                out[l] = lo[l] | (static_cast<uint64_t>(hi[l]) << 32);
              }
            } else {
              for (Mask m = ex; m; m &= m - 1) {
                const unsigned l = static_cast<unsigned>(std::countr_zero(m));
                out[l] = lo[l];
              }
            }
            return;
          }
          const uint64_t x = wide ? read64(w, o, 0) : read32(w, o, 0);
          for (Mask m = ex; m; m &= m - 1) out[std::countr_zero(m)] = x;
        };
      // A warp's atomics on the block's own shared memory: the lanes' addresses decoded once, then each lane's read-modify-write in lane
      // order straight on the block's shared bytes (no stripe lock: the block's warps run one at a time, as in the loop below). Any lane
      // whose address names another block of a cluster or lies past the shared memory sends the whole instruction to the loop below,
      // which reports it (nothing has been touched by then). Vector forms take the loop.
      if (fast_ && shared && ex && ins.f[7] <= 1 && m_.sm >= 80 && (ins.dst[0].kind == Kind::Reg || ins.dst[0].kind == Kind::Pred)) {
        static const unsigned kStrides[] = {0, 4, 8, 16};
        uint64_t sa[32];
        row_addresses(a, false, ins.w.bit(91) || popc_inc, 64, ex, sa, kStrides[ins.w.field(78, 2)]);
        bool ok = true;
        uint32_t soff[32];
        for (Mask m = ex; m && ok; m &= m - 1) {
          const unsigned l = static_cast<unsigned>(std::countr_zero(m));
          const uint32_t addr = static_cast<uint32_t>(sa[l]);
          soff[l] = addr & 0xffffff;
          ok = (addr >> 24) == blk.rank && uint64_t{soff[l]} + n <= blk.shared.size() && (soff[l] & (n - 1)) == 0 && !race_;
        }
        if (ok) {
          const Operand& d = ins.dst[0];
          const bool spin = cas && ins.f[1] == 3;
          uint8_t* const sh = blk.shared.data();
          // The common operations: the operands of the lanes fetched, the words worked in a loop of their own (sassatom::shared_batch),
          // and what each lane gets back written afterwards (a lane's own register is read before it is written, as below).
          {
            uint64_t sv[32], ssw[32], old_of[32];
            if (popc_inc) {   // (ATOMS.POPC.INC: each lane adds one)
              for (Mask m = ex; m; m &= m - 1) sv[std::countr_zero(m)] = 1;
            } else {
              fetch(ins.src[1], is64, sv);
              if (cas) fetch(ins.src[2], is64, ssw);
            }
            if (popc_inc ? exec::sassatom::shared_batch(0, is64 ? 2 : 0, false, sh, soff, ex, sv, nullptr, old_of)
                         : exec::sassatom::shared_batch(ins.f[0], type, cas, sh, soff, ex, sv, cas ? ssw : nullptr, old_of)) {
              const unsigned count = popc(ex);
              blk.st.atomics += count;
              blk.st.atomic_bytes += uint64_t{count} * n;
              if (!red) {
                for (Mask m = ex; m; m &= m - 1) {
                  const unsigned l = static_cast<unsigned>(std::countr_zero(m));
                  if (is64) write64(w, d, l, old_of[l]);
                  else write32(w, d, l, static_cast<uint32_t>(old_of[l]));
                  if (spin) {
                    if (d.kind == Kind::Pred) set_pred(w, d, l, old_of[l] == sv[l]);
                    else if (is64) write64(w, d, l, old_of[l] == sv[l] ? 1 : 0);
                    else write32(w, d, l, old_of[l] == sv[l] ? 1 : 0);
                  }
                }
              }
              return;
            }
          }
          for (Mask m = ex; m; m &= m - 1) {
            const unsigned l = static_cast<unsigned>(std::countr_zero(m));
            const uint64_t v = popc_inc ? 1 : (is64 ? read64(w, ins.src[1], l) : read32(w, ins.src[1], l));
            const uint64_t swap = cas ? (is64 ? read64(w, ins.src[2], l) : read32(w, ins.src[2], l)) : 0;
            uint64_t old = 0;
            std::memcpy(&old, sh + soff[l], n);
            const uint64_t nw = apply(l, old, v, swap);
            std::memcpy(sh + soff[l], &nw, n);
            ++blk.st.atomics;
            blk.st.atomic_bytes += n;
            if (!red) {
              if (is64) write64(w, d, l, old);
              else write32(w, d, l, static_cast<uint32_t>(old));
              if (spin) {
                if (d.kind == Kind::Pred) set_pred(w, d, l, old == v);
                else if (is64) write64(w, d, l, old == v ? 1 : 0);
                else write32(w, d, l, old == v ? 1 : 0);
              }
            }
          }
          return;
        }
      }
      // A warp's atomics on plain global memory taken together. Each lane's is a read-modify-write under the lock of its
      // address' stripe; here the lanes' addresses are grouped (a lane that shares an address with an earlier one finds
      // what that one left, as in the loop below), the stripes involved locked in order, each distinct address loaded
      // and stored once (MemoryManager::batch_window, which declines, having done nothing, whenever the plain
      // accesses could differ -- host-mapped memory among them) and the lanes applied one after another in lane order. What every
      // lane gets back and what memory holds are what the loop below gives; another host thread sees the warp's atomics as one
      // step. Anything else -- shared or local memory, host-mapped memory, misaligned addresses, vector forms -- takes the loop.
      if (fast_ && !shared && !popc_inc && ins.f[7] <= 1 && m_.sm >= 80 && ex && (red || ins.dst.back().kind == Kind::Reg)) {
        uint64_t ga[32];
        row_addresses(a, ins.w.bit(72) || ins.w.bit(90), ins.w.bit(91) && !ins.w.bit(72), 64, ex, ga);
        bool ok = true;
        uint64_t uaddr[32], v[32], swp[32];
        unsigned nu = 0, slot[32];
        uint64_t stripes = 0;
        // RED and ATOMG name plain global addresses (ATOM's are classified lane by lane below). The three shapes a warp mostly has: every lane
        // on one address (a counter, a maximum), each lane on an address above the one before (a word a lane), anything else (a table of
        // the addresses seen finds a lane's).
        const bool direct = ins.op != Op::ATOM;
        uint64_t first_addr = 0, apart = 0, fall = 0;
        if (direct) {
          uint64_t odd = 0;
          if (ex == kAll) {   // a whole warp: counted loops
            first_addr = ga[0];
            fall = ga[0] == 0;
            for (unsigned l = 0; l < 32; ++l) {
              odd |= ga[l];
              apart |= ga[l] ^ first_addr;
            }
            for (unsigned l = 1; l < 32; ++l) fall |= static_cast<uint64_t>(ga[l] <= ga[l - 1]);
          } else {
            uint64_t prev = 0;
            first_addr = ga[std::countr_zero(ex)];
            for (Mask m = ex; m; m &= m - 1) {
              const uint64_t addr = ga[std::countr_zero(m)];
              odd |= addr;
              fall |= static_cast<uint64_t>(addr <= prev);   // (the first lane's address is above 0 or the warp takes the table below)
              apart |= addr ^ first_addr;
              prev = addr;
            }
          }
          if (odd & (n - 1)) ok = false;   // (n is 4 or 8)
        }
        if (direct && ok && apart == 0) {
          // (one word: the batch below needs no slot for it)
          uaddr[0] = first_addr;
          nu = 1;
          stripes = uint64_t{1} << atomic_stripe(first_addr);
        } else if (direct && ok && fall == 0) {
          for (Mask m = ex; m; m &= m - 1) {
            const unsigned l = static_cast<unsigned>(std::countr_zero(m));
            uaddr[nu] = ga[l];
            slot[l] = nu++;
            stripes |= uint64_t{1} << atomic_stripe(ga[l]);
          }
        } else if (!direct || ok) {
          // The distinct addresses, in the order the lanes first name them: a small table keyed by the address finds a lane's.
          uint8_t seen[64];
          std::memset(seen, 0, sizeof seen);
          for (Mask m = ex; m && ok; m &= m - 1) {
            const unsigned l = static_cast<unsigned>(std::countr_zero(m));
            uint64_t addr = ga[l];
            if (ins.op == Op::ATOM && classify(ga[l], &addr) != Space::Global) ok = false;
            if (addr & (n - 1)) ok = false;   // (n is 4 or 8)
            if (!ok) break;
            unsigned k;
            if (nu && uaddr[nu - 1] == addr) {   // (lanes of a warp mostly repeat or step on)
              k = nu - 1;
            } else {
              unsigned h = static_cast<unsigned>(((addr >> (is64 ? 3 : 2)) * 0x9e3779b97f4a7c15ull) >> 58);
              while (seen[h] && uaddr[seen[h] - 1] != addr) h = (h + 1) & 63;
              if (seen[h]) {
                k = seen[h] - 1u;
              } else {
                k = nu;
                uaddr[nu++] = addr;
                seen[h] = static_cast<uint8_t>(nu);
                stripes |= uint64_t{1} << atomic_stripe(addr);
              }
            }
            slot[l] = k;
          }
        }
        // Memory the host maps takes the CPU's atomic in the loop below, before any lock is taken here.
        if (ok && (race_ || !exec::sassatom::batchable(mem_, uaddr, nu))) ok = false;
        if (ok) {
          fetch(ins.src[1], is64, v);
          if (cas) fetch(ins.src[2], is64, swp);
          uint64_t old_of[32];
          bool done = false;
          // Plain device memory takes the CPU's compare-and-swap on each distinct word (MemoryManager::rmw_batch, as the AMD engine's
          // atomics do): no lock, so threads that atomically update words of one cache line, or the same word, wait on nothing but
          // the line. Each word's lanes still apply one after another in lane order, in one swap (a retry runs them again from the
          // new value), so the old values and the final word are what the locked form gives. It declines, having done nothing, wherever
          // the locked form below could differ (a fault armed, an unaligned or out-of-allocation word).
          if (ins.f[0] <= 8 && !race_ && atomics_lock_free(env_.threads)) {
            uint32_t lane_mask[32];
            if (nu == 1) {
              lane_mask[0] = ex;
            } else {
              std::memset(lane_mask, 0, nu * sizeof(uint32_t));
              for (Mask m = ex; m; m &= m - 1) {
                const unsigned l = static_cast<unsigned>(std::countr_zero(m));
                lane_mask[slot[l]] |= uint32_t{1} << l;
              }
            }
            const int ch = exec::sassatom::global_lockfree(mem_, ins.f[0], type, cas, nu, uaddr, lane_mask, v, cas ? swp : nullptr, old_of);
            if (ch >= 0) {
              changed |= ch != 0;
              done = true;
            }
          }
          if (!done) {   // (the locks are let go before the loop below might take them again)
            StripeLocks locks;
            for (uint64_t sm = stripes; sm; sm &= sm - 1) locks.lock(atomic_stripe_lock(static_cast<unsigned>(std::countr_zero(sm))));
            uint64_t cur[32];
            MemoryManager::BatchWindow window;
            if (mem_.batch_window(uaddr, nu, n, &window)) {   // (the checks of the load and of the store, made once)
              mem_.batch_load(window, uaddr, nu, n, cur);
              // The lanes one after another, each finding what the lanes before it left (sassatom::global_batch: a loop of its own for
              // the common operations; the rest take the general rule, `apply`, lane by lane).
              const int ch = exec::sassatom::global_batch(ins.f[0], type, cas, ex, nu, slot, cur, v, cas ? swp : nullptr, old_of);
              if (ch >= 0) {
                changed |= ch != 0;
              } else {
                const uint64_t keep = is64 ? ~uint64_t{0} : 0xffffffffull;
                for (Mask m = ex; m; m &= m - 1) {
                  const unsigned l = static_cast<unsigned>(std::countr_zero(m));
                  const unsigned k = nu == 1 ? 0 : slot[l];
                  const uint64_t old = cur[k];
                  const uint64_t nw = apply(l, old, v[l], cas ? swp[l] : 0) & keep;
                  old_of[l] = old;
                  changed |= nw != old;
                  cur[k] = nw;
                }
              }
              mem_.batch_store(window, uaddr, nu, n, cur);
              done = true;
            }
          }
          if (done) {
            w.idle_yields = changed ? 0 : idle0;
            const unsigned count = popc(ex);
            blk.st.atomics += count;
            blk.st.atomic_bytes += uint64_t{count} * n;
            if (!red) {
              // What each lane gets back: the predicate ATOM and ATOMG set, and the old value in the destination (a CAS.SPIN's flag
              // instead: whether it stored).
              const Operand& d = ins.dst[1];
              const bool flag = cas && ins.f[6] != 0;
              for (Mask m = ex; m; m &= m - 1) {
                const unsigned l = static_cast<unsigned>(std::countr_zero(m));
                set_pred(w, ins.dst[0], l, true);
                const uint64_t x = flag ? (old_of[l] == v[l] ? 1 : 0) : old_of[l];
                if (is64) write64(w, d, l, x);
                else write32(w, d, l, static_cast<uint32_t>(x));
              }
            }
            return;
          }
        }
      }
      // Warp-aggregated increment: one add of the active lane count.
      each_lane(ex, [&](unsigned l) {
        uint64_t addr;
        Space sp;
        if (shared) {
          const unsigned strides[] = {0, 4, 8, 16};
          addr = static_cast<uint32_t>(address(a, l, false, ins.w.bit(91) || popc_inc, 64, strides[ins.w.field(78, 2)]));
          sp = Space::Shared;
        } else {
          const bool e = ins.w.bit(72);
          const uint64_t g = address(a, l, e || ins.w.bit(90), ins.w.bit(91) && !e, 64, 0);
          sp = ins.op == Op::ATOM ? classify(g, &addr) : (addr = g, Space::Global);
        }
        // The vector forms (sm_90's F32x2/x4, F16x4/x8, BF16x4/x8): f[7] words
        // in consecutive registers, aligned to all of them, each its own atomic.
        const unsigned nwords = ins.f[7] ? ins.f[7] : 1;
        check_aligned(w, ins, l, addr, n, "atomic");
        if (nwords > 1 && addr % (4ull * nwords))
          fault(w, ins, l, "a vector atomic of " + std::to_string(4 * nwords) + " bytes at an address not aligned to them",
                Err::MisalignedAccess);
        const uint64_t addr0 = addr;
        for (unsigned word = 0; word < nwords; ++word) {
        addr = addr0 + 4ull * word;
        Operand vtmp;
        const Operand* vp = &ins.src[1];
        if (word) { vtmp = *vp; if (vtmp.reg != kRZ) vtmp.reg += word; vp = &vtmp; }
        const Operand& vop = *vp;
        const uint64_t v = popc_inc ? 1 : (is64 ? read64(w, vop, l) : read32(w, vop, l));
        const uint64_t swap = cas ? (is64 ? read64(w, ins.src[2], l) : read32(w, ins.src[2], l)) : 0;
        const auto compute = [&](const uint64_t old) -> uint64_t { return apply(l, old, v, swap); };
        // The same compare-and-swap on the word as the warp's batch above makes, so a lane here and a warp there never meet on one
        // word under different locks; it declines (nothing done) wherever the locked form below could differ.
        if (sp == Space::Global && !race_ && atomics_lock_free(env_.threads)) {
          uint64_t found = 0;
          bool changed_here = false;
          if (mem_.atomic_rmw(addr, n, [&](uint64_t old) -> uint64_t {
                uint64_t nw;
                if (!exec::sassatom::apply(ins.f[0], type, cas, popc_inc, old, v, swap, nw)) fault(w, ins, l, "atomic op " + std::to_string(ins.f[0]));
                changed_here = nw != old;
                return nw;
              }, &found, true)) {
            if (changed_here) changed = true;
            w.idle_yields = changed ? 0 : idle0;
            ++blk.st.atomics;
            blk.st.atomic_bytes += n;
            if (!red) emit(l, word, found, v);
            continue;
          }
        }
        std::unique_lock<std::mutex> lock;
        if (sp == Space::Global) lock = std::unique_lock<std::mutex>(atomic_lock(addr));
        // Memory the host maps -- managed, pinned, or shared with another
        // process through CUDA IPC -- takes the CPU's own atomic, which host
        // code and other processes' kernels respect; the stripe lock is this
        // process's alone (vgpu/exec/host_atomic.hpp).
        uint64_t old = 0;
        uint8_t* host = sp == Space::Global && addr % n == 0 ? mem_.host_address(addr, n) : nullptr;
        if (host && reinterpret_cast<uintptr_t>(host) % n == 0) {
          old = exec::host_atomic_rmw(host, n, compute);
          if (global_races_) [[unlikely]] {
            g_race_atomic = true;
            race_global(blk, w, l, addr, n, false, nullptr);
            race_global(blk, w, l, addr, n, true, &old);
            g_race_atomic = false;
          }
        } else {
          g_race_atomic = true;   // (VGPU_RACE: one atomic, not a load and a store)
          mem_read(blk, w, l, sp, addr, &old, n);
          const uint64_t nw = compute(old);
          mem_write(blk, w, l, sp, addr, &nw, n);
          g_race_atomic = false;
        }
        w.idle_yields = changed ? 0 : idle0;
        ++blk.st.atomics;
        blk.st.atomic_bytes += n;
        if (!red) emit(l, word, old, v);
        }   // for each word of a vector atomic
      });
      return;
    }
    default:
      fault(w, ins, 0, std::string("SASS: ") + op_name(ins.op) + " is not implemented yet", Err::UnsupportedPtx);
  }
}

// ---- warp-wide -----------------------------------------------------------------

void Runner::exec_warp(Block&, Warp& w, const Instr& ins, Mask ex, Mask) {
  switch (ins.op) {
    case Op::SHFL: {
      // dst[0] the in-range predicate, dst[1] the value; src: value, lane, c
      // (c = clamp in bits 0-4, segment mask in 8-12), as PTX's shfl.
      uint32_t vals[32];
      if (fast_ && ins.dst.size() == 2 && ins.dst[0].kind == Kind::Pred && ins.dst[1].kind == Kind::Reg && ins.src.size() >= 3) {
        // The three sources as 32 lanes each (a register's own, or the one value every lane has), and the answers worked
        // out for all 32 lanes, then written for the active ones: no operand is read through read32 per lane.
        bool simple = true;
        for (int i = 0; i < 3; ++i) {
          const Kind k = ins.src[i].kind;
          simple = simple && (k == Kind::Reg || k == Kind::Imm || k == Kind::FImm || k == Kind::UReg || k == Kind::CBank);
        }
        if (simple) {
          uint32_t tmp[3][32];
          const auto row = [&](unsigned i) -> const uint32_t* {
            const Operand& o = ins.src[i];
            if (o.kind == Kind::Reg && o.reg != kRZ) return &w.reg(o.reg, 0);
            const uint32_t v = o.kind == Kind::Reg ? 0u : read32(w, o, 0);
            for (unsigned l = 0; l < 32; ++l) tmp[i][l] = v;
            return tmp[i];
          };
          const uint32_t *vp = row(0), *bp = row(1), *cp = row(2);
          const unsigned mode = ins.f[0];
          uint32_t out[32];
          Mask in_range = 0;
          for (unsigned l = 0; l < 32; ++l) {
            const uint32_t b = bp[l], c = cp[l];
            const uint32_t clamp = c & 0x1f, segmask = (c >> 8) & 0x1f;
            const uint32_t maxl = (l & segmask) | (clamp & ~segmask), minl = l & segmask;
            uint32_t j;
            bool in;
            switch (mode) {
              case 0: j = minl | (b & ~segmask & 0x1f); in = j <= maxl; break;
              case 1: j = l - b; in = static_cast<int32_t>(j) >= static_cast<int32_t>(maxl); break;
              case 2: j = l + b; in = j <= maxl; break;
              default: j = l ^ b; in = j <= maxl; break;
            }
            if (!in) j = l;
            out[l] = ((ex >> (j & 31)) & 1) ? vp[j & 31] : 0;   // (a source lane that is not running this shuffle gives 0)
            in_range |= static_cast<Mask>(in) << l;
          }
          if (ins.dst[1].reg != kRZ) {
            uint32_t* d = &w.reg(ins.dst[1].reg, 0);
            for (Mask m = ex; m; m &= m - 1) d[std::countr_zero(m)] = out[std::countr_zero(m)];
          }
          if (ins.dst[0].reg != kPT) w.p[ins.dst[0].reg] = (w.p[ins.dst[0].reg] & ~ex) | (in_range & ex);
          return;
        }
      }
      for (unsigned l = 0; l < 32; ++l) vals[l] = read32(w, ins.src[0], l);
      each_lane(ex, [&](unsigned l) {
        const uint32_t b = read32(w, ins.src[1], l), c = read32(w, ins.src[2], l);
        const uint32_t clamp = c & 0x1f, segmask = (c >> 8) & 0x1f;
        const uint32_t maxl = (l & segmask) | (clamp & ~segmask), minl = l & segmask;
        uint32_t j;
        bool in;
        switch (ins.f[0]) {
          case 0: j = minl | (b & ~segmask & 0x1f); in = j <= maxl; break;
          case 1: j = l - b; in = static_cast<int32_t>(j) >= static_cast<int32_t>(maxl); break;
          case 2: j = l + b; in = j <= maxl; break;
          default: j = l ^ b; in = j <= maxl; break;
        }
        if (!in) j = l;
        // A source lane that is not running this shuffle gives 0, not what
        // its register holds (an RTX 3060: lanes 0-15 of a diverged warp
        // shuffling from lane 17 read 0).
        write32(w, ins.dst[1], l, ((ex >> (j & 31)) & 1) ? vals[j & 31] : 0);
        set_pred(w, ins.dst[0], l, in);
      });
      return;
    }
    case Op::VOTE: case Op::VOTEU: {
      Mask ballot = 0;
      if (fast_ && ins.op == Op::VOTE && !ins.dst.empty() && ins.dst.back().kind == Kind::Pred &&
          (ins.dst.size() == 1 || ins.dst[0].kind == Kind::Reg) &&
          (ins.src[0].kind == Kind::Pred || ins.src[0].kind == Kind::UPred)) {
        // The predicate as the warp holds it (a bit a lane), the answers written for the active lanes as masks.
        const Operand& so = ins.src[0];
        Mask v;
        if (so.kind == Kind::UPred) v = (so.reg == kPT || w.up[so.reg]) ? kAll : 0;
        else v = so.reg == kPT ? kAll : w.p[so.reg];
        ballot = (so.neg ? ~v : v) & ex;
        const bool all = (ballot & ex) == ex, any = ballot != 0, eq = all || !any;
        const bool r = ins.f[0] == 0 ? all : ins.f[0] == 1 ? any : eq;
        const Operand& pd = ins.dst.back();
        if (ins.dst.size() > 1 && ins.dst[0].reg != kRZ) {
          uint32_t* d = &w.reg(ins.dst[0].reg, 0);
          for (Mask m = ex; m; m &= m - 1) d[std::countr_zero(m)] = ballot;
        }
        if (pd.reg != kPT) w.p[pd.reg] = (w.p[pd.reg] & ~ex) | (r ? ex : 0);
        return;
      }
      each_lane(ex, [&](unsigned l) {
        if (pred(w, ins.src[0], l)) ballot |= Mask{1} << l;
      });
      const bool all = (ballot & ex) == ex, any = ballot != 0, eq = all || !any;
      const bool r = ins.f[0] == 0 ? all : ins.f[0] == 1 ? any : eq;
      const Operand& pd = ins.dst.back();
      if (ins.op == Op::VOTEU) {
        if (ins.dst.size() > 1) w.ur[ins.dst[0].reg < 63 ? ins.dst[0].reg : 0] = ins.dst[0].reg < 63 ? ballot : w.ur[0];
        if (pd.reg != kPT) w.up[pd.reg] = r;
        return;
      }
      each_lane(ex, [&](unsigned l) {
        if (ins.dst.size() > 1) write32(w, ins.dst[0], l, ballot);
        set_pred(w, pd, l, r);
      });
      return;
    }
    case Op::MATCH: {
      const bool any = ins.f[0], u64 = ins.f[1];
      uint64_t v[32];
      each_lane(ex, [&](unsigned l) { v[l] = u64 ? read64(w, ins.src[0], l) : read32(w, ins.src[0], l); });
      bool all_same = true;
      const unsigned first = static_cast<unsigned>(std::countr_zero(ex ? ex : 1u));
      each_lane(ex, [&](unsigned l) { all_same = all_same && v[l] == v[first]; });
      each_lane(ex, [&](unsigned l) {
        Mask m = 0;
        each_lane(ex, [&](unsigned k) { if (v[k] == v[l]) m |= Mask{1} << k; });
        if (any) write32(w, ins.dst.back(), l, m);
        else {
          write32(w, ins.dst.back(), l, all_same ? ex : 0);
          if (ins.dst.size() > 1) set_pred(w, ins.dst[0], l, all_same);
        }
      });
      return;
    }
    case Op::REDUX: {
      const unsigned op = ins.f[0];
      const bool sgn = ins.f[1];
      uint64_t acc = op == 0 ? kAll : 0;
      int64_t sacc = 0;
      bool first = true;
      each_lane(ex, [&](unsigned l) {
        const uint32_t v = read32(w, ins.src[0], l);
        switch (op) {
          case 0: acc &= v; break;
          case 1: acc |= v; break;
          case 2: acc ^= v; break;
          case 3: acc += v; break;
          case 4:
            if (sgn) sacc = first ? static_cast<int32_t>(v) : std::min<int64_t>(sacc, static_cast<int32_t>(v));
            else acc = first ? v : std::min<uint64_t>(acc, v);
            break;
          case 5:
            if (sgn) sacc = first ? static_cast<int32_t>(v) : std::max<int64_t>(sacc, static_cast<int32_t>(v));
            else acc = first ? v : std::max<uint64_t>(acc, v);
            break;
        }
        first = false;
      });
      const uint32_t r = (op >= 4 && sgn) ? static_cast<uint32_t>(sacc) : static_cast<uint32_t>(acc);
      if (ex) write32(w, ins.dst[0], static_cast<unsigned>(std::countr_zero(ex)), r);
      return;
    }
    default:
      fault(w, ins, 0, std::string("SASS: ") + op_name(ins.op) + " is not implemented yet", Err::UnsupportedPtx);
  }
}

// ---- tensor cores --------------------------------------------------------------

// The warp-wide matrix multiply-accumulates. They are PTX's mma.sync, and
// read their registers in the fragment layouts the PTX ISA documents (9.7.16):
// lane = 4 * group + tid; A register r holds row group + 8(r % 2), columns
// from tid * per_reg + (r / 2) * 4 * per_reg; B register r rows tid * per_reg
// + 4 * per_reg * r, column group; C/D element s at row group + 8(s / 2),
// column 2 tid + s % 2. The numerics are the PTX interpreter's, which were
// checked against an RTX 3060: float products exact, summed in f32 in K
// order; f64 a chain of fused multiply-adds; integers exact, .SAT clamping
// after every 128 bits of K; 1-bit ones counting .AND/.XOR bits.
namespace {
// E3M2, E2M3 and E2M1 each in a byte (QMMA, mma.sync .kind::f8f6f4: the
// FP6 in bits 0-5, FP4 in 2-5, read as an E2M3 of bits 0-5); E2M1P packed two to a byte (OMMA).
enum class MmaT { F16, BF16, TF32, S8, U8, S4, U4, B1, F64, E4M3, E5M2, E3M2, E2M3, E2M1, E2M1P };
unsigned mma_bits(MmaT t) {
  switch (t) {
    case MmaT::F16: case MmaT::BF16: return 16;
    case MmaT::S8: case MmaT::U8: case MmaT::E4M3: case MmaT::E5M2: return 8;
    case MmaT::E3M2: case MmaT::E2M3: case MmaT::E2M1: return 8;
    case MmaT::S4: case MmaT::U4: case MmaT::E2M1P: return 4;
    case MmaT::B1: return 1;
    case MmaT::F64: return 64;
    default: return 32;
  }
}
double mma_elem(MmaT t, uint64_t v, unsigned e) {
  switch (t) {
    case MmaT::F16: return half_to_f32(static_cast<uint16_t>(v >> (16 * e)));
    case MmaT::BF16: return bf16_to_f32(static_cast<uint16_t>(v >> (16 * e)));
    case MmaT::TF32: {
      // tf32: the top 19 bits of an f32; the rest are ignored.
      return as_f32(static_cast<uint32_t>(v) & 0xffffe000u);
    }
    case MmaT::S8: return static_cast<int8_t>(v >> (8 * e));
    case MmaT::E4M3: return exec::fp8_value(static_cast<uint32_t>(v >> (8 * e)), false);
    case MmaT::E5M2: return exec::fp8_value(static_cast<uint32_t>(v >> (8 * e)), true);
    case MmaT::E3M2: return exec::mx_float_value(static_cast<uint32_t>(v >> (8 * e)) & 0x3F, 3, 2, 3);
    case MmaT::E2M3: return exec::mx_float_value(static_cast<uint32_t>(v >> (8 * e)) & 0x3F, 2, 3, 1);
    // (An E2M1 operand in a byte is read as the byte's low six bits as an E2M3: an RTX PRO 6000 does, and it is the
    // same number when bits 0-1 and 6-7 are zero, as the ISA's layout leaves them.)
    case MmaT::E2M1: return exec::mx_float_value(static_cast<uint32_t>(v >> (8 * e)) & 0x3F, 2, 3, 1);
    case MmaT::E2M1P: return exec::mx_float_value(static_cast<uint32_t>(v >> (4 * e)) & 0xF, 2, 1, 1);
    case MmaT::U8: return static_cast<uint8_t>(v >> (8 * e));
    case MmaT::S4: return static_cast<int8_t>(static_cast<uint8_t>(((v >> (4 * e)) & 0xf) << 4)) >> 4;
    case MmaT::U4: return static_cast<double>((v >> (4 * e)) & 0xf);
    case MmaT::B1: return static_cast<double>((v >> e) & 1);
    case MmaT::F64: return as_f64(v);
  }
  return 0;
}
}  // namespace

// ---- textures and surfaces ---------------------------------------------------------
//
// The object is named by a constant-bank word (the header index, 40-53, in
// the bank at 54-58): the 64-bit handle the host created, which the shared
// sampler (vgpu/exec/texture.hpp) looks up as the PTX interpreter does.
//
// A fetch's operands are two register vectors, from Mesa NAK's encoder (MIT)
// and checked against ptxas's output: the first holds the layer index, if
// any, then the coordinates; the second the LOD or bias, the packed offsets
// (bit 76), the depth reference (bit 78). The .SCR form (bit 60) splits the
// whole list of up to four between them, two and two (1+1 for two, 2+1 for
// three). The enabled components (the mask, 72-75) come back in order, the
// first two in the register pair at 16 and the rest in the pair at 64.
//
// Surfaces take the coordinates -- x in bytes, then y, then the layer or z --
// in consecutive registers from 24; SUST's data from 32. The out-of-range
// mode (59-60) is .IGN (PTX .zero), the default (.clamp) or .TRAP.
void Runner::exec_tex(Block& blk, Warp& w, const Instr& ins, Mask ex) {
  if (!ex) return;   // no thread runs it: its object need not exist
  const Word& word = ins.w;
  uint64_t handle;
  if (ins.f[6]) {   // a uniform register: the handle's low word (the high one is zero)
    handle = w.ur[ins.f[7]];
  } else {
    const unsigned bank = static_cast<unsigned>(word.field(54, 5));
    const uint64_t hoff = 4 * word.field(40, 14);
    handle = cbank32(bank, hoff) | (static_cast<uint64_t>(cbank32(bank, hoff + 4)) << 32);
  }
  const bool surface = ins.op == Op::SULD || ins.op == Op::SUST;
  const exec::TextureDesc& d =
      exec::texture_lookup(cfg_.textures, handle, surface ? exec::TexKind::Surface : exec::TexKind::Texture);
  const auto rd = [&](unsigned r, unsigned l) -> uint32_t { return r == kRZ ? 0u : w.reg(r, l); };
  const auto wr = [&](unsigned r, unsigned l, uint32_t v) {
    if (r != kRZ) w.reg(r, l) = v;
  };
  const uint64_t n = static_cast<uint64_t>(std::popcount(ex));

  if (surface && ins.op == Op::SUST && ins.f[4]) {
    // SUST.P: the registers the mask names, from 32, converted to the surface's format; x counts
    // texels, where SUST.D's counts bytes.
    const unsigned dim = static_cast<unsigned>(word.field(61, 3)), mask = ins.f[1];
    const unsigned cr = static_cast<unsigned>(word.field(24, 8)), dr = static_cast<unsigned>(word.field(32, 8));
    if (dim > 5 || dim == 2 || dim == 4) fault(w, ins, 0, "SUST.P on a layered surface, which PTX has no form for");
    static const uint8_t kOobP[4] = {exec::kSurfaceZero, exec::kSurfaceClamp, exec::kSurfaceTrap, exec::kSurfaceTrap};
    each_lane(ex, [&](unsigned l) {
      uint32_t vals[4] = {0, 0, 0, 0};
      for (unsigned c = 0, k = 0; c < 4; ++c)
        if (mask >> c & 1) vals[c] = rd(dr + k++, l);
      uint8_t texel[16];
      const uint32_t nb = exec::surface_pack_texel(d, vals, 4, texel);
      exec::SurfaceAccess a;
      a.dims = dim == 5 ? 3 : dim >= 3 ? 2 : 1;
      a.x = int64_t{static_cast<int32_t>(rd(cr, l))} * nb;
      if (a.dims > 1) a.y = static_cast<int32_t>(rd(cr + 1, l));
      if (a.dims > 2) a.z = static_cast<int32_t>(rd(cr + 2, l));
      a.bytes = nb;
      a.oob = kOobP[word.field(59, 2)];
      if (const std::optional<uint64_t> at = exec::surface_address(d, a)) mem_.write(*at, texel, nb);
    });
    blk.st.global_stores += n;
    // The values the lane stores, as the PTX engine counts a sust.p (its vector of 32-bit values), not the 16 bytes of the widest.
    blk.st.global_bytes_written += n * 4 * static_cast<uint64_t>(std::popcount(mask));
    return;
  }
  if (surface) {
    const unsigned dim = static_cast<unsigned>(word.field(61, 3));   // 1D, 1D_BUFFER, 1D_ARRAY, 2D, 2D_ARRAY, 3D
    const unsigned size = static_cast<unsigned>(word.field(73, 3));  // U8, S8, U16, S16, 32, 64, 128
    if (dim > 5 || size > 6) fault(w, ins, 0, "surface access form not known");
    const uint32_t bytes = size <= 1 ? 1 : size <= 3 ? 2 : size == 4 ? 4 : size == 5 ? 8 : 16;
    static const uint8_t kOob[4] = {exec::kSurfaceZero, exec::kSurfaceClamp, exec::kSurfaceTrap, exec::kSurfaceTrap};
    const unsigned cr = static_cast<unsigned>(word.field(24, 8));
    const unsigned dr = ins.op == Op::SULD ? static_cast<unsigned>(word.field(16, 8))
                                           : static_cast<unsigned>(word.field(32, 8));
    const unsigned words = (bytes + 3) / 4;
    each_lane(ex, [&](unsigned l) {
      exec::SurfaceAccess a;
      a.layered = dim == 2 || dim == 4;
      a.dims = dim == 5 ? 3 : dim >= 3 ? 2 : 1;
      a.x = static_cast<int32_t>(rd(cr, l));
      if (a.dims > 1) a.y = static_cast<int32_t>(rd(cr + 1, l));
      if (a.dims > 2) a.z = static_cast<int32_t>(rd(cr + 2, l));
      if (a.layered) a.layer = rd(cr + a.dims, l);
      a.bytes = bytes;
      a.oob = kOob[word.field(59, 2)];
      const std::optional<uint64_t> at = exec::surface_address(d, a);
      if (ins.op == Op::SULD) {
        for (unsigned i = 0; i < words; ++i) {
          uint32_t v = 0;
          if (at) v = static_cast<uint32_t>(mem_.load_scalar(*at + 4 * i, std::min(bytes, 4u)));
          if (size == 1) v = static_cast<uint32_t>(static_cast<int8_t>(v));
          if (size == 3) v = static_cast<uint32_t>(static_cast<int16_t>(v));
          wr(dr + i, l, v);
        }
      } else if (at) {
        for (unsigned i = 0; i < words; ++i) mem_.store_scalar(*at + 4 * i, std::min(bytes, 4u), rd(dr + i, l));
      }
    });
    (ins.op == Op::SUST ? blk.st.global_stores : blk.st.global_loads) += n;
    (ins.op == Op::SUST ? blk.st.global_bytes_written : blk.st.global_bytes_read) += n * bytes;
    return;
  }

  // dim: 1D, 2D, 3D, CUBE, ARRAY_1D, ARRAY_2D, -, ARRAY_CUBE
  const unsigned dim = ins.f[0];
  if (dim == 6) fault(w, ins, 0, "texture dimension 6 is not known");
  const bool layered = dim >= 4, cube = dim == 3 || dim == 7;
  const uint32_t dims = cube ? 3 : (dim & 3) + 1;
  // The LOD mode (87-89; from sm_100 split, its low bit at 59). A fetch's
  // (TLD) is explicit, so sm_100's 0 means .LZ.
  const bool txd = ins.op == Op::TXD;   // tex.grad: no LOD mode, the gradients come in registers
  const bool ndv = ins.op == Op::TEX && word.bit(77);   // TEX.NDV: see below
  unsigned lod_mode = ins.op == Op::TLD4 || txd ? 0
                      : m_.sm >= 100    ? static_cast<unsigned>(word.field(59, 1) | (word.field(87, 2) << 1))
                                        : static_cast<unsigned>(word.field(87, 3));
  if (ins.op == Op::TLD && m_.sm >= 100 && lod_mode == 0) lod_mode = 1;
  const bool has_lod = lod_mode == 2 || lod_mode == 3 || lod_mode == 5;
  if (lod_mode == 4 || lod_mode == 5)
    fault(w, ins, 0, "texture fetches with a LOD clamp are not implemented yet", Err::UnsupportedPtx);
  // The offsets (AOFFI: four bits an axis packed into a register after the
  // LOD) and the depth reference (DC: the register after those). PTP, per-texel
  // offsets, is no PTX form and was refused by executes().
  const bool has_off = ins.f[3] == 1, has_dc = ins.f[4] != 0;
  if (ins.f[3] > 1) fault(w, ins, 0, "texture fetches with per-texel offsets are not implemented", Err::UnsupportedPtx);
  if (txd && (has_off || has_dc))
    fault(w, ins, 0, "tex.grad with offsets or a depth reference is not implemented in the SASS engine (the register layout was not measured); run with VGPU_SASS=0", Err::UnsupportedPtx);
  if (ins.op == Op::TEX && lod_mode == 2)
    fault(w, ins, 0, "texture fetches with a LOD bias are not implemented yet", Err::UnsupportedPtx);
  const unsigned n0 = (layered ? 1 : 0) + dims, n1 = (has_lod ? 1 : 0) + (has_off ? 1 : 0) + (has_dc ? 1 : 0);
  const unsigned total = n0 + n1;
  unsigned in0 = n0;   // components in the first vector
  if (word.bit(60)) {
    if (total > 4) fault(w, ins, 0, "a .SCR texture fetch of more than four components");
    in0 = total == 1 ? 1 : total == 2 ? 1 : 2;
  }
  const unsigned r0 = static_cast<unsigned>(word.field(24, 8)), r1 = static_cast<unsigned>(word.field(32, 8));
  const unsigned d0 = static_cast<unsigned>(word.field(16, 8)), d1 = static_cast<unsigned>(word.field(64, 8));
  const unsigned mask = static_cast<unsigned>(word.field(72, 4));
  const bool int_coords = ins.op == Op::TLD;
  // The fetch of every lane: what does not change from lane to lane is set once, and what does is set by each lane (a
  // fresh TexFetch per lane was an 80-byte `rep stos`, with its start-up cost, in front of every fetch).
  exec::TexFetch f;
  // ptxas fetches a 1D texture as a 2D one at y = 0, which is what the
  // hardware makes of it (a 2D texture of height 1); the sampler's 1D
  // fetch is that already.
  f.dims = dims == 2 && !layered && d.height == 0 && d.depth == 0 ? 1 : dims;
  f.layered = layered;
  f.cube = cube;
  f.float_coords = !int_coords;
  f.float_result = d.kind == exec::ChannelKind::Float || d.read_as_normalized_float;
  f.grad = txd;
  if (ins.op == Op::TLD4) f.gather = static_cast<int>(ins.f[2]);
  each_lane(ex, [&](unsigned l) {
    uint32_t comp[7] = {};   // a cube array's layer, x, y, z, then the LOD, offsets and reference
    for (unsigned i = 0; i < total; ++i) comp[i] = i < in0 ? rd(r0 + i, l) : rd(r1 + (i - in0), l);
    f.layer = 0;
    f.explicit_lod = false;
    f.lod = 0;
    unsigned k = 0;
    if (layered && !txd) f.layer = comp[k++];
    for (unsigned i = 0; i < dims; ++i) f.coord[i] = comp[k++];
    if (layered && txd) f.layer = comp[k++];   // TXD puts the layer after the coordinates
    if (txd) {
      // ddx.x, ddy.x, ddx.y, ddy.y in four registers from the one at 32 (the second pair only for a 2D texture).
      const unsigned gr = static_cast<unsigned>(word.field(32, 8));
      f.ddx[0] = rd(gr, l);
      f.ddy[0] = rd(gr + 1, l);
      if (dims >= 2) {
        f.ddx[1] = rd(gr + 2, l);
        f.ddy[1] = rd(gr + 3, l);
      }
    }
    // TEX.NDV on a 3D texture, with no LOD operand: the level comes from the coordinates of the quad this thread is
    // in -- threads 0, 1 and 2 of it are P, P + dPdx and P + dPdy, the way ptxas builds tex.grad (the threads
    // below the fetch's own are helpers, see BMOV.PQUAD MACTIVE).
    if (ndv && !has_lod && cube && d.mip_levels > 0)
      fault(w, ins, l,
            "tex.grad on a cube texture: the card finds the level of detail from the four coordinates of a quad of "
            "normalized directions, which is not reproduced bit for bit (VGPU_SASS=0 refuses it too)",
            Err::UnsupportedPtx);
    if (ndv && !has_lod && dims == 3 && !cube && !layered && d.mip_levels > 0) {
      const unsigned qb = l & ~3u;
      double dq[2][3];
      const unsigned sizes[3] = {d.width, d.height, d.depth};
      for (unsigned i = 0; i < 3; ++i) {
        const auto coord_at = [&](unsigned lane) {
          return as_f32(i < in0 ? rd(r0 + i, lane) : rd(r1 + (i - in0), lane));
        };
        const float c0 = coord_at(qb);
        for (unsigned k = 0; k < 2; ++k)
          dq[k][i] = std::clamp(exec::tex_grad::scale_by_size(exec::tex_grad::lane_difference(c0, coord_at(qb + 1 + k)),
                                                              sizes[i]),
                                -1e300, 1e300);
      }
      f.explicit_lod = true;
      f.lod = static_cast<double>(exec::tex_grad::lod_q_3d(dq[0], dq[1])) / 256.0;
    }
    // (The result's type is the texture's -- its format and read mode -- not the instruction's: SASS has one TEX for
    // every PTX destination type.)
    if (has_lod) {
      f.explicit_lod = true;
      f.lod = int_coords ? static_cast<double>(static_cast<int32_t>(comp[k])) : static_cast<double>(std::bit_cast<float>(comp[k]));
      ++k;
    }
    if (has_off) {
      // tex: four bits an axis, x first, two's complement. tld4: six bits an
      // axis, in the low six of each byte (measured with ptxas's own packing).
      const uint32_t packed = comp[k++];
      if (ins.op == Op::TLD4) {
        for (unsigned i = 0; i < 2; ++i) f.offset[i] = static_cast<int32_t>(((packed >> (8 * i)) & 63u) ^ 32u) - 32;
      } else {
        for (unsigned i = 0; i < 3; ++i) f.offset[i] = static_cast<int32_t>(((packed >> (4 * i)) & 15u) ^ 8u) - 8;
      }
    }
    // A depth reference (DC) is in the register after: CUDA gives a texture no
    // depth-compare state, so it changes nothing (see the PTX engine).
    (void)has_dc;
    uint32_t out[4];
    exec::texture_fetch(mem_, d, f, out);
    // The fault predicate (81-83), set when the texel is NOT resident (ptxas's SEL turns it round for
    // PTX's `|p`): every texel is resident, so it is cleared.
    if (!ins.dst.empty() && ins.dst[0].kind == Kind::Pred) set_pred(w, ins.dst[0], l, false);
    unsigned j = 0;
    if (ins.f[5]) {
      // .F16.RN: the enabled components narrowed to halves, two to a
      // register -- the first pair in the register at 16, the next at 64.
      uint32_t pair[2] = {0, 0};
      for (unsigned c = 0; c < 4; ++c) {
        if (!(mask >> c & 1)) continue;
        const uint32_t h = static_cast<uint32_t>(exec::f16_bits(static_cast<double>(std::bit_cast<float>(out[c]))));
        pair[j / 2] |= h << (16 * (j % 2));
        ++j;
      }
      if (j > 0) wr(d0, l, pair[0]);
      if (j > 2) wr(d1, l, pair[1]);
      return;
    }
    for (unsigned c = 0; c < 4; ++c) {
      if (!(mask >> c & 1)) continue;
      wr(j < 2 ? d0 + j : d1 + (j - 2), l, out[c]);
      ++j;
    }
  });
  blk.st.global_loads += n;
  blk.st.global_bytes_read += n * 16;
}

// ---- warpgroup MMA (HGMMA, IGMMA, QGMMA, BGMMA) ----------------------------------
//
// The PTX engine's wgmma, on SASS operands. Four consecutive warps form a
// warpgroup computing a 64xNxK product; warp r of the group holds rows
// 16r..16r+15 of A (when in registers) and D, and all of B, so each warp
// computes its rows when it reaches the instruction. The shared-memory
// operands are read once for the group, by the first warp to issue its n-th
// MMA -- a warp that ran ahead could otherwise release a stage and see it
// refilled before its peers read it -- and the others take their share.
void Runner::exec_gmma(Block& blk, Warp& w, const Instr& ins, Mask ex) {
  if (ex != (w.alive & ~w.exited))
    fault(w, ins, 0, "a warpgroup MMA runs on the whole warp (.sync.aligned), and some threads are off",
          Err::UnsupportedPtx);
  if ((w.index / 4 + 1) * 4 > blk.warps.size())
    fault(w, ins, 0, "a warpgroup MMA needs four whole warps", Err::UnsupportedPtx);
  const uint32_t N = ins.f[0], K = ins.f[1], tb = ins.f[2], flags = ins.f[5];
  const bool reg_a = ins.f[3], sparse = ins.f[4], sat = flags & 16;
  enum class T { F16, BF16, TF32, E4M3, E5M2, S8, U8, B1 };
  T at, bt;
  bool acc32 = true, int_form = false, b1_and = false;
  switch (ins.op) {
    case Op::HGMMA:
      at = bt = (tb & 0x20) ? T::TF32 : (tb & 0x10) ? T::BF16 : T::F16;
      acc32 = tb & 0x08;
      break;
    case Op::IGMMA:
      at = (tb & 0x10) ? T::S8 : T::U8;
      bt = (tb & 0x400) ? T::S8 : T::U8;   // bit 82
      int_form = true;
      break;
    case Op::QGMMA:
      at = (tb & 0x10) ? T::E5M2 : T::E4M3;
      bt = (tb & 0x20) ? T::E5M2 : T::E4M3;
      acc32 = tb & 0x08;
      break;
    default:   // BGMMA
      at = bt = T::B1;
      int_form = true;
      b1_and = tb & 0x40;
      break;
  }
  const auto bytes = [](T t) { return t == T::TF32 ? 4u : (t == T::F16 || t == T::BF16) ? 2u : 1u; };
  const auto value = [](T t, uint64_t bits) -> double {
    switch (t) {
      case T::F16: return half_to_f32(static_cast<uint16_t>(bits));
      case T::BF16: return bf16_to_f32(static_cast<uint16_t>(bits));
      case T::TF32: return as_f32(static_cast<uint32_t>(bits) & 0xffffe000u);
      case T::E4M3: return exec::fp8_value(static_cast<uint32_t>(bits) & 0xff, false);
      case T::E5M2: return exec::fp8_value(static_cast<uint32_t>(bits) & 0xff, true);
      case T::S8: return static_cast<int8_t>(bits);
      case T::U8: return static_cast<double>(bits & 0xff);
      case T::B1: return static_cast<double>(bits & 1);
    }
    return 0;
  };
  const uint32_t ea = bytes(at), eb = bytes(bt), abits = at == T::B1 ? 1 : 8 * ea;
  const double sa = (flags & 4) ? -1 : 1, sb = (flags & 8) ? -1 : 1;
  const bool a_kmajor = !(flags & 1), b_kmajor = !(flags & 2);
  const uint32_t Kp = sparse ? K / 2 : K;
  const uint32_t stored = abits == 32 ? 1 : 2;
  uint32_t meta[32] = {};
  const unsigned sel = ins.f[7] >> 8;
  if (sparse) {
    const unsigned mr = ins.f[7] & 0xff;
    for (unsigned l = 0; l < 32; ++l) meta[l] = mr == kRZ ? 0 : w.reg(mr, l);
  }
  const unsigned desc_ur = ins.src[reg_a ? 1 : 0].reg;
  const auto desc = [&](unsigned u) {
    return exec::decode_wgmma_desc(w.ur[u] | (static_cast<uint64_t>(w.ur[u + 1]) << 32));
  };
  const auto smem = [&](const exec::WgmmaDesc& d, bool k_major, T t, uint32_t eb_, uint32_t mn, uint32_t k) {
    if (t == T::B1) {   // K-major only, eight to a byte
      const uint64_t at_ = exec::wgmma_smem_offset(d, true, 1, mn, k / 8);
      if (at_ >= blk.shared.size()) throw Fault("a warpgroup MMA reads past the block's shared memory");
      return static_cast<double>((blk.shared[at_] >> (k % 8)) & 1);
    }
    const uint64_t at_ = exec::wgmma_smem_offset(d, k_major, eb_, mn, k) & 0xffffff;
    if (at_ + eb_ > blk.shared.size()) throw Fault("a warpgroup MMA reads past the block's shared memory");
    uint64_t v = 0;
    std::memcpy(&v, &blk.shared[at_], eb_);
    return value(t, v);
  };
  if (simd::enabled() && at != T::B1 && bt != T::B1) {
    const auto tile_elem = [](T t) {
      switch (t) {
        case T::F16: return exec::TileElem::F16;
        case T::BF16: return exec::TileElem::BF16;
        case T::TF32: return exec::TileElem::TF32;
        case T::E4M3: return exec::TileElem::E4M3;
        case T::E5M2: return exec::TileElem::E5M2;
        case T::S8: return exec::TileElem::S8;
        default: return exec::TileElem::U8;
      }
    };
    if (gmma_fast(blk, w, ins, ex, {N, K, desc_ur, sel, tile_elem(at), tile_elem(bt), int_form, acc32, sat, sa < 0, sb < 0, a_kmajor, b_kmajor, reg_a, sparse}))
      return;
  }
  const uint32_t row0 = (w.index % 4) * 16;
  // This warp's 16 x K slice of A.
  std::vector<double> A(size_t{16} * K, 0.0);
  if (reg_a) {
    // mma.m16n8kK's A fragment (mma.sp's, sparse).
    const unsigned ra = ins.src[0].reg, per_reg = 32 / abits, cpr = per_reg / stored;
    for (unsigned r = 0; r < 4; ++r)
      for (unsigned l = 0; l < 32; ++l) {
        const unsigned g = l / 4, t = l % 4, row = g + (r % 2) * 8, col0 = t * per_reg + (r / 2) * (per_reg * 4);
        const uint32_t v = ra == kRZ ? 0 : w.reg(ra + r, l);
        for (unsigned e = 0; e < per_reg; ++e) {
          const unsigned col = sparse ? exec::mma_sparse_column(abits, K, sel, meta, row,
                                                                t * cpr + (r / 2) * 4 * cpr + e / stored, e % stored)
                                      : col0 + e;
          if (col < K) A[row * K + col] = sa * value(at, v >> (abits * e));
        }
      }
  }
  // The shared-memory operands, read once for the warpgroup.
  auto [it, first] = blk.gmma.try_emplace({w.index / 4, w.gmma_issued++});
  GmmaSnapshot& snap = it->second;
  if (first) {
    if (!reg_a) {
      const exec::WgmmaDesc d = desc(desc_ur);
      snap.A.assign(size_t{64} * Kp, 0.0);
      for (uint32_t r = 0; r < 64; ++r)
        for (uint32_t k = 0; k < Kp; ++k) snap.A[r * Kp + k] = sa * smem(d, a_kmajor, at, ea, r, k);
    }
    const exec::WgmmaDesc d = desc(desc_ur + 2);
    snap.B.assign(size_t{K} * N, 0.0);
    for (uint32_t n = 0; n < N; ++n)
      for (uint32_t k = 0; k < K; ++k) snap.B[size_t{k} * N + n] = sb * smem(d, b_kmajor, bt, eb, n, k);
  }
  if (!reg_a) {
    if (snap.A.empty()) fault(w, ins, 0, "the warps of a warpgroup disagree on where A is", Err::UnsupportedPtx);
    for (uint32_t r = 0; r < 16; ++r)
      for (uint32_t j = 0; j < Kp; ++j) {
        const uint32_t col = sparse ? exec::mma_sparse_column(abits, K, sel, meta, r, j / stored, j % stored) : j;
        if (col < K) A[r * K + col] = snap.A[size_t{row0 + r} * Kp + j];
      }
  }
  const std::vector<double>& B = snap.B;
  // scale-d: stored as 7 - UPn (and a not); false means D = A*B.
  const unsigned up = ins.f[6] & 7;
  const bool keep = (up == 7 ? true : w.up[up]) != ((ins.f[6] & 8) != 0);
  const unsigned rd = ins.dst[0].reg, rc = ins.src[reg_a ? 2 : 1].reg;
  const bool accumulate = keep && rc != kRZ;
  const uint32_t elems = N / 2;   // accumulator elements per lane
  // QGMMA on a device that has its own e4m3 / e5m2 sum for wgmma (vgpu/exec/tc_fp8.hpp).
  const vgpu::Fp8SumRule* const fp8_rule = ins.op == Op::QGMMA && !sparse && !int_form ? vgpu::exec::tc86::wgmma_fp8_rule(profile_) : nullptr;
  // HGMMA (f16, bf16 and tf32 operands, dense) on a device that has its own sum for it (vgpu/exec/tc_forms.hpp).
  const vgpu::exec::tc86::SumRule* const form_rule =
      ins.op == Op::HGMMA && !sparse && !int_form && bt == at && (at == T::F16 || at == T::BF16 || at == T::TF32) && K <= vgpu::exec::tc86::kFormMaxK
          ? vgpu::exec::tc86::wgmma_rule(profile_)
          : nullptr;
  each_lane(ex, [&](unsigned l) {
    std::vector<uint32_t> out(acc32 || int_form ? elems : (elems + 1) / 2);
    for (size_t i = 0; i < out.size(); ++i) out[i] = rc == kRZ ? 0 : w.reg(rc + static_cast<unsigned>(i), l);
    for (uint32_t e = 0; e < elems; ++e) {
      const uint32_t g = l / 4, t = l % 4, j = e / 4, s = e % 4;
      const uint32_t row = g + 8 * (s / 2), col = 8 * j + 2 * t + (s % 2);
      if (int_form) {
        int64_t acc = accumulate ? static_cast<int32_t>(out[e]) : 0;
        for (uint32_t k = 0; k < K; ++k)
          acc += at == T::B1 ? int64_t{b1_and ? (A[row * K + k] != 0 && B[size_t{k} * N + col] != 0)
                                              : ((A[row * K + k] != 0) != (B[size_t{k} * N + col] != 0))}
                             : static_cast<int64_t>(A[row * K + k]) * static_cast<int64_t>(B[size_t{k} * N + col]);
        if (sat) acc = std::clamp<int64_t>(acc, INT32_MIN, INT32_MAX);
        out[e] = static_cast<uint32_t>(static_cast<int32_t>(acc));
        continue;
      }
      // Products exact in f32, summed in f32 in K order, as the PTX engine does.
      const uint32_t shift = acc32 ? 0 : 16 * (e % 2);
      uint32_t& slot = out[acc32 ? e : e / 2];
      float acc = 0.0f;
      if (accumulate) acc = acc32 ? as_f32(slot) : half_to_f32(static_cast<uint16_t>(slot >> shift));
      if (fp8_rule)
        acc = static_cast<float>(vgpu::exec::tc86::fp8_dot(*fp8_rule, !acc32, at == T::E5M2 ? vgpu::exec::tc86::kEminE5M2 : vgpu::exec::tc86::kEminE4M3,
                                                           bt == T::E5M2 ? vgpu::exec::tc86::kEminE5M2 : vgpu::exec::tc86::kEminE4M3, &A[row * K], 1,
                                                           &B[col], N, K, acc));
      else if (form_rule)
        acc = vgpu::exec::tc86::form_dot(*form_rule, at == T::TF32, at == T::F16 ? vgpu::exec::tc86::kEminF16 : vgpu::exec::tc86::kEminWide, !acc32, &A[row * K], 1,
                                         &B[col], N, K, acc);
      else
        for (uint32_t k = 0; k < K; ++k)
          acc += static_cast<float>(A[row * K + k]) * static_cast<float>(B[size_t{k} * N + col]);
      // (A NaN is the canonical 0x7fffffff (0x7fff in an f16 accumulator), not whichever the host's add handed on when two met -- the
      // first source operand's, which the compiler picks; derived from the HMMA path and the PTX documentation, no card has wgmma.)
      if (acc32) slot = acc != acc ? 0x7fffffffu : f32_bits(acc);
      else slot = (slot & ~(0xffffu << shift)) | (static_cast<uint32_t>(acc != acc ? uint16_t{0x7fff} : f64_to_half(acc)) << shift);
    }
    for (size_t i = 0; i < out.size(); ++i)
      if (rd != kRZ) w.reg(rd + static_cast<unsigned>(i), l) = out[i];
  });
  snap.taken |= static_cast<uint8_t>(1u << (w.index % 4));
  if (snap.taken == 0xF) blk.gmma.erase(it);
}

// exec_gmma through the SIMD tile kernels (vgpu/simd/simd.hpp: tile_f32, tile_i32): the operands decoded once into float (or int32) tiles
// -- the shared-memory ones by the first warp of the group, into the snapshot, as the general form reads them -- and each warp's 16 rows
// one kernel call, which sums in k order with every product rounded and then added, as the general form's loop does. The same
// arithmetic as the PTX engine's Interpreter::exec_wgmma_fast, on this engine's operands. Returns false, having changed nothing, for what
// it does not take (a shared-memory read out of range, which the general form reports); exec_gmma then runs the general form.
bool Runner::gmma_fast(Block& blk, Warp& w, const Instr& ins, Mask ex, const GmmaForm& f) {
  const unsigned N = f.N, K = f.K;
  if (N == 0 || N % 8 || N > 256 || K == 0 || K > 64) return false;
  if (exec::tile_elem_is_int(f.at) != f.int_form || exec::tile_elem_is_int(f.bt) != f.int_form) return false;
  const bool f16_acc = !f.acc32 && !f.int_form;
  const unsigned nregs = f16_acc ? N / 4 : N / 2;   // accumulator registers
  const unsigned Kp = f.sparse ? K / 2 : K;
  const unsigned abits = 8 * exec::tile_elem_bytes(f.at);
  const unsigned rd = ins.dst[0].reg, rc = ins.src[f.reg_a ? 2 : 1].reg;
  const uint32_t row0 = (w.index % 4) * 16;
  const std::pair<uint32_t, uint64_t> key{w.index / 4, w.gmma_issued};
  auto it = blk.gmma.find(key);
  if (it == blk.gmma.end()) {
    // The first warp of the group reads the shared-memory operands, for all four.
    GmmaSnapshot snap;
    snap.fast = true;
    const auto desc = [&](unsigned u) { return exec::decode_wgmma_desc(w.ur[u] | (static_cast<uint64_t>(w.ur[u + 1]) << 32)); };
    const uint8_t* const smem = blk.shared.data();
    const size_t size = blk.shared.size();
    if (!f.reg_a) {
      const exec::WgmmaDesc d = desc(f.desc_ur);
      if (f.int_form) {
        snap.Ai.resize(size_t{64} * Kp);
        if (!exec::wgmma_read_i32(smem, size, d, f.a_kmajor, f.at, 64, Kp, f.neg_a, false, 0xffffff, snap.Ai.data())) return false;
      } else {
        snap.Af.resize(size_t{64} * Kp);
        if (!exec::wgmma_read_f32(smem, size, d, f.a_kmajor, f.at, 64, Kp, f.neg_a, false, 0xffffff, snap.Af.data())) return false;
      }
    }
    const exec::WgmmaDesc d = desc(f.desc_ur + 2);
    if (f.int_form) {
      snap.Bi.resize(size_t{K} * N);
      if (!exec::wgmma_read_i32(smem, size, d, f.b_kmajor, f.bt, N, K, f.neg_b, true, 0xffffff, snap.Bi.data())) return false;
    } else {
      snap.Bf.resize(size_t{K} * N);
      if (!exec::wgmma_read_f32(smem, size, d, f.b_kmajor, f.bt, N, K, f.neg_b, true, 0xffffff, snap.Bf.data())) return false;
    }
    it = blk.gmma.emplace(key, std::move(snap)).first;
  } else if (!it->second.fast) {
    return false;
  }
  ++w.gmma_issued;
  GmmaSnapshot& snap = it->second;

  uint32_t meta[32] = {};
  if (f.sparse) {
    const unsigned mr = ins.f[7] & 0xff;
    if (mr != kRZ) std::memcpy(meta, &w.reg(mr, 0), 32 * sizeof(uint32_t));
  }
  thread_local std::vector<float> Af;
  thread_local std::vector<int32_t> Ai;
  // This warp's 16 x K slice of A.
  if (f.int_form) Ai.resize(size_t{16} * K);
  else Af.resize(size_t{16} * K);
  if (f.reg_a) {
    // mma.m16n8kK's A fragment (mma.sp's, sparse): the four registers from Ra (an RZ base reads as zeros).
    const unsigned ra = ins.src[0].reg;
    alignas(32) uint32_t xa[4 * 32] = {};
    if (ra != kRZ)
      for (unsigned r = 0; r < 4; ++r) std::memcpy(xa + r * 32, &w.reg(ra + r, 0), 32 * sizeof(uint32_t));
    exec::mma_frag_a(exec::frag_type_of(f.at), 16, K, f.sparse, xa, meta, f.sel, f.int_form ? nullptr : Af.data(), f.int_form ? Ai.data() : nullptr, f.neg_a);
  } else {
    if (f.int_form ? snap.Ai.empty() : snap.Af.empty()) fault(w, ins, 0, "the warps of a warpgroup disagree on where A is", Err::UnsupportedPtx);
    if (f.sparse) {
      // (the stored elements are 32-bit values either way: a float's bits or an int32)
      if (f.int_form) exec::wgmma_sparse_expand(abits, K, f.sel, meta, reinterpret_cast<const uint32_t*>(&snap.Ai[size_t{row0} * Kp]), reinterpret_cast<uint32_t*>(Ai.data()));
      else exec::wgmma_sparse_expand(abits, K, f.sel, meta, reinterpret_cast<const uint32_t*>(&snap.Af[size_t{row0} * Kp]), reinterpret_cast<uint32_t*>(Af.data()));
    } else if (f.int_form) {
      std::memcpy(Ai.data(), &snap.Ai[size_t{row0} * K], size_t{16} * K * sizeof(int32_t));
    } else {
      std::memcpy(Af.data(), &snap.Af[size_t{row0} * K], size_t{16} * K * sizeof(float));
    }
  }
  // scale-d: stored as 7 - UPn (and a not); false means D = A*B.
  const unsigned up = ins.f[6] & 7;
  const bool keep = (up == 7 ? true : w.up[up]) != ((ins.f[6] & 8) != 0);
  const bool accumulate = keep && rc != kRZ;
  // The accumulator registers as words (zeros where there is none to add to), their 16 x N tile, the kernel, and back.
  thread_local std::vector<uint32_t> cw, dw;
  cw.assign(size_t{nregs} * 32, 0u);
  dw.resize(size_t{nregs} * 32);
  if (accumulate)
    for (unsigned s = 0; s < nregs; ++s) std::memcpy(&cw[size_t{s} * 32], &w.reg(rc + s, 0), 32 * sizeof(uint32_t));
  if (f.int_form) {
    thread_local std::vector<int32_t> Ci, Di;
    Ci.resize(size_t{16} * N);
    Di.resize(size_t{16} * N);
    exec::wgmma_acc_to_tile_i32(cw.data(), N, Ci.data());
    simd::kernels().tile_i32(16, N, K, Ai.data(), snap.Bi.data(), Ci.data(), N, K, f.sat, Di.data(), N);   // (.SAT clamps once, after the whole K)
    exec::wgmma_tile_to_acc_i32(Di.data(), N, dw.data());
  } else {
    thread_local std::vector<float> Cf, Df;
    Cf.resize(size_t{16} * N);
    Df.resize(size_t{16} * N);
    exec::wgmma_acc_to_tile(cw.data(), N, f16_acc, Cf.data());
    // QGMMA (the e4m3 and e5m2 forms) on a device that has its own sum for it (vgpu/exec/tc_fp8.hpp): that, in place of the sequential one.
    const vgpu::Fp8SumRule* const wr = ins.op == Op::QGMMA && !f.sparse ? vgpu::exec::tc86::wgmma_fp8_rule(profile_) : nullptr;
    if (wr)
      vgpu::exec::tc86::fp8_tile(*wr, f16_acc, f.at == exec::TileElem::E5M2 ? vgpu::exec::tc86::kEminE5M2 : vgpu::exec::tc86::kEminE4M3,
                                 f.bt == exec::TileElem::E5M2 ? vgpu::exec::tc86::kEminE5M2 : vgpu::exec::tc86::kEminE4M3, 16, N, K, Af.data(), snap.Bf.data(),
                                 Cf.data(), Df.data());
    else if (const vgpu::exec::tc86::SumRule* fr =
                 ins.op == Op::HGMMA && !f.sparse && f.bt == f.at && K <= vgpu::exec::tc86::kFormMaxK &&
                         (f.at == exec::TileElem::F16 || f.at == exec::TileElem::BF16 || f.at == exec::TileElem::TF32)
                     ? vgpu::exec::tc86::wgmma_rule(profile_)
                     : nullptr)
      vgpu::exec::tc86::form_tile(*fr, f.at == exec::TileElem::TF32, f.at == exec::TileElem::F16 ? vgpu::exec::tc86::kEminF16 : vgpu::exec::tc86::kEminWide, f16_acc,
                                  16, N, K, Af.data(), snap.Bf.data(), Cf.data(), Df.data());
    else
      simd::kernels().tile_f32c(16, N, K, Af.data(), snap.Bf.data(), Cf.data(), N, Df.data(), N);
    exec::wgmma_tile_to_acc(Df.data(), N, f16_acc, dw.data(), true);
  }
  if (rd != kRZ) {
    if (ex == 0xffffffffu) {
      for (unsigned s = 0; s < nregs; ++s) std::memcpy(&w.reg(rd + s, 0), &dw[size_t{s} * 32], 32 * sizeof(uint32_t));
    } else {
      each_lane(ex, [&](unsigned l) {
        for (unsigned s = 0; s < nregs; ++s) w.reg(rd + s, l) = dw[size_t{s} * 32 + l];
      });
    }
  }
  snap.taken |= static_cast<uint8_t>(1u << (w.index % 4));
  if (snap.taken == 0xF) blk.gmma.erase(it);
  return true;
}

void Runner::exec_mma(Block&, Warp& w, const Instr& ins, Mask ex) {
  if (ins.op == Op::MOVM) {
    if (ins.f[0]) {
      // MOVM.U4TO8.M832 Rd, Ra (sm_100): the eight 4-bit fields of Ra, each
      // widened to a byte -- fields 0-3 into Rd, 4-7 into Rd+1. ptxas uses it
      // to run b1 MMA as u8 IMMA (one bit per nibble, the four bit planes in
      // turn); the same per-lane widening of A and B is what makes those
      // products come out, which mma_forms and wmma_types check exactly.
      each_lane(ex, [&](unsigned l) {
        const uint32_t v = read32(w, ins.src[0], l);
        uint32_t out[2] = {};
        for (unsigned i = 0; i < 8; ++i) out[i / 4] |= ((v >> (4 * i)) & 0xfu) << (8 * (i % 4));
        if (ins.dst[0].reg != kRZ) {
          w.reg(ins.dst[0].reg, l) = out[0];
          w.reg(ins.dst[0].reg + 1, l) = out[1];
        }
      });
      return;
    }
    // MOVM.16.MT88: transpose an 8x8 matrix of 16-bit elements across the
    // warp (movmatrix): lane 4g+t holds row g, columns 2t, 2t+1.
    uint16_t m[8][8];
    for (unsigned l = 0; l < 32; ++l) {
      const uint32_t v = read32(w, ins.src[0], l);
      m[l / 4][2 * (l % 4)] = static_cast<uint16_t>(v);
      m[l / 4][2 * (l % 4) + 1] = static_cast<uint16_t>(v >> 16);
    }
    each_lane(ex, [&](unsigned l) {
      const unsigned g = l / 4, t = l % 4;
      write32(w, ins.dst[0], l, m[2 * t][g] | (static_cast<uint32_t>(m[2 * t + 1][g]) << 16));
    });
    return;
  }
  unsigned M = 16, K = 8;
  MmaT at = MmaT::F16, bt = MmaT::F16;
  enum { AccF32, AccF16, AccS32, AccF64 } acc = AccF32;
  bool sat = false, b1_and = false;
  unsigned rnd = 0;
  switch (ins.op) {
    case Op::HMMA: {
      static const unsigned ks[] = {8, 16, 4, 0};
      static const unsigned sp_ks[] = {8, 16, 0, 32};   // .SP: 1688, 16816, 16832
      K = ins.f[3] ? sp_ks[ins.f[0]] : ks[ins.f[0]];
      at = bt = ins.f[2] == 1 ? MmaT::BF16 : ins.f[2] == 2 ? MmaT::TF32 : MmaT::F16;
      if (at == MmaT::TF32 && ins.f[0] == 0) K = 8;
      acc = ins.f[1] ? AccF32 : AccF16;
      break;
    }
    case Op::IMMA: {
      const unsigned shape = ins.f[0];
      M = shape < 4 ? 8 : 16;
      const bool a4 = ins.f[4], b4 = ins.f[5];
      at = a4 ? (ins.f[1] ? MmaT::S4 : MmaT::U4) : (ins.f[1] ? MmaT::S8 : MmaT::U8);
      bt = b4 ? (ins.f[2] ? MmaT::S4 : MmaT::U4) : (ins.f[2] ? MmaT::S8 : MmaT::U8);
      static const unsigned ks[] = {16, 0, 32, 0, 16, 32, 64, 128};
      K = ks[shape];
      acc = AccS32;
      sat = ins.f[6];
      break;
    }
    case Op::QMMA: {   // m16n8k32 (OMMA and .SP: k64), products and sums in f32
      static const MmaT types[] = {MmaT::E4M3, MmaT::E5M2, MmaT::E4M3, MmaT::E3M2, MmaT::E2M3,
                                   MmaT::E2M1, MmaT::E4M3, MmaT::E4M3, MmaT::E2M1P};
      const bool scaled = ins.mnemonic == "OMMA" || (ins.mods.size() && ins.mods[0] == "SF");
      K = scaled && (ins.f[3] || ins.f[4]) ? 64 : 32;
      at = types[std::min(ins.f[1], 8u)];
      bt = types[std::min(ins.f[2], 8u)];
      acc = ins.f[0] ? AccF32 : AccF16;
      break;
    }
    case Op::DMMA:
      M = 8;
      K = 4;
      at = bt = MmaT::F64;
      acc = AccF64;
      rnd = ins.f[0];
      break;
    case Op::BMMA: {
      static const unsigned ms[] = {8, 16, 16, 0}, ks[] = {128, 128, 256, 0};
      M = ms[ins.f[0]];
      K = ks[ins.f[0]];
      at = bt = MmaT::B1;
      acc = AccS32;
      b1_and = ins.f[1];
      break;
    }
    default: break;
  }
  constexpr unsigned kN = 8;
  const unsigned bits = mma_bits(at);
  const bool wide = at == MmaT::F64;
  const unsigned per_reg = wide ? 1 : 32 / bits;
  const unsigned a_regs = M * K / (32 * per_reg), b_regs = K * kN / (32 * per_reg);
  const unsigned c_elems = M * kN / 32;
  const unsigned rw = wide ? 2 : 1;   // registers per element register
  const unsigned ra = ins.src[0].reg, rb = ins.src[1].reg, rc = ins.src[2].reg, rd = ins.dst[0].reg;
  const auto reg = [&](unsigned base, unsigned i, unsigned l) -> uint64_t {
    if (base == kRZ) return 0;
    const uint64_t lo = w.reg(base + i * rw, l);
    return wide ? lo | (static_cast<uint64_t>(w.reg(base + i * rw + 1, l)) << 32) : lo;
  };
  // The plain f16, bf16 and tf32 forms (dense, f32 or f16 accumulator) are one SIMD kernel
  // (vgpu/simd/simd.hpp: hmma); it gives the bits the general form below gives (tests/unit/test_simd.cpp).
  if (ins.op == Op::HMMA && !ins.f[3] && (at == MmaT::F16 || at == MmaT::BF16 || at == MmaT::TF32) &&
      (acc == AccF32 || acc == AccF16) && simd::enabled() && K > 0 && K <= 16 && K % (4 * per_reg) == 0) {
    const unsigned c_regs = acc == AccF16 ? 2 : 4;
    // Every register the form names must be in the warp's file; if one is not, the general form faults on it.
    const auto in_file = [&](unsigned base, unsigned n) { return base == kRZ || base + n <= w.nregs; };
    if (in_file(ra, a_regs) && in_file(rb, b_regs) && in_file(rc, c_regs) && in_file(rd, c_regs)) {
      static const uint32_t kZero[4 * 32] = {};
      const uint32_t* pa = ra == kRZ ? kZero : &w.reg(ra, 0);
      const uint32_t* pb = rb == kRZ ? kZero : &w.reg(rb, 0);
      uint32_t out[4 * 32];
      // (A Turing, Ampere or Ada device sums as an RTX 3060's tensor core does, whatever the cubin was built for: chunked and truncated, see vgpu/exec/tc_ampere.hpp.)
      simd::kernels().hmma(hmma_kernel_kind(at == MmaT::F16 ? 0u : at == MmaT::BF16 ? 1u : 2u), K, acc == AccF16, pa, pb,
                           rc == kRZ ? nullptr : &w.reg(rc, 0), out);
      if (rd != kRZ)
        each_lane(ex, [&](unsigned l) {
          for (unsigned s = 0; s < c_regs; ++s) w.reg(rd + s, l) = out[s * 32 + l];
        });
      return;
    }
  }
  // The rest of the dense and sparse forms -- the sums of f16, bf16, tf32, e4m3 and e5m2 operands the SIMD kernel above does not take, the
  // s8, u8, s4 and u4 products, f64 and .b1 -- through the tile kernels and fragment code of vgpu/exec/tile_mma.hpp, which give the general form's
  // bits (the PTX engine's twin of this route is tested against its general form in tests/unit/test_mma_tiles.cpp). Not the block-scaled forms,
  // sm_120's narrow-float sum, the sm_86 chunked sum, the other element types, or a NaN in an f64 form.
  if (simd::enabled() && K > 0 && !(ins.op == Op::QMMA && !ins.mods.empty() && ins.mods[0] == "SF")) {
    const bool is_sparse = (ins.op == Op::HMMA || ins.op == Op::IMMA) && ins.f[3];
    const auto frag_of = [](MmaT t, exec::FragType* out) {
      switch (t) {
        case MmaT::F16: *out = exec::FragType::F16; return true;
        case MmaT::BF16: *out = exec::FragType::BF16; return true;
        case MmaT::TF32: *out = exec::FragType::TF32; return true;
        case MmaT::E4M3: *out = exec::FragType::E4M3; return true;
        case MmaT::E5M2: *out = exec::FragType::E5M2; return true;
        case MmaT::S8: *out = exec::FragType::S8; return true;
        case MmaT::U8: *out = exec::FragType::U8; return true;
        case MmaT::S4: *out = exec::FragType::S4; return true;
        case MmaT::U4: *out = exec::FragType::U4; return true;
        default: return false;
      }
    };
    const bool f64 = acc == AccF64, b1 = at == MmaT::B1;
    exec::FragType ta{}, tb{};
    bool ok = f64 ? at == MmaT::F64 && bt == MmaT::F64 && M == 8 && K == 4 && !is_sparse
              : b1 ? acc == AccS32 && bt == MmaT::B1 && !is_sparse
                   : frag_of(at, &ta) && frag_of(bt, &tb) &&
                         (acc == AccS32 ? exec::frag_is_int(ta) && exec::frag_is_int(tb) && (M == 16 || M == 8)
                                        : acc != AccF64 && !exec::frag_is_int(ta) && !exec::frag_is_int(tb) && M == 16);
    if (ok && !f64 && !b1 && acc != AccS32) {
      const auto sum86 = [](MmaT t) { return t == MmaT::F16 || t == MmaT::BF16 || t == MmaT::TF32; };
      const auto narrow = [](MmaT t) { return t == MmaT::E4M3 || t == MmaT::E5M2; };
      if (vgpu::exec::tc86::applies(profile_) && ins.op == Op::HMMA && !is_sparse && sum86(at) && bt == at && K <= 16 &&
          K % (at == MmaT::TF32 ? 4 : 8) == 0)
        ok = false;   // the chunked sum of an RTX 3060
      if (is_sparse && ins.op == Op::HMMA && sum86(at) && bt == at && vgpu::exec::tc86::sparse_rule(profile_)) ok = false;   // the sparse forms' own sum (tc_forms.hpp)
      if (m_.sm / 10 == 12 && narrow(at) && narrow(bt) && acc == AccF32) ok = false;   // sm_120's narrow-float sum
      if (ins.op == Op::QMMA && narrow(at) && narrow(bt) && vgpu::exec::tc86::fp8_rule(profile_)) ok = false;   // Ada's and sm_120's FP8 sum (tc_fp8.hpp)
    }
    const unsigned a_n = is_sparse ? a_regs / 2 : a_regs, c_n = acc == AccF16 ? c_elems / 2 : c_elems;
    const auto in_file = [&](unsigned base, unsigned n) { return base == kRZ || base + n * rw <= w.nregs; };
    if (ok && a_n <= 8 && b_regs <= 8 && c_n <= 4 && in_file(ra, a_n) && in_file(rb, b_regs) && in_file(rc, c_n) && in_file(rd, c_n)) {
      static const uint32_t kZeros[32] = {};
      alignas(32) uint32_t xa[8 * 32], xb[8 * 32], xc[4 * 32], xd[4 * 32], meta[32] = {};
      const auto load = [&](unsigned base, unsigned n, uint32_t* dst) {
        for (unsigned i = 0; i < n; ++i) std::memcpy(dst + 32 * i, base == kRZ ? kZeros : &w.reg(base + i, 0), 32 * sizeof(uint32_t));
      };
      const auto store = [&](unsigned n) {
        if (rd != kRZ)
          each_lane(ex, [&](unsigned l) {
            for (unsigned i = 0; i < n; ++i) w.reg(rd + i, l) = xd[i * 32 + l];
          });
      };
      if (f64) {
        // (no host NaN: which payload a fused multiply-add keeps depends on its operand order)
        alignas(32) double fa[32], fb[32], fc[64], fd[64];
        alignas(32) uint64_t la[32], lb[32], lc[64], ld[64];
        const auto wide = [&](unsigned base, unsigned i, unsigned l) -> uint64_t { return reg(base, i, l); };
        for (unsigned l = 0; l < 32; ++l) {
          la[l] = wide(ra, 0, l);
          lb[l] = wide(rb, 0, l);
          lc[l] = wide(rc, 0, l);
          lc[32 + l] = wide(rc, 1, l);
        }
        exec::mma_f64_a_tile(8, 4, la, fa);
        exec::mma_f64_b_tile(4, lb, fb);
        exec::mma_f64_acc_to_tile(8, lc, fc);
        bool nan = false;
        for (double x : fa) nan |= x != x;
        for (double x : fb) nan |= x != x;
        for (double x : fc) nan |= x != x;
        if (!nan) {
          rounded(rnd, [&] {
            simd::kernels().tile_f64(8, 8, 4, fa, fb, fc, fd);
            return 0;
          });
          exec::mma_f64_tile_to_acc(8, fd, ld);
          if (rd != kRZ)
            each_lane(ex, [&](unsigned l) {
              w.reg(rd, l) = static_cast<uint32_t>(ld[l]);
              w.reg(rd + 1, l) = static_cast<uint32_t>(ld[l] >> 32);
              w.reg(rd + 2, l) = static_cast<uint32_t>(ld[32 + l]);
              w.reg(rd + 3, l) = static_cast<uint32_t>(ld[32 + l] >> 32);
            });
          return;
        }
      } else {
        load(ra, a_n, xa);
        load(rb, b_regs, xb);
        load(rc, c_n, xc);
        if (is_sparse) {
          const Operand& mo = ins.src[3];
          for (unsigned l = 0; l < 32; ++l) meta[l] = mo.reg == kRZ ? 0 : w.reg(mo.reg, l);
        }
        if (b1) {
          exec::mma_b1(M, K, b1_and, xa, xb, xc, xd);
          store(c_n);
          return;
        }
        if (acc == AccS32) {
          alignas(32) int32_t ia[16 * 128], ib[128 * 8], ic[16 * 8], id[16 * 8];
          exec::mma_frag_a(ta, M, K, is_sparse, xa, meta, ins.f[7], nullptr, ia);
          exec::mma_frag_b(tb, K, xb, nullptr, ib);
          if (M == 16) exec::wgmma_acc_to_tile_i32(xc, kN, ic);
          else exec::mma_acc8_to_tile_i32(xc, ic);
          // (.SAT clamps after every 128 bits of K, not once at the end.)
          simd::kernels().tile_i32(M, kN, K, ia, ib, ic, kN, sat && !(profile_.numerics.tensor_int_sat_once && !is_sparse) ? 128 / bits : K, sat, id, kN);
          if (M == 16) exec::wgmma_tile_to_acc_i32(id, kN, xd);
          else exec::mma_tile_to_acc8_i32(id, xd);
          store(c_n);
          return;
        }
        alignas(32) float fa[16 * 64], fb[64 * 8], fc[16 * 8], fd[16 * 8];
        exec::mma_frag_a(ta, M, K, is_sparse, xa, meta, ins.f[7], fa, nullptr);
        exec::mma_frag_b(tb, K, xb, fb, nullptr);
        exec::wgmma_acc_to_tile(xc, kN, acc == AccF16, fc);
        simd::kernels().tile_f32c(M, kN, K, fa, fb, fc, kN, fd, kN);
        exec::wgmma_tile_to_acc(fd, kN, acc == AccF16, xd, true);
        store(c_n);
        return;
      }
    }
  }
  std::vector<double> A(M * K, 0.0), B(K * kN, 0.0);
  std::vector<uint8_t> stored_at(M * K, 0);   // the places a sparse A stores a value
  double C[16 * kN] = {};
  // The block-scaled forms (QMMA.SF, OMMA.SF): one factor per row of A and
  // column of B for each K/vec block, picked as the PTX engine picks them
  // (row i of A from lane 4(i % 8) + 2 tid-a + i / 8, column j of B from
  // lane 4j + tid-b, byte bid + block), UE8M0 2^(v - 127) or unsigned UE4M3.
  const bool block_scaled = ins.op == Op::QMMA && !ins.mods.empty() && ins.mods[0] == "SF";
  unsigned scale_vec = 1;
  double SA[16][4] = {}, SB[8][4] = {};
  if (block_scaled) {
    const bool sp_form = ins.f[3];
    scale_vec = ins.f[5];
    const Operand& sel_op = ins.src[5];
    const uint32_t sel = sel_op.reg >= (m_.sm >= 100 ? 255u : 63u) ? 0 : w.ur[sel_op.reg];
    const unsigned bida = sel & 3, tida = sel >> 2 & 1, bidb = sel >> 3 & 3, tidb = sel >> 5 & 3;
    const unsigned rsa = ins.src[3].reg + (sp_form ? 1 : 0), rsb = ins.src[4].reg;
    const auto factor = [&](uint32_t byte) {
      if (ins.f[6]) return exec::fp8_value(byte & 0x7F, false);
      return byte == 0xFF ? std::numeric_limits<double>::quiet_NaN() : std::ldexp(1.0, static_cast<int>(byte) - 127);
    };
    const auto lane_reg = [&](unsigned r, unsigned l) -> uint32_t { return r == kRZ ? 0 : w.reg(r, l); };
    for (unsigned i = 0; i < 16; ++i)
      for (unsigned b = 0; b < scale_vec; ++b)
        SA[i][b] = factor(lane_reg(rsa, 4 * (i % 8) + 2 * tida + i / 8) >> (8 * (bida + b)) & 0xFF);
    for (unsigned j = 0; j < 8; ++j)
      for (unsigned b = 0; b < scale_vec; ++b)
        SB[j][b] = factor(lane_reg(rsb, 4 * j + tidb) >> (8 * (bidb + b)) & 0xFF);
  }
  const bool sparse = (ins.op == Op::HMMA || ins.op == Op::IMMA || block_scaled) && ins.f[3];
  if (sparse) {
    // Structured-sparse A (mma.sp): each row holds half its K columns, in
    // chunks placed by the metadata register's nibbles -- the PTX engine's
    // hardware-checked rule (exec::mma_sparse_column).
    uint32_t meta[32];
    const Operand& mo = ins.src[3];
    for (unsigned l = 0; l < 32; ++l) meta[l] = mo.reg == kRZ ? 0 : w.reg(mo.reg, l);
    const bool tf32 = at == MmaT::TF32, int4 = bits == 4;
    const unsigned chunk_elems = tf32 ? 2 : int4 ? 8 : 4, stored = chunk_elems / 2, cpr = per_reg / stored;
    for (unsigned r = 0; r < a_regs / 2; ++r)
      for (unsigned l = 0; l < 32; ++l) {
        const unsigned g = l / 4, t = l % 4, row = g + (r % 2) * 8;
        const uint64_t v = reg(ra, r, l);
        for (unsigned e = 0; e < per_reg; ++e) {
          const unsigned chunk = t * cpr + (r / 2) * 4 * cpr + e / stored;
          const unsigned col = exec::mma_sparse_column(bits, K, ins.f[7], meta, row, chunk, e % stored);
          if (col < K) {
            A[row * K + col] = mma_elem(at, v, e);
            stored_at[row * K + col] = 1;
          }
        }
      }
  } else {
    for (unsigned r = 0; r < a_regs; ++r)
      for (unsigned l = 0; l < 32; ++l) {
        const unsigned g = l / 4, t = l % 4, row = g + (r % 2) * 8, col0 = t * per_reg + (r / 2) * (per_reg * 4);
        const uint64_t v = reg(ra, r, l);
        for (unsigned e = 0; e < per_reg; ++e) A[row * K + col0 + e] = mma_elem(at, v, e);
      }
  }
  for (unsigned r = 0; r < b_regs; ++r)
    for (unsigned l = 0; l < 32; ++l) {
      const unsigned g = l / 4, t = l % 4, row0 = t * per_reg + r * (per_reg * 4);
      const uint64_t v = reg(rb, r, l);
      for (unsigned e = 0; e < per_reg; ++e) B[(row0 + e) * kN + g] = mma_elem(bt, v, e);
    }
  const auto cd = [&](unsigned l, unsigned slot) { return (l / 4 + (slot / 2) * 8) * kN + (l % 4) * 2 + slot % 2; };
  for (unsigned l = 0; l < 32; ++l)
    for (unsigned s = 0; s < c_elems; ++s) {
      double v;
      if (acc == AccF16) {
        const uint32_t word = rc == kRZ ? 0 : w.reg(rc + s / 2, l);
        v = half_to_f32(static_cast<uint16_t>(word >> (16 * (s % 2))));
      } else if (acc == AccF64) {
        v = as_f64(rc == kRZ ? 0 : (w.reg(rc + 2 * s, l) | (static_cast<uint64_t>(w.reg(rc + 2 * s + 1, l)) << 32)));
      } else if (acc == AccS32) {
        v = static_cast<int32_t>(rc == kRZ ? 0 : w.reg(rc + s, l));
      } else {
        v = as_f32(rc == kRZ ? 0 : w.reg(rc + s, l));
      }
      C[cd(l, s)] = v;
    }
  double D[16 * kN] = {};
  // On those devices the f16, bf16 and tf32 products sum as an RTX 3060's tensor core does (vgpu/exec/tc_ampere.hpp): the whole tile first.
  const vgpu::exec::tc86::SumRule* const tc_rule = vgpu::exec::tc86::sum_rule(profile_);
  const bool tc86_sum = tc_rule && ins.op == Op::HMMA && !sparse && (at == MmaT::F16 || at == MmaT::BF16 || at == MmaT::TF32) && bt == at &&
                        (acc == AccF32 || acc == AccF16) && K <= 16 && K % (at == MmaT::TF32 ? 4 : 8) == 0;
  float Dtc[16 * kN] = {};
  // The sparse forms (f16, bf16, tf32) on a device with its own sum for them: the rule over the stored products (vgpu/exec/tc_forms.hpp).
  const vgpu::exec::tc86::SumRule* const sp_rule = sparse && ins.op == Op::HMMA && !block_scaled && (at == MmaT::F16 || at == MmaT::BF16 || at == MmaT::TF32) && bt == at &&
                                                   (acc == AccF32 || acc == AccF16) && K <= 32
                                                       ? vgpu::exec::tc86::sparse_rule(profile_)
                                                       : nullptr;
  double Dsp[16 * kN] = {};
  if (sp_rule)
    vgpu::exec::tc86::sparse_tile(*sp_rule, at == MmaT::TF32, at == MmaT::F16 ? vgpu::exec::tc86::kEminF16 : vgpu::exec::tc86::kEminWide, acc == AccF16, M, kN, K, A.data(),
                                  stored_at.data(), B.data(), C, Dsp);
  if (tc86_sum) {
    float Af[16 * 16], Bf[16 * kN], Cf[16 * kN];
    for (unsigned x = 0; x < M * K; ++x) Af[x] = static_cast<float>(A[x]);
    for (unsigned x = 0; x < K * kN; ++x) Bf[x] = static_cast<float>(B[x]);
    for (unsigned x = 0; x < M * kN; ++x) Cf[x] = static_cast<float>(C[x]);
    vgpu::exec::tc86::mma(*tc_rule, at == MmaT::TF32, M, kN, K, at == MmaT::F16 ? vgpu::exec::tc86::kEminF16 : vgpu::exec::tc86::kEminWide,
                          acc == AccF16, Af, K, Bf, kN, Cf, kN, Dtc, kN);
  }
  // The e4m3 and e5m2 forms on a device with its own FP8 sum (vgpu/exec/tc_fp8.hpp). Hopper and datacenter Blackwell cubins hold HMMA for
  // these, which the f16 rule above already sums; sm_120 takes its own FP8 sum when its profile names one (Fp8Sum::Sm120), else the
  // narrow-float core's branch below.
  const auto fp8_op = [](MmaT t) { return t == MmaT::E4M3 || t == MmaT::E5M2; };
  const vgpu::Fp8SumRule* const fp8_rule = ins.op == Op::QMMA && !block_scaled && !sparse && fp8_op(at) && fp8_op(bt) && acc != AccS32 &&
                                           acc != AccF64 ? vgpu::exec::tc86::fp8_rule(profile_) : nullptr;
  const auto narrow_elem = [](MmaT t) {
    return t == MmaT::E4M3 || t == MmaT::E5M2 || t == MmaT::E3M2 || t == MmaT::E2M3 || t == MmaT::E2M1 || t == MmaT::E2M1P;
  };
  const bool narrow_tensor_core = m_.sm / 10 == 12 && narrow_elem(at) && narrow_elem(bt) && acc == AccF32;
  for (unsigned i = 0; i < M; ++i)
    for (unsigned j = 0; j < kN; ++j) {
      if (at == MmaT::B1) {
        int64_t a = static_cast<int64_t>(C[i * kN + j]);
        for (unsigned k = 0; k < K; ++k) {
          const bool x = A[i * K + k] != 0, y = B[k * kN + j] != 0;
          a += b1_and ? (x && y) : (x != y);
        }
        D[i * kN + j] = static_cast<int32_t>(a);
      } else if (acc == AccS32) {
        const unsigned block = sat ? 128 / bits : K;
        int64_t a = static_cast<int64_t>(C[i * kN + j]);
        for (unsigned k0 = 0; k0 < K; k0 += block) {
          for (unsigned k = k0; k < k0 + block && k < K; ++k)
            a += static_cast<int64_t>(A[i * K + k]) * static_cast<int64_t>(B[k * kN + j]);
          if (sat) a = std::clamp<int64_t>(a, INT32_MIN, INT32_MAX);
        }
        D[i * kN + j] = static_cast<int32_t>(a);
      } else if (acc == AccF64) {
        D[i * kN + j] = rounded(rnd, [&] {
          double a = C[i * kN + j];
          for (unsigned k = 0; k < K; ++k) a = std::fma(A[i * K + k], B[k * kN + j], a);
          return a;
        });
      } else if (fp8_rule) {
        D[i * kN + j] = vgpu::exec::tc86::fp8_dot(*fp8_rule, acc == AccF16, at == MmaT::E5M2 ? vgpu::exec::tc86::kEminE5M2 : vgpu::exec::tc86::kEminE4M3,
                                                  bt == MmaT::E5M2 ? vgpu::exec::tc86::kEminE5M2 : vgpu::exec::tc86::kEminE4M3, &A[i * K], 1, &B[j], kN,
                                                  K, C[i * kN + j]);
      } else if (narrow_tensor_core) {
        // sm_120's narrow-float tensor core: the exact sum, rounded once toward zero (exec::mma_narrow_sum).
        double terms[256];
        const unsigned sblock = K / scale_vec;
        for (unsigned k = 0; k < K; ++k)
          terms[k] = block_scaled ? (A[i * K + k] * SA[i][k / sblock]) * (B[k * kN + j] * SB[j][k / sblock])
                                  : A[i * K + k] * B[k * kN + j];
        D[i * kN + j] = exec::mma_narrow_sum(terms, K, static_cast<float>(C[i * kN + j]));
      } else if (tc86_sum) {
        D[i * kN + j] = Dtc[i * kN + j];
      } else if (sp_rule) {
        D[i * kN + j] = Dsp[i * kN + j];
      } else {
        float a = static_cast<float>(C[i * kN + j]);
        const unsigned sblock = K / scale_vec;
        for (unsigned k = 0; k < K; ++k) {
          const float prod = block_scaled ? static_cast<float>(A[i * K + k] * SA[i][k / sblock]) *
                                                static_cast<float>(B[k * kN + j] * SB[j][k / sblock])
                                          : static_cast<float>(A[i * K + k]) * static_cast<float>(B[k * kN + j]);
          a = a + prod;
        }
        D[i * kN + j] = a;
      }
    }
  each_lane(ex, [&](unsigned l) {
    if (rd == kRZ) return;
    for (unsigned s = 0; s < c_elems; ++s) {
      const double v = D[cd(l, s)];
      // NaN results are the canonical ones, as the PTX engine writes them.
      if (acc == AccF16) {
        uint32_t& word = w.reg(rd + s / 2, l);
        const uint16_t h = v != v ? uint16_t{0x7fff} : f64_to_half(v);
        word = (s % 2) ? (word & 0xffff) | (static_cast<uint32_t>(h) << 16) : (word & 0xffff0000u) | h;
      } else if (acc == AccF64) {
        const uint64_t b = f64_bits(v);
        w.reg(rd + 2 * s, l) = static_cast<uint32_t>(b);
        w.reg(rd + 2 * s + 1, l) = static_cast<uint32_t>(b >> 32);
      } else if (acc == AccS32) {
        w.reg(rd + s, l) = static_cast<uint32_t>(static_cast<int32_t>(v));
      } else {
        w.reg(rd + s, l) = v != v ? 0x7fffffffu : f32_bits(static_cast<float>(v));
      }
    }
  });
}

// ---- control -------------------------------------------------------------------

// A YIELD ran for `group`. A spin-wait yields over and over in one state; a loop that does new work between its YIELDs does not. The
// registers of the group's lowest lane are hashed and compared with those that lane had at its previous YIELD: when they moved, the YIELD is not
// idle (break_spin_wait must not take the lanes parked at a BSYNC for the spinners' prize).
void Runner::note_yield(Warp& w, Mask group) {
  const unsigned l = static_cast<unsigned>(std::countr_zero(group ? group : 1u));
  uint64_t h = 0xcbf29ce484222325ull;
  for (uint32_t r = 0; r < w.nregs; ++r) h = (h ^ w.reg(r, l)) * 0x100000001b3ull;
  w.yield_moved = h != w.yield_sig[l];
  w.yield_sig[l] = h;
  if (w.yield_moved) w.idle_yields = 1;   // (this YIELD, the first of a new stretch)
}

// Every lane waiting at a WARPSYNC is released once every lane its mask names has arrived at one or exited (WARPSYNC in exec_control, and
// the tier's own WARPSYNC, which ends a run: tier_ops.inc).
void Runner::release_warpsync(Warp& w) {
  // Every lane waiting at a WARPSYNC is released once every lane its mask
  // names has arrived at one or exited.
  Mask waiting_ws = 0;
  for (Mask m = w.waiting; m; m &= m - 1) {
    const unsigned l = static_cast<unsigned>(std::countr_zero(m));
    if (w.wait_kind[l] == Wait::WarpSync) waiting_ws |= Mask{1} << l;
  }
  if (!waiting_ws) return;
  Mask release = 0;
  // The common case: no lanes held back from an earlier release, and every waiting lane names one mask. Then they are all released, or none is.
  uint32_t same_arg = w.wait_arg[std::countr_zero(waiting_ws)], differ = 0;
  if (!w.ws_held)
    for (Mask m = waiting_ws; m; m &= m - 1) differ |= w.wait_arg[std::countr_zero(m)] ^ same_arg;
  const bool one_mask = !w.ws_held && !differ;
  if (one_mask) {
    if (((same_arg & w.alive & ~w.exited) & ~waiting_ws) == 0) release = waiting_ws;
  } else {
    each_lane(waiting_ws, [&](unsigned l) {
      const Mask need = w.wait_arg[l] & w.alive & ~w.exited;
      const bool arrived = (need & ~waiting_ws) == 0;
      if (arrived || ((w.ws_held >> l) & 1)) release |= Mask{1} << l;
    });
  }
  // Lanes that named different masks do not come out of it together: ptxas's
  // code for a *.sync instruction whose lanes name different masks runs the
  // instruction after each distinct mask's WARPSYNC, over the lanes that
  // named it (an RTX 3060: __ballot_sync(1u << lane, p) is each lane's own
  // bit of p; Runner::step_warp releases the next set when this one has
  // run as far as it can).
  if (release && !one_mask) {
    const uint32_t first_arg = w.wait_arg[std::countr_zero(release)];
    Mask now = 0;
    each_lane(release, [&](unsigned l) {
      if (w.wait_arg[l] == first_arg) now |= Mask{1} << l;
    });
    w.ws_held = release & ~now;
    release = now;
  }
  // A .COLLECTIVE warpsync runs what follows it (up to ENDCOLLECTIVE) once
  // for all its lanes. Lanes that reach it from different places in the
  // code would each run their own copy here, so that is refused rather
  // than answered per path.
  if (release) {
    const uint64_t at = w.pc[std::countr_zero(release)];
    bool collective = false, apart = false;
    bool have = false;
    uint64_t seen = 0;   // (the instruction at an address is looked up once, not once for each lane that stands there)
    each_lane(release, [&](unsigned l) {
      if (!have || w.pc[l] != seen) {
        have = true;
        const Instr& at_ins = fetch(w.pc[l]);
        collective = collective || (at_ins.op == Op::WARPSYNC && at_ins.f[1]);
        seen = w.pc[l];
      }
      apart = apart || w.pc[l] != at;
    });
    if (collective && apart)
      throw Fault("WARPSYNC.COLLECTIVE reached from different code paths of one warp is not implemented");
  }
  exec::sasslanes::wake(w, release);
}

bool Runner::exec_control(Block& blk, Warp& w, const Instr& ins, Mask ex, Mask group) {
  const auto base_of = [&](unsigned l) { return w.pc[l] - ins.pc; };   // the section's code address
  // A condition predicate beside the guard (sm_90's BRA Pn and EXIT Pn,
  // BREAK Pn, sm_100's BRA.U UPn): the lanes where both hold.
  const auto with_condition = [&](Mask m) {
    for (const Operand& o : ins.src)
      if (o.kind == Kind::Pred || o.kind == Kind::UPred)
        each_lane(m, [&](unsigned l) {
          if (!pred(w, o, l)) m &= ~(Mask{1} << l);
        });
    return m;
  };
  const auto release_bsync = [&](unsigned x) {
    const Mask members = w.b[x] & w.alive & ~w.exited;
    Mask arrived = 0;
    for (unsigned l = 0; l < 32; ++l)
      if (((w.waiting >> l) & 1) && w.wait_kind[l] == Wait::BSync && w.wait_arg[l] == x) arrived |= Mask{1} << l;
    // A callee that uses the same Bx as its caller saves the caller's mask with BMOV.CLEAR and puts it
    // back on return, so while it runs the barrier holds only the callee's own lanes. Lanes the caller
    // has parked at its BSYNC Bx are waiting on the saved mask, not on this one, and the callee's BSYNC
    // must not take them with it: released early, they ran on, and the caller's BSYNC then waited for
    // lanes that had already left (CUB's reduce kernels calling GooFit's functions through pointers).
    if (members) arrived &= members;
    if ((members & ~arrived) == 0 && arrived) {
      each_lane(arrived, [&](unsigned l) {
        w.waiting &= ~(Mask{1} << l);
        w.wait_kind[l] = Wait::None;
        w.pc[l] += 16;
      });
      w.b[x] &= ~arrived;   // they have converged: the barrier is free for its next BSSY
    }
  };
  const auto release_bar = [&](unsigned id) {
    Block::Barrier& b = blk.bar(id);
    uint32_t live = 0;
    for (const Warp& ww : blk.warps) live += static_cast<uint32_t>(std::popcount(ww.alive & ~ww.exited));
    const uint32_t expected = b.expected ? b.expected : live;
    if (b.arrived < expected) return;
    if (race_) ++blk.race_epoch;   // the barrier orders what came before it against what comes after
    // The result goes to the warps that waited at this barrier only: a warp that waited at another one (barriers 1 and 2 release one after
    // the other) reads, at its B2R, the result of its own, not whichever released last.
    for (Warp& ww : blk.warps) {
      bool woke = false;
      for (unsigned l = 0; l < 32; ++l)
        if (((ww.waiting >> l) & 1) && ww.wait_kind[l] == Wait::Bar && ww.wait_arg[l] == id) {
          ww.waiting &= ~(Mask{1} << l);
          ww.wait_kind[l] = Wait::None;
          ww.pc[l] += 16;
          woke = true;
        }
      if (!woke) continue;
      ww.b2r = b.red == 0 ? b.popc : b.red == 1 ? b.and_ : b.or_;
      ww.b2r_pred = b.red == 0 ? b.popc != 0 : b.red == 1 ? b.and_ : b.or_;
    }
    b = Block::Barrier{};
  };
  switch (ins.op) {
    case Op::BMOV:   // a convergence barrier's thread mask, to or from a register
      if (ins.f[0] >= 2) {   // MACTIVE, the mask the warp runs with: f[0] 2 saves it in Bn, 3 sets it from Bn
        if (ins.f[0] == 2) {
          w.b[ins.f[1] & 15] = w.mactive_force ? w.mactive_force : ex;
        } else if (ins.f[2]) {   // .PQUAD: every thread of every quad that has one of the saved threads
          Mask q = 0;
          for (Mask m = w.b[ins.f[1] & 15]; m; m &= m - 1) q |= Mask{0xf} << (std::countr_zero(m) & ~3);
          w.mactive_force = q;   // the quad's other threads take part even when they have exited or are not in the block
        } else {
          w.mactive_force = 0;
        }
        each_lane(group, [&](unsigned l) { w.pc[l] += 16; });
        return true;
      }
      if (ins.f[0]) {
        const unsigned bar = ins.src[0].reg & 15;
        const Mask m = w.b[bar];
        each_lane(ex, [&](unsigned l) { write32(w, ins.dst[0], l, static_cast<uint32_t>(m)); });
        if (ins.f[1] && ex) w.b[bar] = 0;   // .CLEAR
      } else if (ex) {
        const unsigned l = static_cast<unsigned>(std::countr_zero(ex));
        w.b[ins.dst[0].reg & 15] = static_cast<Mask>(read32(w, ins.src[0], l));
      }
      each_lane(group, [&](unsigned l) { w.pc[l] += 16; });
      return true;
    case Op::CCTL:
      if (ins.f[7] == 0xaa) {
        // QSPC.{G,L,S,D} Pd, Rd, [addr] (isspacep): whether a generic address
        // is in that space's window -- D, a cluster's shared memory, being
        // the shared window with the CTA's rank above bit 24. The address is
        // a register (pair with .E), a uniform register (pair), or both.
        const unsigned urz = m_.sm >= 100 ? 255u : 63u;
        const unsigned ra = static_cast<unsigned>(ins.w.field(24, 8));
        const bool wide = ins.w.bit(72);
        const unsigned ub = m_.sm >= 100 ? 8 : 6;
        const unsigned u = ins.w.bit(11) ? static_cast<unsigned>(ins.w.field(32, ub)) : urz;
        each_lane(ex, [&](unsigned l) {
          uint64_t a = 0;
          if (ra != kRZ) a = wide ? (w.reg(ra, l) | (static_cast<uint64_t>(w.reg(ra + 1, l)) << 32)) : w.reg(ra, l);
          if (u != urz) a += wide ? (w.ur[u] | (static_cast<uint64_t>(w.ur[u + 1]) << 32)) : w.ur[u];
          a += static_cast<uint64_t>(ins.src[0].imm);
          uint64_t off;
          const Space sp = classify(a, &off);
          const bool in = ins.f[0] == 0 ? sp == Space::Global : ins.f[0] == 1 ? sp == Space::Local : sp == Space::Shared;
          set_pred(w, ins.dst[0], l, in);
          if (ins.dst.size() > 1 && ins.dst[1].reg != kRZ) write32(w, ins.dst[1], l, in ? static_cast<uint32_t>(off) : 0);
        });
      }
      return false;
    case Op::MEMBAR:
      // A fence of GPU or system scope (f[0]; __threadfence_block's is CTA) is what another block can be ordered by.
      if (global_races_ && ins.f[0] >= 2) [[unlikely]] global_races_->fence(linear_id(blk));
      return false;
    case Op::NOP: case Op::DEPBAR: case Op::ERRBAR:
    case Op::ENDCOLLECTIVE:
      return false;
    case Op::NANOSLEEP:   // a thread that sleeps lets the others go first, as a YIELD does: a spin-wait with a back-off is no different
    case Op::YIELD:
      // A hint ptxas puts in loops, spin-waits among them (sm_80's mbarrier
      // waits poll shared memory): other lane groups, and other warps, go
      // first.
      w.slice = 0;
      w.give_way = true;
      w.forced = false;
      w.yield = true;
      ++w.idle_yields;
      note_yield(w, group);
      w.yield_pc = w.pc[std::countr_zero(group)] + 16;   // where the lanes that yielded stand once the YIELD is done
      return false;
    case Op::BPT:
      if (ex) throw Error(Err::Trap, "SASS kernel " + k_.name + " executed BPT.TRAP (a trap)");
      return false;
    case Op::BRA: {
      Mask take = with_condition(ex);
      if (ins.f[1] && take) take = group;   // .U.ANY: all of them when any
      if (ins.f[0] >= 2) {
        // .DIV/.CONV: branch when the warp is (not) converged on the mask the
        // uniform register gives (~URZ: every lane). Turing's carry none and
        // mean every lane.
        uint32_t want = ~0u;
        if (ins.src.size() >= 2 && ins.src[ins.src.size() - 2].kind == Kind::UReg) {
          const Operand& u = ins.src[ins.src.size() - 2];
          want = u.reg >= (m_.sm >= 100 ? 255u : 63u) ? 0 : w.ur[u.reg];
          if (u.bnot) want = ~want;
        }
        // The guard decides too, as ptxas uses it (R2UR P, URZ, R; @!P BRA...
        // after REDUX.OR UR, R, or a LOP3 that finds lanes whose mask-mates
        // name another mask): it holds for every lane when they all agree.
        // Then the branch is a question of whether the lanes the mask names
        // are all here: .DIV goes to the per-mask code when they are not,
        // .CONV to the converged code when they are. When the lanes disagree
        // (some guard holds, not all) the whole group goes to the per-mask
        // code -- an RTX 3060's __ballot_sync(1u << lane, p) is each lane's
        // own bit, not the warp's vote.
        const Mask full = want & w.alive & ~w.exited;
        const bool agreed = take == group && (full & ~group) == 0;
        if (ins.f[0] == 2) take = (take && !agreed) ? group : 0;
        else take = agreed ? group : 0;
      }
      const int64_t target = ins.src.back().imm;
      if (fast_ && (take == group || !take)) {
        // Every lane of the group goes the same way: a lane's new pc is its own plus the distance to the target
        // (base_of(l) + target = pc - ins.pc + target) or plus 16. (A whole warp is a straight loop over its 32 counters.)
        const uint64_t delta = take ? static_cast<uint64_t>(target) - ins.pc : 16;
        if (group == kAll) {
          for (unsigned l = 0; l < 32; ++l) w.pc[l] += delta;
        } else {
          each_lane(group, [&](unsigned l) { w.pc[l] += delta; });
        }
      } else {
        each_lane(group, [&](unsigned l) {
          const uint64_t base = base_of(l);
          const uint64_t next = w.pc[l] + 16;
          w.pc[l] = ((take >> l) & 1) ? base + static_cast<uint64_t>(target) : next;
        });
      }
      // A group that branches backwards while other lanes wait gives way now
      // and then.
      if (take && target <= static_cast<int64_t>(ins.pc) && (w.runnable() & ~group)) {
        if (++w.spins >= 64) {
          w.spins = 0;
          w.give_way = true;
          w.forced = true;   // (not a YIELD: the group keeps its uniform registers, see Warp::UniformSave)
          w.yield_pc = w.pc[std::countr_zero(take)];   // the group that branched back, at the top of its loop
        }
      }
      return true;
    }
    case Op::BRX: {
      each_lane(group, [&](unsigned l) {
        if ((ex >> l) & 1)
          w.pc[l] = w.pc[l] + 16 + static_cast<uint64_t>(ins.src[0].imm) +
                    (ins.f[0] ? w.ur[ins.src[0].reg] : w.reg(ins.src[0].reg, l));
        else w.pc[l] += 16;
      });
      return true;
    }
    case Op::CALL: {
      const bool abs = ins.f[0], reg_rel = ins.f[1], abs_imm = ins.f[2];
      bool handled = false;
      const auto target_of = [&](unsigned l) -> uint64_t {
        if (abs_imm) return static_cast<uint64_t>(ins.src[0].imm);
        if (abs) {
          const unsigned r = ins.src[0].reg;
          return w.reg(r, l) | (static_cast<uint64_t>(w.reg(r + 1, l)) << 32);
        }
        if (reg_rel) return base_of(l) + static_cast<uint64_t>(ins.src[0].imm) + w.reg(ins.src[0].reg, l);
        return base_of(l) + static_cast<uint64_t>(ins.src[0].imm);
      };
      each_lane(group, [&](unsigned l) {
        if (!((ex >> l) & 1)) {
          w.pc[l] += 16;
          return;
        }
        const uint64_t target = target_of(l);
        if (const auto b = m_.builtins.find(target); b != m_.builtins.end()) {
          handled = true;
          return;   // run once for the lanes below
        }
        w.pc[l] = target;
      });
      if (handled) {
        // A call into a function VirtualGPU provides: run it for the calling
        // lanes, then carry on after the call.
        const unsigned l0 = static_cast<unsigned>(std::countr_zero(ex));
        builtin_call(blk, w, ins, ex, m_.builtins.at(target_of(l0)));
        each_lane(ex, [&](unsigned l) { w.pc[l] += 16; });
      }
      return true;
    }
    case Op::RET:
      // The return address is a register pair: a section-relative offset
      // (MOV R20, 0xd0 before a CALL.REL inside one section), or an absolute
      // code address a relocation wrote (a -G build, where every function
      // has its own section and the caller passes its own address plus the
      // return point's offset).
      ex = with_condition(ex);
      each_lane(group, [&](unsigned l) {
        if (!((ex >> l) & 1)) {
          w.pc[l] += 16;
          return;
        }
        const unsigned r = ins.src[0].reg;
        const uint32_t lo = w.reg(r, l), hi = r + 1 < w.nregs ? w.reg(r + 1, l) : 0;
        w.pc[l] = hi == static_cast<uint32_t>(kCodeBase >> 32) ? (uint64_t{hi} << 32 | lo) : base_of(l) + lo;
      });
      return true;
    case Op::EXIT: {
      const Mask go = with_condition(ex);   // EXIT Pn: the lanes where both hold
      each_lane(group, [&](unsigned l) {
        if ((go >> l) & 1) {
          if (((w.alive & ~w.exited) >> l) & 1) --blk.live;
          w.exited |= Mask{1} << l;
        } else {
          w.pc[l] += 16;
        }
      });
      // Lanes that exit no longer hold anything up.
      for (unsigned x = 0; x < 16; ++x) release_bsync(x);
      release_warpsync(w);
      for (unsigned id = 0; id < 16; ++id)
        if (blk.bars()[id].arrived) release_bar(id);
      cluster_barrier_check(blk);
      return true;
    }
    case Op::UCGABAR: {   // barrier.cluster: UCGABAR_ARV arrives, UCGABAR_WAIT waits for the phase
      Cluster& cl = *blk.cluster;
      if (ins.f[0] == 0) {
        each_lane(ex, [&](unsigned l) { w.rare().cga_target[l] = cl.phase + 1; });
        w.cga_arrived |= ex;
        cluster_barrier_check(blk);
        return false;
      }
      each_lane(group, [&](unsigned l) {
        if ((ex >> l & 1) && cl.phase < w.rare().cga_target[l]) {
          w.waiting |= Mask{1} << l;
          w.wait_kind[l] = Wait::Cluster;
        } else {
          w.pc[l] += 16;
        }
      });
      return true;
    }
    case Op::BSSY:
      // The lanes join the barrier. Sibling paths of one divergent branch
      // can each set up the same Bx for their own reconvergence point (a
      // -G build's switch over function pointers, every case with its own
      // BSSY B6 around its call); run interleaved, an overwrite let the
      // last one's lanes alone count, and the others' BSYNC then waited
      // for lanes that had already left. They converge together instead,
      // and BSYNC takes the lanes it releases back out.
      w.b[ins.dst[0].reg] |= ex;
      w.bssy_stamp[ins.dst[0].reg & 15] = ++blk.bssy_clock;
      return false;
    case Op::BREAK:   // BREAK Pn, Bx: the lanes where both hold leave Bx
      w.b[ins.src.back().reg] &= ~with_condition(ex);
      release_bsync(ins.src.back().reg);
      return false;
    case Op::BSYNC: {
      const unsigned x = ins.src[0].reg;
      each_lane(group, [&](unsigned l) {
        if ((ex >> l) & 1) {
          w.waiting |= Mask{1} << l;
          w.wait_kind[l] = Wait::BSync;
          w.wait_arg[l] = x;
        } else {
          w.pc[l] += 16;
        }
      });
      release_bsync(x);
      return true;
    }
    case Op::WARPSYNC: {
      each_lane(group, [&](unsigned l) {
        if ((ex >> l) & 1) {
          w.waiting |= Mask{1} << l;
          w.wait_kind[l] = Wait::WarpSync;
          // The mask: .ALL, or the first value operand (after a
          // predicate, before a .COLLECTIVE target).
          const Operand* m = nullptr;
          for (const Operand& o : ins.src)
            if (!m && (o.kind == Kind::Reg || o.kind == Kind::UReg || o.kind == Kind::Imm || o.kind == Kind::CBank))
              m = &o;
          w.wait_arg[l] = ins.f[0] || !m ? ~Mask{0} : read32(w, *m, l);
          // A thread its own mask leaves out may not run it: an RTX 3060 ends
          // the kernel with "an illegal instruction was encountered" (715), as
          // PTX's *.sync instructions require the thread in the mask.
          if (!((w.wait_arg[l] >> l) & 1u))
            throw Error(Err::IllegalInstruction, "SASS kernel " + k_.name + ": WARPSYNC run by lane " + std::to_string(l) +
                                                     ", which its mask " + std::to_string(w.wait_arg[l]) + " leaves out");
        } else {
          w.pc[l] += 16;
        }
      });
      release_warpsync(w);
      return true;
    }
    case Op::BAR: {
      if (ins.mnemonic == "B2R") {
        each_lane(ex, [&](unsigned l) {
          write32(w, ins.dst[0], l, w.b2r);
          set_pred(w, ins.dst[1], l, w.b2r_pred);
        });
        return false;
      }
      const unsigned mode = ins.f[0];
      // A barrier or a count in a register is the executing lanes' (the first one's: they all hold the same, as the PTX says): a count in
      // the register at src[1] (f[3] 1), or both in src[0]'s register (f[3] 2), the barrier in its low four bits and the count in bits 16-27 (ptxas fills it
      // with `(count & 0xfff0000) | id`).
      if (!ex && (ins.f[3] || ins.src[0].kind != Kind::Imm)) {   // (a guarded-off BAR with a register names no barrier: it does nothing)
        each_lane(group, [&](unsigned l) { w.pc[l] += 16; });
        return true;
      }
      const unsigned rl = ex ? static_cast<unsigned>(std::countr_zero(ex)) : 0;
      const uint32_t reg0 = ins.src[0].kind == Kind::Imm ? 0 : read32(w, ins.src[0], rl);
      const unsigned id = ins.src[0].kind == Kind::Imm ? static_cast<unsigned>(ins.src[0].imm) : reg0 & 15;
      const uint32_t count = ins.f[3] == 1 ? read32(w, ins.src[1], rl) : ins.f[3] == 2 ? (reg0 >> 16) & 0xfff : ins.f[2];
      Block::Barrier& b = blk.bar(id);
      b.mode = mode;
      b.red = ins.f[1];
      // A thread count (bar.sync 7, 256): only the warps that arrive take part,
      // and the barrier completes at that many threads -- not at every live
      // thread of the block, which held CUTLASS's consumer warpgroups at their
      // own barrier while its producer warps waited on them. As the PTX engine
      // counts it, from the ISA: a warp's arrival is all of its threads.
      if (count) {
        if (count % 32)
          throw Error(Err::InvalidValue, "a barrier's thread count must be a non-zero multiple of the warp size (32); got " +
                                             std::to_string(count));
        b.expected = count;
        if (ex) b.arrived += 32;
      }
      each_lane(ex, [&](unsigned l) {
        if (!count) ++b.arrived;
        if (mode == 2) {
          const bool p = pred(w, ins.src.back(), l);
          b.popc += p;
          b.and_ = b.and_ && p;
          b.or_ = b.or_ || p;
        }
      });
      if (mode == 1) {   // ARV: arrive without waiting
        each_lane(group, [&](unsigned l) { w.pc[l] += 16; });
        release_bar(id);
        return true;
      }
      each_lane(group, [&](unsigned l) {
        if ((ex >> l) & 1) {
          w.waiting |= Mask{1} << l;
          w.wait_kind[l] = Wait::Bar;
          w.wait_arg[l] = id;
        } else {
          w.pc[l] += 16;
        }
      });
      release_bar(id);
      return true;
    }
    default:
      fault(w, ins, 0, std::string("SASS: ") + op_name(ins.op) + " is not implemented yet", Err::UnsupportedPtx);
  }
}

// ---- functions VirtualGPU provides ------------------------------------------------

void Runner::builtin_call(Block& blk, Warp& w, const Instr& ins, Mask ex, const std::string& name) {
  // The CUDA ABI: arguments in R4, R5, R6, R7...; a result in R4 (and R5).
  if (device_runtime_call(blk, w, ins, ex, name)) return;
  if (name == "vprintf") {   // R4:R5 the format, R6:R7 the argument buffer
    each_lane(ex, [&](unsigned l) {
      const uint64_t fmt = w.reg(4, l) | (static_cast<uint64_t>(w.reg(5, l)) << 32);
      const uint64_t args = w.reg(6, l) | (static_cast<uint64_t>(w.reg(7, l)) << 32);
      const auto cstring = [&](uint64_t a) {
        std::string str;
        for (;; ++a) {
          uint64_t off;
          const Space sp = classify(a, &off);
          char c;
          mem_read(blk, w, l, sp, off, &c, 1);
          if (!c) break;
          str += c;
        }
        return str;
      };
      uint64_t cursor = 0;
      const auto fetch = [&](uint32_t size) -> uint64_t {
        cursor = (cursor + size - 1) / size * size;   // natural alignment in the buffer
        if (args == 0)
          throw Error(Err::InvalidValue, "printf format consumes arguments but no argument buffer was passed");
        uint64_t off, v = 0;
        const Space sp = classify(args + cursor, &off);
        mem_read(blk, w, l, sp, off, &v, size);
        cursor += size;
        return v;
      };
      const std::string out = exec::format_device_printf(
          cstring(fmt), fetch, cstring, [](Err e, const char* why) { throw Error(e, why); });
      exec::emit_device_printf(out);
      w.reg(4, l) = static_cast<uint32_t>(out.size());
    });
    return;
  }
  // The device runtime's per-thread error, through the two driver entry
  // points its library (linked in by -rdc builds) is built on, as the PTX
  // engine's exec_device_get_last_error: GetLastError reads it without
  // clearing it, SetLastError writes it.
  if (name == "__cuda_syscall_cnpv2GetLastError") {
    each_lane(ex, [&](unsigned l) { w.reg(4, l) = w.rare().device_error[l]; });
    return;
  }
  if (name == "__cuda_syscall_cnpv2SetLastError") {
    each_lane(ex, [&](unsigned l) {
      w.rare().device_error[l] = w.reg(4, l);
      w.reg(4, l) = 0;
    });
    return;
  }
  // cp.async.bulk into shared memory, global to shared::cluster, on sm_120 (a card with no multicast hardware, and no way to name another CTA's
  // memory the instruction does): ptxas calls a driver syscall in place of UBLKCP.MULTICAST, and a plain copy whose destination is another CTA's
  // (the call is taken when the destination address's CTA is not this one's; same-CTA copies are UBLKCP). The call's ABI, read out of the
  // sm_120 SASS of several kernels (CUDA 13.0 ptxas; a copy with and without .L2::cache_hint, constant and run-time sizes and masks):
  // R4 the destination, a shared::cluster address (the CTA's rank in bits 24-31, the offset below), R5 zero; R6:R7 the global source; R8 the byte
  // count; R9 a multicast's CTA mask (low 16 bits); R10 the destination's mbarrier, a shared::cluster address, R11 zero; R12:R13 the L2 cache hint
  // (the unicast form zeroes it without one, the multicast form leaves it), which changes no data. Each calling lane copies, as the PTX engine's
  // instruction does for every thread that executes it (ptxas wraps UBLKCP in an ELECT loop that does the same).
  if (name == "__cuda_syscall_cp_async_bulk_unicast" || name == "__cuda_syscall_cp_async_bulk_multicast") {
    const bool multicast = name == "__cuda_syscall_cp_async_bulk_multicast";
    each_lane(ex, [&](unsigned l) {
      const uint32_t dst_addr = w.reg(4, l), n = w.reg(8, l), bar_addr = w.reg(10, l);
      const uint64_t g = w.reg(6, l) | (static_cast<uint64_t>(w.reg(7, l)) << 32);
      const uint32_t mask = multicast ? w.reg(9, l) & 0xffff : 0;
      if (g % 16) throw Fault("a bulk copy's global address must be 16-byte aligned");
      if (n % 16) throw Fault("a bulk copy's size must be a multiple of 16 bytes");
      std::vector<uint8_t> data(n);
      mem_read(blk, w, l, Space::Global, g, data.data(), n);
      blk.st.global_loads += 1;
      blk.st.global_bytes_read += n;
      uint32_t off, bar_off;
      Block& to = shared_block(blk, dst_addr, &off);
      Block& bar = shared_block(blk, bar_addr, &bar_off);
      if (&bar != &to) throw Fault("a bulk copy's mbarrier must be in the block its data goes to");
      if (off % 16) throw Fault("a bulk copy's shared address must be 16-byte aligned");
      const auto deliver = [&](Block& dest) {
        if (off + n > dest.shared.size())
          throw Fault("a bulk copy reaches shared offset " + std::to_string(off + n) + ", past the block's " +
                      std::to_string(dest.shared.size()) + " bytes");
        std::memcpy(&dest.shared[off], data.data(), n);
        mbar_arrive(dest, bar_off, 0, -static_cast<int64_t>(n), false);
      };
      if (!multicast) {
        deliver(to);
      } else {
        // The same data at the same offset in every CTA the mask names, each completing on its own barrier at the barrier's offset.
        for (uint32_t r = 0; r < 16; ++r)
          if (mask >> r & 1) deliver(cluster_block(blk, r));
      }
    });
    return;
  }
  if (name == "cudaGraphLaunch") {
    // (graphExec, stream) from a kernel, as the PTX engine's
    // exec_device_graph_launch: the runtime that launched this kernel's graph
    // checks and queues it, and a launch from outside any graph, or of a
    // handle that is no device graph, faults as on an RTX 3060.
    each_lane(ex, [&](unsigned l) {
      const uint64_t g = w.reg(4, l) | (static_cast<uint64_t>(w.reg(5, l)) << 32);
      const uint64_t s = w.reg(6, l) | (static_cast<uint64_t>(w.reg(7, l)) << 32);
      int rc = -1;
      if (cfg_.graph_launcher) rc = cfg_.graph_launcher->launch(g, s);
      if (rc < 0) {
        fault(w, ins, l,
              cfg_.graph_launcher ? std::string("device-side cudaGraphLaunch of a handle that is not a graph "
                                                "instantiated for device launch")
                                  : std::string("device-side cudaGraphLaunch in a kernel that is not running in a graph"),
              Err::InvalidPointer);
        return;
      }
      w.reg(4, l) = static_cast<uint32_t>(rc);
    });
    return;
  }
  if (name == "cudaGraphSetConditional") {
    // (handle, value): sets a conditional handle's value, which the graph's
    // conditional node reads once the kernel is done -- as the PTX engine's
    // exec_graph_set_conditional does. Outside a graph, or with a handle no
    // graph made, an RTX 3060 faults with an illegal address; racing calls
    // are undefined, and here the last lane to run wins.
    each_lane(ex, [&](unsigned l) {
      const uint64_t h = w.reg(4, l) | (static_cast<uint64_t>(w.reg(5, l)) << 32);
      if (exec::GraphConditionals* table = cfg_.conditionals) {
        std::lock_guard<std::mutex> guard(table->mu);
        if (const auto it = table->values.find(h); it != table->values.end()) {
          it->second = w.reg(6, l);
          return;
        }
      }
      fault(w, ins, l,
            cfg_.conditionals ? "cudaGraphSetConditional with a handle no graph created (" + std::to_string(h) + ")"
                              : std::string("cudaGraphSetConditional in a kernel that is not running in a graph"),
            Err::InvalidPointer);
    });
    return;
  }
  if (name == "malloc" || name == "free") {
    // The device's heap, shared with the PTX engine (MemoryManager::
    // heap_alloc): each thread allocates on its own, and out of heap is null.
    each_lane(ex, [&](unsigned l) {
      const uint64_t arg = w.reg(4, l) | (static_cast<uint64_t>(w.reg(5, l)) << 32);
      if (name == "malloc") {
        const uint64_t p = mem_.heap_alloc(arg, cfg_.device_heap_bytes);
        w.reg(4, l) = static_cast<uint32_t>(p);
        w.reg(5, l) = static_cast<uint32_t>(p >> 32);
      } else if (arg && !mem_.heap_free(arg)) {   // free(nullptr) is a no-op
        fault(w, ins, l, "device free() of a pointer the device heap did not allocate, or already freed",
              Err::InvalidFree);
      }
    });
    return;
  }
  if (name == "__assertfail") {
    const unsigned l = static_cast<unsigned>(std::countr_zero(ex));
    const uint64_t msg = w.reg(4, l) | (static_cast<uint64_t>(w.reg(5, l)) << 32);
    std::string text;
    for (uint64_t a = msg; msg; ++a) {
      uint64_t off;
      const Space sp = classify(a, &off);
      char c;
      mem_read(blk, w, l, sp, off, &c, 1);
      if (!c) break;
      text += c;
    }
    throw Error(Err::DeviceAssert, "device-side assertion failed: " + text);
  }
  fault(w, ins, static_cast<unsigned>(std::countr_zero(ex)),
        "call to " + name + ", which the module does not define and VirtualGPU does not provide",
        Err::UnsupportedPtx);
}

const size_t* Runner::kernel_at(uint64_t code_addr) {
  std::call_once(kernel_by_code_once_, [&] {
    for (size_t i = 0; i < m_.cubin.kernels.size(); ++i)
      if (const auto c = m_.code_index.find(m_.cubin.kernels[i].text_section); c != m_.code_index.end())
        kernel_by_code_[m_.code[c->second].base] = i;
  });
  const auto it = kernel_by_code_.find(code_addr);
  return it == kernel_by_code_.end() ? nullptr : &it->second;
}

// The PTX engine's kernel record for a kernel of this module (a fat binary
// carries the PTX beside the SASS, and the runtime loads both as one kernel),
// which is where the host-visible numbers -- registers, occupancy -- come
// from. Null when there is none.
const exec::KernelRef* Runner::ptx_kernel(size_t idx) {
  const auto it = ptx_refs_.find(idx);
  if (it != ptx_refs_.end()) return it->second;
  const exec::KernelRef* found = nullptr;
  if (cfg_.kernels)
    for (const auto& [va, ref] : *cfg_.kernels)
      if (ref.fn && ref.fn->sass.get() == &m_ && ref.fn->name == m_.cubin.kernels[idx].name) {
        found = &ref;
        break;
      }
  return ptx_refs_[idx] = found;
}

namespace {
// Where the CUDA ABI puts a call's arguments, as ptxas writes them at every
// call of the device runtime's entry points (read from the SASS CUDA 13.0's
// and 12.0's ptxas writes for sm_75 to sm_120, which agree). The first twelve
// words of arguments go in R4 to R15, each argument at the lowest free word
// that fits and suits its alignment -- a small one fills the hole an aligned
// one left (cudaOccupancy...WithFlags' flags sit in R9, between blockSize in R8
// and the size_t in R10:R11) -- and an argument that fits nowhere in them is
// on the stack, at R1 plus an offset that grows with each such argument
// (cudaMemcpy2DAsync's kind at 0 and its stream at 8; cudaMemset3DAsync's
// cudaExtent, 24 bytes that do not fit after its 32-byte cudaPitchedPtr in
// R4 to R11 and the int in R12, at 0, with its stream still in R14:R15).
struct ArgSpec {
  uint32_t size, align;
};
struct ArgAt {
  int reg = -1;          // the first register, or -1 for the stack
  uint32_t stack = 0;    // the offset from R1 when on the stack
};
using Layout = std::array<ArgAt, 8>;

Layout abi_layout(std::initializer_list<ArgSpec> sig) {
  Layout out{};
  bool used[12] = {};
  uint32_t stack = 0;
  size_t i = 0;
  for (const ArgSpec& a : sig) {
    const unsigned words = (a.size + 3) / 4, align = std::max(1u, a.align / 4);
    int at = -1;
    for (unsigned s = 0; s + words <= 12 && at < 0; s += align) {
      bool free_run = true;
      for (unsigned k = 0; k < words; ++k) free_run = free_run && !used[s + k];
      if (free_run) at = static_cast<int>(s);
    }
    if (at >= 0) {
      for (unsigned k = 0; k < words; ++k) used[at + k] = true;
      out[i].reg = 4 + at;
    } else {
      stack = (stack + a.align - 1) / a.align * a.align;
      out[i].stack = stack;
      stack += a.size;
    }
    ++i;
  }
  return out;
}

constexpr ArgSpec kP{8, 8}, kI{4, 4}, kD3{12, 4}, kPitched{32, 8}, kExtent{24, 8};
}  // namespace

// The device runtime's public entry points (module.cpp's builtins; the list
// is vgpu/exec/devrt.hpp's), with the arguments where the CUDA ABI puts them
// (abi_layout) and a result in R4 -- a pointer in R4:R5. The same behaviour as
// the PTX engine's (src/exec/interpreter.cpp, exec_devrt), which is where the
// reasons are: what each call returns for what it is given was measured on an
// RTX 3060, CUDA 13.0 and 12.0 (nvidia/docs/sass.md). False for any other
// name.
bool Runner::device_runtime_call(Block& blk, Warp& w, const Instr& ins, Mask ex, const std::string& name) {
  namespace devrt = exec::devrt;
  using devrt::Fn;
  const Fn f = devrt::lookup(name);
  if (f == Fn::None) return false;

  const auto ret = [&](unsigned l, uint32_t err) {   // a cudaError_t, kept when it is an error
    w.reg(4, l) = err;
    if (err) w.rare().device_error[l] = err;
  };
  const auto ret_ptr = [&](unsigned l, uint64_t p) {
    w.reg(4, l) = static_cast<uint32_t>(p);
    w.reg(5, l) = static_cast<uint32_t>(p >> 32);
  };
  const auto store = [&](unsigned l, uint64_t addr, uint64_t v, uint32_t n) {
    // Usually a local variable's address (int d; cudaGetDevice(&d)): a
    // generic store.
    uint64_t off;
    const Space sp = classify(addr, &off);
    mem_write(blk, w, l, sp, off, &v, n);
  };
  const auto fetch = [&](unsigned l, uint64_t addr, uint32_t n) -> uint64_t {
    uint64_t off, v = 0;
    const Space sp = classify(addr, &off);
    mem_read(blk, w, l, sp, off, &v, n);
    return v;
  };
  const auto where = [&](unsigned l, const std::string& why, Err e) { fault(w, ins, l, why, e); };
  // An argument's value: `n` bytes (4 or 8) of argument `i`, `off` bytes in.
  const auto arg = [&](const Layout& L, unsigned i, unsigned off, unsigned n, unsigned l) -> uint64_t {
    if (L[i].reg >= 0) {
      const unsigned r = static_cast<unsigned>(L[i].reg) + off / 4;
      return n == 8 ? w.reg(r, l) | (static_cast<uint64_t>(w.reg(r + 1, l)) << 32) : w.reg(r, l);
    }
    uint64_t v = 0;
    mem_read(blk, w, l, Space::Local, uint64_t{w.reg(1, l)} + L[i].stack + off, &v, n);
    return v;
  };
  const bool launches = f == Fn::GetParameterBufferV2 || f == Fn::GetParameterBuffer || f == Fn::LaunchDeviceV2 ||
                        f == Fn::LaunchDevice || f == Fn::MemcpyAsync || f == Fn::Memcpy2DAsync ||
                        f == Fn::Memcpy3DAsync || f == Fn::MemsetAsync || f == Fn::Memset2DAsync ||
                        f == Fn::Memset3DAsync || f == Fn::DeviceSynchronize;
  if (launches && !dl_)
    fault(w, ins, static_cast<unsigned>(std::countr_zero(ex)), "a device-side launch outside a launch that can run it",
          Err::Unsupported);
  const uint64_t block_linear = (uint64_t{blk.ctaid[2]} * cfg_.grid[1] + blk.ctaid[1]) * cfg_.grid[0] + blk.ctaid[0];

  const auto kernel_idx = [&](unsigned l, uint64_t addr) -> size_t {
    const size_t* k = kernel_at(addr);
    if (!k) {
      char b[24];
      std::snprintf(b, sizeof b, "%llx", static_cast<unsigned long long>(addr));
      where(l, std::string("a device-side call names 0x") + b + ", which is not a kernel of this module",
            Err::InvalidValue);
    }
    return *k;
  };
  const auto pending_limit = [&]() -> int64_t {
    devrt::Tree& t = *dl_->tree;
    if (t.limit < 0) {
      uint64_t v = static_cast<uint64_t>(devrt::kDefaultPendingLaunches);
      if (cfg_.devrt && cfg_.devrt->limit(cfg_.device_ordinal, devrt::kLimitDevRuntimePendingLaunchCount, &v) != 0)
        v = static_cast<uint64_t>(devrt::kDefaultPendingLaunches);
      t.limit = static_cast<int64_t>(std::min<uint64_t>(v, uint64_t{1} << 40));
    }
    return t.limit;
  };
  const auto new_buffer = [&](Child c) -> uint64_t {
    c.buffer = mem_.alloc(std::max<uint64_t>(c.size, 16));
    std::lock_guard<std::mutex> guard(dl_->mu);
    dl_->mem = &mem_;
    dl_->by_buffer.emplace(c.buffer, c);
    return c.buffer;
  };
  // A handed-out buffer, taken back as a launch consumes it: its
  // description and the parameter bytes in it now.
  const auto take_buffer = [&](uint64_t buffer, Child* out) -> bool {
    {
      std::lock_guard<std::mutex> guard(dl_->mu);
      const auto it = dl_->by_buffer.find(buffer);
      if (it == dl_->by_buffer.end()) return false;
      *out = std::move(it->second);
      dl_->by_buffer.erase(it);
    }
    if (out->size) {
      out->params.resize(out->size);
      mem_.read(out->buffer, out->params.data(), out->size);
    }
    mem_.free(out->buffer);
    out->buffer = 0;
    return true;
  };
  // Queues a launch or a copy of this block; the cudaError_t the call gives.
  const auto issue = [&](Child c, uint64_t stream, bool memory_op) -> uint32_t {
    const devrt::StreamKind kind = devrt::stream_kind(stream);
    if (kind == devrt::StreamKind::Invalid) return memory_op ? devrt::kUnknown : devrt::kInvalidValue;
    if (!memory_op) {
      const CubinKernel& k = m_.cubin.kernels[c.kernel];
      if (!devrt::config_ok(c.grid, c.block, k.shared_bytes + c.shared, profile_, k.max_threads, {0, 0, 0}))
        return devrt::kInvalidConfiguration;
    }
    c.tail = kind == devrt::StreamKind::Tail;
    ChildRunner runner{m_, cfg_, mem_, profile_, &dl_->extra};
    int err = devrt::kSuccess;
    devrt::enqueue(*dl_, mem_, runner, std::move(c), block_linear, pending_limit(), &err);
    return static_cast<uint32_t>(err);
  };
  // A device pointer for a copy or a fill: shared and local addresses are
  // this thread's and this block's, not memory the device runtime moves.
  const auto device_addr = [&](unsigned l, uint64_t addr) -> uint64_t {
    uint64_t off;
    if (classify(addr, &off) != Space::Global)
      where(l, "a device-side copy or fill of shared or local memory; the device runtime moves global memory",
            Err::Unsupported);
    return addr;
  };
  const auto copy_kind_ok = [](uint32_t kind) { return kind == 3 || kind == 4; };   // device to device, default

  switch (f) {
    case Fn::GetParameterBufferV2: {   // (func, gridDim, blockDim, sharedMem): a buffer for the child's parameters
      static const Layout L = abi_layout({kP, kD3, kD3, kI});
      each_lane(ex, [&](unsigned l) {
        Child c;
        c.kernel = kernel_idx(l, arg(L, 0, 0, 8, l));
        c.has_kernel = true;
        for (unsigned i = 0; i < 3; ++i) {
          c.grid[i] = static_cast<uint32_t>(arg(L, 1, 4 * i, 4, l));
          c.block[i] = static_cast<uint32_t>(arg(L, 2, 4 * i, 4, l));
        }
        c.shared = static_cast<uint32_t>(arg(L, 3, 0, 4, l));
        c.size = param_bytes(m_.cubin.kernels[c.kernel]);
        ret_ptr(l, new_buffer(std::move(c)));
      });
      return true;
    }
    case Fn::GetParameterBuffer: {   // (alignment, size): any size, as the card hands out
      static const Layout L = abi_layout({kP, kP});
      each_lane(ex, [&](unsigned l) {
        const uint64_t size = arg(L, 1, 0, 8, l);
        if (size > (uint64_t{1} << 26)) return ret_ptr(l, 0);
        Child c;
        c.size = static_cast<uint32_t>(size);
        ret_ptr(l, new_buffer(std::move(c)));
      });
      return true;
    }
    case Fn::LaunchDeviceV2: {   // (parameterBuffer, stream): the child is queued
      static const Layout L = abi_layout({kP, kP});
      each_lane(ex, [&](unsigned l) {
        Child c;
        if (!take_buffer(arg(L, 0, 0, 8, l), &c) || !c.has_kernel) return ret(l, devrt::kInvalidValue);
        ret(l, issue(std::move(c), arg(L, 1, 0, 8, l), false));
      });
      return true;
    }
    case Fn::LaunchDevice: {   // (func, parameterBuffer, gridDim, blockDim, sharedMem, stream)
      static const Layout L = abi_layout({kP, kP, kD3, kD3, kI, kP});
      each_lane(ex, [&](unsigned l) {
        Child c;
        c.kernel = kernel_idx(l, arg(L, 0, 0, 8, l));
        c.has_kernel = true;
        for (unsigned i = 0; i < 3; ++i) {
          c.grid[i] = static_cast<uint32_t>(arg(L, 2, 4 * i, 4, l));
          c.block[i] = static_cast<uint32_t>(arg(L, 3, 4 * i, 4, l));
        }
        c.shared = static_cast<uint32_t>(arg(L, 4, 0, 4, l));
        if (const uint64_t b = arg(L, 1, 0, 8, l)) {   // a null buffer is allowed: no parameters
          Child held;
          if (!take_buffer(b, &held)) return ret(l, devrt::kInvalidValue);
          c.params = std::move(held.params);
        }
        c.params.resize(param_bytes(m_.cubin.kernels[c.kernel]), 0);
        ret(l, issue(std::move(c), arg(L, 5, 0, 8, l), false));
      });
      return true;
    }
    case Fn::GetLastError:
    case Fn::PeekAtLastError:
      each_lane(ex, [&](unsigned l) {
        w.reg(4, l) = w.rare().device_error[l];
        if (f == Fn::GetLastError) w.rare().device_error[l] = 0;
      });
      return true;
    case Fn::GetDevice:
    case Fn::GetDeviceCount:
    case Fn::RuntimeGetVersion: {   // (int*): the answer the host gets (the device runtime's own version is 6000)
      static const Layout L = abi_layout({kP});
      const int v = f == Fn::GetDevice ? cfg_.device_ordinal : f == Fn::GetDeviceCount ? cfg_.device_count : 6000;
      each_lane(ex, [&](unsigned l) {
        const uint64_t p = arg(L, 0, 0, 8, l);
        if (!p) return ret(l, devrt::kInvalidValue);
        store(l, p, static_cast<uint32_t>(v), 4);
        ret(l, devrt::kSuccess);
      });
      return true;
    }
    case Fn::StreamCreateWithFlags:
    case Fn::EventCreateWithFlags: {   // (handle*, flags)
      static const Layout L = abi_layout({kP, kI});
      const bool stream = f == Fn::StreamCreateWithFlags;
      each_lane(ex, [&](unsigned l) {
        const uint64_t p = arg(L, 0, 0, 8, l);
        const uint32_t flags = static_cast<uint32_t>(arg(L, 1, 0, 4, l));
        if (!p || !(stream ? devrt::stream_flags_ok(flags) : devrt::event_flags_ok(flags)))
          return ret(l, devrt::kInvalidValue);
        store(l, p, stream ? devrt::new_stream() : devrt::new_event(), 8);
        ret(l, devrt::kSuccess);
      });
      return true;
    }
    case Fn::StreamDestroy:   // (stream): only a created stream, and again is no error
    case Fn::EventDestroy: {
      static const Layout L = abi_layout({kP});
      each_lane(ex, [&](unsigned l) {
        const uint64_t h = arg(L, 0, 0, 8, l);
        const bool ok = f == Fn::StreamDestroy ? devrt::stream_kind(h) == devrt::StreamKind::Named
                                               : devrt::valid_event(h);
        ret(l, ok ? devrt::kSuccess : devrt::kInvalidValue);
      });
      return true;
    }
    case Fn::EventRecord:
    case Fn::EventRecordWithFlags: {   // (event, stream[, flags])
      static const Layout L = abi_layout({kP, kP, kI});
      each_lane(ex, [&](unsigned l) {
        const bool ok = devrt::valid_event(arg(L, 0, 0, 8, l)) &&
                        devrt::stream_kind(arg(L, 1, 0, 8, l)) != devrt::StreamKind::Invalid;
        ret(l, ok ? devrt::kSuccess : devrt::kInvalidValue);
      });
      return true;
    }
    case Fn::StreamWaitEvent: {   // (stream, event, flags)
      static const Layout L = abi_layout({kP, kP, kI});
      each_lane(ex, [&](unsigned l) {
        const bool ok = devrt::stream_kind(arg(L, 0, 0, 8, l)) != devrt::StreamKind::Invalid &&
                        devrt::valid_event(arg(L, 1, 0, 8, l));
        ret(l, ok ? devrt::kSuccess : devrt::kInvalidValue);
      });
      return true;
    }
    case Fn::Malloc: {   // (void** p, size): the device heap, as malloc; *p is left alone on failure
      static const Layout L = abi_layout({kP, kP});
      each_lane(ex, [&](unsigned l) {
        const uint64_t p = arg(L, 0, 0, 8, l), size = arg(L, 1, 0, 8, l);
        if (!p || !size) return ret(l, devrt::kInvalidValue);
        const uint64_t a = mem_.heap_alloc(size, cfg_.device_heap_bytes);
        if (!a) return ret(l, devrt::kMemoryAllocation);
        store(l, p, a, 8);
        ret(l, devrt::kSuccess);
      });
      return true;
    }
    case Fn::Free: {   // (ptr): a heap block goes back; any other address the card lets be (a local, a global
                       // variable); an unmapped one faults
      static const Layout L = abi_layout({kP});
      each_lane(ex, [&](unsigned l) {
        const uint64_t a = arg(L, 0, 0, 8, l);
        uint64_t off;
        ret(l, devrt::kSuccess);
        if (!a || classify(a, &off) != Space::Global || mem_.heap_free(a)) return;
        uint64_t base = 0, size = 0;
        if (!mem_.find_allocation(a, &base, &size))
          where(l, "device cudaFree of a pointer that is neither live device memory nor a block of the device heap "
                   "(freed twice, or never allocated)",
                Err::InvalidFree);
      });
      return true;
    }
    case Fn::MemcpyAsync: {   // (dst, src, count, kind, stream): device to device only
      static const Layout L = abi_layout({kP, kP, kP, kI, kP});
      each_lane(ex, [&](unsigned l) {
        const uint64_t dst = arg(L, 0, 0, 8, l), src = arg(L, 1, 0, 8, l), n = arg(L, 2, 0, 8, l);
        if (!copy_kind_ok(static_cast<uint32_t>(arg(L, 3, 0, 4, l)))) return ret(l, devrt::kInvalidMemcpyDirection);
        if (n && (!dst || !src)) return ret(l, devrt::kInvalidValue);
        Child c;
        auto op = std::make_shared<devrt::MemOp>();
        if (n) {
          op->dst = device_addr(l, dst);
          op->src = device_addr(l, src);
        }
        op->width = n;
        c.op = std::move(op);
        ret(l, issue(std::move(c), arg(L, 4, 0, 8, l), true));
      });
      return true;
    }
    case Fn::Memcpy2DAsync: {   // (dst, dpitch, src, spitch, width, height, kind, stream)
      static const Layout L = abi_layout({kP, kP, kP, kP, kP, kP, kI, kP});
      each_lane(ex, [&](unsigned l) {
        const uint64_t dst = arg(L, 0, 0, 8, l), dp = arg(L, 1, 0, 8, l), src = arg(L, 2, 0, 8, l),
                       sp = arg(L, 3, 0, 8, l), wd = arg(L, 4, 0, 8, l), ht = arg(L, 5, 0, 8, l);
        if (!copy_kind_ok(static_cast<uint32_t>(arg(L, 6, 0, 4, l)))) return ret(l, devrt::kInvalidMemcpyDirection);
        if (wd > dp || wd > sp) return ret(l, devrt::kInvalidPitchValue);
        if (wd && ht && (!dst || !src)) return ret(l, devrt::kInvalidValue);
        Child c;
        auto op = std::make_shared<devrt::MemOp>();
        if (wd && ht) {
          op->dst = device_addr(l, dst);
          op->src = device_addr(l, src);
        }
        op->dpitch = dp;
        op->spitch = sp;
        op->width = wd;
        op->height = ht;
        c.op = std::move(op);
        ret(l, issue(std::move(c), arg(L, 7, 0, 8, l), true));
      });
      return true;
    }
    case Fn::Memcpy3DAsync: {   // (const cudaMemcpy3DParms*, stream)
      static const Layout L = abi_layout({kP, kP});
      each_lane(ex, [&](unsigned l) {
        const uint64_t pa = arg(L, 0, 0, 8, l);
        if (!pa) return ret(l, devrt::kInvalidValue);
        // cudaMemcpy3DParms: srcArray 0, srcPos 8, srcPtr 32 (ptr, pitch, xsize, ysize), dstArray 64, dstPos 72,
        // dstPtr 96, extent 128, kind 152.
        const auto q = [&](uint64_t off) { return fetch(l, pa + off, 8); };
        if (q(0) || q(64)) return ret(l, devrt::kInvalidValue);   // arrays: not through the device runtime
        if (!copy_kind_ok(static_cast<uint32_t>(fetch(l, pa + 152, 4)))) return ret(l, devrt::kInvalidMemcpyDirection);
        const uint64_t sx = q(8), sy = q(16), sz = q(24), sptr = q(32), spitch = q(40), sys = q(56);
        const uint64_t dx = q(72), dy = q(80), dz = q(88), dptr = q(96), dpitch = q(104), dys = q(120);
        const uint64_t wd = q(128), ht = q(136), dep = q(144);
        if (wd > spitch || wd > dpitch) return ret(l, devrt::kInvalidPitchValue);
        if (wd && ht && dep && (!sptr || !dptr)) return ret(l, devrt::kInvalidValue);
        Child c;
        auto op = std::make_shared<devrt::MemOp>();
        if (wd && ht && dep) {
          op->src = device_addr(l, sptr) + sx + sy * spitch + sz * spitch * sys;
          op->dst = device_addr(l, dptr) + dx + dy * dpitch + dz * dpitch * dys;
        }
        op->spitch = spitch;
        op->dpitch = dpitch;
        op->sslice = spitch * sys;
        op->dslice = dpitch * dys;
        op->width = wd;
        op->height = ht;
        op->depth = dep;
        c.op = std::move(op);
        ret(l, issue(std::move(c), arg(L, 1, 0, 8, l), true));
      });
      return true;
    }
    case Fn::MemsetAsync:
    case Fn::Memset2DAsync:
    case Fn::Memset3DAsync: {
      // (ptr, value, count, stream) | (ptr, pitch, value, width, height, stream) |
      // (cudaPitchedPtr, value, cudaExtent, stream). The card's own fill ignores the value and writes zeros (RTX
      // 3060, driver 596.36: 0x5a, 0xff, 1 and -1 all gave 0); the documented fill is done here.
      static const Layout L1 = abi_layout({kP, kI, kP, kP});
      static const Layout L2 = abi_layout({kP, kP, kI, kP, kP, kP});
      static const Layout L3 = abi_layout({kPitched, kI, kExtent, kP});
      each_lane(ex, [&](unsigned l) {
        uint64_t ptr, pitch = 0, wd, ht = 1, dep = 1, ysize = 1, stream;
        uint32_t value;
        if (f == Fn::MemsetAsync) {
          ptr = arg(L1, 0, 0, 8, l);
          value = static_cast<uint32_t>(arg(L1, 1, 0, 4, l));
          wd = arg(L1, 2, 0, 8, l);
          pitch = wd;
          stream = arg(L1, 3, 0, 8, l);
        } else if (f == Fn::Memset2DAsync) {
          ptr = arg(L2, 0, 0, 8, l);
          pitch = arg(L2, 1, 0, 8, l);
          value = static_cast<uint32_t>(arg(L2, 2, 0, 4, l));
          wd = arg(L2, 3, 0, 8, l);
          ht = arg(L2, 4, 0, 8, l);
          stream = arg(L2, 5, 0, 8, l);
        } else {
          ptr = arg(L3, 0, 0, 8, l);
          pitch = arg(L3, 0, 8, 8, l);
          ysize = arg(L3, 0, 24, 8, l);
          value = static_cast<uint32_t>(arg(L3, 1, 0, 4, l));
          wd = arg(L3, 2, 0, 8, l);
          ht = arg(L3, 2, 8, 8, l);
          dep = arg(L3, 2, 16, 8, l);
          stream = arg(L3, 3, 0, 8, l);
        }
        if (f != Fn::MemsetAsync && wd > pitch) return ret(l, devrt::kInvalidValue);
        if (wd && ht && dep && !ptr) return ret(l, devrt::kInvalidValue);
        Child c;
        auto op = std::make_shared<devrt::MemOp>();
        op->kind = devrt::MemOp::Kind::Set;
        if (wd && ht && dep) op->dst = device_addr(l, ptr);
        op->dpitch = pitch;
        op->dslice = pitch * ysize;
        op->width = wd;
        op->height = ht;
        op->depth = dep;
        op->value = static_cast<uint8_t>(value);
        c.op = std::move(op);
        ret(l, issue(std::move(c), stream, true));
      });
      return true;
    }
    case Fn::FuncGetAttributes: {   // (cudaFuncAttributes*, func): the first seven fields
      static const Layout L = abi_layout({kP, kP});
      each_lane(ex, [&](unsigned l) {
        const uint64_t p = arg(L, 0, 0, 8, l);
        if (!p) return ret(l, devrt::kInvalidValue);
        const size_t idx = kernel_idx(l, arg(L, 1, 0, 8, l));
        const exec::KernelRef* ref = ptx_kernel(idx);
        const CubinKernel& k = m_.cubin.kernels[idx];
        devrt::FuncAttrs a;
        if (ref) {
          a = devrt::func_attributes(*ref->fn, profile_, ref->arch ? ref->arch : m_.sm, ref->constant);
        } else {   // no PTX beside the SASS: what the cubin says
          a.max_threads = static_cast<int32_t>(profile_.limits.max_threads_per_block);
          a.binary = profile_.cc_major * 10 + profile_.cc_minor;
          a.ptx = m_.sm;
        }
        // A kernel with no PTX beside its SASS: its registers and frame are in
        // the cubin. (A cubin loaded on its own has a record that says so --
        // ptxas's register count, the frame, the static shared memory without the
        // reservation -- and func_attributes read it above, as the host's call
        // does.) The section of a kernel from sm_90 holds the driver's
        // reserved 1 KiB (Device::load_cubin), which the static size leaves out.
        if (!ref) {
          const uint32_t in_section = m_.sm >= 90 ? profile_.reserved_smem_per_block() : 0;
          a.regs = static_cast<int32_t>(k.regs);
          if (const CubinSection* user = m_.cubin.section(".nv.constant3")) a.constant += user->size;
          if (const CubinSection* mine = m_.cubin.section(".nv.constant2." + k.name)) a.constant += mine->size;
          a.local = std::max<uint64_t>(k.frame_size, k.min_stack);
          a.shared = k.shared_bytes >= in_section ? k.shared_bytes - in_section : k.shared_bytes;
        }
        uint8_t out[40];
        devrt::put_func_attrs(a, out);
        for (uint32_t off = 0; off < 40; off += 8) {
          uint64_t v;
          std::memcpy(&v, out + off, 8);
          store(l, p + off, v, 8);
        }
        ret(l, devrt::kSuccess);
      });
      return true;
    }
    case Fn::DeviceGetAttribute: {   // (int* value, attr, device)
      static const Layout L = abi_layout({kP, kI, kI});
      each_lane(ex, [&](unsigned l) {
        const uint64_t p = arg(L, 0, 0, 8, l);
        const int attr = static_cast<int>(arg(L, 1, 0, 4, l));
        const int dev = static_cast<int>(arg(L, 2, 0, 4, l));
        if (!p) return ret(l, devrt::kInvalidValue);
        // The device runtime answers attributes 1 to 148 but 131 as the host does, 0 with 0, and nothing else.
        if (attr == 0) {
          store(l, p, 0, 4);
          return ret(l, devrt::kSuccess);
        }
        if (attr < 0 || attr == 131 || attr >= 149) return ret(l, devrt::kInvalidValue);
        int v = 0;
        const int e = cfg_.devrt ? cfg_.devrt->attribute(dev, attr, &v) : devrt::kNotSupported;
        if (e) return ret(l, static_cast<uint32_t>(e));
        store(l, p, static_cast<uint32_t>(v), 4);
        ret(l, devrt::kSuccess);
      });
      return true;
    }
    case Fn::DeviceGetLimit: {   // (size_t*, limit)
      static const Layout L = abi_layout({kP, kI});
      each_lane(ex, [&](unsigned l) {
        const uint64_t p = arg(L, 0, 0, 8, l);
        if (!p) return ret(l, devrt::kInvalidValue);
        uint64_t v = 0;
        const int e = cfg_.devrt ? cfg_.devrt->limit(cfg_.device_ordinal, static_cast<int>(arg(L, 1, 0, 4, l)), &v)
                                 : devrt::kNotSupported;
        if (e) return ret(l, static_cast<uint32_t>(e));
        store(l, p, v, 8);
        ret(l, devrt::kSuccess);
      });
      return true;
    }
    case Fn::DeviceGetCacheConfig:
    case Fn::DeviceGetSharedMemConfig: {   // (enum*)
      static const Layout L = abi_layout({kP});
      each_lane(ex, [&](unsigned l) {
        const uint64_t p = arg(L, 0, 0, 8, l);
        if (!p) return ret(l, devrt::kInvalidValue);
        int v = 0;
        int e = devrt::kNotSupported;
        if (cfg_.devrt)
          e = f == Fn::DeviceGetCacheConfig ? cfg_.devrt->cache_config(cfg_.device_ordinal, &v)
                                            : cfg_.devrt->shared_mem_config(cfg_.device_ordinal, &v);
        if (e) return ret(l, static_cast<uint32_t>(e));
        store(l, p, static_cast<uint32_t>(v), 4);
        ret(l, devrt::kSuccess);
      });
      return true;
    }
    case Fn::OccupancyMaxActiveBlocks:
    case Fn::OccupancyMaxActiveBlocksWithFlags: {   // (int* n, func, blockSize, dynamicSmem[, flags])
      static const Layout L = abi_layout({kP, kP, kI, kP, kI});
      each_lane(ex, [&](unsigned l) {
        const uint64_t p = arg(L, 0, 0, 8, l);
        const int32_t bs = static_cast<int32_t>(arg(L, 2, 0, 4, l));
        if (!p) return ret(l, devrt::kInvalidValue);
        if (bs <= 0) {   // the card writes 0 and refuses
          store(l, p, 0, 4);
          return ret(l, devrt::kInvalidValue);
        }
        const size_t idx = kernel_idx(l, arg(L, 1, 0, 8, l));
        const exec::KernelRef* ref = ptx_kernel(idx);
        if (!ref) return ret(l, devrt::kNotSupported);
        const auto res = exec::kernel_resources(*ref->fn, profile_, static_cast<uint32_t>(bs),
                                                static_cast<uint32_t>(arg(L, 3, 0, 8, l)));
        store(l, p, res.occupancy.blocks_per_sm, 4);
        ret(l, devrt::kSuccess);
      });
      return true;
    }
    case Fn::GetErrorString:
    case Fn::GetErrorName: {   // (cudaError_t): a string in device memory
      static const Layout L = abi_layout({kI});
      each_lane(ex, [&](unsigned l) {
        const int code = static_cast<int>(arg(L, 0, 0, 4, l));
        const char* text = cfg_.devrt ? (f == Fn::GetErrorString ? cfg_.devrt->error_string(code)
                                                                  : cfg_.devrt->error_name(code))
                                      : "unrecognized error code";
        ret_ptr(l, mem_.intern_string(text));
      });
      return true;
    }
    case Fn::DeviceSynchronize: {   // CDP1's: wait for the block's launches. Gone from sm_90 on.
      if (profile_.cc_major >= 9)
        fault(w, ins, static_cast<unsigned>(std::countr_zero(ex)),
              "cudaDeviceSynchronize from device code, which NVIDIA's driver refuses to load a module for on sm_90 "
              "and later (CUDA 12 removed it; build for CDP2 and use tail launches)",
              Err::Unsupported);
      ChildRunner runner{m_, cfg_, mem_, profile_, &dl_->extra};
      devrt::drain(*dl_, mem_, runner, block_linear);
      each_lane(ex, [&](unsigned l) { ret(l, devrt::kSuccess); });
      return true;
    }
    case Fn::None:
      break;
  }
  return false;
}

// The cluster barrier completes its phase when every thread of the cluster
// that has not exited has arrived (barrier.cluster; exited threads count as
// arrived), and releases the lanes waiting for it.
void Runner::cluster_barrier_check(Block& blk) {
  Cluster& cl = *blk.cluster;
  bool any = false;
  for (Block* b : cl.blocks)
    for (const Warp& w : b->warps) {
      if ((w.alive & ~w.exited) & ~w.cga_arrived) return;
      any = any || w.cga_arrived;
    }
  if (!any) return;
  ++cl.phase;
  if (race_)
    for (Block* b : cl.blocks) ++b->race_epoch;
  if (global_races_) {
    std::vector<uint32_t> ids;
    for (const Block* b : cl.blocks) ids.push_back(linear_id(*b));
    global_races_->barrier(ids);
  }
  for (Block* b : cl.blocks)
    for (Warp& w : b->warps) {
      w.cga_arrived = 0;
      for (unsigned l = 0; l < 32; ++l)
        if ((w.waiting >> l & 1) && w.wait_kind[l] == Wait::Cluster && w.rare().cga_target[l] <= cl.phase) {
          w.waiting &= ~(Mask{1} << l);
          w.wait_kind[l] = Wait::None;
          w.pc[l] += 16;
        }
    }
}

// ---- mbarriers (SYNCS, ATOMS.ARRIVE, ARRIVES) ----------------------------------
//
// From sm_90 the mbarrier is the 64-bit word ptxas lays out for SYNCS
// (decode.cpp, dec_syncs_*): the low word holds 0x100000 - count at bits
// 1-20, the high word counts the phase's arrivals up from that value at bits
// 11-30 and holds the phase at bit 31, so the arrival completing the phase
// carries into it. Kernels do arithmetic on the words they get back
// (pending_count, test_wait's token), so the word is kept exactly; what it has
// no room for is in Block::mbar. Each lane's operation is its own atomic,
// applied in lane order.

// The barrier's shared offset from a lane's [Ra + URb + offset] (Ra at 24,
// URb at `ur_at`) or, with ra_at < 0, [URa + offset] (URa at 24). The CTA's
// rank in its cluster rides in bits 24 up.
uint32_t Runner::mbar_offset(Block& blk, Warp& w, const Instr& ins, unsigned l, bool ur_only, Block** owner) {
  const Word& word = ins.w;
  const unsigned ub = m_.sm >= 100 ? 8 : 6, urz = m_.sm >= 100 ? 255u : 63u;
  const auto ureg = [&](unsigned u) -> uint64_t { return u >= urz ? 0 : w.ur[u]; };
  uint64_t a;
  if (ur_only) {
    a = ureg(static_cast<unsigned>(word.field(24, ub)));
  } else {
    const unsigned ra = static_cast<unsigned>(word.field(24, 8));
    a = (ra == kRZ ? 0 : w.reg(ra, l)) + ureg(static_cast<unsigned>(word.field(64, ub)));
  }
  a += static_cast<uint64_t>(word.sfield(40, 24));
  uint32_t off;
  Block& b = shared_block(blk, static_cast<uint32_t>(a), &off);
  // Arrivals may be on another block's barrier (mbarrier.arrive's
  // .shared::cluster); initializing, waiting and invalidating are for a
  // block's own.
  if (!owner && &b != &blk) throw Fault("an mbarrier of another block of the cluster, used by other than an arrive");
  if (owner) *owner = &b;
  if (off % 8) throw Fault("an mbarrier must be 8-byte aligned");
  if (off + 8 > b.shared.size()) throw Fault("an mbarrier past the block's shared memory");
  return off;
}

// One thread's arrive on an sm_90 mbarrier: `arrivals` arrivals, `tx` more
// transaction bytes due (negative: completed), `drop` leaving later phases.
// Returns the word before.
uint64_t Runner::mbar_arrive(Block& blk, uint32_t off, uint32_t arrivals, int64_t tx, bool drop) {
  uint64_t old;
  std::memcpy(&old, &blk.shared[off], 8);
  Block::MbarSide& side = blk.mbar[off];
  uint32_t lo = static_cast<uint32_t>(old), hi = static_cast<uint32_t>(old >> 32);
  uint32_t reload = (lo >> 1) & 0xfffff;   // 0x100000 - the expected count
  if (drop) reload = std::min<uint32_t>(reload + arrivals, 0x100000);   // fewer from the next phase on
  uint32_t remaining = side.arrived_all ? 0 : 0x100000 - ((hi >> 11) & 0xfffff);
  remaining -= std::min(arrivals, remaining);
  side.tx += tx;
  uint32_t phase = hi >> 31, count;
  if (remaining == 0 && side.tx == 0) {
    if (race_) ++blk.race_epoch;   // a completed phase is what a waiter's acquire pairs with
    phase ^= 1;
    count = reload;
    side.arrived_all = false;
  } else {
    side.arrived_all = remaining == 0;
    count = remaining == 0 ? 0 : 0x100000 - remaining;
  }
  lo = (lo & ~(0xfffffu << 1)) | (reload << 1);
  hi = (hi & 0x7ffu) | (count << 11) | (phase << 31);
  const uint64_t now = lo | (static_cast<uint64_t>(hi) << 32);
  std::memcpy(&blk.shared[off], &now, 8);
  return old;
}

// One thread's arrive on an sm_80 mbarrier (ATOMS.ARRIVE.64): the high word
// counts arrivals up to 0x80000000, carrying into the phase at bit 31, and
// then starts again from the low word + 0x40000000 (init stores 0x40000000
// - count there, and arrive_drop raises it). Returns the word before.
uint64_t Runner::mbar_arrive80(Block& blk, uint32_t off) {
  uint64_t old;
  std::memcpy(&old, &blk.shared[off], 8);
  const uint32_t lo = static_cast<uint32_t>(old);
  uint32_t hi = static_cast<uint32_t>(old >> 32);
  const uint32_t count = (hi & 0x7fffffffu) + 1;
  if (count >= 0x80000000u && race_) ++blk.race_epoch;
  if (count >= 0x80000000u) hi = ((hi ^ 0x80000000u) & 0x80000000u) | ((lo + 0x40000000u) & 0x7fffffffu);
  else hi = (hi & 0x80000000u) | count;
  const uint64_t now = lo | (static_cast<uint64_t>(hi) << 32);
  std::memcpy(&blk.shared[off], &now, 8);
  return old;
}

void Runner::exec_syncs(Block& blk, Warp& w, const Instr& ins, Mask ex) {
  const unsigned urz = m_.sm >= 100 ? 255u : 63u;
  const auto ureg = [&](unsigned u) -> uint64_t { return u >= urz ? 0 : w.ur[u]; };
  const auto put_pair = [&](unsigned rd, unsigned l, uint64_t v) {
    if (rd == kRZ) return;
    w.reg(rd, l) = static_cast<uint32_t>(v);
    w.reg(rd + 1, l) = static_cast<uint32_t>(v >> 32);
  };
  if (ins.op == Op::ATOMS) {   // ATOMS.ARRIVE.64 Rd, [addr]: sm_80's arrive
    each_lane(ex, [&](unsigned l) { put_pair(ins.dst[0].reg, l, mbar_arrive80(blk, mbar_offset(blk, w, ins, l, false, nullptr))); });
    return;
  }
  if (ins.op == Op::ARRIVES) {   // cp.async's arrive; the copies have landed already (LDGSTS)
    each_lane(ex, [&](unsigned l) {
      const uint32_t off = mbar_offset(blk, w, ins, l, false, nullptr);
      if (ins.f[0] == 0) mbar_arrive80(blk, off);
      else if (ins.f[0] == 1) mbar_arrive(blk, off, 0, -1, false);   // .TRANSCNT: A0T1's transaction
      else mbar_arrive(blk, off, 1, 0, false);                        // .ARVCNT
    });
    return;
  }
  switch (ins.f[0]) {
    case 0: {   // EXCH.64 URd, [URa + offset], URb: mbarrier.init
      if (!ex) return;
      const unsigned d = ins.dst[0].reg, b = ins.src[1].reg;
      const uint32_t off = mbar_offset(blk, w, ins, static_cast<unsigned>(std::countr_zero(ex)), true, nullptr);
      uint64_t old;
      std::memcpy(&old, &blk.shared[off], 8);
      const uint64_t v = ureg(b) | (ureg(b + 1) << 32);
      std::memcpy(&blk.shared[off], &v, 8);
      blk.mbar.erase(off);
      if (d < urz) {
        w.ur[d] = static_cast<uint32_t>(old);
        w.ur[d + 1] = static_cast<uint32_t>(old >> 32);
      }
      return;
    }
    case 1: {   // ARRIVE: see dec_syncs_arrive for the modes
      const unsigned mode = ins.f[1];
      const bool drop = ins.f[2];
      const unsigned rb = ins.src[1].reg;
      each_lane(ex, [&](unsigned l) {
        const uint32_t b = rb == kRZ ? 0 : w.reg(rb, l);
        uint32_t arrivals = 0;
        int64_t tx = 0;
        switch (mode) {
          case 0: arrivals = 1; tx = b; break;              // arrive once, expect b bytes
          case 1: arrivals = 1; break;                      // .A1T0
          case 2: tx = 1; break;                            // .A0T1: one more due (cp.async's)
          case 3: tx = b; break;                            // .A0TR: expect b bytes
          case 4: tx = -static_cast<int64_t>(b); break;     // .A0TX: b bytes complete
          case 5: arrivals = b; break;                      // .ART0: arrive b times
          default: throw Fault("SYNCS.ARRIVE mode " + std::to_string(mode) + " is not implemented");
        }
        Block* at = nullptr;
        const uint32_t off = mbar_offset(blk, w, ins, l, false, &at);
        put_pair(ins.dst[0].reg, l, mbar_arrive(*at, off, arrivals, tx, drop));
      });
      return;
    }
    case 2: {   // PHASECHK Pd, [addr], Rb: has the phase of Rb's bit 31 completed?
      const unsigned rb = ins.src[1].reg;
      bool all = true;
      each_lane(ex, [&](unsigned l) {
        const uint32_t off = mbar_offset(blk, w, ins, l, false, nullptr);
        uint64_t v;
        std::memcpy(&v, &blk.shared[off], 8);
        const bool done = static_cast<uint32_t>(v >> 63) != ((rb == kRZ ? 0 : w.reg(rb, l)) >> 31);
        set_pred(w, ins.dst[0], l, done);
        all = all && done;
      });
      if (!all) w.yield = true;   // the arrivals it waits for are other warps'
      return;
    }
    case 3:   // CCTL.IV / .IVALL: mbarrier.inval
      if (ins.src.empty()) {
        if (ex) blk.mbar.clear();
      } else {
        each_lane(ex, [&](unsigned l) { blk.mbar.erase(mbar_offset(blk, w, ins, l, false, nullptr)); });
      }
      return;
    default:
      throw Fault("SYNCS form not implemented");
  }
}

// ---- the tensor memory accelerator (UTMALDG, UTMASTG, UTMAREDG, UBLKCP, UBLKRED) --
//
// Each is issued once for the warp (its operands are uniform registers, and
// ptxas elects one thread to issue it). A copy happens when issued: a load's
// data is in shared memory and its bytes complete on its mbarrier right
// away, which a kernel that waits on the barrier cannot tell from later; a
// store or reduction has reached global memory before the kernel's bulk-group
// wait (DEPBAR.LE SB0) looks. The element walk is the PTX engine's
// (exec/tma.hpp). Operands, from decode.cpp: [URa] at 32 -- a load's shared
// destination, its mbarrier at URa+1 and the coordinates from URa+2; a store's
// shared source and the coordinates from URa+1 -- and [URb] at 24, the tensor
// map's address. The uniform register at 64 holds the im2col offsets (low 16
// bits: one 16-bit offset in 3D, two 8-bit ones in 4D, three 5-bit ones in
// 5D) and the multicast CTA mask (high 16 bits).
namespace {
ptx::AtomOp sass_atom_op(uint32_t op) {
  static const ptx::AtomOp ops[] = {ptx::AtomOp::Add, ptx::AtomOp::Min, ptx::AtomOp::Max, ptx::AtomOp::Inc,
                                    ptx::AtomOp::Dec, ptx::AtomOp::And, ptx::AtomOp::Or,  ptx::AtomOp::Xor};
  return ops[op & 7];
}
}  // namespace


// Block `rank` of blk's cluster.
Block& Runner::cluster_block(Block& blk, uint32_t rank) {
  uint32_t off;
  return shared_block(blk, uint64_t{rank} << 24, &off);
}

void Runner::exec_tma(Block& blk, Warp& w, const Instr& ins, Mask ex) {
  if (!ex) return;
  const Word& word = ins.w;
  const unsigned ub = m_.sm >= 100 ? 8 : 6, urz = m_.sm >= 100 ? 255u : 63u;
  const auto urv = [&](unsigned u) -> uint32_t { return u >= urz ? 0 : w.ur[u]; };
  const auto ur64 = [&](unsigned u) -> uint64_t { return urv(u) | (static_cast<uint64_t>(urv(u + 1)) << 32); };
  const unsigned ura = static_cast<unsigned>(word.field(32, ub)), urb = static_cast<unsigned>(word.field(24, ub)),
                 urc = static_cast<unsigned>(word.field(64, ub));
  const unsigned lane = static_cast<unsigned>(std::countr_zero(ex));
  const auto gread = [&](uint64_t a, void* out, uint32_t n) { mem_read(blk, w, lane, Space::Global, a, out, n); };
  const auto gwrite = [&](uint64_t a, const void* in, uint32_t n) { mem_write(blk, w, lane, Space::Global, a, in, n); };
  const auto greduce = [&](uint64_t a, const uint8_t* src, uint32_t es, const ptx::Type& ty, ptx::AtomOp op) {
    uint64_t b = 0;
    std::memcpy(&b, src, es);
    uint64_t found = 0;
    const auto step = [&](uint64_t o) { return exec::reduce_value(op, ty, o, b); };
    if (!race_ && atomics_lock_free(env_.threads) && (es == 2 ? exec::atomic_rmw16(mem_, a, step, &found) : mem_.atomic_rmw(a, es, step, &found, true))) {   // (as the warp's atomics: the CPU's swap)
      ++blk.st.atomics;
      blk.st.atomic_bytes += es;
      return;
    }
    std::lock_guard<std::mutex> g(atomic_lock(a));
    const uint64_t old = mem_.load_scalar(a, es);
    mem_.store_scalar(a, es, exec::reduce_value(op, ty, old, b));
    ++blk.st.atomics;
    blk.st.atomic_bytes += es;
  };
  const auto shared_range = [&](Block& b, uint32_t off, uint64_t n, const char* what) {
    if (off + n > b.shared.size())
      throw Fault(std::string(what) + " reaches shared offset " + std::to_string(off + n) + ", past the block's " +
                  std::to_string(b.shared.size()) + " bytes");
  };

  if (ins.op == Op::UBLKCP || ins.op == Op::UBLKRED) {
    const unsigned dir = ins.f[0];   // 1 .S.G, 2 .G.S, 3 .S.S
    // The size in 16-byte units in the low half of its register, and a
    // multicast's CTA mask in the high half: ptxas shifts a byte count right
    // by 4 and PRMTs the mask in (my own probes, every direction).
    const uint32_t size_reg = urv(urc);
    const uint32_t n = (size_reg & 0xffff) * 16;
    std::vector<uint8_t> data(n);
    if (dir == 1) {
      const uint64_t g = ur64(urb);
      if (g % 16) throw Fault("a bulk copy's global address must be 16-byte aligned");
      gread(g, data.data(), n);
      blk.st.global_loads += 1;
      blk.st.global_bytes_read += n;
    } else {
      uint32_t off;
      Block& src = shared_block(blk, urv(urb), &off);
      if (&src != &blk) throw Fault("a bulk copy's source must be this block's shared memory");
      shared_range(src, off, n, "a bulk copy's source");
      std::memcpy(data.data(), &src.shared[off], n);
    }
    if (dir == 2) {   // to global
      const uint64_t g = ur64(ura);
      if (g % 16) throw Fault("a bulk copy's global address must be 16-byte aligned");
      if (ins.op == Op::UBLKCP) {
        gwrite(g, data.data(), n);
        blk.st.global_stores += 1;
        blk.st.global_bytes_written += n;
      } else {
        static const ptx::Type types[16] = {{ptx::Type::Kind::U, 32}, {ptx::Type::Kind::S, 32}, {ptx::Type::Kind::U, 64},
                                            {ptx::Type::Kind::S, 64}, {ptx::Type::Kind::F, 16}, {ptx::Type::Kind::F, 32},
                                            {},                       {ptx::Type::Kind::F, 64}, {ptx::Type::Kind::BF, 16}};
        const ptx::Type& ty = types[ins.f[3] & 15];
        if (!ty.bits) throw Fault("UBLKRED type " + std::to_string(ins.f[3]) + " is not known");
        for (uint32_t o = 0; o < n; o += ty.bytes()) greduce(g + o, data.data() + o, ty.bytes(), ty, sass_atom_op(ins.f[2]));
      }
      return;
    }
    // Into shared memory, completing on the destination's mbarrier.
    const uint32_t dst_addr = urv(ura), bar_addr = urv(ura + 1);
    const uint32_t mask = ins.f[1] ? size_reg >> 16 : 0;
    const auto deliver = [&](Block& to, uint32_t off, uint32_t bar_off) {
      shared_range(to, off, n, "a bulk copy");
      if (ins.op == Op::UBLKRED) {   // .S.S: an integer reduction into shared memory
        static const ptx::Type types[3] = {{ptx::Type::Kind::U, 32}, {ptx::Type::Kind::S, 32}, {ptx::Type::Kind::U, 64}};
        if (ins.f[3] > 2) throw Fault("UBLKRED.S.S type " + std::to_string(ins.f[3]) + " is not known");
        const ptx::Type& ty = types[ins.f[3]];
        for (uint32_t o = 0; o < n; o += ty.bytes()) {
          uint64_t old = 0, b = 0;
          std::memcpy(&old, &to.shared[off + o], ty.bytes());
          std::memcpy(&b, &data[o], ty.bytes());
          const uint64_t r = exec::reduce_value(sass_atom_op(ins.f[2]), ty, old, b);
          std::memcpy(&to.shared[off + o], &r, ty.bytes());
        }
      } else {
        std::memcpy(&to.shared[off], data.data(), n);
      }
      mbar_arrive(to, bar_off, 0, -static_cast<int64_t>(n), false);
    };
    uint32_t off, bar_off;
    Block& to = shared_block(blk, dst_addr, &off);
    Block& bar = shared_block(blk, bar_addr, &bar_off);
    if (&bar != &to) throw Fault("a bulk copy's mbarrier must be in the block its data goes to");
    if (off % 16) throw Fault("a bulk copy's shared address must be 16-byte aligned");
    if (!ins.f[1]) {
      deliver(to, off, bar_off);
    } else {
      // Multicast: the same data at the same offset into every block the
      // mask names, each completing on its own barrier at the barrier's
      // offset.
      for (uint32_t r = 0; r < 16; ++r)
        if (mask >> r & 1) deliver(cluster_block(blk, r), off, bar_off);
    }
    return;
  }

  // Tensor copies.
  const bool load = ins.op == Op::UTMALDG, reduce = ins.op == Op::UTMAREDG;
  const uint32_t dims = ins.f[0];
  const bool im2col = ins.f[1], multicast = ins.f[2], four_rows = ins.f[4], pair = ins.f[5];
  if (ins.f[6]) throw Error(Err::UnsupportedPtx, "im2col::w tensor copies are not implemented");
  const uint64_t tmap_at = ur64(urb);
  if (tmap_at % 64) throw Error(Err::MisalignedAccess, "a tensor map must be 64-byte aligned");
  uint64_t q[16];
  {
    uint64_t off;
    const Space sp = classify(tmap_at, &off);
    if (sp != Space::Global && sp != Space::Param) throw Fault("a tensor map in shared or local memory");
    mem_read(blk, w, lane, sp, off, q, sizeof q);
  }
  exec::TensorMap map;
  if (!map.decode(q))
    throw Error(Err::InvalidValue,
                "the tensor map this copy names was not made by cuTensorMapEncodeTiled (or was overwritten); its first "
                "bytes are not the encoder's");
  // The coordinates; .tile::gather4/scatter4's are the column and four rows.
  int64_t coords[5] = {};
  const unsigned first = load ? ura + 2 : ura + 1;
  for (uint32_t d = 0; d < (four_rows ? 5u : dims) && d < 5; ++d) coords[d] = static_cast<int32_t>(urv(first + d));
  exec::TmaBox box;
  if (auto bad = exec::tma_box(map, dims, coords, four_rows, im2col, load, reduce, &box)) throw Error(bad->code, bad->what);
  // A load's im2col offsets (or multicast mask); a store's im2col form has
  // none (.im2col_no_offs).
  const uint32_t extra = ((im2col && load) || multicast) ? urv(urc) : 0;
  std::array<int64_t, 3> offsets{};
  if (im2col) {
    const uint32_t bits = exec::TensorMap::corner_bits(map.rank);
    for (uint32_t i = 0; i + 2 < map.rank && i < 3; ++i) offsets[i] = (extra >> (bits * i)) & ((1u << bits) - 1);
  }
  const uint32_t swz = exec::TensorMap::swizzle_bytes(map.swizzle), atom = exec::TensorMap::swizzle_atom(map.swizzle);
  uint32_t smem;
  Block& home = shared_block(blk, urv(ura), &smem);
  if (smem % 16) throw Error(Err::MisalignedAccess, "a bulk copy's shared-memory address must be 16-byte aligned");
  if (load) {
    // The box, read from global memory into its shared-memory layout.
    std::vector<std::pair<uint32_t, std::vector<uint8_t>>> runs;   // (shared offset, bytes)
    runs.reserve(box.total);
    exec::tma_walk(map, box, coords + 1, offsets, four_rows, [&](uint64_t e, uint64_t gaddr, bool inside) {
      const uint32_t soff = static_cast<uint32_t>(exec::swizzle_address(smem + e * box.es, swz, atom));
      std::vector<uint8_t> v(box.packed ? box.gs : box.es, 0);
      if (inside) gread(gaddr, v.data(), static_cast<uint32_t>(v.size()));
      else if (map.oob_nan && !box.packed)
        throw Error(Err::UnsupportedPtx,
                    "the box crosses the tensor's edge and the map asks for the NaN out-of-bounds fill, whose value is "
                    "not documented; only zero fill is implemented");
      runs.emplace_back(soff, std::move(v));
    });
    blk.st.global_loads += 1;
    blk.st.global_bytes_read += box.total * box.gs;
    // The barrier counts every byte of the box, the zero-filled ones too (for
    // the packed types, the packed bytes).
    uint32_t bar_off;
    Block& bar = shared_block(blk, urv(ura + 1), &bar_off);
    // .2CTA lets the barrier be in the destination's peer CTA instead, which
    // CUTLASS's 2-SM kernels use to count both CTAs' tiles on the leader's.
    if (&bar != &home && !(pair && (bar.rank ^ 1) == home.rank))
      throw Fault(pair ? "a .2CTA tensor copy's mbarrier must be in the block its data goes to or that block's peer"
                       : "a tensor copy's mbarrier must be in the block its data goes to");
    const auto deliver = [&](Block& to) {
      for (const auto& [soff, v] : runs) {
        shared_range(to, soff, v.size(), "a tensor copy");
        std::memcpy(&to.shared[soff], v.data(), v.size());
      }
      // Each destination's signal goes to its own barrier, or with .2CTA to
      // whichever CTA of its pair has the barrier's rank parity.
      Block& b = pair ? cluster_block(blk, (to.rank & ~1u) | (bar.rank & 1u)) : to;
      mbar_arrive(b, bar_off, 0, -static_cast<int64_t>(box.total * box.gs), false);
    };
    if (!multicast) {
      deliver(home);
    } else {
      // The same box at the same offset into every block the mask names,
      // each completing on its own barrier at the barrier's offset.
      const uint32_t mask = extra >> 16;
      if (!mask) throw Error(Err::InvalidValue, "a multicast tensor copy whose CTA mask names no block");
      for (uint32_t r = 0; r < 16; ++r)
        if (mask >> r & 1) deliver(cluster_block(blk, r));
    }
    return;
  }
  // A store or reduction: the elements inside the tensor, from this block's
  // shared memory.
  if (&home != &blk) throw Fault("a tensor store's source must be this block's shared memory");
  std::optional<ptx::Type> red_ty;
  if (reduce) {
    red_ty = exec::tensor_reduce_type(map.type, sass_atom_op(ins.f[3]));
    if (!red_ty)
      throw Error(Err::UnsupportedPtx,
                  "a tensor reduction with no form of this operation for the tensor map's element type (9.7.10.28.5.4)");
  }
  uint64_t stored = 0;
  exec::tma_walk(map, box, coords + 1, offsets, four_rows, [&](uint64_t e, uint64_t gaddr, bool inside) {
    if (!inside) return;
    const uint32_t soff = static_cast<uint32_t>(exec::swizzle_address(smem + e * box.es, swz, atom));
    shared_range(blk, soff, box.es, "a tensor store");
    const uint8_t* src = &blk.shared[soff];
    if (box.packed) {
      uint8_t out[16] = {};
      if (map.type == exec::TmapType::U6x16Align16) {
        for (int i = 0; i < 16; ++i)
          for (int b = 0; b < 6; ++b)
            if (src[i] >> b & 1) out[(6 * i + b) / 8] |= static_cast<uint8_t>(1u << ((6 * i + b) % 8));
      } else {
        std::memcpy(out, src, box.gs);
      }
      gwrite(gaddr, out, box.gs);
    } else if (reduce) {
      greduce(gaddr, src, box.es, *red_ty, sass_atom_op(ins.f[3]));
    } else {
      gwrite(gaddr, src, box.es);
    }
    stored += box.gs;
  });
  if (!reduce) {
    blk.st.global_stores += 1;
    blk.st.global_bytes_written += stored;
  }
}

// ---- Blackwell's tensor core (tcgen05: LDTM, STTM, UTC*) ------------------------
//
// The operations themselves are the PTX engine's (exec/tcgen05.hpp); this
// reads their operands from the uniform registers and gives them the CTAs
// they work on -- this one, or with .2CTA the pair of the cluster whose
// ranks differ in the last bit, even first. The UTC* instructions are the
// uniform datapath's: issued once for the warp, however many lanes are
// active (for one per thread, ptxas loops over the threads with ELECT).
namespace {
class SassTcHost final : public exec::Tcgen05Host {
 public:
  SassTcHost(std::vector<Block*> cs, Block* me) : cs_(std::move(cs)) {
    for (uint32_t i = 0; i < cs_.size(); ++i)
      if (cs_[i] == me) me_ = i;
  }
  uint32_t ctas() const override { return static_cast<uint32_t>(cs_.size()); }
  uint32_t self() const override { return me_; }
  exec::TensorMemory& tmem(uint32_t c) override { return cs_[c]->tmem; }
  uint64_t smem_load(uint32_t c, uint64_t off, uint32_t bytes) override {
    const std::vector<uint8_t>& sh = cs_[c]->shared;
    if (off + bytes > sh.size())
      throw Fault("a tensor-core operand reaches shared offset " + std::to_string(off + bytes) + ", past the block's " +
                  std::to_string(sh.size()) + " bytes");
    uint64_t v = 0;
    std::memcpy(&v, &sh[off], bytes);
    return v;
  }
  const std::vector<uint8_t>* smem_direct(uint32_t c) override { return &cs_[c]->shared; }
  [[noreturn]] void fail(Err code, const std::string& why) override { throw Error(code, why); }

 private:
  std::vector<Block*> cs_;
  uint32_t me_ = 0;
};
}  // namespace

void Runner::exec_tcgen05(Block& blk, Warp& w, const Instr& ins, Mask ex) {
  if (!ex) return;
  const Word& word = ins.w;
  const unsigned urz = 255;
  const auto urv = [&](unsigned u) -> uint32_t { return u >= urz ? 0 : w.ur[u]; };
  const auto ur64 = [&](unsigned u) -> uint64_t { return urv(u) | (static_cast<uint64_t>(urv(u + 1)) << 32); };
  const auto u = [&](unsigned pos) { return static_cast<unsigned>(word.field(pos, 8)); };
  // The CTAs of an operation of .cta_group::n.
  const auto group = [&](bool two) -> std::vector<Block*> {
    if (!two) return {&blk};
    const Cluster& cl = *blk.cluster;
    if ((blk.rank | 1) >= cl.blocks.size())
      throw Error(Err::InvalidValue, ".2CTA works on a CTA pair -- two CTAs of a cluster whose ranks differ in the "
                                     "last bit -- and this CTA (rank " + std::to_string(blk.rank) + " of a " +
                                         std::to_string(cl.blocks.size()) + "-CTA cluster) has no peer");
    return {cl.blocks[blk.rank & ~1u], cl.blocks[blk.rank | 1u]};
  };
  switch (ins.op) {
    case Op::UTCATOMSWS: {
      // tcgen05.alloc/dealloc's allocator: a map of 16 granules of 32
      // columns. FIND_AND_SET.ALIGN UPd, URd, URb claims the lowest run of
      // URb granules aligned to its size that is free in every CTA of the
      // operation, and puts its first granule in URd (the kernel stores
      // granule * 32 as the address); AND URd, URb keeps only the granules
      // URb names. With .2CTA the first warp of the pair to get there acts
      // for both, as in the PTX engine.
      const bool find = ins.f[0], two = word.bit(85);
      std::vector<Block*> cs = group(two);
      exec::TensorMemory& mine = blk.tmem;
      if (find) {
        const uint32_t n = urv(u(32)), cols = n * 32;
        const unsigned up = ins.dst[0].reg, d = ins.dst[1].reg;
        if (!n || n > 16 || (n & (n - 1))) throw Error(Err::InvalidValue, "UTCATOMSWS.FIND_AND_SET of " + std::to_string(n) + " granules");
        uint32_t col = 0;
        bool ok = false;
        if (two && !mine.peer_alloc.empty()) {
          col = mine.peer_alloc.front().first;
          mine.peer_alloc.pop_front();
          ok = true;
        } else {
          for (col = 0; col + cols <= exec::TensorMemory::kCols; col += cols) {
            ok = true;
            for (Block* b : cs) ok = ok && b->tmem.free_run(col, cols);
            if (ok) break;
          }
          if (ok)
            for (Block* b : cs) {
              if (b->tmem.cells.empty()) b->tmem.cells.assign(size_t{exec::TensorMemory::kLanes} * exec::TensorMemory::kCols, 0);
              b->tmem.live[col] = cols;
              if (b != &blk) b->tmem.peer_alloc.emplace_back(col, cols);
            }
        }
        if (up < 7) w.up[up] = ok;
        if (d < urz) w.ur[d] = ok ? col / 32 : 0;
        if (!ok) w.yield = true;   // it retries until a peer warp deallocates
        return;
      }
      const uint32_t keep = urv(u(32));
      if (two && !mine.peer_dealloc.empty()) {
        mine.peer_dealloc.pop_front();
        return;
      }
      for (Block* b : cs) {
        for (auto it = b->tmem.live.begin(); it != b->tmem.live.end();) {
          const uint32_t g0 = it->first / 32, gn = it->second / 32;
          const uint32_t bits = ((1u << gn) - 1) << g0;
          if (!(keep & bits)) it = b->tmem.live.erase(it);
          else ++it;
        }
        if (two && b != &blk) b->tmem.peer_dealloc.emplace_back(0, 0);
      }
      return;
    }
    case Op::LDTM: case Op::STTM: {
      // tcgen05.ld/st: warp w of a warpgroup reaches lanes 32(w%4)-32(w%4)+31.
      static const ptx::Tcgen05Shape shapes[] = {ptx::Tcgen05Shape::S16x128b, ptx::Tcgen05Shape::S16x256b,
                                                 ptx::Tcgen05Shape::S32x32b, ptx::Tcgen05Shape::S16x64b,
                                                 ptx::Tcgen05Shape::S16x32bx2, ptx::Tcgen05Shape::S16x32bx2};
      static const uint32_t per_x1[] = {2, 4, 1, 1, 1, 1};
      const uint32_t shape = ins.f[0], nregs = per_x1[shape] * ins.f[1], width = ins.f[2] ? 2 : 1;
      const bool ld = ins.op == Op::LDTM;
      const Operand& tm = ld ? ins.src[0] : ins.src[0];
      const uint32_t taddr = urv(tm.reg) + static_cast<uint32_t>(tm.imm);
      const uint32_t lane0 = taddr >> 16, col0 = taddr & 0xFFFF, quarter = w.index % 4;
      const unsigned r0 = ld ? ins.dst[0].reg : ins.src[1].reg;
      exec::TensorMemory& t = blk.tmem;
      for (uint32_t j = 0; j < nregs; ++j)
        each_lane(ex, [&](unsigned th) {
          if (shape >= 4 && (th / 16) != shape - 4) return;   // this half of 16x32bx2's threads
          uint32_t dl, dc;
          exec::tmem_fragment(shapes[shape], th, j, &dl, &dc);
          const uint32_t lane = lane0 + dl, col = col0 + dc * width;
          if (lane / 32 != quarter || lane >= exec::TensorMemory::kLanes)
            throw Error(Err::InvalidValue, std::string(ld ? "LDTM" : "STTM") + " reaches Tensor Memory lane " +
                                               std::to_string(lane) + ", and warp " + std::to_string(quarter) +
                                               " of its warpgroup may only reach lanes " + std::to_string(32 * quarter) +
                                               "-" + std::to_string(32 * quarter + 31));
          for (uint32_t c = col; c < col + width; ++c)
            if (c >= exec::TensorMemory::kCols || !t.allocated(c))
              throw Error(Err::OutOfBounds, std::string(ld ? "LDTM" : "STTM") + " reaches Tensor Memory column " +
                                                std::to_string(c) + ", which this CTA has not allocated");
          if (ld) {
            if (r0 + j == kRZ) return;
            w.reg(r0 + j, th) = width == 2 ? (t.at(lane, col) & 0xFFFF) | (t.at(lane, col + 1) << 16) : t.at(lane, col);
          } else {
            const uint32_t v = r0 == kRZ ? 0 : w.reg(r0 + j, th);
            if (width == 2) {
              t.at(lane, col) = v & 0xFFFF;
              t.at(lane, col + 1) = v >> 16;
            } else {
              t.at(lane, col) = v;
            }
          }
        });
      return;
    }
    case Op::UTCBAR: {
      // tcgen05.commit: an arrive, count 1, on the barrier -- or with
      // .MULTICAST on the barrier at the same offset in every CTA the mask
      // names -- once the MMAs before it are done, which they are.
      const uint32_t at = urv(u(24));
      uint32_t off;
      Block& owner = shared_block(blk, at, &off);
      if (!ins.f[0]) {
        mbar_arrive(owner, off, 1, 0, false);
        return;
      }
      const uint32_t mask = urv(u(64)) & 0xFFFF;
      for (uint32_t r = 0; r < 16; ++r)
        if (mask >> r & 1) mbar_arrive(cluster_block(blk, r), off, 1, 0, false);
      return;
    }
    case Op::UTCCP: {
      static const ptx::Tcgen05CpShape shapes[] = {ptx::Tcgen05CpShape::S128x256b, ptx::Tcgen05CpShape::S128x256b,
                                                   ptx::Tcgen05CpShape::S4x256b,   ptx::Tcgen05CpShape::S128x128b,
                                                   ptx::Tcgen05CpShape::S64x128b,  ptx::Tcgen05CpShape::S64x128b,
                                                   ptx::Tcgen05CpShape::S32x128b,  ptx::Tcgen05CpShape::S32x128b};
      static const int multicast[] = {0, 0, 0, 0, 2, 3, 4, 4};
      const uint32_t shape = ins.f[0] & 7;
      if (shape == 1 || shape == 7) throw Error(Err::UnsupportedPtx, "UTCCP shape " + std::to_string(shape));
      exec::Tcgen05Cp cp;
      cp.shape = shapes[shape];
      cp.multicast = multicast[shape];
      cp.decompress = ins.f[2] == 1 ? 4 : ins.f[2] == 2 ? 6 : 0;
      cp.taddr = urv(ins.src[0].reg) + static_cast<uint32_t>(ins.src[0].imm);
      cp.desc = ur64(ins.src[1].reg);
      SassTcHost h(group(ins.f[1]), &blk);
      exec::tcgen05_cp(cp, h);
      return;
    }
    case Op::UTCSHIFT: {
      const uint32_t taddr = urv(ins.src[0].reg) + static_cast<uint32_t>(ins.src[0].imm);
      SassTcHost h(group(ins.f[1]), &blk);
      exec::tcgen05_shift(taddr, h);
      return;
    }
    case Op::UTCMMA: {
      exec::Tcgen05Mma m;
      // A cubin that uses K = 96 or absolute descriptors was built for
      // sm_103a; the 'a' is the only form such SASS exists in.
      m.target_sm = static_cast<int>(m_.sm);
      m.target_arch = true;
      const uint32_t p = u(40), x = u(48);
      m.idesc = urv(p + 1);
      m.cta_group = ins.f[1] ? 2 : 1;
      m.a_tmem = ins.f[2];
      m.ws = ins.f[4];
      m.sparse = m.idesc >> 2 & 1;
      switch (ins.f[0]) {
        case 0: m.kind = (m.idesc >> 7 & 7) == 2 ? ptx::Tcgen05MmaKind::TF32 : ptx::Tcgen05MmaKind::F16; break;
        case 1: m.kind = ins.f[3] ? ptx::Tcgen05MmaKind::MXF8F6F4 : ptx::Tcgen05MmaKind::F8F6F4; break;
        case 2: m.kind = ptx::Tcgen05MmaKind::I8; break;
        default: m.kind = ptx::Tcgen05MmaKind::MXF4NVF4; break;
      }
      m.block_scale = ins.f[3];
      m.scale_vec = ins.f[0] == 3 ? (ins.f[7] ? 4 : 2) : ins.f[3] ? 1 : 0;
      m.a = m.a_tmem ? urv(u(24)) : ur64(u(24));
      m.b = ur64(u(32));
      m.d = urv(u(64));
      if (m.sparse) m.sp_meta = urv(p);
      if (ins.f[3]) {
        m.scale_a = urv(x);
        m.scale_b = urv(x + 1);
      } else if (x != urz) {
        if (m.ws) {
          m.has_zero_mask = true;
          m.zero_mask = ur64(x);
        } else {
          for (uint32_t i = 0; i < (m.cta_group == 2 ? 8u : 4u); ++i) m.disable_lanes[i] = urv(x + i);
        }
      }
      const unsigned upi = static_cast<unsigned>(word.field(87, 3));
      m.accumulate = (upi == 7 ? true : w.up[upi]) != word.bit(90);
      m.scale_d = ins.f[5] ? static_cast<int>(ins.f[5]) : -1;
      if (m.ws) {
        // B's collector: 79-80 the buffer, 81 keep, 82 reuse -- fill, use,
        // lastuse and discard.
        const uint32_t c = ins.f[6];
        m.collector_buf = c & 3;
        const bool keep = c >> 2 & 1, reuse = c >> 3 & 1;
        m.collector = keep && !reuse   ? ptx::Tcgen05Collector::Fill
                      : keep && reuse  ? ptx::Tcgen05Collector::Use
                      : reuse          ? ptx::Tcgen05Collector::LastUse
                                       : ptx::Tcgen05Collector::Discard;
      }
      m.sum = vgpu::exec::tc86::tcgen05_rule(profile_);
      SassTcHost h(group(ins.f[1]), &blk);
      exec::tcgen05_mma(m, h);
      return;
    }
    default:
      throw Fault("tcgen05 form not implemented");
  }
}

// ---- stores into another block that complete on its mbarrier; cluster launch control --

// STAS / REDAS [Ra.64], Rb (st.async, red.async): Ra is the shared::cluster
// address, Ra+1 its mbarrier's -- which must be in the same block -- and the
// store's (or reduction's) bytes complete on that barrier.
void Runner::exec_async_store(Block& blk, Warp& w, const Instr& ins, Mask ex) {
  const bool red = ins.op == Op::REDAS;
  const unsigned ra = static_cast<unsigned>(ins.w.field(24, 8)), rb = ins.src[1].reg;
  const int64_t off = ins.w.sfield(40, 24);
  const uint32_t t = ins.f[0];
  const uint32_t bytes = red ? (t == 2 ? 8 : 4) : (t == 0 ? 4 : t == 1 ? 8 : 16);
  each_lane(ex, [&](unsigned l) {
    const uint32_t at = w.reg(ra, l) + static_cast<uint32_t>(off), bar = w.reg(ra + 1, l);
    uint32_t doff, boff;
    Block& to = shared_block(blk, at, &doff);
    Block& owner = shared_block(blk, bar, &boff);
    if (&owner != &to) throw Fault("st.async's mbarrier must be in the block its data goes to");
    if (doff % bytes) throw Error(Err::MisalignedAccess, "st.async to a misaligned shared address");
    if (uint64_t{doff} + bytes > to.shared.size()) throw Fault("st.async past the block's shared memory");
    uint32_t v[4] = {};
    for (uint32_t i = 0; i < bytes / 4; ++i) v[i] = rb == kRZ ? 0 : w.reg(rb + i, l);
    if (red) {
      static const ptx::Type types[3] = {{ptx::Type::Kind::U, 32}, {ptx::Type::Kind::S, 32}, {ptx::Type::Kind::U, 64}};
      if (t > 2) throw Fault("REDAS type " + std::to_string(t));
      static const ptx::AtomOp ops[] = {ptx::AtomOp::Add, ptx::AtomOp::Min, ptx::AtomOp::Max, ptx::AtomOp::Inc,
                                        ptx::AtomOp::Dec, ptx::AtomOp::And, ptx::AtomOp::Or,  ptx::AtomOp::Xor};
      uint64_t old = 0, b = 0;
      std::memcpy(&old, &to.shared[doff], bytes);
      std::memcpy(&b, v, bytes);
      const uint64_t r = exec::reduce_value(ops[ins.f[1] & 7], types[t], old, b);
      std::memcpy(&to.shared[doff], &r, bytes);
    } else {
      std::memcpy(&to.shared[doff], v, bytes);
    }
    mbar_arrive(owner, boff, 0, -static_cast<int64_t>(bytes), false);
  });
}

// UGETNEXTWORKID.SELFCAST/.BROADCAST [URa], [URa+1]
// (clusterlaunchcontrol.try_cancel): take the next block (or cluster) that has
// not started -- it then never runs -- and answer with its first CTA, in the
// 16 bytes ptxas's query_cancel reads: x in word 0, y and z in word 1's
// halves, and word 2's bit 0 set when a unit was taken. The answer lands at
// the same offsets in this block, or with .BROADCAST in every block of the
// cluster, completing 16 bytes on the barrier beside it.
void Runner::exec_clc(Block& blk, Warp& w, const Instr& ins, Mask ex) {
  if (!ex) return;
  const unsigned ura = static_cast<unsigned>(ins.w.field(24, 8));
  const auto urv = [&](unsigned u) -> uint32_t { return u >= 255 ? 0 : w.ur[u]; };
  uint32_t aoff, boff;
  Block& at = shared_block(blk, urv(ura), &aoff);
  Block& bar = shared_block(blk, urv(ura + 1), &boff);
  if (&at != &blk || &bar != &blk)
    throw Fault("clusterlaunchcontrol.try_cancel's response and barrier are in this CTA's shared memory");
  if (aoff % 16) throw Error(Err::MisalignedAccess, "clusterlaunchcontrol.try_cancel's response must be 16-byte aligned");
  uint32_t resp[4] = {};
  uint64_t u = next_unit_.load();
  while (u < units_ && !next_unit_.compare_exchange_weak(u, u + 1)) {
  }
  if (u < units_) {
    uint64_t x, y, z;
    if (clustered_) {
      const uint64_t ncx = cfg_.grid[0] / cshape_[0], ncy = cfg_.grid[1] / cshape_[1];
      x = (u % ncx) * cshape_[0];
      y = ((u / ncx) % ncy) * cshape_[1];
      z = (u / (ncx * ncy)) * cshape_[2];
    } else {
      x = u % cfg_.grid[0];
      y = (u / cfg_.grid[0]) % cfg_.grid[1];
      z = u / (uint64_t{cfg_.grid[0]} * cfg_.grid[1]);
    }
    resp[0] = static_cast<uint32_t>(x);
    resp[1] = static_cast<uint32_t>(y & 0xFFFF) | static_cast<uint32_t>(z << 16);
    resp[2] = 1;
  }
  const auto deliver = [&](Block& to) {
    if (uint64_t{aoff} + 16 > to.shared.size()) throw Fault("clusterlaunchcontrol's response past shared memory");
    std::memcpy(&to.shared[aoff], resp, 16);
    mbar_arrive(to, boff, 0, -16, false);
  };
  if (!ins.f[0]) deliver(blk);
  else
    for (Block* b : blk.cluster->blocks) deliver(*b);
}
