// The SASS tier's analysis (src/sass/tier.cpp) over every instruction of NVIDIA's disassembler corpora
// (nvidia/tests/data/sass): what it accepts must be well formed, whatever the architecture. The handlers' arithmetic is
// held to the interpreter's by nvidia/tests/e2e/run_sass_tier.sh; this is the part that needs no program to run --
// operand resolution, constant rows, register bounds, the guard -- and it runs on every instruction shape the
// corpora hold (41,000 lines over 11 targets), which no kernel of ours reaches.
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>

#include "sass/tier.hpp"
#include "vgpu/error.hpp"
#include "vgpu/exec/mem_counters.hpp"
#include "vgpu/sass/sass.hpp"
#include "vtest.hpp"

using namespace vgpu;

namespace vgpu::sass {
void annotate_instr(Instr& ins);   // src/sass/exec.cpp
}

namespace {

struct Tally {
  size_t total = 0, straight = 0, accepted = 0;
};

// The rows a source can name, and what a handler would read from them, must lie inside the program.
void check_src(const sass::tier::Src& s, const sass::tier::Program& p, size_t pool_extra, const char* what) {
  using sass::tier::SrcKind;
  if (s.kind == SrcKind::Pool && s.off + pool_extra >= p.pool.size()) throw vtest::Failure(std::string(what) + ": a pool row past the pool");
  if (s.kind == SrcKind::Row && s.off % 32) throw vtest::Failure(std::string(what) + ": a register row off a row boundary");
  if (s.kind == SrcKind::Row && s.off / 32 > 255) throw vtest::Failure(std::string(what) + ": a register past R255");
}

void check_corpus(const std::string& file, int sm) {
  const std::string path = std::string(VGPU_SOURCE_DIR) + "/nvidia/tests/data/sass/" + file;
  std::ifstream in(path);
  if (!in) throw vtest::Failure("no corpus at " + path);
  std::vector<sass::Instr> instrs;
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || line[0] == '#') continue;
    const size_t t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
    const std::string hexw = line.substr(0, t1);
    sass::Word w;
    w.hi = std::stoull(hexw.substr(0, 16), nullptr, 16);
    w.lo = std::stoull(hexw.substr(16, 16), nullptr, 16);
    const uint64_t pc = std::stoull(line.substr(t1 + 1, t2 - t1 - 1), nullptr, 16);
    try {
      sass::Instr ins = sass::decode(w, pc, sm);
      sass::annotate_instr(ins);
      instrs.push_back(std::move(ins));
    } catch (const std::exception&) {
    }
  }
  VCHECK(instrs.size() > 500);
  sass::tier::Program prog;
  prog.ops.resize(instrs.size());
  std::map<std::string, Tally> by_op;
  size_t accepted = 0, stores = 0;
  {   // (the cost of the analysis, for VGPU_SASS_REPORT: the whole corpus built again into a scratch program)
    const auto t0 = std::chrono::steady_clock::now();
    sass::tier::Program scratch;
    scratch.ops.resize(instrs.size());
    for (size_t i = 0; i < instrs.size(); ++i) sass::tier::analyze(instrs[i], sm, scratch, scratch.ops[i]);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (std::getenv("VGPU_SASS_REPORT"))
      std::fprintf(stderr, "%s: analysis %.0f ns per instruction (%zu instructions, %.0f us)\n", file.c_str(), 1000.0 * us / double(instrs.size()), instrs.size(), us);
  }
  for (size_t i = 0; i < instrs.size(); ++i) {
    const sass::Instr& ins = instrs[i];
    sass::tier::MOp& op = prog.ops[i];
    sass::tier::analyze(ins, sm, prog, op);
    Tally& t = by_op[sass::op_name(ins.op)];
    ++t.total;
    t.straight += ins.straight;
    VCHECK(op.ins == &ins);
    VCHECK(op.straight == ins.straight);
    VCHECK(op.cls == ins.cls);
    VCHECK(op.never == (ins.guard == sass::kPT && ins.guard_not));
    VCHECK(op.unguarded == (ins.guard == sass::kPT && !ins.guard_not));
    VCHECK(op.store == (ins.op == sass::Op::STG || ins.op == sass::Op::ST));   // (the store gate looks for these)
    stores += op.store;
    if (op.form == sass::tier::Form::None) {
      VCHECK(op.maxreg == 0);
      continue;
    }
    ++t.accepted;
    ++accepted;
    // Only instructions step_warp runs as straight-line ones can have a handler (a plain BRA, BSSY or NOP ends a run, and tier_run runs it).
    const bool ends = op.form == sass::tier::Form::Bra || op.form == sass::tier::Form::Bssy || op.form == sass::tier::Form::Nop ||
                      op.form == sass::tier::Form::Bsync || op.form == sass::tier::Form::Yield || op.form == sass::tier::Form::Bar || op.form == sass::tier::Form::Exit ||
                      op.form == sass::tier::Form::Call || op.form == sass::tier::Form::Ret || op.form == sass::tier::Form::Warpsync;
    const bool terminal = op.form == sass::tier::Form::Plop3 || op.form == sass::tier::Form::S2r || op.form == sass::tier::Form::Sel ||
                          op.form == sass::tier::Form::Shfl || op.form == sass::tier::Form::Vote || op.form == sass::tier::Form::Hmma ||
                          op.form == sass::tier::Form::Umov || op.form == sass::tier::Form::Uldc || op.form == sass::tier::Form::Usel ||
                          op.form == sass::tier::Form::Cs2r || op.form == sass::tier::Form::Match || op.form == sass::tier::Form::Imma || op.form == sass::tier::Form::Ldsm || op.form == sass::tier::Form::Atom || op.form == sass::tier::Form::Ldgsts || op.form == sass::tier::Form::Movm ||
                          op.form == sass::tier::Form::Ldcu || op.form == sass::tier::Form::Iadd64 || op.form == sass::tier::Form::S2ur;   // end a run, and have handlers
    VCHECK(ins.straight != (ends || terminal));
    VCHECK(op.maxreg <= 256);   // 0 is possible: constants into RZ
    const std::string what = std::string(sass::tier::form_name(op.form)) + " " + sass::to_text(ins);
    const bool uniform = op.form >= sass::tier::Form::Umov && op.form <= sass::tier::Form::Usel;   // dst is a UR, not a row
    const bool mem = (op.form >= sass::tier::Form::Ldg && op.form <= sass::tier::Form::Stl) || op.form == sass::tier::Form::Hmma || op.form == sass::tier::Form::Imma || op.form == sass::tier::Form::Ldsm || op.form == sass::tier::Form::Ldgsts || op.form == sass::tier::Form::Ld || op.form == sass::tier::Form::St;   // s[] holds raw register numbers there
    // A double operand, and IMAD.WIDE's and IMAD.HI's addend, are pairs of rows.
    for (int i = 0; i < 3 && !mem; ++i) {
      const bool pair = op.form == sass::tier::Form::Dop || op.form == sass::tier::Form::Dsetp ||
                        ((op.form == sass::tier::Form::Isetp64 || op.form == sass::tier::Form::Iadd64) && i < 2) || (op.form == sass::tier::Form::Mov64 && i == 0) ||
                        (i == 2 && (op.form == sass::tier::Form::ImadWide ||
                                                                       (op.form == sass::tier::Form::ImadHi && (op.aux & 4))));
      check_src(op.s[i], prog, pair ? 1 : 0, what.c_str());
    }
    // A destination register the handler writes lies inside the file the op claims to need.
    if (op.dst != sass::tier::kNoReg && op.form != sass::tier::Form::Isetp && op.form != sass::tier::Form::Fsetp &&
        op.form != sass::tier::Form::IsetpEx && op.form != sass::tier::Form::Plop3 && op.form != sass::tier::Form::Dsetp && op.form != sass::tier::Form::Vote && op.form != sass::tier::Form::Fchk && op.form != sass::tier::Form::Isetp64 && op.form != sass::tier::Form::Ldcu && op.form != sass::tier::Form::S2ur && !uniform && !ends)
      VCHECK(op.dst < op.maxreg);
    if (ends) VCHECK(op.fn == nullptr);
  }
  // pool[0] is the zero row and every constant row is the same value in all 32 lanes except a double's pair halves.
  VCHECK(!prog.pool.empty());
  for (unsigned l = 0; l < 32; ++l) VCHECK(prog.pool[0].v[l] == 0);
  // (the exception is a shuffle's table of source lanes, one lane per lane: each entry names a lane of the warp)
  std::vector<bool> table(prog.pool.size(), false);
  for (const auto& op : prog.ops)
    if (op.form == sass::tier::Form::Shfl && (op.aux & 1)) {
      VCHECK(op.s[1].kind == sass::tier::SrcKind::Pool && op.s[1].off < prog.pool.size());
      table[op.s[1].off] = true;
      for (unsigned l = 0; l < 32; ++l) VCHECK(prog.pool[op.s[1].off].v[l] < 32);
    }
  for (size_t i = 0; i < prog.pool.size(); ++i)
    if (!table[i])
      for (unsigned l = 1; l < 32; ++l) VCHECK(prog.pool[i].v[l] == prog.pool[i].v[0]);
  // Not vacuous: a corpus of an architecture with this many integer and float instructions gives the tier many.
  VCHECK(accepted > 200);
  VCHECK(stores > 0);   // (and some are stores)
  const bool report = std::getenv("VGPU_SASS_REPORT") != nullptr;
  if (report) {
    for (const auto& [op, t] : by_op)
      if (t.straight) std::fprintf(stderr, "  %-10s %5zu of %5zu straight-line forms taken\n", op.c_str(), t.accepted, t.straight);
    std::fprintf(stderr, "%s: %zu of %zu instructions have a handler\n", file.c_str(), accepted, instrs.size());
    std::fprintf(stderr, "%s: sizeof(MOp) %zu, sizeof(Instr) %zu; the tier of these %zu instructions: %zu bytes of MOps, %zu pool rows of %zu bytes\n",
                 file.c_str(), sizeof(sass::tier::MOp), sizeof(sass::Instr), instrs.size(), instrs.size() * sizeof(sass::tier::MOp),
                 prog.pool.size(), sizeof(sass::tier::Row));
  }
  // The forms the tier exists for must be taken somewhere in every corpus that has them.
  for (const char* must : {"IMAD", "IADD3", "LOP3", "ISETP", "SHF", "FFMA", "LDG", "STG", "MATCH"})
    VCHECK(by_op[must].accepted > 0);
}

}  // namespace

VTEST(tier_analysis_sm_80) { check_corpus("sm_80.txt", 80); }
VTEST(tier_analysis_sm_86) { check_corpus("sm_86.txt", 86); }
VTEST(tier_analysis_sm_89) { check_corpus("sm_89.txt", 89); }
VTEST(tier_analysis_sm_90) { check_corpus("sm_90.txt", 90); }
VTEST(tier_analysis_sm_120) { check_corpus("sm_120.txt", 120); }

// Turing's global loads take an address form the handlers do not know: the interpreter keeps them.
VTEST(tier_leaves_turing_global_memory_to_the_interpreter) {
  const std::string path = std::string(VGPU_SOURCE_DIR) + "/nvidia/tests/data/sass/sm_75.txt";
  std::ifstream in(path);
  VCHECK(static_cast<bool>(in));
  sass::tier::Program prog;
  size_t seen = 0;
  std::vector<sass::Instr> keep;
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || line[0] == '#') continue;
    const size_t t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
    sass::Word w;
    w.hi = std::stoull(line.substr(0, 16), nullptr, 16);
    w.lo = std::stoull(line.substr(16, 16), nullptr, 16);
    try {
      sass::Instr ins = sass::decode(w, std::stoull(line.substr(t1 + 1, t2 - t1 - 1), nullptr, 16), 75);
      sass::annotate_instr(ins);
      if (ins.op != sass::Op::LDG && ins.op != sass::Op::STG) continue;
      keep.push_back(std::move(ins));
    } catch (const std::exception&) {
    }
  }
  prog.ops.resize(keep.size());
  for (size_t i = 0; i < keep.size(); ++i) {
    sass::tier::analyze(keep[i], 75, prog, prog.ops[i]);
    VCHECK(prog.ops[i].form == sass::tier::Form::None);
    ++seen;
  }
  VCHECK(seen > 0);
}


// ---- the structural guard: no form's result rules live in the tier alone ------------------------------------------------------------
//
// Round 9 changed the interpreter's result rules (NaNs, -0 under .SAT, MUFU, packed halves, conversions, the sm_86 tensor-core sum) and the
// tier's handlers, which had copied the old rules, drifted from it. The tier must call what the interpreter calls. The table
// sass::tier::form_impl says, per form, whether its handler (K) calls the SIMD kernel or shared function the interpreter's fast path calls,
// (I) runs the interpreter's own code, or (O) computes it alone, which is for work with no number-format rules only. This test holds that table
// to the list checked in here (so that a new own implementation, or a form that stops sharing, is a deliberate change of this file too) and
// reads tier_ops.inc: a handler of a K form must call a kernel, one of an I form the interpreter, and no handler may contain the scalar
// float arithmetic a rule would be written in (the interpreter's functions for it are called, not copied).
const char* const kExpectedImpl =
    "none:O mov:O iadd3:K iadd3x:O imad:K imad32:O imadwide:O imadhi:O isetpex:O popc:K i2fp:K ldg:O stg:O lds:O sts:O ldl:O stl:O lop3:K lea:O shf:O isetp:K fsetp:K fsel:K ffma:K fadd:K fmul:K dop:K bra:O bssy:O nop:O plop3:O s2r:O cs2r:O sel:O prmt:K imnmx:K fmnmx:K mufu:K f2i:K i2f:K f2fp:I dsetp:K hop2:K unary:K iabs:O ldc:O bsync:O yield:O bar:O exit:O shfl:O vote:O umov:O uldc:O uiadd3:O uimad:O uisetp:O ulea:O ulop3:O ushf:O uunary:O usel:O hmma:K match:O ldsm:O imma:O atom:O fchk:O call:O ret:O warpsync:O ldgsts:O ld:O st:O cvt64:K fltinterp:I movm:O ldcu:O iadd64:O isetp64:O mov64:O s2ur:O";

std::string read_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw vtest::Failure("cannot read " + path);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// The text with // comments and string literals removed.
std::string strip_comments(const std::string& t) {
  std::string out;
  for (size_t i = 0; i < t.size();) {
    if (t.compare(i, 2, "//") == 0) {
      while (i < t.size() && t[i] != '\n') ++i;
    } else if (t.compare(i, 2, "/*") == 0) {
      const size_t e = t.find("*/", i + 2);
      i = e == std::string::npos ? t.size() : e + 2;
    } else {
      out += t[i++];
    }
  }
  return out;
}

VTEST(tier_form_table_is_the_checked_in_one) {
  using sass::tier::Form;
  std::string got;
  for (unsigned f = 0; f < static_cast<unsigned>(Form::Count_); ++f) {
    const auto& fi = sass::tier::form_impl(static_cast<Form>(f));
    VCHECK(fi.note != nullptr && std::strlen(fi.note) > 3);
    if (!got.empty()) got += ' ';
    got += std::string(sass::tier::form_name(static_cast<Form>(f))) + ":" +
           (fi.impl == sass::tier::Impl::Kernel ? "K" : fi.impl == sass::tier::Impl::Interp ? "I" : "O");
  }
  if (got != kExpectedImpl)
    throw vtest::Failure(std::string("the tier's form table differs from the checked-in list (tests/unit/test_tier.cpp): a form that computes its "
                                     "result itself (O) must be justified there.\n  table:    ") + got + "\n  expected: " + kExpectedImpl);
}

VTEST(tier_handlers_call_what_the_interpreter_calls) {
  using sass::tier::Form;
  const std::string src = strip_comments(read_file(std::string(VGPU_SOURCE_DIR) + "/src/sass/tier_ops.inc"));
  // The handler of each form, from tier_handler_for's switch.
  std::map<std::string, std::string> handler_of;   // form name -> function name
  for (size_t at = 0; (at = src.find("case F::", at)) != std::string::npos;) {
    const size_t name_end = src.find(':', at + 8);
    const std::string en = src.substr(at + 8, name_end - at - 8);
    const size_t r = src.find("return &h_", name_end);
    const size_t next_case = src.find("case F::", name_end);
    if (r != std::string::npos && (next_case == std::string::npos || r < next_case) && src.compare(name_end, 2, ": ") == 0) {
      const size_t e = src.find(';', r);
      std::string low = en;
      for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      handler_of[low] = src.substr(r + 8, e - r - 8);
    }
    at = name_end;
  }
  VCHECK(handler_of.size() > 30);
  // The text of each handler.
  const auto body_of = [&](std::string fn) {
    fn = fn.substr(0, fn.find('<'));   // (a template's arguments)
    size_t b = src.find("TIER_HANDLER(" + fn + ")");
    if (b == std::string::npos) b = src.find("void " + fn + "(");
    if (b == std::string::npos) b = src.find("void " + fn + "(");
    if (b == std::string::npos) throw vtest::Failure("no handler " + fn);
    // (a handler ends at the first closing brace in the first column)
    const size_t close = src.find("\n}", b);
    const size_t stop = close == std::string::npos ? src.size() : close + 2;
    return src.substr(b, stop - b);
  };
  static const char* const kScalarFloat[] = {"as_f32(",   "f32_bits(", "ftz(",       "std::fabs",   "std::sin",      "std::cos",       "std::exp2",
                                             "std::log2", "std::tanh", "std::sqrt",  "std::nearbyint", "std::floor", "std::ceil",     "std::trunc",
                                             "std::fma",  "__builtin_fma", "static_cast<float>", "static_cast<double>", "f32_to_bf16(", "f32_to_half(",
                                             "half_to_f32(", "bf16_to_f32(", "f64_to_half(", "float_cmp(", "narrow_core(", "narrow_from_",
                                             "fma_round_odd(", "dop_nan("};
  for (unsigned f = 1; f < static_cast<unsigned>(Form::Count_); ++f) {
    const std::string name = sass::tier::form_name(static_cast<Form>(f));
    const auto& fi = sass::tier::form_impl(static_cast<Form>(f));
    const auto it = handler_of.find(name);
    if (it == handler_of.end()) {   // run by tier_run itself: control flow only
      VCHECK(fi.impl == sass::tier::Impl::Own);
      continue;
    }
    const std::string body = body_of(it->second);
    VCHECK(body.size() > 20);
    for (const char* bad : kScalarFloat)
      if (body.find(bad) != std::string::npos)
        throw vtest::Failure("handler " + it->second + " (form " + name + ") contains `" + bad + "`: a result rule written in the tier; call the "
                             "interpreter's kernel or code instead (see tests/unit/test_tier.cpp)");
    if (fi.impl == sass::tier::Impl::Kernel && body.find("sk->") == std::string::npos && body.find("prmt(") == std::string::npos)
      throw vtest::Failure("handler " + it->second + " is declared a kernel form but calls no SIMD kernel");
    if (fi.impl == sass::tier::Impl::Interp && body.find("tier_float_op(") == std::string::npos)
      throw vtest::Failure("handler " + it->second + " is declared an interpreter form but does not call it");
    // (HMMA: which sum a cubin gets is decided in one place, Runner::hmma_kernel_kind, which exec_mma and this handler both call.)
    if (name == "hmma" && body.find("hmma_kernel_kind(") == std::string::npos)
      throw vtest::Failure("the HMMA handler does not choose its sum with Runner::hmma_kernel_kind, as exec_mma does");
  }
}

// The shapes of a shuffle with the same lane and clamp in all 32 lanes (sass::tier::shfl_shape) against the per-lane rule exec_warp and the
// tier's general handler use: for every mode, lanes 0 to 40 and clamp words with every clamp and segment mask, the shape moves every lane's
// word where the rule says and its in-range predicate is the rule's -- or the shape says it knows none.
VTEST(tier_shuffle_shapes_move_what_the_per_lane_rule_moves) {
  using sass::tier::ShflShape;
  size_t shaped = 0, total = 0;
  for (unsigned mode = 0; mode < 4; ++mode)
    for (uint32_t b = 0; b < 41; ++b)
      for (uint32_t clamp = 0; clamp < 32; ++clamp)
        for (uint32_t seg = 0; seg < 32; ++seg) {
          const uint32_t cc = clamp | (seg << 8) | (seg == 7 ? 0xdead0000u : 0);   // (bits that are neither field are ignored)
          ShflShape sh;
          ++total;
          if (!sass::tier::shfl_shape(mode, b, cc, sh)) {
            VCHECK(sh.kind == ShflShape::None);
            continue;
          }
          ++shaped;
          uint32_t src[32], in_mask = 0;
          for (uint32_t l = 0; l < 32; ++l) {
            const uint32_t maxl = (l & seg) | (clamp & ~seg), minl = l & seg;
            uint32_t j;
            bool in;
            switch (mode) {
              case 0: j = minl | (b & ~seg & 0x1f); in = j <= maxl; break;
              case 1: j = l - b; in = static_cast<int32_t>(j) >= static_cast<int32_t>(maxl); break;
              case 2: j = l + b; in = j <= maxl; break;
              default: j = l ^ b; in = j <= maxl; break;
            }
            if (!in) j = l;
            src[l] = j & 31;
            in_mask |= static_cast<uint32_t>(in) << l;
          }
          VCHECK(sh.in == in_mask);
          for (uint32_t l = 0; l < 32; ++l) {
            uint32_t got = l;   // (a lane out of range keeps its own word)
            switch (sh.kind) {
              case ShflShape::Splat: got = sh.x; break;
              case ShflShape::Butterfly: got = l ^ sh.x; break;
              case ShflShape::Down: got = ((sh.in >> l) & 1) ? (l + sh.x) & 31 : l; break;
              case ShflShape::Up: got = ((sh.in >> l) & 1) ? (l - sh.x) & 31 : l; break;
              default: break;
            }
            VCHECK(got == src[l]);
          }
        }
  VCHECK(shaped > total / 100);   // (not vacuous: the full-width shuffles are shaped)
}

// MOVM.16.MT88 (the tier's movm_mt88) against exec_mma's definition, lane by lane: lane 4g+t holds row g of an 8x8 matrix of halves (columns 2t and
// 2t+1); the answer's lane 4g+t holds column g, rows 2t (low half) and 2t+1. Random warps, and the patterns that would hide a swapped pair of
// halves (every half its own number; one lane set; zeros), and the transpose twice is the matrix.
VTEST(movm_mt88_is_the_transpose_the_interpreter_makes) {
  uint64_t x = 0x9e3779b97f4a7c15ull;
  const auto next = [&] { x ^= x << 13, x ^= x >> 7, x ^= x << 17; return x; };
  const auto reference = [](const uint32_t* src, uint32_t* out) {
    uint16_t m[8][8];
    for (unsigned l = 0; l < 32; ++l) {
      m[l / 4][2 * (l % 4)] = static_cast<uint16_t>(src[l]);
      m[l / 4][2 * (l % 4) + 1] = static_cast<uint16_t>(src[l] >> 16);
    }
    for (unsigned l = 0; l < 32; ++l) {
      const unsigned g = l / 4, t = l % 4;
      out[l] = m[2 * t][g] | (static_cast<uint32_t>(m[2 * t + 1][g]) << 16);
    }
  };
  for (unsigned it = 0; it < 20000; ++it) {
    uint32_t in[32], got[32], want[32], back[32];
    for (unsigned l = 0; l < 32; ++l) in[l] = it == 0 ? 0 : it == 1 ? (2 * l) | ((2 * l + 1) << 16) : static_cast<uint32_t>(next());
    sass::tier::movm_mt88(in, got);
    reference(in, want);
    VCHECK(std::memcmp(got, want, sizeof got) == 0);
    sass::tier::movm_mt88(got, back);
    VCHECK(std::memcmp(back, in, sizeof back) == 0);
  }
}

// The closed form of a fragment tile's sectors (tier::tile_rows, tier::tile_sectors: what h_global counts for a warp of 8 rows of 16 bytes on one pitch)
// against the memory counters' own count of the same 32 addresses, over pitches from 64 bytes to 1 MiB, every 4-byte-aligned base (a row that
// crosses a sector end among them), and against what the detection must refuse: a pitch under 64, a lane out of place, a misaligned base.
VTEST(a_fragment_tiles_sectors_are_what_the_counters_count) {
  uint64_t x = 0x1234567899abcdefull;
  const auto next = [&] { x ^= x << 13, x ^= x >> 7, x ^= x << 17; return x; };
  unsigned seen = 0, crossing = 0;
  for (unsigned it = 0; it < 200000; ++it) {
    const uint64_t stride = 4 * (16 + next() % ((it % 4 == 0 ? 1u << 18 : 512u) - 16));   // 64 bytes up
    const uint64_t a0 = (next() % (uint64_t{1} << 40)) & ~uint64_t{3};
    uint64_t a[32];
    for (unsigned l = 0; l < 32; ++l) a[l] = a0 + (l / 4) * stride + 4 * (l % 4);
    uint64_t s = 0;
    VCHECK(sass::tier::tile_rows(a, s) && s == stride);
    const uint64_t counted = exec::memcount::distinct_sectors_uncapped(a, 0xffffffffull, 32, 4);
    VCHECK(sass::tier::tile_sectors(a) == counted);
    VCHECK(sass::tier::tile_sectors_at(a0, stride) == counted);   // (the same from the first address and the pitch)
    // tile_ok: the tile_rows conditions on a0 and the pitch, and no byte of the tile in the constant window; a window placed on the tile's last byte, one past it, or its first byte
    {
      const uint64_t last = a0 + 7 * stride + 15;
      VCHECK(sass::tier::tile_ok(a0, stride, a0 + 7 * stride + 16 + (next() % 5000)));        // window above the tile
      VCHECK(sass::tier::tile_ok(a0, stride, a0 + 7 * stride + 16));                          // window right after the last byte
      VCHECK(!sass::tier::tile_ok(a0, stride, last));                                         // window starts on the last byte
      VCHECK(!sass::tier::tile_ok(a0, stride, a0));                                           // window starts on the first byte
      VCHECK(!sass::tier::tile_ok(a0, stride, a0 - (next() % 4096)));                         // window starts below the tile and covers it
      if (a0 > (uint64_t{1} << 32) + 16) VCHECK(sass::tier::tile_ok(a0, stride, a0 - (uint64_t{1} << 32)));   // window ends right before a0
      VCHECK(!sass::tier::tile_ok(a0 + 1, stride, a0 + 7 * stride + 4096));                   // misaligned base
    }
    ++seen;
    crossing += ((a0 + 15) >> 5) != (a0 >> 5);
    // one lane moved: not a tile
    uint64_t b[32];
    std::memcpy(b, a, sizeof b);
    b[next() % 32] += 4 * (1 + next() % 3);
    VCHECK(!sass::tier::tile_rows(b, s));
  }
  VCHECK(seen == 200000 && crossing > 10000);
  uint64_t a[32], s = 0;
  for (unsigned l = 0; l < 32; ++l) a[l] = 4096 + (l / 4) * 32 + 4 * (l % 4);   // pitch 32: sectors are shared, so not taken
  VCHECK(!sass::tier::tile_rows(a, s));
  for (unsigned l = 0; l < 32; ++l) a[l] = 4098 + (l / 4) * 128 + 4 * (l % 4);  // misaligned
  VCHECK(!sass::tier::tile_rows(a, s));
  VCHECK(!sass::tier::tile_ok(4096, 32, 1ull << 40) && !sass::tier::tile_ok(4096, 4 + (1u << 20), 1ull << 40) && !sass::tier::tile_ok(4096, 6, 1ull << 40));
}

VTEST_MAIN
