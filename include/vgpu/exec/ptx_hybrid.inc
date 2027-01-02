// Turbo (patch 0051, docs/ptx-hybrid.md): the PTX hybrid, translated host code for the long tail of PTX kernels, run INSIDE the
// interpreter. Included by src/exec/interpreter.cpp at file scope after the host-kernel files (0031, 0040, 0046).
//
// Round 19's prototype (patch 0045, branch r19-ptxtr, docs/ptx-translator.md) translated a whole kernel to C++ and ran it instead of the
// interpreter, with its own copy of the scheduler, barriers and paths, and refused any kernel with one instruction outside its set
// (1.2% of Ollama's kernels). This file keeps the prototype's per-instruction rules and turns the design around:
//
//   * THE INTERPRETER STAYS THE DRIVER. Its warp loop (run_warp_until_yield) asks ptxhyb::enter() where it would ask run_micro_batch():
//     a warp on one path, at a pc whose instruction has inline code, runs the kernel's translated code from that pc on the interpreter's
//     own Warp (its register files, predicates and written flags, in place). Scheduling, divergence, barriers, the store gate, turns,
//     exits and errors stay the interpreter's code.
//   * EVERY INSTRUCTION IS COVERED. One without inline code (a form not translated yet: div, ex2.approx, cvt.rn.f16.f32, atomics, mma,
//     bar.sync, ret, ...) is a CALL-OUT: the translated code hands that one instruction to the interpreter (exactly the loop's dispatch:
//     exec_micro, step_mem, fast_path or step) on the same warp, and carries on at the next pc if the warp is still on one path, ready,
//     at pc + 1; otherwise (a branch that split the warp, a barrier, an exit, a yield) the region ends and the loop takes over from the
//     state the interpreter left. Nothing is "refused for the whole kernel"; the inline set only decides the speed.
//   * BOOKKEEPING IS run_micro_batch's: steps, the step budget, the slice, progress reports, the clock, instructions and thread
//     instructions, a yield on a backward branch after kLongTurn, all counted as the loop counts them (a region is a compiled batch).
//
// SAME BITS, how: each inline instruction is the interpreter's rule for it (the prototype's rules: NaN results canonical, .ftz, PTX min/
// max NaN rules, shift clamps, int-to-float through double, exact cvt.f32.f16, dp4a byte products, the shuffle arithmetic of
// micro_shfl32's fast form), compiled with -ffp-contract=off and without -ffast-math; a register or guard predicate nothing has written
// is a call-out (the interpreter reads zeros or reports it); a global access is a plain relaxed access of one 64 KiB chunk of an
// ordinary allocation (MemoryManager::view_window, what load_batch/store_batch do there) when every active lane falls in it, else a
// call-out (the engine's own path and errors); shared memory is the block's buffer when every lane is inside it, else a call-out; a
// global store while the warp's store gate is armed ends the region before it (the loop ends the turn there). And the first launch(es)
// of every translated kernel are CHECKED: each inline instruction runs translated, its results are put aside, the warp is put back and
// the interpreter runs the instruction, and the two must agree on every destination lane, every stored byte and the next pc; the
// interpreter's result is the one kept, and any difference turns the kernel's translation off for the process (logged).
//
// NOT REPRODUCED: the launch's per-class and per-opcode instruction counts and its memory counters (instructions and thread
// instructions are exact). So a diagnostic that reads them keeps the interpreter (ptxk::diagnostic_on, as for patch 0031).
//
// WHERE THE CODE COMES FROM (no compiler at run time in the product): the translation of a kernel is a pure function of its PTX (and of
// this file's version). The product ships a PACK: a shared object built at build time from a corpus of known kernels (Ollama's
// ggml-cuda kernels, Triton builds), looked up by a hash of the generated source (VGPU_TURBO_PTXHYB_PACK, default
// libvgpu_ptxhyb_pack.so next to the library). A kernel not in the pack stays in the interpreter, unless VGPU_TURBO_PTXHYB_JIT=1 lets a
// C++ compiler on the machine translate it (in the background; cached in $HOME/.cache/pantheonsim-ptxhyb): a developer option.
//
// Switches: VGPU_TURBO_PTXHYB=0 off (default on in turbo, never in simple mode); =profile only logs launches (the baseline of a coverage
// run). VGPU_TURBO_PTXHYB_JIT=1 (background) or =sync, VGPU_TURBO_PTXHYB_CXX, VGPU_TURBO_PTXHYB_OPT (default -O2), VGPU_TURBO_PTXHYB_CACHE;
// VGPU_TURBO_PTXHYB_CHECK=<n>|all|0 (launches checked per kernel, default 1; in a checked launch the warps of its first
// VGPU_TURBO_PTXHYB_CHECK_BLOCKS=<n>|all blocks, default 64, and of its last 8 are checked, the others run translated),
// VGPU_TURBO_PTXHYB_ONLY=<text> (kernels whose name contains it), VGPU_TURBO_PTXHYB_MAX=<instructions> (largest kernel translated,
// default 6000), VGPU_TURBO_PTXHYB_TRACE=1 (a tally at exit), VGPU_TURBO_PTXHYB_LOG=<file> (a line per launch: the coverage data of
// docs/ptx-hybrid.md).

namespace ptxhyb {

// ---- the interface between the engine and translated code (abi_text() repeats it for the generated source) ----------------------------

struct Tlb {
  uint64_t lo, hi;
  uint8_t* host;
};
struct Ctx;
using CalloutFn = int (*)(Ctx*, uint64_t pc, uint64_t n);
using WindowFn = int (*)(void*, uint64_t, uint64_t*, uint64_t*, uint8_t**);
constexpr uint32_t kRec = 128;   // stores one checked instruction can make (4 elements x 32 lanes)
struct Ctx {
  uint32_t (*r32)[64];
  uint64_t (*r64)[64];
  uint64_t* p;
  uint8_t* w32;
  uint8_t* w64;
  const uint32_t* tid[3];
  const uint8_t* params;
  const uint32_t* param_off;
  const uint32_t* param_size;
  uint8_t* shared;   // null: every shared access is a call-out
  uint64_t shared_size;
  uint32_t ctaid[3], ntid[3], nctaid[3], pad0;
  Tlb* T;
  void* mem;
  WindowFn window;
  CalloutFn callout;
  void* eng;
  uint64_t pc, mask, lim, steps0, turn_start, n, next;
  uint32_t store_gate, yield, took, nrec;
  uint64_t rec_a[kRec], rec_v[kRec];
  uint32_t rec_sz[kRec];   // bytes, | 0x100 for a shared store
};
using RunFn = void (*)(Ctx*);
using OneFn = int (*)(Ctx*, uint64_t);
constexpr uint32_t kAbiVersion = 1;
constexpr const char* kGenVersion = "ptxhyb-gen-1";   // part of every key: a change of the emitter changes every key

inline std::string abi_text() {
  std::string t = R"(#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <bit>
#include <atomic>
typedef uint64_t Mask;
struct Tlb { uint64_t lo, hi; uint8_t* host; };
struct Ctx;
typedef int (*CalloutFn)(Ctx*, uint64_t, uint64_t);
typedef int (*WindowFn)(void*, uint64_t, uint64_t*, uint64_t*, uint8_t**);
struct Ctx {
  uint32_t (*r32)[64]; uint64_t (*r64)[64]; uint64_t* p; uint8_t* w32; uint8_t* w64; const uint32_t* tid[3];
  const uint8_t* params; const uint32_t* param_off; const uint32_t* param_size; uint8_t* shared; uint64_t shared_size;
  uint32_t ctaid[3], ntid[3], nctaid[3], pad0; Tlb* T; void* mem; WindowFn window; CalloutFn callout; void* eng;
  uint64_t pc, mask, lim, steps0, turn_start, n, next; uint32_t store_gate, yield, took, nrec;
  uint64_t rec_a[128], rec_v[128]; uint32_t rec_sz[128];
};
)";
  t += "static_assert(sizeof(Ctx) == " + std::to_string(sizeof(Ctx)) + ", \"ptxhyb ABI\");\n";
  t += R"(static constexpr uint64_t kLongTurn = uint64_t{1} << 16;
// ---- the engine's rules on bits (the prototype's, docs/ptx-translator.md) -------------------------------------------------------------
static inline float F(uint32_t u) { return std::bit_cast<float>(u); }
static inline uint32_t U(float f) { return std::bit_cast<uint32_t>(f); }
static inline uint32_t canon32(float r) { return r != r ? 0x7FFFFFFFu : U(r); }
static inline uint32_t flush32(uint32_t x) { return (x & 0x7F800000u) == 0 ? (x & 0x80000000u) : x; }
static inline bool isnan32(uint32_t x) { return (x & 0x7FFFFFFFu) > 0x7F800000u; }
static inline uint32_t pmin32(uint32_t a, uint32_t b) {
  const float x = F(a), y = F(b);
  if (x != x && y != y) return 0x7FFFFFFFu;
  if (x != x) return b;
  if (y != y) return a;
  if (x == y) return (a | b) & 0x80000000u ? (a | 0x80000000u) : a;
  return x < y ? a : b;
}
static inline uint32_t pmax32(uint32_t a, uint32_t b) {
  const float x = F(a), y = F(b);
  if (x != x && y != y) return 0x7FFFFFFFu;
  if (x != x) return b;
  if (y != y) return a;
  if (x == y) return a & b & 0x80000000u ? a : (a & 0x7FFFFFFFu);
  return x > y ? a : b;
}
static inline uint32_t fbin32(int op, uint32_t a, uint32_t b, bool nanp) {
  if (nanp && (op == 3 || op == 4) && (isnan32(a) || isnan32(b))) return 0x7FFFFFFFu;
  switch (op) {
    case 0: return canon32(F(a) + F(b));
    case 1: return canon32(F(a) - F(b));
    case 2: return canon32(F(a) * F(b));
    case 3: return pmin32(a, b);
    case 4: return pmax32(a, b);
    default: return canon32(F(a) / F(b));
  }
}
static inline uint32_t fsign32(uint32_t x, bool ftz, bool negate) {
  if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x7FFFFFu)) return 0x7FFFFFFFu;
  if (ftz && (x & 0x7F800000u) == 0) x &= 0x80000000u;
  return negate ? x ^ 0x80000000u : x & 0x7FFFFFFFu;
}
static inline uint32_t h2f(uint32_t h) {
  h &= 0xFFFFu;
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
  if (e == 0x1F) return m ? 0x7FFFFFFFu : (s | 0x7F800000u);
  if (e) return s | ((e + 112u) << 23) | (m << 13);
  return s | U(static_cast<float>(m) * 0x1p-24f);
}
template <bool as, bool bs>
static inline uint32_t dp4a(uint32_t a, uint32_t b, uint32_t c) {
  auto x = [](uint32_t v, int k, bool sg) { const uint32_t b8 = (v >> (k * 8)) & 0xFFu; return sg ? static_cast<int32_t>(static_cast<int8_t>(b8)) : static_cast<int32_t>(b8); };
  return c + static_cast<uint32_t>(x(a, 0, as) * x(b, 0, bs)) + static_cast<uint32_t>(x(a, 1, as) * x(b, 1, bs)) +
         static_cast<uint32_t>(x(a, 2, as) * x(b, 2, bs)) + static_cast<uint32_t>(x(a, 3, as) * x(b, 3, bs));
}
static inline uint64_t ldp(const uint8_t* p, uint32_t size) {
  uint64_t v = 0;
  std::memcpy(&v, p, size);
  return v;
}
// All 32 lanes into a temporary first, so the loops vectorise when the destination is also a source; the masked copy is a select.
#define BLEND(D, ...) do { using T_ = std::remove_reference_t<decltype((D)[0])>; T_ t_[32]; for (int l = 0; l < 32; ++l) t_[l] = (__VA_ARGS__); \
  if (mm == 0xFFFFFFFFull) { for (int l = 0; l < 32; ++l) (D)[l] = t_[l]; } else for (int l = 0; l < 32; ++l) (D)[l] = ((mm >> l) & 1) ? t_[l] : (D)[l]; } while (0)
static inline uint64_t rd(const uint8_t* p, uint32_t size) {
  switch (size) {
    case 1: return __atomic_load_n(p, __ATOMIC_RELAXED);
    case 2: return __atomic_load_n(reinterpret_cast<const uint16_t*>(p), __ATOMIC_RELAXED);
    case 4: return __atomic_load_n(reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED);
    default: return __atomic_load_n(reinterpret_cast<const uint64_t*>(p), __ATOMIC_RELAXED);
  }
}
static inline void wr(uint8_t* p, uint32_t size, uint64_t v) {
  switch (size) {
    case 1: __atomic_store_n(p, uint8_t(v), __ATOMIC_RELAXED); break;
    case 2: __atomic_store_n(reinterpret_cast<uint16_t*>(p), uint16_t(v), __ATOMIC_RELAXED); break;
    case 4: __atomic_store_n(reinterpret_cast<uint32_t*>(p), uint32_t(v), __ATOMIC_RELAXED); break;
    default: __atomic_store_n(reinterpret_cast<uint64_t*>(p), v, __ATOMIC_RELAXED); break;
  }
}
// Whether every active lane's `bytes` lie in the instruction's remembered chunk, naturally aligned; refills it once from the first lane.
static inline bool in_window(Ctx* s, Tlb& t, const uint64_t* A, Mask mm, uint32_t bytes, uint32_t align) {
  uint64_t a_lo = ~uint64_t{0}, a_hi = 0, a_or = 0;
  for (int l = 0; l < 32; ++l) {
    const bool on = (mm >> l) & 1;
    a_lo = on && A[l] < a_lo ? A[l] : a_lo; a_hi = on && A[l] > a_hi ? A[l] : a_hi; a_or |= on ? A[l] : 0;
  }
  if ((a_or & (align - 1)) != 0 || a_hi + bytes < a_hi) return false;
  if (a_lo >= t.lo && a_hi + bytes <= t.hi) return true;
  const uint64_t a0 = A[__builtin_ctzll(mm)];
  if (!s->window(s->mem, a0, &t.lo, &t.hi, &t.host)) { t.lo = t.hi = 0; return false; }
  return a_lo >= t.lo && a_hi + bytes <= t.hi;
}
template <uint32_t size, uint32_t nvec>
static inline bool ldg(Ctx* s, Tlb& t, const uint64_t* A, Mask mm, uint64_t* V) {
  if (!in_window(s, t, A, mm, size * nvec, size)) return false;
  for (int l = 0; l < 32; ++l)
    if ((mm >> l) & 1) {
      const uint8_t* q = t.host + (A[l] - t.lo);
      for (uint32_t e = 0; e < nvec; ++e) V[l * nvec + e] = rd(q + e * size, size);
    }
  return true;
}
template <uint32_t size, uint32_t nvec>
static inline bool stg(Ctx* s, Tlb& t, const uint64_t* A, Mask mm, const uint64_t* V) {
  if (!in_window(s, t, A, mm, size * nvec, size)) return false;
  for (int l = 0; l < 32; ++l)
    if ((mm >> l) & 1) {
      uint8_t* q = t.host + (A[l] - t.lo);
      for (uint32_t e = 0; e < nvec; ++e) wr(q + e * size, size, V[l * nvec + e]);
    }
  return true;
}
template <uint32_t size, uint32_t nvec>
static inline bool sh_inside(const Ctx* s, const uint64_t* A, Mask mm) {
  if (!s->shared) return false;
  bool ok = true;
  for (int l = 0; l < 32; ++l)
    if ((mm >> l) & 1) ok &= A[l] <= s->shared_size && s->shared_size - A[l] >= uint64_t{size} * nvec;
  return ok;
}
template <uint32_t size, uint32_t nvec>
static inline bool lds(Ctx* s, const uint64_t* A, Mask mm, uint64_t* V) {
  if (!sh_inside<size, nvec>(s, A, mm)) return false;
  for (int l = 0; l < 32; ++l)
    if ((mm >> l) & 1)
      for (uint32_t e = 0; e < nvec; ++e) {
        uint64_t v = 0;
        std::memcpy(&v, s->shared + A[l] + e * size, size);
        V[l * nvec + e] = v;
      }
  return true;
}
template <uint32_t size, uint32_t nvec>
static inline bool sts(Ctx* s, const uint64_t* A, Mask mm, const uint64_t* V) {
  if (!sh_inside<size, nvec>(s, A, mm)) return false;
  for (int l = 0; l < 32; ++l)
    if ((mm >> l) & 1)
      for (uint32_t e = 0; e < nvec; ++e) std::memcpy(s->shared + A[l] + e * size, &V[l * nvec + e], size);
  return true;
}
// The checked form of a store (one()): the same tests, the values put aside for the engine to compare with what the interpreter stores.
template <uint32_t size, uint32_t nvec>
static inline bool recg(Ctx* s, Tlb& t, const uint64_t* A, Mask mm, const uint64_t* V) {
  if (!in_window(s, t, A, mm, size * nvec, size)) return false;
  for (int l = 0; l < 32; ++l)
    if ((mm >> l) & 1)
      for (uint32_t e = 0; e < nvec && s->nrec < 128; ++e) {
        s->rec_a[s->nrec] = A[l] + e * size; s->rec_v[s->nrec] = V[l * nvec + e]; s->rec_sz[s->nrec++] = size;
      }
  return true;
}
template <uint32_t size, uint32_t nvec>
static inline bool recs(Ctx* s, const uint64_t* A, Mask mm, const uint64_t* V) {
  if (!sh_inside<size, nvec>(s, A, mm)) return false;
  for (int l = 0; l < 32; ++l)
    if ((mm >> l) & 1)
      for (uint32_t e = 0; e < nvec && s->nrec < 128; ++e) {
        s->rec_a[s->nrec] = A[l] + e * size; s->rec_v[s->nrec] = V[l * nvec + e]; s->rec_sz[s->nrec++] = size | 0x100u;
      }
  return true;
}
)";
  return t;
}

// ---- the emitter ------------------------------------------------------------------------------------------------------------------------

struct Use {
  char file;   // 'n' narrow register, 'w' wide register, 'p' predicate (by its index in Warp::preds)
  uint32_t id;
  bool write;
};

// What the emitter makes of a kernel: the source of its translation (without the namespace that names it), and per pc whether the
// instruction has inline code and which registers it writes (the checked launch saves and compares those).
struct Translation {
  std::string body;
  uint64_t key = 0;
  std::vector<uint8_t> inline_at;
  std::vector<std::vector<Use>> writes;
  size_t inline_count = 0;
  std::map<std::string, size_t> callout_forms;   // mnemonic -> static count, for the coverage notes
};

inline uint64_t fnv(const std::string& s, uint64_t h = 0xcbf29ce484222325ull) {
  for (unsigned char c : s) h = (h ^ c) * 0x100000001b3ull;
  return h;
}
inline std::string hex16(uint64_t v) {
  char b[24];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
  return b;
}

class Emitter {
 public:
  explicit Emitter(const ptx::EntryFn& fn) : fn_(fn) {}

  // False (with why()) only for a kernel the hybrid does not take at all; any single instruction it cannot inline is a call-out.
  bool run(Translation& t) {
    if (fn_.is_device_func) return no("a device function");
    if (fn_.micro.size() != fn_.body.size()) return no("no pre-decoded form");
    const size_t n = fn_.body.size();
    uses_.assign(n, {});
    t.inline_at.assign(n, 0);
    t.writes.assign(n, {});
    std::vector<std::string> code(n);
    for (size_t pc = 0; pc < n; ++pc) {
      pc_ = pc;
      why_.clear();
      std::string s;
      if (instr(fn_.body[pc], fn_.micro[pc], s)) {
        // A register or predicate nothing has written yet: the interpreter's (zeros, or its error).
        std::string chk;
        std::set<std::string> seen;
        for (const Use& u : uses_[pc])
          if (!u.write) {
            const std::string f = flag(u);
            if (seen.insert(f).second) chk += (chk.empty() ? "" : " || ") + std::string("!") + f;
          }
        code[pc] = (chk.empty() ? std::string() : "if (" + chk + ") CALLOUT(" + std::to_string(pc) + "); ") + s;
        t.inline_at[pc] = 1;
        ++t.inline_count;
        for (const Use& u : uses_[pc])
          if (u.write) t.writes[pc].push_back(u);
      } else {
        code[pc] = "CALLOUT(" + std::to_string(pc) + ");";
        std::string m = fn_.body[pc].text;
        if (!m.empty() && m[0] == '@') m = m.substr(std::min(m.size(), m.find_first_of(" \t") + 1));
        ++t.callout_forms[m.substr(0, m.find_first_of(" \t"))];
      }
    }
    t.body = assemble(code);
    t.key = fnv(t.body, fnv(std::string(kGenVersion) + abi_text()));
    return true;
  }
  const std::string& why() const { return why_; }

 private:
  const ptx::EntryFn& fn_;
  std::string why_;
  size_t pc_ = 0;
  std::vector<std::vector<Use>> uses_;
  uint32_t mem_sites_ = 0;

  bool no(const std::string& w) {
    why_ = w;
    return false;
  }
  std::string flag(const Use& u) const {
    if (u.file == 'n') return "w32[" + std::to_string(u.id) + "]";
    if (u.file == 'w') return "w64[" + std::to_string(u.id) + "]";
    return u.id < fn_.num_regs32 ? "w32[" + std::to_string(u.id) + "]" : "w64[" + std::to_string(u.id - fn_.num_regs32) + "]";
  }
  void use(char f, uint32_t id, bool write) { uses_[pc_].push_back({f, id, write}); }
  static std::string hex(uint64_t v) {
    char b[32];
    std::snprintf(b, sizeof b, "0x%llxull", static_cast<unsigned long long>(v));
    return b;
  }
  std::string K() const { return std::to_string(pc_); }
  std::string n32(uint32_t id) {
    use('n', id, false);
    return "r32[" + std::to_string(id) + "][l]";
  }
  std::string w64(uint32_t id) {
    use('w', id, false);
    return "r64[" + std::to_string(id) + "][l]";
  }
  std::string pred(uint32_t idx) {
    use('p', idx, false);
    return "p[" + std::to_string(idx) + "]";
  }
  std::string msrc(const ptx::MicroOp& u, unsigned i) {
    if (u.src_imm >> i & 1) return "uint32_t(" + hex(u.src[i]) + ")";
    return n32(u.src[i]);
  }
  std::string msrc64(const ptx::MicroOp& u, unsigned i) {
    if (u.src_imm >> i & 1) return "uint64_t(" + hex(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(u.src[i])))) + ")";
    if (u.src_imm >> (3 + i) & 1) return w64(u.src[i]);
    return "uint64_t(" + n32(u.src[i]) + ")";
  }
  // The destination written over the lanes `mm`, and its written flag (only when some lane is written: the code is inside `if (mm)`).
  std::string set32(uint32_t id, const std::string& e) {
    use('n', id, true);
    const std::string i = std::to_string(id);   // (dst32: a first write that leaves lanes out zeroes the register first; a full one zeroes nothing)
    return "if (!w32[" + i + "] && mm != 0xFFFFFFFFull) std::memset(r32[" + i + "], 0, sizeof r32[0]); BLEND(r32[" + i + "], " + e + "); w32[" + i + "] = 1;";
  }
  std::string set64(uint32_t id, const std::string& e) {
    use('w', id, true);
    const std::string i = std::to_string(id);
    return "if (!w64[" + i + "] && mm != 0xFFFFFFFFull) std::memset(r64[" + i + "], 0, sizeof r64[0]); BLEND(r64[" + i + "], " + e + "); w64[" + i + "] = 1;";
  }
  std::string setp(uint32_t idx, const std::string& cond) {
    use('p', idx, true);
    return "{ Mask r_ = 0; for (int l = 0; l < 32; ++l) r_ |= Mask((" + cond + ") ? 1u : 0u) << l; p[" + std::to_string(idx) + "] = (p[" +
           std::to_string(idx) + "] & ~mm) | (r_ & mm); " + flag({'p', idx, true}) + " = 1; }";
  }
  bool operand(const ptx::Operand& op, bool wide, std::string& out) {
    if (const auto* r = std::get_if<ptx::RegOperand>(&op)) {
      if (r->reg.wide) out = wide ? w64(r->reg.id) : "uint32_t(" + w64(r->reg.id) + ")";
      else out = wide ? "uint64_t(" + n32(r->reg.id) + ")" : n32(r->reg.id);
      return true;
    }
    if (const auto* i = std::get_if<ptx::ImmInt>(&op)) {
      out = wide ? "uint64_t(" + hex(static_cast<uint64_t>(i->value)) + ")" : "uint32_t(" + hex(static_cast<uint32_t>(i->value)) + ")";
      return true;
    }
    if (const auto* f = std::get_if<ptx::ImmFloatBits>(&op)) {
      out = wide ? "uint64_t(" + hex(f->bits) + ")" : "uint32_t(" + hex(static_cast<uint32_t>(f->bits)) + ")";
      return true;
    }
    return no("an operand kind");
  }
  uint32_t pred_index(const ptx::Reg& r) const { return r.wide ? fn_.num_regs32 + r.id : r.id; }
  std::string guard_ast(const ptx::Instr& ins) {
    if (!ins.has_pred) return "const Mask mm = m;";
    return std::string("const Mask mm = m & ") + (ins.pred_negated ? "~" : "") + pred(pred_index(ins.pred)) + ";";
  }
  std::string guard_micro(const ptx::MicroOp& u) {
    if (!(u.flags & ptx::MicroOp::kHasPred)) return "const Mask mm = m;";
    return std::string("const Mask mm = m & ") + (u.flags & ptx::MicroOp::kPredNeg ? "~" : "") + pred(u.pred) + ";";
  }

  // ---- one instruction: true with its inline code, false for a call-out ----
  bool instr(const ptx::Instr& ins, const ptx::MicroOp& u, std::string& s) {
    using MO = ptx::MicroOp;
    if (const auto* op = std::get_if<ptx::OpBra>(&ins.op)) return bra(ins, *op, s);
    if (const auto* op = std::get_if<ptx::OpLd>(&ins.op)) {
      if (u.kind == MO::LdParam) return micro(ins, u, s);
      return ld(ins, *op, s);
    }
    if (const auto* op = std::get_if<ptx::OpSt>(&ins.op)) return st(ins, *op, s);
    if (u.kind != MO::None && u.kind != MO::Bra) return micro(ins, u, s);
    if (const auto* op = std::get_if<ptx::OpFloatBin>(&ins.op)) return float_bin(ins, *op, s);
    if (const auto* op = std::get_if<ptx::OpMov>(&ins.op)) return mov_symbol(ins, *op, s);
    if (const auto* op = std::get_if<ptx::OpCvta>(&ins.op)) {
      if (op->space != ptx::Space::Global) return no("cvta to or from .shared/.local/.param");
      std::string v;
      if (!operand(op->src, op->dst.wide, v)) return false;
      s = guard_ast(ins) + " if (mm) { " + (op->dst.wide ? set64(op->dst.id, v) : set32(op->dst.id, v)) + " }";
      return true;
    }
    if (std::holds_alternative<ptx::OpNop>(ins.op)) {
      s = "";
      return true;
    }
    return no("not inlined");
  }

  bool micro(const ptx::Instr& ins, const ptx::MicroOp& u, std::string& s) {
    using MO = ptx::MicroOp;
    const bool sig = u.flags & MO::kSigned;
    std::string body;
    switch (u.kind) {
      case MO::Int32: {
        const auto op = static_cast<ptx::IntBinOp>(u.sub);
        const std::string a = msrc(u, 0), b = msrc(u, 1);
        std::string e;
        switch (op) {
          case ptx::IntBinOp::Add: e = a + " + " + b; break;
          case ptx::IntBinOp::Sub: e = a + " - " + b; break;
          case ptx::IntBinOp::Mul: e = a + " * " + b; break;
          case ptx::IntBinOp::And: e = a + " & " + b; break;
          case ptx::IntBinOp::Or: e = a + " | " + b; break;
          case ptx::IntBinOp::Xor: e = a + " ^ " + b; break;
          case ptx::IntBinOp::Min:
            e = sig ? "uint32_t(std::min(int32_t(" + a + "), int32_t(" + b + ")))" : "std::min(" + a + ", " + b + ")";
            break;
          case ptx::IntBinOp::Max:
            e = sig ? "uint32_t(std::max(int32_t(" + a + "), int32_t(" + b + ")))" : "std::max(" + a + ", " + b + ")";
            break;
          case ptx::IntBinOp::Shl: e = "(" + b + ") >= 32u ? 0u : (" + a + ") << (" + b + ")"; break;
          case ptx::IntBinOp::Shr:
            e = sig ? "uint32_t((" + b + ") >= 32u ? (int32_t(" + a + ") < 0 ? -1 : 0) : int32_t(" + a + ") >> (" + b + "))"
                    : "(" + b + ") >= 32u ? 0u : (" + a + ") >> (" + b + ")";
            break;
          default: return no("integer division");
        }
        body = set32(u.dst, e);
        break;
      }
      case MO::MadLo32: body = set32(u.dst, msrc(u, 0) + " * " + msrc(u, 1) + " + " + msrc(u, 2)); break;
      case MO::Mov32: body = set32(u.dst, msrc(u, 0)); break;
      case MO::Not32: body = set32(u.dst, "~" + msrc(u, 0)); break;
      case MO::Selp32: body = set32(u.dst, "((" + pred(u.src[2]) + " >> l) & 1) ? " + msrc(u, 0) + " : " + msrc(u, 1)); break;
      case MO::Setp32:
      case MO::Setp64: {
        const bool f = u.flags & MO::kFloat;
        const bool w64f = u.kind == MO::Setp64;
        if (w64f && f) return no("f64 comparison");
        std::string a = w64f ? msrc64(u, 0) : msrc(u, 0), b = w64f ? msrc64(u, 1) : msrc(u, 1);
        if (u.flags & MO::kFtz) a = "flush32(" + a + ")", b = "flush32(" + b + ")";
        std::string c;
        const auto op = static_cast<ptx::CmpOp>(u.sub);
        if (f) {
          const std::string x = "F(" + a + ")", y = "F(" + b + ")", un = "(isnan32(" + a + ") || isnan32(" + b + "))";
          switch (op) {
            case ptx::CmpOp::Eq: c = "!" + un + " && " + x + " == " + y; break;
            case ptx::CmpOp::Ne: c = "!" + un + " && " + x + " != " + y; break;
            case ptx::CmpOp::Lt: c = "!" + un + " && " + x + " < " + y; break;
            case ptx::CmpOp::Le: c = "!" + un + " && " + x + " <= " + y; break;
            case ptx::CmpOp::Gt: c = "!" + un + " && " + x + " > " + y; break;
            case ptx::CmpOp::Ge: c = "!" + un + " && " + x + " >= " + y; break;
            case ptx::CmpOp::Equ: c = un + " || " + x + " == " + y; break;
            case ptx::CmpOp::Neu: c = un + " || " + x + " != " + y; break;
            case ptx::CmpOp::Ltu: c = un + " || " + x + " < " + y; break;
            case ptx::CmpOp::Leu: c = un + " || " + x + " <= " + y; break;
            case ptx::CmpOp::Gtu: c = un + " || " + x + " > " + y; break;
            case ptx::CmpOp::Geu: c = un + " || " + x + " >= " + y; break;
            case ptx::CmpOp::Num: c = "!" + un; break;
            case ptx::CmpOp::Nan: c = un; break;
          }
        } else {
          const std::string t = w64f ? (sig ? "int64_t" : "uint64_t") : (sig ? "int32_t" : "uint32_t");
          const char* o = nullptr;
          switch (op) {
            case ptx::CmpOp::Eq: o = "=="; break;
            case ptx::CmpOp::Ne: o = "!="; break;
            case ptx::CmpOp::Lt: o = "<"; break;
            case ptx::CmpOp::Le: o = "<="; break;
            case ptx::CmpOp::Gt: o = ">"; break;
            case ptx::CmpOp::Ge: o = ">="; break;
            default: return no("an unordered integer comparison");
          }
          c = t + "(" + a + ") " + o + " " + t + "(" + b + ")";
        }
        body = setp(u.dst, c);
        break;
      }
      case MO::Fma32: {
        const bool ftz = u.flags & MO::kFtz;
        std::string a = msrc(u, 0), b = msrc(u, 1), c = msrc(u, 2);
        if (u.sub & 1) a = "(" + a + " ^ 0x80000000u)";
        if (u.sub & 2) c = "(" + c + " ^ 0x80000000u)";
        if (ftz) a = "flush32(" + a + ")", b = "flush32(" + b + ")", c = "flush32(" + c + ")";
        std::string e = "canon32(__builtin_fmaf(F(" + a + "), F(" + b + "), F(" + c + ")))";
        if (ftz) e = "flush32(" + e + ")";
        body = set32(u.dst, e);
        break;
      }
      case MO::Float32: {
        const bool ftz = u.flags & MO::kFtz;
        std::string a = msrc(u, 0), b = msrc(u, 1);
        if (ftz) a = "flush32(" + a + ")", b = "flush32(" + b + ")";
        std::string e = "fbin32(" + std::to_string(u.sub) + ", " + a + ", " + b + ", false)";
        if (ftz) e = "flush32(" + e + ")";
        body = set32(u.dst, e);
        break;
      }
      case MO::Shf32: {
        const bool left = u.flags & MO::kLeft, wrap = u.flags & MO::kWrap;
        const std::string a = msrc(u, 0), b = msrc(u, 1), c = msrc(u, 2);
        const std::string nn = wrap ? "((" + c + ") & 31u)" : "std::min<uint32_t>(" + c + ", 32u)";
        const std::string fun = "((uint64_t(" + b + ") << 32) | " + a + ")";
        body = set32(u.dst, left ? "uint32_t((" + fun + " << " + nn + ") >> 32)" : "uint32_t(" + fun + " >> " + nn + ")");
        break;
      }
      case MO::Int64: {
        const auto op = static_cast<ptx::IntBinOp>(u.sub);
        const std::string a = msrc64(u, 0), b = msrc64(u, 1);
        std::string e;
        switch (op) {
          case ptx::IntBinOp::Add: e = a + " + " + b; break;
          case ptx::IntBinOp::Sub: e = a + " - " + b; break;
          case ptx::IntBinOp::Mul: e = a + " * " + b; break;
          case ptx::IntBinOp::And: e = a + " & " + b; break;
          case ptx::IntBinOp::Or: e = a + " | " + b; break;
          case ptx::IntBinOp::Xor: e = a + " ^ " + b; break;
          case ptx::IntBinOp::Min:
            e = sig ? "uint64_t(std::min(int64_t(" + a + "), int64_t(" + b + ")))" : "std::min<uint64_t>(" + a + ", " + b + ")";
            break;
          case ptx::IntBinOp::Max:
            e = sig ? "uint64_t(std::max(int64_t(" + a + "), int64_t(" + b + ")))" : "std::max<uint64_t>(" + a + ", " + b + ")";
            break;
          case ptx::IntBinOp::Shl: e = "uint32_t(" + b + ") >= 64u ? uint64_t(0) : (" + a + ") << uint32_t(" + b + ")"; break;
          case ptx::IntBinOp::Shr:
            e = sig ? "uint64_t(uint32_t(" + b + ") >= 64u ? (int64_t(" + a + ") < 0 ? -1 : 0) : int64_t(" + a + ") >> uint32_t(" + b + "))"
                    : "uint32_t(" + b + ") >= 64u ? uint64_t(0) : (" + a + ") >> uint32_t(" + b + ")";
            break;
          default: return no("64-bit integer division");
        }
        body = set64(u.dst, e);
        break;
      }
      case MO::Cvt: {
        const unsigned sb = u.sub, db = u.src[1];
        const uint64_t src_mask = sb >= 64 ? ~uint64_t{0} : (uint64_t{1} << sb) - 1;
        const uint64_t sign = sb >= 64 ? 0 : uint64_t{1} << (sb - 1);
        const bool extend = sig && sb < 64;
        const std::string in = (u.src_imm >> 3 & 1) ? w64(u.src[0]) : "uint64_t(" + n32(u.src[0]) + ")";
        std::string v = "((" + in + ") & " + hex(src_mask) + ")";
        if (extend) v = "((" + v + " ^ " + hex(sign) + ") - " + hex(sign) + ")";
        if (u.flags & MO::kDstWide) {
          const uint64_t keep = db >= 64 ? ~uint64_t{0} : (uint64_t{1} << db) - 1;
          body = set64(u.dst, "(" + v + " & " + hex(keep) + ")");
        } else {
          const uint32_t keep = db >= 32 ? ~0u : (1u << db) - 1;
          body = set32(u.dst, "(uint32_t(" + v + ") & " + hex(keep) + ")");
        }
        break;
      }
      case MO::MulWide32:
        body = set64(u.dst, sig ? "uint64_t(int64_t(int32_t(" + msrc(u, 0) + ")) * int64_t(int32_t(" + msrc(u, 1) + ")))"
                                : "uint64_t(" + msrc(u, 0) + ") * uint64_t(" + msrc(u, 1) + ")");
        break;
      case MO::MulHi32:
        body = set32(u.dst, sig ? "uint32_t(uint64_t(int64_t(int32_t(" + msrc(u, 0) + ")) * int64_t(int32_t(" + msrc(u, 1) + "))) >> 32)"
                                : "uint32_t((uint64_t(" + msrc(u, 0) + ") * uint64_t(" + msrc(u, 1) + ")) >> 32)");
        break;
      case MO::Sign32: {
        const std::string v = msrc(u, 0);
        if (u.flags & MO::kFloat)
          body = set32(u.dst, std::string("fsign32(") + v + ", " + ((u.flags & MO::kFtz) ? "true" : "false") + ", " + (u.sub ? "true" : "false") + ")");
        else if (u.sub) body = set32(u.dst, "0u - " + v);
        else body = set32(u.dst, "uint32_t(int32_t(" + v + ") < 0 ? -int64_t(int32_t(" + v + ")) : int64_t(int32_t(" + v + ")))");
        break;
      }
      case MO::CvtI2F: {
        if (u.flags & MO::kDstWide) return no("cvt to f64");
        const unsigned sb = u.sub;
        const uint64_t src_mask = (uint64_t{1} << sb) - 1, sign = uint64_t{1} << (sb - 1);
        std::string v = "(uint64_t(" + n32(u.src[0]) + ") & " + hex(src_mask) + ")";
        if (sig) v = "int64_t((" + v + " ^ " + hex(sign) + ") - " + hex(sign) + ")";
        body = set32(u.dst, "U(float(double(" + v + ")))");
        break;
      }
      case MO::Mov64: body = set64(u.dst, msrc64(u, 0)); break;
      case MO::MovImm64: body = set64(u.dst, "uint64_t(" + hex(fn_.micro_consts.at(u.src[0])) + ")"); break;
      case MO::MovSreg: {
        std::string e;
        switch (u.sub) {
          case static_cast<uint8_t>(ptx::Sreg::TidX): e = "s->tid[0][l]"; break;
          case static_cast<uint8_t>(ptx::Sreg::TidY): e = "s->tid[1][l]"; break;
          case static_cast<uint8_t>(ptx::Sreg::TidZ): e = "s->tid[2][l]"; break;
          case static_cast<uint8_t>(ptx::Sreg::LaneId): e = "uint32_t(l)"; break;
          case static_cast<uint8_t>(ptx::Sreg::NtidX): e = "s->ntid[0]"; break;
          case static_cast<uint8_t>(ptx::Sreg::NtidY): e = "s->ntid[1]"; break;
          case static_cast<uint8_t>(ptx::Sreg::NtidZ): e = "s->ntid[2]"; break;
          case static_cast<uint8_t>(ptx::Sreg::CtaidX): e = "s->ctaid[0]"; break;
          case static_cast<uint8_t>(ptx::Sreg::CtaidY): e = "s->ctaid[1]"; break;
          case static_cast<uint8_t>(ptx::Sreg::CtaidZ): e = "s->ctaid[2]"; break;
          case static_cast<uint8_t>(ptx::Sreg::NctaidX): e = "s->nctaid[0]"; break;
          case static_cast<uint8_t>(ptx::Sreg::NctaidY): e = "s->nctaid[1]"; break;
          case static_cast<uint8_t>(ptx::Sreg::NctaidZ): e = "s->nctaid[2]"; break;
          default: e = "32u"; break;   // micro_mov_sreg's default: WARP_SZ (the hybrid runs only at a warp size of 32)
        }
        body = set32(u.dst, e);
        break;
      }
      case MO::LdParam: {
        const uint32_t size = u.sub, idx = u.src[0];
        const int64_t off = static_cast<int32_t>(u.src[1]);
        if (idx >= fn_.params.size() || off < 0 || (size != 1 && size != 2 && size != 4 && size != 8)) return no("an ld.param form");
        const uint32_t bits = size * 8;
        const bool wide = u.flags & MO::kDstWide;
        std::string v = "ldp(s->params + s->param_off[" + std::to_string(idx) + "] + " + std::to_string(off) + ", " + std::to_string(size) + ")";
        if (sig && bits < (wide ? 64u : 32u)) {
          const uint64_t sign = uint64_t{1} << (bits - 1);
          v = "((uint64_t(" + v + ") ^ " + hex(sign) + ") - " + hex(sign) + ")";
        }
        body = "if (" + std::to_string(off + size) + "u > s->param_size[" + std::to_string(idx) + "]) CALLOUT(" + K() + "); " +
               (wide ? set64(u.dst, "uint64_t(" + v + ")") : set32(u.dst, "uint32_t(" + v + ")"));
        break;
      }
      case MO::PredBin: {
        auto ps = [&](unsigned i) { return (u.src_imm >> i & 1) ? std::string(u.src[i] ? "~Mask(0)" : "Mask(0)") : pred(u.src[i]); };
        const char* o = u.sub == static_cast<uint8_t>(ptx::PredBinOp::And) ? " & " : u.sub == static_cast<uint8_t>(ptx::PredBinOp::Or) ? " | " : " ^ ";
        const std::string a = ps(0), b = ps(1);
        use('p', u.dst, true);
        body = "{ const Mask r_ = " + a + o + b + "; p[" + std::to_string(u.dst) + "] = (p[" + std::to_string(u.dst) + "] & ~mm) | (r_ & mm); " +
               flag({'p', u.dst, true}) + " = 1; }";
        break;
      }
      case MO::NotPred: {
        const std::string sp = (u.src_imm & 1) ? std::string(u.src[0] ? "~Mask(0)" : "Mask(0)") : pred(u.src[0]);
        use('p', u.dst, true);
        body = "{ const Mask r_ = ~" + sp + "; p[" + std::to_string(u.dst) + "] = (p[" + std::to_string(u.dst) + "] & ~mm) | (r_ & mm); " +
               flag({'p', u.dst, true}) + " = 1; }";
        break;
      }
      case MO::Int16: {
        const auto op = static_cast<ptx::IntBinOp>(u.sub);
        const std::string a = msrc(u, 0), b = msrc(u, 1);
        const std::string sa = "int32_t(int16_t(uint16_t(" + a + ")))", sbb = "int32_t(int16_t(uint16_t(" + b + ")))";
        std::string e;
        switch (op) {
          case ptx::IntBinOp::Add: e = a + " + " + b; break;
          case ptx::IntBinOp::Sub: e = a + " - " + b; break;
          case ptx::IntBinOp::Mul: e = a + " * " + b; break;
          case ptx::IntBinOp::And: e = a + " & " + b; break;
          case ptx::IntBinOp::Or: e = a + " | " + b; break;
          case ptx::IntBinOp::Xor: e = a + " ^ " + b; break;
          case ptx::IntBinOp::Min: e = sig ? "uint32_t(std::min(" + sa + ", " + sbb + "))" : "std::min(" + a + " & 0xFFFFu, " + b + " & 0xFFFFu)"; break;
          case ptx::IntBinOp::Max: e = sig ? "uint32_t(std::max(" + sa + ", " + sbb + "))" : "std::max(" + a + " & 0xFFFFu, " + b + " & 0xFFFFu)"; break;
          case ptx::IntBinOp::Shl: e = "(" + b + ") >= 16u ? 0u : (" + a + ") << (" + b + ")"; break;
          case ptx::IntBinOp::Shr:
            e = sig ? "uint32_t((" + b + ") >= 16u ? (" + sa + " < 0 ? -1 : 0) : " + sa + " >> (" + b + "))"
                    : "(" + b + ") >= 16u ? 0u : ((" + a + ") & 0xFFFFu) >> (" + b + ")";
            break;
          default: return no("16-bit division");
        }
        body = set32(u.dst, "((" + e + ") & 0xFFFFu)");
        break;
      }
      case MO::Setp16: {
        const std::string t = sig ? "int32_t(int16_t(uint16_t(" : "(uint32_t(", tc = sig ? ")))" : ") & 0xFFFFu)";
        const std::string a = t + msrc(u, 0) + tc, b = t + msrc(u, 1) + tc;
        const char* o = nullptr;
        switch (static_cast<ptx::CmpOp>(u.sub)) {
          case ptx::CmpOp::Eq: o = "=="; break;
          case ptx::CmpOp::Ne: o = "!="; break;
          case ptx::CmpOp::Lt: o = "<"; break;
          case ptx::CmpOp::Le: o = "<="; break;
          case ptx::CmpOp::Gt: o = ">"; break;
          case ptx::CmpOp::Ge: o = ">="; break;
          default: return no("a 16-bit comparison");
        }
        body = setp(u.dst, a + " " + o + " " + b);
        break;
      }
      case MO::Mov16: body = set32(u.dst, "(" + msrc(u, 0) + " & 0xFFFFu)"); break;
      case MO::PopcClz32:
        body = set32(u.dst, u.sub ? "uint32_t(__builtin_popcount(" + msrc(u, 0) + "))"
                                  : "(" + msrc(u, 0) + ") ? uint32_t(__builtin_clz(" + msrc(u, 0) + ")) : 32u");
        break;
      case MO::Dp4a:
        body = set32(u.dst, std::string("dp4a<") + ((u.sub & 1) ? "true" : "false") + ", " + ((u.sub & 2) ? "true" : "false") + ">(" + msrc(u, 0) +
                                ", " + msrc(u, 1) + ", " + msrc(u, 2) + ")");
        break;
      case MO::Pack32: body = set32(u.dst, "((" + msrc(u, 0) + " & 0xFFFFu) | (" + msrc(u, 1) + " << 16))"); break;
      case MO::Unpack32: {
        const std::string v = (u.src_imm >> 3 & 1) ? "uint32_t(" + w64(u.src[0]) + ")" : msrc(u, 0);
        body = "uint32_t lo_[32], hi_[32]; for (int l = 0; l < 32; ++l) { lo_[l] = " + v + " & 0xFFFFu; hi_[l] = " + v + " >> 16; } ";
        if (u.dst != ptx::kNoReg) body += set32(u.dst, "lo_[l]") + " ";
        if (u.src[1] != ptx::kNoReg) body += set32(u.src[1], "hi_[l]");
        break;
      }
      case MO::CvtF16: {
        const std::string v = (u.src_imm >> 3 & 1) ? "uint32_t(" + w64(u.src[0]) + ")" : msrc(u, 0);
        body = set32(u.dst, "h2f(" + v + ")");
        break;
      }
      case MO::Unpack64: {
        body = "uint64_t v_[32]; for (int l = 0; l < 32; ++l) v_[l] = " + w64(u.src[0]) + "; ";
        if (u.dst != ptx::kNoReg) body += set32(u.dst, "uint32_t(v_[l])") + " ";
        if (u.src[1] != ptx::kNoReg) body += set32(u.src[1], "uint32_t(v_[l] >> 32)");
        break;
      }
      case MO::Pack64: body = set64(u.dst, "(uint64_t(" + n32(u.src[0]) + ") | (uint64_t(" + n32(u.src[1]) + ") << 32))"); break;
      case MO::Shfl32: return shfl(u, s);
      default: return no("a pre-decoded kind not inlined");
    }
    (void)ins;
    s = guard_micro(u) + " if (mm) { " + body + " }";
    return true;
  }

  // shfl.sync with every lane of the warp running it (micro_shfl32's fast form); anything else is a call-out.
  bool shfl(const ptx::MicroOp& u, std::string& s) {
    const bool has_p = u.sub & 4;
    const int mode = u.sub & 3;   // ShflMode: Up, Down, Bfly, Idx
    if ((u.flags & ptx::MicroOp::kHasPred)) return no("a guarded shfl");
    const std::string a = msrc(u, 0), b = msrc(u, 1), c = msrc(u, 2);
    std::string body = "uint32_t a_[32], b_[32], c_[32]; for (int l = 0; l < 32; ++l) { a_[l] = " + a + "; b_[l] = " + b + "; c_[l] = " + c + "; } ";
    std::string lane = "const uint32_t bval = b_[l] & 0x1F, cval = c_[l] & 0x1F, seg = (c_[l] >> 8) & 0x1F, maxl = (uint32_t(l) & seg) | (cval & ~seg); "
                       "uint32_t j = l; bool pr = false; ";
    switch (mode) {
      case 0: lane += "j = uint32_t(l) - bval; pr = int32_t(uint32_t(l) - bval) >= int32_t(maxl); "; break;
      case 1: lane += "j = uint32_t(l) + bval; pr = j <= maxl; "; break;
      case 2: lane += "j = uint32_t(l) ^ bval; pr = j <= maxl; "; break;
      default: lane += "j = (uint32_t(l) & seg) | (bval & ~seg); pr = j <= maxl; "; break;
    }
    body += "uint32_t r_[32]; Mask po_ = 0; for (int l = 0; l < 32; ++l) { " + lane + "r_[l] = a_[(pr ? j : uint32_t(l)) & 0x1F]; po_ |= Mask(pr) << l; } ";
    use('n', u.dst, true);
    body += "std::memcpy(r32[" + std::to_string(u.dst) + "], r_, sizeof r_); w32[" + std::to_string(u.dst) + "] = 1; ";
    if (has_p) {
      use('p', u.pred, true);
      body += "p[" + std::to_string(u.pred) + "] = (p[" + std::to_string(u.pred) + "] & ~mm) | (po_ & mm); " + flag({'p', u.pred, true}) + " = 1; ";
    }
    s = "const Mask mm = m; if (mm != 0xFFFFFFFFull) CALLOUT(" + K() + "); { " + body + "}";
    return true;
  }

  bool mov_symbol(const ptx::Instr& ins, const ptx::OpMov& op, std::string& s) {
    const auto* sym = std::get_if<ptx::SymbolOperand>(&op.src);
    if (!sym) return no("a mov form");
    auto it = fn_.shared.find(sym->name);
    if (it == fn_.shared.end()) return no("mov of a symbol that is not a .shared variable");
    const std::string v = hex(it->second.offset);
    s = guard_ast(ins) + " if (mm) { " + (op.dst.wide ? set64(op.dst.id, "uint64_t(" + v + ")") : set32(op.dst.id, "uint32_t(" + v + ")")) + " }";
    return true;
  }

  bool float_bin(const ptx::Instr& ins, const ptx::OpFloatBin& op, std::string& s) {
    if (op.ty.bits != 32 || !op.ty.is_float() || op.round != ptx::FRound::Nearest || op.sat || op.xorsign_abs || op.approx || op.full || op.dst.wide)
      return no("a float form");
    std::string a, b;
    if (!operand(op.a, false, a) || !operand(op.b, false, b)) return false;
    if (op.ftz) a = "flush32(" + a + ")", b = "flush32(" + b + ")";
    std::string e = "fbin32(" + std::to_string(static_cast<int>(op.op)) + ", " + a + ", " + b + ", " + (op.nan_propagate ? "true" : "false") + ")";
    if (op.ftz) e = "flush32(" + e + ")";
    s = guard_ast(ins) + " if (mm) { " + set32(op.dst.id, e) + " }";
    return true;
  }

  // ---- memory ----
  bool address(const ptx::Addr& a, ptx::Space space, std::string& code) {
    const std::string off = hex(static_cast<uint64_t>(a.offset));
    if (a.base_kind == ptx::Addr::Base::Symbol) {
      if (a.index_id != ptx::kNoReg) return no("an indexed symbol address");
      auto it = fn_.shared.find(a.base);
      if (it == fn_.shared.end() || space != ptx::Space::Shared) return no("an address of a symbol that is not .shared");
      code = "for (int l = 0; l < 32; ++l) A[l] = uint64_t(" + hex(it->second.offset) + ") + " + off + "; ";
      return true;
    }
    if (a.base_kind != ptx::Addr::Base::Reg) return no("an address based on a parameter or a call slot");
    if (a.base_wide) code = "for (int l = 0; l < 32; ++l) A[l] = " + w64(a.base_id) + " + " + off + "; ";
    else code = "for (int l = 0; l < 32; ++l) A[l] = uint64_t(uint32_t(" + n32(a.base_id) + " + uint32_t(" + off + "))); ";
    return true;
  }
  static bool sized(uint32_t bits) { return bits == 8 || bits == 16 || bits == 32 || bits == 64; }

  bool ld(const ptx::Instr& ins, const ptx::OpLd& op, std::string& s) {
    if (op.space != ptx::Space::Global && op.space != ptx::Space::Generic && op.space != ptx::Space::Shared) return no("a load from this space");
    if (!sized(op.ty.bits) || op.dsts.empty() || op.dsts.size() > 4 || (op.ordered && op.dsts.size() > 1)) return no("a load type");
    const uint32_t size = op.ty.bytes(), nvec = static_cast<uint32_t>(op.dsts.size());
    std::string addr;
    const std::string g = guard_ast(ins);
    if (!address(op.addr, op.space, addr)) return false;
    std::string body = "uint64_t A[32]; " + addr + "uint64_t V[32 * " + std::to_string(nvec) + "]; ";
    const std::string tmpl = "<" + std::to_string(size) + ", " + std::to_string(nvec) + ">";
    if (op.space == ptx::Space::Shared) body += "if (!lds" + tmpl + "(s, A, mm, V)) CALLOUT(" + K() + "); ";
    else body += "if (!ldg" + tmpl + "(s, s->T[" + std::to_string(mem_sites_++) + "], A, mm, V)) CALLOUT(" + K() + "); ";
    if (op.acquire) body += "std::atomic_thread_fence(std::memory_order_acquire); ";
    for (uint32_t e = 0; e < nvec; ++e) {
      const ptx::Reg& d = op.dsts[e];
      if (d.id == ptx::kNoReg) continue;
      std::string v = "V[l * " + std::to_string(nvec) + " + " + std::to_string(e) + "]";
      const uint32_t dbits = d.wide ? 64 : 32;
      if (op.ty.is_signed() && op.ty.bits < dbits) {
        const uint64_t sign = uint64_t{1} << (op.ty.bits - 1);
        v = "((" + v + " ^ " + hex(sign) + ") - " + hex(sign) + ")";
      }
      if (d.wide) body += set64(d.id, v) + " ";
      else body += set32(d.id, "uint32_t(" + v + ")" + (op.ty.bits < 32 && !op.ty.is_signed() ? " & " + hex((1ull << op.ty.bits) - 1) : "")) + " ";
    }
    s = g + " if (mm) { " + body + "}";
    return true;
  }

  bool st(const ptx::Instr& ins, const ptx::OpSt& op, std::string& s) {
    if (op.space != ptx::Space::Global && op.space != ptx::Space::Generic && op.space != ptx::Space::Shared) return no("a store to this space");
    if (!sized(op.ty.bits) || op.srcs.empty() || op.srcs.size() > 4) return no("a store type");
    const uint32_t size = op.ty.bytes(), nvec = static_cast<uint32_t>(op.srcs.size());
    std::string addr;
    const std::string g = guard_ast(ins);
    if (!address(op.addr, op.space, addr)) return false;
    std::string body = "uint64_t A[32]; " + addr + "uint64_t V[32 * " + std::to_string(nvec) + "]; ";
    for (uint32_t e = 0; e < nvec; ++e) {
      std::string v;
      if (!operand(op.srcs[e], true, v)) return false;
      body += "for (int l = 0; l < 32; ++l) V[l * " + std::to_string(nvec) + " + " + std::to_string(e) + "] = " + v + "; ";
    }
    // (the interpreter's release fence comes before the store: the check below cannot fail after it, so it is placed after)
    const std::string tmpl = "<" + std::to_string(size) + ", " + std::to_string(nvec) + ">";
    std::string go;
    if (op.space == ptx::Space::Shared) {
      go = "STS(" + K() + ", " + std::to_string(size) + ", " + std::to_string(nvec) + ");";
    } else {
      go = "STG(" + K() + ", " + std::to_string(mem_sites_++) + ", " + std::to_string(size) + ", " + std::to_string(nvec) + ");";
    }
    if (op.release) body += "std::atomic_thread_fence(std::memory_order_release); ";
    body += go;
    // A global store while the warp's store gate is armed: the loop ends the turn there (run_warp_until_yield), so the region stops.
    const std::string gate = op.space == ptx::Space::Shared ? "" : "if (s->store_gate) BAIL(" + K() + "); ";
    s = gate + g + " if (mm) { " + body + " }";
    return true;
  }

  // ---- control: a branch every active lane takes or none does; one that splits the warp is exec_bra's ----
  bool bra(const ptx::Instr& ins, const ptx::OpBra& op, std::string& s) {
    if (op.target > fn_.body.size()) return no("a branch target");
    const std::string t = std::to_string(op.target);
    const std::string back = op.target <= pc_ ? "1" : "0";
    if (!ins.has_pred) {
      s = "JUMP(" + K() + ", " + t + ", " + back + ");";
      return true;
    }
    s = std::string("{ const Mask t_ = m & ") + (ins.pred_negated ? "~" : "") + pred(pred_index(ins.pred)) + "; if (t_ == m) JUMP(" + K() + ", " + t +
        ", " + back + "); if (t_ != 0) CALLOUT(" + K() + "); }";
    return true;
  }

  std::string assemble(const std::vector<std::string>& code) const {
    const size_t n = fn_.body.size();
    std::string o;
    o += "static constexpr uint64_t BODY = " + std::to_string(n) + ";\n";
    o += "#define LOCALS uint32_t (*const r32)[64] = s->r32; uint64_t (*const r64)[64] = s->r64; uint64_t* const p = s->p; "
         "uint8_t* const w32 = s->w32; uint8_t* const w64 = s->w64; const Mask m = s->mask; (void)r32; (void)r64; (void)p; (void)w32; (void)w64;\n";
    // run(): from s->pc until the budget, a call-out the warp does not come back from, or the end.
    o += "static void run(Ctx* s) {\n  LOCALS\n  const uint64_t lim = s->lim; uint64_t n = 0, pc_out = 0;\n";
    o += "#define CALLOUT(k) do { if (!s->callout(s, k, n)) { ++n; s->took = 1; goto out; } ++n; goto N##k; } while (0)\n";
    o += "#define BAIL(k) do { pc_out = k; goto out; } while (0)\n";
    o += "#define JUMP(k, t, back) do { ++n; if ((back) && s->steps0 + n - s->turn_start >= kLongTurn) { s->yield = 1; pc_out = t; goto out; } "
         "goto L##t; } while (0)\n";
    o += "#define STG(k, site, size, nvec) do { if (!stg<size, nvec>(s, s->T[site], A, mm, V)) CALLOUT(k); } while (0)\n";
    o += "#define STS(k, size, nvec) do { if (!sts<size, nvec>(s, A, mm, V)) CALLOUT(k); } while (0)\n";
    o += "  switch (s->pc) {\n";
    for (size_t pc = 0; pc < n; ++pc) o += "    case " + std::to_string(pc) + ": goto L" + std::to_string(pc) + ";\n";
    o += "    default: pc_out = s->pc; goto out;\n  }\n";
    for (size_t pc = 0; pc < n; ++pc) {
      const std::string k = std::to_string(pc);
      o += "L" + k + ": if (n >= lim) BAIL(" + k + ");\n  { " + code[pc] + " }\n  ++n;\nN" + k + ":;\n";
    }
    o += "L" + std::to_string(n) + ": pc_out = BODY;\nout:\n  s->n = n; s->pc = pc_out;\n}\n";
    o += "#undef CALLOUT\n#undef BAIL\n#undef JUMP\n#undef STG\n#undef STS\n";
    // one(): one instruction, checked (the engine compares it with the interpreter's): 0 not inline here, 1 next pc, 2 jumps to s->next.
    o += "static int one(Ctx* s, uint64_t pc) {\n  LOCALS\n";
    o += "#define CALLOUT(k) return 0\n#define BAIL(k) return 0\n#define JUMP(k, t, back) do { s->next = t; return 2; } while (0)\n";
    o += "#define STG(k, site, size, nvec) do { if (!recg<size, nvec>(s, s->T[site], A, mm, V)) return 0; } while (0)\n";
    o += "#define STS(k, size, nvec) do { if (!recs<size, nvec>(s, A, mm, V)) return 0; } while (0)\n";
    o += "  switch (pc) {\n";
    for (size_t pc = 0; pc < n; ++pc)
      if (code[pc].rfind("CALLOUT(", 0) != 0) o += "    case " + std::to_string(pc) + ": { " + code[pc] + " } return 1;\n";
    o += "    default: return 0;\n  }\n}\n";
    o += "#undef CALLOUT\n#undef BAIL\n#undef JUMP\n#undef STG\n#undef STS\n#undef LOCALS\n";
    o += "static constexpr uint32_t NSITES = " + std::to_string(std::max<uint32_t>(1, mem_sites_)) + ";\n";
    return o;
  }
};

// The source of one kernel's translation, in its namespace, and the table entry a shared object exports for it.
inline std::string kernel_unit(const Translation& t) {
  return "namespace k" + hex16(t.key) + " {\n" + t.body + "}\n";
}
inline std::string table_text(const std::vector<uint64_t>& keys) {
  std::string o = "struct PackEntry { uint64_t key; void (*run)(Ctx*); int (*one)(Ctx*, uint64_t); uint32_t nsites; };\n";
  o += "static const PackEntry kPack[] = {\n";
  std::vector<uint64_t> sorted = keys;
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  for (uint64_t k : sorted) o += "  {0x" + hex16(k) + "ull, k" + hex16(k) + "::run, k" + hex16(k) + "::one, k" + hex16(k) + "::NSITES},\n";
  if (sorted.empty()) o += "  {0, nullptr, nullptr, 0},\n";
  o += "};\n";
  o += "extern \"C\" uint32_t ptxhyb_abi() { return " + std::to_string(kAbiVersion) + "; }\n";
  o += "extern \"C\" const void* ptxhyb_find(uint64_t key, uint32_t* nsites, void** one) {\n"
       "  size_t lo = 0, hi = sizeof kPack / sizeof kPack[0];\n"
       "  while (lo < hi) { const size_t mid = (lo + hi) / 2; if (kPack[mid].key < key) lo = mid + 1; else hi = mid; }\n"
       "  if (lo == sizeof kPack / sizeof kPack[0] || kPack[lo].key != key || !kPack[lo].run) return nullptr;\n"
       "  *nsites = kPack[lo].nsites; *one = reinterpret_cast<void*>(kPack[lo].one); return reinterpret_cast<const void*>(kPack[lo].run);\n}\n";
  return o;
}
// A whole shared object's source: the header once, every kernel, the table (a pack, or the one kernel the JIT compiles).
inline std::string object_source(const std::vector<const Translation*>& ts) {
  std::string o = abi_text();
  std::vector<uint64_t> keys;
  std::set<uint64_t> done;
  for (const Translation* t : ts)
    if (done.insert(t->key).second) {
      o += kernel_unit(*t);
      keys.push_back(t->key);
    }
  return o + table_text(keys);
}
// The flags a translation is compiled with: no contraction of a*b+c, no fast-math, position independent; lane loops stay loops
// (-fno-tree-loop-distribute-patterns: a 128-byte copy as a memcpy call or `rep movs` cost more than the instruction it belongs to).
inline std::string compile_flags(const std::string& opt, const std::string& arch) {
  return "-std=c++20 " + opt + " " + arch + " -ffp-contract=off -fno-math-errno -fno-tree-loop-distribute-patterns -fPIC -shared -w";
}

#ifndef PTXHYB_EMITTER_ONLY   // (the test's pack and coverage tools include only the emitter)

// ---- switches -------------------------------------------------------------------------------------------------------------------------

inline bool env_on(const char* n) {
  const char* v = std::getenv(n);
  return v && *v && !(v[0] == '0' && v[1] == '\0');
}
inline const char* env_str(const char* n) {
  const char* v = std::getenv(n);
  return v && *v ? v : nullptr;
}
// 0 off, 1 on, 2 profile only (log launches, translate nothing).
inline int mode() {
  const char* v = std::getenv("VGPU_TURBO_PTXHYB");
  if (v && v[0] == '0' && v[1] == '\0') return 0;
  if (v && std::strcmp(v, "profile") == 0) return 2;
  return 1;
}
inline bool trace() {
  static const bool t = env_on("VGPU_TURBO_PTXHYB_TRACE");
  return t;
}

// ---- kernels --------------------------------------------------------------------------------------------------------------------------

struct Entry {
  const ptx::EntryFn* fn = nullptr;
  uint64_t print = 0;
  uint64_t quick = 0;   // (quick_print, under the registry lock)
  std::string name;
  Translation tr;
  std::atomic<RunFn> run{nullptr};
  std::atomic<OneFn> one{nullptr};
  uint32_t nsites = 1;
  std::atomic<int> state{0};   // 0 nothing yet, 1 compiling, 2 ready, 3 refused or failed, 4 turned off by a check
  std::string why;
  std::atomic<int> active{0};     // launches of it allowed to run translated code now
  std::atomic<int> checking{0};   // of those, launches being checked
  std::atomic<int64_t> checks_left{1};
  std::atomic<uint64_t> n_inline{0}, n_callout{0}, n_checked{0}, n_raced{0};
  // The measured rule (VGPU_TURBO_PTXHYB_RULE=measure, the default), per size class of launch (kRuleClasses by the launch's thread
  // count: decode's small launches and prefill's large ones of one kernel can go different ways): after the checked launches, the
  // class's launches alternate between the translated code and the interpreter until each side has kSamples launches and
  // kSamples * kSampleInstr warp instructions (or kSamplesMax launches); the side with fewer seconds per warp instruction (ratio of
  // the sums) keeps the class. rule: 0 measuring, 1 translated kept, 2 interpreter kept.
  struct Rule {
    int rule = 0;
    uint64_t turn = 0, samples[2] = {0, 0};
    double sec[2] = {0, 0}, instr[2] = {0, 0};
  };
  std::mutex rule_mu;
  Rule rules[16];
};
constexpr uint64_t kSamples = 3, kSampleInstr = 20000, kSamplesMax = 32;
// A launch's size class: its thread count by powers of four (16 classes).
inline int rule_class(const LaunchConfig& c) {
  const uint64_t n = uint64_t{c.grid[0]} * c.grid[1] * c.grid[2] * c.block[0] * c.block[1] * c.block[2];
  return std::min(15, static_cast<int>(std::bit_width(n)) / 2);
}

struct Registry {
  std::mutex mu;
  std::unordered_map<const ptx::EntryFn*, std::unique_ptr<Entry>> by_fn;
  // the JIT's queue
  std::mutex qmu;
  std::condition_variable qcv;
  std::deque<Entry*> queue;
  bool worker = false;
  // the pack
  std::once_flag pack_once;
  void* pack = nullptr;
  const void* (*pack_find)(uint64_t, uint32_t*, void**) = nullptr;
  // per-kernel tally (VGPU_TURBO_PTXHYB_TRACE)
  struct K {
    uint64_t launches = 0, hyb_launches = 0, instr = 0, inl = 0, callouts = 0;
    double seconds = 0;
  };
  std::mutex tmu;
  std::map<std::string, K> tally;
  std::FILE* log = nullptr;
  std::once_flag log_once;
  ~Registry() {
    if (log) std::fclose(log);
    if (!trace()) return;
    std::lock_guard<std::mutex> l(tmu);
    uint64_t all = 0, inl = 0, co = 0;
    double sec = 0, hsec = 0;
    for (const auto& [n, k] : tally) all += k.instr, inl += k.inl, co += k.callouts, sec += k.seconds, hsec += k.hyb_launches ? k.seconds : 0;
    std::fprintf(stderr, "[vgpu][turbo] ptx hybrid: %zu kernels, %llu warp instructions, %llu inline (%.1f%%), %llu call-outs; %.3f s in launches, "
                 "%.3f s in launches with translated code\n", tally.size(), static_cast<unsigned long long>(all), static_cast<unsigned long long>(inl),
                 all ? 100.0 * inl / all : 0.0, static_cast<unsigned long long>(co), sec, hsec);
    for (const auto& [n, k] : tally)
      std::fprintf(stderr, "[vgpu][turbo] ptx hybrid:   %6llu launches (%llu translated) %12llu instr %5.1f%% inline %8.3f s  %s\n",
                   static_cast<unsigned long long>(k.launches), static_cast<unsigned long long>(k.hyb_launches), static_cast<unsigned long long>(k.instr),
                   k.instr ? 100.0 * k.inl / k.instr : 0.0, k.seconds, n.c_str());
    for (const auto& [f, e] : by_fn)
      if (e->n_checked.load() || e->n_raced.load())
        std::fprintf(stderr, "[vgpu][turbo] ptx hybrid:   checked %llu instructions (%llu loads read again after a race), state %d  %s\n",
                     static_cast<unsigned long long>(e->n_checked.load()), static_cast<unsigned long long>(e->n_raced.load()), e->state.load(),
                     e->name.c_str());
  }
};
inline Registry& reg() {
  static Registry r;
  return r;
}

inline std::string cache_dir() {
  if (const char* d = env_str("VGPU_TURBO_PTXHYB_CACHE")) return d;
  const char* home = std::getenv("HOME");
  return std::string(home && *home ? home : "/tmp") + "/.cache/pantheonsim-ptxhyb";
}

// The pack: VGPU_TURBO_PTXHYB_PACK, else libvgpu_ptxhyb_pack.so beside the shared object this code is in. Loaded once.
inline void load_pack() {
  Registry& r = reg();
  std::call_once(r.pack_once, [&] {
    std::string path;
    if (const char* p = env_str("VGPU_TURBO_PTXHYB_PACK")) {
      path = p;
    } else {
      Dl_info info{};
      if (::dladdr(reinterpret_cast<void*>(&load_pack), &info) && info.dli_fname) {
        path = info.dli_fname;
        const size_t slash = path.rfind('/');
        path = (slash == std::string::npos ? std::string(".") : path.substr(0, slash)) + "/libvgpu_ptxhyb_pack.so";
      }
    }
    if (path.empty()) return;
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return;
#if defined(__x86_64__)
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {   // (the pack is built for x86-64-v3)
      if (trace()) std::fprintf(stderr, "[vgpu][turbo] ptx hybrid: %s needs AVX2 and FMA; not loaded\n", path.c_str());
      return;
    }
#endif
    void* h = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      if (trace()) std::fprintf(stderr, "[vgpu][turbo] ptx hybrid: pack %s: %s\n", path.c_str(), ::dlerror());
      return;
    }
    auto abi = reinterpret_cast<uint32_t (*)()>(::dlsym(h, "ptxhyb_abi"));
    auto find = reinterpret_cast<const void* (*)(uint64_t, uint32_t*, void**)>(::dlsym(h, "ptxhyb_find"));
    if (!abi || abi() != kAbiVersion || !find) return;
    r.pack = h;
    r.pack_find = find;
    if (trace()) std::fprintf(stderr, "[vgpu][turbo] ptx hybrid: pack %s\n", path.c_str());
  });
}

inline int jit_mode() {   // 0 none, 1 in the background, 2 at the first launch (tests)
  const char* v = env_str("VGPU_TURBO_PTXHYB_JIT");
  if (!v || (v[0] == '0' && v[1] == '\0')) return 0;
  return std::strcmp(v, "sync") == 0 ? 2 : 1;
}

// Compiles one kernel with the machine's C++ compiler (the developer option), cached by key. Sets the entry's functions or its reason.
inline void jit_compile(Entry& e) {
  const char* cxx_env = env_str("VGPU_TURBO_PTXHYB_CXX");
  const std::string cxx = cxx_env ? cxx_env : "c++";
  const char* opt_env = env_str("VGPU_TURBO_PTXHYB_OPT");
  const std::string flags = compile_flags(opt_env ? opt_env : "-O2", "-march=native");
  const std::string src = object_source({&e.tr});
  const std::string hash = hex16(fnv(src + "\n// " + cxx + " " + flags));
  const std::string dir = cache_dir();
  for (size_t i = 1; i <= dir.size(); ++i)
    if (i == dir.size() || dir[i] == '/') ::mkdir(dir.substr(0, i).c_str(), 0755);
  const std::string so = dir + "/" + hash + ".so";
  struct stat st {};
  const auto t0 = std::chrono::steady_clock::now();
  if (::stat(so.c_str(), &st) != 0) {
    const std::string tag = std::to_string(static_cast<long>(::getpid())) + "-" + hex16(e.tr.key);
    const std::string cpp = dir + "/" + hash + "." + tag + ".cpp", tmp = dir + "/" + hash + "." + tag + ".so", log = dir + "/" + hash + ".log";
    if (std::FILE* f = std::fopen(cpp.c_str(), "w")) {
      std::fwrite(src.data(), 1, src.size(), f);
      std::fclose(f);
    } else {
      e.why = "cannot write " + cpp;
      e.state.store(3);
      return;
    }
    const std::string cmd = cxx + " " + flags + " -o '" + tmp + "' '" + cpp + "' > '" + log + "' 2>&1";
    const int rc = std::system(cmd.c_str());
    if (env_on("VGPU_TURBO_PTXHYB_KEEP")) std::rename(cpp.c_str(), (dir + "/" + hash + ".cpp").c_str());
    else std::remove(cpp.c_str());
    if (rc != 0 || std::rename(tmp.c_str(), so.c_str()) != 0) {
      std::remove(tmp.c_str());
      e.why = "the C++ compiler failed (" + log + ")";
      e.state.store(3);
      return;
    }
  }
  void* h = ::dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
  auto find = h ? reinterpret_cast<const void* (*)(uint64_t, uint32_t*, void**)>(::dlsym(h, "ptxhyb_find")) : nullptr;
  auto abi = h ? reinterpret_cast<uint32_t (*)()>(::dlsym(h, "ptxhyb_abi")) : nullptr;
  uint32_t nsites = 1;
  void* one = nullptr;
  const void* run = find && abi && abi() == kAbiVersion ? find(e.tr.key, &nsites, &one) : nullptr;
  if (!run) {
    e.why = h ? "the shared object does not hold the kernel" : std::string("dlopen: ") + ::dlerror();
    e.state.store(3);
    return;
  }
  e.nsites = nsites;
  e.one.store(reinterpret_cast<OneFn>(one));
  e.run.store(reinterpret_cast<RunFn>(const_cast<void*>(run)));
  e.state.store(2);
  if (trace())
    std::fprintf(stderr, "[vgpu][turbo] ptx hybrid: %s: compiled (%.2f s, %zu of %zu instructions inline)\n", e.name.c_str(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), e.tr.inline_count, e.tr.inline_at.size());
}

inline void jit_worker() {
  Registry& r = reg();
  for (;;) {
    Entry* e = nullptr;
    {
      std::unique_lock<std::mutex> l(r.qmu);
      r.qcv.wait(l, [&] { return !r.queue.empty(); });
      e = r.queue.front();
      r.queue.pop_front();
    }
    jit_compile(*e);
  }
}

// The entry of a kernel, made on its first launch: its translation, then the pack, then (when allowed) the JIT.
// A launch's cheap identity of its kernel: the body's storage and size and the name's. ptxk::fingerprint hashes every instruction's text
// (0.3 ms a launch for flash_attn_ext_f16, measured as 7% of granite's decode), so it runs only when this changes.
inline uint64_t quick_print(const ptx::EntryFn& fn) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (const uint64_t v : {reinterpret_cast<uint64_t>(fn.body.data()), uint64_t{fn.body.size()}, uint64_t{fn.params.size()},
                           reinterpret_cast<uint64_t>(fn.name.data()), uint64_t{fn.name.size()}, fn.uid.number()})   // (patch 0193)
    h = (h ^ v) * 0x100000001b3ull;
  return h;
}
inline Entry* entry_for(const ptx::EntryFn& fn) {
  Registry& r = reg();
  const uint64_t quick = quick_print(fn);
  {
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.by_fn.find(&fn);
    if (it != r.by_fn.end() && it->second && it->second->quick == quick) return it->second.get();
  }
  const uint64_t print = ptxk::fingerprint(fn);
  std::unique_lock<std::mutex> lock(r.mu);
  auto& slot = r.by_fn[&fn];
  if (slot && slot->print == print) {
    slot->quick = quick;
    return slot.get();
  }
  if (slot && slot->active.load() > 0) return nullptr;   // (a module freed and another loaded at its address while a launch runs: leave it)
  auto e = std::make_unique<Entry>();
  e->fn = &fn;
  e->print = print;
  e->quick = quick;
  e->name = fn.name;
  {
    const char* c = env_str("VGPU_TURBO_PTXHYB_CHECK");
    e->checks_left.store(!c ? 1 : std::strcmp(c, "all") == 0 ? INT64_MAX / 2 : std::atoll(c));
  }
  Entry* ep = e.get();
  slot = std::move(e);
  lock.unlock();
  uint64_t max_instr = 6000;
  if (const char* m = env_str("VGPU_TURBO_PTXHYB_MAX")) max_instr = std::strtoull(m, nullptr, 10);
  const int jit = jit_mode();
  load_pack();
  if (!r.pack_find && jit == 0) {
    ep->why = "no pack and no JIT";
    ep->state.store(3);
    return ep;
  }
  if (fn.body.size() > max_instr) {
    ep->why = "larger than VGPU_TURBO_PTXHYB_MAX";
    ep->state.store(3);
    return ep;
  }
  Emitter em(fn);
  if (!em.run(ep->tr)) {
    ep->why = em.why();
    ep->state.store(3);
    return ep;
  }
  if (ep->tr.inline_count == 0) {
    ep->why = "no instruction inline";
    ep->state.store(3);
    return ep;
  }
  if (r.pack_find) {
    uint32_t nsites = 1;
    void* one = nullptr;
    if (const void* run = r.pack_find(ep->tr.key, &nsites, &one)) {
      ep->nsites = nsites;
      ep->one.store(reinterpret_cast<OneFn>(one));
      ep->run.store(reinterpret_cast<RunFn>(const_cast<void*>(run)));
      ep->state.store(2);
      if (trace()) std::fprintf(stderr, "[vgpu][turbo] ptx hybrid: %s: from the pack (%zu of %zu instructions inline)\n", ep->name.c_str(),
                                ep->tr.inline_count, ep->tr.inline_at.size());
      return ep;
    }
  }
  if (jit == 0) {
    ep->why = "not in the pack";
    ep->state.store(3);
    return ep;
  }
  ep->state.store(1);
  if (jit == 2) {
    jit_compile(*ep);
    return ep;
  }
  std::lock_guard<std::mutex> ql(r.qmu);
  if (!r.worker) {
    r.worker = true;
    std::thread(jit_worker).detach();
  }
  r.queue.push_back(ep);
  r.qcv.notify_one();
  return ep;
}

// ---- the launch: whether translated code may run in it (launch_grid, after the host kernels), and the tally (launch) ----------------

struct LaunchNote {
  const ptx::EntryFn* fn = nullptr;
  Entry* e = nullptr;
  bool hyb = false;
  int sample = -1;   // the side this launch measures for the rule (0 interpreter, 1 translated), or -1
  int cls = 0;       // its size class
  double seconds = 0;
  uint64_t inl = 0, co = 0;
};
inline thread_local LaunchNote t_last;
inline bool rule_measured() {
  const char* r = env_str("VGPU_TURBO_PTXHYB_RULE");
  return !r || std::strcmp(r, "always") != 0;
}

class Scope {
 public:
  Scope(const ptx::EntryFn& fn, const LaunchConfig& eff, const LaunchEnv& env, const MemoryManager& mem, const DeviceProfile& profile, bool plain) {
    m_ = mode();
    if (m_ == 0 || !vgpu::simd::turbo::cpu_turbo_enabled()) return;
    fn_ = &fn;
    t0_ = std::chrono::steady_clock::now();
    if (m_ != 1) return;
    if (const char* only = env_str("VGPU_TURBO_PTXHYB_ONLY"); only && fn.name.find(only) == std::string::npos) return;
    if (!plain || profile.warp_size != 32 || fn.is_device_func || eff.cooperative) return;
    if (ptxk::diagnostic_on(env, mem)) return;
    Entry* e = entry_for(fn);
    if (!e || e->state.load() != 2) return;
    if (e->checks_left.load() <= 0 && rule_measured()) {   // (a checked launch always runs translated)
      std::lock_guard<std::mutex> l(e->rule_mu);
      cls_ = rule_class(eff);
      Entry::Rule& ru = e->rules[cls_];
      if (ru.rule == 2) return;
      if (ru.rule == 0) {
        sample_e_ = e;
        sample_ = static_cast<int>(ru.turn++ % 2 == 0);   // translated first, then the interpreter, in turn
        if (sample_ == 0) return;
      }
    }
    e_ = e;
    e->active.fetch_add(1);
    if (e->checks_left.load() > 0) {
      checked_ = true;
      e->checking.fetch_add(1);
    }
    inl0_ = e->n_inline.load(std::memory_order_relaxed);
    co0_ = e->n_callout.load(std::memory_order_relaxed);
    g_on.store(true, std::memory_order_relaxed);
  }
  ~Scope() {
    if (!fn_) return;
    LaunchNote& n = t_last;
    n = LaunchNote{};
    n.fn = fn_;
    if (sample_e_) n.e = sample_e_, n.sample = sample_, n.cls = cls_;
    n.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    if (e_) {
      n.e = e_;
      n.hyb = true;
      n.inl = e_->n_inline.load(std::memory_order_relaxed) - inl0_;
      n.co = e_->n_callout.load(std::memory_order_relaxed) - co0_;
      if (checked_) {
        e_->checking.fetch_sub(1);
        e_->checks_left.fetch_sub(1);
      }
      e_->active.fetch_sub(1);
    }
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  int m_ = 0;
  const ptx::EntryFn* fn_ = nullptr;
  Entry* sample_e_ = nullptr;
  int sample_ = -1, cls_ = 0;
  Entry* e_ = nullptr;
  bool checked_ = false;
  uint64_t inl0_ = 0, co0_ = 0;
  std::chrono::steady_clock::time_point t0_;
};

// After launch_grid (in launch): the launch's line in VGPU_TURBO_PTXHYB_LOG and the tally.
inline void launch_done(const ptx::EntryFn& fn, const LaunchStats& stats) {
  LaunchNote n = t_last;
  t_last = LaunchNote{};
  if (n.fn != &fn) return;   // (no Scope: a host kernel took it, or the hybrid is off)
  Registry& r = reg();
  if (n.sample >= 0 && n.e) {
    Entry& en = *n.e;
    std::lock_guard<std::mutex> l(en.rule_mu);
    Entry::Rule& e = en.rules[n.cls];
    if (e.rule == 0) {
      e.samples[n.sample] += 1;
      e.sec[n.sample] += n.seconds;
      e.instr[n.sample] += static_cast<double>(stats.instructions);
      auto enough = [&](int k) { return e.samples[k] >= kSamplesMax || (e.samples[k] >= kSamples && e.instr[k] >= kSamples * kSampleInstr); };
      if (enough(0) && enough(1)) {
        const double a = e.sec[0] / e.instr[0], b = e.sec[1] / e.instr[1];
        e.rule = b < a ? 1 : 2;
        if (trace() || e.rule == 2)
          std::fprintf(stderr, "[vgpu][turbo] ptx hybrid: %s, launches of 4^%d threads: translated %.2f ns, interpreter %.2f ns a warp instruction: %s\n",
                       en.name.c_str(), n.cls, 1e9 * b, 1e9 * a,
                       e.rule == 1 ? "translated code kept" : "the interpreter kept (VGPU_TURBO_PTXHYB_RULE=always keeps the translation)");
      }
    }
  }
  if (const char* path = env_str("VGPU_TURBO_PTXHYB_LOG")) {
    std::call_once(r.log_once, [&] { r.log = std::fopen(path, "a"); });
    if (r.log) {
      std::lock_guard<std::mutex> l(r.tmu);
      std::fprintf(r.log, "{\"k\":\"%s\",\"hyb\":%d,\"sample\":%d,\"s\":%.6f,\"instr\":%llu,\"inline\":%llu,\"callouts\":%llu,\"blocks\":%llu}\n", fn.name.c_str(),
                   n.hyb ? 1 : 0, n.sample, n.seconds, static_cast<unsigned long long>(stats.instructions), static_cast<unsigned long long>(n.inl),
                   static_cast<unsigned long long>(n.co), static_cast<unsigned long long>(stats.blocks));
      std::fflush(r.log);
    }
  }
  if (trace()) {
    std::lock_guard<std::mutex> l(r.tmu);
    auto& k = r.tally[fn.name];
    ++k.launches;
    k.hyb_launches += n.hyb ? 1 : 0;
    k.instr += stats.instructions;
    k.inl += n.inl;
    k.callouts += n.co;
    k.seconds += n.seconds;
  }
}

// ---- the warp loop's side (the interpreter's friend) --------------------------------------------------------------------------------

// What an Interpreter holds for the kernel it runs (Interpreter::hyb_): the entry, the windows of its memory instructions, the
// parameter table, and the context handed to the translated code.
constexpr uint64_t kWarpSlots = 32;
constexpr uint64_t kCheckTail = 8;   // the last blocks of a grid are always among the checked ones (partial tiles)
struct Bound {
  uint32_t nsites = 0;
  uint64_t check_blocks = 64;   // VGPU_TURBO_PTXHYB_CHECK_BLOCKS=<n>|all: the blocks a checked launch checks (from the first)
  bool fault = false;   // VGPU_TURBO_PTXHYB_FAULT (the test's negative case), read at bind
  Entry* e = nullptr;
  RunFn run = nullptr;
  OneFn one = nullptr;
  bool check = false;
  std::vector<Tlb> T;
  std::vector<uint32_t> param_off, param_size;
  Ctx c{};
  // the call-out's view of the warp
  void* interp = nullptr;
  void* warp = nullptr;
  const void* ctx = nullptr;
  uint64_t clock0 = 0;
  uint64_t callouts = 0;
};

inline int cb_window(void* memp, uint64_t addr, uint64_t* lo, uint64_t* hi, uint8_t** host) {
  return static_cast<const MemoryManager*>(memp)->view_window(addr, lo, hi, host) ? 1 : 0;
}

struct Engine {
  // Interpreter::run_warp_until_yield's question, where it would ask run_micro_batch: how many instructions the translated code ran
  // (0: none, the loop goes on as before).
  static uint64_t enter(Interpreter& I, Warp& w, size_t idx, const BlockCtx& ctx, uint64_t slice, uint64_t& issued) {
    if (I.hyb_owner_ != I.cur_) bind(I);
    Bound* b = static_cast<Bound*>(I.hyb_.get());
    if (!b || !b->run || w.paths.size() != 1 || !I.fast_enabled_) return 0;
    Path& path = w.paths[idx];
    const size_t pc = path.pc;
    if (pc >= b->e->tr.inline_at.size() || !b->e->tr.inline_at[pc]) return 0;
    // The batch's limits: the step budget, the slice (the caller took `issued` for the first instruction), a progress report.
    uint64_t lim = I.cfg_.max_steps > w.steps ? I.cfg_.max_steps - w.steps : 0;
    if (slice) lim = std::min<uint64_t>(lim, slice >= issued ? slice - issued + 1 : 1);
    if (I.progress_) lim = std::min<uint64_t>(lim, (0x100000 - (I.stats_.instructions & 0xFFFFF)) & 0xFFFFF);
    if (lim == 0) return 0;
    Ctx& c = b->c;
    c.r32 = reinterpret_cast<uint32_t(*)[64]>(w.regs32.data());
    c.r64 = reinterpret_cast<uint64_t(*)[64]>(w.regs64.data());
    c.p = w.preds.data();
    c.w32 = w.written32.data();
    c.w64 = w.written64.data();
    c.tid[0] = w.tid_x.data();
    c.tid[1] = w.tid_y.data();
    c.tid[2] = w.tid_z.data();
    c.shared = (ctx.shared && !ctx.shadow && !I.mem_.shared_fault_armed()) ? ctx.shared->data() : nullptr;
    c.shared_size = ctx.shared ? ctx.shared->size() : 0;
    for (int i = 0; i < 3; ++i) c.ctaid[i] = ctx.ctaid[i], c.ntid[i] = ctx.ntid[i], c.nctaid[i] = ctx.nctaid[i];
    {   // the warp's windows: its slot by its first lane's linear thread id
      const uint64_t lin = (uint64_t{w.tid_z[0]} * ctx.ntid[1] + w.tid_y[0]) * ctx.ntid[0] + w.tid_x[0];
      c.T = b->T.data() + (lin / 32 % kWarpSlots) * b->nsites;
    }
    c.pc = pc;
    c.mask = path.mask;
    c.lim = lim;
    c.steps0 = w.steps;
    c.turn_start = I.turn_start_;
    c.n = 0;
    c.store_gate = w.store_gate ? 1 : 0;
    c.yield = 0;
    c.took = 0;
    b->interp = &I;
    b->warp = &w;
    b->ctx = &ctx;
    b->clock0 = ctx.clock ? *ctx.clock : 0;
    b->callouts = 0;
    uint64_t n = 0;
    bool check = b->check;
    if (check && b->check_blocks != UINT64_MAX) {   // a checked launch checks its first and last blocks; the rest run translated
      const uint64_t nb = uint64_t{ctx.nctaid[0]} * ctx.nctaid[1] * ctx.nctaid[2];
      const uint64_t lin = (uint64_t{ctx.ctaid[2]} * ctx.nctaid[1] + ctx.ctaid[1]) * ctx.nctaid[0] + ctx.ctaid[0];
      check = lin < b->check_blocks || lin + kCheckTail >= nb;
    }
    if (check) {
      n = check_one(I, w, ctx, *b, pc);
    } else {
      b->run(&c);
      n = c.n;
      if (n != 0 && !c.took) path.pc = c.pc;   // (after a call-out the warp did not come back from, the interpreter left its state)
      if (c.yield) w.yield_now = true;
    }
    if (n == 0) return 0;
    const uint64_t lanes = static_cast<uint64_t>(__builtin_popcountll(c.mask));
    I.stats_.instructions += n;
    I.stats_.thread_instructions += n * lanes;
    if (ctx.clock) *ctx.clock = b->clock0 + n;
    w.steps = c.steps0 + n;
    issued += n - 1;
    b->e->n_inline.fetch_add(n - b->callouts, std::memory_order_relaxed);
    b->e->n_callout.fetch_add(b->callouts, std::memory_order_relaxed);
    return n;
  }

  static void bind(Interpreter& I) {
    I.hyb_owner_ = I.cur_;
    I.hyb_.reset();
    if (I.cur_ != &I.fn_ || I.W_ != 32u) return;
    Entry* e = nullptr;
    {
      Registry& r = reg();
      std::lock_guard<std::mutex> l(r.mu);
      auto it = r.by_fn.find(I.cur_);
      if (it != r.by_fn.end()) e = it->second.get();
    }
    if (!e || e->active.load() <= 0 || e->state.load() != 2) return;
    auto b = std::make_shared<Bound>();
    b->e = e;
    b->run = e->run.load();
    b->one = e->one.load();
    b->check = e->checking.load() > 0;
    if (!b->run || (b->check && !b->one)) return;
    // A window per memory instruction per warp slot: the warps of a block interleave, and one shared window was refilled at every turn.
    b->T.assign(size_t{e->nsites} * kWarpSlots, Tlb{0, 0, nullptr});
    b->nsites = e->nsites;
    b->fault = b->check && env_on("VGPU_TURBO_PTXHYB_FAULT");
    if (const char* cb = env_str("VGPU_TURBO_PTXHYB_CHECK_BLOCKS"))
      b->check_blocks = std::strcmp(cb, "all") == 0 ? UINT64_MAX : std::strtoull(cb, nullptr, 10);
    for (const auto& [off, size] : I.params_.by_index) b->param_off.push_back(off), b->param_size.push_back(size);
    b->param_off.push_back(0);
    b->param_size.push_back(0);
    Ctx& c = b->c;
    c.params = I.params_.bytes.data();
    c.param_off = b->param_off.data();
    c.param_size = b->param_size.data();
    c.mem = &I.mem_;
    c.window = cb_window;
    c.callout = callout;
    c.eng = b.get();
    I.hyb_ = std::move(b);
  }

  // One instruction the translated code hands to the interpreter: the loop's own dispatch, after the bookkeeping the loop would have
  // done up to it. 1 when the warp is still on one path, ready, at pc + 1, with the same lanes: the translated code goes on.
  static int callout(Ctx* c, uint64_t pc, uint64_t n) {
    Bound& b = *static_cast<Bound*>(c->eng);
    Interpreter& I = *static_cast<Interpreter*>(b.interp);
    Warp& w = *static_cast<Warp*>(b.warp);
    const BlockCtx& ctx = *static_cast<const BlockCtx*>(b.ctx);
    ++b.callouts;
    w.paths[0].pc = pc;
    w.paths[0].issued_at = c->steps0 + n;   // (what select_path stamps before the instruction)
    w.steps = c->steps0 + n + 1;
    if (ctx.clock) *ctx.clock = b.clock0 + n + 1;
    interpret(I, w, ctx, pc);
    return (w.state == Warp::State::Ready && w.paths.size() == 1 && w.paths[0].pc == pc + 1 && w.paths[0].mask == c->mask && !w.yield_now &&
            !w.retry)
               ? 1
               : 0;
  }
  // run_warp_until_yield's dispatch of one instruction on the warp's only path.
  static void interpret(Interpreter& I, Warp& w, const BlockCtx& ctx, uint64_t pc) {
    const ptx::Instr& ins = I.cur_->body[pc];
    const ptx::MicroOp* const mu = I.micro_ ? &I.micro_[pc] : nullptr;
    if (mu && mu->kind != ptx::MicroOp::None && I.fast_enabled_ && I.exec_micro(w, *mu, w.paths[0].mask)) {
      ++w.paths[0].pc;
      return;
    }
    if (I.fast_enabled_ && (ins.op.index() == op_index<ptx::OpLd>() || ins.op.index() == op_index<ptx::OpSt>())) {
      I.step_mem(w, ctx, 0, ins);
      return;
    }
    if (I.fast_enabled_ && Interpreter::fast_kind(ins)) {
      Mask fm = w.paths[0].mask;
      if (ins.has_pred) {
        Mask p = I.read_pred(w, ins, ins.pred);
        if (ins.pred_negated) p = ~p;
        fm &= p;
      }
      if (fm == 0 || I.fast_path(w, ctx, ins, fm)) {
        ++w.paths[0].pc;
        return;
      }
    }
    I.step(w, ctx, 0, ins);
  }

  // A checked instruction: translated first (its destinations and stores put aside), then the warp put back and the interpreter's run of
  // it, which is the one kept; the two must agree. Returns 1 (one instruction ran), or 0 when the instruction is not inline at run time
  // here (the loop runs it).
  static uint64_t check_one(Interpreter& I, Warp& w, const BlockCtx& ctx, Bound& b, uint64_t pc) {
    Ctx& c = b.c;
    const std::vector<Use>& ws = b.e->tr.writes[pc];
    struct Saved {
      Use u;
      uint64_t v[64];
      uint8_t flag;
    };
    thread_local std::vector<Saved> saved, gen;   // (kept between instructions: no allocation per checked instruction)
    saved.resize(ws.size());
    auto slot = [&](const Use& u, uint8_t** f) -> void* {
      if (u.file == 'n') return *f = &w.written32[u.id], static_cast<void*>(w.regs32[u.id].data());
      if (u.file == 'w') return *f = &w.written64[u.id], static_cast<void*>(w.regs64[u.id].data());
      *f = u.id < I.fn_.num_regs32 ? &w.written32[u.id] : &w.written64[u.id - I.fn_.num_regs32];
      return &w.preds[u.id];
    };
    auto bytes = [](const Use& u) -> size_t { return u.file == 'n' ? 32 * 4 : u.file == 'w' ? 32 * 8 : 8; };
    for (size_t i = 0; i < ws.size(); ++i) {
      uint8_t* f;
      void* p = slot(ws[i], &f);
      saved[i].u = ws[i];
      std::memcpy(saved[i].v, p, bytes(ws[i]));
      saved[i].flag = *f;
    }
    c.nrec = 0;
    c.next = pc + 1;
    const int r = b.one(&c, pc);
    gen.resize(ws.size());
    for (size_t i = 0; i < ws.size(); ++i) {
      uint8_t* f;
      void* p = slot(ws[i], &f);
      gen[i].u = ws[i];
      std::memcpy(gen[i].v, p, bytes(ws[i]));
      gen[i].flag = *f;
      std::memcpy(p, saved[i].v, bytes(ws[i]));
      *f = saved[i].flag;
    }
    // (the test's negative case: VGPU_TURBO_PTXHYB_FAULT=1 spoils the translated result, which the check must catch)
    const bool fault = b.fault;
    if (r != 0 && !gen.empty() && fault) gen[0].v[0] ^= 1;
    const uint64_t next = r == 2 ? c.next : pc + 1;
    const Mask mask = c.mask;
    // The interpreter's run, as a call-out.
    const int on = callout(&c, pc, 0);
    b.callouts = 0;   // (counted as an inline instruction: it was checked)
    if (r == 0) return 1;
    b.e->n_checked.fetch_add(1, std::memory_order_relaxed);
    // The first destination whose bits differ from `want`'s, described ("" when none does).
    auto differs = [&](const std::vector<Saved>& want) -> std::string {
      for (size_t i = 0; i < ws.size(); ++i) {
        uint8_t* f;
        void* p = slot(ws[i], &f);
        if (*f == want[i].flag && std::memcmp(p, want[i].v, bytes(ws[i])) == 0) continue;
        std::string d = std::string("register ") + ws[i].file + std::to_string(ws[i].id);
        if (*f != want[i].flag) d += " (written flag)";
        const uint8_t* a = static_cast<const uint8_t*>(p);
        const uint8_t* g = reinterpret_cast<const uint8_t*>(want[i].v);
        for (size_t o = 0; o < bytes(ws[i]); ++o)
          if (a[o] != g[o]) {
            const size_t esz = ws[i].file == 'n' ? 4 : 8;
            uint64_t va = 0, vg = 0;
            std::memcpy(&va, a + o / esz * esz, esz);
            std::memcpy(&vg, g + o / esz * esz, esz);
            char buf[96];
            std::snprintf(buf, sizeof buf, " lane %zu: interpreter 0x%llx, translated 0x%llx", o / esz, static_cast<unsigned long long>(va),
                          static_cast<unsigned long long>(vg));
            d += buf;
            break;
          }
        return d;
      }
      return "";
    };
    std::string bad = differs(gen);
    // A load whose memory another host thread wrote between the two reads (blocks of one launch that talk through global memory, as
    // stream-k fix-ups do, run on several threads in turbo): the translated load is asked again after the interpreter's, from the
    // same registers; if it now agrees, or now reads other bytes than it did the first time, the difference was the race.
    if (!bad.empty() && std::holds_alternative<ptx::OpLd>(I.cur_->body[pc].op) && !fault) {
      std::vector<Saved> got(ws.size());
      for (size_t i = 0; i < ws.size(); ++i) {
        uint8_t* f;
        void* p = slot(ws[i], &f);
        got[i].u = ws[i];
        std::memcpy(got[i].v, p, bytes(ws[i]));
        got[i].flag = *f;
        std::memcpy(p, saved[i].v, bytes(ws[i]));
        *f = saved[i].flag;
      }
      c.nrec = 0;
      const int r2 = b.one(&c, pc);
      std::vector<Saved> again(ws.size());
      for (size_t i = 0; i < ws.size(); ++i) {
        uint8_t* f;
        void* p = slot(ws[i], &f);
        again[i].u = ws[i];
        std::memcpy(again[i].v, p, bytes(ws[i]));
        again[i].flag = *f;
        std::memcpy(p, got[i].v, bytes(ws[i]));   // (the interpreter's result is the one kept)
        *f = got[i].flag;
      }
      // A race when the second read agrees with the interpreter's, or differs from the first translated read (the memory is moving:
      // mul_mat_vec_f's input vector in 2 of 23 checked Ollama runs at 8 threads, never at one thread); a translation that reads
      // the wrong bytes reads the same wrong bytes twice.
      bool same = r2 != 0, moved = false;
      for (size_t i = 0; i < ws.size() && same; ++i)
        same = again[i].flag == got[i].flag && std::memcmp(again[i].v, got[i].v, bytes(ws[i])) == 0;
      for (size_t i = 0; i < ws.size() && r2 != 0 && !moved; ++i) moved = std::memcmp(again[i].v, gen[i].v, bytes(ws[i])) != 0;
      if (same || moved) {
        if (trace() && !same) {   // (the first 32-bit word of the destinations where the two translated reads differ)
          size_t i = 0, o = 0;
          for (; i < ws.size(); ++i) {
            const uint32_t* x = reinterpret_cast<const uint32_t*>(gen[i].v);
            const uint32_t* y = reinterpret_cast<const uint32_t*>(again[i].v);
            for (o = 0; o < bytes(ws[i]) / 4 && x[o] == y[o]; ++o) {}
            if (o < bytes(ws[i]) / 4) break;
          }
          if (i < ws.size())
            std::fprintf(stderr, "[vgpu][turbo] ptx hybrid: %s pc %llu: a load read three values (destination %zu word %zu: translated 0x%08x, "
                         "interpreter 0x%08x, translated again 0x%08x): a race\n", b.e->name.c_str(), static_cast<unsigned long long>(pc), i, o,
                         reinterpret_cast<const uint32_t*>(gen[i].v)[o], reinterpret_cast<const uint32_t*>(got[i].v)[o],
                         reinterpret_cast<const uint32_t*>(again[i].v)[o]);
        }
        bad.clear();
        b.e->n_raced.fetch_add(1, std::memory_order_relaxed);
      }
    }
    for (uint32_t k = 0; k < c.nrec && bad.empty(); ++k) {
      const uint32_t size = c.rec_sz[k] & 0xFF;
      uint64_t v = 0;
      if (c.rec_sz[k] & 0x100) std::memcpy(&v, ctx.shared->data() + c.rec_a[k], size);
      else I.mem_.read(c.rec_a[k], &v, size);
      const uint64_t keep = size >= 8 ? ~uint64_t{0} : (uint64_t{1} << (size * 8)) - 1;
      if ((v & keep) != (c.rec_v[k] & keep)) bad = "a stored value";
    }
    if (bad.empty() && on && w.paths[0].pc != next) bad = "the next pc";
    if (bad.empty() && !on && r == 2 && !w.paths.empty() && w.paths[0].mask == mask && w.paths.size() == 1 && w.paths[0].pc != next)
      bad = "the branch";
    if (!bad.empty()) {
      int expect = 2;
      if (b.e->state.compare_exchange_strong(expect, 4)) {
        // (VGPU_TURBO_PTXHYB_TRACE: a load's every lane, its address, the engine's read and the window's bytes, to tell the two apart)
        const auto* ld = std::get_if<ptx::OpLd>(&I.cur_->body[pc].op);
        if (trace() && ld && ld->addr.base_kind == ptx::Addr::Base::Reg && ld->addr.base_wide)
          for (int l = 0; l < 32; ++l) {
            if (!((mask >> l) & 1)) continue;
            const uint64_t a = w.regs64[ld->addr.base_id][l] + static_cast<uint64_t>(ld->addr.offset);
            uint64_t vm = 0, vw = 0;
            uint64_t lo = 0, hi = 0;
            uint8_t* host = nullptr;
            I.mem_.read(a, &vm, 8);
            const bool win = cb_window(&I.mem_, a, &lo, &hi, &host) != 0;
            if (win) if (a + 8 <= hi) std::memcpy(&vw, host + (a - lo), 8);
            std::fprintf(stderr, "[vgpu][turbo] ptx hybrid CHECK lane %d: active %d path %d addr 0x%llx engine 0x%016llx window %d 0x%016llx\n", l,
                         static_cast<int>((mask >> l) & 1), static_cast<int>((w.paths.empty() ? 0 : w.paths[0].mask >> l) & 1),
                         static_cast<unsigned long long>(a), static_cast<unsigned long long>(vm), static_cast<int>(win),
                         static_cast<unsigned long long>(vw));
            if (l != __builtin_ctzll(mask)) continue;
            // the warp's remembered windows that hold this address: a stale one (another host pointer than now) is the cause
            for (uint32_t k = 0; k < b.nsites; ++k) {
              const Tlb& t = b.c.T[k];
              if (a < t.lo || a + 8 > t.hi) continue;
              uint64_t vt = 0;
              std::memcpy(&vt, t.host + (a - t.lo), 8);
              std::fprintf(stderr, "[vgpu][turbo] ptx hybrid CHECK site %u: window 0x%llx-0x%llx host %p (now %p) reads 0x%016llx\n", k,
                           static_cast<unsigned long long>(t.lo), static_cast<unsigned long long>(t.hi), static_cast<void*>(t.host),
                           static_cast<void*>(host), static_cast<unsigned long long>(vt));
            }
          }
        std::fprintf(stderr, "[vgpu][turbo] ptx hybrid CHECK: %s: %s differs at pc %llu (%s); translated code turned off for this kernel\n",
                     b.e->name.c_str(), bad.c_str(), static_cast<unsigned long long>(pc), I.cur_->body[pc].text.c_str());
      }
      b.check = false;
      b.run = nullptr;   // (the binding stays until the interpreter moves on; enter() declines from here)
      return 1;
    }
    return 1;
  }
};

}  // namespace ptxhyb

// The warp loop's call (declared before the Interpreter class, in the same unnamed namespace).
namespace {
uint64_t ptxhyb_enter(Interpreter& I, Warp& w, size_t idx, const BlockCtx& ctx, uint64_t slice, uint64_t& issued) {
  return ptxhyb::Engine::enter(I, w, idx, ctx, slice, issued);
}
}  // namespace

#else
}  // namespace ptxhyb
#endif  // PTXHYB_EMITTER_ONLY
