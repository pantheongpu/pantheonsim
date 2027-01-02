// Turbo (patch 0039, docs/ergo-llamadec.md): which kernel a PTX entry is, in a way that survives a rebuild of the same source.
// Included by ptx_host_kernels.inc (patch 0031), inside namespace ptxk.
//
// Patch 0031 knew a kernel by its mangled name and an FNV-1a hash of its instructions' text as written. That text carries names
// the compiler makes up per build: register numbers (%r12), label numbers ($L__BB25_2: the same template compiled into two
// translation units of one libggml-cuda.so gets two numberings), the parameters' names (which repeat the kernel's mangled name) and,
// for kernels in an anonymous namespace, the translation unit's hash in the name itself (_INTERNAL_0c5e4959_11_binbcast_cu_6840010b).
// None of those changes what the kernel does; each changes the hash.
//
// The canonical print hashes what decides behaviour and nothing else, so two builds that differ only in those names get one print:
//   * every parameter's size, in order, and the number of instructions;
//   * every instruction's text with
//       - a register named <prefix><number> with one of the prefixes nvcc declares (%r %rd %rs %f %fd %p %h %hh %rq) renamed to its
//         prefix and the order of its first appearance in the body (so %r12, if it is the 7th %r register met, is %r#7);
//       - a label in a branch replaced by the index of the instruction it goes to (from the parsed branch, not the text);
//       - a parameter's name replaced by its position (P#3);
//       - any _INTERNAL_<8 hex>_ and _cu_<8 hex> hash in a name reduced to _INTERNAL_ / _cu_;
//     and the guard (@%p / @!%p, renamed like any register) is part of the text;
//   * everything else verbatim: opcodes and their suffixes, types, immediates, address offsets, special registers (%tid.x ...),
//     shared and global variable names, the order of the instructions.
// So a rebuild that allocates registers or numbers labels differently is taken; ANY change to an instruction, an immediate, the
// order of two instructions, a parameter's size or a register's class makes another print, and the kernel stays in the interpreter.
// That is the line: tolerant of naming, strict on code. A newer nvcc that schedules the same source differently is "another kernel"
// here (safe, not taken); docs/ergo-llamadec.md says what was measured across real builds.
//
// The name is compared after the same hash reduction (canonical_name), so the kernel's own name may carry another translation
// unit hash too. A canonical print is computed once per distinct raw text (the raw FNV-1a of 0031, a few microseconds) and cached.

// The name with translation-unit hashes reduced (_INTERNAL_0c5e4959_ -> _INTERNAL_, _cu_6840010b -> _cu_).
inline std::string canonical_name(std::string_view s) {
  const auto hex8 = [&](size_t at) {
    if (at + 8 > s.size()) return false;
    for (size_t k = 0; k < 8; ++k)
      if (!std::isxdigit(static_cast<unsigned char>(s[at + k]))) return false;
    return true;
  };
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    if (s.compare(i, 10, "_INTERNAL_") == 0 && hex8(i + 10) && i + 18 < s.size() && s[i + 18] == '_') {
      out += "_INTERNAL_";
      i += 19;
      continue;
    }
    if (s.compare(i, 4, "_cu_") == 0 && hex8(i + 4) && (i + 12 == s.size() || !std::isxdigit(static_cast<unsigned char>(s[i + 12])))) {
      out += "_cu_";
      i += 12;
      continue;
    }
    out += s[i++];
  }
  return out;
}

inline uint64_t canonical_print(const ptx::EntryFn& fn) {
  uint64_t h = 0xcbf29ce484222325ull;
  const auto mix = [&h](const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
  };
  const auto mix32 = [&](uint32_t v) { mix(&v, 4); };
  const auto mixs = [&](std::string_view s) { mix(s.data(), s.size()); mix32(0xFFFFFFFFu); };
  mix32(static_cast<uint32_t>(fn.params.size()));
  for (const ptx::ParamDecl& p : fn.params) mix32(p.size), mix32(p.local_mem ? 1u : 0u);
  mix32(static_cast<uint32_t>(fn.body.size()));
  std::unordered_map<std::string, uint32_t> params;
  for (size_t i = 0; i < fn.params.size(); ++i) params.emplace(fn.params[i].name, static_cast<uint32_t>(i));
  static const char* const kPrefixes[] = {"r", "rd", "rs", "f", "fd", "p", "h", "hh", "rq"};
  std::unordered_map<std::string, uint32_t> regs;          // "%r12" -> ordinal within its prefix
  std::unordered_map<std::string, uint32_t> next_by_prefix;
  const auto ident = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$' || c == '.'; };
  std::string tok;
  for (const ptx::Instr& ins : fn.body) {
    const std::string& t = ins.text;
    const bool is_bra = std::holds_alternative<ptx::OpBra>(ins.op);
    std::string canon;
    canon.reserve(t.size());
    for (size_t i = 0; i < t.size();) {
      const char c = t[i];
      if (c == '%') {   // a register or a special register
        size_t j = i + 1;
        while (j < t.size() && std::isalpha(static_cast<unsigned char>(t[j]))) ++j;
        size_t k = j;
        while (k < t.size() && std::isdigit(static_cast<unsigned char>(t[k]))) ++k;
        const std::string prefix = t.substr(i + 1, j - i - 1);
        const bool numbered = k > j && (k == t.size() || !ident(t[k]) || t[k] == '.');
        bool renamed = false;
        if (numbered)
          for (const char* p : kPrefixes)
            if (prefix == p) {
              const std::string full = t.substr(i, k - i);
              auto it = regs.find(full);
              if (it == regs.end()) it = regs.emplace(full, next_by_prefix[prefix]++).first;
              canon += '%';
              canon += prefix;
              canon += '#';
              canon += std::to_string(it->second);
              renamed = true;
              break;
            }
        if (!renamed) canon.append(t, i, k - i);
        i = k;
        continue;
      }
      if (std::isalpha(static_cast<unsigned char>(c)) || c == '_' || c == '$') {
        size_t j = i;
        while (j < t.size() && (std::isalnum(static_cast<unsigned char>(t[j])) || t[j] == '_' || t[j] == '$')) ++j;
        tok.assign(t, i, j - i);
        if (is_bra && tok[0] == '$') canon += "$L";   // (the target is mixed in from the parsed branch below)
        else if (auto it = params.find(tok); it != params.end()) canon += "P#" + std::to_string(it->second);
        else if (tok.find("_INTERNAL_") != std::string::npos || tok.find("_cu_") != std::string::npos) canon += canonical_name(tok);
        else canon += tok;
        i = j;
        continue;
      }
      canon += c;
      ++i;
    }
    mixs(canon);
    mix32(ins.has_pred ? (ins.pred_negated ? 2u : 1u) : 0u);
    if (const auto* bra = std::get_if<ptx::OpBra>(&ins.op)) mix32(static_cast<uint32_t>(bra->target));
  }
  return h;
}

// 0031's raw print (the text as written): the cache key.
inline uint64_t raw_print(const ptx::EntryFn& fn) {
  uint64_t h = 0xcbf29ce484222325ull;
  const auto mix = [&h](const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
  };
  const auto mix32 = [&](uint32_t v) { mix(&v, 4); };
  mix32(static_cast<uint32_t>(fn.params.size()));
  for (const ptx::ParamDecl& p : fn.params) mix32(p.size), mix32(p.local_mem ? 1u : 0u);
  mix(fn.name.data(), fn.name.size());
  mix32(static_cast<uint32_t>(fn.body.size()));
  for (const ptx::Instr& ins : fn.body) {
    mix(ins.text.data(), ins.text.size());
    mix32(0xFFFFFFFFu);
    mix32(ins.has_pred ? (ins.pred_negated ? 2u : 1u) : 0u);
    if (const auto* bra = std::get_if<ptx::OpBra>(&ins.op)) mix32(static_cast<uint32_t>(bra->target));
  }
  return h;
}

// The same source compiled for another architecture (patch 0228, docs/cpuollama-r38.md). One library carries a kernel's PTX once per
// architecture, and nvcc has two code generators: sm_75 to sm_90a mostly get one body, sm_100 and later another (other registers, another
// order, blocks split elsewhere), so another print under the same name. ptx_kernel_builds.inc lists, per print the host code was written
// against, the prints of the other bodies of the two Ollama libraries for which the host code was compared with the interpreter byte by
// byte on the body's own PTX (the unit tests with the other architecture's PTX, *.sm120.ptx.inc). Nothing else is let through.
struct OtherBody {
  uint64_t known, print;
};
#include "vgpu/exec/ptx_kernel_builds.inc"
inline bool same_kernel(uint64_t known, uint64_t print) {
  if (known == print) return true;
  static const std::unordered_multimap<uint64_t, uint64_t> by_print = [] {
    std::unordered_multimap<uint64_t, uint64_t> m;
    for (const OtherBody& b : kOtherBodies) m.emplace(b.print, b.known);
    return m;
  }();
  for (auto [a, z] = by_print.equal_range(print); a != z; ++a)
    if (a->second == known) return true;
  return false;
}

// canonical_print, computed once per distinct raw text.
inline uint64_t canonical_of(const ptx::EntryFn& fn) {
  const uint64_t raw = raw_print(fn);
  static std::mutex mu;
  static std::unordered_map<uint64_t, uint64_t> canon_of_raw;
  std::lock_guard<std::mutex> lock(mu);
  auto c = canon_of_raw.find(raw);
  return c != canon_of_raw.end() ? c->second : canon_of_raw.emplace(raw, canonical_print(fn)).first->second;
}

// A kernel the host code knows: its canonical name and canonical print, and the number the dispatcher gives it.
struct KnownKernel {
  const char* name;   // canonical_name of the mangled name
  uint64_t print;     // canonical_print of the build the host code was written against
  int kind;
  const char* tag;    // short name for the log and the tally
};

// The kernels, from every file that adds some (ptx_host_kernels.inc and the ones it includes): a file appends its table with
// register_kernels() from a static initializer.
inline std::vector<KnownKernel>& known_kernels() {
  static std::vector<KnownKernel> v;
  return v;
}
inline bool register_kernels(std::initializer_list<KnownKernel> ks) {
  for (const KnownKernel& k : ks) known_kernels().push_back(k);
  return true;
}

// What a kernel is: -1 when it is none the host code knows (or its name is one but its code is another build's: then `other_build`).
// Cached by raw print, so the canonical one is computed once per distinct kernel text.
struct MatchResult {
  int kind = -1;
  const KnownKernel* known = nullptr;
  bool other_build = false;
  uint64_t print = 0;
};
inline MatchResult match_kernel(const ptx::EntryFn& fn) {
  // The name first: every kernel the host code does not know leaves here after a hash-table lookup.
  static const std::unordered_map<std::string, std::vector<const KnownKernel*>> by_name = [] {
    std::unordered_map<std::string, std::vector<const KnownKernel*>> m;
    for (const KnownKernel& k : known_kernels()) m[k.name].push_back(&k);
    return m;
  }();
  auto it = fn.name.find("_INTERNAL_") == std::string::npos && fn.name.find("_cu_") == std::string::npos ? by_name.find(fn.name)
                                                                                                       : by_name.find(canonical_name(fn.name));
  if (it == by_name.end()) return {};
  const uint64_t print = canonical_of(fn);
  MatchResult r;
  r.print = print;
  for (const KnownKernel* k : it->second)
    if (same_kernel(k->print, print)) {
      r.kind = k->kind, r.known = k;
      return r;
    }
  r.other_build = true;
  return r;
}
