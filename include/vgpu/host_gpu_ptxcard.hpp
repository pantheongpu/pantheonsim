// Round 17 (docs/ergo-ocard.md): a program's own PTX kernels on the host card in turbo mode. Text and arithmetic only: no driver, no device (the runtime's part
// is in src/runtime/host_gpu.cpp; tests/unit/test_turbo_ptx_card.cpp runs this file alone).
//
// A module the card runs from PTX is compiled by the driver into a module of its own (vgpu/host_gpu_source.hpp). Three things kept such kernels in the simulator
// for a program like Ollama (ggml-cuda), whose every module is PTX (docs/ergo-card.md, section 2):
//   1. the module's variables. The driver gives the card's module its own copy of each, and two copies cannot both be the truth, so a module whose code names a
//      variable was refused. Here the PTX the card is given is rewritten so that every `mov.u64 %r, <variable>` loads the SIMULATOR's address of the variable
//      from a table (ptx_card_rewrite): the card then reads and writes the simulator's copy, which the window mirrors like any allocation. The card's own copy
//      is left declared and is never named.
//   2. no instruction count. The size policy (patch 0020) costs a launch by the kernel's static instruction count, which only a SASS image gave: the count of a
//      PTX kernel is the number of instruction statements of its body and of the functions it calls, and a backward branch says it has a loop (ptx_card_scan).
//   3. no record of what a launch wrote, so a launch on the card made every tracked chunk the card's and the simulator's next launch pulled all of it back. Every
//      store, atomic and reduction to global memory in the rewritten PTX also sets one byte of a map on the card, one byte per 64 KiB of the device window; the
//      runtime reads the map's spans after the launch and only the chunks it names become the card's (wmap_spans, wmap_written_chunks).
// The rewritten text depends on the module's text and the device window only (the addresses are in the table, which the runtime fills after the driver has
// loaded the module), so the driver's compile cache answers for it in a later process.
//
// The parser is for the PTX nvcc writes (directives at module level a line each, bodies of statements and scopes) and refuses what it cannot place: a block
// comment, a comment inside a statement, a variable named anywhere but in a plain `mov` of its address, a store whose address it cannot read. A refusal leaves
// the module where it was before this file: in the simulator.
#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 28 fold, patch 0090: the switches on when not set)

namespace vgpu::hostgpu {

inline constexpr const char* kPtxCardTable = "__vgpu_ocard_tab";   // [0]: the write map's address on the card; [1 + i]: the simulator's address of variable i
inline constexpr unsigned kWmapShift = 16;                         // one map byte per 64 KiB (the Residency's chunk)

struct PtxKernelCost {
  uint64_t instrs = 0;   // instruction statements of the kernel and of every function it can call, each counted once
  bool loop = false;     // a branch to a label defined before it, in the kernel or in a function it calls
};

struct PtxCardScan {
  bool ok = false;
  std::string why;                              // !ok: what the parser could not place
  std::vector<std::string> globals;             // the module's .global variables that an instruction names, in declaration order (the table's entries 1..)
  std::map<std::string, PtxKernelCost> costs;   // by kernel (.entry) name
  size_t stores = 0;                            // stores, atomics and reductions that may write global memory
  size_t functions = 0;
};

namespace ptxcard {

struct Line {
  size_t begin = 0, end = 0;   // [begin, end) of the raw text, the newline excluded
  size_t b = 0, e = 0;         // the same without the comment and the blanks around
};

// (round 23: ASCII tests written out, not the C library's locale-aware calls, which were a fifth of the scan's time; PTX text is ASCII)
inline bool ident_char(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '$'; }
inline bool blank(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v'; }

// A search that stops at the line's end (round 28 part AA, docs/prefill120-r28.md). std::string::find from a line's start runs on through the rest of the
// text when the line has no match: `t.find(x, b) < e` was asked for every module-level declaration and every line of an initialiser, and on ggml-cuda's
// modules (1 to 5 MB of PTX, 22 of them) that was a third of the first request's time. Both give exactly `t.find(x, b) < e`.
inline bool char_before(const std::string& t, char c, size_t b, size_t e) {
  e = std::min(e, t.size());
  return b < e && std::memchr(t.data() + b, c, e - b) != nullptr;
}
inline bool text_before(const std::string& t, std::string_view s, size_t b, size_t e) {   // (a match may start before `e` and end after it)
  e = std::min(e, t.size());
  if (b >= e || s.empty()) return false;
  const size_t stop = std::min(t.size(), e + s.size() - 1);
  const size_t at = std::string_view(t.data() + b, stop - b).find(s);
  return at != std::string_view::npos && b + at < e;
}

// The next line from `at` (which moves past its newline); false at the end of the text.
inline bool next_line(const std::string& t, size_t& at, Line& l) {
  if (at >= t.size()) return false;
  l.begin = at;
  size_t nl = t.find('\n', at);
  if (nl == std::string::npos) nl = t.size();
  l.end = nl;
  at = nl + 1;
  size_t e = l.end;
  for (size_t i = l.begin; i + 1 < l.end; ++i)
    if (t[i] == '/' && t[i + 1] == '/') { e = i; break; }
  size_t b = l.begin;
  while (b < e && blank(t[b])) ++b;
  while (e > b && (blank(t[e - 1]) || t[e - 1] == '\0')) --e;
  l.b = b;
  l.e = e;
  return true;
}

// The blank- and comma-separated words of [b, e).
inline void words(const std::string& t, size_t b, size_t e, std::vector<std::pair<size_t, size_t>>& out) {
  out.clear();
  size_t i = b;
  while (i < e) {
    while (i < e && (blank(t[i]) || t[i] == ',' || t[i] == '\n')) ++i;
    const size_t s = i;
    while (i < e && !blank(t[i]) && t[i] != ',' && t[i] != '\n') ++i;
    if (i > s) out.emplace_back(s, i);
  }
}
inline bool word_is(const std::string& t, const std::pair<size_t, size_t>& w, const char* s) {
  const size_t n = std::strlen(s);
  return w.second - w.first == n && t.compare(w.first, n, s) == 0;
}
inline bool linkage_word(const std::string& t, const std::pair<size_t, size_t>& w) {
  return word_is(t, w, ".visible") || word_is(t, w, ".extern") || word_is(t, w, ".weak") || word_is(t, w, ".common") || word_is(t, w, ".hidden");
}

// The name a variable declaration's first line declares ("" when it cannot be read): `.global .align 4 .b8 name[16] = {` gives "name".
inline std::string decl_name(const std::string& t, size_t b, size_t e) {
  size_t stop = b;
  while (stop < e && t[stop] != '=' && t[stop] != ';') ++stop;
  while (stop > b && blank(t[stop - 1])) --stop;
  size_t s = stop;
  while (s > b && !blank(t[s - 1])) --s;
  std::string tok = t.substr(s, stop - s);
  if (const size_t br = tok.find('['); br != std::string::npos) tok.resize(br);
  if (tok.empty() || std::isdigit(static_cast<unsigned char>(tok[0]))) return {};
  for (char c : tok)
    if (!ident_char(c)) return {};
  return tok;
}

// One function-body statement: [b, e) of the text, from its first character to its `;` (or a label's `:`).
struct Stmt {
  size_t b = 0, e = 0;
};

enum class Site : uint8_t { None, Reloc, Store };
struct SiteInfo {
  Site kind = Site::None;
  std::string guard;      // "@%p1 " or "@!%p1 " or ""
  std::string reg;        // Reloc: the destination register; Store: the address register ("" for an immediate address)
  std::string off;        // Store: the offset after the register ("" or "+8", "+-8"), or the immediate address
  size_t var = 0;         // Reloc: index into Parsed::globals
};

struct Function {
  std::string name;
  bool entry = false;
  size_t open = 0;                 // just after the body's `{`
  uint64_t instrs = 0;
  bool loop = false;
  std::vector<std::string> calls;
};

struct Parsed {
  bool ok = false;
  std::string why;
  std::vector<std::string> globals;                    // every .global variable the module declares that is not managed (candidates)
  std::vector<Function> functions;
  std::vector<std::pair<Stmt, SiteInfo>> sites;        // the statements a rewrite changes, in text order
  std::set<std::string> named;                         // the candidates some instruction names
  size_t table_at = 0;                                 // where the table's declaration goes (the start of a line at module level)
  size_t stores = 0;
};

// `at`: just after a body's opening brace. The position just after the matching close (npos: none). Scopes and vector operands both balance.
inline size_t skip_body(const std::string& t, size_t at) {
  int depth = 1;
  for (size_t i = at; i < t.size(); ++i) {
    const char c = t[i];
    if (c == '/' && i + 1 < t.size() && t[i + 1] == '/') {
      i = t.find('\n', i);
      if (i == std::string::npos) return i;
      continue;
    }
    if (c == '{') ++depth;
    else if (c == '}' && --depth == 0) return i + 1;
  }
  return std::string::npos;
}

// (round 34 part N, patch 0135) VGPU_HOST_GPU_PTXLLVM ("1", in 0090's list, read through r28_env: patch 0090 includes vgpu/host_gpu_r28_defaults.hpp here): the parser reads the text LLVM's NVPTX back end writes
// (Triton's kernels: `.loc` lines, `[ %r + 0 ]`, DWARF `.section` blocks). Off, such a module is refused as before. Resolved at the first parse; a test sets
// llvm_text_state() to 0 or 1 itself.
inline std::atomic<int>& llvm_text_state() {
  static std::atomic<int> s{-1};
  return s;
}
inline bool llvm_text() {
  int v = llvm_text_state().load(std::memory_order_relaxed);
  if (v < 0) {
    const char* e = r28_env("VGPU_HOST_GPU_PTXLLVM");
    v = e && e[0] == '1' && !e[1];
    llvm_text_state().store(v, std::memory_order_relaxed);
  }
  return v != 0;
}

// A `.loc` or `.file` directive at `i` (the word, then a blank): line-number information, one line, no `;` (round 34 part N).
inline bool loc_directive(const std::string& t, size_t i) {
  for (const char* d : {".loc", ".file"}) {
    const size_t n = std::strlen(d);
    if (t.compare(i, n, d) == 0 && i + n < t.size() && (t[i + n] == ' ' || t[i + n] == '\t')) return true;
  }
  return false;
}

// Everything both passes need. Module level is read a line at a time (a directive starts a line there); a function's body a statement at a time (nvcc writes
// scopes and several statements on one line: `{ .reg .b16 low,high;`, `cvt.f32.f16 %f1, low;}`).
inline Parsed parse(const std::string& t) {
  Parsed out;
  const auto fail = [&](std::string why) {
    out.ok = false;
    out.why = std::move(why);
    return out;
  };
  if (t.find("/*") != std::string::npos) return fail("a block comment");
  std::vector<std::pair<size_t, size_t>> w;
  const auto is_fn = [&](bool* entry) {
    bool fn = false;
    *entry = false;
    for (const auto& x : w) {
      const bool e = word_is(t, x, ".entry") || t.compare(x.first, 7, ".entry(") == 0;
      *entry = *entry || e;
      fn = fn || e || word_is(t, x, ".func");
    }
    return fn;
  };
  // Pass 1: the module's variables.
  std::map<std::string, size_t> var_index;
  std::set<std::string> other_vars;   // .const and managed variables, textures, module-level .shared: not relocated
  {
    size_t at = 0;
    Line l;
    bool header = false;
    while (next_line(t, at, l)) {
      if (l.b == l.e) continue;
      if (l.e - l.b == 1 && t[l.b] == '{') {   // a function's body
        at = skip_body(t, l.e);
        if (at == std::string::npos) return fail("a function body that does not end");
        header = false;
        continue;
      }
      if (header && t[l.e - 1] == ';') {   // a prototype's end
        header = false;
        continue;
      }
      if (t[l.b] != '.') continue;
      words(t, l.b, l.e, w);
      size_t k = 0;
      while (k < w.size() && linkage_word(t, w[k])) ++k;
      if (k >= w.size()) continue;
      bool entry = false;
      if (is_fn(&entry)) {
        header = t[l.e - 1] != ';';
        continue;
      }
      if (header) continue;   // (a parameter line of a function's header)
      const bool global = word_is(t, w[k], ".global"), cnst = word_is(t, w[k], ".const"), shared = word_is(t, w[k], ".shared");
      if (!global && !cnst && !shared) continue;
      const std::string name = decl_name(t, l.b, l.e);
      if (name.empty()) return fail("a module variable whose name cannot be read");
      bool tex = false;
      for (const auto& x : w) tex = tex || word_is(t, x, ".texref") || word_is(t, x, ".tex") || word_is(t, x, ".surfref") || word_is(t, x, ".samplerref");
      const bool managed = text_before(t, ".managed", l.b, l.e);   // (was t.find(".managed", l.b) < l.e: to the end of the text for every variable)
      if (global && !tex && !managed) {
        if (!var_index.count(name)) {
          var_index[name] = out.globals.size();
          out.globals.push_back(name);
        }
      } else {
        other_vars.insert(name);
      }
    }
  }
  // (most identifiers of a body are parameters and labels: only one that starts like a variable and has a variable's length is looked up)
  bool var_first[256] = {};
  uint64_t var_lens = 0;
  for (const std::string& n : out.globals) {
    var_first[static_cast<uint8_t>(n[0])] = true;
    var_lens |= uint64_t{1} << std::min<size_t>(n.size(), 63);
  }
  for (const std::string& n : other_vars) {
    var_first[static_cast<uint8_t>(n[0])] = true;
    var_lens |= uint64_t{1} << std::min<size_t>(n.size(), 63);
  }
  const auto add_names = [&](std::set<std::string>& to, size_t b, size_t e) {   // the identifiers of [b, e) that are not registers or directive words
    for (size_t p = b; p < e; ++p)
      if (ident_char(t[p]) && (p == b || (!ident_char(t[p - 1]) && t[p - 1] != '.' && t[p - 1] != '%'))) {
        size_t j = p;
        while (j < e && ident_char(t[j])) ++j;
        to.insert(t.substr(p, j - p));
        p = j - 1;
      }
  };
  // Pass 2: the functions.
  size_t at = 0;
  Line l;
  enum class Mode { Module, Decl, Header } mode = Mode::Module;
  int parens = 0;
  bool table_placed = false, after_section = false;
  const bool llvm = llvm_text();
  Function* cur = nullptr;
  std::set<std::string> labels, locals;
  std::string op;
  while (next_line(t, at, l)) {
    if (l.b == l.e) continue;
    if (mode == Mode::Decl) {   // the initialiser's later lines
      if (char_before(t, ';', l.b, l.e)) mode = Mode::Module;
      continue;
    }
    if (mode == Mode::Module) {
      // (round 34 part N, patch 0135) A `.section` directive's block (`.section .debug_abbrev { .b8 1 ... }`: the DWARF data LLVM's NVPTX back end writes
      // after the functions for Triton's kernels) holds data, no code and no variable: it is passed over whole.
      if (llvm && l.e - l.b == 1 && t[l.b] == '{' && after_section) {
        at = skip_body(t, l.e);
        if (at == std::string::npos) return fail("a section that does not end");
        after_section = false;
        continue;
      }
      after_section = t.compare(l.b, 8, ".section") == 0 && (l.b + 8 == l.e || blank(t[l.b + 8]));
      if (t[l.b] != '.') return fail("a module-level line that is not a directive");
      words(t, l.b, l.e, w);
      bool entry = false;
      const bool fn = is_fn(&entry);
      size_t k = 0;
      while (k < w.size() && linkage_word(t, w[k])) ++k;
      const bool decl = !fn && k < w.size() && (word_is(t, w[k], ".global") || word_is(t, w[k], ".const") || word_is(t, w[k], ".shared"));
      if ((fn || decl) && !table_placed) {
        out.table_at = l.begin;
        table_placed = true;
      }
      if (decl) {
        if (!char_before(t, ';', l.b, l.e)) mode = Mode::Decl;
        continue;
      }
      if (!fn) continue;
      // The function's name: the word after `.entry`, or after `.func` and its optional return parameter.
      size_t p = t.find(entry ? ".entry" : ".func", l.b) + (entry ? 6 : 5);
      while (p < l.e && blank(t[p])) ++p;
      if (!entry && p < l.e && t[p] == '(') {
        int d = 0;
        for (; p < l.e; ++p) {
          d += t[p] == '(';
          d -= t[p] == ')';
          if (d == 0) { ++p; break; }
        }
        while (p < l.e && blank(t[p])) ++p;
      }
      size_t q = p;
      while (q < l.e && (ident_char(t[q]) || t[q] == '.')) ++q;
      if (q == p) return fail("a function whose name cannot be read");
      out.functions.emplace_back();
      cur = &out.functions.back();
      cur->name = t.substr(p, q - p);
      cur->entry = entry;
      labels.clear();
      mode = Mode::Header;
      parens = 0;
      for (size_t i = q; i < l.e; ++i) parens += t[i] == '(' ? 1 : t[i] == ')' ? -1 : 0;
      add_names(locals, q, l.e);
      if (parens == 0 && t[l.e - 1] == ';') {   // a prototype
        out.functions.pop_back();
        cur = nullptr;
        mode = Mode::Module;
      }
      continue;
    }
    // Mode::Header
    if (!(l.e - l.b == 1 && t[l.b] == '{')) {
      for (size_t i = l.b; i < l.e; ++i) parens += t[i] == '(' ? 1 : t[i] == ')' ? -1 : 0;
      add_names(locals, l.b, l.e);
      if (parens == 0 && t[l.e - 1] == ';') {   // a prototype over several lines
        out.functions.pop_back();
        cur = nullptr;
        mode = Mode::Module;
      }
      continue;
    }
    // The body, a statement at a time.
    cur->open = l.e;
    size_t i = l.e;
    int depth = 1;
    while (depth > 0) {
      while (i < t.size() && (blank(t[i]) || t[i] == '\n')) ++i;
      if (i >= t.size()) return fail("a function body that does not end");
      if (t[i] == '/' && i + 1 < t.size() && t[i + 1] == '/') {
        i = t.find('\n', i);
        if (i == std::string::npos) return fail("a function body that does not end");
        continue;
      }
      if (t[i] == '{') { ++depth; ++i; continue; }
      if (t[i] == '}') { --depth; ++i; continue; }
      // (round 34 part N, patch 0135) A line-number directive (`.loc 1 147 0`, `.file`) has no `;`: it ends with its line, and the comment after it with
      // it. LLVM's NVPTX back end (Triton, clang) writes one before nearly every statement, each with a `// file.py:147:0` comment, and nvcc -lineinfo
      // writes them too: the parser took the next line into the same statement and refused the module ("a comment inside a statement").
      if (llvm && loc_directive(t, i)) {
        i = t.find('\n', i);
        if (i == std::string::npos) return fail("a function body that does not end");
        continue;
      }
      Stmt st;
      st.b = i;
      bool one_word = true, label = false, ended = false;
      for (size_t j = i; j < t.size(); ++j) {
        const char c = t[j];
        if (c == ';') { st.e = j + 1; ended = true; break; }
        if (c == ':' && one_word && j > i && t[j - 1] != ':' && (j + 1 >= t.size() || t[j + 1] != ':')) { st.e = j + 1; ended = label = true; break; }
        if (blank(c) || c == '\n') one_word = false;
        if (c == '/' && j + 1 < t.size() && t[j + 1] == '/') return fail("a comment inside a statement");
      }
      if (!ended) return fail("a statement that does not end");
      i = st.e;
      if (label) {
        labels.insert(t.substr(st.b, st.e - st.b - 1));
        locals.insert(t.substr(st.b, st.e - st.b - 1));
        continue;
      }
      words(t, st.b, st.e, w);
      if (w.empty()) continue;
      size_t wi = 0;
      std::string guard;
      if (t[w[0].first] == '@') {
        guard = t.substr(w[0].first, w[0].second - w[0].first);
        wi = 1;
      }
      if (wi >= w.size()) return fail("a guard with no instruction");
      op.assign(t, w[wi].first, w[wi].second - w[wi].first);
      if (!op.empty() && op.back() == ';') op.pop_back();
      if (op.empty()) continue;   // (a lone `;`)
      if (op[0] == '.') {   // a declaration inside the body: its names must not be a variable's
        add_names(locals, w[wi].second, st.e);
        continue;
      }
      ++cur->instrs;
      const std::string base = op.substr(0, op.find('.'));
      if (base == "bra") {
        std::string target(t, w.back().first, w.back().second - w.back().first);
        if (!target.empty() && target.back() == ';') target.pop_back();
        if (labels.count(target)) cur->loop = true;
      } else if (base == "call") {
        size_t p = w[wi].second;
        while (p < st.e && (blank(t[p]) || t[p] == '\n')) ++p;
        if (p < st.e && t[p] == '(') {
          int d = 0;
          for (; p < st.e; ++p) {
            d += t[p] == '(';
            d -= t[p] == ')';
            if (d == 0) { ++p; break; }
          }
          while (p < st.e && (blank(t[p]) || t[p] == ',' || t[p] == '\n')) ++p;
        }
        size_t q = p;
        while (q < st.e && (ident_char(t[q]) || t[q] == '.')) ++q;
        if (q > p) cur->calls.push_back(t.substr(p, q - p));
      }
      // The module's variables this statement names (every identifier after the instruction's own word that is not a register or a number).
      size_t named_at = std::string::npos, named_var = 0, named_count = 0;
      for (size_t p = w[wi].second; p < st.e; ++p) {
        const char c = t[p];
        if (c == '%') {   // a register
          ++p;
          while (p < st.e && (ident_char(t[p]) || t[p] == '.')) ++p;
          --p;
          continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c))) {   // a number (0x.., 0f.., 0d..)
          while (p < st.e && ident_char(t[p])) ++p;
          --p;
          continue;
        }
        if (!ident_char(c)) continue;
        size_t j = p;
        while (j < st.e && ident_char(t[j])) ++j;
        if (var_first[static_cast<uint8_t>(c)] && ((var_lens >> std::min<size_t>(j - p, 63)) & 1)) {
          const std::string id(t, p, j - p);
          if (const auto v = var_index.find(id); v != var_index.end()) {
            named_at = p;
            named_var = v->second;
            ++named_count;
          } else if (other_vars.count(id) && base != "ld" && base != "st" && base != "mov" && base != "atom" && base != "red") {
            return fail("the variable " + id + " in " + op);
          }
        }
        p = j - 1;
      }
      if (named_count) {
        // Only `mov.u64 %r, name;` (the form nvcc writes for a variable's address) is rewritten; any other use refuses the module.
        const std::string& name = out.globals[named_var];
        const bool mov = (op == "mov.u64" || op == "mov.b64") && named_count == 1 && w.size() == wi + 3 && t[w[wi + 1].first] == '%' &&
                         w[wi + 2].first == named_at && w[wi + 2].second - w[wi + 2].first == name.size() + 1 && t[w[wi + 2].second - 1] == ';';
        if (!mov) return fail("the variable " + name + " is named by " + op + ", not by a plain mov of its address");
        SiteInfo s;
        s.kind = Site::Reloc;
        s.guard = guard.empty() ? std::string() : guard + " ";
        s.reg.assign(t, w[wi + 1].first, w[wi + 1].second - w[wi + 1].first);
        s.var = named_var;
        out.named.insert(name);
        out.sites.emplace_back(st, std::move(s));
        continue;
      }
      if (base == "st" || base == "atom" || base == "red") {
        // (a store with a state space other than global memory writes nothing the window holds)
        if (op.find(".local") != std::string::npos || op.find(".shared") != std::string::npos || op.find(".param") != std::string::npos) continue;
        const size_t lb = t.find('[', w[wi].second);
        const size_t rb = lb == std::string::npos ? lb : t.find(']', lb);
        if (lb == std::string::npos || rb == std::string::npos || rb > st.e) return fail(op + " with no address");
        size_t p = lb + 1;
        while (p < rb && blank(t[p])) ++p;
        SiteInfo s;
        s.kind = Site::Store;
        s.guard = guard.empty() ? std::string() : guard + " ";
        if (t[p] == '%') {
          size_t q = p + 1;
          while (q < rb && ident_char(t[q])) ++q;
          s.reg.assign(t, p, q - p);
          while (q < rb && blank(t[q])) ++q;
          std::string off(t, q, rb - q);
          // (round 34 part N, patch 0135: LLVM's NVPTX back end writes `[ %rd211 + 0 ]`, blanks around the sign: the offset is read without them)
          if (llvm) off.erase(std::remove_if(off.begin(), off.end(), [](char c) { return blank(c) || c == '\n'; }), off.end());
          if (!off.empty()) {   // "+8", "+-8"
            if (off[0] != '+') return fail(op + " with an address the rewrite cannot read");
            size_t d = 1;
            if (d < off.size() && off[d] == '-') ++d;
            if (d == off.size()) return fail(op + " with an address the rewrite cannot read");
            for (; d < off.size(); ++d)
              if (!std::isdigit(static_cast<unsigned char>(off[d]))) return fail(op + " with an address the rewrite cannot read");
          }
          s.off = off;
        } else if (std::isdigit(static_cast<unsigned char>(t[p]))) {
          std::string imm(t, p, rb - p);
          while (!imm.empty() && blank(imm.back())) imm.pop_back();
          for (char c : imm)
            if (!std::isalnum(static_cast<unsigned char>(c))) return fail(op + " with an address the rewrite cannot read");
          s.off = imm;
        } else {
          // A name: a .shared or .local symbol through a generic store is not global memory; anything else (a module variable was caught above) is not followed.
          size_t q = p;
          while (q < rb && ident_char(t[q])) ++q;
          const std::string id(t, p, q - p);
          if (other_vars.count(id) || locals.count(id)) continue;
          return fail(op + " to the name " + id);
        }
        ++out.stores;
        out.sites.emplace_back(st, std::move(s));
      }
    }
    cur = nullptr;
    mode = Mode::Module;
    at = t.find('\n', i);
    at = at == std::string::npos ? t.size() : at + 1;
  }
  if (mode != Mode::Module) return fail("the text ends inside a function or a declaration");
  for (const std::string& g : out.globals)
    if (locals.count(g)) return fail("the variable " + g + " shares its name with a label, a parameter or a register declaration");
  if (!table_placed) out.table_at = t.size();
  out.ok = true;
  return out;
}

// Parse once (round 28 part AA, docs/prefill120-r28.md; VGPU_HOST_GPU_PARSE_ONCE=1, off unless exactly 1). A module the card is given as PTX is parsed by
// ptx_card_scan when it is loaded and again by ptx_card_rewrite when its first kernel is placed: on ggml-cuda's 21 modules (75 MB of PTX) the two
// parses were most of the card's text work in the first request. parse is a pure function of the text, so the first call's result is kept, with the
// whole text, until a later call asks for the same text (it is then handed over and forgotten: each text was parsed exactly twice) or until
// kParseKeep newer texts or kParseKeepBytes of them push it out. A text is found only by an equal text (size first, then every byte).
inline constexpr size_t kParseKeep = 64;
inline constexpr size_t kParseKeepBytes = size_t(512) << 20;
inline bool parse_once_on() {
  static const bool on = [] { const char* v = vgpu::hostgpu::r28_env("VGPU_HOST_GPU_PARSE_ONCE"); return v && std::strcmp(v, "1") == 0; }();
  return on;
}
struct ParseKeep {
  std::mutex mu;
  struct Entry { std::string text; std::shared_ptr<const Parsed> p; };
  std::deque<Entry> kept;   // newest first
  size_t bytes = 0;
  uint64_t hits = 0, misses = 0;
};
// Made at the first call and never destroyed (round 34 fix): the LOAD workers parse here (ptx_card_rewrite), and the atexit handler that drains them
// (host_gpu.cpp) is registered when the runtime starts, before this object is first made, so a destructor would run first and leave a worker
// erasing from a freed deque in a process that ends while the workers still run (llama-server --list-devices: docs/pickkeep-r34.md).
inline ParseKeep& parse_keep() { static ParseKeep* const k = new ParseKeep; return *k; }
inline std::shared_ptr<const Parsed> parse_shared(const std::string& t, bool on) {
  if (!on) return std::make_shared<const Parsed>(parse(t));
  ParseKeep& k = parse_keep();
  {
    std::lock_guard<std::mutex> g(k.mu);
    for (auto it = k.kept.begin(); it != k.kept.end(); ++it)
      if (it->text.size() == t.size() && it->text == t) {
        std::shared_ptr<const Parsed> p = std::move(it->p);
        k.bytes -= it->text.size();
        k.kept.erase(it);
        ++k.hits;
        return p;
      }
    ++k.misses;
  }
  auto p = std::make_shared<const Parsed>(parse(t));
  if (t.size() <= kParseKeepBytes) {
    std::lock_guard<std::mutex> g(k.mu);
    k.kept.push_front({t, p});
    k.bytes += t.size();
    while (k.kept.size() > kParseKeep || k.bytes > kParseKeepBytes) {
      k.bytes -= k.kept.back().text.size();
      k.kept.pop_back();
    }
  }
  return p;
}
inline std::shared_ptr<const Parsed> parse_once(const std::string& t) { return parse_shared(t, parse_once_on()); }

}  // namespace ptxcard

// What the rewrite needs to know of a module's PTX, and the instruction estimate of each of its kernels.
inline PtxCardScan ptx_card_scan(const std::string& text) {
  PtxCardScan out;
  const std::shared_ptr<const ptxcard::Parsed> pp = ptxcard::parse_once(text);   // (round 28 part AA: VGPU_HOST_GPU_PARSE_ONCE)
  const ptxcard::Parsed& p = *pp;
  if (!p.ok) {
    out.why = p.why;
    return out;
  }
  out.ok = true;
  for (const std::string& g : p.globals)
    if (p.named.count(g)) out.globals.push_back(g);
  out.stores = p.stores;
  out.functions = p.functions.size();
  std::map<std::string, const ptxcard::Function*> by_name;
  for (const ptxcard::Function& f : p.functions) by_name[f.name] = &f;
  for (const ptxcard::Function& f : p.functions) {
    if (!f.entry) continue;
    PtxKernelCost c;
    std::set<const ptxcard::Function*> seen;
    std::vector<const ptxcard::Function*> todo{&f};
    while (!todo.empty()) {
      const ptxcard::Function* g = todo.back();
      todo.pop_back();
      if (!seen.insert(g).second) continue;
      c.instrs += g->instrs;
      c.loop = c.loop || g->loop;
      for (const std::string& callee : g->calls)
        if (const auto it = by_name.find(callee); it != by_name.end()) todo.push_back(it->second);
    }
    out.costs[f.name] = c;
  }
  return out;
}

struct PtxCardText {
  bool ok = false;
  std::string why;
  std::string text;        // the PTX the card is given
  bool table = false;      // it declares kPtxCardTable (it relocates a variable or records a store)
  size_t relocated = 0;    // `mov` statements that now load a variable's address from the table
  size_t recorded = 0;     // stores, atomics and reductions that now also set their byte of the write map
};

// The module's PTX for the card. `record`: every store to global memory also sets map[(address - va_base) >> kWmapShift] when that index is under `cells` (an
// address outside the window, which a generic store may hold, sets nothing). The map's address and the variables' addresses are read from the table at run time.
inline PtxCardText ptx_card_rewrite(const std::string& text, bool record, uint64_t va_base, uint64_t cells) {
  PtxCardText out;
  const std::shared_ptr<const ptxcard::Parsed> pp = ptxcard::parse_once(text);   // (round 28 part AA: VGPU_HOST_GPU_PARSE_ONCE)
  const ptxcard::Parsed& p = *pp;
  if (!p.ok) {
    out.why = p.why;
    return out;
  }
  std::vector<std::string> globals;
  std::map<size_t, size_t> slot;   // index among the candidates -> table entry
  for (size_t i = 0; i < p.globals.size(); ++i)
    if (p.named.count(p.globals[i])) {
      slot[i] = 1 + globals.size();
      globals.push_back(p.globals[i]);
    }
  const bool any_store = record && p.stores != 0;
  out.ok = true;
  if (globals.empty() && !any_store) {   // nothing to change: the card is given the module's own text
    out.text = text;
    return out;
  }
  out.table = true;
  std::string& o = out.text;
  o.reserve(text.size() + 96 * p.sites.size() + 256 * p.functions.size() + 256);
  const std::string tab = kPtxCardTable;
  const std::string minus_base = std::to_string(-static_cast<int64_t>(va_base));
  size_t at = 0, fi = 0, si = 0;
  const auto copy_to = [&](size_t to) {
    if (to > at) o.append(text, at, to - at);
    at = to;
  };
  // Three kinds of insertion points, all in text order: the table's declaration, each function's opening brace, each site.
  bool table_done = false;
  while (true) {
    const size_t next_fn = any_store && fi < p.functions.size() ? p.functions[fi].open : std::string::npos;
    const size_t next_site = si < p.sites.size() ? p.sites[si].first.b : std::string::npos;
    const size_t next_tab = table_done ? std::string::npos : p.table_at;
    const size_t next = std::min(next_tab, std::min(next_fn, next_site));
    if (next == std::string::npos) break;
    if (next == next_tab) {
      copy_to(p.table_at);
      o += ".visible .global .align 8 .u64 " + tab + "[" + std::to_string(1 + globals.size()) + "];\n";
      table_done = true;
      continue;
    }
    if (next == next_fn) {
      copy_to(next_fn);
      o += "\n.reg .b64 %vgoc_a, %vgoc_m;\n.reg .b32 %vgoc_o;\n.reg .pred %vgoc_p, %vgoc_q;\n";
      ++fi;
      continue;
    }
    const ptxcard::Stmt& st = p.sites[si].first;
    const ptxcard::SiteInfo& s = p.sites[si].second;
    ++si;
    copy_to(st.b);
    if (s.kind == ptxcard::Site::Reloc) {
      o += s.guard + "ld.global.u64 " + s.reg + ", [" + tab + "+" + std::to_string(8 * slot.at(s.var)) + "];";
      at = st.e;   // (the statement itself is dropped)
      ++out.relocated;
      continue;
    }
    if (!record) continue;
    if (!s.reg.empty()) {
      int64_t off = 0;
      if (!s.off.empty()) off = std::strtoll(s.off.c_str() + 1, nullptr, 10);
      o += "add.s64 %vgoc_a, " + s.reg + ", " + std::to_string(off - static_cast<int64_t>(va_base)) + ";\n";
    } else {
      o += "mov.u64 %vgoc_a, " + s.off + ";\nadd.s64 %vgoc_a, %vgoc_a, " + minus_base + ";\n";
    }
    o += "shr.u64 %vgoc_a, %vgoc_a, " + std::to_string(kWmapShift) + ";\nsetp.lt.u64 %vgoc_p, %vgoc_a, " + std::to_string(cells) + ";\n";
    if (!s.guard.empty()) {
      const bool neg = s.guard.size() > 1 && s.guard[1] == '!';
      const std::string pred = s.guard.substr(neg ? 2 : 1, s.guard.size() - (neg ? 3 : 2));
      if (neg) o += "not.pred %vgoc_q, " + pred + ";\nand.pred %vgoc_p, %vgoc_p, %vgoc_q;\n";
      else o += "and.pred %vgoc_p, %vgoc_p, " + pred + ";\n";
    }
    o += "ld.global.u64 %vgoc_m, [" + tab + "];\nadd.u64 %vgoc_a, %vgoc_a, %vgoc_m;\nmov.u32 %vgoc_o, 1;\n@%vgoc_p st.global.u8 [%vgoc_a], %vgoc_o;\n";
    ++out.recorded;
  }
  copy_to(text.size());
  return out;
}

// ---- the write map, read back ----------------------------------------------------------------------------------------------------------------------
// The map has one byte per 2^kWmapShift bytes of the device window [va_base, va_base + cells << kWmapShift). After a launch the runtime reads the bytes that
// cover the tracked ranges, as few copies as the layout allows: `spans` are [first cell, count) runs, two ranges whose cells are within `gap` of one another
// sharing a run. `ranges`: (base, size), sorted by base.
inline std::vector<std::pair<uint64_t, uint64_t>> wmap_spans(const std::vector<std::pair<uint64_t, uint64_t>>& ranges, uint64_t va_base, uint64_t cells, uint64_t gap) {
  std::vector<std::pair<uint64_t, uint64_t>> out;
  for (const auto& [base, size] : ranges) {
    if (!size || base < va_base) continue;
    const uint64_t first = (base - va_base) >> kWmapShift;
    if (first >= cells) continue;
    const uint64_t last = std::min<uint64_t>((base + size - 1 - va_base) >> kWmapShift, cells - 1);
    if (!out.empty() && first <= out.back().first + out.back().second + gap) {
      const uint64_t end = std::max(out.back().first + out.back().second, last + 1);
      out.back().second = end - out.back().first;
    } else {
      out.emplace_back(first, last - first + 1);
    }
  }
  return out;
}

// The chunks (of `chunk` bytes, counted from `base`) of the range [base, base + size) that a set map byte covers. `map`: the bytes of cells [first, first + count).
// A range that does not start on a cell boundary has chunks over two cells: either one set names the chunk (more than was written, never less).
inline std::vector<uint64_t> wmap_written_chunks(uint64_t base, uint64_t size, uint64_t va_base, const uint8_t* map, uint64_t first, uint64_t count, uint64_t chunk = 64 * 1024) {
  std::vector<uint64_t> out;
  if (!size || base < va_base) return out;
  const uint64_t lo = (base - va_base) >> kWmapShift, hi = (base + size - 1 - va_base) >> kWmapShift;
  if (hi < first || lo >= first + count) return out;
  const uint64_t from = std::max(lo, first), to = std::min(hi, first + count - 1);
  const uint64_t cell_bytes = uint64_t{1} << kWmapShift;
  for (uint64_t c = from; c <= to; ++c) {
    if (c + 8 <= to + 1 && !((c - first) & 7)) {   // eight clear cells at once
      uint64_t v;
      std::memcpy(&v, map + (c - first), 8);
      if (!v) {
        c += 7;
        continue;
      }
    }
    if (!map[c - first]) continue;
    const uint64_t cell_lo = va_base + c * cell_bytes, cell_hi = cell_lo + cell_bytes;   // the cell's addresses
    const uint64_t a = std::max(cell_lo, base) - base, b = std::min(cell_hi, base + size) - 1 - base;
    for (uint64_t k = a / chunk; k <= b / chunk; ++k)
      if (out.empty() || out.back() != k) out.push_back(k);
  }
  return out;
}

// ---- the policy's part (docs/ergo-ocard.md, section 4) -----------------------------------------------------------------------------------------------
// A kernel of a recorded module is not charged the whole tracked memory coming back (the rule of patch 0029's cost test, right while a card launch made every
// chunk the card's): it is charged what its last launch on the card moved, pushed and written, and nothing before it has run there once.
struct PtxCardHistory {
  std::map<std::string, uint64_t> moved;   // by kernel: the bytes pushed for, and written by, its last launch on the card
  uint64_t charge(const std::string& kernel) const {
    const auto it = moved.find(kernel);
    return it == moved.end() ? 0 : it->second;
  }
  void note(const std::string& kernel, uint64_t pushed, uint64_t written) { moved[kernel] = pushed + written; }
};

}  // namespace vgpu::hostgpu
