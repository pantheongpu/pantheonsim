// Round 30 part H (patch 0107, docs/firstfwd-r30.md): VGPU_HOST_GPU_FIRSTFWD=1, a registered module is loaded one launched kernel at a time.
//
// A PyTorch process's first forward loads every module it launches from whole: mini-Ergo h2048 on the L4 launched 44 kernels out of ~5,600 in
// the 25 sm_86 cubins it touched (141 MB), and the simulator parsed and copied all 141 MB (sass::load), patched a copy of each for the card
// (card_image_at_sim_addresses) and had the driver load it (cuModuleLoadData): 0.4 s of a 0.8 s first forward against 0.48 s native.
// With the switch, the runtime (nvidia/src/runtime_api.cpp module_on_current) loads, for each kernel the program uses, a "cut" of the module's
// cubin: the same ELF with every section that belongs to another kernel (.text.K, .nv.info.K, .nv.constant0.K, .nv.shared.K, ...: a section whose
// name ends in "." + the name of a kernel) left in the section table with no bytes, the file compacted and its program headers recomputed. The
// sections no kernel owns (symbols, strings, .nv.info, .nv.constant4, .nv.global(.init), device functions) are in every cut. The simulator loads
// the cut (sass::load), and in turbo mode the card is given the very same bytes (card_source_for_cut in nvidia/src/fatbin_sass.cpp) when the
// card's own pick of the fatbin is the simulator's image; else the card gets the fatbin's images as before.
//
// A module is cut only when a cut cannot change what runs (plan() says why not otherwise):
//  - no Mercury section (round 32, patch 0118: the driver's finalizer rejects a cut and fails the process's next module load), unless
//    VGPU_HOST_GPU_FIRSTFWD_MERC=1 (round 36, patch 0163: such a cut in the form the finalizer takes);
//  - no relocation patches code (a kernel's code then refers to nothing outside its own section and the module-wide ones);
//  - no variable two kernels could share: every object symbol is local and one of the compiler's read-only kinds ("$str" and "__unnamed_" strings,
//    the "__cudart_" math tables, empty tag objects of size 0 or 1 such as libcu++'s customization points); no __managed__ symbol;
//  - no undefined function but vprintf, malloc, free and __assertfail (so no device-side launch);
//  - two kernels or more.
// The runtime adds its own: no __device__/__constant__/__managed__ variable registered for the module, no profiler (each cut would be a module of
// its own to it), a SASS image (PTX modules load whole). Each cut module has its own copy of the module-wide read-only data; nothing writes it.
// The whole image is still decompressed and checked (pick_cubin, the SASS ok cache) as before: the cut changes what is loaded, not what is picked.
// Off unless VGPU_HOST_GPU_FIRSTFWD=1 (read through r28_env: VGPU_HOST_GPU_DEFAULTS=0 keeps it off); turbo mode only.
// No driver, no device: plan() and cut() are pure functions of the bytes (tests/unit/test_turbo_firstfwd_r30.cpp).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r36_cutver.hpp"   // (patch 0182)

namespace vgpu::hostgpu::r30ff {

// Read once per process.
inline bool switch_on() {
  static const bool on = [] {
    const char* v = r28_env("VGPU_HOST_GPU_FIRSTFWD");
    return v && v[0] == '1' && v[1] == '\0';
  }();
  return on;
}

// Round 36 part S (patch 0155, docs/cutload-r36.md). Two things in a cut made driver 595.99.02 refuse it (cuModuleLoadData 200, an empty error log), so on
// an RTX 3080 Ti the kernels of PyTorch's sm_86 cubins stayed in the simulator: a dropped .text.K that kept its type with size 0 (dropped sections are
// SHT_NULL now, unused entries of the section table), and entries of .nv.callgraph that name a dropped function (they are left out; the kept kernel's
// stay). VGPU_HOST_GPU_FIRSTFWD_NULL=0: the old form (to compare, and to exercise the fallback below).
inline bool null_dropped() {
  static const bool on = [] {
    const char* v = std::getenv("VGPU_HOST_GPU_FIRSTFWD_NULL");
    return !(v && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// The fallback, whatever a driver refuses in a cut: the card is given the module's whole image instead (Impl::function_for), and once such a load has
// worked, no module of the process is cut any more and no cut is offered to the card. VGPU_HOST_GPU_FIRSTFWD_FALLBACK=0: off.
inline bool fallback_on() {
  static const bool on = [] {
    const char* v = std::getenv("VGPU_HOST_GPU_FIRSTFWD_FALLBACK");
    return !(v && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// Round 36 part N (patch 0163, docs/cut120-r36.md): cubins with Mercury sections (CUDA 13, sm_100 and later) are cut too. The driver finalizes a module's code
// from those sections at its first load (0.1 s a MiB, kept in its compute cache); of a cut it finalizes one kernel. What made its finalizer reject a cut
// ("malformed annotation section in input elf", or a crash) was two things: entries of the module-wide .nv.merc.nv.info that name dropped functions (left out,
// as .nv.callgraph's are), and symbols of .nv.merc.symtab in dropped sections (made undefined). VGPU_HOST_GPU_FIRSTFWD_MERC=1 turns it on; off unless set (read through r28_env, not in 0090's list).
// (patch 0182, vgpu/host_gpu_r36_cutver.hpp) `sm`: the simulated device's architecture. With VGPU_HOST_GPU_CUTVER=1 a switch that is not set is on for
// sm_100 and newer when the driver is one the cuts were tested on; sm 0 (not known): only a switch that is set.
inline bool merc_on(int sm = 0) {
  static const bool old = r36cv::rule(0).cut, now = r36cv::rule(100).cut;
  return sm >= 100 ? now : old;
}
inline std::atomic<bool>& cuts_refused() {
  static std::atomic<bool> v{false};
  return v;
}

// Tests only (round 36 part Z7, docs/cutguard-r36.md): VGPU_HOST_GPU_FIRSTFWD_CRASH=<text>, the cut of a kernel whose name holds the text is made wrong: its
// Mercury sections are emptied, the form drivers 615 and 620 crash on (docs/cutdrv-r36.md section 1).
inline bool crash_cut(const std::string& kernel) {
  static const std::string t = [] {
    const char* v = std::getenv("VGPU_HOST_GPU_FIRSTFWD_CRASH");
    return std::string(v ? v : "");
  }();
  return !t.empty() && kernel.find(t) != std::string::npos;
}

struct Shdr {
  uint32_t name = 0, type = 0;
  uint64_t flags = 0, addr = 0, offset = 0, size = 0;
  uint32_t link = 0, info = 0;
  uint64_t align = 0, entsize = 0;
};
struct Phdr {
  uint32_t type = 0, flags = 0;
  uint64_t offset = 0, vaddr = 0, paddr = 0, filesz = 0, memsz = 0, align = 0;
};

// What cut() needs of a module's cubin, read once.
struct Plan {
  bool ok = false;
  bool merc = false;                                 // the image has Mercury sections (plan() was allowed them)
  std::string why;                                   // !ok: why the module is loaded whole
  std::vector<Shdr> sh;
  std::vector<Phdr> ph;
  std::vector<int> owner;                            // per section: the kernel (index into kernels) it belongs to, or -1 (every cut keeps it)
  std::vector<std::string> kernels;
  std::unordered_map<std::string, int> kernel_ix;
  uint64_t phoff = 0;
  size_t size = 0;
};

namespace detail {
template <class T>
inline bool rd(const uint8_t* d, size_t n, uint64_t at, T* out) {
  if (at > n || sizeof(T) > n - at) return false;
  std::memcpy(out, d + at, sizeof(T));
  return true;
}
inline std::string_view cstr(const uint8_t* d, size_t n, uint64_t at) {
  if (at >= n) return {};
  const void* z = std::memchr(d + at, 0, n - at);
  if (!z) return {};
  return std::string_view(reinterpret_cast<const char*>(d + at), static_cast<const uint8_t*>(z) - (d + at));
}
inline bool starts(std::string_view s, std::string_view p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }
// Walks the attributes of a .nv.info-like section: 4 bytes (format, attribute, 16-bit value), and for format 4 `value` more bytes. f(offset, length, format,
// attribute, first word of the payload); false when f said so or the bytes do not add up.
template <class F>
inline bool each_attr(const uint8_t* d, size_t n, F f) {
  for (size_t o = 0; o < n;) {
    uint16_t v = 0;
    if (n - o < 4) return false;
    std::memcpy(&v, d + o + 2, 2);
    const size_t len = 4 + (d[o] == 4 ? size_t{v} : 0);
    uint32_t w = 0;
    if (d[o] == 0 || d[o] > 4 || len > n - o) return false;
    if (d[o] == 4 && v >= 4) std::memcpy(&w, d + o + 4, 4);
    if (!f(o, len, d[o], d[o + 1], w)) return false;
    o += len;
  }
  return true;
}
}  // namespace detail

constexpr uint32_t kShtSymtab = 2, kShtRela = 4, kShtNobits = 8, kShtRel = 9;
constexpr uint32_t kPtPhdr = 6;
constexpr uint32_t kShtMercRela = 0x70000082, kShtMercInfo = 0x70000083, kShtMercSymtab = 0x70000085;   // .nv.merc.rela.*, .nv.merc.nv.info[.K], .nv.merc.symtab
constexpr uint32_t kShtCallgraph = 0x70000001;   // .nv.callgraph: pairs of 32-bit symbol indexes (caller, callee); (0, -1 .. -4) are marks, not functions

inline Plan plan(const uint8_t* d, size_t n, bool merc = merc_on()) {
  using namespace detail;
  Plan p;
  p.size = n;
  const auto no = [&](std::string why) {
    p.ok = false;
    p.why = std::move(why);
    return p;
  };
  if (n < 64 || d[0] != 0x7f || d[1] != 'E' || d[2] != 'L' || d[3] != 'F' || d[4] != 2 || d[5] != 1) return no("not a 64-bit little-endian ELF image");
  uint16_t type = 0, phentsize = 0, phnum = 0, shentsize = 0, shnum = 0, shstrndx = 0;
  uint64_t shoff = 0;
  rd(d, n, 16, &type);
  rd(d, n, 0x20, &p.phoff);
  rd(d, n, 0x28, &shoff);
  rd(d, n, 0x36, &phentsize);
  rd(d, n, 0x38, &phnum);
  rd(d, n, 0x3a, &shentsize);
  rd(d, n, 0x3c, &shnum);
  rd(d, n, 0x3e, &shstrndx);
  if (type != 2) return no("not a linked image (ET_EXEC)");
  if (shentsize != 64 || shnum == 0 || shstrndx >= shnum || (phnum && phentsize != 56)) return no("unexpected header sizes");
  if (shoff > n || uint64_t{shnum} * 64 > n - shoff || p.phoff > n || uint64_t{phnum} * 56 > n - p.phoff) return no("headers past the end of the image");
  p.sh.resize(shnum);
  for (uint16_t i = 0; i < shnum; ++i) {
    Shdr& s = p.sh[i];
    const uint64_t o = shoff + uint64_t{i} * 64;
    rd(d, n, o, &s.name), rd(d, n, o + 4, &s.type), rd(d, n, o + 8, &s.flags), rd(d, n, o + 16, &s.addr), rd(d, n, o + 24, &s.offset);
    rd(d, n, o + 32, &s.size), rd(d, n, o + 40, &s.link), rd(d, n, o + 44, &s.info), rd(d, n, o + 48, &s.align), rd(d, n, o + 56, &s.entsize);
    if (s.type != kShtNobits && (s.offset > n || s.size > n - s.offset)) return no("a section runs past the end of the image");
  }
  p.ph.resize(phnum);
  for (uint16_t i = 0; i < phnum; ++i) {
    Phdr& h = p.ph[i];
    const uint64_t o = p.phoff + uint64_t{i} * 56;
    rd(d, n, o, &h.type), rd(d, n, o + 4, &h.flags), rd(d, n, o + 8, &h.offset), rd(d, n, o + 16, &h.vaddr), rd(d, n, o + 24, &h.paddr);
    rd(d, n, o + 32, &h.filesz), rd(d, n, o + 40, &h.memsz), rd(d, n, o + 48, &h.align);
  }
  const uint64_t shstr = p.sh[shstrndx].offset;
  std::vector<std::string_view> names(shnum);
  std::unordered_map<std::string_view, uint16_t> by_name;
  for (uint16_t i = 0; i < shnum; ++i) {
    names[i] = cstr(d, n, shstr + p.sh[i].name);
    by_name.emplace(names[i], i);
  }
  // Round 32 part A (patch 0118, docs/cutfix-r32.md): a cubin with Mercury sections (CUDA 13, sm_100 and later: .nv.capmerc.text.K, .nv.merc.*), from
  // which the driver finalizes the code it loads, is not cut. In a cut the other kernels' .nv.capmerc.text sections are empty, the driver's finalizer
  // rejects the image ("malformed annotation section in input elf"), loads the SASS anyway (CUDA_SUCCESS), and the NEXT cuModuleLoadData of the
  // process, whatever its image, returns CUDA_ERROR_UNKNOWN (999). On the RTX PRO 6000 with its own generation simulated, every cut given to the card
  // made another module fail that way (14 on mini-B: 31,126 launches kept in the simulator), and the card cuBLAS's own load could be the one that failed.
  for (uint16_t i = 1; i < shnum; ++i)
    if (starts(names[i], ".nv.capmerc.") || starts(names[i], ".nv.merc.")) {
      if (!merc) return no("Mercury sections (sm_100 and later): the driver cannot finalize a cut");
      p.merc = true;   // (round 36, patch 0163)
    }
  // Kernels: as sass::parse_cubin finds them, a .nv.info.<K> with a .text.<K>.
  for (uint16_t i = 1; i < shnum; ++i) {
    if (!starts(names[i], ".nv.info.")) continue;
    const std::string_view k = names[i].substr(9);
    if (k.empty() || !by_name.count(std::string(".text.") + std::string(k))) continue;
    if (p.kernel_ix.emplace(std::string(k), static_cast<int>(p.kernels.size())).second) p.kernels.emplace_back(k);
  }
  if (p.kernels.size() < 2) return no("fewer than two kernels");
  // The owner of each section: the longest kernel name it ends in after a dot ("." + K at the end of the name).
  p.owner.assign(shnum, -1);
  for (uint16_t i = 1; i < shnum; ++i) {
    const std::string_view nm = names[i];
    for (size_t at = 1; at < nm.size(); ++at) {
      if (nm[at] != '.') continue;
      if (const auto it = p.kernel_ix.find(std::string(nm.substr(at + 1))); it != p.kernel_ix.end()) {
        p.owner[i] = it->second;
        break;
      }
    }
  }
  for (uint16_t i = 1; i < shnum; ++i) {
    const Shdr& s = p.sh[i];
    if (p.merc && s.type == kShtRela && s.size == 0) continue;   // (patch 0163: CUDA 13 writes an empty .rela.text.K beside the Mercury one, in 298 of torch's 476 sm_120 cubins)
    if ((s.type == kShtRel || s.type == kShtRela) && s.info < shnum && starts(names[s.info], ".text."))
      return no("relocations in code (" + std::string(names[s.info].substr(0, 80)) + ")");
    if (p.owner[i] >= 0 && (s.type == kShtSymtab || s.type == kShtRel || s.type == kShtRela)) {
      if (s.type == kShtSymtab) return no("a symbol table that belongs to a kernel");
    }
  }
  if (p.merc) {   // (round 36, patch 0163) what cut() relies on: known module-wide attributes, and Mercury code that names no other kernel
    for (uint16_t i = 1; i < shnum; ++i) {
      const Shdr& s = p.sh[i];
      if (s.type == kShtMercInfo && p.owner[i] < 0) {
        const bool known = s.link < shnum && p.sh[s.link].type == kShtMercSymtab && each_attr(d + s.offset, s.size, [](size_t, size_t len, int fmt, int attr, uint32_t) {
          return fmt != 4 || (len == 12 && (attr == 0x11 || attr == 0x12 || attr == 0x2f));   // (FRAME_SIZE, MIN_STACK_SIZE, REGCOUNT: a function's symbol and a number)
        });
        if (!known) return no("a Mercury attribute this code does not know");
      }
      if (s.type == kShtMercRela && p.owner[i] >= 0) {
        if (s.link >= shnum || p.sh[s.link].type != kShtMercSymtab || s.entsize != 24) return no("an unexpected Mercury relocation table");
        const Shdr& tab = p.sh[s.link];
        for (uint64_t o = 0; o + 24 <= s.size; o += 24) {
          uint32_t sym = 0;
          uint16_t shndx = 0;
          rd(d, n, s.offset + o + 12, &sym);
          if (sym >= tab.size / 24) return no("a Mercury relocation of no symbol");
          rd(d, n, tab.offset + uint64_t{sym} * 24 + 6, &shndx);
          if (shndx < shnum && p.owner[shndx] >= 0 && p.owner[shndx] != p.owner[i]) return no("Mercury code that names another kernel");
        }
      }
    }
  }
  // Symbols: variables and calls.
  for (uint16_t i = 0; i < shnum; ++i) {
    const Shdr& s = p.sh[i];
    if (s.type != kShtSymtab) continue;
    if (s.entsize != 24 || s.link >= shnum) return no("an unexpected symbol table");
    const uint64_t strtab = p.sh[s.link].offset;
    for (uint64_t k = 0; k < s.size / 24; ++k) {
      const uint64_t o = s.offset + k * 24;
      uint32_t nm = 0;
      uint8_t info = 0, other = 0;
      uint16_t shndx = 0;
      uint64_t size = 0;
      rd(d, n, o, &nm), rd(d, n, o + 4, &info), rd(d, n, o + 5, &other), rd(d, n, o + 6, &shndx), rd(d, n, o + 16, &size);
      const std::string_view name = cstr(d, n, strtab + nm);
      const uint8_t typ = info & 0xf, bind = info >> 4;
      if (other & 4) return no("a __managed__ symbol");
      if (typ == 1 && shndx != 0) {   // STT_OBJECT, defined
        if (bind != 0) return no("a global variable (" + std::string(name.substr(0, 80)) + ")");
        if (!(starts(name, "$str") || starts(name, "__unnamed_") || starts(name, "__cudart_") || size <= 1))
          return no("a module variable (" + std::string(name.substr(0, 80)) + ")");
      }
      if (typ == 2 && shndx == 0 && !name.empty() && name != "vprintf" && name != "malloc" && name != "free" && name != "__assertfail")
        return no("a call to " + std::string(name.substr(0, 80)));
    }
  }
  p.ok = true;
  return p;
}

// The module's image with only `keep`'s own sections (and every section no kernel owns). Empty when `keep` is not a kernel of the plan.
inline std::string cut(const uint8_t* d, size_t n, const Plan& p, const std::string& keep, bool null_type = null_dropped()) {
  const auto kit = p.kernel_ix.find(keep);
  if (!p.ok || n != p.size || kit == p.kernel_ix.end()) return {};
  const int k = kit->second;
  const size_t shnum = p.sh.size();
  std::vector<Shdr> sh = p.sh;
  std::vector<char> drop(shnum, 0);
  for (size_t i = 1; i < shnum; ++i) drop[i] = p.owner[i] >= 0 && p.owner[i] != k;
  // The sections in their order in the file, the dropped ones left with no bytes at the place they would have been.
  std::vector<size_t> order;
  order.reserve(shnum);
  for (size_t i = 1; i < shnum; ++i) order.push_back(i);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return p.sh[a].offset != p.sh[b].offset ? p.sh[a].offset < p.sh[b].offset : a < b; });
  uint64_t bytes = 64;
  for (size_t i : order)
    if (!drop[i] && p.sh[i].type != kShtNobits) bytes += p.sh[i].size + (p.sh[i].align > 1 ? p.sh[i].align : 0);
  std::string out;
  out.reserve(bytes + shnum * 64 + p.ph.size() * 56 + 16);
  out.assign(reinterpret_cast<const char*>(d), 64);
  const auto gone = [&](const Shdr& tab, uint32_t sym) {   // a function whose code this cut leaves out
    uint16_t shndx = 0;
    return sym != 0 && sym < tab.size / 24 && detail::rd(d, n, tab.offset + uint64_t{sym} * 24 + 6, &shndx) && shndx < shnum && drop[shndx];
  };
  size_t last = 0;   // the last section whose bytes were copied whole
  for (size_t i : order) {
    Shdr& s = sh[i];
    if (drop[i]) {
      s.offset = out.size();
      s.size = 0;
      if (null_type) s.type = 0;   // SHT_NULL (round 36, patch 0155)
      continue;
    }
    if (s.type == kShtNobits) {
      s.offset = out.size();
      continue;
    }
    if (p.merc && last && s.size && p.sh[last].offset == s.offset && p.sh[last].size == s.size) {   // (round 36, patch 0163) .nv.merc.nv.global.init and the like: the
      s.offset = sh[last].offset;                                                                    // bytes of the plain section, once in the cut as in the image
      continue;
    }
    const uint64_t al = s.align > 1 ? s.align : 1;
    out.append((al - out.size() % al) % al, '\0');
    s.offset = out.size();
    if (null_type && s.type == kShtCallgraph && s.link < shnum && p.sh[s.link].type == kShtSymtab) {   // (round 36, patch 0155)
      const Shdr& tab = p.sh[s.link];
      for (uint64_t o = 0; o + 8 <= p.sh[i].size; o += 8) {
        uint32_t caller = 0, callee = 0;
        detail::rd(d, n, p.sh[i].offset + o, &caller), detail::rd(d, n, p.sh[i].offset + o + 4, &callee);
        if (!gone(tab, caller) && !gone(tab, callee)) out.append(reinterpret_cast<const char*>(d) + p.sh[i].offset + o, 8);
      }
      s.size = out.size() - s.offset;
      continue;
    }
    if (null_type && s.type == kShtMercInfo && p.owner[i] < 0 && s.link < shnum && p.sh[s.link].type == kShtMercSymtab) {   // (round 36, patch 0163)
      const Shdr& tab = p.sh[s.link];
      detail::each_attr(d + p.sh[i].offset, p.sh[i].size, [&](size_t o, size_t len, int fmt, int, uint32_t w) {
        if (fmt != 4 || !gone(tab, w)) out.append(reinterpret_cast<const char*>(d) + p.sh[i].offset + o, len);
        return true;
      });
      s.size = out.size() - s.offset;
      continue;
    }
    out.append(reinterpret_cast<const char*>(d) + p.sh[i].offset, p.sh[i].size);
    if (null_type && s.type == kShtMercSymtab)   // (round 36, patch 0163) the symbols of dropped code: undefined, their indexes kept (the finalizer crashes on them)
      for (uint32_t k2 = 1; k2 < s.size / 24; ++k2)
        if (gone(p.sh[i], k2)) std::memset(&out[s.offset + uint64_t{k2} * 24 + 6], 0, 18);   // (section, value, size)
    last = i;
  }
  if (p.merc && crash_cut(keep)) {   // (tests only)
    uint16_t shstrndx = 0;
    detail::rd(d, n, 0x3e, &shstrndx);
    for (Shdr& s : sh)
      if (const std::string_view nm = detail::cstr(d, n, p.sh[shstrndx].offset + s.name); detail::starts(nm, ".nv.capmerc.") || detail::starts(nm, ".nv.merc.")) s.type = 0, s.size = 0;
  }
  // Program headers: each segment spans the sections it spanned (by file offset), less the dropped ones.
  std::vector<Phdr> ph = p.ph;
  out.append((8 - out.size() % 8) % 8, '\0');
  const uint64_t shoff = out.size();
  const uint64_t phoff = shoff + shnum * 64;
  for (size_t j = 0; j < ph.size(); ++j) {
    Phdr& h = ph[j];
    const Phdr& o = p.ph[j];
    if (o.type == kPtPhdr || (o.offset == p.phoff && o.filesz == p.ph.size() * 56)) {   // the table itself
      h.offset = phoff;
      continue;
    }
    uint64_t lo = ~uint64_t{0}, hi = 0;
    for (size_t i = 1; i < shnum; ++i) {
      const Shdr& s0 = p.sh[i];
      if (s0.type == kShtNobits || s0.size == 0 || s0.offset < o.offset || s0.offset + s0.size > o.offset + o.filesz || drop[i]) continue;
      lo = std::min(lo, sh[i].offset);
      hi = std::max(hi, sh[i].offset + sh[i].size);
    }
    const uint64_t tail = o.memsz > o.filesz ? o.memsz - o.filesz : 0;   // (NOBITS after the file bytes)
    if (lo > hi) {
      h.offset = phoff;
      h.filesz = 0;
      h.memsz = tail;
      continue;
    }
    h.offset = lo;
    h.filesz = hi - lo;
    h.memsz = h.filesz + tail;
  }
  for (const Shdr& s : sh) {
    char b[64];
    std::memcpy(b, &s.name, 4), std::memcpy(b + 4, &s.type, 4), std::memcpy(b + 8, &s.flags, 8), std::memcpy(b + 16, &s.addr, 8);
    std::memcpy(b + 24, &s.offset, 8), std::memcpy(b + 32, &s.size, 8), std::memcpy(b + 40, &s.link, 4), std::memcpy(b + 44, &s.info, 4);
    std::memcpy(b + 48, &s.align, 8), std::memcpy(b + 56, &s.entsize, 8);
    out.append(b, 64);
  }
  for (const Phdr& h : ph) {
    char b[56];
    std::memcpy(b, &h.type, 4), std::memcpy(b + 4, &h.flags, 4), std::memcpy(b + 8, &h.offset, 8), std::memcpy(b + 16, &h.vaddr, 8);
    std::memcpy(b + 24, &h.paddr, 8), std::memcpy(b + 32, &h.filesz, 8), std::memcpy(b + 40, &h.memsz, 8), std::memcpy(b + 48, &h.align, 8);
    out.append(b, 56);
  }
  std::memcpy(&out[0x20], &phoff, 8);
  std::memcpy(&out[0x28], &shoff, 8);
  return out;
}

// The process's counts, printed at exit (host_gpu_firstfwd: in src/runtime/host_gpu.cpp's summary).
struct Stats {
  std::atomic<uint64_t> planned{0}, split{0}, whole{0}, cuts{0}, whole_bytes{0}, cut_bytes{0}, card_same{0}, card_fatbin{0},
      cut_refused{0}, cut_fallback{0},   // (patch 0155) cuts the driver refused, and those whose whole module it then loaded
      sym_whole{0};   // split modules loaded whole again after all, at the program's first use of one of their registered variables
  std::atomic<uint64_t> plan_ns{0}, cut_ns{0};
  char first_why[64] = {0};   // (set once, under the runtime's API lock; a plain array: the summary runs at exit, after static strings are gone)
};
inline Stats& stats() {
  static Stats s;
  return s;
}
inline void summary() {
  if (!switch_on()) return;
  Stats& s = stats();
  std::fprintf(stderr,
               "host_gpu_firstfwd: on=1 modules=%llu split=%llu whole=%llu cuts=%llu split_mib=%.1f cut_mib=%.1f card_cut=%llu card_fatbin=%llu "
               "sym_whole=%llu cut_refused=%llu cut_fallback=%llu plan_s=%.6f cut_s=%.6f first_whole_why=%s\n",
               static_cast<unsigned long long>(s.planned.load()), static_cast<unsigned long long>(s.split.load()),
               static_cast<unsigned long long>(s.whole.load()), static_cast<unsigned long long>(s.cuts.load()), s.whole_bytes.load() / 1048576.0,
               s.cut_bytes.load() / 1048576.0, static_cast<unsigned long long>(s.card_same.load()), static_cast<unsigned long long>(s.card_fatbin.load()),
               static_cast<unsigned long long>(s.sym_whole.load()), static_cast<unsigned long long>(s.cut_refused.load()),
               static_cast<unsigned long long>(s.cut_fallback.load()), s.plan_ns.load() * 1e-9, s.cut_ns.load() * 1e-9, s.first_why[0] ? s.first_why : "-");
}

}  // namespace vgpu::hostgpu::r30ff
