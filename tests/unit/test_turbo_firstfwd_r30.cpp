// Round 30 part H (patch 0107, docs/firstfwd-r30.md): VGPU_HOST_GPU_FIRSTFWD, a registered module loaded one launched kernel at a time
// (vgpu/host_gpu_r30_firstfwd.hpp). Registered twice (CMakeLists.txt): unset and _on (=1). What it pins:
//   - the switch is read as set (off unless "1");
//   - plan() of a three-kernel cubin finds the kernels as sass::parse_cubin does, and owns each kernel's sections to it and the rest to none;
//   - cut() keeps one kernel: the simulator's parse of the cut has that kernel alone, with the whole image's parameters, registers, shared memory,
//     exit offsets and code bytes; every section no kernel owns has its bytes; the others are empty; the program headers span the bytes kept;
//     sass::analyze loads the cut (code for that kernel only);
//   - a cut of a name that is not a kernel is empty;
//   - plan() refuses what a cut could change: a global or module variable, a __managed__ symbol, code relocations, a call to anything but
//     vprintf/malloc/free/__assertfail, one kernel, an image that is not ET_EXEC or is cut short, Mercury sections (round 32, patch 0118) unless
//     VGPU_HOST_GPU_FIRSTFWD_MERC=1 (round 36, patch 0163: what such a cut holds);
//   - VGPU_R30FF_CUBIN_DIR=<dir of *.cubin> (the rig: PyTorch's cubins from cuobjdump -xelf all): every kernel of every cubin plan() splits is cut,
//     and the cut's parse equals the whole one's for that kernel (not in CI: no PyTorch there).
#include <dirent.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r30_firstfwd.hpp"
#include "vgpu/host_gpu_source.hpp"
#include "vgpu/sass/cubin.hpp"
#include "vgpu/sass/exec.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace ff = vgpu::hostgpu::r30ff;

namespace {

template <class T>
void put(std::string& s, T v) {
  s.append(reinterpret_cast<const char*>(&v), sizeof v);
}

struct Sec {
  std::string name;
  uint32_t type = 1;   // PROGBITS
  std::string bytes;
  uint64_t nobits = 0;
  uint64_t align = 4;
  uint32_t link = 0, info = 0;
  uint64_t entsize = 0;
};
struct Sym {
  std::string name;
  uint8_t type = 0, bind = 0, other = 0;
  std::string section;   // "" undefined
  uint64_t value = 0, size = 0;
};

// A linked sm_86 cubin with kernels `ks` (each: .nv.info.K with one 8-byte parameter, .nv.constant0.K, .text.K of `16 * (2 + i)` bytes,
// .nv.shared.K), the module-wide .nv.info, .nv.constant4, .nv.global.init (a "$str") and .nv.global (an empty tag), plus `extra` sections and
// `syms` symbols. Program headers: PHDR, a LOAD over the constant banks and code, a LOAD over .nv.global.init and .nv.global, a LOAD of the table.
std::string make_cubin(const std::vector<std::string>& ks, std::vector<Sym> syms = {}, std::vector<Sec> extra = {}, uint16_t etype = 2) {
  std::vector<Sec> secs;
  secs.push_back({});                                   // 0: null
  secs.push_back({".shstrtab", 3, "", 0, 1});           // 1
  secs.push_back({".strtab", 3, "", 0, 1});             // 2
  secs.push_back({".symtab", 2, "", 0, 8, 2, 0, 24});   // 3
  std::string info;
  for (size_t i = 0; i < ks.size(); ++i) {   // REGCOUNT per kernel: format 4, attr 0x2f, size 8, symbol index (filled below), value
    info += std::string("\x04\x2f\x08\x00", 4);
    put<uint32_t>(info, static_cast<uint32_t>(1 + i));
    put<uint32_t>(info, static_cast<uint32_t>(20 + i));
  }
  secs.push_back({".nv.info", 0x70000000, info, 0, 4, 3});
  for (const auto& k : ks) {
    std::string ki = std::string("\x04\x17\x0c\x00", 4);   // KPARAM_INFO: index, ordinal 0 at offset 0, 8 bytes
    put<uint32_t>(ki, 0);
    put<uint32_t>(ki, 0);
    put<uint32_t>(ki, 8u << 18);
    ki += std::string("\x04\x1c\x04\x00", 4);   // EXIT_INSTR_OFFSETS: one, at 0x10
    put<uint32_t>(ki, 0x10);
    secs.push_back({".nv.info." + k, 0x70000000, ki, 0, 4, 3});
  }
  for (const Sec& e : extra) secs.push_back(e);
  secs.push_back({".nv.constant4", 1, std::string(16, '\x07'), 0, 8});
  for (const auto& k : ks) secs.push_back({".nv.constant0." + k, 1, std::string(0x168, '\0'), 0, 4});
  for (size_t i = 0; i < ks.size(); ++i) {
    std::string code;
    for (size_t w = 0; w < 2 + i; ++w) {
      put<uint64_t>(code, 0x1000 + 16 * w + i);
      put<uint64_t>(code, 0xabc0 + i);
    }
    secs.push_back({".text." + ks[i], 1, code, 0, 128});
  }
  for (size_t i = 0; i < ks.size(); ++i) secs.push_back({".nv.shared." + ks[i], 8, "", 64 * (i + 1), 16});
  secs.push_back({".nv.global.init", 1, std::string("hello\0", 6), 0, 1});
  secs.push_back({".nv.global", 8, "", 16, 1});
  const auto sec_ix = [&](const std::string& n) -> uint16_t {
    for (size_t i = 0; i < secs.size(); ++i)
      if (secs[i].name == n) return static_cast<uint16_t>(i);
    return 0;
  };
  // Symbols: the null one, the kernels (FUNC GLOBAL), a "$str" (OBJECT LOCAL) and a tag (OBJECT LOCAL, size 1), then `syms`.
  std::vector<Sym> all;
  all.push_back({});
  for (const auto& k : ks) all.push_back({k, 2, 1, 0, ".text." + k, 0, 0});
  all.push_back({"$str", 1, 0, 0, ".nv.global.init", 0, 6});
  all.push_back({"_ZN4cuda3std3__45__cpo5beginE", 1, 0, 0, ".nv.global", 0, 1});
  for (const Sym& s : syms) all.push_back(s);
  std::string strtab(1, '\0'), symtab;
  for (const Sym& s : all) {
    const uint32_t nm = s.name.empty() ? 0 : static_cast<uint32_t>(strtab.size());
    if (!s.name.empty()) strtab += s.name + '\0';
    put<uint32_t>(symtab, nm);
    put<uint8_t>(symtab, static_cast<uint8_t>(s.bind << 4 | s.type));
    put<uint8_t>(symtab, s.other);
    put<uint16_t>(symtab, s.section.empty() ? 0 : sec_ix(s.section));
    put<uint64_t>(symtab, s.value);
    put<uint64_t>(symtab, s.size);
  }
  secs[2].bytes = strtab;
  secs[3].bytes = symtab;
  std::string shstr(1, '\0');
  std::vector<uint32_t> name_off(secs.size(), 0);
  for (size_t i = 1; i < secs.size(); ++i) name_off[i] = static_cast<uint32_t>(shstr.size()), shstr += secs[i].name + '\0';
  secs[1].bytes = shstr;
  // The file: header, sections in order, section headers, program headers.
  std::string out(64, '\0');
  std::vector<uint64_t> off(secs.size(), 0);
  uint64_t load1_lo = ~0ull, load1_hi = 0, load2_lo = ~0ull, load2_hi = 0;
  for (size_t i = 1; i < secs.size(); ++i) {
    const uint64_t al = secs[i].align > 1 ? secs[i].align : 1;
    while (out.size() % al) out.push_back('\0');
    off[i] = out.size();
    if (secs[i].type != 8) out += secs[i].bytes;
    const std::string& n = secs[i].name;
    if (n.rfind(".nv.constant", 0) == 0 || n.rfind(".text.", 0) == 0) load1_lo = std::min(load1_lo, off[i]), load1_hi = std::max(load1_hi, off[i] + secs[i].bytes.size());
    if (n == ".nv.global.init") load2_lo = off[i], load2_hi = off[i] + secs[i].bytes.size();
  }
  while (out.size() % 8) out.push_back('\0');
  const uint64_t shoff = out.size();
  for (size_t i = 0; i < secs.size(); ++i) {
    const Sec& s = secs[i];
    put<uint32_t>(out, name_off[i]);
    put<uint32_t>(out, s.type);
    put<uint64_t>(out, 0);
    put<uint64_t>(out, 0);
    put<uint64_t>(out, off[i]);
    put<uint64_t>(out, s.type == 8 ? s.nobits : s.bytes.size());
    put<uint32_t>(out, s.link);
    put<uint32_t>(out, s.info);
    put<uint64_t>(out, i ? s.align : 0);
    put<uint64_t>(out, s.entsize);
  }
  const uint64_t phoff = out.size();
  const auto ph = [&](uint32_t type, uint32_t flags, uint64_t o, uint64_t fs, uint64_t ms) {
    put<uint32_t>(out, type);
    put<uint32_t>(out, flags);
    put<uint64_t>(out, o);
    put<uint64_t>(out, 0);
    put<uint64_t>(out, 0);
    put<uint64_t>(out, fs);
    put<uint64_t>(out, ms);
    put<uint64_t>(out, 8);
  };
  ph(6, 5, phoff, 4 * 56, 4 * 56);
  ph(1, 5, load1_lo, load1_hi - load1_lo, load1_hi - load1_lo);
  ph(1, 6, load2_lo, load2_hi - load2_lo, load2_hi - load2_lo + 16);
  ph(1, 5, phoff, 4 * 56, 4 * 56);
  out[0] = 0x7f, out[1] = 'E', out[2] = 'L', out[3] = 'F', out[4] = 2, out[5] = 1, out[6] = 1, out[7] = 0x33;
  std::memcpy(&out[16], &etype, 2);
  const uint16_t machine = 190;
  std::memcpy(&out[18], &machine, 2);
  const uint32_t eflags = 86 | (86u << 16);
  std::memcpy(&out[0x30], &eflags, 4);
  std::memcpy(&out[0x20], &phoff, 8);
  std::memcpy(&out[0x28], &shoff, 8);
  const uint16_t ehsize = 64, phentsize = 56, phnum = 4, shentsize = 64, shnum = static_cast<uint16_t>(secs.size()), shstrndx = 1;
  std::memcpy(&out[0x34], &ehsize, 2);
  std::memcpy(&out[0x36], &phentsize, 2);
  std::memcpy(&out[0x38], &phnum, 2);
  std::memcpy(&out[0x3a], &shentsize, 2);
  std::memcpy(&out[0x3c], &shnum, 2);
  std::memcpy(&out[0x3e], &shstrndx, 2);
  return out;
}

const uint8_t* u8(const std::string& s) { return reinterpret_cast<const uint8_t*>(s.data()); }

ff::Plan plan_of(const std::string& img) { return ff::plan(u8(img), img.size()); }

const std::vector<std::string> kKs = {"_Z5firstPf", "_Z6secondPf", "_Z5thirdPf"};

// The parse of one kernel in the whole image and in its cut must agree.
bool same_kernel(const sass::Cubin& a, const sass::Cubin& b, const std::string& k, std::string* why) {
  const sass::CubinKernel* ka = nullptr;
  const sass::CubinKernel* kb = nullptr;
  for (const auto& x : a.kernels) if (x.name == k) ka = &x;
  for (const auto& x : b.kernels) if (x.name == k) kb = &x;
  if (!ka || !kb) return *why = "kernel missing", false;
  if (b.kernels.size() != 1) return *why = "the cut has " + std::to_string(b.kernels.size()) + " kernels", false;
  if (ka->params.size() != kb->params.size() || ka->param_base != kb->param_base || ka->param_size != kb->param_size || ka->regs != kb->regs ||
      ka->frame_size != kb->frame_size || ka->min_stack != kb->min_stack || ka->max_threads != kb->max_threads || ka->barriers != kb->barriers ||
      ka->shared_bytes != kb->shared_bytes || ka->exit_offsets != kb->exit_offsets || ka->cluster != kb->cluster)
    return *why = "kernel attributes differ", false;
  for (size_t i = 0; i < ka->params.size(); ++i)
    if (ka->params[i].offset != kb->params[i].offset || ka->params[i].size != kb->params[i].size) return *why = "parameters differ", false;
  const sass::CubinSection* ta = a.section(ka->text_section);
  const sass::CubinSection* tb = b.section(kb->text_section);
  if (!ta || !tb || ta->bytes != tb->bytes) return *why = "code differs", false;
  if (a.sm != b.sm || a.arch_specific != b.arch_specific || a.symbols.size() != b.symbols.size()) return *why = "module facts differ", false;
  return true;
}

bool on() {   // (as read through r28_env: on when not set from the round 30 fold, off under VGPU_HOST_GPU_DEFAULTS=0)
  const char* v = vgpu::hostgpu::r28_env("VGPU_HOST_GPU_FIRSTFWD");
  return v && std::strcmp(v, "1") == 0;
}

}  // namespace

VTEST(the_switch_is_read_as_set) { VCHECK(ff::switch_on() == on()); }

VTEST(plan_finds_the_kernels_and_owns_their_sections) {
  const std::string img = make_cubin(kKs);
  const ff::Plan p = plan_of(img);
  VCHECK(p.ok);
  VCHECK_EQ(p.kernels.size(), size_t{3});
  const sass::Cubin c = sass::parse_cubin(u8(img), img.size());
  VCHECK_EQ(c.kernels.size(), size_t{3});
  for (const auto& k : c.kernels) VCHECK(p.kernel_ix.count(k.name) == 1);
  // owners, by name
  int owned = 0;
  for (size_t i = 1; i < p.sh.size(); ++i)
    if (p.owner[i] >= 0) ++owned;
  VCHECK_EQ(owned, 3 * 4);   // .nv.info.K, .nv.constant0.K, .text.K, .nv.shared.K
}

VTEST(a_cut_holds_one_kernel_as_the_whole_image_has_it) {
  const std::string img = make_cubin(kKs);
  const ff::Plan p = plan_of(img);
  const sass::Cubin whole = sass::parse_cubin(u8(img), img.size());
  for (const std::string& k : kKs) {
    const std::string cut = ff::cut(u8(img), img.size(), p, k);
    VCHECK(!cut.empty());
    VCHECK(cut.size() < img.size());
    const sass::Cubin c = sass::parse_cubin(u8(cut), cut.size());
    std::string why;
    VCHECK(same_kernel(whole, c, k, &why));
    if (!why.empty()) std::fprintf(stderr, "%s: %s\n", k.c_str(), why.c_str());
    // every section is still there, by name; the module-wide ones byte for byte, the other kernels' empty
    VCHECK_EQ(c.sections.size(), whole.sections.size());
    for (const auto& s : whole.sections) {
      const sass::CubinSection* t = c.section(s.name);
      VCHECK(t != nullptr);
      if (!t) continue;
      bool other = false;
      for (const std::string& o : kKs) other = other || (o != k && s.name.size() > o.size() && s.name.compare(s.name.size() - o.size() - 1, o.size() + 1, "." + o) == 0);
      if (other) VCHECK(t->bytes.empty() && t->size == 0);
      else VCHECK(t->bytes == s.bytes && t->size == s.size);
    }
    // the symbols, the module-wide .nv.info and the read-only data
    VCHECK(c.symbols.size() == whole.symbols.size());
    // the loader takes it: code for the kept kernel only
    std::shared_ptr<sass::Module> m = sass::analyze(u8(cut), cut.size());
    VCHECK(m != nullptr);
    if (m) {
      VCHECK_EQ(m->code.size(), size_t{1});
      VCHECK(m->code_index.count(".text." + k) == 1);
      VCHECK_EQ(m->cubin.kernels.size(), size_t{1});
    }
    // program headers: the LOAD over code spans exactly the kept constant bank and code
    uint64_t phoff = 0;
    uint16_t phnum = 0;
    std::memcpy(&phoff, &cut[0x20], 8);
    std::memcpy(&phnum, &cut[0x38], 2);
    VCHECK_EQ(phnum, uint16_t{4});
    VCHECK(phoff + 4 * 56 == cut.size());
    uint64_t lo = 0, fs = 0, ms2 = 0, fs2 = 0, ph0 = 0;
    std::memcpy(&ph0, &cut[phoff + 8], 8);
    std::memcpy(&lo, &cut[phoff + 56 + 8], 8);
    std::memcpy(&fs, &cut[phoff + 56 + 32], 8);
    std::memcpy(&fs2, &cut[phoff + 112 + 32], 8);
    std::memcpy(&ms2, &cut[phoff + 112 + 40], 8);
    VCHECK_EQ(ph0, phoff);
    VCHECK_EQ(fs2, uint64_t{6});
    VCHECK_EQ(ms2, uint64_t{22});
    VCHECK(fs > 0 && lo >= 64 && lo + fs <= cut.size());
  }
}

// Round 36 (patch 0155): the dropped sections are SHT_NULL, and only they; with null_type false they keep their type, as until round 35.
VTEST(a_cuts_dropped_sections_are_null) {
  const std::string img = make_cubin(kKs);
  const ff::Plan p = plan_of(img);
  for (const bool null_type : {true, false}) {
    const std::string cut = ff::cut(u8(img), img.size(), p, kKs[1], null_type);
    VCHECK(!cut.empty());
    uint64_t shoff = 0;
    std::memcpy(&shoff, &cut[0x28], 8);
    const int keep = p.kernel_ix.at(kKs[1]);
    int dropped = 0;
    for (size_t i = 1; i < p.sh.size(); ++i) {
      uint32_t type = 0;
      uint64_t size = 0;
      std::memcpy(&type, &cut[shoff + i * 64 + 4], 4);
      std::memcpy(&size, &cut[shoff + i * 64 + 32], 8);
      const bool drop = p.owner[i] >= 0 && p.owner[i] != keep;
      dropped += drop;
      if (drop) VCHECK(size == 0 && type == (null_type ? 0u : p.sh[i].type));
      else VCHECK(size == p.sh[i].size && type == p.sh[i].type);
    }
    VCHECK_EQ(dropped, 2 * 4);
    std::string why;
    VCHECK(same_kernel(sass::parse_cubin(u8(img), img.size()), sass::parse_cubin(u8(cut), cut.size()), kKs[1], &why));
  }
}

// Round 36 (patch 0155): .nv.callgraph keeps its marks and the pairs of the kept kernel, and loses every pair that names a dropped function (the
// driver refuses a cut that has one); a call to a function outside the image (symbol of section 0) stays.
VTEST(a_cuts_callgraph_names_no_dropped_function) {
  const std::vector<Sym> syms = {{"_ZN2f1Ev", 2, 2, 0, ".text." + kKs[0], 16, 16}, {"_ZN2f2Ev", 2, 2, 0, ".text." + kKs[1], 16, 16}, {"__assertfail", 2, 1, 0, "", 0, 0}};
  // (symbols: 0 null, 1-3 the kernels, 4 "$str", 5 the tag, then 6 f1, 7 f2, 8 __assertfail)
  const std::vector<std::pair<uint32_t, uint32_t>> pairs = {{0, ~0u}, {1, 6}, {0, ~1u}, {2, 7}, {0, ~2u}, {2, 8}, {0, ~3u}, {3, 7}};
  std::string cg;
  for (const auto& [a, b] : pairs) put<uint32_t>(cg, a), put<uint32_t>(cg, b);
  const std::string img = make_cubin(kKs, syms, {{".nv.callgraph", 0x70000001, cg, 0, 4, 3, 0, 8}});
  const ff::Plan p = plan_of(img);
  VCHECK(p.ok);
  const auto graph = [&](const std::string& k, bool null_type) {
    const std::string cut = ff::cut(u8(img), img.size(), p, k, null_type);
    const sass::Cubin c = sass::parse_cubin(u8(cut), cut.size());
    const sass::CubinSection* s = c.section(".nv.callgraph");
    std::vector<std::pair<uint32_t, uint32_t>> out;
    if (s)
      for (size_t o = 0; o + 8 <= s->bytes.size(); o += 8) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, s->bytes.data() + o, 4), std::memcpy(&b, s->bytes.data() + o + 4, 4);
        out.emplace_back(a, b);
      }
    return out;
  };
  using G = std::vector<std::pair<uint32_t, uint32_t>>;
  VCHECK(graph(kKs[1], true) == (G{{0, ~0u}, {0, ~1u}, {2, 7}, {0, ~2u}, {2, 8}, {0, ~3u}}));
  VCHECK(graph(kKs[0], true) == (G{{0, ~0u}, {1, 6}, {0, ~1u}, {0, ~2u}, {0, ~3u}}));
  VCHECK(graph(kKs[2], true) == (G{{0, ~0u}, {0, ~1u}, {0, ~2u}, {0, ~3u}}));   // ((3, 7) calls into another kernel's section: dropped with it)
  VCHECK(graph(kKs[0], false) == pairs);
}

// Round 36 (patch 0155): a card source of a cut gives the whole module's images once the driver has refused the cut, and says so once.
VTEST(a_refused_cut_gives_the_whole_module) {
  using vgpu::hostgpu::CardCandidate;
  vgpu::hostgpu::CardSource s;
  int ctx = 0;
  s.fatbin = &ctx;
  s.fill = [](const void*, int, std::vector<CardCandidate>* out) { out->emplace_back(), out->back().bytes = "cut"; };
  VCHECK(!s.use_whole(86));   // (no whole image known: a plain fatbin source)
  const std::vector<CardCandidate>& before = s.list(86);
  VCHECK(before.size() == 1 && before[0].bytes == "cut");
  s.whole = [](const void*, int sm, std::vector<CardCandidate>* out) {
    if (sm == 86) out->emplace_back(), out->back().bytes = "whole";
  };
  VCHECK(s.list(86)[0].bytes == "cut");   // (only after a refusal)
  VCHECK(s.use_whole(86));
  VCHECK(s.list(86).size() == 1 && s.list(86)[0].bytes == "whole");
  VCHECK(before[0].bytes == "cut");       // (a list handed out stays)
  VCHECK(!s.use_whole(86));               // (once: a refused whole image is not tried again)
  VCHECK(!s.use_whole(120));              // (the module holds nothing for that card: the cut's list stays)
  VCHECK(s.list(120)[0].bytes == "cut");
}

// Round 36 (patch 0163, docs/cut120-r36.md): a cubin with Mercury sections, as CUDA 13 writes for sm_100 and later. The extra sections are numbers 8 to 17 of
// make_cubin's table, the kernels' .text 22 to 24. .nv.merc.nv.global.init has the plain section's bytes, at the same place in the file.
std::string make_merc_cubin(uint8_t attr = 0x11, uint16_t rela_names = 1) {
  const auto mercsym = [](uint16_t shndx) {   // one FUNC symbol of .nv.merc.symtab
    std::string s;
    put<uint32_t>(s, 0), put<uint8_t>(s, 0x12), put<uint8_t>(s, 0), put<uint16_t>(s, shndx), put<uint64_t>(s, 0), put<uint64_t>(s, 16);
    return s;
  };
  std::string info;
  for (uint32_t k = 1; k <= 3; ++k)
    for (const uint8_t at : {uint8_t{0x2f}, attr}) info += std::string("\x04", 1) + static_cast<char>(at) + std::string("\x08\x00", 2), put<uint32_t>(info, k), put<uint32_t>(info, 100 * k + at);
  info += std::string("\x03\x5f\x01\x01", 4);   // (an attribute of the module, not of a function)
  std::string rela;
  put<uint64_t>(rela, 8), put<uint64_t>(rela, uint64_t{rela_names} << 32 | 0x10002), put<uint64_t>(rela, 0);
  std::vector<Sec> extra;
  for (int k = 0; k < 3; ++k) extra.push_back({".nv.capmerc.text." + kKs[k], 0x70000016, std::string(20 + k, static_cast<char>('A' + k)), 0, 16, 17, 0});
  for (int k = 0; k < 3; ++k) extra.push_back({".nv.merc.nv.info." + kKs[k], 0x70000083, std::string("\x03\x50\x00\x00", 4), 0, 4, 17, static_cast<uint32_t>(8 + k)});
  extra.push_back({".nv.merc.rela.text." + kKs[0], 0x70000082, rela, 0, 8, 17, 8, 24});
  extra.push_back({".nv.merc.nv.info", 0x70000083, info, 0, 4, 17});
  extra.push_back({".nv.merc.nv.global.init", 0x70000008, std::string("hello\0", 6), 0, 1});
  extra.push_back({".nv.merc.symtab", 0x70000085, std::string(24, '\0') + mercsym(8) + mercsym(9) + mercsym(10), 0, 8, 2, 1, 24});
  std::string img = make_cubin(kKs, {}, extra);
  const ff::Plan p = ff::plan(u8(img), img.size(), true);
  uint64_t shoff = 0;
  std::memcpy(&shoff, &img[0x28], 8);
  for (size_t i = 18; i < p.sh.size(); ++i)   // the plain .nv.global.init: the other PROGBITS section of 6 bytes
    if (p.sh[i].type == 1 && p.sh[i].size == 6) std::memcpy(&img[shoff + 16 * 64 + 24], &p.sh[i].offset, 8);
  return img;
}

VTEST(a_mercury_cubin_is_cut_only_when_asked) {
  const std::string img = make_merc_cubin();
  const ff::Plan no = ff::plan(u8(img), img.size(), false), yes = ff::plan(u8(img), img.size(), true);
  VCHECK(!no.ok && no.why.find("Mercury") != std::string::npos);
  VCHECK(yes.ok && yes.merc);
  const char* v = vgpu::hostgpu::r28_env("VGPU_HOST_GPU_FIRSTFWD_MERC");
  VCHECK(ff::merc_on() == (v && std::strcmp(v, "1") == 0));
  VCHECK(plan_of(img).ok == ff::merc_on());   // (off unless set)
  VCHECK(!ff::plan(u8(make_cubin(kKs)), make_cubin(kKs).size(), true).merc);
  const std::string attr = make_merc_cubin(0x33), other = make_merc_cubin(0x11, 2);
  for (const size_t bytes : {size_t{0}, size_t{24}}) {   // CUDA 13 writes an empty .rela.text.K beside the Mercury one: no relocation in code
    const std::string rel = make_cubin(kKs, {}, {{".nv.capmerc.text." + kKs[0], 0x70000016, std::string(16, 'x'), 0, 16}, {".rela.text." + kKs[1], 4, std::string(bytes, '\0'), 0, 8, 3, 15, 24}});
    VCHECK(ff::plan(u8(rel), rel.size(), true).ok == (bytes == 0));   // (15: .text of the second kernel, sections 8 and 9 being the two above)
  }
  VCHECK(!ff::plan(u8(attr), attr.size(), true).ok);     // a module-wide attribute this code does not know
  VCHECK(!ff::plan(u8(other), other.size(), true).ok);   // a kernel's Mercury code that names another kernel
}

// The module-wide .nv.merc.nv.info of a cut names no dropped function, every other kernel's Mercury sections are SHT_NULL, and a Mercury section that shares
// the plain one's bytes still does.
VTEST(a_mercury_cut_names_no_dropped_function) {
  const std::string img = make_merc_cubin();
  const ff::Plan p = ff::plan(u8(img), img.size(), true);
  VCHECK(p.ok);
  const sass::Cubin whole = sass::parse_cubin(u8(img), img.size());
  for (uint32_t k = 0; k < 3; ++k) {
    const std::string cut = ff::cut(u8(img), img.size(), p, kKs[k], true);
    VCHECK(!cut.empty());
    std::string why;
    VCHECK(same_kernel(whole, sass::parse_cubin(u8(cut), cut.size()), kKs[k], &why));
    uint64_t shoff = 0;
    std::memcpy(&shoff, &cut[0x28], 8);
    const auto sec = [&](size_t i) {
      ff::Shdr s;
      std::memcpy(&s.type, &cut[shoff + i * 64 + 4], 4), std::memcpy(&s.offset, &cut[shoff + i * 64 + 24], 8), std::memcpy(&s.size, &cut[shoff + i * 64 + 32], 8);
      return s;
    };
    for (uint32_t j = 0; j < 3; ++j) {
      VCHECK(sec(8 + j).type == (j == k ? 0x70000016u : 0u) && sec(8 + j).size == (j == k ? 20 + j : 0));
      VCHECK(sec(11 + j).type == (j == k ? 0x70000083u : 0u));
    }
    VCHECK(sec(14).type == (k == 0 ? 0x70000082u : 0u));
    std::string want;   // REGCOUNT and FRAME_SIZE of the kept kernel, and the module's own attribute
    for (const uint8_t at : {uint8_t{0x2f}, uint8_t{0x11}}) want += std::string("\x04", 1) + static_cast<char>(at) + std::string("\x08\x00", 2), put<uint32_t>(want, k + 1), put<uint32_t>(want, 100 * (k + 1) + at);
    want += std::string("\x03\x5f\x01\x01", 4);
    VCHECK(cut.substr(sec(15).offset, sec(15).size) == want);
    for (uint32_t j = 0; j < 3; ++j) {   // .nv.merc.symtab: the dropped functions' symbols undefined, the kept one's as it was
      uint16_t shndx = 0;
      uint64_t size = 0;
      std::memcpy(&shndx, &cut[sec(17).offset + (j + 1) * 24 + 6], 2), std::memcpy(&size, &cut[sec(17).offset + (j + 1) * 24 + 16], 8);
      VCHECK(shndx == (j == k ? 8 + j : 0) && size == (j == k ? 16u : 0u));
    }
    size_t shared = 0;
    for (size_t i = 18; i < p.sh.size(); ++i) shared += sec(i).offset == sec(16).offset && sec(i).size == 6;
    VCHECK_EQ(shared, size_t{1});
    VCHECK(cut.substr(sec(16).offset, 6) == std::string("hello\0", 6));
    VCHECK(ff::cut(u8(img), img.size(), p, kKs[k], false).find(std::string("\x04\x2f\x08\x00", 4)) != std::string::npos);
  }
}

VTEST(a_cut_of_a_name_that_is_no_kernel_is_empty) {
  const std::string img = make_cubin(kKs);
  const ff::Plan p = plan_of(img);
  VCHECK(ff::cut(u8(img), img.size(), p, "_Z7nothingv").empty());
  VCHECK(ff::cut(u8(img), img.size() - 1, p, kKs[0]).empty());   // (not the planned image)
}

VTEST(plan_refuses_what_a_cut_could_change) {
  VCHECK(!plan_of(make_cubin(kKs, {{"counter", 1, 1, 0, ".nv.global", 0, 4}})).ok);   // a global variable
  VCHECK(!plan_of(make_cubin(kKs, {{"counter", 1, 0, 0, ".nv.global", 0, 4}})).ok);   // a module variable (local, 4 bytes)
  VCHECK(!plan_of(make_cubin(kKs, {{"tag", 1, 0, 4, ".nv.global", 0, 1}})).ok);       // __managed__
  VCHECK(!plan_of(make_cubin(kKs, {{"cudaLaunchDeviceV2", 2, 1, 0, "", 0, 0}})).ok);   // a device-side launch
  VCHECK(plan_of(make_cubin(kKs, {{"__assertfail", 2, 1, 0, "", 0, 0}, {"vprintf", 2, 1, 0, "", 0, 0}})).ok);
  VCHECK(plan_of(make_cubin(kKs, {{"__cudart_i2opi_f", 1, 0, 0, ".nv.global.init", 0, 6}, {"__unnamed_1", 1, 0, 0, ".nv.global.init", 0, 6}})).ok);
  Sec rel{".rel.text._Z5firstPf", 9, std::string(16, '\0'), 0, 8, 3, 0, 16};
  const std::string with_rel = make_cubin(kKs, {}, {rel});
  // (the relocation section's target is filled after the layout: point it at .text._Z5firstPf)
  std::string patched = with_rel;
  {
    uint64_t shoff = 0;
    uint16_t shnum = 0, shstrndx = 0;
    std::memcpy(&shoff, &patched[0x28], 8);
    std::memcpy(&shnum, &patched[0x3c], 2);
    std::memcpy(&shstrndx, &patched[0x3e], 2);
    uint64_t strs = 0;
    std::memcpy(&strs, &patched[shoff + shstrndx * 64 + 24], 8);
    uint16_t rel_ix = 0, text_ix = 0;
    for (uint16_t i = 1; i < shnum; ++i) {
      uint32_t nm = 0;
      std::memcpy(&nm, &patched[shoff + i * 64], 4);
      const std::string n = patched.c_str() + strs + nm;
      if (n == ".rel.text._Z5firstPf") rel_ix = i;
      if (n == ".text._Z5firstPf") text_ix = i;
    }
    VCHECK(rel_ix && text_ix);
    const uint32_t info = text_ix;
    std::memcpy(&patched[shoff + rel_ix * 64 + 44], &info, 4);
  }
  VCHECK(!plan_of(patched).ok);   // code relocations
  VCHECK(!plan_of(make_cubin({"_Z4onlyv"})).ok);   // one kernel
  {   // (round 32, patch 0118) Mercury sections of CUDA 13 for sm_100 and later: a kernel's .nv.capmerc.text, or a module-wide .nv.merc one
    const auto off = [](const std::string& i) { return ff::plan(u8(i), i.size(), false); };
    const ff::Plan merc = off(make_cubin(kKs, {}, {{".nv.capmerc.text." + kKs[0], 0x70000016, std::string(16, '\0')}}));
    VCHECK(!merc.ok);
    VCHECK(merc.why.find("Mercury") != std::string::npos);
    VCHECK(!off(make_cubin(kKs, {}, {{".nv.merc.nv.info", 0x70000083, std::string(8, '\0')}})).ok);
    VCHECK(plan_of(make_cubin(kKs, {}, {{".nv.mercury_not", 1, std::string(8, '\0')}})).ok);   // (a name that only starts alike)
  }
  VCHECK(!plan_of(make_cubin(kKs, {}, {}, 1)).ok);   // a relocatable image
  const std::string img = make_cubin(kKs);
  VCHECK(!plan_of(img.substr(0, img.size() / 2)).ok);   // cut short
  VCHECK(!plan_of(std::string(32, 'x')).ok);
}

// On the rig: PyTorch's own cubins.
VTEST(every_kernel_of_real_cubins_cuts_to_what_the_whole_image_has) {
  const char* dir = std::getenv("VGPU_R30FF_CUBIN_DIR");
  if (!dir || !*dir) return;
  DIR* d = opendir(dir);
  VCHECK(d != nullptr);
  if (!d) return;
  size_t files = 0, split = 0, kernels = 0, bad = 0;
  while (dirent* e = readdir(d)) {
    const std::string n = e->d_name;
    if (n.size() < 6 || n.compare(n.size() - 6, 6, ".cubin") != 0) continue;
    const char* only = std::getenv("VGPU_R30FF_CUBIN_MATCH");
    if (only && *only && n.find(only) == std::string::npos) continue;
    std::ifstream f(std::string(dir) + "/" + n, std::ios::binary);
    const std::string img((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    ++files;
    const ff::Plan p = plan_of(img);
    if (!p.ok) continue;
    ++split;
    const sass::Cubin whole = sass::parse_cubin(u8(img), img.size());
    for (const std::string& k : p.kernels) {
      const std::string cut = ff::cut(u8(img), img.size(), p, k);
      std::string why;
      bool ok = !cut.empty();
      if (ok) {
        try {
          const sass::Cubin c = sass::parse_cubin(u8(cut), cut.size());
          ok = same_kernel(whole, c, k, &why);
          if (ok && !sass::analyze(u8(cut), cut.size())) ok = false, why = "analyze";
        } catch (const std::exception& ex) {
          ok = false;
          why = ex.what();
        }
      }
      ++kernels;
      if (!ok && bad++ < 5) std::fprintf(stderr, "%s %s: %s\n", n.c_str(), k.substr(0, 80).c_str(), why.c_str());
    }
  }
  closedir(d);
  std::fprintf(stderr, "real cubins: files=%zu split=%zu kernels=%zu bad=%zu\n", files, split, kernels, bad);
  VCHECK_EQ(bad, size_t{0});
}

VTEST_MAIN
