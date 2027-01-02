// Host-GPU mode: the cubin the card loads for a module that has variables (Round sp66, docs/perf-design/12-host-gpu-turbo.md section 3).
//
// The card runs the module's own code, but where that code finds a `__device__` or `__constant__` variable is decided by whoever loads the
// cubin: the simulator put each variable in its own device memory, at an address of the window the card mirrors; the real driver would put
// its own copy somewhere else. Two copies of one variable cannot both be the truth: a value set with cudaMemcpyToSymbol, a pointer taken
// with cudaGetSymbolAddress, a kernel of the simulator that wrote it, all name the simulator's copy. So the card is given a cubin whose
// references to the variables are the simulator's addresses: every relocation whose symbol lies in a section of variables is applied here,
// with the address the simulator gave that section, exactly as the simulator's loader applied it (src/sass/module.cpp), and taken out of
// the image, so that the driver leaves it as it is. The driver still makes its own copies of the variables (nothing addresses them) and
// resolves every other relocation (code addresses, vprintf).
//
// What this does not move: a `__constant__` variable read with c[bank][offset] is read from the card's constant bank, which no relocation
// names. The mode copies the simulator's bytes into that bank before every launch of such a module (src/runtime/host_gpu.cpp).
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "vgpu/sass/cubin.hpp"
#include "vgpu/sass/reloc_patch.hpp"

namespace vgpu::hostgpu {

// Turbo mode gives the card another build of the module than the simulator's (src/runtime/host_gpu.cpp), so the card's references to the module's variables are made
// the simulator's addresses by the same patch. That is only right when the two builds lay the variables out alike. Empty when they do; else why not. A variable is a
// non-function symbol of a variable section (.nv.global*, .nv.constant*): the same name, section, offset and size in both, the sections equally large, and no variable of
// one build missing from the other, and the same bytes in each string constant. (Static shared memory and other sections the loader gives no address are not compared.)
inline std::string variable_layout_mismatch(const sass::Cubin& card, const sass::Cubin& sim) {
  const auto is_var = [](const sass::CubinSymbol& y) {
    return !y.function && !y.name.empty() && y.name[0] != '.' && (y.section.rfind(".nv.global", 0) == 0 || y.section.rfind(".nv.constant", 0) == 0);
  };
  const auto find = [&](const sass::Cubin& c, const sass::CubinSymbol& y) -> const sass::CubinSymbol* {
    for (const sass::CubinSymbol& o : c.symbols)
      if (is_var(o) && o.name == y.name) return &o;
    return nullptr;
  };
  for (const sass::CubinSymbol& y : card.symbols) {
    if (!is_var(y)) continue;
    const sass::CubinSymbol* o = find(sim, y);
    const sass::CubinSection* a = card.section(y.section);
    const sass::CubinSection* b = sim.section(y.section);
    if (!o || o->section != y.section || o->value != y.value || o->size != y.size || !a || !b || a->size != b->size) return y.name + " is laid out differently in the card's image than in the simulator's";
    // A string constant of the compiler's own ($str, __unnamed_1: numbered per build) is the same variable only with the same bytes: one build's kernel for
    // sm75-sm79 and the other's for sm80-sm89 each name themselves in a message as long as the other's, and that message is how a stub is told from a kernel.
    if ((y.name.rfind("__unnamed_", 0) == 0 || y.name.rfind("$str", 0) == 0) && y.value <= a->size && y.size <= a->size - y.value && a->bytes.size() == a->size &&
        b->bytes.size() == b->size &&
        std::memcmp(a->bytes.data() + y.value, b->bytes.data() + y.value, y.size) != 0)
      return y.name + " holds other bytes in the card's image than in the simulator's";
  }
  for (const sass::CubinSymbol& o : sim.symbols)
    if (is_var(o) && !find(card, o)) return o.name + " is not in the card's image";
  return {};
}

// A launch marshals the simulator's arguments for the card's image: every parameter of the kernel must be where, and as large as, the simulator's arguments are.
inline bool parameter_sizes_agree(const sass::CubinKernel& k, const std::vector<size_t>& arg_sizes) {
  if (k.params.size() != arg_sizes.size()) return false;
  for (size_t i = 0; i < arg_sizes.size(); ++i)
    if (k.params[i].size != arg_sizes[i]) return false;
  return true;
}

struct CardImage {
  bool ok = false;
  std::string why;              // !ok: why no such image can be made (the module's kernels then stay in the simulator)
  std::vector<uint8_t> bytes;   // ok: the cubin to load on the card
  unsigned applied = 0;         // relocations applied here and taken out
  std::vector<std::pair<std::string, uint64_t>> left;   // (round 27) references `moved` left to the driver: (the section patched, the offset in it)
};
// (round 27) What `moved` says of a reference the driver is to resolve itself, to the card's own copy of the variable.
constexpr uint64_t kLeaveToDriver = ~uint64_t{0};

// `var_va(section)`: the simulator's address of a section whose variables the card must address where the simulator holds them, or nullopt
// for any other section (whose relocations are left to the driver).
// `moved` (round 27, vgpu/host_gpu_r27_vars.hpp): when given, the address of a reference is not the section's address plus the offset but what it says for
// (section, offset), the place of the simulator's variable that the card's one at that offset is; nullopt there refuses the image, and kLeaveToDriver leaves
// the reference to the driver (the card's own copy; `left` lists them).
inline CardImage card_image_at_sim_addresses(const uint8_t* img, size_t n, const std::function<std::optional<uint64_t>(const std::string&)>& var_va,
                                             const std::function<std::optional<uint64_t>(const std::string&, uint64_t)>* moved = nullptr) {
  CardImage out;
  const auto fail = [&](std::string why) {
    out.ok = false;
    out.why = std::move(why);
    out.bytes.clear();
    return out;
  };
  const auto rd = [&](uint64_t at, unsigned len, uint64_t* v) {
    if (at > n || len > n - at) return false;
    uint64_t x = 0;
    std::memcpy(&x, img + at, len);   // (little-endian, as the cubin)
    *v = x;
    return true;
  };
  uint64_t shoff = 0, shentsize = 0, shnum = 0, shstrndx = 0, cls = 0;
  if (n < 64 || std::memcmp(img, "\x7f" "ELF", 4) != 0 || !rd(4, 1, &cls) || cls != 2) return fail("not a 64-bit ELF image");
  if (!rd(0x28, 8, &shoff) || !rd(0x3a, 2, &shentsize) || !rd(0x3c, 2, &shnum) || !rd(0x3e, 2, &shstrndx) || shentsize < 64 || shnum == 0 ||
      shstrndx >= shnum || shoff > n || shnum * shentsize > n - shoff)
    return fail("a bad section header table");
  struct Sh {
    uint64_t name, type, offset, size, link, info, entsize;
  };
  std::vector<Sh> sh(shnum);
  for (uint64_t i = 0; i < shnum; ++i) {
    const uint64_t o = shoff + i * shentsize;
    Sh& s = sh[i];
    rd(o, 4, &s.name);
    rd(o + 4, 4, &s.type);
    rd(o + 24, 8, &s.offset);
    rd(o + 32, 8, &s.size);
    rd(o + 40, 4, &s.link);
    rd(o + 44, 4, &s.info);
    rd(o + 56, 8, &s.entsize);
    if (s.type != 8 && (s.offset > n || s.size > n - s.offset)) return fail("a section runs past the end of the image");   // (8: SHT_NOBITS)
  }
  const auto name_of = [&](uint64_t i) {
    std::string s;
    for (uint64_t at = sh[shstrndx].offset + sh[i].name; at < n && img[at]; ++at) s += static_cast<char>(img[at]);
    return s;
  };
  out.bytes.assign(img, img + n);
  constexpr uint64_t kRel = 9, kRela = 4, kSymtab = 2, kNobits = 8;
  // Round 18 (patch 0044, docs/card-rule.md section 7): a cubin of CUDA 13 for sm_100 and later also carries "Mercury" sections (.nv.merc.*, .nv.capmerc.text.*),
  // from which the driver finalizes the code for the card it loads on, with their own relocation tables (type kMercRela, .nv.merc.rela.*, the type of each
  // entry kMercType | the plain type) against their own symbol table (kMercSymtab, .nv.merc.symtab). The driver applies them: a __device__ variable's address
  // in .nv.merc.nv.constant.pic (bank 4's bytes, the same as .nv.constant4) was the driver's own copy of the variable, whatever this function wrote into
  // .nv.constant4, and a kernel on the RTX PRO 6000 read and wrote that copy instead of the simulator's (e2e_host_gpu, host_gpu_vars "vars"). Those tables
  // are applied here the same way; a Mercury relocation of a variable into Mercury code (its encoding is not the SASS one) is refused.
  constexpr uint64_t kMercRela = 0x70000082, kMercSymtab = 0x70000085, kMercType = 0x10000;
  const auto str_at = [&](uint64_t strtab, uint64_t at) {
    std::string out_name;
    for (uint64_t a = sh[strtab].offset + at; a < n && img[a]; ++a) out_name += static_cast<char>(img[a]);
    return out_name;
  };
  // The variables of the plain symbol tables that use one string table, by name: (the simulator's address of the section, the symbol's value).
  std::map<uint64_t, std::map<std::string, std::pair<uint64_t, uint64_t>>> plain_by_strtab;
  const auto plain_vars = [&](uint64_t strtab) -> const std::map<std::string, std::pair<uint64_t, uint64_t>>& {
    if (const auto it = plain_by_strtab.find(strtab); it != plain_by_strtab.end()) return it->second;
    auto& m = plain_by_strtab[strtab];
    std::map<uint64_t, std::optional<uint64_t>> section_va;
    for (uint64_t t = 0; t < shnum; ++t) {
      if (sh[t].type != kSymtab || sh[t].entsize < 24 || sh[t].link != strtab) continue;
      for (uint64_t e = sh[t].offset; e + 24 <= sh[t].offset + sh[t].size; e += 24) {
        uint64_t en = 0, eshndx = 0, evalue = 0;
        rd(e + 6, 2, &eshndx);
        if (eshndx == 0 || eshndx >= shnum) continue;
        auto sv = section_va.find(eshndx);
        if (sv == section_va.end()) sv = section_va.emplace(eshndx, var_va(name_of(eshndx))).first;
        if (!sv->second) continue;
        rd(e, 4, &en);
        rd(e + 8, 8, &evalue);
        m.emplace(str_at(strtab, en), std::make_pair(*sv->second, evalue));
      }
    }
    return m;
  };
  for (uint64_t i = 0; i < shnum; ++i) {
    const bool merc = sh[i].type == kMercRela;
    if (sh[i].type != kRel && sh[i].type != kRela && !merc) continue;
    const uint64_t es = sh[i].type == kRel ? 16 : 24;
    if (sh[i].size == 0) continue;
    const uint64_t dst = sh[i].info;
    const std::string dst_name = dst != 0 && dst < shnum ? name_of(dst) : std::string();
    // The symbol table: the one the link names, else the image's only one of that kind. nvcc 12.0 to 12.2 link the code's tables to .nv.info
    // (link 5, where 11.8 and 12.3 write 3, .symtab), and a table passed over left the card's code at the driver's copy of each variable. The
    // simulator's loader does not read the link (src/sass/cubin.cpp). A table of variables that cannot be read refuses the image.
    uint64_t symtab = sh[i].link;
    const auto is_symtab = [&](uint64_t k) { return k < shnum && sh[k].type == (merc ? kMercSymtab : kSymtab) && sh[k].entsize >= 24; };
    if (!is_symtab(symtab)) {
      unsigned tables = 0;
      for (uint64_t k = 1; k < shnum; ++k)
        if (is_symtab(k)) symtab = k, ++tables;
      if (tables != 1) symtab = shnum;
    }
    if (dst_name.empty() || symtab >= shnum || sh[i].size % es != 0) {
      if (dst_name.rfind(".debug_", 0) == 0 || dst_name.rfind(".nv_debug", 0) == 0 || dst_name.rfind(".nv.merc.debug_", 0) == 0) continue;   // (never read by a kernel)
      return fail("a relocation table this code cannot read (" + name_of(i) + ")");
    }
    const bool code = dst_name.rfind(".text.", 0) == 0;
    const bool merc_code = dst_name.rfind(".nv.capmerc.text.", 0) == 0 || dst_name.rfind(".nv.merc.text.", 0) == 0;
    uint64_t kept = 0;   // entries left for the driver, moved down over the ones applied
    for (uint64_t o = sh[i].offset; o + es <= sh[i].offset + sh[i].size; o += es) {
      uint64_t r_offset = 0, r_info = 0, r_addend = 0;
      rd(o, 8, &r_offset);
      rd(o + 8, 8, &r_info);
      if (es == 24) rd(o + 16, 8, &r_addend);
      const uint64_t sym = r_info >> 32, type = merc ? (r_info & 0xffffffffu) & ~kMercType : r_info & 0xffffffffu;
      std::optional<uint64_t> base;
      uint64_t st_value = 0, st_shndx = 0;
      if (sym >= sh[symtab].size / sh[symtab].entsize) return fail("a relocation in " + dst_name + " of a symbol the image lacks");
      {
        const uint64_t so = sh[symtab].offset + sym * sh[symtab].entsize;
        rd(so + 6, 2, &st_shndx);
        rd(so + 8, 8, &st_value);
        if (st_shndx != 0 && st_shndx < shnum) base = var_va(name_of(st_shndx));
        // (a Mercury symbol of a variable in a Mercury section, as __constant__ ones are (.nv.merc.nv.constant.user): the plain table's entry of that name;
        // the plain tables' variables are indexed once per image: a lookup per relocation was quadratic in a PyTorch cubin, 10 s of mini-Ergo's prefill)
        // (only for a symbol of a Mercury data section, .nv.merc.nv.*: the code and function symbols, most of a PyTorch cubin's entries, are the driver's)
        if (!base && merc && st_shndx != 0 && st_shndx < shnum && name_of(st_shndx).rfind(".nv.merc.nv.", 0) == 0) {
          uint64_t st_name = 0;
          rd(so, 4, &st_name);
          const uint64_t strtab = sh[symtab].link;
          if (strtab < shnum) {
            const auto& vars = plain_vars(strtab);
            if (const auto f = vars.find(str_at(strtab, st_name)); f != vars.end()) {
              base = f->second.first;
              st_value = f->second.second;
            }
          }
        }
      }
      std::optional<uint64_t> moved_to;
      if (base && moved) {
        if (merc) return fail("a relocation of a variable the card's image places elsewhere, in Mercury code");
        moved_to = (*moved)(name_of(st_shndx), st_value + r_addend);
        if (!moved_to) return fail("a reference into " + name_of(st_shndx) + " that no variable of the card's image covers");
        if (*moved_to == kLeaveToDriver) {
          base.reset();
          out.left.emplace_back(dst_name, r_offset);
        }
      }
      if (!base) {
        if (kept * es != o - sh[i].offset) std::memmove(&out.bytes[sh[i].offset + kept * es], &out.bytes[o], es);
        ++kept;
        continue;
      }
      // A relocation against a variable: applied here as the simulator's loader applies it.
      if (sh[dst].type == kNobits) return fail("a relocation into " + dst_name + ", which has no bytes");
      const uint64_t value = moved_to ? *moved_to : *base + st_value + r_addend;
      if (merc_code) return fail("a Mercury relocation of a variable in " + dst_name);
      if (code && sass::code_reloc_type(static_cast<uint32_t>(type))) {
        if (r_offset > sh[dst].size || sh[dst].size - r_offset < 16) return fail("a relocation past the end of " + dst_name);
        sass::patch_code_word(&out.bytes[sh[dst].offset + r_offset], static_cast<uint32_t>(type), value);
      } else if (!code && (type == 2 || type == 4)) {   // R_CUDA_64, R_CUDA_G64
        if (r_offset > sh[dst].size || sh[dst].size - r_offset < 8) return fail("a relocation past the end of " + dst_name);
        std::memcpy(&out.bytes[sh[dst].offset + r_offset], &value, 8);
      } else {
        return fail("relocation type " + std::to_string(type) + " of a variable in " + dst_name);
      }
      ++out.applied;
    }
    // The table is shorter by the entries applied: its size in the section header says so (the bytes after it are left, unread).
    const uint64_t new_size = kept * es;
    std::memcpy(&out.bytes[shoff + i * shentsize + 32], &new_size, 8);
  }
  out.ok = true;
  return out;
}

}  // namespace vgpu::hostgpu
