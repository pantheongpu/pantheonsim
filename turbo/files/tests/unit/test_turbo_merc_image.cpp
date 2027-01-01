// Round 18 (patch 0044, docs/card-rule.md section 7): the card's image of a module with variables, for a cubin of CUDA 13 for sm_100 and later, which
// carries "Mercury" relocation tables (.nv.merc.rela.*) against its own symbol table (.nv.merc.symtab) besides the plain ones. The driver applies them
// when it loads the image; left in place, a __device__ variable's address in bank 4 was the driver's own copy of the variable and a kernel on the
// RTX PRO 6000 read and wrote that copy (e2e_host_gpu, host_gpu_vars "vars"). No driver, no card: a cubin-shaped image laid out as nvcc 13.2 lays out
// host_gpu_vars.cu for sm_120 (the section types and the relocation types read from that cubin).
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_image.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
constexpr uint32_t kMercRela = 0x70000082, kMercSymtab = 0x70000085, kMercPic = 0x7000007d, kMercUser = 0x7000007c;

struct Img {
  struct Sec { std::string name; uint32_t type; std::vector<uint8_t> bytes; uint64_t nobits = 0; uint32_t link = 0, info = 0; uint64_t entsize = 0; };
  std::vector<Sec> secs{{"", 0, {}}};
  uint16_t add(Sec s) {
    secs.push_back(std::move(s));
    return static_cast<uint16_t>(secs.size() - 1);
  }
  static void put(std::vector<uint8_t>& v, uint64_t x, int n) { for (int k = 0; k < n; ++k) v.push_back(static_cast<uint8_t>(x >> (8 * k))); }
  static std::vector<uint8_t> syms(const std::vector<std::tuple<uint32_t, uint16_t, uint64_t>>& s) {   // (name offset in .strtab, section, value)
    std::vector<uint8_t> t(24, 0);
    for (const auto& [name, shndx, value] : s) {
      put(t, name, 4);
      put(t, 0x11, 1);
      put(t, 0, 1);
      put(t, shndx, 2);
      put(t, value, 8);
      put(t, 4, 8);
    }
    return t;
  }
  static std::vector<uint8_t> relas(const std::vector<std::tuple<uint64_t, uint32_t, uint32_t>>& r) {   // (offset, symbol, type)
    std::vector<uint8_t> t;
    for (const auto& [off, sym, type] : r) {
      put(t, off, 8);
      put(t, (uint64_t{sym} << 32) | type, 8);
      put(t, 0, 8);
    }
    return t;
  }
  std::vector<uint8_t> build() {
    std::vector<uint8_t> shstr{0};
    std::vector<uint32_t> at(secs.size() + 1, 0);
    for (size_t i = 1; i < secs.size(); ++i) {
      at[i] = static_cast<uint32_t>(shstr.size());
      shstr.insert(shstr.end(), secs[i].name.begin(), secs[i].name.end());
      shstr.push_back(0);
    }
    at[secs.size()] = static_cast<uint32_t>(shstr.size());
    const std::string own = ".shstrtab";
    shstr.insert(shstr.end(), own.begin(), own.end());
    shstr.push_back(0);
    secs.push_back({own, 3, shstr});
    std::vector<uint8_t> img(64, 0);
    std::vector<uint64_t> off(secs.size(), 0);
    for (size_t i = 1; i < secs.size(); ++i) {
      while (img.size() % 8) img.push_back(0);
      off[i] = img.size();
      img.insert(img.end(), secs[i].bytes.begin(), secs[i].bytes.end());
    }
    while (img.size() % 8) img.push_back(0);
    const uint64_t shoff = img.size();
    for (size_t i = 0; i < secs.size(); ++i) {
      put(img, at[i], 4);
      put(img, secs[i].type, 4);
      put(img, 0, 8);
      put(img, 0, 8);
      put(img, off[i], 8);
      put(img, secs[i].type == 8 ? secs[i].nobits : secs[i].bytes.size(), 8);
      put(img, secs[i].link, 4);
      put(img, secs[i].info, 4);
      put(img, 8, 8);
      put(img, secs[i].entsize, 8);
    }
    const uint8_t ident[16] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0x41, 8};
    std::memcpy(img.data(), ident, 16);
    const auto w = [&](size_t o, uint64_t x, int n) { for (int k = 0; k < n; ++k) img[o + k] = static_cast<uint8_t>(x >> (8 * k)); };
    w(0x10, 2, 2);
    w(0x12, 190, 2);
    w(0x28, shoff, 8);
    w(0x34, 64, 2);
    w(0x3a, 64, 2);
    w(0x3c, secs.size(), 2);
    w(0x3e, secs.size() - 1, 2);
    return img;
  }
};
uint64_t rd64(const std::vector<uint8_t>& v, size_t o) {
  uint64_t x;
  std::memcpy(&x, &v[o], 8);
  return x;
}
uint64_t sh_field(const std::vector<uint8_t>& img, size_t i, size_t field) { return rd64(img, rd64(img, 0x28) + 64 * i + field); }

// The sm_120 layout of host_gpu_vars.cu: g (__device__) in .nv.global, c (__constant__) in .nv.constant3 / .nv.merc.nv.constant.user; bank 4 holds g's
// address and c's, with a plain relocation table and a Mercury one. `merc_code`: also a Mercury relocation of g into Mercury code.
struct Vars {
  std::vector<uint8_t> img;
  uint16_t c4, pic, plain_tab, merc_tab;
};
Vars sm120_like(bool merc_code) {
  Img b;
  std::vector<uint8_t> str{0};
  const auto name = [&](const char* s) {
    const uint32_t o = static_cast<uint32_t>(str.size());
    str.insert(str.end(), s, s + std::strlen(s));
    str.push_back(0);
    return o;
  };
  const uint32_t ng = name("g"), nc = name("c"), nk = name("k");
  const uint16_t text = b.add({".text.k", 1, std::vector<uint8_t>(64, 0x40)});
  const uint16_t c4 = b.add({".nv.constant4", 1, std::vector<uint8_t>(24, 0xee)});
  const uint16_t c3 = b.add({".nv.constant3", 1, std::vector<uint8_t>(68, 0)});
  const uint16_t glob = b.add({".nv.global", 8, {}, 1 << 20});
  const uint16_t pic = b.add({".nv.merc.nv.constant.pic", kMercPic, std::vector<uint8_t>(24, 0xee)});
  const uint16_t user = b.add({".nv.merc.nv.constant.user", kMercUser, std::vector<uint8_t>(68, 0)});
  const uint16_t mtext = b.add({".nv.capmerc.text.k", 0x70000016, std::vector<uint8_t>(64, 0x50)});
  const uint16_t strtab = b.add({".strtab", 3, {}});
  const uint16_t symtab = b.add({".symtab", 2, Img::syms({{ng, glob, 0}, {nc, c3, 4}, {nk, text, 0}}), 0, strtab, 0, 24});
  const uint16_t msymtab = b.add({".nv.merc.symtab", kMercSymtab, Img::syms({{ng, glob, 0}, {nc, user, 4}, {nk, mtext, 0}}), 0, strtab, 0, 24});
  b.secs[strtab].bytes = str;
  // bank 4: g at 0 (R_CUDA_64), c at 8, the kernel's descriptor at 16 (a function: the driver's)
  const uint16_t plain = b.add({".rela.nv.constant4", 4, Img::relas({{0, 1, 2}, {8, 2, 2}, {16, 3, 35}}), 0, symtab, c4, 24});
  const uint16_t merc = b.add({".nv.merc.rela.nv.constant.pic", kMercRela, Img::relas({{0, 1, 0x10002}, {8, 2, 0x10002}, {16, 3, 0x10000 | 35}}), 0, msymtab, pic, 24});
  if (merc_code) b.add({".nv.merc.rela.capmerc.text.k", kMercRela, Img::relas({{0, 1, 0x10000 | 56}}), 0, msymtab, mtext, 24});
  Vars v;
  v.img = b.build();
  v.c4 = c4;
  v.pic = pic;
  v.plain_tab = plain;
  v.merc_tab = merc;
  return v;
}
constexpr uint64_t kGva = 0x7f0000100000ull, kCva = 0x7f0000200000ull;
std::optional<uint64_t> vars(const std::string& sec) {
  if (sec == ".nv.global") return kGva;
  if (sec == ".nv.constant3") return kCva;
  return std::nullopt;
}
}  // namespace

VTEST(the_mercury_tables_get_the_simulator_s_addresses_too) {
  const Vars v = sm120_like(false);
  const CardImage ci = card_image_at_sim_addresses(v.img.data(), v.img.size(), vars);
  VCHECK(ci.ok && ci.why.empty());
  VCHECK(ci.applied == 4);   // g and c, in each table
  const uint64_t c4 = sh_field(v.img, v.c4, 24), pic = sh_field(v.img, v.pic, 24);
  VCHECK(rd64(ci.bytes, c4) == kGva && rd64(ci.bytes, c4 + 8) == kCva + 4 && rd64(ci.bytes, c4 + 16) == 0xeeeeeeeeeeeeeeeeull);
  // the Mercury bank: what the driver would have written over with its own copies
  VCHECK(rd64(ci.bytes, pic) == kGva && rd64(ci.bytes, pic + 8) == kCva + 4 && rd64(ci.bytes, pic + 16) == 0xeeeeeeeeeeeeeeeeull);
  // each table keeps only the function's entry, for the driver
  VCHECK(sh_field(ci.bytes, v.plain_tab, 32) == 24 && sh_field(ci.bytes, v.merc_tab, 32) == 24);
  const uint64_t mt = sh_field(ci.bytes, v.merc_tab, 24);
  VCHECK(rd64(ci.bytes, mt) == 16 && rd64(ci.bytes, mt + 8) == ((uint64_t{3} << 32) | 0x10000 | 35));
}

VTEST(a_mercury_relocation_of_a_variable_into_mercury_code_is_refused) {
  const Vars v = sm120_like(true);
  const CardImage ci = card_image_at_sim_addresses(v.img.data(), v.img.size(), vars);
  VCHECK(!ci.ok && ci.bytes.empty() && ci.why.find("Mercury") != std::string::npos);
  // with no variable named, nothing is applied and nothing refused
  const CardImage none = card_image_at_sim_addresses(v.img.data(), v.img.size(), [](const std::string&) -> std::optional<uint64_t> { return std::nullopt; });
  VCHECK(none.ok && none.applied == 0 && none.bytes == v.img);
}

VTEST(sm_100_s_uniform_constant_load_is_in_the_exact_set) {
  // (a load into a uniform register, as ULDC is: every kernel built for sm_120 has one, for its parameters)
  VCHECK(exact_mnemonic_allowed("LDCU") && exact_mnemonic_allowed("ULDC") && exact_mnemonic_allowed("LDC"));
  VCHECK(exact_opcode_allowed("LDCU", {"64"}) && exact_opcode_allowed("LDCU", {}));
  VCHECK(!exact_mnemonic_allowed("LDCUX") && !exact_mnemonic_allowed("LDCV"));
}

VTEST_MAIN
