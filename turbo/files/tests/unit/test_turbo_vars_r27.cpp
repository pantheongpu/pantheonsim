// Round 27 part H (docs/card-eligible-r27.md section 3): a card image whose variables are laid out unlike the simulator's (vgpu/host_gpu_r27_vars.hpp) and the
// patch of its references with a per-variable place (card_image_at_sim_addresses's `moved`). No driver, no card: cubins as the parser gives them, and a
// cubin-shaped image with one relocation table (the layout of test_turbo_merc_image's builder).
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "vgpu/host_gpu_image.hpp"
#include "vgpu/host_gpu_r27_jit.hpp"
#include "vgpu/host_gpu_r27_vars.hpp"
#include "vtest.hpp"

using namespace vgpu;
using namespace vgpu::hostgpu;

namespace {
struct CB {
  sass::Cubin c;
  void sec(const std::string& name, std::vector<uint8_t> bytes, uint64_t nobits = 0) {
    sass::CubinSection s;
    s.name = name;
    s.size = bytes.empty() ? nobits : bytes.size();
    s.bytes = std::move(bytes);
    c.section_index[name] = c.sections.size();
    c.sections.push_back(std::move(s));
  }
  void var(const std::string& name, const std::string& sec, uint64_t value, uint64_t size) {
    sass::CubinSymbol y;
    y.name = name;
    y.section = sec;
    y.value = value;
    y.size = size;
    c.symbols.push_back(y);
  }
};
std::vector<uint8_t> text(std::initializer_list<const char*> parts, size_t pad_to = 0) {   // (each part with its NUL)
  std::vector<uint8_t> v;
  for (const char* p : parts) v.insert(v.end(), p, p + std::strlen(p) + 1);
  if (v.size() < pad_to) v.resize(pad_to, 0);
  return v;
}

// The simulator's build: "abc" at 0, "kernel" at 4, "abc" again at 11, a named g in .nv.global at 8. The card's: "kernel" at 0, "abc" at 7, g at 0.
void builds(CB& card, CB& sim) {
  sim.sec(".nv.global.init", text({"abc", "kernel", "abc"}));
  sim.var("__unnamed_1", ".nv.global.init", 0, 4);
  sim.var("$str", ".nv.global.init", 4, 7);
  sim.var("__unnamed_2", ".nv.global.init", 11, 4);
  sim.sec(".nv.global", {}, 16);
  sim.var("g", ".nv.global", 8, 4);
  card.sec(".nv.global.init", text({"kernel", "abc"}));
  card.var("$str$3", ".nv.global.init", 0, 7);
  card.var("__unnamed_7", ".nv.global.init", 7, 4);
  card.sec(".nv.global", {}, 4);
  card.var("g", ".nv.global", 0, 4);
}
}  // namespace

VTEST(each_variable_of_the_card_finds_the_simulator_s_one) {
  CB card, sim;
  builds(card, sim);
  VCHECK(!variable_layout_mismatch(card.c, sim.c).empty());   // (the refusal before this round)
  const R27VarMap m = r27_match_vars(card.c, sim.c);
  VCHECK(m.why.empty());
  VCHECK_EQ(m.named, 1u);
  VCHECK_EQ(m.literals, 2u);
  VCHECK_EQ(m.literal_dups, 1u);   // "abc" twice in the simulator's build: the lower one
  VCHECK_EQ(m.moved, 3u);
  const auto is = [&](const char* sec, uint64_t off, const char* want_sec, uint64_t want_off) {
    const auto p = m.at(sec, off);
    return p && p->section == want_sec && p->off == want_off && !p->leave;
  };
  VCHECK(is(".nv.global.init", 0, ".nv.global.init", 4));
  VCHECK(is(".nv.global.init", 3, ".nv.global.init", 7));   // (inside "kernel")
  VCHECK(is(".nv.global.init", 7, ".nv.global.init", 0));
  VCHECK(is(".nv.global", 2, ".nv.global", 10));
  VCHECK(!m.at(".nv.global.init", 11));   // (past the last variable)
  VCHECK(!m.at(".nv.global", 4) && !m.at(".nv.constant3", 0));
}

VTEST(what_does_not_match_refuses) {
  {   // a literal with other bytes: not refused here, left to the driver (its readers are refused one by one)
    CB card, sim;
    builds(card, sim);
    card.c.sections[0].bytes[8] = 'X';
    const R27VarMap m = r27_match_vars(card.c, sim.c);
    VCHECK(m.why.empty());
    VCHECK_EQ(m.unmatched, 1u);
    VCHECK_EQ(m.literals, 1u);
    VCHECK(m.at(".nv.global.init", 8) && m.at(".nv.global.init", 8)->leave);
    VCHECK(!m.at(".nv.global.init", 2)->leave);
  }
  {   // a named variable the simulator's build does not have, or of another size
    CB card, sim;
    builds(card, sim);
    card.var("h", ".nv.global", 0, 4);
    VCHECK(r27_match_vars(card.c, sim.c).why.find("h is not in") != std::string::npos);
    CB card2, sim2;
    builds(card2, sim2);
    card2.c.symbols.back().size = 8;
    VCHECK(r27_match_vars(card2.c, sim2.c).why.find("another size") != std::string::npos);
  }
  {   // a literal with no bytes (in a NOBITS section)
    CB card, sim;
    builds(card, sim);
    card.var("__unnamed_9", ".nv.global", 0, 4);
    sim.var("__unnamed_9", ".nv.global", 0, 4);
    VCHECK(r27_match_vars(card.c, sim.c).why.find("no bytes") != std::string::npos);
  }
  {   // a constant bank: the same place in both, or refused
    CB card, sim;
    builds(card, sim);
    card.sec(".nv.constant3", std::vector<uint8_t>(16, 0));
    sim.sec(".nv.constant3", std::vector<uint8_t>(16, 0));
    card.var("c", ".nv.constant3", 4, 4);
    sim.var("c", ".nv.constant3", 4, 4);
    VCHECK(r27_match_vars(card.c, sim.c).why.empty());
    sim.c.symbols.back().value = 8;
    VCHECK(r27_match_vars(card.c, sim.c).why.find("constant bank") != std::string::npos);
  }
  {   // two variables of the card at overlapping places
    CB card, sim;
    builds(card, sim);
    card.var("h", ".nv.global", 2, 4);   // (over g, at 0)
    sim.var("h", ".nv.global", 0, 4);
    VCHECK(r27_match_vars(card.c, sim.c).why.find("overlap") != std::string::npos);
  }
}

namespace {
void put(std::vector<uint8_t>& v, uint64_t x, int n) {
  for (int k = 0; k < n; ++k) v.push_back(static_cast<uint8_t>(x >> (8 * k)));
}
uint64_t rd64(const std::vector<uint8_t>& v, size_t o) {
  uint64_t x;
  std::memcpy(&x, &v[o], 8);
  return x;
}
// A cubin-shaped image: [1] .nv.global.init (11 bytes), [2] .nv.constant4 (24 bytes), [3] .strtab, [4] .symtab (s0 = $str$3 at 0, s1 = __unnamed_7 at 7, s2 = the
// section at 0), [5] .rela.nv.constant4 (R_CUDA_64 of s0 + 2 at 0, of s1 at 8, of s2 + `tail` at 16), [6] .shstrtab.
struct Image {
  std::vector<uint8_t> img;
  uint64_t c4_off = 0;
};
Image image(uint64_t tail) {
  const std::vector<std::string> names = {"", ".nv.global.init", ".nv.constant4", ".strtab", ".symtab", ".rela.nv.constant4", ".shstrtab"};
  std::vector<uint8_t> shstr{0};
  std::vector<uint32_t> nat(names.size(), 0);
  for (size_t i = 1; i < names.size(); ++i) {
    nat[i] = static_cast<uint32_t>(shstr.size());
    shstr.insert(shstr.end(), names[i].begin(), names[i].end());
    shstr.push_back(0);
  }
  const std::vector<uint8_t> strtab = text({"", "$str$3", "__unnamed_7"});
  std::vector<uint8_t> sym(24, 0);
  const auto s = [&](uint32_t name, uint64_t value) {
    put(sym, name, 4);
    put(sym, 0x01, 1);
    put(sym, 0, 1);
    put(sym, 1, 2);
    put(sym, value, 8);
    put(sym, 4, 8);
  };
  s(1, 0);
  s(8, 7);
  s(0, 0);
  std::vector<uint8_t> rel;
  const auto r = [&](uint64_t off, uint64_t symi, uint64_t add) {
    put(rel, off, 8);
    put(rel, (symi << 32) | 2, 8);
    put(rel, add, 8);
  };
  r(0, 1, 2);
  r(8, 2, 0);
  r(16, 3, tail);
  const std::vector<std::vector<uint8_t>> body = {{}, text({"kernel", "abc"}), std::vector<uint8_t>(24, 0xee), strtab, sym, rel, shstr};
  const uint32_t types[] = {0, 1, 1, 3, 2, 4, 3};
  const uint32_t links[] = {0, 0, 0, 0, 3, 4, 0}, infos[] = {0, 0, 0, 0, 0, 2, 0};
  const uint64_t ent[] = {0, 0, 0, 0, 24, 24, 0};
  Image out;
  std::vector<uint8_t>& img = out.img;
  img.assign(64, 0);
  std::vector<uint64_t> off(body.size(), 0);
  for (size_t i = 1; i < body.size(); ++i) {
    while (img.size() % 8) img.push_back(0);
    off[i] = img.size();
    img.insert(img.end(), body[i].begin(), body[i].end());
  }
  while (img.size() % 8) img.push_back(0);
  const uint64_t shoff = img.size();
  for (size_t i = 0; i < body.size(); ++i) {
    put(img, nat[i], 4);
    put(img, types[i], 4);
    put(img, 0, 8);
    put(img, 0, 8);
    put(img, off[i], 8);
    put(img, body[i].size(), 8);
    put(img, links[i], 4);
    put(img, infos[i], 4);
    put(img, 8, 8);
    put(img, ent[i], 8);
  }
  const uint8_t ident[16] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0x41, 8};
  std::memcpy(img.data(), ident, 16);
  const auto w = [&](size_t o, uint64_t x, int n) { for (int k = 0; k < n; ++k) img[o + k] = static_cast<uint8_t>(x >> (8 * k)); };
  w(0x10, 2, 2);
  w(0x12, 190, 2);
  w(0x28, shoff, 8);
  w(0x34, 64, 2);
  w(0x3a, 64, 2);
  w(0x3c, body.size(), 2);
  w(0x3e, body.size() - 1, 2);
  out.c4_off = off[2];
  return out;
}
constexpr uint64_t kInit = 0x7f0000300000ull;
}  // namespace

VTEST(each_reference_gets_the_simulator_s_variable_it_falls_in) {
  CB card, sim;
  builds(card, sim);
  const R27VarMap m = r27_match_vars(card.c, sim.c);
  const std::function<std::optional<uint64_t>(const std::string&, uint64_t)> moved = [&](const std::string& sec, uint64_t off) -> std::optional<uint64_t> {
    const auto p = m.at(sec, off);
    if (!p) return std::nullopt;
    return kInit + p->off;
  };
  const auto var_va = [&](const std::string& sec) -> std::optional<uint64_t> { return m.by_section.count(sec) ? std::optional<uint64_t>(0) : std::nullopt; };
  const Image a = image(8);   // (the section symbol + 8: inside "abc")
  const CardImage ci = card_image_at_sim_addresses(a.img.data(), a.img.size(), var_va, &moved);
  VCHECK(ci.ok);
  VCHECK_EQ(ci.applied, 3u);
  VCHECK_EQ(rd64(ci.bytes, a.c4_off), kInit + 4 + 2);    // $str$3 + 2: the simulator's "kernel" + 2
  VCHECK_EQ(rd64(ci.bytes, a.c4_off + 8), kInit + 0);    // __unnamed_7: the simulator's first "abc"
  VCHECK_EQ(rd64(ci.bytes, a.c4_off + 16), kInit + 1);   // section + 8 = "abc" + 1
  // the per-section patch (no `moved`) gives the card's own offsets, as before
  const CardImage plain = card_image_at_sim_addresses(a.img.data(), a.img.size(), [](const std::string& sec) -> std::optional<uint64_t> {
    return sec == ".nv.global.init" ? std::optional<uint64_t>(kInit) : std::nullopt;
  });
  VCHECK(plain.ok && rd64(plain.bytes, a.c4_off) == kInit + 2 && rd64(plain.bytes, a.c4_off + 16) == kInit + 8);
  // a literal the simulator's build lacks: its reference is the driver's (kept in the table, listed in `left`), the others are patched
  CB card2, sim2;
  builds(card2, sim2);
  sim2.c.sections[0].bytes[1] = 'X';   // (no "abc" in the simulator's build any more)
  sim2.c.sections[0].bytes[12] = 'X';
  const R27VarMap m2 = r27_match_vars(card2.c, sim2.c);
  VCHECK(m2.why.empty() && m2.unmatched == 1);
  const std::function<std::optional<uint64_t>(const std::string&, uint64_t)> moved2 = [&](const std::string& sec, uint64_t off) -> std::optional<uint64_t> {
    const auto p = m2.at(sec, off);
    if (!p) return std::nullopt;
    return p->leave ? kLeaveToDriver : kInit + p->off;
  };
  const CardImage ci2 = card_image_at_sim_addresses(a.img.data(), a.img.size(), var_va, &moved2);
  VCHECK(ci2.ok);
  VCHECK_EQ(ci2.applied, 1u);
  VCHECK_EQ(rd64(ci2.bytes, a.c4_off), kInit + 4 + 2);
  VCHECK_EQ(rd64(ci2.bytes, a.c4_off + 8), 0xeeeeeeeeeeeeeeeeull);   // (as it was: the driver writes it)
  VCHECK(ci2.left.size() == 2 && ci2.left[0] == std::make_pair(std::string(".nv.constant4"), uint64_t{8}) && ci2.left[1].second == 16);
  // a reference past every variable refuses the image
  const Image b = image(11);
  const CardImage bad = card_image_at_sim_addresses(b.img.data(), b.img.size(), var_va, &moved);
  VCHECK(!bad.ok && bad.why.find("no variable") != std::string::npos);
}

VTEST(the_references_left_say_which_kernels_can_read_them) {
  const R27Left l = r27_sort_left({{".nv.constant4", 0x10}, {".nv.constant0._Z1kv", 0x160}, {".text._Z1fv", 0x40}, {".nv.constant4", 0x30}});
  VCHECK(l.module_why.empty() && !l.empty());
  VCHECK(l.bank_slots.at(4).size() == 2 && l.kernels.count("_Z1kv") && l.code_sections.count(".text._Z1fv"));
  VCHECK(r27_reads_slot(l, 4, 0x10) && r27_reads_slot(l, 4, 0x14) && r27_reads_slot(l, 4, 0x0c) && r27_reads_slot(l, 4, 0x34));
  VCHECK(!r27_reads_slot(l, 4, 0x18) && !r27_reads_slot(l, 4, 0x08) && !r27_reads_slot(l, 3, 0x10) && !r27_reads_slot(l, 4, -4));
  VCHECK(r27_sort_left({{".nv.global.init", 8}}).module_why.find(".nv.global.init") != std::string::npos);
  VCHECK(r27_sort_left({}).empty());
}

VTEST(a_window_with_reservations_is_as_large_as_its_live_ranges) {
  // ggml's pool: 300 MiB live in a window whose highest address is 32 GiB above its base
  const uint64_t base = 0x7f0000000000ull, hi = base + (32ull << 30), total = 300ull << 20;
  VCHECK_EQ(r27_window_live(true, total, hi, base), total);
  VCHECK_EQ(r27_window_live(false, total, hi, base), 32ull << 30);   // (one run up to the highest address: the span, as before)
  VCHECK_EQ(r27_window_live(false, 0, 0, base), 0u);
}

VTEST(the_switch) {
  unsetenv("VGPU_HOST_GPU_VARS_MOVE");
  VCHECK(!r27_env_off("VGPU_HOST_GPU_VARS_MOVE"));
  setenv("VGPU_HOST_GPU_VARS_MOVE", "0", 1);
  VCHECK(r27_env_off("VGPU_HOST_GPU_VARS_MOVE"));
  unsetenv("VGPU_HOST_GPU_VARS_MOVE");
  setenv("VGPU_HOST_GPU_LIVE_SUM", "0", 1);
  VCHECK(r27_env_off("VGPU_HOST_GPU_LIVE_SUM"));
  unsetenv("VGPU_HOST_GPU_LIVE_SUM");
}

VTEST_MAIN
