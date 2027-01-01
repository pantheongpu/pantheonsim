// Round 27 part H (docs/card-eligible-r27.md section 3): the card's image of a module whose variables are laid out unlike the simulator's.
//
// Turbo mode can give the card another build of a module than the simulator runs: a simulated H100 runs PyTorch's sm_90 cubin while an L4 is
// given the sm_86 one. The card must still read and write the simulator's copy of every variable (vgpu/host_gpu_image.hpp), so its references
// are patched to the simulator's addresses. Before this round that was done per section, which is only right when both builds lay the variables
// out alike (variable_layout_mismatch), and PyTorch's builds do not: their assert strings (__unnamed_N, $str$N) are numbered and placed per
// build, and a kernel of one build names a string the other has at another offset, or under another name.
//
// Here every variable of the card's image is matched with one of the simulator's, and each reference is patched with the address of the
// variable it falls in (plus its offset in it):
//  - a named variable: the simulator's variable of the same name, in the same section, as large;
//  - a compiler-made literal (__unnamed_N, $str, $str$N: string constants, which the program cannot name and must not write): a literal of
//    the simulator's image in the same section with the same size and the same bytes. Several such literals are the same constant; the one
//    at the lowest offset is used (said in `literal_dups`). A literal with no equal there is left to the driver (`leave`: the card's own copy, which
//    holds the same bytes), and the kernels that can read it are refused one by one (r27_sort_left, host_gpu_r27_vars_members.inc): the string is
//    one the simulator's build does not have, which in PyTorch is the assert of a kernel that the card's build has only as a stub ("Fatal!
//    vectorized_elementwise_kernel<8,...> supports only sm_90 and sm_10x"), so the card's kernel is not the simulator's. A variable with no bytes
//    to compare refuses the module.
//  - a constant bank (.nv.constant*) is copied to the card as a whole before every launch (host_gpu.cpp), so a bank's variables must be at
//    the same offsets in both builds and the banks equally large, as before; anything else refuses.
// A reference that falls in no variable of the card's image (padding, the end of a variable) refuses the module when the image is made.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "vgpu/sass/cubin.hpp"

namespace vgpu::hostgpu {

inline bool r27_is_literal(const std::string& name) { return name.rfind("__unnamed_", 0) == 0 || name == "$str" || name.rfind("$str$", 0) == 0; }

struct R27VarMap {
  std::string why;   // empty: every variable of the card's image has its simulator's address
  struct Entry {
    uint64_t card_off = 0, size = 0;   // in the card's section
    std::string sim_section;
    uint64_t sim_off = 0;              // in the simulator's section of that name
    bool leave = false;                // a literal the simulator's build lacks: the reference is the driver's (the card's own copy)
  };
  struct Place {
    std::string section;
    uint64_t off = 0;
    bool leave = false;
  };
  std::map<std::string, std::vector<Entry>> by_section;   // the card's section name -> its variables, by offset
  unsigned named = 0, literals = 0, literal_dups = 0, moved = 0, unmatched = 0;   // `moved`: variables at another offset than the simulator's
  // The simulator's place of [section + off] of the card's image (section, offset in it; or `leave`), or nullopt when no variable of the card covers it.
  std::optional<Place> at(const std::string& section, uint64_t off) const {
    const auto it = by_section.find(section);
    if (it == by_section.end()) return std::nullopt;
    for (const Entry& e : it->second)
      if (off >= e.card_off && off - e.card_off < e.size) return Place{e.sim_section, e.sim_off + (off - e.card_off), e.leave};
    return std::nullopt;
  }
};

inline bool r27_is_var(const sass::CubinSymbol& y) {
  return !y.function && !y.name.empty() && y.name[0] != '.' && (y.section.rfind(".nv.global", 0) == 0 || y.section.rfind(".nv.constant", 0) == 0);
}

inline const uint8_t* r27_var_bytes(const sass::Cubin& c, const sass::CubinSymbol& y) {
  const sass::CubinSection* s = c.section(y.section);
  if (!s || s->bytes.size() < y.value || s->bytes.size() - y.value < y.size) return nullptr;
  return s->bytes.data() + y.value;
}

inline R27VarMap r27_match_vars(const sass::Cubin& card, const sass::Cubin& sim) {
  R27VarMap out;
  const auto fail = [&](std::string why) {
    out.why = std::move(why);
    out.by_section.clear();
    return out;
  };
  std::map<std::string, const sass::CubinSymbol*> sim_named;
  for (const sass::CubinSymbol& o : sim.symbols)
    if (r27_is_var(o) && !r27_is_literal(o.name)) sim_named[o.name] = &o;
  for (const sass::CubinSymbol& y : card.symbols) {
    if (!r27_is_var(y)) continue;
    R27VarMap::Entry e;
    e.card_off = y.value;
    e.size = y.size;
    e.sim_section = y.section;
    if (y.section.rfind(".nv.constant", 0) == 0) {   // (a bank is copied whole: the same place in both builds)
      const auto f = sim_named.find(y.name);
      const sass::CubinSection* a = card.section(y.section);
      const sass::CubinSection* b = sim.section(y.section);
      bool same = !r27_is_literal(y.name) && f != sim_named.end() && f->second->section == y.section && f->second->value == y.value && f->second->size == y.size && a && b &&
                  a->size == b->size;
      if (r27_is_literal(y.name))
        for (const sass::CubinSymbol& o : sim.symbols)
          if (o.name == y.name && o.section == y.section && o.value == y.value && o.size == y.size && a && b && a->size == b->size) same = true;
      if (!same) return fail(y.name + " is in a constant bank laid out differently in the card's image than in the simulator's");
      e.sim_off = y.value;
      ++out.named;
    } else if (!r27_is_literal(y.name)) {
      const auto f = sim_named.find(y.name);
      if (f == sim_named.end()) return fail(y.name + " is not in the simulator's image");
      if (f->second->section != y.section || f->second->size != y.size) return fail(y.name + " is of another size or section in the card's image than in the simulator's");
      e.sim_off = f->second->value;
      ++out.named;
    } else {
      const uint8_t* mine = r27_var_bytes(card, y);
      if (!mine) return fail(y.name + " (a literal) has no bytes to compare in the card's image");
      const sass::CubinSymbol* best = nullptr;
      unsigned n = 0;
      for (const sass::CubinSymbol& o : sim.symbols) {
        if (!r27_is_var(o) || !r27_is_literal(o.name) || o.section != y.section || o.size != y.size) continue;
        const uint8_t* theirs = r27_var_bytes(sim, o);
        if (!theirs || (y.size && std::memcmp(mine, theirs, y.size) != 0)) continue;
        ++n;
        if (!best || o.value < best->value) best = &o;
      }
      if (!best) {
        e.leave = true;
        e.sim_off = e.card_off;   // (not used)
        ++out.unmatched;
      } else {
        if (n > 1) ++out.literal_dups;
        e.sim_off = best->value;
        ++out.literals;
      }
    }
    if (!e.leave && e.sim_off != e.card_off) ++out.moved;
    out.by_section[y.section].push_back(e);
  }
  for (auto& [sec, v] : out.by_section) {
    std::sort(v.begin(), v.end(), [](const R27VarMap::Entry& a, const R27VarMap::Entry& b) { return a.card_off < b.card_off; });
    for (size_t i = 1; i < v.size(); ++i)   // (two variables of the card at overlapping places: which one a reference names is not known)
      if (v[i].card_off < v[i - 1].card_off + v[i - 1].size &&
          !(v[i].card_off == v[i - 1].card_off && v[i].size == v[i - 1].size && v[i].sim_off == v[i - 1].sim_off && v[i].leave == v[i - 1].leave))
        return fail("two variables of " + sec + " overlap in the card's image");
  }
  return out;
}

// The references left to the driver (CardImage::left: the section patched, the offset in it), sorted by what they let a kernel read: a slot of a module
// constant bank (.nv.constantN: bank N, the 8 bytes at the offset), a kernel's own bank (.nv.constantN.<kernel>: that kernel), or code (.text.<function>: the
// kernels that reach it). Anything else (a variable that holds the address) cannot be followed to the kernels that read it: `module_why`.
struct R27Left {
  std::map<unsigned, std::vector<uint64_t>> bank_slots;
  std::set<std::string> kernels;          // by a bank of their own
  std::set<std::string> code_sections;
  std::string module_why;
  bool empty() const { return bank_slots.empty() && kernels.empty() && code_sections.empty() && module_why.empty(); }
};
inline R27Left r27_sort_left(const std::vector<std::pair<std::string, uint64_t>>& left) {
  R27Left out;
  for (const auto& [sec, off] : left) {
    if (sec.rfind(".text.", 0) == 0) {
      out.code_sections.insert(sec);
      continue;
    }
    if (sec.rfind(".nv.constant", 0) == 0) {
      size_t i = 12, d = 0;
      unsigned bank = 0;
      while (i < sec.size() && sec[i] >= '0' && sec[i] <= '9' && d < 3) bank = bank * 10 + static_cast<unsigned>(sec[i++] - '0'), ++d;
      if (d > 0 && i == sec.size()) {
        out.bank_slots[bank].push_back(off);
        continue;
      }
      if (d > 0 && i < sec.size() && sec[i] == '.' && i + 1 < sec.size()) {
        out.kernels.insert(sec.substr(i + 1));
        continue;
      }
    }
    if (out.module_why.empty()) out.module_why = "a string the simulator's build lacks is addressed from " + sec;
  }
  return out;
}
// Whether a read of bank `bank` at `off` (4 or 8 bytes) touches a slot of `l`.
inline bool r27_reads_slot(const R27Left& l, unsigned bank, int64_t off) {
  const auto it = l.bank_slots.find(bank);
  if (it == l.bank_slots.end() || off < 0) return false;
  for (uint64_t s : it->second)
    if (static_cast<uint64_t>(off) + 8 > s && static_cast<uint64_t>(off) < s + 8) return true;
  return false;
}

// Round 27 section 4: how much of the simulator's window the card must hold. Without address reservations the card backs one run from the window's base up to
// the highest live address (Backing::ensure_run), so that span; with them (`sparse`) each live range alone (Backing::ensure_range), so their sum.
inline uint64_t r27_window_live(bool sparse, uint64_t total, uint64_t hi, uint64_t base) { return sparse ? total : hi > base ? hi - base : 0; }

}  // namespace vgpu::hostgpu
