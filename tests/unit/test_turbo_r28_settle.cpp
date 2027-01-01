// Round 28 part W (patch 0079, docs/settle-r28.md): what comes back to the simulator before a library call on the card
// (vgpu/host_gpu_r28_settle.hpp). The protocol the runtime runs (r28settle_enter, _held, _pre_run, _stays, _exit) is run here against a model of the
// two memories: per 64-byte chunk the simulator's bytes, the card's bytes, who holds the truth (the simulator, the card, both) and the keep mark. Every
// scenario is compared, byte for byte, with one plain memory on which the same work was done with no card at all, and after every step the model's
// own invariants are checked (a chunk both sides share holds the same bytes on both; so does a kept chunk). No driver, no card.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_settle.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

enum : uint8_t { kHost = 0, kCard = 1, kBoth = 2 };
struct Alloc {
  uint64_t base = 0, size = 0;
  std::vector<uint8_t> sim, card, where, kept;
};

// The two memories and the gate between them, with the protocol's Ops.
struct Model {
  static constexpr uint64_t chunk = 64;
  std::map<uint64_t, Alloc> allocs;
  std::vector<uint8_t> scr;
  bool scratch_ok = true, snapshot_ok = true, restore_ok = true;
  uint64_t pulled = 0, pushed = 0, snapshots = 0, restores = 0;

  Alloc& add(uint64_t base, uint64_t size, uint8_t seed) {
    Alloc& a = allocs[base];
    a.base = base;
    a.size = size;
    a.sim.resize(size);
    a.card.assign(size, 0xEE);   // (what the card holds of memory it was never given: not the simulator's bytes)
    for (uint64_t i = 0; i < size; ++i) a.sim[i] = static_cast<uint8_t>(seed + i * 7 + (i >> 6));
    a.where.assign((size + chunk - 1) / chunk, kHost);
    a.kept.assign(a.where.size(), 0);
    return a;
  }
  static uint64_t clen(const Alloc& a, uint64_t c) { return std::min<uint64_t>(chunk, a.size - c * chunk); }
  Alloc* any(uint64_t addr) {
    auto it = allocs.upper_bound(addr);
    if (it == allocs.begin()) return nullptr;
    Alloc& a = std::prev(it)->second;
    return addr < a.base + a.size ? &a : nullptr;
  }

  // ---- Ops ----
  Alloc* find(uint64_t addr, uint64_t len) {
    Alloc* a = any(addr);
    return a && len && len <= a->size && addr - a->base <= a->size - len ? a : nullptr;
  }
  static uint64_t base(const Alloc& a) { return a.base; }
  static uint64_t size(const Alloc& a) { return a.size; }
  static bool host_only(const Alloc& a, uint64_t c) { return a.where[c] == kHost; }
  static bool card_only(const Alloc& a, uint64_t c) { return a.where[c] == kCard; }
  static bool kept(const Alloc& a, uint64_t c) { return a.kept[c] != 0; }
  void judge(Alloc&, uint64_t, uint64_t) {}   // (a write through the gate lapses the mark at once here)
  uint64_t pull(Alloc& a, uint64_t first, uint64_t last) {
    uint64_t n = 0;
    for (uint64_t c = first; c <= last; ++c)
      if (a.where[c] == kCard) {
        std::memcpy(&a.sim[c * chunk], &a.card[c * chunk], clen(a, c));
        a.where[c] = kBoth;
        n += clen(a, c);
      }
    pulled += n;
    return n;
  }
  uint64_t push(Alloc& a, uint64_t first, uint64_t count) {
    uint64_t n = 0;
    for (uint64_t c = first; c < first + count; ++c) {
      VCHECK(a.where[c] == kHost);   // (only the simulator's own chunks are ever pushed)
      std::memcpy(&a.card[c * chunk], &a.sim[c * chunk], clen(a, c));
      a.kept[c] = 1;
      n += clen(a, c);
    }
    pushed += n;
    return n;
  }
  bool push_finish() { return true; }
  void to_card(Alloc& a, uint64_t first, uint64_t last) {
    for (uint64_t c = first; c <= last; ++c) a.where[c] = kCard, a.kept[c] = 0;
  }
  void to_host(Alloc& a, uint64_t first, uint64_t last) {
    for (uint64_t c = first; c <= last; ++c) {
      a.kept[c] = 0;
      if (a.where[c] == kBoth) a.where[c] = kHost;
    }
  }
  void publish(Alloc&) {}
  bool scratch(uint64_t bytes) {
    if (!scratch_ok) return false;
    if (scr.size() < bytes) scr.resize(bytes);
    return true;
  }
  uint8_t* cardp(uint64_t addr) {
    Alloc* a = any(addr);
    return a ? &a->card[addr - a->base] : nullptr;
  }
  bool snapshot(uint64_t addr, uint64_t bytes, uint64_t at) {
    if (!snapshot_ok) return false;
    std::memcpy(&scr[at], cardp(addr), bytes);
    ++snapshots;
    return true;
  }
  bool restore(uint64_t addr, uint64_t bytes, uint64_t at) {
    if (!restore_ok) return false;
    std::memcpy(cardp(addr), &scr[at], bytes);
    ++restores;
    return true;
  }

  // ---- the simulator's side: every access goes through the gate ----
  void read(uint64_t addr, uint64_t len, uint8_t* out) {
    for (uint64_t i = 0; i < len; ++i) {
      Alloc* a = any(addr + i);
      const uint64_t c = (addr + i - a->base) / chunk;
      if (a->where[c] == kCard) pull(*a, c, c);
      out[i] = a->sim[addr + i - a->base];
    }
  }
  void write(uint64_t addr, uint64_t len, const uint8_t* in) {
    for (uint64_t i = 0; i < len; ++i) {
      Alloc* a = any(addr + i);
      const uint64_t c = (addr + i - a->base) / chunk;
      if (a->where[c] == kCard) pull(*a, c, c);   // (a partial write needs the chunk's other bytes; a whole one would not, which only costs here)
      a->where[c] = kHost;
      a->kept[c] = 0;   // (the write watch)
      a->sim[addr + i - a->base] = in[i];
    }
  }
  // ---- a launch of the program's on the card: what the simulator alone holds is pushed, the kernel runs, every chunk is the card's ----
  void launch(const std::function<void(Model&)>& kernel) {
    for (auto& [b, a] : allocs)
      for (uint64_t c = 0; c < a.where.size(); ++c) {
        if (a.where[c] == kHost && !a.kept[c]) std::memcpy(&a.card[c * chunk], &a.sim[c * chunk], clen(a, c));
        a.where[c] = kCard;
        a.kept[c] = 0;
      }
    if (kernel) kernel(*this);
  }
  // ---- the settle before this patch: everything the card alone holds comes back and is kept ----
  void reset_for_simulator() {
    for (auto& [b, a] : allocs)
      for (uint64_t c = 0; c < a.where.size(); ++c) {
        if (a.where[c] == kHost) continue;
        pull(a, c, c);
        a.where[c] = kHost;
        a.kept[c] = 1;
      }
  }
  bool card_holds_alone() const {
    for (const auto& [b, a] : allocs)
      for (uint8_t w : a.where)
        if (w != kHost) return true;
    return false;
  }
  // The bytes the program would read at `addr` (no pull: the holder's copy).
  uint8_t truth(uint64_t addr) {
    Alloc* a = any(addr);
    const uint64_t c = (addr - a->base) / chunk;
    return a->where[c] == kCard ? a->card[addr - a->base] : a->sim[addr - a->base];
  }
  void check_invariants() {
    for (auto& [b, a] : allocs)
      for (uint64_t c = 0; c < a.where.size(); ++c)
        if (a.where[c] == kBoth || (a.where[c] == kHost && a.kept[c])) VCHECK(!std::memcmp(&a.sim[c * chunk], &a.card[c * chunk], clen(a, c)));
  }
};

// One plain memory with the same allocations: the reference.
struct Plain {
  std::map<uint64_t, std::vector<uint8_t>> m;
  explicit Plain(Model& model) {
    for (auto& [b, a] : model.allocs) m[b] = a.sim;
  }
  uint8_t* at(uint64_t addr) {
    auto it = std::prev(m.upper_bound(addr));
    return &it->second[addr - it->first];
  }
};
void same(Model& model, Plain& p) {
  model.check_invariants();
  for (auto& [b, bytes] : p.m)
    for (uint64_t i = 0; i < bytes.size(); ++i)
      if (model.truth(b + i) != bytes[i]) {
        std::fprintf(stderr, "byte 0x%llx: the program would read %u, the reference holds %u\n", static_cast<unsigned long long>(b + i), model.truth(b + i), bytes[i]);
        VCHECK(false);
      }
}

LibRegion span(uint64_t addr, uint64_t bytes, bool read, bool write) {
  LibRegion r;
  r.addr = addr;
  r.col_bytes = r.ld_bytes = bytes;
  r.cols = 1;
  r.read = read;
  r.write = write;
  return r;
}
LibRegion columns(uint64_t addr, uint64_t col_bytes, uint64_t cols, uint64_t ld_bytes, bool read, bool write) {
  LibRegion r;
  r.addr = addr;
  r.col_bytes = col_bytes;
  r.cols = cols;
  r.ld_bytes = ld_bytes;
  r.read = read;
  r.write = write;
  return r;
}

// The "library": out = f(in) over the regions' own bytes (their columns), on any memory given as byte accessors.
struct Work {
  std::vector<LibRegion> rs;
  int in = 0, out = 1;   // indices in rs (the same index twice: in place)
  uint8_t add = 1;
  template <class Get, class Put>
  void run(Get&& get, Put&& put, uint8_t extra = 0) const {
    const LibRegion& i = rs[in];
    const LibRegion& o = rs[out];
    for (uint64_t c = 0; c < o.cols; ++c)
      for (uint64_t k = 0; k < o.col_bytes; ++k) {
        const uint64_t src = i.addr + (c % i.cols) * i.ld_bytes + (k % i.col_bytes);
        put(o.addr + c * o.ld_bytes + k, static_cast<uint8_t>(get(src) * 3 + add + extra));
      }
  }
};

enum class Out { Card, RuleHost, Refused, RefusedAfterWriting, Verify };

// lib_call's flow with the protocol's five calls where patch 0079 puts them. `on`: VGPU_HOST_GPU_SETTLE2. Returns lib_call's code.
int call(Model& m, Plain& p, const Work& w, Out oc, bool on, bool snap = true) {
  const std::vector<LibRegion>& rs = w.rs;
  R28SettleCall st;
  const auto host_path = [&] {
    // (the shim's host path: it reads the whole input through the gate, then writes the output)
    std::vector<std::pair<uint64_t, uint8_t>> puts;
    w.run([&](uint64_t a) { uint8_t b; m.read(a, 1, &b); return b; }, [&](uint64_t a, uint8_t v) { puts.emplace_back(a, v); });
    for (const auto& [a, v] : puts) m.write(a, 1, &v);
  };
  const auto reference = [&] {
    std::vector<std::pair<uint64_t, uint8_t>> puts;
    w.run([&](uint64_t a) { return *p.at(a); }, [&](uint64_t a, uint8_t v) { puts.emplace_back(a, v); });
    for (const auto& [a, v] : puts) *p.at(a) = v;
  };
  reference();
  int code = -1;
  bool spans_ok = true;
  for (const LibRegion& r : rs) spans_ok = spans_ok && m.find(r.addr, r.span());
  do {
    if (m.card_holds_alone()) {
      if (on) r28settle_enter(m, st, rs, oc == Out::Verify);
      else m.reset_for_simulator();
    }
    if (!spans_ok) break;   // ("an operand is not inside one device allocation")
    if (oc == Out::RuleHost) {
      code = 0;
      break;
    }
    if (oc == Out::Refused) break;
    for (const LibRegion& r : rs) {   // (the push of the read regions)
      if (!r.read) continue;
      Alloc& a = *m.find(r.addr, r.span());
      for (uint64_t c = (r.addr - a.base) / Model::chunk; c <= (r.addr + r.span() - 1 - a.base) / Model::chunk; ++c)
        if (!r28settle_held(Model::kept(a, c), Model::host_only(a, c), st.narrow)) m.push(a, c, 1);
    }
    VCHECK(r28settle_pre_run(m, st, rs, snap));
    // (the card's library: it reads and writes the card's bytes; under verify and after a refusal its result must never be seen, so it is made wrong)
    {
      std::vector<std::pair<uint64_t, uint8_t>> puts;
      const uint8_t wrong = oc == Out::Card ? 0 : 5;
      w.run([&](uint64_t a) { return *m.cardp(a); }, [&](uint64_t a, uint8_t v) { puts.emplace_back(a, v); }, wrong);
      for (const auto& [a, v] : puts) *m.cardp(a) = v;
    }
    const auto lapse_written = [&] {
      for (const LibRegion& r : rs) {
        if (!r.write) continue;
        Alloc& a = *m.find(r.addr, r.span());
        for (uint64_t c = (r.addr - a.base) / Model::chunk; c <= (r.addr + r.span() - 1 - a.base) / Model::chunk; ++c) a.kept[c] = 0;
      }
    };
    if (oc == Out::RefusedAfterWriting) {
      lapse_written();
      break;
    }
    for (const LibRegion& r : rs) {   // (the pull loop)
      if (!r.write) continue;
      Alloc& a = *m.find(r.addr, r.span());
      const uint64_t first = (r.addr - a.base) / Model::chunk, last = (r.addr + r.span() - 1 - a.base) / Model::chunk;
      if (r28settle_stays(m, st, a, first, last, r.span())) continue;
      if (oc == Out::Verify) continue;   // (the card's result goes to a side buffer)
      for (uint64_t c = 0; c < r.cols; ++c)   // (lib_deliver: the runs only, into the simulator's memory, which holds these chunks)
        for (uint64_t k = 0; k < r.col_bytes; ++k) {
          VCHECK(a.where[(r.addr + c * r.ld_bytes + k - a.base) / Model::chunk] == kHost);
          a.sim[r.addr + c * r.ld_bytes + k - a.base] = *m.cardp(r.addr + c * r.ld_bytes + k);
        }
    }
    lapse_written();
    code = oc == Out::Verify ? 2 : 1;
  } while (false);
  VCHECK(r28settle_exit(m, st, rs, code));
  VCHECK(!st.narrow && st.snaps.empty());
  if (code != 1) host_path();
  same(m, p);
  return code;
}

// Three allocations: an input, an output and a bystander the calls never name.
Model three() {
  Model m;
  m.add(0x10000, 1024, 3);
  m.add(0x20000, 1024, 90);
  m.add(0x30000, 4096, 200);
  return m;
}
const std::function<void(Model&)> kTouch = [](Model& m) {   // a kernel of the program's that writes a few bytes of every allocation, on the card
  for (auto& [b, a] : m.allocs)
    for (uint64_t i = 0; i < a.size; i += 37) a.card[i] = static_cast<uint8_t>(a.card[i] + 11);
};
void touch(Plain& p) {
  for (auto& [b, bytes] : p.m)
    for (uint64_t i = 0; i < bytes.size(); i += 37) bytes[i] = static_cast<uint8_t>(bytes[i] + 11);
}
}  // namespace

VTEST(the_switch_is_off_unless_asked_for) {
  g_env.clear();
  R28SettleSwitches s = r28settle_switches(env);
  VCHECK(!s.on && s.snap && !s.stat);
  g_env["VGPU_HOST_GPU_SETTLE2"] = "0";
  VCHECK(!r28settle_switches(env).on);
  g_env["VGPU_HOST_GPU_SETTLE2"] = "1";
  g_env["VGPU_HOST_GPU_SETTLE2_SNAP"] = "0";
  g_env["VGPU_HOST_GPU_SETTLE2_STAT"] = "1";
  s = r28settle_switches(env);
  VCHECK(s.on && !s.snap && s.stat);
  g_env.clear();
}

VTEST(a_chunk_is_held_by_its_keep_mark_and_in_a_narrowed_call_by_its_residency) {
  // (kept, the simulator's alone, narrowed)
  VCHECK(r28settle_held(true, true, false) && r28settle_held(true, true, true));
  VCHECK(!r28settle_held(false, true, false) && !r28settle_held(false, true, true));
  VCHECK(!r28settle_held(false, false, false));   // with the switch off only the keep mark counts, as before the patch
  VCHECK(r28settle_held(false, false, true));
}

VTEST(a_written_region_covers_a_chunk_only_when_it_has_no_gaps_and_holds_all_of_it) {
  const LibRegion dense = span(0x1040, 0x100, false, true);
  VCHECK(r28settle_dense(dense));
  VCHECK(r28settle_covers(dense, 0x1040, 0x1080) && r28settle_covers(dense, 0x1100, 0x1140));
  VCHECK(!r28settle_covers(dense, 0x1000, 0x1040) && !r28settle_covers(dense, 0x1100, 0x1180) && !r28settle_covers(dense, 0x1020, 0x1060));
  const LibRegion gaps = columns(0x1000, 48, 8, 64, false, true);   // 8 columns of 48 bytes, 64 apart
  VCHECK(!r28settle_dense(gaps) && !r28settle_covers(gaps, 0x1000, 0x1040));
  VCHECK(r28settle_dense(columns(0x1000, 64, 8, 64, false, true)));
}

VTEST(an_in_place_region_is_one_read_and_written_or_a_result_over_an_operand) {
  std::vector<LibRegion> rs = {span(0x1000, 256, true, true)};
  VCHECK(r28settle_in_place(rs, 0));
  rs = {span(0x1000, 256, true, false), span(0x1000, 256, false, true), span(0x3000, 64, false, true)};
  VCHECK(!r28settle_in_place(rs, 0));   // (not written)
  VCHECK(r28settle_in_place(rs, 1));    // (the same matrix as the read one)
  VCHECK(!r28settle_in_place(rs, 2));
  VCHECK(!r28settle_in_place(rs, 7));
}

VTEST(a_call_whose_operands_the_card_holds_moves_nothing_and_the_rest_stays_the_cards) {
  for (const bool on : {false, true}) {
    Model m = three();
    Plain p(m);
    m.launch(kTouch);
    touch(p);
    same(m, p);
    Work w;
    w.rs = {span(0x10000 + 100, 600, true, false), span(0x20000 + 64, 512, false, true)};
    const uint64_t pulled0 = m.pulled, pushed0 = m.pushed;
    VCHECK(call(m, p, w, Out::Card, on) == 1);
    if (on) {
      VCHECK(m.pulled == pulled0 && m.pushed == pushed0);   // nothing came back, nothing went
      for (uint8_t wh : m.allocs[0x30000].where) VCHECK(wh == kCard);   // the bystander is still the card's alone
      for (uint64_t c = 1; c <= 8; ++c) VCHECK(m.allocs[0x20000].where[c] == kCard);   // the result is the card's
    } else {
      VCHECK(m.pulled - pulled0 == 1024 + 1024 + 4096);   // before the patch: everything the card alone held
      for (uint8_t wh : m.allocs[0x30000].where) VCHECK(wh == kHost);
    }
    // The program's next launch on the card, then a read of everything by the simulator.
    m.launch(kTouch);
    touch(p);
    same(m, p);
    std::vector<uint8_t> all(4096);
    m.read(0x30000, 4096, all.data());
    same(m, p);
  }
}

VTEST(only_what_the_simulator_alone_holds_is_pushed_and_a_partly_written_chunk_keeps_its_other_bytes) {
  Model m = three();
  Plain p(m);
  m.launch(kTouch);
  touch(p);
  // The simulator rewrites a part of the input and the bytes around where the result will go (those chunks are its own again).
  std::vector<uint8_t> bytes(200, 0x5a);
  m.write(0x10000 + 130, 200, bytes.data());
  std::memset(p.at(0x10000 + 130), 0x5a, 200);
  m.write(0x20000 + 10, 200, bytes.data());
  std::memset(p.at(0x20000 + 10), 0x5a, 200);
  Work w;
  w.rs = {span(0x10000 + 100, 600, true, false), span(0x20000 + 70, 300, false, true)};   // the result starts and ends inside a chunk
  const uint64_t pulled0 = m.pulled, pushed0 = m.pushed;
  VCHECK(call(m, p, w, Out::Card, true) == 1);
  VCHECK(m.pulled == pulled0);
  // input: chunks 2 to 5 were rewritten (bytes 130..329) and are pushed, 4 chunks; result: bytes 70..369 are chunks 1 to 5, of which chunk 1 (bytes
  // 64..127) is the simulator's and not wholly overwritten (pushed), chunks 2 and 3 are the simulator's and wholly overwritten (not pushed: bytes 10..209
  // were rewritten, chunks 0 to 3), chunks 4 and 5 are the card's already.
  VCHECK(m.pushed - pushed0 == 4 * 64 + 64);
  m.launch(kTouch);
  touch(p);
  same(m, p);
}

VTEST(a_result_with_gaps_between_its_columns_keeps_the_gaps) {
  Model m = three();
  Plain p(m);
  m.launch(kTouch);
  touch(p);
  std::vector<uint8_t> bytes(1024, 0x33);
  m.write(0x20000, 1024, bytes.data());   // the whole output allocation is the simulator's again
  std::memset(p.at(0x20000), 0x33, 1024);
  Work w;
  w.rs = {span(0x10000, 40, true, false), columns(0x20000 + 16, 40, 6, 96, false, true)};
  const uint64_t pushed0 = m.pushed;
  VCHECK(call(m, p, w, Out::Card, true) == 1);
  VCHECK(m.pushed - pushed0 == 9 * 64);   // (16 .. 16 + 5 * 96 + 40 = 536: chunks 0 to 8, none wholly overwritten)
  m.launch(nullptr);
  same(m, p);
}

VTEST(an_in_place_operand_only_the_card_holds_survives_a_library_that_gives_up) {
  for (const int mode : {0, 1, 2}) {   // copied aside on the card; VGPU_HOST_GPU_SETTLE2_SNAP=0; no card memory for the copy
    for (const Out oc : {Out::Card, Out::RefusedAfterWriting, Out::RuleHost, Out::Verify}) {
      Model m = three();
      Plain p(m);
      m.launch(kTouch);
      touch(p);
      m.scratch_ok = mode != 2;
      Work w;
      w.rs = {span(0x10000 + 30, 700, true, true)};
      w.in = w.out = 0;
      const uint64_t pulled0 = m.pulled;
      const int code = call(m, p, w, oc, true, mode != 1);
      VCHECK(code == (oc == Out::Card ? 1 : oc == Out::Verify ? 2 : oc == Out::RuleHost ? 0 : -1));
      if (mode == 0 && oc == Out::Card) VCHECK(m.snapshots == 1 && m.restores == 0 && m.pulled == pulled0);
      if (mode == 0 && oc == Out::RefusedAfterWriting) VCHECK(m.snapshots == 1 && m.restores == 1);
      if (mode != 0 && (oc == Out::Card || oc == Out::RefusedAfterWriting)) VCHECK(m.snapshots == 0 && m.pulled - pulled0 == 12 * 64);   // (bytes 30..729: chunks 0 to 11)
      if (oc == Out::RuleHost) VCHECK(m.snapshots == 0 && m.pulled - pulled0 == 12 * 64);   // only the operand's chunks came back for the host path
      for (uint8_t wh : m.allocs[0x30000].where) VCHECK(wh == kCard);
      m.launch(kTouch);
      touch(p);
      same(m, p);
    }
  }
}

VTEST(the_same_matrix_as_input_and_output_and_operands_that_share_chunks) {
  for (const Out oc : {Out::Card, Out::RefusedAfterWriting, Out::RuleHost, Out::Verify, Out::Refused}) {
    // In place, given as two regions (lib_regions_clash allows a result that is exactly an operand).
    Model m = three();
    Plain p(m);
    m.launch(kTouch);
    touch(p);
    Work w;
    w.rs = {span(0x10000 + 64, 256, true, false), span(0x10000 + 64, 256, false, true)};
    call(m, p, w, oc, true);
    // Two inputs that overlap, a result in the same allocation right after them: they share chunks, not bytes.
    Work v;
    v.rs = {span(0x30000 + 10, 300, true, false), span(0x30000 + 400, 250, false, true), span(0x30000 + 100, 290, true, false)};
    v.in = 0;
    v.out = 1;
    call(m, p, v, oc, true);
    std::vector<uint8_t> one(1, 0x77);
    m.write(0x30000 + 390, 1, one.data());   // the simulator writes the byte before the result
    *p.at(0x30000 + 390) = 0x77;
    call(m, p, v, oc, true);
    m.launch(kTouch);
    touch(p);
    same(m, p);
  }
}

VTEST(an_operand_that_spans_two_allocations_goes_to_the_host_which_pulls_what_it_reads) {
  Model m;
  m.add(0x10000, 256, 1);
  m.add(0x10100, 256, 2);   // adjacent: [0x10000, 0x10200)
  m.add(0x30000, 4096, 3);
  Plain p(m);
  m.launch(kTouch);
  touch(p);
  Work w;
  w.rs = {span(0x10000 + 200, 100, true, false), span(0x30000 + 128, 100, false, true)};
  const uint64_t pulled0 = m.pulled;
  VCHECK(call(m, p, w, Out::Card, true) == -1);
  // The gate pulled what the host path touched: chunk 3 of the first allocation, chunk 0 of the second, and the result's first chunk (its second,
  // bytes 192..227, is partly written too).
  VCHECK(m.pulled - pulled0 == 64 + 64 + 64 + 64);
  m.launch(kTouch);
  touch(p);
  same(m, p);
}

VTEST(a_call_the_rule_sends_to_the_host_pulls_its_read_regions_and_nothing_else) {
  Model m = three();
  Plain p(m);
  m.launch(kTouch);
  touch(p);
  Work w;
  w.rs = {span(0x10000 + 128, 256, true, false), span(0x20000, 1024, false, true)};   // the result is a whole allocation: no pull for it
  const uint64_t pulled0 = m.pulled;
  VCHECK(call(m, p, w, Out::RuleHost, true) == 0);
  VCHECK(m.pulled - pulled0 == 256 + 1024);   // (this model's gate pulls before every write; the runtime's skips a chunk written whole)
  for (uint8_t wh : m.allocs[0x30000].where) VCHECK(wh == kCard);
  VCHECK(m.allocs[0x10000].where[0] == kCard && m.allocs[0x10000].where[2] == kBoth && m.allocs[0x10000].where[6] == kCard);
}

VTEST(under_verify_the_simulators_result_is_the_programs) {
  Model m = three();
  Plain p(m);
  m.launch(kTouch);
  touch(p);
  Work w;
  w.rs = {span(0x10000, 512, true, false), span(0x20000 + 32, 512, false, true)};
  VCHECK(call(m, p, w, Out::Verify, true) == 2);
  const Alloc& out = m.allocs[0x20000];
  for (uint64_t c = 0; c <= 8; ++c) VCHECK(out.where[c] == kHost && !out.kept[c]);   // the card's result is never taken for the simulator's
  m.launch(kTouch);
  touch(p);
  same(m, p);
}

VTEST(with_nothing_on_the_card_the_call_is_the_call_before_the_patch) {
  Model m = three();
  Plain p(m);
  Work w;
  w.rs = {span(0x10000, 512, true, false), span(0x20000 + 32, 512, false, true)};
  VCHECK(call(m, p, w, Out::Card, true) == 1);   // (nothing is the card's alone: r28settle_enter is not reached)
  for (uint8_t wh : m.allocs[0x20000].where) VCHECK(wh == kHost);   // the result was pulled and delivered, as before
  VCHECK(m.pushed == 512);
  VCHECK(call(m, p, w, Out::Card, true) == 1);
  VCHECK(m.pushed == 512);   // the kept input is not pushed again
}

VTEST(random_programs_read_the_same_bytes_with_the_switch_on_and_off) {
  for (const bool on : {true, false}) {
    for (uint32_t seed = 1; seed <= 40; ++seed) {
      uint32_t x = seed * 2654435761u + 12345u;
      const auto rnd = [&](uint32_t n) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return x % n;
      };
      Model m = three();
      Plain p(m);
      static const uint64_t bases[3] = {0x10000, 0x20000, 0x30000};
      static const uint64_t sizes[3] = {1024, 1024, 4096};
      for (int step = 0; step < 60; ++step) {
        const uint32_t what = rnd(10);
        if (what < 2) {   // a launch on the card
          m.launch(kTouch);
          touch(p);
        } else if (what < 4) {   // the simulator writes some bytes
          const int a = static_cast<int>(rnd(3));
          const uint64_t len = 1 + rnd(300), off = rnd(static_cast<uint32_t>(sizes[a] - len));
          std::vector<uint8_t> b(len, static_cast<uint8_t>(step));
          m.write(bases[a] + off, len, b.data());
          std::memset(p.at(bases[a] + off), step, len);
        } else if (what < 5) {   // the simulator reads some bytes
          const int a = static_cast<int>(rnd(3));
          const uint64_t len = 1 + rnd(300), off = rnd(static_cast<uint32_t>(sizes[a] - len));
          std::vector<uint8_t> b(len);
          m.read(bases[a] + off, len, b.data());
          VCHECK(!std::memcmp(b.data(), p.at(bases[a] + off), len));
        } else {   // a library call: out of place between two allocations, or in place
          Work w;
          const bool in_place = rnd(3) == 0;
          const int ia = static_cast<int>(rnd(3)), oa = in_place ? ia : (ia + 1 + static_cast<int>(rnd(2))) % 3;
          const uint64_t len = 1 + rnd(500);
          const uint64_t io = rnd(static_cast<uint32_t>(sizes[ia] - len)), oo = in_place ? io : rnd(static_cast<uint32_t>(sizes[oa] - len));
          if (in_place) {
            w.rs = {span(bases[ia] + io, len, true, true)};
            w.in = w.out = 0;
          } else {
            w.rs = {span(bases[ia] + io, len, true, false), span(bases[oa] + oo, len, false, true)};
          }
          w.add = static_cast<uint8_t>(step);
          static const Out outs[5] = {Out::Card, Out::Card, Out::RuleHost, Out::RefusedAfterWriting, Out::Verify};
          m.scratch_ok = rnd(4) != 0;
          call(m, p, w, outs[rnd(5)], on, rnd(4) != 0);
        }
        same(m, p);
      }
    }
  }
}

VTEST_MAIN
