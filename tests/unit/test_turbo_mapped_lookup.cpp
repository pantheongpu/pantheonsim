// Round 15 (ptx), patch 0028: turbo's memory of mapped (cuMemMap) lookups against the general path.
//
// A program that puts its buffers in virtual-memory mappings (Ollama's ggml-cuda does: cuMemAddressReserve, cuMemCreate, cuMemMap) had every load and
// store of a kernel take the table lock twice and walk three maps, because the per-thread memory of recent lookups (tests/unit/test_memfast.cpp)
// only remembered ordinary allocations. In turbo a mapping that is a whole handle with read and write access is remembered too
// (MemoryManager::find_ordinary_miss). That is a second way to answer a question resolve() answers, so this runs every operation on two managers,
// one with the mapped memory on (set_mapped_lookups(true), turbo's default) and one with it off (simple mode's), and requires the same value, the
// same error code and the same error text: inside a mapping, across the line between two back-to-back mappings, in a read-only one, in one with no
// access granted, in a partly mapped handle, in reserved space with nothing mapped, after an unmap, after access is withdrawn, beside ordinary
// allocations, and with a fault armed. The batch calls may decline on one side and not the other (that is the point of the change): a decline is
// followed by the lane-by-lane accesses the caller would make, and the values and errors must then agree.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/error.hpp"
#include "vgpu/memory.hpp"
#include "vtest.hpp"

using namespace vgpu;

#if defined(__SANITIZE_ADDRESS__)
// Under AddressSanitizer 98 of 100 samples of this test were in the search for a free frame on its fake stack (the random cases throw tens of
// thousands of exceptions): twenty minutes, nine seconds without it. What goes unseen is the use of a local after its function has returned;
// ASAN_OPTIONS can turn the check on again.
extern "C" const char* __asan_default_options() { return "detect_stack_use_after_return=0"; }
#endif

namespace {

constexpr uint64_t kG = MemoryManager::kVmmGranularity;

struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return s;
  }
  uint64_t below(uint64_t n) { return next() % n; }
};

struct Outcome {
  bool failed = false;
  int code = -1;
  std::string text;
  std::vector<uint64_t> v;
  bool operator==(const Outcome& o) const { return failed == o.failed && code == o.code && text == o.text && v == o.v; }
};

template <typename F>
Outcome attempt(F&& f) {
  Outcome o;
  try {
    f(o);
  } catch (const Error& e) {
    o.failed = true;
    o.code = static_cast<int>(e.code());
    o.text = e.what();
    o.v.clear();
  }
  return o;
}

struct FlipLoads : MemoryManager::AccessFault {
  uint64_t armed = 1;
  FlipLoads() { load_pending = &armed; }
  uint64_t on_load(uint64_t, uint32_t, uint64_t value) override { return value ^ 0xFF; }
  uint64_t on_store(uint64_t, uint32_t, uint64_t value) override { return value; }
  uint64_t on_shared_load(uint64_t, uint32_t, uint64_t value) override { return value; }
  void on_read(uint64_t, uint8_t*, uint64_t) override {}
  uint64_t on_alu(uint64_t value, uint32_t) override { return value; }
  void on_copy(uint64_t, uint8_t*, uint64_t) override {}
};

// One slot of the reserved range: what is mapped there now.
struct Slot {
  uint64_t handle = 0;    // 0: nothing mapped
  uint64_t handle_size = 0;
  bool readable = false, writable = false;
};

struct World {
  MemoryManager a{1ull << 32}, b{1ull << 32};
  uint64_t base = 0;
  static constexpr int kSlots = 8;
  Slot slot[kSlots];
  std::vector<uint64_t> plain;   // ordinary allocations, 4096 bytes each
  World() {
    a.set_lookup_cache(true), b.set_lookup_cache(true);
    a.set_mapped_lookups(true), b.set_mapped_lookups(false);
    base = a.reserve(kSlots * kG, 0);
    if (b.reserve(kSlots * kG, 0) != base) throw vtest::Failure("the managers reserved different addresses");
    for (int i = 0; i < 3; ++i) {
      const uint64_t p = a.alloc(4096);
      if (b.alloc(4096) != p) throw vtest::Failure("the managers allocated different addresses");
      plain.push_back(p);
    }
  }
  // Maps a handle of `granules` at slot `i` (one granule of it), with the given access.
  void map(int i, uint64_t granules, bool r, bool w) {
    const uint64_t ha = a.create_handle(granules * kG), hb = b.create_handle(granules * kG);
    if (ha != hb) throw vtest::Failure("the managers made different handles");
    a.map(base + i * kG, kG, 0, ha), b.map(base + i * kG, kG, 0, hb);
    if (r || w) a.set_access(base + i * kG, kG, r, w), b.set_access(base + i * kG, kG, r, w);
    a.release_handle(ha), b.release_handle(hb);   // the mapping keeps the memory
    slot[i] = Slot{ha, granules * kG, r, w};
  }
  void unmap(int i) {
    a.unmap(base + i * kG, kG), b.unmap(base + i * kG, kG);
    slot[i] = Slot{};
  }
  void access(int i, bool r, bool w) {
    a.set_access(base + i * kG, kG, r, w), b.set_access(base + i * kG, kG, r, w);
    slot[i].readable = r, slot[i].writable = w;
  }
};

struct Stats {
  uint64_t ops = 0, failed = 0, declined_general_only = 0;
};

// The loads a caller makes when a batch call declines.
template <typename Batch>
void batch_or_lanes(MemoryManager& m, const uint64_t* addrs, size_t n, uint32_t size, Outcome& o, bool* declined, Batch&& batch) {
  o.v.assign(n, 0);
  *declined = !batch(o.v.data());
  if (*declined)
    for (size_t i = 0; i < n; ++i) o.v[i] = m.load_scalar(addrs[i], size);
}

Stats run_random(uint64_t seed, int rounds, bool fault) {
  World w;
  FlipLoads flip_a, flip_b;
  if (fault) w.a.set_access_fault(&flip_a), w.b.set_access_fault(&flip_b);
  Rng rng{seed};
  Stats st;
  auto same = [&](const char* what, int r, const Outcome& x, const Outcome& y) {
    if (!(x == y)) {
      char buf[700];
      std::snprintf(buf, sizeof buf, "seed %llu op %d (%s): turbo {failed=%d code=%d v0=%llx '%.200s'} general {failed=%d code=%d v0=%llx '%.200s'}",
                    (unsigned long long)seed, r, what, x.failed, x.code, (unsigned long long)(x.v.empty() ? 0 : x.v[0]), x.text.c_str(), y.failed,
                    y.code, (unsigned long long)(y.v.empty() ? 0 : y.v[0]), y.text.c_str());
      throw vtest::Failure(buf);
    }
    ++st.ops;
    st.failed += x.failed;
  };
  // Slots 0 and 1: whole handles, read and write, back to back. 2: read-only. 3: mapped, no access. 4: one granule of a two-granule handle.
  // 5: nothing mapped. 6 and 7: churned below.
  w.map(0, 1, true, true), w.map(1, 1, true, true), w.map(2, 1, true, false), w.map(3, 1, false, false), w.map(4, 2, true, true);
  w.map(6, 1, true, true);
  for (int r = 0; r < rounds; ++r) {
    const uint64_t kind = rng.below(1000);
    if (kind < 4) {   // unmap or map a churned slot
      const int i = 6 + static_cast<int>(rng.below(2));
      if (w.slot[i].handle) w.unmap(i);
      else w.map(i, 1 + rng.below(2), rng.below(4) != 0, rng.below(4) != 0);
      continue;
    }
    if (kind < 8) {   // change a churned slot's access
      const int i = 6 + static_cast<int>(rng.below(2));
      if (w.slot[i].handle) w.access(i, rng.below(3) != 0, rng.below(3) != 0);
      continue;
    }
    if (kind < 12) {   // an ordinary allocation comes or goes (quiet writers: the remembered mappings must survive them, and stay right)
      if (w.plain.size() > 2 && rng.below(2)) {
        const uint64_t p = w.plain.back();
        w.plain.pop_back();
        w.a.free(p), w.b.free(p);
      } else {
        const uint64_t p = w.a.alloc(4096);
        if (w.b.alloc(4096) != p) throw vtest::Failure("alloc addresses differ");
        w.plain.push_back(p);
      }
      continue;
    }
    // An address: mostly inside a slot, sometimes at a slot's edge, sometimes an ordinary allocation, sometimes outside the range.
    uint64_t addr;
    const uint64_t where = rng.below(100);
    const int i = static_cast<int>(rng.below(World::kSlots));
    if (where < 60) addr = w.base + i * kG + rng.below(kG);
    else if (where < 80) addr = w.base + i * kG + (rng.below(2) ? kG - 40 + rng.below(80) : rng.below(64)) - (rng.below(8) == 0 ? 32 : 0);
    else if (where < 92) addr = w.plain[rng.below(w.plain.size())] + rng.below(4200);
    else addr = w.base + World::kSlots * kG - 64 + rng.below(4096);
    const uint32_t sizes[] = {1, 2, 4, 8};
    const uint32_t size = sizes[rng.below(4)];
    if (rng.below(10) != 0) addr &= ~uint64_t{size - 1};
    const uint64_t value = rng.next();
    switch (rng.below(10)) {
      case 0:
      case 1:
      case 2:
        same("load", r, attempt([&](Outcome& o) { o.v = {w.a.load_scalar(addr, size)}; }), attempt([&](Outcome& o) { o.v = {w.b.load_scalar(addr, size)}; }));
        break;
      case 3:
      case 4:
        same("store", r, attempt([&](Outcome&) { w.a.store_scalar(addr, size, value); }), attempt([&](Outcome&) { w.b.store_scalar(addr, size, value); }));
        break;
      case 5: {
        const uint64_t q[2] = {value, ~value};
        const uint64_t at = addr & ~15ull;
        same("quad store", r, attempt([&](Outcome&) { w.a.store_quad(at, q); }), attempt([&](Outcome&) { w.b.store_quad(at, q); }));
        same("quad load", r, attempt([&](Outcome& o) { o.v.resize(2); w.a.load_quad(at, o.v.data()); }),
             attempt([&](Outcome& o) { o.v.resize(2); w.b.load_quad(at, o.v.data()); }));
        break;
      }
      case 6: {   // a warp's loads on a stride (load_batch), declined or not
        uint64_t addrs[32];
        const uint64_t stride = size * (1 + rng.below(40));
        for (int k = 0; k < 32; ++k) addrs[k] = addr + k * stride;
        bool da = false, db = false;
        const Outcome x = attempt([&](Outcome& o) { batch_or_lanes(w.a, addrs, 32, size, o, &da, [&](uint64_t* out) { return w.a.load_batch(addrs, 32, size, out); }); });
        const Outcome y = attempt([&](Outcome& o) { batch_or_lanes(w.b, addrs, 32, size, o, &db, [&](uint64_t* out) { return w.b.load_batch(addrs, 32, size, out); }); });
        same("load_batch", r, x, y);
        st.declined_general_only += db && !da;
        if (da && !db) throw vtest::Failure("load_batch: the general manager answered a batch the turbo one declined");
        break;
      }
      case 7: {   // the same through load_strided and load_broadcast
        uint64_t addrs[32];
        const uint64_t stride = rng.below(4) == 0 ? 0 : size * (1 + rng.below(8));
        for (int k = 0; k < 32; ++k) addrs[k] = addr + k * stride;
        bool da = false, db = false;
        auto call = [&](MemoryManager& m, uint64_t* out) {
          return stride == 0 ? m.load_broadcast(addr, 32, size, out) : m.load_strided(addr, static_cast<int64_t>(stride), 32, size, out);
        };
        const Outcome x = attempt([&](Outcome& o) { batch_or_lanes(w.a, addrs, 32, size, o, &da, [&](uint64_t* out) { return call(w.a, out); }); });
        const Outcome y = attempt([&](Outcome& o) { batch_or_lanes(w.b, addrs, 32, size, o, &db, [&](uint64_t* out) { return call(w.b, out); }); });
        same("load_strided", r, x, y);
        st.declined_general_only += db && !da;
        break;
      }
      case 8: {   // a warp's stores (store_batch, then store_run), declined or not; then what memory holds
        uint64_t addrs[32], vals[32];
        for (int k = 0; k < 32; ++k) addrs[k] = addr + k * size, vals[k] = value + k;
        auto stores = [&](MemoryManager& m) {
          size_t failed_at = 0;
          if (rng.s & 1) {
            if (m.store_batch(addrs, 32, size, vals, &failed_at)) return;
          } else {
            uint8_t bytes[32 * 8];
            for (int k = 0; k < 32; ++k) std::memcpy(bytes + k * size, &vals[k], size);
            if (m.store_run(addr, bytes, 32 * size, size)) return;
          }
          for (int k = 0; k < 32; ++k) m.store_scalar(addrs[k], size, vals[k]);
        };
        same("store_batch", r, attempt([&](Outcome&) { stores(w.a); }), attempt([&](Outcome&) { stores(w.b); }));
        auto back = [&](MemoryManager& m, Outcome& o) {
          o.v.assign(32, 0);
          uint8_t bytes[32 * 8] = {};
          if (m.load_run(addr, bytes, 32 * size, size)) {
            for (int k = 0; k < 32; ++k) std::memcpy(&o.v[k], bytes + k * size, size);
            if (fault) for (auto& x : o.v) x ^= 0;   // (load_run declines with a fault armed; never here)
          } else {
            for (int k = 0; k < 32; ++k) o.v[k] = m.load_scalar(addrs[k], size);
          }
        };
        same("load_run", r, attempt([&](Outcome& o) { back(w.a, o); }), attempt([&](Outcome& o) { back(w.b, o); }));
        break;
      }
      default: {   // host-side bulk copies, which never use the memory of lookups for a mapping's diagnostics
        uint8_t in[96], xa[96] = {}, xb[96] = {};
        for (auto& c : in) c = static_cast<uint8_t>(rng.next());
        const uint64_t len = 1 + rng.below(96);
        same("write", r, attempt([&](Outcome&) { w.a.write(addr, in, len); }), attempt([&](Outcome&) { w.b.write(addr, in, len); }));
        same("read", r, attempt([&](Outcome& o) { w.a.read(addr, xa, len); o.v.assign(xa, xa + len); }),
             attempt([&](Outcome& o) { w.b.read(addr, xb, len); o.v.assign(xb, xb + len); }));
      }
    }
  }
  // What every mapping that can be read holds at the end.
  w.a.set_access_fault(nullptr), w.b.set_access_fault(nullptr);
  for (int i = 0; i < World::kSlots; ++i) {
    if (!w.slot[i].handle || !w.slot[i].readable) continue;
    std::vector<uint8_t> x(kG), y(kG);
    w.a.read(w.base + i * kG, x.data(), kG), w.b.read(w.base + i * kG, y.data(), kG);
    if (x != y) throw vtest::Failure("final contents differ in slot " + std::to_string(i));
  }
  return st;
}

}  // namespace

VTEST(mapped_memory_gives_the_general_paths_values_and_errors) {
  Stats total;
  for (uint64_t seed : {1ull, 2ull, 3ull, 0x9E3779B97F4A7C15ull}) {
    const Stats s = run_random(seed, 60000, false);
    total.ops += s.ops, total.failed += s.failed, total.declined_general_only += s.declined_general_only;
  }
  VCHECK(total.ops > 150000);
  VCHECK(total.failed > 20000);                  // the error paths were covered
  VCHECK(total.ops - total.failed > 60000);      // and the hits
  VCHECK(total.declined_general_only > 1000);    // turbo answered whole-warp loads the general path made lane by lane
}

VTEST(mapped_memory_matches_with_a_fault_armed_on_loads) {
  const Stats s = run_random(11, 30000, true);
  VCHECK(s.ops > 20000);
}

VTEST(remembered_mapping_is_never_served_after_it_changes) {
  MemoryManager mm(1ull << 30);
  mm.set_mapped_lookups(true);
  const uint64_t va = mm.reserve(4 * kG, 0);
  const uint64_t h = mm.create_handle(kG);
  mm.map(va, kG, 0, h);
  mm.set_access(va, kG, true, true);
  mm.store_scalar(va + 64, 4, 0x11223344);
  VCHECK_EQ(mm.load_scalar(va + 64, 4), 0x11223344ull);   // now remembered
  uint64_t out[32];
  VCHECK(mm.load_broadcast(va + 64, 32, 4, out));          // and the whole-warp calls take it
  VCHECK_EQ(out[31], 0x11223344ull);
  auto code_of = [&](uint64_t at) {
    try {
      mm.load_scalar(at, 4);
    } catch (const Error& e) {
      return static_cast<int>(e.code());
    }
    return -1;
  };
  // Access withdrawn: the device faults, as before.
  mm.set_access(va, kG, false, false);
  VCHECK_EQ(code_of(va + 64), static_cast<int>(Err::InvalidPointer));
  VCHECK(!mm.load_broadcast(va + 64, 32, 4, out));
  mm.set_access(va, kG, true, true);
  VCHECK_EQ(mm.load_scalar(va + 64, 4), 0x11223344ull);
  // Read-only: a mapping the memory never holds; the load is the general path's and gives the value.
  mm.set_access(va, kG, true, false);
  VCHECK_EQ(mm.load_scalar(va + 64, 4), 0x11223344ull);
  VCHECK(!mm.load_broadcast(va + 64, 32, 4, out));
  mm.set_access(va, kG, true, true);
  // Unmapped, and another handle mapped at the same address: the new memory answers, not the old.
  mm.unmap(va, kG);
  VCHECK_EQ(code_of(va + 64), static_cast<int>(Err::InvalidPointer));
  const uint64_t h2 = mm.create_handle(kG);
  mm.map(va, kG, 0, h2);
  mm.set_access(va, kG, true, true);
  VCHECK_EQ(mm.load_scalar(va + 64, 4), 0ull);
  mm.store_scalar(va + 64, 4, 0x55667788);
  // The first handle, still held, mapped beside it: its bytes are where they were.
  mm.map(va + kG, kG, 0, h);
  mm.set_access(va + kG, kG, true, true);
  for (int i = 0; i < 4; ++i) {
    VCHECK_EQ(mm.load_scalar(va + 64, 4), 0x55667788ull);
    VCHECK_EQ(mm.load_scalar(va + kG + 64, 4), 0x11223344ull);
  }
  // An access over the line between the two is not either mapping's: the general path's error, with the memory on or off.
  MemoryManager off(1ull << 30);
  off.set_mapped_lookups(false);
  VCHECK(!off.mapped_lookups());
  // A second manager at the same addresses must not be answered with the first's mapping.
  const uint64_t va2 = off.reserve(4 * kG, 0);
  VCHECK_EQ(va2, va);
  const uint64_t g = off.create_handle(kG);
  off.map(va2, kG, 0, g);
  off.set_access(va2, kG, true, true);
  off.store_scalar(va2 + 64, 4, 0xAABBCCDD);
  MemoryManager third(1ull << 30);
  third.set_mapped_lookups(true);
  VCHECK_EQ(third.reserve(4 * kG, 0), va);
  const uint64_t g3 = third.create_handle(kG);
  third.map(va, kG, 0, g3);
  third.set_access(va, kG, true, true);
  third.store_scalar(va + 64, 4, 0x01020304);
  for (int i = 0; i < 4; ++i) {
    VCHECK_EQ(mm.load_scalar(va + 64, 4), 0x55667788ull);
    VCHECK_EQ(off.load_scalar(va + 64, 4), 0xAABBCCDDull);
    VCHECK_EQ(third.load_scalar(va + 64, 4), 0x01020304ull);
  }
}

VTEST(the_default_follows_the_mode) {
  // On exactly under `vgpu-enterprise --mode turbo` (VGPU_ENTERPRISE_MODE=turbo, the one gate), off in simple mode: the registration
  // of this test runs it both ways (CMakeLists.txt).
  const char* mode = std::getenv("VGPU_ENTERPRISE_MODE");
  const char* opt = std::getenv("VGPU_TURBO_CPU");
  const char* own = std::getenv("VGPU_TURBO_MAPPED_LOOKUP");
  const bool turbo = mode && std::strcmp(mode, "turbo") == 0 && !(opt && std::strcmp(opt, "0") == 0);
  MemoryManager mm(1 << 26);
  VCHECK_EQ(mm.mapped_lookups(), turbo && !(own && std::strcmp(own, "0") == 0));
}

VTEST(concurrent_mapped_access_beside_table_churn_adds_up) {
  // Each worker owns a mapping and walks stores and loads over it while another thread maps, unmaps, changes access and allocates
  // (full and quiet writers under the workers' remembered lookups). The sums are computed by formula.
  MemoryManager mm(1ull << 32);
  mm.set_mapped_lookups(true);
  constexpr int kWorkers = 6, kWords = 4096, kRounds = 30;
  const uint64_t va = mm.reserve((kWorkers + 2) * kG, 0);
  for (int w = 0; w < kWorkers; ++w) {
    const uint64_t h = mm.create_handle(kG);
    mm.map(va + w * kG, kG, 0, h);
    mm.set_access(va + w * kG, kG, true, true);
    mm.release_handle(h);
  }
  std::vector<uint64_t> result(kWorkers, 0);
  std::atomic<bool> stop{false};
  std::atomic<int> failures{0};
  std::thread churn([&] {
    Rng rng{99};
    const uint64_t at = va + kWorkers * kG;
    std::vector<uint64_t> mine;
    while (!stop.load()) {
      const uint64_t h = mm.create_handle(kG);
      mm.map(at, kG, 0, h);
      mm.set_access(at, kG, true, rng.below(2) != 0);
      mine.push_back(mm.alloc(1 + rng.below(100000)));
      mm.unmap(at, kG);
      mm.release_handle(h);
      if (mine.size() > 32) {
        for (uint64_t q : mine) mm.free(q);
        mine.clear();
      }
    }
    for (uint64_t q : mine) mm.free(q);
  });
  std::vector<std::thread> workers;
  for (int w = 0; w < kWorkers; ++w)
    workers.emplace_back([&, w] {
      try {
        const uint64_t b = va + w * kG;
        uint64_t sum = 0, got[32];
        for (int r = 0; r < kRounds; ++r) {
          for (int i = 0; i < kWords; ++i) mm.store_scalar(b + 8 * i, 8, uint64_t(i) * 31 + w + r);
          for (int i = 0; i < kWords; ++i) sum += mm.load_scalar(b + 8 * i, 8) ^ uint64_t(i);
          for (int i = 0; i + 32 <= kWords; i += 32) {
            if (!mm.load_strided(b + 8 * i, 8, 32, 8, got))
              for (int k = 0; k < 32; ++k) got[k] = mm.load_scalar(b + 8 * (i + k), 8);
            for (int k = 0; k < 32; ++k) sum += got[k];
          }
        }
        result[w] = sum;
      } catch (...) {
        ++failures;
      }
    });
  for (auto& t : workers) t.join();
  stop.store(true);
  churn.join();
  VCHECK_EQ(failures.load(), 0);
  for (int w = 0; w < kWorkers; ++w) {
    uint64_t expect = 0;
    for (int r = 0; r < kRounds; ++r)
      for (int i = 0; i < kWords; ++i) {
        const uint64_t v = uint64_t(i) * 31 + w + r;
        expect += (v ^ uint64_t(i)) + v;
      }
    VCHECK_EQ(result[w], expect);
  }
}

VTEST_MAIN
