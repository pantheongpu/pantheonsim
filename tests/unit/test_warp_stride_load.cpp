// A warp's loads on a constant stride (MemoryManager::load_strided: the two ends tested once, one chunk lookup for the lanes of a chunk) against the
// definition, each lane a load_scalar of its width, and against load_batch, which it stands in for:
//  * randomised strides (both directions, up to half a chunk and past it), widths, lane counts and bases, over every kind of chunk (untouched, uniform,
//    real), next to chunk edges and to the two ends of the allocation, with misaligned bases and strides; it takes exactly the warps whose lanes are all
//    inside the allocation and aligned, and declines every other having written nothing (so the caller's load_batch and then its lane loop meet the error);
//  * the edges one by one: a lane exactly on a chunk's first or last element, the last lane ending at the allocation's last byte or one element past it;
//  * what makes it decline although the addresses are fine: an armed load fault, a host buffer mapped inside the allocation, a trial in progress;
//  * a SASS kernel (the tier's h_global, which calls load_strided for a full warp and load_batch for a warp with lanes off) and a PTX kernel (the
//    interpreter's exec_ld, which calls load_batch) whose lanes load on a stride, run with the fast paths on and with VGPU_FASTPATH=0 (lane by lane):
//    the same bytes, the same counters, and for a warp whose last lanes run off the allocation the same error, at the same lane, with the same bytes
//    left in memory. The loads of one warp that lie in one chunk take load_batch's one-chunk pass; the others its lane-by-lane pass.
// (load_batch itself against load_scalar, lane for lane and decline for decline: tests/unit/test_gather_sp10.cpp.)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/sass/exec.hpp"
#include "vgpu/sass/sass.hpp"
#include "vtest.hpp"

using namespace vgpu;

namespace {
struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return s;
  }
  uint64_t below(uint64_t n) { return next() % n; }
};

struct Fixture {
  static constexpr uint64_t kChunks = 8;
  static constexpr uint64_t kTotal = kChunks * kChunkSize - 100;   // (the last chunk is partial; the end is not a multiple of 8)
  MemoryManager mm{1ull << 28};
  uint64_t p = 0;
  explicit Fixture(Rng& rng) {
    p = mm.alloc(kTotal);
    std::vector<uint8_t> bytes(kChunkSize);
    const uint8_t pat[2] = {0x5A, 0xC3};
    for (uint64_t c = 0; c < kChunks; ++c) {
      // chunks 0, 3, 6 and 7 real; 1 and 4 uniform; 2 and 5 untouched
      if (c == 0 || c == 3 || c == 6 || c == 7) {
        for (auto& b : bytes) b = static_cast<uint8_t>(rng.next());
        mm.write(p + c * kChunkSize, bytes.data(), c == kChunks - 1 ? kChunkSize - 100 : kChunkSize);
      } else if (c == 1 || c == 4) {
        mm.fill(p + c * kChunkSize, &pat[c == 1 ? 0 : 1], 1, kChunkSize);
      }
    }
  }
};

constexpr int64_t kHalf = static_cast<int64_t>(kChunkSize / 2);
constexpr uint64_t kSentinel = 0xDEADBEEFDEADBEEFull;

// Whether load_strided must take these loads, by the definition: 2 to 32 lanes, a stride that is not zero and at most half a chunk, the base and the
// stride multiples of the width, every lane's `w` bytes inside the allocation.
bool must_take(uint64_t off, int64_t stride, size_t count, uint32_t w, uint64_t total) {
  if (count < 2 || count > 32 || stride == 0 || stride > kHalf || stride < -kHalf) return false;
  if ((off | static_cast<uint64_t>(stride)) & (w - 1)) return false;   // (the allocation's base is aligned for any width)
  for (size_t i = 0; i < count; ++i) {
    const uint64_t o = off + static_cast<uint64_t>(stride) * i;
    if (o >= total || o + w > total) return false;
  }
  return true;
}

// One call checked against the definition and against load_batch. Returns whether it was taken.
bool check_one(Fixture& f, uint64_t off, int64_t stride, size_t count, uint32_t w, unsigned* crossings = nullptr) {
  MemoryManager& mm = f.mm;
  const bool want = must_take(off, stride, count, w, Fixture::kTotal);
  std::vector<uint64_t> out(count + 1, kSentinel);
  const bool done = mm.load_strided(f.p + off, stride, count, w, out.data());
  const std::string what = "width " + std::to_string(w) + ", stride " + std::to_string(stride) + ", " + std::to_string(count) + " lanes at offset " + std::to_string(off);
  if (done != want) throw vtest::Failure(what + (done ? ": taken, and must be declined" : ": declined, and must be taken"));
  if (out[count] != kSentinel) throw vtest::Failure(what + ": wrote past the lanes");
  if (!done) {
    for (size_t i = 0; i < count; ++i)
      if (out[i] != kSentinel) throw vtest::Failure(what + ": declined, and wrote lane " + std::to_string(i));
    return false;
  }
  std::vector<uint64_t> addrs(count), batch(count, kSentinel);
  for (size_t i = 0; i < count; ++i) addrs[i] = f.p + off + static_cast<uint64_t>(stride) * i;
  if (!mm.load_batch(addrs.data(), count, w, batch.data())) throw vtest::Failure(what + ": taken, and load_batch declines the same addresses");
  for (size_t i = 0; i < count; ++i) {
    const uint64_t scalar = mm.load_scalar(addrs[i], w);
    if (out[i] != scalar || batch[i] != scalar) throw vtest::Failure(what + ": lane " + std::to_string(i) + " differs from load_scalar");
  }
  if (crossings && (off / kChunkSize) != ((addrs[count - 1] - f.p) / kChunkSize)) ++*crossings;
  return true;
}
}  // namespace

VTEST(a_strided_load_gives_every_lane_what_load_scalar_gives_and_declines_what_it_cannot_take) {
  Rng rng{0x10ad57e9};
  Fixture f(rng);
  const uint64_t total = Fixture::kTotal;
  unsigned taken = 0, declined = 0, crossings = 0, down = 0;
  for (int it = 0; it < 200000; ++it) {
    static const uint32_t widths[] = {1, 2, 4, 8};
    const uint32_t w = widths[rng.below(4)];
    const size_t count = rng.below(40) == 0 ? rng.below(2) * 33 + rng.below(2) : 2 + rng.below(31);   // (now and then 0, 1, 33 or 34 lanes: declined)
    int64_t stride = static_cast<int64_t>(w) * static_cast<int64_t>(rng.below(rng.below(2) ? 64 : kChunkSize / 2 / w + 1));
    if (rng.below(16) == 0) stride = kHalf + static_cast<int64_t>(w) * static_cast<int64_t>(1 + rng.below(4));   // past half a chunk: declined
    if (rng.below(2)) stride = -stride;
    uint64_t off;
    switch (rng.below(5)) {
      case 0: off = rng.below(total / w) * w; break;
      case 1: off = (rng.below(Fixture::kChunks) * kChunkSize + kChunkSize - w * rng.below(40)) % total / w * w; break;   // just below a chunk's end
      case 2: off = (rng.below(Fixture::kChunks) * kChunkSize + w * rng.below(40)) % total / w * w; break;                // just above a chunk's start
      case 3: off = (total - w * (1 + rng.below(200))) / w * w; break;                                                    // near the allocation's end
      default: off = w * rng.below(200); break;                                                                           // near its base
    }
    if (it % 11 == 0 && w > 1) off += 1 + rng.below(w - 1);                               // a misaligned base
    if (it % 13 == 0 && w > 1) stride += static_cast<int64_t>(1 + rng.below(w - 1));      // a misaligned stride
    if (it % 97 == 0) off = total - w + w * rng.below(3);                                 // the last element, or past the end
    if (it % 101 == 0) off = 0 - w * (1 + rng.below(3));                                  // below the base
    if (check_one(f, off, stride, count, w, &crossings)) {
      ++taken;
      down += stride < 0;
    } else {
      ++declined;
    }
  }
  VCHECK(taken > 60000);
  VCHECK(declined > 30000);
  VCHECK(crossings > 15000);   // (warps whose first and last lane are in different chunks)
  VCHECK(down > 20000);
}

VTEST(a_strided_load_at_the_edges_of_a_chunk_and_of_the_allocation) {
  Rng rng{0xed9e10ad};
  Fixture f(rng);
  const uint64_t total = Fixture::kTotal;
  unsigned taken = 0;
  for (uint32_t w : {1u, 2u, 4u, 8u})
    for (int64_t unit : std::initializer_list<int64_t>{1, 2, 3, 8, 64, 1000, static_cast<int64_t>(kChunkSize / 2 / w)})
      for (int dir : {1, -1})
        for (uint64_t edge = 1; edge < Fixture::kChunks; ++edge)       // every boundary between two chunks, of every pair of kinds
          for (unsigned j = 0; j < 8; ++j)
            for (int at : {0, -1}) {                                    // lane j exactly on the chunk's first element, or on the one before it
              const int64_t s = dir * unit * static_cast<int64_t>(w);
              const uint64_t target = edge * kChunkSize + static_cast<uint64_t>(static_cast<int64_t>(at) * static_cast<int64_t>(w));
              taken += check_one(f, target - static_cast<uint64_t>(s) * j, s, 8, w);
            }
  VCHECK(taken > 3000);
  // The last lane ends exactly at the end of the allocation: taken; one element further: declined. The first lane at the base, and one below it.
  // (width 1, so that the end can be any byte)
  VCHECK(check_one(f, total - 1 - 3 * 4, 3, 5, 1));    // lanes at total-13, -10, -7, -4, -1: the last byte
  VCHECK(!check_one(f, total - 3 * 4, 3, 5, 1));       // the last lane at `total`: past the end
  VCHECK(check_one(f, 12, -3, 5, 1));                  // lanes at 12, 9, 6, 3, 0: the first byte
  VCHECK(!check_one(f, 11, -3, 5, 1));                 // lanes at 11, 8, 5, 2, -1: below the base
  VCHECK(check_one(f, total - 4 - 31 * 8, 8, 32, 4));  // a whole warp of words whose last ends at the last byte
  VCHECK(!check_one(f, total - 31 * 8, 8, 32, 4));     // ... and whose last starts inside and ends past it
  VCHECK(!check_one(f, total - 8, 8, 2, 8));           // (the first element itself does not fit: no allocation holds it)
  uint64_t out[4] = {kSentinel, kSentinel, kSentinel, kSentinel};
  VCHECK(!f.mm.load_strided(0x1000, 8, 4, 4, out));    // no allocation
  VCHECK(!f.mm.load_strided(f.p, 4, 4, 3, out));       // a width that is not one
  VCHECK(!f.mm.load_strided(f.p, 0, 4, 4, out));       // no stride: load_broadcast's
  VCHECK(out[0] == kSentinel && out[3] == kSentinel);
}

namespace {
struct ArmedLoads : MemoryManager::AccessFault {
  uint64_t armed = 1;
  unsigned loads = 0;
  ArmedLoads() { load_pending = &armed; }
  uint64_t on_load(uint64_t, uint32_t, uint64_t value) override {
    ++loads;
    return value;
  }
  uint64_t on_store(uint64_t, uint32_t, uint64_t value) override { return value; }
  uint64_t on_shared_load(uint64_t, uint32_t, uint64_t value) override { return value; }
  void on_read(uint64_t, uint8_t*, uint64_t) override {}
  uint64_t on_alu(uint64_t value, uint32_t) override { return value; }
  void on_copy(uint64_t, uint8_t*, uint64_t) override {}
};
}  // namespace

VTEST(a_strided_load_declines_under_an_armed_fault_a_host_mapping_or_a_trial) {
  Rng rng{0xdec1};
  Fixture f(rng);
  MemoryManager& mm = f.mm;
  uint64_t out[32];
  const auto fresh = [&] {
    for (auto& o : out) o = kSentinel;
  };
  const auto untouched = [&] {
    for (auto o : out)
      if (o != kSentinel) return false;
    return true;
  };
  fresh();
  VCHECK(mm.load_strided(f.p + 64, 24, 32, 4, out));
  // an armed load fault: every load is the hook's to see, one by one
  {
    ArmedLoads fault;
    mm.set_access_fault(&fault);
    fresh();
    VCHECK(!mm.load_strided(f.p + 64, 24, 32, 4, out));
    VCHECK(untouched() && fault.loads == 0);
    fault.armed = 0;   // attached and not armed: taken
    VCHECK(mm.load_strided(f.p + 64, 24, 32, 4, out));
    mm.set_access_fault(nullptr);
  }
  // a host buffer mapped inside the allocation: a lane may be in it, and load_batch asks each address
  {
    void* host = std::aligned_alloc(4096, 4096);
    std::memset(host, 0x33, 4096);
    mm.map_host(f.p + 3 * kChunkSize, host, 4096);
    fresh();
    VCHECK(!mm.load_strided(f.p + 64, 24, 32, 4, out));
    VCHECK(untouched());
    mm.unmap_host(f.p + 3 * kChunkSize);
    std::free(host);
  }
  // a trial in progress (exact threads): load_batch notes every lane's read, so the strided form leaves the warp to it
  {
    MemoryManager m2{1ull << 28};
    const uint64_t p = m2.alloc(4 * kChunkSize);
    m2.store_scalar(p + 64, 4, 7);
    fresh();
    VCHECK(m2.load_strided(p + 64, 24, 32, 4, out));
    m2.spec_begin(2);
    m2.spec_enter(0);
    m2.spec_block(0);
    fresh();
    bool declined = false;
    try {
      declined = !m2.load_strided(p + 64, 24, 32, 4, out);
    } catch (const MemoryManager::SpecStop&) {
    }
    m2.spec_leave();
    m2.spec_end();
    VCHECK(declined && untouched());
  }
}

// load_batch's one-chunk pass (the lanes of a warp all in one chunk that lies wholly inside the allocation: one lookup, then each lane its load alone)
// and the lane-by-lane pass it leaves every other warp to, against load_scalar: warps wholly in one chunk of every kind, in any order and with lanes on
// one address, in the allocation's last, partial chunk, and with one lane that is elsewhere (the next chunk, the chunk's last element and the next chunk's
// first), misaligned, past the end or below the base. A warp with a lane that load_scalar would refuse is declined; every other is taken, lane for lane.
VTEST(a_gather_of_lanes_in_one_chunk_gives_each_lane_what_load_scalar_gives_and_one_lane_elsewhere_changes_nothing) {
  Rng rng{0x0c4a11};
  Fixture f(rng);
  MemoryManager& mm = f.mm;
  const uint64_t total = Fixture::kTotal;
  unsigned taken = 0, declined = 0, one_chunk = 0, last_chunk = 0, by_kind[3] = {};
  for (int it = 0; it < 120000; ++it) {
    static const uint32_t widths[] = {1, 2, 4, 8};
    const uint32_t w = widths[rng.below(4)];
    const size_t count = 1 + rng.below(it % 9 == 0 ? 64 : 32);
    const uint64_t c = rng.below(Fixture::kChunks);
    const uint64_t in_chunk = c == Fixture::kChunks - 1 ? kChunkSize - 100 : kChunkSize;   // (the bytes of chunk c that the allocation holds)
    std::vector<uint64_t> addrs(count), out(count, kSentinel);
    const uint64_t window = rng.below(3) == 0 ? in_chunk : std::min<uint64_t>(in_chunk, w * (1 + rng.below(512)));   // (the whole chunk, or a few elements)
    const uint64_t start = rng.below((in_chunk - window) / w + 1) * w;
    for (auto& a : addrs) a = f.p + c * kChunkSize + start + rng.below(window / w) * w;
    if (rng.below(8) == 0) addrs[rng.below(count)] = f.p + c * kChunkSize + (in_chunk / w - 1) * w;   // a lane on the chunk's last element
    bool all_one = true;
    const unsigned how = static_cast<unsigned>(rng.below(12));   // one lane elsewhere, a third of the time
    const size_t odd = rng.below(count);
    if (how == 0 && w > 1) addrs[odd] += 1 + rng.below(w - 1);                                        // misaligned
    if (how == 1) addrs[odd] = f.p + total - w + w * (1 + rng.below(3));                              // past the end
    if (how == 2) addrs[odd] = f.p - w * (1 + rng.below(3));                                          // below the base
    if (how == 3) addrs[odd] = f.p + ((c + 1) % Fixture::kChunks) * kChunkSize + w * rng.below(8), all_one = false;   // the next chunk's first elements
    bool bad = false;
    for (auto a : addrs) {
      const uint64_t off = a - f.p;
      bad = bad || off >= total || off + w > total || (off & (w - 1));
    }
    const bool done = mm.load_batch(addrs.data(), count, w, out.data());
    const std::string what = "width " + std::to_string(w) + ", " + std::to_string(count) + " lanes in chunk " + std::to_string(c) + ", case " + std::to_string(how);
    if (done == bad) throw vtest::Failure(what + (done ? ": taken, and must be declined" : ": declined, and must be taken"));
    if (!done) {
      ++declined;
      continue;
    }
    ++taken;
    for (size_t i = 0; i < count; ++i)
      if (out[i] != mm.load_scalar(addrs[i], w)) throw vtest::Failure(what + ": lane " + std::to_string(i) + " differs from load_scalar");
    one_chunk += all_one;
    last_chunk += c == Fixture::kChunks - 1;
    ++by_kind[c == 1 || c == 4 ? 1 : c == 2 || c == 5 ? 2 : 0];
  }
  VCHECK(taken > 80000);
  VCHECK(declined > 15000);
  VCHECK(one_chunk > 70000);
  VCHECK(last_chunk > 8000);
  VCHECK(by_kind[0] > 30000 && by_kind[1] > 15000 && by_kind[2] > 15000);   // real, uniform, untouched
}

// ---- kernels: the tier's h_global and the interpreter's exec_ld, fast paths on against VGPU_FASTPATH=0 -------------------------------------

namespace {
struct Insn {
  sass::Word w;
};
Insn make(uint64_t hi, uint64_t lo) {
  Insn i;
  i.w.hi = hi, i.w.lo = lo;
  return i;
}
// lo: opcode | rd << 16 | ra << 24 | rb or immediate << 32.
uint64_t lo_of(uint64_t op, unsigned rd, unsigned ra, uint64_t b) { return op | uint64_t{rd} << 16 | uint64_t{ra} << 24 | b << 32; }
Insn imad_wide_i(unsigned d, unsigned a, uint32_t imm, unsigned c) { return make(0x000fe200078e0000ull | c, lo_of(0x7825, d, a, imm)); }
Insn s2r_tid(unsigned d) { return make(0x000e220000002100ull, lo_of(0x7919, d, 0, 0)); }
Insn exit_() { return make(0x000fea0003800000ull, 0x000000000000794dull); }
// The width is bits 73-75 (4 is 32 bits; 0 is U8, 2 is U16, 5 is 64).
Insn stg(unsigned a, unsigned k, unsigned width_code) {
  return make(0x000fe2000c101904ull + (static_cast<uint64_t>(width_code) - 4) * 0x200, lo_of(0x7986, 0, a, k));
}
Insn ldg(unsigned d, unsigned a, unsigned width_code) {
  return make(0x000ea2000c1e1900ull + (static_cast<uint64_t>(width_code) - 4) * 0x200, lo_of(0x7981, d, a, 4));
}

template <class T>
void put(std::string& s, T v) {
  s.append(reinterpret_cast<const char*>(&v), sizeof v);
}

// A cubin for sm_86 with one kernel taking one 8-byte pointer (as tests/unit/test_memcpy_chk.cpp builds them).
std::string make_cubin(const std::vector<Insn>& code) {
  const std::string names("\0.shstrtab\0.text.k\0.nv.info.k\0", 31);
  std::string info;   // KPARAM_INFO: index, ordinal | offset << 16, size << 18
  put<uint8_t>(info, 4), put<uint8_t>(info, 0x17), put<uint16_t>(info, 12);
  put<uint32_t>(info, 0), put<uint32_t>(info, 0), put<uint32_t>(info, 8u << 18);
  std::string out(64, '\0');
  const uint64_t names_off = out.size();
  out += names;
  while (out.size() % 16) out.push_back('\0');
  const uint64_t text_off = out.size();
  for (const Insn& i : code) put(out, i.w.lo), put(out, i.w.hi);
  const uint64_t info_off = out.size();
  out += info;
  while (out.size() % 8) out.push_back('\0');
  const uint64_t shoff = out.size();
  const auto shdr = [&](uint32_t name, uint32_t type, uint64_t off, uint64_t size) {
    put<uint32_t>(out, name), put<uint32_t>(out, type);
    put<uint64_t>(out, 0), put<uint64_t>(out, 0), put<uint64_t>(out, off), put<uint64_t>(out, size);
    put<uint32_t>(out, 0), put<uint32_t>(out, 0), put<uint64_t>(out, 16), put<uint64_t>(out, 0);
  };
  shdr(0, 0, 0, 0);
  shdr(1, 3, names_off, names.size());
  shdr(11, 1, text_off, 16 * code.size());
  shdr(19, 0x70000000, info_off, info.size());
  out[0] = 0x7f, out[1] = 'E', out[2] = 'L', out[3] = 'F', out[4] = 2, out[5] = 1, out[6] = 1, out[7] = 0x41, out[8] = 8;
  const uint16_t type = 2, machine = 190, shentsize = 64, shnum = 4, shstrndx = 1;
  const uint32_t flags = 0x06000002u | (86u << 8);
  std::memcpy(&out[16], &type, 2), std::memcpy(&out[18], &machine, 2);
  std::memcpy(&out[0x28], &shoff, 8), std::memcpy(&out[0x30], &flags, 4);
  std::memcpy(&out[0x3a], &shentsize, 2), std::memcpy(&out[0x3c], &shnum, 2), std::memcpy(&out[0x3e], &shstrndx, 2);
  return out;
}

std::vector<uint8_t> arg64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}

// What a run leaves behind that a caller can see: the allocations' bytes, the counters, and the error it stopped with (empty: none).
struct Outcome {
  std::vector<uint8_t> bytes;
  std::string error;
  exec::LaunchStats st;
};
std::string differs(const Outcome& a, const Outcome& b) {
  if (a.error != b.error) return "the errors differ: \"" + a.error + "\" and \"" + b.error + "\"";
  if (a.bytes != b.bytes) return "the bytes differ";
#define SAME(field) \
  if (a.st.field != b.st.field) return "the counter " #field " differs: " + std::to_string(a.st.field) + " and " + std::to_string(b.st.field);
  SAME(warps) SAME(instructions) SAME(thread_instructions) SAME(global_loads) SAME(global_stores) SAME(global_bytes_read) SAME(global_bytes_written)
  SAME(global_sectors) SAME(global_requests) SAME(global_sectors_ld) SAME(global_sectors_st) SAME(global_requests_ld) SAME(global_requests_st)
  SAME(global_bytes_ld) SAME(global_bytes_st)
#undef SAME
  return "";
}

struct Env {
  explicit Env(bool fast) {
    ::setenv("VGPU_THREADS", "1", 1);
    if (!fast) ::setenv("VGPU_FASTPATH", "0", 1);
  }
  ~Env() {
    ::unsetenv("VGPU_THREADS");
    ::unsetenv("VGPU_FASTPATH");
  }
};

// The memory both kernels run on: `in` of kIn bytes whose chunks are real, uniform and untouched in turn, and `out` of 8 bytes a thread.
constexpr uint64_t kIn = 4 * kChunkSize;
constexpr uint32_t kMaxThreads = 96;
struct World {
  MemoryManager mem{1ull << 28};
  uint64_t in = 0, out = 0;
  World() {
    out = mem.alloc(kMaxThreads * 8);
    in = mem.alloc(kIn);   // (the last allocation: an address past its end is no allocation's)
    Rng rng{0x3a11};
    std::vector<uint8_t> bytes(kChunkSize);
    for (uint64_t c : {0u, 3u}) {
      for (auto& b : bytes) b = static_cast<uint8_t>(rng.next());
      mem.write(in + c * kChunkSize, bytes.data(), kChunkSize);
    }
    const uint8_t pat = 0xA7;
    mem.fill(in + kChunkSize, &pat, 1, kChunkSize);   // (chunk 2 untouched)
    const std::vector<uint8_t> poison(kMaxThreads * 8, 0x5A);
    mem.write(out, poison.data(), poison.size());
  }
  Outcome outcome(const exec::LaunchStats& st, const std::string& error) {
    Outcome o;
    o.st = st, o.error = error;
    o.bytes.resize(kIn + kMaxThreads * 8);
    mem.read(in, o.bytes.data(), kIn);
    mem.read(out, o.bytes.data() + kIn, kMaxThreads * 8);
    return o;
  }
};

// SASS: thread t loads `bytes` at p + t * stride and stores them at p + t * bytes (the lanes of a warp all load before any stores; one pointer
// parameter is what the cubin above declares, so the kernel reads and writes one allocation). `p` is in + first.
Outcome sass_run(bool fast, unsigned bytes, unsigned width_code, uint32_t stride, uint64_t first, uint32_t threads) {
  const Env env(fast);
  std::vector<Insn> code;
  code.push_back(s2r_tid(0));
  code.push_back(make(0x000fc60000000f00ull, 0x0000580000007a02ull | uint64_t{12} << 16));   // MOV R12, c[0x0][0x160]
  code.push_back(make(0x000fc60000000f00ull, 0x0000590000007a02ull | uint64_t{13} << 16));   // MOV R13, c[0x0][0x164]
  code.push_back(imad_wide_i(14, 0, stride, 12));   // R14:R15 = p + tid * stride
  code.push_back(imad_wide_i(4, 0, bytes, 12));     // R4:R5 = p + tid * bytes
  code.push_back(ldg(2, 14, width_code));           // R2 (and R3) = [R14.64]
  code.push_back(stg(4, 2, width_code));
  code.push_back(exit_());
  for (size_t i = 0; i < code.size(); ++i) {
    const sass::Instr ins = sass::decode(code[i].w, 16 * i, 86);
    if (ins.op == sass::Op::Unknown) throw vtest::Failure("word " + std::to_string(i) + " does not decode");
    if (i == 5 && sass::to_text(ins).find("LDG") != 0) throw vtest::Failure("the load reads as \"" + sass::to_text(ins) + "\", not an LDG");
  }
  const std::string cubin = make_cubin(code);
  World w;
  DeviceProfile prof = load_gpu("nvidia/a10");   // sm_86
  auto m = sass::load(reinterpret_cast<const uint8_t*>(cubin.data()), cubin.size(), w.mem, prof);
  exec::LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {threads, 1, 1};
  exec::LaunchStats st{};
  std::string error;
  try {
    st = sass::launch(*m, "k", cfg, {arg64(w.in + first)}, w.mem, prof);
  } catch (const Error& e) {
    error = e.what();
  }
  return w.outcome(st, error.empty() ? "" : error);
}

// PTX: thread t loads one `ty` at pin + t * stride (either direction) and stores it, widened to 64 bits, at pout + t * 8.
Outcome ptx_run(bool fast, const std::string& ty, int32_t stride, uint64_t first, uint32_t threads) {
  const Env env(fast);
  const bool wide = ty == "u64";
  const std::string ptx = ".version 8.3\n.target sm_90\n.address_size 64\n.visible .entry k(.param .u64 pin, .param .u64 pout)\n{\n"
                          " .reg .b32 %r<16>; .reg .b64 %rd<16>;\n"
                          " ld.param.u64 %rd1,[pin]; ld.param.u64 %rd4,[pout]; mov.u32 %r1,%tid.x;\n"
                          " mul.wide.s32 %rd2,%r1," + std::to_string(stride) + "; add.s64 %rd3,%rd1,%rd2;\n"
                          " mul.wide.u32 %rd5,%r1,8; add.u64 %rd6,%rd4,%rd5;\n" +
                          (wide ? std::string(" ld.global.u64 %rd7,[%rd3];\n") : " ld.global." + ty + " %r7,[%rd3]; cvt.s64.s32 %rd7,%r7;\n") +
                          " st.global.u64 [%rd6],%rd7;\n ret;\n}\n";
  auto m = ptx::parse(ptx);
  World w;
  DeviceProfile prof = load_gpu("nvidia/a10");
  exec::LaunchConfig cfg;
  cfg.block = {threads, 1, 1};
  exec::LaunchStats st{};
  std::string error;
  try {
    st = exec::launch(m.entries[0], cfg, {arg64(w.in + first), arg64(w.out)}, w.mem, prof);
  } catch (const Error& e) {
    error = e.what();
  }
  return w.outcome(st, error);
}

// The cases both kernels are run on: (first byte of lane 0 in `in`, stride in elements), for an element of `bytes`.
struct Case {
  uint64_t first;
  int32_t elems;
  const char* what;
};
std::vector<Case> cases(unsigned bytes) {
  const uint64_t b = bytes;
  return {
      {64 * b, 2, "every second element, inside a real chunk"},
      {8 * b, 3, "every third element"},
      {0, 100, "a column of a 100-wide array"},
      {kChunkSize - 10 * 2 * b, 2, "from a real chunk into a uniform one"},
      {2 * kChunkSize - 5 * 7 * b, 7, "from a uniform chunk into an untouched one"},
      {3 * kChunkSize - 31 * 4 * b, 4, "the last lane on the last element of an untouched chunk"},
      {3 * kChunkSize - 31 * 4 * b + 4 * b, 4, "the last lane on the first element of the next chunk"},
      {2 * kChunkSize + 16 * b, static_cast<int32_t>(kChunkSize / 2 / b), "half a chunk a lane: declined (the warp's lanes run off the allocation)"},
      {kIn - b - 31 * 2 * b, 2, "the last lane on the allocation's last element"},
      {kIn - b - 20 * 2 * b, 2, "the last eleven lanes past the allocation's end"},
      {kIn - b - 31 * 2 * b + b, 2, "only the last lane past the end"},
      {kChunkSize + 1, 2, "a misaligned base"},
  };
}
}  // namespace

VTEST(a_sass_kernel_loading_on_a_stride_is_the_same_with_the_fast_paths_and_lane_by_lane) {
  static const struct {
    unsigned bytes, code;
  } widths[] = {{1, 0}, {2, 2}, {4, 4}, {8, 5}};
  unsigned ran = 0, faulted = 0;
  for (const auto& wd : widths)
    for (const Case& c : cases(wd.bytes))
      for (uint32_t threads : {32u, 64u, 20u, 96u}) {   // a full warp, two, a warp with twelve lanes off, three
        if (c.elems < 0) continue;
        if (wd.bytes == 1 && (c.first & 1)) continue;   // (a byte has no misaligned address)
        const uint32_t stride = static_cast<uint32_t>(c.elems) * wd.bytes;
        const Outcome fast = sass_run(true, wd.bytes, wd.code, stride, c.first, threads);
        const Outcome slow = sass_run(false, wd.bytes, wd.code, stride, c.first, threads);
        const std::string d = differs(fast, slow);
        if (!d.empty())
          throw vtest::Failure("SASS, " + std::to_string(wd.bytes) + " bytes, " + c.what + ", " + std::to_string(threads) + " threads: " + d);
        ++ran;
        faulted += !fast.error.empty();
      }
  std::fprintf(stderr, "SASS: %u runs, %u of them stopped by an error\n", ran, faulted);
  VCHECK(ran >= 150);
  VCHECK(faulted >= 20 && faulted < ran / 2);
}

VTEST(a_ptx_kernel_loading_on_a_stride_is_the_same_with_the_fast_paths_and_lane_by_lane) {
  static const struct {
    const char* ty;
    unsigned bytes;
  } types[] = {{"u8", 1}, {"s8", 1}, {"u16", 2}, {"s16", 2}, {"u32", 4}, {"u64", 8}};
  unsigned ran = 0, faulted = 0;
  for (const auto& t : types)
    for (const Case& c : cases(t.bytes))
      for (int dir : {1, -1})
        for (uint32_t threads : {32u, 64u, 20u}) {
          if (t.bytes == 1 && (c.first & 1)) continue;
          // downwards: lane 0 where the last lane of the upward warp is, so the same elements are read in the other order
          const int32_t stride = dir * c.elems * static_cast<int32_t>(t.bytes);
          const uint64_t first = dir > 0 ? c.first : c.first + static_cast<uint64_t>(c.elems) * t.bytes * 31;
          const Outcome fast = ptx_run(true, t.ty, stride, first, threads);
          const Outcome slow = ptx_run(false, t.ty, stride, first, threads);
          const std::string d = differs(fast, slow);
          if (!d.empty())
            throw vtest::Failure(std::string("PTX, ld.global.") + t.ty + ", " + c.what + (dir < 0 ? ", downwards, " : ", ") + std::to_string(threads) + " threads: " + d);
          ++ran;
          faulted += !fast.error.empty();
        }
  std::fprintf(stderr, "PTX: %u runs, %u of them stopped by an error\n", ran, faulted);
  VCHECK(ran >= 300);
  VCHECK(faulted >= 40 && faulted < ran / 2);
}

// A fragment tile's loads (load_tile_rows: lane 4g + t loads the word at a0 + g * stride + 4 t) against load_batch of the same 32 addresses: taken exactly
// when all 8 rows lie in one real chunk that is wholly inside the allocation (and the base and pitch are multiples of 4), the same words in the same
// lanes, nothing written otherwise; and declined under an armed fault, a host mapping or a trial, as load_strided is.
VTEST(a_tile_load_gives_what_load_batch_gives_and_declines_what_it_cannot_take) {
  Rng rng{0x7113c0de};
  Fixture f(rng);
  MemoryManager& mm = f.mm;
  unsigned taken = 0, declined = 0;
  for (int it = 0; it < 200000; ++it) {
    uint64_t stride = 4 * (1 + rng.below(rng.below(2) ? 600 : kChunkSize / 4 / 6));
    if (it % 17 == 0) stride = 4 * rng.below(4);                         // 0, 4, 8, 12
    if (it % 23 == 0) stride += 1 + rng.below(3);                        // misaligned pitch
    if (it % 53 == 0) stride = kChunkSize + 4 * rng.below(8);            // as big as a chunk or more
    uint64_t off;
    switch (rng.below(4)) {
      case 0: off = rng.below(Fixture::kTotal / 4) * 4; break;
      case 1: off = (rng.below(Fixture::kChunks) * kChunkSize + kChunkSize - 4 * rng.below(5000)) % Fixture::kTotal / 4 * 4; break;   // rows run into the next chunk
      case 2: off = rng.below(Fixture::kChunks) * kChunkSize + 4 * rng.below(64); break;
      default: off = (Fixture::kTotal - 4 * (1 + rng.below(3000))) / 4 * 4; break;
    }
    if (it % 19 == 0) off += 1 + rng.below(3);                           // misaligned base
    if (it % 101 == 0) off = 0 - 4 * (1 + rng.below(3));                 // below the allocation
    const uint64_t a0 = f.p + off;
    // The definition: all 8 rows (16 bytes each) in one chunk, a real one, wholly inside the allocation.
    const uint64_t last = off + 7 * stride + 15;
    const uint64_t chunk = off / kChunkSize;
    const bool real = chunk == 0 || chunk == 3 || chunk == 6 || chunk == 7;
    const bool want = off < Fixture::kTotal && !((off | stride) & 3) && stride != 0 && stride < kChunkSize && last / kChunkSize == chunk && real &&
                      chunk != 7 /* the partial last chunk */;
    uint32_t out[33];
    std::fill(out, out + 33, 0xDEADBEEFu);
    const bool done = mm.load_tile_rows(a0, stride, out);
    if (done != want) throw vtest::Failure("stride " + std::to_string(stride) + " at offset " + std::to_string(off) + (done ? ": taken, must be declined" : ": declined, must be taken"));
    if (out[32] != 0xDEADBEEFu) throw vtest::Failure("wrote past the 32 words");
    if (!done) {
      for (unsigned l = 0; l < 32; ++l)
        if (out[l] != 0xDEADBEEFu) throw vtest::Failure("declined, and wrote lane " + std::to_string(l));
      ++declined;
      continue;
    }
    uint64_t addrs[32], batch[32];
    for (unsigned l = 0; l < 32; ++l) addrs[l] = a0 + (l / 4) * stride + 4 * (l % 4);
    if (!mm.load_batch(addrs, 32, 4, batch)) throw vtest::Failure("taken, and load_batch declines the same addresses");
    for (unsigned l = 0; l < 32; ++l)
      if (out[l] != static_cast<uint32_t>(batch[l]) || batch[l] != mm.load_scalar(addrs[l], 4)) throw vtest::Failure("lane " + std::to_string(l) + " differs from load_batch");
    ++taken;
  }
  VCHECK(taken > 15000);
  VCHECK(declined > 50000);
}

VTEST_MAIN
