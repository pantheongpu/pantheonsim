// The wavefront executor behind vgpu/amd_exec.hpp: runs the decoded
// instructions of a kernel, work-groups of wavefronts over scalar and vector
// registers, EXEC masking, LDS and the memory instructions, counters.
// CDNA and the RDNA targets share it where the ISAs agree.

#include "vgpu/amd_exec.hpp"
#include "vgpu/amd_image.hpp"

#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstring>
#include <algorithm>
#include <array>
#include <list>
#include <new>
#include <map>
#include <set>
#include <cstdlib>
#include <exception>
#include <system_error>
#include <thread>
#include <atomic>
#include <mutex>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>
#include <type_traits>

#include "vgpu/exec/host_fp.hpp"
#include "vgpu/amd_debug.hpp"
#include "vgpu/amd_decode_cache.hpp"
#include "vgpu/amd_gcn.hpp"
#include "card_scalar.hpp"
#include "vgpu/amd_hostcall.hpp"
#include "vgpu/amd_memtraffic.hpp"
#include "gcn_divide.hpp"
#include "vgpu/exec/amd_run_scan.hpp"
#include "vgpu/exec/lockstep.hpp"
#include "vgpu/error.hpp"
#include "vgpu/host_cores.hpp"
#include "vgpu/host_cpus.hpp"
#include "mfma_math.hpp"
#include "mfma_models.hpp"
#include "gcn_matrix_kernels.hpp"
#include "tile_buf.hpp"
#include "nan_order.hpp"
#include "rdna2_trans.hpp"
#include "transcendental.hpp"
#ifndef SPARSE_ORDER
#define SPARSE_ORDER 0   /* the sparse MFMA sum: which operand of the multiply and of the add a NaN takes the payload of */
#endif
#include "packed_math.hpp"
#include "gcn_pool.hpp"

#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif



// std::fmin and std::fmax of two floats, as libm's own functions (a signaling NaN is quieted and returned, a tie of the two zeros goes to
// the one libm picks). The compiler may expand them inline instead, into a sequence that answers those cases differently, and which it
// does moves with the code around the call; the sites that took the libm call in the build the recorded digests were taken from (the
// packed min and max on RDNA and gfx90a, v_maxmin_f32 and its kin) call it explicitly.
static float libm_fminf(float x, float y) {
  static float (*const volatile fn)(float, float) = ::fminf;
  return fn(x, y);
}
static float libm_fmaxf(float x, float y) {
  static float (*const volatile fn)(float, float) = ::fmaxf;
  return fn(x, y);
}

// (The packed minimum and maximum of RDNA and gfx90a, pk_fminf and pk_fmaxf, are in packed_math.hpp, with the whole-wave code that runs them.)

// A multiply or an add of doubles with the first operand named: where both are NaNs the x86 instruction keeps the first one's payload, and
// which operand the compiler makes the first is its choice, which moves with the code around (the recorded digests are of the choice the
// build they were taken from made: v_dot2_f32_f16 and v_dot2c_f32_f16 on gfx942 and gfx950, which flush denormals as the guides say).
#if defined(__x86_64__) || defined(__i386__)
static inline double first_mul(double first, double second) { __asm__("mulsd %1, %0" : "+x"(first) : "x"(second)); return first; }
static inline double first_add(double first, double second) { __asm__("addsd %1, %0" : "+x"(first) : "x"(second)); return first; }
#else
// The x86 instructions' NaN spelled out: the first operand's where it is one, else the second's, quieted; an invalid operation's is the negative one.
static inline double x86_nan(double first, double second, double r) {
  if (r == r) return r;
  const double n = first != first ? first : second != second ? second : std::bit_cast<double>(uint64_t{0xFFF8000000000000ull});
  return std::bit_cast<double>(std::bit_cast<uint64_t>(n) | 0x0008000000000000ull);
}
static inline double first_mul(double first, double second) { return x86_nan(first, second, first * second); }
static inline double first_add(double first, double second) { return x86_nan(first, second, first + second); }
#endif
// v_dot2_f32_f16 and v_dot2c_f32_f16 of gfx1030 and gfx1031: two products and a float, summed exactly and rounded once (packed_math.hpp,
// dot2_exact_sum_odd); where one of the three is an infinity or a NaN, the sum in double of the two products and then the addend.
static inline double rdna2_dot2_sum(double p0, double p1, double c) {
  if (std::isfinite(p0) && std::isfinite(p1) && std::isfinite(c)) return vgpu::amd::packed::dot2_exact_sum_odd(p0, p1, c);
  return first_add(first_add(p0, p1), c);
}
namespace vgpu::amd {
namespace {
// The matrix instructions the tile path did on this thread (a test reads it: matrix_tile_count).
thread_local uint64_t g_matrix_tiles = 0;

using gcn::Inst;
using gcn::Operand;
using gcn::OperandKind;

constexpr uint32_t kSgprs = 106;      // s0 through s101 and FLAT_SCRATCH (102, 103) on gfx9; s0 through s105 on RDNA
constexpr uint32_t kVgprs = 256;
constexpr uint32_t kLanes = 64;

// The GPU's real-time clock: a counter at a constant 100 MHz, which is what
// the runtime reports as the wall clock rate. Taken from the host's steady
// clock, so a kernel that waits on it for a stretch of time waits that long.
uint64_t realtime_ticks() {
  return static_cast<uint64_t>(
             std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                 .count()) /
         10;
}

// Where LDS sits in the one address space a flat access uses. The hardware
// puts it in an aperture the wave reads from src_shared_base; this model puts
// it below every device allocation (vgpu/memory.hpp starts those at
// 0x2000'0000'0000), so an address says for itself which memory it means.
constexpr uint64_t kSharedBase = 0x1000'0000'0000ull;
constexpr uint64_t kSharedSize = 1ull << 20;
// What a CDNA compute unit's LDS holds: no work-group has more.
constexpr uint64_t kLdsPerComputeUnit = 64 * 1024;
// The LDS a work-group may have: 64 KB on gfx942, 160 KB on gfx950 (CDNA4).
// Where the private segment buffer resource a gfx90a kernel is handed says
// its scratch is: not a device address, but the mark buffer accesses through
// it are recognised by, and sent to the work-items' private memory.
constexpr uint64_t kScratchResourceBase = 0xFFFF00000000ull;
// Where a work-group runs (Dispatch::Layout): its die, the engine on that
// die, the array in that engine, and the unit in that array.
struct Place {
  uint32_t die, engine, array, unit;
};
Place place_of(const Dispatch& d, uint64_t group) {
  const Dispatch::Layout& l = d.layout;
  const uint32_t dies = std::max(l.dies, 1u), engines = std::max(l.engines, 1u), arrays = std::max(l.arrays, 1u);
  const uint32_t u = static_cast<uint32_t>(group / dies % std::max(l.units, 1u));
  return {static_cast<uint32_t>(group % dies), u % engines, u / engines % arrays, u / (engines * arrays)};
}

uint64_t lds_limit(const Dispatch& d) {
  return d.object && d.object->gfx1250() ? 320 * 1024 : d.object && d.object->gfx950() ? 160 * 1024 : kLdsPerComputeUnit;
}
// And a work-item's private memory, which the wave reads the aperture of from
// src_private_base: an address in it is an offset into the work-item's own.
constexpr uint64_t kPrivateBase = 0x1800'0000'0000ull;
constexpr uint64_t kPrivateSize = 1ull << 32;

// An instruction's name, as the interpreter tells instructions apart: its
// text and a 64-bit FNV-1a hash of it, taken once per instruction (when it is
// decoded: Inst::name_hash). A literal written "v_add_f32_e32"_op has its hash
// taken by the compiler, so telling one instruction from another is an integer
// comparison rather than a string one, and the instruction ladders are
// switches on the hash (amd/tools/ladder-to-switch.py). The text is compared
// as well whenever the hashes agree, so a collision could never make one
// instruction run as another.
using gcn::name_hash;
struct OpLit {
  uint64_t hash;
  std::string_view text;
};
consteval OpLit operator""_op(const char* s, size_t n) { return {name_hash({s, n}), {s, n}}; }
class OpName {
 public:
  explicit OpName(const std::string& s) : s_(s), hash_(name_hash(s)) {}
  OpName(std::string_view s, uint64_t hash) : s_(s), hash_(hash) {}
  // The instruction's own name, with the hash its decoding took.
  explicit OpName(const Inst& in) : s_(in.name), hash_(in.flags & gcn::kInstFinal ? in.name_hash : name_hash(in.name)) {}
  bool operator==(const OpLit& l) const { return hash_ == l.hash && s_ == l.text; }
  bool operator!=(const OpLit& l) const { return !(*this == l); }
  uint64_t hash() const { return hash_; }
  std::string_view view() const { return s_; }
  operator std::string() const { return std::string(s_); }
  size_t size() const { return s_.size(); }
  size_t find(const char* t) const { return s_.find(t); }
  size_t rfind(const char* t, size_t at = std::string::npos) const { return s_.rfind(t, at); }
  size_t rfind(char c) const { return s_.rfind(c); }
  int compare(size_t at, size_t n, const char* t) const { return s_.compare(at, n, t); }
  std::string substr(size_t at, size_t n = std::string::npos) const { return std::string(s_.substr(at, n)); }
  friend std::ostream& operator<<(std::ostream& o, const OpName& n) { return o << n.s_; }

 private:
  std::string_view s_;
  uint64_t hash_;
};

// A copy of an instruction, made only where one is changed (VGPR indexing, the VGPR MSBs of gfx1250). Out of line, so that
// the code of Machine::step that runs for every instruction stays small enough for the compiler to inline its callees.
struct InstCopy {
  Inst* p = nullptr;
  InstCopy() = default;
  InstCopy(const InstCopy&) = delete;
  InstCopy& operator=(const InstCopy&) = delete;
  ~InstCopy() {
    if (p) release();
  }
  [[gnu::noinline]] void make(const Inst& in) { p = new Inst(in); }
  [[gnu::noinline]] void release() {
    delete p;
    p = nullptr;
  }
};

float as_float(uint32_t bits) {
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}
uint32_t as_bits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}
double as_double(uint64_t bits) {
  double d;
  std::memcpy(&d, &bits, 8);
  return d;
}
uint64_t as_bits(double d) {
  uint64_t b;
  std::memcpy(&b, &d, 8);
  return b;
}
_Float16 as_half(uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, 2);
  return h;
}
// A single's value rounded to a half now, not when something later stores it. GCC 12 on x86 does half
// arithmetic in single precision and may leave a result unrounded until it is stored, so what a program that
// looks at the result before the store (an infinity test, a clamp) sees depends on what the compiler inlined.
// The volatile read is what makes the rounding happen here.
inline _Float16 half_rounded(float f) {
  volatile _Float16 h = static_cast<_Float16>(f);
  return h;
}

uint16_t as_bits(_Float16 h) {
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

// floor, ceil and trunc as GCC expands them in line on x86-64 (SSE2 without roundss), which is how the vector
// instructions below were compiled until their code moved: a value of 2^23 (2^52 for a double) or more in
// magnitude, an infinity and a NaN come back as they are -- a signaling NaN stays signaling -- and anything
// else is libm's exact result. (libm quiets a signaling NaN; the scalar instructions s_floor_f32 and the rest
// still call it, and CMake keeps GCC from expanding those in line: -fno-fp-int-builtin-inexact.)
inline float floor_inline(float x) { return std::fabs(x) < 8388608.0f ? std::floor(x) : x; }
inline float ceil_inline(float x) { return std::fabs(x) < 8388608.0f ? std::ceil(x) : x; }
inline float trunc_inline(float x) { return std::fabs(x) < 8388608.0f ? std::trunc(x) : x; }
inline double floor_inline(double x) { return std::fabs(x) < 4503599627370496.0 ? std::floor(x) : x; }
inline double ceil_inline(double x) { return std::fabs(x) < 4503599627370496.0 ? std::ceil(x) : x; }
inline double trunc_inline(double x) { return std::fabs(x) < 4503599627370496.0 ? std::trunc(x) : x; }

// The kinds of float v_cmp_class asks about, one bit each, in the ISA's order.
template <typename T>
bool matches_class(T f, uint32_t mask) {
  const bool negative = std::signbit(f);
  uint32_t bit = 0;
  // A NaN is signaling where the top bit of its mantissa is clear (bit 0 of the mask), quiet where it is set (bit 1).
  const auto signaling = [&] {
    if constexpr (sizeof(T) == 4) return !(std::bit_cast<uint32_t>(f) & 0x400000u);
    else return !(std::bit_cast<uint64_t>(f) & (1ull << 51));
  };
  if (std::isnan(f)) bit = signaling() ? 1u << 0 : 1u << 1;
  else if (std::isinf(f)) bit = negative ? 1u << 2 : 1u << 9;
  else if (f == 0) bit = negative ? 1u << 5 : 1u << 6;
  else if (std::fpclassify(f) == FP_SUBNORMAL) bit = negative ? 1u << 4 : 1u << 7;
  else bit = negative ? 1u << 3 : 1u << 8;
  return (mask & bit) != 0;
}

// The same for a half, whose subnormals a float would hold as normal numbers.
bool matches_class_half(_Float16 h, uint32_t mask) {
  uint16_t bits;
  std::memcpy(&bits, &h, 2);
  const bool negative = bits >> 15, subnormal = (bits & 0x7C00) == 0 && (bits & 0x3FF) != 0;
  if ((bits & 0x7C00) == 0x7C00 && (bits & 0x3FF)) return (mask & ((bits & 0x200) ? 1u << 1 : 1u << 0)) != 0;   // a NaN: quiet if bit 9 is set
  if (!subnormal) return matches_class(static_cast<float>(h), mask);
  return (mask & (negative ? 1u << 4 : 1u << 7)) != 0;
}

// An allocator that keeps the last few blocks of one to four elements a thread freed, for the next request of that size: a work-group's
// node in the list of the groups a thread holds, and its vector of waves, are made and dropped for every work-group, and a launch of
// one small group spent a tenth of its time in malloc and free for them.
template <class T>
struct PooledAllocator {
  using value_type = T;
  PooledAllocator() = default;
  template <class U>
  PooledAllocator(const PooledAllocator<U>&) noexcept {}
  T* allocate(size_t n) {
    if (n >= 1 && n <= kSizes) {
      Free& f = lists().f[n - 1];
      if (f.count) return static_cast<T*>(f.item[--f.count]);
    }
    return static_cast<T*>(::operator new(n * sizeof(T)));
  }
  void deallocate(T* p, size_t n) noexcept {
    if (n >= 1 && n <= kSizes) {
      Lists& l = lists();
      Free& f = l.f[n - 1];
      if (l.alive && f.count < kKeep) {
        f.item[f.count++] = p;
        return;
      }
    }
    ::operator delete(p);
  }
  template <class U>
  bool operator==(const PooledAllocator<U>&) const noexcept {
    return true;
  }
  template <class U>
  bool operator!=(const PooledAllocator<U>&) const noexcept {
    return false;
  }

 private:
  static constexpr size_t kSizes = 4, kKeep = 4;
  struct Free {
    void* item[kKeep];
    size_t count = 0;
  };
  struct Lists {
    Free f[kSizes];
    bool alive = true;
    ~Lists() {
      alive = false;
      for (Free& x : f)
        for (size_t i = 0; i < x.count; ++i) ::operator delete(x.item[i]);
    }
  };
  static Lists& lists() {
    thread_local Lists l;
    return l;
  }
};

// The register files made new (allocated and zeroed whole) rather than taken from a thread's pool: amd::vgpr_files_made, for the test
// that holds the pool to the number of waves a thread keeps resident.
std::atomic<uint64_t> g_vgpr_files_made{0};

// One wavefront: its own scalar registers, VCC, EXEC and SCC, and 64 lanes of
// vector registers.
// A wave's vector registers: 256 of them to begin with, and more -- up to the 1024 a gfx1250 wave may be given -- once an
// instruction reaches past them (through s_set_vgpr_msb), which the file grows to meet. Indexed as a two-dimensional array.
struct VgprFile {
  // The rows are one block of memory, zeroed with a single memset, 64-byte aligned (see TileBuf: with the rows aligned and the matrix path's tiles left to the heap, v_mfma_f64 ran 23% slower and the lane-wise SIMD loads of a row no longer split a cache line otherwise): a vector of 256 value-initialised arrays is filled by
  // copying one 256-byte row 255 times, which takes about three times as long, and every wave of every work-group pays for it.
  // A file of the usual 256 rows goes back to a per-thread pool when its wave is gone, with the number of rows that may hold
  // something (`dirty`: all of them, unless the work-group ended normally and ~Group marked fewer), and the next wave
  // to take it clears only those: the kernel's registers are a few rows of 256, and a one-wave work-group otherwise spends
  // a quarter of its time zeroing the rest.
  struct Rows {
    using Row = std::array<uint32_t, kLanes>;
    Row* p = nullptr;
    size_t n = 0;
    size_t dirty = 0;   // the first `dirty` rows may be non-zero; the rest are zero
    Rows() = default;
    explicit Rows(size_t count) {
      if (count == kVgprs && pool_take(*this)) return;
      make_new(count);
    }
    // A fresh file: 64 KB allocated and zeroed whole, and counted (amd::vgpr_files_made). Out of line and cold: the path a wave takes
    // when the pool has a file stays what it was.
    [[gnu::noinline, gnu::cold]] void make_new(size_t count) {
      g_vgpr_files_made.fetch_add(1, std::memory_order_relaxed);
      resize(count);
      dirty = n;
    }
    Rows(const Rows& o) { *this = o; }
    Rows(Rows&& o) noexcept : p(o.p), n(o.n), dirty(o.dirty) { o.p = nullptr, o.n = o.dirty = 0; }
    Rows& operator=(const Rows& o) {
      if (this != &o) {
        Rows copy;
        copy.p = static_cast<Row*>(std::aligned_alloc(64, o.n * sizeof(Row) + 64));
        if (!copy.p) throw std::bad_alloc();
        copy.n = copy.dirty = o.n;
        if (o.n) std::memcpy(copy.p, o.p, o.n * sizeof(Row));
        *this = std::move(copy);
      }
      return *this;
    }
    Rows& operator=(Rows&& o) noexcept {
      std::swap(p, o.p);
      std::swap(n, o.n);
      std::swap(dirty, o.dirty);
      return *this;
    }
    ~Rows() {
      if (p && n == kVgprs && pool_give(*this)) return;
      std::free(p);
    }
    size_t size() const { return n; }
    Row* data() { return p; }
    const Row* data() const { return p; }
    Row* begin() { return p; }
    Row* end() { return p + n; }
    const Row* begin() const { return p; }
    const Row* end() const { return p + n; }
    Row& operator[](size_t i) { return p[i]; }
    const Row& operator[](size_t i) const { return p[i]; }
    // Grows to `count` rows, the new ones zero.
    void resize(size_t count) {
      if (count <= n) return;
      Row* q = static_cast<Row*>(std::aligned_alloc(64, count * sizeof(Row)));
      if (!q) throw std::bad_alloc();
      if (n) std::memcpy(q, p, n * sizeof(Row));
      std::memset(q + n, 0, (count - n) * sizeof(Row));
      std::free(p);
      p = q;
      n = dirty = count;
    }
    // Says that only the first `rows` rows may hold anything: the wave is done, and nothing it ran names a register past them.
    void release(size_t rows) { dirty = std::min(rows, n); }

   private:
    struct Pool {
      // 64 KB each. As many as the waves a host thread holds at once (run_groups' kMaxResidentWaves): the work-groups of a kernel
      // with a barrier are held several at a time and end close together, and with room for 32 files the pool overflowed at
      // each such burst and the groups admitted next took fresh files, zeroed whole -- 19% of the time of inq's
      // ground_state::initial_guess, 23% of systems::electrons (Round sp70). A thread that never holds that many never fills it.
      // (288: run_groups admits a group while fewer than 256 waves are resident, and a group is up to 32 waves.)
      static constexpr size_t kMax = 288;
      struct Block {
        Row* p;
        size_t dirty;
      };
      Block blocks[kMax];
      size_t count = 0;
      bool alive = true;
      ~Pool() {
        alive = false;
        for (size_t i = 0; i < count; ++i) std::free(blocks[i].p);
      }
    };
    static Pool& pool() {
      thread_local Pool pl;
      return pl;
    }
    static bool pool_take(Rows& r) {
      Pool& pl = pool();
      if (!pl.count) return false;
      const Pool::Block b = pl.blocks[--pl.count];
      std::memset(b.p, 0, b.dirty * sizeof(Row));
      r.p = b.p, r.n = r.dirty = kVgprs;
      return true;
    }
    static bool pool_give(Rows& r) {
      Pool& pl = pool();
      if (!pl.alive || pl.count == Pool::kMax) return false;
      pl.blocks[pl.count++] = {r.p, r.dirty};
      return true;
    }
  };
  Rows r;
  VgprFile() : r(kVgprs) {}
  std::array<uint32_t, kLanes>& operator[](size_t i) { return r[i]; }
  const std::array<uint32_t, kLanes>& operator[](size_t i) const { return r[i]; }
  void grow(size_t n) { r.resize(n); }
};

struct Wave {
  uint32_t sgpr[kSgprs] = {};
  // The trap handler's registers. RDNA4 gives a kernel its work-group's id in
  // two of them (TTMP9 x; TTMP7 y and z, a half each) rather than in scalar
  // registers after the user ones.
  uint32_t ttmp[16] = {};
  VgprFile vgpr;
  // gfx1250: the two high bits s_set_vgpr_msb puts on the numbers of the vector registers an instruction names --
  // sources 0 to 2 in bits 1:0, 3:2 and 5:4, the destination in 7:6.
  uint8_t vgpr_msb = 0;
  // The accumulation registers: a second bank a kernel keeps values in when
  // it has more of them than the vector registers hold.
  std::vector<std::array<uint32_t, kLanes>> agpr;
  uint64_t vcc = 0, exec = 0;
  uint32_t m0 = 0;   // a lane number, where an instruction takes one from it
  bool scc = false;
  uint64_t pc = 0;
  bool done = false;
  bool at_barrier = false;
  // gfx1250's named barriers: the one this wave has joined (0: none), whether it completed while the wave was not yet
  // waiting on it, and whether the wave is waiting on it now.
  uint8_t nb_joined = 0;
  bool nb_complete = false, nb_wait = false;
  // gfx1250 clusters: the wave's cluster (IB_STS2.CLUSTER_ID, 0 outside one) and its work-group's number in it, and the state of the
  // cluster barrier for it: waiting at it, or it completed before the wave waited.
  uint8_t cluster_id = 0, wg_in_cluster = 0;
  bool cl_wait = false, cl_complete = false;
  // How many global loads the wave has issued that no s_waitcnt has waited for yet (capped), and
  // whether it gave up its turn at such a wait (run_round). A load takes a card hundreds of cycles
  // and a barrier, an LDS read or a wave next to this one a few: the waves of a group that wait for
  // a load let the others on, so that a wave that read LDS after a barrier sees what it did before
  // the wave that went on to a load overwrote it.
  uint32_t loads_in_flight = 0;
  bool soft_yield = false;
  bool round_stopped = false;
  uint64_t round_steps = 0;
  // Armed at the start of each round (run_round): the wave's first plain store in it gives the group's other waves
  // their turn before it lands (see Machine::step). A wave that reads a word, thinks for a hundred instructions and
  // then overwrites it (rocSOLVER's potf2 does, thread 0 on the diagonal entry every iteration) is read by the
  // group's other waves a few cycles after the barrier on a card, never after the write; run to its next barrier
  // one wave at a time, wave 1 read what wave 0 had already overwritten.
  bool store_gate = true;
  // Instructions this wave has issued, for PC sampling (Dispatch::sampler);
  // counted only while a sampler is attached.
  uint64_t issued = 0;
  // At a GWS barrier (Machine::gws_barrier): counted there, and waiting for
  // the barrier's generation to move past this one.
  bool gws_waiting = false;
  uint64_t gws_generation = 0;
  uint32_t first_lane = 0;   // this wave's first work-item in the group
  uint64_t group = 0;        // its work-group, numbered x fastest, then y, then z
  // How many lanes: 64 on CDNA, 32 for an RDNA kernel built wave32. A
  // wave32 wave is a wave64 whose upper half is never switched on, so an
  // instruction over "every lane" needs only its EXEC.
  uint32_t lanes = kLanes;
  // The MODE hardware register, as a kernel reads and sets it: what its
  // descriptor asks for (Kernel::mode) to begin with. FloatMode applies it.
  uint32_t mode = 0xF0 | 1u << 8 | 1u << 9;
  // gfx12's SCHED_MODE (hardware register 26): whether the hardware checks
  // instruction dependencies or leaves them to the compiler ("expert" mode,
  // which hipBLASLt's kernels set). Instructions here run one at a time in
  // order either way, so it is kept only to be read back.
  uint32_t sched_mode = 0;
  // gfx10's FLAT_SCRATCH (hardware registers 20 and 21, low and high): where
  // the wave's private memory is, which a kernel's prologue sets before it
  // reaches the stack through flat addresses. Each lane's private memory is
  // found here without it, so it is kept only to be read back.
  uint32_t flat_scratch[2] = {0, 0};
  // VGPR indexing (s_set_gpr_idx_on): which operands are offset -- source
  // 0, 1, 2 and the destination, a bit each -- by M0's low byte. 0 is off.
  uint8_t gpr_idx = 0;
  // Whether indexing is on (MODE.gpr_idx_en: s_set_gpr_idx_on sets it, s_set_gpr_idx_off clears it), so that s_set_gpr_idx_mode,
  // which changes only the mask in M0[15:12], takes effect only while it is.
  bool gpr_idx_en = false;
  // VSKIP (s_setvskip): while set, vector instructions are not issued.
  bool vskip = false;
  // The tier's view of this wave (gcn::tier::Regs: pointers into the wave and its group), made once for a round of the wave rather than for
  // each instruction (run_round clears `ok`; so does anything that moves the vector register file); a copy of a wave starts without one.
  struct TierRegs {
    gcn::tier::Regs r;
    bool ok = false;
    TierRegs() = default;
    TierRegs(const TierRegs&) {}
    TierRegs& operator=(const TierRegs&) {
      ok = false;
      return *this;
    }
  } tier;
  // The instruction this wave ran last in its round (Machine::fetch_next follows its Inst::next to the one it runs now).
  const Inst* last = nullptr;
  // Blocks (VGPU_AMD_BLOCKS): the block this wave left before its end and the instruction of it the wave is to run next (Machine::run_block;
  // run_wave_blocks goes on from there when the program counter is that instruction's). The block is its decode cache's, which outlives the wave.
  const gcn::TierBlock* blk = nullptr;
  uint32_t blk_at = 0;
};

// The MODE register's round and denormal modes, applied to the host's own
// floating point for the one instruction that runs under them: the round
// mode through <cfenv>, and the denormal mode through the host's flush
// controls -- on x86 MXCSR's DAZ (inputs read as zero) and FTZ (results
// flushed), which match MODE's two bits exactly; on AArch64 FPCR.FZ, which
// does both at once, for the mode that flushes both. A float instruction
// takes MODE's single-precision fields, a double one the 16/64-bit fields.
// A half's denormals are a float's normal numbers, so the host cannot flush
// them this way: Machine::half_in and half_out do, for the instructions that
// read and write halves through the Machine's helpers.
//
// Every kernel PyTorch's and ROCm's libraries ship asks for round to nearest
// even with denormals kept, which the host already does; this costs nothing
// then, and only code built to flush (-fgpu-flush-denormals-to-zero), or that
// sets MODE itself, pays for it.
class FloatMode {
 public:
  static constexpr uint32_t kDefault = 0xF0;   // round to nearest even, denormals kept
  static bool is_default(uint32_t mode) { return (mode & 0xFF) == kDefault; }

  FloatMode(uint32_t mode, bool wide) {
    const uint32_t round = wide ? (mode >> 2) & 3 : mode & 3, denorm = wide ? (mode >> 6) & 3 : (mode >> 4) & 3;
    // MODE's round modes: to nearest even, toward +infinity, toward
    // -infinity, toward zero.
    static constexpr int kRound[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    saved_round_ = std::fegetround();
    if (round) std::fesetround(kRound[round]);
    // Denormal mode bit 0 keeps input denormals, bit 1 output ones.
#if defined(__x86_64__) || defined(__i386__)
    saved_csr_ = _mm_getcsr();
    _mm_setcsr((saved_csr_ & ~(1u << 6 | 1u << 15)) | ((denorm & 1) ? 0u : 1u << 6) | ((denorm & 2) ? 0u : 1u << 15));
#elif defined(__aarch64__)
    __asm__ volatile("mrs %0, fpcr" : "=r"(saved_fpcr_));
    const uint64_t fz = uint64_t{1} << 24;
    __asm__ volatile("msr fpcr, %0" ::"r"(denorm == 0 ? saved_fpcr_ | fz : saved_fpcr_ & ~fz));
#endif
  }
  ~FloatMode() {
#if defined(__x86_64__) || defined(__i386__)
    _mm_setcsr(saved_csr_);
#elif defined(__aarch64__)
    __asm__ volatile("msr fpcr, %0" ::"r"(saved_fpcr_));
#endif
    std::fesetround(saved_round_);
  }
  FloatMode(const FloatMode&) = delete;
  FloatMode& operator=(const FloatMode&) = delete;

 private:
  int saved_round_ = FE_TONEAREST;
#if defined(__x86_64__) || defined(__i386__)
  unsigned saved_csr_ = 0;
#elif defined(__aarch64__)
  uint64_t saved_fpcr_ = 0;
#endif
};

// The work-group the waves share: its LDS, and how many waves are still to
// reach the barrier.
struct Group {
  ~Group() {
    // A work-group whose waves all ended has run nothing but decoded instructions, and has written only the registers they name (and
    // v0 to v2, which set_up_group fills): its register files go back to the pool with just those rows marked, and the next wave
    // to take one clears no more. A group that did not finish (an error, a debugger stop) leaves them all marked.
    if (!cache || waves.empty()) return;
    for (const Wave& w : waves)
      if (!w.done) return;
    const size_t rows = std::max<size_t>(cache->vgpr_rows(), 3);
    for (Wave& w : waves) w.vgpr.r.release(rows);
  }
  Group() = default;
  Group(const Group&) = delete;
  Group& operator=(const Group&) = delete;
  Group(Group&&) = default;
  Group& operator=(Group&&) = default;
  std::vector<uint8_t> lds;
  // Each work-item's private memory, one block per lane of the group: what a
  // kernel spills into when it runs out of registers.
  std::vector<uint8_t> scratch;
  uint32_t scratch_per_lane = 0;
  std::vector<Wave, PooledAllocator<Wave>> waves;
  uint32_t id[3] = {};   // the work-group's id, for the debugger to say
  // gfx1250's barrier unit: each named barrier's member and signal counts (1 to 16), and how many waves have signalled
  // the work-group barrier in this round.
  uint32_t nb_members[17] = {}, nb_signaled[17] = {};
  uint32_t wg_signaled = 0;
  // The decode cache of the code the waves run, for the destructor above; null where the registers may hold anything (the debugger can
  // write them).
  const DecodeCache* cache = nullptr;
};

// The dispatches running at this moment, in the whole process. Each HSA queue has a thread of its own, so kernels on
// different streams or devices run side by side, and a dispatch with one work-group (or VGPU_THREADS=1) runs on one
// thread: it still shares device memory with the other dispatch. The unlocked read-modify-write of a lone thread is
// right only while no other dispatch is running (Machine::conc below).
std::atomic<int> g_dispatches_in_flight{0};
// The lone dispatch's atomic instruction in progress, if one is (Machine::LoneRmw): a dispatch that starts while another runs
// alone waits for it to be 0, so that it never makes an atomic on a word the lone one is between reading and writing (#610).
std::atomic<int> g_lone_rmw{0};

struct Machine {
  Machine(const Dispatch& dispatch, MemoryManager& memory, DecodeCache& cache)
      : d(dispatch), mem(memory), decoded(&cache), sampler(dispatch.sampler && dispatch.sampler->interval ? dispatch.sampler : nullptr),
        prev_rows_sink_(gcn::set_vgpr_rows_sink(cache.vgpr_rows_cell())) {}
  // (What the instructions this machine decodes can write is noted in its decode cache: gcn::decode does it, told where.)
  ~Machine() {
    gcn::set_vgpr_rows_sink(prev_rows_sink_);
    if (__builtin_expect(block_stats, 0)) flush_block_stats();
  }
  Machine(const Machine&) = delete;
  Machine& operator=(const Machine&) = delete;
  const Dispatch& d;
  MemoryManager& mem;
  DispatchStats stats;
  // Work-groups run on several host threads at once, and device memory is
  // shared between them (vgpu/memory.hpp makes each word's load and store
  // atomic). A read-modify-write is not, so across threads each takes one of
  // a set of locks striped by address. On one thread there is no need: a
  // wave's lanes take their turns in order, which is atomic already.
  bool concurrent = false;
  // Whether a read-modify-write has to be atomic against another thread: this dispatch uses several, or another dispatch is running.
  bool conc() const { return concurrent || rmw_conc_ || g_dispatches_in_flight.load(std::memory_order_relaxed) > 1; }
  // Held over an atomic instruction of device memory (#610). That conc() was false when the instruction began does not keep it so:
  // another dispatch can start between this one's unlocked read and its write, and the add of that one's that lands in between
  // was lost. So a lone dispatch says it is in an atomic instruction (g_lone_rmw) before it looks at the count, both in the single
  // order of sequentially consistent operations, and a dispatch that starts looks at g_lone_rmw after counting itself in
  // (execute): either this one sees two dispatches and takes the locked path, or the other waits for this instruction to end. Where
  // another dispatch was seen, the whole instruction is the locked path (rmw_conc_), even if the other ends half-way through it.
  struct LoneRmw {
    Machine& m;
    bool held = false, prev = false;
    LoneRmw(Machine& machine, bool atomic) : m(machine), prev(machine.rmw_conc_) {
      if (!atomic || m.concurrent || m.rmw_conc_) return;
      if (g_dispatches_in_flight.load(std::memory_order_relaxed) <= 1) {
        g_lone_rmw.fetch_add(1, std::memory_order_seq_cst);
        if (g_dispatches_in_flight.load(std::memory_order_seq_cst) <= 1) {
          held = true;
          return;
        }
        g_lone_rmw.fetch_sub(1, std::memory_order_release);
      }
      m.rmw_conc_ = true;
    }
    ~LoneRmw() {
      if (held) g_lone_rmw.fetch_sub(1, std::memory_order_release);
      m.rmw_conc_ = prev;
    }
    LoneRmw(const LoneRmw&) = delete;
    LoneRmw& operator=(const LoneRmw&) = delete;
  };
  // Whether the matrix instructions take the tile path (set_matrix_fast_path); read once, as the machine is made.
  bool matrix_fast = matrix_fast_path();
  // Whether gfx90a's binary16 and bfloat16 MFMA forms sum as the FTTN paper reports of an MI250X (cdna2_matrix_model; mfma_math.hpp): opt-in.
  const bool cdna2_seq = cdna2_matrix_model();
  bool cdna2_sum(char in, char in_b, char out) const {
    return cdna2_seq && out == 'f' && (in == 'h' || in == 'b') && (in_b == 0 || in_b == in) && target() == gcn::Target::Gfx90a;
  }
  // Whether the Khattak, Mikaitis and Graziani model of this target's matrix cores sums the form (khattak_matrix_model; mfma_models.hpp):
  // opt-in, and it takes precedence over the FTTN rule on gfx90a. The exception is what a card was measured on (#730): an MI300X's
  // (gfx942) and an MI350X's (gfx950) v_mfma_f32_16x16x16_f16 give the CDNA3 model's word on every recorded vector
  // (amd/tests/data/card/mi300x|mi350x/matrix; test_amd_cdna3_card_matrix), so that form (binary16 inputs, K = 16) uses the model by default
  // there. bfloat16 and the other shapes are unmeasured and keep the double sum unless VGPU_MFMA_MODEL=khattak asks.
  // VGPU_MFMA_MODEL=double turns the default off.
  const bool khattak_on = khattak_matrix_model();
  // gfx942's binary32 MFMA (v_mfma_f32_32x32x2_f32, k = 2, and v_mfma_f32_16x16x4_f32, k = 4: 660 of 660 finite recorded vectors each): one fused multiply-add after another in order of k, each rounded to binary32
  // (an MI300X, amd/tests/data/card/mi300x/matrix/forms; VGPU_MFMA_MODEL=double turns it off).
  bool f32_chain_for(char in, char out, uint32_t k) const {
    return cdna3_card_model() && in == 'f' && out == 'f' && ((target() == gcn::Target::Gfx942 || target() == gcn::Target::Gfx950) && (k == 1 || k == 2 || k == 4));
  }
  // (noinline: one compiled copy for the tile path and the reference path, so a NaN payload cannot depend on how the loop around it was vectorised)
  __attribute__((noinline)) static double f32_chain(const double* a, const double* b, size_t bstride, uint32_t k, double c) {
    float acc = static_cast<float>(c);
    // (nan_fma, not std::fma: which factor's NaN comes out of the library's call depends on the order the compiler passes them in, which
    // moves with the code around it; A's comes first in the recorded bits.)
    for (uint32_t t = 0; t < k; ++t) acc = nan_fma<0>(static_cast<float>(a[t]), static_cast<float>(b[t * bstride]), acc);
    return acc;
  }
  bool khattak_for(char in, char in_b, char out, khattak::Model& m, uint32_t k = 0) const {
    if (out != 'f') return false;
    // every binary16 shape of the ISA (k = 4, 8, 16; gfx950 also 32), 720 recorded vectors each on an MI300X and an MI350X (amd/tests/data/card/mi300x|mi350x/matrix/forms)
    const bool shape = k == 4 || k == 8 || k == 16 || (target() == gcn::Target::Gfx950 && k == 32);
    // gfx942's fp8 and bf8 forms (FNUZ codes, both operands the same format, k = 16 and 32): 720 of 720 recorded vectors each (amd/tests/data/card/mi300x/matrix/forms)
    const bool f8 = target() == gcn::Target::Gfx942 && (in == 'e' || in == 'g') && (in_b == 0 || in_b == 'e' || in_b == 'g') && (k == 16 || k == 32);   // (also the mixed fp8 x bf8 forms: 880 of 880 each, MI300X)
    // bfloat16 (every shape, k = 4, 8, 16 and gfx950's 32; MI300X and MI350X, 720 of 720 vectors each, with the two card rules of mfma_models.hpp: an infinity of the
    // sign of an overflowing product over the whole row, NaN for both signs, and +0 for a sum that underflows) and gfx942's xf32 (k = 4, 8; 720 of 720)
    const bool bf16 = in == 'b' && (in_b == 0 || in_b == 'b') && shape;
    const bool xf32 = target() == gcn::Target::Gfx942 && in == 'F' && (in_b == 0 || in_b == 'F') && (k == 4 || k == 8);
    const bool measured = cdna3_card_model() && ((in == 'h' && (in_b == 0 || in_b == 'h') && shape) || f8 || bf16 || xf32);
    switch (target()) {
      case gcn::Target::Gfx90a: if (!khattak_on) return false; m = khattak::Model::Cdna2; break;
      case gcn::Target::Gfx942: case gcn::Target::Gfx950:
        // gfx950's fp8 and bf8 forms (OCP codes, the mixed ones too; k = 16 and 32, and the 64 stored products of a sparse 16x16x128): every recorded word of an MI350X (#730)
        if (target() == gcn::Target::Gfx950 && (in == 'e' || in == 'g')) {
          if ((!khattak_on && !cdna3_card_model()) || !(k == 16 || k == 32 || k == 64)) return false;
          m = khattak::Model::Cdna3Ocp;
          break;
        }
        if (!khattak_on && !measured) return false;
        m = khattak::Model::Cdna3;
        break;
      default: return false;
    }
    return khattak::supports(m, in) && khattak::supports(m, in_b ? in_b : in);
  }
  // gfx950's sparse forms: the k / 2 products of A's stored values, in the order they are stored, summed as the dense form of that length
  // is (every form on an MI350X, 2026-12-24; docs/matrix-numerics.md). gfx942's have only sums that are exact on record, and keep the double sum.
  bool sparse_card_sum(char in, char in_b, char out, khattak::Model& m, uint32_t k) const {
    return target() == gcn::Target::Gfx950 && khattak_for(in, in_b, out, m, k / 2);
  }
  // Across threads, an atomic on an ordinary word of device memory is a compare-and-swap on the word, not a lock.
  const bool lock_free = atomics_lock_free(), runs_on = memory_runs();
  // The pre-decoded tier (gcn_tier.cpp) runs when it is on and nothing watches instructions one at a time (VGPU_TRACE_WAVE, the debugger).
  // (Not while PC sampling is attached: the tier would step past the instructions that are to be sampled.)
  // (Whether the debugger is on is fixed for the process, so step asks once, here, and not through a call on each instruction.)
  const bool debug_on = debug::active();
  bool rmw_conc_ = false;   // (LoneRmw: this atomic instruction takes the locked path whatever the count says now)
  // The counters a tier instruction adds one to by its unit (gcn::tier::Unit): kUnitNone's is a dummy.
  uint64_t unit_none = 0;
  uint64_t* const unit_slot[5] = {&unit_none, &stats.counts.valu, &stats.counts.salu, &stats.counts.branch, &stats.counts.lds};
  const bool tier_on = gcn::tier::enabled() && !tracing() && !debug_on && !(d.sampler && d.sampler->interval);
  // A vector load or store of device memory. ROCm runs CDNA with unaligned
  // access enabled (SH_MEM_CONFIG's unaligned mode), so a word may start at
  // any byte, and the compiler counts on it -- printf packs its string eight
  // bytes to a word from wherever the string starts. One that is aligned is a
  // single access; one that is not is its bytes. An atomic still has to be
  // aligned, as the hardware requires, and goes to memory directly.
  // Where an aligned word or pair starts inside an allocation and runs past
  // its end, how many of its bytes are the allocation's; 0 otherwise.
  // Compilers make an atomic on one or two bytes (a short, a half) as a
  // word-wide compare-and-swap on the aligned word that holds them, after a
  // word-wide load of it. A card, whose allocations are whole pages, takes
  // that; here the rest of the word reads as zero and is not written. Any
  // other access past the end is still refused.
  static uint32_t word_tail(const MemoryManager& m, uint64_t addr, uint32_t size) {
    if ((size != 4 && size != 8) || addr % size) return 0;
    uint64_t base = 0, bytes = 0;
    if (!m.find_allocation(addr, &base, &bytes)) return 0;
    const uint64_t left = base + bytes - addr;
    return left < size ? static_cast<uint32_t>(left) : 0;
  }
  uint64_t load(uint64_t addr, uint32_t size) const {
    MemoryManager& m = at(addr);
    if (addr % size == 0) {
      try {
        return m.load_scalar(addr, size);
      } catch (...) {
        const uint32_t valid = word_tail(m, addr, size);
        if (!valid) throw;
        uint64_t v = 0;   // byte by byte, each atomically, as every device access is
        for (uint32_t b = 0; b < valid; ++b) v |= m.load_scalar(addr + b, 1) << (8 * b);
        return v;
      }
    }
    uint64_t v = 0;
    for (uint32_t b = 0; b < size; ++b) v |= m.load_scalar(addr + b, 1) << (8 * b);
    return v;
  }
  void store(uint64_t addr, uint32_t size, uint64_t v) {
    MemoryManager& m = at(addr);
    if (addr % size == 0) return m.store_scalar(addr, size, v);
    for (uint32_t b = 0; b < size; ++b) m.store_scalar(addr + b, 1, (v >> (8 * b)) & 0xFF);
  }
  // Two to four words, as a wide load or store moves them: each aligned four
  // as one 16-byte access and each aligned pair as one 8-byte access, the way
  // the hardware moves them. Another kernel, on another host thread, reading
  // while this one writes sees each old or new, never half of each. RCCL's LL
  // protocol counts on it for eight bytes, a word of data and the flag that
  // says it has arrived; rocPRIM's decoupled look-back for sixteen, a tile's
  // flag and its 64-bit prefix. Moved in pieces, a reader could take the old
  // data with the new flag.
  static constexpr uint32_t kMaxWords = 16;
  // Four words at a 16-byte boundary as one access, where they are in one
  // device allocation; false, having done nothing, where they are not (the
  // pieces then say what is wrong).
  bool load_quad(uint64_t addr, uint32_t* out) const {
    uint64_t v[2];
    try {
      at(addr).load_quad(addr, v);
    } catch (const Error&) {
      return false;
    }
    std::memcpy(out, v, 16);
    return true;
  }
  bool store_quad(uint64_t addr, const uint32_t* words) {
    uint64_t v[2];
    std::memcpy(v, words, 16);
    try {
      at(addr).store_quad(addr, v);
    } catch (const Error&) {
      return false;
    }
    return true;
  }
  void load_words(uint64_t addr, uint32_t n, uint32_t* out) const {
    for (uint32_t k = 0; k < n;) {
      if (k + 3 < n && (addr + 4 * k) % 16 == 0 && load_quad(addr + 4 * k, out + k)) {
        k += 4;
      } else if (k + 1 < n && (addr + 4 * k) % 8 == 0) {
        const uint64_t v = load(addr + 4 * k, 8);
        out[k] = static_cast<uint32_t>(v), out[k + 1] = static_cast<uint32_t>(v >> 32);
        k += 2;
      } else {
        out[k] = static_cast<uint32_t>(load(addr + 4 * k, 4));
        k += 1;
      }
    }
  }
  void store_words(uint64_t addr, uint32_t n, const uint32_t* words) {
    for (uint32_t k = 0; k < n;) {
      if (k + 3 < n && (addr + 4 * k) % 16 == 0 && store_quad(addr + 4 * k, words + k)) {
        k += 4;
      } else if (k + 1 < n && (addr + 4 * k) % 8 == 0) {
        store(addr + 4 * k, 8, words[k] | uint64_t{words[k + 1]} << 32);
        k += 2;
      } else {
        store(addr + 4 * k, 4, words[k]);
        k += 1;
      }
    }
  }
  // The memory an address is in: the launching device's, or a peer's the
  // kernel was given access to -- each device's window is where its ordinal
  // puts it (vgpu/memory.hpp). An address in neither goes to the device's
  // own memory, which says what is wrong with it.
  MemoryManager& at(uint64_t addr) const {
    if (addr - mem.va_base() < kDeviceVaStride || d.peers.empty() || !is_device_va(addr)) return mem;
    const uint64_t window = (addr - kDeviceVaBase) / kDeviceVaStride;
    return window < d.peers.size() && d.peers[window] ? *d.peers[window] : mem;
  }
  std::unique_lock<std::mutex> atomic_guard(uint64_t addr) {
    return conc() ? std::unique_lock<std::mutex>(memory_atomic_lock(addr)) : std::unique_lock<std::mutex>();
  }
  // Each instruction decoded once, the first time any wave reaches it: every
  // wave of every launch of a module runs the same code, and decoding it again
  // each time cost more than running it. The cache is the module's, or the
  // dispatch's where the runtime keeps none.
  DecodeCache* decoded = nullptr;
  // The profiler sampling this dispatch's waves' program counters, or null.
  const PcSampler* sampler = nullptr;

  // PC sampling (Dispatch::sampler): the wave is about to issue the
  // instruction at `pc`. Sampled when the wave's count of instructions issued
  // is a multiple of the interval, from its first. Instructions, not time: the
  // simulator has no timing model (see PcSampler).
  void sample_pc(Wave& w, const Group& g, uint64_t pc) {
    const uint64_t n = w.issued++;
    if (n % sampler->interval) return;
    PcSample s;
    s.pc = pc;
    s.exec = w.lanes >= kLanes ? w.exec : w.exec & 0xFFFFFFFFull;
    std::copy(std::begin(g.id), std::end(g.id), s.group);
    s.wave_in_group = static_cast<uint32_t>(w.first_lane / w.lanes);
    const Place p = place_of(d, w.group);
    s.die = p.die, s.engine = p.engine, s.array = p.array, s.unit = p.unit;
    sampler->sample(sampler->user, s);
  }

  gcn::Target target() const { return gcn::target_of_mach(d.object->mach); }
  // An RDNA kernel built for 64-lane waves: its lane masks are register pairs.
  bool wave64() const { return gcn::is_rdna(target()) && d.kernel && !d.kernel->wave32; }
  const Inst& fetch(uint64_t pc) {
    const CodeObject& o = *d.object;
    const uint64_t at = pc - d.code_base - o.text_addr;
    const Inst* in = at % 4 == 0 && at < o.text.size()
                         ? decoded->get(at / 4, [&] { return gcn::decode(o.text, at, pc, target(), wave64()); })
                         : nullptr;
    if (!in) return *(scratch_inst = std::make_unique<const Inst>(gcn::decode(o.text, at, pc, target(), wave64())));
    return *in;
  }
  std::unique_ptr<const Inst> scratch_inst;   // one that is not where an instruction starts
  // The mask a VOP3b instruction writes to its scalar pair (a carry out, or
  // which lanes v_div_scale scaled), gathered lane by lane and written once
  // every lane has run: the pair may be one the instruction reads, and every
  // lane reads it as it was. A lane switched off leaves its bit zero.
  uint64_t sdst_bits = 0;

  // An error from the instruction at pc, saying which one: the kernel, how
  // far into it, and the instruction as the assembler writes it.
  Error at_instruction(const Error& e, uint64_t pc) {
    std::string name = d.kernel ? d.kernel->name : std::string("the kernel");
    if (name.size() > 60) name = name.substr(0, 57) + "...";
    std::string text;
    try {
      text = ": " + gcn::to_text(fetch(pc));
    } catch (const std::exception&) {
    }
    const uint64_t entry = d.code_base + (d.kernel ? d.kernel->entry : 0);
    // Code before the kernel's entry is a function it called (unoptimized code
    // calls the device library's helpers rather than inlining them), and a
    // distance back from the entry would wrap into nonsense.
    if (pc < entry)
      return Error::make(e.code(), e.message(), " (in a function ", name, " called, at +0x", std::hex,
                         pc - d.code_base, std::dec, " in the code object", text, ")");
    return Error::make(e.code(), e.message(), " (", name, " +0x", std::hex, pc - entry, std::dec, text, ")");
  }

  // ---- Register access ----------------------------------------------------

  uint32_t sgpr(const Wave& w, uint32_t i) const {
    if (i >= kSgprs) throw Error::make(Err::Internal, "scalar register ", i, " is past the file");
    return w.sgpr[i];
  }
  void set_sgpr(Wave& w, uint32_t i, uint32_t v) {
    if (i >= kSgprs) throw Error::make(Err::Internal, "scalar register ", i, " is past the file");
    w.sgpr[i] = v;
  }
  uint64_t sgpr64(const Wave& w, uint32_t i) const { return sgpr(w, i) | static_cast<uint64_t>(sgpr(w, i + 1)) << 32; }
  // Dword `i` of an SMEM instruction's data operand (SDATA). The field is seven bits and names any scalar destination, not only s0..s101:
  // LLVM writes `s_load_dwordx2 vcc, s[94:95], 0x0` when it is short of scalar registers (issue #579), and the destination's `index` is
  // 0 for VCC, so writing it as an SGPR put the loaded value in s0 and s1, which on gfx90a hold the private segment buffer.
  // Dword 0 of VCC is vcc_lo and dword 1 vcc_hi, the same for EXEC; M0 and the trap temporaries are one dword each.
  void put_sdata(Wave& w, const Operand& o, uint32_t i, uint32_t v) {
    if (o.kind == OperandKind::Sgpr) return set_sgpr(w, o.index + i, v);
    const auto lo_hi = [&](uint64_t& reg, bool high_only) {
      const bool high = high_only || i == 1;
      if (!high_only && i > 1) throw Error::make(Err::Unsupported, "a scalar load of ", i + 1, " dwords into a 64-bit special register");
      reg = high ? (reg & 0xFFFFFFFFull) | uint64_t{v} << 32 : (reg & ~0xFFFFFFFFull) | v;
    };
    switch (o.kind) {
      case OperandKind::Vcc: return lo_hi(w.vcc, false);
      case OperandKind::VccHi: return lo_hi(w.vcc, true);
      case OperandKind::Exec: return lo_hi(w.exec, false);
      case OperandKind::ExecLo: return i == 0 ? lo_hi(w.exec, false) : throw Error::make(Err::Unsupported, "a scalar load past exec_lo");
      case OperandKind::ExecHi: return lo_hi(w.exec, true);
      case OperandKind::M0:
        if (i == 0) { w.m0 = v; return; }
        break;
      case OperandKind::Ttmp:
        if (o.index + i < 16) { w.ttmp[o.index + i] = v; return; }
        break;
      case OperandKind::Null: return;
      default: break;
    }
    throw Error::make(Err::Unsupported, "a scalar load into a register this does not write");
  }
  uint32_t get_sdata(const Wave& w, const Operand& o, uint32_t i) const {
    if (o.kind == OperandKind::Sgpr) return sgpr(w, o.index + i);
    return static_cast<uint32_t>(scalar(w, o) >> (32 * i));
  }
  // A memory instruction's scalar base or offset: a scalar register, or one
  // of the special ones the same field can name (VCC most often, which a
  // kernel short of scalar registers keeps an address in).
  uint64_t scalar_field(const Wave& w, uint32_t field, bool wide) const {
    if (field == 106) return wide ? w.vcc : static_cast<uint32_t>(w.vcc);
    if (field == 107) return static_cast<uint32_t>(w.vcc >> 32);
    if (field == 124) return w.m0;
    if (field == 126) return wide ? w.exec : static_cast<uint32_t>(w.exec);
    if (field == 127) return static_cast<uint32_t>(w.exec >> 32);
    return wide ? sgpr64(w, field) : sgpr(w, field);
  }
  void set_sgpr64(Wave& w, uint32_t i, uint64_t v) {
    set_sgpr(w, i, static_cast<uint32_t>(v));
    set_sgpr(w, i + 1, static_cast<uint32_t>(v >> 32));
  }

  // A scalar operand's value: a register, a special register, or a constant.
  // gfx1250's flat addresses of scratch (private) memory: a base in the top bits (src_flat_scratch_base), the number of the
  // lane whose memory it is in bits 56:52, and the offset in that lane's memory below. A kernel makes a pointer from a
  // scratch offset by adding it to that base with its lane number shifted into place.
  uint64_t flat_scratch_base() const { return d.object && d.object->gfx1250() ? uint64_t{1} << 58 : kPrivateBase; }
  // Whether a flat address is in private memory, and whose and where: another target's is the private aperture, the
  // offset in the memory of the lane that used it.
  bool private_flat(uint32_t lane, uint64_t addr, uint32_t* owner, uint64_t* offset) const {
    if (d.object && d.object->gfx1250() && (addr >> 58) == 1) {
      *owner = static_cast<uint32_t>((addr >> 52) & 31);
      *offset = addr & ((uint64_t{1} << 52) - 1);
      return true;
    }
    if (addr >= kPrivateBase && addr < kPrivateBase + kPrivateSize) {
      *owner = lane;
      *offset = addr - kPrivateBase;
      return true;
    }
    return false;
  }
  uint64_t scalar(const Wave& w, const Operand& o) const {
    switch (o.kind) {
      case OperandKind::Sgpr: return o.width >= 2 ? sgpr64(w, o.index) : sgpr(w, o.index);
      case OperandKind::Vcc: return o.width >= 2 ? w.vcc : static_cast<uint32_t>(w.vcc);
      case OperandKind::Exec: return w.exec;
      case OperandKind::ExecLo: return static_cast<uint32_t>(w.exec);
      case OperandKind::ExecHi: return static_cast<uint32_t>(w.exec >> 32);
      case OperandKind::VccHi: return static_cast<uint32_t>(w.vcc >> 32);
      // An inline float constant is the number itself: a float's bits in a
      // 32-bit operand, a double's in a 64-bit one (s_mov_b64 s[6:7], 1.0 is
      // the double 1.0, not a float's bits with zeroes above them).
      case OperandKind::InlineFloat:
        return o.width >= 2 ? as_bits(o.fvalue) : as_bits(static_cast<float>(o.fvalue));
      // An aperture's base as a pair is the address; as one register, the
      // high half of it, which is what a kernel puts above an offset.
      case OperandKind::SharedBase: return o.width >= 2 ? kSharedBase : kSharedBase >> 32;
      case OperandKind::PrivateBase: return o.width >= 2 ? kPrivateBase : kPrivateBase >> 32;
      // gfx1250's base of the flat addresses of scratch: the private aperture, as 64 bits, or its low or high half.
      case OperandKind::FlatScratchLo: return o.width >= 2 ? flat_scratch_base() : flat_scratch_base() & 0xFFFFFFFFull;
      case OperandKind::FlatScratchHi: return flat_scratch_base() >> 32;
      case OperandKind::Inline:
      case OperandKind::Literal: return static_cast<uint64_t>(o.value);
      case OperandKind::M0: return w.m0;
      // RDNA's null register reads zero, and SCC reads as 0 or 1.
      case OperandKind::Null: return 0;
      case OperandKind::Scc: return w.scc ? 1 : 0;
      case OperandKind::Vccz: return w.vcc == 0 ? 1 : 0;
      case OperandKind::Execz: return w.exec == 0 ? 1 : 0;
      case OperandKind::Ttmp:
        if (o.index + o.width > 16) break;
        return o.width >= 2 ? w.ttmp[o.index] | static_cast<uint64_t>(w.ttmp[o.index + 1]) << 32 : w.ttmp[o.index];
      // gfx1250: SHARED_LIMIT = {shared_base[15:0], 48'h0000FFFFFFFF}, the top of the shared aperture (CDNA5 ISA); read as the base is, its
      // high dword or the 64 bits. (There is no private limit on this part.)
      case OperandKind::SharedLimit:
        if (target() == gcn::Target::Gfx1250 || target() == gcn::Target::Gfx942 || target() == gcn::Target::Gfx950)
          return o.width >= 2 ? (kSharedBase | 0xFFFFFFFFull) : kSharedBase >> 32;
        [[fallthrough]];
      case OperandKind::PrivateLimit:
        // (gfx9's private aperture is the same size: its base, and the 4 GB it covers.)
        if (o.kind == OperandKind::PrivateLimit && (target() == gcn::Target::Gfx942 || target() == gcn::Target::Gfx950))
          return o.width >= 2 ? (kPrivateBase | 0xFFFFFFFFull) : kPrivateBase >> 32;
        throw Error::make(Err::Unsupported, "reading ", operand_text(o), ", which this does not model");
      case OperandKind::Vgpr:
      case OperandKind::Agpr:
        // (A scalar instruction's source is an SGPR or a constant; the assembler lets a VGPR through, and the ISA says
        // nothing about what the hardware does with one.)
        throw Error::make(Err::Unsupported, "a vector register read as a scalar operand, which the ISA does not define");
      case OperandKind::None: break;
    }
    throw Error::make(Err::Internal, "a scalar operand this does not read");
  }
  void write_scalar(Wave& w, const Operand& o, uint64_t v) {
    switch (o.kind) {
      case OperandKind::Sgpr:
        if (o.width >= 2) set_sgpr64(w, o.index, v);
        else set_sgpr(w, o.index, static_cast<uint32_t>(v));
        return;
      // A 32-bit write to VCC is to its low half (vcc_lo), and leaves the
      // high half as it was.
      case OperandKind::Vcc: w.vcc = o.width >= 2 ? v : (w.vcc & ~0xFFFFFFFFull) | static_cast<uint32_t>(v); return;
      case OperandKind::VccHi: w.vcc = (w.vcc & 0xFFFFFFFFull) | (v << 32); return;
      case OperandKind::Exec: w.exec = v; return;
      case OperandKind::ExecLo: w.exec = (w.exec & ~0xFFFFFFFFull) | static_cast<uint32_t>(v); return;
      case OperandKind::ExecHi: w.exec = (w.exec & 0xFFFFFFFFull) | (v << 32); return;
      case OperandKind::M0: w.m0 = static_cast<uint32_t>(v); return;
      case OperandKind::Null: return;   // RDNA's null register: the write goes nowhere
      case OperandKind::Ttmp:
        if (o.index + o.width > 16) break;
        w.ttmp[o.index] = static_cast<uint32_t>(v);
        if (o.width >= 2) w.ttmp[o.index + 1] = static_cast<uint32_t>(v >> 32);
        return;
      default: break;
    }
    throw Error::make(Err::Internal, "a scalar destination this does not write");
  }

  // ---- Reading a lane of another lane's register ---------------------------
  //
  // Set while a cross-lane instruction runs: the operand whose lanes were
  // shuffled, and what each lane's copy of it came to.
  const Operand* dpp_operand = nullptr;
  const std::array<uint32_t, kLanes>* dpp_values = nullptr;

  // A source as one lane sees it: a vector register's lane, or the same
  // scalar value for every lane.
  uint32_t lane_src(const Wave& w, const Operand& o, uint32_t lane) const {
    if (&o == dpp_operand) return o.sel == 6 ? (*dpp_values)[lane] : selected((*dpp_values)[lane], o.sel, o.sext);   // (op_sel's half: below)
    if (o.kind == OperandKind::Vgpr) {
      const uint32_t v = w.vgpr[o.index][lane];
      return o.sel == 6 ? v : selected(v, o.sel, o.sext);
    }
    // A source that is the same in every lane, read once for the instruction (InvariantSources).
    if (inv_mask_) {
      const size_t k = (reinterpret_cast<uintptr_t>(&o) - reinterpret_cast<uintptr_t>(inv_ops_)) / sizeof(Operand);
      if (k < kInvMax && (inv_mask_ >> k & 1)) return inv_value_[k];
    }
    if (o.kind == OperandKind::Agpr)
      return o.index < w.agpr.size() ? w.agpr[o.index][lane] : 0;   // one never written holds nothing
    const uint32_t v = static_cast<uint32_t>(scalar(w, o));
    return o.sel == 6 ? v : selected(v, o.sel, o.sext);
  }
  // The sources of the instruction being run that are a scalar register, an inline constant or a literal: the same in
  // every lane and unchanged while the lanes run (an instruction's scalar results are written after them), so
  // lane_src reads each once, here, instead of once per lane. The value is what lane_src gives for lane 0 without it.
  static constexpr size_t kInvMax = 4;
  const Operand* inv_ops_ = nullptr;
  uint32_t inv_mask_ = 0;
  uint32_t inv_value_[kInvMax] = {};
  struct InvariantSources {
    Machine& m;
    const Operand* saved_ops;
    uint32_t saved_mask;
    uint32_t saved_value[kInvMax];
    InvariantSources(Machine& machine, const Wave& w, const Inst& in)
        : m(machine), saved_ops(machine.inv_ops_), saved_mask(machine.inv_mask_) {
      std::copy(std::begin(m.inv_value_), std::end(m.inv_value_), std::begin(saved_value));
      m.inv_mask_ = 0;
      m.inv_ops_ = in.src.data();
      uint32_t mask = 0;
      for (size_t k = 0; k < in.src.size() && k < kInvMax; ++k) {
        const Operand& o = in.src[k];
        const bool constant = o.kind == OperandKind::Inline || o.kind == OperandKind::InlineFloat || o.kind == OperandKind::Literal;
        const bool sgpr = o.kind == OperandKind::Sgpr && o.index + (o.width >= 2 ? 2u : 1u) <= kSgprs;
        if (&o == m.dpp_operand || !(constant || sgpr)) continue;
        m.inv_value_[k] = m.lane_src(w, o, 0);
        mask |= 1u << k;
      }
      m.inv_mask_ = mask;
    }
    ~InvariantSources() {
      m.inv_ops_ = saved_ops;
      m.inv_mask_ = saved_mask;
      std::copy(std::begin(saved_value), std::end(saved_value), std::begin(m.inv_value_));
    }
    InvariantSources(const InvariantSources&) = delete;
    InvariantSources& operator=(const InvariantSources&) = delete;
  };
  // The part of a register a sub-dword instruction reads: a byte or a half of
  // it, taken into 32 bits with its sign or without.
  static uint32_t selected(uint32_t v, uint8_t sel, bool sext) {
    if (sel <= 3) {
      const uint8_t byte = static_cast<uint8_t>(v >> (8 * sel));
      return sext ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(byte))) : byte;
    }
    if (sel <= 5) {
      const uint16_t half = static_cast<uint16_t>(sel == 4 ? v : v >> 16);
      return sext ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(half))) : half;
    }
    return v;
  }
  uint64_t lane_src64(const Wave& w, const Operand& o, uint32_t lane) const {
    if (o.kind == OperandKind::Vgpr)
      return w.vgpr[o.index][lane] | static_cast<uint64_t>(w.vgpr[o.index + 1][lane]) << 32;
    // An inline constant is the number itself, so in a 64-bit instruction it
    // is that number as a double, not a float's bits with something above them.
    if (o.kind == OperandKind::InlineFloat) return as_bits(o.fvalue);
    if (o.kind == OperandKind::Literal && o.literal_high) return static_cast<uint64_t>(o.value) << 32;
    return scalar(w, o);
  }
  // MODE's 16/64-bit denormal bits for a half: bit 6 keeps denormal inputs, bit 7 denormal results; where one is clear, a denormal half
  // becomes a zero of its sign (an RX 6800 with float_denorm_mode_16_64 0: v_pk_add_f16 of 0x0001 and 0 is 0, v_cvt_f32_f16 of 0x0080 is
  // 0). FloatMode cannot do this for a half (its denormals are a float's normal numbers), so the instructions that read a half through
  // lane_half, lane_half_f or packed_half and write one through write_half do, and the packed and mixed-precision ones.
  static uint16_t half_in(const Wave& w, uint16_t b) { return (w.mode & 0x40) || (b & 0x7C00) ? b : static_cast<uint16_t>(b & 0x8000); }
  static _Float16 half_out(const Wave& w, _Float16 h) {
    uint16_t b;
    std::memcpy(&b, &h, 2);
    if ((w.mode & 0x80) || (b & 0x7C00)) return h;
    b &= 0x8000;
    std::memcpy(&h, &b, 2);
    return h;
  }
  // A source read as a half: the low half of the register, or an inline
  // constant, which is the number itself rather than a float's bits.
  _Float16 lane_half(const Wave& w, const Operand& o, uint32_t lane) const {
    _Float16 h;
    if (o.kind == OperandKind::InlineFloat) {
      h = static_cast<_Float16>(o.fvalue);
    } else {
      const uint16_t bits = half_in(w, static_cast<uint16_t>(lane_src(w, o, lane)));
      std::memcpy(&h, &bits, 2);
    }
    if (o.abs) {   // the sign bit cleared (a -0 and a NaN too: "h < 0" is false for them)
      uint16_t hb;
      std::memcpy(&hb, &h, 2);
      hb &= 0x7FFF;
      std::memcpy(&h, &hb, 2);
    }
    return o.neg ? -h : h;
  }
  // The same source widened to a float (what `static_cast<float>(lane_half(...))` is), with the conversion done in
  // integers (packed_math.hpp's, which is the compiler's for every one of the 65536 halves) rather than by a call into libgcc.
  float lane_half_f(const Wave& w, const Operand& o, uint32_t lane) const {
    float f;
    if (o.kind == OperandKind::InlineFloat) f = static_cast<float>(static_cast<_Float16>(o.fvalue));
    else f = packed::half_to_float(half_in(w, static_cast<uint16_t>(lane_src(w, o, lane))));
    if (o.abs) f = std::fabs(f);   // the sign bit cleared (a -0 and a NaN too), as lane_half's
    return o.neg ? -f : f;
  }
  // A float narrowed to a half, rounded toward zero rather than to nearest:
  // the nearest half, stepped one toward zero where it landed further out
  // than the float was. A float past the largest half becomes the largest
  // half, not an infinity, since rounding toward zero never grows.
  static uint16_t half_toward_zero(float x) {
    const _Float16 nearest = static_cast<_Float16>(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &nearest, 2);
    if (std::isnan(x)) return bits;
    if (std::fabs(static_cast<double>(nearest)) > std::fabs(static_cast<double>(x))) --bits;   // sign and magnitude: one step toward zero
    return bits;
  }

  // The small floats. gfx942's 8-bit ones are the forms without infinities
  // or a negative zero ("FNUZ"): fp8 with four exponent bits (bias 8) and
  // three of mantissa, bf8 with five (bias 16) and two; 0x80 is the one NaN,
  // and 0x7f the largest value. gfx950's are the OCP formats every other
  // vendor has: E4M3 (bias 7, largest 448; S.1111.111 its NaN, no infinity)
  // and E5M2 (bias 15, IEEE-like: an all-ones exponent is infinity or NaN).
  // gfx950's matrix instructions also take 6- and 4-bit floats, all finite:
  // FP6 E2M3, BF6 E3M2 and FP4 E2M1. The rules are those of HIP's software
  // conversion (amd_hip_fp8.h), which is how AMD says the hardware rounds.
  struct F8 {
    int mant, bias;
    double max;
    enum Style { Fnuz, OcpE4M3, OcpE5M2, Finite } style;
    int bits;
  };
  static constexpr F8 kFp8{3, 8, 240.0, F8::Fnuz, 8}, kBf8{2, 16, 57344.0, F8::Fnuz, 8},
      kOcpFp8{3, 7, 448.0, F8::OcpE4M3, 8}, kOcpBf8{2, 15, 57344.0, F8::OcpE5M2, 8}, kFp6{3, 1, 7.5, F8::Finite, 6},
      kBf6{2, 3, 28.0, F8::Finite, 6}, kFp4{1, 1, 6.0, F8::Finite, 4};
  // The 8-bit formats the code's processor has.
  // gfx950 and RDNA4 use the OCP formats; gfx942's are FNUZ.
  bool ocp8() const { return d.object->gfx950() || gcn::is_gfx12(target()); }
  const F8& fp8() const { return ocp8() ? kOcpFp8 : kFp8; }
  const F8& bf8() const { return ocp8() ? kOcpBf8 : kBf8; }
  static float f8_to_float(uint32_t v, const F8& t) {
    const uint32_t sign_bit = 1u << (t.bits - 1);
    v &= (sign_bit << 1) - 1;
    const uint32_t mag = v & (sign_bit - 1);
    if (t.style == F8::Fnuz && v == sign_bit) return std::numeric_limits<float>::quiet_NaN();
    if (t.style == F8::OcpE4M3 && mag == 0x7F) return std::numeric_limits<float>::quiet_NaN();
    if (t.style == F8::OcpE5M2 && (mag >> 2) == 0x1F) {
      if (mag & 3) return std::numeric_limits<float>::quiet_NaN();
      return v & sign_bit ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    }
    const int e = static_cast<int>(mag) >> t.mant, m = static_cast<int>(mag) & ((1 << t.mant) - 1);
    const float x = e == 0 ? std::ldexp(static_cast<float>(m), 1 - t.bias - t.mant)
                           : std::ldexp(static_cast<float>((1 << t.mant) | m), e - t.bias - t.mant);
    return v & sign_bit ? -x : x;
  }
  // A float narrowed to one, rounded to nearest with ties to even -- or,
  // given random bits, stochastically: the bits the narrowing drops (the
  // float's 23 - mantissa lowest, counted where the small float's last
  // mantissa bit falls) have the random ones added before they are cut
  // off. A float past the largest value, before any rounding (so 241 is
  // past FNUZ fp8's 240), becomes the NaN (FNUZ, E4M3) or infinity (E5M2),
  // or with saturate the largest value. An infinity becomes the NaN, but
  // stays one in E5M2.
  // With `ovfl` (gfx1250's MODE.FP16_OVFL), the largest value stands in for every overflow and for an infinity, in both formats.
  // `card950`: the instruction is gfx942's or gfx950's v_cvt_pk_fp8_f32 / v_cvt_pk_bf8_f32 (an MI350X's words, amd/src/card_scalar.hpp: the overflow test comes after the rounding, a NaN is 0xff / 0xfe).
  static uint32_t float_to_f8(double x, const F8& t, bool saturate, const uint32_t* random, bool ovfl = false, bool card950 = false) {
    if (card950 && !random && (t.style == F8::OcpE4M3 || t.style == F8::OcpE5M2)) return card::f32_to_ocp8(x, t.style == F8::OcpE4M3, saturate, ovfl);
    if (card950 && !random && t.style == F8::Fnuz) return card::f32_to_fnuz8(x, t.mant == 3, saturate || ovfl);   // gfx942 (an MI300X's words)
    const uint32_t sign_bit = 1u << (t.bits - 1), sign = std::signbit(x) ? sign_bit : 0;
    const uint32_t top = sign_bit - 1;                                // the largest magnitude's code
    const uint32_t nan = t.style == F8::Fnuz ? sign_bit : sign | 0x7F;
    const uint32_t largest = t.style == F8::OcpE4M3 ? 0x7E : t.style == F8::OcpE5M2 ? 0x7B : top;
    if (t.style == F8::Finite && (std::isnan(x) || std::isinf(x))) return sign | largest;
    if (std::isnan(x)) return nan;
    if (std::isinf(x)) return ovfl ? sign | largest : t.style == F8::OcpE5M2 ? sign | 0x7C : nan;
    const double a = std::fabs(static_cast<double>(x));
    if (a > t.max) {
      if (saturate || ovfl || t.style == F8::Finite) return sign | largest;
      return t.style == F8::OcpE5M2 ? sign | 0x7C : nan;
    }
    const uint32_t zero = t.style == F8::Fnuz ? 0 : sign;   // OCP keeps a negative zero
    if (a == 0) return zero;
    const int emin = 1 - t.bias;
    const int e = std::max(std::ilogb(a), emin);
    const double step = std::ldexp(1.0, e - t.mant);   // between neighbouring values near a
    double n = a / step;                                 // exact: a whole number of steps and a fraction
    if (random) {
      const int drop = 23 - t.mant;
      const double scale = std::ldexp(1.0, drop);
      n = std::floor((std::floor(n * scale) + static_cast<double>(*random & ((1u << drop) - 1))) / scale);
    } else {
      n = std::nearbyint(n);
    }
    const double v = n * step;
    if (v == 0) return zero;
    if (v < std::ldexp(1.0, emin)) return sign | static_cast<uint32_t>(n);   // below the least normal
    const int ve = std::ilogb(v);
    const uint32_t m = static_cast<uint32_t>(std::ldexp(v, t.mant - ve)) - (1u << t.mant);
    return sign | static_cast<uint32_t>(ve + t.bias) << t.mant | m;
  }

  // A half result, which fills the low half of the register and zeroes the
  // high half, as every 16-bit instruction here does.
  void write_half(Wave& w, const Inst& in, uint32_t lane, _Float16 v) {
    if (in.arch == gcn::Target::Gfx1030 && v != v)
      v = std::bit_cast<_Float16>(static_cast<uint16_t>(rdna2_nan(w, in, lane, true, std::bit_cast<uint16_t>(v))));
    // FP16_OVFL: an infinity that no infinite operand explains is an overflow, and becomes the largest finite half.
    if (fp16_ovfl(w, in) && std::isinf(static_cast<float>(v)) && overflow_only_op(in.name)) {
      bool finite_in = true;
      const bool wide_src = in.name.find("cvt_f16_f32") != std::string::npos;
      for (size_t k = 0; k < in.src.size() && k < 3; ++k) {
        const Operand& o = in.src[k];
        if (o.kind == OperandKind::None) continue;
        const float f = wide_src ? lane_float(w, o, lane) : lane_half_f(w, o, lane);
        finite_in = finite_in && std::isfinite(f);
      }
      if (finite_in) v = std::signbit(static_cast<float>(v)) ? static_cast<_Float16>(-65504.0f) : static_cast<_Float16>(65504.0f);
    }
    v = half_out(w, v);
    // The output multiplier and the clamp apply to a half result as to a single one.
    if (in.omod || in.clamp) {
      float f = static_cast<float>(v);
      if (in.omod && !omod_ignored(w, in, 7)) {
        if (omod_rules(in) && f == 0) f = 0.0f;   // (-0 to +0)
        f *= in.omod == 1 ? 2.0f : in.omod == 2 ? 4.0f : 0.5f;
        if (omod_rules(in) && std::fabs(f) < 6.103515625e-05f) f = std::copysign(0.0f, f);   // (a half's least normal is 2^-14)
      }
      if (in.clamp) f = clamp01(f);
      v = static_cast<_Float16>(f);
    }
    uint16_t bits = 0;
    std::memcpy(&bits, &v, 2);
    write_lane(w, in.dst[0], lane, bits);
  }

  // A packed instruction's source k, for its low result (half 0) or its high
  // one: which part of the source is op_sel's bit or op_sel_hi's, and whether
  // it is negated neg_lo's or neg_hi's. A constant has no second part to
  // give: the compiler asks for its first one for both results, and a
  // program that asked for the other would get what this cannot say.
  uint32_t packed_word(const Wave& w, const Inst& in, uint32_t k, uint32_t top, uint32_t lane) const {
    const Operand& o = in.src[k];
    switch (o.kind) {
      case OperandKind::Vgpr:
      case OperandKind::Agpr: return word(const_cast<Wave&>(w), o, top, lane);
      case OperandKind::Inline:
      case OperandKind::InlineFloat:
      case OperandKind::Literal:
        if (top) {
          // The second part of a constant: a 64-bit operand's inline constant is a double or a sign-extended integer, and a literal
          // is padded (CDNA3 ISA 6.2.1.1), so what that half holds depends on the form, and this models none of them -- except
          // zero, whose every expansion is zero. LLVM writes `v_pk_add_f32 v[2:3], v[2:3], 0 neg_lo:[1,1] neg_hi:[1,1]` for a
          // float subtract of zero (op_sel_hi left at its default, the second half): the constant is zero in both halves.
          const bool zero = o.kind == OperandKind::InlineFloat ? o.fvalue == 0 : o.value == 0;
          if (o.kind != OperandKind::Literal && zero) return 0;
          throw Error::make(Err::Unsupported, in.name, " takes the second part of a constant, which this does not model");
        }
        // Each half of a packed float is a float: an inline float constant
        // is a float's bits here, though the operand is a register pair.
        if (o.kind == OperandKind::InlineFloat) return as_bits(static_cast<float>(o.fvalue));
        return static_cast<uint32_t>(scalar(w, o));
      default: return static_cast<uint32_t>(scalar(w, o) >> (32 * top));
    }
  }
  float packed_float(const Wave& w, const Inst& in, uint32_t k, uint32_t half, uint32_t lane) const {
    const uint32_t top = ((half ? in.op_sel_hi : in.op_sel) >> k) & 1;
    const float f = as_float(packed_word(w, in, k, top, lane));
    return ((half ? in.neg_hi : in.neg_lo) >> k) & 1 ? -f : f;
  }
  // Half `top` of a constant a packed 16-bit instruction reads. As LLVM
  // records the hardware doing it (AMDGPUBaseInfo, getInlineEncodingV216):
  // an integer constant is its sign-extended 32 bits, so its high half is
  // their top; a float constant is the half in the low 16 bits with zero
  // above. The compiler asks for a constant in both halves by pointing the
  // high result at the low half. A literal (RDNA's; gfx9's packed
  // instructions take none) is the whole pair: its top 16 bits are the high
  // half, as LLVM encodes a packed constant (3.0 in both halves is
  // 0x42004200).
  // A BFloat16 instruction's float constant is the 32-bit float, and the source's half is that float's: OPSEL (or, with none, the high
  // half) picks the upper 16 bits, the BF16 (CDNA5 ISA 7.7: "BF16 uses 32-bit float constants and then the BF16 operand selects the
  // upper 16 bits of the FP32 constant"), and the lower 16 bits are what a program that asked for them gets.
  static uint16_t constant_half(const Inst& in, const Operand& o, uint32_t top) {
    if (o.kind == OperandKind::InlineFloat && in.arch == gcn::Target::Gfx1250 && in.name.find("bf16") != std::string::npos)
      return static_cast<uint16_t>(as_bits(static_cast<float>(o.fvalue)) >> (16 * top));
    if (o.kind == OperandKind::InlineFloat) return top ? 0 : as_bits(static_cast<_Float16>(o.fvalue));
    return static_cast<uint16_t>(static_cast<uint32_t>(o.value) >> (16 * top));
  }
  // Source k's 16 bits for the low result (half 0) or the high one, as the
  // packed integer instructions read them.
  uint16_t packed_bits(const Wave& w, const Inst& in, uint32_t k, uint32_t half, uint32_t lane) const {
    const Operand& o = in.src[k];
    const uint32_t top = ((half ? in.op_sel_hi : in.op_sel) >> k) & 1;
    if (o.kind == OperandKind::Inline || o.kind == OperandKind::InlineFloat || o.kind == OperandKind::Literal)
      return constant_half(in, o, top);
    return static_cast<uint16_t>(lane_src(w, o, lane) >> (16 * top));
  }
  float packed_half(const Wave& w, const Inst& in, uint32_t k, uint32_t half, uint32_t lane) const {
    const Operand& o = in.src[k];
    const uint32_t top = ((half ? in.op_sel_hi : in.op_sel) >> k) & 1;
    uint16_t bits;
    if (o.kind == OperandKind::Inline || o.kind == OperandKind::InlineFloat || o.kind == OperandKind::Literal) {
      bits = constant_half(in, o, top);
    } else {
      bits = static_cast<uint16_t>(lane_src(w, o, lane) >> (16 * top));
    }
    const float f = static_cast<float>(as_half(half_in(w, bits)));
    return ((half ? in.neg_hi : in.neg_lo) >> k) & 1 ? -f : f;
  }

  // Source k of a packed instruction as the two halves it supplies (low result, high), for packed_math.hpp. False where
  // the source is not a vector register, a scalar register or a constant.
  bool packed_halves(const Wave& w, const Inst& in, uint32_t k, packed::HalfSource out[2]) const {
    const Operand& o = in.src[k];
    for (uint32_t half = 0; half < 2; ++half) {
      const uint32_t top = ((half ? in.op_sel_hi : in.op_sel) >> k) & 1;
      packed::HalfSource& h = out[half];
      h.flip = ((half ? in.neg_hi : in.neg_lo) >> k) & 1 ? 0x8000u : 0u;
      if (o.kind == OperandKind::Vgpr) {
        if (o.sel != 6 || o.index >= w.vgpr.r.size()) return false;
        h.row = w.vgpr[o.index].data();
        h.shift = static_cast<uint8_t>(16 * top);
      } else if (o.kind == OperandKind::Inline || o.kind == OperandKind::InlineFloat || o.kind == OperandKind::Literal) {
        h.imm = constant_half(in, o, top);
      } else if (o.kind == OperandKind::Sgpr) {
        h.imm = static_cast<uint16_t>(lane_src(w, o, 0) >> (16 * top));   // the same in every lane
      } else {
        return false;
      }
    }
    return true;
  }
  bool packed_plain(const Wave& w, const Inst& in) const {
    return in.arch != gcn::Target::Gfx1250 && FloatMode::is_default(w.mode) && !narrow_dst && !dpp_operand && !in.dst.empty() &&
           in.dst[0].kind == OperandKind::Vgpr && in.dst[0].index < w.vgpr.r.size();
  }
  // The packed 16-bit float instructions (v_pk_fma_f16, v_pk_add_f16, v_pk_mul_f16) for the whole wave at once
  // (packed_math.hpp). False where the instruction is not the plain case (a source that is not a vector register, a
  // scalar register or a constant, a MODE other than the default, gfx1250's overflow rule, a part-register
  // destination), with nothing written; the per-lane code then runs it.
  bool packed_f16_wave(Wave& w, const Inst& in, packed::Op kind) {
    if (in.arch == gcn::Target::Gfx1030 || !packed_plain(w, in)) return false;   // (gfx1030: the lane loop, for its NaNs, rdna2_pk_nan)
    packed::WaveArgs a;
    a.op = kind;
    a.clamp = in.clamp;
    a.guide = ieee_minmax(in);
    a.ieee = (w.mode >> 9) & 1;
    a.exec = w.exec;
    a.dst = w.vgpr[in.dst[0].index].data();
    const uint32_t n = kind == packed::Op::Fma ? 3 : 2;
    if (in.src.size() < n) return false;
    for (uint32_t k = 0; k < n; ++k)
      if (!packed_halves(w, in, k, a.src[k])) return false;
    packed::packed_f16_wave(a);
    return true;
  }
  // v_dot2_f32_f16 (VOP3P: two halves of two sources and a float addend) and v_dot2c_f32_f16 (VOP2: the addend is
  // the destination itself), the same way.
  bool dot2_f16_wave(Wave& w, const Inst& in, bool c_form, uint64_t* redo) {
    // (gfx942 and gfx950 flush the denormal halves and the denormal float of a dot product and its result, CDNA3 and CDNA4 guides, 6.4: the
    // lane loops do that, this does not.)
    if (is_guide_arch(in) || in.arch == gcn::Target::Gfx1030 || !packed_plain(w, in)) return false;   // (gfx1030: its addend, the lane loop's)
    packed::DotArgs d;
    d.c_form = c_form;
    d.exec = w.exec;
    d.dst = w.vgpr[in.dst[0].index].data();
    if (in.src.size() < (c_form ? 2u : 3u)) return false;
    if (c_form) {
      // src0 and src1 are whole registers (or constants): the low half and the high half, with no op_sel or neg.
      for (uint32_t k = 0; k < 2; ++k) {
        const Operand& o = in.src[k];
        for (uint32_t half = 0; half < 2; ++half) {
          packed::HalfSource& h = (k ? d.b : d.a)[half];
          if (o.kind == OperandKind::Vgpr) {
            if (o.sel != 6 || o.index >= w.vgpr.r.size()) return false;
            h.row = w.vgpr[o.index].data();
            h.shift = static_cast<uint8_t>(16 * half);
          } else if (o.kind == OperandKind::Inline || o.kind == OperandKind::InlineFloat || o.kind == OperandKind::Literal ||
                     o.kind == OperandKind::Sgpr) {
            h.imm = static_cast<uint16_t>(lane_src(w, o, 0) >> (16 * half));
          } else {
            return false;
          }
        }
      }
      d.crow = d.dst;
    } else {
      if (!packed_halves(w, in, 0, d.a) || !packed_halves(w, in, 1, d.b)) return false;
      const Operand& c = in.src[2];
      if (c.kind == OperandKind::Vgpr) {
        if (c.sel != 6 || c.index >= w.vgpr.r.size()) return false;
        d.crow = w.vgpr[c.index].data();
      } else if (c.kind == OperandKind::Inline || c.kind == OperandKind::InlineFloat || c.kind == OperandKind::Literal ||
                 c.kind == OperandKind::Sgpr) {
        d.cimm = lane_src(w, c, 0);
      } else {
        return false;
      }
      d.cand = c.abs ? 0x7FFFFFFFu : 0xFFFFFFFFu;
      d.cflip = (c.neg != (((in.neg_lo >> 2) & 1) != 0)) ? 0x80000000u : 0u;
    }
    *redo = packed::dot2_f16_wave(d);
    return true;
  }

  // A source read as a float, with the modifiers a VOP3 source carries: the
  // absolute value first, then the negation, as the ISA applies them.
  // A source's 32 bits with its modifiers applied as a float's are: the
  // absolute value clears the sign bit, the negation flips it. What an
  // instruction that moves bits rather than doing arithmetic (v_cndmask)
  // makes of them.
  uint32_t lane_bits(const Wave& w, const Operand& o, uint32_t lane) const {
    uint32_t v = lane_src(w, o, lane);
    if (o.abs) v &= 0x7FFFFFFFu;
    if (o.neg) v ^= 0x80000000u;
    return v;
  }
  float lane_float(const Wave& w, const Operand& o, uint32_t lane) const {
    float f = as_float(lane_src(w, o, lane));
    if (o.abs) f = std::fabs(f);
    return o.neg ? -f : f;
  }
  double lane_double(const Wave& w, const Operand& o, uint32_t lane) const {
    double d = as_double(lane_src64(w, o, lane));
    if (o.abs) d = std::fabs(d);
    return o.neg ? -d : d;
  }
  // A float held to [0, 1] as the clamp bit does: a NaN and a -0 both become +0.
  static float clamp01(float v) { return std::isnan(v) || v <= 0.0f ? 0.0f : v > 1.0f ? 1.0f : v; }
  static double clamp01(double v) { return std::isnan(v) || v <= 0.0 ? 0.0 : v > 1.0 ? 1.0 : v; }
  // The float dot products flush denormal inputs and outputs whatever MODE says: "V_DOT2 instructions operating on floating point data do
  // not support denormal and rounding modes. They flush input and output denorms" (CDNA3 and CDNA4 guides, 6.4). A flushed value keeps
  // its sign. (Rounding: the guide only says MODE's is not supported; the sum is rounded once, to nearest even, as before.)
  static double dot_flush_half(const Inst& in, double x) {
    return is_guide_arch(in) && x != 0 && std::fabs(x) < 6.103515625e-05 ? std::copysign(0.0, x) : x;   // (a half's least normal is 2^-14)
  }
  static double dot_flush_float(const Inst& in, double x) {   // x a float's value
    return is_guide_arch(in) && std::fpclassify(static_cast<float>(x)) == FP_SUBNORMAL ? std::copysign(0.0, x) : x;
  }
  static float dot_flush_out(const Inst& in, double sum) {
    const float f = static_cast<float>(sum);
    return is_guide_arch(in) && std::fpclassify(f) == FP_SUBNORMAL ? std::copysign(0.0f, f) : f;
  }
  // A float result, held to [0, 1] where the instruction asked for it.
  // CDNA2, CDNA3 and CDNA4 (guides, 6.5): "Output modifiers are not compatible with output denormals: if output denormals are enabled, then
  // output modifiers are ignored ... Output modifiers are ignored if the IEEE mode bit is set to 1." Applied, "-0 is flushed to +0" and a
  // result the multiplier makes denormal is flushed to zero, keeping its sign (an RX 6800: -2^-126 div:2 is -0; it ignores the output
  // modifier with IEEE mode or output denormals on, as the guides say; the RDNA3 guide, 7.2.3.1, has the same text). The rules of every target
  // with an IEEE mode bit (gfx9, gfx10, gfx11);
  // gfx12 and gfx1250 apply the multiplier as they did. `denorm_bit` is the FP_DENORM bit that allows output denormals for the type: 5 for
  // single precision, 7 for double and half.
  static bool omod_rules(const Inst& in) { return in.arch != gcn::Target::Gfx1200 && in.arch != gcn::Target::Gfx1250; }
  static bool omod_ignored(const Wave& w, const Inst& in, uint32_t denorm_bit) {
    return omod_rules(in) && (((w.mode >> 9) & 1) || ((w.mode >> denorm_bit) & 1));
  }
  // gfx1030's NaN (an RX 6800 and an RX 6700 XT, test_amd_gcn_nan and test_amd_gcn_nan2): where a float result of an instruction below
  // is a NaN, in any of its forms (e32, e64, SDWA, DPP, DPP8), it is the first NaN source in operand order, after the source's abs and neg
  // (v_sub negates its second source, v_subrev its first: their NaN comes out with the sign flipped), quieted with IEEE mode on and as it is
  // with IEEE mode off (a signalling NaN goes through); with no NaN source (inf - inf, 0 * inf, sqrt(-1), fract(inf), sin(inf)) it is the
  // negative default NaN, 0xfe00, 0xffc00000 or 0xfff8000000000000. Halves, singles and doubles alike.
  // Conversions carry the payload's top bits across (quieted where none is left). v_fma, v_fmac, v_fmamk and v_fmaak: a product of 0 and
  // an infinity is the default NaN even beside a NaN addend (v_fmamk's constant is its second factor, v_fmaak's its addend). The legacy
  // v_fma and v_fmac: a zero factor makes the product +0 whatever the other is, so only the addend's NaN counts. v_min and v_max with
  // IEEE mode on: a signalling NaN before a quiet one. v_div_fixup: S2, then S1; a NaN quotient (S0) where the pseudocode's last case
  // would keep it is an infinity of the result's sign. Returns the result's bits; out_bits is the result's width (16, 32 or 64).
  uint64_t rdna2_nan(const Wave& w, const Inst& in, uint32_t lane, uint32_t out_bits, uint64_t bits) const {
    std::string_view name = in.name;
    for (std::string_view suffix : {"_e32", "_e64", "_sdwa", "_dpp"})
      if (name.ends_with(suffix)) name.remove_suffix(suffix.size());
    static const std::set<std::string_view> kRule = {
        "v_add_f16", "v_sub_f16", "v_subrev_f16", "v_mul_f16", "v_max_f16", "v_min_f16", "v_fmac_f16", "v_fma_f16", "v_div_fixup_f16",
        "v_fract_f16", "v_floor_f16", "v_ceil_f16", "v_trunc_f16", "v_rndne_f16", "v_sqrt_f16", "v_rcp_f16", "v_rsq_f16", "v_log_f16",
        "v_exp_f16", "v_sin_f16", "v_cos_f16", "v_frexp_mant_f16", "v_ldexp_f16", "v_cvt_f16_f32", "v_cvt_f32_f16",
        "v_fmamk_f16", "v_fmaak_f16",
        "v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mul_legacy_f32", "v_max_f32", "v_min_f32", "v_fmac_f32", "v_fma_f32",
        "v_div_fixup_f32", "v_fract_f32", "v_floor_f32", "v_ceil_f32", "v_trunc_f32", "v_rndne_f32", "v_sqrt_f32", "v_rcp_f32",
        "v_rsq_f32", "v_log_f32", "v_exp_f32", "v_sin_f32", "v_cos_f32", "v_frexp_mant_f32", "v_ldexp_f32",
        "v_fmamk_f32", "v_fmaak_f32", "v_fma_dx9_zero_f32", "v_fmac_dx9_zero_f32",
        "v_add_f64", "v_mul_f64", "v_fma_f64", "v_max_f64", "v_min_f64", "v_div_fixup_f64", "v_ldexp_f64", "v_frexp_mant_f64",
        "v_fract_f64", "v_floor_f64", "v_ceil_f64", "v_trunc_f64", "v_rndne_f64", "v_sqrt_f64", "v_rcp_f64", "v_rsq_f64",
        "v_cvt_f32_f64", "v_cvt_f64_f32"};
    if (!kRule.count(name)) return bits;
    const bool ieee = (w.mode >> 9) & 1;
    // The sources' width: the result's, but for the conversions.
    const uint32_t in_bits = name == "v_cvt_f32_f16" ? 16 : name == "v_cvt_f16_f32" || name == "v_cvt_f64_f32" ? 32
                             : name == "v_cvt_f32_f64" ? 64 : out_bits;
    const auto mant_bits = [](uint32_t b) { return b == 16 ? 10u : b == 32 ? 23u : 52u; };
    const uint32_t im = mant_bits(in_bits), om = mant_bits(out_bits);
    const uint64_t sign = uint64_t{1} << (in_bits - 1), mag = sign - 1, inf = mag & ~((uint64_t{1} << im) - 1);
    const auto nan_of = [&](uint64_t v) { return (v & mag) > inf; };
    const auto signalling = [&](uint64_t v) { return nan_of(v) && !(v >> (im - 1) & 1); };
    // The float sources as the instruction sees them (v_fmac's addend is its destination; v_ldexp's second source is an integer).
    const bool fmac = name.starts_with("v_fmac");
    const size_t n = name.starts_with("v_ldexp") ? 1 : fmac ? 3 : std::min<size_t>(in.src.size(), 3);
    uint64_t s[3] = {0, 0, 0};
    for (size_t k = 0; k < n; ++k) {
      const Operand& o = fmac && k == 2 ? in.dst[0] : in.src[k];
      uint64_t v = in_bits == 64 ? lane_src64(w, o, lane) : lane_src(w, o, lane);
      if (in_bits == 16) v &= 0xFFFFu;
      if (o.abs) v &= ~sign;
      if (o.neg) v ^= sign;
      s[k] = v;
    }
    if (name.starts_with("v_sub_")) s[1] ^= sign;
    if (name.starts_with("v_subrev_")) s[0] ^= sign;
    const uint64_t out_sign = uint64_t{1} << (out_bits - 1), out_quiet = uint64_t{1} << (om - 1), out_mant = (uint64_t{1} << om) - 1;
    const uint64_t out_inf = (out_sign - 1) & ~out_mant;
    const auto pass = [&](uint64_t v) {   // a NaN source as the result: converted, then quieted where IEEE mode says
      const uint64_t m = v & ((uint64_t{1} << im) - 1);
      uint64_t r = (v & sign ? out_sign : 0) | out_inf | (om >= im ? m << (om - im) : m >> (im - om));
      if (ieee || om < im || !(r & out_mant)) r |= out_quiet;   // (a narrowing conversion quiets it whatever IEEE mode says)
      return r;
    };
    const uint64_t dflt = out_sign | out_inf | out_quiet;
    const auto zero = [&](uint64_t v) { return !(v & mag); };
    const auto infinite = [&](uint64_t v) { return (v & mag) == inf; };
    if (name.starts_with("v_div_fixup")) {
      if (nan_of(s[2])) return pass(s[2]);
      if (nan_of(s[1])) return pass(s[1]);
      if (nan_of(s[0]) && !zero(s[1]) && !zero(s[2]) && !infinite(s[1]) && !infinite(s[2]))
        return ((s[1] ^ s[2]) & sign ? out_sign : 0u) | out_inf;
      return dflt;
    }
    if (name.ends_with("_dx9_zero_f32")) {
      if (zero(s[0]) || zero(s[1])) return nan_of(s[2]) ? pass(s[2]) : dflt;
    } else if (name.starts_with("v_fma") && !nan_of(s[0]) && !nan_of(s[1]) &&
               ((zero(s[0]) && infinite(s[1])) || (infinite(s[0]) && zero(s[1])))) {
      return dflt;
    }
    if (ieee && (name.starts_with("v_max_") || name.starts_with("v_min_")))
      for (size_t k = 0; k < n; ++k)
        if (signalling(s[k])) return pass(s[k]);
    for (size_t k = 0; k < n; ++k)
      if (nan_of(s[k])) return pass(s[k]);
    return dflt;
  }
  // gfx1030's v_dot2_f32_f16 and v_dot2c_f32_f16 where the sum is a NaN (test_amd_gcn_nan2): the first NaN of the low halves' pair, the
  // high halves' pair and the addend (a.lo, b.lo, a.hi, b.hi, c), after neg, widened as v_cvt_f32_f16 widens it and quieted with IEEE
  // mode on; with none (0 * inf, inf - inf), the negative default NaN.
  uint32_t rdna2_dot2_nan(const Wave& w, const Inst& in, uint32_t lane, bool dot2c) const {
    const bool ieee = (w.mode >> 9) & 1;
    uint32_t h[4];
    for (uint32_t k = 0; k < 4; ++k) {
      const uint32_t src = k & 1, half = k >> 1;
      uint32_t v = dot2c ? lane_src(w, in.src[src], lane) >> (16 * half) & 0xFFFFu : packed_bits(w, in, src, half, lane);
      if (!dot2c && (((half ? in.neg_hi : in.neg_lo) >> src) & 1)) v ^= 0x8000u;
      h[k] = v;
    }
    for (uint32_t v : h)
      if ((v & 0x7FFFu) > 0x7C00u) return (v & 0x8000u) << 16 | 0x7F800000u | (v & 0x3FFu) << 13 | (ieee || !(v & 0x3FFu) ? 0x400000u : 0u);
    uint32_t c = dot2c ? w.vgpr[in.dst[0].index][lane] : lane_src(w, in.src[2], lane);
    if (!dot2c && ((in.neg_lo >> 2) & 1)) c ^= 0x80000000u;
    if ((c & 0x7FFFFFFFu) > 0x7F800000u) return ieee ? c | 0x400000u : c;
    return 0xFFC00000u;
  }
  // gfx1030's v_pk_add_f16, v_pk_mul_f16, v_pk_fma_f16, v_pk_min_f16 and v_pk_max_f16, a half whose result is a NaN (test_amd_gcn_nan2):
  // rdna2_nan's rule over that half's sources (op_sel, op_sel_hi and neg_lo or neg_hi applied).
  uint16_t rdna2_pk_nan(const Wave& w, const Inst& in, uint32_t lane, uint32_t half, bool fma, bool minmax) const {
    const bool ieee = (w.mode >> 9) & 1;
    const uint32_t n = fma ? 3 : 2;
    uint16_t s[3] = {0, 0, 0};
    for (uint32_t k = 0; k < n; ++k) {
      uint16_t v = half_in(w, packed_bits(w, in, k, half, lane));
      if (((half ? in.neg_hi : in.neg_lo) >> k) & 1) v ^= 0x8000u;
      s[k] = v;
    }
    const auto nan = [](uint16_t v) { return (v & 0x7FFFu) > 0x7C00u; };
    const auto pass = [&](uint16_t v) { return static_cast<uint16_t>(ieee || !(v & 0x3FFu) ? v | 0x200u : v); };
    if (fma && !nan(s[0]) && !nan(s[1]) &&
        ((!(s[0] & 0x7FFFu) && (s[1] & 0x7FFFu) == 0x7C00u) || ((s[0] & 0x7FFFu) == 0x7C00u && !(s[1] & 0x7FFFu))))
      return 0xFE00u;
    if (ieee && minmax)
      for (uint32_t k = 0; k < n; ++k)
        if (nan(s[k]) && !(s[k] & 0x200u)) return pass(s[k]);
    for (uint32_t k = 0; k < n; ++k)
      if (nan(s[k])) return pass(s[k]);
    return 0xFE00u;
  }
  uint32_t rdna2_nan(const Wave& w, const Inst& in, uint32_t lane, bool out16, uint32_t bits) const {
    return static_cast<uint32_t>(rdna2_nan(w, in, lane, out16 ? 16u : 32u, uint64_t{bits}));
  }
  // gfx1030's v_min3, v_max3 and v_med3 (f16, f32), as the RX 6800 gives them (test_amd_gcn_nan): the guides'
  // pseudocode (V_MED3: with a NaN source, V_MIN3) over the card's two-input min and max, which order -0 below +0 and, with IEEE mode on,
  // let a signalling NaN win, quieted, a quiet NaN lose to a number and two quiet NaNs give the first, quieted; with IEEE mode off a NaN
  // loses to a number and two NaNs give the first as it is. A denormal source where MODE flushes the type's input denormals is the zero of
  // its sign (test_amd_gcn_nan2: v_med3_f32(NaN, 2^-149ish, -denormal) is -0). Every lane but those with a denormal source that MODE
  // keeps (the instruction's own arithmetic, which matches the cards there); false, and that arithmetic, for those.
  bool rdna2_minmax3_nan(const Wave& w, const Inst& in, uint32_t lane, bool h, uint32_t* out) const {
    if (in.sdwa || in.dpp || in.dpp8) return false;
    const uint32_t sign = h ? 0x8000u : 0x80000000u, mag = sign - 1, inf = h ? 0x7C00u : 0x7F800000u, quiet = h ? 0x200u : 0x400000u;
    uint32_t s[3];
    bool denormal = false;
    for (int k = 0; k < 3; ++k) {
      const Operand& o = in.src[k];
      uint32_t v = lane_src(w, o, lane);
      if (h) v &= 0xFFFFu;
      if (o.abs) v &= ~sign;
      if (o.neg) v ^= sign;
      if ((v & mag) != 0 && (v & mag) < (h ? 0x400u : 0x800000u)) {
        if (w.mode & (h ? 0x40u : 0x10u)) denormal = true;
        else v &= sign;   // (flushed, keeping its sign)
      }
      s[k] = v;
    }
    if (denormal) return false;
    const bool ieee = (w.mode >> 9) & 1;
    const auto nan = [&](uint32_t v) { return (v & mag) > inf; };
    const auto value = [&](uint32_t v) { return h ? static_cast<double>(std::bit_cast<_Float16>(static_cast<uint16_t>(v))) : static_cast<double>(as_float(v)); };
    const auto below = [&](uint32_t a, uint32_t b) {   // a < b, -0 below +0
      const double x = value(a), y = value(b);
      return x == y ? (a & sign) && !(b & sign) : x < y;
    };
    const auto two = [&](uint32_t a, uint32_t b, bool is_min) {
      if (ieee && nan(a) && !(a & quiet)) return a | quiet;
      if (ieee && nan(b) && !(b & quiet)) return b | quiet;
      if (nan(a) && nan(b)) return ieee ? a | quiet : a;
      if (nan(a)) return b;
      if (nan(b)) return a;
      return is_min ? (below(b, a) ? b : a) : (below(a, b) ? b : a);
    };
    const bool is_max = in.name.starts_with("v_max3");
    if (in.name.starts_with("v_med3") && !nan(s[0]) && !nan(s[1]) && !nan(s[2])) {
      const uint32_t top = two(two(s[0], s[1], false), s[2], false);
      *out = top == s[0] ? two(s[1], s[2], false) : top == s[1] ? two(s[0], s[2], false) : two(s[0], s[1], false);
      return true;
    }
    *out = two(two(s[0], s[1], !is_max), s[2], !is_max);   // (v_med3 with a NaN: v_min3)
    return true;
  }
  void write_float(Wave& w, const Inst& in, uint32_t lane, float v) {
    if (in.arch == gcn::Target::Gfx1030 && v != v) v = as_float(rdna2_nan(w, in, lane, false, as_bits(v)));
    // The output multiplier, then the clamp, as the ISA orders them.
    if (in.omod && !omod_ignored(w, in, 5)) {
      if (omod_rules(in) && v == 0) v = 0.0f;
      v *= in.omod == 1 ? 2.0f : in.omod == 2 ? 4.0f : 0.5f;
      if (omod_rules(in) && std::fpclassify(v) == FP_SUBNORMAL) v = std::copysign(0.0f, v);
    }
    if (in.clamp) v = clamp01(v);
    write_lane(w, in.dst[0], lane, as_bits(v));
  }
  void write_double(Wave& w, const Inst& in, uint32_t lane, double v) {
    if (in.arch == gcn::Target::Gfx1030 && v != v) v = as_double(rdna2_nan(w, in, lane, 64u, as_bits(v)));
    if (in.omod && !omod_ignored(w, in, 7)) {
      if (omod_rules(in) && v == 0) v = 0.0;
      v *= in.omod == 1 ? 2.0 : in.omod == 2 ? 4.0 : 0.5;
      if (omod_rules(in) && std::fpclassify(v) == FP_SUBNORMAL) v = std::copysign(0.0, v);
    }
    if (in.clamp) v = clamp01(v);
    write_lane64(w, in.dst[0], lane, as_bits(v));
  }
  // An accumulation register is written the first time a kernel uses one, so
  // the bank grows to what the kernel actually asked for rather than always
  // being as large as it could be.
  static std::array<uint32_t, kLanes>& acc(Wave& w, uint32_t index) {
    if (index >= kVgprs)
      throw Error::make(Err::InvalidValue, "an accumulation register numbered ", index, " is past the ", kVgprs,
                        " a wave has");
    if (w.agpr.size() <= index) w.agpr.resize(index + 1);
    return w.agpr[index];
  }
  // Set while a sub-dword instruction runs, when it writes part of its
  // destination rather than all of it.
  const Operand* narrow_dst = nullptr;
  uint8_t narrow_dst_sel = 6;
  bool narrow_dst_preserve = false;
  bool narrow_dst_sext = false;

  void write_lane(Wave& w, const Operand& o, uint32_t lane, uint32_t v) {
    // Where the instruction named part of the destination, the result's low
    // bits go there and the rest of the register is zeroed, which is what
    // padding the unused part means.
    if (&o == narrow_dst) {
      const uint8_t sel = narrow_dst_sel;
      const uint32_t mask = sel <= 3 ? 0xFFu << (8 * sel) : sel == 4 ? 0xFFFFu : sel == 5 ? 0xFFFF0000u : ~0u;
      v = sel <= 3   ? (v & 0xFFu) << (8 * sel)
          : sel == 4 ? v & 0xFFFFu
          : sel == 5 ? (v & 0xFFFFu) << 16
                     : v;
      // Or the bits above the part take its sign (those below it stay zero),
      // or the rest of the register is kept, where the instruction says so.
      if (narrow_dst_sext && sel < 6) {
        const uint32_t top = mask & ~(mask >> 1);   // the part's highest bit
        if (v & top) v |= ~(mask | (top - 1));
      }
      if (narrow_dst_preserve) {
        const uint32_t was = o.kind == OperandKind::Agpr ? acc(w, o.index)[lane] : w.vgpr[o.index][lane];
        v = (was & ~mask) | (v & mask);
      }
    }
    if (o.kind == OperandKind::Agpr) acc(w, o.index)[lane] = v;
    else w.vgpr[o.index][lane] = v;
  }
  void write_lane64(Wave& w, const Operand& o, uint32_t lane, uint64_t v) {
    set_word(w, o, 0, lane, static_cast<uint32_t>(v));
    set_word(w, o, 1, lane, static_cast<uint32_t>(v >> 32));
  }
  // Register k of an operand that covers several, in whichever bank it names:
  // memory instructions move vector or accumulation registers alike.
  // The sum of the absolute differences of the four bytes of two words; the masked form (v_msad_u8) leaves out
  // the bytes where the second, the reference, is zero.
  static uint32_t sad_bytes(uint32_t a, uint32_t b, bool masked) {
    uint32_t sum = 0;
    for (uint32_t k = 0; k < 4; ++k) {
      const uint32_t x = a >> 8 * k & 0xFF, y = b >> 8 * k & 0xFF;
      if (masked && y == 0) continue;
      sum += x > y ? x - y : y - x;
    }
    return sum;
  }
  static uint32_t word(Wave& w, const Operand& o, uint32_t k, uint32_t lane) {
    return o.kind == OperandKind::Agpr ? acc(w, o.index + k)[lane] : w.vgpr[o.index + k][lane];
  }
  static uint32_t* row_of(Wave& w, const Operand& o, uint32_t k) {
    return o.kind == OperandKind::Agpr ? acc(w, o.index + k).data() : &w.vgpr[o.index + k][0];
  }
  // The rows of registers 0 .. n-1 of `o`, for a caller that holds them all at once. The accumulation registers are a vector that grows to the
  // highest one named (acc), so it is grown to the last of them first: taking row 0 and then row 1 of a[38:39] the wave had not used yet moved
  // the file, and row 0 pointed into the freed copy (a load of the pair left a38 as it was: issue #621).
  static void rows_of(Wave& w, const Operand& o, uint32_t n, uint32_t** rows) {
    if (o.kind == OperandKind::Agpr && n) acc(w, o.index + n - 1);
    for (uint32_t k = 0; k < n; ++k) rows[k] = row_of(w, o, k);
  }
  static void set_word(Wave& w, const Operand& o, uint32_t k, uint32_t lane, uint32_t v) {
    if (o.kind == OperandKind::Agpr) acc(w, o.index + k)[lane] = v;
    else w.vgpr[o.index + k][lane] = v;
  }

  // ---- The instructions ---------------------------------------------------

  // A half operand of a scalar float instruction: a register's low 16 bits,
  // or a constant's. An inline float constant is the half's own encoding
  // (2.0 is 0x4000), as the vector unit reads one for a 16-bit instruction,
  // not the float's bits, whose low half is zero.
  _Float16 scalar_half(Wave& w, const Operand& o) {
    if (o.kind == OperandKind::InlineFloat) return static_cast<_Float16>(o.fvalue);
    const uint16_t bits = static_cast<uint16_t>(scalar(w, o));
    _Float16 r;
    std::memcpy(&r, &bits, 2);
    return r;
  }

  // RDNA's scalar float instructions (gfx11.5 and gfx12): a float or a half
  // in a scalar register, IEEE arithmetic as the vector unit does it.
  // Returns whether `op` was one.
  bool scalar_float(Wave& w, const Inst& in, const OpName& op, uint64_t a, uint64_t b) {
    const float x = as_float(static_cast<uint32_t>(a)), y = as_float(static_cast<uint32_t>(b));
    const auto put = [&](float v) { write_scalar(w, in.dst[0], as_bits(v)); };
    const auto h = [](uint64_t v) {
      _Float16 r;
      const uint16_t bits = static_cast<uint16_t>(v);
      std::memcpy(&r, &bits, 2);
      return r;
    };
    const auto put_h = [&](_Float16 v) {
      uint16_t bits;
      std::memcpy(&bits, &v, 2);
      write_scalar(w, in.dst[0], bits);
    };
    // Source k of a half instruction (scalar_half: an inline float constant
    // is the half's own encoding).
    const auto hs = [&](size_t k) { return scalar_half(w, in.src[k]); };
    switch (op.hash()) {
  case "s_add_f32"_op.hash:
    if (!(op == "s_add_f32"_op)) goto L_ladder_23;
    {put(x + y);}
    break;
  case "s_sub_f32"_op.hash:
    if (!(op == "s_sub_f32"_op)) goto L_ladder_23;
    {put(x - y);}
    break;
  case "s_mul_f32"_op.hash:
    if (!(op == "s_mul_f32"_op)) goto L_ladder_23;
    {put(x * y);}
    break;
  case "s_min_num_f32"_op.hash: case "s_min_f32"_op.hash:
    if (!(op == "s_min_num_f32"_op || op == "s_min_f32"_op)) goto L_ladder_23;
    {put(hw_min(in, w.mode, x, y));}
    break;
  case "s_max_num_f32"_op.hash: case "s_max_f32"_op.hash:
    if (!(op == "s_max_num_f32"_op || op == "s_max_f32"_op)) goto L_ladder_23;
    {put(hw_max(in, w.mode, x, y));}
    break;
  case "s_fmac_f32"_op.hash:
    if (!(op == "s_fmac_f32"_op)) goto L_ladder_23;
    {put(host_fma(x, y, as_float(static_cast<uint32_t>(scalar(w, in.dst[0])))));}
    break;
  case "s_fmaak_f32"_op.hash:
    if (!(op == "s_fmaak_f32"_op)) goto L_ladder_23;
    {put(host_fma(x, y, as_float(static_cast<uint32_t>(scalar(w, in.src[2])))));}
    break;
  case "s_fmamk_f32"_op.hash:
    if (!(op == "s_fmamk_f32"_op)) goto L_ladder_23;
    {put(host_fma(x, y, as_float(static_cast<uint32_t>(scalar(w, in.src[2])))));}
    break;
  case "s_cvt_f32_i32"_op.hash:
    if (!(op == "s_cvt_f32_i32"_op)) goto L_ladder_23;
    {put(static_cast<float>(static_cast<int32_t>(a)));}
    break;
  case "s_cvt_f32_u32"_op.hash:
    if (!(op == "s_cvt_f32_u32"_op)) goto L_ladder_23;
    {put(static_cast<float>(static_cast<uint32_t>(a)));}
    break;
  case "s_cvt_i32_f32"_op.hash:
    if (!(op == "s_cvt_i32_f32"_op)) goto L_ladder_23;
    {write_scalar(w, in.dst[0], static_cast<uint32_t>(std::isnan(x) ? 0 : x <= -2147483648.0f ? INT32_MIN
                                                     : x >= 2147483648.0f ? INT32_MAX : static_cast<int32_t>(x)));}
    break;
  case "s_cvt_u32_f32"_op.hash:
    if (!(op == "s_cvt_u32_f32"_op)) goto L_ladder_23;
    {write_scalar(w, in.dst[0], std::isnan(x) || x <= 0 ? 0u : x >= 4294967296.0f ? 0xFFFFFFFFu : static_cast<uint32_t>(x));}
    break;
  case "s_cvt_f16_f32"_op.hash:
    if (!(op == "s_cvt_f16_f32"_op)) goto L_ladder_23;
    {put_h(static_cast<_Float16>(x));}
    break;
  case "s_cvt_f32_f16"_op.hash:
    if (!(op == "s_cvt_f32_f16"_op)) goto L_ladder_23;
    {put(static_cast<float>(hs(0)));}
    break;
  case "s_cvt_hi_f32_f16"_op.hash:
    if (!(op == "s_cvt_hi_f32_f16"_op)) goto L_ladder_23;
    {put(static_cast<float>(h(a >> 16)));}
    break;
  case "s_ceil_f32"_op.hash:
    if (!(op == "s_ceil_f32"_op)) goto L_ladder_23;
    {put(std::ceil(x));}
    break;
  case "s_floor_f32"_op.hash:
    if (!(op == "s_floor_f32"_op)) goto L_ladder_23;
    {put(std::floor(x));}
    break;
  case "s_trunc_f32"_op.hash:
    if (!(op == "s_trunc_f32"_op)) goto L_ladder_23;
    {put(std::trunc(x));}
    break;
  case "s_rndne_f32"_op.hash:
    if (!(op == "s_rndne_f32"_op)) goto L_ladder_23;
    {put(std::nearbyint(x));}
    break;
  case "s_add_f16"_op.hash:
    if (!(op == "s_add_f16"_op)) goto L_ladder_23;
    {put_h(hs(0) + hs(1));}
    break;
  case "s_sub_f16"_op.hash:
    if (!(op == "s_sub_f16"_op)) goto L_ladder_23;
    {put_h(hs(0) - hs(1));}
    break;
  case "s_mul_f16"_op.hash:
    if (!(op == "s_mul_f16"_op)) goto L_ladder_23;
    {put_h(hs(0) * hs(1));}
    break;
  case "s_fmac_f16"_op.hash:
    if (!(op == "s_fmac_f16"_op)) goto L_ladder_23;
    {put_h(static_cast<_Float16>(host_fma(static_cast<float>(hs(0)), static_cast<float>(hs(1)),
                                           static_cast<float>(h(scalar(w, in.dst[0]))))));}
    break;
  case "s_ceil_f16"_op.hash:
    if (!(op == "s_ceil_f16"_op)) goto L_ladder_23;
    {put_h(static_cast<_Float16>(std::ceil(static_cast<float>(hs(0)))));}
    break;
  case "s_floor_f16"_op.hash:
    if (!(op == "s_floor_f16"_op)) goto L_ladder_23;
    {put_h(static_cast<_Float16>(std::floor(static_cast<float>(hs(0)))));}
    break;
  case "s_trunc_f16"_op.hash:
    if (!(op == "s_trunc_f16"_op)) goto L_ladder_23;
    {put_h(static_cast<_Float16>(std::trunc(static_cast<float>(hs(0)))));}
    break;
  case "s_rndne_f16"_op.hash:
    if (!(op == "s_rndne_f16"_op)) goto L_ladder_23;
    {put_h(static_cast<_Float16>(std::nearbyint(static_cast<float>(hs(0)))));}
    break;
  case "s_minimum_f32"_op.hash: case "s_maximum_f32"_op.hash:
    if (!(op == "s_minimum_f32"_op || op == "s_maximum_f32"_op)) goto L_ladder_23;
    {write_scalar(w, in.dst[0], static_cast<uint32_t>(ieee_minmax(static_cast<uint32_t>(a), static_cast<uint32_t>(b), 8, 23, op == "s_maximum_f32"_op)));}
    break;
  case "s_minimum_f16"_op.hash: case "s_maximum_f16"_op.hash:
    if (!(op == "s_minimum_f16"_op || op == "s_maximum_f16"_op)) goto L_ladder_23;
    {
      const auto hb = [&](size_t k) { const _Float16 v = hs(k); uint16_t bits; std::memcpy(&bits, &v, 2); return uint64_t{bits}; };
      write_scalar(w, in.dst[0], static_cast<uint32_t>(ieee_minmax(hb(0), hb(1), 5, 10, op == "s_maximum_f16"_op)));
    }
    break;
  case "s_cvt_pk_rtz_f16_f32"_op.hash:
    if (!(op == "s_cvt_pk_rtz_f16_f32"_op)) goto L_ladder_23;
    {write_scalar(w, in.dst[0], uint32_t{half_toward_zero(x)} | uint32_t{half_toward_zero(y)} << 16);}
    break;
  case "s_min_num_f16"_op.hash:
    if (!(op == "s_min_num_f16"_op)) goto L_ladder_23;
    {put_h(static_cast<_Float16>(num_min(static_cast<float>(hs(0)), static_cast<float>(hs(1)))));}
    break;
  case "s_max_num_f16"_op.hash:
    if (!(op == "s_max_num_f16"_op)) goto L_ladder_23;
    {put_h(static_cast<_Float16>(num_max(static_cast<float>(hs(0)), static_cast<float>(hs(1)))));}
    break;
  default: L_ladder_23:
    {return false;}
    break;
}
    return true;
  }

  void scalar_alu(Wave& w, const Inst& in) {
    // A comparison against the instruction's own constant -- signed, or for
    // the unsigned forms without its sign: the register field names what is
    // compared, and only SCC is written. The SOPK opcode says which test.
    if (in.enc == gcn::Enc::Sopk && in.opcode >= 0x02 && in.opcode <= 0x0d) {
      // gfx9's decoder keeps the compared register as the destination field
      // it is encoded in; RDNA's lists it as the source it is.
      const uint32_t x = static_cast<uint32_t>(scalar(w, in.dst.empty() ? in.src.at(0) : in.dst[0]));
      const bool is_unsigned = in.opcode >= 0x08;
      const uint32_t k = is_unsigned ? static_cast<uint16_t>(in.simm) : static_cast<uint32_t>(static_cast<int32_t>(in.simm));
      const auto test = [&](auto a, auto b) {
        switch ((in.opcode - 0x02) % 6) {
          case 0: return a == b;
          case 1: return a != b;
          case 2: return a > b;
          case 3: return a >= b;
          case 4: return a < b;
          default: return a <= b;
        }
      };
      w.scc = is_unsigned ? test(x, k) : test(static_cast<int32_t>(x), static_cast<int32_t>(k));
      return;
    }
    const OpName op(in);
    const uint64_t a = in.src.empty() ? 0 : scalar(w, in.src[0]);
    const uint64_t b = in.src.size() > 1 ? scalar(w, in.src[1]) : 0;
    switch (op.hash()) {
  case "s_set_gpr_idx_idx"_op.hash:
    if (!(op == "s_set_gpr_idx_idx"_op)) goto L_ladder_24;
    {
      w.m0 = (w.m0 & ~0xFFu) | (static_cast<uint32_t>(a) & 0xFF);   // "M0[7:0] = S0.u32[7:0]" (CDNA3 and CDNA4 ISA, S_SET_GPR_IDX_IDX)
    }
    break;
  case "s_getpc_b64"_op.hash:
    if (!(op == "s_getpc_b64"_op)) goto L_ladder_24;
    {
      // The address of the instruction after this one, which is what the
      // hardware gives: the program counter has already moved on.
      write_scalar(w, in.dst[0], w.pc);
    }
    break;
  case "s_mov_b32"_op.hash: case "s_mov_b64"_op.hash:
    if (!(op == "s_mov_b32"_op || op == "s_mov_b64"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], a);
    }
    break;
  case "s_movrels_b32"_op.hash: case "s_movrels_b64"_op.hash: case "s_movreld_b32"_op.hash: case "s_movreld_b64"_op.hash:
    if (!(op == "s_movrels_b32"_op || op == "s_movrels_b64"_op || op == "s_movreld_b32"_op || op == "s_movreld_b64"_op)) goto L_ladder_24;
    {
      // CDNA3 guide, 12.3: "addr = SRC0.u32; // Raw value from instruction; addr += M0.u32[31:0]; D0 = SGPR[addr]" (movrels), and
      // "addr = DST.u32; addr += M0.u32[31:0]; SGPR[addr] = S0" (movreld): the register number moves on by M0. The 64-bit forms need
      // "the index in M0.u and the operand address ... even". The guide does not say what an address past the file does (or an operand
      // that is not a plain SGPR, whose raw value is not a register number): refused rather than guessed.
      const bool load = op == "s_movrels_b32"_op || op == "s_movrels_b64"_op, wide = op == "s_movrels_b64"_op || op == "s_movreld_b64"_op;
      const Operand& reg = load ? in.src[0] : in.dst[0];
      if (reg.kind != OperandKind::Sgpr)
        throw Error::make(Err::Unsupported, in.name, " with an operand that is not a scalar register, whose raw value the guide makes the base");
      const uint64_t addr = uint64_t{reg.index} + w.m0;
      if (addr + (wide ? 2 : 1) > 102)
        throw Error::make(Err::Unsupported, in.name, " reaching scalar register ", addr, ", past s101, which the guide does not define");
      if (wide && ((w.m0 | reg.index) & 1))
        throw Error::make(Err::Unsupported, in.name, " with an odd M0 or register number, which the guide says must be even");
      const uint32_t at = static_cast<uint32_t>(addr);
      if (load) {
        if (wide) write_scalar(w, in.dst[0], sgpr64(w, at));
        else write_scalar(w, in.dst[0], sgpr(w, at));
      } else {
        if (wide) set_sgpr64(w, at, a);
        else set_sgpr(w, at, static_cast<uint32_t>(a));
      }
    }
    break;
  case "s_movrelsd_2_b32"_op.hash:
    if (!(op == "s_movrelsd_2_b32"_op)) goto L_ladder_24;
    {
      // gfx1250 (CDNA5 ISA, S_MOVRELSD_2_B32): "addrs = SRC0.u32; addrd = DST.u32; addrs += M0.u32[9:0]; addrd += M0.u32[25:16]; SGPR[addrd].b32 =
      // SGPR[addrs].b32": each raw register number moves on by its own field of M0. As for the other relative moves, an operand that is not a
      // scalar register, or a number past s101, is refused: the document does not say what either means.
      if (in.src[0].kind != OperandKind::Sgpr || in.dst[0].kind != OperandKind::Sgpr)
        throw Error::make(Err::Unsupported, in.name, " with an operand that is not a scalar register, whose raw value the document makes the base");
      const uint64_t from = uint64_t{in.src[0].index} + (w.m0 & 0x3FFu), to = uint64_t{in.dst[0].index} + ((w.m0 >> 16) & 0x3FFu);
      if (from >= 102 || to >= 102)
        throw Error::make(Err::Unsupported, in.name, " reaching scalar register ", std::max(from, to), ", past s101, which the document does not define");
      set_sgpr(w, static_cast<uint32_t>(to), sgpr(w, static_cast<uint32_t>(from)));
    }
    break;
  case "s_movk_i32"_op.hash:
    if (!(op == "s_movk_i32"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], static_cast<uint64_t>(static_cast<int64_t>(in.simm)));
    }
    break;
  case "s_addk_i32"_op.hash:
    if (!(op == "s_addk_i32"_op)) goto L_ladder_24;
    {
      // The destination is also a source, the constant is signed, and SCC
      // says whether the signed sum overflowed.
      const int32_t x = static_cast<int32_t>(scalar(w, in.dst[0])), k = static_cast<int32_t>(in.simm);
      const int32_t sum = static_cast<int32_t>(static_cast<uint32_t>(x) + static_cast<uint32_t>(k));
      write_scalar(w, in.dst[0], static_cast<uint32_t>(sum));
      w.scc = ((x >= 0) == (k >= 0)) && ((sum >= 0) != (x >= 0));
    }
    break;
  case "s_mulk_i32"_op.hash:
    if (!(op == "s_mulk_i32"_op)) goto L_ladder_24;
    {
      // The destination is also a source: it is multiplied in place.
      write_scalar(w, in.dst[0], static_cast<uint32_t>(scalar(w, in.dst[0]) * static_cast<uint32_t>(in.simm)));
    }
    break;
  case "s_add_u32"_op.hash:
    if (!(op == "s_add_u32"_op)) goto L_ladder_24;
    {
      const uint64_t sum = static_cast<uint32_t>(a) + static_cast<uint64_t>(static_cast<uint32_t>(b));
      write_scalar(w, in.dst[0], static_cast<uint32_t>(sum));
      w.scc = sum >> 32;                           // the carry out
    }
    break;
  case "s_sub_u32"_op.hash: case "s_subb_u32"_op.hash:
    if (!(op == "s_sub_u32"_op || op == "s_subb_u32"_op)) goto L_ladder_24;
    {
      // A borrow is SCC, both out of the subtraction and, for the second,
      // into it: the low half of a 64-bit subtract, then the high half.
      const uint64_t take = static_cast<uint64_t>(static_cast<uint32_t>(b)) + (op == "s_subb_u32"_op ? w.scc : 0);
      write_scalar(w, in.dst[0], static_cast<uint32_t>(static_cast<uint32_t>(a) - take));
      w.scc = static_cast<uint32_t>(a) < take;
    }
    break;
  case "s_lshl_b32"_op.hash:
    if (!(op == "s_lshl_b32"_op)) goto L_ladder_24;
    {
      const uint32_t r = static_cast<uint32_t>(a) << (b & 31);
      write_scalar(w, in.dst[0], r);
      w.scc = r != 0;
    }
    break;
  case "s_lshr_b64"_op.hash:
    if (!(op == "s_lshr_b64"_op)) goto L_ladder_24;
    {
      const uint64_t r = a >> (b & 63);
      write_scalar(w, in.dst[0], r);
      w.scc = r != 0;
    }
    break;
  case "s_orn2_b64"_op.hash:
    if (!(op == "s_orn2_b64"_op)) goto L_ladder_24;
    {
      const uint64_t r = a | ~b;
      write_scalar(w, in.dst[0], r);
      w.scc = r != 0;
    }
    break;
  case "s_orn2_b32"_op.hash: case "s_nand_b32"_op.hash: case "s_nor_b32"_op.hash: case "s_xnor_b32"_op.hash:
    if (!(op == "s_orn2_b32"_op || op == "s_nand_b32"_op || op == "s_nor_b32"_op || op == "s_xnor_b32"_op)) goto L_ladder_24;
    {
      // The rest of the bitwise family: or with the second inverted, and the
      // inverses of and, or and xor. SCC says whether any bit is set.
      const uint32_t x = static_cast<uint32_t>(a), y = static_cast<uint32_t>(b);
      const uint32_t r = op == "s_orn2_b32"_op  ? x | ~y
                         : op == "s_nand_b32"_op ? ~(x & y)
                         : op == "s_nor_b32"_op  ? ~(x | y)
                                                 : ~(x ^ y);
      write_scalar(w, in.dst[0], r);
      w.scc = r != 0;
    }
    break;
  case "s_nand_b64"_op.hash: case "s_nor_b64"_op.hash: case "s_xnor_b64"_op.hash:
    if (!(op == "s_nand_b64"_op || op == "s_nor_b64"_op || op == "s_xnor_b64"_op)) goto L_ladder_24;
    {
      const uint64_t r = op == "s_nand_b64"_op ? ~(a & b) : op == "s_nor_b64"_op ? ~(a | b) : ~(a ^ b);
      write_scalar(w, in.dst[0], r);
      w.scc = r != 0;
    }
    break;
  case "s_bfm_b64"_op.hash:
    if (!(op == "s_bfm_b64"_op)) goto L_ladder_24;
    {
      // A mask of the first source's low six bits' worth of ones, shifted up
      // by the second's. SCC is left alone.
      const uint32_t width = static_cast<uint32_t>(a) & 63, shift = static_cast<uint32_t>(b) & 63;
      write_scalar(w, in.dst[0], ((uint64_t{1} << width) - 1) << shift);
    }
    break;
  case "s_bfe_u64"_op.hash:
    if (!(op == "s_bfe_u64"_op)) goto L_ladder_24;
    {
      // A field of the 64-bit first source: the second source's low six bits
      // say where it starts, bits 16 to 22 how wide it is.
      const uint32_t start = static_cast<uint32_t>(b) & 63, width = (static_cast<uint32_t>(b) >> 16) & 0x7F;
      const uint64_t shifted = a >> start;
      const uint64_t r = width == 0 ? 0 : width >= 64 ? shifted : shifted & ((uint64_t{1} << width) - 1);
      write_scalar(w, in.dst[0], r);
      w.scc = r != 0;
    }
    break;
  case "s_absdiff_i32"_op.hash:
    if (!(op == "s_absdiff_i32"_op)) goto L_ladder_24;
    {
      // gfx1250's (CDNA5 ISA): 32-bit arithmetic, so the difference wraps, as does its negation. The older instruction is
      // worked out in 64 bits here, which its tests keep.
      const uint32_t d = static_cast<uint32_t>(a) - static_cast<uint32_t>(b);
      const int64_t wide_d = int64_t{static_cast<int32_t>(a)} - static_cast<int32_t>(b);
      const uint32_t r = in.arch == gcn::Target::Gfx1250 || is_guide_arch(in) ? (static_cast<int32_t>(d) < 0 ? 0u - d : d)
                                                         : static_cast<uint32_t>(wide_d < 0 ? -wide_d : wide_d);
      write_scalar(w, in.dst[0], r);
      w.scc = r != 0;
    }
    break;
  case "s_bcnt1_i32_b64"_op.hash:
    if (!(op == "s_bcnt1_i32_b64"_op)) goto L_ladder_24;
    {
      // The set bits of a 64-bit mask: how many lanes are active, which is
      // how a wave that adds one value for all its lanes knows how many.
      const uint32_t r = static_cast<uint32_t>(__builtin_popcountll(a));
      write_scalar(w, in.dst[0], r);
      w.scc = r != 0;
    }
    break;
  case "s_or_saveexec_b64"_op.hash:
    if (!(op == "s_or_saveexec_b64"_op)) goto L_ladder_24;
    {
      const uint64_t saved = w.exec;
      w.exec = a | saved;
      write_scalar(w, in.dst[0], saved);
      w.scc = w.exec != 0;
    }
    break;
  case "s_addc_u32"_op.hash:
    if (!(op == "s_addc_u32"_op)) goto L_ladder_24;
    {
      const uint64_t sum = static_cast<uint32_t>(a) + static_cast<uint64_t>(static_cast<uint32_t>(b)) + w.scc;
      write_scalar(w, in.dst[0], static_cast<uint32_t>(sum));
      w.scc = sum >> 32;
    }
    break;
  case "s_add_i32"_op.hash:
    if (!(op == "s_add_i32"_op)) goto L_ladder_24;
    {
      const int64_t sum = static_cast<int32_t>(a) + static_cast<int64_t>(static_cast<int32_t>(b));
      write_scalar(w, in.dst[0], static_cast<uint32_t>(sum));
      w.scc = sum != static_cast<int32_t>(sum);      // signed overflow
    }
    break;
  case "s_sub_i32"_op.hash:
    if (!(op == "s_sub_i32"_op)) goto L_ladder_24;
    {
      const int64_t diff = static_cast<int32_t>(a) - static_cast<int64_t>(static_cast<int32_t>(b));
      write_scalar(w, in.dst[0], static_cast<uint32_t>(diff));
      w.scc = diff != static_cast<int32_t>(diff);
    }
    break;
  case "s_or_b32"_op.hash:
    if (!(op == "s_or_b32"_op)) goto L_ladder_24;
    {
      const uint32_t v = static_cast<uint32_t>(a) | static_cast<uint32_t>(b);
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_xor_b32"_op.hash:
    if (!(op == "s_xor_b32"_op)) goto L_ladder_24;
    {
      const uint32_t v = static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b);
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_mul_i32"_op.hash:
    if (!(op == "s_mul_i32"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], static_cast<uint32_t>(a) * static_cast<uint32_t>(b));
    }
    break;
  case "s_ashr_i32"_op.hash:
    if (!(op == "s_ashr_i32"_op)) goto L_ladder_24;
    {
      const uint32_t v = static_cast<uint32_t>(static_cast<int32_t>(a) >> (b & 31));
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_and_b32"_op.hash:
    if (!(op == "s_and_b32"_op)) goto L_ladder_24;
    {
      const uint32_t v = static_cast<uint32_t>(a) & static_cast<uint32_t>(b);
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_xor_b64"_op.hash:
    if (!(op == "s_xor_b64"_op)) goto L_ladder_24;
    {
      const uint64_t v = a ^ b;
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_andn2_b64"_op.hash:
    if (!(op == "s_andn2_b64"_op)) goto L_ladder_24;
    {
      const uint64_t v = a & ~b;
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_ff1_i32_b64"_op.hash:
    if (!(op == "s_ff1_i32_b64"_op)) goto L_ladder_24;
    {
      // The first set bit, counting from bit 0, or -1 when there is none.
      write_scalar(w, in.dst[0], a ? static_cast<uint32_t>(__builtin_ctzll(a)) : 0xFFFFFFFFu);
    }
    break;
  case "s_getreg_b32"_op.hash: case "s_setreg_imm32_b32"_op.hash: case "s_setreg_b32"_op.hash:
    if (!(op == "s_getreg_b32"_op || op == "s_setreg_imm32_b32"_op || op == "s_setreg_b32"_op)) goto L_ladder_24;
    {
      // A field of a hardware register: the immediate's low six bits say
      // which register, the next five where the field starts, the top five
      // how wide it is less one. MODE is kept per wave, and gfx12's SCHED_MODE;
      // HW_ID, HW_ID1 and XCC_ID say where the wave runs, gfx12's STATE_PRIV
      // holds SCC, and SHADER_CYCLES is the shader clock; the rest are
      // refused by name.
      const uint32_t id = static_cast<uint32_t>(in.simm) & 0x3F, at = (static_cast<uint32_t>(in.simm) >> 6) & 0x1F,
                     width = ((static_cast<uint32_t>(in.simm) >> 11) & 0x1F) + 1;
      const uint32_t mask = (width >= 32 ? ~0u : (1u << width) - 1) << at;
      const bool sched = id == 26 && gcn::is_gfx12(in.arch);
      const bool flat_scr = (id == 20 || id == 21) && in.arch == gcn::Target::Gfx1030;
      if (op != "s_getreg_b32"_op) {
        if (id != 1 && !sched && !flat_scr)
          throw Error::make(Err::Unsupported, op, " of hardware register ", id, ", which this does not model");
        // The immediate form's value is its literal; the register form's is
        // the scalar register the instruction names.
        const uint32_t value = op == "s_setreg_imm32_b32"_op ? static_cast<uint32_t>(in.src[0].value)
                               : !in.src.empty()             ? static_cast<uint32_t>(scalar(w, in.src[0]))
                                                             : static_cast<uint32_t>(scalar(w, in.dst[0]));
        uint32_t& reg = sched ? w.sched_mode : flat_scr ? w.flat_scratch[id - 20] : w.mode;
        reg = (reg & ~mask) | ((value << at) & mask);
        if (id == 1 && in.arch == gcn::Target::Gfx1250) take_msb_from_mode(w);
      } else {
        uint32_t reg;
        if (id == 1) reg = w.mode;
        else if (sched) reg = w.sched_mode;
        else if (flat_scr) reg = w.flat_scratch[id - 20];
        else if (id == 4 && gcn::is_gfx12(in.arch)) {
          // gfx12's STATE_PRIV, where register 4 was HW_ID before: of its
          // fields only SCC (bit 9) has a value here. The barrier, priority,
          // halt, debug and trace states read as a running wave's are, 0.
          // (HIP's __smid still reads HW_ID's fields from it on gfx12.)
          reg = static_cast<uint32_t>(w.scc) << 9;
        } else if (id == 4) {
          // HW_ID: the wave's slot (WAVE_ID, 3:0), and on CDNA its compute
          // unit (11:8), shader array (12) and engine (14:13, or 15:13 on
          // gfx90a).
          reg = static_cast<uint32_t>(w.first_lane / w.lanes) & 0xF;
          if (!is_rdna(in.arch)) {
            const Place p = place_of(d, w.group);
            reg |= (p.unit & 0xF) << 8 | (p.array & 1) << 12 | (p.engine & 7) << 13;
          }
        } else if (id == 20 && (in.arch == gcn::Target::Gfx942 || in.arch == gcn::Target::Gfx950)) {
          reg = place_of(d, w.group).die & 0xF;   // XCC_ID: the compute die (3:0)
        } else if (id == 23 && is_rdna(in.arch)) {
          // HW_ID1: the wave's slot (4:0), the SIMD it runs on (9:8), its
          // workgroup processor (13:10), shader array (16) and engine
          // (20:18). A work-group's waves are all on one workgroup
          // processor. On gfx10.3 the waves go to the SIMDs four at a time in
          // the order 0, 2, 1, 3 and take the next slot after each four, as
          // an RX 6800 and an RX 6700 XT place them (measured with
          // s_getreg of HW_ID1 in every wave of 256-thread groups, in wave32
          // and wave64, on gfx1030 and gfx1031). The loader maps gfx1032
          // to gfx1036 to this target too, and nothing has measured those. The
          // other generations put every wave on SIMD 0 and number the slots
          // by wave.
          const Place p = place_of(d, w.group);
          const uint32_t wave = static_cast<uint32_t>(w.first_lane / w.lanes);
          static constexpr uint32_t kSimd1030[4] = {0, 2, 1, 3};
          const bool rdna2 = in.arch == gcn::Target::Gfx1030;
          reg = ((rdna2 ? wave / 4 : wave) & 0x1F) | (rdna2 ? kSimd1030[wave % 4] : 0) << 8 | (p.unit & 0xF) << 10 |
                (p.array & 1) << 16 | (p.engine & 7) << 18;
        }
        // SHADER_CYCLES, which clock() reads on RDNA: 20 bits of the cycle
        // count on gfx10.3 and gfx11; on gfx12 its low word (29) and high
        // word (30). The count is s_memtime's, the instructions retired.
        else if (id == 29 && is_rdna(in.arch))
          reg = gcn::is_gfx12(in.arch) ? static_cast<uint32_t>(stats.instructions)
                                                : static_cast<uint32_t>(stats.instructions) & 0xFFFFF;
        else if (id == 30 && gcn::is_gfx12(in.arch)) reg = static_cast<uint32_t>(stats.instructions >> 32);
        // gfx1250's IB_STS2: CLUSTER_ID in bits 9:6 (0 where the wave is not in a cluster) and WG_IN_CLUSTER in 24:21 (CDNA5 ISA, IB_STS2).
        // 0 where the dispatch has no cluster. (The wave's number in its work-group is TTMP8[29:25], where llvm.amdgcn.wave.id reads it.)
        else if (id == 28 && in.arch == gcn::Target::Gfx1250) reg = (w.cluster_id & 0xFu) << 6 | (w.wg_in_cluster & 0xFu) << 21;
        else throw Error::make(Err::Unsupported, "s_getreg_b32 of hardware register ", id, ", which this does not model");
        write_scalar(w, in.dst[0], (reg & mask) >> at);
      }
    }
    break;
  case "s_call_b64"_op.hash:
    if (!(op == "s_call_b64"_op)) goto L_ladder_24;
    {
      // Where to come back to is the next instruction, which the program
      // counter already holds.
      write_scalar(w, in.dst[0], w.pc);
      w.pc = in.target;
    }
    break;
  case "s_bfm_b32"_op.hash:
    if (!(op == "s_bfm_b32"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], ((1u << (a & 31)) - 1) << (b & 31));
    }
    break;
  case "s_ff1_i32_b32"_op.hash:
    if (!(op == "s_ff1_i32_b32"_op)) goto L_ladder_24;
    {
      const uint32_t x = static_cast<uint32_t>(a);
      write_scalar(w, in.dst[0], x ? static_cast<uint32_t>(__builtin_ctz(x)) : 0xFFFFFFFFu);
    }
    break;
  case "s_flbit_i32_b32"_op.hash: case "s_flbit_i32_b64"_op.hash:
    if (!(op == "s_flbit_i32_b32"_op || op == "s_flbit_i32_b64"_op)) goto L_ladder_24;
    {
      // The first set bit counting from the top, or -1 when there is none.
      const bool wide = op == "s_flbit_i32_b64"_op;
      const uint64_t x = wide ? a : static_cast<uint32_t>(a);
      write_scalar(w, in.dst[0], !x ? 0xFFFFFFFFu
                                    : static_cast<uint32_t>(wide ? __builtin_clzll(x) : __builtin_clz(static_cast<uint32_t>(x))));
    }
    break;
  case "s_flbit_i32"_op.hash:
    if (!(op == "s_flbit_i32"_op)) goto L_ladder_24;
    {
      // The first bit from the top that differs from the sign bit, or -1
      // when every bit is the sign.
      const uint32_t x = static_cast<uint32_t>(a), y = x >> 31 ? ~x : x;
      write_scalar(w, in.dst[0], y ? static_cast<uint32_t>(__builtin_clz(y)) : 0xFFFFFFFFu);
    }
    break;
  case "s_bcnt1_i32_b32"_op.hash:
    if (!(op == "s_bcnt1_i32_b32"_op)) goto L_ladder_24;
    {
      const uint32_t r = static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(a)));
      write_scalar(w, in.dst[0], r);
      w.scc = r != 0;
    }
    break;
  case "s_sext_i32_i8"_op.hash:
    if (!(op == "s_sext_i32_i8"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(a))));
    }
    break;
  case "s_sext_i32_i16"_op.hash:
    if (!(op == "s_sext_i32_i16"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(a))));
    }
    break;
  case "s_max_u32"_op.hash:
    if (!(op == "s_max_u32"_op)) goto L_ladder_24;
    {
      const uint32_t x = static_cast<uint32_t>(a), y = static_cast<uint32_t>(b);
      w.scc = in.arch == gcn::Target::Gfx1250 ? x >= y : x > y;   // (SCC = S0 >= S1, so a tie sets it)
      write_scalar(w, in.dst[0], w.scc ? x : y);
    }
    break;
  case "s_lshl1_add_u32"_op.hash: case "s_lshl2_add_u32"_op.hash: case "s_lshl3_add_u32"_op.hash: case "s_lshl4_add_u32"_op.hash:
    if (!(op == "s_lshl1_add_u32"_op || op == "s_lshl2_add_u32"_op || op == "s_lshl3_add_u32"_op ||
               op == "s_lshl4_add_u32"_op)) goto L_ladder_24;
    {
      // SCC is the carry out of the whole: of the shift and of the add.
      const uint32_t by = static_cast<uint32_t>(op.substr(6, 1)[0] - '0');
      const uint64_t v = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << by) + static_cast<uint32_t>(b);
      write_scalar(w, in.dst[0], static_cast<uint32_t>(v));
      w.scc = (v >> 32) != 0;
    }
    break;
  case "s_pack_lh_b32_b16"_op.hash:
    if (!(op == "s_pack_lh_b32_b16"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], (static_cast<uint32_t>(a) & 0xFFFFu) | (static_cast<uint32_t>(b) & 0xFFFF0000u));
    }
    break;
  case "s_pack_hh_b32_b16"_op.hash:
    if (!(op == "s_pack_hh_b32_b16"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], static_cast<uint32_t>(a) >> 16 | (static_cast<uint32_t>(b) & 0xFFFF0000u));
    }
    break;
  case "s_and_b64"_op.hash:
    if (!(op == "s_and_b64"_op)) goto L_ladder_24;
    {
      const uint64_t v = a & b;
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_or_b64"_op.hash:
    if (!(op == "s_or_b64"_op)) goto L_ladder_24;
    {
      const uint64_t v = a | b;
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_lshl_b64"_op.hash:
    if (!(op == "s_lshl_b64"_op)) goto L_ladder_24;
    {
      const uint64_t v = a << (b & 63);
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_cselect_b64"_op.hash:
    if (!(op == "s_cselect_b64"_op)) goto L_ladder_24;
    {
      // What the last comparison decided picks a source.
      write_scalar(w, in.dst[0], w.scc ? a : b);
    }
    break;
  case "s_and_saveexec_b64"_op.hash:
    if (!(op == "s_and_saveexec_b64"_op)) goto L_ladder_24;
    {
      // Divergence, as the compiler writes it: keep EXEC, narrow it to the
      // lanes the condition took.
      const uint64_t saved = w.exec;
      w.exec = a & saved;
      write_scalar(w, in.dst[0], saved);
      w.scc = w.exec != 0;
    }
    break;
  case "s_swappc_b64"_op.hash:
    if (!(op == "s_swappc_b64"_op)) goto L_ladder_24;
    {
      // A call: where to come back to is what the program counter already
      // holds, since it was moved past this instruction before it ran.
      const uint64_t to = scalar(w, in.src[0]);
      write_scalar(w, in.dst[0], w.pc);
      w.pc = to;
    }
    break;
  case "s_setpc_b64"_op.hash: case "s_set_pc_i64"_op.hash:
    if (!(op == "s_setpc_b64"_op || op == "s_set_pc_i64"_op)) goto L_ladder_24;
    {
      w.pc = scalar(w, in.src[0]);   // the return
    }
    break;
  case "s_get_pc_i64"_op.hash:
    if (!(op == "s_get_pc_i64"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], w.pc);   // (gfx1250's s_getpc_b64: the next instruction's address)
    }
    break;
  case "s_swap_pc_i64"_op.hash:
    if (!(op == "s_swap_pc_i64"_op)) goto L_ladder_24;
    {
      const uint64_t to = scalar(w, in.src[0]);
      write_scalar(w, in.dst[0], w.pc);
      w.pc = to;
    }
    break;
  case "s_add_pc_i64"_op.hash:
    if (!(op == "s_add_pc_i64"_op)) goto L_ladder_24;
    {
      // The program counter (already past this instruction) moved by a signed offset; a 32-bit literal is sign-extended.
      const int64_t off = in.src[0].kind == OperandKind::Literal && !in.src[0].lit64
                              ? static_cast<int64_t>(static_cast<int32_t>(a))
                              : static_cast<int64_t>(a);
      w.pc = static_cast<uint64_t>(static_cast<int64_t>(w.pc) + off);
    }
    break;
  case "s_call_i64"_op.hash:
    if (!(op == "s_call_i64"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], w.pc);
      w.pc = in.target;
    }
    break;
  case "s_get_shader_cycles_u64"_op.hash:
    if (!(op == "s_get_shader_cycles_u64"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], stats.instructions);
    }
    break;
  case "s_lshr_b32"_op.hash:
    if (!(op == "s_lshr_b32"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], static_cast<uint32_t>(a) >> (b & 31));
      w.scc = static_cast<uint32_t>(a) >> (b & 31);
    }
    break;
  case "s_mul_hi_u32"_op.hash:
    if (!(op == "s_mul_hi_u32"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0],
                   static_cast<uint32_t>((static_cast<uint64_t>(static_cast<uint32_t>(a)) *
                                          static_cast<uint32_t>(b)) >> 32));
    }
    break;
  case "s_cselect_b32"_op.hash:
    if (!(op == "s_cselect_b32"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], w.scc ? a : b);
    }
    break;
  case "s_brev_b32"_op.hash:
    if (!(op == "s_brev_b32"_op)) goto L_ladder_24;
    {
      uint32_t v = static_cast<uint32_t>(a), r = 0;
      for (uint32_t k = 0; k < 32; ++k) r |= ((v >> k) & 1) << (31 - k);
      write_scalar(w, in.dst[0], r);
      // A bit reversal sets no condition code, as the move it is a form of
      // does not.
    }
    break;
  case "s_brev_b64"_op.hash:
    if (!(op == "s_brev_b64"_op)) goto L_ladder_24;
    {
      uint64_t r = 0;
      for (uint32_t k = 0; k < 64; ++k) r |= ((a >> k) & 1) << (63 - k);
      write_scalar(w, in.dst[0], r);
    }
    break;
  case "s_cmov_b64"_op.hash:
    if (!(op == "s_cmov_b64"_op)) goto L_ladder_24;
    {
      if (w.scc) write_scalar(w, in.dst[0], a);
    }
    break;
  case "s_bcnt0_i32_b32"_op.hash: case "s_bcnt0_i32_b64"_op.hash:
    if (!(op == "s_bcnt0_i32_b32"_op || op == "s_bcnt0_i32_b64"_op)) goto L_ladder_24;
    {
      const uint32_t r = op == "s_bcnt0_i32_b32"_op ? 32 - __builtin_popcount(static_cast<uint32_t>(a))
                                                    : 64 - __builtin_popcountll(a);
      write_scalar(w, in.dst[0], r);
      w.scc = r != 0;
    }
    break;
  case "s_ff0_i32_b32"_op.hash: case "s_ff0_i32_b64"_op.hash:
    if (!(op == "s_ff0_i32_b32"_op || op == "s_ff0_i32_b64"_op)) goto L_ladder_24;
    {
      // The first clear bit, counting from bit 0, or -1 when there is none.
      const uint64_t clear = op == "s_ff0_i32_b32"_op ? ~static_cast<uint32_t>(a) & 0xFFFFFFFFull : ~a;
      write_scalar(w, in.dst[0], clear ? static_cast<uint32_t>(__builtin_ctzll(clear)) : 0xFFFFFFFFu);
    }
    break;
  case "s_wqm_b32"_op.hash: case "s_wqm_b64"_op.hash:
    if (!(op == "s_wqm_b32"_op || op == "s_wqm_b64"_op)) goto L_ladder_24;
    {
      uint64_t r = 0;
      for (uint32_t q = 0; q < (op == "s_wqm_b32"_op ? 8u : 16u); ++q)
        if ((a >> (4 * q)) & 0xF) r |= uint64_t{0xF} << (4 * q);
      write_scalar(w, in.dst[0], r);
      w.scc = r != 0;
    }
    break;
  case "s_cmov_b32"_op.hash:
    if (!(op == "s_cmov_b32"_op)) goto L_ladder_24;
    {
      if (w.scc) write_scalar(w, in.dst[0], a);
    }
    break;
  case "s_abs_i32"_op.hash:
    if (!(op == "s_abs_i32"_op)) goto L_ladder_24;
    {
      const int32_t x = static_cast<int32_t>(a);
      const uint32_t v = x < 0 ? 0u - static_cast<uint32_t>(x) : static_cast<uint32_t>(x);
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_not_b32"_op.hash: case "s_not_b64"_op.hash:
    if (!(op == "s_not_b32"_op || op == "s_not_b64"_op)) goto L_ladder_24;
    {
      const uint64_t v = op == "s_not_b32"_op ? static_cast<uint32_t>(~a) : ~a;
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_bitset0_b32"_op.hash: case "s_bitset1_b32"_op.hash:
    if (!(op == "s_bitset0_b32"_op || op == "s_bitset1_b32"_op)) goto L_ladder_24;
    {
      // One bit of the destination, the source's low five bits say which;
      // the rest of it, and SCC, are kept.
      const uint32_t bit = 1u << (a & 31), was = static_cast<uint32_t>(scalar(w, in.dst[0]));
      write_scalar(w, in.dst[0], op == "s_bitset1_b32"_op ? was | bit : was & ~bit);
    }
    break;
  case "s_min_i32"_op.hash: case "s_max_i32"_op.hash:
    if (!(op == "s_min_i32"_op || op == "s_max_i32"_op)) goto L_ladder_24;
    {
      // SCC says whether the first source was the one kept.
      const int32_t x = static_cast<int32_t>(a), y = static_cast<int32_t>(b);
      w.scc = op == "s_min_i32"_op ? x < y : in.arch == gcn::Target::Gfx1250 ? x >= y : x > y;
      write_scalar(w, in.dst[0], static_cast<uint32_t>(w.scc ? x : y));
    }
    break;
  case "s_min_u32"_op.hash:
    if (!(op == "s_min_u32"_op)) goto L_ladder_24;
    {
      const uint32_t x = static_cast<uint32_t>(a), y = static_cast<uint32_t>(b);
      w.scc = x < y;
      write_scalar(w, in.dst[0], w.scc ? x : y);
    }
    break;
  case "s_andn2_b32"_op.hash:
    if (!(op == "s_andn2_b32"_op)) goto L_ladder_24;
    {
      const uint32_t v = static_cast<uint32_t>(a & ~b);
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_ashr_i64"_op.hash:
    if (!(op == "s_ashr_i64"_op)) goto L_ladder_24;
    {
      const uint64_t v = static_cast<uint64_t>(static_cast<int64_t>(a) >> (b & 63));
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_bfe_i32"_op.hash:
    if (!(op == "s_bfe_i32"_op)) goto L_ladder_24;
    {
      const uint32_t start = static_cast<uint32_t>(b) & 31, width = (static_cast<uint32_t>(b) >> 16) & 0x7F;
      int32_t v = 0;
      if (width) {
        const uint32_t field = static_cast<uint32_t>(static_cast<int32_t>(a) >> start);
        v = width >= 32 ? static_cast<int32_t>(field)
                        : static_cast<int32_t>(field << (32 - width)) >> (32 - width);
      }
      write_scalar(w, in.dst[0], static_cast<uint32_t>(v));
      w.scc = v != 0;
    }
    break;
  case "s_bfe_u32"_op.hash: case "s_bfe_i64"_op.hash:
    if (!(op == "s_bfe_u32"_op || op == "s_bfe_i64"_op)) goto L_ladder_24;
    {
      // The field starts at the second source's low bits and is as wide as
      // its bits 16 to 22 say; the signed form carries the field's top bit up.
      const bool wide = op == "s_bfe_i64"_op;
      const uint32_t start = static_cast<uint32_t>(b) & (wide ? 63 : 31), width = (static_cast<uint32_t>(b) >> 16) & 0x7F;
      const uint32_t bits = wide ? 64 : 32;
      uint64_t v = wide ? static_cast<uint64_t>(static_cast<int64_t>(a) >> start) : static_cast<uint32_t>(a) >> start;
      if (width == 0) v = 0;
      else if (width < bits) {
        v &= (uint64_t{1} << width) - 1;
        if (wide && (v >> (width - 1)) & 1) v |= ~uint64_t{0} << width;
      }
      if (!wide) v = static_cast<uint32_t>(v);
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_mul_hi_i32"_op.hash:
    if (!(op == "s_mul_hi_i32"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], static_cast<uint32_t>(static_cast<uint64_t>(
                                     static_cast<int64_t>(static_cast<int32_t>(a)) * static_cast<int32_t>(b)) >> 32));
    }
    break;
  case "s_pack_ll_b32_b16"_op.hash:
    if (!(op == "s_pack_ll_b32_b16"_op)) goto L_ladder_24;
    {
      write_scalar(w, in.dst[0], (static_cast<uint32_t>(a) & 0xFFFFu) | (static_cast<uint32_t>(b) & 0xFFFFu) << 16);
    }
    break;
  case "s_nand_saveexec_b64"_op.hash: case "s_nor_saveexec_b64"_op.hash: case "s_xnor_saveexec_b64"_op.hash: case "s_orn2_saveexec_b64"_op.hash: case "s_andn1_saveexec_b64"_op.hash: case "s_orn1_saveexec_b64"_op.hash:
    if (!(op == "s_nand_saveexec_b64"_op || op == "s_nor_saveexec_b64"_op || op == "s_xnor_saveexec_b64"_op ||
               op == "s_orn2_saveexec_b64"_op || op == "s_andn1_saveexec_b64"_op || op == "s_orn1_saveexec_b64"_op)) goto L_ladder_24;
    {
      // The rest of the saveexec family (CDNA3 ISA 12.3): the old EXEC goes to the destination, the new one is the operation
      // on the source and the old, and SCC says it is not zero.
      const uint64_t saved = w.exec;
      uint64_t v;
      switch (op.hash()) {
  case "s_nand_saveexec_b64"_op.hash:
    if (!(op == "s_nand_saveexec_b64"_op)) goto L_ladder_19;
    {v = ~(a & saved);}
    break;
  case "s_nor_saveexec_b64"_op.hash:
    if (!(op == "s_nor_saveexec_b64"_op)) goto L_ladder_19;
    {v = ~(a | saved);}
    break;
  case "s_xnor_saveexec_b64"_op.hash:
    if (!(op == "s_xnor_saveexec_b64"_op)) goto L_ladder_19;
    {v = ~(a ^ saved);}
    break;
  case "s_orn2_saveexec_b64"_op.hash:
    if (!(op == "s_orn2_saveexec_b64"_op)) goto L_ladder_19;
    {v = a | ~saved;}
    break;
  case "s_andn1_saveexec_b64"_op.hash:
    if (!(op == "s_andn1_saveexec_b64"_op)) goto L_ladder_19;
    {v = ~a & saved;}
    break;
  default: L_ladder_19:
    {v = ~a | saved;}
    break;
}
      w.exec = v;
      write_scalar(w, in.dst[0], saved);
      w.scc = v != 0;
    }
    break;
  case "s_andn1_wrexec_b64"_op.hash: case "s_andn2_wrexec_b64"_op.hash:
    if (!(op == "s_andn1_wrexec_b64"_op || op == "s_andn2_wrexec_b64"_op)) goto L_ladder_24;
    {
      // Unlike the saveexec ones, the destination gets the new EXEC too.
      const uint64_t v = op == "s_andn1_wrexec_b64"_op ? ~a & w.exec : a & ~w.exec;
      w.exec = v;
      write_scalar(w, in.dst[0], v);
      w.scc = v != 0;
    }
    break;
  case "s_cmovk_i32"_op.hash:
    if (!(op == "s_cmovk_i32"_op)) goto L_ladder_24;
    {
      if (w.scc) write_scalar(w, in.dst[0], static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(in.simm))));
    }
    break;
  case "s_flbit_i32_i64"_op.hash:
    if (!(op == "s_flbit_i32_i64"_op)) goto L_ladder_24;
    {
      // The leading bits equal to the sign bit; -1 where all are (the same operation as s_cls_i32_i64).
      int32_t n = -1;
      for (int i = 1; i < 64 && n < 0; ++i)   // (no `break`: ladder-to-switch.py leaves a chain alone that has one a switch would capture)
        if (((a >> (63 - i)) & 1) != ((a >> 63) & 1)) n = i;
      write_scalar(w, in.dst[0], static_cast<uint32_t>(n));
    }
    break;
  default: L_ladder_24:
    {
      switch (op.hash()) {
        case "s_xor_saveexec_b64"_op.hash:
          if (!(op == "s_xor_saveexec_b64"_op)) goto L_ladder_20;
          {
            // With -1, the lanes that are off: how a function saves a register all
            // 64 lanes share without disturbing the ones its caller left running.
            const uint64_t saved = w.exec;
            w.exec = a ^ saved;
            write_scalar(w, in.dst[0], saved);
            w.scc = w.exec != 0;
          }
          break;
        case "s_andn2_saveexec_b64"_op.hash:
          if (!(op == "s_andn2_saveexec_b64"_op)) goto L_ladder_20;
          {
            // The other half of a divergence: keep EXEC, and take the lanes the
            // condition did not.
            const uint64_t saved = w.exec;
            w.exec = a & ~saved;
            write_scalar(w, in.dst[0], saved);
            w.scc = w.exec != 0;
          }
          break;
        case "s_and_saveexec_b32"_op.hash: case "s_or_saveexec_b32"_op.hash: case "s_xor_saveexec_b32"_op.hash: case "s_and_not1_saveexec_b32"_op.hash: case "s_or_not1_saveexec_b32"_op.hash: case "s_and_not0_saveexec_b32"_op.hash: case "s_or_not0_saveexec_b32"_op.hash:
          if (!(op == "s_and_saveexec_b32"_op || op == "s_or_saveexec_b32"_op || op == "s_xor_saveexec_b32"_op ||
                     op == "s_and_not1_saveexec_b32"_op || op == "s_or_not1_saveexec_b32"_op ||
                     op == "s_and_not0_saveexec_b32"_op || op == "s_or_not0_saveexec_b32"_op)) goto L_ladder_20;
          {
            // RDNA's wave32 forms of the same: EXEC is its low half (exec_lo).
            const uint32_t saved = static_cast<uint32_t>(w.exec), x = static_cast<uint32_t>(a);
            const uint32_t v = op == "s_and_saveexec_b32"_op        ? x & saved
                               : op == "s_or_saveexec_b32"_op       ? x | saved
                               : op == "s_xor_saveexec_b32"_op      ? x ^ saved
                               : op == "s_and_not1_saveexec_b32"_op ? x & ~saved
                               : op == "s_or_not1_saveexec_b32"_op  ? x | ~saved
                               : op == "s_and_not0_saveexec_b32"_op ? ~x & saved
                                                                    : ~x | saved;
            w.exec = (w.exec & ~0xFFFFFFFFull) | v;
            write_scalar(w, in.dst[0], saved);
            w.scc = v != 0;
          }
          break;
        default: L_ladder_20:
          if (exec_logic_op(in.name)) {
                // The rest of the EXEC-writing family (the NAND, NOR and XNOR forms, and the 64-bit and-not0, or-not0 and or-not1
                // ones), and gfx1250's _wrexec forms, which write EXEC and the destination alike with the result where the
                // _saveexec ones write the destination with EXEC's old value.
                const std::string_view nm = in.name;
                const bool wide = nm.ends_with("_b64"), wr = nm.find("_wrexec_") != std::string_view::npos;
                const std::string_view stem = nm.substr(2, nm.find(wr ? "_wrexec_" : "_saveexec_") - 2);
                const uint64_t mask = wide ? ~0ull : 0xFFFFFFFFull;
                const uint64_t x = a & mask, e = w.exec & mask;
                uint64_t v = stem == "nand" ? ~(x & e) : stem == "nor" ? ~(x | e) : stem == "xnor" ? ~(x ^ e)
                             : stem == "and_not0" ? ~x & e : stem == "or_not0" ? ~x | e : stem == "or_not1" ? x | ~e : x & ~e;
                v &= mask;
                w.exec = (w.exec & ~mask) | v;
                write_scalar(w, in.dst[0], wr ? v : e);
                w.scc = v != 0;
              } else {
            switch (op.hash()) {
              case "s_or_not1_b32"_op.hash:
                if (!(op == "s_or_not1_b32"_op)) goto L_ladder_21;
                {
                  const uint32_t v = static_cast<uint32_t>(a) | ~static_cast<uint32_t>(b);
                  write_scalar(w, in.dst[0], v);
                  w.scc = v != 0;
                }
                break;
              case "s_pack_hl_b32_b16"_op.hash:
                if (!(op == "s_pack_hl_b32_b16"_op)) goto L_ladder_21;
                {
                  write_scalar(w, in.dst[0], static_cast<uint32_t>(a) >> 16 | static_cast<uint32_t>(b) << 16);
                }
                break;
              case "s_sendmsg_rtn_b32"_op.hash: case "s_sendmsg_rtn_b64"_op.hash:
                if (!(op == "s_sendmsg_rtn_b32"_op || op == "s_sendmsg_rtn_b64"_op)) goto L_ladder_21;
                {
                  // A message that answers. The one compute code asks is the time
                  // (realtime_ticks).
                  // gfx1250 also answers 0x87, RTN_GET_SE_HW_ID ({XCC[19:16], SE_ID[3:0]}: shader engine 0 of XCC 0 here), and 0x88,
                  // RTN_GET_CLUSTER_BARRIER_STATE ({0, signalCnt, 5'b0, memberCnt, 3'b0, valid}: all zero, for no cluster barrier exists outside a
                  // cluster).
                  if (in.arch == gcn::Target::Gfx1250 && (in.simm == 0x87 || in.simm == 0x88)) {
                    write_scalar(w, in.dst[0], 0);
                  } else {
                    if (in.simm != 131)
                      throw Error::make(Err::Unsupported, "s_sendmsg_rtn of message ", in.simm, ", which this does not answer");
                    write_scalar(w, in.dst[0], realtime_ticks());
                  }
                }
                break;
              default: L_ladder_21:
                if (scalar_float(w, in, op, a, b)) {
                    } else if (op == "s_quadmask_b32"_op || op == "s_quadmask_b64"_op) {
                      // One bit for each group of four: set where any of the four is.
                      const uint32_t groups = op == "s_quadmask_b32"_op ? 8 : 16;
                      uint64_t v = 0;
                      for (uint32_t i = 0; i < groups; ++i) v |= uint64_t{((a >> (4 * i)) & 0xF) != 0} << i;
                      write_scalar(w, in.dst[0], v);
                      w.scc = v != 0;
                    } else if (op == "s_bitset0_b64"_op || op == "s_bitset1_b64"_op) {
                      const uint64_t d = scalar(w, in.dst[0]), bit = uint64_t{1} << (static_cast<uint32_t>(a) & 63);
                      write_scalar(w, in.dst[0], op == "s_bitset1_b64"_op ? d | bit : d & ~bit);
                    } else if (op == "s_bitreplicate_b64_b32"_op) {
                      // Each bit twice: a quad mask into a pixel mask.
                      uint64_t v = 0;
                      for (uint32_t i = 0; i < 32; ++i) v |= (uint64_t{3} * ((a >> i) & 1)) << (2 * i);
                      write_scalar(w, in.dst[0], v);
                    } else if (op == "s_cls_i32_i64"_op) {
                      // Leading bits equal to the sign bit; -1 where all are.
                      int32_t n = -1;
                      for (uint32_t i = 1; i < 64; ++i)
                        if (((a >> (63 - i)) & 1) != (a >> 63)) { n = static_cast<int32_t>(i); break; }
                      write_scalar(w, in.dst[0], static_cast<uint32_t>(n));
                    } else {
                  switch (op.hash()) {
                    case "s_add_nc_u64"_op.hash: case "s_sub_nc_u64"_op.hash: case "s_mul_u64"_op.hash:
                      if (!(op == "s_add_nc_u64"_op || op == "s_sub_nc_u64"_op || op == "s_mul_u64"_op)) goto L_ladder_22;
                      {
                        // RDNA4's 64-bit scalar arithmetic, SCC untouched.
                        write_scalar(w, in.dst[0], op == "s_add_nc_u64"_op ? a + b : op == "s_sub_nc_u64"_op ? a - b : a * b);
                      }
                      break;
                    case "s_barrier_signal"_op.hash: case "s_barrier_signal_isfirst"_op.hash:
                      if (!(op == "s_barrier_signal"_op || op == "s_barrier_signal_isfirst"_op)) goto L_ladder_22;
                      {
                        // RDNA4's split barrier: signalling arrives; s_barrier_wait is where the
                        // wave waits for the rest (and is the barrier here).
                        if (op == "s_barrier_signal_isfirst"_op) w.scc = false;
                      }
                      break;
                    case "s_waitcnt_vscnt"_op.hash: case "s_waitcnt_vmcnt"_op.hash: case "s_waitcnt_expcnt"_op.hash: case "s_waitcnt_lgkmcnt"_op.hash: case "s_version"_op.hash:
                      if (!(op == "s_waitcnt_vscnt"_op || op == "s_waitcnt_vmcnt"_op || op == "s_waitcnt_expcnt"_op ||
                                 op == "s_waitcnt_lgkmcnt"_op || op == "s_version"_op)) goto L_ladder_22;
                      {
                        // RDNA's separate counters: nothing is outstanding here to wait for.
                        // (s_version only marks which ISA the code was written for.)
                      }
                      break;
                    default: L_ladder_22:
                      {
                            throw Error::make(Err::Unsupported, "scalar instruction ", op, " is decoded but not implemented");
                          }
                      break;
                  }
                }
                break;
            }
          }
          break;
      }
    }
    break;
}
  }

  // A scalar comparison: SCC is the whole result.
  void scalar_compare(Wave& w, const Inst& in) {
    if (in.name == "s_set_gpr_idx_on") {
      // M0's low byte becomes the index, its bits 12 to 15 which operands
      // it applies to.
      w.m0 = (w.m0 & ~0xF0FFu) | (static_cast<uint32_t>(scalar(w, in.src[0])) & 0xFF) |
             (static_cast<uint32_t>(in.simm) & 0xF) << 12;
      w.gpr_idx = static_cast<uint8_t>(in.simm & 0xF);
      w.gpr_idx_en = true;
      return;
    }
    if (in.name == "s_setvskip") {
      // "VSKIP = S0.u32[S1.u32[4:0]]" (CDNA2, CDNA3 and CDNA4 ISA, S_SETVSKIP).
      w.vskip = (scalar(w, in.src[0]) >> (scalar(w, in.src[1]) & 31)) & 1;
      return;
    }
    const uint64_t a = scalar(w, in.src[0]), b = scalar(w, in.src[1]);
    const OpName op(in);
    // RDNA's scalar float comparisons: s_cmp_<test>_f32 and _f16, the vector
    // comparisons' tests.
    if (in.name.size() > 10 && in.name.rfind("s_cmp_", 0) == 0 &&
        (in.name.compare(in.name.size() - 4, 4, "_f32") == 0 || in.name.compare(in.name.size() - 4, 4, "_f16") == 0)) {
      const bool half = in.name.compare(in.name.size() - 4, 4, "_f16") == 0;
      const auto value = [&](size_t k, uint64_t v) -> double {
        return half ? static_cast<double>(scalar_half(w, in.src[k])) : as_float(static_cast<uint32_t>(v));
      };
      const double x = value(0, a), y = value(1, b);
      const std::string t = in.name.substr(6, in.name.size() - 10);
      const bool unordered = x != x || y != y;
      w.scc = t == "lt" ? x < y : t == "eq" ? x == y : t == "le" ? x <= y : t == "gt" ? x > y
              : t == "lg" ? (x < y || x > y) : t == "ge" ? x >= y : t == "o" ? !unordered : t == "u" ? unordered
              : t == "nge" ? !(x >= y) : t == "nlg" ? !(x < y || x > y) : t == "ngt" ? !(x > y)
              : t == "nle" ? !(x <= y) : t == "neq" ? !(x == y) : t == "nlt" ? !(x < y)
              : throw Error::make(Err::Unsupported, in.name, " is decoded but not implemented");
      return;
    } else {
  switch (op.hash()) {
    case "s_cmp_lt_i32"_op.hash:
      if (!(op == "s_cmp_lt_i32"_op)) goto L_ladder_18;
      {w.scc = static_cast<int32_t>(a) < static_cast<int32_t>(b);}
      break;
    case "s_cmp_eq_u32"_op.hash:
      if (!(op == "s_cmp_eq_u32"_op)) goto L_ladder_18;
      {w.scc = static_cast<uint32_t>(a) == static_cast<uint32_t>(b);}
      break;
    case "s_cmp_ge_u32"_op.hash:
      if (!(op == "s_cmp_ge_u32"_op)) goto L_ladder_18;
      {w.scc = static_cast<uint32_t>(a) >= static_cast<uint32_t>(b);}
      break;
    case "s_cmp_gt_u32"_op.hash:
      if (!(op == "s_cmp_gt_u32"_op)) goto L_ladder_18;
      {w.scc = static_cast<uint32_t>(a) > static_cast<uint32_t>(b);}
      break;
    case "s_cmp_lg_u32"_op.hash:
      if (!(op == "s_cmp_lg_u32"_op)) goto L_ladder_18;
      {w.scc = static_cast<uint32_t>(a) != static_cast<uint32_t>(b);}
      break;
    case "s_cmp_gt_i32"_op.hash:
      if (!(op == "s_cmp_gt_i32"_op)) goto L_ladder_18;
      {w.scc = static_cast<int32_t>(a) > static_cast<int32_t>(b);}
      break;
    case "s_cmp_ge_i32"_op.hash:
      if (!(op == "s_cmp_ge_i32"_op)) goto L_ladder_18;
      {w.scc = static_cast<int32_t>(a) >= static_cast<int32_t>(b);}
      break;
    case "s_cmp_eq_u64"_op.hash:
      if (!(op == "s_cmp_eq_u64"_op)) goto L_ladder_18;
      {w.scc = a == b;}
      break;
    case "s_cmp_lt_u32"_op.hash:
      if (!(op == "s_cmp_lt_u32"_op)) goto L_ladder_18;
      {w.scc = static_cast<uint32_t>(a) < static_cast<uint32_t>(b);}
      break;
    case "s_cmp_lg_u64"_op.hash:
      if (!(op == "s_cmp_lg_u64"_op)) goto L_ladder_18;
      {w.scc = a != b;}
      break;
    case "s_cmp_le_i32"_op.hash:
      if (!(op == "s_cmp_le_i32"_op)) goto L_ladder_18;
      {w.scc = static_cast<int32_t>(a) <= static_cast<int32_t>(b);}
      break;
    case "s_cmp_eq_i32"_op.hash:
      if (!(op == "s_cmp_eq_i32"_op)) goto L_ladder_18;
      {w.scc = static_cast<uint32_t>(a) == static_cast<uint32_t>(b);}
      break;
    case "s_cmp_lg_i32"_op.hash:
      if (!(op == "s_cmp_lg_i32"_op)) goto L_ladder_18;
      {w.scc = static_cast<uint32_t>(a) != static_cast<uint32_t>(b);}
      break;
    case "s_cmp_le_u32"_op.hash:
      if (!(op == "s_cmp_le_u32"_op)) goto L_ladder_18;
      {w.scc = static_cast<uint32_t>(a) <= static_cast<uint32_t>(b);}
      break;
    case "s_bitcmp0_b32"_op.hash:
      if (!(op == "s_bitcmp0_b32"_op)) goto L_ladder_18;
      {w.scc = ((a >> (b & 31)) & 1) == 0;}
      break;
    case "s_bitcmp1_b32"_op.hash:
      if (!(op == "s_bitcmp1_b32"_op)) goto L_ladder_18;
      {w.scc = ((a >> (b & 31)) & 1) == 1;}
      break;
    case "s_bitcmp0_b64"_op.hash:
      if (!(op == "s_bitcmp0_b64"_op)) goto L_ladder_18;
      {w.scc = ((a >> (b & 63)) & 1) == 0;}
      break;
    case "s_bitcmp1_b64"_op.hash:
      if (!(op == "s_bitcmp1_b64"_op)) goto L_ladder_18;
      {w.scc = ((a >> (b & 63)) & 1) == 1;}
      break;
    default: L_ladder_18:
      {throw Error::make(Err::Unsupported, "scalar comparison ", op, " is decoded but not implemented");}
      break;
  }
}
  }

  // A scalar load's address: the base, the instruction's own offset, and a scalar register's where it names one.
  // (RDNA's decoder keeps the register as the second source: null, reading zero, where there is none.)
  uint64_t scalar_load_base(const Wave& w, const Inst& in) const {
    return scalar(w, in.src[0]) + static_cast<uint64_t>(in.offset) + (in.has_saddr ? scalar_field(w, in.saddr, false) : 0) +
           (gcn::is_rdna(in.arch) && in.src.size() > 1
                ? scaled_offset(in, static_cast<uint32_t>(scalar(w, in.src[1])), in.dst.empty() ? 4 : 4 * in.dst[0].width)
                : 0);
  }
  // The plain dword loads (s_load_dword .. dwordx16) are the case that matters; the rest (counters, stores, atomics, buffer forms,
  // sub-dword loads) is out of line, so this one stays small (the general function's frame and spills cost an RX 6800 scalar-load
  // kernel 5 %).
  // A run of 2 to 16 words wholly inside one allocation is one lookup and one copy: load_run is what the words one at a time do, or declines (false).
  // (Out of line: a 64-byte array in scalar_load's frame moved the frames below it, and with them the stack buffers of the matrix tiles, by 64 bytes,
  // which cost mfma_f64 3.8%: the tile kernel's loads and its store to D alias in the low 12 bits of their addresses where they did not.)
  [[gnu::noinline]] bool scalar_load_run(Wave& w, const Inst& in, uint64_t base, uint32_t words) {
    uint32_t run[16];
    if (!at(base).load_run(base, run, 4ull * words, 4)) return false;
    for (uint32_t i = 0; i < words; ++i) put_sdata(w, in.dst[0], i, run[i]);
    return true;
  }
  void scalar_load(Wave& w, const Inst& in) {
    gcn::MemFacts mem_scratch;
    const gcn::MemFacts& mf = gcn::mem_facts(in, mem_scratch);   // (what the name says, worked out when decoded)
    if (mf.smem == gcn::SmemKind::Load) {
      const uint64_t base = scalar_load_base(w, in);
      const uint32_t words = in.dst[0].width;
      if (words >= 2 && words <= 16 && scalar_load_run(w, in, base, words)) return;
      for (uint32_t i = 0; i < words; ++i)
        put_sdata(w, in.dst[0], i, static_cast<uint32_t>(at(base + 4 * i).load_scalar(base + 4 * i, 4)));
      return;
    }
    scalar_load_general(w, in, mf);
  }
  [[gnu::noinline]] void scalar_load_general(Wave& w, const Inst& in, const gcn::MemFacts& mf) {
    // gfx1250's scalar prefetches (s_prefetch_inst, s_prefetch_data, their PC-relative forms, s_buffer_prefetch_data) warm
    // the constant or instruction cache: "1 = enable ... 0 = ignore them (S_NOP)" (CDNA5 ISA, MODE, and 8.5). There is
    // no cache here to warm, and a prefetch changes no register, so it does nothing (the buffer form checks no bounds).
    using SK = gcn::SmemKind;
    if (mf.smem == SK::Prefetch) return;
    // Counters, rather than loads. s_memtime is the shader clock, which on a
    // card runs with the core clock; here it is the instructions retired so
    // far by the host thread running the wave, which is this model's cycle
    // count. A wave stays on one thread, so for it the count only ever goes
    // up, which is what a program timing a stretch of its own code depends
    // on. s_memrealtime is the real-time clock (realtime_ticks), at the rate
    // the runtime reports: a kernel waiting on it for some milliseconds, as
    // wall_clock64() loops do, waits that long.
    if (mf.smem == SK::Time) {
      const uint64_t t = !mf.smem_realtime ? stats.instructions : realtime_ticks();
      put_sdata(w, in.dst[0], 0, static_cast<uint32_t>(t));
      put_sdata(w, in.dst[0], 1, static_cast<uint32_t>(t >> 32));
      return;
    }
    // The scalar cache holds nothing here to write back or drop.
    if (mf.smem == SK::Nop) return;
    // (The scalar cache holds nothing here to write back or drop; its volatile-line forms, the discard of dirty lines and a probe or
    // prefetch of an address (CDNA2 ISA, S_ATC_PROBE) change nothing a program can read either: all of them are SmemKind::Nop.)
    // The base, the instruction's own offset, and a scalar register's where
    // it names one.
    // (RDNA's decoder keeps the register as the second source: null, reading
    // zero, where there is none.)
    const uint64_t base = scalar_load_base(w, in);
    if (mf.smem == SK::Store) {
      for (uint32_t i = 0; i < in.dst[0].width; ++i)
        at(base + 4 * i).store_scalar(base + 4 * i, 4, get_sdata(w, in.dst[0], i));
      return;
    }
    // Through a buffer resource (s_buffer_load's): the resource's base (48 bits) and its size in bytes (num_records), the offset
    // counted against it. (CalcScalarBufferAddr is not defined in the guides; this is s_buffer_load's rule: a dword past the end reads
    // zero, and here a store or an atomic past it is dropped.)
    const bool through_buffer = mf.s_buffer;
    if (mf.smem == SK::BufferStore) {
      const uint32_t r = in.src[0].index;
      const uint64_t buffer = sgpr(w, r) | uint64_t{sgpr(w, r + 1) & 0xFFFF} << 32;
      const uint64_t records = sgpr(w, r + 2);
      const uint64_t offset = static_cast<uint64_t>(in.offset) + (in.has_saddr ? scalar_field(w, in.saddr, false) : 0);
      for (uint32_t i = 0; i < in.dst[0].width; ++i) {
        const uint64_t off = offset + 4 * i, addr = buffer + off;
        if (off + 4 <= records) at(addr).store_scalar(addr, 4, get_sdata(w, in.dst[0], i));
      }
      return;
    }
    if (mf.smem == SK::Atomic) {
      // One value for the whole wave, read and replaced at once; with glc
      // the data register gets back what memory held.
      const LoneRmw lone(*this, true);
      const bool wide = mf.s_wide;
      const uint32_t bytes = wide ? 8 : 4, r = in.dst[0].index;
      const uint64_t mask = wide ? ~uint64_t{0} : 0xFFFFFFFFull;
      const uint64_t data = wide ? sgpr64(w, r) : sgpr(w, r);
      uint64_t base_at = base;
      bool inside = true;
      if (through_buffer) {
        const uint32_t rs = in.src[0].index;
        const uint64_t buffer = sgpr(w, rs) | uint64_t{sgpr(w, rs + 1) & 0xFFFF} << 32;
        const uint64_t off = static_cast<uint64_t>(in.offset) + (in.has_saddr ? scalar_field(w, in.saddr, false) : 0);
        base_at = buffer + off;
        inside = off + bytes <= sgpr(w, rs + 2);
      }
      const auto sx = [&](uint64_t v) { return wide ? static_cast<int64_t>(v) : static_cast<int64_t>(static_cast<int32_t>(v)); };
      const auto result = [&](uint64_t old) -> uint64_t {
        uint64_t now;
        switch (mf.s_rmw) {
          case Rmw::Swap: now = data; break;
          case Rmw::CmpSwap: now = old == (wide ? sgpr64(w, r + 2) : sgpr(w, r + 1)) ? data : old; break;
          case Rmw::Add: now = old + data; break;
          case Rmw::Sub: now = old - data; break;
          case Rmw::SMin: now = sx(old) < sx(data) ? old : data; break;
          case Rmw::UMin: now = std::min(old, data); break;
          case Rmw::SMax: now = sx(old) > sx(data) ? old : data; break;
          case Rmw::UMax: now = std::max(old, data); break;
          case Rmw::And: now = old & data; break;
          case Rmw::Or: now = old | data; break;
          case Rmw::Xor: now = old ^ data; break;
          case Rmw::Inc: now = old >= data ? 0 : old + 1; break;
          case Rmw::Dec: now = old == 0 || old > data ? data : old - 1; break;
          default: throw Error::make(Err::Unsupported, in.name, " is decoded but not implemented");
        }
        return now & mask;
      };
      uint64_t old = 0;
      if (inside) {   // (a buffer atomic past the end of its resource reads zero and writes nothing)
        if (!(conc() && lock_free && at(base_at).atomic_rmw(base_at, bytes, result, &old, true))) {
          const auto guard = atomic_guard(base_at);
          old = at(base_at).load_scalar(base_at, bytes);
          at(base_at).store_scalar(base_at, bytes, result(old));
        }
      } else {
        (void)result(0);   // (the operation is named for what it is, in or out of range)
      }
      if (in.cache & 1) {
        if (wide) set_sgpr64(w, r, old);
        else set_sgpr(w, r, static_cast<uint32_t>(old));
      }
      return;
    }
    // RDNA4's sub-dword scalar loads: a byte or a short, widened with its sign
    // or without.
    if (mf.smem == SK::SubDword) {
      const uint32_t bytes = mf.smem_bytes;
      const uint64_t raw = at(base).load_scalar(base, bytes);
      const bool sign = mf.smem_sign;
      const uint32_t v = bytes == 1 ? (sign ? static_cast<uint32_t>(static_cast<int8_t>(raw)) : static_cast<uint32_t>(raw & 0xFF))
                                    : (sign ? static_cast<uint32_t>(static_cast<int16_t>(raw)) : static_cast<uint32_t>(raw & 0xFFFF));
      put_sdata(w, in.dst[0], 0, v);
      return;
    }
    const uint32_t words = in.dst[0].width;
    if (mf.smem == SK::BufferLoad) {
      // Through a buffer resource: its base (48 bits) and its size in bytes
      // (num_records); each dword past the end reads 0.
      const uint32_t r = in.src[0].index;
      const uint64_t buffer = sgpr(w, r) | uint64_t{sgpr(w, r + 1) & 0xFFFF} << 32;
      const uint64_t records = sgpr(w, r + 2);
      const uint64_t offset = static_cast<uint64_t>(in.offset) + (in.has_saddr ? scalar_field(w, in.saddr, false) : 0);
      for (uint32_t i = 0; i < words; ++i) {
        const uint64_t off = offset + 4 * i, addr = buffer + off;
        put_sdata(w, in.dst[0], i, off + 4 <= records ? static_cast<uint32_t>(at(addr).load_scalar(addr, 4)) : 0);
      }
      return;
    }
    for (uint32_t i = 0; i < words; ++i)
      put_sdata(w, in.dst[0], i, static_cast<uint32_t>(at(base + 4 * i).load_scalar(base + 4 * i, 4)));
  }

  static uint32_t first_active(const Wave& w) {
    return w.exec ? static_cast<uint32_t>(__builtin_ctzll(w.exec)) : 0;
  }

  // The three instructions a float division is built from: v_div_scale, v_div_fmas and v_div_fixup (gcn_divide.hpp has the pseudocode
  // they follow, and where it departs from the guides). The compiler scales the operands, refines a reciprocal, and these put the
  // result back; the sequence lands on the correctly rounded quotient. v_div_fmas and v_div_fixup are VOP3 float results like any other:
  // the output modifier and the clamp apply (clang folds fmin(fmax(a / b, 0), 1) into the fixup's clamp bit, issue #613). So do they to
  // v_div_scale's result, which the guides do not say: an RX 6800 clamps it (a NaN to 0) and, with IEEE mode off and denormals flushed,
  // doubles it for mul:2; VCC is the unmodified instruction's.
  void divide_step(Wave& w, const Inst& in, uint32_t lane) {
    const OpName op(in);
    if (op.size() > 4 && op.compare(op.size() - 4, 4, "_f64") == 0) {
      const double s0 = lane_double(w, in.src[0], lane), s1 = lane_double(w, in.src[1], lane), s2 = lane_double(w, in.src[2], lane);
      if (op == "v_div_scale_f64"_op) {
        const auto r = gcn::divide::div_scale_reference(s0, s1, s2);
        write_double(w, in, lane, r.value);
        if (r.vcc) sdst_bits |= uint64_t{1} << lane;
      } else if (op == "v_div_fmas_f64"_op) {
        write_double(w, in, lane, gcn::divide::div_fmas(s0, s1, s2, (w.vcc >> lane) & 1));
      } else {   // v_div_fixup_f64
        write_double(w, in, lane, gcn::divide::div_fixup(s0, s1, s2));
      }
      return;
    }
    const float s0 = lane_float(w, in.src[0], lane), s1 = lane_float(w, in.src[1], lane), s2 = lane_float(w, in.src[2], lane);
    if (op == "v_div_scale_f32"_op) {
      const auto r = gcn::divide::div_scale_reference(s0, s1, s2);
      write_float(w, in, lane, r.value);
      if (r.vcc) sdst_bits |= uint64_t{1} << lane;
    } else if (op == "v_div_fmas_f32"_op) {
      write_float(w, in, lane, gcn::divide::div_fmas(s0, s1, s2, (w.vcc >> lane) & 1));
    } else {   // v_div_fixup_f32
      write_float(w, in, lane, gcn::divide::div_fixup(s0, s1, s2));
    }
  }

  // The arithmetic a 64-bit value needs, which a register pair holds: an add
  // or a subtract over one half at a time, reporting what carried out of it
  // as a mask of lanes, and the forms that read that mask back for the other
  // half. The mask goes to VCC in the short form, and to the pair the long
  // form names.
  bool carry_alu(Wave& w, const Inst& in) {
    const OpName op(in);
    if (op.find("_co_u32") == std::string::npos) return false;
    const bool add = op.rfind("v_add", 0) == 0;
    const bool takes_carry = op.find("_addc_") != std::string::npos || op.find("_subb") != std::string::npos;
    // The "rev" forms subtract the first source from the second.
    const bool reversed = op.find("subbrev") != std::string::npos || op.find("subrev") != std::string::npos;
    const uint64_t carried_in = takes_carry ? scalar(w, in.src[2]) : 0;
    uint64_t carried_out = 0;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      uint64_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
      if (reversed) std::swap(a, b);
      const uint64_t c = takes_carry ? (carried_in >> lane) & 1 : 0;
      const uint64_t r = add ? a + b + c : a - b - c;
      const bool carry = add ? (r >> 32) & 1 : a < b + c;
      if (carry) carried_out |= uint64_t{1} << lane;
      // Clamped, the result saturates (a sum past 32 bits is their maximum, a difference below zero is zero) and the carry out is
      // the unclamped one's (CDNA3 guide: "Supports saturation (unsigned 32-bit integer domain)"; an RX 6800 does the same).
      write_lane(w, in.dst[0], lane, in.clamp && carry ? (add ? 0xFFFFFFFFu : 0u) : static_cast<uint32_t>(r));
    }
    write_scalar(w, in.dst[1], carried_out);
    return true;
  }

  // The same arithmetic, with the first source taken from another lane and
  // only some of the lanes written. Narrowing EXEC to those lanes is what
  // keeps the rest of them as they were, since every write here asks EXEC
  // first.
  void cross_lane_alu(Wave& w, const Inst& in_dpp) {
    // A comparison with DPP is the comparison of its name without the suffix, over the same shuffled source.
    Inst plain;
    const bool comparing = in_dpp.name.rfind("v_cmp", 0) == 0;
    if (comparing) {
      plain = in_dpp;
      if (plain.name.ends_with("_dpp")) {
        plain.name.resize(plain.name.size() - 4);
        plain.flags = 0;   // (the hash and flags taken at decoding were of the longer name)
      }
    }
    const Inst& in = comparing ? plain : in_dpp;
    std::array<uint32_t, kLanes> values{};
    const uint64_t writes = dpp_shuffle(w, in, values);
    const uint64_t saved = w.exec;
    dpp_operand = &in.src[0];
    dpp_values = &values;
    w.exec = writes;
    try {
      if (comparing) compare(w, in);
      else vector_alu(w, in);
    } catch (...) {
      w.exec = saved;
      dpp_operand = nullptr;
      dpp_values = nullptr;
      throw;
    }
    w.exec = saved;
    dpp_operand = nullptr;
    dpp_values = nullptr;
  }

  // Holds the destination's part for as long as the instruction runs.
  struct Narrowed {
    Machine& m;
    explicit Narrowed(Machine& machine, const Inst& in) : m(machine) {
      if (in.dst.empty()) return;
      if (in.dst[0].half) {
        // RDNA's 16-bit register halves (v1.l, v1.h): the result goes to its
        // half, and the other half is kept.
        m.narrow_dst = &in.dst[0];
        m.narrow_dst_sel = in.dst[0].hi ? 5 : 4;
        m.narrow_dst_preserve = true;
      } else if (in.sdwa && in.dst_sel != 6) {
        m.narrow_dst = &in.dst[0];
        m.narrow_dst_sel = in.dst_sel;
        m.narrow_dst_preserve = in.dst_unused == 2;
        m.narrow_dst_sext = in.dst_unused == 1;
      } else if (in.enc == gcn::Enc::Vop3 && (in.op_sel & 8) && in.name.find("fp8") == std::string::npos &&
                 in.name.find("bf8") == std::string::npos) {
        // A 16-bit instruction told by op_sel to write the high half of its
        // destination, the low half kept. (The 8-bit float conversions name
        // their part of the destination with these bits themselves.)
        m.narrow_dst = &in.dst[0];
        m.narrow_dst_sel = 5;
        m.narrow_dst_preserve = true;
      } else if (in.enc == gcn::Enc::Vop3 && !(in.op_sel & 8) && (is_guide_arch(in) || in.arch == gcn::Target::Gfx90a) &&
                 in.asm_name.find("legacy") == std::string::npos &&
                 (in.name == "v_mad_f16" || in.name == "v_mad_u16" || in.name == "v_mad_i16" || in.name == "v_fma_f16" ||
                  in.name == "v_div_fixup_f16")) {
        // CDNA2, CDNA3 and CDNA4 guides, V_MAD_F16 and the rest (opcodes 515 to 519): "If OPSEL[3] is 0 Result is written to 16 LSBs of
        // destination VGPR and hi 16 bits are preserved." (The gfx8-style "legacy" forms zero them: "this is different from V_MAD_F16".)
        m.narrow_dst = &in.dst[0];
        m.narrow_dst_sel = 4;
        m.narrow_dst_preserve = true;
      } else if (in.arch == gcn::Target::Gfx1030 && !in.sdwa && in.dst[0].bits16 && in.dst[0].kind == OperandKind::Vgpr &&
                 in.name.rfind("v_sat_pk_u8_i16", 0) != 0) {
        // gfx10 keeps the high half under every 16-bit VOP1, VOP2 and VOP3 result, e32, e64, DPP and DPP8 alike (an RX 6800 and an RX
        // 6700 XT, test_amd_gcn_hi16; LLVM's zeroesHigh16BitsOfDest: "On gfx10, all 16-bit instructions preserve the high bits"), where
        // gfx9 zeroes it. v_sat_pk_u8_i16 zeroes it on the cards too ("D.u32 = {16'b0, sat8(...), sat8(...)}"). SDWA says for itself.
        m.narrow_dst = &in.dst[0];
        m.narrow_dst_sel = 4;
        m.narrow_dst_preserve = true;
      }
    }
    ~Narrowed() {
      m.narrow_dst = nullptr;
      m.narrow_dst_sel = 6;
      m.narrow_dst_preserve = false;
      m.narrow_dst_sext = false;
    }
  };

  // 2/pi's first 1216 bits, most significant first: what v_trig_preop
  // takes 53 at a time from. Computed exactly (Machin's formula, in integers).
  static constexpr uint32_t kTwoOverPi[38] = {
      0xa2f9836e, 0x4e441529, 0xfc2757d1, 0xf534ddc0, 0xdb629599, 0x3c439041, 0xfe5163ab, 0xdebbc561,
      0xb7246e3a, 0x424dd2e0, 0x06492eea, 0x09d1921c, 0xfe1deb1c, 0xb129a73e, 0xe88235f5, 0x2ebb4484,
      0xe99c7026, 0xb45f7e41, 0x3991d639, 0x835339f4, 0x9c845f8b, 0xbdf9283b, 0x1ff897ff, 0xde05980f,
      0xef2f118b, 0x5a0a6d1f, 0x6d367ecf, 0x27cb09b7, 0x4f463f66, 0x9e5fea2d, 0x7527bac7, 0xebe5f17b,
      0x3d0739f7, 0x8a5292ea, 0x6bfb5fb1, 0x1f8d5d08, 0x56033046, 0xfc7b6bab};
  static uint64_t two_over_pi_bits(uint32_t from) {   // bits [from, from + 53), as a whole number
    uint64_t v = 0;
    for (uint32_t k = 0; k < 53; ++k) {
      const uint32_t bit = from + k;
      v = v << 1 | (bit / 32 < 38 ? (kTwoOverPi[bit / 32] >> (31 - bit % 32)) & 1 : 0);
    }
    return v;
  }

  // RDNA's own vector instructions, which gfx9 does not have: 16-bit logic,
  // selects and multiply-adds on register halves, the three-input min/max
  // and xor, and relative register addressing. A 16-bit source reads its
  // half of the register (sel) and the result goes to its half of the
  // destination (Narrowed). Returns whether `op` was one.
  // gfx1250's vector instructions that gfx12 does not have: 64-bit integer arithmetic, the three-operand
  // add-then-clamp forms, packed saturating conversions, tanh and the bfloat16 transcendentals, and the
  // 8-bit float conversions to halves. False for an instruction that is not one of them.
  bool cdna5_alu(Wave& w, const Inst& in, const OpName& op_in) {
    // The name without its _e32 or _e64 (no copy: a view of the instruction's own).
    std::string_view name = op_in.view();
    if (name.size() > 4 && (name.compare(name.size() - 4, 4, "_e32") == 0 || name.compare(name.size() - 4, 4, "_e64") == 0))
      name.remove_suffix(4);
    const OpName op(name, name.size() == op_in.size() ? op_in.hash() : name_hash(name));
    const auto each = [&](auto&& body) {
      for (uint32_t lane = 0; lane < kLanes; ++lane)
        if (w.exec >> lane & 1) body(lane);
    };
    const auto u = [&](uint32_t k, uint32_t lane) { return lane_src(w, in.src[k], lane); };
    const auto u64 = [&](uint32_t k, uint32_t lane) { return lane_src64(w, in.src[k], lane); };
    const auto bf = [&](uint32_t k, uint32_t lane) { return as_float((lane_src(w, in.src[k], lane) & 0xFFFFu) << 16); };
    const auto sat8 = [](int64_t v, bool is_signed) -> uint32_t {
      return static_cast<uint32_t>(is_signed ? std::clamp<int64_t>(v, -128, 127) : std::clamp<int64_t>(v, 0, 255)) & 0xFF;
    };
    switch (op.hash()) {
  case "v_add_nc_u64"_op.hash:
    if (!(op == "v_add_nc_u64"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) { write_lane64(w, in.dst[0], lane, u64(0, lane) + u64(1, lane)); });
    }
    break;
  case "v_sub_nc_u64"_op.hash:
    if (!(op == "v_sub_nc_u64"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) { write_lane64(w, in.dst[0], lane, u64(0, lane) - u64(1, lane)); });
    }
    break;
  case "v_mul_u64"_op.hash:
    if (!(op == "v_mul_u64"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) { write_lane64(w, in.dst[0], lane, u64(0, lane) * u64(1, lane)); });
    }
    break;
  case "v_min_u64"_op.hash: case "v_max_u64"_op.hash:
    if (!(op == "v_min_u64"_op || op == "v_max_u64"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const uint64_t a = u64(0, lane), b = u64(1, lane);
        write_lane64(w, in.dst[0], lane, op == "v_min_u64"_op ? std::min(a, b) : std::max(a, b));
      });
    }
    break;
  case "v_min_i64"_op.hash: case "v_max_i64"_op.hash:
    if (!(op == "v_min_i64"_op || op == "v_max_i64"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const int64_t a = static_cast<int64_t>(u64(0, lane)), b = static_cast<int64_t>(u64(1, lane));
        write_lane64(w, in.dst[0], lane, static_cast<uint64_t>(op == "v_min_i64"_op ? std::min(a, b) : std::max(a, b)));
      });
    }
    break;
  case "v_mad_u32"_op.hash:
    if (!(op == "v_mad_u32"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) { write_lane(w, in.dst[0], lane, u(0, lane) * u(1, lane) + u(2, lane)); });
    }
    break;
  case "v_mad_nc_u64_u32"_op.hash:
    if (!(op == "v_mad_nc_u64_u32"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        write_lane64(w, in.dst[0], lane, uint64_t{u(0, lane)} * u(1, lane) + u64(2, lane));
      });
    }
    break;
  case "v_mad_nc_i64_i32"_op.hash:
    if (!(op == "v_mad_nc_i64_i32"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const int64_t p = int64_t{static_cast<int32_t>(u(0, lane))} * static_cast<int32_t>(u(1, lane));
        write_lane64(w, in.dst[0], lane, static_cast<uint64_t>(p + static_cast<int64_t>(u64(2, lane))));
      });
    }
    break;
  case "v_add_max_i32"_op.hash: case "v_add_min_i32"_op.hash: case "v_add_max_u32"_op.hash: case "v_add_min_u32"_op.hash:
    if (!(op == "v_add_max_i32"_op || op == "v_add_min_i32"_op || op == "v_add_max_u32"_op || op == "v_add_min_u32"_op)) goto L_ladder_17;
    {
      // The sum held to the type's range, then the larger or smaller of it and the third source.
      const bool is_signed = name.find("_i32") != std::string::npos, is_max = name.find("_max_") != std::string::npos;
      each([&](uint32_t lane) {
        if (is_signed) {
          const int64_t sum = std::clamp<int64_t>(int64_t{static_cast<int32_t>(u(0, lane))} + static_cast<int32_t>(u(1, lane)),
                                                  INT32_MIN, INT32_MAX);
          const int64_t c = static_cast<int32_t>(u(2, lane));
          write_lane(w, in.dst[0], lane, static_cast<uint32_t>(is_max ? std::max(sum, c) : std::min(sum, c)));
        } else {
          // (The unsigned sum wraps: the Expression is v_min_u32(v_add_nc_u32(...)), and AMD's compiler emits the
          // instruction for `min(a + b, c)` over wrapping unsigned values -- rocPRIM's radix sort among them. The prose
          // says "clamped"; the signed forms keep that reading, for which nothing contradicts it.)
          const uint64_t sum = static_cast<uint32_t>(u(0, lane) + u(1, lane));
          const uint64_t c = u(2, lane);
          write_lane(w, in.dst[0], lane, static_cast<uint32_t>(is_max ? std::max(sum, c) : std::min(sum, c)));
        }
      });
    }
    break;
  case "v_ashr_pk_i8_i32"_op.hash: case "v_ashr_pk_u8_i32"_op.hash:
    if (!(op == "v_ashr_pk_i8_i32"_op || op == "v_ashr_pk_u8_i32"_op)) goto L_ladder_17;
    {
      const bool is_signed = op == "v_ashr_pk_i8_i32"_op;
      each([&](uint32_t lane) {
        const uint32_t n = u(2, lane) & 31;
        write_lane(w, in.dst[0], lane,
                   sat8(static_cast<int32_t>(u(0, lane)) >> n, is_signed) | sat8(static_cast<int32_t>(u(1, lane)) >> n, is_signed) << 8);
      });
    }
    break;
  case "v_sat_pk4_i4_i8"_op.hash: case "v_sat_pk4_u4_u8"_op.hash:
    if (!(op == "v_sat_pk4_i4_i8"_op || op == "v_sat_pk4_u4_u8"_op)) goto L_ladder_17;
    {
      const bool is_signed = op == "v_sat_pk4_i4_i8"_op;
      each([&](uint32_t lane) {
        const uint32_t x = u(0, lane);
        uint32_t r = 0;
        for (uint32_t k = 0; k < 4; ++k) {
          const int64_t b = is_signed ? static_cast<int8_t>(x >> (8 * k)) : static_cast<int64_t>((x >> (8 * k)) & 0xFF);
          r |= (static_cast<uint32_t>(is_signed ? std::clamp<int64_t>(b, -8, 7) : std::clamp<int64_t>(b, 0, 15)) & 0xF) << (4 * k);
        }
        write_lane(w, in.dst[0], lane, r);
      });
    }
    break;
  case "v_tanh_f32"_op.hash:
    if (!(op == "v_tanh_f32"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) { write_float(w, in, lane, std::tanh(lane_float(w, in.src[0], lane))); });
    }
    break;
  case "v_tanh_f16"_op.hash:
    if (!(op == "v_tanh_f16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) { write_half(w, in, lane, static_cast<_Float16>(std::tanh(static_cast<float>(lane_half(w, in.src[0], lane))))); });
    }
    break;
  case "v_tanh_bf16"_op.hash:
    if (!(op == "v_tanh_bf16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) { write_lane(w, in.dst[0], lane, to_bf16(std::tanh(bf(0, lane)))); });
    }
    break;
  case "v_rcp_bf16"_op.hash: case "v_sqrt_bf16"_op.hash: case "v_rsq_bf16"_op.hash: case "v_log_bf16"_op.hash: case "v_exp_bf16"_op.hash: case "v_sin_bf16"_op.hash: case "v_cos_bf16"_op.hash:
    if (!(op == "v_rcp_bf16"_op || op == "v_sqrt_bf16"_op || op == "v_rsq_bf16"_op || op == "v_log_bf16"_op ||
               op == "v_exp_bf16"_op || op == "v_sin_bf16"_op || op == "v_cos_bf16"_op)) goto L_ladder_17;
    {
      // The operand is a bfloat16 and so is the result; sine and cosine take the angle in turns, as the f32 forms do.
      each([&](uint32_t lane) {
        const float x = bf(0, lane);
        float r;
        switch (op.hash()) {
  case "v_rcp_bf16"_op.hash:
    if (!(op == "v_rcp_bf16"_op)) goto L_ladder_16;
    {r = 1.0f / x;}
    break;
  case "v_sqrt_bf16"_op.hash:
    if (!(op == "v_sqrt_bf16"_op)) goto L_ladder_16;
    {r = nan_made_of(std::sqrt(x), x);}
    break;
  case "v_rsq_bf16"_op.hash:
    if (!(op == "v_rsq_bf16"_op)) goto L_ladder_16;
    {r = nan_made_of(1.0f / std::sqrt(x), x);}
    break;
  case "v_log_bf16"_op.hash:
    if (!(op == "v_log_bf16"_op)) goto L_ladder_16;
    {r = nan_made_of(std::log2(x), x);}
    break;
  case "v_exp_bf16"_op.hash:
    if (!(op == "v_exp_bf16"_op)) goto L_ladder_16;
    {r = std::exp2(x);}
    break;
  default: L_ladder_16:
    {r = turns_trig(static_cast<double>(x), op == "v_sin_bf16"_op);}
    break;
}
        write_lane(w, in.dst[0], lane, to_bf16(r));
      });
    }
    break;
  case "v_cvt_f16_fp8"_op.hash: case "v_cvt_f16_bf8"_op.hash:
    if (!(op == "v_cvt_f16_fp8"_op || op == "v_cvt_f16_bf8"_op)) goto L_ladder_17;
    {
      const F8& t = op == "v_cvt_f16_fp8"_op ? fp8() : bf8();
      each([&](uint32_t lane) {
        // The byte is OPSEL[0:1] -- "OPSEL bits are reversed": bit 0 is the high one of the pair -- times eight.
        const uint32_t shift = 8 * (((in.op_sel & 1) << 1) | ((in.op_sel >> 1) & 1));
        write_half(w, in, lane, static_cast<_Float16>(f8_to_float(u(0, lane) >> shift & 0xFF, t)));
      });
    }
    break;
  case "v_cvt_pk_f16_fp8"_op.hash: case "v_cvt_pk_f16_bf8"_op.hash:
    if (!(op == "v_cvt_pk_f16_fp8"_op || op == "v_cvt_pk_f16_bf8"_op)) goto L_ladder_17;
    {
      const F8& t = op == "v_cvt_pk_f16_fp8"_op ? fp8() : bf8();
      each([&](uint32_t lane) {
        const auto h = [&](uint32_t byte) {
          const _Float16 v = static_cast<_Float16>(f8_to_float(byte, t));
          uint16_t b;
          std::memcpy(&b, &v, 2);
          return uint32_t{b};
        };
        const uint32_t x = u(0, lane);
        write_lane(w, in.dst[0], lane, h(x & 0xFF) | h((x >> 8) & 0xFF) << 16);
      });
    }
    break;
  case "v_minimum_f32"_op.hash: case "v_maximum_f32"_op.hash:
    if (!(op == "v_minimum_f32"_op || op == "v_maximum_f32"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const uint64_t r = ieee_minmax(as_bits(lane_float(w, in.src[0], lane)), as_bits(lane_float(w, in.src[1], lane)), 8, 23,
                                       op == "v_maximum_f32"_op);
        write_float(w, in, lane, as_float(static_cast<uint32_t>(r)));
      });
    }
    break;
  case "v_minimum_f16"_op.hash: case "v_maximum_f16"_op.hash:
    if (!(op == "v_minimum_f16"_op || op == "v_maximum_f16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const uint64_t r = ieee_minmax(as_bits(lane_half(w, in.src[0], lane)), as_bits(lane_half(w, in.src[1], lane)), 5, 10,
                                       op == "v_maximum_f16"_op);
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(r));
      });
    }
    break;
  case "v_minimum_f64"_op.hash: case "v_maximum_f64"_op.hash:
    if (!(op == "v_minimum_f64"_op || op == "v_maximum_f64"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const uint64_t r = ieee_minmax(as_bits(lane_double(w, in.src[0], lane)), as_bits(lane_double(w, in.src[1], lane)), 11, 52,
                                       op == "v_maximum_f64"_op);
        write_double(w, in, lane, as_double(r));
      });
    }
    break;
  case "v_minimum3_f32"_op.hash: case "v_maximum3_f32"_op.hash: case "v_minimummaximum_f32"_op.hash: case "v_maximumminimum_f32"_op.hash: case "v_minimum3_f16"_op.hash: case "v_maximum3_f16"_op.hash: case "v_minimummaximum_f16"_op.hash: case "v_maximumminimum_f16"_op.hash:
    if (!(op == "v_minimum3_f32"_op || op == "v_maximum3_f32"_op || op == "v_minimummaximum_f32"_op ||
               op == "v_maximumminimum_f32"_op || op == "v_minimum3_f16"_op || op == "v_maximum3_f16"_op ||
               op == "v_minimummaximum_f16"_op || op == "v_maximumminimum_f16"_op)) goto L_ladder_17;
    {
      // Three values, two steps of the IEEE minimum() or maximum(): the same twice, or one and then the other.
      const bool f16 = name.ends_with("_f16");
      const bool first_max = op == "v_maximum3_f32"_op || op == "v_maximum3_f16"_op || op == "v_maximumminimum_f32"_op ||
                             op == "v_maximumminimum_f16"_op;
      const bool second_max = op == "v_maximum3_f32"_op || op == "v_maximum3_f16"_op || op == "v_minimummaximum_f32"_op ||
                              op == "v_minimummaximum_f16"_op;
      each([&](uint32_t lane) {
        const auto bits = [&](uint32_t k) { return f16 ? uint64_t{as_bits(lane_half(w, in.src[k], lane))} : uint64_t{as_bits(lane_float(w, in.src[k], lane))}; };
        const int eb = f16 ? 5 : 8, mb = f16 ? 10 : 23;
        const uint64_t r = ieee_minmax(ieee_minmax(bits(0), bits(1), eb, mb, first_max), bits(2), eb, mb, second_max);
        if (f16) write_lane(w, in.dst[0], lane, static_cast<uint32_t>(r));
        else write_float(w, in, lane, as_float(static_cast<uint32_t>(r)));
      });
    }
    break;
  case "v_min3_num_f32"_op.hash: case "v_max3_num_f32"_op.hash: case "v_minmax_num_f32"_op.hash: case "v_maxmin_num_f32"_op.hash: case "v_med3_num_f32"_op.hash: case "v_min3_num_f16"_op.hash: case "v_max3_num_f16"_op.hash: case "v_minmax_num_f16"_op.hash: case "v_maxmin_num_f16"_op.hash: case "v_med3_num_f16"_op.hash:
    if (!(op == "v_min3_num_f32"_op || op == "v_max3_num_f32"_op || op == "v_minmax_num_f32"_op ||
               op == "v_maxmin_num_f32"_op || op == "v_med3_num_f32"_op || op == "v_min3_num_f16"_op ||
               op == "v_max3_num_f16"_op || op == "v_minmax_num_f16"_op || op == "v_maxmin_num_f16"_op ||
               op == "v_med3_num_f16"_op)) goto L_ladder_17;
    {
      const bool f16 = name.ends_with("_f16");
      const std::string_view kind = name.rfind("v_min3", 0) == 0 ? "min3" : name.rfind("v_max3", 0) == 0 ? "max3"
                                    : name.rfind("v_minmax", 0) == 0 ? "minmax" : name.rfind("v_maxmin", 0) == 0 ? "maxmin" : "med3";
      each([&](uint32_t lane) {
        if (f16) {
          const double r = num3(kind, static_cast<double>(lane_half(w, in.src[0], lane)), static_cast<double>(lane_half(w, in.src[1], lane)),
                                static_cast<double>(lane_half(w, in.src[2], lane)));
          write_half(w, in, lane, static_cast<_Float16>(r));
        } else {
          const double r = num3(kind, lane_float(w, in.src[0], lane), lane_float(w, in.src[1], lane), lane_float(w, in.src[2], lane));
          write_float(w, in, lane, static_cast<float>(r));
        }
      });
    }
    break;
  case "v_add_nc_i16"_op.hash: case "v_sub_nc_i16"_op.hash:
    if (!(op == "v_add_nc_i16"_op || op == "v_sub_nc_i16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const int32_t a = static_cast<int16_t>(u(0, lane)), b = static_cast<int16_t>(u(1, lane));
        int32_t r = op == "v_add_nc_i16"_op ? a + b : a - b;
        if (in.clamp) r = std::clamp(r, -32768, 32767);
        write_lane(w, in.dst[0], lane, static_cast<uint16_t>(r));
      });
    }
    break;
  case "v_max_i16"_op.hash: case "v_min_i16"_op.hash:
    if (!(op == "v_max_i16"_op || op == "v_min_i16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const int16_t a = static_cast<int16_t>(u(0, lane)), b = static_cast<int16_t>(u(1, lane));
        write_lane(w, in.dst[0], lane, static_cast<uint16_t>(op == "v_max_i16"_op ? std::max(a, b) : std::min(a, b)));
      });
    }
    break;
  case "v_ashrrev_i16"_op.hash:
    if (!(op == "v_ashrrev_i16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, static_cast<uint16_t>(static_cast<int16_t>(u(1, lane)) >> (u(0, lane) & 15)));
      });
    }
    break;
  case "v_cvt_i32_i16"_op.hash:
    if (!(op == "v_cvt_i32_i16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) { write_lane(w, in.dst[0], lane, static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(u(0, lane))))); });
    }
    break;
  case "v_cvt_u32_u16"_op.hash:
    if (!(op == "v_cvt_u32_u16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) { write_lane(w, in.dst[0], lane, u(0, lane) & 0xFFFFu); });
    }
    break;
  case "v_sat_pk_u8_i16"_op.hash:
    if (!(op == "v_sat_pk_u8_i16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const uint32_t x = u(0, lane);
        write_lane(w, in.dst[0], lane, sat8(static_cast<int16_t>(x), false) | sat8(static_cast<int16_t>(x >> 16), false) << 8);
      });
    }
    break;
  case "v_sin_f16"_op.hash: case "v_cos_f16"_op.hash:
    if (!(op == "v_sin_f16"_op || op == "v_cos_f16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        // The angle is in turns. Only its fraction matters, and taking that first keeps a whole number of turns at
        // exactly 0, as the ISA's examples have it (sin of the most negative half is +0, not a rounding error's).
        const double x = static_cast<double>(lane_half(w, in.src[0], lane));
        double r;
        if (!std::isfinite(x)) {
          // The CDNA guides' own examples give the half NaN of an infinity's sine and cosine as 0xfe00 ("V_SIN_F16(0x7c00) => 0xfe00
          // // sin(+INF) = NAN"), the sign bit set; RDNA's is the positive one. gfx1030 (an RX 6800): 0xfe00 for an infinity, and a NaN
          // source quieted (0x7e00 gives 0x7e00).
          if (in.arch == gcn::Target::Gfx1030) {
            write_half(w, in, lane, std::isnan(x) ? static_cast<_Float16>(x) : std::bit_cast<_Float16>(uint16_t{0xFE00}));
            return;
          }
          write_half(w, in, lane, gcn::is_rdna(in.arch) ? static_cast<_Float16>(std::numeric_limits<double>::quiet_NaN())
                                                         : std::bit_cast<_Float16>(uint16_t{0xFE00}));
          return;
        }
        else if (x == 0 && op == "v_sin_f16"_op) r = x;
        else {
          const double frac = x - std::floor(x);
          r = op == "v_sin_f16"_op ? std::sin(frac * 6.283185307179586476925286766559) : std::cos(frac * 6.283185307179586476925286766559);
        }
        write_half(w, in, lane, static_cast<_Float16>(r));
      });
    }
    break;
  case "v_frexp_mant_f16"_op.hash: case "v_frexp_exp_i16_f16"_op.hash:
    if (!(op == "v_frexp_mant_f16"_op || op == "v_frexp_exp_i16_f16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const float x = static_cast<float>(lane_half(w, in.src[0], lane));
        int e = 0;
        const float m = std::isfinite(x) ? std::frexp(x, &e) : x;
        if (!std::isfinite(x)) e = 0;
        if (op == "v_frexp_mant_f16"_op) write_half(w, in, lane, static_cast<_Float16>(m));
        else write_lane(w, in.dst[0], lane, static_cast<uint16_t>(e));
      });
    }
    break;
  case "v_ldexp_f16"_op.hash:
    if (!(op == "v_ldexp_f16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        write_half(w, in, lane, static_cast<_Float16>(std::ldexp(static_cast<float>(lane_half(w, in.src[0], lane)),
                                                                  static_cast<int16_t>(u(1, lane)))));
      });
    }
    break;
  case "v_cvt_nearest_i32_f32"_op.hash:
    if (!(op == "v_cvt_nearest_i32_f32"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const float x = lane_float(w, in.src[0], lane);
        const double r = std::floor(static_cast<double>(x) + 0.5);
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(std::isnan(r) ? 0 : r <= -2147483648.0 ? INT32_MIN : r >= 2147483647.0 ? INT32_MAX : static_cast<int32_t>(r)));
      });
    }
    break;
  case "v_cvt_off_f32_i4"_op.hash:
    if (!(op == "v_cvt_off_f32_i4"_op)) goto L_ladder_17;
    {
      // The signed 4-bit input over sixteen: the interpolation offsets -0.5 to +0.4375.
      each([&](uint32_t lane) {
        const int32_t n = (static_cast<int32_t>(u(0, lane) & 0xF) ^ 8) - 8;
        write_float(w, in, lane, static_cast<float>(n) / 16.0f);
      });
    }
    break;
  case "v_cvt_norm_i16_f16"_op.hash: case "v_cvt_norm_u16_f16"_op.hash:
    if (!(op == "v_cvt_norm_i16_f16"_op || op == "v_cvt_norm_u16_f16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   static_cast<uint16_t>(norm16(static_cast<double>(lane_half(w, in.src[0], lane)), op == "v_cvt_norm_i16_f16"_op)));
      });
    }
    break;
  case "v_mul_dx9_zero_f32"_op.hash:
    if (!(op == "v_mul_dx9_zero_f32"_op)) goto L_ladder_17;
    {
      // DX9: zero times anything, an infinity or a NaN included, is zero.
      each([&](uint32_t lane) {
        const float x = lane_float(w, in.src[0], lane), y = lane_float(w, in.src[1], lane);
        write_float(w, in, lane, x == 0.0f || y == 0.0f ? 0.0f : x * y);
      });
    }
    break;
  case "v_fma_dx9_zero_f32"_op.hash:
    if (!(op == "v_fma_dx9_zero_f32"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const float x = lane_float(w, in.src[0], lane), y = lane_float(w, in.src[1], lane), z = lane_float(w, in.src[2], lane);
        write_float(w, in, lane, x == 0.0f || y == 0.0f ? z : host_fma(x, y, z));
      });
    }
    break;
  case "v_mullit_f32"_op.hash:
    if (!(op == "v_mullit_f32"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const float x = lane_float(w, in.src[0], lane), y = lane_float(w, in.src[1], lane), z = lane_float(w, in.src[2], lane);
        const float lowest = -std::numeric_limits<float>::max();
        write_float(w, in, lane, (y == lowest || (std::isinf(y) && y < 0) || std::isnan(y) || z <= 0.0f || std::isnan(z)) ? lowest : x * y);
      });
    }
    break;
  case "v_pk_add_bf16"_op.hash: case "v_pk_mul_bf16"_op.hash: case "v_pk_fma_bf16"_op.hash: case "v_pk_min_num_bf16"_op.hash: case "v_pk_max_num_bf16"_op.hash:
    if (!(op == "v_pk_add_bf16"_op || op == "v_pk_mul_bf16"_op || op == "v_pk_fma_bf16"_op ||
               op == "v_pk_min_num_bf16"_op || op == "v_pk_max_num_bf16"_op)) goto L_ladder_17;
    {
      // Each half a bfloat16, worked in double (a product of two is exact there, and a sum nearly always) and
      // rounded once to nearest even.
      each([&](uint32_t lane) {
        uint32_t r = 0;
        for (uint32_t half = 0; half < 2; ++half) {
          const auto bfv = [&](uint32_t k) {
            const float f = as_float(uint32_t{packed_bits(w, in, k, half, lane)} << 16);
            return static_cast<double>(((half ? in.neg_hi : in.neg_lo) >> k) & 1 ? -f : f);
          };
          const double x = bfv(0), y = bfv(1);
          const double v = op == "v_pk_add_bf16"_op ? x + y : op == "v_pk_mul_bf16"_op ? x * y
                           : op == "v_pk_min_num_bf16"_op ? std::fmin(x, y) : op == "v_pk_max_num_bf16"_op ? std::fmax(x, y)
                                                                                                           : host_fma(x, y, bfv(2));
          r |= (to_bf16(static_cast<float>(v)) & 0xFFFFu) << (16 * half);
        }
        write_lane(w, in.dst[0], lane, r);
      });
    }
    break;
  case "v_pk_minimum_f16"_op.hash: case "v_pk_maximum_f16"_op.hash: case "v_pk_minimum3_f16"_op.hash: case "v_pk_maximum3_f16"_op.hash: case "v_pk_min3_num_f16"_op.hash: case "v_pk_max3_num_f16"_op.hash:
    if (!(op == "v_pk_minimum_f16"_op || op == "v_pk_maximum_f16"_op || op == "v_pk_minimum3_f16"_op ||
               op == "v_pk_maximum3_f16"_op || op == "v_pk_min3_num_f16"_op || op == "v_pk_max3_num_f16"_op)) goto L_ladder_17;
    {
      const bool three = name.find("3") != std::string::npos, is_max = name.find("max") != std::string::npos,
                 is_num = name.find("_num") != std::string::npos;
      each([&](uint32_t lane) {
        uint32_t r = 0;
        for (uint32_t half = 0; half < 2; ++half) {
          const auto hb = [&](uint32_t k) {
            return static_cast<uint64_t>(packed_bits(w, in, k, half, lane) ^ ((((half ? in.neg_hi : in.neg_lo) >> k) & 1) ? 0x8000u : 0u));
          };
          uint64_t v;
          if (is_num) {
            const auto num = [&](uint64_t x, uint64_t y) {
              const double fx = static_cast<float>(as_half(static_cast<uint16_t>(x))), fy = static_cast<float>(as_half(static_cast<uint16_t>(y)));
              return as_bits(static_cast<_Float16>(is_max ? num_max(fx, fy) : num_min(fx, fy)));
            };
            v = num(num(hb(0), hb(1)), hb(2));
          } else {
            v = ieee_minmax(hb(0), hb(1), 5, 10, is_max);
            if (three) v = ieee_minmax(v, hb(2), 5, 10, is_max);
          }
          r |= static_cast<uint32_t>(v & 0xFFFF) << (16 * half);
        }
        write_lane(w, in.dst[0], lane, r);
      });
    }
    break;
  case "v_pk_fmac_f16"_op.hash:
    if (!(op == "v_pk_fmac_f16"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const uint32_t d = word(w, in.dst[0], 0, lane);
        uint32_t r = 0;
        for (uint32_t half = 0; half < 2; ++half) {
          const float acc = static_cast<float>(as_half(static_cast<uint16_t>(d >> (16 * half))));
          r |= uint32_t{as_bits(static_cast<_Float16>(nan_fma<0>(packed_half(w, in, 0, half, lane), packed_half(w, in, 1, half, lane), acc)))}
               << (16 * half);
        }
        write_lane(w, in.dst[0], lane, r);
      });
    }
    break;
  case "v_pk_add_max_i16"_op.hash: case "v_pk_add_max_u16"_op.hash: case "v_pk_add_min_i16"_op.hash: case "v_pk_add_min_u16"_op.hash: case "v_pk_max3_i16"_op.hash: case "v_pk_max3_u16"_op.hash: case "v_pk_min3_i16"_op.hash: case "v_pk_min3_u16"_op.hash:
    if (!(op == "v_pk_add_max_i16"_op || op == "v_pk_add_max_u16"_op || op == "v_pk_add_min_i16"_op ||
               op == "v_pk_add_min_u16"_op || op == "v_pk_max3_i16"_op || op == "v_pk_max3_u16"_op ||
               op == "v_pk_min3_i16"_op || op == "v_pk_min3_u16"_op)) goto L_ladder_17;
    {
      // The add saturates (whatever the CLAMP bit says); CLAMP asks instead for the final result to be at least zero.
      const bool is_signed = name.ends_with("_i16"), is_max = name.find("max") != std::string::npos, adds = name.find("add") != std::string::npos;
      each([&](uint32_t lane) {
        uint32_t r = 0;
        for (uint32_t half = 0; half < 2; ++half) {
          const auto at = [&](uint32_t k) -> int64_t {
            const uint16_t v = packed_bits(w, in, k, half, lane);
            return is_signed ? static_cast<int16_t>(v) : v;
          };
          const int64_t lo = is_signed ? -32768 : 0, hi = is_signed ? 32767 : 65535;
          const int64_t x = adds ? std::clamp<int64_t>(at(0) + at(1), lo, hi) : is_max ? std::max(at(0), at(1)) : std::min(at(0), at(1));
          const int64_t y = adds ? at(2) : at(2);
          int64_t v = is_max ? std::max(x, y) : std::min(x, y);
          if (in.clamp && is_signed) v = std::max<int64_t>(v, 0);
          r |= (static_cast<uint32_t>(v) & 0xFFFFu) << (16 * half);
        }
        write_lane(w, in.dst[0], lane, r);
      });
    }
    break;
  case "v_cvt_pk_fp8_f16"_op.hash: case "v_cvt_pk_bf8_f16"_op.hash:
    if (!(op == "v_cvt_pk_fp8_f16"_op || op == "v_cvt_pk_bf8_f16"_op)) goto L_ladder_17;
    {
      // Two halves narrowed, to nearest even, into one half of the destination (op_sel's bit 3 says the high one), the
      // other half kept.
      const F8& t = op == "v_cvt_pk_fp8_f16"_op ? fp8() : bf8();
      each([&](uint32_t lane) {
        const uint32_t x = lane_src(w, in.src[0], lane);
        const auto half_at = [&](uint32_t sh) {
          float f = static_cast<float>(as_half(static_cast<uint16_t>(x >> sh)));
          if (in.src[0].abs) f = std::fabs(f);
          return in.src[0].neg ? -f : f;
        };
        const uint32_t two = float_to_f8(half_at(0), t, in.clamp, nullptr, fp16_ovfl(w, in)) | float_to_f8(half_at(16), t, in.clamp, nullptr, fp16_ovfl(w, in)) << 8;
        const uint32_t was = w.vgpr[in.dst[0].index][lane];
        write_lane(w, in.dst[0], lane, in.op_sel & 8 ? (was & 0xFFFFu) | two << 16 : (was & 0xFFFF0000u) | two);
      });
    }
    break;
  case "v_cvt_sr_fp8_f16"_op.hash: case "v_cvt_sr_bf8_f16"_op.hash:
    if (!(op == "v_cvt_sr_fp8_f16"_op || op == "v_cvt_sr_bf8_f16"_op)) goto L_ladder_17;
    {
      // Stochastic rounding, as the ISA has it: the second source's top bits (seven for fp8, eight for bf8) are added to
      // the half's ten mantissa bits, wrapping, and the result narrowed to nearest even into the byte op_sel's bits 3:2 name.
      const bool is_fp8 = op == "v_cvt_sr_fp8_f16"_op;
      const F8& t = is_fp8 ? fp8() : bf8();
      const uint32_t at = 8 * ((in.op_sel >> 2) & 3);
      each([&](uint32_t lane) {
        uint32_t h = lane_src(w, in.src[0], lane) & 0xFFFFu;
        if (in.src[0].abs) h &= 0x7FFFu;
        if (in.src[0].neg) h ^= 0x8000u;
        const uint32_t seed = lane_src(w, in.src[1], lane) >> (is_fp8 ? 25 : 24);
        const uint32_t m = ((h & 0x3FFu) + seed) & 0x3FFu;
        const float f = static_cast<float>(as_half(static_cast<uint16_t>((h & 0xFC00u) | m)));
        const uint32_t b = float_to_f8(f, t, in.clamp, nullptr, fp16_ovfl(w, in));
        const uint32_t was = w.vgpr[in.dst[0].index][lane];
        write_lane(w, in.dst[0], lane, (was & ~(0xFFu << at)) | b << at);
      });
    }
    break;
  case "v_cvt_sr_pk_bf16_f32"_op.hash:
    if (!(op == "v_cvt_sr_pk_bf16_f32"_op)) goto L_ladder_17;
    {
      // The seed's halves are added to the floats' bits and the top half of each sum kept: a truncation, after the add.
      each([&](uint32_t lane) {
        const uint32_t seed = u(2, lane);
        const uint32_t lo = as_bits(lane_float(w, in.src[0], lane)) + (seed & 0xFFFFu);
        const uint32_t hi = as_bits(lane_float(w, in.src[1], lane)) + (seed >> 16);
        write_lane(w, in.dst[0], lane, (lo >> 16) | (hi & 0xFFFF0000u));
      });
    }
    break;
  case "v_cvt_sr_pk_f16_f32"_op.hash:
    if (!(op == "v_cvt_sr_pk_f16_f32"_op)) goto L_ladder_17;
    {
      each([&](uint32_t lane) {
        const uint32_t seed = u(2, lane);
        const float lo = as_float(as_bits(lane_float(w, in.src[0], lane)) + (seed & 0xFFFFu));
        const float hi = as_float(as_bits(lane_float(w, in.src[1], lane)) + (seed >> 16));
        write_lane(w, in.dst[0], lane, uint32_t{as_bits(static_cast<_Float16>(lo))} | uint32_t{as_bits(static_cast<_Float16>(hi))} << 16);
      });
    }
    break;
  case "v_fma_mix_f32_bf16"_op.hash: case "v_fma_mixlo_bf16"_op.hash: case "v_fma_mixhi_bf16"_op.hash:
    if (!(op == "v_fma_mix_f32_bf16"_op || op == "v_fma_mixlo_bf16"_op || op == "v_fma_mixhi_bf16"_op)) goto L_ladder_17;
    {
      // As the half forms: each source a float, or -- where its op_sel_hi bit is set -- the bfloat16 half op_sel names;
      // the "mix" forms read neg_hi as an absolute value.
      each([&](uint32_t lane) {
        const auto source = [&](uint32_t k) {
          const Operand& o = in.src[k];
          if (!((in.op_sel_hi >> k) & 1)) return lane_float(w, o, lane);   // (which applies the modifiers itself)
          float f = as_float((lane_src(w, o, lane) >> (((in.op_sel >> k) & 1) ? 16 : 0) & 0xFFFFu) << 16);
          if (o.abs) f = std::fabs(f);
          return o.neg ? -f : f;
        };
        const float m0 = source(0), m1 = source(1), m2 = source(2);
        float r = nan_fma<0>(m0, m1, m2);   // (with NaNs among them, m0 first and then m1 and m2: what libm gave std::fma(m1, m0, m2), spelled out so that no build swaps it)
        if (in.clamp) r = clamp01(r);
        if (op == "v_fma_mix_f32_bf16"_op) {
          write_lane(w, in.dst[0], lane, as_bits(r));
          return;
        }
        const uint32_t bits = to_bf16(r);
        const uint32_t was = w.vgpr[in.dst[0].index][lane];
        w.vgpr[in.dst[0].index][lane] = op == "v_fma_mixlo_bf16"_op ? (was & 0xFFFF0000u) | bits : (was & 0x0000FFFFu) | bits << 16;
      });
    }
    break;
  case "v_fmamk_f64"_op.hash: case "v_fmaak_f64"_op.hash:
    if (!(op == "v_fmamk_f64"_op || op == "v_fmaak_f64"_op)) goto L_ladder_17;
    {
      // A double multiply-add with a 64-bit constant: s0 * K + s1 (fmamk), or s0 * s1 + K (fmaak); the sources come in
      // that order either way, the constant in its place.
      each([&](uint32_t lane) {
        write_double(w, in, lane, host_fma(lane_double(w, in.src[0], lane), lane_double(w, in.src[1], lane), lane_double(w, in.src[2], lane)));
      });
    }
    break;
  case "v_cubeid_f32"_op.hash: case "v_cubesc_f32"_op.hash: case "v_cubetc_f32"_op.hash: case "v_cubema_f32"_op.hash:
    if (!(op == "v_cubeid_f32"_op || op == "v_cubesc_f32"_op || op == "v_cubetc_f32"_op || op == "v_cubema_f32"_op)) goto L_ladder_17;
    {
      // The cube-face instructions, as the ISA has them: the face a direction (x, y, z) points at, a coordinate on it, and
      // twice the major axis.
      each([&](uint32_t lane) {
        const float x = lane_float(w, in.src[0], lane), y = lane_float(w, in.src[1], lane), z = lane_float(w, in.src[2], lane);
        const bool z_major = std::fabs(z) >= std::fabs(x) && std::fabs(z) >= std::fabs(y), y_major = !z_major && std::fabs(y) >= std::fabs(x);
        float r;
        if (op == "v_cubeid_f32"_op) r = z_major ? (z < 0 ? 5.0f : 4.0f) : y_major ? (y < 0 ? 3.0f : 2.0f) : (x < 0 ? 1.0f : 0.0f);
        else if (op == "v_cubesc_f32"_op) r = z_major ? (z < 0 ? -x : x) : y_major ? x : (x < 0 ? z : -z);
        else if (op == "v_cubetc_f32"_op) r = z_major ? -y : y_major ? (y < 0 ? -z : z) : -y;
        else r = (z_major ? z : y_major ? y : x) * 2.0f;
        write_float(w, in, lane, r);
      });
    }
    break;
  case "v_perm_pk16_b4_u4"_op.hash: case "v_perm_pk16_b6_u4"_op.hash: case "v_perm_pk16_b8_u4"_op.hash:
    if (!(op == "v_perm_pk16_b4_u4"_op || op == "v_perm_pk16_b6_u4"_op || op == "v_perm_pk16_b8_u4"_op)) goto L_ladder_17;
    {
      // Sixteen lookups in a table of sixteen 4-, 6- or 8-bit entries, each by a 4-bit index of the third source's 64: the
      // table is the first source over the second (the first the more significant), and the result 16 entries wide.
      const uint32_t width = op == "v_perm_pk16_b4_u4"_op ? 4 : op == "v_perm_pk16_b6_u4"_op ? 6 : 8;
      each([&](uint32_t lane) {
        uint32_t table[4] = {}, result[4] = {};
        if (width == 4) {
          table[0] = u(1, lane);
          table[1] = u(0, lane);
        } else if (width == 6) {
          const uint64_t lo = u64(1, lane);
          table[0] = static_cast<uint32_t>(lo), table[1] = static_cast<uint32_t>(lo >> 32), table[2] = u(0, lane);
        } else {
          const uint64_t lo = u64(1, lane), hi = u64(0, lane);
          table[0] = static_cast<uint32_t>(lo), table[1] = static_cast<uint32_t>(lo >> 32);
          table[2] = static_cast<uint32_t>(hi), table[3] = static_cast<uint32_t>(hi >> 32);
        }
        const uint64_t index = u64(2, lane);
        const auto bit = [](const uint32_t* v, uint32_t pos) { return (v[pos / 32] >> (pos % 32)) & 1u; };
        for (uint32_t i = 0; i < 16; ++i) {
          const uint32_t from = static_cast<uint32_t>((index >> (4 * i)) & 15) * width;
          for (uint32_t b = 0; b < width; ++b) result[(i * width + b) / 32] |= bit(table, from + b) << ((i * width + b) % 32);
        }
        for (uint32_t k = 0; k < width / 2; ++k) set_word(w, in.dst[0], k, lane, result[k]);
      });
    }
    break;
  default: L_ladder_17:
    {
          return false;
        }
    break;
}
    return true;
  }

  bool rdna_alu(Wave& w, const Inst& in, const OpName& op_in) {
    // The name without its _e32 or _e64 (no copy: a view of the instruction's own).
    std::string_view name = op_in.view();
    if (name.size() > 4 && (name.compare(name.size() - 4, 4, "_e32") == 0 || name.compare(name.size() - 4, 4, "_e64") == 0))
      name.remove_suffix(4);
    const OpName op(name, name.size() == op_in.size() ? op_in.hash() : name_hash(name));
    const auto each = [&](auto&& body) {
      for (uint32_t lane = 0; lane < kLanes; ++lane)
        if (w.exec >> lane & 1) body(lane);
    };
    const auto src = [&](uint32_t k, uint32_t lane) { return lane_src(w, in.src[k], lane); };
    const auto u16 = [&](uint32_t k, uint32_t lane) { return static_cast<uint16_t>(src(k, lane)); };
    const auto i16 = [&](uint32_t k, uint32_t lane) { return static_cast<int16_t>(src(k, lane)); };
    const auto f32 = [&](uint32_t k, uint32_t lane) { return lane_float(w, in.src[k], lane); };
    const auto i32 = [&](uint32_t k, uint32_t lane) { return static_cast<int32_t>(src(k, lane)); };
    switch (op.hash()) {
  case "v_fma_dx9_zero_f32"_op.hash: case "v_fmac_dx9_zero_f32"_op.hash:
    if (!(op == "v_fma_dx9_zero_f32"_op || op == "v_fmac_dx9_zero_f32"_op)) goto L_ladder_14;
    {
      // gfx1030's v_fma_legacy_f32 and v_fmac_legacy_f32 (the decoder knows them by gfx11's names; gfx11 and gfx1250 are left as they were):
      // "0.0 * x = 0.0" (RDNA2 guide), the product of a zero and anything, an infinity or a NaN included, a +0, then the addend added (an
      // RX 6800 and an RX 6700 XT, test_amd_gcn_nan2: 0 * NaN + -0 is +0, a NaN addend the NaN rule's, rdna2_nan).
      if (in.arch != gcn::Target::Gfx1030) goto L_ladder_14;   // (as before: the other targets do not run them here)
      each([&](uint32_t lane) {
        const float x = f32(0, lane), y = f32(1, lane);
        const float z = op == "v_fmac_dx9_zero_f32"_op ? as_float(lane_src(w, in.dst[0], lane)) : f32(2, lane);
        write_float(w, in, lane, x == 0.0f || y == 0.0f ? 0.0f + z : host_fma(x, y, z));
      });
    }
    break;
  case "v_and_b16"_op.hash: case "v_or_b16"_op.hash: case "v_xor_b16"_op.hash:
    if (!(op == "v_and_b16"_op || op == "v_or_b16"_op || op == "v_xor_b16"_op)) goto L_ladder_14;
    {
      each([&](uint32_t lane) {
        const uint16_t a = u16(0, lane), b = u16(1, lane);
        write_lane(w, in.dst[0], lane, op == "v_and_b16"_op ? a & b : op == "v_or_b16"_op ? a | b : a ^ b);
      });
    }
    break;
  case "v_not_b16"_op.hash:
    if (!(op == "v_not_b16"_op)) goto L_ladder_14;
    {
      each([&](uint32_t lane) { write_lane(w, in.dst[0], lane, static_cast<uint16_t>(~u16(0, lane))); });
    }
    break;
  case "v_cndmask_b16"_op.hash:
    if (!(op == "v_cndmask_b16"_op)) goto L_ladder_14;
    {
      // The lane's bit of the mask (src2) picks the second source.
      const uint64_t cond = scalar(w, in.src[2]);
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, lane_bits(w, (cond >> lane) & 1 ? in.src[1] : in.src[0], lane) & 0xFFFF);
      });
    }
    break;
  case "v_permlane16_b32"_op.hash: case "v_permlanex16_b32"_op.hash:
    if (!(op == "v_permlane16_b32"_op || op == "v_permlanex16_b32"_op)) goto L_ladder_14;
    {
      // Each lane of a row of 16 reads the lane of its row (permlane16) or of
      // the other row of its pair (permlanex16) that its 4 bits of the
      // 64-bit selector {src2, src1} name. A source lane that is off is read
      // anyway where op_sel's first bit (FI) says so; otherwise the lane
      // gets zero where its second (BOUND_CTRL) says so, and keeps its value
      // where neither does.
      const uint64_t sel = (scalar(w, in.src[1]) & 0xFFFFFFFFu) | (scalar(w, in.src[2]) & 0xFFFFFFFFu) << 32;
      const bool fi = in.op_sel & 1, bound = (in.op_sel >> 1) & 1;
      const bool cross = op == "v_permlanex16_b32"_op;
      uint32_t from[kLanes];
      for (uint32_t lane = 0; lane < kLanes; ++lane) from[lane] = lane_src(w, in.src[0], lane);
      each([&](uint32_t lane) {
        const uint32_t row = lane / 16 ^ (cross ? 1 : 0);
        const uint32_t s = row * 16 + static_cast<uint32_t>((sel >> (4 * (lane % 16))) & 0xF);
        if (fi || (w.exec >> s & 1)) write_lane(w, in.dst[0], lane, from[s]);
        else if (bound) write_lane(w, in.dst[0], lane, 0);
      });
    }
    break;
  case "v_permlane16_var_b32"_op.hash: case "v_permlanex16_var_b32"_op.hash:
    if (!(op == "v_permlane16_var_b32"_op || op == "v_permlanex16_var_b32"_op)) goto L_ladder_14;
    {
      // gfx1250: the same gather within a row (or across the pair of rows), the lane to read chosen per lane, by
      // the low four bits of its second source. Every lane is read, on or off, as the ISA's pseudocode has it.
      const bool cross = op == "v_permlanex16_var_b32"_op;
      uint32_t from[kLanes];
      for (uint32_t lane = 0; lane < kLanes; ++lane) from[lane] = lane_src(w, in.src[0], lane);
      each([&](uint32_t lane) {
        const uint32_t row = lane / 16 ^ (cross ? 1 : 0);
        write_lane(w, in.dst[0], lane, from[row * 16 + (lane_src(w, in.src[1], lane) & 0xF)]);
      });
    }
    break;
  case "v_permlane_bcast_b32"_op.hash: case "v_permlane_up_b32"_op.hash: case "v_permlane_down_b32"_op.hash: case "v_permlane_xor_b32"_op.hash:
    if (!(op == "v_permlane_bcast_b32"_op || op == "v_permlane_up_b32"_op || op == "v_permlane_down_b32"_op ||
               op == "v_permlane_xor_b32"_op)) goto L_ladder_14;
    {
      // gfx1250's group permutes: the lanes are cut into groups of S2 (a power of two), and each group takes, from the
      // lane S1 names (bcast), from S1 lanes below it (up) or above it (down) with the ends keeping their own, or from
      // the lane S1 xor-ed in within the group (xor). Every lane is read, on or off; only the lanes that are on are
      // written. A group width that is not a power of two is undefined in the ISA, and is refused here.
      const uint32_t width = static_cast<uint32_t>(scalar(w, in.src[2])), wave = w.lanes;
      if (width == 0 || width > wave || (width & (width - 1)) != 0)
        throw Error::make(Err::InvalidValue, in.name, " with a lane group width of ", width,
                          ", which must be a power of two no larger than the wave: the ISA leaves it undefined");
      const uint32_t s1 = static_cast<uint32_t>(scalar(w, in.src[1]));
      uint32_t from[kLanes], got[kLanes];
      for (uint32_t lane = 0; lane < kLanes; ++lane) from[lane] = lane_src(w, in.src[0], lane);
      for (uint32_t lane = 0; lane < wave; ++lane) {
        const uint32_t base = lane / width * width, j = lane - base;
        uint32_t src = lane;
        if (op == "v_permlane_bcast_b32"_op) {
          src = base + ((s1 & 63) & (width - 1));
        } else if (op == "v_permlane_up_b32"_op) {
          const uint32_t delta = std::min(s1, width);
          src = j < delta ? lane : lane - delta;
        } else if (op == "v_permlane_down_b32"_op) {
          const uint32_t delta = std::min(s1, width);
          src = j + delta < width ? lane + delta : lane;
        } else if (s1 < wave) {
          src = lane ^ (s1 & 63);
          if (src >= base + width) src = lane;
        }
        got[lane] = from[src];
      }
      each([&](uint32_t lane) { write_lane(w, in.dst[0], lane, got[lane]); });
    }
    break;
  case "v_permlane_idx_gen_b32"_op.hash:
    if (!(op == "v_permlane_idx_gen_b32"_op)) goto L_ladder_14;
    {
      // The byte address ds_bpermute wants for a lane's pick (S0, taken within its group of S1 lanes).
      const uint32_t mask = static_cast<uint32_t>(scalar(w, in.src[1])) - 1;
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, (((lane_src(w, in.src[0], lane) & 63) & mask) + (lane & ~mask)) << 2);
      });
    }
    break;
  case "v_mad_u16"_op.hash: case "v_mad_i16"_op.hash:
    if (!(op == "v_mad_u16"_op || op == "v_mad_i16"_op)) goto L_ladder_14;
    {
      each([&](uint32_t lane) {
        if (in.clamp) {   // CLAMP "supports saturation" (CDNA3 and CDNA4 guides, 6.5; an RX 6800 saturates too)
          const int64_t v = op == "v_mad_u16"_op ? int64_t{u16(0, lane)} * u16(1, lane) + u16(2, lane)
                                                 : int64_t{i16(0, lane)} * i16(1, lane) + i16(2, lane);
          write_lane(w, in.dst[0], lane, static_cast<uint16_t>(op == "v_mad_u16"_op ? std::min<int64_t>(v, 65535) : std::clamp<int64_t>(v, -32768, 32767)));
          return;
        }
        const uint32_t v = op == "v_mad_u16"_op ? static_cast<uint32_t>(u16(0, lane)) * u16(1, lane) + u16(2, lane)
                                                : static_cast<uint32_t>(i16(0, lane) * i16(1, lane) + i16(2, lane));
        write_lane(w, in.dst[0], lane, v & 0xFFFF);
      });
    }
    break;
  case "v_fmac_f16"_op.hash: case "v_fmaak_f16"_op.hash: case "v_fmamk_f16"_op.hash:
    if (!(op == "v_fmac_f16"_op || op == "v_fmaak_f16"_op || op == "v_fmamk_f16"_op)) goto L_ladder_14;
    {
      // fmac: the destination is the addend; fmaak: the constant is; fmamk:
      // the constant is the second factor.
      each([&](uint32_t lane) {
        const float a = static_cast<float>(lane_half(w, in.src[0], lane));
        float b, c;
        if (op == "v_fmamk_f16"_op) {
          b = static_cast<float>(lane_half(w, in.src[1], lane));
          c = static_cast<float>(lane_half(w, in.src[2], lane));
          // (the operands are a, K, c: a * K + c)
        } else {
          b = static_cast<float>(lane_half(w, in.src[1], lane));
          if (op == "v_fmaak_f16"_op) {
            c = static_cast<float>(lane_half(w, in.src[2], lane));
          } else {
            Operand d = in.dst[0];
            d.sel = d.half ? (d.hi ? 5 : 4) : 6;
            c = static_cast<float>(lane_half(w, d, lane));
          }
        }
        // v_mac_f16 on the CDNA chips is the MAD form (mad_f16_rounds_twice_, see gfx9_added_alu): the product rounded to a half
        // before the add. A half's product is exact in a float, so rounding it to a half is the one rounding.
        if (mad_f16_rounds_twice_) {
          const float p = static_cast<float>(static_cast<_Float16>(nan_mul<0>(a, b)));
          write_half(w, in, lane, static_cast<_Float16>(nan_add<0>(p, c)));
        } else {
          write_half(w, in, lane, static_cast<_Float16>(nan_fma<2>(a, b, c)));
        }
      });
    }
    break;
  case "v_maxmin_f32"_op.hash: case "v_minmax_f32"_op.hash:
    if (!(op == "v_maxmin_f32"_op || op == "v_minmax_f32"_op)) goto L_ladder_14;
    {
      // Two steps, each the IEEE-style min or max of two.
      each([&](uint32_t lane) {
        const float ab = op == "v_maxmin_f32"_op ? libm_fmaxf(f32(0, lane), f32(1, lane)) : libm_fminf(f32(0, lane), f32(1, lane));
        write_float(w, in, lane, op == "v_maxmin_f32"_op ? libm_fminf(ab, f32(2, lane)) : libm_fmaxf(ab, f32(2, lane)));
      });
    }
    break;
  case "v_maxmin_i32"_op.hash: case "v_minmax_i32"_op.hash: case "v_maxmin_u32"_op.hash: case "v_minmax_u32"_op.hash:
    if (!(op == "v_maxmin_i32"_op || op == "v_minmax_i32"_op || op == "v_maxmin_u32"_op || op == "v_minmax_u32"_op)) goto L_ladder_14;
    {
      const bool max_first = op == "v_maxmin_i32"_op || op == "v_maxmin_u32"_op;
      const bool is_signed = op == "v_maxmin_i32"_op || op == "v_minmax_i32"_op;
      each([&](uint32_t lane) {
        uint32_t v;
        if (is_signed) {
          const int32_t ab = max_first ? std::max(i32(0, lane), i32(1, lane)) : std::min(i32(0, lane), i32(1, lane));
          v = static_cast<uint32_t>(max_first ? std::min(ab, i32(2, lane)) : std::max(ab, i32(2, lane)));
        } else {
          const uint32_t ab = max_first ? std::max(src(0, lane), src(1, lane)) : std::min(src(0, lane), src(1, lane));
          v = max_first ? std::min(ab, src(2, lane)) : std::max(ab, src(2, lane));
        }
        write_lane(w, in.dst[0], lane, v);
      });
    }
    break;
  default: L_ladder_14:
    if (op.rfind("v_s_", 0) == 0) {
          // RDNA4's transcendentals on a scalar, into a scalar register: the
          // vector unit's reciprocal, square root, exponent and logarithm, once.
          // (A 16-bit one reads and writes the low half.)
          const bool half = op.rfind("_f16") == op.size() - 4;
          const uint32_t raw = static_cast<uint32_t>(scalar(w, in.src[0]));
          double x;
          if (half) {
            _Float16 h;
            const uint16_t b16 = static_cast<uint16_t>(raw);
            std::memcpy(&h, &b16, 2);
            x = static_cast<double>(h);
          } else {
            x = as_float(raw);
          }
          if (in.src[0].neg) x = -x;
          if (in.src[0].abs) x = std::fabs(x);
          const std::string f = op.substr(4, op.size() - 8);   // exp, log, rcp, rsq, sqrt
          const double r = f == "exp" ? std::exp2(x) : f == "log" ? std::log2(x) : f == "rcp" ? 1.0 / x
                           : f == "rsq" ? 1.0 / std::sqrt(x) : f == "sqrt" ? std::sqrt(x)
                           : throw Error::make(Err::Unsupported, in.name, " is decoded but not implemented");
          if (half) {
            const _Float16 h = static_cast<_Float16>(nan_made_of(r, x));
            uint16_t b16;
            std::memcpy(&b16, &h, 2);
            write_scalar(w, in.dst[0], b16);
          } else {
            write_scalar(w, in.dst[0], as_bits(static_cast<float>(nan_made_of(r, x))));
          }
        } else if (in.arch == gcn::Target::Gfx1250 && (op.rfind("v_wmma_", 0) == 0 || op.rfind("v_swmmac_", 0) == 0)) {
          wmma1250(w, in, op);
        } else if (op.rfind("v_wmma_", 0) == 0) {
          wmma(w, in, op);
        } else {
      switch (op.hash()) {
        case "v_xor3_b32"_op.hash:
          if (!(op == "v_xor3_b32"_op)) goto L_ladder_15;
          {
            each([&](uint32_t lane) { write_lane(w, in.dst[0], lane, src(0, lane) ^ src(1, lane) ^ src(2, lane)); });
          }
          break;
        case "v_movrels_b32"_op.hash: case "v_movreld_b32"_op.hash: case "v_movrelsd_b32"_op.hash:
          if (!(op == "v_movrels_b32"_op || op == "v_movreld_b32"_op || op == "v_movrelsd_b32"_op)) goto L_ladder_15;
          {
            // Relative addressing: M0 moves the source register (movrels), the
            // destination (movreld) or both on.
            const uint32_t by = w.m0;
            each([&](uint32_t lane) {
              const uint32_t from = in.src[0].index + (op == "v_movreld_b32"_op ? 0 : by);
              const uint32_t to = in.dst[0].index + (op == "v_movrels_b32"_op ? 0 : by);
              if (from >= kVgprs || to >= kVgprs) throw Error::make(Err::InvalidValue, op, " past the vector registers");
              w.vgpr[to][lane] = in.src[0].kind == OperandKind::Vgpr ? w.vgpr[from][lane] : src(0, lane);
            });
          }
          break;
        default: L_ladder_15:
          {
                return false;
              }
          break;
      }
    }
    break;
}
    return true;
  }

  // RDNA's matrix instructions (v_wmma_*): D = A x B + C for one 16x16 tile
  // across a wave32, as AMD lays it out.
  //   gfx11: lane l holds row l % 16 of A and column l % 16 of B, all of K
  //     (the two halves of the wave hold the same, and the first is read);
  //     register i of lane l is D[2i + l / 16][l % 16]; a 16-bit result goes
  //     to the half of each register OP_SEL's bit 2 names.
  //   gfx12: lane l holds row (column) l % 16 and half of K, the half l / 16;
  //     element i of lane l is D[i + 8 * (l / 16)][l % 16], 16-bit results
  //     two to a register.
  // The integer forms read their inputs signed where NEG's bit for them is
  // set, and CLAMP saturates; gfx12's 8-bit floats are the OCP formats. Each
  // output's products and addend are summed exactly (double) and rounded once.
  // RDNA3 and RDNA4's v_wmma_*, a whole tile at a time (wmma_reference is the element-at-a-time version). The same layouts, the
  // same widening, every output a double sum of its products in order of k and rounded once (or the exact integer sum, saturated
  // where CLAMP says); the operands are decoded once, by type, instead of by comparing the type's name for every element.
  // Where each lane's run of K goes in WMMA's tiles (16 rows of K, as the float tiles are laid out), for gfx11 (the first 16 lanes hold
  // a row (column) each, all of K) and gfx12 (32 lanes, two halves of K): `a` the double of A's run, `b` of B's, `pair` the dword of an
  // integer B tile (pairs of K) a lane's first pair is.
  struct WmmaPlace {
    uint32_t a[32], b[32], pair[32];
  };
  static const WmmaPlace& wmma_place(bool g12, uint32_t K) {
    static const auto tables = [] {
      std::array<std::array<WmmaPlace, 33>, 2> t{};   // [g12][K]
      for (uint32_t g = 0; g < 2; ++g)
        for (uint32_t k = 2; k <= 32; k += 2)
          for (uint32_t l = 0; l < 32; ++l) {
            const uint32_t rc = l % 16, k0 = g ? l / 16 * (k / 2) : 0;
            t[g][k].a[l] = rc * k + k0, t[g][k].b[l] = k0 * 16 + rc, t[g][k].pair[l] = k0 / 2 * 16 + rc;
          }
      return t;
    }();
    return tables[g12][K];
  }
  bool wmma_fast(Wave& w, const Inst& in, const OpName& op) {
    constexpr int kWmmaOrder = WMMA_ORDER;
    if (w.lanes != 32 || static_cast<uint32_t>(w.exec) != 0xFFFFFFFFu) return false;
    const bool g12 = gcn::is_gfx12(in.arch);
    const std::string_view name = op.view();   // v_wmma_<out>_16x16x<K>_<a>[_<b>]
    const size_t out_end = name.find('_', 7), shape_at = name.find("16x16x");
    if (out_end == std::string_view::npos || shape_at == std::string_view::npos) return false;
    const std::string_view out = name.substr(7, out_end - 7);
    uint32_t K = 0;
    size_t at = shape_at + 6;
    for (; at < name.size() && name[at] >= '0' && name[at] <= '9'; ++at) K = K * 10 + static_cast<uint32_t>(name[at] - '0');
    const std::string_view types = name.substr(at + 1);   // "f16", "iu8", "fp8_bf8", ...
    const size_t us = types.find('_');
    const std::string_view ta = types.substr(0, us), tb = us == std::string_view::npos ? ta : types.substr(us + 1);
    const bool is_int = out == "i32", half_out = out == "f16" || out == "bf16";
    if (!is_int && out != "f32" && !half_out) return false;
    const bool out_bf16 = out == "bf16", out_f32 = out == "f32";
    if (K == 0 || K > 32 || (K & 1)) return false;
    // (a signed 8- or 4-bit input is read as an unsigned 32-bit value, which only a saturating sum can tell from a signed one)
    if (is_int && in.clamp && ((in.neg_lo & 1) || ((in.neg_lo >> 1) & 1))) return false;
    const uint32_t per_lane = g12 ? K / 2 : K;
    // The element type of a source: its kind (as matrix_elem names it), width in bits, and for the 8-bit floats the table.
    struct Ty {
      char kind;
      uint32_t bits;
    };
    const bool a_signed = in.neg_lo & 1, b_signed = (in.neg_lo >> 1) & 1;
    const auto type_of = [&](std::string_view t, bool sg) -> Ty {
      if (t == "f16") return {'h', 16};
      if (t == "bf16") return {'b', 16};
      if (t == "fp8") return {'e', 8};
      if (t == "bf8") return {'g', 8};
      if (t == "iu8") return {sg ? 'c' : 'u', 8};
      if (t == "iu4") return {sg ? 'm' : 'n', 4};
      return {0, 0};
    };
    const Ty A = type_of(ta, a_signed), B = type_of(tb, b_signed);
    if (!A.kind || !B.kind) return false;
    if ((A.kind == 'c' || A.kind == 'u' || A.kind == 'm' || A.kind == 'n') != is_int ||
        (B.kind == 'c' || B.kind == 'u' || B.kind == 'm' || B.kind == 'n') != is_int)
      return false;
    const uint32_t aregs = (per_lane * A.bits + 31) / 32, bregs = (per_lane * B.bits + 31) / 32;
    if (aregs > 16 || bregs > 16) return false;
    const Operand& ao = in.src[0];
    const Operand& bo = in.src[1];
    const Operand& co = in.src[2];
    const Operand& dst = in.dst[0];
    const auto vg = [&](const Operand& o, uint32_t n) { return o.kind == OperandKind::Vgpr && size_t{o.index} + n <= w.vgpr.r.size(); };
    if (!vg(ao, aregs) || !vg(bo, bregs) || !vg(dst, 8) || (co.kind == OperandKind::Vgpr && !vg(co, 8))) return false;
    MatrixSrc sa, sb;
    for (uint32_t k = 0; k < aregs; ++k) sa.rows[k] = w.vgpr.r[ao.index + k].data();
    for (uint32_t k = 0; k < bregs; ++k) sb.rows[k] = w.vgpr.r[bo.index + k].data();
    sa.lut = A.kind == 'e' ? small_float_table(kOcpFp8) : A.kind == 'g' ? small_float_table(kOcpBf8) : nullptr;
    sb.lut = B.kind == 'e' ? small_float_table(kOcpFp8) : B.kind == 'g' ? small_float_table(kOcpBf8) : nullptr;
    // Where C and D are: D[row][col] is in lane `lane`, register `reg`, and (for 16-bit results) half `half`.
    const bool high = (in.op_sel >> 2) & 1;
    const auto place = [&](uint32_t row, uint32_t col, uint32_t* lane, uint32_t* reg, uint32_t* half) {
      if (g12) {
        *lane = col + 16 * (row / 8);
        const uint32_t i = row % 8;
        *reg = half_out ? i / 2 : i;
        *half = half_out ? i % 2 : 0;
      } else {
        *lane = col + 16 * (row % 2);
        *reg = row / 2;
        *half = half_out && high ? 1 : 0;
      }
    };
    // Each row of D is 16 consecutive lanes (`lane0` on) of one register (and one half of it): the lanes' columns, in order.
    struct RowAt {
      uint32_t lane0, reg, half;
    } rowat[16];
    for (uint32_t row = 0; row < 16; ++row) place(row, 0, &rowat[row].lane0, &rowat[row].reg, &rowat[row].half);
    double cd[256];
    int32_t ci[256];   // (the integer forms' C, as it is)
    for (uint32_t row = 0; row < 16; ++row) {
      double* const d = cd + row * 16;
      if (co.kind != OperandKind::Vgpr) {
        const double c = co.kind == OperandKind::InlineFloat ? co.fvalue : static_cast<double>(static_cast<int32_t>(scalar(w, co)));
        if (is_int) std::fill(ci + row * 16, ci + row * 16 + 16, static_cast<int32_t>(static_cast<int64_t>(c)));
        else std::fill(d, d + 16, c);
        continue;
      }
      const uint32_t* const v = w.vgpr.r[co.index + rowat[row].reg].data() + rowat[row].lane0;
      const uint32_t half = rowat[row].half;
      if (out_f32) run_f32_to_f64(d, v, 16);
      else if (is_int) std::memcpy(ci + row * 16, v, 64);
      else if (out_bf16) for (uint32_t col = 0; col < 16; ++col) d[col] = static_cast<double>(as_float((half ? v[col] >> 16 : v[col] & 0xFFFF) << 16));
      else for (uint32_t col = 0; col < 16; ++col) d[col] = half_bits_to_double(static_cast<uint16_t>(half ? v[col] >> 16 : v[col]));
    }
    // (the destination's registers beyond its width are not written)
    const uint32_t regs = dst.width;
    // A[row][k] is element k % per_lane of lane row (+ 16 for the second half of k on gfx12); B[k][col] likewise.
    const auto lane_of = [&](uint32_t rc, uint32_t k) { return g12 ? rc + 16 * (k / per_lane) : rc; };
    const auto elem_of = [&](uint32_t k) { return g12 ? k % per_lane : k; };
    if (is_int) {
      std::array<int16_t, 16 * 32> ia, bi;
      const auto fill = [&](const MatrixSrc& src, char kind, bool as_a) {
        for (uint32_t rc = 0; rc < 16; ++rc)
          for (uint32_t k = 0; k < K; ++k) {
            const uint32_t l = lane_of(rc, k), e = elem_of(k);
            double v;
            switch (kind) {
              case 'c': v = matrix_elem<'c'>(src, e, l); break;
              case 'u': v = matrix_elem<'u'>(src, e, l); break;
              case 'm': v = matrix_elem<'m'>(src, e, l); break;
              default: v = matrix_elem<'n'>(src, e, l); break;
            }
            if (as_a) ia[rc * K + k] = static_cast<int16_t>(v);
            else bi[((k >> 1) * 16 + rc) * 2 + (k & 1)] = static_cast<int16_t>(v);
          }
      };
      const WmmaPlace& place_tab = wmma_place(g12, K);
      const uint32_t nl = g12 ? 32 : 16;
      if ((A.kind == 'c' || A.kind == 'u') && per_lane % 4 == 0 && (B.kind == 'c' || B.kind == 'u')) {   // (8-bit inputs: widened in registers)
        if (A.kind == 'c') matrix_decode_a_i8<true>(sa, place_tab.a, nl, per_lane, ia.data());
        else matrix_decode_a_i8<false>(sa, place_tab.a, nl, per_lane, ia.data());
        if (B.kind == 'c') matrix_decode_b_i8<true>(sb, place_tab.pair, nl, per_lane, 16, bi.data());
        else matrix_decode_b_i8<false>(sb, place_tab.pair, nl, per_lane, 16, bi.data());
      } else {
        fill(sa, A.kind, true);
        fill(sb, B.kind, false);
      }
      int32_t dots[256];
      mfma_tile_int(16, 16, K, ia.data(), bi.data(), dots);
      for (uint32_t row = 0; row < 16; ++row) {
        if (rowat[row].reg >= regs) continue;
        uint32_t* const o = w.vgpr.r[dst.index + rowat[row].reg].data() + rowat[row].lane0;
        if (!in.clamp) {   // (the sum wraps)
          run_add_words(o, ci + row * 16, dots + row * 16, 16);
          continue;
        }
        for (uint32_t col = 0; col < 16; ++col) {
          const int64_t isum = std::clamp<int64_t>(int64_t{ci[row * 16 + col]} + dots[row * 16 + col], INT32_MIN, INT32_MAX);
          o[col] = static_cast<uint32_t>(isum);
        }
      }
    } else {
      std::array<double, 16 * 32> fa, fb;
      const auto fill = [&](const MatrixSrc& src, char kind, double* dst_tile, bool as_a) {
        if (kind == 'h' || kind == 'b') {   // the 16-bit floats, a register at a time: the lanes' runs of K to their places in the tile
          const WmmaPlace& tab = wmma_place(g12, K);
          const uint32_t nl = g12 ? 32 : 16;
          if (kind == 'h') {
            if (as_a) matrix_decode_wide<'h'>(src, tab.a, 1, per_lane, dst_tile, nl);
            else matrix_decode_wide<'h', true>(src, tab.b, 16, per_lane, dst_tile, nl);
          } else {
            if (as_a) matrix_decode_wide<'b'>(src, tab.a, 1, per_lane, dst_tile, nl);
            else matrix_decode_wide<'b', true>(src, tab.b, 16, per_lane, dst_tile, nl);
          }
          return;
        }
        const auto go = [&](auto tag) {
          constexpr char T = decltype(tag)::value;
          for (uint32_t rc = 0; rc < 16; ++rc)
            for (uint32_t k = 0; k < K; ++k) {
              const double v = matrix_elem<T>(src, elem_of(k), lane_of(rc, k));
              if (as_a) dst_tile[rc * K + k] = v;
              else dst_tile[k * 16 + rc] = v;
            }
        };
        matrix_by_type(kind, go);
      };
      fill(sa, A.kind, fa.data(), true);
      fill(sb, B.kind, fb.data(), false);
      double sums[256];
      mfma_tile_f<kWmmaOrder>(16, 16, K, fa.data(), fb.data(), cd, sums);
      for (uint32_t row = 0; row < 16; ++row) {
        if (rowat[row].reg >= regs) continue;
        uint32_t* const o = w.vgpr.r[dst.index + rowat[row].reg].data() + rowat[row].lane0;
        const uint32_t half = rowat[row].half;
        if (out_f32) {
          run_f64_to_f32(o, sums + row * 16, 16);
          continue;
        }
        for (uint32_t col = 0; col < 16; ++col) {
          const double sum = sums[row * 16 + col];
          uint32_t& slot = o[col];
          uint32_t bits;
          if (out_bf16) {
            const uint32_t f = as_bits(static_cast<float>(sum));
            bits = std::isnan(as_float(f)) ? 0x7FC0 : (f + 0x7FFF + ((f >> 16) & 1)) >> 16;   // to nearest even
          } else {
            const _Float16 h = static_cast<_Float16>(sum);
            uint16_t b16;
            std::memcpy(&b16, &h, 2);
            bits = b16;
          }
          slot = half ? (slot & 0xFFFF) | bits << 16 : (slot & 0xFFFF0000u) | bits;
        }
      }
    }
    return true;
  }
  void wmma(Wave& w, const Inst& in, const OpName& op) {
    if (!(matrix_fast && wmma_fast(w, in, op))) wmma_reference(w, in, op);
  }
  void wmma_reference(Wave& w, const Inst& in, const OpName& op) {
    if (w.lanes != 32 || static_cast<uint32_t>(w.exec) != 0xFFFFFFFFu)
      throw Error::make(Err::Unsupported, in.name, " with lanes switched off, or in a wave64, which this does not model");
    const bool g12 = gcn::is_gfx12(in.arch);
    const std::string name = op;   // v_wmma_<out>_16x16x<K>_<a>[_<b>]
    const std::string out = name.substr(7, name.find('_', 7) - 7);
    const size_t shape_at = name.find("16x16x");
    const uint32_t K = static_cast<uint32_t>(std::stoul(name.substr(shape_at + 6)));
    const std::string types = name.substr(name.find('_', shape_at) + 1);          // "f16", "iu8", "fp8_bf8", ...
    const std::string ta = types.substr(0, types.find('_')), tb = types.find('_') == std::string::npos ? ta : types.substr(types.find('_') + 1);
    const bool a_signed = in.neg_lo & 1, b_signed = (in.neg_lo >> 1) & 1;
    const uint32_t per_lane = g12 ? K / 2 : K;
    const auto element = [&](const Operand& o, const std::string& t, uint32_t lane, uint32_t e, bool is_signed) -> double {
      if (t == "f16" || t == "bf16") {
        const uint32_t bits = (word(w, o, e / 2, lane) >> (16 * (e % 2))) & 0xFFFF;
        if (t == "bf16") return static_cast<double>(as_float(bits << 16));
        _Float16 h;
        const uint16_t b16 = static_cast<uint16_t>(bits);
        std::memcpy(&h, &b16, 2);
        return static_cast<double>(h);
      }
      if (t == "iu8" || t == "fp8" || t == "bf8") {
        const uint32_t byte = (word(w, o, e / 4, lane) >> (8 * (e % 4))) & 0xFF;
        if (t == "fp8") return f8_to_float(byte, kOcpFp8);
        if (t == "bf8") return f8_to_float(byte, kOcpBf8);
        return is_signed ? static_cast<int8_t>(byte) : byte;
      }
      const uint32_t nib = (word(w, o, e / 8, lane) >> (4 * (e % 8))) & 0xF;   // iu4
      return is_signed ? static_cast<int32_t>(nib << 28) >> 28 : nib;
    };
    // Where A[row][k] (B[k][col]) is: which lane, and which of its values.
    const auto input = [&](const Operand& o, const std::string& t, uint32_t rc, uint32_t k, bool sg) {
      return g12 ? element(o, t, rc + 16 * (k / per_lane), k % per_lane, sg) : element(o, t, rc, k, sg);
    };
    const bool half_out = out == "f16" || out == "bf16";
    const bool high = (in.op_sel >> 2) & 1;
    // Where D[row][col] is: the lane, and the register and half of it.
    const auto place = [&](uint32_t row, uint32_t col, uint32_t* lane, uint32_t* reg, uint32_t* half) {
      if (g12) {
        *lane = col + 16 * (row / 8);
        const uint32_t i = row % 8;
        *reg = half_out ? i / 2 : i;
        *half = half_out ? i % 2 : 0;
      } else {
        *lane = col + 16 * (row % 2);
        *reg = row / 2;
        *half = half_out && high ? 1 : 0;
      }
    };
    const auto from_half = [&](uint32_t bits) -> double {
      if (out == "bf16") return static_cast<double>(as_float(bits << 16));
      _Float16 h;
      const uint16_t b16 = static_cast<uint16_t>(bits);
      std::memcpy(&h, &b16, 2);
      return static_cast<double>(h);
    };
    const auto c_value = [&](uint32_t lane, uint32_t reg, uint32_t half) -> double {
      const Operand& c = in.src[2];
      if (c.kind != OperandKind::Vgpr) {
        if (c.kind == OperandKind::InlineFloat) return c.fvalue;
        return static_cast<double>(static_cast<int32_t>(scalar(w, c)));
      }
      const uint32_t v = word(w, c, reg, lane);
      if (out == "f32") return static_cast<double>(as_float(v));
      if (out == "i32") return static_cast<double>(static_cast<int32_t>(v));
      return from_half(half ? v >> 16 : v & 0xFFFF);
    };
    // The result, into a copy first: D may be C, or A or B.
    std::array<std::array<uint32_t, 8>, 32> result{};
    for (uint32_t lane = 0; lane < 32; ++lane)
      for (uint32_t r = 0; r < 8; ++r) result[lane][r] = word(w, in.dst[0], r, lane);
    for (uint32_t row = 0; row < 16; ++row)
      for (uint32_t col = 0; col < 16; ++col) {
        uint32_t lane, reg, half;
        place(row, col, &lane, &reg, &half);
        double sum = c_value(lane, reg, half);
        int64_t isum = static_cast<int64_t>(sum);
        for (uint32_t k = 0; k < K; ++k) {
          const double a = input(in.src[0], ta, row, k, a_signed), b = input(in.src[1], tb, col, k, b_signed);
          if (out == "i32") isum = wrap_madd(isum, static_cast<int64_t>(a), static_cast<int64_t>(b));
          else sum = mfma_add_o<WMMA_ORDER>(sum, mfma_mul_o<WMMA_ORDER>(a, b));   // (the operand order is the recorded one, not the compiler's choice)
        }
        uint32_t& slot = result[lane][reg];
        if (out == "i32") {
          if (in.clamp) isum = std::clamp<int64_t>(isum, INT32_MIN, INT32_MAX);
          slot = static_cast<uint32_t>(isum);
        } else if (out == "f32") {
          slot = as_bits(static_cast<float>(sum));
        } else {
          uint32_t bits;
          if (out == "bf16") {
            const uint32_t f = as_bits(static_cast<float>(sum));
            bits = std::isnan(as_float(f)) ? 0x7FC0 : (f + 0x7FFF + ((f >> 16) & 1)) >> 16;   // to nearest even
          } else {
            const _Float16 h = static_cast<_Float16>(sum);
            uint16_t b16;
            std::memcpy(&b16, &h, 2);
            bits = b16;
          }
          slot = half ? (slot & 0xFFFF) | bits << 16 : (slot & 0xFFFF0000u) | bits;
        }
      }
    const uint32_t regs = in.dst[0].width;
    for (uint32_t lane = 0; lane < 32; ++lane)
      for (uint32_t r = 0; r < regs && r < 8; ++r) set_word(w, in.dst[0], r, lane, result[lane][r]);
  }


  // gfx1250 (CDNA 5) matrix instructions: v_wmma_*, the sparse v_swmmac_*, and the block-scaled v_wmma_scale*. The
  // layouts are those of AMD's CDNA5 ISA (section 7.12.2 on, "Matrix Element Storage in VGPRs"), wave32 only:
  //   C and D, 32 bits, 16x16: lane n + 16 * (m / 8 % 2), register m % 8 (+ 8 for m >= 16 of a 32x16); 16 bits: register
  //     m % 8 / 2, half m % 2.
  //   A (and B, with N for M), by element size: 32 bits, lane m + 16 * (k / 2), register k % 2; 16 bits, lane
  //     m + 16 * (k % 16 / 8), register 4 * (k / 16) + k % 8 / 2; 8 bits (the fp8, bf8 and iu8 forms), lane
  //     m + 16 * (k % 16 / 8), register 8 * (k / 64) + 4 * (k % 64 / 32) + 2 * (k % 32 / 16) + k % 8 / 4; the f8f6f4 forms'
  //     8 bits, lane m + 16 * (k % 32 / 16), register 4 * (k / 32) + k % 16 / 4; their 6 bits, lane m + 16 * (k % 64 / 32),
  //     6 registers to each 32 k; their 4 bits, lane m + 16 * (k % 64 / 32), register 4 * (k / 64) + k % 32 / 8.
  //   The sparse A packs two of every four k, stored as B is for the sparse forms (16-bit: lane m + 16 * (k / 16),
  //     register k % 16 / 2; 8-bit: lane m + 16 * (k % 32 / 16), register 4 * (k / 32) + k % 16 / 4), with the two 2-bit
  //     positions of each pair in the index register of the lane that holds the element.
  // Each output is summed exactly (double) and rounded once, to nearest even; the hardware's order of summation is not
  // published, so a last-bit difference is possible. FP16_OVFL is not modeled: a result too large for a 16-bit type is
  // an infinity.
  enum class MF { F32, F16, BF16, FP8, BF8, FP6, BF6, FP4, IU8 };
  void wmma1250(Wave& w, const Inst& in, const OpName& op_in) {
    if (w.lanes != 32 || static_cast<uint32_t>(w.exec) != 0xFFFFFFFFu)
      throw Error::make(Err::Unsupported, in.name, " with lanes switched off, or in a wave64: WMMA needs EXEC all ones in wave32");
    std::string name = op_in;
    if (name.size() > 4 && (name.compare(name.size() - 4, 4, "_e32") == 0 || name.compare(name.size() - 4, 4, "_e64") == 0))
      name.resize(name.size() - 4);
    const bool sparse = name.rfind("v_swmmac_", 0) == 0;
    std::string rest = name.substr(sparse ? 9 : 7);
    bool scaled = false;
    uint32_t block = 32;
    if (rest.rfind("scale16_", 0) == 0) scaled = true, block = 16, rest = rest.substr(8);
    else if (rest.rfind("scale_", 0) == 0) scaled = true, rest = rest.substr(6);
    const std::string out = rest.substr(0, rest.find('_'));        // f32 f16 bf16 bf16f32 i32
    rest = rest.substr(out.size() + 1);
    const size_t x1 = rest.find('x'), x2 = rest.find('x', x1 + 1), us = rest.find('_');
    const uint32_t M = static_cast<uint32_t>(std::stoul(rest.substr(0, x1))), K = static_cast<uint32_t>(std::stoul(rest.substr(x2 + 1, us - x2 - 1)));
    const std::string types = rest.substr(us + 1);                  // f16, bf16, f32, fp8_bf8, iu8, f8f6f4, f4
    const auto parse = [](const std::string& t) {
      return t == "f32" ? MF::F32 : t == "f16" ? MF::F16 : t == "bf16" ? MF::BF16 : t == "fp8" ? MF::FP8
             : t == "bf8" ? MF::BF8 : t == "iu8" ? MF::IU8 : MF::FP4;
    };
    MF fa, fb;
    const bool small = types == "f8f6f4" || types == "f4";
    if (types == "f8f6f4") {
      static const MF kType[5] = {MF::FP8, MF::BF8, MF::FP6, MF::BF6, MF::FP4};
      const uint32_t ta = in.op_sel & 7, tb = in.op_sel_hi & 7;
      if (ta > 4 || tb > 4) throw Error::make(Err::InvalidValue, in.name, " names a matrix format that does not exist (", ta, ", ", tb, ")");
      fa = kType[ta], fb = kType[tb];
    } else if (types == "f4") {
      fa = fb = MF::FP4;
    } else if (types.find('_') != std::string::npos) {
      fa = parse(types.substr(0, types.find('_'))), fb = parse(types.substr(types.find('_') + 1));
    } else {
      fa = fb = parse(types);
    }
    enum class Lay { K32, H16, B8, F8, F6, F4, SP16, SP8 };
    const auto layout_of = [&](MF f) {
      if (sparse) return f == MF::F16 || f == MF::BF16 ? Lay::SP16 : Lay::SP8;
      switch (f) {
        case MF::F32: return Lay::K32;
        case MF::F16: case MF::BF16: return Lay::H16;
        case MF::FP6: case MF::BF6: return Lay::F6;
        case MF::FP4: return Lay::F4;
        default: return small ? Lay::F8 : Lay::B8;
      }
    };
    const auto width_of = [](MF f) -> uint32_t {
      switch (f) {
        case MF::F32: return 32;
        case MF::F16: case MF::BF16: return 16;
        case MF::FP6: case MF::BF6: return 6;
        case MF::FP4: return 4;
        default: return 8;
      }
    };
    const bool a_signed = in.neg_lo & 1, b_signed = (in.neg_lo >> 1) & 1;
    // The bits of a lane's registers (counted from the operand's first) at `at`, `width` of them.
    const auto bits_of = [&](const Operand& o, uint32_t lane, uint32_t at, uint32_t width) -> uint64_t {
      const uint32_t reg = at / 32, off = at % 32;
      uint64_t v = word(w, o, reg, lane) >> off;
      if (off + width > 32) v |= static_cast<uint64_t>(word(w, o, reg + 1, lane)) << (32 - off);
      return v & ((uint64_t{1} << width) - 1);
    };
    const auto value_of = [&](MF f, uint64_t b, bool is_signed) -> double {
      switch (f) {
        case MF::F32: return static_cast<double>(as_float(static_cast<uint32_t>(b)));
        case MF::BF16: return static_cast<double>(as_float(static_cast<uint32_t>(b) << 16));
        case MF::F16: {
          _Float16 h;
          const uint16_t b16 = static_cast<uint16_t>(b);
          std::memcpy(&h, &b16, 2);
          return static_cast<double>(h);
        }
        case MF::FP8: return f8_to_float(static_cast<uint32_t>(b), kOcpFp8);
        case MF::BF8: return f8_to_float(static_cast<uint32_t>(b), kOcpBf8);
        case MF::FP6: return f8_to_float(static_cast<uint32_t>(b), kFp6);
        case MF::BF6: return f8_to_float(static_cast<uint32_t>(b), kBf6);
        case MF::FP4: return f8_to_float(static_cast<uint32_t>(b), kFp4);
        case MF::IU8: return is_signed ? static_cast<double>(static_cast<int8_t>(b)) : static_cast<double>(b);
      }
      return 0;
    };
    // Element (rc, k) of a matrix read from operand `o`: where it is, then what it is.
    const auto element = [&](const Operand& o, MF f, Lay lay, uint32_t rc, uint32_t k, bool is_signed, uint32_t reg_base) {
      uint32_t lane = 0, at = 0;
      switch (lay) {
        case Lay::K32: lane = rc + 16 * (k / 2); at = 32 * (k % 2); break;
        case Lay::H16: lane = rc + 16 * (k % 16 / 8); at = 32 * (4 * (k / 16) + k % 8 / 2) + 16 * (k % 2); break;
        case Lay::B8:
          lane = rc + 16 * (k % 16 / 8);
          at = 32 * (8 * (k / 64) + 4 * (k % 64 / 32) + 2 * (k % 32 / 16) + k % 8 / 4) + 8 * (k % 4);
          break;
        case Lay::F8: lane = rc + 16 * (k % 32 / 16); at = 32 * (4 * (k / 32) + k % 16 / 4) + 8 * (k % 4); break;
        case Lay::F6: lane = rc + 16 * (k % 64 / 32); at = 32 * 6 * (k / 64) + 6 * (k % 32); break;
        case Lay::F4: lane = rc + 16 * (k % 64 / 32); at = 32 * (4 * (k / 64) + k % 32 / 8) + 4 * (k % 8); break;
        case Lay::SP16: lane = rc + 16 * (k % 32 / 16); at = 32 * (8 * (k / 32) + k % 16 / 2) + 16 * (k % 2); break;
        case Lay::SP8:
          lane = rc + 16 * (k % 32 / 16);
          at = 32 * (8 * (k / 64) + 4 * (k % 64 / 32) + k % 16 / 4) + 8 * (k % 4);
          break;
      }
      return value_of(f, bits_of(o, lane, at + 32 * reg_base, width_of(f)), is_signed);
    };
    const Lay la = layout_of(fa), lb = layout_of(fb);
    const bool int_out = out == "i32", half_out = out == "f16" || out == "bf16";
    const bool d_half = half_out || out == "bf16f32";   // a 16-bit D (bf16f32's C is a 32-bit one)
    const Operand& src_a = in.src[0];
    const Operand& src_b = in.src[1];
    const Operand& cin = sparse ? in.dst[0] : in.src[2];
    const bool neg_c = (in.neg_lo >> 2) & 1, abs_c = (in.neg_hi >> 2) & 1;
    // C or D element position.
    const auto place = [&](bool c_is_half, uint32_t m, uint32_t n, uint32_t* lane, uint32_t* reg, uint32_t* half) {
      *lane = n + 16 * (m % 16 / 8);
      if (c_is_half) {
        *reg = m % 8 / 2;
        *half = m % 2;
      } else {
        *reg = m % 8 + 8 * (m / 16);
        *half = 0;
      }
    };
    const auto c_value = [&](uint32_t m, uint32_t n) -> double {
      uint32_t lane, reg, half;
      const bool c_half = half_out;
      if (cin.kind != OperandKind::Vgpr) return cin.kind == OperandKind::InlineFloat ? cin.fvalue : static_cast<double>(cin.value);
      place(c_half, m, n, &lane, &reg, &half);
      const uint32_t v = word(w, cin, reg, lane);
      double c;
      if (int_out) return static_cast<double>(static_cast<int32_t>(v));
      if (c_half) c = value_of(out == "bf16" ? MF::BF16 : MF::F16, half ? v >> 16 : v & 0xFFFF, false);
      else c = static_cast<double>(as_float(v));
      if (abs_c) c = std::fabs(c);
      return neg_c ? -c : c;
    };
    // The scale of a block, as a factor.
    const auto scale_factor = [&](uint32_t fmt, uint8_t raw) -> double {
      if (fmt == 0) return raw == 0xFF ? std::numeric_limits<double>::quiet_NaN() : std::ldexp(1.0, static_cast<int>(raw) - 127);
      if (fmt == 1) {   // E5M3, unsigned, bias 15
        if (raw == 0xFF) return std::numeric_limits<double>::quiet_NaN();
        const int e = raw >> 3, m = raw & 7;
        return e == 0 ? std::ldexp(m / 8.0, -14) : std::ldexp(1.0 + m / 8.0, e - 15);
      }
      const uint8_t r7 = raw & 0x7F;   // E4M3, unsigned, bias 7
      if (r7 == 0x7F) return std::numeric_limits<double>::quiet_NaN();
      const int e = r7 >> 3, m = r7 & 7;
      return e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
    };
    // The scale of row (column) rc and block b of A (B): from the scale source's registers.
    const auto scale_of = [&](const Operand& s, bool is_a, uint32_t rc, uint32_t b) -> double {
      const uint32_t fmt = is_a ? in.scale_fmt_a : in.scale_fmt_b;
      if (s.kind != OperandKind::Vgpr) {   // a scalar: one scale for the whole matrix; the inline zero is 0x7F, 1.0
        const uint8_t raw = s.kind == OperandKind::Inline ? 0x7F : static_cast<uint8_t>(scalar(w, s));
        return scale_factor(fmt, raw);
      }
      const bool hi = is_a ? in.scale_hi_a : in.scale_hi_b;
      const bool wide_rows = is_a && M == 32;   // F4 32x128: every lane has a row, no half select
      const uint32_t lane = wide_rows ? rc : rc + (hi ? 16 : 0);
      const uint32_t per = 128 / block;          // scales per row: 4 (32 to a scale) or 8 (16 to a scale)
      (void)per;
      const uint32_t reg = block == 32 ? 0 : b / 4, byte = b % 4;
      return scale_factor(fmt, static_cast<uint8_t>(word(w, s, reg, lane) >> (8 * byte)));
    };
    // The result goes into a copy first: D may be C, A or B.
    const uint32_t dregs = in.dst[0].width;
    std::array<std::array<uint32_t, 16>, 32> result{};
    for (uint32_t lane = 0; lane < 32; ++lane)
      for (uint32_t r = 0; r < dregs && r < 16; ++r) result[lane][r] = word(w, in.dst[0], r, lane);
    const uint32_t N = 16;
    // Sparse A, expanded: the packed element at (m, k') is where B's layout puts it, and the pair of 2-bit positions
    // of k' = 2j, 2j + 1 are in the index register k' / 32 of the lane holding the element, at bit 2 * (k' % 16).
    const uint32_t kp_max = K / 2;
    const auto sparse_expand = [&](uint32_t m, std::vector<double>* col) {
      col->assign(K, 0.0);
      const Operand& idx = in.src[2];
      for (uint32_t j = 0; j < kp_max / 2; ++j) {
        const uint32_t k0 = 2 * j;
        const uint32_t lane = m + 16 * (k0 % 32 / 16);
        const uint32_t word_i = word(w, idx, k0 / 32, lane);
        const uint32_t first = 2 * (k0 % 16);
        const uint32_t i0 = (word_i >> first) & 3, i1 = (word_i >> (first + 2)) & 3;
        const double v0 = element(src_a, fa, la, m, k0, a_signed, 0), v1 = element(src_a, fa, la, m, k0 + 1, a_signed, 0);
        double un[4];
        un[0] = i0 == 0 ? v0 : 0;
        un[1] = i0 == 1 ? v0 : i1 == 1 ? v1 : 0;
        un[2] = i0 == 2 ? v0 : i1 == 2 ? v1 : 0;
        un[3] = i1 == 3 ? v1 : 0;
        for (uint32_t t = 0; t < 4; ++t) (*col)[4 * j + t] = un[t];
      }
    };
    std::vector<double> arow;
    // The matrices' elements, decoded once each (a dot product reads K of each of A's row and B's column for every one of the M * N
    // outputs, and decoding an element looks up its layout, reads its bits and widens them: that was nearly all of the time), and
    // the sums of products of every block of K (the whole of it, or one scale's) worked out a tile at a time (mfma_math.hpp).
    const bool tile_decode = matrix_fast;
    const uint32_t blk = scaled ? block : K, nblk = scaled ? K / block : 1;
    std::vector<double> parts;      // [block][m][n] float sums of products
    std::vector<int32_t> iparts;    // [block][m][n] integer ones
    if (tile_decode) {
      std::vector<double> adec(size_t{M} * K), bdec(size_t{N} * K);
      for (uint32_t n = 0; n < N; ++n)
        for (uint32_t k = 0; k < K; ++k) bdec[size_t{n} * K + k] = element(src_b, fb, lb, n, k, b_signed, 0);
      for (uint32_t m = 0; m < M; ++m) {
        if (sparse) {
          sparse_expand(m, &arow);
          std::copy(arow.begin(), arow.end(), adec.begin() + size_t{m} * K);
        } else {
          for (uint32_t k = 0; k < K; ++k) adec[size_t{m} * K + k] = element(src_a, fa, la, m % 16, k, a_signed, M == 32 && m >= 16 ? 8 : 0);
        }
      }
      if (int_out) {
        iparts.resize(size_t{nblk} * M * N);
        std::vector<int16_t> ia(size_t{M} * blk), bi(size_t{blk} * N);
        for (uint32_t b = 0; b < nblk; ++b) {
          for (uint32_t m = 0; m < M; ++m)
            for (uint32_t k = 0; k < blk; ++k) ia[size_t{m} * blk + k] = static_cast<int16_t>(adec[size_t{m} * K + b * blk + k]);
          for (uint32_t k = 0; k < blk; ++k)
            for (uint32_t n = 0; n < N; ++n) bi[((size_t{k} >> 1) * N + n) * 2 + (k & 1)] = static_cast<int16_t>(bdec[size_t{n} * K + b * blk + k]);
          mfma_tile_int(M, N, blk, ia.data(), bi.data(), iparts.data() + size_t{b} * M * N);
        }
      } else {
        parts.resize(size_t{nblk} * M * N);
        std::vector<double> ab(size_t{M} * blk), bk(size_t{blk} * N), zero(size_t{M} * N, 0.0);
        for (uint32_t b = 0; b < nblk; ++b) {
          for (uint32_t m = 0; m < M; ++m)
            for (uint32_t k = 0; k < blk; ++k) ab[size_t{m} * blk + k] = adec[size_t{m} * K + b * blk + k];
          for (uint32_t k = 0; k < blk; ++k)
            for (uint32_t n = 0; n < N; ++n) bk[size_t{k} * N + n] = bdec[size_t{n} * K + b * blk + k];
          mfma_tile_f<WMMA_ORDER>(M, N, blk, ab.data(), bk.data(), zero.data(), parts.data() + size_t{b} * M * N);
        }
      }
    }
    for (uint32_t m = 0; m < M; ++m) {
      if (sparse && !tile_decode) sparse_expand(m, &arow);
      for (uint32_t n = 0; n < N; ++n) {
        uint32_t lane, reg, half;
        place(d_half, m, n, &lane, &reg, &half);
        double sum = 0;
        int64_t isum = 0;
        const double cv = c_value(m, n);
        if (int_out) isum = static_cast<int64_t>(cv);
        // A's register set for rows past 16 (the 32x16 f4 form) is the second.
        const uint32_t a_base = M == 32 && m >= 16 ? 8 : 0;
        const uint32_t mm = m % 16;
        double acc_blocks = 0;
        for (uint32_t b = 0; b * (scaled ? block : K) < K; ++b) {
          const uint32_t k_lo = scaled ? b * block : 0, k_hi = scaled ? k_lo + block : K;
          double part = 0;
          int64_t ipart = 0;
          if (tile_decode) {
            if (int_out) ipart = iparts[(size_t{b} * M + m) * N + n];
            else part = parts[(size_t{b} * M + m) * N + n];
          } else {
          for (uint32_t k = k_lo; k < k_hi; ++k) {
            const double a = sparse ? arow[k] : element(src_a, fa, la, mm, k, a_signed, a_base);
            const double bv = element(src_b, fb, lb, n, k, b_signed, 0);
            if (int_out) ipart = wrap_madd(ipart, static_cast<int64_t>(a), static_cast<int64_t>(bv));
            else part = mfma_add_o<WMMA_ORDER>(part, mfma_mul_o<WMMA_ORDER>(a, bv));   // (the recorded operand order, not the compiler's choice)
          }
          }
          if (int_out) isum = static_cast<int64_t>(static_cast<uint64_t>(isum) + static_cast<uint64_t>(ipart));
          else if (scaled) {
            const double sa = scale_of(in.src[3], true, m, b), sb = scale_of(in.src[4], false, n, b);
            // (Which of two NaN operands of these two multiplies and two adds gives the result's payload is the recorded one,
            // found by trying the sixteen choices against the digests: the compiler's own choice moved with the code around it.)
            const double t1 = mfma_mul_o<0>(part, sa);
            const double t2 = mfma_mul_o<0>(t1, sb);
            acc_blocks = mfma_add_o<2>(acc_blocks, t2);
          } else sum += part;
        }
        uint32_t& slot = result[lane][reg];
        if (int_out) {
          if (in.clamp) isum = std::clamp<int64_t>(isum, INT32_MIN, INT32_MAX);
          slot = static_cast<uint32_t>(isum);
        } else {
          const double total = mfma_add_o<0>(scaled ? acc_blocks : sum, cv);
          if (out == "f32") {
            slot = as_bits(static_cast<float>(total));
          } else if (out == "f16") {
            _Float16 h = static_cast<_Float16>(total);
            // FP16_OVFL: an overflowing result saturates to the largest finite value instead of an infinity (CDNA5 ISA 7.12).
            if (std::isinf(static_cast<float>(h)) && std::isfinite(total) && fp16_ovfl(w, in)) h = static_cast<_Float16>(total < 0 ? -65504.0f : 65504.0f);
            uint16_t b16;
            std::memcpy(&b16, &h, 2);
            slot = half ? (slot & 0xFFFF) | uint32_t{b16} << 16 : (slot & 0xFFFF0000u) | b16;
          } else {   // bf16 and bf16f32: a bfloat16 result, to nearest even
            const uint32_t f = as_bits(static_cast<float>(total));
            uint32_t bits = std::isnan(as_float(f)) ? 0x7FC0 : (f + 0x7FFF + ((f >> 16) & 1)) >> 16;
            if ((bits & 0x7FFF) == 0x7F80 && std::isfinite(total) && fp16_ovfl(w, in)) bits = (total < 0 ? 0x8000u : 0u) | 0x7F7Fu;
            slot = half ? (slot & 0xFFFF) | bits << 16 : (slot & 0xFFFF0000u) | bits;
          }
        }
      }
    }
    for (uint32_t lane = 0; lane < 32; ++lane)
      for (uint32_t r = 0; r < dregs && r < 16; ++r) set_word(w, in.dst[0], r, lane, result[lane][r]);
  }

  // The integer, 16-bit, half-precision and double instructions PyTorch's
  // libraries use beside the ones above. Returns whether `op` was one.
  // gfx950's and gfx1250's conversions of floats to 4-, 6- and 8-bit ones with a scale, rounded to nearest even (CDNA4 ISA, V_CVT_SCALEF32_PK_FP8_F32
  // and the rest of 565 to 603; CDNA5 ISA, V_CVT_SCALEF32_PK8_* and _PK16_*). The guides give where each source and result goes and leave the
  // helper functions (f32_to_fp8_scale ...) undefined. What fixes them:
  //  - The scale divides: the value converted is S / 2^(scale - 127), scale the exponent field of the scale operand (a float, or an inline
  //    constant) -- Composable Kernel (ROCm/composable_kernel 77f54d1) include/ck/utility/mxf8_utils.hpp:1049 and :1053, cvt_float_to_fp8_scaled
  //    ("cast_to_f8(f / scale, rng)" where the device builtin __builtin_amdgcn_cvt_scalef32_pk_fp8_f32 is not used; :200 and :209 comment
  //    "If fval / scale > max fp8, returns Nan" / "max bf8, returns Inf"), and CK's test/data_type/test_mx_fp8.cpp:109, which runs the same
  //    expectations on the host and on the device (gfx950): {-8, 4} with scale 2.0 gives {-4, 2}; HIP's host reference (ROCm 7.2.3
  //    amd_hip_ocp_host.hpp:619, fcbx::from_float: "srcExp -= scale_exp") does the same.
  //  - To 8-bit floats the overflow rule is the guide's table for V_CVT_PK_FP8_F32 (CDNA4 7.3: past the largest value, or an infinity, the
  //    NaN of E4M3 and the infinity of E5M2, or with MODE.FP16_OVFL the largest value; "Conversion to F4/F6 does not support FP16_OVFL, while
  //    to F8 does"), applied to the scaled value: CK's device test expects NaN for infinity / 2, for 256 / 0.5 and for -256 / 0.5
  //    (test_mx_fp8.cpp:152, :160, :167).
  //  - To 4- and 6-bit floats a value past the largest saturates, keeping its sign, and one under the least subnormal after rounding
  //    becomes a zero, keeping its sign (CDNA4 7.3: "clamped/saturated to the maximum FP4/FP6 magnitude, preserving the sign"; CK's
  //    test_mx_fp4.cpp:164-178 and test_mx_fp6.cpp:180-185: infinity, 256 / 0.5 and -256 / 0.5 give the largest and the lowest values).
  // Input modifiers, CLAMP and OMOD are refused (the guide says nothing of them for these; CK and HIP never set them), as are a scale of
  // 255 (E8M0's NaN: what the 4- and 6-bit results are is not said) and a NaN going into a 4- or 6-bit float, which has none: CK's tests
  // give the largest value for it (test_mx_fp6.cpp:175 "NaN -> saturate to max"; test_mx_fp4.cpp:158, on the device too), and AMD's own
  // emulator tests (ROCm/rocm-systems 6e6db17 emulation/rocjitsu/tests/hip_cvt_narrow_test.cpp:625, run against a gfx950) expect zero. A float denormal is kept (the guide says MODE decides; the other float conversions here keep them).
  // Left to the 8-bit rule as the existing V_CVT_PK_FP8_F32 has it: a value between the largest and halfway to the next step is a NaN
  // (the guide's "greater than max"), where HIP's host reference and rocjitsu round first and keep the largest value for it.
  // The stochastic forms are refused: see scalef32_sr_refused.
  bool scalef32_narrow(Wave& w, const Inst& in) {
    const std::string& name = in.name;
    std::vector<std::string> tok;
    for (size_t at = 15; at <= name.size();) {
      const size_t us = name.find('_', at);
      tok.push_back(name.substr(at, us == std::string::npos ? std::string::npos : us - at));
      if (us == std::string::npos) break;
      at = us + 1;
    }
    if (tok.size() < 2) return false;
    const std::string& from = tok.back();
    if (from != "f32" && from != "f16" && from != "bf16") return false;
    const std::string& to = tok[tok.size() - 2];
    const F8* fmt = to == "fp8" ? &fp8() : to == "bf8" ? &bf8() : to == "fp4" ? &kFp4 : to == "fp6" ? &kFp6 : to == "bf6" ? &kBf6 : nullptr;
    if (!fmt) return false;
    const size_t first = tok[0] == "sr" ? 1 : 0;
    if (first) scalef32_sr_refused(in);
    const std::string pack = tok.size() - first == 3 ? tok[first] : std::string();
    const uint32_t n = pack == "" ? 1 : pack == "pk" ? 2 : pack == "pk8" ? 8 : pack == "pk16" ? 16 : 32;   // (pk32, 2xpk16: 32)
    const uint32_t bits = static_cast<uint32_t>(fmt->bits), from_bits = from == "f32" ? 32 : 16;
    // Where the sources are: gfx950's pk_*_f32 take two floats in two registers and its 2xpk16 forms two arrays of sixteen (whose
    // elements the result interleaves); every other form one source holding its n elements, 32 or 16 bits each. The scale follows them.
    const bool two_ops = pack == "2xpk16" || (pack == "pk" && from == "f32");
    const size_t scale_at = two_ops ? 2 : 1;
    if (in.src.size() <= scale_at) return false;
    for (size_t k = 0; k <= scale_at; ++k)
      if (in.src[k].neg || in.src[k].abs)
        throw Error::make(Err::Unsupported, name, " with an input modifier: the guide does not say what they do to the scaled narrowing conversions");
    if (in.clamp || in.omod)
      throw Error::make(Err::Unsupported, name, " with clamp or omod: the guide does not say what they do to the scaled narrowing conversions");
    const bool ovfl = fp16_ovfl(w, in);
    const uint32_t regs = (n * bits + 31) / 32;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      const uint32_t e = (lane_src(w, in.src[scale_at], lane) >> 23) & 0xFF;
      if (e == 0xFF)
        throw Error::make(Err::Unsupported, name, " with a scale of 255, E8M0's NaN: the guide does not say what a narrowing gives");
      uint32_t out[6] = {};
      for (uint32_t i = 0; i < n; ++i) {
        const auto source = [&](const Operand& o, uint32_t reg) { return reg == 0 && o.kind != OperandKind::Vgpr ? lane_src(w, o, lane) : word(w, o, reg, lane); };
        double x;
        if (from_bits == 32) {
          const uint32_t b = pack == "pk" ? source(in.src[i], 0) : pack == "2xpk16" ? source(in.src[i & 1], i >> 1) : source(in.src[0], i);
          x = static_cast<double>(as_float(b));
        } else {
          const uint32_t b = (source(in.src[0], i / 2) >> (16 * (i % 2))) & 0xFFFF;
          x = from == "f16" ? static_cast<double>(as_half(static_cast<uint16_t>(b))) : static_cast<double>(as_float(b << 16));
        }
        if (std::isnan(x) && !(fmt->bits == 8))
          throw Error::make(Err::Unsupported, name, " with a NaN: ", to, " has none, and the public references disagree on what it becomes");
        const uint32_t code = float_to_f8(std::isfinite(x) ? std::ldexp(x, 127 - static_cast<int>(e)) : x, *fmt, false, nullptr, ovfl && bits == 8);
        for (uint32_t b = 0; b < bits; ++b) {
          const uint32_t at = i * bits + b;
          out[at / 32] |= (code >> b & 1) << (at % 32);
        }
      }
      if (n == 2 && (bits == 8 || bits == 4)) {   // gfx950's pairs: into the half (OPSEL[3]) or the byte (OPSEL[3:2]) named, the rest kept
        const uint32_t shift = bits == 8 ? 16 * ((in.op_sel >> 3) & 1) : 8 * ((in.op_sel >> 2) & 3), width = bits == 8 ? 0xFFFFu : 0xFFu;
        write_lane(w, in.dst[0], lane, (w.vgpr[in.dst[0].index][lane] & ~(width << shift)) | (out[0] & width) << shift);
      } else {
        for (uint32_t r = 0; r < regs; ++r) set_word(w, in.dst[0], r, lane, out[r]);
      }
    }
    return true;
  }
  // The stochastic-rounding conversions of 4-, 6- and 8-bit floats and of halves (V_CVT_SCALEF32_SR_*, V_CVT_SR_F16_F32, V_CVT_SR_BF16_F32), which add
  // the random seed to the bits the narrowing drops and cut them off: which bits of the seed those are is what the public sources do not agree
  // on. CDNA3 and CDNA4's V_CVT_SR_FP8_F32 pseudocode adds S1[31:12] (the seed's top 20 bits; S1[31:11] for BF8) to the mantissa, and its prose
  // says the MSBs of the second source's mantissa are not used (the low bits); AMD's software for the same instruction (hip_fp8.h cast_to_f8,
  // Composable Kernel f8_utils.hpp) adds the low bits (rng & drop_mask), where HIP's newer host reference (amd_hip_ocp_host.hpp from_float_sr)
  // and AMD's emulator (rocjitsu util::f32_to_fp8_e4m3_sr, "seed >> 12") add the top ones; the guide leaves f32_to_f16_sr and the others
  // undefined. (The existing V_CVT_SR_FP8_F32 keeps the software's low bits, which the hipcc fp8 test compares with HIP's header.)
  [[noreturn]] static void scalef32_sr_refused(const Inst& in) {
    throw Error::make(Err::Unsupported, in.name, " is decoded but not implemented: it adds a random seed to the bits the narrowing drops, and the guide and AMD's "
                                              "own software disagree on which bits of the seed those are");
  }
  bool mad_f16_rounds_twice_ = false;   // (set around the one v_fmac_f16 body that v_mac_f16 shares)
  // The instructions of gfx90a that gfx9_added_alu runs, which the CDNA2 guide defines (12.8, 12.9, 12.11: "D.f16 = sin(S0.f16 * 2 * PI)",
  // the cube-map pseudocode, "4-bit signed int to 32-bit float", "D.i = (int)floor(S0.f + 0.5)", "Fused half precision multiply add",
  // the frexp pseudocode, "D.f16 = S0.f16 * (2 ** S1.i16)", V_MAD_LEGACY_I16, the packed fused multiply-add, "D.u32 = {16'b0, sat8(...)}").
  // V_MAC_F16 ("D.f16 = S0.f16 * S1.f16 + D.f16") and V_MAD_LEGACY_F16 are the MAD forms: not fused (see more_alu, v_mad_f16), the product
  // rounded to a half first. Left out, as the guide only lists them in its opcode table or leaves open what the CDNA3 text settles:
  // V_CVT_NORM_{I,U}16_F16 and V_CVT_PKACCUM_U8_F32.
  static bool cdna2_defines(const std::string& full) {
    std::string name = full;
    for (const char* suffix : {"_e32", "_e64", "_dpp", "_sdwa"})
      if (name.size() > std::strlen(suffix) && name.compare(name.size() - std::strlen(suffix), std::strlen(suffix), suffix) == 0) {
        name.resize(name.size() - std::strlen(suffix));
        break;
      }
    static const std::set<std::string_view> kDefined = {
        "v_sin_f16", "v_cos_f16", "v_cubeid_f32", "v_cubesc_f32", "v_cubetc_f32", "v_cubema_f32", "v_cvt_off_f32_i4",
        "v_cvt_rpi_i32_f32", "v_fma_legacy_f16", "v_frexp_mant_f16", "v_frexp_exp_i16_f16", "v_ldexp_f16", "v_mad_legacy_i16",
        "v_pk_fmac_f16", "v_sat_pk_u8_i16", "v_mac_f16", "v_mad_legacy_f16"};
    return kDefined.count(name) != 0;
  }
  // The 16-bit instructions of gfx1030 and gfx1100 that gfx9_added_alu runs, which the RDNA code did not have: an RX 6800 and an RX 6700 XT
  // give what those bodies give, bit for bit, on the inputs of test_amd_gcn_hi16 (ones, halves, twos, denormals, infinities, a NaN, zeros of
  // both signs). gfx1100: no card; AMD's machine-readable RDNA3 ISA describes each of them in the same words as its RDNA2 one.
  static bool rdna2_shares(const std::string& full) {
    std::string name = full;
    for (const char* suffix : {"_e32", "_e64", "_dpp"})
      if (name.size() > std::strlen(suffix) && name.compare(name.size() - std::strlen(suffix), std::strlen(suffix), suffix) == 0) {
        name.resize(name.size() - std::strlen(suffix));
        break;
      }
    // (The cube-map instructions are in the machine-readable ISAs of RDNA2, RDNA3 and RDNA4 with the CDNA ones' description; no card of ours has run them.)
    static const std::set<std::string_view> kShared = {"v_sin_f16", "v_cos_f16", "v_frexp_mant_f16", "v_frexp_exp_i16_f16", "v_ldexp_f16",
                                                       "v_sat_pk_u8_i16", "v_cvt_norm_i16_f16", "v_cvt_norm_u16_f16",
                                                       "v_cubeid_f32", "v_cubesc_f32", "v_cubetc_f32", "v_cubema_f32"};
    return kShared.count(name) != 0;
  }
  // The VALU instructions of the CDNA3 and CDNA4 guides that gfx942 and gfx950 have and that the gfx1250 and RDNA code already does by another
  // name or under the same one: run under the name that code knows (v_fma_legacy_f16 is the fused v_fma_f16; v_mac_f16 and v_mad_legacy_f16 are the MAD
  // forms, whose product is rounded to a half first).
  bool gfx9_added_alu(Wave& w, const Inst& in) {
    std::string name = in.name;
    for (const char* suffix : {"_e32", "_e64", "_dpp", "_sdwa"})
      if (name.size() > std::strlen(suffix) && name.compare(name.size() - std::strlen(suffix), std::strlen(suffix), suffix) == 0) {
        name.resize(name.size() - std::strlen(suffix));
        break;
      }
    static const std::map<std::string, std::string> kAlias = {
        {"v_mac_f16", "v_fmac_f16"},           {"v_mad_legacy_f16", "v_mad_f16"},          {"v_fma_legacy_f16", "v_fma_f16"},
        {"v_mad_legacy_i16", "v_mad_i16"},     {"v_mad_legacy_u16", "v_mad_u16"},          {"v_div_fixup_legacy_f16", "v_div_fixup_f16"}};
    static const std::set<std::string_view> kShared = {
        "v_sin_f16", "v_cos_f16", "v_frexp_mant_f16", "v_frexp_exp_i16_f16", "v_cvt_norm_i16_f16", "v_cvt_norm_u16_f16",
        "v_sat_pk_u8_i16", "v_cvt_off_f32_i4", "v_ldexp_f16", "v_pk_fmac_f16", "v_cubeid_f32", "v_cubesc_f32",
        "v_cubetc_f32", "v_cubema_f32", "v_ashr_pk_i8_i32", "v_ashr_pk_u8_i32", "v_minimum3_f32", "v_maximum3_f32",
        "v_pk_minimum3_f16", "v_pk_maximum3_f16"};
    std::string canon = name;
    if (const auto it = kAlias.find(name); it != kAlias.end()) canon = it->second;
    // v_madmk_f16 (S0 * K + S1) and v_madak_f16 (S0 * S1 + K) are RDNA's v_fmamk_f16 and v_fmaak_f16 with the same operand order (the
    // constant sits where the document puts SIMM16); the result is "{ 16'0, tmp.f16 }" (CDNA3 guide, V_MADMK_F16). Assumed, not stated: one
    // rounding (a fused multiply-add), as v_mad_f16 here, since a half's product is exact in a float.
    if (name == "v_madmk_f16" || name == "v_madak_f16") {
      // (An OpName refers to its string, so the string must outlive it: not a temporary.)
      const std::string shared_name = name == "v_madmk_f16" ? "v_fmamk_f16" : "v_fmaak_f16";
      const OpName shared(shared_name);
      return rdna_alu(w, in, shared);
    }
    if (canon == "v_fmac_f16") {   // (RDNA's)
      // ... but v_mac_f16 is the two-address MAD, not fused (same evidence as v_mad_f16, in more_alu): the product is rounded first.
      struct Rounding {
        bool& flag;
        explicit Rounding(bool& f, bool on) : flag(f) { flag = on; }
        ~Rounding() { flag = false; }
      } rounding(mad_f16_rounds_twice_, name == "v_mac_f16");
      const OpName shared(canon);
      return rdna_alu(w, in, shared);
    }
    if (kShared.count(canon)) {
      const OpName shared(canon);
      return cdna5_alu(w, in, shared);
    }
    if (canon != name) {
      Inst renamed = in;
      renamed.name = canon;
      renamed.asm_name = in.name;   // (the "legacy" spelling: those forms zero the high half of the destination, Narrowed)
      gcn::finalize(renamed);       // (the hash, the flags and the tier's form are of the name it has now)
      vector_alu(w, renamed);
      return true;
    }
    if (name == "v_cvt_scalef32_f16_fp8" || name == "v_cvt_scalef32_f16_bf8") {
      if (in.arch != gcn::Target::Gfx950) throw Error::make(Err::Unsupported, name, " is an instruction of gfx950");
      // One 8-bit float widened to a half and scaled (CDNA4 guide, V_CVT_SCALEF32_F16_FP8: "scale = exponent(S1.f32); srcbyte = OPSEL[1:0] * 8;
      // tmp = fp8_to_f16_scale(src, scale.u8); // OPSEL[3] controls destination hi/lo; D0 = tmp.b32" -- the pseudocode stops there). The
      // half goes to the half OPSEL[3] names and the other half is kept: the builtin takes the old destination as its first argument
      // (clang's BuiltinsAMDGPU.td: `_ExtVector<2, _Float16>(_ExtVector<2, _Float16>, int, float, _Constant int, _Constant bool)`, "byte_sel" and
      // "dst_lo_hi_sel"; LLVM's VOP3_CVT_SCALE_F1632_FP8BF8_TiedInput_Profile ties vdst_in), and Composable Kernel's cast_to_f16_from_f8_scaled
      // (mxf8_utils.hpp) reads the low half of its result. The value is the widening of the other forms (exact, times 2^(scale - 127), rounded
      // once to a half).
      const F8& t = name == "v_cvt_scalef32_f16_fp8" ? kOcpFp8 : kOcpBf8;
      const uint32_t src_shift = 8 * (in.op_sel & 3), dst_shift = 16 * ((in.op_sel >> 3) & 1);
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        if (!(w.exec >> lane & 1)) continue;
        const uint32_t e = (lane_src(w, in.src[1], lane) >> 23) & 0xFF;
        const float v = f8_to_float((lane_src(w, in.src[0], lane) >> src_shift) & 0xFF, t);
        const double scaled = e == 0xFF || std::isnan(v) ? std::numeric_limits<double>::quiet_NaN() : std::ldexp(static_cast<double>(v), static_cast<int>(e) - 127);
        const uint32_t half = as_bits(static_cast<_Float16>(static_cast<float>(scaled))) & 0xFFFFu;
        write_lane(w, in.dst[0], lane, (w.vgpr[in.dst[0].index][lane] & ~(0xFFFFu << dst_shift)) | half << dst_shift);
      }
      return true;
    }
    if (name.rfind("v_cvt_scalef32_", 0) == 0) {
      // gfx950's widening conversions of 4-, 6- and 8-bit floats (CDNA4 guide, V_CVT_SCALEF32_PK_F32_FP8 and the rest): each small float
      // is widened exactly and scaled by 2^(scale - 127), scale = "exponent(S1.f32)", the E8M0 exponent -- the float's exponent field
      // (bits 30:23), so an inline 1.0 is 127 -- "Convert instructions with SCALE add an 8-bit exponent bias (E8M0, bias of 127) to each
      // F4/F6/F8 value" (6.7); "Conversion from F4/F6/F8 do not support input modifiers ... F4/F6/F8 allows denorms regardless of MODE"
      // (7.3). Which source bits are read: pk_*_fp8/bf8 the two bytes of the half OPSEL[0] names, f32_fp8/bf8 the byte OPSEL[1:0] names, pk_*_fp4
      // the byte OPSEL[1:0] names (low nibble first), pk32_* all 32 six-bit values of S0. Assumed, not stated: a scale of 255 (E8M0's NaN,
      // 7.2) gives NaN; the result is rounded once to nearest even to a 16-bit type (a value past its range is infinity, FP16_OVFL not
      // applied).
      const size_t from_at = name.rfind('_', name.size() - 1);
      const std::string from = name.substr(from_at + 1);
      // (A name that narrows -- from a float, half or bfloat16 -- is scalef32_narrow's, and gfx950's and gfx1250's alone.)
      if (from == "f32" || from == "f16" || from == "bf16") throw Error::make(Err::Unsupported, name, " is not an instruction of this target");
      const std::string head = name.substr(15, from_at - 15);   // "pk_f32", "f32", "pk32_f16" ...
      const bool pk32 = head.rfind("pk32_", 0) == 0, pk = head.rfind("pk_", 0) == 0;
      const std::string to = head.substr(pk32 ? 5 : pk ? 3 : 0);
      const F8& t = from == "fp8" ? kOcpFp8 : from == "bf8" ? kOcpBf8 : from == "fp4" ? kFp4 : from == "fp6" ? kFp6 : kBf6;
      const uint32_t n = pk32 ? 32 : pk ? 2 : 1, bits = static_cast<uint32_t>(t.bits), out_bits = to == "f32" ? 32 : 16;
      const uint32_t op_sel = in.op_sel;
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        if (!(w.exec >> lane & 1)) continue;
        const uint32_t e = (lane_src(w, in.src[1], lane) >> 23) & 0xFF;
        uint32_t result[32] = {};
        uint32_t src_word = 0;   // the register-pair read for the 8-bit packed forms, or the byte for the others
        if (pk32) {
          // (read below, a code at a time)
        } else if (bits == 8 && pk) {
          src_word = (lane_src(w, in.src[0], lane) >> (16 * (op_sel & 1))) & 0xFFFF;
        } else {
          src_word = (lane_src(w, in.src[0], lane) >> (8 * (op_sel & 3))) & 0xFF;
        }
        for (uint32_t i = 0; i < n; ++i) {
          uint32_t code;
          if (pk32) {
            const uint32_t at = i * 6;
            code = word(w, in.src[0], at / 32, lane) >> (at % 32);
            if (at % 32 + 6 > 32) code |= word(w, in.src[0], at / 32 + 1, lane) << (32 - at % 32);
          } else {
            code = src_word >> (i * bits);
          }
          const float v = f8_to_float(code & ((1u << bits) - 1), t);
          const double scaled = e == 0xFF || std::isnan(v) ? std::numeric_limits<double>::quiet_NaN() : std::ldexp(static_cast<double>(v), static_cast<int>(e) - 127);
          const float f = static_cast<float>(scaled);
          uint32_t out;
          if (to == "f32") {
            out = as_bits(f);
          } else if (to == "f16") {
            out = as_bits(static_cast<_Float16>(f));
          } else {
            out = to_bf16(f) & 0xFFFFu;
          }
          if (out_bits == 32) result[i] = out;
          else result[i / 2] |= (out & 0xFFFFu) << (16 * (i % 2));
        }
        const uint32_t regs = (n * out_bits + 31) / 32;
        for (uint32_t r = 0; r < regs; ++r) set_word(w, in.dst[0], r, lane, result[r]);
      }
      return true;
    }
    if (name == "v_cvt_pkaccum_u8_f32") {
      // "byte = S1.u32[1:0]; D0.u32[byte * 8 + 7 : byte * 8] = f32_to_u8(S0.f32)": the byte S1 names, the rest of the destination kept (the
      // opcode "uses src_c to pass destination in as a source"). The guide does not define f32_to_u8; this is v_cvt_pk_u8_f32's conversion
      // (toward zero, held to 0..255, a NaN zero), which the guide leaves undefined in the same way.
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        if (!(w.exec >> lane & 1)) continue;
        const float x = lane_float(w, in.src[0], lane);
        const uint32_t at = 8 * (lane_src(w, in.src[1], lane) & 3);
        const uint32_t byte = std::isnan(x) || x <= 0 ? 0 : x >= 255 ? 255 : static_cast<uint32_t>(x);
        write_lane(w, in.dst[0], lane, (w.vgpr[in.dst[0].index][lane] & ~(0xFFu << at)) | byte << at);
      }
      return true;
    }
    if (name == "v_cvt_rpi_i32_f32") {
      // Round to nearest (halves up) to a signed integer: floor(x + 0.5), saturating, a NaN zero (the same conversion as
      // v_cvt_i32_f32 after the rounding) -- except on gfx942 and gfx950, whose cards give a NaN the saturated value of its sign.
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        if (!(w.exec >> lane & 1)) continue;
        write_lane(w, in.dst[0], lane, card::cvt_rpi_i32_f32(lane_float(w, in.src[0], lane), target() == gcn::Target::Gfx950 || target() == gcn::Target::Gfx942));   // (a NaN: the cards' gives the saturated value of its sign; amd/src/card_scalar.hpp)
      }
      return true;
    }
    return false;
  }
  bool more_alu(Wave& w, const Inst& in, const OpName& op) {
    const auto each = [&](auto&& body) {
      for (uint32_t lane = 0; lane < kLanes; ++lane)
        if (w.exec >> lane & 1) body(lane);
    };
    const auto u16 = [&](uint32_t k, uint32_t lane) { return static_cast<uint16_t>(lane_src(w, in.src[k], lane)); };
    const auto i16 = [&](uint32_t k, uint32_t lane) { return static_cast<int16_t>(lane_src(w, in.src[k], lane)); };
    const auto half = [&](uint32_t k, uint32_t lane) { return static_cast<float>(lane_half(w, in.src[k], lane)); };
    switch (op.hash()) {
  case "v_nop"_op.hash: case "v_clrexcp"_op.hash:
    if (!(op == "v_nop"_op || op == "v_clrexcp"_op)) goto L_ladder_11;
    {
    }
    break;
  case "v_cvt_f32_ubyte1_e32"_op.hash: case "v_cvt_f32_ubyte2_e32"_op.hash: case "v_cvt_f32_ubyte3_e32"_op.hash:
    if (!(op == "v_cvt_f32_ubyte1_e32"_op || op == "v_cvt_f32_ubyte2_e32"_op || op == "v_cvt_f32_ubyte3_e32"_op)) goto L_ladder_11;
    {
      const uint32_t at = 8 * static_cast<uint32_t>(op.substr(15, 1)[0] - '0');   // "v_cvt_f32_ubyte1_e32"[15]
      each([&](uint32_t lane) {
        write_float(w, in, lane, static_cast<float>((lane_src(w, in.src[0], lane) >> at) & 0xFF));
      });
    }
    break;
  case "v_cvt_flr_i32_f32_e32"_op.hash:
    if (!(op == "v_cvt_flr_i32_f32_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        const float f = std::floor(lane_float(w, in.src[0], lane));
        write_lane(w, in.dst[0], lane,
                   static_cast<uint32_t>(std::isnan(f) ? 0 : f <= -2147483648.0f ? INT32_MIN
                                                          : f >= 2147483648.0f   ? INT32_MAX
                                                                                 : static_cast<int32_t>(f)));
      });
    }
    break;
  case "v_ffbl_b32_e32"_op.hash:
    if (!(op == "v_ffbl_b32_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {   // the lowest set bit, or -1
        const uint32_t v = lane_src(w, in.src[0], lane);
        write_lane(w, in.dst[0], lane, v ? static_cast<uint32_t>(__builtin_ctz(v)) : 0xFFFFFFFFu);
      });
    }
    break;
  case "v_ffbh_i32_e32"_op.hash:
    if (!(op == "v_ffbh_i32_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {   // the first bit from the top unlike the sign, or -1
        const uint32_t v = lane_src(w, in.src[0], lane), x = v >> 31 ? ~v : v;
        write_lane(w, in.dst[0], lane, x ? static_cast<uint32_t>(__builtin_clz(x)) : 0xFFFFFFFFu);
      });
    }
    break;
  case "v_frexp_mant_f64_e32"_op.hash: case "v_frexp_exp_i32_f64_e32"_op.hash:
    if (!(op == "v_frexp_mant_f64_e32"_op || op == "v_frexp_exp_i32_f64_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {   // as the float forms: an infinity or a NaN is its own mantissa, exponent 0
        const double x = lane_double(w, in.src[0], lane);
        int e = 0;
        const double m = std::isfinite(x) ? std::frexp(x, &e) : x;
        if (!std::isfinite(x)) e = 0;
        if (op == "v_frexp_mant_f64_e32"_op) write_double(w, in, lane, m);
        else write_lane(w, in.dst[0], lane, static_cast<uint32_t>(e));
      });
    }
    break;
  case "v_fract_f64_e32"_op.hash:
    if (!(op == "v_fract_f64_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        // x - floor(x), held below 1: the largest double under 1 for a tiny
        // negative x, where the difference would round up to 1.
        const double x = lane_double(w, in.src[0], lane);
        const double r = std::isinf(x) ? std::numeric_limits<double>::quiet_NaN()
                                       : std::isnan(x) ? x : std::fmin(x - std::floor(x), 0x1.fffffffffffffp-1);
        write_double(w, in, lane, r);
      });
    }
    break;
  case "v_cvt_f16_u16_e32"_op.hash: case "v_cvt_f16_i16_e32"_op.hash:
    if (!(op == "v_cvt_f16_u16_e32"_op || op == "v_cvt_f16_i16_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        write_half(w, in, lane,
                   static_cast<_Float16>(op == "v_cvt_f16_u16_e32"_op ? static_cast<float>(u16(0, lane))
                                                                     : static_cast<float>(i16(0, lane))));
      });
    }
    break;
  case "v_cvt_u16_f16_e32"_op.hash: case "v_cvt_i16_f16_e32"_op.hash:
    if (!(op == "v_cvt_u16_f16_e32"_op || op == "v_cvt_i16_f16_e32"_op)) goto L_ladder_11;
    {
      // Toward zero, held to what 16 bits hold, and a NaN to zero.
      each([&](uint32_t lane) {
        const float f = half(0, lane);
        const float lo = op == "v_cvt_u16_f16_e32"_op ? 0.0f : -32768.0f, hi = op == "v_cvt_u16_f16_e32"_op ? 65535.0f : 32767.0f;
        const int32_t v = std::isnan(f) ? 0 : static_cast<int32_t>(std::trunc(std::clamp(f, lo, hi)));
        write_lane(w, in.dst[0], lane, static_cast<uint16_t>(v));
      });
    }
    break;
  case "v_rcp_f16_e32"_op.hash: case "v_sqrt_f16_e32"_op.hash: case "v_rsq_f16_e32"_op.hash: case "v_log_f16_e32"_op.hash: case "v_exp_f16_e32"_op.hash: case "v_floor_f16_e32"_op.hash: case "v_ceil_f16_e32"_op.hash: case "v_trunc_f16_e32"_op.hash: case "v_rndne_f16_e32"_op.hash:
    if (!(op == "v_rcp_f16_e32"_op || op == "v_sqrt_f16_e32"_op || op == "v_rsq_f16_e32"_op ||
               op == "v_log_f16_e32"_op || op == "v_exp_f16_e32"_op || op == "v_floor_f16_e32"_op ||
               op == "v_ceil_f16_e32"_op || op == "v_trunc_f16_e32"_op || op == "v_rndne_f16_e32"_op)) goto L_ladder_11;
    {
      // Worked out in float, which holds a half exactly, and rounded once
      // to a half. The log and the exponential are base 2.
      each([&](uint32_t lane) {
        const float x = half(0, lane);
        const float r = op == "v_rcp_f16_e32"_op    ? 1.0f / x
                        : op == "v_sqrt_f16_e32"_op ? std::sqrt(x)
                        : op == "v_rsq_f16_e32"_op  ? 1.0f / std::sqrt(x)
                        : op == "v_log_f16_e32"_op  ? std::log2(x)
                        : op == "v_exp_f16_e32"_op  ? std::exp2(x)
                        : op == "v_floor_f16_e32"_op ? std::floor(x)
                        : op == "v_ceil_f16_e32"_op ? std::ceil(x)
                        : op == "v_trunc_f16_e32"_op ? std::trunc(x)
                                                     : std::nearbyint(x);
        write_half(w, in, lane, static_cast<_Float16>(nan_made_of(r, x)));
      });
    }
    break;
  case "v_subrev_f32_e32"_op.hash:
    if (!(op == "v_subrev_f32_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) { write_float(w, in, lane, nan_sub<0>(lane_float(w, in.src[1], lane), lane_float(w, in.src[0], lane))); });
    }
    break;
  case "v_subrev_f16_e32"_op.hash:
    if (!(op == "v_subrev_f16_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) { write_half(w, in, lane, static_cast<_Float16>(half(1, lane) - half(0, lane))); });
    }
    break;
  case "v_subrev_u16_e32"_op.hash:
    if (!(op == "v_subrev_u16_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        const int32_t d = int32_t{u16(1, lane)} - u16(0, lane);
        write_lane(w, in.dst[0], lane, static_cast<uint16_t>(in.clamp ? std::max(d, 0) : d));
      });
    }
    break;
  case "v_mul_hi_u32_u24_e32"_op.hash:
    if (!(op == "v_mul_hi_u32_u24_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        const uint64_t p = uint64_t{lane_src(w, in.src[0], lane) & 0xFFFFFF} * (lane_src(w, in.src[1], lane) & 0xFFFFFF);
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(p >> 32));
      });
    }
    break;
  case "v_ashrrev_i16_e32"_op.hash:
    if (!(op == "v_ashrrev_i16_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, static_cast<uint16_t>(i16(1, lane) >> (lane_src(w, in.src[0], lane) & 15)));
      });
    }
    break;
  case "v_max_u16_e32"_op.hash: case "v_min_u16_e32"_op.hash:
    if (!(op == "v_max_u16_e32"_op || op == "v_min_u16_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        const uint16_t x = u16(0, lane), y = u16(1, lane);
        write_lane(w, in.dst[0], lane, op == "v_max_u16_e32"_op ? std::max(x, y) : std::min(x, y));
      });
    }
    break;
  case "v_max_i16_e32"_op.hash: case "v_min_i16_e32"_op.hash:
    if (!(op == "v_max_i16_e32"_op || op == "v_min_i16_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        const int16_t x = i16(0, lane), y = i16(1, lane);
        write_lane(w, in.dst[0], lane, static_cast<uint16_t>(op == "v_max_i16_e32"_op ? std::max(x, y) : std::min(x, y)));
      });
    }
    break;
  case "v_xnor_b32_e32"_op.hash:
    if (!(op == "v_xnor_b32_e32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) { write_lane(w, in.dst[0], lane, ~(lane_src(w, in.src[0], lane) ^ lane_src(w, in.src[1], lane))); });
    }
    break;
  case "v_med3_u32"_op.hash:
    if (!(op == "v_med3_u32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        const uint32_t x = lane_src(w, in.src[0], lane), y = lane_src(w, in.src[1], lane), z = lane_src(w, in.src[2], lane);
        write_lane(w, in.dst[0], lane, std::max(std::min(x, y), std::min(std::max(x, y), z)));
      });
    }
    break;
  case "v_max3_u32"_op.hash:
    if (!(op == "v_max3_u32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   std::max({lane_src(w, in.src[0], lane), lane_src(w, in.src[1], lane), lane_src(w, in.src[2], lane)}));
      });
    }
    break;
  case "v_alignbyte_b32"_op.hash:
    if (!(op == "v_alignbyte_b32"_op)) goto L_ladder_11;
    {
      // As v_alignbit_b32, in bytes: the 32 bits that start where the third source's low two bits say.
      each([&](uint32_t lane) {
        const uint64_t pair = static_cast<uint64_t>(lane_src(w, in.src[0], lane)) << 32 | lane_src(w, in.src[1], lane);
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(pair >> (8 * (lane_src(w, in.src[2], lane) & 3))));
      });
    }
    break;
  case "v_lerp_u8"_op.hash:
    if (!(op == "v_lerp_u8"_op)) goto L_ladder_11;
    {
      // Each byte: the average of the two sources', 0.5 rounded up where the third's byte has its low bit set.
      each([&](uint32_t lane) {
        const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane), c = lane_src(w, in.src[2], lane);
        uint32_t r = 0;
        for (uint32_t k = 0; k < 4; ++k)
          r |= (((a >> 8 * k & 0xFF) + (b >> 8 * k & 0xFF) + (c >> 8 * k & 1)) >> 1) << 8 * k;
        write_lane(w, in.dst[0], lane, r);
      });
    }
    break;
  case "v_sad_u8"_op.hash: case "v_sad_hi_u8"_op.hash: case "v_msad_u8"_op.hash:
    if (!(op == "v_sad_u8"_op || op == "v_sad_hi_u8"_op || op == "v_msad_u8"_op)) goto L_ladder_11;
    {
      // The sum of the absolute differences of the four bytes, added to the third source (shifted up 16 first
      // for the hi form); the masked form leaves out the bytes where the second source, the reference, is zero.
      each([&](uint32_t lane) {
        const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
        const uint64_t r = (uint64_t{sad_bytes(a, b, op == "v_msad_u8"_op)} << (op == "v_sad_hi_u8"_op ? 16 : 0)) + lane_src(w, in.src[2], lane);
        write_lane(w, in.dst[0], lane, in.clamp ? static_cast<uint32_t>(std::min<uint64_t>(r, 0xFFFFFFFFu)) : static_cast<uint32_t>(r));   // (clamped, it saturates)
      });
    }
    break;
  case "v_sad_u16"_op.hash:
    if (!(op == "v_sad_u16"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
        const auto d = [](uint32_t x, uint32_t y) { return x > y ? x - y : y - x; };
        const uint64_t r = uint64_t{d(a & 0xFFFF, b & 0xFFFF)} + d(a >> 16, b >> 16) + lane_src(w, in.src[2], lane);
        write_lane(w, in.dst[0], lane, in.clamp ? static_cast<uint32_t>(std::min<uint64_t>(r, 0xFFFFFFFFu)) : static_cast<uint32_t>(r));   // (clamped, it saturates)
      });
    }
    break;
  case "v_sad_u32"_op.hash:
    if (!(op == "v_sad_u32"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
        uint64_t r = uint64_t{a > b ? a - b : b - a} + lane_src(w, in.src[2], lane);
        if (in.clamp) r = std::min<uint64_t>(r, 0xFFFFFFFFu);
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(r));
      });
    }
    break;
  case "v_qsad_pk_u16_u8"_op.hash: case "v_mqsad_pk_u16_u8"_op.hash:
    if (!(op == "v_qsad_pk_u16_u8"_op || op == "v_mqsad_pk_u16_u8"_op)) goto L_ladder_11;
    {
      // Four sums over the first source's (a 64-bit array of eight bytes) four overlapping windows of four
      // bytes, against the second source's four; each added to a 16-bit piece of the third, and kept to 16 bits.
      each([&](uint32_t lane) {
        const uint64_t a = lane_src64(w, in.src[0], lane), c = lane_src64(w, in.src[2], lane);
        const uint32_t ref = lane_src(w, in.src[1], lane);
        uint64_t r = 0;
        for (uint32_t k = 0; k < 4; ++k)
          r |= uint64_t{(sad_bytes(static_cast<uint32_t>(a >> 8 * k), ref, op == "v_mqsad_pk_u16_u8"_op) +
                         static_cast<uint32_t>(c >> 16 * k)) & 0xFFFF} << 16 * k;
        write_lane64(w, in.dst[0], lane, r);
      });
    }
    break;
  case "v_mqsad_u32_u8"_op.hash:
    if (!(op == "v_mqsad_u32_u8"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        const uint64_t a = lane_src64(w, in.src[0], lane);
        const uint32_t ref = lane_src(w, in.src[1], lane);
        uint32_t acc[4];
        for (uint32_t k = 0; k < 4; ++k) acc[k] = word(w, in.src[2], k, lane);
        for (uint32_t k = 0; k < 4; ++k)
          set_word(w, in.dst[0], k, lane, sad_bytes(static_cast<uint32_t>(a >> 8 * k), ref, true) + acc[k]);
      });
    }
    break;
  case "v_cvt_pk_u8_f32"_op.hash:
    if (!(op == "v_cvt_pk_u8_f32"_op)) goto L_ladder_11;
    {
      // The first source as a byte (toward zero, held to 0..255) in the byte the second names, in the third.
      each([&](uint32_t lane) {
        const float x = lane_float(w, in.src[0], lane);
        const uint32_t at = 8 * (lane_src(w, in.src[1], lane) & 3);
        const uint32_t byte = std::isnan(x) || x <= 0 ? 0 : x >= 255 ? 255 : static_cast<uint32_t>(x);
        write_lane(w, in.dst[0], lane, (lane_src(w, in.src[2], lane) & ~(0xFFu << at)) | byte << at);
      });
    }
    break;
  case "v_mad_i32_i16"_op.hash:
    if (!(op == "v_mad_i32_i16"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        if (in.clamp) {
          const int64_t v = int64_t{i16(0, lane)} * i16(1, lane) + static_cast<int32_t>(lane_src(w, in.src[2], lane));
          write_lane(w, in.dst[0], lane, static_cast<uint32_t>(std::clamp<int64_t>(v, INT32_MIN, INT32_MAX)));
          return;
        }
        write_lane(w, in.dst[0], lane,
                   static_cast<uint32_t>(i16(0, lane) * i16(1, lane)) + lane_src(w, in.src[2], lane));   // wraps, as the hardware's 32-bit add does
      });
    }
    break;
  case "v_med3_i16"_op.hash: case "v_med3_u16"_op.hash:
    if (!(op == "v_med3_i16"_op || op == "v_med3_u16"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        if (op == "v_med3_i16"_op) {
          const int16_t x = i16(0, lane), y = i16(1, lane), z = i16(2, lane);
          write_lane(w, in.dst[0], lane, static_cast<uint16_t>(std::max(std::min(x, y), std::min(std::max(x, y), z))));
        } else {
          const uint16_t x = u16(0, lane), y = u16(1, lane), z = u16(2, lane);
          write_lane(w, in.dst[0], lane, std::max(std::min(x, y), std::min(std::max(x, y), z)));
        }
      });
    }
    break;
  case "v_min3_f16"_op.hash: case "v_max3_f16"_op.hash: case "v_med3_f16"_op.hash: case "v_mad_f16"_op.hash:
    if (!(op == "v_min3_f16"_op || op == "v_max3_f16"_op || op == "v_med3_f16"_op || op == "v_mad_f16"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        uint32_t bits = 0;
        if (in.arch == gcn::Target::Gfx1030 && op != "v_mad_f16"_op && rdna2_minmax3_nan(w, in, lane, true, &bits)) {
          write_half(w, in, lane, std::bit_cast<_Float16>(static_cast<uint16_t>(bits)));
          return;
        }
        const float x = half(0, lane), y = half(1, lane), z = half(2, lane);
        float r;
        if (op == "v_min3_f16"_op) r = std::fmin(std::fmin(x, y), z);
        else if (op == "v_max3_f16"_op) r = std::fmax(std::fmax(x, y), z);
        else if (op == "v_mad_f16"_op) {
          // The MAD forms are not fused: "1ULP accuracy" where V_FMA_F16 is the "Fused half precision multiply add. 0.5ULP accuracy"
          // (CDNA2 guide 12.9, CDNA3 and CDNA4 guides, V_MAD_F16 and V_FMA_F16), and LLVM defines the node v_mad_f16 is selected for
          // (ISD::FMAD) as "the same result as the separately rounded operations". So the product is rounded to a half, then added.
          // (RDNA's v_mad_f16 is left as it was.)
          const bool cdna = in.arch == gcn::Target::Gfx90a || in.arch == gcn::Target::Gfx942 || in.arch == gcn::Target::Gfx950;
          r = cdna ? static_cast<float>(static_cast<_Float16>(x * y)) + z : x * y + z;
        }
        else r = std::isnan(x) || std::isnan(y) || std::isnan(z) ? std::fmin(std::fmin(x, y), z)
                                                                  : std::fmax(std::fmin(x, y), std::fmin(std::fmax(x, y), z));
        write_half(w, in, lane, static_cast<_Float16>(r));
      });
    }
    break;
  case "v_mad_u16"_op.hash: case "v_mad_i16"_op.hash:
    if (!(op == "v_mad_u16"_op || op == "v_mad_i16"_op)) goto L_ladder_11;
    {
      each([&](uint32_t lane) {
        if (in.clamp) {   // CLAMP "supports saturation" (CDNA3 and CDNA4 guides, 6.5; an RX 6800 saturates too)
          const int64_t v = op == "v_mad_u16"_op ? int64_t{u16(0, lane)} * u16(1, lane) + u16(2, lane)
                                                 : int64_t{i16(0, lane)} * i16(1, lane) + i16(2, lane);
          write_lane(w, in.dst[0], lane, static_cast<uint16_t>(op == "v_mad_u16"_op ? std::min<int64_t>(v, 65535) : std::clamp<int64_t>(v, -32768, 32767)));
          return;
        }
        const uint32_t v = op == "v_mad_u16"_op ? static_cast<uint32_t>(u16(0, lane)) * u16(1, lane) + u16(2, lane)
                                                : static_cast<uint32_t>(i16(0, lane) * i16(1, lane) + i16(2, lane));
        write_lane(w, in.dst[0], lane, v & 0xFFFF);
      });
    }
    break;
  case "v_cvt_pk_i16_f32"_op.hash: case "v_cvt_pk_u16_f32"_op.hash:
    if (!(op == "v_cvt_pk_i16_f32"_op || op == "v_cvt_pk_u16_f32"_op)) goto L_ladder_11;
    {
      // Each float to a 16-bit integer, packed (CDNA5 ISA: v_cvt_i16_f32 and v_cvt_u16_f32 of S0 into the low half and S1 into
      // the high one). The document does not define those two helpers; assumed here, as the 32-bit conversions are: toward
      // zero, out-of-range values saturate, a NaN is zero.
      const bool is_signed = op == "v_cvt_pk_i16_f32"_op;
      const auto conv = [&](float f) -> uint32_t {
        if (std::isnan(f)) return 0;
        const double t = std::trunc(static_cast<double>(f));
        return static_cast<uint16_t>(is_signed ? static_cast<int16_t>(std::clamp(t, -32768.0, 32767.0)) : static_cast<uint16_t>(std::clamp(t, 0.0, 65535.0)));
      };
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, conv(lane_float(w, in.src[0], lane)) | conv(lane_float(w, in.src[1], lane)) << 16);
      });
    }
    break;
  default: L_ladder_11:
    if (std::string_view(in.name).substr(0, 14) == "v_cvt_scale_pk") {
          const std::string& name = in.name;
          // 4-, 6- and 8-bit floats widened to 16- or 32-bit ones and scaled by an E8M0 block scale, 2^(scale - 127) (CDNA5 ISA, 7.6.3):
          // v_cvt_scale_pk{8,16}_{f16,bf16,f32}_{fp4,fp6,bf6,fp8,bf8}, scale_sel in OPSEL. Which scale byte, of which lane's S1, a data lane
          // takes is Table 36 (4- and 6-bit) or Table 37 (8-bit) of the document: lane L (row L & 15, half L / 16) reads S1 of lane
          // (L & 15) + 16 * A, byte `byte`, with, for 4 and 6 bits, A = OPSEL[0] and byte = OPSEL[2] ? 2 * half + OPSEL[1] : 2 * OPSEL[1] + half;
          // for 8 bits with OPSEL[3] = 0, A = OPSEL[0] and byte = 2 * OPSEL[1] + OPSEL[2] (the same for both halves); with OPSEL[3] = 1,
          // A = OPSEL[1] and byte = 2 * OPSEL[1] + half, OPSEL[2] reserved (refused). (The pseudocode's `S1[OPSEL * 8 +: 8]` reads only
          // the lane's own register, which agrees where S1 is the same in every lane.) Assumed, not stated: a scale of 0xFF (E8M0's NaN)
          // gives NaN; results are exact but for overflow, then rounded to nearest even to the 16-bit type (denormals kept).
          const bool pk16 = name.rfind("v_cvt_scale_pk16_", 0) == 0;
          const std::string rest = name.substr(pk16 ? 17 : 16);
          const size_t us = rest.find('_');
          const std::string to = rest.substr(0, us), from = rest.substr(us + 1);
          const F8* t = from == "fp4" ? &kFp4 : from == "fp6" ? &kFp6 : from == "bf6" ? &kBf6 : from == "fp8" ? &kOcpFp8 : &kOcpBf8;
          const uint32_t sbits = t->bits, n = pk16 ? 16 : 8, opsel = in.op_sel & 15;
          const bool narrow = sbits < 8;
          if (!narrow && (opsel & 8) && (opsel & 4))
            throw Error::make(Err::Unsupported, name, " with scale_sel ", opsel, ": Table 37 of the CDNA5 ISA marks it reserved");
          each([&](uint32_t lane) {
            const uint32_t row = lane & 15, half = lane >> 4;
            uint32_t src_lane, byte;
            if (narrow) {
              src_lane = row + 16 * (opsel & 1);
              byte = (opsel & 4) ? 2 * half + ((opsel >> 1) & 1) : 2 * ((opsel >> 1) & 1) + half;
            } else if (!(opsel & 8)) {
              src_lane = row + 16 * (opsel & 1);
              byte = 2 * ((opsel >> 1) & 1) + ((opsel >> 2) & 1);
            } else {
              src_lane = row + 16 * ((opsel >> 1) & 1);
              byte = 2 * ((opsel >> 1) & 1) + half;
            }
            const Operand& s1 = in.src[1];
            const uint32_t sreg = s1.kind == OperandKind::Vgpr ? w.vgpr[s1.index][src_lane] : lane_src(w, s1, lane);
            const uint32_t e = (sreg >> (8 * byte)) & 0xFF;
            const uint32_t out_bits = to == "f32" ? 32 : 16;
            for (uint32_t i = 0; i < n; ++i) {
              const uint32_t at = i * sbits;
              uint32_t code = word(w, in.src[0], at / 32, lane) >> (at % 32);
              if (at % 32 + sbits > 32) code |= word(w, in.src[0], at / 32 + 1, lane) << (32 - at % 32);
              const float v = f8_to_float(code & ((1u << sbits) - 1), *t);
              const double scaled = e == 0xFF || std::isnan(v) ? std::numeric_limits<double>::quiet_NaN() : std::ldexp(static_cast<double>(v), static_cast<int>(e) - 127);
              const float f = static_cast<float>(scaled);
              uint32_t bits;
              if (to == "f32") {
                bits = as_bits(f);
              } else if (to == "f16") {
                _Float16 h = static_cast<_Float16>(f);
                if (std::isinf(static_cast<float>(h)) && std::isfinite(v) && e != 0xFF && fp16_ovfl(w, in)) h = static_cast<_Float16>(f < 0 ? -65504.0f : 65504.0f);
                bits = as_bits(h);
              } else {
                bits = to_bf16(f);
                if ((bits & 0x7FFF) == 0x7F80 && std::isfinite(v) && e != 0xFF && fp16_ovfl(w, in)) bits = (f < 0 ? 0x8000u : 0u) | 0x7F7Fu;
              }
              const uint32_t reg = i * out_bits / 32;
              if (out_bits == 32) set_word(w, in.dst[0], reg, lane, bits);
              else {
                uint32_t cur = i % 2 ? word(w, in.dst[0], reg, lane) : 0;
                cur = (cur & ~(0xFFFFu << (16 * (i % 2)))) | (bits & 0xFFFFu) << (16 * (i % 2));
                set_word(w, in.dst[0], reg, lane, cur);
              }
            }
          });
        } else {
      switch (op.hash()) {
        case "v_cvt_pk_i16_i32"_op.hash:
          if (!(op == "v_cvt_pk_i16_i32"_op)) goto L_ladder_12;
          {
            each([&](uint32_t lane) {
              const auto sat = [](int32_t v) { return static_cast<uint16_t>(std::clamp<int32_t>(v, INT16_MIN, INT16_MAX)); };
              write_lane(w, in.dst[0], lane,
                         sat(static_cast<int32_t>(lane_src(w, in.src[0], lane))) |
                             static_cast<uint32_t>(sat(static_cast<int32_t>(lane_src(w, in.src[1], lane)))) << 16);
            });
          }
          break;
        case "v_cvt_pknorm_i16_f32"_op.hash: case "v_cvt_pknorm_u16_f32"_op.hash: case "v_cvt_pknorm_i16_f16"_op.hash: case "v_cvt_pknorm_u16_f16"_op.hash:
          if (!(op == "v_cvt_pknorm_i16_f32"_op || op == "v_cvt_pknorm_u16_f32"_op ||
                     op == "v_cvt_pknorm_i16_f16"_op || op == "v_cvt_pknorm_u16_f16"_op)) goto L_ladder_12;
          {
            // Two floats (or halves) held to -1..1 (0..1 unsigned) and scaled to the 16-bit range, to nearest even;
            // a NaN gives zero.
            each([&](uint32_t lane) {
              const bool half_in = op == "v_cvt_pknorm_i16_f16"_op || op == "v_cvt_pknorm_u16_f16"_op;
              const bool is_signed = op == "v_cvt_pknorm_i16_f32"_op || op == "v_cvt_pknorm_i16_f16"_op;
              const auto norm = [&](uint32_t k) -> uint32_t {
                const double x = half_in ? static_cast<double>(half(k, lane)) : static_cast<double>(lane_float(w, in.src[k], lane));
                if (std::isnan(x)) return 0;
                if (is_signed) return static_cast<uint16_t>(static_cast<int16_t>(std::nearbyint(std::clamp(x, -1.0, 1.0) * 32767.0)));
                return static_cast<uint16_t>(std::nearbyint(std::clamp(x, 0.0, 1.0) * 65535.0));
              };
              write_lane(w, in.dst[0], lane, norm(0) | norm(1) << 16);
            });
          }
          break;
        case "v_add_i16"_op.hash: case "v_sub_i16"_op.hash:
          if (!(op == "v_add_i16"_op || op == "v_sub_i16"_op)) goto L_ladder_12;
          {
            each([&](uint32_t lane) {
              int32_t r = op == "v_add_i16"_op ? i16(0, lane) + i16(1, lane) : i16(0, lane) - i16(1, lane);
              if (in.clamp) r = std::clamp<int32_t>(r, INT16_MIN, INT16_MAX);
              write_lane(w, in.dst[0], lane, static_cast<uint16_t>(r));
            });
          }
          break;
        case "v_mul_legacy_f32"_op.hash:
          if (!(op == "v_mul_legacy_f32"_op)) goto L_ladder_12;
          {
            // The DX9 multiply: zero times anything (infinity and NaN too) is zero.
            each([&](uint32_t lane) {
              const float x = lane_float(w, in.src[0], lane), y = lane_float(w, in.src[1], lane);
              write_float(w, in, lane, x == 0 || y == 0 ? 0.0f : nan_mul<0>(x, y));
            });
          }
          break;
        case "v_mad_u32_u16"_op.hash:
          if (!(op == "v_mad_u32_u16"_op)) goto L_ladder_12;
          {
            each([&](uint32_t lane) {
              if (in.clamp) {
                write_lane(w, in.dst[0], lane, static_cast<uint32_t>(std::min<uint64_t>(uint64_t{u16(0, lane)} * u16(1, lane) + lane_src(w, in.src[2], lane), 0xFFFFFFFFull)));
                return;
              }
              write_lane(w, in.dst[0], lane, uint32_t{u16(0, lane)} * u16(1, lane) + lane_src(w, in.src[2], lane));
            });
          }
          break;
        case "v_min3_i16"_op.hash: case "v_max3_i16"_op.hash:
          if (!(op == "v_min3_i16"_op || op == "v_max3_i16"_op)) goto L_ladder_12;
          {
            each([&](uint32_t lane) {
              const int16_t x = i16(0, lane), y = i16(1, lane), z = i16(2, lane);
              write_lane(w, in.dst[0], lane,
                         static_cast<uint16_t>(op == "v_min3_i16"_op ? std::min({x, y, z}) : std::max({x, y, z})));
            });
          }
          break;
        case "v_min3_u16"_op.hash: case "v_max3_u16"_op.hash:
          if (!(op == "v_min3_u16"_op || op == "v_max3_u16"_op)) goto L_ladder_12;
          {
            each([&](uint32_t lane) {
              const uint16_t x = u16(0, lane), y = u16(1, lane), z = u16(2, lane);
              write_lane(w, in.dst[0], lane, op == "v_min3_u16"_op ? std::min({x, y, z}) : std::max({x, y, z}));
            });
          }
          break;
        case "v_div_fixup_f16"_op.hash:
          if (!(op == "v_div_fixup_f16"_op)) goto L_ladder_12;
          {
            // As the float form, over halves: the quotient, with what the
            // division sequence cannot do filled in.
            each([&](uint32_t lane) {
              const float q = half(0, lane), den = half(1, lane), num = half(2, lane);
              const float inf = std::numeric_limits<float>::infinity();
              float out = q;
              if (std::isnan(num) || std::isnan(den)) out = std::numeric_limits<float>::quiet_NaN();
              else if (den == 0) out = num == 0 ? std::numeric_limits<float>::quiet_NaN()
                                                : std::copysign(inf, num) * std::copysign(1.0f, den);
              else if (std::isinf(den) || num == 0)   // (x/inf and 0/y: the guides' pseudocode, and an RX 6800, give the zero for 0/y too)
                out = std::isinf(num) ? std::numeric_limits<float>::quiet_NaN() : std::copysign(0.0f, num) * std::copysign(1.0f, den);
              else if (std::isinf(num)) out = std::copysign(inf, num) * std::copysign(1.0f, den);
              else out = std::signbit(den) != std::signbit(num) ? -std::fabs(q) : std::fabs(q);   // the quotient's sign is the operands' (CDNA3 ISA)
              write_half(w, in, lane, static_cast<_Float16>(out));
            });
          }
          break;
        case "v_trig_preop_f64"_op.hash:
          if (!(op == "v_trig_preop_f64"_op)) goto L_ladder_12;
          {
            // 53 bits of 2/pi, from the 53 * n'th on (n the second source's low
            // five bits), further on for a large first source, scaled so that the
            // pieces a kernel asks for add up to 2/pi.
            each([&](uint32_t lane) {
              const uint64_t bits = as_bits(lane_double(w, in.src[0], lane));
              const int32_t exponent = static_cast<int32_t>((bits >> 52) & 0x7FF);
              uint32_t shift = (lane_src(w, in.src[1], lane) & 31) * 53;
              if (exponent > 1077) shift += static_cast<uint32_t>(exponent - 1077);
              int scale = -53 - static_cast<int>(shift);
              if (exponent >= 1968) scale += 128;
              write_double(w, in, lane, std::ldexp(static_cast<double>(two_over_pi_bits(shift)), scale));
            });
          }
          break;
        case "v_bfm_b32"_op.hash:
          if (!(op == "v_bfm_b32"_op)) goto L_ladder_12;
          {
            each([&](uint32_t lane) {
              const uint32_t width = lane_src(w, in.src[0], lane) & 31, at = lane_src(w, in.src[1], lane) & 31;
              write_lane(w, in.dst[0], lane, ((1u << width) - 1) << at);
            });
          }
          break;
        case "v_cvt_pk_u16_u32"_op.hash:
          if (!(op == "v_cvt_pk_u16_u32"_op)) goto L_ladder_12;
          {
            each([&](uint32_t lane) {
              write_lane(w, in.dst[0], lane,
                         std::min(lane_src(w, in.src[0], lane), 0xFFFFu) | std::min(lane_src(w, in.src[1], lane), 0xFFFFu) << 16);
            });
          }
          break;
        case "v_add_i32"_op.hash: case "v_sub_i32"_op.hash:
          if (!(op == "v_add_i32"_op || op == "v_sub_i32"_op)) goto L_ladder_12;
          {
            // Signed, wrapping, or held to the int32 range where the clamp is asked.
            each([&](uint32_t lane) {
              const int64_t x = static_cast<int32_t>(lane_src(w, in.src[0], lane)), y = static_cast<int32_t>(lane_src(w, in.src[1], lane));
              int64_t r = op == "v_add_i32"_op ? x + y : x - y;
              if (in.clamp) r = std::clamp<int64_t>(r, INT32_MIN, INT32_MAX);
              write_lane(w, in.dst[0], lane, static_cast<uint32_t>(r));
            });
          }
          break;
        default: L_ladder_12:
          if (op.rfind("v_pk_", 0) == 0 && (op.find("_u16") != std::string::npos || op.find("_i16") != std::string::npos ||
                                                         op.find("_b16") != std::string::npos)) {
                // Two 16-bit integers in one register, each its own arithmetic.
                const std::string name = op;
                // (Which arithmetic, worked out once for the instruction rather than by comparing its name in each half of each lane.)
                enum Kind { MulLo, AddU, AddI, SubU, SubI, Shl, Shr, Ashr, MaxI, MinI, MaxU, MinU, MadU, MadI, Unimplemented };
                const Kind kind = name == "v_pk_mul_lo_u16" ? MulLo : name == "v_pk_add_u16" ? AddU : name == "v_pk_add_i16" ? AddI
                                  : name == "v_pk_sub_u16" ? SubU : name == "v_pk_sub_i16" ? SubI : name == "v_pk_lshlrev_b16" ? Shl
                                  : name == "v_pk_lshrrev_b16" ? Shr : name == "v_pk_ashrrev_i16" ? Ashr : name == "v_pk_max_i16" ? MaxI
                                  : name == "v_pk_min_i16" ? MinI : name == "v_pk_max_u16" ? MaxU : name == "v_pk_min_u16" ? MinU
                                  : name == "v_pk_mad_u16" ? MadU : name == "v_pk_mad_i16" ? MadI : Unimplemented;
                const bool sgn = name.find("_i16") != std::string::npos;
                const bool clamps = in.clamp && (name.find("add") != std::string::npos || name.find("sub") != std::string::npos ||
                                                 name.find("mad") != std::string::npos);
                // neg_lo and neg_hi flip the top bit of an integer half as they flip a half's sign (an RX 6800: v_pk_add_u16 of zeros with
                // neg_lo:[1,0] neg_hi:[0,1] is 0x80008000; v_pk_add_i16 with neg_lo:[1,1] and clamp saturates -32768 + -32768).
                const auto part = [&](uint32_t k, uint32_t h, uint32_t lane) {
                  const uint16_t b = packed_bits(w, in, k, h, lane);
                  return static_cast<uint16_t>(((h ? in.neg_hi : in.neg_lo) >> k) & 1 ? b ^ 0x8000u : b);
                };
                each([&](uint32_t lane) {
                  uint32_t r = 0;
                  for (uint32_t h = 0; h < 2; ++h) {
                    const uint16_t x = part(0, h, lane), y = part(1, h, lane);
                    const int16_t sx = static_cast<int16_t>(x), sy = static_cast<int16_t>(y);
                    int64_t v;
                    switch (kind) {
                      case MulLo: v = int64_t{x} * y; break;
                      case AddU: v = x + y; break;
                      case AddI: v = sx + sy; break;
                      case SubU: v = x - y; break;
                      case SubI: v = sx - sy; break;
                      case Shl: v = y << (x & 15); break;
                      case Shr: v = y >> (x & 15); break;
                      case Ashr: v = sy >> (x & 15); break;
                      case MaxI: v = std::max(sx, sy); break;
                      case MinI: v = std::min(sx, sy); break;
                      case MaxU: v = std::max(x, y); break;
                      case MinU: v = std::min(x, y); break;
                      case MadU: v = int64_t{x} * y + part(2, h, lane); break;
                      case MadI: v = int64_t{sx} * sy + static_cast<int16_t>(part(2, h, lane)); break;
                      default: throw Error::make(Err::Unsupported, name, " is decoded but not implemented");
                    }
                    // The clamp holds an add or a subtract to what 16 bits hold.
                    if (clamps) v = sgn ? std::clamp<int64_t>(v, -32768, 32767) : std::clamp<int64_t>(v, 0, 65535);
                    r |= uint32_t{static_cast<uint16_t>(v)} << (16 * h);
                  }
                  write_lane(w, in.dst[0], lane, r);
                });
              } else {
            switch (op.hash()) {
              case "v_dot2_f32_f16"_op.hash:
                if (!(op == "v_dot2_f32_f16"_op)) goto L_ladder_13;
                {
                  // Two pairs of halves multiplied and added into a float: each product
                  // exact in double, the sum rounded once.
                  // neg_lo negates a source's low half and neg_hi its high one; the
                  // addend is negated by its neg_lo bit.
                  // (The whole wave at once where nothing is unusual; the lanes whose sum is a NaN, and every lane
                  // otherwise, by the loop below.)
                  struct ExecKept {
                    Wave& w;
                    uint64_t exec;
                    ~ExecKept() { w.exec = exec; }
                  } exec_kept{w, w.exec};
                  {
                    uint64_t again = 0;
                    if (dot2_f16_wave(w, in, false, &again)) {
                      if (!again) break;
                      w.exec = again;
                    }
                  }
                  each([&](uint32_t lane) {
                    float c = lane_float(w, in.src[2], lane);
                    // (an RX 6800 flushes a denormal addend, whatever MODE says, and keeps denormal halves)
                    if (in.arch == gcn::Target::Gfx1030 && std::fpclassify(c) == FP_SUBNORMAL) c = std::copysign(0.0f, c);
                    double sum = dot_flush_float(in, (in.neg_lo >> 2) & 1 ? -double(c) : double(c));
                    const double addend = sum;
                    double p[2];
                    for (uint32_t h = 0; h < 2; ++h) {
                      _Float16 a, b;
                      const uint16_t ab = packed_bits(w, in, 0, h, lane), bb = packed_bits(w, in, 1, h, lane);
                      std::memcpy(&a, &ab, 2);
                      std::memcpy(&b, &bb, 2);
                      const uint8_t neg = h ? in.neg_hi : in.neg_lo;
                      { const double X = dot_flush_half(in, neg & 1 ? -double(a) : double(a)), Y = dot_flush_half(in, neg & 2 ? -double(b) : double(b)); p[h] = first_mul(X, Y); sum = first_add(p[h], sum); }
                    }
                    // gfx1030: the two products' sum, then the addend, as its v_dot2c_f32_f16 (an RX 6800: 1 * 2^-14ish + 1 * -2^-14ish + c
                    // is c, where adding c first lost it)
                    // (An RX 6800 and an RX 6700 XT: the exact sum of the two products and the addend rounded once, tools/numerics/amd/gfx1030.dot2.txt;
                    // a NaN or an infinity among them takes the plain sums above, whose NaN the card's rule below picks.)
                    if (in.arch == gcn::Target::Gfx1030) sum = rdna2_dot2_sum(p[0], p[1], addend);
                    // Its clamp bit does not hold the result to [0, 1], as other float
                    // results' does: hip-tests' amd_mixed_dot({1, 3}, {3, 3}, 2, true)
                    // is 14 on a card, and the compiler takes the clamped form for the
                    // unclamped one.
                    const float r = dot_flush_out(in, sum);
                    write_lane(w, in.dst[0], lane, in.arch == gcn::Target::Gfx1030 && r != r ? rdna2_dot2_nan(w, in, lane, false) : as_bits(r));
                  });
                }
                break;
              case "v_swap_b32"_op.hash:
                if (!(op == "v_swap_b32"_op)) goto L_ladder_13;
                {
                  each([&](uint32_t lane) {
                    // (gfx1250's table lists both registers as outputs, so the second is a destination there.)
                    const uint32_t other = (in.src.empty() ? in.dst[1] : in.src[0]).index;
                    const uint32_t a = w.vgpr[in.dst[0].index][lane], b = w.vgpr[other][lane];
                    w.vgpr[in.dst[0].index][lane] = b;
                    w.vgpr[other][lane] = a;
                  });
                }
                break;
              case "v_permlane32_swap_b32_e32"_op.hash: case "v_permlane32_swap_b32_e64"_op.hash: case "v_permlane16_swap_b32_e32"_op.hash: case "v_permlane16_swap_b32_e64"_op.hash:
                if (!(op == "v_permlane32_swap_b32_e32"_op || op == "v_permlane32_swap_b32_e64"_op ||
                           op == "v_permlane16_swap_b32_e32"_op || op == "v_permlane16_swap_b32_e64"_op)) goto L_ladder_13;
                {
                  // gfx950: the upper 32 lanes of the first register trade places with
                  // the lower 32 of the second; or, 16 lanes to a row, each odd row of
                  // the first with the even row before it in the second. A pair is
                  // swapped where both its lanes are on.
                  // Every lane, whatever EXEC says, as the ISA's pseudocode has it.
                  const bool rows32 = op.find("permlane32") != std::string::npos;
                  // (gfx1250's table lists both registers as outputs, so the second is a destination there.)
                  auto& d = w.vgpr[in.dst[0].index];
                  auto& v = w.vgpr[(in.src.empty() ? in.dst[1] : in.src[0]).index];
                  for (uint32_t lane = 0; lane < kLanes; ++lane) {
                    const bool first = rows32 ? lane >= 32 : (lane / 16) % 2 == 1;
                    if (!first) continue;
                    const uint32_t other = rows32 ? lane - 32 : lane - 16;
                    // gfx1250's version writes only the lanes that are on (it reads them all).
                    if (in.arch == gcn::Target::Gfx1250) {
                      const uint32_t from_d = d[lane], from_v = v[other];
                      if (w.exec >> other & 1) v[other] = from_d;
                      if (w.exec >> lane & 1) d[lane] = from_v;
                    } else {
                      std::swap(d[lane], v[other]);
                    }
                  }
                }
                break;
              case "v_prng_b32_e32"_op.hash: case "v_prng_b32_e64"_op.hash:
                if (!(op == "v_prng_b32_e32"_op || op == "v_prng_b32_e64"_op)) goto L_ladder_13;
                {
                  // One step of the LFSR the CDNA4 ISA gives: shift left, and where the
                  // top bit fell off, fold in 197.
                  each([&](uint32_t lane) {
                    const uint32_t x = lane_src(w, in.src[0], lane);
                    write_lane(w, in.dst[0], lane, (x << 1) ^ (x >> 31 ? 197u : 0u));
                  });
                }
                break;
              case "v_cvt_f32_bf16_e32"_op.hash: case "v_cvt_f32_bf16_e64"_op.hash:
                if (!(op == "v_cvt_f32_bf16_e32"_op || op == "v_cvt_f32_bf16_e64"_op)) goto L_ladder_13;
                {
                  // gfx950: a bfloat16 (the low half, or the high one op_sel names) as
                  // the float it is the top half of.
                  each([&](uint32_t lane) {
                    const uint32_t x = lane_src(w, in.src[0], lane) >> (16 * (in.op_sel & 1));
                    write_float(w, in, lane, as_float((x & 0xFFFF) << 16));
                  });
                }
                break;
              case "v_accvgpr_mov_b32"_op.hash:
                if (!(op == "v_accvgpr_mov_b32"_op)) goto L_ladder_13;
                {
                  each([&](uint32_t lane) { set_word(w, in.dst[0], 0, lane, lane_src(w, in.src[0], lane)); });
                }
                break;
              default: L_ladder_13:
                {
                      return false;
                    }
                break;
            }
          }
          break;
      }
    }
    break;
}
    return true;
  }

  void vector_alu(Wave& w, const Inst& in) {
    // The sub-dword form of an instruction does what the short form does,
    // over the part of each register it names, and the cross-lane form does
    // it over the lanes it named, so both are the same arithmetic under the
    // name the short form has.
    // (Worked out when the instruction was decoded: Inst::short_name.)
    const bool decoded_once = in.flags & gcn::kInstFinal;
    const std::string made = decoded_once ? std::string() : gcn::short_name_of(in);
    const std::string& as_short = decoded_once ? in.short_name : made;
    const OpName op = as_short.empty() ? OpName(in) : OpName(as_short, decoded_once ? in.short_hash : name_hash(as_short));
    // (A sub-dword instruction may write part of its destination and pad the
    // rest with zeroes, carry the part's sign into it, or keep what was
    // there: write_lane does each.)
    // op_sel on a 16-bit long form: a source's bit reads its high half,
    // which is the sub-dword selection SDWA makes, so the instruction runs
    // as that. (The 8-bit float conversions and v_pack read their own bits;
    // RDNA's v_permlane16 and v_permlanex16 take op_sel as FI and
    // BOUND_CTRL. Rewritten as halves, a permlanex16 with FI set -- Triton's
    // row maximum across a wave32, in vLLM's attention -- moved each lane's
    // high half, and -inf arrived as a tiny positive number.)
    if (in.enc == gcn::Enc::Vop3 && (in.op_sel & 7) && in.name.find("fp8") == std::string::npos &&
        in.name.find("bf8") == std::string::npos && in.name.rfind("v_permlane", 0) != 0 && in.name.rfind("v_cvt_scale", 0) != 0) {
      const bool wide_third = in.name.find("u32_u16") != std::string::npos;   // v_mad_u32_u16's addend is 32 bits
      Inst x = in;
      for (uint32_t k = 0; k < x.src.size() && k < 3; ++k)
        if ((in.op_sel >> k) & 1) {
          if (k == 2 && wide_third) continue;
          // OPSEL works for 16-bit VGPR, SGPR and literal sources; an inline constant "only exists in the lower 16 bits"
          // and must have it clear (CDNA5 ISA, 7.1), bar the BF16 case, which this does not model.
          if (x.src[k].kind == OperandKind::Inline || x.src[k].kind == OperandKind::InlineFloat)
            throw Error::make(Err::Unsupported, in.name, " takes the high half of an inline constant, which this does not model");
          x.src[k].sel = 5;
        }
      x.op_sel &= 8;
      // gfx11's VOP3 DPP with op_sel: the first source is still the shuffled one (cross_lane_alu's, by its address), now the copy's.
      struct Repoint {
        const Operand*& at;
        const Operand* was;
        ~Repoint() { at = was; }
      } repoint{dpp_operand, dpp_operand};
      if (dpp_operand == &in.src[0]) dpp_operand = &x.src[0];
      vector_alu(w, x);
      return;
    }
    if ((in.arch == gcn::Target::Gfx950 || in.arch == gcn::Target::Gfx1250) && in.name.rfind("v_cvt_scalef32_", 0) == 0 && scalef32_narrow(w, in))
      return;
    if (in.arch == gcn::Target::Gfx950 && (in.name == "v_cvt_sr_f16_f32" || in.name == "v_cvt_sr_bf16_f32")) scalef32_sr_refused(in);
    Narrowed narrowed(*this, in);
    const InvariantSources invariant(*this, w, in);
    // gfx950 has the IEEE three-way minimum and maximum (CDNA4 ISA, V_MINIMUM3_F32, V_MAXIMUM3_F32, V_PK_MINIMUM3_F16,
    // V_PK_MAXIMUM3_F16), which gfx1250 has the same way ("IEEE minimum()/maximum()", a signaling NaN propagated).
    if ((in.arch == gcn::Target::Gfx1250 || (in.arch == gcn::Target::Gfx1200 && rdna4_ieee_family(in.name)) ||
         (in.arch == gcn::Target::Gfx950 && (op == "v_minimum3_f32"_op || op == "v_maximum3_f32"_op ||
                                             op == "v_pk_minimum3_f16"_op || op == "v_pk_maximum3_f16"_op))) &&
        cdna5_alu(w, in, op)) {return;} else if (gcn::is_rdna(in.arch) && rdna_alu(w, in, op)) {return;} else if (carry_alu(w, in)) {return;} else if (more_alu(w, in, op)) {return;} else if ((in.arch == gcn::Target::Gfx942 || in.arch == gcn::Target::Gfx950 || (in.arch == gcn::Target::Gfx90a && cdna2_defines(in.name)) ||
         ((in.arch == gcn::Target::Gfx1030 || in.arch == gcn::Target::Gfx1100 || in.arch == gcn::Target::Gfx1200) && rdna2_shares(in.name))) &&
        gfx9_added_alu(w, in)) {return;} else {
  switch (op.hash()) {
    case "v_mov_b16_e32"_op.hash: case "v_mov_b16_e64"_op.hash: case "v_mov_b16"_op.hash:
      if (!(op == "v_mov_b16_e32"_op || op == "v_mov_b16_e64"_op || op == "v_mov_b16"_op)) goto L_ladder_10;
      {
        // RDNA: a half register, or the low half of a constant, into a half.
        for (uint32_t lane = 0; lane < kLanes; ++lane)
          if (w.exec >> lane & 1) write_lane(w, in.dst[0], lane, lane_src(w, in.src[0], lane) & 0xFFFF);
        return;
      }
      break;
    case "v_writelane_b32"_op.hash:
      if (!(op == "v_writelane_b32"_op)) goto L_ladder_10;
      {
        // The one instruction here that names the lane it writes: a scalar
        // value into one lane of a register, whatever EXEC says.
        const uint32_t lane = static_cast<uint32_t>(scalar(w, in.src[1])) & 63;
        w.vgpr[in.dst[0].index][lane] = static_cast<uint32_t>(scalar(w, in.src[0]));
        return;
      }
      break;
    case "v_readlane_b32"_op.hash:
      if (!(op == "v_readlane_b32"_op)) goto L_ladder_10;
      {
        // And its reverse, one lane into a scalar register, which is just as
        // blind to EXEC. Unoptimized code spills scalars into lanes and reads
        // them back with every lane off, on the way out of a branch nobody took.
        const uint32_t which = static_cast<uint32_t>(scalar(w, in.src[1])) & (w.lanes - 1);
        write_scalar(w, in.dst[0], w.vgpr[in.src[0].index][which]);
        return;
      }
      break;
    case "v_readfirstlane_b32"_op.hash:
      if (!(op == "v_readfirstlane_b32"_op)) goto L_ladder_10;
      {
        // The first active lane; with none active, lane 0.
        write_scalar(w, in.dst[0], w.vgpr[in.src[0].index][first_active(w)]);
        return;
      }
      break;
    default: L_ladder_10: break;
  }
}
    // Which operation it is is decided once; its body then runs for each
    // lane EXEC names.
    const auto each = [&](auto&& body) {
      for (uint32_t lane = 0; lane < kLanes; ++lane)
        if (w.exec >> lane & 1) body(lane);
    };
    switch (op.hash()) {
  case "v_mov_b32_e32"_op.hash:
    if (!(op == "v_mov_b32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, lane_src(w, in.src[0], lane));
      });
    }
    break;
  case "v_add_f32_e32"_op.hash:
    if (!(op == "v_add_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, nan_add<1>(lane_float(w, in.src[0], lane), lane_float(w, in.src[1], lane)));
      });
    }
    break;
  case "v_mul_f32_e32"_op.hash:
    if (!(op == "v_mul_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, nan_mul<1>(lane_float(w, in.src[0], lane), lane_float(w, in.src[1], lane)));
      });
    }
    break;
  case "v_lshlrev_b32_e32"_op.hash:
    if (!(op == "v_lshlrev_b32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The "rev" forms shift the second source by the first.
        write_lane(w, in.dst[0], lane, lane_src(w, in.src[1], lane) << (lane_src(w, in.src[0], lane) & 31));
      });
    }
    break;
  case "v_lshrrev_b32_e32"_op.hash:
    if (!(op == "v_lshrrev_b32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, lane_src(w, in.src[1], lane) >> (lane_src(w, in.src[0], lane) & 31));
      });
    }
    break;
  case "v_ashrrev_i32_e32"_op.hash:
    if (!(op == "v_ashrrev_i32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   static_cast<uint32_t>(static_cast<int32_t>(lane_src(w, in.src[1], lane)) >>
                                         (lane_src(w, in.src[0], lane) & 31)));
      });
    }
    break;
  case "v_lshlrev_b64"_op.hash:
    if (!(op == "v_lshlrev_b64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane64(w, in.dst[0], lane, lane_src64(w, in.src[1], lane) << (lane_src(w, in.src[0], lane) & 63));
      });
    }
    break;
  case "v_lshl_add_u32"_op.hash:
    if (!(op == "v_lshl_add_u32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   (lane_src(w, in.src[0], lane) << (lane_src(w, in.src[1], lane) & 31)) +
                       lane_src(w, in.src[2], lane));
      });
    }
    break;
  case "v_lshl_add_u64"_op.hash:
    if (!(op == "v_lshl_add_u64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The shift count is S1[2:0] and must be 0 to 4: "the design treats unsupported shift counts as a shift of zero".
        const uint32_t n = lane_src(w, in.src[1], lane) & 7;
        const uint32_t shift = in.arch != gcn::Target::Gfx1250 && !is_guide_arch(in) ? lane_src(w, in.src[1], lane) & 63 : n > 4 ? 0 : n;
        write_lane64(w, in.dst[0], lane, (lane_src64(w, in.src[0], lane) << shift) + lane_src64(w, in.src[2], lane));
      });
    }
    break;
  case "v_ashrrev_i64"_op.hash:
    if (!(op == "v_ashrrev_i64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane64(w, in.dst[0], lane,
                     static_cast<uint64_t>(static_cast<int64_t>(lane_src64(w, in.src[1], lane)) >>
                                           (lane_src(w, in.src[0], lane) & 63)));
      });
    }
    break;
  case "v_and_b32_e32"_op.hash:
    if (!(op == "v_and_b32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, lane_src(w, in.src[0], lane) & lane_src(w, in.src[1], lane));
      });
    }
    break;
  case "v_or_b32_e32"_op.hash: case "v_or_b32_e64"_op.hash:
    if (!(op == "v_or_b32_e32"_op || op == "v_or_b32_e64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, lane_src(w, in.src[0], lane) | lane_src(w, in.src[1], lane));
      });
    }
    break;
  case "v_xor_b32_e32"_op.hash:
    if (!(op == "v_xor_b32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, lane_src(w, in.src[0], lane) ^ lane_src(w, in.src[1], lane));
      });
    }
    break;
  case "v_add_u32_e32"_op.hash: case "v_add_u32_e64"_op.hash:
    if (!(op == "v_add_u32_e32"_op || op == "v_add_u32_e64"_op)) goto L_ladder_9;
    {
      // The VOP3 form's clamp saturates: an unsigned sum past 32 bits is
      // their maximum (as __clzll's sum of two leading-zero counts relies on).
      each([&](uint32_t lane) {
        const uint64_t sum = uint64_t{lane_src(w, in.src[0], lane)} + lane_src(w, in.src[1], lane);
        write_lane(w, in.dst[0], lane, in.clamp && sum > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(sum));
      });
    }
    break;
  case "v_sub_u32_e32"_op.hash: case "v_sub_u32_e64"_op.hash:
    if (!(op == "v_sub_u32_e32"_op || op == "v_sub_u32_e64"_op)) goto L_ladder_9;
    {
      // Clamped, a difference below zero is zero.
      each([&](uint32_t lane) {
        const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
        write_lane(w, in.dst[0], lane, in.clamp && b > a ? 0u : a - b);
      });
    }
    break;
  case "v_add3_u32"_op.hash:
    if (!(op == "v_add3_u32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   lane_src(w, in.src[0], lane) + lane_src(w, in.src[1], lane) + lane_src(w, in.src[2], lane));
      });
    }
    break;
  case "v_mul_lo_u32"_op.hash:
    if (!(op == "v_mul_lo_u32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, lane_src(w, in.src[0], lane) * lane_src(w, in.src[1], lane));
      });
    }
    break;
  case "v_mul_hi_i32"_op.hash:
    if (!(op == "v_mul_hi_i32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const int64_t p = static_cast<int64_t>(static_cast<int32_t>(lane_src(w, in.src[0], lane))) *
                          static_cast<int32_t>(lane_src(w, in.src[1], lane));
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(static_cast<uint64_t>(p) >> 32));
      });
    }
    break;
  case "v_sub_u16_e32"_op.hash:
    if (!(op == "v_sub_u16_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const int32_t d = int32_t{static_cast<uint16_t>(lane_src(w, in.src[0], lane))} - static_cast<uint16_t>(lane_src(w, in.src[1], lane));
        write_lane(w, in.dst[0], lane, static_cast<uint16_t>(in.clamp ? std::max(d, 0) : d));
      });
    }
    break;
  case "v_add_u16_e32"_op.hash:
    if (!(op == "v_add_u16_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // 16-bit arithmetic writes the low half of the destination and zeroes
        // the high half: the compiler leaves out the mask a widening would
        // otherwise need after one of these.
        const int32_t sum = int32_t{static_cast<uint16_t>(lane_src(w, in.src[0], lane))} + static_cast<uint16_t>(lane_src(w, in.src[1], lane));
        write_lane(w, in.dst[0], lane, static_cast<uint16_t>(in.clamp ? std::min(sum, 65535) : sum));
      });
    }
    break;
  case "v_lshlrev_b16_e32"_op.hash:
    if (!(op == "v_lshlrev_b16_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   static_cast<uint16_t>(lane_src(w, in.src[1], lane) << (lane_src(w, in.src[0], lane) & 15)));
      });
    }
    break;
  case "v_mad_legacy_u16"_op.hash:
    if (!(op == "v_mad_legacy_u16"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        if (in.clamp) {   // (CDNA3 guide: "Supports saturation (unsigned 16-bit integer domain)")
          const uint64_t v = uint64_t{lane_src(w, in.src[0], lane) & 0xFFFF} * (lane_src(w, in.src[1], lane) & 0xFFFF) + (lane_src(w, in.src[2], lane) & 0xFFFF);
          write_lane(w, in.dst[0], lane, static_cast<uint16_t>(std::min<uint64_t>(v, 0xFFFF)));
          return;
        }
        write_lane(w, in.dst[0], lane,
                   static_cast<uint16_t>(lane_src(w, in.src[0], lane) * lane_src(w, in.src[1], lane) +
                                         lane_src(w, in.src[2], lane)));
      });
    }
    break;
  case "v_accvgpr_read_b32"_op.hash: case "v_accvgpr_write_b32"_op.hash:
    if (!(op == "v_accvgpr_read_b32"_op || op == "v_accvgpr_write_b32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, lane_src(w, in.src[0], lane));
      });
    }
    break;
  case "v_cvt_f64_f32_e32"_op.hash:
    if (!(op == "v_cvt_f64_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane, static_cast<double>(lane_float(w, in.src[0], lane)));
      });
    }
    break;
  case "v_cvt_f64_i32_e32"_op.hash:
    if (!(op == "v_cvt_f64_i32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane, static_cast<double>(static_cast<int32_t>(lane_src(w, in.src[0], lane))));
      });
    }
    break;
  case "v_cvt_f64_u32_e32"_op.hash:
    if (!(op == "v_cvt_f64_u32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane, static_cast<double>(lane_src(w, in.src[0], lane)));
      });
    }
    break;
  case "v_trunc_f64_e32"_op.hash:
    if (!(op == "v_trunc_f64_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane, trunc_inline(lane_double(w, in.src[0], lane)));
      });
    }
    break;
  case "v_ceil_f64_e32"_op.hash:
    if (!(op == "v_ceil_f64_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane, ceil_inline(lane_double(w, in.src[0], lane)));
      });
    }
    break;
  case "v_floor_f64_e32"_op.hash:
    if (!(op == "v_floor_f64_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane, floor_inline(lane_double(w, in.src[0], lane)));
      });
    }
    break;
  case "v_rndne_f64_e32"_op.hash:
    if (!(op == "v_rndne_f64_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane, std::nearbyint(lane_double(w, in.src[0], lane)));
      });
    }
    break;
  case "v_sqrt_f64_e32"_op.hash:
    if (!(op == "v_sqrt_f64_e32"_op)) goto L_ladder_9;
    {
      // The hardware's is good to about a unit in the last place; this is the exact one.
      each([&](uint32_t lane) { const double x = lane_double(w, in.src[0], lane); write_double(w, in, lane, nan_made_of(std::sqrt(x), x)); });
    }
    break;
  case "v_rsq_f64_e32"_op.hash:
    if (!(op == "v_rsq_f64_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // As with the reciprocal: the hardware's is a table and this is the
        // exact one, so the refinement the compiler builds around it lands on
        // the same answer either way.
        const double x = lane_double(w, in.src[0], lane);
        write_double(w, in, lane, nan_made_of(1.0 / std::sqrt(x), x));
      });
    }
    break;
  case "v_min_f64"_op.hash: case "v_max_f64"_op.hash:
    if (!(op == "v_min_f64"_op || op == "v_max_f64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const double x = lane_double(w, in.src[0], lane), y = lane_double(w, in.src[1], lane);
        write_double(w, in, lane, op == "v_min_f64"_op ? hw_min(in, w.mode, x, y) : hw_max(in, w.mode, x, y));
      });
    }
    break;
  case "v_ldexp_f64"_op.hash:
    if (!(op == "v_ldexp_f64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane,
                     std::ldexp(lane_double(w, in.src[0], lane),
                                static_cast<int32_t>(lane_src(w, in.src[1], lane))));
      });
    }
    break;
  case "v_mov_b64_e32"_op.hash:
    if (!(op == "v_mov_b64_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane64(w, in.dst[0], lane, lane_src64(w, in.src[0], lane));
      });
    }
    break;
  case "v_floor_f32_e32"_op.hash:
    if (!(op == "v_floor_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, floor_inline(lane_float(w, in.src[0], lane)));
      });
    }
    break;
  case "v_ceil_f32_e32"_op.hash:
    if (!(op == "v_ceil_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, ceil_inline(lane_float(w, in.src[0], lane)));
      });
    }
    break;
  case "v_fract_f32_e32"_op.hash:
    if (!(op == "v_fract_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // x - floor(x), held below 1 as v_fract_f64 is; an infinity is a NaN.
        const float x = lane_float(w, in.src[0], lane);
        write_float(w, in, lane,
                    std::isinf(x) ? std::numeric_limits<float>::quiet_NaN()
                                  : std::isnan(x) ? x : std::fmin(x - std::floor(x), 0x1.fffffep-1f));
      });
    }
    break;
  case "v_fract_f16_e32"_op.hash:
    if (!(op == "v_fract_f16_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const _Float16 h = lane_half(w, in.src[0], lane);
        const float x = static_cast<float>(h);
        if (std::isnan(x)) {   // (a NaN goes through as it came, a signaling one too: see v_sin_f32)
          write_half(w, in, lane, h);
          return;
        }
        const float r = std::isinf(x) ? std::numeric_limits<float>::quiet_NaN() : std::fmin(x - std::floor(x), 0x1.ffcp-1f);
        write_half(w, in, lane, static_cast<_Float16>(r));
      });
    }
    break;
  case "v_rndne_f32_e32"_op.hash:
    if (!(op == "v_rndne_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // To the nearest, and to the even one where it falls in the middle.
        write_float(w, in, lane, std::nearbyint(lane_float(w, in.src[0], lane)));
      });
    }
    break;
  case "v_sin_f32_e32"_op.hash: case "v_cos_f32_e32"_op.hash:
    if (!(op == "v_sin_f32_e32"_op || op == "v_cos_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The argument is in turns, a whole turn 1.0, not 2pi, and only its fraction matters (the RX 6800's results over 77 operands,
        // tools/numerics/amd/gfx1030.vectors.txt: the sine of any whole number of turns is +0, the cosine 1, up to the largest float;
        // CDNA3, CDNA4 and CDNA5 guides, V_SIN_F32: "full range input is supported"). Every target has the card's rule.
        const float x = lane_float(w, in.src[0], lane);
        if (in.arch == gcn::Target::Gfx950) {   // (an MI350X's bits are the RX 6800's: rdna2_trans.hpp)
          write_float(w, in, lane, rdna2::on_gfx950(x, op == "v_sin_f32_e32"_op ? rdna2::sin_turns : rdna2::cos_turns));
          return;
        }
        // (A NaN goes through as it came, a signaling one too on the targets whose guides say so: the round trip through a double that
        // would quiet it is one the optimizer removes at -O1 and above and not at -O0, and the recorded bits are the removed one's.)
        if (std::isnan(x) && !(in.arch == gcn::Target::Gfx1250 || is_guide_arch(in))) {
          write_float(w, in, lane, static_cast<float>(op == "v_sin_f32_e32"_op ? std::sin(static_cast<double>(x)) : std::cos(static_cast<double>(x))));
          return;
        }
        write_float(w, in, lane, std::isnan(x) ? x : in.arch == gcn::Target::Gfx1030 ? (op == "v_sin_f32_e32"_op ? rdna2::sin_turns(x) : rdna2::cos_turns(x)) : trans::turns_trig(static_cast<double>(x), op == "v_sin_f32_e32"_op));
      });
    }
    break;
  case "v_ldexp_f32"_op.hash:
    if (!(op == "v_ldexp_f32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane,
                    std::ldexp(lane_float(w, in.src[0], lane),
                               static_cast<int32_t>(lane_src(w, in.src[1], lane))));
      });
    }
    break;
  case "v_min3_f32"_op.hash: case "v_max3_f32"_op.hash:
    if (!(op == "v_min3_f32"_op || op == "v_max3_f32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        uint32_t bits = 0;
        if (in.arch == gcn::Target::Gfx1030 && rdna2_minmax3_nan(w, in, lane, false, &bits)) return write_float(w, in, lane, as_float(bits));
        const float x = lane_float(w, in.src[0], lane), y = lane_float(w, in.src[1], lane),
                    z = lane_float(w, in.src[2], lane);
        write_float(w, in, lane, op == "v_min3_f32"_op ? nan_fmin<0>(nan_fmin<0>(x, y), z)
                                                    : nan_fmax<1>(nan_fmax<1>(x, y), z));
      });
    }
    break;
  case "v_med3_f32"_op.hash:
    if (!(op == "v_med3_f32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The middle one of three; with a NaN among them, the least, as
        // min3 gives it (a NaN losing to any number).
        uint32_t bits = 0;
        if (in.arch == gcn::Target::Gfx1030 && rdna2_minmax3_nan(w, in, lane, false, &bits)) return write_float(w, in, lane, as_float(bits));
        const float x = lane_float(w, in.src[0], lane), y = lane_float(w, in.src[1], lane),
                    z = lane_float(w, in.src[2], lane);
        write_float(w, in, lane,
                    std::isnan(x) || std::isnan(y) || std::isnan(z)
                        ? nan_fmin<0>(nan_fmin<0>(x, y), z)
                        : nan_fmax<1>(nan_fmin<0>(x, y), nan_fmin<1>(nan_fmax<0>(x, y), z)));
      });
    }
    break;
  case "v_cvt_f32_fp8_e32"_op.hash: case "v_cvt_f32_bf8_e32"_op.hash: case "v_cvt_pk_f32_fp8_e32"_op.hash: case "v_cvt_pk_f32_bf8_e32"_op.hash:
    if (!(op == "v_cvt_f32_fp8_e32"_op || op == "v_cvt_f32_bf8_e32"_op ||
               op == "v_cvt_pk_f32_fp8_e32"_op || op == "v_cvt_pk_f32_bf8_e32"_op)) goto L_ladder_9;
    {
      // One 8-bit float widened, from the source's low byte, or two from its
      // low half -- the part SDWA picked, or the register's bottom.
      // The long form's op_sel picks the half (the pair) or the byte (the single) -- CDNA5 ISA, V_CVT_PK_F32_FP8 and
      // V_CVT_F32_FP8: "SRC0 >> (16 * OPSEL[0])" and "SRC0 >> (8 * OPSEL[0:1])". OPSEL[0:1] is the bit pair with bit 0
      // the high one: the assembler's byte_sel:1 sets op_sel bit 1, byte_sel:2 sets bit 0 and byte_sel:3 both (checked
      // with llvm-mc -mcpu=gfx1250). Input modifiers are ignored.
      const F8& t = op == "v_cvt_f32_fp8_e32"_op || op == "v_cvt_pk_f32_fp8_e32"_op ? fp8() : bf8();
      const bool pair = op == "v_cvt_pk_f32_fp8_e32"_op || op == "v_cvt_pk_f32_bf8_e32"_op;
      const uint32_t shift = in.promoted ? (pair ? 16 * (in.op_sel & 1) : 8 * (((in.op_sel & 1) << 1) | ((in.op_sel >> 1) & 1))) : 0;
      each([&](uint32_t lane) {
        const uint32_t v = lane_src(w, in.src[0], lane) >> shift;
        set_word(w, in.dst[0], 0, lane, as_bits(f8_to_float(v, t)));
        if (pair) set_word(w, in.dst[0], 1, lane, as_bits(f8_to_float(v >> 8, t)));
      });
    }
    break;
  case "v_cvt_pk_fp8_f32"_op.hash: case "v_cvt_pk_bf8_f32"_op.hash:
    if (!(op == "v_cvt_pk_fp8_f32"_op || op == "v_cvt_pk_bf8_f32"_op)) goto L_ladder_9;
    {
      // Two floats narrowed into one half of the destination (op_sel's
      // bit 3 says the high one), the other half kept.
      const F8& t = op == "v_cvt_pk_fp8_f32"_op ? fp8() : bf8();
      each([&](uint32_t lane) {
        const uint32_t two = float_to_f8(lane_float(w, in.src[0], lane), t, f8_saturate(in), nullptr, fp16_ovfl(w, in), d.object->gfx950() || target() == gcn::Target::Gfx942) |
                             float_to_f8(lane_float(w, in.src[1], lane), t, f8_saturate(in), nullptr, fp16_ovfl(w, in), d.object->gfx950() || target() == gcn::Target::Gfx942) << 8;
        const uint32_t was = w.vgpr[in.dst[0].index][lane];
        write_lane(w, in.dst[0], lane, in.op_sel & 8 ? (was & 0xFFFFu) | two << 16 : (was & 0xFFFF0000u) | two);
      });
    }
    break;
  case "v_cvt_sr_fp8_f32"_op.hash: case "v_cvt_sr_bf8_f32"_op.hash:
    if (!(op == "v_cvt_sr_fp8_f32"_op || op == "v_cvt_sr_bf8_f32"_op)) goto L_ladder_9;
    {
      // One float narrowed, rounded by the second source's random bits,
      // into the byte op_sel's bits 2 and 3 name, the others kept.
      const F8& t = op == "v_cvt_sr_fp8_f32"_op ? fp8() : bf8();
      const uint32_t at = 8 * ((in.op_sel >> 2) & 3);
      each([&](uint32_t lane) {
        const uint32_t random = lane_src(w, in.src[1], lane);
        const uint32_t b = float_to_f8(lane_float(w, in.src[0], lane), t, f8_saturate(in), &random, fp16_ovfl(w, in));
        const uint32_t was = w.vgpr[in.dst[0].index][lane];
        write_lane(w, in.dst[0], lane, (was & ~(0xFFu << at)) | b << at);
      });
    }
    break;
  case "v_min3_i32"_op.hash: case "v_max3_i32"_op.hash:
    if (!(op == "v_min3_i32"_op || op == "v_max3_i32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const int32_t x = static_cast<int32_t>(lane_src(w, in.src[0], lane)),
                      y = static_cast<int32_t>(lane_src(w, in.src[1], lane)),
                      z = static_cast<int32_t>(lane_src(w, in.src[2], lane));
        write_lane(w, in.dst[0], lane,
                   static_cast<uint32_t>(op == "v_min3_i32"_op ? std::min(std::min(x, y), z)
                                                            : std::max(std::max(x, y), z)));
      });
    }
    break;
  case "v_perm_b32"_op.hash:
    if (!(op == "v_perm_b32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // Four bytes chosen out of the eight the two sources make, the first
        // source holding the top four. Past those, a selector asks for the
        // sign of byte 1, 3, 5 or 7 spread over a byte (8 to 11), a zero
        // byte (12), or a byte of ones (13 on): Tensile's int8 GEMMs widen
        // bytes with them.
        const uint64_t bytes = static_cast<uint64_t>(lane_src(w, in.src[0], lane)) << 32 |
                               lane_src(w, in.src[1], lane);
        const uint32_t sel = lane_src(w, in.src[2], lane);
        uint32_t out = 0;
        for (uint32_t k = 0; k < 4; ++k) {
          const uint32_t which = (sel >> (8 * k)) & 0xFF;
          const uint32_t b = which < 8    ? (bytes >> (8 * which)) & 0xFF
                             : which < 12 ? ((bytes >> (8 * (2 * (which - 8) + 1) + 7)) & 1) * 0xFFu
                             : which == 12 ? 0u
                                           : 0xFFu;
          out |= b << (8 * k);
        }
        write_lane(w, in.dst[0], lane, out);
      });
    }
    break;
  case "v_or3_b32"_op.hash:
    if (!(op == "v_or3_b32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   lane_src(w, in.src[0], lane) | lane_src(w, in.src[1], lane) | lane_src(w, in.src[2], lane));
      });
    }
    break;
  case "v_min_i32_e32"_op.hash: case "v_max_i32_e32"_op.hash:
    if (!(op == "v_min_i32_e32"_op || op == "v_max_i32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const int32_t x = static_cast<int32_t>(lane_src(w, in.src[0], lane)),
                      y = static_cast<int32_t>(lane_src(w, in.src[1], lane));
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(op == "v_min_i32_e32"_op ? std::min(x, y) : std::max(x, y)));
      });
    }
    break;
  case "v_dot2_i32_i16"_op.hash: case "v_dot2_u32_u16"_op.hash:
    if (!(op == "v_dot2_i32_i16"_op || op == "v_dot2_u32_u16"_op)) goto L_ladder_9;
    {
      // Two pairs of 16-bit values (halves chosen as a packed instruction's
      // are) multiplied and added to the third source; clamped, the sum
      // saturates rather than wraps.
      const bool is_signed = op == "v_dot2_i32_i16"_op;
      each([&](uint32_t lane) {
        const uint32_t c = lane_src(w, in.src[2], lane);
        int64_t sum = is_signed ? int64_t{static_cast<int32_t>(c)} : int64_t{c};
        for (uint32_t h = 0; h < 2; ++h) {
          const uint16_t a = packed_bits(w, in, 0, h, lane), b = packed_bits(w, in, 1, h, lane);
          sum += is_signed ? int64_t{static_cast<int16_t>(a)} * static_cast<int16_t>(b) : int64_t{a} * b;
        }
        if (in.clamp) sum = is_signed ? std::clamp<int64_t>(sum, INT32_MIN, INT32_MAX) : std::clamp<int64_t>(sum, 0, UINT32_MAX);
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(sum));
      });
    }
    break;
  case "v_dot4_u32_u8"_op.hash: case "v_dot8_i32_i4"_op.hash: case "v_dot8_u32_u4"_op.hash:
    if (!(op == "v_dot4_u32_u8"_op || op == "v_dot8_i32_i4"_op || op == "v_dot8_u32_u4"_op)) goto L_ladder_9;
    {
      // Four unsigned bytes, or eight 4-bit values, of each source multiplied
      // pairwise and added to the third.
      const bool nibbles = op != "v_dot4_u32_u8"_op, is_signed = op == "v_dot8_i32_i4"_op;
      // gfx1250's v_dot8_i32_iu4: NEG[0] and NEG[1] (neg_lo) say whether each source is signed; without them it is unsigned.
      const bool iu = in.arch == gcn::Target::Gfx1250 && in.asm_name.find("_iu") != std::string::npos;
      const bool sx = iu ? (in.neg_lo & 1) : is_signed, sy = iu ? (in.neg_lo >> 1) & 1 : is_signed;
      const uint32_t bits = nibbles ? 4 : 8, n = 32 / bits, mask = (1u << bits) - 1;
      each([&](uint32_t lane) {
        const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
        const uint32_t c = lane_src(w, in.src[2], lane);
        int64_t sum = is_signed || iu ? int64_t{static_cast<int32_t>(c)} : int64_t{c};
        for (uint32_t k = 0; k < n; ++k) {
          int64_t x = (a >> (bits * k)) & mask, y = (b >> (bits * k)) & mask;
          if (sx && (x & 8)) x -= 16;
          if (sy && (y & 8)) y -= 16;
          sum += x * y;
        }
        if (in.clamp) sum = is_signed || iu ? std::clamp<int64_t>(sum, INT32_MIN, INT32_MAX) : std::clamp<int64_t>(sum, 0, UINT32_MAX);
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(sum));
      });
    }
    break;
  case "v_dot4_i32_i8"_op.hash:
    if (!(op == "v_dot4_i32_i8"_op)) goto L_ladder_9;
    {
      // Four signed bytes of each multiplied pairwise and added to the third
      // source; clamped, the sum saturates rather than wraps.
      each([&](uint32_t lane) {
        const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
        int64_t sum = static_cast<int32_t>(lane_src(w, in.src[2], lane));
        // gfx1250's v_dot4_i32_iu8: NEG[0] and NEG[1] (neg_lo) say whether each source is signed; without them it is unsigned.
        const bool iu = in.arch == gcn::Target::Gfx1250 && in.asm_name.find("_iu") != std::string::npos;
        const bool sx = !iu || (in.neg_lo & 1), sy = !iu || (in.neg_lo >> 1) & 1;
        for (uint32_t k = 0; k < 4; ++k) {
          const int64_t x = sx ? int64_t{static_cast<int8_t>(a >> (8 * k))} : int64_t{(a >> (8 * k)) & 0xFF};
          const int64_t y = sy ? int64_t{static_cast<int8_t>(b >> (8 * k))} : int64_t{(b >> (8 * k)) & 0xFF};
          sum += x * y;
        }
        if (in.clamp) sum = std::clamp<int64_t>(sum, INT32_MIN, INT32_MAX);
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(sum));
      });
    }
    break;
  case "v_min3_u32"_op.hash:
    if (!(op == "v_min3_u32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   std::min({lane_src(w, in.src[0], lane), lane_src(w, in.src[1], lane), lane_src(w, in.src[2], lane)}));
      });
    }
    break;
  case "v_lshrrev_b16_e32"_op.hash:
    if (!(op == "v_lshrrev_b16_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   static_cast<uint16_t>(lane_src(w, in.src[1], lane)) >> (lane_src(w, in.src[0], lane) & 15));
      });
    }
    break;
  case "v_min_f16_e32"_op.hash: case "v_max_f16_e32"_op.hash:
    if (!(op == "v_min_f16_e32"_op || op == "v_max_f16_e32"_op)) goto L_ladder_9;
    {
      // Where one is a NaN the other is kept, as fmin and fmax keep it.
      each([&](uint32_t lane) {
        if (ieee_minmax(in)) {   // by the half's bits, which keep a signaling NaN to be quieted
          const _Float16 ha = lane_half(w, in.src[0], lane), hb = lane_half(w, in.src[1], lane);
          write_half(w, in, lane, as_half(gfx9_minmax_half(as_bits(ha), as_bits(hb), op == "v_min_f16_e32"_op, (w.mode >> 9) & 1)));
          return;
        }
        const float x = static_cast<float>(lane_half(w, in.src[0], lane)),
                    y = static_cast<float>(lane_half(w, in.src[1], lane));
        write_half(w, in, lane, static_cast<_Float16>(op == "v_min_f16_e32"_op ? hw_min(in, w.mode, x, y) : hw_max(in, w.mode, x, y)));
      });
    }
    break;
  case "v_cvt_u32_f64_e32"_op.hash:
    if (!(op == "v_cvt_u32_f64_e32"_op)) goto L_ladder_9;
    {
      // Toward zero, held to what 32 unsigned bits hold, and a NaN to zero.
      each([&](uint32_t lane) {
        const double d = lane_double(w, in.src[0], lane);
        write_lane(w, in.dst[0], lane,
                   !(d > 0) ? 0u : d >= 4294967295.0 ? 0xFFFFFFFFu : static_cast<uint32_t>(d));
      });
    }
    break;
  case "v_mad_i32_i24"_op.hash:
    if (!(op == "v_mad_i32_i24"_op)) goto L_ladder_9;
    {
      // The low 24 bits of each factor, signed.
      each([&](uint32_t lane) {
        const auto i24 = [](uint32_t v) { return static_cast<int32_t>(v << 8) >> 8; };
        if (in.clamp) {   // (clamped, the sum saturates to the int32 range)
          const int64_t r = int64_t{i24(lane_src(w, in.src[0], lane))} * i24(lane_src(w, in.src[1], lane)) +
                            static_cast<int32_t>(lane_src(w, in.src[2], lane));
          write_lane(w, in.dst[0], lane, static_cast<uint32_t>(std::clamp<int64_t>(r, INT32_MIN, INT32_MAX)));
          return;
        }
        write_lane(w, in.dst[0], lane,
                   static_cast<uint32_t>(i24(lane_src(w, in.src[0], lane))) * static_cast<uint32_t>(i24(lane_src(w, in.src[1], lane))) +
                       lane_src(w, in.src[2], lane));   // (unsigned: the wrap is the same bits and is not undefined)
      });
    }
    break;
  case "v_mad_i64_i32"_op.hash:
    if (!(op == "v_mad_i64_i32"_op)) goto L_ladder_9;
    {
      sdst_bits = 0;
      each([&](uint32_t lane) {
        // A signed 32x32 product added to a signed 64-bit value. The scalar bit is bit 64 of the 65-bit result,
        // "{ D1.i1, D0.i64 } = 65'B(65'I(S0.i32) * 65'I(S1.i32) + 65'I(S2.i64))" (CDNA3 guide): the sign of the
        // exact result, which an RX 6800 gives too -- not whether the sum overflowed. Clamped, the result
        // saturates to the int64 range.
        const __int128 p = static_cast<__int128>(static_cast<int32_t>(lane_src(w, in.src[0], lane))) *
                               static_cast<int32_t>(lane_src(w, in.src[1], lane)) +
                           static_cast<int64_t>(lane_src64(w, in.src[2], lane));
        const __int128 r = !in.clamp ? p : p < INT64_MIN ? __int128{INT64_MIN} : p > INT64_MAX ? __int128{INT64_MAX} : p;
        write_lane64(w, in.dst[0], lane, static_cast<uint64_t>(r));
        if (p < 0) sdst_bits |= uint64_t{1} << lane;
      });
      if (in.dst.size() > 1) write_scalar(w, in.dst[1], sdst_bits);
    }
    break;
  case "v_add_f16_e32"_op.hash:
    if (!(op == "v_add_f16_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_half(w, in, lane, half_rounded(static_cast<float>(lane_half(w, in.src[0], lane)) + static_cast<float>(lane_half(w, in.src[1], lane))));
      });
    }
    break;
  case "v_sub_f16_e32"_op.hash:
    if (!(op == "v_sub_f16_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_half(w, in, lane, half_rounded(static_cast<float>(lane_half(w, in.src[0], lane)) - static_cast<float>(lane_half(w, in.src[1], lane))));
      });
    }
    break;
  case "v_mul_f16_e32"_op.hash:
    if (!(op == "v_mul_f16_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_half(w, in, lane, half_rounded(static_cast<float>(lane_half(w, in.src[0], lane)) * static_cast<float>(lane_half(w, in.src[1], lane))));
      });
    }
    break;
  case "v_fma_f16"_op.hash:
    if (!(op == "v_fma_f16"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // A fused multiply-add: one rounding, which is what the C means by
        // fma and what the half the compiler folded into it expects.
        write_half(w, in, lane,
                   static_cast<_Float16>(nan_fma<0>(static_cast<float>(lane_half(w, in.src[0], lane)),
                                                  static_cast<float>(lane_half(w, in.src[1], lane)),
                                                  static_cast<float>(lane_half(w, in.src[2], lane)))));
      });
    }
    break;
  case "v_cvt_f16_f32_e32"_op.hash:
    if (!(op == "v_cvt_f16_f32_e32"_op)) goto L_ladder_9;
    {
      // (To nearest even in integers where MODE says that, as the host's conversion does then; else the host's.)
      const bool nearest = FloatMode::is_default(w.mode);
      each([&](uint32_t lane) {
        const float f = lane_float(w, in.src[0], lane);
        write_half(w, in, lane, nearest ? as_half(packed::float_to_half(f)) : static_cast<_Float16>(f));
      });
    }
    break;
  case "v_cvt_f32_f16_e32"_op.hash:
    if (!(op == "v_cvt_f32_f16_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, lane_half_f(w, in.src[0], lane));
      });
    }
    break;
  case "v_mul_i32_i24_e32"_op.hash:
    if (!(op == "v_mul_i32_i24_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The low 24 bits of each source, as signed numbers; the product wraps, so it is formed unsigned.
        const auto i24 = [](uint32_t v) { return static_cast<int32_t>(v << 8) >> 8; };
        if (in.clamp) {   // (the VOP3 form's clamp: the 48-bit product saturates to the int32 range, as an RX 6800 does)
          const int64_t p = int64_t{i24(lane_src(w, in.src[0], lane))} * i24(lane_src(w, in.src[1], lane));
          write_lane(w, in.dst[0], lane, static_cast<uint32_t>(std::clamp<int64_t>(p, INT32_MIN, INT32_MAX)));
          return;
        }
        write_lane(w, in.dst[0], lane,
                   static_cast<uint32_t>(i24(lane_src(w, in.src[0], lane))) * static_cast<uint32_t>(i24(lane_src(w, in.src[1], lane))));
      });
    }
    break;
  case "v_mul_hi_i32_i24_e32"_op.hash:
    if (!(op == "v_mul_hi_i32_i24_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The high half of the 48-bit product of the sources' low 24 bits as signed numbers: what a compiler
        // emits for a multiply high of values it knows fit in 24 bits (llama.cpp's mul_mat_vec_q).
        const auto i24 = [](uint32_t v) { return static_cast<int64_t>(static_cast<int32_t>(v << 8) >> 8); };
        write_lane(w, in.dst[0], lane,
                   static_cast<uint32_t>((i24(lane_src(w, in.src[0], lane)) * i24(lane_src(w, in.src[1], lane))) >> 32));
      });
    }
    break;
  case "v_mul_lo_u16_e32"_op.hash:
    if (!(op == "v_mul_lo_u16_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        if (in.clamp) {   // (CDNA3 guide: "Supports saturation (unsigned 16-bit integer domain)")
          write_lane(w, in.dst[0], lane,
                     static_cast<uint16_t>(std::min<uint32_t>((lane_src(w, in.src[0], lane) & 0xFFFF) * (lane_src(w, in.src[1], lane) & 0xFFFF), 0xFFFF)));
          return;
        }
        write_lane(w, in.dst[0], lane,
                   static_cast<uint16_t>(lane_src(w, in.src[0], lane) * lane_src(w, in.src[1], lane)));
      });
    }
    break;
  case "v_not_b32_e32"_op.hash:
    if (!(op == "v_not_b32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, ~lane_src(w, in.src[0], lane));
      });
    }
    break;
  case "v_cvt_f32_ubyte0_e32"_op.hash:
    if (!(op == "v_cvt_f32_ubyte0_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, as_bits(static_cast<float>(lane_src(w, in.src[0], lane) & 0xFF)));
      });
    }
    break;
  case "v_rsq_f32_e32"_op.hash:
    if (!(op == "v_rsq_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // As the reciprocal is: the host's exact answer, where a card's is a
        // table good to about one unit in the last place (gfx1030: the card's).
        const float x = lane_float(w, in.src[0], lane);
        write_float(w, in, lane, in.arch == gcn::Target::Gfx1030 ? rdna2::rsq(x) : in.arch == gcn::Target::Gfx950 ? rdna2::on_gfx950(x, rdna2::rsq) : trans::rsq(x));
      });
    }
    break;
  case "v_mul_f32_e64"_op.hash:
    if (!(op == "v_mul_f32_e64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, nan_mul<1>(lane_float(w, in.src[0], lane), lane_float(w, in.src[1], lane)));
      });
    }
    break;
  case "v_lshlrev_b32_e64"_op.hash:
    if (!(op == "v_lshlrev_b32_e64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, lane_src(w, in.src[1], lane) << (lane_src(w, in.src[0], lane) & 31));
      });
    }
    break;
  case "v_lshrrev_b64"_op.hash:
    if (!(op == "v_lshrrev_b64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane64(w, in.dst[0], lane, lane_src64(w, in.src[1], lane) >> (lane_src(w, in.src[0], lane) & 63));
      });
    }
    break;
  case "v_fmaak_f32"_op.hash:
    if (!(op == "v_fmaak_f32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The constant the instruction carries is the addend, and comes last.
        write_float(w, in, lane,
                    nan_fma<2>(lane_float(w, in.src[0], lane), lane_float(w, in.src[1], lane),
                             as_float(static_cast<uint32_t>(in.src[2].value))));
      });
    }
    break;
  case "v_mad_u32_u24"_op.hash:
    if (!(op == "v_mad_u32_u24"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const uint64_t r = uint64_t{lane_src(w, in.src[0], lane) & 0xFFFFFFu} * (lane_src(w, in.src[1], lane) & 0xFFFFFFu) +
                           lane_src(w, in.src[2], lane);
        write_lane(w, in.dst[0], lane, in.clamp ? static_cast<uint32_t>(std::min<uint64_t>(r, 0xFFFFFFFFu)) : static_cast<uint32_t>(r));   // (clamped, it saturates)
      });
    }
    break;
  case "v_add_lshl_u32"_op.hash:
    if (!(op == "v_add_lshl_u32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   (lane_src(w, in.src[0], lane) + lane_src(w, in.src[1], lane)) << (lane_src(w, in.src[2], lane) & 31));
      });
    }
    break;
  case "v_and_or_b32"_op.hash:
    if (!(op == "v_and_or_b32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   (lane_src(w, in.src[0], lane) & lane_src(w, in.src[1], lane)) | lane_src(w, in.src[2], lane));
      });
    }
    break;
  case "v_pack_b32_f16"_op.hash:
    if (!(op == "v_pack_b32_f16"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The low half of each source, the first below the second.
        write_lane(w, in.dst[0], lane,
                   (lane_src(w, in.src[0], lane) & 0xFFFFu) | (lane_src(w, in.src[1], lane) & 0xFFFFu) << 16);
      });
    }
    break;
  case "v_fma_mix_f32"_op.hash: case "v_fma_mixlo_f16"_op.hash: case "v_fma_mixhi_f16"_op.hash:
    if (!(op == "v_fma_mix_f32"_op || op == "v_fma_mixlo_f16"_op || op == "v_fma_mixhi_f16"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // Each source is a float, or -- where its op_sel_hi bit is set -- a
        // half, the one op_sel names. The multiply-add is a float's; the
        // mixlo and mixhi forms round it to a half and write it into one half
        // of the destination, leaving the other as it was.
        const auto source = [&](uint32_t k) {
          const Operand& o = in.src[k];
          if (!((in.op_sel_hi >> k) & 1)) return lane_float(w, o, lane);
          const uint32_t bits = o.kind == OperandKind::InlineFloat
                                    ? as_bits(static_cast<_Float16>(o.fvalue))
                                    : lane_src(w, o, lane) >> (((in.op_sel >> k) & 1) ? 16 : 0);
          float f = static_cast<float>(as_half(half_in(w, static_cast<uint16_t>(bits))));
          if (o.abs) f = std::fabs(f);
          return o.neg ? -f : f;
        };
        float r = nan_fma<2>(source(0), source(1), source(2));
        if (in.clamp) r = clamp01(r);
        if (op == "v_fma_mix_f32"_op) {
          write_lane(w, in.dst[0], lane, as_bits(r));
          return;
        }
        const uint32_t bits = as_bits(half_out(w, static_cast<_Float16>(r)));
        const uint32_t was = w.vgpr[in.dst[0].index][lane];
        w.vgpr[in.dst[0].index][lane] = op == "v_fma_mixlo_f16"_op ? (was & 0xFFFF0000u) | bits
                                                                : (was & 0x0000FFFFu) | bits << 16;
      });
    }
    break;
  case "v_bfi_b32"_op.hash:
    if (!(op == "v_bfi_b32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The bits the first source selects come from the second, the rest
        // from the third.
        const uint32_t m = lane_src(w, in.src[0], lane);
        write_lane(w, in.dst[0], lane, (m & lane_src(w, in.src[1], lane)) | (~m & lane_src(w, in.src[2], lane)));
      });
    }
    break;
  case "v_alignbit_b32"_op.hash:
    if (!(op == "v_alignbit_b32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // Two registers side by side, the first above the second, and the 32
        // bits that start where the third says: a rotate, when both are one.
        const uint64_t pair = static_cast<uint64_t>(lane_src(w, in.src[0], lane)) << 32 | lane_src(w, in.src[1], lane);
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(pair >> (lane_src(w, in.src[2], lane) & 31)));
      });
    }
    break;
  case "v_med3_i32"_op.hash:
    if (!(op == "v_med3_i32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const int32_t x = static_cast<int32_t>(lane_src(w, in.src[0], lane)),
                      y = static_cast<int32_t>(lane_src(w, in.src[1], lane)),
                      z = static_cast<int32_t>(lane_src(w, in.src[2], lane));
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(std::max(std::min(x, y), std::min(std::max(x, y), z))));
      });
    }
    break;
  case "v_frexp_mant_f32_e32"_op.hash: case "v_frexp_exp_i32_f32_e32"_op.hash:
    if (!(op == "v_frexp_mant_f32_e32"_op || op == "v_frexp_exp_i32_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // A float as a mantissa in [0.5, 1) and a power of two. An infinity
        // or a NaN has no such parts: the mantissa is the value itself and
        // the exponent zero, which is also what the host's frexp gives.
        const float x = lane_float(w, in.src[0], lane);
        int e = 0;
        const float m = std::isfinite(x) ? std::frexp(x, &e) : x;
        if (!std::isfinite(x)) e = 0;
        const uint32_t mb = in.arch == gcn::Target::Gfx1030 && m != m ? rdna2_nan(w, in, lane, false, as_bits(m)) : as_bits(m);
        write_lane(w, in.dst[0], lane, op == "v_frexp_mant_f32_e32"_op ? mb : static_cast<uint32_t>(e));
      });
    }
    break;
  case "v_dot8c_i32_i4_e32"_op.hash:
    if (!(op == "v_dot8c_i32_i4_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // Eight signed 4-bit pairs, added into the destination; it wraps.
        const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
        uint32_t sum = w.vgpr[in.dst[0].index][lane];
        for (uint32_t k = 0; k < 8; ++k) {
          int32_t x = (a >> (4 * k)) & 15, y = (b >> (4 * k)) & 15;
          if (x & 8) x -= 16;
          if (y & 8) y -= 16;
          sum += static_cast<uint32_t>(x * y);
        }
        write_lane(w, in.dst[0], lane, sum);
      });
    }
    break;
  case "v_dot2c_i32_i16_e32"_op.hash:
    if (!(op == "v_dot2c_i32_i16_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // Two signed 16-bit pairs, added into the destination; it wraps.
        const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
        uint32_t sum = w.vgpr[in.dst[0].index][lane];
        for (uint32_t h = 0; h < 2; ++h)
          sum += static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(a >> (16 * h))) *
                                       static_cast<int32_t>(static_cast<int16_t>(b >> (16 * h))));
        write_lane(w, in.dst[0], lane, sum);
      });
    }
    break;
  case "v_dot4c_i32_i8_e32"_op.hash:
    if (!(op == "v_dot4c_i32_i8_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // Four signed bytes times four, added into the destination. Nothing
        // clamps it: a sum past what 32 bits hold wraps.
        const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
        uint32_t sum = w.vgpr[in.dst[0].index][lane];
        for (uint32_t k = 0; k < 4; ++k)
          sum += static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(a >> (8 * k))) *
                                       static_cast<int32_t>(static_cast<int8_t>(b >> (8 * k))));
        write_lane(w, in.dst[0], lane, sum);
      });
    }
    break;
  case "v_dot2c_f32_bf16_e32"_op.hash: case "v_dot2_f32_bf16"_op.hash:
    if (!(op == "v_dot2c_f32_bf16_e32"_op || op == "v_dot2_f32_bf16"_op)) goto L_ladder_9;
    {
      // gfx950: two pairs of bfloat16s multiplied and added into a float,
      // the sum worked out in double and rounded once. The VOP2 form adds
      // into its destination; the packed one into its third source, with
      // op_sel choosing halves and neg_lo/neg_hi negating, as v_dot2_f32_f16.
      const bool into_dst = op == "v_dot2c_f32_bf16_e32"_op;
      each([&](uint32_t lane) {
        const auto bf = [&](uint32_t bits16) { return dot_flush_float(in, static_cast<double>(as_float(bits16 << 16))); };
        double sum;
        if (into_dst) {
          const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
          sum = nan_add<0>(nan_add<0>(nan_mul<0>(bf(a & 0xFFFF), bf(b & 0xFFFF)), nan_mul<0>(bf(a >> 16), bf(b >> 16))),
                        dot_flush_float(in, static_cast<double>(as_float(w.vgpr[in.dst[0].index][lane]))));
        } else {
          const float c = lane_float(w, in.src[2], lane);
          sum = dot_flush_float(in, (in.neg_lo >> 2) & 1 ? -double(c) : double(c));
          for (uint32_t h = 0; h < 2; ++h) {
            const double a = bf(packed_bits(w, in, 0, h, lane)), b = bf(packed_bits(w, in, 1, h, lane));
            const uint8_t neg = h ? in.neg_hi : in.neg_lo;
            sum = nan_add<0>(sum, nan_mul<0>(neg & 1 ? -a : a, neg & 2 ? -b : b));
          }
        }
        write_lane(w, in.dst[0], lane, as_bits(dot_flush_out(in, sum)));
      });
    }
    break;
  case "v_dot2c_f32_f16_e32"_op.hash:
    if (!(op == "v_dot2c_f32_f16_e32"_op)) goto L_ladder_9;
    {
      // (The whole wave at once where nothing is unusual; the lanes whose sum is a NaN, and every lane otherwise, by the
      // loop below.)
      struct ExecKept {
        Wave& w;
        uint64_t exec;
        ~ExecKept() { w.exec = exec; }
      } exec_kept{w, w.exec};
      {
        uint64_t again = 0;
        if (dot2_f16_wave(w, in, true, &again)) {
          if (!again) break;
          w.exec = again;
        }
      }
      each([&](uint32_t lane) {
        // Two pairs of halves multiplied and added into a float. Each product
        // is exact in a float; the sum is worked out in double and rounded
        // once, which is this model's reading of a dot product -- where the
        // sum fits a float exactly, any reading gives the same answer.
        const uint32_t a = lane_src(w, in.src[0], lane), b = lane_src(w, in.src[1], lane);
        const auto half = [&](uint32_t v, uint32_t k) {
          _Float16 h;
          const uint16_t bits = static_cast<uint16_t>(v >> (16 * k));
          std::memcpy(&h, &bits, 2);
          return dot_flush_half(in, static_cast<double>(h));
        };
        // (Written in this order: with NaNs of different payloads among the operands, the one the sum keeps follows it.)
        const double X0 = half(a, 0), Y0 = half(b, 0), X1 = half(a, 1), Y1 = half(b, 1);
        const double c = dot_flush_float(in, static_cast<double>(as_float(w.vgpr[in.dst[0].index][lane])));
        double sum;
        if (is_guide_arch(in)) {   // (the compiler ordered the two paths, which flush or not, differently)
          const double p0 = first_mul(X0, Y0), p1 = first_mul(X1, Y1);
          sum = first_add(c, first_add(p0, p1));
        } else if (in.arch == gcn::Target::Gfx1030) {   // (an RX 6800 reads a denormal addend as zero, like v_dot2_f32_f16, and sums exactly)
          const double p0 = first_mul(X0, Y0), p1 = first_mul(Y1, X1);
          sum = rdna2_dot2_sum(p0, p1, std::fpclassify(static_cast<float>(c)) == FP_SUBNORMAL ? std::copysign(0.0, c) : c);
        } else {
          const double p0 = first_mul(X0, Y0), p1 = first_mul(Y1, X1);
          sum = first_add(first_add(p0, p1), c);
        }
        const float r = dot_flush_out(in, sum);
        write_lane(w, in.dst[0], lane, in.arch == gcn::Target::Gfx1030 && r != r ? rdna2_dot2_nan(w, in, lane, true) : as_bits(r));
      });
    }
    break;
  case "v_bitop3_b32"_op.hash: case "v_bitop3_b16"_op.hash:
    if (!(op == "v_bitop3_b32"_op || op == "v_bitop3_b16"_op)) goto L_ladder_9;
    {
      // Each result bit is the truth table's entry for that bit of the three
      // sources, the first the most significant of the index: 0xF0, 0xCC and
      // 0xAA as the sources give the table itself. The 16-bit form reads the
      // half op_sel names of each source, and writes the low half.
      const bool b16 = op == "v_bitop3_b16"_op;
      each([&](uint32_t lane) {
        uint32_t x[3];
        for (uint32_t k = 0; k < 3; ++k) {
          x[k] = lane_src(w, in.src[k], lane);
          if (b16) x[k] = (x[k] >> (16 * ((in.op_sel >> k) & 1))) & 0xFFFF;
        }
        uint32_t r = 0;
        for (uint32_t idx = 0; idx < 8; ++idx)
          if (in.bitop3 >> idx & 1)
            r |= (idx & 4 ? x[0] : ~x[0]) & (idx & 2 ? x[1] : ~x[1]) & (idx & 1 ? x[2] : ~x[2]);
        if (b16) r &= 0xFFFF;
        write_lane(w, in.dst[0], lane, r);
      });
    }
    break;
  case "v_cvt_pk_f16_f32"_op.hash: case "v_cvt_pk_bf16_f32"_op.hash:
    if (!(op == "v_cvt_pk_f16_f32"_op || op == "v_cvt_pk_bf16_f32"_op)) goto L_ladder_9;
    {
      // Two floats to a packed pair, the first in the low half, each rounded
      // to nearest even.
      const bool bf = op == "v_cvt_pk_bf16_f32"_op;
      each([&](uint32_t lane) {
        const float a = lane_float(w, in.src[0], lane), b = lane_float(w, in.src[1], lane);
        const auto narrow = [&](float f) -> uint32_t {
          if (bf) return to_bf16(f);
          const _Float16 h = static_cast<_Float16>(f);
          uint16_t bits;
          std::memcpy(&bits, &h, 2);
          return bits;
        };
        write_lane(w, in.dst[0], lane, narrow(a) | narrow(b) << 16);
      });
    }
    break;
  case "v_cvt_pkrtz_f16_f32"_op.hash:
    if (!(op == "v_cvt_pkrtz_f16_f32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // Two floats narrowed to halves and packed, each rounded toward zero.
        write_lane(w, in.dst[0], lane,
                   half_toward_zero(lane_float(w, in.src[0], lane)) |
                       static_cast<uint32_t>(half_toward_zero(lane_float(w, in.src[1], lane))) << 16);
      });
    }
    break;
  case "v_xad_u32"_op.hash:
    if (!(op == "v_xad_u32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   (lane_src(w, in.src[0], lane) ^ lane_src(w, in.src[1], lane)) + lane_src(w, in.src[2], lane));
      });
    }
    break;
  case "v_bfrev_b32_e32"_op.hash:
    if (!(op == "v_bfrev_b32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        uint32_t v = lane_src(w, in.src[0], lane), r = 0;
        for (uint32_t k = 0; k < 32; ++k) r |= ((v >> k) & 1) << (31 - k);
        write_lane(w, in.dst[0], lane, r);
      });
    }
    break;
  case "v_min_u32_e32"_op.hash:
    if (!(op == "v_min_u32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, std::min(lane_src(w, in.src[0], lane), lane_src(w, in.src[1], lane)));
      });
    }
    break;
  case "v_lshl_or_b32"_op.hash:
    if (!(op == "v_lshl_or_b32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane,
                   (lane_src(w, in.src[0], lane) << (lane_src(w, in.src[1], lane) & 31)) |
                       lane_src(w, in.src[2], lane));
      });
    }
    break;
  case "v_trunc_f32_e32"_op.hash:
    if (!(op == "v_trunc_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, trunc_inline(lane_float(w, in.src[0], lane)));
      });
    }
    break;
  case "v_cvt_f32_f64_e32"_op.hash:
    if (!(op == "v_cvt_f32_f64_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // (lane_double: the source's abs and neg, which an RX 6800 applies, test_amd_gcn_nan2's -v[26:27])
        write_float(w, in, lane, static_cast<float>(lane_double(w, in.src[0], lane)));
      });
    }
    break;
  case "v_cvt_i32_f64_e32"_op.hash:
    if (!(op == "v_cvt_i32_f64_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // Out-of-range values (infinities too) saturate and a NaN is zero (CDNA5 ISA, V_CVT_I32_F64).
        const double d = as_double(lane_src64(w, in.src[0], lane));
        write_lane(w, in.dst[0], lane,
                   std::isnan(d) ? 0u : d >= 2147483647.0 ? 0x7FFFFFFFu : d <= -2147483648.0 ? 0x80000000u
                                                                                           : static_cast<uint32_t>(static_cast<int32_t>(d)));
      });
    }
    break;
  case "v_mad_f32"_op.hash: case "v_mad_legacy_f32"_op.hash: case "v_mac_f32_e32"_op.hash: case "v_mac_f32_e64"_op.hash: case "v_madmk_f32"_op.hash:
    if (!(op == "v_mad_f32"_op || op == "v_mad_legacy_f32"_op || op == "v_mac_f32_e32"_op ||
               op == "v_mac_f32_e64"_op || op == "v_madmk_f32"_op)) goto L_ladder_9;
    {
      // gfx90a's multiply-adds, which gfx940 dropped: the product rounded to
      // a float before the add, and denormals -- in or out -- flushed to
      // zero, which is why a compiler picks them only where denormals are
      // flushed anyway. The legacy form takes zero times anything, infinity
      // and NaN included, as zero. v_mac adds into its destination, and
      // v_madmk's middle source is the constant it carries.
      const bool legacy = op == "v_mad_legacy_f32"_op, mac = op == "v_mac_f32_e32"_op || op == "v_mac_f32_e64"_op,
                 madmk = op == "v_madmk_f32"_op;
      const auto ftz = [](float x) { return std::fpclassify(x) == FP_SUBNORMAL ? std::copysign(0.0f, x) : x; };
      each([&](uint32_t lane) {
        const float a = ftz(lane_float(w, in.src[0], lane));
        const float b = ftz(madmk ? as_float(static_cast<uint32_t>(in.src[1].value)) : lane_float(w, in.src[1], lane));
        const float c = ftz(mac ? as_float(w.vgpr[in.dst[0].index][lane]) : lane_float(w, in.src[2], lane));
        const float product = legacy && (a == 0.0f || b == 0.0f) ? 0.0f : ftz(host_mul(a, b));
        write_float(w, in, lane, ftz(host_add(product, c)));
      });
    }
    break;
  case "v_fmamk_f32"_op.hash:
    if (!(op == "v_fmamk_f32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The middle source is the constant the instruction carries.
        // (write_float: gfx1030's NaN, rdna2_nan; the short form has no clamp or output modifier)
        write_float(w, in, lane,
                    nan_fma<2>(lane_float(w, in.src[0], lane), as_float(static_cast<uint32_t>(in.src[1].value)),
                               lane_float(w, in.src[2], lane)));
      });
    }
    break;
  case "v_bfe_i32"_op.hash:
    if (!(op == "v_bfe_i32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The same bits as v_bfe_u32, with the top one carried into the rest.
        const uint32_t value = lane_src(w, in.src[0], lane), start = lane_src(w, in.src[1], lane) & 31,
                       width = lane_src(w, in.src[2], lane) & 31;
        uint32_t out = 0;
        if (width != 0) {
          // (the shift is arithmetic: a field reaching past bit 31 reads the sign there)
          const uint32_t shifted = static_cast<uint32_t>(static_cast<int32_t>(value) >> start);
          out = width >= 32 ? shifted : shifted & ((1u << width) - 1);
          if (width < 32 && (out >> (width - 1) & 1)) out |= ~((1u << width) - 1);
        }
        write_lane(w, in.dst[0], lane, out);
      });
    }
    break;
  case "v_bfe_u32"_op.hash:
    if (!(op == "v_bfe_u32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The bits src2 wide starting at src1.
        const uint32_t value = lane_src(w, in.src[0], lane), start = lane_src(w, in.src[1], lane) & 31,
                       width = lane_src(w, in.src[2], lane) & 31;
        write_lane(w, in.dst[0], lane, width == 0 ? 0u : (value >> start) & ((width >= 32) ? ~0u : ((1u << width) - 1)));
      });
    }
    break;
  case "v_cvt_f32_i32_e32"_op.hash:
    if (!(op == "v_cvt_f32_i32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, static_cast<float>(static_cast<int32_t>(lane_src(w, in.src[0], lane))));
      });
    }
    break;
  case "v_cvt_f32_u32_e32"_op.hash:
    if (!(op == "v_cvt_f32_u32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, static_cast<float>(lane_src(w, in.src[0], lane)));
      });
    }
    break;
  case "v_fmac_f32_e32"_op.hash: case "v_fmac_f32_e64"_op.hash:
    if (!(op == "v_fmac_f32_e32"_op || op == "v_fmac_f32_e64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The destination is also the addend.
        write_float(w, in, lane,
                    nan_fma<2>(lane_float(w, in.src[0], lane), lane_float(w, in.src[1], lane),
                             as_float(w.vgpr[in.dst[0].index][lane])));
      });
    }
    break;
  case "v_fma_f32"_op.hash:
    if (!(op == "v_fma_f32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane,
                    nan_fma<2>(lane_float(w, in.src[0], lane), lane_float(w, in.src[1], lane), lane_float(w, in.src[2], lane)));
      });
    }
    break;
  case "v_cndmask_b32_e64"_op.hash:
    if (!(op == "v_cndmask_b32_e64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // One lane's bit of the condition register picks a source, with its
        // modifiers -- which is how the compiler negates a float, or takes
        // its absolute value, as it selects it.
        const uint64_t cond = scalar(w, in.src[2]);
        write_lane(w, in.dst[0], lane, lane_bits(w, (cond >> lane) & 1 ? in.src[1] : in.src[0], lane));
      });
    }
    break;
  case "v_sub_f32_e32"_op.hash: case "v_sub_f32_e64"_op.hash:
    if (!(op == "v_sub_f32_e32"_op || op == "v_sub_f32_e64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, nan_sub<0>(lane_float(w, in.src[0], lane), lane_float(w, in.src[1], lane)));
      });
    }
    break;
  case "v_min_f32_e32"_op.hash:
    if (!(op == "v_min_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, hw_min(in, w.mode, lane_float(w, in.src[0], lane), lane_float(w, in.src[1], lane)));
      });
    }
    break;
  case "v_max_f32_e32"_op.hash: case "v_max_f32_e64"_op.hash:
    if (!(op == "v_max_f32_e32"_op || op == "v_max_f32_e64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, hw_max(in, w.mode, lane_float(w, in.src[0], lane), lane_float(w, in.src[1], lane)));
      });
    }
    break;
  case "v_add_f32_e64"_op.hash:
    if (!(op == "v_add_f32_e64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_float(w, in, lane, nan_add<1>(lane_float(w, in.src[0], lane), lane_float(w, in.src[1], lane)));
      });
    }
    break;
  case "v_max_u32_e32"_op.hash:
    if (!(op == "v_max_u32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_lane(w, in.dst[0], lane, std::max(lane_src(w, in.src[0], lane), lane_src(w, in.src[1], lane)));
      });
    }
    break;
  case "v_subrev_u32_e32"_op.hash:
    if (!(op == "v_subrev_u32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const uint32_t a = lane_src(w, in.src[1], lane), b = lane_src(w, in.src[0], lane);
        write_lane(w, in.dst[0], lane, in.clamp && a < b ? 0u : a - b);   // (clamped, a difference below zero is zero)
      });
    }
    break;
  case "v_mul_hi_u32"_op.hash:
    if (!(op == "v_mul_hi_u32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const uint64_t p = static_cast<uint64_t>(lane_src(w, in.src[0], lane)) * lane_src(w, in.src[1], lane);
        write_lane(w, in.dst[0], lane, static_cast<uint32_t>(p >> 32));
      });
    }
    break;
  case "v_bcnt_u32_b32"_op.hash:
    if (!(op == "v_bcnt_u32_b32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The set bits of the first source, counted into the second.
        write_lane(w, in.dst[0], lane,
                   lane_src(w, in.src[1], lane) + static_cast<uint32_t>(__builtin_popcount(lane_src(w, in.src[0], lane))));
      });
    }
    break;
  case "v_ffbh_u32_e32"_op.hash:
    if (!(op == "v_ffbh_u32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The leading zeros, and -1 when there is no set bit at all.
        const uint32_t v = lane_src(w, in.src[0], lane);
        write_lane(w, in.dst[0], lane, v ? static_cast<uint32_t>(__builtin_clz(v)) : 0xFFFFFFFFu);
      });
    }
    break;
  case "v_cvt_i32_f32_e32"_op.hash:
    if (!(op == "v_cvt_i32_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const float f = lane_float(w, in.src[0], lane);
        write_lane(w, in.dst[0], lane,
                   static_cast<uint32_t>(std::isnan(f)          ? 0
                                         : f <= -2147483648.0f  ? INT32_MIN
                                         : f >= 2147483648.0f   ? INT32_MAX
                                                                : static_cast<int32_t>(f)));
      });
    }
    break;
  case "v_mul_u32_u24_e32"_op.hash:
    if (!(op == "v_mul_u32_u24_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // Only the low 24 bits of each source take part; clamped (the VOP3 form), the 48-bit product saturates.
        const uint64_t p = uint64_t{lane_src(w, in.src[0], lane) & 0xFFFFFF} * (lane_src(w, in.src[1], lane) & 0xFFFFFF);
        write_lane(w, in.dst[0], lane, in.clamp ? static_cast<uint32_t>(std::min<uint64_t>(p, 0xFFFFFFFFu)) : static_cast<uint32_t>(p));
      });
    }
    break;
  case "v_cvt_u32_f32_e32"_op.hash:
    if (!(op == "v_cvt_u32_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const float f = lane_float(w, in.src[0], lane);
        write_lane(w, in.dst[0], lane,
                   std::isnan(f) || f <= 0 ? 0u : f >= 4294967296.0f ? 0xFFFFFFFFu : static_cast<uint32_t>(f));
      });
    }
    break;
  case "v_sqrt_f32_e32"_op.hash:
    if (!(op == "v_sqrt_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        const float x = lane_float(w, in.src[0], lane);
        write_float(w, in, lane, in.arch == gcn::Target::Gfx1030 ? rdna2::sqrt(x) : in.arch == gcn::Target::Gfx950 ? rdna2::on_gfx950(x, rdna2::sqrt) : trans::sqrt(x));
      });
    }
    break;
  case "v_exp_f32_e32"_op.hash:
    if (!(op == "v_exp_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // gfx1030 (an RX 6800 and an RX 6700 XT) gives the card's bits (rdna2_exp.cpp).
        const float x = lane_float(w, in.src[0], lane);
        write_float(w, in, lane, in.arch == gcn::Target::Gfx1030 ? rdna2::exp2(x) : in.arch == gcn::Target::Gfx950 ? rdna2::on_gfx950(x, rdna2::exp2) : trans::exp2(x));
      });
    }
    break;
  case "v_log_f32_e32"_op.hash:
    if (!(op == "v_log_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        {
          // gfx1030 (an RX 6800 and an RX 6700 XT) gives the card's bits (rdna2_log.cpp).
          const float x = lane_float(w, in.src[0], lane);
          write_float(w, in, lane, in.arch == gcn::Target::Gfx1030 ? rdna2::log2(x) : in.arch == gcn::Target::Gfx950 ? rdna2::on_gfx950(x, rdna2::log2) : trans::log2(x));
        }
      });
    }
    break;
  case "v_cndmask_b32_e32"_op.hash:
    if (!(op == "v_cndmask_b32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The sub-dword form's sources may carry modifiers too.
        const uint64_t cond = scalar(w, in.src[2]);
        write_lane(w, in.dst[0], lane, lane_bits(w, (cond >> lane) & 1 ? in.src[1] : in.src[0], lane));
      });
    }
    break;
  case "v_add_f64"_op.hash:
    if (!(op == "v_add_f64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane, nan_add<1>(lane_double(w, in.src[0], lane), lane_double(w, in.src[1], lane)));
      });
    }
    break;
  case "v_mul_f64"_op.hash:
    if (!(op == "v_mul_f64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane, nan_mul<1>(lane_double(w, in.src[0], lane), lane_double(w, in.src[1], lane)));
      });
    }
    break;
  case "v_fma_f64"_op.hash:
    if (!(op == "v_fma_f64"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane,
                     nan_fma<2>(lane_double(w, in.src[0], lane), lane_double(w, in.src[1], lane),
                              lane_double(w, in.src[2], lane)));
      });
    }
    break;
  case "v_fmac_f64_e32"_op.hash:
    if (!(op == "v_fmac_f64_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane,
                     host_fma(lane_double(w, in.src[0], lane), lane_double(w, in.src[1], lane),
                              as_double(lane_src64(w, in.dst[0], lane))));
      });
    }
    break;
  case "v_rcp_f64_e32"_op.hash:
    if (!(op == "v_rcp_f64_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        write_double(w, in, lane, 1.0 / lane_double(w, in.src[0], lane));
      });
    }
    break;
  case "v_pk_fma_f32"_op.hash: case "v_pk_add_f32"_op.hash: case "v_pk_mul_f32"_op.hash:
    if (!(op == "v_pk_fma_f32"_op || op == "v_pk_add_f32"_op || op == "v_pk_mul_f32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // Two floats in a register pair, each its own arithmetic -- both
        // worked out before either is written, since the destination may be
        // a source whose low register the high result reads.
        float r[2];
        for (uint32_t half = 0; half < 2; ++half) {
          const float x = packed_float(w, in, 0, half, lane), y = packed_float(w, in, 1, half, lane);
          r[half] = op == "v_pk_add_f32"_op   ? nan_add<1>(x, y)
                    : op == "v_pk_mul_f32"_op ? nan_mul<1>(x, y)
                                           : nan_fma<0>(x, y, packed_float(w, in, 2, half, lane));
        }
        if (in.clamp) r[0] = clamp01(r[0]), r[1] = clamp01(r[1]);
        set_word(w, in.dst[0], 0, lane, as_bits(r[0]));
        set_word(w, in.dst[0], 1, lane, as_bits(r[1]));
      });
    }
    break;
  case "v_pk_mov_b32"_op.hash:
    if (!(op == "v_pk_mov_b32"_op)) goto L_ladder_9;
    {
      // The low register from the first source and the high from the second,
      // each the register of its pair op_sel names.
      each([&](uint32_t lane) {
        const uint32_t lo = packed_word(w, in, 0, (in.op_sel >> 0) & 1, lane);
        const uint32_t hi = packed_word(w, in, 1, (in.op_sel >> 1) & 1, lane);
        set_word(w, in.dst[0], 0, lane, lo);
        set_word(w, in.dst[0], 1, lane, hi);
      });
    }
    break;
  case "v_pk_fma_f16"_op.hash: case "v_pk_add_f16"_op.hash: case "v_pk_mul_f16"_op.hash: case "v_pk_min_f16"_op.hash: case "v_pk_max_f16"_op.hash:
    if (!(op == "v_pk_fma_f16"_op || op == "v_pk_add_f16"_op || op == "v_pk_mul_f16"_op ||
               op == "v_pk_min_f16"_op || op == "v_pk_max_f16"_op)) goto L_ladder_9;
    {
      // The whole wave at once where the instruction is a plain fma, add, multiply, minimum or maximum (packed_f16_wave).
      if (packed_f16_wave(w, in, op == "v_pk_fma_f16"_op ? packed::Op::Fma : op == "v_pk_add_f16"_op ? packed::Op::Add
                                 : op == "v_pk_mul_f16"_op ? packed::Op::Mul : op == "v_pk_min_f16"_op ? packed::Op::Min : packed::Op::Max))
        break;
      const bool rdna2 = in.arch == gcn::Target::Gfx1030, pk_minmax = op == "v_pk_min_f16"_op || op == "v_pk_max_f16"_op;
      each([&](uint32_t lane) {
        // Two halves in one register, each its own arithmetic, done in float
        // -- which holds a product of two halves exactly -- and rounded once
        // to a half. Where one is a NaN, min and max keep the other.
        uint32_t r = 0;
        for (uint32_t half = 0; half < 2; ++half) {
          if (ieee_minmax(in) && (op == "v_pk_min_f16"_op || op == "v_pk_max_f16"_op)) {   // by the halves' bits, as v_min_f16
            const auto bits_of = [&](uint32_t k) {
              uint16_t b = half_in(w, packed_bits(w, in, k, half, lane));
              return static_cast<uint16_t>(((half ? in.neg_hi : in.neg_lo) >> k) & 1 ? b ^ 0x8000 : b);
            };
            uint16_t rb = gfx9_minmax_half(bits_of(0), bits_of(1), op == "v_pk_min_f16"_op, (w.mode >> 9) & 1);
            if (rdna2 && (rb & 0x7FFFu) > 0x7C00u) rb = rdna2_pk_nan(w, in, lane, half, false, true);
            if (in.clamp) rb = as_bits(static_cast<_Float16>(clamp01(static_cast<float>(as_half(rb)))));
            r |= static_cast<uint32_t>(rb) << (16 * half);
            continue;
          }
          const float x = packed_half(w, in, 0, half, lane), y = packed_half(w, in, 1, half, lane);
          const float v = op == "v_pk_add_f16"_op   ? x + y
                          : op == "v_pk_mul_f16"_op ? x * y
                          : op == "v_pk_min_f16"_op ? (ieee_minmax(in) || gcn::is_gfx12(in.arch) ? hw_min(in, w.mode, x, y) : packed::pk_fminf(x, y))
                          : op == "v_pk_max_f16"_op ? (ieee_minmax(in) || gcn::is_gfx12(in.arch) ? hw_max(in, w.mode, x, y) : packed::pk_fmaxf(x, y))
                                                 : host_fma(x, y, packed_half(w, in, 2, half, lane));
          _Float16 h = half_out(w, static_cast<_Float16>(in.clamp ? clamp01(v) : v));
          if (rdna2 && h != h) h = as_half(rdna2_pk_nan(w, in, lane, half, op == "v_pk_fma_f16"_op, pk_minmax));
          if (std::isinf(static_cast<float>(h)) && fp16_ovfl(w, in) && std::isfinite(x) && std::isfinite(y) &&
              (op != "v_pk_fma_f16"_op || std::isfinite(packed_half(w, in, 2, half, lane))) && op != "v_pk_min_f16"_op && op != "v_pk_max_f16"_op)
            h = static_cast<_Float16>(std::signbit(static_cast<float>(h)) ? -65504.0f : 65504.0f);
          r |= static_cast<uint32_t>(as_bits(h)) << (16 * half);
        }
        write_lane(w, in.dst[0], lane, r);
      });
    }
    break;
  case "v_rcp_f32_e32"_op.hash: case "v_rcp_iflag_f32_e32"_op.hash:
    if (!(op == "v_rcp_f32_e32"_op || op == "v_rcp_iflag_f32_e32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The hardware's reciprocal is a table good to about one unit in the
        // last place; this is the exact one, so a program that refines it
        // (which is how the compiler divides) lands on the same answer. The
        // iflag form differs only in which exceptions it raises, and nothing
        // here raises any. gfx1030 (an RX 6800 and an RX 6700 XT) gives the
        // card's bits (rdna2_trans.hpp).
        const float x = lane_float(w, in.src[0], lane);
        write_float(w, in, lane, in.arch == gcn::Target::Gfx1030 ? rdna2::rcp(x) : in.arch == gcn::Target::Gfx950 ? rdna2::on_gfx950(x, rdna2::rcp) : trans::rcp(x));
      });
    }
    break;
  case "v_mbcnt_lo_u32_b32"_op.hash: case "v_mbcnt_hi_u32_b32"_op.hash:
    if (!(op == "v_mbcnt_lo_u32_b32"_op || op == "v_mbcnt_hi_u32_b32"_op)) goto L_ladder_9;
    {
      each([&](uint32_t lane) {
        // The lanes below this one that are set in the mask, counted into the
        // second source: how a wave numbers its active lanes.
        const uint32_t mask = lane_src(w, in.src[0], lane);
        const uint32_t below = op == "v_mbcnt_lo_u32_b32"_op
                                   ? (lane >= 32 ? 0xFFFFFFFFu : (lane ? (1u << lane) - 1 : 0))
                                   : (lane < 32 ? 0u : (1u << (lane - 32)) - 1);
        write_lane(w, in.dst[0], lane,
                   lane_src(w, in.src[1], lane) + static_cast<uint32_t>(__builtin_popcount(mask & below)));
      });
    }
    break;
  default: L_ladder_9:
    if (op.rfind("v_div_", 0) == 0) {
          sdst_bits = 0;
          each([&](uint32_t lane) {
            divide_step(w, in, lane);
          });
          if (in.dst.size() > 1) write_scalar(w, in.dst[1], sdst_bits);
        } else if (op == "v_mad_u64_u32"_op) {
          sdst_bits = 0;
          each([&](uint32_t lane) {
            // A 32x32 product added to a 64-bit value, with the carry out.
            const unsigned __int128 p = static_cast<unsigned __int128>(lane_src(w, in.src[0], lane)) *
                                            lane_src(w, in.src[1], lane) +
                                        lane_src64(w, in.src[2], lane);
            const bool carry = static_cast<uint64_t>(p >> 64) != 0;
            write_lane64(w, in.dst[0], lane, in.clamp && carry ? ~uint64_t{0} : static_cast<uint64_t>(p));   // (clamped, it saturates)
            if (carry) sdst_bits |= uint64_t{1} << lane;
          });
          if (in.dst.size() > 1) write_scalar(w, in.dst[1], sdst_bits);
        } else if (w.exec) {
          // With no lane to write, an instruction changes nothing, and is not refused.
          throw Error::make(Err::Unsupported, "vector instruction ", op, " is decoded but not implemented");
        }
    break;
}
  }

  // A comparison, one bit a lane. VOPC and VOP3 number the comparisons alike,
  // and the number says everything: which type (the high bits) and which
  // test (the low ones), in the ISA's order -- for floats F, LT, EQ, LE, GT,
  // LG, GE, O, U, NGE, NLG, NGT, NLE, NEQ, NLT, TRU, where the N forms are
  // the tests negated and so hold for a NaN; for integers F, LT, EQ, LE, GT,
  // NE, GE, T. The sub-dword form compares the parts of its sources it names.
  void compare(Wave& w, const Inst& in) {
    // The X forms, sixteen on from the others (the class tests' one on),
    // write their result to EXEC as well as where the others write it.
    const uint32_t raw = in.opcode & 0xFF;
    const bool writes_exec = (raw >= 0x30 && raw < 0x40) || (raw >= 0x50 && raw < 0x60) || (raw >= 0x70 && raw < 0x80) ||
                             (raw >= 0xB0 && raw < 0xC0) || (raw >= 0xD0 && raw < 0xE0) || raw >= 0xF0 ||
                             raw == 0x11 || raw == 0x13 || raw == 0x15;
    const uint32_t op = !writes_exec ? raw : raw < 0x20 ? raw - 1 : raw - 0x10;
    const InvariantSources invariant(*this, w, in);
    const auto each = [&](auto&& test) {
      uint64_t result = 0;
      for (uint32_t lane = 0; lane < kLanes; ++lane)
        if (w.exec >> lane & 1 && test(lane)) result |= uint64_t{1} << lane;   // an inactive lane's bit reads 0
      // RDNA's v_cmpx writes EXEC alone; gfx9's writes its destination too.
      if (!in.dst.empty()) write_scalar(w, in.dst[0], result);
      if (writes_exec) w.exec = result;
    };
    const auto float_test = [](uint32_t t, auto x, auto y) {
      switch (t & 0xF) {
        case 0x0: return false;
        case 0x1: return x < y;
        case 0x2: return x == y;
        case 0x3: return x <= y;
        case 0x4: return x > y;
        case 0x5: return x < y || x > y;
        case 0x6: return x >= y;
        case 0x7: return x == x && y == y;   // neither a NaN, for a half as for a double
        case 0x8: return x != x || y != y;
        case 0x9: return !(x >= y);
        case 0xA: return !(x < y || x > y);
        case 0xB: return !(x > y);
        case 0xC: return !(x <= y);
        case 0xD: return !(x == y);
        case 0xE: return !(x < y);
        default: return true;
      }
    };
    const auto int_test = [](uint32_t t, auto x, auto y) {
      switch (t & 0x7) {
        case 0: return false;
        case 1: return x < y;
        case 2: return x == y;
        case 3: return x <= y;
        case 4: return x > y;
        case 5: return x != y;
        case 6: return x >= y;
        default: return true;
      }
    };
    const Operand &a = in.src[0], &b = in.src[1];
    if (op == 0x10) return each([&](uint32_t l) { return matches_class(lane_float(w, a, l), lane_src(w, b, l)); });
    if (op == 0x12) return each([&](uint32_t l) { return matches_class(lane_double(w, a, l), lane_src(w, b, l)); });
    if (op == 0x14) return each([&](uint32_t l) { return matches_class_half(lane_half(w, a, l), lane_src(w, b, l)); });
    {
      if (op >= 0x20 && op < 0x30)
        return each([&](uint32_t l) { return float_test(op, lane_half_f(w, a, l), lane_half_f(w, b, l)); });
      if (op >= 0x40 && op < 0x50)
        return each([&](uint32_t l) { return float_test(op, lane_float(w, a, l), lane_float(w, b, l)); });
      if (op >= 0x60 && op < 0x70)
        return each([&](uint32_t l) { return float_test(op, lane_double(w, a, l), lane_double(w, b, l)); });
      if (op >= 0xA0 && op < 0xA8)
        return each([&](uint32_t l) {
          return int_test(op, static_cast<int16_t>(lane_src(w, a, l)), static_cast<int16_t>(lane_src(w, b, l)));
        });
      if (op >= 0xA8 && op < 0xB0)
        return each([&](uint32_t l) {
          return int_test(op, static_cast<uint16_t>(lane_src(w, a, l)), static_cast<uint16_t>(lane_src(w, b, l)));
        });
      if (op >= 0xC0 && op < 0xC8)
        return each([&](uint32_t l) {
          return int_test(op, static_cast<int32_t>(lane_src(w, a, l)), static_cast<int32_t>(lane_src(w, b, l)));
        });
      if (op >= 0xC8 && op < 0xD0)
        return each([&](uint32_t l) { return int_test(op, lane_src(w, a, l), lane_src(w, b, l)); });
      if (op >= 0xE0 && op < 0xE8)
        return each([&](uint32_t l) {
          return int_test(op, static_cast<int64_t>(lane_src64(w, a, l)), static_cast<int64_t>(lane_src64(w, b, l)));
        });
      if (op >= 0xE8 && op < 0xF0)
        return each([&](uint32_t l) { return int_test(op, lane_src64(w, a, l), lane_src64(w, b, l)); });
    }
    throw Error::make(Err::Unsupported, "comparison ", in.name, " is decoded but not implemented");
  }

  // One work-item's private memory: its own block of the group's scratch.
  uint8_t* scratch_at(Group& g, const Wave& w, uint32_t lane, uint64_t offset, uint32_t bytes) {
    const uint64_t base = uint64_t{w.first_lane + lane} * g.scratch_per_lane;
    // (An offset is unsigned here, so a negative one -- an instruction's own `offset:-16` with a register that is zero -- is a huge number;
    // adding the size to it wraps past 2^64 and used to pass the test, and the access landed before the lane's scratch.)
    if (offset > g.scratch_per_lane || bytes > g.scratch_per_lane - offset || base + offset + bytes > g.scratch.size())
      throw Error::make(Err::InvalidValue, "a scratch access at ", offset, " is past the ", g.scratch_per_lane,
                        " bytes a work-item reserved");
    return &g.scratch[base + offset];
  }

  // LDS, which the work-group shares.
  // Which lane a lane reads under a swizzle pattern: four lanes choosing
  // among their own four, or, within a group of 32, the lane its own number
  // becomes once ANDed, ORed and XORed with the pattern's three masks.
  // Or, rotating, the lane so many further on (to the left) or back (to the
  // right) within its 32.
  static uint32_t swizzle_source(uint32_t pattern, uint32_t lane) {
    if ((pattern & 0xFF00) == 0x8000) return (lane & ~3u) + ((pattern >> (2 * (lane & 3))) & 3);
    if ((pattern & 0xE000) == 0xC000) {
      const uint32_t by = (pattern >> 5) & 0x1F, right = (pattern >> 10) & 1;
      return (lane & ~31u) | ((right ? lane - by : lane + by) & 31u);
    }
    const uint32_t and_mask = pattern & 0x1F, or_mask = (pattern >> 5) & 0x1F, xor_mask = (pattern >> 10) & 0x1F;
    return (lane & ~31u) | ((((lane & 31u) & and_mask) | or_mask) ^ xor_mask);
  }

  // The pending-count width of gfx1250's LDS barrier (see ds_atomic_barrier_arrive): assumed, not stated by the document.
  static constexpr uint32_t kLdsBarrierWidth = 31;
  // gfx1250's MODE.FP16_OVFL (bit 23): "if set, an overflowed FP16 VALU result is clamped to +/- MAX_FP16 regardless of round mode"; infinite
  // inputs stay infinite (CDNA5 ISA, MODE register). It applies where the destination is FP16 or BF16 (7.6), to WMMA results of those
  // types, and to f32 to fp8/bf8 conversions (the table in 7.6). Only the operations whose infinite result from finite operands can only
  // be an overflow (not a divide by zero or a logarithm of zero) are given it here: add, subtract, multiply, the multiply-adds, ldexp and the
  // conversions from wider floats.
  // MODE.FP16_OVFL: "If set, an overflowed FP16 result is clamped to +/- MAX_FP16, regardless of round mode, while still preserving true
  // INF values" (the MODE register table of the CDNA3, CDNA4 and CDNA5 guides), and the F32 to FP8/BF8 conversions' overflow rule (CDNA3 and
  // CDNA4 guides, 7.3, "CVT_*FP8_F32 and CVT*_BF8_F32 FP16_OVFL rule").
  static bool fp16_ovfl(const Wave& w, const Inst& in) {
    return (in.arch == gcn::Target::Gfx1250 || is_guide_arch(in)) && ((w.mode >> 23) & 1);
  }
  // (The CDNA3 and CDNA4 guides' V_CVT_PK_FP8_F32 and V_CVT_SR_FP8_F32 say "Ignores OMOD and clamp", and the assembler refuses `clamp` on
  // them for gfx942 and gfx950, so a compiled program never sets the bit; its saturating meaning on RDNA and gfx1250 is left as it was.)
  static bool f8_saturate(const Inst& in) { return in.clamp; }
  static bool overflow_only_op(const std::string& name) {
    static const char* const kTokens[] = {"add_f16", "sub_f16", "subrev_f16", "mul_f16", "fma_f16", "mad_f16", "fmac_f16", "fmamk_f16",
                                          "fmaak_f16", "ldexp_f16", "cvt_f16_f32", "cvt_pk_f16_f32"};
    for (const char* t : kTokens)
      if (name.find(t) != std::string::npos) return true;
    return false;
  }
  // One arrive at the 64-bit LDS barrier at `addr` (subtract `update`; where the pending count went below zero, reload it from the
  // initial count): the state change of ds_atomic_barrier_arrive, which the Tensor Data Mover also sends when a descriptor asks.
  uint64_t lds_barrier_arrive(Group& g, uint64_t addr, uint32_t update) {
    if (addr + 8 > g.lds.size())
      throw Error::make(Err::InvalidValue, "an LDS barrier at ", addr, ", past the ", g.lds.size(), " bytes the work-group has");
    uint64_t old = 0;
    std::memcpy(&old, &g.lds[addr], 8);
    const uint32_t mask = (1u << kLdsBarrierWidth) - 1, init = static_cast<uint32_t>(old >> 32) & 0xFFFFu;
    uint32_t next = static_cast<uint32_t>(old) - update;
    if (((next & mask) >> (kLdsBarrierWidth - 1)) & 1) next = (next >> kLdsBarrierWidth << kLdsBarrierWidth) | (init & mask);
    std::memcpy(&g.lds[addr], &next, 4);
    return old;
  }
  // gfx1250's transposing loads (ds_load_tr*, global_load_tr*), after the CDNA 5 ISA document's section on them: each
  // lane reads 8 contiguous 16-bit (or 8-bit) elements from an address of its own, one column of a matrix held in
  // memory column by column, and the hardware deals them out so that each lane holds, in the registers of a WMMA
  // A or B operand, 8 elements along K of one row. The document's figure puts the 8 elements of lane L at
  // row M = 8 * (half of the lane) + 0..7 and column K = L mod 8 + 8 * (L / 16) (16-bit) or 4 * (L / 8) + L mod 4
  // (8-bit), where the half is bit 3 of L (16-bit) or bit 2 (8-bit); the registers hold K along the lane's
  // elements, M along the lanes (lane = M + 16 * (K / 8)), in order. Only the 16-bit and 8-bit kinds are done:
  // EXEC must be all ones.
  // The 6- and 4-bit kinds (global_load_tr6_b96, global_load_tr4_b64, and the ds_ ones) load a 16x32 tile: the figure
  // labels each of the 32 K columns with one lane, whose 96 (or 64) bits are that column's 16 elements along M, in order from
  // bit 0. The lanes' order over K is the figure's: for 4 bits, K 0-7 from lanes 0-7, K 8-15 from lanes 16-23, K 16-23 from
  // lanes 8-15, K 24-31 from lanes 24-31; for 6 bits, the same in groups of four (K 0-3 from lanes 0-3, 4-7 from 8-11, 8-11 from
  // 4-7, 12-15 from 12-15, 16-19 from 16-19, 20-23 from 24-27, 24-27 from 20-23, 28-31 from 28-31). The registers are laid
  // out as the 16-bit and 8-bit kinds' are ("VGPR layout: row major"): lane = M + 16 * (K / 16), the 16 elements of a lane
  // along K in order from bit 0. (Assumed, not written: the document draws no destination for these two kinds, so that
  // half follows from the other two; the figure's source lanes are what it shows.)
  void transpose_regs_narrow(Wave& w, const Inst& in, uint32_t elem_bits, const uint8_t (&raw)[32][16]) {
    static const uint32_t kBase6[8] = {0, 8, 4, 12, 16, 24, 20, 28}, kBase4[4] = {0, 16, 8, 24};
    const uint32_t words = elem_bits == 6 ? 3 : 2, mask = (1u << elem_bits) - 1;
    const auto field = [&](uint32_t lane, uint32_t m) {   // element m of a lane's loaded bits
      const uint32_t at = m * elem_bits;
      uint32_t v = raw[lane][at / 8] >> (at % 8);
      if (at % 8 + elem_bits > 8) v |= static_cast<uint32_t>(raw[lane][at / 8 + 1]) << (8 - at % 8);
      return v & mask;
    };
    for (uint32_t o = 0; o < 32; ++o) {
      uint8_t out[12] = {};
      const uint32_t m = o % 16;
      for (uint32_t j = 0; j < 16; ++j) {
        const uint32_t k = 16 * (o / 16) + j;
        const uint32_t src = elem_bits == 6 ? kBase6[k / 4] + k % 4 : kBase4[k / 8] + k % 8;
        const uint32_t v = field(src, m), at = j * elem_bits;
        out[at / 8] |= static_cast<uint8_t>(v << (at % 8));
        if (at % 8 + elem_bits > 8) out[at / 8 + 1] |= static_cast<uint8_t>(v >> (8 - at % 8));
      }
      for (uint32_t k = 0; k < words; ++k) {
        uint32_t v;
        std::memcpy(&v, out + 4 * k, 4);
        set_word(w, in.dst[0], k, o, v);
      }
    }
  }
  void transpose_regs(Wave& w, const Inst& in, uint32_t elem_bits, const uint8_t (&raw)[32][16]) {
    if (elem_bits < 8) return transpose_regs_narrow(w, in, elem_bits, raw);
    const uint32_t words = elem_bits == 16 ? 4 : 2;
    for (uint32_t o = 0; o < 32; ++o) {
      uint8_t out[16] = {};
      const uint32_t m = o % 16, e = o % 8;
      for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t k = 8 * (o / 16) + j;   // K of the j-th element this lane ends up with
        if (elem_bits == 16) {
          const uint32_t l = (k % 8) + 8 * (m / 8) + 16 * (k / 8);
          std::memcpy(out + 2 * j, raw[l] + 2 * e, 2);
        } else {
          const uint32_t l = 8 * (k / 4) + 4 * (m / 8) + k % 4;
          out[j] = raw[l][e];
        }
      }
      for (uint32_t k = 0; k < words; ++k) {
        uint32_t v;
        std::memcpy(&v, out + 4 * k, 4);
        set_word(w, in.dst[0], k, o, v);
      }
    }
  }
  static bool transpose_kind(std::string_view body, uint32_t* elem_bits) {
    if (body == "load_tr16_b128") return *elem_bits = 16, true;
    if (body == "load_tr8_b64") return *elem_bits = 8, true;
    if (body == "load_tr6_b96") return *elem_bits = 6, true;
    if (body == "load_tr4_b64") return *elem_bits = 4, true;
    return false;
  }
  // Bytes each lane loads.
  static uint32_t transpose_bytes(uint32_t elem_bits) { return elem_bits == 16 ? 16 : elem_bits == 6 ? 12 : 8; }
  // Whether the wave can do one at all: a wave of 32 with every lane on (an EXEC of zero is a no-op).
  bool transpose_ready(const Wave& w, const Inst& in) {
    if (!w.exec) return false;
    if (w.lanes != 32 || w.exec != 0xFFFFFFFFull)
      throw Error::make(Err::Unsupported, in.name, " needs a wave of 32 with EXEC all ones; the ISA leaves anything else undefined");
    return true;
  }

  // gfx1250's Tensor Data Mover (tensor_load_to_lds and tensor_store_from_lds), after the CDNA 5 ISA document's section 10.11:
  // one instruction per wave, not per lane, moving a tile of a tensor of up to five dimensions between global memory and
  // LDS as the descriptor ("D#", in groups of scalar registers) says. A load writes zero where the tile reaches past the
  // tensor's extent in some dimension, a store drops what falls outside, and a load can pad the LDS rows. Gather mode
  // takes the rows from a list, and iteration repeats the move with the addresses stepped. Done when issued, so
  // s_wait_tensorcnt has nothing to wait for. Not modelled: multicast to other work-groups of a cluster (a mask in group
  // 1, which the ISA says must be zero outside a cluster, and is ignored). The LDS barrier a descriptor can ask to be
  // signalled when the move is done is arrived at once, after the move (see lds_barrier_arrive for its assumptions).
  void tensor_move(Wave& w, const Inst& in, Group& g) {
    const bool store = in.name == "tensor_store_from_lds";
    uint32_t d[4][8] = {};
    for (size_t k = 0; k < in.src.size() && k < 4; ++k) {
      const Operand& o = in.src[k];
      if (o.kind != OperandKind::Sgpr) continue;   // a NULL group is zeroes
      for (uint32_t i = 0; i < o.width; ++i) d[k][i] = sgpr(w, o.index + i);
    }
    const uint32_t* g0 = d[0];
    const uint32_t* g1 = d[1];
    const uint32_t* g2 = d[2];
    const uint32_t* g3 = d[3];
    if ((g0[0] & 3) == 0) return;   // a null tensor moves nothing
    const bool gather = (g0[0] >> 31) & 1, wide_index = (g0[0] >> 30) & 1;
    const uint64_t lds_base = g0[1];
    const uint64_t global_base = uint64_t{g0[2]} | (uint64_t{g0[3]} & 0x1FFFFFF) << 32;
    const uint32_t data_log2 = (g1[0] >> 16) & 3, elem = 1u << data_log2;
    const bool barrier = (g1[0] >> 18) & 1, iterate = (g1[0] >> 19) & 1 && !gather, pad = (g1[0] >> 20) & 1;
    const uint32_t pad_interval_bytes = 8u << ((g1[0] >> 22) & 7), pad_bytes = 4 * (((g1[0] >> 25) & 0x7F) + 1);
    const uint64_t tensor_dim[5] = {(g1[1] >> 16) | (uint64_t{g1[2]} & 0xFFFF) << 16, (g1[2] >> 16) | (uint64_t{g1[3]} & 0xFFFF) << 16,
                                    g2[0], iterate ? 0 : g2[1], uint64_t{g3[1] >> 16} | (uint64_t{g3[2]} & 0xFFFF) << 16};
    uint64_t tile_dim[5] = {g1[3] >> 16, g1[4] & 0xFFFF, g1[4] >> 16, iterate ? 0 : g2[3] >> 16, g3[2] >> 16};
    const uint64_t stride[4] = {g1[5] | (uint64_t{g1[6]} & 0xFFFF) << 32, (g1[6] >> 16) | uint64_t{g1[7]} << 16,
                                g2[2] | (uint64_t{g2[3]} & 0xFFFF) << 32, g3[0] | (uint64_t{g3[1]} & 0xFFFF) << 32};
    if (tile_dim[0] == 0) return;   // a tile with no width is a NOP
    const uint32_t repeats = iterate ? (g2[3] >> 16) + 1 : 1;
    const uint64_t lds_step = iterate ? uint64_t{g2[1]} * elem : 0, global_step = iterate ? (g2[2] | (uint64_t{g2[3]} & 0xFFFF) << 32) * elem : 0;
    for (uint64_t& t : tile_dim) t = std::max<uint64_t>(t, 1);   // a dimension that is zero is unused: one of it
    if (gather) tile_dim[2] = tile_dim[3] = tile_dim[4] = 1;
    const uint64_t rows = gather ? std::min<uint64_t>(g1[4] & 0xFFFF, wide_index ? 8 : 16) : tile_dim[1];
    const auto row_index = [&](uint64_t r) -> uint64_t {   // group 2 then group 3 hold the list of rows
      const uint32_t* list = r < (wide_index ? 4u : 8u) ? g2 : g3;
      const uint64_t k = r % (wide_index ? 4u : 8u);
      return wide_index ? list[k] : (list[k / 2] >> (16 * (k % 2))) & 0xFFFF;
    };
    for (uint32_t it = 0; it < repeats; ++it) {
      uint64_t at = lds_base + it * lds_step, stored = 0;
      for (uint64_t t4 = 0; t4 < tile_dim[4]; ++t4)
        for (uint64_t t3 = 0; t3 < tile_dim[3]; ++t3)
          for (uint64_t t2 = 0; t2 < tile_dim[2]; ++t2)
            for (uint64_t r = 0; r < rows; ++r) {
              const uint64_t y = gather ? row_index(r) : r;
              for (uint64_t x = 0; x < tile_dim[0]; ++x) {
                // (An unused dimension is of size one: its index 0 is always inside, whatever its length field holds.)
                const bool inside = x < tensor_dim[0] && y < tensor_dim[1] && (t2 == 0 || t2 < tensor_dim[2]) &&
                                    (t3 == 0 || t3 < tensor_dim[3]) && (t4 == 0 || t4 < tensor_dim[4]);
                const uint64_t where = global_base + it * global_step + elem * (x + y * stride[0] + t2 * stride[1] + t3 * stride[2] + t4 * stride[3]);
                if (at + elem > g.lds.size())
                  throw Error::make(Err::InvalidValue, in.name, " reaches LDS at ", at, ", past the ", g.lds.size(), " bytes the work-group has");
                if (store) {
                  if (inside) {
                    uint64_t v = 0;
                    std::memcpy(&v, &g.lds[at], elem);
                    this->store(where, elem, v);
                  }
                } else {
                  const uint64_t v = inside ? load(where, elem) : 0;
                  std::memcpy(&g.lds[at], &v, elem);
                }
                at += elem;
                stored += elem;
                // Padding skips LDS locations on a load, every so many bytes; a store reads the tile as it lies.
                if (pad && !store && stored >= pad_interval_bytes) {
                  stored = 0;
                  at += pad_bytes;
                }
              }
            }
    }
    // atomic_barrier_enable: when the move is done the TDM sends one DS_ATOMIC_ASYNC_BARRIER_ARRIVE to the 64-bit LDS word at
    // atomic_barrier_address[18:3] (group 1, bits 47:32; the word is 8-byte aligned). Assumed: the address is from the start
    // of the work-group's LDS, as the descriptor's LDS address is.
    if (barrier) lds_barrier_arrive(g, uint64_t{g1[1] & 0xFFFFu} << 3, 1);
  }

  // An LDS access past the work-group's LDS: a read gives zero and a write goes nowhere, but a work-group given no LDS at
  // all is almost always a launch that did not pay for the LDS its kernel uses, and is caught (see lds_access).
  [[gnu::noinline]] uint8_t* outside_lds(const Group& g, uint64_t a, uint8_t* outside) const {
    if (g.lds.empty() && a < lds_limit(d))
      throw Error::make(Err::InvalidValue, "an LDS access at ", a, " in a work-group given no LDS: the launch ",
                        "did not pay for the LDS its kernel uses");
    std::memset(outside, 0, 16);
    return outside;
  }
  // The LDS accesses kernels make all the time, each as one lane loop with the registers read and written directly:
  // the same lanes in the same order, the same address arithmetic (32-bit, offset added) and the same rules for an
  // address past the work-group's LDS (a read gives zero and a write goes nowhere; a work-group given no LDS at all
  // is caught) as the cases of lds_access's ladder. False, having done nothing, where an operand is not a plain
  // vector register or a cross-lane instruction is running; the ladder then does it.
  bool lds_fast(Wave& w, const Inst& in, Group& g, gcn::LdsOp op) {
    using L = gcn::LdsOp;
    if (dpp_operand || narrow_dst) return false;
    const auto plain = [](const Operand& o) { return o.kind == OperandKind::Vgpr && o.sel == 6; };
    const bool writes = op == L::WriteB32 || op == L::WriteWide || op == L::WriteB8 || op == L::WriteB16 || op == L::Write2B32;
    const bool reads = !writes && op != L::AddU32;
    if (in.src.empty() || !plain(in.src[0])) return false;
    if (reads ? in.dst.empty() || in.dst[0].kind != OperandKind::Vgpr
              : in.src.size() < (op == L::Write2B32 ? 3u : 2u) || !plain(in.src[1]) || (op == L::Write2B32 && !plain(in.src[2])))
      return false;
    const uint32_t addr_reg = in.src[0].index;
    const uint32_t a_reg = reads ? in.dst[0].index : in.src[1].index;
    const uint32_t words = op == L::ReadWide ? in.dst[0].width : op == L::WriteWide ? in.src[1].width : op == L::ReadB96 ? 3 : 1;
    if ((op == L::ReadWide || op == L::WriteWide) && (words == 0 || words > 4)) return false;
    const uint64_t off = static_cast<uint64_t>(in.offset);
    const uint64_t off0 = uint64_t{static_cast<uint32_t>(in.offset)} * 4, off1 = uint64_t{static_cast<uint32_t>(in.offset1)} * 4;
    alignas(16) uint8_t outside[16];
    uint8_t* const lds = g.lds.data();
    const uint64_t lds_size = g.lds.size();
    const auto at = [&](uint32_t addr, uint64_t offset, uint64_t bytes) __attribute__((always_inline)) -> uint8_t* {
      const uint64_t a = static_cast<uint32_t>(addr + offset);
      if (a + bytes <= lds_size) return lds + a;
      return outside_lds(g, a, outside);
    };
    for (uint64_t live = w.exec; live; live &= live - 1) {
      const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(live));
      const uint32_t addr = w.vgpr[addr_reg][lane];
      switch (op) {
        case L::WriteB32: {
          const uint32_t v = w.vgpr[a_reg][lane];
          std::memcpy(at(addr, off, 4), &v, 4);
          break;
        }
        case L::ReadB32: {
          uint32_t v = 0;
          std::memcpy(&v, at(addr, off, 4), 4);
          w.vgpr[a_reg][lane] = v;
          break;
        }
        case L::AddU32: {
          uint32_t v = 0;
          std::memcpy(&v, at(addr, off, 4), 4);
          v += w.vgpr[a_reg][lane];
          std::memcpy(at(addr, off, 4), &v, 4);
          break;
        }
        case L::WriteWide: {
          uint8_t* const p = at(addr, off, 4 * words);
          for (uint32_t k = 0; k < words; ++k) {
            const uint32_t v = w.vgpr[a_reg + k][lane];
            std::memcpy(p + 4 * k, &v, 4);
          }
          break;
        }
        case L::ReadWide:
        case L::ReadB96: {
          uint8_t* const p = at(addr, off, 4 * words);
          for (uint32_t k = 0; k < words; ++k) {
            uint32_t v = 0;
            std::memcpy(&v, p + 4 * k, 4);
            w.vgpr[a_reg + k][lane] = v;
          }
          break;
        }
        case L::Read2B32: {
          uint32_t v0 = 0, v1 = 0;
          std::memcpy(&v0, at(addr, off0, 4), 4);
          std::memcpy(&v1, at(addr, off1, 4), 4);
          w.vgpr[a_reg][lane] = v0;
          w.vgpr[a_reg + 1][lane] = v1;
          break;
        }
        case L::Write2B32: {
          const uint32_t v0 = w.vgpr[in.src[1].index][lane], v1 = w.vgpr[in.src[2].index][lane];
          std::memcpy(at(addr, off0, 4), &v0, 4);
          std::memcpy(at(addr, off1, 4), &v1, 4);
          break;
        }
        case L::ReadU8:
        case L::ReadI8:
        case L::ReadU16: {
          const uint64_t bytes = op == L::ReadU16 ? 2 : 1;
          uint32_t v = 0;
          std::memcpy(&v, at(addr, off, bytes), bytes);
          if (op == L::ReadI8) v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(v)));
          w.vgpr[a_reg][lane] = v;
          break;
        }
        default: {   // WriteB8, WriteB16
          const uint32_t v = w.vgpr[a_reg][lane];
          const uint64_t bytes = op == L::WriteB8 ? 1 : 2;
          std::memcpy(at(addr, off, bytes), &v, bytes);
          break;
        }
      }
    }
    return true;
  }

  // The bytes each active lane of a vector memory instruction asks for, as the access functions below size them (global_access's
  // access_bytes; a buffer access by its name). 0 for what is not counted: see vgpu/amd_memtraffic.hpp.
  static uint32_t flat_lane_bytes(const Wave& w, const Inst& in, uint32_t fl) {
    if (fl & (gcn::kInstLoadLds | gcn::kInstAsyncLds)) return 0;
    gcn::MemFacts scratch;
    const gcn::MemFacts& mf = gcn::mem_facts(in, scratch);
    using Kind = gcn::MemKind;
    switch (mf.kind) {
      case Kind::Narrow: return mf.narrow_bytes;
      case Kind::HalfReg: return mf.half_bytes;
      case Kind::Load: return in.dst.empty() ? 0 : 4 * in.dst[0].width;
      case Kind::Store: return in.src.size() < 2 ? 0 : 4 * in.src[1].width;
      case Kind::StoreHi16: return 2;
      case Kind::Atomic: return mf.atomic_bytes;
      case Kind::AddTid: return 4;
      case Kind::Block: return 4 * static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(w.m0)));
      case Kind::Transpose: return transpose_bytes(mf.transpose_bits);
      default: return 0;   // a prefetch moves nothing; an unknown one is refused when it runs
    }
  }
  static uint32_t buffer_lane_bytes(const Inst& in) {
    gcn::MemFacts scratch;
    const gcn::MemFacts& mf = gcn::mem_facts(in, scratch);
    if (mf.formatted || in.lds_dma || in.enc == gcn::Enc::Mtbuf) return 0;   // a format's size, and a copy to LDS, are not counted
    if (mf.narrow_bytes) return mf.narrow_bytes;
    if (mf.half_bytes) return mf.half_bytes;
    if (mf.body_atomic) return in.name.find("_x2") != std::string::npos || in.name.find("_f64") != std::string::npos ? 8 : 4;
    const Operand& data = in.dst.empty() ? (in.src.empty() ? in.dst.front() : in.src[0]) : in.dst[0];
    return 4 * data.width;
  }
  // The bank conflicts of one LDS instruction (vgpu/amd_memtraffic.hpp), from each active lane's address.
  void count_lds_banks(const Wave& w, const Inst& in, InstructionCounts& n) const {
    if (!w.exec || in.src.empty() || in.gds) return;
    const gcn::LdsBankAccess a = gcn::ds_bank_access(in.name);
    if (!a.counted) return;
    uint32_t addr[64] = {};
    const uint32_t subs = a.pair ? 2 : 1;
    for (uint32_t s = 0; s < subs; ++s) {
      const uint32_t off = a.pair ? static_cast<uint32_t>(s == 0 ? in.offset : in.offset1) * a.unit : static_cast<uint32_t>(in.offset);
      for (uint64_t live = w.exec; live; live &= live - 1) {
        const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(live));
        addr[lane] = static_cast<uint32_t>(lane_src(w, in.src[0], lane)) + off;
      }
      n.lds_bank_conflicts += gcn::lds_bank_conflicts(addr, w.exec, a);
    }
  }
  // The cache lines a global or flat access touches (vgpu/amd_memtraffic.hpp), from each active lane's address. A lane whose flat
  // address is in LDS reaches no cache; scratch, the block, transpose and addtid forms are not counted.
  void count_vmem_lines(const Wave& w, const Inst& in, uint32_t fl, InstructionCounts& n) {
    if (!w.exec || in.segment == Inst::Segment::Scratch) return;
    gcn::MemFacts scratch;
    const gcn::MemKind kind = gcn::mem_facts(in, scratch).kind;
    const uint32_t bytes = flat_lane_bytes(w, in, fl);
    if (!bytes || kind == gcn::MemKind::AddTid || kind == gcn::MemKind::Block || kind == gcn::MemKind::Transpose) return;
    uint64_t addr[64];
    uint64_t live = 0;
    for (uint64_t m = w.exec; m; m &= m - 1) {
      const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m));
      addr[lane] = flat_address(const_cast<Wave&>(w), in, lane, bytes);
      if (!(in.segment == Inst::Segment::Flat && addr[lane] - kSharedBase < kSharedSize)) live |= uint64_t{1} << lane;
    }
    const uint64_t lines = gcn::cache_lines(addr, live, bytes, gcn::vl1d_line_bytes(in.arch));
    ((fl & (gcn::kInstStore | gcn::kInstAtomic)) ? n.vmem_lines_wr : n.vmem_lines_rd) += lines;
  }
  static void count_bytes(InstructionCounts& n, uint64_t exec, uint32_t lane_bytes, bool writes, bool lds) {
    const uint64_t b = uint64_t{static_cast<uint32_t>(__builtin_popcountll(exec))} * lane_bytes;
    (lds ? (writes ? n.lds_bytes_wr : n.lds_bytes_rd) : (writes ? n.vmem_bytes_wr : n.vmem_bytes_rd)) += b;
  }

  void lds_access(Wave& w, const Inst& in, Group& g) {
    const OpName op(in);
    // An LDS instruction the decoder gives no address register: ds_nop (which does nothing), and the append/consume counters
    // (ds_append, ds_consume: a wave-wide counter at the instruction's offset, below; their only operand is the destination). Reading
    // src[0] of these ran off an empty vector. (The addtid forms name none either, and address by lane below.) Any other that has none
    // is refused by name.
    if (op == "ds_nop"_op) return;
    if (in.src.empty() && !(op == "ds_load_addtid_b32"_op || op == "ds_read_addtid_b32"_op || op == "ds_append"_op || op == "ds_consume"_op))
      throw Error::make(Err::Unsupported, "LDS instruction ", op, " has no address operand and is not modelled");
    gcn::MemFacts mem_scratch;
    const gcn::MemFacts& mf = gcn::mem_facts(in, mem_scratch);
    // (What the name says of a half-register access is settled here, not for each lane.)
    Half ds_half;
    const bool ds_is_half = mf.ds_name ? (ds_half = half_of(mf), mf.half_bytes != 0) : half_access(std::string_view(in.name).substr(3), &ds_half);
    if (mf.lds_op != gcn::LdsOp::None && lds_fast(w, in, g, mf.lds_op)) return;
    if (const uint32_t bits = mf.ds_name ? mf.transpose_bits : 0) {
      if (!transpose_ready(w, in)) return;
      uint8_t raw[32][16] = {};
      for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint64_t a = static_cast<uint32_t>(lane_src(w, in.src[0], lane) + static_cast<uint32_t>(in.offset));
        const uint32_t n = transpose_bytes(bits);
        if (a + n <= g.lds.size()) std::memcpy(raw[lane], &g.lds[a], n);
        else if (g.lds.empty())
          throw Error::make(Err::InvalidValue, "an LDS access at ", a, " in a work-group given no LDS: the launch ",
                            "did not pay for the LDS its kernel uses");
      }
      transpose_regs(w, in, bits, raw);
      return;
    }
    if (op == "ds_nop"_op) return;   // "Do nothing" (CDNA2, CDNA3 and CDNA4 ISA, DS_NOP)
    if (op == "ds_append"_op || op == "ds_consume"_op) {
      // "Add (count_bits(exec_mask)) to the value stored in DS memory at (M0.base + instr_offset) if GDS, or at instr_offset if LDS.
      // Return the pre-operation value to VGPRs." (DS_CONSUME subtracts.) GDS is not modelled; the value every active lane gets back
      // is the one the instruction found.
      if (in.gds) throw Error::make(Err::Unsupported, in.name, " on GDS, which this does not model");
      const uint64_t where = static_cast<uint32_t>(in.offset);
      if (where + 4 > g.lds.size())
        throw Error::make(Err::InvalidValue, in.name, " at LDS offset ", where, ", past the ", g.lds.size(), " bytes the work-group has");
      uint32_t was = 0;
      std::memcpy(&was, &g.lds[where], 4);
      const uint32_t count = static_cast<uint32_t>(__builtin_popcountll(w.exec));
      const uint32_t now = op == "ds_append"_op ? was + count : was - count;
      std::memcpy(&g.lds[where], &now, 4);
      for (uint32_t lane = 0; lane < kLanes; ++lane)
        if (w.exec >> lane & 1) write_lane(w, in.dst[0], lane, was);
      return;
    }
    // The two that move values between lanes read every lane's value before
    // any lane's result is written: the destination may be the very register
    // they read, and a lane further on must still see what was there.
    const bool across = op == "ds_bpermute_b32"_op || op == "ds_bpermute_fi_b32"_op || op == "ds_swizzle_b32"_op;
    std::array<uint32_t, kLanes> before{};
    if (across) {
      const Operand& data = op == "ds_bpermute_b32"_op || op == "ds_bpermute_fi_b32"_op ? in.src[1] : in.src[0];
      for (uint32_t lane = 0; lane < kLanes; ++lane) before[lane] = w.vgpr[data.index][lane];
    }
    switch (op.hash()) {
  case "ds_read_b64_tr_b16"_op.hash: case "ds_read_b64_tr_b8"_op.hash: case "ds_read_b64_tr_b4"_op.hash:
    if (!(op == "ds_read_b64_tr_b16"_op || op == "ds_read_b64_tr_b8"_op || op == "ds_read_b64_tr_b4"_op)) goto L_ladder_8;
    {
      // gfx950's transposing reads. Each lane reads 64 bits from its address
      // -- `tile` elements of `bits` bits -- and the hardware hands them out
      // across the wave: destination lane l's element r is element l mod
      // tile of what lane A read, where A takes, from its low bit up, lane
      // bits t .. t+b-1, then r's t bits, then lane bits t+b and up (t =
      // log2 tile; b = 2, 1, 0 for 16-, 8-, 4-bit elements). This is the map
      // Triton's AMD backend lowers these instructions by (TargetFeatures:
      // CDNA4's leading register and lane bases, 0 and b). The ISA asks for
      // every lane to be on; every lane's read is made, and only the active
      // lanes written.
      const uint32_t bits = op == "ds_read_b64_tr_b16"_op ? 16 : op == "ds_read_b64_tr_b8"_op ? 8 : 4;
      const uint32_t tile = 64 / bits, t = static_cast<uint32_t>(__builtin_ctz(tile));
      const uint32_t b = bits == 16 ? 2 : bits == 8 ? 1 : 0;
      std::array<uint64_t, kLanes> read{};
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        const uint64_t a = static_cast<uint32_t>(lane_src(w, in.src[0], lane) + static_cast<uint32_t>(in.offset));
        if (a + 8 <= g.lds.size()) std::memcpy(&read[lane], &g.lds[a], 8);
        else if (g.lds.empty())
          throw Error::make(Err::InvalidValue, "an LDS access at ", a, " in a work-group given no LDS: the launch ",
                            "did not pay for the LDS its kernel uses");
      }
      const uint64_t mask = (uint64_t{1} << bits) - 1;
      for (uint32_t l = 0; l < kLanes; ++l) {
        if (!(w.exec >> l & 1)) continue;
        uint64_t out = 0;
        for (uint32_t r = 0; r < tile; ++r) {
          const uint32_t src = ((l >> t) & ((1u << b) - 1)) | (r << b) | ((l >> (t + b)) << (b + t));
          const uint32_t c = l & (tile - 1);
          out |= ((read[src % kLanes] >> (c * bits)) & mask) << (r * bits);
        }
        set_word(w, in.dst[0], 0, l, static_cast<uint32_t>(out));
        set_word(w, in.dst[0], 1, l, static_cast<uint32_t>(out >> 32));
      }
      return;
    }
    break;
  case "ds_permute_b32"_op.hash:
    if (!(op == "ds_permute_b32"_op)) goto L_ladder_8;
    {
      // The other way round from bpermute: each lane sends its value to the
      // lane its address names, and a lane no one sent to gets zero. Where
      // two send to the same lane, the higher-numbered one's lands last.
      std::array<uint32_t, kLanes> sent{};
      for (uint32_t lane = 0; lane < kLanes; ++lane)
        if (w.exec >> lane & 1)
          sent[((lane_src(w, in.src[0], lane) + static_cast<uint32_t>(in.offset)) >> 2) & (w.lanes - 1)] =
              lane_src(w, in.src[1], lane);
      for (uint32_t lane = 0; lane < kLanes; ++lane)
        if (w.exec >> lane & 1) write_lane(w, in.dst[0], lane, sent[lane]);
      return;
    }
    break;
  default: L_ladder_8: break;
}
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      // (The two that address by M0 and the lane's number name no address register.)
      const bool by_lane = op == "ds_store_addtid_b32"_op || op == "ds_write_addtid_b32"_op || op == "ds_load_addtid_b32"_op ||
                           op == "ds_read_addtid_b32"_op;
      const uint32_t addr = across || by_lane ? 0 : lane_src(w, in.src[0], lane);
      // Where an access lands. On a card, an access past the work-group's
      // LDS reads zero and its write goes nowhere: Tensile's GEMMs read from
      // far past the 64 KB a compute unit has to clear registers, and
      // rocFFT's kernels read a little past theirs in lanes whose results
      // are not kept. A work-group given no LDS at all, though, is almost
      // always a launch that did not pay for the LDS its kernel uses, and
      // is caught rather than read as zeroes.
      alignas(16) uint8_t outside[16];
      const auto at = [&](uint64_t offset, uint64_t bytes = 4) -> uint8_t* {
        // The address and the offset add in 32 bits, as the hardware adds
        // them: a register holding -8 with offset 64 reaches byte 56, which
        // rocFFT's real-to-complex kernels count on.
        const uint64_t a = static_cast<uint32_t>(addr + offset);
        if (a + bytes <= g.lds.size()) return &g.lds[a];
        if (g.lds.empty() && a < lds_limit(d))
          throw Error::make(Err::InvalidValue, "an LDS access at ", a, " in a work-group given no LDS: the launch ",
                            "did not pay for the LDS its kernel uses");
        std::memset(outside, 0, sizeof outside);
        return outside;
      };
      const uint64_t off = static_cast<uint64_t>(in.offset);
      switch (op.hash()) {
  case "ds_write_b32"_op.hash:
    if (!(op == "ds_write_b32"_op)) goto L_ladder_5;
    {
        const uint32_t v = lane_src(w, in.src[1], lane);
        std::memcpy(at(static_cast<uint64_t>(in.offset)), &v, 4);
      }
    break;
  case "ds_read_b32"_op.hash:
    if (!(op == "ds_read_b32"_op)) goto L_ladder_5;
    {
        uint32_t v = 0;
        std::memcpy(&v, at(static_cast<uint64_t>(in.offset)), 4);
        write_lane(w, in.dst[0], lane, v);
      }
    break;
  case "ds_add_u32"_op.hash:
    if (!(op == "ds_add_u32"_op)) goto L_ladder_5;
    {
        // An atomic add in LDS: every lane's addition lands.
        uint32_t v = 0;
        std::memcpy(&v, at(static_cast<uint64_t>(in.offset)), 4);
        v += lane_src(w, in.src[1], lane);
        std::memcpy(at(static_cast<uint64_t>(in.offset)), &v, 4);
      }
    break;
  case "ds_bpermute_b32"_op.hash:
    if (!(op == "ds_bpermute_b32"_op)) goto L_ladder_5;
    {
        // A lane reads what another lane holds: the address says which, in
        // bytes, and the source register is read across the wave.
        // A lane that is switched off does not give its value: "if src_lane selects a disabled
        // thread then zero is returned" (the MI300 ISA guide, DS_BPERMUTE_B32).
        const uint32_t from = ((lane_src(w, in.src[0], lane) + static_cast<uint32_t>(in.offset)) >> 2) & (w.lanes - 1);
        write_lane(w, in.dst[0], lane, w.exec >> from & 1 ? before[from] : 0);
      }
    break;
  case "ds_bpermute_fi_b32"_op.hash:
    if (!(op == "ds_bpermute_fi_b32"_op)) goto L_ladder_5;
    {
        // gfx1250's backward permute that fetches from lanes that are off too (EXEC says only which lanes are written).
        const uint32_t from = ((lane_src(w, in.src[0], lane) + static_cast<uint32_t>(in.offset)) >> 2) & (w.lanes - 1);
        write_lane(w, in.dst[0], lane, before[from]);
      }
    break;
  case "ds_atomic_async_barrier_arrive_b64"_op.hash: case "ds_atomic_barrier_arrive_rtn_b64"_op.hash:
    if (!(op == "ds_atomic_async_barrier_arrive_b64"_op || op == "ds_atomic_barrier_arrive_rtn_b64"_op)) goto L_ladder_5;
    {
        // gfx1250's LDS barrier (CDNA5 ISA 11.2.2 and the instruction pseudocode in 15.15): a 64-bit word, the 32-bit state
        // (pending count in the low WIDTH bits, phase above) with the initial count in bits 47:32. An arrive subtracts 1 (the
        // async form) or DATA0's low dword (the _RTN form, which returns the whole word as it was) from the state; where
        // the pending count went below zero (its top bit is set) the barrier is met: the pending count is reloaded from the
        // initial count and the phase, which the borrow already decremented, stays as it is. Assumed: each active lane
        // arrives, in lane order (the document's pseudocode is scalar, and says a barrier "is typically initialized with the
        // thread count"); and WIDTH, which the document leaves unset and whose two accounts disagree at 32, is 31, so that
        // a program reading the phase as `state >> W` for any W up to 31 sees it change. Waves are woken by nothing here: a
        // wave polling with s_sleep is never put to sleep.
        const bool rtn = op == "ds_atomic_barrier_arrive_rtn_b64"_op;
        const uint64_t old = lds_barrier_arrive(g, static_cast<uint32_t>(addr + off), rtn ? lane_src(w, in.src[1], lane) : 1u);
        if (rtn) write_lane64(w, in.dst[0], lane, old);
      }
    break;
  case "ds_cond_sub_u32"_op.hash: case "ds_cond_sub_rtn_u32"_op.hash: case "ds_sub_clamp_u32"_op.hash: case "ds_sub_clamp_rtn_u32"_op.hash:
    if (!(op == "ds_cond_sub_u32"_op || op == "ds_cond_sub_rtn_u32"_op || op == "ds_sub_clamp_u32"_op ||
                 op == "ds_sub_clamp_rtn_u32"_op)) goto L_ladder_5;
    {
        // gfx1250's conditional subtract (only where memory is at least the operand) and subtract clamped at zero.
        uint32_t was = 0;
        std::memcpy(&was, at(off), 4);
        const uint32_t v = lane_src(w, in.src[1], lane);
        const bool cond = op == "ds_cond_sub_u32"_op || op == "ds_cond_sub_rtn_u32"_op;
        const uint32_t now = cond ? (was >= v ? was - v : was) : (was < v ? 0u : was - v);
        std::memcpy(at(off), &now, 4);
        if (op == "ds_cond_sub_rtn_u32"_op || op == "ds_sub_clamp_rtn_u32"_op) write_lane(w, in.dst[0], lane, was);
      }
    break;
  case "ds_pk_add_f16"_op.hash: case "ds_pk_add_rtn_f16"_op.hash: case "ds_pk_add_bf16"_op.hash: case "ds_pk_add_rtn_bf16"_op.hash:
    if (!(op == "ds_pk_add_f16"_op || op == "ds_pk_add_rtn_f16"_op || op == "ds_pk_add_bf16"_op ||
                 op == "ds_pk_add_rtn_bf16"_op)) goto L_ladder_5;
    {
        // Two halves (or bfloat16s) added in place.
        const bool bf = op == "ds_pk_add_bf16"_op || op == "ds_pk_add_rtn_bf16"_op;
        uint32_t was = 0;
        std::memcpy(&was, at(off), 4);
        const uint32_t v = lane_src(w, in.src[1], lane);
        uint32_t now = 0;
        for (uint32_t h = 0; h < 2; ++h) {
          const uint16_t x = static_cast<uint16_t>(was >> (16 * h)), y = static_cast<uint16_t>(v >> (16 * h));
          // (The order of the two NaNs of a sum is the recorded one, which differs between the halves: see nan_order.hpp.)
          const float fx = bf ? as_float(uint32_t{x} << 16) : static_cast<float>(as_half(x));
          const float fy = bf ? as_float(uint32_t{y} << 16) : static_cast<float>(as_half(y));
          const float sum = h ? nan_add<1>(fx, fy) : nan_add<0>(fx, fy);
          const uint32_t r = bf ? to_bf16(sum) : uint32_t{as_bits(static_cast<_Float16>(sum))};
          now |= (r & 0xFFFFu) << (16 * h);
        }
        std::memcpy(at(off), &now, 4);
        if (op == "ds_pk_add_rtn_f16"_op || op == "ds_pk_add_rtn_bf16"_op) write_lane(w, in.dst[0], lane, was);
      }
    break;
  case "ds_mskor_b32"_op.hash: case "ds_mskor_rtn_b32"_op.hash:
    if (!(op == "ds_mskor_b32"_op || op == "ds_mskor_rtn_b32"_op)) goto L_ladder_5;
    {
        uint32_t was = 0;
        std::memcpy(&was, at(off), 4);
        const uint32_t now = (was & ~lane_src(w, in.src[1], lane)) | lane_src(w, in.src[2], lane);
        std::memcpy(at(off), &now, 4);
        if (op == "ds_mskor_rtn_b32"_op) write_lane(w, in.dst[0], lane, was);
      }
    break;
  case "ds_mskor_b64"_op.hash: case "ds_mskor_rtn_b64"_op.hash:
    if (!(op == "ds_mskor_b64"_op || op == "ds_mskor_rtn_b64"_op)) goto L_ladder_5;
    {
        uint64_t was = 0;
        std::memcpy(&was, at(off, 8), 8);
        const uint64_t now = (was & ~lane_src64(w, in.src[1], lane)) | lane_src64(w, in.src[2], lane);
        std::memcpy(at(off, 8), &now, 8);
        if (op == "ds_mskor_rtn_b64"_op) write_lane64(w, in.dst[0], lane, was);
      }
    break;
  case "ds_wrap_rtn_b32"_op.hash:
    if (!(op == "ds_wrap_rtn_b32"_op)) goto L_ladder_5;
    {
        // "tmp = MEM[ADDR].u32; MEM[ADDR].u32 = tmp >= DATA.u32 ? tmp - DATA.u32 : tmp + DATA2.u32; RETURN_DATA = tmp" (the
        // subtract that wraps, for ring buffers).
        uint32_t was = 0;
        std::memcpy(&was, at(off), 4);
        const uint32_t sub = lane_src(w, in.src[1], lane), add = lane_src(w, in.src[2], lane);
        const uint32_t now = was >= sub ? was - sub : was + add;
        std::memcpy(at(off), &now, 4);
        write_lane(w, in.dst[0], lane, was);
      }
    break;
  case "ds_cmpst_f64"_op.hash: case "ds_cmpst_rtn_f64"_op.hash:
    if (!(op == "ds_cmpst_f64"_op || op == "ds_cmpst_rtn_f64"_op)) goto L_ladder_5;
    {
        // "tmp = MEM[addr].f64; src = DATA2.f64; cmp = DATA.f64; MEM[addr].f64 = tmp == cmp ? src : tmp; RETURN_DATA.f64 = tmp": the
        // comparison is the float one, so a NaN is never equal and -0 equals +0.
        uint64_t was = 0;
        std::memcpy(&was, at(off, 8), 8);
        if (as_double(was) == as_double(lane_src64(w, in.src[1], lane))) {
          const uint64_t v = lane_src64(w, in.src[2], lane);
          std::memcpy(at(off, 8), &v, 8);
        }
        if (op == "ds_cmpst_rtn_f64"_op) write_lane64(w, in.dst[0], lane, was);
      }
    break;
  case "ds_cmpstore_b64"_op.hash: case "ds_cmpst_b64"_op.hash:
    if (!(op == "ds_cmpstore_b64"_op || op == "ds_cmpst_b64"_op)) goto L_ladder_5;
    {
        // As the _rtn form, with nothing handed back.
        uint64_t was = 0;
        std::memcpy(&was, at(off, 8), 8);
        if (was == lane_src64(w, in.src[1], lane)) {
          const uint64_t v = lane_src64(w, in.src[2], lane);
          std::memcpy(at(off, 8), &v, 8);
        }
      }
    break;
  case "ds_storexchg_2addr_rtn_b32"_op.hash: case "ds_storexchg_2addr_stride64_rtn_b32"_op.hash: case "ds_storexchg_2addr_rtn_b64"_op.hash: case "ds_storexchg_2addr_stride64_rtn_b64"_op.hash: case "ds_wrxchg2_rtn_b32"_op.hash: case "ds_wrxchg2st64_rtn_b32"_op.hash: case "ds_wrxchg2_rtn_b64"_op.hash: case "ds_wrxchg2st64_rtn_b64"_op.hash:
    if (!(op == "ds_storexchg_2addr_rtn_b32"_op || op == "ds_storexchg_2addr_stride64_rtn_b32"_op ||
                 op == "ds_storexchg_2addr_rtn_b64"_op || op == "ds_storexchg_2addr_stride64_rtn_b64"_op ||
                 op == "ds_wrxchg2_rtn_b32"_op || op == "ds_wrxchg2st64_rtn_b32"_op || op == "ds_wrxchg2_rtn_b64"_op ||
                 op == "ds_wrxchg2st64_rtn_b64"_op)) goto L_ladder_5;
    {
        // Two stores that each hand back what they replaced, to two addresses a count of elements (or of 64 elements) on (gfx9's
        // spelling: ds_wrxchg2_rtn and ds_wrxchg2st64_rtn; CDNA3 ISA, DS_WRXCHG2_RTN_B32: "addr1 = ADDR_BASE.u32 + OFFSET0.u32 * 4U", ST64
        // "* 256U"; "RETURN_DATA[31:0] = tmp1; RETURN_DATA[63:32] = tmp2").
        const bool wide = op == "ds_storexchg_2addr_rtn_b64"_op || op == "ds_storexchg_2addr_stride64_rtn_b64"_op ||
                          op == "ds_wrxchg2_rtn_b64"_op || op == "ds_wrxchg2st64_rtn_b64"_op;
        const bool stride = op == "ds_storexchg_2addr_stride64_rtn_b32"_op || op == "ds_storexchg_2addr_stride64_rtn_b64"_op ||
                            op == "ds_wrxchg2st64_rtn_b32"_op || op == "ds_wrxchg2st64_rtn_b64"_op;
        const uint64_t unit = (wide ? 8 : 4) * (stride ? 64 : 1), n = wide ? 8 : 4;
        uint8_t* const a0 = at(uint64_t{static_cast<uint32_t>(in.offset)} * unit, n);
        uint8_t* const a1 = at(uint64_t{static_cast<uint32_t>(in.offset1)} * unit, n);
        uint64_t t0 = 0, t1 = 0;
        std::memcpy(&t0, a0, n);
        std::memcpy(&t1, a1, n);
        if (wide) {
          const uint64_t v0 = lane_src64(w, in.src[1], lane), v1 = lane_src64(w, in.src[2], lane);
          std::memcpy(a0, &v0, 8);
          std::memcpy(a1, &v1, 8);
          set_word(w, in.dst[0], 0, lane, static_cast<uint32_t>(t0)), set_word(w, in.dst[0], 1, lane, static_cast<uint32_t>(t0 >> 32));
          set_word(w, in.dst[0], 2, lane, static_cast<uint32_t>(t1)), set_word(w, in.dst[0], 3, lane, static_cast<uint32_t>(t1 >> 32));
        } else {
          const uint32_t v0 = lane_src(w, in.src[1], lane), v1 = lane_src(w, in.src[2], lane);
          std::memcpy(a0, &v0, 4);
          std::memcpy(a1, &v1, 4);
          set_word(w, in.dst[0], 0, lane, static_cast<uint32_t>(t0)), set_word(w, in.dst[0], 1, lane, static_cast<uint32_t>(t1));
        }
      }
    break;
  case "ds_condxchg32_rtn_b64"_op.hash:
    if (!(op == "ds_condxchg32_rtn_b64"_op)) goto L_ladder_5;
    {
        // Two conditional exchanges of the neighbouring dwords at an 8-byte aligned address: each stores its half of the
        // data, without the top bit, only where that bit is set, and hands back what was there.
        const uint32_t base = (addr + static_cast<uint32_t>(in.offset)) & 0xFFF8u;
        const uint64_t data = lane_src64(w, in.src[1], lane);
        uint8_t* const p0 = at(base - addr, 4);
        uint8_t* const p1 = at(base + 4 - addr, 4);
        uint32_t t0 = 0, t1 = 0;
        std::memcpy(&t0, p0, 4);
        std::memcpy(&t1, p1, 4);
        if ((data >> 31) & 1) {
          const uint32_t v = static_cast<uint32_t>(data) & 0x7FFFFFFFu;
          std::memcpy(p0, &v, 4);
        }
        if ((data >> 63) & 1) {
          const uint32_t v = static_cast<uint32_t>(data >> 32) & 0x7FFFFFFFu;
          std::memcpy(p1, &v, 4);
        }
        set_word(w, in.dst[0], 0, lane, t0);
        set_word(w, in.dst[0], 1, lane, t1);
      }
    break;
  default: L_ladder_5:
    if (by_lane) {
            // The address is the instruction's offset, M0's low 20 bits (gfx1250's) or low 16 ("{OFFSET1, OFFSET0} + M0[15:0]", CDNA2,
            // CDNA3 and CDNA4 ISA, DS_READ_ADDTID_B32) and four bytes a lane.
            const uint64_t where = uint64_t{static_cast<uint32_t>(in.offset)} + (w.m0 & (in.arch == gcn::Target::Gfx1250 ? 0xFFFFFu : 0xFFFFu)) + 4 * lane;
            if (op == "ds_store_addtid_b32"_op || op == "ds_write_addtid_b32"_op) {
              const uint32_t v = lane_src(w, in.src[0], lane);
              std::memcpy(at(where, 4), &v, 4);
            } else {
              uint32_t v = 0;
              std::memcpy(&v, at(where, 4), 4);
              write_lane(w, in.dst[0], lane, v);
            }
          } else {
      switch (op.hash()) {
        case "ds_swizzle_b32"_op.hash:
          if (!(op == "ds_swizzle_b32"_op)) goto L_ladder_6;
          {
              // The same: "thread_valid[j] ? thread_in[j] : 0".
              const uint32_t from = swizzle_source(static_cast<uint32_t>(in.offset), lane);
              write_lane(w, in.dst[0], lane, w.exec >> from & 1 ? before[from] : 0);
            }
          break;
        case "ds_add_f32"_op.hash: case "ds_add_rtn_f32"_op.hash: case "ds_min_f32"_op.hash: case "ds_min_rtn_f32"_op.hash: case "ds_max_f32"_op.hash: case "ds_max_rtn_f32"_op.hash:
          if (!(op == "ds_add_f32"_op || op == "ds_add_rtn_f32"_op || op == "ds_min_f32"_op ||
                       op == "ds_min_rtn_f32"_op || op == "ds_max_f32"_op || op == "ds_max_rtn_f32"_op)) goto L_ladder_6;
          {
              // Float atomics, lane by lane, as the integer ones are; the _rtn
              // forms hand back what was there.
              uint32_t was = 0;
              std::memcpy(&was, at(off), 4);
              const float a = as_float(was), b = as_float(lane_src(w, in.src[1], lane));
              const float now = op == "ds_add_f32"_op || op == "ds_add_rtn_f32"_op   ? a + b
                                : op == "ds_min_f32"_op || op == "ds_min_rtn_f32"_op ? std::fmin(a, b)
                                                                                     : std::fmax(a, b);
              std::memcpy(at(off), &now, 4);
              if (op == "ds_add_rtn_f32"_op || op == "ds_min_rtn_f32"_op || op == "ds_max_rtn_f32"_op)
                write_lane(w, in.dst[0], lane, was);
            }
          break;
        case "ds_cmpst_b32"_op.hash: case "ds_cmpst_f32"_op.hash: case "ds_cmpst_rtn_f32"_op.hash:
          if (!(op == "ds_cmpst_b32"_op || op == "ds_cmpst_f32"_op || op == "ds_cmpst_rtn_f32"_op)) goto L_ladder_6;
          {
              // The second value is stored where the first is found (compared as
              // floats for the _f32 forms); the _rtn form hands back what was there.
              uint32_t was = 0;
              std::memcpy(&was, at(off), 4);
              const uint32_t cmp = lane_src(w, in.src[1], lane);
              const bool equal = op == "ds_cmpst_b32"_op ? was == cmp : as_float(was) == as_float(cmp);
              if (equal) {
                const uint32_t v = lane_src(w, in.src[2], lane);
                std::memcpy(at(off), &v, 4);
              }
              if (op == "ds_cmpst_rtn_f32"_op) write_lane(w, in.dst[0], lane, was);
            }
          break;
        case "ds_write_b8"_op.hash: case "ds_write_b16"_op.hash:
          if (!(op == "ds_write_b8"_op || op == "ds_write_b16"_op)) goto L_ladder_6;
          {
              const uint32_t v = lane_src(w, in.src[1], lane);
              const uint64_t bytes = op == "ds_write_b8"_op ? 1 : 2;
              std::memcpy(at(off, bytes), &v, bytes);
            }
          break;
        default: L_ladder_6:
          if (ds_is_half) {
                  const Half& h = ds_half;
                  uint8_t* p = at(off, h.bytes);
                  if (h.store) {
                    const uint32_t v = half_store(lane_src(w, in.src[1], lane), h);
                    std::memcpy(p, &v, h.bytes);
                  } else {
                    uint32_t raw = 0;
                    std::memcpy(&raw, p, h.bytes);
                    write_half_load(w, in, in.dst[0], lane, half_load(raw, h), h);
                  }
                } else {
            switch (op.hash()) {
              case "ds_read_u8"_op.hash: case "ds_read_i8"_op.hash: case "ds_read_u16"_op.hash:
                if (!(op == "ds_read_u8"_op || op == "ds_read_i8"_op || op == "ds_read_u16"_op)) goto L_ladder_7;
                {
                    const uint64_t bytes = op == "ds_read_u16"_op ? 2 : 1;
                    uint32_t v = 0;
                    std::memcpy(&v, at(off, bytes), bytes);
                    if (op == "ds_read_i8"_op) v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(v)));
                    write_lane(w, in.dst[0], lane, v);
                  }
                break;
              case "ds_write_b64"_op.hash: case "ds_write_b128"_op.hash:
                if (!(op == "ds_write_b64"_op || op == "ds_write_b128"_op)) goto L_ladder_7;
                {
                    const uint32_t words = in.src[1].width;
                    uint8_t* const a = at(off, 4 * words);
                    for (uint32_t k = 0; k < words; ++k) {
                      const uint32_t v = word(w, in.src[1], k, lane);
                      std::memcpy(a + 4 * k, &v, 4);
                    }
                  }
                break;
              case "ds_read_b64"_op.hash: case "ds_read_b128"_op.hash:
                if (!(op == "ds_read_b64"_op || op == "ds_read_b128"_op)) goto L_ladder_7;
                {
                    const uint32_t words = in.dst[0].width;
                    uint8_t* const a = at(off, 4 * words);
                    for (uint32_t k = 0; k < words; ++k) {
                      uint32_t v = 0;
                      std::memcpy(&v, a + 4 * k, 4);
                      set_word(w, in.dst[0], k, lane, v);
                    }
                  }
                break;
              case "ds_read2st64_b32"_op.hash:
                if (!(op == "ds_read2st64_b32"_op)) goto L_ladder_7;
                {
                    // Two dwords, each offset by its own count of 64 dwords.
                    uint32_t v0 = 0, v1 = 0;
                    std::memcpy(&v0, at(uint64_t{static_cast<uint32_t>(in.offset)} * 64 * 4), 4);
                    std::memcpy(&v1, at(uint64_t{static_cast<uint32_t>(in.offset1)} * 64 * 4), 4);
                    set_word(w, in.dst[0], 0, lane, v0);
                    set_word(w, in.dst[0], 1, lane, v1);
                  }
                break;
              case "ds_sub_u32"_op.hash: case "ds_rsub_u32"_op.hash: case "ds_inc_u32"_op.hash: case "ds_dec_u32"_op.hash: case "ds_sub_rtn_u32"_op.hash: case "ds_rsub_rtn_u32"_op.hash: case "ds_inc_rtn_u32"_op.hash: case "ds_dec_rtn_u32"_op.hash: case "ds_min_rtn_i32"_op.hash: case "ds_max_rtn_i32"_op.hash: case "ds_min_rtn_u32"_op.hash: case "ds_max_rtn_u32"_op.hash: case "ds_and_rtn_b32"_op.hash: case "ds_or_rtn_b32"_op.hash: case "ds_xor_rtn_b32"_op.hash: case "ds_wrxchg_rtn_b32"_op.hash:
                if (!(op == "ds_sub_u32"_op || op == "ds_rsub_u32"_op || op == "ds_inc_u32"_op || op == "ds_dec_u32"_op ||
                             op == "ds_sub_rtn_u32"_op || op == "ds_rsub_rtn_u32"_op || op == "ds_inc_rtn_u32"_op ||
                             op == "ds_dec_rtn_u32"_op || op == "ds_min_rtn_i32"_op || op == "ds_max_rtn_i32"_op ||
                             op == "ds_min_rtn_u32"_op || op == "ds_max_rtn_u32"_op || op == "ds_and_rtn_b32"_op ||
                             op == "ds_or_rtn_b32"_op || op == "ds_xor_rtn_b32"_op || op == "ds_wrxchg_rtn_b32"_op)) goto L_ladder_7;
                {
                    // The rest of LDS's 32-bit read-modify-writes; the _rtn forms hand
                    // back what was there.
                    std::string what(in.name);
                    const bool rtn = what.find("_rtn") != std::string::npos;
                    if (rtn) what.erase(what.find("_rtn"), 4);
                    uint32_t was = 0;
                    std::memcpy(&was, at(off), 4);
                    const uint32_t v = lane_src(w, in.src[1], lane);
                    const int32_t sw = static_cast<int32_t>(was), sv = static_cast<int32_t>(v);
                    uint32_t now = was;
                    if (what == "ds_sub_u32") now = was - v;
                    else if (what == "ds_rsub_u32") now = v - was;
                    else if (what == "ds_inc_u32") now = was >= v ? 0 : was + 1;
                    else if (what == "ds_dec_u32") now = was == 0 || was > v ? v : was - 1;
                    else if (what == "ds_min_i32") now = static_cast<uint32_t>(std::min(sw, sv));
                    else if (what == "ds_max_i32") now = static_cast<uint32_t>(std::max(sw, sv));
                    else if (what == "ds_min_u32") now = std::min(was, v);
                    else if (what == "ds_max_u32") now = std::max(was, v);
                    else if (what == "ds_and_b32") now = was & v;
                    else if (what == "ds_or_b32") now = was | v;
                    else if (what == "ds_xor_b32") now = was ^ v;
                    else if (what == "ds_wrxchg_b32") now = v;
                    std::memcpy(at(off), &now, 4);
                    if (rtn) write_lane(w, in.dst[0], lane, was);
                  }
                break;
              case "ds_min_i32"_op.hash: case "ds_min_u32"_op.hash: case "ds_max_u32"_op.hash: case "ds_and_b32"_op.hash: case "ds_or_b32"_op.hash: case "ds_add_rtn_u32"_op.hash:
                if (!(op == "ds_min_i32"_op || op == "ds_min_u32"_op || op == "ds_max_u32"_op || op == "ds_and_b32"_op ||
                             op == "ds_or_b32"_op || op == "ds_add_rtn_u32"_op)) goto L_ladder_7;
                {
                    uint32_t was = 0;
                    std::memcpy(&was, at(off), 4);
                    const uint32_t v = lane_src(w, in.src[1], lane);
                    const uint32_t now = op == "ds_min_i32"_op ? static_cast<uint32_t>(std::min(static_cast<int32_t>(was), static_cast<int32_t>(v)))
                                         : op == "ds_min_u32"_op ? std::min(was, v)
                                         : op == "ds_max_u32"_op ? std::max(was, v)
                                         : op == "ds_and_b32"_op ? was & v
                                         : op == "ds_or_b32"_op  ? was | v
                                                                 : was + v;
                    std::memcpy(at(off), &now, 4);
                    if (op == "ds_add_rtn_u32"_op) write_lane(w, in.dst[0], lane, was);
                  }
                break;
              case "ds_cmpst_rtn_b32"_op.hash:
                if (!(op == "ds_cmpst_rtn_b32"_op)) goto L_ladder_7;
                {
                    // The second value is stored where the first is found; either way
                    // the lane is told what was there.
                    uint32_t was = 0;
                    std::memcpy(&was, at(off), 4);
                    if (was == lane_src(w, in.src[1], lane)) {
                      const uint32_t v = lane_src(w, in.src[2], lane);
                      std::memcpy(at(off), &v, 4);
                    }
                    write_lane(w, in.dst[0], lane, was);
                  }
                break;
              case "ds_cmpst_rtn_b64"_op.hash:
                if (!(op == "ds_cmpst_rtn_b64"_op)) goto L_ladder_7;
                {
                    uint64_t was = 0;
                    std::memcpy(&was, at(off, 8), 8);
                    if (was == lane_src64(w, in.src[1], lane)) {
                      const uint64_t v = lane_src64(w, in.src[2], lane);
                      std::memcpy(at(off, 8), &v, 8);
                    }
                    write_lane64(w, in.dst[0], lane, was);
                  }
                break;
              case "ds_write_b96"_op.hash:
                if (!(op == "ds_write_b96"_op)) goto L_ladder_7;
                {
                    uint8_t* const a = at(off, 12);
                    for (uint32_t k = 0; k < 3; ++k) {
                      const uint32_t v = word(w, in.src[1], k, lane);
                      std::memcpy(a + 4 * k, &v, 4);
                    }
                  }
                break;
              case "ds_read_i16"_op.hash:
                if (!(op == "ds_read_i16"_op)) goto L_ladder_7;
                {
                    int16_t v = 0;
                    std::memcpy(&v, at(off, 2), 2);
                    write_lane(w, in.dst[0], lane, static_cast<uint32_t>(static_cast<int32_t>(v)));
                  }
                break;
              case "ds_add_u64"_op.hash: case "ds_sub_u64"_op.hash: case "ds_rsub_u64"_op.hash: case "ds_inc_u64"_op.hash: case "ds_dec_u64"_op.hash: case "ds_min_i64"_op.hash: case "ds_max_i64"_op.hash: case "ds_min_u64"_op.hash: case "ds_max_u64"_op.hash: case "ds_and_b64"_op.hash: case "ds_or_b64"_op.hash: case "ds_xor_b64"_op.hash: case "ds_add_f64"_op.hash: case "ds_min_f64"_op.hash: case "ds_max_f64"_op.hash: case "ds_add_rtn_u64"_op.hash: case "ds_sub_rtn_u64"_op.hash: case "ds_rsub_rtn_u64"_op.hash: case "ds_inc_rtn_u64"_op.hash: case "ds_dec_rtn_u64"_op.hash: case "ds_min_rtn_i64"_op.hash: case "ds_max_rtn_i64"_op.hash: case "ds_min_rtn_u64"_op.hash: case "ds_max_rtn_u64"_op.hash: case "ds_and_rtn_b64"_op.hash: case "ds_or_rtn_b64"_op.hash: case "ds_xor_rtn_b64"_op.hash: case "ds_wrxchg_rtn_b64"_op.hash: case "ds_min_rtn_f64"_op.hash: case "ds_max_rtn_f64"_op.hash: case "ds_add_rtn_f64"_op.hash:
                if (!(op == "ds_add_u64"_op ||
                             op == "ds_sub_u64"_op ||
                             op == "ds_rsub_u64"_op ||
                             op == "ds_inc_u64"_op ||
                             op == "ds_dec_u64"_op ||
                             op == "ds_min_i64"_op ||
                             op == "ds_max_i64"_op ||
                             op == "ds_min_u64"_op ||
                             op == "ds_max_u64"_op ||
                             op == "ds_and_b64"_op ||
                             op == "ds_or_b64"_op ||
                             op == "ds_xor_b64"_op ||
                             op == "ds_add_f64"_op ||
                             op == "ds_min_f64"_op ||
                             op == "ds_max_f64"_op ||
                             op == "ds_add_rtn_u64"_op ||
                             op == "ds_sub_rtn_u64"_op ||
                             op == "ds_rsub_rtn_u64"_op ||
                             op == "ds_inc_rtn_u64"_op ||
                             op == "ds_dec_rtn_u64"_op ||
                             op == "ds_min_rtn_i64"_op ||
                             op == "ds_max_rtn_i64"_op ||
                             op == "ds_min_rtn_u64"_op ||
                             op == "ds_max_rtn_u64"_op ||
                             op == "ds_and_rtn_b64"_op ||
                             op == "ds_or_rtn_b64"_op ||
                             op == "ds_xor_rtn_b64"_op ||
                             op == "ds_wrxchg_rtn_b64"_op ||
                             op == "ds_min_rtn_f64"_op ||
                             op == "ds_max_rtn_f64"_op || op == "ds_add_rtn_f64"_op)) goto L_ladder_7;
                {
                    // LDS's 64-bit read-modify-writes; the _rtn forms hand back what
                    // was there.
                    std::string what(in.name);
                    const bool rtn = what.find("_rtn") != std::string::npos;
                    if (rtn) what.erase(what.find("_rtn"), 4);
                    uint64_t was = 0;
                    std::memcpy(&was, at(off, 8), 8);
                    const uint64_t v = lane_src64(w, in.src[1], lane);
                    const int64_t sw = static_cast<int64_t>(was), sv = static_cast<int64_t>(v);
                    uint64_t now = was;
                    if (what == "ds_add_u64") now = was + v;
                    else if (what == "ds_sub_u64") now = was - v;
                    else if (what == "ds_rsub_u64") now = v - was;
                    else if (what == "ds_inc_u64") now = was >= v ? 0 : was + 1;
                    else if (what == "ds_dec_u64") now = was == 0 || was > v ? v : was - 1;
                    else if (what == "ds_min_i64") now = static_cast<uint64_t>(std::min(sw, sv));
                    else if (what == "ds_max_i64") now = static_cast<uint64_t>(std::max(sw, sv));
                    else if (what == "ds_min_u64") now = std::min(was, v);
                    else if (what == "ds_max_u64") now = std::max(was, v);
                    else if (what == "ds_and_b64") now = was & v;
                    else if (what == "ds_or_b64") now = was | v;
                    else if (what == "ds_xor_b64") now = was ^ v;
                    else if (what == "ds_wrxchg_b64") now = v;
                    else if (what == "ds_add_f64") now = as_bits(as_double(was) + as_double(v));
                    else if (what == "ds_min_f64") now = as_bits(std::fmin(as_double(was), as_double(v)));
                    else if (what == "ds_max_f64") now = as_bits(std::fmax(as_double(was), as_double(v)));
                    std::memcpy(at(off, 8), &now, 8);
                    if (rtn) write_lane64(w, in.dst[0], lane, was);
                  }
                break;
              case "ds_xor_b32"_op.hash: case "ds_max_i32"_op.hash:
                if (!(op == "ds_xor_b32"_op || op == "ds_max_i32"_op)) goto L_ladder_7;
                {
                    uint32_t before = 0;
                    std::memcpy(&before, at(static_cast<uint64_t>(in.offset)), 4);
                    const uint32_t v = lane_src(w, in.src[1], lane);
                    const uint32_t after = op == "ds_xor_b32"_op
                                               ? before ^ v
                                               : static_cast<uint32_t>(std::max(static_cast<int32_t>(before),
                                                                                static_cast<int32_t>(v)));
                    std::memcpy(at(static_cast<uint64_t>(in.offset)), &after, 4);
                  }
                break;
              case "ds_write2_b32"_op.hash:
                if (!(op == "ds_write2_b32"_op)) goto L_ladder_7;
                {
                    // Two words, each at its own offset, counted in words.
                    const uint32_t v0 = lane_src(w, in.src[1], lane), v1 = lane_src(w, in.src[2], lane);
                    std::memcpy(at(uint64_t{static_cast<uint32_t>(in.offset)} * 4), &v0, 4);
                    std::memcpy(at(uint64_t{static_cast<uint32_t>(in.offset1)} * 4), &v1, 4);
                  }
                break;
              case "ds_write2st64_b32"_op.hash: case "ds_write2_b64"_op.hash: case "ds_write2st64_b64"_op.hash:
                if (!(op == "ds_write2st64_b32"_op || op == "ds_write2_b64"_op || op == "ds_write2st64_b64"_op)) goto L_ladder_7;
                {
                    // Two values at two offsets, counted in values -- or, for the st64
                    // forms, in 64s of them.
                    const uint32_t words = in.src[1].width;
                    const uint64_t unit = 4 * words * (op == "ds_write2_b64"_op ? 1 : 64);
                    uint8_t* const a0 = at(uint64_t{static_cast<uint32_t>(in.offset)} * unit, 4 * words);
                    uint8_t* const a1 = at(uint64_t{static_cast<uint32_t>(in.offset1)} * unit, 4 * words);
                    for (uint32_t k = 0; k < words; ++k) {
                      const uint32_t v0 = word(w, in.src[1], k, lane), v1 = word(w, in.src[2], k, lane);
                      std::memcpy(a0 + 4 * k, &v0, 4);
                      std::memcpy(a1 + 4 * k, &v1, 4);
                    }
                  }
                break;
              case "ds_read2_b64"_op.hash: case "ds_read2st64_b64"_op.hash:
                if (!(op == "ds_read2_b64"_op || op == "ds_read2st64_b64"_op)) goto L_ladder_7;
                {
                    const uint64_t unit = 8 * (op == "ds_read2_b64"_op ? 1 : 64);
                    uint8_t* const a0 = at(uint64_t{static_cast<uint32_t>(in.offset)} * unit, 8);
                    uint8_t* const a1 = at(uint64_t{static_cast<uint32_t>(in.offset1)} * unit, 8);
                    uint32_t v[4];
                    std::memcpy(&v[0], a0, 8);
                    std::memcpy(&v[2], a1, 8);
                    for (uint32_t k = 0; k < 4; ++k) set_word(w, in.dst[0], k, lane, v[k]);
                  }
                break;
              case "ds_read_b96"_op.hash:
                if (!(op == "ds_read_b96"_op)) goto L_ladder_7;
                {
                    uint8_t* const a = at(off, 12);
                    for (uint32_t k = 0; k < 3; ++k) {
                      uint32_t v = 0;
                      std::memcpy(&v, a + 4 * k, 4);
                      set_word(w, in.dst[0], k, lane, v);
                    }
                  }
                break;
              case "ds_read2_b32"_op.hash:
                if (!(op == "ds_read2_b32"_op)) goto L_ladder_7;
                {
                    uint32_t v0 = 0, v1 = 0;
                    std::memcpy(&v0, at(uint64_t{static_cast<uint32_t>(in.offset)} * 4), 4);
                    std::memcpy(&v1, at(uint64_t{static_cast<uint32_t>(in.offset1)} * 4), 4);
                    set_word(w, in.dst[0], 0, lane, v0);
                    set_word(w, in.dst[0], 1, lane, v1);
                  }
                break;
              default: L_ladder_7:
                {
                        throw Error::make(Err::Unsupported, "LDS instruction ", op, " is decoded but not implemented");
                      }
                break;
            }
          }
          break;
      }
    }
    break;
}
    }
  }

  // What a load or store narrower than a register moves, and whether what it
  // loads keeps its sign: the name says so, and the three segments spell it
  // the same way.
  struct Narrow {
    uint32_t bytes = 0;
    bool sign = false;
  };
  static bool narrow(const std::string& op, Narrow* n) { return gcn::parse_narrow(op, &n->bytes, &n->sign); }
  static bool narrow(const OpName& op, Narrow* n) { return gcn::parse_narrow(op.view(), &n->bytes, &n->sign); }
  static Narrow narrow_of(const gcn::MemFacts& f) { return {f.narrow_bytes, f.narrow_sign}; }

  // Two halves, or two bfloat16s, added pairwise: each sum rounded to
  // nearest, as a single half or bfloat16 add would be.
  static uint16_t to_bf16(float f) {
    uint32_t u = as_bits(f);
    if (std::isnan(f)) return static_cast<uint16_t>((u >> 16) | 0x40);
    u += 0x7FFF + ((u >> 16) & 1);
    return static_cast<uint16_t>(u >> 16);
  }
  static uint32_t packed_add(uint32_t a, uint32_t b, bool bf16) {
    uint32_t out = 0;
    for (int k = 0; k < 2; ++k) {
      const uint16_t x = static_cast<uint16_t>(a >> (16 * k)), y = static_cast<uint16_t>(b >> (16 * k));
      uint16_t r;
      if (bf16) {
        // (The order of the two NaNs of a sum is the recorded one, which differs between the halves: see nan_order.hpp.)
        const float fx = as_float(uint32_t{x} << 16), fy = as_float(uint32_t{y} << 16);
        r = to_bf16(k ? nan_add<1>(fx, fy) : nan_add<0>(fx, fy));
      } else {
        _Float16 hx, hy;
        std::memcpy(&hx, &x, 2);
        std::memcpy(&hy, &y, 2);
        const _Float16 sum = static_cast<_Float16>(nan_add<1>(static_cast<float>(hx), static_cast<float>(hy)));
        std::memcpy(&r, &sum, 2);
      }
      out |= uint32_t{r} << (16 * k);
    }
    return out;
  }

  // The half-register forms (_d16): a byte or a short loaded into one half of
  // a register, or one half stored. A load clears the other half: with SRAM
  // ECC on, as it is on every card here, the whole register is written
  // (LLVM keeps the other half only where ECC is off). Tensile's tail loops
  // count on it, loading two halves into two registers and or-ing them. Read from the name
  // past its segment ("load_ubyte_d16_hi", "read_u16_d16", "write_b8_d16_hi").
  struct Half {
    uint32_t bytes = 2;
    bool sign = false, hi = false, store = false;
  };
  static bool half_access(std::string_view body, Half* h) {
    return gcn::parse_half(body, &h->bytes, &h->sign, &h->hi, &h->store);
  }
  static Half half_of(const gcn::MemFacts& f) {
    Half h;
    h.bytes = f.half_bytes, h.sign = f.half_sign, h.hi = f.half_hi, h.store = f.half_store;
    return h;
  }
  // What a load puts in its half: the byte widened to 16 bits, with its sign
  // where the name says so, or the short.
  static uint32_t half_load(uint64_t raw, const Half& h) {
    uint32_t v = static_cast<uint32_t>(raw) & (h.bytes == 1 ? 0xFFu : 0xFFFFu);
    if (h.bytes == 1 && h.sign) v = static_cast<uint16_t>(static_cast<int16_t>(static_cast<int8_t>(v)));
    return h.hi ? v << 16 : v;
  }
  // And what a store stores: the half it names.
  static uint32_t half_store(uint32_t v, const Half& h) { return h.hi ? v >> 16 : v; }
  // Where a 16-bit load's half goes. gfx942 and gfx90a, with SRAM ECC on,
  // write the whole register -- the other half zero, which LLVM knows (d16
  // loads do not preserve the unused bits there). RDNA, without ECC, keeps
  // the other half.
  void write_half_load(Wave& w, const Inst& in, const Operand& data, uint32_t lane, uint32_t v, const Half& h) {
    if (gcn::is_rdna(in.arch)) {
      const uint32_t mask = h.hi ? 0xFFFF0000u : 0x0000FFFFu;
      v = (word(w, data, 0, lane) & ~mask) | (v & mask);
    }
    write_lane(w, data, lane, v);
  }

  // What a narrow load puts in the register: the bytes it read, with the sign
  // carried into the rest where the name says so.
  static uint32_t widen(uint64_t raw, const Narrow& n) {
    if (!n.sign) return static_cast<uint32_t>(raw);
    return n.bytes == 1 ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(raw)))
                        : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(raw)));
  }

  // IEEE 754-2019 minimum() or maximum() of two numbers of a binary format with `ebits` exponent bits and `mbits`
  // mantissa bits, given and returned as bits: a signaling NaN comes back quieted (the first one first), then a quiet NaN
  // as it is (the first first), and -0 is less than +0.
  static uint64_t ieee_minmax(uint64_t a, uint64_t b, int ebits, int mbits, bool want_max) {
    const uint64_t qbit = 1ull << (mbits - 1), mmask = (1ull << mbits) - 1, emask = ((1ull << ebits) - 1) << mbits;
    const uint64_t sign = 1ull << (ebits + mbits);
    const auto is_nan = [&](uint64_t v) { return (v & emask) == emask && (v & mmask) != 0; };
    const auto is_snan = [&](uint64_t v) { return is_nan(v) && !(v & qbit); };
    if (is_snan(a)) return a | qbit;
    if (is_snan(b)) return b | qbit;
    if (is_nan(a)) return a;
    if (is_nan(b)) return b;
    const auto key = [&](uint64_t v) { return (v & sign) ? -static_cast<int64_t>(v & ~sign) : static_cast<int64_t>(v); };
    const int64_t ka = key(a), kb = key(b);
    if (ka == kb) {   // equal, or zeros of both signs
      if (!((a ^ b) & sign)) return a;
      return want_max ? ((a & sign) ? b : a) : ((a & sign) ? a : b);
    }
    return ((ka < kb) == !want_max) ? a : b;
  }
  // The sine or cosine of an angle in turns, over the full range of a float (CDNA5 ISA, V_SIN_F32: "full range input is
  // supported"; -MaxFloat gives 0 for the sine and 1 for the cosine): only the fraction of a turn matters, which is exact
  // in double, so the argument to the library never grows large. An infinity gives the NaN the document shows, 0xffc00000.
  static float turns_trig(double turns, bool want_sin) {
    if (std::isinf(turns)) return as_float(0xFFC00000u);
    if (std::isnan(turns)) return static_cast<float>(turns);
    const double frac = turns == 0 ? turns : turns - std::trunc(turns);
    const double radians = frac * 6.283185307179586476925286766559;
    return static_cast<float>(want_sin ? std::sin(radians) : std::cos(radians));
  }
  // minimumNumber() and maximumNumber(): a number beats a NaN, and -0 is less than +0 (which C's fmin and fmax leave open).
  static double num_min(double p, double q) {
    if (std::isnan(p)) return std::isnan(q) ? p : q;
    if (std::isnan(q)) return p;
    if (p == 0 && q == 0) return std::signbit(p) ? p : q;
    return p < q ? p : q;
  }
  static double num_max(double p, double q) {
    if (std::isnan(p)) return std::isnan(q) ? p : q;
    if (std::isnan(q)) return p;
    if (p == 0 && q == 0) return std::signbit(p) ? q : p;
    return p > q ? p : q;
  }
  // The minimum and maximum a float instruction gives: gfx1250's are the "_num" ones, which take a number over a NaN and
  // put -0 below +0 (CDNA5 ISA, V_MIN_NUM_F32: "-0<+0 is TRUE"); the older ones are C's fmin and fmax.
  // (Two NaNs give the first, quieted.)
  template <typename T>
  static T quieted(T x) {
    if constexpr (sizeof(T) == 4) return std::bit_cast<T>(std::bit_cast<uint32_t>(x) | 0x400000u);
    else return std::bit_cast<T>(std::bit_cast<uint64_t>(x) | (1ull << 51));
  }
  // gfx942's and gfx950's (CDNA3 and CDNA4 guides, V_MIN_F32 and V_MAX_F32): with MODE.IEEE (bit 9) a signaling NaN operand gives that NaN
  // quieted (the first operand first); otherwise a NaN operand gives the other; -0 is below +0; and the rest is the comparison.
  static bool is_guide_arch(const Inst& in) { return in.arch == gcn::Target::Gfx942 || in.arch == gcn::Target::Gfx950; }
  // Who takes that rule: gfx942 and gfx950, gfx90a (the CDNA2 guide's V_MIN_F32 and V_MAX_F32 are the same pseudocode) and gfx1030 (an RX
  // 6800: v_pk_max_f16 of -0 and +0 is +0, and of a signaling NaN with IEEE mode on a NaN, then held to 0 by the clamp). gfx1100 (RDNA3): inferred, from gfx1030's (no
  // RDNA3 card of ours; the machine-readable RDNA3 ISA words V_MAX_F32 as RDNA2's); gfx12 (RDNA4, CDNA5): the "_num" instructions, hw_min and hw_max.
  static bool ieee_minmax(const Inst& in) { return is_guide_arch(in) || in.arch == gcn::Target::Gfx90a || in.arch == gcn::Target::Gfx1030 || in.arch == gcn::Target::Gfx1100; }
  template <typename T>
  static T gfx9_minmax(T x, T y, bool is_min, bool ieee) {
    const auto signaling = [](T v) {
      if constexpr (sizeof(T) == 4) return std::isnan(v) && !(std::bit_cast<uint32_t>(v) & 0x400000u);
      else return std::isnan(v) && !(std::bit_cast<uint64_t>(v) & (1ull << 51));
    };
    if (ieee && signaling(x)) return quieted(x);
    if (ieee && signaling(y)) return quieted(y);
    if (std::isnan(x)) return y;
    if (std::isnan(y)) return x;
    if (x == 0 && y == 0 && std::signbit(x) != std::signbit(y)) return is_min == std::signbit(x) ? x : y;
    return is_min ? (x < y ? x : y) : (ieee ? (x >= y ? x : y) : (x > y ? x : y));
  }
  // The same over half-precision bit patterns (a half's signaling NaN has bit 9 of the mantissa clear).
  static uint16_t gfx9_minmax_half(uint16_t a, uint16_t b, bool is_min, bool ieee) { return packed::minmax_half_bits(a, b, is_min, ieee); }
  // A denormal operand of the guides' minimum and maximum is read as a zero of its sign where MODE flushes input denormals (bit 4 for a
  // float, 6 for a double): the result is an operand, which the host's DAZ does not touch (an RX 6800: max(2^-149, -1) is 0 then).
  template <typename T>
  static T minmax_in(uint32_t mode, T v) {   // (by the bits: under the host's DAZ a denormal compares and classifies as zero)
    if ((mode >> (sizeof(T) == 4 ? 4 : 6)) & 1) return v;
    if constexpr (sizeof(T) == 4) {
      const uint32_t b = std::bit_cast<uint32_t>(v);
      return (b & 0x7F800000u) || !(b & 0x7FFFFFu) ? v : std::bit_cast<T>(b & 0x80000000u);
    } else {
      const uint64_t b = std::bit_cast<uint64_t>(v);
      return (b & 0x7FF0000000000000ull) || !(b & 0xFFFFFFFFFFFFFull) ? v : std::bit_cast<T>(b & (1ull << 63));
    }
  }
  template <typename T>
  static T hw_min(const Inst& in, uint32_t mode, T x, T y) {
    if (ieee_minmax(in)) return gfx9_minmax(minmax_in(mode, x), minmax_in(mode, y), true, (mode >> 9) & 1);
    if (!gcn::is_gfx12(in.arch)) return nan_fmin<0>(x, y);
    return std::isnan(x) && std::isnan(y) ? quieted(x) : static_cast<T>(num_min(x, y));
  }
  template <typename T>
  static T hw_max(const Inst& in, uint32_t mode, T x, T y) {
    if (ieee_minmax(in)) return gfx9_minmax(minmax_in(mode, x), minmax_in(mode, y), false, (mode >> 9) & 1);
    if (!gcn::is_gfx12(in.arch)) return nan_fmax<0>(x, y);
    return std::isnan(x) && std::isnan(y) ? quieted(x) : static_cast<T>(num_max(x, y));
  }
  // The vector minimum and maximum instructions RDNA4 shares with gfx1250 (the machine-readable RDNA4 and CDNA5 ISAs describe each in the same words:
  // V_MAX_NUM_F32 "IEEE maximumNumber()", V_MAXIMUM_F32 "IEEE maximum()"): the three-operand "_num" forms, the median, and the IEEE minimum and
  // maximum. cdna5_alu runs them; the two-operand "_num" forms are hw_min and hw_max's.
  static bool rdna4_ieee_family(const std::string& name) {
    const auto has = [&](const char* part) { return name.find(part) != std::string::npos; };
    if (name.rfind("v_", 0) != 0) return false;
    return has("imum") || ((has("min3_num") || has("max3_num") || has("minmax_num") || has("maxmin_num") || has("med3_num")));
  }
  // The "_num" family on three values (minimumNumber and maximumNumber: a number beats a NaN), and the median.
  static double num3(const std::string_view kind, double x, double y, double z) {
    if (kind == "min3") return num_min(num_min(x, y), z);
    if (kind == "max3") return num_max(num_max(x, y), z);
    if (kind == "minmax") return num_max(num_min(x, y), z);
    if (kind == "maxmin") return num_min(num_max(x, y), z);
    // med3
    if (std::isnan(x) || std::isnan(y) || std::isnan(z)) return num_min(num_min(x, y), z);
    const double mx = num_max(num_max(x, y), z);
    return mx == x ? num_max(y, z) : mx == y ? num_max(x, z) : num_max(x, y);
  }
  // A float in [-1, 1] (or [0, 1]) as the 16-bit normalized integer the conversions to _norm give: clamped, scaled,
  // rounded to nearest even; a NaN is zero.
  static int32_t norm16(double x, bool is_signed) {
    if (std::isnan(x)) return 0;
    const double lo = is_signed ? -1.0 : 0.0;
    x = std::fmin(1.0, std::fmax(lo, x));
    return static_cast<int32_t>(std::nearbyint(x * (is_signed ? 32767.0 : 65535.0)));
  }

  // The EXEC-writing scalar instructions not spelled out one by one in scalar_alu: s_{nand,nor,xnor}_saveexec_b{32,64},
  // s_{and_not0,or_not0,or_not1}_saveexec_b64 and s_{and_not0,and_not1}_wrexec_b{32,64}.
  static bool exec_logic_op(std::string_view n) {
    const bool w32 = n.ends_with("_b32"), w64 = n.ends_with("_b64");
    if (!w32 && !w64) return false;
    for (const char* k : {"s_nand_saveexec_b", "s_nor_saveexec_b", "s_xnor_saveexec_b", "s_and_not0_wrexec_b", "s_and_not1_wrexec_b"})
      if (n.rfind(k, 0) == 0) return true;
    for (const char* k : {"s_and_not0_saveexec_b", "s_or_not0_saveexec_b", "s_or_not1_saveexec_b"})
      if (n.rfind(k, 0) == 0 && w64) return true;
    return false;
  }
  // A flat address says for itself which memory it means: the shared
  // aperture is LDS, the private one the work-item's own memory, and
  // everything else is the device's. Most flat accesses reach only the
  // device's, and those are global accesses by another name.
  // Returns whether any lane's address was in LDS.
  // How many bytes a global or flat access moves per lane, for SCALE_OFFSET.
  static uint32_t access_bytes(const Inst& in, const gcn::MemFacts& f) {
    if (f.narrow_bytes) return f.narrow_bytes;
    if (f.half_bytes) return f.half_bytes;
    if ((f.load_dword || f.load_monitor) && !in.dst.empty()) return 4 * in.dst[0].width;
    if (f.store_dword && in.src.size() > 1) return 4 * in.src[1].width;
    if (f.atomic_bytes) return f.atomic_bytes;
    return 4;
  }
  // A lane's address in a flat access: a 64-bit one in a register pair, or -- gfx1250 -- a scalar pair's with a 32-bit
  // offset register added (scaled, where SCALE_OFFSET asks).
  uint64_t flat_address(Wave& w, const Inst& in, uint32_t lane, uint32_t bytes) {
    const uint64_t base = in.has_saddr ? scalar_field(w, in.saddr, true) + scaled_offset(in, lane_src(w, in.src[0], lane), bytes)
                                       : lane_src64(w, in.src[0], lane);
    return base + static_cast<uint64_t>(static_cast<int64_t>(in.offset));
  }

  bool flat_access(Wave& w, const Inst& in, Group& g) {
    const auto in_lds = [](uint64_t a) { return a >= kSharedBase && a < kSharedBase + kSharedSize; };
    gcn::MemFacts mem_scratch;
    const gcn::MemFacts& mf = gcn::mem_facts(in, mem_scratch);
    const uint32_t bytes_per_lane = access_bytes(in, mf);
    bool lds = false, priv = false;
    if (w.exec) {
      // Which aperture each lane's address is in, for the instruction as a whole: flat_address and private_flat for every
      // lane, with what does not change between lanes (the scalar base, the immediate offset, the target) worked out once
      // and a plain vector register read straight out of the file, as lane_src does.
      const Operand& a0 = in.src[0];
      const bool direct = a0.kind == OperandKind::Vgpr && a0.sel == 6 && !dpp_operand;
      const uint64_t sbase = in.has_saddr ? scalar_field(w, in.saddr, true) : 0;
      const uint64_t imm = static_cast<uint64_t>(static_cast<int64_t>(in.offset));
      const bool g1250 = d.object && d.object->gfx1250();
      for (uint64_t live = w.exec; live; live &= live - 1) {
        const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(live));
        const uint64_t addr = (in.has_saddr ? sbase + scaled_offset(in, direct ? w.vgpr[a0.index][lane] : lane_src(w, a0, lane), bytes_per_lane)
                               : direct    ? (w.vgpr[a0.index][lane] | static_cast<uint64_t>(w.vgpr[a0.index + 1][lane]) << 32)
                                           : lane_src64(w, a0, lane)) + imm;
        lds = lds || addr - kSharedBase < kSharedSize;
        priv = priv || (g1250 && (addr >> 58) == 1) || addr - kPrivateBase < kPrivateSize;
      }
    }
    if (!lds && !priv) {
      global_access(w, in);
      return false;
    }
    // Otherwise lane by lane, each to its own memory: loads and stores, of a
    // byte or a half or whole registers.
    // An atomic, lane by lane: in LDS or private memory, which only this
    // work-group reaches, done in place; in the device's, as a global one.
    if (mf.atomic_bytes) {
      const AtomicOp a = atomic_of(mf);
      const LoneRmw lone(*this, true);
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        if (!(w.exec >> lane & 1)) continue;
        const uint64_t addr = flat_address(w, in, lane, bytes_per_lane);
        uint64_t v = 0, expected = 0, before = 0;
        atomic_data(w, in, a, lane, &v, &expected);
        uint8_t* host = nullptr;
        uint64_t where_in_private = 0;
        if (in_lds(addr)) {
          const uint64_t where = addr - kSharedBase;
          if (where + a.bytes > g.lds.size())
            throw Error::make(Err::InvalidValue, "a flat atomic reaches LDS at ", where, ", past the ", g.lds.size(),
                              " bytes the kernel reserved");
          host = &g.lds[where];
        } else if (uint32_t owner; private_flat(lane, addr, &owner, &where_in_private)) {
          host = scratch_at(g, w, owner, where_in_private, a.bytes);
        }
        if (host) {
          std::memcpy(&before, host, a.bytes);
          const uint64_t after = atomic_result(a, before, v, expected);
          std::memcpy(host, &after, a.bytes);
        } else {
          before = atomic_rmw(addr, a, v, expected);
        }
        if (!in.dst.empty()) {
          if (a.bytes == 8) write_lane64(w, in.dst[0], lane, before);
          else write_lane(w, in.dst[0], lane, static_cast<uint32_t>(before));
        }
      }
      return lds;
    }
    const Narrow n = narrow_of(mf);
    // The half-register forms (flat_store_short_d16_hi, flat_load_ubyte_d16_hi, ...) too: one byte or short of one half
    // of a register, as global_access does for the device's memory.
    const Half h = half_of(mf);
    const bool part = mf.narrow_bytes != 0, half = mf.half_bytes != 0, storing = mf.body_store;
    if (!part && !half && !mf.load_dword && !mf.store_dword)
      throw Error::make(Err::Unsupported, in.name, " reaching LDS or private memory is not implemented");
    const uint32_t words = part || half ? 0 : storing ? in.src[1].width : in.dst[0].width;
    const uint32_t bytes = half ? h.bytes : part ? n.bytes : 4 * words;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      const uint64_t addr = flat_address(w, in, lane, bytes_per_lane);
      uint8_t* host = nullptr;   // where LDS or private memory keeps it; null for the device's
      uint64_t where_in_private = 0;
      if (in_lds(addr)) {
        const uint64_t where = addr - kSharedBase;
        if (where + bytes > g.lds.size())
          throw Error::make(Err::InvalidValue, "a flat access reaches LDS at ", where, ", past the ", g.lds.size(),
                            " bytes the kernel reserved");
        host = &g.lds[where];
      } else if (uint32_t owner; private_flat(lane, addr, &owner, &where_in_private)) {
        host = scratch_at(g, w, owner, where_in_private, bytes);
      }
      if (half && storing) {
        const uint32_t v = half_store(lane_src(w, in.src[1], lane), h);
        if (host) std::memcpy(host, &v, h.bytes);
        else store(addr, h.bytes, v);
      } else if (half) {
        uint64_t raw = 0;
        if (host) std::memcpy(&raw, host, h.bytes);
        else raw = load(addr, h.bytes);
        write_half_load(w, in, in.dst[0], lane, half_load(raw, h), h);
      } else if (part && storing) {
        const uint32_t v = lane_src(w, in.src[1], lane);
        if (host) std::memcpy(host, &v, n.bytes);
        else store(addr, n.bytes, v);
      } else if (part) {
        uint64_t raw = 0;
        if (host) std::memcpy(&raw, host, n.bytes);
        else raw = load(addr, n.bytes);
        write_lane(w, in.dst[0], lane, widen(raw, n));
      } else {
        for (uint32_t k = 0; k < words; ++k) {
          if (storing) {
            const uint32_t v = word(w, in.src[1], k, lane);
            if (host) std::memcpy(host + 4 * k, &v, 4);
            else store(addr + 4 * k, 4, v);
          } else {
            uint32_t v = 0;
            if (host) std::memcpy(&v, host + 4 * k, 4);
            else v = static_cast<uint32_t>(load(addr + 4 * k, 4));
            set_word(w, in.dst[0], k, lane, v);
          }
        }
      }
    }
    return lds;
  }

  // scratch_load_lds_{dword,ubyte,sbyte,ushort,sshort}: a load from the work-item's private memory into LDS, laid out as the global
  // forms' (see global_load_lds; CDNA3 and CDNA4 ISA 10.3 give the LDS address for "instructions which return data to LDS").
  void scratch_load_lds(Wave& w, const Inst& in, Group& g) {
    Narrow part;
    const bool narrow_load = narrow(in.name, &part);
    const uint64_t m0 = w.m0 & 0x3FFFCu;   // M0[17:2] * 4
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      const uint64_t offset = (in.has_vaddr ? lane_src(w, in.src[0], lane) : 0) +
                              (in.has_saddr ? scalar_field(w, in.saddr, false) : 0) + static_cast<uint64_t>(in.offset);
      const uint32_t nbytes = narrow_load ? part.bytes : 4;
      uint64_t raw = 0;
      std::memcpy(&raw, scratch_at(g, w, lane, offset, nbytes), nbytes);
      const uint64_t at = m0 + static_cast<uint64_t>(in.offset) + uint64_t{lane} * 4;
      if (at > g.lds.size() || 4 > g.lds.size() - at)
        throw Error::make(Err::InvalidValue, in.name, " writes LDS at ", at, ", past the ", g.lds.size(),
                          " bytes the work-group has");
      const uint32_t v = narrow_load ? widen(raw, part) : static_cast<uint32_t>(raw);
      std::memcpy(&g.lds[at], &v, 4);
    }
  }

  // A work-item's private memory, which a kernel spills into.
  void scratch_access(Wave& w, const Inst& in, Group& g) {
    const OpName op(in);
    gcn::MemFacts mem_scratch;
    const gcn::MemFacts& mf = gcn::mem_facts(in, mem_scratch);
    if (in.name.rfind("scratch_load_lds_", 0) == 0) return scratch_load_lds(w, in, g);
    const uint32_t words = mf.scratch_store ? in.src[1].width : in.dst[0].width;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      // An offset in a register, one in a scalar register, and the
      // instruction's own, as many of them as it has.
      uint64_t offset = (in.has_vaddr ? scaled_offset(in, lane_src(w, in.src[0], lane), 4 * words) : 0) +
                        (in.has_saddr ? scalar_field(w, in.saddr, false) : 0) + static_cast<uint64_t>(in.offset);
      // gfx1250's scratch with both a VGPR and an SGPR offset (SVS) adds signed numbers: "SGPR_offset(I32) +
      // VGPR_offset(I32) * ScaleFactor + IOFFSET(I24)" (CDNA5 ISA). The compiler gives each lane a negative VGPR offset
      // and a positive SGPR one that cancel it; zero-extending the register would add 2^32.
      if (in.arch == gcn::Target::Gfx1250 && in.has_vaddr && in.has_saddr) {
        const int64_t v = in.scale_offset ? static_cast<int64_t>(static_cast<int32_t>(lane_src(w, in.src[0], lane))) * (4 * words)
                                          : static_cast<int32_t>(lane_src(w, in.src[0], lane));
        offset = static_cast<uint64_t>(v + static_cast<int32_t>(scalar_field(w, in.saddr, false)) + in.offset);
      }
      // The work-item's offset is a 32-bit quantity: a stack pointer kept in an SGPR that is negative (below the frame's base) with an
      // instruction offset that brings it back (`scratch_store_dwordx4 off, v[0:3], s0 offset:32` with s0 = -32) gives offset 0, not
      // 2^32 (issue #578). The ISA sums "sgpr_offset + inst.offset" (CDNA3 ISA 10.5; the field widths are 32 bits and a signed 13), and
      // gfx1250's SVS form above is already summed as signed 32-bit numbers. Assumed, not stated: that the sum wraps at 32 bits where
      // the ISA text is silent. A sum that stays out of the work-item's scratch is still refused by scratch_at.
      // Only a sum that wraps into the work-item's scratch is changed: one that does not is refused with the 64-bit number it always was.
      if (in.arch != gcn::Target::Gfx1250 && (offset >> 32) && static_cast<uint32_t>(offset) < g.scratch_per_lane) offset = static_cast<uint32_t>(offset);
      // A narrow access moves one byte or two; every other one moves whole
      // registers.
      const Narrow n = narrow_of(mf);
      const bool part = mf.narrow_bytes != 0;
      uint8_t* at = scratch_at(g, w, lane, offset, part ? n.bytes : 4 * words);
      // A byte or a half first: its name begins the same way a whole
      // register's does, so asking about the width has to come first.
      if (part && mf.scratch_store) {
        const uint32_t v = lane_src(w, in.src[1], lane);
        std::memcpy(at, &v, n.bytes);
      } else if (part) {
        uint64_t raw = 0;
        std::memcpy(&raw, at, n.bytes);
        write_lane(w, in.dst[0], lane, widen(raw, n));
      } else if (mf.scratch_store) {
        for (uint32_t k = 0; k < words; ++k) {
          const uint32_t v = word(w, in.src[1], k, lane);
          std::memcpy(at + 4 * k, &v, 4);
        }
      } else if (mf.scratch_load) {
        for (uint32_t k = 0; k < words; ++k) {
          uint32_t v = 0;
          std::memcpy(&v, at + 4 * k, 4);
          set_word(w, in.dst[0], k, lane, v);
        }
      } else {
        throw Error::make(Err::Unsupported, "scratch instruction ", op, " is decoded but not implemented");
      }
    }
  }

  // A load or a store through the private segment buffer (gfx90a's
  // scratch). The address the card forms is swizzled: from the resource and
  // the scalar offset, dword d of lane l's run is at d * 256 + l * 4 (index
  // stride 64, 4-byte elements, the lane's id added). Unswizzling that byte
  // address gives the work-item and its offset in its own private memory --
  // so a scalar offset that is a stack pointer scaled by the wave's size, as
  // LLVM keeps it, moves every lane's frame alike.
  void scratch_buffer_access(Wave& w, const Inst& in, Group& g, const Operand& data, const Operand& vaddr,
                             const Operand& soff) {
    // (An MTBUF instruction's name is one character longer past "buffer_" than an MUBUF's: the executor took the text from the 8th character,
    // read "_store_format_xyzw", and found neither a store nor a load, so a tbuffer instruction through the private segment buffer is refused.
    // Kept as it was: the decoded facts of the name would run it as the store it is.)
    if (in.enc == gcn::Enc::Mtbuf)
      throw Error::make(Err::Unsupported, in.name, " through the private segment buffer, which this does not model");
    gcn::MemFacts mem_scratch;
    const gcn::MemFacts& mf = gcn::mem_facts(in, mem_scratch);
    const bool store_op = mf.body_store;
    const Narrow n = narrow_of(mf);
    const bool part = mf.narrow_bytes != 0;
    const Half h = half_of(mf);
    const bool half = mf.half_bytes != 0;
    if (!store_op && !part && !half && !mf.load_dword)
      throw Error::make(Err::Unsupported, in.name, " through the private segment buffer, which this does not model");
    const uint64_t soffset = static_cast<uint32_t>(scalar(w, soff));
    const uint32_t words = half || part ? 1 : data.width;
    // One dword of every lane, in bytes: the index stride is the wave's size, 64 lanes or a wave32 kernel's 32. LLVM keeps the stack
    // pointer scaled by that size and makes a flat pointer to a stack object from it (`v_lshrrev_b32 v, 5, s33` in a wave32 kernel,
    // 6 in a wave64 one, added to src_private_base), so the offset unswizzled here has to be the offset that pointer names: with 64
    // for a wave32 kernel a slot written through this buffer was at half its offset, and a load through the flat pointer read
    // another slot (an RX 6800 kernel built -O0, which keeps its locals on the stack and reaches them both ways).
    const uint64_t row = (d.kernel && d.kernel->wave32 ? 32u : kLanes) * 4;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      const uint64_t offset = uint64_t{in.offen ? word(w, vaddr, 0, lane) : 0} + static_cast<uint32_t>(in.offset);
      const auto place = [&](uint64_t off, uint32_t bytes) -> uint8_t* {
        const uint64_t at = soffset + (off / 4) * row + lane * 4 + off % 4;
        const uint32_t who = static_cast<uint32_t>(at % row / 4);
        return scratch_at(g, w, who, at / row * 4 + at % 4, bytes);
      };
      for (uint32_t k = 0; k < words; ++k) {
        const uint32_t bytes = half ? h.bytes : part ? n.bytes : 4;
        uint8_t* p = place(offset + 4 * k, bytes);
        if (store_op) {
          const uint32_t v = half ? static_cast<uint32_t>(half_store(lane_src(w, data, lane), h))
                                  : word(w, data, k, lane);
          std::memcpy(p, &v, bytes);
        } else {
          uint32_t v = 0;
          std::memcpy(&v, p, bytes);
          if (half) write_half_load(w, in, data, lane, half_load(v, h), h);
          else if (part) write_lane(w, data, lane, widen(v, n));
          else set_word(w, data, k, lane, v);
        }
      }
    }
  }

  // ---- RDNA's image instructions --------------------------------------------------
  //
  // An image resource (T#, eight scalar registers) says where the texels are,
  // how they are laid out and what format they have; a sampler (S#, four)
  // says how a sample filters them and what a coordinate past an edge does
  // (vgpu/amd_image.hpp). Loads, stores and atomics take whole texel
  // coordinates; samples and gathers take them normalized to 0..1 (or in
  // texels, where the instruction or the sampler says unnormalized) and
  // filter, choosing the level by the LOD the instruction gives or works out.

  // One texel's four results, the resource's DST_SEL applied; `border`
  // where the coordinate fell outside and the sampler said to use its color.
  void fetch_texel(const image::Image& img, uint32_t level, int64_t x, int64_t y, int64_t z, uint32_t out[4]) {
    uint8_t bytes[16] = {};
    const uint32_t n = image::texel_bytes(img.format);
    const uint64_t addr = img.base + image::texel_offset(img, level, static_cast<uint32_t>(x), static_cast<uint32_t>(y),
                                                        static_cast<uint32_t>(z));
    at(addr).read(addr, bytes, n);
    uint32_t raw[4];
    image::read_texel(img.format, bytes, raw);
    const bool ints = image::integer(img.format);
    for (int k = 0; k < 4; ++k) {
      switch (img.sel[k]) {
        case image::Sel::Zero: out[k] = 0; break;
        case image::Sel::One: out[k] = ints ? 1 : as_bits(1.0f); break;
        case image::Sel::X: out[k] = raw[0]; break;
        case image::Sel::Y: out[k] = raw[1]; break;
        case image::Sel::Z: out[k] = raw[2]; break;
        default: out[k] = raw[3]; break;
      }
    }
  }
  // Where an index along an axis of `n` texels lands, the sampler's mode for
  // that axis applied; false where it is the border.
  static bool wrap_index(image::Clamp mode, int64_t n, int64_t* i) {
    int64_t v = *i;
    switch (mode) {
      case image::Clamp::Wrap: v = ((v % n) + n) % n; break;
      case image::Clamp::Mirror: {
        const int64_t p = ((v % (2 * n)) + 2 * n) % (2 * n);
        v = p < n ? p : 2 * n - 1 - p;
        break;
      }
      case image::Clamp::ClampLastTexel: v = std::clamp<int64_t>(v, 0, n - 1); break;
      case image::Clamp::MirrorOnceLastTexel: v = std::clamp<int64_t>(v < 0 ? -v - 1 : v, 0, n - 1); break;
      case image::Clamp::ClampHalfBorder:
      case image::Clamp::ClampBorder:
        if (v < 0 || v >= n) return false;
        break;
      default:   // the mirror-once modes to the border
        v = v < 0 ? -v - 1 : v;
        if (v >= n) return false;
        break;
    }
    *i = v;
    return true;
  }
  void border_color(const image::Image& img, const image::Sampler& smp, uint32_t out[4]) {
    const bool ints = image::integer(img.format);
    const uint32_t one = ints ? 1 : as_bits(1.0f);
    out[0] = out[1] = out[2] = smp.border == 2 ? one : 0;
    out[3] = smp.border == 0 ? 0 : one;
  }
  // A texel through the sampler: its index along each axis wrapped, or the
  // border color.
  void sampled_texel(const image::Image& img, const image::Sampler& smp, uint32_t level, int64_t x, int64_t y,
                     int64_t z, uint32_t dims, uint32_t out[4]) {
    const int64_t n[3] = {image::level_width(img, level), image::level_height(img, level),
                          image::level_depth(img, level)};
    int64_t c[3] = {x, y, z};
    for (uint32_t k = 0; k < dims; ++k)
      if (!wrap_index(smp.clamp[k], n[k], &c[k])) return border_color(img, smp, out);
    fetch_texel(img, level, c[0], c[1], c[2], out);
  }
  // A sample at one level: `u`, `v`, `r` in texels (a coordinate a dimension
  // does not have is 0), `slice` the array layer. Point sampling reads the
  // texel the point is in; bilinear the two, four or eight around it,
  // weighted by how near each is.
  void sample_level(const image::Image& img, const image::Sampler& smp, uint32_t level, double u, double v, double r,
                    int64_t slice, uint32_t dims, bool linear, uint32_t out[4]) {
    const bool ints = image::integer(img.format);
    if (!linear || ints) {
      const int64_t x = static_cast<int64_t>(std::floor(u)), y = dims > 1 ? static_cast<int64_t>(std::floor(v)) : 0;
      const int64_t z = dims > 2 ? static_cast<int64_t>(std::floor(r)) : slice;
      return sampled_texel(img, smp, level, x, y, z, dims, out);
    }
    const double fu = u - 0.5, fv = v - 0.5, fr = r - 0.5;
    const int64_t x0 = static_cast<int64_t>(std::floor(fu)), y0 = static_cast<int64_t>(std::floor(fv)),
                  z0 = static_cast<int64_t>(std::floor(fr));
    const double a = fu - x0, b = fv - y0, c = fr - z0;
    double acc[4] = {0, 0, 0, 0};
    for (uint32_t corner = 0; corner < (1u << dims); ++corner) {
      const uint32_t dx = corner & 1, dy = (corner >> 1) & 1, dz = (corner >> 2) & 1;
      double weight = dx ? a : 1 - a;
      if (dims > 1) weight *= dy ? b : 1 - b;
      if (dims > 2) weight *= dz ? c : 1 - c;
      if (weight == 0) continue;
      uint32_t t[4];
      sampled_texel(img, smp, level, x0 + dx, dims > 1 ? y0 + dy : 0, dims > 2 ? z0 + dz : slice, dims, t);
      for (int k = 0; k < 4; ++k) acc[k] += weight * as_float(t[k]);
    }
    for (int k = 0; k < 4; ++k) out[k] = as_bits(static_cast<float>(acc[k]));
  }

  static image::Gen image_gen(gcn::Target t) {
    return t == gcn::Target::Gfx90a ? image::Gen::Gfx9
           : t == gcn::Target::Gfx1030 ? image::Gen::Gfx10
           : t == gcn::Target::Gfx1100 ? image::Gen::Gfx11 : image::Gen::Gfx12;
  }

  void image_access(Wave& w, const Inst& in) {
    if (!w.exec) return;
    const std::string& name = in.name;
    const bool gather = name.find("gather4") != std::string::npos;
    const bool sample = gather || name.find("sample") != std::string::npos || name == "image_get_lod";
    const bool store = name.rfind("image_store", 0) == 0;
    const bool atomic = name.rfind("image_atomic", 0) == 0;
    const LoneRmw lone(*this, atomic);
    const bool resinfo = name == "image_get_resinfo";
    // gfx90a (MI200): no DIM field -- the T#'s TYPE and the DA bit say the
    // shape and whether an array index is passed -- and the address
    // registers are a run from VADDR, as many as that shape needs.
    const bool g9 = in.arch == gcn::Target::Gfx90a;
    if (g9) {
      if (name.find("_pck") != std::string::npos)
        throw Error::make(Err::Unsupported, name, " is decoded but not implemented: the MI200 guide says the format in the "
                          "resource is ignored and 8- and 16-bit components are ", name.find("_sgn") != std::string::npos
                          ? "sign" : "zero", "-extended, but not what a DMASK past the texel's channels returns, or "
                          "whether DST_SEL applies");
      if (in.lwe)
        throw Error::make(Err::Unsupported, name, " with LWE is decoded but not implemented: the MI200 guide says a fetch "
                          "'may return LOD_CLAMPED=1' and not in which register");
    }
    const size_t naddr = in.src.size() - (sample ? 3 : 2);
    const Operand& rsrc = in.src[1 + naddr];
    uint32_t t[8] = {};
    for (uint32_t k = 0; k < rsrc.width && k < 8; ++k) t[k] = w.sgpr[rsrc.index + k];
    const image::Image img = image::decode_image(t, image_gen(in.arch));
    image::Sampler smp;
    if (sample) {
      const Operand& so = in.src[2 + naddr];
      uint32_t sw[4];
      for (uint32_t k = 0; k < 4; ++k) sw[k] = w.sgpr[so.index + k];
      smp = image::decode_sampler(sw, image_gen(in.arch));
    }
    if (!resinfo && image::texel_bytes(img.format) == 0)
      throw Error::make(Err::Unsupported, name, " of an image whose format this does not read (data format ",
                        static_cast<int>(img.format.data), ")");
    static const uint32_t kCoords[8] = {1, 2, 3, 3, 2, 3, 3, 4};
    static const uint32_t kSpatial[8] = {1, 2, 3, 2, 1, 2, 2, 2};   // coordinates that are positions, not layers
    uint32_t dim = in.dim & 7;
    if (g9) {
      // The shape is the T#'s TYPE (MI200 guide, Table 41): 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array.
      // An array index is in the address only where DA says the kernel passes one: "when DA is zero, the hardware does
      // not send an array index to the texture cache. If the texture map was indexed, the hardware supplies an
      // index value of zero. Indices sent for non-indexed texture maps are ignored" (Section 9.4.2) -- so DA on a
      // resource that is no array still takes a register, which is ignored.
      const uint32_t type = static_cast<uint32_t>(img.type);
      if (type < 8 || type > 13)
        throw Error::make(Err::Unsupported, name, " of a resource of type ", type,
                          " (a buffer or a multisampled image), which this does not model");
      const bool array = type == 12 || type == 13;
      switch (type) {
        case 8: dim = in.da ? 4 : 0; break;
        case 9: dim = in.da ? 5 : 1; break;
        case 10: dim = 2; break;
        case 11: dim = 3; break;
        default: dim = in.da ? (type == 12 ? 4u : 5u) : (type == 12 ? 0u : 1u); break;
      }
      (void)array;
    }
    // A load, store or atomic takes a cube's face as a layer (x, y, face), as
    // the hardware addresses it; sampling a cube, which picks the face from
    // a direction, is not modelled (ROCm's HIP makes no cube arrays).
    if ((dim == 3 && (sample || resinfo)) || dim >= 6)
      throw Error::make(Err::Unsupported, name, " of a cube or multisampled image, which this does not model");
    const uint32_t coords = kCoords[dim], spatial = kSpatial[dim];
    const bool layered = dim == 4 || dim == 5;
    const auto has = [&](const char* part) {
      const std::string p(part);
      for (size_t at = name.find(p); at != std::string::npos; at = name.find(p, at + 1)) {
        const size_t end = at + p.size();
        if (end == name.size() || name[end] == '_') return true;
      }
      return false;
    };
    // What the name says, worked out once rather than per lane.
    const bool has_o = has("_o"), has_b = has("_b"), has_c = has("_c"), has_d = has("_d"), has_l = has("_l"),
               has_lz = has("_lz"), has_mip = has("_mip"), has_cl = has("_cl"), has_g16 = has("_g16");
    // Every lane's address words, flattened across the address registers.
    struct Lane {
      uint32_t word[16] = {};
      uint32_t n = 0;
    };
    std::array<Lane, kLanes> lanes{};
    // (gfx90a: the registers from VADDR that the shape and the _mip form call for.)
    Operand g9_addr;
    if (g9) {
      g9_addr = in.src[1];
      const uint32_t n = resinfo ? 1 : kCoords[dim] + (has_mip ? 1 : 0);
      g9_addr.width = in.a16 ? (n + 1) / 2 : n;
    }
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      for (size_t k = 1; k <= naddr; ++k) {
        const Operand& a = g9 ? g9_addr : in.src[k];
        for (uint32_t d = 0; d < a.width && lanes[lane].n < 16; ++d)
          lanes[lane].word[lanes[lane].n++] = word(w, a, d, lane);
      }
    }
    // Reads a lane's components in the order the ISA gives them: each group
    // (the offsets, the bias, the compare, each derivative vector, and the
    // coordinates with the LOD and clamp) starting a register, two to a
    // register with a16 (the derivatives with g16 too).
    struct Addr {
      double coord[4] = {0, 0, 0, 0};   // the coordinates, as floats (samples) or integers (the rest)
      double lod = 0, bias = 0, clamp = 0;
      double grad[2][3] = {};           // explicit derivatives: d/dx then d/dy of each spatial coordinate
      bool has_grad = false;
    };
    const bool a16 = in.a16, g16 = in.a16 || has_g16;
    const auto read_addr = [&](const Lane& l) {
      Addr a;
      uint32_t at = 0;
      const auto group = [&](uint32_t count, bool packed, bool floats, double* out) {
        for (uint32_t k = 0; k < count; ++k) {
          uint32_t v;
          if (packed) {
            v = (l.word[at + k / 2] >> (16 * (k & 1))) & 0xFFFF;
            if (floats) {
              _Float16 h;
              const uint16_t b = static_cast<uint16_t>(v);
              std::memcpy(&h, &b, 2);
              out[k] = static_cast<double>(h);
            } else {
              out[k] = static_cast<double>(v);
            }
          } else {
            v = l.word[at + k];
            out[k] = floats ? static_cast<double>(as_float(v)) : static_cast<double>(v);
          }
        }
        at += packed ? (count + 1) / 2 : count;
      };
      double scratch[8];
      if (sample) {
        if (has_o) group(1, false, false, scratch);   // texel offsets: not modelled yet, and rare
        if (has_b) group(1, a16, true, &a.bias);
        if (has_c) group(1, false, true, scratch);
        if (has_d) {
          a.has_grad = true;
          for (int v = 0; v < 2; ++v) group(spatial, g16, true, a.grad[v]);
        }
      }
      const bool lod = has_l || has_mip || resinfo;
      const bool cl = has_cl;
      double c[6];
      group(resinfo ? 1 : coords + (lod && !resinfo ? 1 : 0) + (cl ? 1 : 0), a16, sample, c);
      if (resinfo) {
        a.lod = c[0];
      } else {
        for (uint32_t k = 0; k < coords; ++k) a.coord[k] = c[k];
        if (lod) a.lod = c[coords];
        if (cl) a.clamp = c[coords + (lod ? 1 : 0)];
      }
      return a;
    };
    // The data: the channels DMASK names, in order, two to a register with d16.
    const auto write_result = [&](uint32_t lane, const uint32_t v[4], bool ints) {
      if (in.dst.empty()) return;
      uint32_t out[4] = {0, 0, 0, 0}, n = 0;
      for (int k = 0; k < 4; ++k)
        if (gather ? k < 4 : (in.dmask >> k) & 1) out[n++] = v[k];
      if (gather) n = 4;
      if (n == 0) out[n++] = v[0];
      const Operand& d = in.dst[0];
      if (in.d16) {
        for (uint32_t k = 0; k < n; k += 2) {
          uint32_t packed = 0;
          for (uint32_t h = 0; h < 2 && k + h < n; ++h) {
            uint32_t half;
            if (ints) {
              half = out[k + h] & 0xFFFF;
            } else {
              const _Float16 f = static_cast<_Float16>(as_float(out[k + h]));
              uint16_t b;
              std::memcpy(&b, &f, 2);
              half = b;
            }
            packed |= half << (16 * h);
          }
          set_word(w, d, k / 2, lane, packed);
        }
        if (in.tfe || in.lwe) set_word(w, d, (n + 1) / 2, lane, 0);
      } else {
        for (uint32_t k = 0; k < n; ++k) set_word(w, d, k, lane, out[k]);
        if (in.tfe || in.lwe) set_word(w, d, n, lane, 0);
      }
    };
    const uint32_t levels = img.last_level >= img.base_level ? img.last_level - img.base_level + 1 : 1;
    std::array<Addr, kLanes> addrs{};
    for (uint32_t lane = 0; lane < kLanes; ++lane)
      if (w.exec >> lane & 1) addrs[lane] = read_addr(lanes[lane]);
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      const Addr& a = addrs[lane];
      if (resinfo) {
        const uint32_t level = img.base_level + static_cast<uint32_t>(a.lod);
        const uint32_t v[4] = {image::level_width(img, level),
                               layered && dim == 4 ? img.depth : image::level_height(img, level),
                               dim == 2 ? image::level_depth(img, level) : layered ? img.depth : 1u, levels};
        write_result(lane, v, true);
        continue;
      }
      if (!sample) {
        // Whole texel coordinates, and the level for the _mip forms.
        const uint32_t level = img.base_level + (has_mip ? static_cast<uint32_t>(a.lod) : 0);
        const int64_t x = static_cast<int64_t>(a.coord[0]), y = coords > 1 ? static_cast<int64_t>(a.coord[1]) : 0;
        const int64_t z = coords > 2 ? static_cast<int64_t>(a.coord[2]) : 0;
        const int64_t zz = dim == 4 ? y : z, yy = dim == 4 ? 0 : y;   // a 1D array's layer is its second coordinate
        const bool inside = level <= img.last_level && x >= 0 && x < image::level_width(img, level) && yy >= 0 &&
                            yy < image::level_height(img, level) && zz >= 0 && zz < image::level_depth(img, level);
        const uint64_t addr =
            img.base + (inside ? image::texel_offset(img, level, static_cast<uint32_t>(x), static_cast<uint32_t>(yy),
                                                     static_cast<uint32_t>(zz))
                               : 0);
        const bool ints = image::integer(img.format);
        if (store) {
          if (!inside) continue;   // a store past the edge is dropped
          uint8_t bytes[16] = {};
          const uint32_t nbytes = image::texel_bytes(img.format);
          uint32_t raw[4];
          // gfx90a writes a whole texel: "it is only possible to write an entire element, not just individual
          // components. The components come from consecutive VGPRs, and the texture system fills in the value zero for
          // any missing components" (MI200 guide, Section 9.4.1). With d16, "DMASK is used only as a word count: each
          // bit represents 16 bits of data ..., bit position is ignored" (Section 9.2.1). The other generations leave the
          // channels DMASK does not name as they were.
          const uint8_t dmask = g9 && in.d16 ? static_cast<uint8_t>((1u << __builtin_popcount(in.dmask)) - 1) : in.dmask;
          if (g9) {
            raw[0] = raw[1] = raw[2] = raw[3] = 0;
          } else {
            at(addr).read(addr, bytes, nbytes);
            image::read_texel(img.format, bytes, raw);
          }
          uint32_t k = 0;
          for (int c = 0; c < 4; ++c) {
            if (!((dmask >> c) & 1)) continue;
            uint32_t v = in.d16 ? (word(w, in.src[0], k / 2, lane) >> (16 * (k & 1))) & 0xFFFF
                                : word(w, in.src[0], k, lane);
            if (in.d16 && !ints) {
              _Float16 h;
              const uint16_t b = static_cast<uint16_t>(v);
              std::memcpy(&h, &b, 2);
              v = as_bits(static_cast<float>(h));
            }
            raw[c] = v;
            ++k;
          }
          image::write_texel(img.format, raw, bytes);
          at(addr).write(addr, bytes, nbytes);
          continue;
        }
        if (atomic) {
          const uint32_t texel = image::texel_bytes(img.format);
          const std::string_view body = std::string_view(name).substr(6);   // "atomic_add"
          AtomicOp op;
          if (!parse_atomic(body, &op)) throw Error::make(Err::Unsupported, name, " is decoded but not implemented");
          // gfx90a: "Image atomic operations are supported only on 32- and 64-bit-per pixel surfaces ... DMASK
          // legal values: 0x1 32-bit atomics except cmpswap; 0x3 32-bit atomics cmpswap; 0x3 64-bit atomics except
          // cmpswap; 0xf 64-bit cmpswap" (MI200 guide, Section 9.4.1). The element is one value of 32 or 64 bits.
          if (g9) {
            const bool cmp = op.rmw == Rmw::CmpSwap;
            if (texel != 4 && texel != 8)
              throw Error::make(Err::Unsupported, name, " of an image whose texels are not 32 or 64 bits");
            const uint8_t legal = texel == 4 ? (cmp ? 0x3 : 0x1) : (cmp ? 0xf : 0x3);
            if (in.dmask != legal)
              throw Error::make(Err::Unsupported, name, " with DMASK 0x", std::hex, static_cast<int>(in.dmask), std::dec,
                                " on a ", texel * 8, "-bit image: the guide allows 0x", std::hex, static_cast<int>(legal),
                                std::dec, " only");
            op.bytes = texel;
          } else if (texel != 4) {
            throw Error::make(Err::Unsupported, name, " of an image whose texels are not 32 bits");
          }
          const auto data = [&](uint32_t k) {   // the k-th value of the data: a dword, or a pair for 64 bits
            return op.bytes == 8 ? (uint64_t{word(w, in.src[0], 2 * k + 1, lane)} << 32 | word(w, in.src[0], 2 * k, lane))
                                 : uint64_t{word(w, in.src[0], k, lane)};
          };
          const uint64_t v = data(0);
          const uint64_t expected = op.rmw == Rmw::CmpSwap ? data(1) : 0;
          const uint64_t before = inside ? atomic_rmw(addr, op, v, expected) : 0;
          if (!in.dst.empty()) {
            set_word(w, in.dst[0], 0, lane, static_cast<uint32_t>(before));
            if (op.bytes == 8) set_word(w, in.dst[0], 1, lane, static_cast<uint32_t>(before >> 32));
          }
          continue;
        }
        uint32_t v[4] = {0, 0, 0, 0};
        if (inside) fetch_texel(img, level, x, yy, zz, v);
        write_result(lane, v, ints);
        continue;
      }
      // A sample, or a gather: the LOD from what the instruction gives, or
      // from how fast the coordinates change across the lane's quad.
      const uint32_t w0 = img.width, h0 = image::level_height(img, 0), d0 = image::level_depth(img, 0);
      const bool unnorm = in.unorm || smp.unnormalized;
      const double scale[3] = {unnorm ? 1.0 : double(w0), unnorm ? 1.0 : double(h0), unnorm ? 1.0 : double(d0)};
      double lod = 0;
      if (has_l) {
        lod = a.lod;
      } else if (!has_lz && !gather) {
        double dx[3] = {}, dy[3] = {};
        if (a.has_grad) {
          for (uint32_t k = 0; k < spatial; ++k) dx[k] = a.grad[0][k], dy[k] = a.grad[1][k];
        } else {
          const uint32_t qx = lane ^ 1, qy = lane ^ 2;
          const Addr& ax = (w.exec >> qx & 1) ? addrs[qx] : a;
          const Addr& ay = (w.exec >> qy & 1) ? addrs[qy] : a;
          const double sx = (lane & 1) ? -1 : 1, sy = (lane & 2) ? -1 : 1;
          for (uint32_t k = 0; k < spatial; ++k) dx[k] = sx * (ax.coord[k] - a.coord[k]), dy[k] = sy * (ay.coord[k] - a.coord[k]);
        }
        double px = 0, py = 0;
        for (uint32_t k = 0; k < spatial; ++k) px += dx[k] * scale[k] * dx[k] * scale[k], py += dy[k] * scale[k] * dy[k] * scale[k];
        const double rho = std::sqrt(std::max(px, py));
        lod = rho > 0 ? std::log2(rho) : -1e30;
      }
      lod += smp.lod_bias + a.bias;
      lod = std::clamp(lod, static_cast<double>(smp.min_lod), static_cast<double>(smp.max_lod));
      if (has_cl) lod = std::max(lod, a.clamp);
      const bool linear = lod <= 0 ? smp.mag_linear : smp.min_linear;
      const double top = static_cast<double>(levels - 1);
      const double u = a.coord[0], vv = coords > 1 ? a.coord[1] : 0, r = coords > 2 ? a.coord[2] : 0;
      const int64_t slice =
          dim == 4 ? std::clamp<int64_t>(std::llround(vv), 0, img.depth - 1)
          : dim == 5 ? std::clamp<int64_t>(std::llround(r), 0, img.depth - 1) : 0;
      const auto at_level = [&](uint32_t rel, uint32_t out[4]) {
        const uint32_t level = img.base_level + rel;
        const double lw = image::level_width(img, level), lh = image::level_height(img, level),
                     ld = image::level_depth(img, level);
        // In texels, kept to the 1/256 of a texel the hardware keeps: a
        // coordinate HIP rounds to a texel's edge (floor(x * w) / w, for
        // point sampling) lands on that edge, not a hair before it.
        const auto snap = [](double t) { return std::round(t * 256.0) / 256.0; };
        const double tu = snap(unnorm ? u : u * lw), tv = snap(unnorm ? vv : vv * lh), tr = snap(unnorm ? r : r * ld);
        if (gather) {
          // The four texels bilinear filtering would weigh, one channel of
          // each: (x0, y1), (x1, y1), (x1, y0), (x0, y0).
          const int64_t x0 = static_cast<int64_t>(std::floor(tu - 0.5)), y0 = static_cast<int64_t>(std::floor(tv - 0.5));
          uint32_t ch = 0;
          while (ch < 3 && !((in.dmask >> ch) & 1)) ++ch;
          const int64_t xs[4] = {x0, x0 + 1, x0 + 1, x0}, ys[4] = {y0 + 1, y0 + 1, y0, y0};
          for (int k = 0; k < 4; ++k) {
            uint32_t tex[4];
            sampled_texel(img, smp, level, xs[k], ys[k], slice, 2, tex);
            out[k] = tex[ch];
          }
          return;
        }
        sample_level(img, smp, level, tu, spatial > 1 ? tv : 0, spatial > 2 ? tr : 0, slice, spatial, linear, out);
      };
      uint32_t v[4];
      if (smp.mip_filter == 0 || levels == 1 || gather) {
        at_level(0, v);
      } else if (smp.mip_filter == 1) {
        at_level(static_cast<uint32_t>(std::clamp(std::floor(lod + 0.5), 0.0, top)), v);
      } else {
        const double l = std::clamp(lod, 0.0, top);
        const uint32_t l0 = static_cast<uint32_t>(std::floor(l)), l1 = std::min(l0 + 1, levels - 1);
        const double f = l - l0;
        uint32_t a0[4], a1[4];
        at_level(l0, a0);
        at_level(l1, a1);
        for (int k = 0; k < 4; ++k) v[k] = as_bits(static_cast<float>(as_float(a0[k]) * (1 - f) + as_float(a1[k]) * f));
      }
      write_result(lane, v, image::integer(img.format));
    }
  }

  // A load, a store or an atomic through a buffer resource: four scalar
  // registers giving the buffer's base address, the stride of its records and
  // how many there are (bytes, where the stride is zero). An access past the
  // end is not a fault but a nothing -- a load reads zero, a store or an
  // atomic is dropped -- which is what Tensile's GEMMs count on at the edges
  // of a matrix. The scalar offset counts against the bounds as the rest of
  // the offset does: Tensile's DGEMM moves the resource's base back and
  // walks the scalar offset past the end, and gets zeroes there only if it
  // counts. Each register's worth is checked on its own.
  // One lane's formatted buffer access: the element's channels, as many as
  // the name's x, xy, xyz or xyzw says, through the resource's DST_SEL on a
  // load (a channel the format lacks reading 0, alpha 1); half-width with
  // d16, into a register's high half with d16_hi. A store leaves the
  // channels it does not give as they were; outside the buffer a load reads
  // 0 and a store is dropped.
  // gfx9's typed buffer loads (MTBUF) select no channels through the resource: DST_SEL is the identity, "X000, XY00,
  // XYZ0 or XYZW" by the number of components in the data format (MI200 guide, Table 31).
  static constexpr uint32_t kIdentitySel = 4 | 5 << 3 | 6 << 6 | 7 << 9;

  // (`lds_word`, where given, takes the first channel instead of a register: a load with the LDS bit.)
  void formatted_access(Wave& w, const Inst& in, std::string_view body, image::Format format, uint32_t d3,
                        const Operand& data, uint32_t lane, uint64_t addr, bool inside, uint32_t* lds_word = nullptr) {
    const bool storing = body.rfind("store", 0) == 0, d16 = body.find("_d16") != std::string_view::npos;
    const bool hi = body.ends_with("_hi_x");
    const std::string_view xyzw = body.substr(body.rfind('_') + 1);
    const uint32_t count = static_cast<uint32_t>(xyzw.size());
    // gfx9 stores a whole element or refuses: the guide says what the store of fewer components than the format has
    // does to the others nowhere.
    if (storing && !gcn::is_rdna(in.arch) && count < image::channels(format))
      throw Error::make(Err::Unsupported, in.name, " of ", count, " components into a format of ", image::channels(format),
                        " is decoded but not implemented: the CDNA guides do not say what becomes of the others");
    const bool ints = image::integer(format);
    const uint32_t nbytes = image::texel_bytes(format);
    const auto to_half = [&](uint32_t v) -> uint32_t {
      if (ints) return v & 0xFFFF;
      const _Float16 f = static_cast<_Float16>(as_float(v));
      uint16_t b;
      std::memcpy(&b, &f, 2);
      return b;
    };
    const auto from_half = [&](uint32_t v) -> uint32_t {
      if (ints) return v & 0xFFFF;
      _Float16 f;
      const uint16_t b = static_cast<uint16_t>(v);
      std::memcpy(&f, &b, 2);
      return as_bits(static_cast<float>(f));
    };
    uint8_t bytes[16] = {};
    uint32_t raw[4] = {0, 0, 0, 0};
    if (inside) {
      at(addr).read(addr, bytes, nbytes);
      image::read_texel(format, bytes, raw);
      if (in.enc == gcn::Enc::Mtbuf && !gcn::is_rdna(in.arch))   // X000, XY00, XYZ0: no alpha of 1 for a missing one (CDNA2, CDNA3, CDNA4)
        for (uint32_t k = image::channels(format); k < 4; ++k) raw[k] = 0;
    }
    if (storing) {
      if (!inside) return;
      for (uint32_t k = 0; k < count; ++k) {
        const uint32_t v = d16 ? (word(w, data, k / 2, lane) >> (16 * ((k & 1) | (hi ? 1 : 0)))) & 0xFFFF
                               : word(w, data, k, lane);
        raw[k] = d16 ? from_half(v) : v;
      }
      image::write_texel(format, raw, bytes);
      at(addr).write(addr, bytes, nbytes);
      return;
    }
    uint32_t out[4];
    for (uint32_t k = 0; k < 4; ++k) {
      switch (static_cast<image::Sel>((d3 >> (3 * k)) & 7)) {
        case image::Sel::Zero: out[k] = 0; break;
        case image::Sel::One: out[k] = ints ? 1 : as_bits(1.0f); break;
        case image::Sel::X: out[k] = raw[0]; break;
        case image::Sel::Y: out[k] = raw[1]; break;
        case image::Sel::Z: out[k] = raw[2]; break;
        default: out[k] = raw[3]; break;
      }
      if (!inside) out[k] = 0;
    }
    if (lds_word) {
      *lds_word = out[0];
      return;
    }
    if (!d16) {
      for (uint32_t k = 0; k < count; ++k) set_word(w, data, k, lane, out[k]);
    } else if (hi) {
      set_word(w, data, 0, lane, (word(w, data, 0, lane) & 0xFFFF) | to_half(out[0]) << 16);
    } else {
      for (uint32_t k = 0; k < count; k += 2)
        set_word(w, data, k / 2, lane, to_half(out[k]) | (k + 1 < count ? to_half(out[k + 1]) << 16 : 0));
    }
  }

  // A buffer load or store of one word a lane, for the whole wave: each lane's address and whether it is inside the resource
  // (`fits`, which reads `index`, the lane's), then the lanes that are inside made together (wave_scalars's way, one lookup for
  // the lot); the others read zero or write nothing. False, having done nothing, where the memory manager declines.
  // What a buffer access is checked against, kept in one small value so the loops over the lanes hold it in registers.
  struct BufLimits {
    uint64_t soffset;
    uint32_t stride, records, oob_select;
    bool valid_format, rdna;
    bool fits(uint64_t at, uint64_t bytes, uint32_t index) const {
      if (!valid_format) return false;
      if (rdna) switch (oob_select) {
          case 0:   // structured: the index within the records, the offset within an element
            return stride ? index < records && at + bytes <= stride : soffset + at + bytes <= records;
          case 1: return index < records;              // the index alone
          case 2: return records != 0;                 // only an empty buffer is out of range
          default: return soffset + at + bytes <= records;   // raw: bytes, from the offset
        }
      return stride ? index < records : soffset + at + bytes <= records;
    }
  };

  // A buffer load or store of one word a lane, for the whole wave: each lane's address and whether it is inside the resource
  // (`lim.fits`, the lane's index in hand), then the lanes that are inside made together (wave_scalars's way, one lookup for
  // the lot); the others read zero or write nothing. False, having done nothing, where the memory manager declines.
  [[gnu::noinline]] bool buffer_words(Wave& w, const Inst& in, bool store, const Operand& data, const Operand& vaddr, uint64_t origin,
                                      BufLimits lim) {
    uint64_t addrs[kLanes], vals[kLanes];
    uint32_t lanes[kLanes];
    uint32_t n = 0;
    uint64_t outside = 0;   // (lanes that read zero)
    const uint32_t* const index_row = in.idxen ? row_of(w, vaddr, 0) : nullptr;
    const uint32_t* const offset_row = in.offen ? row_of(w, vaddr, in.idxen ? 1 : 0) : nullptr;
    const uint64_t constant = static_cast<uint32_t>(in.offset);
    for (uint64_t m = w.exec; m; m &= m - 1) {
      const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m));
      const uint32_t index = index_row ? index_row[lane] : 0;
      const uint64_t offset = uint64_t{offset_row ? offset_row[lane] : 0} + constant;
      if (lim.fits(offset, 4, index)) addrs[n] = origin + offset + uint64_t{index} * lim.stride, lanes[n++] = lane;
      else outside |= uint64_t{1} << lane;
    }
    uint32_t* const data_row = row_of(w, data, 0);
    if (store) {
      for (uint32_t i = 0; i < n; ++i) vals[i] = data_row[lanes[i]];
      return n == 0 || mem.store_batch(addrs, n, 4, vals);
    }
    if (n && !mem.load_batch(addrs, n, 4, vals)) return false;
    for (uint32_t i = 0; i < n; ++i) data_row[lanes[i]] = static_cast<uint32_t>(vals[i]);
    for (; outside; outside &= outside - 1) data_row[__builtin_ctzll(outside)] = 0;
    return true;
  }

  void buffer_access(Wave& w, const Inst& in, Group& g) {
    if (!w.exec) return;
    // A load with the LDS bit has no data register: its sources are the
    // address, the resource and the scalar offset, and the data goes to LDS.
    const bool lds_dma = in.lds_dma;
    const bool reads_data = !lds_dma && in.dst.empty();   // a store, or an atomic
    const Operand& data = lds_dma ? in.src[0] : reads_data ? in.src[0] : in.dst[0];   // (unused, with the LDS bit)
    const Operand& vaddr = in.src[reads_data ? 1 : 0];
    const Operand& rsrc = in.src[reads_data ? 2 : 1];
    const Operand& soff = in.src[reads_data ? 3 : 2];
    // The words each lane brings, and where in LDS they go. The CDNA2, CDNA3 and CDNA4 ISA guides (9.1.9) list the
    // loads that may have the LDS bit: ubyte, sbyte, ushort, sshort, dword and format_x (CDNA4 adds dwordx3 and dwordx4).
    // Their figure gives
    //   LDS_ADDR = LDSbase + M0[15:0] + inst_offset + TIDinWave * 4     ("bytes-per-dword")
    // (TIDinWave * 16 for three or four dwords, which "writes 3 dwords and skips the 4th"), and MEM_ADDR as any buffer
    // access's. A byte or a half is a lane's whole dword of LDS: the instructions are "load unsigned byte ... zero extend
    // to 32 bits" (and sign extend for sbyte and sshort), and the figure's stride is a dword's; format_x stores the one
    // converted channel, the 32-bit value the instruction would put in a register. (Assumed, not stated: the guide's
    // sentences are about the register forms, and the figure is what says the lane's slot is a dword.)
    uint32_t lds_words = 0;
    uint64_t lds_at = 0;
    Narrow lds_narrow;
    bool lds_part = false;
    if (lds_dma) {
      const std::string_view op = in.name;
      lds_words = op == "buffer_load_dword" ? 1 : op == "buffer_load_dwordx3" ? 3 : op == "buffer_load_dwordx4" ? 4 : 0;
      lds_part = narrow(in.name, &lds_narrow) && op.rfind("buffer_load_", 0) == 0;
      if (lds_part || op == "buffer_load_format_x") lds_words = 1;
      const bool wide = lds_words > 1;
      if (!lds_words || gcn::is_rdna(in.arch) || (wide && in.arch != gcn::Target::Gfx950))
        throw Error::make(Err::Unsupported, in.name, " loads straight into LDS, which this does not model for this form");
      // M0's LDS offset: bits 15:0 in the CDNA2 and CDNA3 text ("16-bit unsigned byte offset from M0[15:0]") and in every
      // figure; CDNA4's text says "18-bit unsigned byte offset from M0[17:0]", which differs only where M0 reaches 64 KiB.
      // CDNA4's two accounts contradict each other, so an M0 that high is refused there, not guessed at.
      if (in.arch == gcn::Target::Gfx950 && (w.m0 >> 16))
        throw Error::make(Err::Unsupported, in.name, " with M0 = ", w.m0,
                          ": CDNA4 ISA 9.1.9 gives the LDS offset as M0[17:0] in its text and M0[15:0] in its figure");
      lds_at = uint64_t{w.m0 & 0xFFFFu} + static_cast<uint32_t>(in.offset);
    }
    const uint32_t d1 = w.sgpr[rsrc.index + 1], records = w.sgpr[rsrc.index + 2], d3 = w.sgpr[rsrc.index + 3];
    const uint64_t base = w.sgpr[rsrc.index] | static_cast<uint64_t>(d1 & 0xFFFF) << 32;
    if (base == kScratchResourceBase) {
      if (lds_dma) throw Error::make(Err::Unsupported, in.name, " loads straight into LDS from scratch, which this does not model");
      return scratch_buffer_access(w, in, g, data, vaddr, soff);
    }
    const uint32_t stride = (d1 >> 16) & 0x3FFF;
    // RDNA's resource (V#) keeps the same base, stride and record count, but
    // a 2-bit swizzle, a 7-bit format at bits 18:12 in place of gfx9's data
    // and number formats, and OOB_SELECT (bits 29:28), which says how an
    // access is checked against the buffer.
    const bool rdna = gcn::is_rdna(in.arch);
    if (rdna ? (d1 >> 30) != 0 : (d1 >> 31) != 0)
      throw Error::make(Err::Unsupported, in.name, " through a swizzled buffer, which this does not model");
    if ((d3 >> 23) & 1)
      throw Error::make(Err::Unsupported, in.name, " through a buffer that adds the lane's id, which this does not model");
    const uint64_t soffset = static_cast<uint32_t>(scalar(w, soff));
    const bool valid_format = rdna ? ((d3 >> 12) & 0x7F) != 0 : ((d3 >> 15) & 0xF) != 0;
    const uint32_t oob_select = (d3 >> 28) & 3;
    const std::string_view body = std::string_view(in.name).substr(in.enc == gcn::Enc::Mtbuf ? 8 : 7);   // past "buffer_"
    gcn::MemFacts mem_scratch;
    const gcn::MemFacts& mf = gcn::mem_facts(in, mem_scratch);
    // A formatted access converts each element between its format (the
    // resource's, or MTBUF's own) and a register's floats or integers.
    image::Format format;
    const bool formatted = mf.formatted;
    if (formatted) {
      if (in.enc == gcn::Enc::Mtbuf && !rdna) {   // gfx9: the instruction's DFMT and NFMT (MI200 guide, Table 86)
        format.data = static_cast<image::Data>(in.format & 0xF);
        format.num = static_cast<image::Num>((in.format >> 4) & 7);
      } else if (in.enc == gcn::Enc::Mtbuf) {
        format = image::from_code(in.format, image_gen(in.arch));
      } else if (rdna) {
        const uint32_t words[4] = {w.sgpr[rsrc.index], d1, records, d3};
        format = image::buffer_format(words, image_gen(in.arch));
      } else {   // gfx9's two fields: NUM_FORMAT [14:12], DATA_FORMAT [18:15]
        format.data = static_cast<image::Data>((d3 >> 15) & 0xF);
        format.num = static_cast<image::Num>((d3 >> 12) & 7);
      }
      if (image::texel_bytes(format) == 0)
        throw Error::make(Err::Unsupported, in.name, " of a format this does not convert (",
                          static_cast<int>(format.data), "/", static_cast<int>(format.num), ")");
    }
    const Narrow n = narrow_of(mf);
    const bool part = mf.narrow_bytes != 0;
    const Half h = half_of(mf);
    const bool is_half = mf.half_bytes != 0;
    const bool atomic = mf.body_atomic;
    const LoneRmw lone(*this, atomic);
    const bool returns = atomic && (in.cache & 1);
    // A resource whose data format is 0 (BUF_DATA_FORMAT_INVALID) holds
    // nothing: every access is out of range, which MIOpen's hand-written
    // kernels use to switch a store off.
    uint32_t index = 0;   // (the lane's, set by whichever loop is running)
    const BufLimits lim{soffset, stride, records, oob_select, valid_format, rdna};
    const auto fits = [&](uint64_t at, uint64_t bytes) { return lim.fits(at, bytes, index); };
    // Plain dword loads and stores, one word a lane: the whole wave at once where the memory manager takes it (buffer_words).
    if (!lds_dma && !formatted && !is_half && !part && (mf.load_dword || mf.store_dword) && data.width == 1 && d.peers.empty() &&
        runs_on && buffer_words(w, in, mf.store_dword, data, vaddr, base + soffset, lim))
      return;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      index = in.idxen ? word(w, vaddr, 0, lane) : 0;
      const uint64_t offset = uint64_t{in.offen ? word(w, vaddr, in.idxen ? 1 : 0, lane) : 0} +
                              static_cast<uint32_t>(in.offset);
      const uint64_t addr = base + soffset + offset + uint64_t{index} * stride;
      if (lds_dma) {
        // Out of range reads zero, as for any buffer load.
        const uint64_t to = lds_at + uint64_t{lane} * (lds_words > 1 ? 16 : 4);   // "(TIDinWave * 16)" for three or four dwords
        if (to + 4 * lds_words > g.lds.size())
          throw Error::make(Err::InvalidValue, in.name, " writes LDS at ", to, ", past the ", g.lds.size(),
                            " bytes the work-group has");
        uint32_t v[4] = {0, 0, 0, 0};
        if (lds_part) {
          if (fits(offset, lds_narrow.bytes)) v[0] = static_cast<uint32_t>(widen(load(addr, lds_narrow.bytes), lds_narrow));
        } else if (formatted) {
          formatted_access(w, in, body, format, d3, data, lane, addr, fits(offset, image::texel_bytes(format)), &v[0]);
        } else {
          for (uint32_t k = 0; k < lds_words; ++k)
            if (fits(offset + 4 * k, 4)) v[k] = static_cast<uint32_t>(load(addr + 4 * k, 4));
        }
        std::memcpy(&g.lds[to], v, 4 * lds_words);
      } else if (formatted) {
        formatted_access(w, in, body, format, in.enc == gcn::Enc::Mtbuf && !rdna ? kIdentitySel : d3, data, lane, addr,
                         fits(offset, image::texel_bytes(format)));
      } else if (is_half) {
        if (h.store) {
          if (fits(offset, h.bytes)) store(addr, h.bytes, half_store(lane_src(w, data, lane), h));
        } else {
          write_half_load(w, in, data, lane, half_load(fits(offset, h.bytes) ? load(addr, h.bytes) : 0, h), h);
        }
      } else if (part) {
        if (mf.body_store) {
          if (fits(offset, n.bytes)) store(addr, n.bytes, lane_src(w, data, lane));
        } else {
          write_lane(w, data, lane, fits(offset, n.bytes) ? widen(load(addr, n.bytes), n) : 0);
        }
      } else if (mf.load_dword) {
        if (data.width <= kMaxWords && fits(offset, 4 * data.width)) {
          uint32_t words[kMaxWords];
          load_words(addr, data.width, words);
          for (uint32_t k = 0; k < data.width; ++k) set_word(w, data, k, lane, words[k]);
        } else {  // partly out of range: the words past the end read zero
          for (uint32_t k = 0; k < data.width; ++k)
            set_word(w, data, k, lane, fits(offset + 4 * k, 4) ? static_cast<uint32_t>(load(addr + 4 * k, 4)) : 0);
        }
      } else if (mf.store_dword) {
        if (data.width <= kMaxWords && fits(offset, 4 * data.width)) {
          uint32_t words[kMaxWords];
          for (uint32_t k = 0; k < data.width; ++k) words[k] = word(w, data, k, lane);
          store_words(addr, data.width, words);
        } else {  // partly out of range: the words past the end are dropped
          for (uint32_t k = 0; k < data.width; ++k)
            if (fits(offset + 4 * k, 4)) store(addr + 4 * k, 4, word(w, data, k, lane));
        }
      } else if (atomic) {
        // The same read-modify-writes as FLAT and global memory's, on the buffer's address (CDNA2, CDNA3 and CDNA4 ISA,
        // BUFFER_ATOMIC_*): the data is a register (or a pair, for _x2 and the doubles), a compare-and-swap's value and then what
        // it must find, and the old value comes back into the first of them where sc0 asks.
        AtomicOp a;
        if (!parse_atomic(body, &a)) throw Error::make(Err::Unsupported, in.name, " is decoded but not implemented");
        const auto pair = [&](uint32_t k) { return word(w, data, 2 * k, lane) | uint64_t{word(w, data, 2 * k + 1, lane)} << 32; };
        const bool cmp = a.rmw == Rmw::CmpSwap;
        const uint64_t v = a.bytes == 8 ? pair(0) : word(w, data, 0, lane);
        const uint64_t expected = !cmp ? 0 : a.bytes == 8 ? pair(1) : word(w, data, 1, lane);
        uint64_t before = 0;
        if (fits(offset, a.bytes)) before = atomic_rmw(addr, a, v, expected);
        if (returns) {
          set_word(w, data, 0, lane, static_cast<uint32_t>(before));
          if (a.bytes == 8) set_word(w, data, 1, lane, static_cast<uint32_t>(before >> 32));
        }
      } else {
        throw Error::make(Err::Unsupported, in.name, " is decoded but not implemented");
      }
    }
  }

  // Loads straight into LDS (global_load_lds_dword; gfx950's _dwordx3 and _dwordx4; the narrow _ubyte, _sbyte, _ushort and _sshort):
  // each lane reads its element from global memory and writes it into the work-group's LDS. CDNA3 and CDNA4 ISA 10.3 give
  //   DWORDX1:  LDS_ADDR = LDSbase(hw alloc) + LDSoffset(M0[17:2] * 4) + INST.OFFSET + ThreadID*4
  //   DWORDX4:  LDS_ADDR = LDSbase(hw alloc) + LDSoffset(M0[17:2] * 4) + INST.OFFSET + ThreadID*16
  // and the narrow ones "load 8 bits of untyped data from the global aperture, zero extend to 32 bits and store the result into a
  // data share" (16 bits for USHORT and SSHORT, sign extended for the S forms): a whole dword in the lane's four-byte slot.
  // Not in the guides: the stride of DWORDX3, which is taken as its size, 12 (the buffer form's figure says 16 for 3 or 4
  // dwords). No register is written.
  void global_load_lds(Wave& w, const Inst& in, Group& g) {
    const std::string& op = in.name;
    const uint32_t words = op.ends_with("_dwordx4") ? 4 : op.ends_with("_dwordx3") ? 3 : 1;
    Narrow part;
    const bool narrow_load = narrow(op, &part);
    const uint32_t bytes = 4 * words;
    const uint64_t m0 = w.m0 & 0x3FFFCu;   // M0[17:2] * 4
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      const uint64_t addr = (in.has_saddr ? scalar_field(w, in.saddr, true) + lane_src(w, in.src[0], lane)
                                          : lane_src64(w, in.src[0], lane)) +
                            static_cast<uint64_t>(static_cast<int64_t>(in.offset));
      const uint64_t at = m0 + static_cast<uint64_t>(static_cast<int64_t>(in.offset)) + uint64_t{lane} * bytes;
      // (`at` can wrap: M0 0, offset -16 and lane 0 give 2^64-16, and at + bytes is then 0; compare without adding.)
      if (at > g.lds.size() || bytes > g.lds.size() - at)
        throw Error::make(Err::InvalidValue, op, " writes LDS at ", at, ", past the ", g.lds.size(),
                          " bytes the work-group has");
      uint32_t v[4];
      if (narrow_load) v[0] = widen(load(addr, part.bytes), part);
      else load_words(addr, words, v);
      std::memcpy(&g.lds[at], v, bytes);
    }
  }

  // gfx1250's asynchronous copies between global memory and LDS (global_load_async_to_lds_b{8,32,64,128} and
  // global_store_async_from_lds_*), as the CDNA 5 ISA document's pseudocode has them: each lane moves 1, 4, 8 or 16 bytes
  // between its global address -- a 64-bit one, or a scalar base plus a 32-bit offset register (scaled where SCALE_OFFSET
  // asks) -- and the LDS address in its other register, the instruction's offset added to both. They are asynchronous
  // only in that a wave must wait on ASYNCcnt before using what a load wrote; here the copy is done when the instruction
  // is, so that wait has nothing to wait for.
  void global_async_lds(Wave& w, const Inst& in, Group& g) {
    const bool loading = in.name.find("_load_") != std::string::npos;
    const std::string& op = in.name;
    const uint32_t bytes = op.ends_with("_b128") ? 16 : op.ends_with("_b64") ? 8 : op.ends_with("_b32") ? 4 : 1;
    const Operand& lds_reg = loading ? in.src[0] : in.src[1];
    const Operand& vaddr = loading ? in.src[1] : in.src[0];
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      const uint64_t base = in.has_saddr ? scalar_field(w, in.saddr, true) + scaled_offset(in, lane_src(w, vaddr, lane), bytes)
                                         : lane_src64(w, vaddr, lane);
      const uint64_t addr = base + static_cast<uint64_t>(static_cast<int64_t>(in.offset));
      const uint64_t at = static_cast<uint32_t>(lane_src(w, lds_reg, lane) + static_cast<uint32_t>(in.offset));
      if (at + bytes > g.lds.size())
        throw Error::make(Err::InvalidValue, op, " reaches LDS at ", at, ", past the ", g.lds.size(),
                          " bytes the work-group has");
      if (loading) {
        if (bytes == 1) g.lds[at] = static_cast<uint8_t>(load(addr, 1));
        else {
          uint32_t v[4];
          load_words(addr, bytes / 4, v);
          std::memcpy(&g.lds[at], v, bytes);
        }
      } else if (bytes == 1) {
        store(addr, 1, g.lds[at]);
      } else {
        uint32_t v[4];
        std::memcpy(v, &g.lds[at], bytes);
        store_words(addr, bytes / 4, v);
      }
    }
  }

  // A read-modify-write of global or flat memory: what it does, and how
  // wide it is.
  using Rmw = gcn::Rmw;
  struct AtomicOp {
    Rmw rmw = Rmw::Add;
    uint32_t bytes = 4;
  };
  // An atomic, read from the name past its segment ("atomic_add_x2"); false
  // for anything that is not one this knows. (gcn::mem_facts_of has done this once, when the instruction was decoded.)
  static bool parse_atomic(std::string_view body, AtomicOp* a) {
    a->bytes = 4;
    return gcn::parse_atomic_body(body, &a->rmw, &a->bytes);
  }
  static AtomicOp atomic_of(const gcn::MemFacts& f) { return {f.rmw, f.atomic_bytes}; }
  // What an atomic leaves where it found `before`, given its data `v` and,
  // for a compare-and-swap, what it must find. inc counts up to the data,
  // then wraps to zero; dec counts down to zero, then wraps to the data (as
  // does anything above it); the float min and max keep the number where the
  // other is a NaN.
  static uint64_t atomic_result(const AtomicOp& a, uint64_t before, uint64_t v, uint64_t expected) {
    if (a.bytes == 4) {
      const uint32_t b = static_cast<uint32_t>(before), x = static_cast<uint32_t>(v);
      const int32_t sb = static_cast<int32_t>(b), sx = static_cast<int32_t>(x);
      switch (a.rmw) {
        case Rmw::Add: return uint32_t(b + x);
        case Rmw::Sub: return uint32_t(b - x);
        case Rmw::And: return b & x;
        case Rmw::Or: return b | x;
        case Rmw::Xor: return b ^ x;
        case Rmw::Swap: return x;
        case Rmw::AddF32: return as_bits(nan_add<0>(as_float(b), as_float(x)));
        case Rmw::MinF32: return as_bits(std::fmin(as_float(b), as_float(x)));
        case Rmw::MaxF32: return as_bits(std::fmax(as_float(b), as_float(x)));
        case Rmw::SMin: return static_cast<uint32_t>(std::min(sb, sx));
        case Rmw::UMin: return std::min(b, x);
        case Rmw::SMax: return static_cast<uint32_t>(std::max(sb, sx));
        case Rmw::UMax: return std::max(b, x);
        case Rmw::Inc: return b >= x ? 0 : b + 1;
        case Rmw::Dec: return b == 0 || b > x ? x : b - 1;
        case Rmw::PkAddF16: return packed_add(b, x, false);
        case Rmw::PkAddBf16: return packed_add(b, x, true);
        case Rmw::CmpSwap: return b == static_cast<uint32_t>(expected) ? x : b;
        case Rmw::CondSub: return b >= x ? b - x : b;
        case Rmw::SubClamp: return b < x ? 0u : b - x;
        default: return b;
      }
    }
    const int64_t sb = static_cast<int64_t>(before), sx = static_cast<int64_t>(v);
    switch (a.rmw) {
      case Rmw::Add: return before + v;
      case Rmw::Sub: return before - v;
      case Rmw::And: return before & v;
      case Rmw::Or: return before | v;
      case Rmw::Xor: return before ^ v;
      case Rmw::Swap: return v;
      case Rmw::SMin: return static_cast<uint64_t>(std::min(sb, sx));
      case Rmw::UMin: return std::min(before, v);
      case Rmw::SMax: return static_cast<uint64_t>(std::max(sb, sx));
      case Rmw::UMax: return std::max(before, v);
      case Rmw::Inc: return before >= v ? 0 : before + 1;
      case Rmw::Dec: return before == 0 || before > v ? v : before - 1;
      case Rmw::AddF64: return as_bits(nan_add<0>(as_double(before), as_double(v)));
      case Rmw::MinF64: return as_bits(std::fmin(as_double(before), as_double(v)));
      case Rmw::MaxF64: return as_bits(std::fmax(as_double(before), as_double(v)));
      case Rmw::CmpSwap: return before == expected ? v : before;
      default: return before;
    }
  }
  // A lane's data for an atomic, and what a compare-and-swap must find: the
  // register (or pair) after the data.
  void atomic_data(const Wave& w, const Inst& in, const AtomicOp& a, uint32_t lane, uint64_t* v,
                   uint64_t* expected) const {
    if (a.bytes == 4) {
      const Operand& d = in.src[1];
      *v = d.kind == OperandKind::Vgpr && d.sel == 6 && !dpp_operand ? w.vgpr[d.index][lane] : lane_src(w, d, lane);
      *expected = a.rmw == Rmw::CmpSwap ? w.vgpr[in.src[1].index + 1][lane] : 0;
    } else {
      *v = lane_src64(w, in.src[1], lane);
      *expected = a.rmw == Rmw::CmpSwap
                      ? (w.vgpr[in.src[1].index + 2][lane] | uint64_t{w.vgpr[in.src[1].index + 3][lane]} << 32)
                      : 0;
    }
  }
  // An atomic on memory a device reaches, returning what it found. Host
  // memory the device maps (pinned, registered, managed) is updated with the
  // CPU's own atomics there, so a host thread's atomics on it and a kernel's
  // all land; the rest under the lock that makes work-groups on other threads
  // take turns.
  uint64_t atomic_rmw(uint64_t addr, const AtomicOp& a, uint64_t v, uint64_t expected) {
    MemoryManager& m = at(addr);
    if (!m.host_map_possible(addr)) {
      // Device memory, not mapped host memory: one lookup serves the load and the store where the memory manager takes it.
      uint64_t found = 0;
      if (conc() ? lock_free && m.atomic_rmw(addr, a.bytes, [&](uint64_t old) { return atomic_result(a, old, v, expected); }, &found)
                     : runs_on && m.rmw_if_changed(addr, a.bytes, [&](uint64_t old) { return atomic_result(a, old, v, expected); }, &found))
        return found;
    }
    if (uint8_t* h = m.host_address(addr, a.bytes); h && reinterpret_cast<uintptr_t>(h) % a.bytes == 0) {
      if (a.bytes == 4) {
        std::atomic_ref<uint32_t> r(*reinterpret_cast<uint32_t*>(h));
        uint32_t before = r.load();
        while (!r.compare_exchange_weak(before, static_cast<uint32_t>(atomic_result(a, before, v, expected)))) {
        }
        return before;
      }
      std::atomic_ref<uint64_t> r(*reinterpret_cast<uint64_t*>(h));
      uint64_t before = r.load();
      while (!r.compare_exchange_weak(before, atomic_result(a, before, v, expected))) {
      }
      return before;
    }
    // Work-groups on other threads: a compare-and-swap on the word itself, where it is an ordinary one in device memory;
    // anything else (a fault armed, a word on the end of an allocation, an address that is no allocation's) under the lock.
    if (conc() && lock_free) {
      uint64_t found = 0;
      if (m.atomic_rmw(addr, a.bytes, [&](uint64_t old) { return atomic_result(a, old, v, expected); }, &found)) return found;
    }
    const auto guard = atomic_guard(addr);
    uint64_t before = 0;
    uint32_t valid = a.bytes;   // fewer on the last word of an allocation (word_tail)
    // The bytes of a word that runs past the allocation's end, one at a time
    // and each atomically, as every other access to device memory is: a
    // plain copy here raced with another work-group's load of the same word.
    const auto load_bytes = [&](uint32_t n) {
      uint64_t x = 0;
      for (uint32_t i = 0; i < n; ++i) x |= m.load_scalar(addr + i, 1) << (8 * i);
      return x;
    };
    const auto store_bytes = [&](uint64_t x, uint32_t n) {
      for (uint32_t i = 0; i < n; ++i) m.store_scalar(addr + i, 1, (x >> (8 * i)) & 0xFF);
    };
    try {
      before = m.load_scalar(addr, a.bytes);
    } catch (...) {
      valid = word_tail(m, addr, a.bytes);
      if (!valid) throw;
      before = load_bytes(valid);
    }
    const uint64_t after = atomic_result(a, before, v, expected);
    if (after != before) {
      if (valid == a.bytes) {
        try {
          m.store_scalar(addr, a.bytes, after);
        } catch (...) {
          valid = word_tail(m, addr, a.bytes);
          if (!valid) throw;
          store_bytes(after, valid);
        }
      } else {
        store_bytes(after, valid);
      }
    }
    return before;
  }

  // A 32-bit offset register's contribution to an address: as it is, or -- with gfx1250's SCALE_OFFSET -- as a
  // signed number times the size of what is moved.
  static uint64_t scaled_offset(const Inst& in, uint32_t reg, uint32_t bytes) {
    if (!in.scale_offset) return reg;
    return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(reg)) * bytes);
  }

  // The lanes from `lane` (whose address is `addr`) that are active and take consecutive addresses, `run_words` whole words
  // each, moved with one call to the memory manager (MemoryManager::load_run / store_run, or the quad calls where each lane
  // moves sixteen aligned bytes, which are one access): what lane by lane would do -- every aligned word or pair still one
  // atomic access, in lane order. Returns how many lanes it did, 0 having done nothing: fewer than two, or the memory
  // manager refusing (a fault armed, a host mapping, a run not inside one allocation, misaligned), and the lanes then go one
  // at a time and meet any error where they would. For a load `words` gets the last lane's words (what a lane that reads
  // the same address next takes). Out of line, so the lane loop of global_access stays as small as it was.
  [[gnu::noinline]] uint32_t memory_run(Wave& w, const Inst& in, bool load, uint32_t lane, uint64_t addr, uint32_t run_words,
                                        uint32_t access_bytes, bool dup, uint32_t* words) {
    const uint32_t stride = 4 * run_words;
    uint32_t count = 1;
    uint64_t next = addr;   // (the address lane + count would have)
    // (The lane's address in a global access -- a 64-bit one in a register pair, or a scalar base with a 32-bit offset a lane -- with the scalar base read once -- nothing in the loop writes a scalar register -- and a
    // plain vector register read straight out of the file, as lane_src does.)
    const Operand& a0 = in.src[0];
    const bool direct = a0.kind == OperandKind::Vgpr && a0.sel == 6 && !dpp_operand;
    const uint64_t sbase = in.has_saddr ? scalar_field(w, in.saddr, true) : 0;
    const uint64_t imm = static_cast<uint64_t>(static_cast<int64_t>(in.offset));
    // (The lanes after this one that are active, with no gap: the run cannot go past the first that is off.)
    const uint64_t off_mask = ~(w.exec >> lane);
    const uint32_t reach = std::min<uint32_t>(off_mask ? static_cast<uint32_t>(__builtin_ctzll(off_mask)) : kLanes, kLanes - lane);
    if (direct && !in.scale_offset) {
      // The address registers as rows, and each lane's address compared with the one the run would give it.
      // (exec::amdrun::run_scan: the same lanes compared with the same sums, four to a vector where the low words cannot wrap round.)
      const uint32_t* const lo = w.vgpr[a0.index].data() + lane;
      if (in.has_saddr) {
        count = exec::amdrun::run_scan(lo, nullptr, reach, lo[0], stride);
      } else {
        const uint32_t* const hi = w.vgpr[a0.index + 1].data() + lane;
        count = exec::amdrun::run_scan(lo, hi, reach, addr - imm, stride);
      }
    } else {
      const auto address = [&](uint32_t l) -> uint64_t {
        if (in.has_saddr) return sbase + scaled_offset(in, direct ? w.vgpr[a0.index][l] : lane_src(w, a0, l), access_bytes) + imm;
        return (direct ? (w.vgpr[a0.index][l] | static_cast<uint64_t>(w.vgpr[a0.index + 1][l]) << 32) : lane_src64(w, a0, l)) + imm;
      };
      while (count < reach && address(lane + count) == (next += stride)) ++count;
    }
    if (count < 2 || dup) return 0;
    // (Not 16-byte aligned fours, where a pair is the biggest access.)
    const uint32_t unit = run_words == 1 ? 4 : addr % 8 == 0 && (run_words != 4 || addr % 16 != 0) ? 8 : 4;
    // (Sixteen-byte aligned fours are one access each, atomic as a whole: the quad calls make them so.)
    const bool quads = run_words == 4 && addr % 16 == 0;
    MemoryManager& m = at(addr);
    const Operand& data = load ? in.dst[0] : in.src[1];
    if (run_words == 1 && data.kind != OperandKind::Agpr) {
      // One word a lane in a vector register: the run is the register's row from this lane on, moved in place.
      uint32_t* row = w.vgpr[data.index].data() + lane;
      if (load) {
        if (!m.load_run(addr, row, uint64_t{4} * count, 4) && !m.load_host_run(addr, row, uint64_t{4} * count, 4)) return 0;
        words[0] = row[count - 1];
      } else if (!m.store_run(addr, row, uint64_t{4} * count, 4) && !m.store_host_run(addr, row, uint64_t{4} * count, 4)) {
        return 0;
      }
      return count;
    }
    alignas(16) uint32_t buf[kLanes * 4];
    if (load) {
      const bool done = quads ? m.load_quad_run(addr, count, reinterpret_cast<uint64_t*>(buf)) || m.load_host_run(addr, buf, uint64_t{stride} * count, 8)
                              : m.load_run(addr, buf, uint64_t{stride} * count, unit) || m.load_host_run(addr, buf, uint64_t{stride} * count, unit);
      if (!done) return 0;
      if (data.kind != OperandKind::Agpr) {   // (register k's row, a word of each lane's data in turn)
        for (uint32_t k = 0; k < run_words; ++k) {
          uint32_t* row = w.vgpr[data.index + k].data() + lane;
          for (uint32_t i = 0; i < count; ++i) row[i] = buf[i * run_words + k];
        }
      } else {
        for (uint32_t i = 0; i < count; ++i)
          for (uint32_t k = 0; k < run_words; ++k) set_word(w, in.dst[0], k, lane + i, buf[i * run_words + k]);
      }
      std::memcpy(words, buf + (count - 1) * run_words, 4 * run_words);
    } else {
      if (data.kind != OperandKind::Agpr) {
        for (uint32_t k = 0; k < run_words; ++k) {
          const uint32_t* row = w.vgpr[data.index + k].data() + lane;
          for (uint32_t i = 0; i < count; ++i) buf[i * run_words + k] = row[i];
        }
      } else {
        for (uint32_t i = 0; i < count; ++i)
          for (uint32_t k = 0; k < run_words; ++k) buf[i * run_words + k] = word(w, in.src[1], k, lane + i);
      }
      const bool done = quads ? m.store_quad_run(addr, count, reinterpret_cast<const uint64_t*>(buf)) || m.store_host_run(addr, buf, uint64_t{stride} * count, 8)
                              : m.store_run(addr, buf, uint64_t{stride} * count, unit) || m.store_host_run(addr, buf, uint64_t{stride} * count, unit);
      if (!done) return 0;
    }
    return count;
  }

  // The lanes from `lane` (whose address is `addr`) that are active and take consecutive addresses, a byte or a short each, moved with one
  // call to the memory manager (load_run / store_run with the element as the unit): what lane by lane would do, every element one access, in
  // lane order. A load widens each element into its lane of `row` (`sign`: sign-extended); `raw_last` gets the last lane's element, what a lane
  // that reads the same address next takes. Returns how many lanes it did, 0 having done nothing (fewer than two, or the memory manager
  // refusing: a fault armed, a host mapping, a run not inside one allocation, misaligned), and the lanes then go one at a time. The address of
  // lane l is `(hi ? hi[l] << 32 | lo[l] : lo[l]) + add`. Out of line, as memory_run is.
  [[gnu::noinline]] uint32_t narrow_run(Wave& w, bool load, uint32_t lane, uint64_t addr, uint32_t bytes, bool sign, const uint32_t* lo,
                                        const uint32_t* hi, uint64_t add, uint32_t* row, uint64_t* raw_last) {
    const uint64_t off_mask = ~(w.exec >> lane);
    const uint32_t reach = std::min<uint32_t>(off_mask ? static_cast<uint32_t>(__builtin_ctzll(off_mask)) : kLanes, kLanes - lane);
    uint32_t count = 1;
    uint64_t next = addr;
    if (hi) {
      for (; count < reach && ((static_cast<uint64_t>(hi[lane + count]) << 32 | lo[lane + count]) + add) == (next += bytes); ++count) {
      }
    } else {
      for (; count < reach && (lo[lane + count] + add) == (next += bytes); ++count) {
      }
    }
    if (count < 2) return 0;
    alignas(8) uint8_t buf[kLanes * 2];
    MemoryManager& m = at(addr);
    if (load) {
      if (!m.load_run(addr, buf, uint64_t{bytes} * count, bytes)) return 0;
      if (bytes == 1) {
        if (sign)
          for (uint32_t i = 0; i < count; ++i) row[lane + i] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(buf[i])));
        else
          for (uint32_t i = 0; i < count; ++i) row[lane + i] = buf[i];
        *raw_last = buf[count - 1];
      } else {
        uint16_t v = 0;
        for (uint32_t i = 0; i < count; ++i) {
          std::memcpy(&v, buf + 2 * i, 2);
          row[lane + i] = sign ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v))) : v;
        }
        *raw_last = v;
      }
      return count;
    }
    if (bytes == 1) {
      for (uint32_t i = 0; i < count; ++i) buf[i] = static_cast<uint8_t>(row[lane + i]);
    } else {
      for (uint32_t i = 0; i < count; ++i) {
        const uint16_t v = static_cast<uint16_t>(row[lane + i]);
        std::memcpy(buf + 2 * i, &v, 2);
      }
    }
    return m.store_run(addr, buf, uint64_t{bytes} * count, bytes) ? count : 0;
  }

  // `n` loads of `bytes` each (a warp's lanes), made together by MemoryManager::load_batch. Pairs (`bytes` 8) with an address on a 4-byte
  // boundary but not an 8-byte one -- the lanes of a stencil's load of two neighbouring floats, which the compiler makes one
  // global_load_dwordx2 -- are two word accesses where lane by lane (Machine::load_words) makes them, an aligned pair one 8-byte
  // access: so the aligned pairs go as one batch of 8-byte loads and the others as a batch of 4-byte loads, two words each. Nothing is
  // written to `vals` that the caller can see unless it all succeeded: false, as load_batch says it, having changed no register.
  bool store_wave(const uint64_t* addrs, uint32_t n, uint32_t bytes, const uint64_t* vals) {
    return mem.host_map_possible(addrs[0]) ? mem.host_store_batch(addrs, n, bytes, vals) || mem.store_batch(addrs, n, bytes, vals)
                                           : mem.store_batch(addrs, n, bytes, vals);
  }
  // One batch of loads, wherever the first address is: a host mapping's (managed and host memory, which load_batch declines after a
  // table lookup under a lock) is asked first.
  bool load_any(const uint64_t* addrs, uint32_t n, uint32_t bytes, uint64_t* vals) const {
    return mem.host_map_possible(addrs[0]) ? mem.host_load_batch(addrs, n, bytes, vals) || mem.load_batch(addrs, n, bytes, vals)
                                           : mem.load_batch(addrs, n, bytes, vals);
  }
  bool load_wave(const uint64_t* addrs, uint32_t n, uint32_t bytes, uint64_t* vals) const {
    if (load_any(addrs, n, bytes, vals)) return true;
    if (bytes != 8) return false;
    uint64_t bits = 0, odd = 0;
    for (uint32_t i = 0; i < n; ++i) bits |= addrs[i], odd |= addrs[i] & 4;
    if ((bits & 3) || !odd) return false;   // (declined for another reason, a wild address or a fault: the lanes one at a time say which)
    uint64_t a8[kLanes], v8[kLanes], a4[2 * kLanes], v4[2 * kLanes];
    uint32_t i8[kLanes], i4[kLanes], n8 = 0, n4 = 0;
    for (uint32_t i = 0; i < n; ++i) {
      if (!(addrs[i] & 7)) {
        a8[n8] = addrs[i], i8[n8++] = i;
      } else {
        a4[2 * n4] = addrs[i], a4[2 * n4 + 1] = addrs[i] + 4, i4[n4++] = i;
      }
    }
    if (n8 && !mem.load_batch(a8, n8, 8, v8)) return false;
    for (uint32_t c = 0; c < 2 * n4; c += kLanes)
      if (!mem.load_batch(a4 + c, std::min<uint32_t>(kLanes, 2 * n4 - c), 4, v4 + c)) return false;
    for (uint32_t k = 0; k < n8; ++k) vals[i8[k]] = v8[k];
    for (uint32_t k = 0; k < n4; ++k) vals[i4[k]] = v4[2 * k] | v4[2 * k + 1] << 32;
    return true;
  }

  // A whole wave's load whose addresses repeat (a kernel indexed by the thread's row and column: each row of the work-group reads one
  // address, or the wave's second half reads the first half's addresses): only the distinct ones are read, and the rest of the lanes take
  // the value of the lane they repeat. Two shapes, either or both:
  //  * runs: lanes 0 to 3 and the last four lanes each have one address; neighbouring lanes with one address are read once (the rule of
  //    wave_scalars for loads: a lane that follows a lane with the same address takes the value that lane got, applied before the read);
  //  * halves: a wave of 64 whose lanes 32..63 have the addresses of lanes 0..31, on one host thread only (no other thread writes between the
  //    two reads of an address, so they agree; with threads each lane would read for itself).
  // Returns 0, having done nothing, where neither shape is there; 1 with `vals` for every lane; -1 where the memory manager declined (the
  // lanes then go one at a time). The distinct addresses are what the whole wave's addresses are for the manager (the first lane's address is
  // the first lane's, the set of addresses the same), so it accepts and declines exactly as it would for the whole wave.
  [[gnu::noinline]] int load_wave_repeats(const uint64_t* addrs, uint32_t count, uint32_t bytes, uint64_t* vals) const {
    constexpr uint32_t kHalf = kLanes / 2;
    uint32_t h = count;
    if (count == kLanes) {
      // Each half of the wave at one address (a row of 32 reading one element): two reads. (The common shape, so it has a test of its own.)
      if (addrs[kHalf - 1] == addrs[0] && addrs[kLanes - 1] == addrs[kHalf] && exec::amdrun::all_equal(addrs, kHalf) &&
          exec::amdrun::all_equal(addrs + kHalf, kHalf)) {
        const uint64_t two[2] = {addrs[0], addrs[kHalf]};
        uint64_t got2[2];
        if (!load_wave(two, 2, bytes, got2)) return -1;
        for (uint32_t i = 0; i < kHalf; ++i) vals[i] = got2[0], vals[kHalf + i] = got2[1];
        return 1;
      }
      if (!conc() && std::memcmp(addrs, addrs + kHalf, sizeof(uint64_t) * kHalf) == 0) h = kHalf;
    }
    // (Runs of four or more at both ends: fewer would not pay for the pass.)
    const bool runs = h >= 4 && addrs[3] == addrs[0] && addrs[h - 1] == addrs[h - 4];
    if (h == count && !runs) return 0;
    if (!runs) {
      if (!load_wave(addrs, h, bytes, vals)) return -1;
    } else {
      uint64_t distinct[kLanes], got[kLanes];
      uint8_t at[kLanes];
      uint32_t d = 0;
      for (uint32_t i = 0; i < h; ++i) {
        d += i == 0 || addrs[i] != addrs[i - 1];
        distinct[d - 1] = addrs[i];
        at[i] = static_cast<uint8_t>(d - 1);
      }
      if (!load_wave(distinct, d, bytes, got)) return -1;
      for (uint32_t i = 0; i < h; ++i) vals[i] = got[at[i]];
    }
    for (uint32_t i = h; i < count; ++i) vals[i] = vals[i - h];
    return 1;
  }

  // A load of three words a lane (global_load_dwordx3: a stencil's three neighbours) for the active lanes from `from` on, made together:
  // lane by lane (Machine::load_words) makes each lane's three words an aligned pair and a word -- the pair first when the lane's address
  // is on an 8-byte boundary, the word first otherwise -- so every lane is one 8-byte access and one 4-byte access, and they go as two
  // batches. False, having changed no register, where the memory manager declines or an address is not on a word.
  [[gnu::noinline]] bool wave_load3(Wave& w, uint32_t from, const uint64_t* lane_addr, const Operand& dst) {
    uint64_t a8[kLanes], a4[kLanes], v8[kLanes], v4[kLanes], at[kLanes];
    uint32_t lanes[kLanes];
    uint32_t n = 0;
    uint64_t bits = 0;
    for (uint64_t m = w.exec >> from << from; m; m &= m - 1) {
      const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m));
      const uint64_t a = lane_addr[lane];
      bits |= a;
      at[n] = a, lanes[n++] = lane;
      const bool pair_first = !(a & 7);
      a8[n - 1] = pair_first ? a : a + 4;
      a4[n - 1] = pair_first ? a + 8 : a;
    }
    if (!n) return true;
    // (load_any: three words a lane of managed memory were declined here and read a lane at a time, Round sp70)
    if ((bits & 3) || !load_any(a8, n, 8, v8) || !load_any(a4, n, 4, v4)) return false;
    uint32_t* rows[3];
    rows_of(w, dst, 3, rows);
    uint32_t* const r0 = rows[0];
    uint32_t* const r1 = rows[1];
    uint32_t* const r2 = rows[2];
    uint32_t prev[3] = {};
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t got[3];
      if (!(at[i] & 7)) got[0] = static_cast<uint32_t>(v8[i]), got[1] = static_cast<uint32_t>(v8[i] >> 32), got[2] = static_cast<uint32_t>(v4[i]);
      else got[0] = static_cast<uint32_t>(v4[i]), got[1] = static_cast<uint32_t>(v8[i]), got[2] = static_cast<uint32_t>(v8[i] >> 32);
      // (Lanes of a load that follow a lane with the same address take the value that lane got, as the memo does one at a time.)
      if (i && at[i] == at[i - 1]) got[0] = prev[0], got[1] = prev[1], got[2] = prev[2];
      r0[lanes[i]] = got[0], r1[lanes[i]] = got[1], r2[lanes[i]] = got[2];
      prev[0] = got[0], prev[1] = got[1], prev[2] = got[2];
    }
    return true;
  }

  // A load of four words a lane (global_load_dwordx4) for the active lanes from `from` on, made together where the lanes' addresses are not
  // a run: lane by lane (Machine::load_words) makes a lane's four words one 16-byte access on a 16-byte boundary, two aligned pairs on the
  // other 8-byte boundary, and a word, an aligned pair and a word on a 4-byte one. Here the quad is two 8-byte loads, which hand back the
  // same words: only a thread that writes the quad at the same moment could tell, so the batch is made on one host thread only (not
  // conc()). Two batches (8-byte and 4-byte loads), as load_wave makes them. False, having changed no register, where the memory manager
  // declines or an address is not on a word.
  [[gnu::noinline]] bool wave_load4(Wave& w, uint32_t from, const uint64_t* lane_addr, const Operand& dst);

  // A store of three or four words a lane (global_store_dwordx3 / dwordx4) for the active lanes from `from` on, made together where the
  // lanes' addresses are not a run. Lane by lane (Machine::store_words) stores each lane's words one lane after the other; here the same
  // words go as one batch of 4-byte stores in that order (lane 0's words, then lane 1's, ...), so a byte two lanes both write ends as the
  // later lane's, whatever the sizes of the accesses were (only a thread that reads the quad at the same moment could tell a 16-byte
  // access from four 4-byte ones: not made under conc()). False, having changed nothing, where the memory manager declines or an
  // address is not on a word.
  [[gnu::noinline]] bool wave_store_words(Wave& w, uint32_t from, const uint64_t* lane_addr, const Operand& src, uint32_t words);

  // The active lanes from `from` on, each moving one scalar (a byte, a short, a word or a pair; `lane_addr[lane]` its address),
  // made together by the memory manager (MemoryManager::load_batch / store_batch): what lane by lane would do, one lookup for
  // the allocation instead of one a lane. A load puts each lane's value in `data` (`words` registers, or the one a byte or a short is
  // widened into, with `narrow`); a store reads it from there. Returns true having done every one of them, or false having done
  // nothing -- a fault armed, a host mapping, an address misaligned or outside the one allocation the first is in -- and the lanes
  // then go one at a time and meet any error where they would. Lanes of a load that follow a lane with the same address take the
  // value that lane got (the one-read-per-address rule of the load memo). Out of line, as memory_run is.
  [[gnu::noinline]] bool wave_scalars(Wave& w, bool store, uint32_t from, const uint64_t* lane_addr, const Operand& data,
                                      uint32_t words, const Narrow* narrow_by) {
    const uint32_t bytes = narrow_by ? narrow_by->bytes : 4 * words;
    uint64_t addrs_buf[kLanes], vals[kLanes];
    uint32_t lanes[kLanes];
    uint32_t n = 0;
    const uint64_t live = w.exec >> from << from;
    if (!live) return true;
    // Every lane from `from` to the last is active (a whole wave, the usual case): the addresses are the caller's row from `from` on,
    // and the lane of the i-th is from + i, so nothing needs gathering into a list first. The same lanes in the same order as below.
    const uint64_t whole = w.lanes >= kLanes ? ~uint64_t{0} : (uint64_t{1} << w.lanes) - 1;
    if (live == whole >> from << from) {
      const uint32_t count = w.lanes - from;
      const uint64_t* const addrs = lane_addr + from;
      uint32_t* rows[2];
      rows_of(w, data, words == 2 ? 2 : 1, rows);
      uint32_t* const row0 = rows[0] + from;
      uint32_t* const row1 = words == 2 ? rows[1] + from : row0;
      if (store) {
        if (words == 2) {
          for (uint32_t i = 0; i < count; ++i) vals[i] = row0[i] | uint64_t{row1[i]} << 32;
        } else {
          for (uint32_t i = 0; i < count; ++i) vals[i] = row0[i];
        }
        return store_wave(addrs, count, bytes, vals);
      }
      if (count > 1 && exec::amdrun::all_equal(addrs, count)) {
        // One address in every lane: every lane takes the value the first got (the rule below), so it is read once.
        if (!load_wave(addrs, 1, bytes, vals)) return false;
        for (uint32_t i = 1; i < count; ++i) vals[i] = vals[0];
      } else {
        const int again = load_wave_repeats(addrs, count, bytes, vals);
        if (again < 0) return false;
        if (!again) {
          if (!load_wave(addrs, count, bytes, vals)) return false;
          // (On one host thread nothing writes between two lanes' reads of an address, so they already agree: the copy is for threads.)
          if (conc() && exec::amdrun::any_adjacent_equal(addrs, count))
            for (uint32_t i = 1; i < count; ++i)
              if (addrs[i] == addrs[i - 1]) vals[i] = vals[i - 1];
        }
      }
      if (narrow_by) {
        const Narrow nb = *narrow_by;
        for (uint32_t i = 0; i < count; ++i) row0[i] = widen(vals[i], nb);
      } else if (words == 2) {
        for (uint32_t i = 0; i < count; ++i) row0[i] = static_cast<uint32_t>(vals[i]), row1[i] = static_cast<uint32_t>(vals[i] >> 32);
      } else {
        for (uint32_t i = 0; i < count; ++i) row0[i] = static_cast<uint32_t>(vals[i]);
      }
      return true;
    }
    for (uint64_t m = live; m; m &= m - 1) {
      const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m));
      addrs_buf[n] = lane_addr[lane], lanes[n++] = lane;
    }
    const uint64_t* const addrs = addrs_buf;
    uint32_t* rows[2];
    rows_of(w, data, words == 2 ? 2 : 1, rows);
    uint32_t* const row0 = rows[0];
    uint32_t* const row1 = words == 2 ? rows[1] : row0;
    if (store) {
      if (words == 2) {
        for (uint32_t i = 0; i < n; ++i) vals[i] = row0[lanes[i]] | uint64_t{row1[lanes[i]]} << 32;
      } else {
        for (uint32_t i = 0; i < n; ++i) vals[i] = row0[lanes[i]];
      }
      return store_wave(addrs, n, bytes, vals);
    }
    if (!load_wave(addrs, n, bytes, vals)) return false;
    if (conc() && exec::amdrun::any_adjacent_equal(addrs, n))
      for (uint32_t i = 1; i < n; ++i)
        if (addrs[i] == addrs[i - 1]) vals[i] = vals[i - 1];
    if (narrow_by) {
      const Narrow nb = *narrow_by;
      for (uint32_t i = 0; i < n; ++i) row0[lanes[i]] = widen(vals[i], nb);
    } else if (words == 2) {
      for (uint32_t i = 0; i < n; ++i) row0[lanes[i]] = static_cast<uint32_t>(vals[i]), row1[lanes[i]] = static_cast<uint32_t>(vals[i] >> 32);
    } else {
      for (uint32_t i = 0; i < n; ++i) row0[lanes[i]] = static_cast<uint32_t>(vals[i]);
    }
    return true;
  }

  // The active lanes from `from` on, each making the atomic `a` at `lane_addr[lane]`, together (MemoryManager::rmw_batch): lane by
  // lane in order, as they are one at a time, with one lookup for the allocation. Each lane's old value goes to the destination
  // register (where the instruction returns one) once they are made, or, for those made before a store that could not get host
  // memory, before the error leaves. False, having done nothing, where the memory manager declines (the lanes then go one at a time).
  [[gnu::noinline]] bool wave_atomics(Wave& w, const Inst& in, uint32_t from, const uint64_t* lane_addr, const AtomicOp& a) {
    uint64_t addrs[kLanes], v[kLanes], expected[kLanes], olds[kLanes];
    uint32_t lanes[kLanes];
    uint32_t n = 0;
    for (uint64_t m = w.exec >> from << from; m; m &= m - 1) {
      const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m));
      addrs[n] = lane_addr[lane];
      atomic_data(w, in, a, lane, &v[n], &expected[n]);
      lanes[n++] = lane;
    }
    const auto give_back = [&](size_t count) {
      if (in.dst.empty()) return;
      for (size_t i = 0; i < count; ++i) {
        if (a.bytes == 8) write_lane64(w, in.dst[0], lanes[i], olds[i]);
        else if (in.dst[0].kind == OperandKind::Vgpr && !narrow_dst) w.vgpr[in.dst[0].index][lanes[i]] = static_cast<uint32_t>(olds[i]);
        else write_lane(w, in.dst[0], lanes[i], static_cast<uint32_t>(olds[i]));
      }
    };
    size_t done = 0;
    bool made = false;
    try {
      made = mem.rmw_batch(addrs, n, a.bytes, [&](size_t i, uint64_t old) { return atomic_result(a, old, v[i], expected[i]); }, olds,
                           &done, conc());
    } catch (...) {
      give_back(done);
      throw;
    }
    if (made) give_back(n);
    return made;
  }

  void global_access(Wave& w, const Inst& in) {
    if (!w.exec) return;   // no lane to reach memory for
    const std::string& op = in.name;
    // What the instruction does is settled once, when it is decoded (Inst::mem; a flat access that reaches only the
    // device's memory comes here too, so it is read from the name past the segment, "load_dwordx4"); its lanes then each do it.
    gcn::MemFacts mem_scratch;
    const gcn::MemFacts& mf = gcn::mem_facts(in, mem_scratch);
    using Kind = gcn::MemKind;
    const Kind kind = mf.kind;
    const LoneRmw lone(*this, kind == Kind::Atomic);
    if (kind == Kind::AddTid) {
      // gfx1250: "RETURN_DATA.u32 = MEM[SGPR_ADDR[63:0] + INST_OFFSET[11:0].b64 + 64'B(laneID.i32 * 4)].u32" (CDNA5 ISA, GLOBAL_LOAD_ADDTID_B32), and the
      // store's likewise: a scalar base, the 12-bit offset, and four bytes a lane.
      const uint64_t base = scalar_field(w, in.saddr, true) + (static_cast<uint32_t>(in.offset) & 0xFFFu);
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        if (!(w.exec >> lane & 1)) continue;
        const uint64_t at = base + 4 * uint64_t{lane};
        if (!mf.body_store) write_lane(w, in.dst[0], lane, static_cast<uint32_t>(load(at, 4)));
        else store(at, 4, lane_src(w, in.src[0], lane));
      }
      return;
    }
    if (kind == Kind::Block) {
      // gfx1250: up to 32 consecutive dwords to or from consecutive registers, those M0's bits pick (the ISA lets a block
      // skip "holes" in memory and in the registers alike). A scaled offset is not modelled: the ISA does not say by what.
      if (in.scale_offset) throw Error::make(Err::Unsupported, op, " with a scaled offset, which this does not model");
      const bool loading = !mf.body_store;
      const Operand& address = in.src[0];
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        if (!(w.exec >> lane & 1)) continue;
        const uint64_t base = (in.has_saddr ? scalar_field(w, in.saddr, true) + lane_src(w, address, lane) : lane_src64(w, address, lane)) +
                              static_cast<uint64_t>(static_cast<int64_t>(in.offset));
        for (uint32_t i = 0; i < 32; ++i) {
          if (!((w.m0 >> i) & 1)) continue;
          if (loading) set_word(w, in.dst[0], i, lane, static_cast<uint32_t>(load(base + 4 * i, 4)));
          else store(base + 4 * i, 4, word(w, in.src[1], i, lane));
        }
      }
      return;
    }
    if (kind == Kind::Transpose) {
      const uint32_t bits = mf.transpose_bits;
      if (!transpose_ready(w, in)) return;
      const uint32_t n = transpose_bytes(bits);
      uint8_t raw[32][16] = {};
      for (uint32_t lane = 0; lane < 32; ++lane) {
        uint32_t words[kMaxWords];
        load_words(flat_address(w, in, lane, n), n / 4, words);
        std::memcpy(raw[lane], words, n);
      }
      transpose_regs(w, in, bits, raw);
      return;
    }
    const Half half = half_of(mf);
    const AtomicOp atomic = atomic_of(mf);
    const Narrow n = narrow_of(mf);
    const bool narrow_store = mf.body_store;
    if (kind == Kind::Prefetch) return;   // gfx1250's prefetch into the cache: there is none to warm
    if (kind == Kind::Unknown) throw Error::make(Err::Unsupported, "memory instruction ", op, " is decoded but not implemented");
    // Lanes of one load that read the same address read it once, as the card
    // reads it in one transaction: the compiler counts on a wave-uniform
    // address giving every lane the same value (it branches the whole wave
    // on it), and lane by lane, another work-group's store landing between
    // two lanes gave them different ones -- unsafeAtomicMax's compare-and-
    // swap loop then left lanes that never swapped holding the old value.
    uint64_t memo_addr = 0;
    bool memo = false;
    uint32_t memo_words[kMaxWords];
    uint64_t memo_value = 0;
    const auto load_once = [&](uint64_t addr, uint32_t bytes) {
      if (!memo || memo_addr != addr) memo_value = load(addr, bytes), memo_addr = addr, memo = true;
      return memo_value;
    };
    // gfx1250's SCALE_OFFSET multiplies the 32-bit offset register by what the access moves.
    const uint32_t access_bytes = kind == Kind::Narrow    ? n.bytes
                                  : kind == Kind::HalfReg ? half.bytes
                                  : kind == Kind::Load    ? 4 * in.dst[0].width
                                  : kind == Kind::Store   ? 4 * in.src[1].width
                                  : kind == Kind::StoreHi16 ? 2
                                                            : atomic.bytes;
    // (The scalar base is the same for every lane, and nothing in the loop writes a scalar register; EXEC is not
    // zero here, so a base that cannot be read was going to fail on the first lane just the same.)
    const uint64_t saddr_base = in.has_saddr ? scalar_field(w, in.saddr, true) : 0;
    // A run of active lanes with consecutive addresses, each moving the same whole words, goes to memory as one
    // call (memory_run, below); a refused try, or no run, turns it off for the rest of the instruction.
    const uint32_t run_words = kind == Kind::Load ? in.dst[0].width : kind == Kind::Store ? in.src[1].width : 0;
    bool try_runs = (run_words == 1 || run_words == 2 || run_words == 4) && d.peers.empty() && runs_on;
    // (The address register read straight out of the file where it is a plain vector register, as lane_src does.)
    const Operand& a0 = in.src[0];
    const bool a0_vgpr = a0.kind == OperandKind::Vgpr && a0.sel == 6 && !dpp_operand;
    // The lanes that make no run go to memory together (wave_scalars), once: a word or a pair a lane, or a byte or a short, where the
    // registers are plain vector ones.
    bool try_batch = d.peers.empty() && runs_on &&
                     (kind == Kind::Load ? run_words <= 2
                      : kind == Kind::Store ? run_words <= 2
                      : kind == Kind::Narrow ? (narrow_store ? in.src[1].kind == OperandKind::Vgpr && in.src[1].sel == 6 && !dpp_operand
                                                             : in.dst[0].kind == OperandKind::Vgpr && !narrow_dst)
                                             : false);
    // A byte or a short a lane on consecutive addresses goes to memory as one call (narrow_run), as a run of words does.
    bool try_nruns = try_batch && kind == Kind::Narrow && a0_vgpr && !in.scale_offset;
    // An atomic's lanes go to memory together (wave_atomics), once, where the lanes can take turns without a lock.
    bool try_atomics = kind == Kind::Atomic && d.peers.empty() && runs_on && (!conc() || lock_free);
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (!(w.exec >> lane & 1)) continue;
      // The address is a 64-bit one in a register pair, or a scalar base with
      // a 32-bit offset per lane.
      const uint64_t offset_reg = in.has_saddr ? scaled_offset(in, a0_vgpr ? w.vgpr[a0.index][lane] : lane_src(w, a0, lane), access_bytes) : 0;
      const uint64_t addr = (in.has_saddr ? saddr_base + offset_reg
                             : a0_vgpr    ? (w.vgpr[a0.index][lane] | static_cast<uint64_t>(w.vgpr[a0.index + 1][lane]) << 32)
                                          : lane_src64(w, a0, lane)) +
                            static_cast<uint64_t>(static_cast<int64_t>(in.offset));
      if (try_runs) {
        // (A load whose first address the lane before it just read takes the value that read had: not a run.)
        const uint32_t made = memory_run(w, in, kind == Kind::Load, lane, addr, run_words, access_bytes,
                                         kind == Kind::Load && memo && memo_addr == addr, memo_words);
        if (made) {
          if (kind == Kind::Load) memo_addr = addr + uint64_t{4 * run_words} * (made - 1), memo = true;
          lane += made - 1;
          continue;
        }
        try_runs = false;
      }
      if (try_nruns) {
        uint64_t raw = 0;
        const Operand& data = narrow_store ? in.src[1] : in.dst[0];
        const uint32_t made = memo && !narrow_store && memo_addr == addr
                                  ? 0
                                  : narrow_run(w, !narrow_store, lane, addr, n.bytes, n.sign, w.vgpr[a0.index].data(),
                                               in.has_saddr ? nullptr : w.vgpr[a0.index + 1].data(),
                                               (in.has_saddr ? saddr_base : 0) + static_cast<uint64_t>(static_cast<int64_t>(in.offset)),
                                               w.vgpr[data.index].data(), &raw);
        if (made) {
          if (!narrow_store) memo_value = raw, memo_addr = addr + uint64_t{n.bytes} * (made - 1), memo = true;
          lane += made - 1;
          continue;
        }
        try_nruns = false;
      }
      if (try_atomics) {
        try_atomics = false;
        uint64_t lane_addr[kLanes];
        for (uint64_t m = w.exec >> lane << lane; m; m &= m - 1) {
          const uint32_t l = static_cast<uint32_t>(__builtin_ctzll(m));
          lane_addr[l] = (in.has_saddr ? saddr_base + scaled_offset(in, a0_vgpr ? w.vgpr[a0.index][l] : lane_src(w, a0, l), access_bytes)
                          : a0_vgpr    ? (w.vgpr[a0.index][l] | static_cast<uint64_t>(w.vgpr[a0.index + 1][l]) << 32)
                                       : lane_src64(w, a0, l)) +
                         static_cast<uint64_t>(static_cast<int64_t>(in.offset));
        }
        if (wave_atomics(w, in, lane, lane_addr, atomic)) return;
      }
      if (try_batch && (kind != Kind::Load || !memo)) {
        try_batch = false;
        uint64_t lane_addr[kLanes];
        for (uint64_t m = w.exec >> lane << lane; m; m &= m - 1) {
          const uint32_t l = static_cast<uint32_t>(__builtin_ctzll(m));
          lane_addr[l] = (in.has_saddr ? saddr_base + scaled_offset(in, a0_vgpr ? w.vgpr[a0.index][l] : lane_src(w, a0, l), access_bytes)
                          : a0_vgpr    ? (w.vgpr[a0.index][l] | static_cast<uint64_t>(w.vgpr[a0.index + 1][l]) << 32)
                                       : lane_src64(w, a0, l)) +
                         static_cast<uint64_t>(static_cast<int64_t>(in.offset));
        }
        if (kind == Kind::Narrow ? wave_scalars(w, narrow_store, lane, lane_addr, narrow_store ? in.src[1] : in.dst[0], 1, &n)
                                 : wave_scalars(w, kind == Kind::Store, lane, lane_addr, kind == Kind::Store ? in.src[1] : in.dst[0], run_words, nullptr))
          return;
      }
      switch (kind) {
        case Kind::Narrow:
          if (narrow_store) {
            const Operand& data = in.src[1];
            store(addr, n.bytes, data.kind == OperandKind::Vgpr && data.sel == 6 && !dpp_operand ? w.vgpr[data.index][lane] : lane_src(w, data, lane));
          } else {
            const Operand& dst = in.dst[0];
            const uint32_t v = widen(load_once(addr, n.bytes), n);
            if (dst.kind == OperandKind::Vgpr && !narrow_dst) w.vgpr[dst.index][lane] = v;
            else write_lane(w, dst, lane, v);
          }
          break;
        case Kind::Load: {
          // One word, or two, or four: a register each, in order.
          if (in.dst[0].width > kMaxWords) throw Error::make(Err::Unsupported, "memory instruction ", op, " moves more than 16 words");
          if (!memo || memo_addr != addr) {
            load_words(addr, in.dst[0].width, memo_words);
            memo_addr = addr, memo = true;
          }
          for (uint32_t k = 0; k < in.dst[0].width; ++k) set_word(w, in.dst[0], k, lane, memo_words[k]);
          break;
        }
        case Kind::Store: {
          uint32_t words[kMaxWords];
          if (in.src[1].width > kMaxWords) throw Error::make(Err::Unsupported, "memory instruction ", op, " moves more than 16 words");
          for (uint32_t k = 0; k < in.src[1].width; ++k) words[k] = word(w, in.src[1], k, lane);
          store_words(addr, in.src[1].width, words);
          break;
        }
        case Kind::StoreHi16:
          store(addr, 2, lane_src(w, in.src[1], lane) >> 16);
          break;
        case Kind::HalfReg:
          if (half.store) store(addr, half.bytes, half_store(lane_src(w, in.src[1], lane), half));
          else write_half_load(w, in, in.dst[0], lane, half_load(load_once(addr, half.bytes), half), half);
          break;
        case Kind::Atomic: {
          // Lane by lane, which is what makes these atomic within a wave:
          // every lane's turn lands, whatever order they come in, and each is
          // told what it found.
          uint64_t v = 0, expected = 0;
          atomic_data(w, in, atomic, lane, &v, &expected);
          const uint64_t before = atomic_rmw(addr, atomic, v, expected);
          if (!in.dst.empty()) {
            if (atomic.bytes == 8) write_lane64(w, in.dst[0], lane, before);
            else if (in.dst[0].kind == OperandKind::Vgpr && !narrow_dst) w.vgpr[in.dst[0].index][lane] = static_cast<uint32_t>(before);
            else write_lane(w, in.dst[0], lane, static_cast<uint32_t>(before));
          }
          break;
        }
        // (Handled above, before the lanes: -Wswitch wants them named.)
        case Kind::Unknown:
        case Kind::Prefetch:
        case Kind::Block:
        case Kind::Transpose:
        case Kind::AddTid:
          break;
      }
    }
  }

  // Which lane a lane reads its first source from, when the instruction says
  // another lane's. A row is sixteen lanes and a bank is four of those; a
  // shift, a rotate or a mirror stays inside its row, and the two broadcasts
  // carry the last lane of a row into the rows above it. False where there is
  // no such lane.
  //
  // The direction is not a guess: the sequence a wave adds itself up with
  // shifts by one, two, four and eight and ends with the total in the last
  // lane, which only comes out if each lane reads the lane below it.
  static bool dpp_source(uint32_t ctrl, uint32_t lane, uint32_t* from) {
    const uint32_t row = lane & ~15u, in_row = lane & 15u;
    if (ctrl <= 0xFF) {   // four lanes choosing among their own four
      *from = (lane & ~3u) + ((ctrl >> (2 * (lane & 3))) & 3);
      return true;
    }
    if (ctrl >= 0x101 && ctrl <= 0x10F) {   // row_shl: the lane above
      const uint32_t n = ctrl - 0x100;
      if (in_row + n > 15) return false;
      *from = row + in_row + n;
      return true;
    }
    if (ctrl >= 0x111 && ctrl <= 0x11F) {   // row_shr: the lane below
      const uint32_t n = ctrl - 0x110;
      if (n > in_row) return false;
      *from = row + in_row - n;
      return true;
    }
    if (ctrl >= 0x121 && ctrl <= 0x12F) {   // row_ror: the same, wrapping
      const uint32_t n = ctrl - 0x120;
      *from = row + ((in_row + 16 - n) & 15);
      return true;
    }
    // GCN's shifts and rotates of the whole wave by one lane (gone from RDNA):
    // wave_shl reads the lane above, wave_shr the lane below, as the row forms do.
    if (ctrl == 0x130) {   // wave_shl:1
      if (lane == kLanes - 1) return false;
      *from = lane + 1;
      return true;
    }
    if (ctrl == 0x134) {   // wave_rol:1
      *from = (lane + 1) % kLanes;
      return true;
    }
    if (ctrl == 0x138) {   // wave_shr:1
      if (lane == 0) return false;
      *from = lane - 1;
      return true;
    }
    if (ctrl == 0x13C) {   // wave_ror:1
      *from = (lane + kLanes - 1) % kLanes;
      return true;
    }
    if (ctrl == 0x140) {   // the row reversed
      *from = row + (15 - in_row);
      return true;
    }
    if (ctrl == 0x141) {   // each half of the row reversed
      *from = (lane & ~7u) + (7 - (lane & 7));
      return true;
    }
    if (ctrl == 0x142) {   // the last lane of the row below
      if (lane < 16) return false;
      *from = row - 1;
      return true;
    }
    if (ctrl == 0x143) {   // the last lane of the half of the wave below
      if (lane < 32) return false;
      *from = (lane & ~31u) - 1;
      return true;
    }
    if (ctrl >= 0x150 && ctrl <= 0x15F) {   // row_share (gfx90a's row_newbcast): lane n of the row
      *from = row + (ctrl - 0x150);
      return true;
    }
    if (ctrl >= 0x160 && ctrl <= 0x16F) {   // row_xmask: the lane of the row n away by XOR
      *from = row + (in_row ^ (ctrl - 0x160));
      return true;
    }
    throw Error::make(Err::Unsupported, "a cross-lane instruction reading across the whole wave rather than "
                                        "within a row, which this decodes but does not model");
  }

  // What each lane's first source comes to, and which lanes the instruction
  // writes at all: a row and a bank mask say which, and bound_ctrl says
  // whether a lane with no lane to read gets a zero or is left alone.
  uint64_t dpp_shuffle(const Wave& w, const Inst& in, std::array<uint32_t, kLanes>& values) {
    const Operand& o = in.src[0];
    uint64_t writes = 0;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      values[lane] = 0;
      if (!(w.exec >> lane & 1)) continue;
      if (in.dpp8) {
        // DPP8: a lane takes any of the eight lanes of its group (three bits of dpp_ctrl for each), and a lane that is
        // off supplies a zero -- or, with FI, what it holds. Every lane that is on is written.
        const uint32_t from8 = (lane & ~7u) + ((in.dpp_ctrl >> (3 * (lane & 7))) & 7);
        values[lane] = in.fi || ((w.exec >> from8) & 1) ? w.vgpr[o.index][from8] : 0u;
        writes |= uint64_t{1} << lane;
        continue;
      }
      if (!((in.row_mask >> (lane >> 4)) & 1)) continue;
      if (!((in.bank_mask >> ((lane >> 2) & 3)) & 1)) continue;
      uint32_t from = 0;
      // (RDNA's FI reads a lane that is off as though it were on.)
      const bool there = dpp_source(in.dpp_ctrl, lane, &from) && (in.fi || ((w.exec >> from) & 1));
      if (!there && !in.bound_ctrl) continue;   // nothing to read, and nothing written
      values[lane] = there ? w.vgpr[o.index][from] : 0u;
      writes |= uint64_t{1} << lane;
    }
    return writes;
  }

  // The matrix instructions: D = A x B + C over the whole wave, with each
  // matrix spread across the 64 lanes -- or, for the multi-block forms,
  // several such products side by side, a block to a group of lanes. For a
  // block M rows by N columns with K in the product, lane l of the lanes a
  // block has, and g = l / M the group of M lanes it is in:
  //   A: row l % M, the K / groups values of k from g * (K / groups) on;
  //   B: column l % N, the same k;
  //   C and D: column l % N, and the rows given by out_row below.
  // For v_mfma_f32_16x16x16_f16 that arrangement is checked, not assumed:
  // rocWMMA -- AMD's library whose loads and stores put each element where
  // the hardware expects it -- is run through this and compared with the
  // same product worked out in C. The float and double forms are checked
  // through rocBLAS's GEMMs against a GEMM done on the host.
  //
  // Each output's products and addend are summed in double (or, for the
  // double forms, fused in order) and rounded once. Where every partial sum
  // is exact any order gives the same answer; where it is not, a card may
  // round differently. A wave with lanes switched off is refused: the
  // instruction works on all 64 at once, and what a card does with some of
  // them off is not something this can check.
  struct MatrixShape {
    uint32_t m, n, k, blocks;
    char in, out;   // 'h' a half, 'b' a bfloat16, 'c' a signed byte, 'e' an fp8, 'g' a bf8,
                    // 'f' a float, 'F' an xf32 (a float with a 10-bit mantissa), 'd' a double, 'i' an int32
    char in_b = 0;  // B's type, where it is not A's
    char lay = 0;   // 1: gfx950's v_mfma_f64_4x4x4_4b_f64 output layout (an MI350X: D[b,i,j] is in lane j + 4 * b + 16 * i, not j + 4 * i + 16 * b)
  };
  // The shape for this target (the one form whose layout differs from the guide's is f64 4x4x4_4b, on gfx942 (MI300X) and gfx950 (MI350X) alike).
  const MatrixShape* for_target(const MatrixShape* s) const {
    static const MatrixShape f64_4x4x4_4b_gfx950{4, 4, 4, 4, 'd', 'd', 0, 1};
    return s && s->out == 'd' && s->m == 4 && (target() == gcn::Target::Gfx950 || target() == gcn::Target::Gfx942) ? &f64_4x4x4_4b_gfx950 : s;
  }
  static const MatrixShape* matrix_shape(const OpName& op) {
    static const MatrixShape f16_16x16x16{16, 16, 16, 1, 'h', 'f'}, f32_16x16x4{16, 16, 4, 1, 'f', 'f'},
        f32_32x32x2{32, 32, 2, 1, 'f', 'f'}, f32_16x16x1_4b{16, 16, 1, 4, 'f', 'f'},
        f32_4x4x1_16b{4, 4, 1, 16, 'f', 'f'}, f32_32x32x1_2b{32, 32, 1, 2, 'f', 'f'}, f64_16x16x4{16, 16, 4, 1, 'd', 'd'},
        f64_4x4x4_4b{4, 4, 4, 4, 'd', 'd'},
        bf16_16x16x16{16, 16, 16, 1, 'b', 'f'}, f16_32x32x8{32, 32, 8, 1, 'h', 'f'},
        bf16_32x32x8{32, 32, 8, 1, 'b', 'f'}, i8_32x32x16{32, 32, 16, 1, 'c', 'i'},
        f16_4x4x4_16b{4, 4, 4, 16, 'h', 'f'}, bf16_4x4x4_16b{4, 4, 4, 16, 'b', 'f'},
        xf32_16x16x8{16, 16, 8, 1, 'F', 'f'}, xf32_32x32x4{32, 32, 4, 1, 'F', 'f'},
        f16_16x16x4_4b{16, 16, 4, 4, 'h', 'f'}, bf16_16x16x4_4b{16, 16, 4, 4, 'b', 'f'},
        i8_16x16x32{16, 16, 32, 1, 'c', 'i'}, f8_16x16x32[4] = {{16, 16, 32, 1, 'g', 'f', 'g'},
                                                                 {16, 16, 32, 1, 'g', 'f', 'e'},
                                                                 {16, 16, 32, 1, 'e', 'f', 'g'},
                                                                 {16, 16, 32, 1, 'e', 'f', 'e'}},
        f8_32x32x16[4] = {{32, 32, 16, 1, 'g', 'f', 'g'},
                          {32, 32, 16, 1, 'g', 'f', 'e'},
                          {32, 32, 16, 1, 'e', 'f', 'g'},
                          {32, 32, 16, 1, 'e', 'f', 'e'}};
    // The 8-bit float forms, named for A's type then B's.
    switch (op.hash()) {
  case "v_mfma_f32_16x16x32_bf8_bf8"_op.hash:
    if (!(op == "v_mfma_f32_16x16x32_bf8_bf8"_op)) goto L_ladder_4;
    {return &f8_16x16x32[0];}
    break;
  case "v_mfma_f32_16x16x32_bf8_fp8"_op.hash:
    if (!(op == "v_mfma_f32_16x16x32_bf8_fp8"_op)) goto L_ladder_4;
    {return &f8_16x16x32[1];}
    break;
  case "v_mfma_f32_16x16x32_fp8_bf8"_op.hash:
    if (!(op == "v_mfma_f32_16x16x32_fp8_bf8"_op)) goto L_ladder_4;
    {return &f8_16x16x32[2];}
    break;
  case "v_mfma_f32_16x16x32_fp8_fp8"_op.hash:
    if (!(op == "v_mfma_f32_16x16x32_fp8_fp8"_op)) goto L_ladder_4;
    {return &f8_16x16x32[3];}
    break;
  case "v_mfma_f32_32x32x16_bf8_bf8"_op.hash:
    if (!(op == "v_mfma_f32_32x32x16_bf8_bf8"_op)) goto L_ladder_4;
    {return &f8_32x32x16[0];}
    break;
  case "v_mfma_f32_32x32x16_bf8_fp8"_op.hash:
    if (!(op == "v_mfma_f32_32x32x16_bf8_fp8"_op)) goto L_ladder_4;
    {return &f8_32x32x16[1];}
    break;
  case "v_mfma_f32_32x32x16_fp8_bf8"_op.hash:
    if (!(op == "v_mfma_f32_32x32x16_fp8_bf8"_op)) goto L_ladder_4;
    {return &f8_32x32x16[2];}
    break;
  case "v_mfma_f32_32x32x16_fp8_fp8"_op.hash:
    if (!(op == "v_mfma_f32_32x32x16_fp8_fp8"_op)) goto L_ladder_4;
    {return &f8_32x32x16[3];}
    break;
  case "v_mfma_f32_16x16x16_f16"_op.hash:
    if (!(op == "v_mfma_f32_16x16x16_f16"_op)) goto L_ladder_4;
    {return &f16_16x16x16;}
    break;
  // The reduced-precision float forms (gfx940 to gfx942): a float's mantissa cut to 10 bits.
  case "v_mfma_f32_16x16x8_xf32"_op.hash:
    if (!(op == "v_mfma_f32_16x16x8_xf32"_op)) goto L_ladder_4;
    {return &xf32_16x16x8;}
    break;
  case "v_mfma_f32_32x32x4_xf32"_op.hash:
    if (!(op == "v_mfma_f32_32x32x4_xf32"_op)) goto L_ladder_4;
    {return &xf32_32x32x4;}
    break;
  case "v_mfma_f32_16x16x4_f32"_op.hash:
    if (!(op == "v_mfma_f32_16x16x4_f32"_op)) goto L_ladder_4;
    {return &f32_16x16x4;}
    break;
  case "v_mfma_f32_32x32x2_f32"_op.hash:
    if (!(op == "v_mfma_f32_32x32x2_f32"_op)) goto L_ladder_4;
    {return &f32_32x32x2;}
    break;
  case "v_mfma_f32_16x16x1_4b_f32"_op.hash:
    if (!(op == "v_mfma_f32_16x16x1_4b_f32"_op)) goto L_ladder_4;
    {return &f32_16x16x1_4b;}
    break;
  case "v_mfma_f32_4x4x1_16b_f32"_op.hash:
    if (!(op == "v_mfma_f32_4x4x1_16b_f32"_op)) goto L_ladder_4;
    {return &f32_4x4x1_16b;}
    break;
  case "v_mfma_f32_32x32x1_2b_f32"_op.hash:
    if (!(op == "v_mfma_f32_32x32x1_2b_f32"_op)) goto L_ladder_4;
    {return &f32_32x32x1_2b;}
    break;
  case "v_mfma_f64_16x16x4_f64"_op.hash:
    if (!(op == "v_mfma_f64_16x16x4_f64"_op)) goto L_ladder_4;
    {return &f64_16x16x4;}
    break;
  case "v_mfma_f64_4x4x4_4b_f64"_op.hash:
    if (!(op == "v_mfma_f64_4x4x4_4b_f64"_op)) goto L_ladder_4;
    {return &f64_4x4x4_4b;}
    break;
  case "v_mfma_f32_16x16x16_bf16"_op.hash:
    if (!(op == "v_mfma_f32_16x16x16_bf16"_op)) goto L_ladder_4;
    {return &bf16_16x16x16;}
    break;
  default: L_ladder_4: break;
}
    // gfx950's, with K doubled.
    static const MatrixShape f16_16x16x32{16, 16, 32, 1, 'h', 'f'}, f16_32x32x16{32, 32, 16, 1, 'h', 'f'},
        bf16_16x16x32{16, 16, 32, 1, 'b', 'f'}, bf16_32x32x16{32, 32, 16, 1, 'b', 'f'},
        i8_16x16x64{16, 16, 64, 1, 'c', 'i'}, i8_32x32x32{32, 32, 32, 1, 'c', 'i'},
        // 'x': a small float whose format the instruction's CBSZ or BLGP names.
        f8f6f4_16x16x128{16, 16, 128, 1, 'x', 'f', 'x'}, f8f6f4_32x32x64{32, 32, 64, 1, 'x', 'f', 'x'};
    // gfx90a's, which gfx940 dropped: int8 with K of 8 and 16, and bfloat16s
    // two to a lane.
    static const MatrixShape i8_32x32x8{32, 32, 8, 1, 'c', 'i'}, i8_16x16x16{16, 16, 16, 1, 'c', 'i'},
        bf16_32x32x2{32, 32, 2, 2, 'b', 'f'}, bf16_16x16x2{16, 16, 2, 4, 'b', 'f'},
        bf16_4x4x2{4, 4, 2, 16, 'b', 'f'}, bf16_32x32x4{32, 32, 4, 1, 'b', 'f'}, bf16_16x16x8{16, 16, 8, 1, 'b', 'f'},
        bf16_32x32x4_2b{32, 32, 4, 2, 'b', 'f'};
    static const MatrixShape f16_32x32x4_2b{32, 32, 4, 2, 'h', 'f'}, i8_32x32x4_2b{32, 32, 4, 2, 'c', 'i'},
        i8_16x16x4_4b{16, 16, 4, 4, 'c', 'i'}, i8_4x4x4_16b{4, 4, 4, 16, 'c', 'i'};
    switch (op.hash()) {
  case "v_mfma_f32_32x32x4_2b_f16"_op.hash:
    if (!(op == "v_mfma_f32_32x32x4_2b_f16"_op)) goto L_ladder_3;
    {return &f16_32x32x4_2b;}
    break;
  case "v_mfma_i32_32x32x4_2b_i8"_op.hash:
    if (!(op == "v_mfma_i32_32x32x4_2b_i8"_op)) goto L_ladder_3;
    {return &i8_32x32x4_2b;}
    break;
  case "v_mfma_i32_16x16x4_4b_i8"_op.hash:
    if (!(op == "v_mfma_i32_16x16x4_4b_i8"_op)) goto L_ladder_3;
    {return &i8_16x16x4_4b;}
    break;
  case "v_mfma_i32_4x4x4_16b_i8"_op.hash:
    if (!(op == "v_mfma_i32_4x4x4_16b_i8"_op)) goto L_ladder_3;
    {return &i8_4x4x4_16b;}
    break;
  case "v_mfma_i32_32x32x8_i8"_op.hash:
    if (!(op == "v_mfma_i32_32x32x8_i8"_op)) goto L_ladder_3;
    {return &i8_32x32x8;}
    break;
  case "v_mfma_i32_16x16x16_i8"_op.hash:
    if (!(op == "v_mfma_i32_16x16x16_i8"_op)) goto L_ladder_3;
    {return &i8_16x16x16;}
    break;
  case "v_mfma_f32_32x32x2bf16"_op.hash:
    if (!(op == "v_mfma_f32_32x32x2bf16"_op)) goto L_ladder_3;
    {return &bf16_32x32x2;}
    break;
  case "v_mfma_f32_16x16x2bf16"_op.hash:
    if (!(op == "v_mfma_f32_16x16x2bf16"_op)) goto L_ladder_3;
    {return &bf16_16x16x2;}
    break;
  case "v_mfma_f32_4x4x2bf16"_op.hash:
    if (!(op == "v_mfma_f32_4x4x2bf16"_op)) goto L_ladder_3;
    {return &bf16_4x4x2;}
    break;
  case "v_mfma_f32_32x32x4bf16"_op.hash:
    if (!(op == "v_mfma_f32_32x32x4bf16"_op)) goto L_ladder_3;
    {return &bf16_32x32x4;}
    break;
  case "v_mfma_f32_16x16x8bf16"_op.hash:
    if (!(op == "v_mfma_f32_16x16x8bf16"_op)) goto L_ladder_3;
    {return &bf16_16x16x8;}
    break;
  case "v_mfma_f32_32x32x4_2b_bf16"_op.hash:
    if (!(op == "v_mfma_f32_32x32x4_2b_bf16"_op)) goto L_ladder_3;
    {return &bf16_32x32x4_2b;}
    break;
  case "v_mfma_i32_16x16x64_i8"_op.hash:
    if (!(op == "v_mfma_i32_16x16x64_i8"_op)) goto L_ladder_3;
    {return &i8_16x16x64;}
    break;
  case "v_mfma_i32_32x32x32_i8"_op.hash:
    if (!(op == "v_mfma_i32_32x32x32_i8"_op)) goto L_ladder_3;
    {return &i8_32x32x32;}
    break;
  case "v_mfma_f32_16x16x128_f8f6f4"_op.hash:
    if (!(op == "v_mfma_f32_16x16x128_f8f6f4"_op)) goto L_ladder_3;
    {return &f8f6f4_16x16x128;}
    break;
  case "v_mfma_f32_32x32x64_f8f6f4"_op.hash:
    if (!(op == "v_mfma_f32_32x32x64_f8f6f4"_op)) goto L_ladder_3;
    {return &f8f6f4_32x32x64;}
    break;
  case "v_mfma_f32_16x16x32_f16"_op.hash:
    if (!(op == "v_mfma_f32_16x16x32_f16"_op)) goto L_ladder_3;
    {return &f16_16x16x32;}
    break;
  case "v_mfma_f32_32x32x16_f16"_op.hash:
    if (!(op == "v_mfma_f32_32x32x16_f16"_op)) goto L_ladder_3;
    {return &f16_32x32x16;}
    break;
  case "v_mfma_f32_16x16x32_bf16"_op.hash:
    if (!(op == "v_mfma_f32_16x16x32_bf16"_op)) goto L_ladder_3;
    {return &bf16_16x16x32;}
    break;
  case "v_mfma_f32_32x32x16_bf16"_op.hash:
    if (!(op == "v_mfma_f32_32x32x16_bf16"_op)) goto L_ladder_3;
    {return &bf16_32x32x16;}
    break;
  case "v_mfma_f32_32x32x8_f16"_op.hash:
    if (!(op == "v_mfma_f32_32x32x8_f16"_op)) goto L_ladder_3;
    {return &f16_32x32x8;}
    break;
  case "v_mfma_f32_32x32x8_bf16"_op.hash:
    if (!(op == "v_mfma_f32_32x32x8_bf16"_op)) goto L_ladder_3;
    {return &bf16_32x32x8;}
    break;
  case "v_mfma_i32_32x32x16_i8"_op.hash:
    if (!(op == "v_mfma_i32_32x32x16_i8"_op)) goto L_ladder_3;
    {return &i8_32x32x16;}
    break;
  case "v_mfma_i32_16x16x32_i8"_op.hash:
    if (!(op == "v_mfma_i32_16x16x32_i8"_op)) goto L_ladder_3;
    {return &i8_16x16x32;}
    break;
  default: L_ladder_3: break;
}
    // The sparse forms, by the dense product each works out: A 2:4 sparse
    // along the K here, the lanes and output placed as a dense one's.
    static const MatrixShape f8_16x16x64[4] = {{16, 16, 64, 1, 'g', 'f', 'g'},
                                               {16, 16, 64, 1, 'g', 'f', 'e'},
                                               {16, 16, 64, 1, 'e', 'f', 'g'},
                                               {16, 16, 64, 1, 'e', 'f', 'e'}},
                             f8_32x32x32[4] = {{32, 32, 32, 1, 'g', 'f', 'g'},
                                               {32, 32, 32, 1, 'g', 'f', 'e'},
                                               {32, 32, 32, 1, 'e', 'f', 'g'},
                                               {32, 32, 32, 1, 'e', 'f', 'e'}},
                             f8_16x16x128[4] = {{16, 16, 128, 1, 'g', 'f', 'g'},
                                                {16, 16, 128, 1, 'g', 'f', 'e'},
                                                {16, 16, 128, 1, 'e', 'f', 'g'},
                                                {16, 16, 128, 1, 'e', 'f', 'e'}},
                             f8_32x32x64[4] = {{32, 32, 64, 1, 'g', 'f', 'g'},
                                               {32, 32, 64, 1, 'g', 'f', 'e'},
                                               {32, 32, 64, 1, 'e', 'f', 'g'},
                                               {32, 32, 64, 1, 'e', 'f', 'e'}},
                             f16_16x16x64{16, 16, 64, 1, 'h', 'f'}, f16_32x32x32{32, 32, 32, 1, 'h', 'f'},
                             bf16_16x16x64{16, 16, 64, 1, 'b', 'f'}, bf16_32x32x32{32, 32, 32, 1, 'b', 'f'},
                             i8_16x16x128{16, 16, 128, 1, 'c', 'i'}, i8_32x32x64{32, 32, 64, 1, 'c', 'i'};
    switch (op.hash()) {
  case "v_smfmac_f32_16x16x32_f16"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x32_f16"_op)) goto L_ladder_2;
    {return &f16_16x16x32;}
    break;
  case "v_smfmac_f32_32x32x16_f16"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x16_f16"_op)) goto L_ladder_2;
    {return &f16_32x32x16;}
    break;
  case "v_smfmac_f32_16x16x32_bf16"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x32_bf16"_op)) goto L_ladder_2;
    {return &bf16_16x16x32;}
    break;
  case "v_smfmac_f32_32x32x16_bf16"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x16_bf16"_op)) goto L_ladder_2;
    {return &bf16_32x32x16;}
    break;
  case "v_smfmac_i32_16x16x64_i8"_op.hash:
    if (!(op == "v_smfmac_i32_16x16x64_i8"_op)) goto L_ladder_2;
    {return &i8_16x16x64;}
    break;
  case "v_smfmac_i32_32x32x32_i8"_op.hash:
    if (!(op == "v_smfmac_i32_32x32x32_i8"_op)) goto L_ladder_2;
    {return &i8_32x32x32;}
    break;
  case "v_smfmac_f32_16x16x64_bf8_bf8"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x64_bf8_bf8"_op)) goto L_ladder_2;
    {return &f8_16x16x64[0];}
    break;
  case "v_smfmac_f32_16x16x64_bf8_fp8"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x64_bf8_fp8"_op)) goto L_ladder_2;
    {return &f8_16x16x64[1];}
    break;
  case "v_smfmac_f32_16x16x64_fp8_bf8"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x64_fp8_bf8"_op)) goto L_ladder_2;
    {return &f8_16x16x64[2];}
    break;
  case "v_smfmac_f32_16x16x64_fp8_fp8"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x64_fp8_fp8"_op)) goto L_ladder_2;
    {return &f8_16x16x64[3];}
    break;
  case "v_smfmac_f32_32x32x32_bf8_bf8"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x32_bf8_bf8"_op)) goto L_ladder_2;
    {return &f8_32x32x32[0];}
    break;
  case "v_smfmac_f32_32x32x32_bf8_fp8"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x32_bf8_fp8"_op)) goto L_ladder_2;
    {return &f8_32x32x32[1];}
    break;
  case "v_smfmac_f32_32x32x32_fp8_bf8"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x32_fp8_bf8"_op)) goto L_ladder_2;
    {return &f8_32x32x32[2];}
    break;
  case "v_smfmac_f32_32x32x32_fp8_fp8"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x32_fp8_fp8"_op)) goto L_ladder_2;
    {return &f8_32x32x32[3];}
    break;
  case "v_smfmac_f32_16x16x64_f16"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x64_f16"_op)) goto L_ladder_2;
    {return &f16_16x16x64;}
    break;
  case "v_smfmac_f32_32x32x32_f16"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x32_f16"_op)) goto L_ladder_2;
    {return &f16_32x32x32;}
    break;
  case "v_smfmac_f32_16x16x64_bf16"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x64_bf16"_op)) goto L_ladder_2;
    {return &bf16_16x16x64;}
    break;
  case "v_smfmac_f32_32x32x32_bf16"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x32_bf16"_op)) goto L_ladder_2;
    {return &bf16_32x32x32;}
    break;
  case "v_smfmac_i32_16x16x128_i8"_op.hash:
    if (!(op == "v_smfmac_i32_16x16x128_i8"_op)) goto L_ladder_2;
    {return &i8_16x16x128;}
    break;
  case "v_smfmac_i32_32x32x64_i8"_op.hash:
    if (!(op == "v_smfmac_i32_32x32x64_i8"_op)) goto L_ladder_2;
    {return &i8_32x32x64;}
    break;
  case "v_smfmac_f32_16x16x128_bf8_bf8"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x128_bf8_bf8"_op)) goto L_ladder_2;
    {return &f8_16x16x128[0];}
    break;
  case "v_smfmac_f32_16x16x128_bf8_fp8"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x128_bf8_fp8"_op)) goto L_ladder_2;
    {return &f8_16x16x128[1];}
    break;
  case "v_smfmac_f32_16x16x128_fp8_bf8"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x128_fp8_bf8"_op)) goto L_ladder_2;
    {return &f8_16x16x128[2];}
    break;
  case "v_smfmac_f32_16x16x128_fp8_fp8"_op.hash:
    if (!(op == "v_smfmac_f32_16x16x128_fp8_fp8"_op)) goto L_ladder_2;
    {return &f8_16x16x128[3];}
    break;
  case "v_smfmac_f32_32x32x64_bf8_bf8"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x64_bf8_bf8"_op)) goto L_ladder_2;
    {return &f8_32x32x64[0];}
    break;
  case "v_smfmac_f32_32x32x64_bf8_fp8"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x64_bf8_fp8"_op)) goto L_ladder_2;
    {return &f8_32x32x64[1];}
    break;
  case "v_smfmac_f32_32x32x64_fp8_bf8"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x64_fp8_bf8"_op)) goto L_ladder_2;
    {return &f8_32x32x64[2];}
    break;
  case "v_smfmac_f32_32x32x64_fp8_fp8"_op.hash:
    if (!(op == "v_smfmac_f32_32x32x64_fp8_fp8"_op)) goto L_ladder_2;
    {return &f8_32x32x64[3];}
    break;
  case "v_mfma_f32_4x4x4_16b_f16"_op.hash:
    if (!(op == "v_mfma_f32_4x4x4_16b_f16"_op)) goto L_ladder_2;
    {return &f16_4x4x4_16b;}
    break;
  case "v_mfma_f32_4x4x4_16b_bf16"_op.hash:
    if (!(op == "v_mfma_f32_4x4x4_16b_bf16"_op)) goto L_ladder_2;
    {return &bf16_4x4x4_16b;}
    break;
  case "v_mfma_f32_16x16x4_4b_f16"_op.hash:
    if (!(op == "v_mfma_f32_16x16x4_4b_f16"_op)) goto L_ladder_2;
    {return &f16_16x16x4_4b;}
    break;
  case "v_mfma_f32_16x16x4_4b_bf16"_op.hash:
    if (!(op == "v_mfma_f32_16x16x4_4b_bf16"_op)) goto L_ladder_2;
    {return &bf16_16x16x4_4b;}
    break;
  default: L_ladder_2: break;
}
    return nullptr;
  }
  // Which block, and which row of it, output value r of lane l is: a 16- or
  // 4-row block holds four rows a lane group, a 32-row one eight groups of
  // four rows spread over its two halves of the wave. A double's block holds
  // one row a lane group, the next four rows on: the vector width rocWMMA
  // gives a double accumulator on this architecture is 1, a float's 4.
  static void out_place(const MatrixShape& s, uint32_t lane, uint32_t r, uint32_t* block, uint32_t* row) {
    if (s.out == 'd' && s.m == 4 && s.lay == 1) {   // gfx950 (an MI350X, 2026-12-17, tools/amd-session fit/f64layout.py): D[b,i,j] is in lane j + 4 * b + 16 * i
      uint32_t col = 0;
      khattak::f64_4x4x4_4b_gfx950_d_position(lane, block, row, &col);
    } else if (s.out == 'd' && s.m == 4) {   // four 4x4 blocks of doubles, one item a lane (CDNA3 guide, 7.1.4.2, H = 1, B_I = 4, M_I = 4):
      *block = lane / 16;             // D[b,i,j] is in lane j + 4 * (i + 4 * b)
      *row = lane / 4 % 4;
    } else if (s.out == 'd') {        // one 16x16 block of doubles
      *block = 0;
      *row = lane / 16 + 4 * r;
    } else if (s.m == 4) {     // sixteen 4x4 blocks, one to each four lanes
      *block = lane / 4;
      *row = r;
    } else if (s.m == 32) {    // 32x32 blocks, sixteen registers to each
      *block = r / 16;
      *row = 8 * (r % 16 / 4) + 4 * (lane / 32) + r % 4;
    } else {                   // 16x16 blocks, four rows a register to each
      *block = r / 4;
      *row = 4 * (lane / 16) + r % 4;
    }
  }
  // Where each lane's values go in matrix_multiply's buffers, and where each of its outputs reads from, worked out once for
  // a shape (the divisions by the shape's sizes are not worth repeating for every instruction): `a_row` and `b_row` are
  // the offsets of the lane's row of A and column of B, and for each output `c_off[lane * outs + r]` its place in C,
  // `a_off` the row of A and `b_off` the column of B it is the product of.
  struct MatrixPlan {
    const MatrixShape* shape = nullptr;
    uint32_t lanes_per_block = 0, groups = 0, per_lane = 0, outs = 0;
    struct Lane {
      uint32_t bl, within, g, a_row, b_row;
    } lane[kLanes];
    std::vector<uint32_t> c_off, a_off, b_off;
    // The outputs as runs: output r of the `n` lanes from lane0 is the `n` consecutive elements of C that start at `off` (the column is
    // the fastest index of a tile, and a lane group holds consecutive columns). `runs_ok` says every output of the shape is (checked here).
    struct Run {
      uint16_t r, lane0, off;
    };
    std::vector<Run> runs;
    bool runs_ok = false;
    bool b_run = false;   // every four lanes' columns of B are consecutive in a tile (b_dst), so decode_wide stores them whole
    // The fast path's: where a lane's column of B starts in a tile of B by row of k (its block's, and its column), and the tiles.
    uint32_t b_blk[kLanes], b_col[kLanes];
    // where each lane's run of K starts in a tile of A (by row) and of B (by row of k), as floats are stored
    uint32_t a_dst[kLanes], b_dst[kLanes];
    uint32_t b_pair[kLanes];   // the dword of an integer tile of B (pairs of K) a lane's first pair is
    uint32_t ident[kLanes];   // 0, 1, ... the lanes' own numbers (A and B read without a broadcast or a permutation)
    // (Staggered in the cache: see TileBuf.)
    TileBuf<2> fa;
    TileBuf<3> fbk;
    TileBuf<0> fc;
    TileBuf<0> fo;
    std::vector<int16_t> ia, bi;
    std::vector<int32_t> io, ic;
    // The operands' values as doubles (A by row, B by column, C as it is), kept per thread between instructions.
    std::vector<double> a, b, c;
  };
  // ---- Runs of a tile's elements: the lanes of a run, from and to a register row (n is a multiple of 4)
  static inline void run_f32_to_f64(double* d, const uint32_t* c, uint32_t n) {
#if defined(__SSE2__)
    for (uint32_t i = 0; i < n; i += 4) {
      const __m128 f = _mm_loadu_ps(reinterpret_cast<const float*>(c + i));
      _mm_storeu_pd(d + i, _mm_cvtps_pd(f));
      _mm_storeu_pd(d + i + 2, _mm_cvtps_pd(_mm_movehl_ps(f, f)));
    }
#else
    for (uint32_t i = 0; i < n; ++i) d[i] = static_cast<double>(as_float(c[i]));
#endif
  }
  static inline void run_f64_to_f32(uint32_t* d, const double* o, uint32_t n) {
#if defined(__SSE2__)
    for (uint32_t i = 0; i < n; i += 4) {
      const __m128 lo = _mm_cvtpd_ps(_mm_loadu_pd(o + i)), hi = _mm_cvtpd_ps(_mm_loadu_pd(o + i + 2));
      _mm_storeu_ps(reinterpret_cast<float*>(d + i), _mm_movelh_ps(lo, hi));
    }
#else
    for (uint32_t i = 0; i < n; ++i) d[i] = as_bits(static_cast<float>(o[i]));
#endif
  }
  // Two rows of words (low, high) as the doubles they make, and back.
  static inline void run_words_to_f64(double* d, const uint32_t* lo, const uint32_t* hi, uint32_t n) {
#if defined(__SSE2__)
    for (uint32_t i = 0; i < n; i += 4) {
      const __m128i l = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo + i)), h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi + i));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), _mm_unpacklo_epi32(l, h));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i + 2), _mm_unpackhi_epi32(l, h));
    }
#else
    for (uint32_t i = 0; i < n; ++i) d[i] = as_double(static_cast<uint64_t>(lo[i]) | static_cast<uint64_t>(hi[i]) << 32);
#endif
  }
  static inline void run_f64_to_words(uint32_t* lo, uint32_t* hi, const double* o, uint32_t n) {
#if defined(__SSE2__)
    for (uint32_t i = 0; i < n; i += 4) {
      const __m128 a = _mm_loadu_ps(reinterpret_cast<const float*>(o + i)), b = _mm_loadu_ps(reinterpret_cast<const float*>(o + i + 2));
      _mm_storeu_ps(reinterpret_cast<float*>(lo + i), _mm_shuffle_ps(a, b, 0x88));
      _mm_storeu_ps(reinterpret_cast<float*>(hi + i), _mm_shuffle_ps(a, b, 0xDD));
    }
#else
    for (uint32_t i = 0; i < n; ++i) {
      const uint64_t bits = as_bits(o[i]);
      lo[i] = static_cast<uint32_t>(bits), hi[i] = static_cast<uint32_t>(bits >> 32);
    }
#endif
  }
  static inline void run_add_words(uint32_t* d, const int32_t* c, const int32_t* x, uint32_t n) {
#if defined(__SSE2__)
    for (uint32_t i = 0; i < n; i += 4)
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i),
                       _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i)), _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i))));
#else
    for (uint32_t i = 0; i < n; ++i) d[i] = static_cast<uint32_t>(c[i]) + static_cast<uint32_t>(x[i]);
#endif
  }
  // The thread's (reached once per machine, not once per instruction: a thread-local costs a call).
  MatrixPlan* mplan = nullptr;
  MatrixPlan& matrix_plan(const MatrixShape& s) {
    if (!mplan) {
      static thread_local MatrixPlan thread_plan;
      mplan = &thread_plan;
    }
    MatrixPlan& p = *mplan;
    if (p.shape == &s) return p;
    p.shape = &s;
    p.lanes_per_block = kLanes / s.blocks, p.groups = p.lanes_per_block / s.m, p.per_lane = s.k / p.groups;
    p.outs = s.m * s.n * s.blocks / kLanes;
    p.c_off.resize(size_t{kLanes} * p.outs), p.a_off.resize(p.c_off.size()), p.b_off.resize(p.c_off.size());
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      // CDNA3 guide, 7.1.4.1: A[b,i,k] sits in lane i + M * (b + B * (k / K_L)) and B[b,k,j] in lane j + N * (b + B * (k / K_L)): the row (or
      // column) fastest, then the block, then the group of K.
      const uint32_t bl = (lane / s.m) % s.blocks, within = lane % p.lanes_per_block, g = lane / (s.m * s.blocks);
      p.lane[lane] = {bl, within, g, (bl * s.m + lane % s.m) * s.k, (bl * s.n + lane % s.n) * s.k};
      p.b_blk[lane] = bl * s.k * s.n, p.b_col[lane] = within % s.n;
      p.a_dst[lane] = p.lane[lane].a_row + p.lane[lane].g * p.per_lane;
      p.b_dst[lane] = p.b_blk[lane] + p.b_col[lane] + p.lane[lane].g * p.per_lane * s.n;
      p.ident[lane] = lane;
      p.b_pair[lane] = p.b_blk[lane] / 2 + p.b_col[lane] + p.lane[lane].g * (p.per_lane / 2) * s.n;
      for (uint32_t r = 0; r < p.outs; ++r) {
        uint32_t ob = 0, row = 0;
        out_place(s, lane, r, &ob, &row);
        const uint32_t j = lane % s.n, at = lane * p.outs + r;
        p.c_off[at] = (ob * s.m + row) * s.n + j, p.a_off[at] = (ob * s.m + row) * s.k, p.b_off[at] = (ob * s.n + j) * s.k;
      }
    }
    p.b_run = true;
    for (uint32_t l = 0; l < kLanes; l += 4)
      for (uint32_t i = 1; i < 4; ++i) p.b_run = p.b_run && p.b_dst[l + i] == p.b_dst[l] + i;
    p.runs.clear();
    p.runs_ok = kLanes % s.n == 0 && s.n % 4 == 0;
    for (uint32_t r = 0; r < p.outs && p.runs_ok; ++r)
      for (uint32_t l0 = 0; l0 < kLanes && p.runs_ok; l0 += s.n) {
        const uint32_t off = p.c_off[size_t{l0} * p.outs + r];
        for (uint32_t i = 1; i < s.n; ++i) p.runs_ok = p.runs_ok && p.c_off[size_t{l0 + i} * p.outs + r] == off + i;
        p.runs.push_back({static_cast<uint16_t>(r), static_cast<uint16_t>(l0), static_cast<uint16_t>(off)});
      }
    return p;
  }
  // ---- The matrix multiply, a whole tile at a time -------------------------------------------------------------------------
  //
  // matrix_multiply_reference (below) works an element at a time, through lambdas that look at the operand's kind and type for each
  // one. This does the same arithmetic in the same order -- the values widened as the lambdas widen them, every output a double
  // sum of its products taken in order of k, rounded once -- but decodes each operand with its type fixed, once for the instruction,
  // and sums the tile with mfma_tile_f / _fma / _int (amd/src/mfma_math.hpp). It takes the usual case: sources and destination in
  // registers that exist; anything else goes to the reference.

  // The 8-, 6- and 4-bit floats as doubles, by code: f8_to_float's own results, so a lookup is that conversion.
  static const double* small_float_table(const F8& t) {
    static const std::vector<double> tables = [] {
      const F8* formats[7] = {&kFp8, &kBf8, &kOcpFp8, &kOcpBf8, &kFp6, &kBf6, &kFp4};
      std::vector<double> v(7 * 256, 0.0);
      for (int f = 0; f < 7; ++f)
        for (uint32_t c = 0; c < (1u << formats[f]->bits); ++c) v[f * 256 + c] = static_cast<double>(f8_to_float(c, *formats[f]));
      return v;
    }();
    const int id = t.style == F8::Fnuz ? (t.mant == 3 ? 0 : 1)
                   : t.style == F8::OcpE4M3 ? 2
                   : t.style == F8::OcpE5M2 ? 3
                   : t.bits == 6 ? (t.mant == 3 ? 4 : 5)
                                 : 6;
    return tables.data() + id * 256;
  }
  static uint32_t matrix_type_bits(char t, uint32_t small_bits) {
    switch (t) {
      case 'h': case 'b': return 16;
      case 'c': case 'e': case 'g': return 8;
      case 'd': return 64;
      case 'x': return small_bits;
      default: return 32;
    }
  }
  // A source operand in registers: the rows of its registers, and what its type needs to read one.
  struct MatrixSrc {
    const uint32_t* rows[16];
    const double* lut = nullptr;   // 'e', 'g' and 'x': the small float's value by code
    uint32_t bits = 0, width = 0;  // 'x': the code's width, and the operand's width in registers
  };
  template <char T>
  static inline double matrix_elem(const MatrixSrc& d, uint32_t e, uint32_t lane) {
    if constexpr (T == 'h') {
      return half_bits_to_double(static_cast<uint16_t>(d.rows[e / 2][lane] >> (16 * (e % 2))));
    } else if constexpr (T == 'b') {
      return static_cast<double>(as_float((d.rows[e / 2][lane] >> (16 * (e % 2))) << 16));
    } else if constexpr (T == 'c') {
      return static_cast<double>(static_cast<int8_t>(d.rows[e / 4][lane] >> (8 * (e % 4))));
    } else if constexpr (T == 'e' || T == 'g') {
      return d.lut[(d.rows[e / 4][lane] >> (8 * (e % 4))) & 0xFF];
    } else if constexpr (T == 'u') {
      return static_cast<double>((d.rows[e / 4][lane] >> (8 * (e % 4))) & 0xFF);
    } else if constexpr (T == 'n') {
      return static_cast<double>((d.rows[e / 8][lane] >> (4 * (e % 8))) & 0xF);
    } else if constexpr (T == 'm') {
      return static_cast<double>(static_cast<int32_t>(((d.rows[e / 8][lane] >> (4 * (e % 8))) & 0xF) << 28) >> 28);
    } else if constexpr (T == 'i') {
      return static_cast<double>(static_cast<int32_t>(d.rows[e][lane]));
    } else if constexpr (T == 'f') {
      return static_cast<double>(as_float(d.rows[e][lane]));
    } else if constexpr (T == 'F') {
      uint32_t bits = d.rows[e][lane];
      if ((bits & 0x7F800000u) != 0x7F800000u) bits &= ~0x1FFFu;
      return static_cast<double>(as_float(bits));
    } else if constexpr (T == 'x') {
      const uint32_t at = e * d.bits, word = at / 32, shift = at % 32;
      uint64_t v = d.rows[word][lane];
      if (shift + d.bits > 32 && word + 1 < d.width) v |= static_cast<uint64_t>(d.rows[word + 1][lane]) << 32;
      return d.lut[static_cast<uint32_t>(v >> shift) & ((1u << d.bits) - 1)];
    } else {   // 'd'
      return as_double(d.rows[2 * e][lane] | static_cast<uint64_t>(d.rows[2 * e + 1][lane]) << 32);
    }
  }
  // The value of an integer element as an int16 (the integer forms' tiles hold the 8- and 4-bit inputs as 16-bit integers): what
  // matrix_elem<T> gives as a double, without the double.
  template <char T, typename V>
  static inline V matrix_value(const MatrixSrc& d, uint32_t e, uint32_t lane) {
    if constexpr (std::is_same_v<V, int16_t> && T == 'c') return static_cast<int16_t>(static_cast<int8_t>(d.rows[e / 4][lane] >> (8 * (e % 4))));
    else if constexpr (std::is_same_v<V, int16_t> && T == 'u') return static_cast<int16_t>((d.rows[e / 4][lane] >> (8 * (e % 4))) & 0xFF);
    else return static_cast<V>(matrix_elem<T>(d, e, lane));
  }
  // The instruction's operands, decoded: tiles of A (by row of k), B (by row of k, or in pairs of k for the integer forms),
  // and C.
  struct MatrixFast {
    MatrixPlan* plan;
    const MatrixShape* s;
    MatrixSrc a, b;
    bool sparse = false, scaled = false, b_split = false;
    // f8f6f4: the formats CBSZ (A) and BLGP (B) name, and where each puts K (matrix_small_k); the scales, by block of 32 K and row
    bool small = false;
    uint32_t fmt_a = 0, fmt_b = 0;
    double sa_t[4 * 32], sb_t[4 * 32];
    // BLGP's lane permutation of B (not for the small floats or the doubles), and the doubles' negations of A, B and C
    bool b_perm = false;
    uint32_t a_lane[kLanes], b_lane[kLanes];
    // (sparse) the register that holds the indices of A's values, and which set of them
    const uint32_t* idx_row = nullptr;
    uint32_t idx_set = 0;
  };
  // Where B's element k of the lane's column goes: by row of k for the float forms, in pairs of k for the integer ones.
  template <bool Int>
  static inline size_t matrix_b_at(const MatrixPlan& p, const MatrixShape& s, uint32_t lane, uint32_t kk) {
    if constexpr (Int) return p.b_blk[lane] + size_t{p.b_col[lane]} * 2 + ((kk >> 1) * 2u * s.n) + (kk & 1);
    else return p.b_blk[lane] + p.b_col[lane] + size_t{kk} * s.n;
  }
  // Operands that are 16 or 32 bits wide and become a double by a conversion of the bits (binary16, bfloat16, float, xf32), four
  // lanes to an instruction: element e of every lane's run, from the register that holds it, to dst[dest[lane] + e * step].
  // `dest` is the lane's run (MatrixPlan::a_dst / b_dst). The doubles are those matrix_elem<T> gives (half4_to_double for
  // binary16, the exhaustive test of mfma_math.hpp; the others are a shift or a mask and the float to double conversion).
  // (`Run`: four consecutive lanes' runs start at consecutive doubles, as B's columns do, so two 16-byte stores a group of four.)
  template <char T, bool Run = false>
  void matrix_decode_wide(const MatrixSrc& src, const uint32_t* dest, uint32_t step, uint32_t per_lane, double* dst, uint32_t lanes = kLanes) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (decode_avx2_f16c()) return matrix_decode_wide_avx2<T, Run>(src.rows, dest, step, per_lane, dst, lanes);
#endif
#if defined(__SSE2__)
    for (uint32_t e = 0; e < per_lane; ++e) {
      constexpr bool packed = T == 'h' || T == 'b';   // two to a register
      const uint32_t* const words = src.rows[packed ? e / 2 : e];
      const int shift = packed ? 16 * static_cast<int>(e % 2) : 0;
      const size_t off = size_t{e} * step;
      for (uint32_t l = 0; l < lanes; l += 4) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(words + l));
        __m128d lo, hi;
        if constexpr (T == 'h') {
          half4_to_double(_mm_and_si128(_mm_srli_epi32(raw, shift), _mm_set1_epi32(0xFFFF)), &lo, &hi);
        } else {
          __m128i bits = raw;
          if constexpr (T == 'b') bits = shift ? _mm_and_si128(raw, _mm_set1_epi32(static_cast<int>(0xFFFF0000u))) : _mm_slli_epi32(raw, 16);
          if constexpr (T == 'F') {   // xf32: the mantissa cut to ten bits, except an infinity or a NaN
            const __m128i special = _mm_cmpeq_epi32(_mm_and_si128(raw, _mm_set1_epi32(0x7F800000)), _mm_set1_epi32(0x7F800000));
            bits = _mm_or_si128(_mm_and_si128(special, raw), _mm_andnot_si128(special, _mm_and_si128(raw, _mm_set1_epi32(~0x1FFF))));
          }
          const __m128 f = _mm_castsi128_ps(bits);
          lo = _mm_cvtps_pd(f);
          hi = _mm_cvtps_pd(_mm_movehl_ps(f, f));
        }
        if constexpr (Run) {
          _mm_storeu_pd(dst + dest[l] + off, lo);
          _mm_storeu_pd(dst + dest[l] + off + 2, hi);
        } else {
          _mm_storel_pd(dst + dest[l] + off, lo);
          _mm_storeh_pd(dst + dest[l + 1] + off, lo);
          _mm_storel_pd(dst + dest[l + 2] + off, hi);
          _mm_storeh_pd(dst + dest[l + 3] + off, hi);
        }
      }
    }
#else
    for (uint32_t e = 0; e < per_lane; ++e)
      for (uint32_t l = 0; l < lanes; ++l) dst[dest[l] + size_t{e} * step] = matrix_elem<T>(src, e, l);
#endif
  }
#if defined(__x86_64__) && defined(__GNUC__)
  // matrix_decode_wide, eight lanes to an instruction (matrix_decode_wide_avx2, gcn_matrix_kernels.cpp).
  static bool decode_avx2_f16c() {
    static const bool have = mfma_have_avx2() && __builtin_cpu_supports("f16c");
    return have;
  }
#endif
  template <typename F>
  static bool matrix_wide_type(char t, F&& f) {
    switch (t) {
      case 'h': f(std::integral_constant<char, 'h'>{}); return true;
      case 'b': f(std::integral_constant<char, 'b'>{}); return true;
      case 'f': f(std::integral_constant<char, 'f'>{}); return true;
      case 'F': f(std::integral_constant<char, 'F'>{}); return true;
      default: return false;
    }
  }
  // Where an f8f6f4 source keeps K (CDNA4 guide, 7.1.5.1): lane group g holds 32 values, element e of its run. 4- and 6-bit ones are
  // 32 in a piece, K = 32 g + e; 8-bit ones are two runs of 16, the second half the instruction's K on (matrix_multiply_reference's
  // f8f6f4_k, which this follows).
  static inline uint32_t matrix_small_k(uint32_t fmt, uint32_t g, uint32_t e, uint32_t K) {
    return fmt <= 1 ? 16 * g + e % 16 + e / 16 * (K / 2) : 32 * g + e;
  }
  template <char T, typename V>
  void matrix_decode_a(MatrixFast& f, V* ap) {
    const MatrixPlan& plan = *f.plan;
    const uint32_t per_lane = plan.per_lane;
    if (f.small) {
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        const MatrixPlan::Lane& L = plan.lane[lane];
        V* const d = ap + L.a_row;
        const uint32_t sl = f.a_lane[lane];
        for (uint32_t e = 0; e < per_lane; ++e) {
          const uint32_t k = matrix_small_k(f.fmt_a, L.g, e, f.s->k);
          const double v = matrix_elem<T>(f.a, e, sl);
          d[k] = static_cast<V>(f.scaled ? mfma_scale_mul(v, f.sa_t[k / 32 * 32 + lane % f.s->m]) : v);
        }
      }
      return;
    }
    if (f.sparse) {
      std::fill(ap, ap + size_t{f.s->blocks} * f.s->m * f.s->k, V{});
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        const MatrixPlan::Lane& L = plan.lane[lane];
        const uint32_t idx = f.idx_row[lane] >> (f.idx_set * per_lane);
        for (uint32_t v = 0; v < per_lane / 2; ++v) {
          const uint32_t at = (idx >> (2 * v)) & 3;
          V& a = ap[L.a_row + L.g * per_lane + 4 * (v / 2) + at];
          const V value = matrix_value<T, V>(f.a, v, lane);
          a = v % 2 && at == ((idx >> (2 * v - 2)) & 3) ? a + value : value;   // (two indices that name one place: both count)
        }
      }
      return;
    }
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const MatrixPlan::Lane& L = plan.lane[lane];
      V* const d = ap + L.a_row + L.g * per_lane;
      const uint32_t sl = f.a_lane[lane];
      if constexpr (T == 'e' || T == 'g') {   // (8-bit floats: a register's word read once, its four bytes looked up)
        for (uint32_t e = 0; e < per_lane; e += 4) {
          const uint32_t word = f.a.rows[e / 4][sl];
          for (uint32_t q = 0; q < 4; ++q) d[e + q] = static_cast<V>(f.a.lut[(word >> (8 * q)) & 0xFF]);
        }
      } else {
        for (uint32_t e = 0; e < per_lane; ++e) d[e] = matrix_value<T, V>(f.a, e, sl);
      }
    }
  }
  template <char T, typename V, bool Int>
  void matrix_decode_b(MatrixFast& f, V* bp) {
    const MatrixPlan& plan = *f.plan;
    const MatrixShape& s = *f.s;
    const uint32_t per_lane = plan.per_lane, half = per_lane / 2;
    if (f.small) {   // (the small floats: K where the CDNA4 guide puts it, and the block scales)
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        const MatrixPlan::Lane& L = plan.lane[lane];
        for (uint32_t e = 0; e < per_lane; ++e) {
          const uint32_t kb = matrix_small_k(f.fmt_b, L.g, e, s.k);
          const double v = matrix_elem<T>(f.b, e, f.b_lane[lane]);
          bp[matrix_b_at<Int>(plan, s, lane, kb)] = static_cast<V>(f.scaled ? mfma_scale_mul(v, f.sb_t[kb / 32 * 32 + lane % s.n]) : v);
        }
      }
      return;
    }
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const MatrixPlan::Lane& L = plan.lane[lane];
      const uint32_t sl = f.b_lane[lane];
      [[maybe_unused]] uint32_t word = 0;
      for (uint32_t e = 0; e < per_lane; ++e) {
        // gfx950's sparse forms, whose B is eight registers, split it (as the reference does)
        const uint32_t kb = f.b_split ? e / half * (s.k / 2) + L.g * half + e % half : L.g * per_lane + e;
        if constexpr (T == 'e' || T == 'g') {
          if (e % 4 == 0) word = f.b.rows[e / 4][sl];   // (8-bit floats: a register's word read once)
          bp[matrix_b_at<Int>(plan, s, lane, kb)] = static_cast<V>(f.b.lut[(word >> (8 * (e % 4))) & 0xFF]);
        } else {
          bp[matrix_b_at<Int>(plan, s, lane, kb)] = matrix_value<T, V>(f.b, e, sl);
        }
      }
    }
  }
  // The integer forms' 8-bit inputs as int16 tiles, with the lanes' bytes widened in registers instead of one element at a time
  // (matrix_decode_a / _b with the type 'c' or 'u', for the ordinary layouts: A not broadcast, B not permuted or split, a lane's
  // four bytes a register). A lane's run of K is contiguous in A's tile; four lanes' columns are consecutive in B's, where the
  // pairs of K are dwords: each register's word of four lanes is two such dwords a lane.
  // (`dest[lane]`: where the lane's run of K starts in A's tile, in int16s; `pair[lane]`: the dword of B's tile that the lane's first pair of K
  // is, for the first lane of each four.)
#if defined(__SSE2__)
  template <bool Signed>
  static void matrix_decode_a_i8(const MatrixSrc& src, const uint32_t* dest, uint32_t lanes, uint32_t per_lane, int16_t* ap) {
    const uint32_t words = per_lane / 4;
    const __m128i zero = _mm_setzero_si128();
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      int16_t* const d = ap + dest[lane];
      for (uint32_t w = 0; w < words; ++w) {
        const __m128i x = _mm_cvtsi32_si128(static_cast<int>(src.rows[w][lane]));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(d + 4 * w), _mm_unpacklo_epi8(x, Signed ? _mm_cmpgt_epi8(zero, x) : zero));
      }
    }
  }
  template <bool Signed>
  static void matrix_decode_b_i8(const MatrixSrc& src, const uint32_t* pair, uint32_t lanes, uint32_t per_lane, uint32_t n, int16_t* bp) {
    const uint32_t words = per_lane / 4;
    const __m128i zero = _mm_setzero_si128();
    int32_t* const pairs = reinterpret_cast<int32_t*>(bp);
    for (uint32_t lane = 0; lane < lanes; lane += 4) {
      int32_t* const d = pairs + pair[lane];
      for (uint32_t w = 0; w < words; ++w) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.rows[w] + lane));
        const __m128i sg = Signed ? _mm_cmpgt_epi8(zero, x) : zero;
        const __m128i lo = _mm_unpacklo_epi8(x, sg), hi = _mm_unpackhi_epi8(x, sg);   // (lane, pair of the word) dwords, two lanes each
        _mm_storeu_ps(reinterpret_cast<float*>(d + size_t{2 * w} * n), _mm_shuffle_ps(_mm_castsi128_ps(lo), _mm_castsi128_ps(hi), 0x88));
        _mm_storeu_ps(reinterpret_cast<float*>(d + size_t{2 * w + 1} * n), _mm_shuffle_ps(_mm_castsi128_ps(lo), _mm_castsi128_ps(hi), 0xDD));
      }
    }
  }
#else
  // One byte of a register's word as an int16 (the baseline code of the two below).
  template <bool Signed>
  static int16_t widen_byte(uint32_t v) {
    return Signed ? static_cast<int16_t>(static_cast<int8_t>(v & 0xFF)) : static_cast<int16_t>(v & 0xFF);
  }
  template <bool Signed>
  static void matrix_decode_a_i8(const MatrixSrc& src, const uint32_t* dest, uint32_t lanes, uint32_t per_lane, int16_t* ap) {
    const uint32_t words = per_lane / 4;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      int16_t* const d = ap + dest[lane];
      for (uint32_t w = 0; w < words; ++w)
        for (uint32_t k = 0; k < 4; ++k) d[4 * w + k] = widen_byte<Signed>(src.rows[w][lane] >> (8 * k));
    }
  }
  template <bool Signed>
  static void matrix_decode_b_i8(const MatrixSrc& src, const uint32_t* pair, uint32_t lanes, uint32_t per_lane, uint32_t n, int16_t* bp) {
    const uint32_t words = per_lane / 4;
    int32_t* const pairs = reinterpret_cast<int32_t*>(bp);
    for (uint32_t lane = 0; lane < lanes; lane += 4) {
      int32_t* const d = pairs + pair[lane];
      for (uint32_t w = 0; w < words; ++w)
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t x = src.rows[w][lane + j];
          for (uint32_t h = 0; h < 2; ++h) {   // (the two pairs of K in the lane's word)
            const uint32_t lo = static_cast<uint16_t>(widen_byte<Signed>(x >> (16 * h)));
            const uint32_t hi = static_cast<uint16_t>(widen_byte<Signed>(x >> (16 * h + 8)));
            const uint32_t both = lo | (hi << 16);
            std::memcpy(d + size_t{2 * w + h} * n + j, &both, 4);
          }
        }
    }
  }
#endif
  // The double-precision forms: two registers a value. A's run of K (a lane's own values, consecutive in its row of the tile) and B's
  // columns (four lanes' consecutive) are put together a row of 64 lanes at a time.
  void matrix_decode_f64_a(const MatrixFast& f, double* ap) {
    const MatrixPlan& plan = *f.plan;
    alignas(32) double t[kLanes];
    for (uint32_t e = 0; e < plan.per_lane; ++e) {
      run_words_to_f64(t, f.a.rows[2 * e], f.a.rows[2 * e + 1], kLanes);
      for (uint32_t lane = 0; lane < kLanes; ++lane) ap[plan.a_dst[lane] + e] = t[lane];
    }
  }
  void matrix_decode_f64_b(const MatrixFast& f, double* bp) {
    const MatrixPlan& plan = *f.plan;
    for (uint32_t e = 0; e < plan.per_lane; ++e)
      for (uint32_t lane = 0; lane < kLanes; lane += 4)
        run_words_to_f64(bp + plan.b_dst[lane] + size_t{e} * f.s->n, f.b.rows[2 * e] + lane, f.b.rows[2 * e + 1] + lane, 4);
  }
  // Calls f(tag) with the element type as a template argument.
  template <typename F>
  static bool matrix_by_type(char t, F&& f) {
    switch (t) {
      case 'h': f(std::integral_constant<char, 'h'>{}); return true;
      case 'b': f(std::integral_constant<char, 'b'>{}); return true;
      case 'c': f(std::integral_constant<char, 'c'>{}); return true;
      case 'e': f(std::integral_constant<char, 'e'>{}); return true;
      case 'g': f(std::integral_constant<char, 'g'>{}); return true;
      case 'f': f(std::integral_constant<char, 'f'>{}); return true;
      case 'F': f(std::integral_constant<char, 'F'>{}); return true;
      case 'x': f(std::integral_constant<char, 'x'>{}); return true;
      case 'u': f(std::integral_constant<char, 'u'>{}); return true;
      case 'n': f(std::integral_constant<char, 'n'>{}); return true;
      case 'm': f(std::integral_constant<char, 'm'>{}); return true;
      case 'd': f(std::integral_constant<char, 'd'>{}); return true;
      default: return false;
    }
  }
  bool matrix_multiply_fast(Wave& w, const Inst& in, const MatrixShape& s, bool sparse) {
    MatrixPlan& plan = matrix_plan(s);
    const uint32_t per_lane = plan.per_lane, outs = plan.outs, lpb = plan.lanes_per_block;
    const char ta = s.in, tb = s.in_b ? s.in_b : s.in;
    if (ta == 'i' || tb == 'i') return false;
    // The small floats of an f8f6f4 form: the format CBSZ (A) and BLGP (B) name.
    const auto format_of = [&](uint32_t f) -> const F8& { return f == 0 ? kOcpFp8 : f == 1 ? kOcpBf8 : f == 2 ? kFp6 : f == 3 ? kBf6 : kFp4; };
    const uint32_t abits = matrix_type_bits(ta, ta == 'x' ? static_cast<uint32_t>(format_of(in.cbsz).bits) : 0);
    const uint32_t bbits = matrix_type_bits(tb, tb == 'x' ? static_cast<uint32_t>(format_of(in.blgp).bits) : 0);
    const uint32_t a_elems = sparse ? per_lane / 2 : per_lane;
    const uint32_t aregs = (a_elems * abits + 31) / 32, bregs = (per_lane * bbits + 31) / 32;
    const uint32_t cwords = s.out == 'd' ? 2 * outs : outs;
    if (aregs > 16 || bregs > 16 || cwords > 32 || (s.out != 'f' && s.out != 'i' && s.out != 'd')) return false;
    const Operand& co = sparse ? in.dst[0] : in.src[2];
    const Operand& dst = in.dst[0];
    const auto is_reg = [](const Operand& o) { return o.kind == OperandKind::Vgpr || o.kind == OperandKind::Agpr; };
    if (!is_reg(in.src[0]) || !is_reg(in.src[1]) || !is_reg(dst)) return false;
    const auto readable = [&](const Operand& o, uint32_t n) {
      return o.kind == OperandKind::Vgpr ? size_t{o.index} + n <= w.vgpr.r.size() : size_t{o.index} + n <= w.agpr.size();
    };
    if (!readable(in.src[0], aregs) || !readable(in.src[1], bregs)) return false;
    // (a 'd' accumulator that is a constant floats are read as the double the constant is)
    const bool c_reg = is_reg(co);
    if (c_reg && co.kind == OperandKind::Vgpr && size_t{co.index} + cwords > w.vgpr.r.size()) return false;
    if (dst.kind == OperandKind::Vgpr ? size_t{dst.index} + cwords > w.vgpr.r.size() : size_t{dst.index} + cwords > kVgprs) return false;
    if (sparse && !(is_reg(in.src[2]) && readable(in.src[2], 1))) return false;
    if (in.scaled && (in.src.size() < 5 || ta != 'x' || tb != 'x')) return false;
    // The accumulation registers the destination names, as the writes would make them (this may move the bank, so it comes
    // before any row is taken).
    if (dst.kind == OperandKind::Agpr && w.agpr.size() < size_t{dst.index} + cwords) w.agpr.resize(size_t{dst.index} + cwords);
    if (c_reg && co.kind == OperandKind::Agpr && w.agpr.size() < size_t{co.index} + cwords) return false;
    if (sparse && in.src[2].kind == OperandKind::Agpr && w.agpr.size() <= in.src[2].index) return false;
    const auto row_of = [&](const Operand& o, uint32_t k) -> uint32_t* {
      return o.kind == OperandKind::Agpr ? w.agpr[o.index + k].data() : w.vgpr.r[o.index + k].data();
    };
    MatrixFast f;
    f.plan = &plan, f.s = &s, f.sparse = sparse, f.scaled = in.scaled;
    for (uint32_t k = 0; k < aregs; ++k) f.a.rows[k] = row_of(in.src[0], k);
    for (uint32_t k = 0; k < bregs; ++k) f.b.rows[k] = row_of(in.src[1], k);
    f.a.bits = abits, f.a.width = in.src[0].width, f.b.bits = bbits, f.b.width = in.src[1].width;
    const auto lut_of = [&](char t, uint32_t fmt) -> const double* {
      return t == 'e' ? small_float_table(fp8()) : t == 'g' ? small_float_table(bf8()) : t == 'x' ? small_float_table(format_of(fmt)) : nullptr;
    };
    f.a.lut = lut_of(ta, in.cbsz), f.b.lut = lut_of(tb, in.blgp);
    f.b_split = sparse && in.src[1].width == 8;
    f.small = ta == 'x';
    f.fmt_a = in.cbsz, f.fmt_b = in.blgp;
    // BLGP: B is read from a permuted lane (Table 29), except for the small floats (where it names B's format) and the doubles (where
    // its bits negate A, B and C): as matrix_multiply_reference's b_lane_of.
    const bool f64 = s.out == 'd';
    f.b_perm = in.blgp && !f64 && !f.small;
    const double sign_a = f64 && (in.blgp & 1) ? -1.0 : 1.0, sign_b = f64 && (in.blgp & 2) ? -1.0 : 1.0, sign_c = f64 && (in.blgp & 4) ? -1.0 : 1.0;
    if (!in.a_bcast_size && !f.b_perm) {
      std::memcpy(f.a_lane, plan.ident, sizeof f.a_lane);
      std::memcpy(f.b_lane, plan.ident, sizeof f.b_lane);
    } else
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const MatrixPlan::Lane& L = plan.lane[lane];
      const uint32_t a_block = in.a_bcast_size ? (L.bl >> in.a_bcast_size << in.a_bcast_size) + in.a_bcast_id : L.bl;
      f.a_lane[lane] = in.a_bcast_size && a_block < s.blocks ? a_block * lpb + L.within : lane;
      uint32_t bl = lane;
      if (f.b_perm) {
        switch (in.blgp) {
          case 1: bl = lane % 32; break;
          case 2: bl = lane % 32 + 32; break;
          case 3: bl = (lane + 16) % 64; break;
          case 4: bl = lane % 16; break;
          case 5: bl = lane % 16 + 16; break;
          case 6: bl = lane % 16 + 32; break;
          default: bl = lane % 16 + 48; break;
        }
      }
      f.b_lane[lane] = bl;
    }
    if (in.scaled) {
      // The scale layout (CDNA4 guide, 7.2.1): block q of K (32 values) of row i is byte OPSEL of the scale register of lane i + M * q.
      const auto scale_of = [&](const Operand& o, uint32_t sel, uint32_t row, uint32_t block) -> double {
        const uint32_t e = o.kind == OperandKind::InlineFloat
                               ? (as_bits(static_cast<float>(o.fvalue)) >> 23) & 0xFF
                               : (lane_src(w, o, row + s.m * block) >> (8 * sel)) & 0xFF;
        return e == 0xFF ? std::numeric_limits<double>::quiet_NaN() : std::ldexp(1.0, static_cast<int>(e) - 127);
      };
      for (uint32_t q = 0; q < s.k / 32; ++q)
        for (uint32_t row = 0; row < s.m; ++row) {
          f.sa_t[q * 32 + row] = scale_of(in.src[3], in.scale_sel & 3, row, q);
          f.sb_t[q * 32 + row] = scale_of(in.src[4], in.scale_sel >> 2, row, q);
        }
    }
    if (sparse) {
      // A lane's A holds two values of each four along K, packed; the index register says, two bits a value, which of the four
      // each is. A lane's run of K has one bit of indices a value, so a register holds 32 / per_lane sets of them: CBSZ zero lets
      // ABID pick one.
      f.idx_row = row_of(in.src[2], 0);
      f.idx_set = (in.cbsz == 0 ? in.abid : 0u) % (32 / per_lane);
    }
    // The accumulator's words: its rows, or the constant every lane and register of a non-register operand reads as.
    const uint32_t* crows[32];
    uint32_t cconst = 0;
    double cconst_d = 0;
    bool c_double_const = false;
    if (c_reg) {
      for (uint32_t k = 0; k < cwords; ++k) crows[k] = row_of(co, k);
    } else if (s.out == 'd' && co.kind == OperandKind::InlineFloat) {
      c_double_const = true, cconst_d = co.fvalue;
    } else {
      cconst = co.kind == OperandKind::InlineFloat ? as_bits(static_cast<float>(co.fvalue)) : static_cast<uint32_t>(scalar(w, co));
    }
    const uint32_t tile_m = s.blocks * s.m, tile_c = tile_m * s.n;
    // The tiles' storage (the thread's).
    const size_t asz = size_t{tile_m} * s.k, bsz = size_t{s.blocks} * s.k * s.n;
    uint32_t* drows[32];
    const bool int_out = s.out == 'i';
    if (int_out) {
      if (ta != 'c' || tb != 'c') return false;
      plan.ia.resize(asz), plan.bi.resize(bsz), plan.io.resize(tile_c);
      const bool a_same = !in.a_bcast_size;   // (with a broadcast the lanes may happen to be the same: the general decode is right either way)
#if defined(__SSE2__)
      const bool wide = !f.sparse && !f.small && !f.scaled && plan.per_lane % 4 == 0 && plan.b_run && !f.b_perm && !f.b_split;
#else
      const bool wide = false;
#endif
      if (wide && a_same) {
        matrix_decode_a_i8<true>(f.a, plan.a_dst, kLanes, plan.per_lane, plan.ia.data());
        matrix_decode_b_i8<true>(f.b, plan.b_pair, kLanes, plan.per_lane, s.n, plan.bi.data());
      } else {
        matrix_decode_a<'c', int16_t>(f, plan.ia.data());
        matrix_decode_b<'c', int16_t, true>(f, plan.bi.data());
      }
      // C, gathered before anything is written (D may overlap it), then each block's dot products
      plan.ic.resize(tile_c);
      if (plan.runs_ok) {
        for (const MatrixPlan::Run& u : plan.runs) {
          int32_t* const d = plan.ic.data() + u.off;
          if (c_reg) std::memcpy(d, crows[u.r] + u.lane0, size_t{s.n} * 4);
          else std::fill(d, d + s.n, static_cast<int32_t>(cconst));
        }
      } else {
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
          const uint32_t* const place = &plan.c_off[size_t{lane} * outs];
          for (uint32_t r = 0; r < outs; ++r) plan.ic[place[r]] = c_reg ? crows[r][lane] : cconst;
        }
      }
      for (uint32_t ob = 0; ob < s.blocks; ++ob)
        mfma_tile_int(s.m, s.n, s.k, plan.ia.data() + size_t{ob} * s.m * s.k, plan.bi.data() + size_t{ob} * s.k * s.n,
                      plan.io.data() + size_t{ob} * s.m * s.n);
      for (uint32_t k = 0; k < cwords; ++k) drows[k] = row_of(dst, k);
      if (plan.runs_ok) {
        for (const MatrixPlan::Run& u : plan.runs) {
          run_add_words(drows[u.r] + u.lane0, plan.ic.data() + u.off, plan.io.data() + u.off, s.n);
        }
      } else {
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
          const uint32_t* const place = &plan.c_off[size_t{lane} * outs];
          for (uint32_t r = 0; r < outs; ++r) drows[r][lane] = plan.ic[place[r]] + static_cast<uint32_t>(plan.io[place[r]]);
        }
      }
      return true;
    }
    plan.fa.resize(asz), plan.fbk.resize(bsz), plan.fc.resize(tile_c), plan.fo.resize(tile_c);
    const bool a_identity = !in.a_bcast_size;
    bool ok = true;
    if (ta == 'd' && !sparse && !in.scaled && a_identity)
      matrix_decode_f64_a(f, plan.fa.data());
    else if (sparse || in.scaled || !a_identity ||
        !matrix_wide_type(ta, [&](auto tag) { matrix_decode_wide<decltype(tag)::value>(f.a, plan.a_dst, 1, per_lane, plan.fa.data()); }))
      ok = matrix_by_type(ta, [&](auto tag) { matrix_decode_a<decltype(tag)::value, double>(f, plan.fa.data()); });
    if (tb == 'd' && !f.b_split && !in.scaled && !f.b_perm && plan.b_run)
      matrix_decode_f64_b(f, plan.fbk.data());
    else if (f.b_split || in.scaled || f.b_perm ||
        !matrix_wide_type(tb, [&](auto tag) {
          if (plan.b_run) matrix_decode_wide<decltype(tag)::value, true>(f.b, plan.b_dst, s.n, per_lane, plan.fbk.data());
          else matrix_decode_wide<decltype(tag)::value>(f.b, plan.b_dst, s.n, per_lane, plan.fbk.data());
        }))
      ok = ok && matrix_by_type(tb, [&](auto tag) { matrix_decode_b<decltype(tag)::value, double, false>(f, plan.fbk.data()); });
    if (!ok) return false;
    // The doubles' BLGP negations (a multiply by -1, as the reference's, so a NaN is as it makes it)
    if (sign_a != 1.0) for (double& v : plan.fa) v = v * sign_a;
    if (sign_b != 1.0) for (double& v : plan.fbk) v = v * sign_b;
    // Two things the reference does that a plain tile does not: the sparse forms multiply only the B values A's indices select (so a
    // NaN or infinity of B at a pruned place changes nothing), and the 32-bit float forms flush a denormal input unless MODE keeps them.
    khattak::Model km = khattak::Model::Cdna2;
    if (sparse) {
      if (sparse_card_sum(s.in, s.in_b, s.out, km, s.k)) return false;   // (summed in the order A stores its values: the reference)
      for (const double v : plan.fbk)
        if (!std::isfinite(v)) return false;
    }
    if (!(w.mode & 0x10)) {
      const auto denormal = [](const double v) { return v != 0 && std::fabs(v) < 1.17549435e-38; };
      if (ta == 'f' && std::any_of(plan.fa.begin(), plan.fa.end(), denormal)) return false;
      if (tb == 'f' && std::any_of(plan.fbk.begin(), plan.fbk.end(), denormal)) return false;
    }
    const bool kh = !sparse && !in.scaled && khattak_for(s.in, s.in_b, s.out, km, s.k);
    const bool f32c = !sparse && !in.scaled && f32_chain_for(s.in, s.out, s.k);
    const bool seq32 = !kh && !sparse && !in.scaled && cdna2_sum(s.in, s.in_b, s.out);
    if (seq32) {   // (an MI250X reads a subnormal binary16 or bfloat16 as zero)
      const double min_normal = s.in == 'h' ? 0x1p-14 : 0x1p-126;
      cdna2_flush_inputs(plan.fa.data(), plan.fa.size(), min_normal);
      cdna2_flush_inputs(plan.fbk.data(), plan.fbk.size(), min_normal);
    }
    if (plan.runs_ok) {
      // (C by runs of consecutive columns: the lanes of a run are one slice of the tile's row)
      for (const MatrixPlan::Run& u : plan.runs) {
        double* const d = plan.fc.data() + u.off;
        if (s.out == 'd') {
          if (c_reg) run_words_to_f64(d, crows[2 * u.r] + u.lane0, crows[2 * u.r + 1] + u.lane0, s.n);
          else std::fill(d, d + s.n, c_double_const ? cconst_d : as_double(static_cast<uint64_t>(cconst) | static_cast<uint64_t>(cconst) << 32));
          if (sign_c != 1.0) for (uint32_t i = 0; i < s.n; ++i) d[i] = d[i] * sign_c;
        } else if (c_reg) {
          run_f32_to_f64(d, crows[u.r] + u.lane0, s.n);
        } else {
          std::fill(d, d + s.n, static_cast<double>(as_float(cconst)));
        }
      }
    } else
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const uint32_t* const place = &plan.c_off[size_t{lane} * outs];
      if (s.out == 'd') {
        for (uint32_t r = 0; r < outs; ++r) {
          const double c0 = c_double_const ? cconst_d : as_double(static_cast<uint64_t>(c_reg ? crows[2 * r][lane] : cconst) | static_cast<uint64_t>(c_reg ? crows[2 * r + 1][lane] : cconst) << 32);
          plan.fc[place[r]] = sign_c != 1.0 ? c0 * sign_c : c0;
        }
      } else {
        for (uint32_t r = 0; r < outs; ++r) plan.fc[place[r]] = static_cast<double>(as_float(c_reg ? crows[r][lane] : cconst));
      }
    }
    if (seq32) cdna2_flush_inputs(plan.fc.data(), plan.fc.size(), 0x1p-126);   // (and a subnormal accumulator)
    // A NaN in an operand of the binary32 chain goes to the reference, which picks the payload one product at a time (the tile loop's
    // order of the fused operands is the compiler's to choose).
    if (f32c) {
      const auto has_nan = [](const auto& v) { return std::any_of(v.begin(), v.end(), [](double x) { return x != x; }); };
      if (has_nan(plan.fa) || has_nan(plan.fbk) || has_nan(plan.fc)) return false;
    }
    for (uint32_t ob = 0; ob < s.blocks; ++ob) {
      const double* const a = plan.fa.data() + size_t{ob} * s.m * s.k;
      const double* const b = plan.fbk.data() + size_t{ob} * s.k * s.n;
      const double* const c = plan.fc.data() + size_t{ob} * s.m * s.n;
      double* const o = plan.fo.data() + size_t{ob} * s.m * s.n;
      if (s.out == 'd') mfma_tile_fma(s.m, s.n, s.k, a, b, c, o);
      else if (kh) khattak::tile(km, s.in, s.in_b ? s.in_b : s.in, s.m, s.n, s.k, a, b, c, o);
      else if (f32c) {
        for (uint32_t i = 0; i < s.m; ++i)
          for (uint32_t j = 0; j < s.n; ++j) o[i * s.n + j] = f32_chain(a + size_t{i} * s.k, b + j, s.n, s.k, c[i * s.n + j]);
      }
      else if (seq32) cdna2_tile_seq32<kMfmaOrder>(s.m, s.n, s.k, a, b, c, o);
      else mfma_tile_f(s.m, s.n, s.k, a, b, c, o);
    }
    for (uint32_t k = 0; k < cwords; ++k) drows[k] = row_of(dst, k);
    if (plan.runs_ok) {
      for (const MatrixPlan::Run& u : plan.runs) {
        const double* const o = plan.fo.data() + u.off;
        if (s.out == 'd') {
          run_f64_to_words(drows[2 * u.r] + u.lane0, drows[2 * u.r + 1] + u.lane0, o, s.n);
        } else {
          run_f64_to_f32(drows[u.r] + u.lane0, o, s.n);
        }
      }
    } else
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const uint32_t* const place = &plan.c_off[size_t{lane} * outs];
      if (s.out == 'd') {
        for (uint32_t r = 0; r < outs; ++r) {
          const uint64_t bits = as_bits(plan.fo[place[r]]);
          drows[2 * r][lane] = static_cast<uint32_t>(bits);
          drows[2 * r + 1][lane] = static_cast<uint32_t>(bits >> 32);
        }
      } else {
        for (uint32_t r = 0; r < outs; ++r) drows[r][lane] = as_bits(static_cast<float>(plan.fo[place[r]]));
      }
    }
    return true;
  }
  void matrix_multiply(Wave& w, const Inst& in) {
    // (The matrix core ignores EXEC: every lane is read and written, as the fast path does.) The forms whose layout or arithmetic the
    // fast path does not follow go to the reference: the small-float (f8f6f4) and scaled ones, a broadcast or lane permutation of A or
    // B (CBSZ, BLGP), and several blocks that also have several groups of K in a lane.
    if (matrix_fast) {
      const MatrixShape* shape = nullptr;
      if (in.scaled) {   // (v_mfma_scale_f32_16x16x128_f8f6f4 is the shape of v_mfma_f32_16x16x128_f8f6f4)
        const std::string unscaled = "v_mfma_" + in.name.substr(std::string("v_mfma_scale_").size());
        shape = matrix_shape(OpName(unscaled));
      } else {
        shape = matrix_shape(OpName(in.name));
      }
      shape = for_target(shape);
      if (shape && !(in.a_bcast_size && (1u << in.a_bcast_size) > shape->blocks) &&
          matrix_multiply_fast(w, in, *shape, in.name.rfind("v_smfmac", 0) == 0)) {
        ++g_matrix_tiles;
        return;
      }
    }
    matrix_multiply_reference(w, in);
  }
  void matrix_multiply_reference(Wave& w, const Inst& in) {
    const MatrixShape* shape =
        for_target(matrix_shape(OpName(in.scaled ? "v_mfma_" + in.name.substr(std::string("v_mfma_scale_").size()) : in.name)));
    if (!shape) throw Error::make(Err::Unsupported, in.name, " is decoded but not implemented");
    const MatrixShape& s = *shape;
    // The sparse forms: the destination is the accumulator too, and the
    // third source the indices of A's values.
    const bool sparse = in.name.rfind("v_smfmac", 0) == 0;
    // The matrix core "ignores exec mask from MODE and forces it to 1 for all threads" (CDNA3 and CDNA4 guides, 7.1.2): every lane's
    // values are read and every lane's result written, whatever EXEC says.
    const bool f64 = s.out == 'd';
    // BLGP: B is read from a permuted lane (Table 29: 0 none, 1 first 32 lanes, 2 second 32, 3 rotate 16 lanes left, 4-7 one 16-lane
    // group) -- except for the small-float forms, where it names B's format, and the double ones, where its bits negate A, B and C.
    const bool b_perm = in.blgp && !f64 && in.name.find("f8f6f4") == std::string::npos;
    const auto b_lane_of = [&](uint32_t l) -> uint32_t {
      if (!b_perm) return l;
      switch (in.blgp) {
        case 1: return l % 32;
        case 2: return l % 32 + 32;
        case 3: return (l + 16) % 64;
        case 4: return l % 16;
        case 5: return l % 16 + 16;
        case 6: return l % 16 + 32;
        default: return l % 16 + 48;
      }
    };
    const double sign_a = f64 && (in.blgp & 1) ? -1.0 : 1.0, sign_b = f64 && (in.blgp & 2) ? -1.0 : 1.0, sign_c = f64 && (in.blgp & 4) ? -1.0 : 1.0;
    // MODE.FP_DENORM's input bit, for the 32-bit float forms (not the xf32 ones): "V_MFMA_F32_*_F32 instructions ... honor the
    // denormal-handling flags in MODE" (7.3); C and the result "ignore MODE.denorm".
    const bool flush_in = !(w.mode & 0x10);
    const auto reg = [&](const Operand& o, uint32_t k, uint32_t lane) -> uint32_t {
      if (o.kind == OperandKind::Agpr) return o.index + k < w.agpr.size() ? w.agpr[o.index + k][lane] : 0;
      if (o.kind == OperandKind::Vgpr) return w.vgpr[o.index + k][lane];
      // An inline constant, the same in every lane and register: a float
      // constant a float's bits in each, whatever the operand's width.
      if (o.kind == OperandKind::InlineFloat) return as_bits(static_cast<float>(o.fvalue));
      return static_cast<uint32_t>(scalar(w, o));
    };
    // Value e of a source's run in one lane: a half or a bfloat16 (two to a
    // register), a signed byte (four), a float or an int32, or a double (a
    // register pair). A bfloat16 is a float's top half, so it widens exactly.
    // A small float of `bits` bits, element e of a run packed from the first
    // register's lowest bit up: a 6-bit one may straddle two registers.
    const auto packed = [&](const Operand& o, uint32_t bits, uint32_t e, uint32_t lane) -> uint32_t {
      const uint32_t at = e * bits, word = at / 32, shift = at % 32;
      uint64_t v = reg(o, word, lane);
      if (shift + bits > 32 && word + 1 < o.width) v |= static_cast<uint64_t>(reg(o, word + 1, lane)) << 32;
      return static_cast<uint32_t>(v >> shift) & ((1u << bits) - 1);
    };
    const auto value = [&](const Operand& o, char type, uint32_t e, uint32_t lane) -> double {
      if (type == 'x') {   // an f8f6f4 source: its format is CBSZ's (A) or BLGP's (B)
        const uint32_t f = &o == &in.src[0] ? in.cbsz : in.blgp;
        const F8& t = f == 0 ? kOcpFp8 : f == 1 ? kOcpBf8 : f == 2 ? kFp6 : f == 3 ? kBf6 : kFp4;
        return f8_to_float(packed(o, static_cast<uint32_t>(t.bits), e, lane), t);
      }
      if (type == 'b') return static_cast<double>(as_float((reg(o, e / 2, lane) >> (16 * (e % 2))) << 16));
      if (type == 'c') return static_cast<double>(static_cast<int8_t>(reg(o, e / 4, lane) >> (8 * (e % 4))));
      if (type == 'e' || type == 'g') return f8_to_float(reg(o, e / 4, lane) >> (8 * (e % 4)), type == 'e' ? fp8() : bf8());
      if (type == 'i') return static_cast<double>(static_cast<int32_t>(reg(o, e, lane)));
      if (type == 'h') return half_bits_to_double(static_cast<uint16_t>(reg(o, e / 2, lane) >> (16 * (e % 2))));
      if (type == 'f') return static_cast<double>(as_float(reg(o, e, lane)));
      if (type == 'F') {
        // XF32: "32-bit floats but the mantissa truncated to 10 bits (not including the leading 1)"
        // (the MI300 ISA guide, V_MFMA_F32_16X16X8_XF32; its 7.1 says "round the mantissa to 10 bits" once), denormals kept.
        // Infinities and NaNs stay. Truncation is also what hipBLASLt's golden reference for its xf32 kernels does
        // (tensilelite/include/Tensile/DataTypes_XFloat32.hpp: "truncate lower 13 bits of IEEE float to convert to XFloat32",
        // `u.p &= 0xFFFFE000`; client/cpu_gemm_driver.cpp: "XFloat32 ... truncates float operands to a 10-bit mantissa"); the
        // round-to-nearest-even xfloat32 of rocBLAS and rocWMMA (rocblas_xfloat32.h) is the host type a program converts with.
        uint32_t bits = reg(o, e, lane);
        if ((bits & 0x7F800000u) != 0x7F800000u) bits &= ~0x1FFFu;
        return static_cast<double>(as_float(bits));
      }
      if (o.kind == OperandKind::InlineFloat) return o.fvalue;
      return as_double(reg(o, 2 * e, lane) | static_cast<uint64_t>(reg(o, 2 * e + 1, lane)) << 32);
    };
    // CBSZ broadcasts one block's A to each group of 2^CBSZ blocks: "Setting CBSZ such that (1 << CBSZ) exceeds the number of blocks the MFMA
    // instruction processes is undefined" (CDNA3 guide, 7.1.5.1; the calculator at github.com/ROCm/amd_matrix_instruction_calculator
    // refuses it too: "may only contain values between 0 - log2(blocks)"). Refused rather than guessed at.
    if (in.a_bcast_size && (1u << in.a_bcast_size) > s.blocks)
      throw Error::make(Err::Unsupported, in.name, " with CBSZ ", static_cast<uint32_t>(in.a_bcast_size), ", which broadcasts to more blocks than the instruction has (",
                        s.blocks, "): the guide calls that undefined");
    MatrixPlan& plan = matrix_plan(s);
    const uint32_t lanes_per_block = plan.lanes_per_block, per_lane = plan.per_lane, outs = plan.outs;
    // The operands' values, widened to double: A by row, B by column (so each dot product reads two contiguous runs),
    // C as it is; the buffers are the thread's, not made and freed by each instruction.
    plan.a.assign(size_t{s.blocks} * s.m * s.k, 0.0);
    plan.b.assign(size_t{s.blocks} * s.k * s.n, 0.0);
    plan.c.assign(size_t{s.blocks} * s.m * s.n, 0.0);
    double* const ap = plan.a.data();
    double* const bp = plan.b.data();
    double* const cp = plan.c.data();
    std::vector<uint8_t> kept(sparse ? size_t{s.blocks} * s.m * s.k : 0, 0);   // (the sparse forms: where A has a value)
    // (gfx950's: A's values as they are stored, k / 2 a row, and the k each one's index names)
    khattak::Model sparse_km = khattak::Model::Cdna3;
    const bool by_slot = sparse && sparse_card_sum(s.in, s.in_b, s.out, sparse_km, s.k);
    std::vector<double> stored(by_slot ? plan.a.size() / 2 : 0, 0.0);
    std::vector<uint32_t> stored_k(stored.size(), 0);
    // gfx950's scaled forms: a value at K is scaled by 2^(e - 127) of the scale of its row (A) or column (B) and block K / 32 of K
    // (CDNA4 guide, 7.2: "one scale value for every 32 K-dimension values"). The scale layout (7.2.1) puts the scales of row i
    // in lanes i, i + M, ... one block of K a lane group: block q of row i is byte OPSEL of the scale register of lane i + M * q.
    // e is that E8M0 byte, or an inline float constant's exponent. 0xFF is the format's NaN.
    const auto scale_of = [&](const Operand& o, uint32_t sel, uint32_t row, uint32_t block) -> double {
      const uint32_t e = o.kind == OperandKind::InlineFloat
                             ? (as_bits(static_cast<float>(o.fvalue)) >> 23) & 0xFF
                             : (lane_src(w, o, row + s.m * block) >> (8 * sel)) & 0xFF;
      return e == 0xFF ? std::numeric_limits<double>::quiet_NaN() : std::ldexp(1.0, static_cast<int>(e) - 127);
    };
    // Where an f8f6f4 source keeps K (CDNA4 guide, 7.1.5.1, the dense layouts of 8-bit and smaller): lane group g holds 32 values,
    // element e of its run. 4- and 6-bit ones are 32 in a piece, K = 32 g + e. 8-bit ones are two runs of 16 (registers 0-3, then
    // 4-7): K = 16 g + e % 16, the second run half the instruction's K on (64 of 128, 32 of 64). That is the layout Triton's dot
    // operand (kWidth 16, tiled along K) hands real gfx950 hardware. A and B may be of different formats: a product pairs the
    // values of one K, not of one slot, and the scale of a value is the one of its K block, whichever lane group holds the value.
    const auto f8f6f4_k = [&](const Operand& o, uint32_t g, uint32_t e) -> uint32_t {
      const uint32_t f = &o == &in.src[0] ? in.cbsz : in.blgp;
      return f <= 1 ? 16 * g + e % 16 + e / 16 * (s.k / 2) : 32 * g + e;
    };
    // The common cases, sources in registers and neither scaled nor sparse: binary16, a pair to a register, and a float
    // accumulator, are read straight from the registers.
    const auto in_regs = [](const Operand& o) { return o.kind == OperandKind::Vgpr || o.kind == OperandKind::Agpr; };
    const bool halves = !sparse && !in.scaled && !b_perm && s.in == 'h' && (s.in_b == 0 || s.in_b == 'h') && per_lane % 2 == 0 &&
                        in_regs(in.src[0]) && in_regs(in.src[1]);
    const bool float_c = !sparse && s.out == 'f' && in_regs(in.src[2]);
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const MatrixPlan::Lane& L = plan.lane[lane];
      const uint32_t bl = L.bl, within = L.within, g = L.g;
      // With CBSZ, a block takes its A from block ABID of its group of 2^CBSZ:
      // the same place in that block's lanes.
      const uint32_t a_block = in.a_bcast_size ? (bl >> in.a_bcast_size << in.a_bcast_size) + in.a_bcast_id : bl;
      const uint32_t a_lane = !in.a_bcast_size ? lane : a_block < s.blocks ? a_block * lanes_per_block + within : lane;
      const bool small = s.in == 'x';
      if (halves) {
        // Two halves to a register: one read, two widenings (and no scale to apply).
        double* const da = ap + L.a_row + g * per_lane;
        double* const db = bp + L.b_row + g * per_lane;
        for (uint32_t e = 0; e < per_lane; e += 2) {
          const uint32_t ra = reg(in.src[0], e / 2, a_lane), rb = reg(in.src[1], e / 2, lane);
          da[e] = half_bits_to_double(static_cast<uint16_t>(ra)), da[e + 1] = half_bits_to_double(static_cast<uint16_t>(ra >> 16));
          db[e] = half_bits_to_double(static_cast<uint16_t>(rb)), db[e + 1] = half_bits_to_double(static_cast<uint16_t>(rb >> 16));
        }
      }
      for (uint32_t e = 0; e < per_lane && !halves; ++e) {
        const auto flushed = [&](double v, char type) {
          return type == 'f' && flush_in && v != 0 && std::fabs(v) < 1.17549435e-38 ? std::copysign(0.0, v) : v;
        };
        const uint32_t ka = small ? f8f6f4_k(in.src[0], g, e) : g * per_lane + e;
        const uint32_t kb_small = small ? f8f6f4_k(in.src[1], g, e) : 0;
        const double sa = in.scaled ? scale_of(in.src[3], in.scale_sel & 3, lane % s.m, ka / 32) : 1.0;
        const double sb = in.scaled ? scale_of(in.src[4], in.scale_sel >> 2, lane % s.n, kb_small / 32) : 1.0;
        if (!sparse) ap[L.a_row + ka] = mfma_scale_mul(flushed(value(in.src[0], s.in, e, a_lane), s.in), sa) * sign_a;
        // gfx950's sparse forms, whose B is eight registers, split it: the
        // first four hold the lane group's run of K in the first half, the
        // last four the same run K/2 on (the CDNA4 guide's layout tables),
        // where A's run is K's in one piece -- as hipSPARSELt lays both out.
        const uint32_t half = per_lane / 2;
        const uint32_t kb = sparse && in.src[1].width == 8 ? e / half * (s.k / 2) + g * half + e % half : small ? kb_small : g * per_lane + e;
        bp[L.b_row + kb] = mfma_scale_mul(flushed(value(in.src[1], s.in_b ? s.in_b : s.in, e, b_lane_of(lane)), s.in_b ? s.in_b : s.in), sb) * sign_b;
      }
      if (sparse) {
        // A lane's A holds two values of each four along K, packed; the
        // index register says, two bits a value, which of the four each is.
        // A lane's run of K has one bit of indices a value, so a register
        // holds 32 / per_lane sets of them: CBSZ zero lets ABID pick one.
        const uint32_t sets = 32 / per_lane, set = (in.cbsz == 0 ? in.abid : 0u) % sets;
        const uint32_t idx = reg(in.src[2], 0, lane) >> (set * per_lane);
        for (uint32_t v = 0; v < per_lane / 2; ++v) {
          const uint32_t at = (idx >> (2 * v)) & 3;
          const size_t at_k = L.a_row + g * per_lane + 4 * (v / 2) + at;
          const double a = value(in.src[0], s.in, v, lane);
          // Two indices of a pair may name the same place: the card multiplies both values by the B there and adds both (every form on an
          // MI350X, 2026-12-24, and the f16 forms on an MI300X, 2026-12-17).
          ap[at_k] = v % 2 && at == ((idx >> (2 * v - 2)) & 3) ? nan_add<1>(ap[at_k], a) : a;   // (nan_add: of two NaNs, the second in every build)
          kept[at_k] = 1;
          if (by_slot) {
            const size_t slot = (L.a_row + g * per_lane) / 2 + v;
            stored[slot] = a;
            stored_k[slot] = g * per_lane + 4 * (v / 2) + at;
          }
        }
      }
      const uint32_t* const place = &plan.c_off[size_t{lane} * outs];
      if (float_c) {
        for (uint32_t r = 0; r < outs; ++r) cp[place[r]] = static_cast<double>(as_float(reg(in.src[2], r, lane)));
      } else {
        for (uint32_t r = 0; r < outs; ++r) cp[place[r]] = value(sparse ? in.dst[0] : in.src[2], s.out, r, lane) * sign_c;
      }
    }
    // gfx90a's binary16 and bfloat16 forms as the FTTN paper reports of an MI250X (mfma_math.hpp): subnormals read as zero, then
    // one binary32 rounding a product.
    khattak::Model km = khattak::Model::Cdna2;
    const bool kh = !sparse && !in.scaled && khattak_for(s.in, s.in_b, s.out, km, s.k);
    const bool f32c = !sparse && !in.scaled && f32_chain_for(s.in, s.out, s.k);
    const bool seq32 = !kh && !sparse && !in.scaled && cdna2_sum(s.in, s.in_b, s.out);
    if (seq32) {
      const double min_normal = s.in == 'h' ? 0x1p-14 : 0x1p-126;
      cdna2_flush_inputs(ap, plan.a.size(), min_normal);
      cdna2_flush_inputs(bp, plan.b.size(), min_normal);
      cdna2_flush_inputs(cp, plan.c.size(), 0x1p-126);
    }
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const uint32_t* const cs = &plan.c_off[size_t{lane} * outs];
      const uint32_t* const as = &plan.a_off[size_t{lane} * outs];
      const uint32_t* const bs = &plan.b_off[size_t{lane} * outs];
      uint32_t r = 0;
      if (kh) {
        for (; r < outs; ++r)
          set_word(w, in.dst[0], r, lane, as_bits(static_cast<float>(khattak::dot(km, s.in, s.in_b ? s.in_b : s.in, ap + as[r], bp + bs[r], 1, s.k, cp[cs[r]]))));
      }
      if (by_slot) {
        std::vector<double> x(s.k / 2);
        for (; r < outs; ++r) {
          const double* const av = stored.data() + as[r] / 2;
          for (uint32_t v = 0; v < s.k / 2; ++v) x[v] = bp[bs[r] + stored_k[as[r] / 2 + v]];
          set_word(w, in.dst[0], r, lane, as_bits(static_cast<float>(khattak::dot(sparse_km, s.in, s.in_b ? s.in_b : s.in, av, x.data(), 1, s.k / 2, cp[cs[r]]))));
        }
      }
      if (f32c) {
        for (; r < outs; ++r) set_word(w, in.dst[0], r, lane, as_bits(static_cast<float>(f32_chain(ap + as[r], bp + bs[r], 1, s.k, cp[cs[r]]))));
      }
      if (seq32) {
        for (; r < outs; ++r) {
          double sum = cdna2_dot_seq32(ap + as[r], bp + bs[r], 1, s.k, cp[cs[r]]);
          if (sum != sum) {
            const double d = mfma_dot_ordered(ap + as[r], bp + bs[r], s.k, cp[cs[r]]);
            if (d != d) sum = d;
          }
          set_word(w, in.dst[0], r, lane, as_bits(static_cast<float>(sum)));
        }
      }
      // Float results four at a time: four sums with nothing between them, each taken in the order it always was.
      if (s.out == 'f' && !sparse) {   // (the sparse forms sum only the products A's indices keep: below)
        for (; r + 4 <= outs; r += 4) {
          const double* const rows[4] = {ap + as[r], ap + as[r + 1], ap + as[r + 2], ap + as[r + 3]};
          const double* const cols[4] = {bp + bs[r], bp + bs[r + 1], bp + bs[r + 2], bp + bs[r + 3]};
          const double start[4] = {cp[cs[r]], cp[cs[r + 1]], cp[cs[r + 2]], cp[cs[r + 3]]};
          double sum[4];
          mfma_dot4(rows, cols, s.k, start, sum);
          for (uint32_t t = 0; t < 4; ++t) set_word(w, in.dst[0], r + t, lane, as_bits(static_cast<float>(sum[t])));
        }
      }
      for (; r < outs; ++r) {
        const double* const arow = ap + as[r];
        const double* const bcol = bp + bs[r];
        const double c0 = cp[cs[r]];
        if (s.out == 'i') {
          if (sparse) {   // (only the products A's indices keep: a NaN or infinity in B at a pruned place changes nothing)
            int64_t isum = static_cast<int64_t>(c0);
            for (uint32_t k = 0; k < s.k; ++k)
              if (kept[as[r] + k]) isum = wrap_madd(isum, static_cast<int64_t>(arow[k]), static_cast<int64_t>(bcol[k]));
            set_word(w, in.dst[0], r, lane, static_cast<uint32_t>(isum));
            continue;
          }
          set_word(w, in.dst[0], r, lane, static_cast<uint32_t>(mfma_dot_int(arow, bcol, s.k, static_cast<int64_t>(c0))));
          continue;
        }
        double sum;
        if (sparse) {
          sum = c0;
          for (uint32_t k = 0; k < s.k; ++k) {
            if (!kept[as[r] + k]) continue;
            if (s.out == 'd') sum = host_fma(arow[k], bcol[k], sum);
            else sum = mfma_add_o<SPARSE_ORDER>(sum, mfma_mul_o<SPARSE_ORDER>(arow[k], bcol[k]));
          }
        } else {
          sum = s.out == 'd' ? mfma_dot_fma(arow, bcol, s.k, c0) : mfma_dot(arow, bcol, s.k, c0);
        }
        if (s.out == 'd') {
          const uint64_t bits = as_bits(sum);
          set_word(w, in.dst[0], 2 * r, lane, static_cast<uint32_t>(bits));
          set_word(w, in.dst[0], 2 * r + 1, lane, static_cast<uint32_t>(bits >> 32));
        } else {
          set_word(w, in.dst[0], r, lane, as_bits(static_cast<float>(sum)));
        }
      }
    }
  }


  // What s_set_gpr_idx_on does to an instruction: each vector register
  // operand it enabled is moved on by M0's low byte.
  // gfx1250: MODE holds the same eight bits s_set_vgpr_msb sets: DST in 13:12, SRC0 in 15:14, SRC1 in 17:16, SRC2 in 19:18
  // (CDNA5 ISA, MODE register); s_set_vgpr_msb's immediate is {dst, src2, src1, src0}, two bits each. So a write to MODE
  // (s_setreg_b32) changes the registers the following instructions name, and a read of MODE shows what s_set_vgpr_msb set.
  static void set_mode_msb_bits(Wave& w) {
    const uint32_t m = w.vgpr_msb;
    w.mode = (w.mode & ~(0xFFu << 12)) | (m >> 6 & 3) << 12 | (m & 3) << 14 | (m >> 2 & 3) << 16 | (m >> 4 & 3) << 18;
  }
  static void take_msb_from_mode(Wave& w) {
    const uint32_t d = w.mode >> 12 & 3, s0 = w.mode >> 14 & 3, s1 = w.mode >> 16 & 3, s2 = w.mode >> 18 & 3;
    w.vgpr_msb = static_cast<uint8_t>(d << 6 | s2 << 4 | s1 << 2 | s0);
  }
  // gfx1250: the two top bits of each vector register's number come from the wave's s_set_vgpr_msb setting, by the
  // operand's place in the instruction (the destination, then sources 0 to 2); a scalar, a constant or any other operand is
  // as it was. The wave's register file grows to hold what is named.
  static void apply_vgpr_msb(Wave& w, Inst* in) {
    const uint32_t dst = (w.vgpr_msb >> 6) & 3, src[3] = {w.vgpr_msb & 3u, (w.vgpr_msb >> 2) & 3u, (w.vgpr_msb >> 4) & 3u};
    const auto bump = [&](Operand& o, uint32_t msb) {
      if (o.kind != OperandKind::Vgpr) return;
      o.index += msb << 8;
      w.vgpr.grow(o.index + std::max<uint32_t>(o.width, 1));
      w.tier.ok = false;   // (the file may have moved)
    };
    for (Operand& o : in->dst) bump(o, dst);
    for (size_t k = 0; k < in->src.size(); ++k) bump(in->src[k], k < 3 ? src[k] : 0);
    for (Inst& half : in->dual) apply_vgpr_msb(w, &half);
  }
  static void index_gprs(const Wave& w, Inst* in) {
    const uint32_t by = w.m0 & 0xFF;
    for (uint32_t k = 0; k < in->src.size() && k < 3; ++k)
      if ((w.gpr_idx >> k) & 1 && in->src[k].kind == OperandKind::Vgpr) in->src[k].index += by;
    if ((w.gpr_idx & 8) && !in->dst.empty() && in->dst[0].kind == OperandKind::Vgpr) in->dst[0].index += by;
  }

  // Runs one instruction. Returns false when the wave has stopped or parked
  // at a barrier, so the group can run another wave.
  // VGPU_TRACE_WAVE=1: each instruction a work-group's first wave runs, and
  // what lane 0 (VGPU_TRACE_LANE=n: lane n) of its destination holds after,
  // on stderr -- the view a debugger's single-step gives of one wave.
  struct Traced {
    const Machine& m;
    const Wave& w;
    const Inst& in;
    uint64_t pc;
    ~Traced() {
      static const uint32_t lane = [] {
        const char* t = std::getenv("VGPU_TRACE_LANE");
        return t && *t ? static_cast<uint32_t>(std::atoi(t)) & 63 : 0u;
      }();
      std::string after;
      char b[48];
      const auto show = [&](const Inst& x) {
        for (const Operand& o : x.dst) {
          if (o.kind == OperandKind::Vgpr) {
            for (uint32_t k = 0; k < o.width && k < 4; ++k) {
              std::snprintf(b, sizeof b, " v%u=%08x", o.index + k, w.vgpr[o.index + k][lane]);
              after += b;
            }
          } else if (o.kind == OperandKind::Sgpr) {
            for (uint32_t k = 0; k < o.width && k < 16; ++k) {
              std::snprintf(b, sizeof b, " s%u=%08x", o.index + k, w.sgpr[o.index + k]);
              after += b;
            }
          }
        }
      };
      show(in);
      for (const Inst& h : in.dual) show(h);
      std::snprintf(b, sizeof b, " exec=%llx", static_cast<unsigned long long>(w.exec));
      std::fprintf(stderr, "%6llx  %-56s%s%s\n", static_cast<unsigned long long>(pc - m.d.code_base),
                   gcn::to_text(in).c_str(), after.c_str(), b);
    }
  };
  static bool tracing() {
    static const bool on = [] {
      const char* t = std::getenv("VGPU_TRACE_WAVE");
      return t && *t && *t != '0';
    }();
    return on;
  }

  // Where the debugger (VGPU_DEBUG) stops a wave, what it sees of it.
  void debug_stop(Wave& w, Group& g) {
    debug::WaveView v;
    v.kernel = d.kernel ? d.kernel->name : std::string("?");
    v.pc = w.pc;
    v.offset = w.pc - d.code_base - (d.kernel ? d.kernel->entry : 0);
    std::copy(std::begin(g.id), std::end(g.id), v.group);
    v.wave = w.first_lane / w.lanes;
    v.lanes = w.lanes;
    v.exec = &w.exec;
    v.vcc = &w.vcc;
    v.scc = &w.scc;
    v.m0 = &w.m0;
    v.mode = &w.mode;
    v.sgpr = w.sgpr;
    v.sgprs = kSgprs;
    v.vgpr = reinterpret_cast<uint32_t (*)[kLanes]>(w.vgpr.r.data());
    v.vgprs = static_cast<uint32_t>(w.vgpr.r.size());
    v.lds = &g.lds;
    v.memory = &mem;
    v.disassemble = [this](uint64_t pc, uint32_t* size) -> std::string {
      try {
        const Inst& in = fetch(pc);
        *size = in.size;
        return gcn::to_text(in);
      } catch (const std::exception& e) {
        *size = 0;
        return std::string("(") + e.what() + ")";
      }
    };
    debug::stop(v, &w);
  }

  // The global wave sync (GWS) barrier, which gfx10's cooperative groups
  // sync a grid with: the kernel names the resource by M0's bits 21:16 plus
  // the instruction's offset, and passes (in its first active lane) how many
  // waves, less one, the barrier waits for; ROCm's runtime initializes the
  // resource before a cooperative launch. A wave arrives once, then gives way
  // to the others (as s_sleep does) and tries again on its next turn, until
  // that many have arrived; then all of them go on. A cooperative launch runs
  // its work-groups on one machine, which keeps the counts.
  struct GwsBarrier {
    uint64_t arrived = 0, generation = 0;
  };
  std::map<uint32_t, GwsBarrier> gws;
  // gfx1250 clusters (CDNA5 ISA 2.3 and 5.6): the work-groups of the cluster this machine is running, which run side by side in one thread,
  // and the cluster barrier (-3): one signal per work-group (the compiler has a wave signal after the work-group barrier), complete
  // when every work-group still running has signalled; every wave then goes past its s_barrier_wait -3.
  std::vector<Group*> cluster_groups;
  uint32_t cluster_members = 0, cluster_signaled = 0;
  void cluster_barrier_complete() {
    cluster_signaled = 0;
    for (Group* g : cluster_groups)
      for (Wave& wv : g->waves) {
        if (wv.cl_wait) wv.cl_wait = false, wv.cl_complete = false;
        else if (!wv.done) wv.cl_complete = true;
      }
  }
  bool gws_barrier(Wave& w, const Inst& in) {
    const OpName op(in);
    if (op == "ds_gws_init"_op) return true;   // the count comes with each barrier
    if (op != "ds_gws_barrier"_op)
      throw Error::make(Err::Unsupported, in.name, ": GWS semaphores are not modelled");
    if (!d.cooperative)
      throw Error::make(Err::Unsupported, "a GWS barrier outside a cooperative launch, whose work-groups are not all "
                                          "resident at once");
    if (!w.exec) return true;
    GwsBarrier& b = gws[((w.m0 >> 16) & 0x3F) + static_cast<uint32_t>(in.offset)];
    if (!w.gws_waiting) {
      const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(w.exec));
      const uint64_t waves = uint64_t{static_cast<uint32_t>(lane_src(w, in.src[0], lane))} + 1;
      if (++b.arrived >= waves) {
        b.arrived = 0;
        ++b.generation;
        return true;
      }
      w.gws_waiting = true;
      w.gws_generation = b.generation;
    } else if (b.generation != w.gws_generation) {
      w.gws_waiting = false;
      return true;
    }
    w.pc -= in.size;   // not yet: this instruction again on the wave's next turn
    return false;
  }

  // gfx1250's barriers, after the CDNA 5 ISA document's section 5.6. The work-group barrier (-1) is the scheduler's own:
  // a wave signals it here and waits at it in step(). A named barrier (1 to 16) holds a count of the waves that must
  // signal it; a wave joins one, and waits for it to complete. The trap barrier and the cluster barriers do nothing
  // (a cluster here is one work-group), and so does barrier 0, the null barrier. Every named barrier is taken as
  // allocated, though a dispatch may have asked for fewer. A wave that ends is not taken out of a named barrier's
  // member count.
  struct BarrierRef {
    int id;
    uint32_t members;   // M0[22:16], where M0 names the barrier; zero for an inline constant
  };
  static BarrierRef barrier_ref(const Wave& w, const Operand& o) {
    if (o.kind == OperandKind::M0) return {static_cast<int>(w.m0 & 31), (w.m0 >> 16) & 0x7F};
    return {static_cast<int>(static_cast<int32_t>(o.value)), 0};
  }
  // A barrier completes: the waves that joined it hear of it, and those waiting go on.
  static void named_barrier_complete(Group& g, int id) {
    g.nb_signaled[id] = 0;
    for (Wave& wv : g.waves) {
      if (wv.nb_joined != id) continue;
      if (wv.nb_wait) wv.nb_wait = false, wv.nb_complete = false;
      else wv.nb_complete = true;
    }
  }
  bool gfx1250_barrier(Wave& w, const Inst& in, Group& g) {
    const OpName op(in);
    const BarrierRef b = barrier_ref(w, in.src.empty() ? Operand{} : in.src.back());
    const bool named = b.id >= 1 && b.id <= 16;
    switch (op.hash()) {
  case "s_barrier_signal"_op.hash: case "s_barrier_signal_isfirst"_op.hash:
    if (!(op == "s_barrier_signal"_op || op == "s_barrier_signal_isfirst"_op)) goto L_ladder_24;
    {
      const bool isfirst = op == "s_barrier_signal_isfirst"_op;
      if (b.id == -1) {
        if (isfirst) w.scc = g.wg_signaled == 0;
        ++g.wg_signaled;
      } else if (b.id == -3) {
        if (!cluster_groups.empty()) {   // (outside a cluster the cluster barrier is a no-op)
          if (isfirst) w.scc = cluster_signaled == 0;
          ++cluster_signaled;
          if (cluster_members && cluster_signaled >= cluster_members) cluster_barrier_complete();
        }
      } else if (named) {
        if (b.members) g.nb_members[b.id] = b.members;
        if (isfirst) w.scc = g.nb_signaled[b.id] == 0;
        ++g.nb_signaled[b.id];
        if (g.nb_members[b.id] && g.nb_signaled[b.id] >= g.nb_members[b.id]) named_barrier_complete(g, b.id);
      }
    }
    break;
  case "s_barrier_init"_op.hash:
    if (!(op == "s_barrier_init"_op)) goto L_ladder_24;
    {
      if (named) {
        if (b.members) g.nb_members[b.id] = b.members;
        g.nb_signaled[b.id] = 0;
      }
    }
    break;
  case "s_barrier_join"_op.hash:
    if (!(op == "s_barrier_join"_op)) goto L_ladder_24;
    {
      w.nb_joined = named ? static_cast<uint8_t>(b.id) : 0;
      w.nb_complete = false;
    }
    break;
  case "s_get_barrier_state"_op.hash:
    if (!(op == "s_get_barrier_state"_op)) goto L_ladder_24;
    {
      // { 0:5, namedBarrierCount / 4 : 3, 0, signalCnt : 7, 0:5, memberCnt : 7, 0:3, valid }
      uint32_t members = 0, signaled = 0, valid = 0;
      if (b.id == -1) members = static_cast<uint32_t>(g.waves.size()), signaled = g.wg_signaled, valid = 1;
      else if (named) members = g.nb_members[b.id], signaled = g.nb_signaled[b.id], valid = 1;
      write_scalar(w, in.dst[0], (4u << 24) | (signaled & 0x7F) << 16 | (members & 0x7F) << 4 | valid);
    }
    break;
  default: L_ladder_24: break;
}
    // s_wakeup_barrier wakes sleeping waves, and none here sleeps for good.
    return true;
  }
  // s_barrier_wait on a barrier other than the work-group's: false where the wave has to wait.
  bool gfx1250_named_wait(Wave& w, int id) {
    if (id < 1 || id > 16 || w.nb_joined == 0) return true;   // the null, trap and cluster barriers, and no barrier joined
    if (w.nb_complete) {
      w.nb_complete = false;
      return true;
    }
    w.nb_wait = true;
    return false;
  }
  void gfx1250_barrier_leave(Wave& w, Group& g) {
    const int id = w.nb_joined;
    w.nb_joined = 0;
    w.nb_complete = w.nb_wait = false;
    w.scc = true;
    if (id == 0) return;
    if (g.nb_members[id]) --g.nb_members[id];
    w.scc = g.nb_members[id] == 0;
    if (g.nb_members[id] && g.nb_signaled[id] >= g.nb_members[id]) named_barrier_complete(g, id);
  }
  static void issued_load(Wave& w) {
    if (w.loads_in_flight < 63) ++w.loads_in_flight;
  }
  // The number of loads an s_waitcnt lets stay outstanding: vmcnt, in the bits the target puts it
  // (gfx9 and gfx10: 3:0 and 15:14; gfx11: 15:10).
  static uint32_t vm_count_of_waitcnt(const Inst& in) {
    const uint32_t imm = in.simm;
    if (in.arch == gcn::Target::Gfx1100) return (imm >> 10) & 0x3F;
    return (imm & 0xF) | ((imm >> 14) & 3) << 4;
  }
  // A wait for loads: all but `allowed` of them must have arrived. A wave of a group with others to run
  // that has loads to wait for gives them a turn first (Wave::soft_yield; run_round).
  static bool waited_for_loads(Wave& w, const Group& g, const Inst&, uint32_t allowed) {
    if (w.loads_in_flight <= allowed) return true;
    w.loads_in_flight = allowed;
    if (g.waves.size() < 2) return true;
    w.soft_yield = true;
    return false;
  }

  // A plain write to memory other waves can see: LDS, or global, flat and buffer memory (not scratch, which is the
  // wave's own, and not atomics, which a card orders where they arrive). Cheap for everything that is not a memory
  // instruction, since it runs on each instruction until the wave's first store of a round.
  static bool is_plain_store(const Inst& in) {
    const uint32_t f = gcn::inst_flags(in);
    switch (in.enc) {
      case gcn::Enc::Ds: return f & gcn::kInstDsWrite;
      case gcn::Enc::Flat: return in.segment != Inst::Segment::Scratch && (f & gcn::kInstStore) && !(f & gcn::kInstAtomic);
      case gcn::Enc::Mubuf:
      case gcn::Enc::Mtbuf: return (f & gcn::kInstStore) && !(f & gcn::kInstAtomic);
      default: return false;
    }
  }

#include "gcn_tier_machine.inc"
  // The pre-decoded tier (amd/src/gcn_tier.cpp): the instruction's handler, when the tier is on and the wave is in a state it
  // models (no VGPR indexing or MSBs, MODE at its default, no tracing, no debugger). A handler does the whole instruction or
  // nothing; what step() would have counted before running it is counted here.
  // Returns 0 when the interpreter is to run the instruction, 1 when it is done, 2 when it is done and the wave gives up its turn.
  static void make_tier_regs(Wave& w, Group& g) {
    w.tier.r = gcn::tier::Regs{reinterpret_cast<uint32_t (*)[64]>(w.vgpr.r.data()), w.sgpr, &w.vcc, &w.exec, &w.pc, &w.scc, w.lanes,
                               &w.loads_in_flight, &w.soft_yield, static_cast<uint32_t>(g.waves.size()), &w.store_gate, g.lds.data(),
                               g.lds.size(), 0};
    w.tier.ok = true;
  }
  int tier_step(Wave& w, Group& g, const Inst& in) {
    if (w.vgpr_msb || w.gpr_idx || w.vskip || !FloatMode::is_default(w.mode)) return 0;
    // Bank conflicts read every lane's address, which the tier's handlers do not give: the interpreter runs the LDS instruction.
    if (d.count_lds_banks && in.fast.unit == gcn::tier::kUnitLds) return 0;
    // Cache lines read every lane's address: the interpreter runs the global loads and stores.
    if (d.count_lines && (in.fast.mach == 1 || in.fast.mach == 2 || in.fast.mach == 4 || in.fast.mach == 5)) return 0;
    if (in.fast.mach) return tier_mach(w, g, in);
    if (__builtin_expect(!w.tier.ok, 0)) make_tier_regs(w, g);
    gcn::tier::Regs& r = w.tier.r;
    r.target = in.target;
    w.pc += in.size;
    const int done = in.fast.run(in.fast, r);
    if (done == 3) {   // a plain store's first of a round: the other waves go first, and nothing of this instruction has happened
      w.pc -= in.size;
      return 2;
    }
    if (!done) {
      w.pc -= in.size;
      gcn::tier::note_bail();
      if (gcn::tier::stats()) gcn::tier::note_interp(in.name.c_str(), true);
      return 0;
    }
    InstructionCounts& c = stats.counts;
    ++c.mix[static_cast<int>(in.mix)];
    c.mops[static_cast<int>(in.mops_type)] += in.mops;
    ++stats.instructions;
    ++*unit_slot[in.fast.unit];
    if (in.fast.lds_rd | in.fast.lds_wr) {   // (an LDS instruction's bytes, as step() counts them)
      if (in.fast.lds_rd) count_bytes(c, w.exec, in.fast.lds_rd, false, true);
      if (in.fast.lds_wr) count_bytes(c, w.exec, in.fast.lds_wr, true, true);
    }
    return done;
  }
  // A debugger session's check before an instruction (the std::string it builds for the kernel's name kept this frame's stack and its
  // protector on every step).
  [[gnu::noinline]] void debug_check(Wave& w, Group& g) {
    if (debug::should_stop(d.kernel ? d.kernel->name : std::string(), w.pc - d.code_base - (d.kernel ? d.kernel->entry : 0), &w))
      debug_stop(w, g);
  }
  // What runs for every instruction a wave issues is this, kept small (a frame of a few words and no stack protector, for the
  // instructions the tier does whole); the interpreter's own work is step_interp's, out of line.
  // The instruction at the wave's program counter, found through the one that ran before it when that remembers it (Inst::next, checked against
  // the program counter: a branch that goes elsewhere this time finds the instruction the long way and leaves a new hint).
  const Inst& fetch_next(Wave& w) {
    if (const Inst* last = w.last) {
      const Inst* c = __atomic_load_n(&last->next.p, __ATOMIC_ACQUIRE);
      if (c && c->pc == w.pc) {
        w.last = c;
        return *c;
      }
    }
    return fetch_slow(w);
  }
  [[gnu::noinline]] const Inst& fetch_slow(Wave& w) {
    const Inst& in = fetch(w.pc);
    if (&in == scratch_inst.get()) {   // (not an instruction of the code object's: no hint to or from it)
      w.last = nullptr;
      return in;
    }
    if (w.last) __atomic_store_n(&w.last->next.p, &in, __ATOMIC_RELEASE);
    w.last = &in;
    return in;
  }
  bool step(Wave& w, Group& g) {
    if (__builtin_expect(debug_on, 0)) debug_check(w, g);
    const Inst& decoded = fetch_next(w);
    if (tier_on) {
      if (decoded.fast.run) {
        if (const int t = tier_step(w, g, decoded)) return t == 1;
      } else if (gcn::tier::stats()) {
        gcn::tier::note_interp(decoded.name.c_str(), false);
      }
    }
    return step_interp(w, g, decoded);
  }
  // ---- Blocks (VGPU_AMD_BLOCKS=1; docs/perf-design/13-amd-compiled-tier.md) ----
  // A straight-line run of tier instructions run as one: what step() and tier_step() ask before each instruction is asked once for the run
  // (the wave's state, which no handler can change), each handler is called as tier_step calls it, and what the run counts is added once.
  // What is left when it returns -- registers, memory, the program counter, the counters -- is what that many steps leave.
  //
  // step() with the instruction already fetched (run_wave_blocks has it in hand; a second fetch_next would find it by the long way).
  bool step_at(Wave& w, Group& g, const Inst& decoded) {
    if (decoded.fast.run) {
      if (const int t = tier_step(w, g, decoded)) return t == 1;
    } else if (gcn::tier::stats()) {
      gcn::tier::note_interp(decoded.name.c_str(), false);
    }
    return step_interp(w, g, decoded);
  }
  // Whether an instruction can be one of a block: the tier's, or one the tier hands to the Machine, but not a barrier and not s_endpgm (Op::mach 3
  // and 6), which stop the wave.
  static bool in_block(const Inst& in) { return in.fast.run && in.fast.mach != 3 && in.fast.mach != 6; }
  // What tier_step asks of the wave before it calls a handler. No handler and none of the Machine's instructions a block holds changes any of it.
  static bool block_state(const Wave& w) { return !(w.vgpr_msb || w.gpr_idx || w.vskip || !FloatMode::is_default(w.mode)); }
  // (Two instructions are not worth a block: entering and leaving one costs about what the plain step of one instruction does.)
  static constexpr size_t kMinBlock = 3, kMaxBlock = 256;
  // (A run of bound integer operations: three or more. Two save about what entering the run costs.)
  static constexpr uint32_t kMinBound = 3;
  // The block that starts at `in` (an instruction of the decode cache's, at the wave's program counter), made the first time; null where
  // fewer than kMinBlock instructions would be in it.
  const gcn::TierBlock* block_at(const Inst& in) {
    const gcn::TierBlock* b = __atomic_load_n(&in.block.p, __ATOMIC_ACQUIRE);
    if (__builtin_expect(!b, 0)) b = make_block(in);
    return b == gcn::TierBlock::none() || b->off.load(std::memory_order_relaxed) ? nullptr : b;
  }
  // A block's first runs say whether it pays: `steps` instructions ran as steps in a run that ended with the wave's turn given up
  // (`stopped`) or not. After kTrialRuns of them the block is kept if a turn was given up no more often than every kStepsAStop
  // instructions (leaving a block and coming back to it costs about what two plain steps do; the same-bits test runs both ways).
  static constexpr uint32_t kTrialRuns = 64, kStepsAStop = 8;
  // ... and the same question for the turns of this dispatch on this thread (run_wave_blocks).
  static constexpr uint32_t kTurnTrial = 256, kStepsATurn = 16;
  [[gnu::noinline]] static void judge_block(const gcn::TierBlock& b, uint64_t steps, bool stopped) {
    b.trial_steps.fetch_add(static_cast<uint32_t>(steps), std::memory_order_relaxed);
    if (stopped) b.trial_stops.fetch_add(1, std::memory_order_relaxed);
    if (b.trial_runs.fetch_add(1, std::memory_order_relaxed) + 1 < kTrialRuns) return;
    if (b.trial_steps.load(std::memory_order_relaxed) < kStepsAStop * b.trial_stops.load(std::memory_order_relaxed)) b.off.store(true, std::memory_order_relaxed);
    b.judged.store(true, std::memory_order_relaxed);
  }
  [[gnu::noinline]] const gcn::TierBlock* make_block(const Inst& in) {
    if (&in == scratch_inst.get()) return gcn::TierBlock::none();   // (not the cache's: fetch() below would free it)
    auto fresh = std::make_unique<gcn::TierBlock>();
    for (const Inst* cur = &in; fresh->insts.size() < kMaxBlock && in_block(*cur);) {
      fresh->insts.push_back(cur);
      fresh->kind.push_back(cur->fast.mach ? gcn::TierBlock::kMach
                                           : gcn::tier::gives_up_turn(cur->fast) || cur->fast.store ? gcn::TierBlock::kTurn : gcn::TierBlock::kPlain);
      if (cur->fast.unit == gcn::tier::kUnitBranch) break;   // (the only handlers that write the program counter: a block ends with one)
      // The instruction after it, which a wave that runs this one reaches next. (One that does not decode is the interpreter's to refuse,
      // when a wave gets there.)
      try {
        const Inst& next = fetch(cur->pc + cur->size);
        if (&next == scratch_inst.get()) break;
        cur = &next;
      } catch (const std::exception&) {
        break;
      }
    }
    const gcn::TierBlock* made = gcn::TierBlock::none();
    if (fresh->insts.size() >= kMinBlock) {
      const uint32_t len = static_cast<uint32_t>(fresh->insts.size());
      // What tier_step counts for the instructions [begin, end), as places in this machine's `stats` (the same places in any machine's):
      // appended to the block's list, the number of entries returned.
      const auto counts_of = [&](uint32_t begin, uint32_t end) {
        uint32_t mix[static_cast<int>(gcn::Mix::Count)] = {}, mops[static_cast<int>(gcn::MopsType::Count)] = {}, unit[5] = {};
        for (uint32_t i = begin; i < end; ++i) {
          const Inst& x = *fresh->insts[i];
          ++mix[static_cast<int>(x.mix)], mops[static_cast<int>(x.mops_type)] += x.mops, ++unit[x.fast.unit];
        }
        const uint32_t first_add = static_cast<uint32_t>(fresh->adds.size());
        const auto add = [&](const uint64_t& counter, uint32_t n) {
          if (n) fresh->adds.push_back({static_cast<uint32_t>(reinterpret_cast<const char*>(&counter) - reinterpret_cast<const char*>(&stats)), n});
        };
        add(stats.instructions, end - begin);
        for (int u = 1; u < 5; ++u) add(*unit_slot[u], unit[u]);
        for (int i = 0; i < static_cast<int>(gcn::Mix::Count); ++i) add(stats.counts.mix[i], mix[i]);
        for (int i = 0; i < static_cast<int>(gcn::MopsType::Count); ++i) add(stats.counts.mops[i], mops[i]);
        return static_cast<uint32_t>(fresh->adds.size()) - first_add;
      };
      // The runs of bound integer operations among the plain instructions (two or more in a row).
      fresh->bound_of.assign(len, 0);
      if (bound_on) {
        const auto constant = [](void* block, uint32_t value) -> int32_t {
          auto& rows = static_cast<gcn::TierBlock*>(block)->constants;
          for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i][0] == value) return ~static_cast<int32_t>(i);
          rows.emplace_back();
          rows.back().fill(value);
          return ~static_cast<int32_t>(rows.size() - 1);
        };
        for (uint32_t i = 0; i < len;) {
          uint32_t end = i;
          std::vector<gcn::tier::BoundInt> ops;
          for (gcn::tier::BoundInt op; end < len && fresh->kind[end] == gcn::TierBlock::kPlain && gcn::tier::bind_int(fresh->insts[end]->fast, &op, constant, fresh.get()); ++end)
            ops.push_back(op);
          if (end - i < kMinBound) {
            i = end + 1;
            continue;
          }
          const uint32_t first_add = static_cast<uint32_t>(fresh->adds.size()), n_adds = counts_of(i, end);
          const uint32_t bytes = static_cast<uint32_t>(fresh->insts[end - 1]->pc + fresh->insts[end - 1]->size - fresh->insts[i]->pc);
          for (uint32_t k = i; k < end; ++k) {
            fresh->kind[k] = k == i ? gcn::TierBlock::kBound : gcn::TierBlock::kBoundIn;
            fresh->bound_of[k] = static_cast<uint32_t>(fresh->bound.size());
          }
          fresh->bound.push_back({i, end, static_cast<uint32_t>(fresh->bound_ops.size()), bytes, first_add, n_adds});
          fresh->bound_ops.insert(fresh->bound_ops.end(), ops.begin(), ops.end());
          i = end;
        }
      }
      // The stretches.
      fresh->stretch_of.resize(len);
      for (uint32_t begin = 0;;) {
        uint32_t end = begin;
        const uint32_t index = static_cast<uint32_t>(fresh->stretches.size());
        for (; end < len && fresh->kind[end] == gcn::TierBlock::kPlain; ++end) fresh->stretch_of[end] = index;
        const uint32_t first_add = static_cast<uint32_t>(fresh->adds.size()), n_adds = counts_of(begin, end);
        fresh->stretches.push_back({begin, end, first_add, n_adds});
        if (end == len) break;
        const uint32_t next = fresh->kind[end] == gcn::TierBlock::kBound ? fresh->bound[fresh->bound_of[end]].end : end + 1;
        for (uint32_t k = end; k < next; ++k) fresh->stretch_of[k] = index;
        begin = next;
      }
      made = fresh.release();
    }
    const gcn::TierBlock* seen = nullptr;
    if (__atomic_compare_exchange_n(&in.block.p, &seen, made, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return made;
    if (made != gcn::TierBlock::none()) delete made;   // (another thread's is the one)
    return seen;
  }
  // What tier_step counts for one instruction a handler did.
  [[gnu::always_inline]] void count_one(const Inst& in) {
    InstructionCounts& c = stats.counts;
    ++c.mix[static_cast<int>(in.mix)];
    c.mops[static_cast<int>(in.mops_type)] += in.mops;
    ++*unit_slot[in.fast.unit];
    ++stats.instructions;
  }
  // ... and for the plain instructions [from, to) of a block.
  [[gnu::noinline]] void count_range(const gcn::TierBlock& b, uint32_t from, uint32_t to) {
    for (uint32_t i = from; i < to; ++i) count_one(*b.insts[i]);
  }
  [[gnu::noinline]] void note_block_run(const gcn::TierBlock& b, uint64_t ran) {
    auto& e = block_runs[&b];
    ++e.first, e.second += ran;
  }
  static std::string block_listing(const void* block) {
    std::string text;
    for (const Inst* in : static_cast<const gcn::TierBlock*>(block)->insts) text += "\n             " + gcn::to_text(*in);
    return text;
  }
  void flush_block_stats() {
    const std::string kernel = d.kernel ? d.kernel->name : std::string("?");
    for (const auto& [b, n] : block_runs)
      gcn::tier::note_block(kernel.c_str(), b->insts[0]->pc - d.code_base, static_cast<uint32_t>(b->insts.size()), n.first, n.second, block_listing, b);
    gcn::tier::note_block_totals(stats.instructions, block_instructions);
  }
  // How a block's run ended.
  enum BlockEnd {
    kBlockOn,        // at its last instruction, or at the last the turn had room for: the wave goes on
    kBlockStop,      // an instruction gave up the wave's turn (step() false)
    kBlockInterp,    // an instruction was handed back: the wave is at it, nothing of it done, and step_at runs it
  };
  // The wave leaves `b` with its instruction `at` the next to run (Wave::blk: run_wave_blocks goes on from there), `ran` of them done from `from` on.
  [[gnu::always_inline]] uint64_t leave_block(Wave& w, const gcn::TierBlock& b, uint32_t from, uint32_t at, uint32_t ran, BlockEnd how, BlockEnd* end) {
    w.blk = &b, w.blk_at = at;
    if (at) w.last = b.insts[at - 1];
    block_instructions += at - from;
    if (__builtin_expect(block_stats, 0)) note_block_run(b, at - from);
    *end = how;
    return ran;
  }
  // Runs the instructions of `b` in order from its instruction `from`, at most `room` of them. Returns how many ran as a step that returns
  // true does; `end` says what follows. An instruction that gave up the wave's turn after it was done (a wait for loads) is not one of the
  // number returned, as its step returned false.
  //
  // A stretch of plain instructions is the handlers called as tier_step calls them, and its counters added once when all of it ran (one by
  // one for the part that ran, otherwise). The instruction after a stretch is one that can end the turn or the Machine's: a handler's answer
  // is taken as tier_step takes it; the Machine's instruction is tier_mach, which counts itself and moves the program counter itself, with
  // everything before it counted already (s_memtime reads the count) and block_pc -- what run_round names in the error -- on it should it throw.
  uint64_t run_block(Wave& w, Group& g, const gcn::TierBlock& b, uint32_t from, uint64_t room, BlockEnd* end) {
    if (__builtin_expect(!w.tier.ok, 0)) make_tier_regs(w, g);
    gcn::tier::Regs& r = w.tier.r;
    const Inst* const* const insts = b.insts.data();
    const uint32_t len = static_cast<uint32_t>(b.insts.size());
    const uint32_t limit = room < len - from ? from + static_cast<uint32_t>(room) : len;   // the instruction the turn's room ends before
    uint32_t i = from;
    for (const gcn::TierBlock::Stretch* s = &b.stretches[b.stretch_of[from]];; ++s) {
      const uint32_t first = i, stop = s->end < limit ? s->end : limit;
      for (; i < stop; ++i) {
        const Inst& in = *insts[i];
        r.target = in.target;
        w.pc += in.size;
        if (__builtin_expect(in.fast.run(in.fast, r) != 1, 0)) {   // handed back: nothing of it done
          w.pc -= in.size;
          count_range(b, first, i);
          return leave_block(w, b, from, i, i - from, kBlockInterp, end);
        }
      }
      if (__builtin_expect(first == s->begin && i == s->end, 1)) {
        char* const counters = reinterpret_cast<char*>(&stats);
        for (const gcn::TierBlock::Add *a = b.adds.data() + s->first_add, *e = a + s->n_adds; a != e; ++a) *reinterpret_cast<uint64_t*>(counters + a->at) += a->n;
      } else if (i != first) {
        count_range(b, first, i);
      }
      if (i == len) {   // the whole block
        w.blk = nullptr;
        w.last = insts[len - 1];
        block_instructions += len - from;
        if (__builtin_expect(block_stats, 0)) note_block_run(b, len - from);
        *end = kBlockOn;
        return len - from;
      }
      if (i == limit) return leave_block(w, b, from, i, i - from, kBlockOn, end);   // the turn's room ended first
      const Inst& in = *insts[i];
      if (b.kind[i] >= gcn::TierBlock::kBound) {
        // A run of bound integer operations, from its instruction i on (its first, or one further on where the wave left the block inside
        // it). Every lane on and room for the rest of it: the lane kernels on the rows. Otherwise the handlers, one at a time.
        const gcn::TierBlock::BoundRun& run = b.bound[b.bound_of[i]];
        const uint64_t ex = w.exec;
        const unsigned lanes = (ex >> 32) ? 64 : 32;
        if (run.end <= limit && (lanes == 64 ? ex == ~uint64_t{0} : static_cast<uint32_t>(ex) == 0xFFFFFFFFu)) {
          gcn::tier::run_bound_ints(b.bound_ops.data() + run.first_op + (i - run.begin), run.end - i,
                                    reinterpret_cast<const uint32_t (*)[64]>(b.constants.data()), r.vgpr, lanes);
          w.pc = insts[run.end - 1]->pc + insts[run.end - 1]->size;
          if (i == run.begin) {
            char* const counters = reinterpret_cast<char*>(&stats);
            for (const gcn::TierBlock::Add *a = b.adds.data() + run.first_add, *e = a + run.n_adds; a != e; ++a) *reinterpret_cast<uint64_t*>(counters + a->at) += a->n;
          } else {
            count_range(b, i, run.end);
          }
          block_bound += run.end - i;
          i = run.end;
        } else {
          const uint32_t begin = i, to = run.end < limit ? run.end : limit;
          for (; i < to; ++i) {
            const Inst& x = *insts[i];
            r.target = x.target;
            w.pc += x.size;
            if (__builtin_expect(x.fast.run(x.fast, r) != 1, 0)) {
              w.pc -= x.size;
              count_range(b, begin, i);
              return leave_block(w, b, from, i, i - from, kBlockInterp, end);
            }
          }
          count_range(b, begin, i);
          if (i != run.end) return leave_block(w, b, from, i, i - from, kBlockOn, end);
        }
        continue;
      }
      if (b.kind[i] == gcn::TierBlock::kMach) {
        block_pc = w.pc;
        const int t = tier_mach(w, g, in);
        if (__builtin_expect(!w.tier.ok, 0)) make_tier_regs(w, g);
        // 0: the interpreter's, nothing done. 2: the turn is given up, before a gated store (the program counter is still on it).
        if (__builtin_expect(t != 1, 0)) return leave_block(w, b, from, w.pc == in.pc ? i : i + 1, i - from, t ? kBlockStop : kBlockInterp, end);
        ++block_machine;
      } else {
        r.target = in.target;
        w.pc += in.size;
        const int t = in.fast.run(in.fast, r);
        if (__builtin_expect(t != 1, 0)) {
          if (t == 2) {   // done, and the wave gives up its turn
            count_one(in);
            return leave_block(w, b, from, i + 1, i - from, kBlockStop, end);
          }
          // Not done: the program counter is back on the instruction. 3: a plain store's first of a round, the other waves go first. 0: the
          // interpreter's (step_at calls the handler again, which hands it back again having changed nothing, and notes it once).
          w.pc -= in.size;
          return leave_block(w, b, from, i, i - from, t == 3 ? kBlockStop : kBlockInterp, end);
        }
        count_one(in);
      }
      ++i;
    }
  }
  [[gnu::noinline]] bool step_interp(Wave& w, Group& g, const Inst& decoded) {
    const uint64_t pc_here = w.pc;
    // gfx1250's vector register numbers past v255: the instruction as it names them with the wave's MSBs on.
    InstCopy remapped;   // (made only when the wave has VGPR MSBs: building and tearing down an Inst for each step cost 2-5%)
    const bool vector_enc = decoded.enc == gcn::Enc::Vop1 || decoded.enc == gcn::Enc::Vop2 || decoded.enc == gcn::Enc::Vop3 ||
                            decoded.enc == gcn::Enc::Vop3p || decoded.enc == gcn::Enc::Vopc || decoded.enc == gcn::Enc::Vopd ||
                            decoded.enc == gcn::Enc::Flat || decoded.enc == gcn::Enc::Ds;
    const Inst& in = w.vgpr_msb && vector_enc ? (remapped.make(decoded), apply_vgpr_msb(w, remapped.p), *remapped.p) : decoded;
    // A wave's first store of a round lets the group's other waves run first, once (Wave::store_gate): the loads they
    // make before their own stores come before this one lands, as the few cycles between the waves of a group make
    // them on a card. Nothing of the instruction has run: not counted yet, pc not moved, and the wave is back on this
    // instruction in the round's next pass. A masked-off store waits for no one (and keeps the gate for a real one),
    // nor does a lone wave, nor a debugger session, which steps in a fixed order.
    if (w.store_gate && w.exec != 0 && g.waves.size() > 1 && !debug_on && is_plain_store(in)) {
      w.store_gate = false;
      w.soft_yield = true;
      return false;
    }
    // The performance counters' instruction mix, worked out when decoded.
    {
      InstructionCounts& c = stats.counts;
      if (in.dual.empty()) {
        ++c.mix[static_cast<int>(in.mix)];
        c.mops[static_cast<int>(in.mops_type)] += in.mops;
      } else {
        for (const Inst& half : in.dual) ++c.mix[static_cast<int>(half.mix)];
      }
    }
    std::optional<Traced> traced;
    if (tracing() && w.first_lane == 0) traced.emplace(*this, w, in, w.pc);
    w.pc += in.size;
    ++stats.instructions;
    if (__builtin_expect(sampler != nullptr, 0)) sample_pc(w, g, pc_here);
    InstructionCounts& n = stats.counts;
    // "When VSKIP is enabled, no VOP*/M*BUF/MIMG/DS/FLAT instructions are issued" (CDNA2, CDNA3 and CDNA4 ISA, S_SETVSKIP): the wave steps
    // past them, and (the guide adds) a skipped memory instruction does not touch the wait counters.
    if (__builtin_expect(w.vskip, 0)) {
      switch (in.enc) {
        case gcn::Enc::Vop1: case gcn::Enc::Vop2: case gcn::Enc::Vop3: case gcn::Enc::Vop3p: case gcn::Enc::Vopc:
        case gcn::Enc::Vopd: case gcn::Enc::Ds: case gcn::Enc::Flat: case gcn::Enc::Mubuf: case gcn::Enc::Mtbuf:
        case gcn::Enc::Mimg:
          return true;
        default: break;
      }
    }
    const uint32_t fl = gcn::inst_flags(in);   // (what the names say, worked out when decoded)
    switch (in.enc) {
      case gcn::Enc::Sop1:
      case gcn::Enc::Sop2:
      case gcn::Enc::Sopk:
        ++n.salu;
        if (in.arch == gcn::Target::Gfx1250 && in.enc == gcn::Enc::Sop1 &&
            (fl & gcn::kInstBarrierSop1))
          return gfx1250_barrier(w, in, g);
        scalar_alu(w, in);
        return true;
      case gcn::Enc::Sopc:
        ++n.salu;
        scalar_compare(w, in);
        return true;
      case gcn::Enc::Smem:
        ++n.smem;
        scalar_load(w, in);
        return true;
      case gcn::Enc::Vop1:
      case gcn::Enc::Vop2:
      case gcn::Enc::Vop3:
      case gcn::Enc::Vop3p: {
        ++n.valu;
        // Under VGPR indexing, the operands it names read and write the
        // vector register M0's low byte further on.
        InstCopy indexed;   // (made only under VGPR indexing: a default Inst built and torn down for each vector instruction cost 2-5%)
        const Inst& x = w.gpr_idx ? (indexed.make(in), index_gprs(w, indexed.p), *indexed.p) : in;
        // A comparison in its long form is still a comparison: it writes a
        // mask of the lanes that passed, not a value per lane.
        if (fl & gcn::kInstMfma) {
          // The matrix instructions ignore MODE: round to nearest even,
          // denormals kept, always.
          ++n.mfma;
          matrix_multiply(w, x);
          return true;
        }
        std::optional<FloatMode> fm;
        if (!FloatMode::is_default(w.mode)) fm.emplace(w.mode, (fl & gcn::kInstF64) != 0);
        if (x.dpp || x.dpp8) cross_lane_alu(w, x);
        else if (fl & gcn::kInstCmp) compare(w, x);
        else vector_alu(w, x);
        return true;
      }
      case gcn::Enc::Vopd: {
        // RDNA's two instructions issued as one: both read their sources
        // before either writes. The compiler may pair a Y that reads X's
        // destination (v_dual_add_f32 v2, ... :: v_dual_lshlrev_b32 v3, 2, v2
        // shifts the old v2), so Y runs with X's destination as it was, and
        // X's result is put back after. (X cannot read Y's destination as
        // changed: it runs first. The two destinations always differ.)
        ++n.valu;
        std::optional<FloatMode> fm;
        if (!FloatMode::is_default(w.mode)) fm.emplace(w.mode, false);
        const Inst& x = in.dual[0];
        const Inst& y = in.dual[1];
        const uint32_t xd = x.dst.at(0).index, xw = std::max(1u, x.dst[0].width);   // (a 64-bit result is two registers)
        std::array<std::array<uint32_t, kLanes>, 2> before = {}, after = {};
        for (uint32_t k = 0; k < xw && k < 2; ++k)
          std::copy(std::begin(w.vgpr[xd + k]), std::end(w.vgpr[xd + k]), before[k].begin());
        vector_alu(w, x);
        bool y_reads_x = false;
        for (const Operand& o : y.src)
          y_reads_x = y_reads_x || (o.kind == OperandKind::Vgpr && o.index < xd + xw && xd < o.index + std::max(1u, o.width));
        if (!y_reads_x) {
          vector_alu(w, y);
          return true;
        }
        for (uint32_t k = 0; k < xw && k < 2; ++k) {
          std::copy(std::begin(w.vgpr[xd + k]), std::end(w.vgpr[xd + k]), after[k].begin());
          std::copy(before[k].begin(), before[k].end(), std::begin(w.vgpr[xd + k]));
        }
        vector_alu(w, y);
        for (uint32_t k = 0; k < xw && k < 2; ++k) std::copy(after[k].begin(), after[k].end(), std::begin(w.vgpr[xd + k]));
        return true;
      }
      case gcn::Enc::Vopc: {
        ++n.valu;
        std::optional<FloatMode> fm;
        if (!FloatMode::is_default(w.mode)) fm.emplace(w.mode, (fl & gcn::kInstF64) != 0);
        if (in.dpp || in.dpp8) cross_lane_alu(w, in);
        else compare(w, in);
        return true;
      }
      case gcn::Enc::Ds:
        ++n.lds;
        if (fl & gcn::kInstGws) return gws_barrier(w, in);
        {
          const gcn::LaneTraffic t = gcn::ds_lane_traffic(in.name);
          if (t.read) count_bytes(n, w.exec, t.read, false, true);
          if (t.written) count_bytes(n, w.exec, t.written, true, true);
          if (d.count_lds_banks) count_lds_banks(w, in, n);
        }
        lds_access(w, in, g);
        return true;
      case gcn::Enc::Flat:
        // RDNA4's cache write-back and invalidate (global_wb, global_inv,
        // global_wbinv), which its fences compile to: every access here
        // reaches memory directly, so they order the host's threads and no more.
        if (OpName(in) == "global_inv"_op || OpName(in) == "global_wb"_op ||
            OpName(in) == "global_wbinv"_op) {
          std::atomic_thread_fence(std::memory_order_seq_cst);
          return true;
        }
        ++n.vmem;
        ++n.flat;
        if (fl & gcn::kInstAtomic) ++n.flat_atomic, ++n.vmem_wr;
        else if (fl & gcn::kInstStore) ++n.flat_write, ++n.vmem_wr;
        else ++n.flat_read, ++n.vmem_rd, issued_load(w);
        count_bytes(n, w.exec, flat_lane_bytes(w, in, fl), (fl & (gcn::kInstStore | gcn::kInstAtomic)) != 0, false);
        if (d.count_lines) count_vmem_lines(w, in, fl, n);
        if (in.segment == Inst::Segment::Scratch) scratch_access(w, in, g);
        else if (in.segment == Inst::Segment::Flat) n.lds += flat_access(w, in, g);
        else if (fl & gcn::kInstLoadLds) global_load_lds(w, in, g), ++n.lds;
        else if (fl & gcn::kInstAsyncLds)
          global_async_lds(w, in, g), ++n.lds;
        else global_access(w, in);
        return true;
      case gcn::Enc::Mubuf:
        ++n.vmem;
        // A write-back or an invalidate of the caches, which a fence compiles
        // to. Every access here reaches memory directly, so there is nothing
        // to write back and nothing stale to drop -- but work-groups on other
        // host threads see this thread's writes in the order a fence
        // promises only if the host is told to keep it.
        if (OpName(in) == "buffer_wbl2"_op || OpName(in) == "buffer_inv"_op ||
            OpName(in) == "buffer_wbinvl1"_op || OpName(in) == "buffer_wbinvl1_vol"_op ||
            OpName(in) == "buffer_invl2"_op || OpName(in) == "buffer_gl0_inv"_op ||
            OpName(in) == "buffer_gl1_inv"_op) {
          std::atomic_thread_fence(std::memory_order_seq_cst);
          return true;
        }
        if (fl & (gcn::kInstStore | gcn::kInstAtomic)) ++n.vmem_wr;
        else ++n.vmem_rd, issued_load(w);
        count_bytes(n, w.exec, buffer_lane_bytes(in), (fl & (gcn::kInstStore | gcn::kInstAtomic)) != 0, false);
        buffer_access(w, in, g);
        if (in.lds_dma) ++n.lds;
        return true;
      case gcn::Enc::Mtbuf:
        ++n.vmem;
        if (fl & gcn::kInstStore) ++n.vmem_wr;
        else ++n.vmem_rd, issued_load(w);
        buffer_access(w, in, g);
        return true;
      case gcn::Enc::Mimg:
        if (fl & gcn::kInstTensor) {
          tensor_move(w, in, g);
          return true;
        }
        ++n.vmem;
        if (fl & (gcn::kInstStore | gcn::kInstAtomic)) ++n.vmem_wr;
        else ++n.vmem_rd, issued_load(w);
        image_access(w, in);
        return true;
      case gcn::Enc::Sopp: break;
      default:
        throw Error::make(Err::Unsupported, gcn::enc_name(in.enc), " is decoded but not implemented");
    }
    // The program-flow instructions.
    if (fl & gcn::kInstBranchCount) ++n.branch;
    const OpName op(in);
    if (op == "s_sendmsg"_op) ++n.sendmsg;
    // (A switch on the name's hash, in the order the rungs of the ladder this was had; a name appears in the cases of the
    // rungs that tested it, and breaks out to the end where its extra condition does not hold.)
    switch (op.hash()) {
      case "s_endpgm"_op.hash:
        if (!(op == "s_endpgm"_op)) break;
        w.done = true;
        return false;
      case "s_waitcnt"_op.hash:
        if (!(op == "s_waitcnt"_op)) break;
        return waited_for_loads(w, g, in, vm_count_of_waitcnt(in));
      case "s_nop"_op.hash:
        if (!(op == "s_nop"_op)) break;
        return true;   // nothing is out of order here
      // RDNA's scheduling hints -- a clause of memory instructions, the delay
      // an ALU result needs, the dependency and prefetch controls -- change
      // nothing where every instruction completes before the next begins.
      case "s_clause"_op.hash: case "s_delay_alu"_op.hash: case "s_waitcnt_depctr"_op.hash: case "s_set_inst_prefetch_distance"_op.hash:
        if (!(op == "s_clause"_op || op == "s_delay_alu"_op || op == "s_waitcnt_depctr"_op || op == "s_set_inst_prefetch_distance"_op)) break;
        return true;
      // RDNA4's waits, a counter each (loads, stores, LDS, scalar memory, ...).
      case "s_wait_loadcnt"_op.hash:
        if (!(op == "s_wait_loadcnt"_op)) break;
        return waited_for_loads(w, g, in, in.simm & 0x3F);
      case "s_barrier_leave"_op.hash:
        if (!(in.arch == gcn::Target::Gfx1250 && op == "s_barrier_leave"_op)) break;
        gfx1250_barrier_leave(w, g);
        return true;
      case "s_barrier_wait"_op.hash:
        if (!(op == "s_barrier_wait"_op)) break;
        // gfx1250: only the work-group barrier (-1) is the scheduler's; a named one has a count of its own.
        if (in.arch == gcn::Target::Gfx1250 && static_cast<int16_t>(in.simm) == -3 && !cluster_groups.empty()) {
          if (w.cl_complete) {
            w.cl_complete = false;
            return true;
          }
          w.cl_wait = true;
          return false;
        }
        if (in.arch == gcn::Target::Gfx1250 && static_cast<int16_t>(in.simm) != -1)
          return gfx1250_named_wait(w, static_cast<int16_t>(in.simm));
        w.at_barrier = true;
        ++stats.barriers;
        return false;
      case "s_sendmsg"_op.hash:
        if (!(op == "s_sendmsg"_op)) break;
        // Giving the wave's vector registers back as it ends (RDNA's
        // MSG_DEALLOC_VGPRS), before its s_endpgm.
        if (gcn::is_rdna(in.arch) && in.simm == 3) return true;
        // The kernel raised the doorbell of its hostcall buffer and asks the
        // host for attention (MSG_INTERRUPT, the one message decoded): the
        // host answers now, and the wave, spinning on its packet, carries on.
        if (!d.hostcall)
          throw Error::make(Err::Unsupported, "the kernel asked the host for attention (s_sendmsg MSG_INTERRUPT), which ",
                            "is how device-side printf reaches the host, and the launch was given no hostcall buffer");
        d.hostcall->service();
        return true;
      case "s_setprio"_op.hash: case "s_setprio_inc_wg"_op.hash:
        if (!(op == "s_setprio"_op || op == "s_setprio_inc_wg"_op)) break;
        return true;   // waves are not scheduled by priority here
      // gfx1250 addresses up to 1024 vector registers by setting the top bits of every VGPR number; a program that
      // sets any is not one this runs yet.
      case "s_set_vgpr_msb"_op.hash:
        if (!(op == "s_set_vgpr_msb"_op)) break;
        // The two high bits of the vector register numbers the following instructions name, until the next one (the same
        // bits are in the MODE register, which s_setreg_b32 can write, and that is not modelled).
        w.vgpr_msb = static_cast<uint8_t>(in.simm & 0xFF);
        set_mode_msb_bits(w);
        return true;
      case "s_monitor_sleep"_op.hash:
        if (!(op == "s_monitor_sleep"_op)) break;
        return false;
      // No wave sleeps past its own s_sleep to be woken, and there is no
      // instruction cache to invalidate.
      case "s_wakeup"_op.hash: case "s_icache_inv"_op.hash:
        if (!(op == "s_wakeup"_op || op == "s_icache_inv"_op)) break;
        return true;
      case "s_set_gpr_idx_off"_op.hash:
        if (!(op == "s_set_gpr_idx_off"_op)) break;
        w.gpr_idx = 0;
        w.gpr_idx_en = false;
        return true;
      // "M0[15:12] = SIMM16.u16[3:0]": the mask of operands indexing applies to (S_SET_GPR_IDX_MODE); it takes effect where indexing is on.
      case "s_set_gpr_idx_mode"_op.hash:
        if (!(op == "s_set_gpr_idx_mode"_op)) break;
        w.m0 = (w.m0 & ~0xF000u) | (static_cast<uint32_t>(in.simm) & 0xF) << 12;
        if (w.gpr_idx_en) w.gpr_idx = static_cast<uint8_t>(in.simm & 0xF);
        return true;
      // "Kill this wave if the least significant bit of the immediate constant is 1" (S_SETKILL): it ends as s_endpgm does.
      case "s_setkill"_op.hash:
        if (!(op == "s_setkill"_op)) break;
        if (in.simm & 1) {
          w.done = true;
          return false;
        }
        return true;
      // HALT: "1 = halt, 0 = clear HALT bit" (S_SETHALT; S_SENDMSGHALT sends its message and then halts). A halted wave runs again only when
      // something resumes it, and nothing here does (there is no trap handler to return from and no debugger-driven resume), so a halt is
      // refused where it would hang the launch, and clearing a bit that is clear changes nothing.
      case "s_sethalt"_op.hash:
        if (!(op == "s_sethalt"_op)) break;
        if (in.simm & 1)
          throw Error::make(Err::Unsupported, in.name, " 1 halts the wave, and nothing in this simulator resumes a halted wave");
        return true;
      case "s_sendmsghalt"_op.hash:
        if (!(op == "s_sendmsghalt"_op)) break;
        throw Error::make(Err::Unsupported, in.name, " halts the wave after its message, and nothing in this simulator resumes a halted wave");
      // gfx1250: "Set the round mode from an immediate: SIMM16[3:0]" and the denorm mode likewise (CDNA5 ISA, Table 17; MODE's FP_ROUND is bits 3:0
      // and FP_DENORM 7:4), and the trace stream's immediate (nothing here keeps one).
      case "s_round_mode"_op.hash: case "s_denorm_mode"_op.hash:
        if (!(op == "s_round_mode"_op || op == "s_denorm_mode"_op)) break;
        if (in.arch == gcn::Target::Gfx1250) {
          const uint32_t at = op == "s_round_mode"_op ? 0 : 4;
          w.mode = (w.mode & ~(0xFu << at)) | (static_cast<uint32_t>(in.simm) & 0xFu) << at;
          return true;
        }
        break;
      case "s_ttracedata_imm"_op.hash:
        if (!(op == "s_ttracedata_imm"_op)) break;
        if (in.arch == gcn::Target::Gfx1250) return true;
        break;
      // Performance-counter levels and the thread-trace stream: neither exists here to be changed, and a program cannot read either back.
      case "s_incperflevel"_op.hash: case "s_decperflevel"_op.hash: case "s_ttracedata"_op.hash:
        if (!(op == "s_incperflevel"_op || op == "s_decperflevel"_op || op == "s_ttracedata"_op)) break;
        return true;
      case "s_trap"_op.hash:
        if (!(op == "s_trap"_op)) break;
        // A real card's trap handler reports it to the queue and the runtime
        // aborts the launch; the launch fails here, and says why.
        throw Error::make(Err::Trap, "the kernel executed s_trap ", in.simm,
                          in.simm == 2 ? " (llvm.trap: __builtin_trap or abort() in device code)" : "");
      case "s_barrier"_op.hash:
        if (!(op == "s_barrier"_op)) break;
        w.at_barrier = true;
        ++stats.barriers;
        return false;
      case "s_branch"_op.hash:
        if (!(op == "s_branch"_op)) break;
        w.pc = in.target;
        return true;
      case "s_cbranch_execz"_op.hash:
        if (!(op == "s_cbranch_execz"_op)) break;
        if (!w.exec) w.pc = in.target;
        return true;
      case "s_cbranch_execnz"_op.hash:
        if (!(op == "s_cbranch_execnz"_op)) break;
        if (w.exec) w.pc = in.target;
        return true;
      // A wave32 wave's VCC is its low half: the high half is an ordinary
      // register the compiler may keep anything in.
      case "s_cbranch_vccz"_op.hash:
        if (!(op == "s_cbranch_vccz"_op)) break;
        if (!(w.lanes == 32 ? static_cast<uint32_t>(w.vcc) : w.vcc)) w.pc = in.target;
        return true;
      case "s_cbranch_vccnz"_op.hash:
        if (!(op == "s_cbranch_vccnz"_op)) break;
        if (w.lanes == 32 ? static_cast<uint32_t>(w.vcc) : w.vcc) w.pc = in.target;
        return true;
      // A wave waiting for something -- another work-group at a grid barrier,
      // the host answering a call -- sleeps; here it gives way to the others,
      // which is what lets a wave that spins on memory see the write it waits for.
      case "s_sleep"_op.hash:
        if (!(op == "s_sleep"_op)) break;
        return false;
      case "s_cbranch_scc0"_op.hash:
        if (!(op == "s_cbranch_scc0"_op)) break;
        if (!w.scc) w.pc = in.target;
        return true;
      case "s_cbranch_scc1"_op.hash:
        if (!(op == "s_cbranch_scc1"_op)) break;
        if (w.scc) w.pc = in.target;
        return true;
      default:
        // "If WAVE_STATUS.COND_DBG_SYS (or _USER) is set then jump" (S_CBRANCH_CDBGSYS and the others): those status bits are set from outside
        // the wave, by a debugger, and nothing here sets them (assumed, not stated: they are clear at the wave's start), so the branch falls
        // through.
        if (in.name.rfind("s_cbranch_cdbg", 0) == 0) return true;
        break;
    }
    // (The ladder tested this between the s_wait_loadcnt rung and the barrier ones; none of those names starts with it.)
    if (fl & gcn::kInstSWait) return true;
    throw Error::make(Err::Unsupported, "instruction ", in.name, " is decoded but not implemented");
  }

  // (Last, so that no other member moves: where the machine's hot members sit in memory moves the interpreter's speed.)
  std::atomic<uint32_t>* prev_rows_sink_ = nullptr;   // the decode-cache sink this thread had before this machine

  // ---- What blocks keep in the machine (VGPU_AMD_BLOCKS). After every other member, so that none of those is anywhere but where it was
  // without blocks: the memory rows ran 2 to 5 % slower with blocks off while these were among them.
  // Runs of tier instructions as blocks (VGPU_AMD_BLOCKS; run_block below): only where the tier itself runs.
  const bool blocks_on = tier_on && gcn::tier::blocks();
  // ... and while they pay in this dispatch on this thread: run_wave_blocks turns it off when the waves' turns are too short for a block to
  // be worth entering (a work-group of several waves that wait for loads or store every few instructions); the plain loop runs from then on.
  bool blocks_live = blocks_on;
  uint32_t block_turns = 0;
  uint64_t block_turn_steps = 0;
  const bool bound_on = gcn::tier::bound();
  // How many instructions ran inside blocks, and how many of them were the Machine's (for tests: that a block ran at all, and with what in it).
  uint64_t block_instructions = 0, block_machine = 0, block_bound = 0;
  // With blocks on: the address of the instruction the wave is at, for the error of one that throws (run_round's `pc`, which stays a
  // register of its loop when blocks are off: as a variable both loops shared it was written to the stack after every instruction).
  uint64_t block_pc = 0;
  // VGPU_AMD_BLOCKS_STATS: this machine's runs of each block (runs, instructions), handed to the tier's table when the machine ends.
  const bool block_stats = blocks_on && gcn::tier::blocks_stats();
  std::unordered_map<const gcn::TierBlock*, std::pair<uint64_t, uint64_t>> block_runs;
};

// (Out of the class: its place in the unit's layout is the end of the machine's, not the middle of its memory path.)
bool Machine::wave_store_words(Wave& w, uint32_t from, const uint64_t* lane_addr, const Operand& src, uint32_t words) {
  if (conc()) return false;
  uint64_t a[4 * kLanes], v[4 * kLanes];
  uint32_t n = 0;
  uint64_t bits = 0;
  uint32_t* rows[4];
  rows_of(w, src, words, rows);
  for (uint64_t m = w.exec >> from << from; m; m &= m - 1) {
    const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m));
    const uint64_t at = lane_addr[lane];
    bits |= at;
    for (uint32_t k = 0; k < words; ++k) a[n] = at + 4 * k, v[n++] = rows[k][lane];
  }
  if (!n) return true;
  if (bits & 3) return false;
  return store_wave(a, n, 4, v);   // (a host mapping's batch first, as the loads': Round sp70)
}

bool Machine::wave_load4(Wave& w, uint32_t from, const uint64_t* lane_addr, const Operand& dst) {
  if (conc()) return false;
  uint64_t a8[2 * kLanes], v8[2 * kLanes], a4[2 * kLanes], v4[2 * kLanes], at[kLanes];
  uint32_t lanes[kLanes];
  uint32_t n = 0, n8 = 0, n4 = 0;
  uint64_t bits = 0;
  for (uint64_t m = w.exec >> from << from; m; m &= m - 1) {
    const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m));
    const uint64_t a = lane_addr[lane];
    bits |= a;
    at[n] = a, lanes[n++] = lane;
    if (!(a & 7)) {
      a8[n8++] = a, a8[n8++] = a + 8;
    } else {
      a8[n8++] = a + 4, a4[n4++] = a, a4[n4++] = a + 12;
    }
  }
  if (!n) return true;
  if (bits & 3) return false;
  // (load_any: a quad of managed memory -- a complex double of inq's -- was declined here and read a lane at a time, Round sp70)
  for (uint32_t c = 0; c < n8; c += kLanes)
    if (!load_any(a8 + c, std::min<uint32_t>(kLanes, n8 - c), 8, v8 + c)) return false;
  for (uint32_t c = 0; c < n4; c += kLanes)
    if (!load_any(a4 + c, std::min<uint32_t>(kLanes, n4 - c), 4, v4 + c)) return false;
  uint32_t* rows[4];
  rows_of(w, dst, 4, rows);
  uint32_t* const r0 = rows[0];
  uint32_t* const r1 = rows[1];
  uint32_t* const r2 = rows[2];
  uint32_t* const r3 = rows[3];
  uint32_t prev[4] = {};
  uint32_t i8 = 0, i4 = 0;
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t got[4];
    if (!(at[i] & 7)) {
      const uint64_t lo = v8[i8++], hi = v8[i8++];
      got[0] = static_cast<uint32_t>(lo), got[1] = static_cast<uint32_t>(lo >> 32), got[2] = static_cast<uint32_t>(hi), got[3] = static_cast<uint32_t>(hi >> 32);
    } else {
      const uint64_t mid = v8[i8++];
      got[0] = static_cast<uint32_t>(v4[i4++]), got[1] = static_cast<uint32_t>(mid), got[2] = static_cast<uint32_t>(mid >> 32);
      got[3] = static_cast<uint32_t>(v4[i4++]);
    }
    // (Lanes of a load that follow a lane with the same address take the value that lane got, as the memo does one at a time.)
    if (i && at[i] == at[i - 1]) std::memcpy(got, prev, sizeof got);
    r0[lanes[i]] = got[0], r1[lanes[i]] = got[1], r2[lanes[i]] = got[2], r3[lanes[i]] = got[3];
    std::memcpy(prev, got, sizeof got);
  }
  return true;
}

}  // namespace

namespace {

// The grid's size in work-items in dimension i: what the dispatch says, or
// its whole work-groups.
uint64_t grid_items(const Dispatch& d, int i) {
  return d.grid_items[i] ? d.grid_items[i] : uint64_t{d.groups[i]} * d.group_size[i];
}
// How many work-items work-group g has in dimension i: the full size, or in a
// grid that is not a whole number of groups, what is left for the last one.
uint32_t items_in_group(const Dispatch& d, int i, uint32_t g) {
  const uint64_t start = uint64_t{g} * d.group_size[i];
  return static_cast<uint32_t>(std::min<uint64_t>(d.group_size[i], grid_items(d, i) - start));
}

// What the runtime tells a kernel about the grid it is part of, written into
// the kernarg segment after the kernel's own arguments. The names and offsets
// are the code object's own (its metadata lists them); the values are this
// dispatch's.
void fill_hidden_arguments(const Dispatch& d, const Kernel& k, MemoryManager& mem) {
  const uint64_t threads_x = grid_items(d, 0), threads_y = grid_items(d, 1), threads_z = grid_items(d, 2);
  const uint32_t dims = d.groups[2] > 1 || d.group_size[2] > 1   ? 3
                        : d.groups[1] > 1 || d.group_size[1] > 1 ? 2
                                                                 : 1;
  for (const KernelArg& a : k.args) {
    if (!a.hidden()) continue;
    uint64_t value = 0;
    const std::string& kind = a.kind;
    if (kind == "hidden_block_count_x") value = d.groups[0];
    else if (kind == "hidden_block_count_y") value = d.groups[1];
    else if (kind == "hidden_block_count_z") value = d.groups[2];
    else if (kind == "hidden_group_size_x") value = d.group_size[0];
    else if (kind == "hidden_group_size_y") value = d.group_size[1];
    else if (kind == "hidden_group_size_z") value = d.group_size[2];
    else if (kind == "hidden_grid_size_x") value = threads_x;
    else if (kind == "hidden_grid_size_y") value = threads_y;
    else if (kind == "hidden_grid_size_z") value = threads_z;
    else if (kind == "hidden_grid_dims") value = dims;
    else if (kind == "hidden_shared_base") value = kSharedBase;
    else if (kind == "hidden_private_base") value = kPrivateBase;
    else if (kind == "hidden_dynamic_lds_size") value = d.dynamic_lds;
    else if (kind == "hidden_hostcall_buffer") value = d.hostcall ? d.hostcall->buffer() : 0;
    // The state of the device library's malloc, which the runtime sets up (ROCm's CLR does the same).
    else if (kind == "hidden_heap_v1") value = d.hostcall ? d.hostcall->heap() : 0;
    // The size of the last work-group in each dimension, where the grid is
    // not a whole number of them; zero where it is.
    else if (kind == "hidden_remainder_x") value = threads_x % d.group_size[0];
    else if (kind == "hidden_remainder_y") value = threads_y % d.group_size[1];
    else if (kind == "hidden_remainder_z") value = threads_z % d.group_size[2];
    // What a grid barrier counts on, in a cooperative launch; zero otherwise,
    // which is how a kernel tells that its grid cannot synchronize.
    else if (kind == "hidden_multigrid_sync_arg") value = d.grid_sync;
    // Everything else -- the global offsets, the default queue -- is zero,
    // and a kernel that needs one of those will say so by failing on a null
    // pointer rather than reading something made up.
    else continue;
    if (a.offset + a.size > k.kernarg_size) continue;
    for (uint32_t b = 0; b < a.size && b < 8; ++b)
      mem.store_scalar(d.kernarg + a.offset + b, 1, (value >> (8 * b)) & 0xFF);
  }
}

// The packet the hardware is given for a dispatch, which a kernel may read
// instead of its implicit arguments (the HSA kernel dispatch packet: its
// sizes, its segments, and where its arguments are).
uint64_t write_dispatch_packet(const Dispatch& d, const Kernel& k, MemoryManager& mem) {
  const uint32_t dims = d.groups[2] > 1 || d.group_size[2] > 1   ? 3
                        : d.groups[1] > 1 || d.group_size[1] > 1 ? 2
                                                                 : 1;
  std::vector<uint8_t> packet(64, 0);
  const auto put16 = [&](uint32_t at, uint16_t v) { std::memcpy(&packet[at], &v, 2); };
  const auto put32 = [&](uint32_t at, uint32_t v) { std::memcpy(&packet[at], &v, 4); };
  const auto put64 = [&](uint32_t at, uint64_t v) { std::memcpy(&packet[at], &v, 8); };
  put16(0, 2 << 0);                       // header: a kernel dispatch packet
  put16(2, static_cast<uint16_t>(dims));  // setup: how many dimensions the grid has
  put16(4, static_cast<uint16_t>(d.group_size[0]));
  put16(6, static_cast<uint16_t>(d.group_size[1]));
  put16(8, static_cast<uint16_t>(d.group_size[2]));
  put32(12, static_cast<uint32_t>(grid_items(d, 0)));
  put32(16, static_cast<uint32_t>(grid_items(d, 1)));
  put32(20, static_cast<uint32_t>(grid_items(d, 2)));
  put32(24, std::max(k.private_segment, d.private_segment));
  put32(28, k.group_segment);
  put64(32, d.code_base + k.entry);
  put64(40, d.kernarg);
  const uint64_t where = mem.alloc(packet.size());
  mem.write(where, packet.data(), packet.size());
  return where;
}

// How many host threads a dispatch's work-groups are spread over: every
// core, or VGPU_THREADS. One runs them in order, one after another, which is
// what a kernel with a data race needs to come out the same every time; more
// is what the hardware already allows, since work-groups run in any order and
// at once.
unsigned worker_count(uint64_t groups) {
  unsigned want = 0;
  // Under the debugger, one thread: a wave stopped at a breakpoint stops the
  // dispatch, and everything runs in the same order every time.
  if (debug::active()) return 1;
  if (const char* t = std::getenv("VGPU_THREADS")) {
    const int v = std::atoi(t);
    want = v > 0 ? static_cast<unsigned>(v) : 1;
  } else {
    // The cores this process may use, quota included: one host thread a core, not one a hardware thread. A second thread on a
    // core gave no wall time and doubled the CPU time on an 8-core, 16-thread host (vgpu/host_cores.hpp; Round sp70).
    // VGPU_THREADS says otherwise, as before.
    want = vgpu::host_cores();
  }
  if (want == 0) want = 1;
  if (want > groups) want = static_cast<unsigned>(groups);
  return want ? want : 1;
}

// (Where the host will not start a thread for a range of work-groups, pool::run in gcn_pool.hpp runs the range on the launching
// thread: the ranges are independent, so the dispatch finishes, on fewer threads, with the bits it would have had.)

// A work-group's waves, set up as the hardware leaves them.
void set_up_group(Group& group, Machine& m, const Dispatch& d, uint64_t packet, uint64_t group_segment, uint32_t gx,
                  uint32_t gy, uint32_t gz) {
  const Kernel& k = *d.kernel;
  // The work-group's own shape: the dispatch's, or less in the last group of
  // a grid that is not a whole number of them. Its work-items are numbered
  // across that shape, as the hardware numbers a partial group's.
  const uint32_t size[3] = {items_in_group(d, 0, gx), items_in_group(d, 1, gy), items_in_group(d, 2, gz)};
  const uint64_t threads = uint64_t{size[0]} * size[1] * size[2];
  const uint32_t lanes = k.wave32 ? 32 : kLanes;
  const uint32_t waves_per_group = static_cast<uint32_t>((threads + lanes - 1) / lanes);
  // A card gives a work-group LDS in 512-byte granules (128 dwords, the
  // unit the descriptor counts it in), so a kernel reading a little past
  // what it asked for still reads its own LDS: rocFFT's kernels do.
  group.lds.assign(std::min<uint64_t>((group_segment + 511) / 512 * 512, lds_limit(d)), 0);
  // Each work-item's private memory. A kernel that spills says how much
  // it needs; the rest get none. The hardware gives it to every lane of a
  // wave, work-item or not: a function saving whole-wave registers turns
  // on every lane, past the group's last work-item too.
  // (Dispatch::private_segment: more where the launch asks for it, as ROCm's HIP does for a kernel with a dynamic stack, #585.)
  group.scratch_per_lane = (std::max(k.private_segment, d.private_segment) + 3) & ~3u;
  group.scratch.assign(static_cast<size_t>(group.scratch_per_lane) * waves_per_group * lanes, 0);
  group.waves.resize(waves_per_group);
  group.id[0] = gx;
  group.id[1] = gy;
  group.id[2] = gz;
  group.cache = m.debug_on ? nullptr : m.decoded;
  for (uint32_t i = 0; i < waves_per_group; ++i) {
    Wave& w = group.waves[i];
    w.pc = d.code_base + k.entry;
    w.mode = k.mode;
    w.lanes = lanes;
    w.first_lane = i * lanes;
    w.group = gx + d.groups[0] * (gy + uint64_t{d.groups[1]} * gz);
    // The lanes this wave has of the work-group, which is short in the
    // last wave when the group is not a whole number of waves.
    const uint64_t left = threads - w.first_lane;
    w.exec = left >= lanes ? (lanes == 64 ? ~uint64_t{0} : (uint64_t{1} << lanes) - 1) : (uint64_t{1} << left) - 1;
    // What the hardware leaves in registers before the first
    // instruction: the user SGPRs the descriptor asked for, then the
    // work-group's id, and each lane's id in v0 (and v1, v2 where the
    // group has those dimensions).
    uint32_t at = 0;
    if (k.private_segment_buffer) {
      // gfx90a reaches scratch through a buffer resource the hardware sets
      // up, swizzled as a card's is: each work-item's dwords interleaved
      // across the wave's 64 lanes (ADD_TID, index stride 64, 4-byte
      // elements), from the wave's own offset (which is 0 here; each
      // work-item has a block of its own). buffer_access unswizzles it.
      m.set_sgpr(w, at, static_cast<uint32_t>(kScratchResourceBase));
      m.set_sgpr(w, at + 1, static_cast<uint32_t>(kScratchResourceBase >> 32) | 1u << 31);   // SWIZZLE_EN
      m.set_sgpr(w, at + 2, 0xFFFFFFFFu);                                                  // num_records
      m.set_sgpr(w, at + 3, 4u << 15 | (k.wave32 ? 2u : 3u) << 21 | 1u << 23);   // 32-bit data, index stride 64 (a wave32 kernel: 32), ADD_TID
      at += 4;
    }
    if (k.dispatch_ptr) {
      m.set_sgpr64(w, at, packet);
      at += 2;
    }
    if (k.queue_ptr) at += 2;
    if (k.kernarg_segment_ptr) {
      m.set_sgpr64(w, at, d.kernarg);
      at += 2;
    }
    if (k.dispatch_id) at += 2;
    if (k.flat_scratch_init) at += 2;
    // Past any the descriptor reserves for preloaded arguments: a kernel
    // that preloads them loads them itself where the hardware has not (its
    // first 256 bytes do it, and the hardware skips them).
    // The preloaded arguments, where the descriptor asks for them: the last user SGPRs hold the kernarg dwords the
    // hardware copies there (the kernel may also have loaded them itself, as gfx942's compatibility prologue does,
    // which gives the same values).
    if (k.kernarg_preload_length && k.user_sgpr_count >= k.kernarg_preload_length) {
      const uint32_t first = k.user_sgpr_count - k.kernarg_preload_length, avail = k.kernarg_size / 4;
      for (uint32_t i = 0; i < k.kernarg_preload_length; ++i)
        m.set_sgpr(w, first + i, k.kernarg_preload_offset + i < avail ? static_cast<uint32_t>(m.load(d.kernarg + 4ull * (k.kernarg_preload_offset + i), 4)) : 0u);
    }
    at = std::max(at, k.user_sgpr_count);
    // RDNA4 gives the work-group's id in the trap handler's registers, and
    // the wave's number within the group in TTMP8's bits 25 to 29, where
    // LLVM reads it (llvm.amdgcn.wave.id). Without it every wave of a Triton
    // kernel took itself for the first, and only a group's first 32 work-items'
    // share of the work was done right.
    if (gcn::is_gfx12(m.target())) {
      w.ttmp[9] = gx;
      w.ttmp[7] = (gy & 0xFFFF) | gz << 16;
      w.ttmp[8] = (i & 0x1F) << 25;
    }
    if (k.group_id_x) m.set_sgpr(w, at++, gx);
    if (k.group_id_y) m.set_sgpr(w, at++, gy);
    if (k.group_id_z) m.set_sgpr(w, at++, gz);
    if (k.group_info) m.set_sgpr(w, at++, 0);
    if (k.private_wave_offset && m.target() == gcn::Target::Gfx90a) m.set_sgpr(w, at++, 0);
    // (The ids of consecutive work-items are counted up from the first lane's, rather than divided out of each
    // lane's number: the same values, without a 64-bit division for each of three ids a lane.)
    const bool packed_ids = d.object->packed_work_item_id() || gcn::packs_work_item_ids(m.target());
    uint32_t x = static_cast<uint32_t>(w.first_lane % size[0]),
             y = static_cast<uint32_t>(w.first_lane / size[0] % size[1]),
             z = static_cast<uint32_t>(w.first_lane / size[0] / size[1]);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      // From ABI version 5 a work-item's three ids are packed into v0,
      // ten bits each, and the kernel pulls them out; before it each id
      // had a register of its own -- except where the hardware packs them
      // whatever the ABI (gcn::packs_work_item_ids): a version 4 object
      // built for gfx90a, gfx942 or gfx1100 still reads them from v0.
      if (packed_ids) {
        w.vgpr[0][lane] = x | y << 10 | z << 20;
      } else {
        w.vgpr[0][lane] = x;
        w.vgpr[1][lane] = y;
        w.vgpr[2][lane] = z;
      }
      if (++x == size[0]) {
        x = 0;
        if (++y == size[1]) {
          y = 0;
          ++z;
        }
      }
    }
    ++m.stats.waves;
    const uint64_t active = left >= lanes ? lanes : left;
    if (active == kLanes) ++m.stats.waves_eq64;
    else ++m.stats.waves_lt64;
    m.stats.waves_lt48 += active < 48;
    m.stats.waves_lt32 += active < 32;
    m.stats.waves_lt16 += active < 16;
  }

}

// The work-groups a host thread holds at once. (The list's nodes, and the groups' vectors of waves, come from small per-thread free
// lists: see PooledAllocator. Adding and dropping one is out of line, so that the loop that runs them stays the size it was.)
struct Held {
  Group group;
  bool had_turn = false;
};
using GroupList = std::list<Held, PooledAllocator<Held>>;
[[gnu::noinline]] void add_group(GroupList& groups) { groups.emplace_back(); }
[[gnu::noinline]] GroupList::iterator drop_group(GroupList& groups, GroupList::iterator it) { return groups.erase(it); }

// One turn for each of a group's waves: each runs until it stops, parks at a
// barrier or yields (s_sleep, a wave waiting on something), and a barrier
// every unfinished wave has reached is released. Says whether every wave has
// stopped.
// A turn may be cut short after `slice` instructions (0: no limit), as the
// hardware interleaves the waves of groups resident together: a wave polling
// memory for another group's write, with no s_sleep in its loop, gives the
// other group its turn.
std::atomic<bool> g_abandoned{false};
[[noreturn]] void abandon() {
  throw Error::make(Err::DeviceLost, "the process is exiting, and the dispatch was abandoned");
}

// A wave's turn of a round with VGPU_AMD_BLOCKS on: run_round's loop over step(), in which a run of instructions that starts where the wave
// is goes as one block (Machine::run_block), and a wave that left a block before its end goes on in it. `n` counts as the loop's does -- an
// instruction for each step that returned true -- and a block runs no further than the last instruction after which the loop would not yet
// have ended the turn (`slice`), so a turn ends on the instruction it ends on without blocks. Machine::block_pc is run_round's `pc`: where
// the instruction that threw is.
#define VGPU_BLOCKS_KEEP_FRAME() __asm__ volatile("" : : "r"(__builtin_frame_address(0)))
[[gnu::noinline]] void run_wave_blocks(Machine& m, Wave& w, Group& group, uint64_t slice) {
  uint64_t& pc = m.block_pc;
  pc = w.pc;
  // (A frame pointer for this function and the two above it, as run_groups has one: an unwinder that reads a callee's saved registers
  // through %rbp one instruction late -- the last instructions of a function with a realigned stack, sampled by a profiler that walks the
  // stack in its signal handler -- takes this function's saved %rbp for the callee's, and what it finds there has to be a frame again, all
  // the way up. With the wave's address in %rbp here it crashed one run in four of an inq test; with a frame here and none in
  // run_round_blocks, every run. Rounds sp72 and sp73.)
  VGPU_BLOCKS_KEEP_FRAME();
  uint64_t n = w.round_steps;
  for (;;) {
    // Where the wave is: at the instruction of the block it left, or the one after it (a plain step ran that instruction), or anywhere.
    const gcn::TierBlock* b = w.blk;
    uint32_t at = w.blk_at;
    const Inst* in;
    if (b && b->off.load(std::memory_order_relaxed)) b = nullptr;
    if (b && at < b->insts.size() && b->insts[at]->pc == w.pc) {
      in = b->insts[at];
    } else if (b && at + 1 < b->insts.size() && b->insts[at + 1]->pc == w.pc) {
      in = b->insts[++at];
      w.blk_at = at;
    } else {
      b = nullptr, w.blk = nullptr, at = 0;
      in = &m.fetch_next(w);
    }
    if ((b || Machine::in_block(*in)) && Machine::block_state(w)) {
      // How many more steps can return true before the loop's `n + 1 >= slice` ends the turn (that one is a plain step's).
      const uint64_t room = !slice ? ~uint64_t{0} : n + 1 < slice ? slice - 1 - n : 0;
      if (room && !b) b = m.block_at(*in);
      if (room && b) {
        Machine::BlockEnd end = Machine::kBlockOn;
        const uint64_t ran = m.run_block(w, group, *b, at, room, &end);
        if (__builtin_expect(!b->judged.load(std::memory_order_relaxed), 0)) Machine::judge_block(*b, ran, end == Machine::kBlockStop);
        if (ran) {
          pc = w.pc;
          if ((n >> 12) != ((n + ran) >> 12) && g_abandoned.load(std::memory_order_relaxed)) abandon();
          n += ran;
        }
        if (end == Machine::kBlockOn) continue;
        if (end == Machine::kBlockStop) break;
        in = b->insts[w.blk_at];   // (the instruction the block handed back)
      }
    }
    // A plain step of `in` (as fetch_next leaves the wave for one).
    w.last = in;
    if (!m.step_at(w, group, *in)) break;
    pc = w.pc;
    if (slice && n + 1 >= slice) break;
    if ((n & 4095) == 4095 && g_abandoned.load(std::memory_order_relaxed)) abandon();
    ++n;
  }
  // Whether turns are long enough for this loop to pay: coming here for a turn costs about what one plain step does more than the plain
  // loop, so turns of a few instructions each (kStepsATurn on average over kTurnTrial turns) go back to it for the rest of the dispatch.
  m.block_turn_steps += n - w.round_steps;
  if (++m.block_turns == Machine::kTurnTrial) {
    if (m.block_turn_steps < uint64_t{Machine::kStepsATurn} * Machine::kTurnTrial) m.blocks_live = false;
    m.block_turns = 0, m.block_turn_steps = 0;
  }
  w.round_steps = n;
}

// (Always in line, as it was in run_groups before it had a second caller there: on its own its loop is laid out otherwise, and single
// rows moved by 4 % either way with blocks off.)
[[gnu::always_inline]] inline bool run_round(Machine& m, Group& group, uint64_t slice = 0) {
  if (g_abandoned.load(std::memory_order_relaxed)) abandon();
  bool runnable = false;
  // A wave that waits for a global load gives the others its turn (Wave::soft_yield), as the load's
  // latency does on a card, and has the rest of the round after them; the turn counts across those
  // pauses, so a wave polling memory with loads in its loop still ends its round.
  for (Wave& w : group.waves) w.round_stopped = false, w.round_steps = 0, w.store_gate = true, w.tier.ok = false, w.last = nullptr;
  bool again;
  do {
    again = false;
    for (Wave& w : group.waves) {
      if (w.done || w.at_barrier || w.nb_wait || w.cl_wait || w.round_stopped) continue;
      runnable = true;
      uint64_t pc = w.pc;
      try {
        uint64_t n = w.round_steps;
        for (; m.step(w, group); ++n) {
          pc = w.pc;
          if (slice && n + 1 >= slice) break;
          if ((n & 4095) == 4095 && g_abandoned.load(std::memory_order_relaxed)) abandon();
        }
        w.round_steps = n;
      } catch (const Error& e) {
        throw m.at_instruction(e, pc);
      }
      if (w.soft_yield) {
        w.soft_yield = false;
        again = true;
      } else {
        w.round_stopped = true;
      }
    }
  } while (again);
  if (runnable) return false;
  // Every wave is stopped or waiting: release the barrier.
  bool any = false;
  for (Wave& w : group.waves)
    if (w.at_barrier) {
      w.at_barrier = false;
      any = true;
    }
  group.wg_signaled = 0;
  if (!any)
    for (const Wave& w : group.waves)
      if (w.cl_wait) return false;   // waiting at the cluster barrier for the other work-groups of the cluster
  if (!any)
    for (const Wave& w : group.waves)
      if (w.nb_wait)
        throw Error::make(Err::ExecLimit, "every wave of the work-group is done or waiting on a named barrier (barrier ",
                          static_cast<int>(w.nb_joined), " among them) that no wave is left to complete");
  return !any;
}

// The same round with VGPU_AMD_BLOCKS on: each wave's turn is run_wave_blocks. Everything else is run_round's, line for line. run_round itself
// and run_groups without blocks are what they were before there were blocks, to the letter and (run_groups<false>) to the instruction:
// the loop of run_round is where the interpreter's time is, and a test of a flag or a second loop beside it re-laid it and cost the rows
// that run through it 2 to 5 % with blocks off (round sp73).
[[gnu::noinline]] bool run_round_blocks(Machine& m, Group& group, uint64_t slice) {
  VGPU_BLOCKS_KEEP_FRAME();   // (see run_wave_blocks)
  if (g_abandoned.load(std::memory_order_relaxed)) abandon();
  bool runnable = false;
  // A wave that waits for a global load gives the others its turn (Wave::soft_yield), as the load's
  // latency does on a card, and has the rest of the round after them; the turn counts across those
  // pauses, so a wave polling memory with loads in its loop still ends its round.
  for (Wave& w : group.waves) w.round_stopped = false, w.round_steps = 0, w.store_gate = true, w.tier.ok = false, w.last = nullptr;
  bool again;
  do {
    again = false;
    for (Wave& w : group.waves) {
      if (w.done || w.at_barrier || w.nb_wait || w.cl_wait || w.round_stopped) continue;
      runnable = true;
      try {
        run_wave_blocks(m, w, group, slice);
      } catch (const Error& e) {
        throw m.at_instruction(e, m.block_pc);
      }
      if (w.soft_yield) {
        w.soft_yield = false;
        again = true;
      } else {
        w.round_stopped = true;
      }
    }
  } while (again);
  if (runnable) return false;
  // Every wave is stopped or waiting: release the barrier.
  bool any = false;
  for (Wave& w : group.waves)
    if (w.at_barrier) {
      w.at_barrier = false;
      any = true;
    }
  group.wg_signaled = 0;
  if (!any)
    for (const Wave& w : group.waves)
      if (w.cl_wait) return false;   // waiting at the cluster barrier for the other work-groups of the cluster
  if (!any)
    for (const Wave& w : group.waves)
      if (w.nb_wait)
        throw Error::make(Err::ExecLimit, "every wave of the work-group is done or waiting on a named barrier (barrier ",
                          static_cast<int>(w.nb_joined), " among them) that no wave is left to complete");
  return !any;
}

// A round where blocks may be on: with them while they pay in this dispatch on this thread (Machine::blocks_live), else the plain one.
[[gnu::noinline]] bool run_round_live(Machine& m, Group& group, uint64_t slice = 0) {
  VGPU_BLOCKS_KEEP_FRAME();   // (see run_wave_blocks)
  return m.blocks_live ? run_round_blocks(m, group, slice) : run_round(m, group, slice);
}

// Whether a group's last round ended with a wave waiting (s_sleep, as a
// group polling a flag another group sets does) rather than at a barrier or
// done.
bool waiting(const Group& group) {
  for (const Wave& w : group.waves)
    if (!w.done && !w.at_barrier && !w.nb_wait) return true;
  return false;
}

// Runs work-groups [begin, end) on one host thread. Each group runs until it
// finishes, waits (s_sleep) or has had its turn; the groups this thread holds take turns, and when every
// one of them is waiting, the next is started beside them -- as the hardware
// keeps many groups resident at once. hipBLASLt's Stream-K GEMMs have a group
// wait for another's partial tile: run one group at a time, one that waited on
// a group later on the same thread waited for ever. A kernel whose groups
// never wait runs one group at a time, as before.
template <bool Blocks, typename GroupAt>   // (Blocks: the machine has VGPU_AMD_BLOCKS on; false is the function as it always was)
void run_groups(Machine& m, const Dispatch& d, uint64_t packet, uint64_t group_segment, uint64_t begin,
                uint64_t end, GroupAt group_at, const std::atomic<bool>* failed) {
  // A group's first turn is some four million instructions a wave: long
  // enough that a group that does not wait finishes in it, so the groups of
  // an ordinary kernel still run one at a time. A group still going after
  // that is waiting on another, or very long, and its later turns are short
  // (32768), so that a group polling another's flag gives way quickly. (A
  // short turn for every group held dozens of groups' registers at once and
  // ran PyTorch's checks many times slower; a long one for every turn made
  // vLLM's Stream-K GEMMs on MI350X six times slower.) The groups held at
  // once are bounded by their waves' registers (256 waves to a thread).
  constexpr uint64_t kFirstTurn = 1 << 22, kLaterTurn = 1 << 15;
  constexpr uint64_t kMaxResidentWaves = 256;
  GroupList resident;
  uint64_t next = begin, resident_waves = 0;
  const auto admit = [&] {
    uint32_t gx, gy, gz;
    group_at(next++, &gx, &gy, &gz);
    add_group(resident);
    set_up_group(resident.back().group, m, d, packet, group_segment, gx, gy, gz);
    resident_waves += resident.back().group.waves.size();
  };
  while (!resident.empty() || next < end) {
    if (failed && failed->load(std::memory_order_relaxed)) return;
    if (resident.empty()) admit();
    bool all_waiting = true;
    for (auto it = resident.begin(); it != resident.end();) {
      if (Blocks ? run_round_live(m, it->group, it->had_turn ? kLaterTurn : kFirstTurn) : run_round(m, it->group, it->had_turn ? kLaterTurn : kFirstTurn)) {
        resident_waves -= it->group.waves.size();
        it = drop_group(resident, it);
        all_waiting = false;
        continue;
      }
      if (waiting(it->group)) it->had_turn = true;
      else all_waiting = false;
      ++it;
    }
    if (all_waiting && next < end && resident_waves < kMaxResidentWaves) admit();
  }
}

// gfx1250's clusters (CDNA5 ISA 2.3): a kernel built for a cluster (.cluster_dims) has its work-groups launched in clusters of that
// shape, up to 16 of them, which run at the same time -- here side by side on one host thread, each taking a turn in order, so
// that a cluster barrier (s_barrier_signal -3 and s_barrier_wait -3) can be passed. A work-group finds its place in its cluster in
// TTMP6 (its x, y and z in 3:0, 7:4 and 11:8; the cluster's shape, less one, in 15:12, 19:16 and 23:20, and the number of work-groups in it, less
// one, in 27:24), the cluster's own place in TTMP9 (x) and TTMP7 (y in 15:0, z in 31:16), and in IB_STS2 (CLUSTER_ID in 9:6, the
// work-group's flat number in the cluster in 24:21). Assumed, not stated: work-groups are numbered across a cluster with x
// fastest, clusters across the grid likewise, and CLUSTER_ID is the cluster's number, modulo 15, plus 1.
void run_clusters(Machine& m, const Dispatch& d, uint64_t packet, uint64_t group_segment, uint64_t begin, uint64_t end,
                  const std::atomic<bool>* failed) {
  const uint32_t* cd = d.kernel->cluster_dims;
  const uint32_t csize = cd[0] * cd[1] * cd[2];
  const uint32_t nx = d.groups[0] / cd[0], ny = d.groups[1] / cd[1];
  for (uint64_t ci = begin; ci < end; ++ci) {
    if (failed && failed->load(std::memory_order_relaxed)) return;
    const uint32_t cx = static_cast<uint32_t>(ci % nx), cy = static_cast<uint32_t>(ci / nx % ny), cz = static_cast<uint32_t>(ci / nx / ny);
    std::vector<Group> members(csize);
    for (uint32_t i = 0; i < csize; ++i) {
      const uint32_t wx = i % cd[0], wy = i / cd[0] % cd[1], wz = i / cd[0] / cd[1];
      set_up_group(members[i], m, d, packet, group_segment, cx * cd[0] + wx, cy * cd[1] + wy, cz * cd[2] + wz);
      for (Wave& w : members[i].waves) {
        w.ttmp[6] = wx | wy << 4 | wz << 8 | (cd[0] - 1) << 12 | (cd[1] - 1) << 16 | (cd[2] - 1) << 20 | (csize - 1) << 24;
        w.ttmp[9] = cx;
        w.ttmp[7] = (cy & 0xFFFF) | cz << 16;
        w.cluster_id = static_cast<uint8_t>(ci % 15 + 1);
        w.wg_in_cluster = static_cast<uint8_t>(i);
      }
    }
    m.cluster_groups.clear();
    for (Group& g : members) m.cluster_groups.push_back(&g);
    m.cluster_members = csize;
    m.cluster_signaled = 0;
    std::vector<bool> finished(csize, false);
    for (uint32_t left = csize; left;) {
      if (failed && failed->load(std::memory_order_relaxed)) return;
      bool moved = false;
      for (uint32_t i = 0; i < csize; ++i) {
        if (finished[i]) continue;
        if (run_round_live(m, members[i])) {
          finished[i] = true;
          --left;
          --m.cluster_members;   // a work-group that ends leaves the barrier's members
          if (m.cluster_members && m.cluster_signaled >= m.cluster_members) m.cluster_barrier_complete();
        }
        moved = true;
      }
      // Every wave of every work-group left is at the cluster barrier, and not enough have signalled (a group whose waves have all just
      // ended is not stuck: its next turn says it is finished).
      bool pending_finish = false, other_runnable = false, at_cluster_barrier = false;
      for (uint32_t i = 0; i < csize; ++i) {
        if (finished[i]) continue;
        bool all_done = true;
        for (const Wave& w : members[i].waves) {
          all_done = all_done && w.done;
          other_runnable = other_runnable || (!w.done && !w.cl_wait);
          at_cluster_barrier = at_cluster_barrier || w.cl_wait;
        }
        pending_finish = pending_finish || all_done;
      }
      if (left && moved && !pending_finish && !other_runnable && at_cluster_barrier) {
        uint32_t waiting_at_barrier = 0;
        for (uint32_t i = 0; i < csize; ++i)
          if (!finished[i])
            for (const Wave& w : members[i].waves) waiting_at_barrier += w.cl_wait;
        throw Error::make(Err::ExecLimit, "every wave of the cluster is waiting at the cluster barrier (", waiting_at_barrier, " waves in ", left,
                          " work-groups; ", m.cluster_signaled, " of ", m.cluster_members, " work-groups have signalled), and no work-group is left to complete it");
      }
    }
    m.cluster_groups.clear();
  }
}

// ---- kernels whose work-groups wait on one another (vgpu/exec/lockstep.hpp) ----------------------
//
// The test the SASS and PTX engines make (src/sass/exec.cpp, kernel_polls), on the kernel's machine
// code: a backward branch whose loop has a global, flat or buffer load with cache-control bits set
// (glc, sc0, sc1, nt, scope: what a volatile or atomic load is compiled to) or an atomic that returns
// the old value, whose address and operands are the same on every turn of the loop, and no store to
// global memory and no call. Assumed, not stated by the ISA guides: that a compiler marks the loads of
// a polling loop with cache bits and returns the atomic's result; a loop it writes otherwise runs
// as before.
bool is_mem_name(std::string_view n) {
  for (const char* p : {"global_", "flat_", "buffer_", "scratch_", "ds_", "s_load", "s_buffer_load", "s_memtime", "s_memrealtime",
                        "s_getreg", "image_", "tbuffer_"})
    if (n.rfind(p, 0) == 0) return true;
  return false;
}

// `kinds`, when given, gets exec::kPollLoad set when the poll is a load and exec::kPollAtomic when it is an atomic that returns its
// old value (a lock being taken): a launch whose waits are loads only may spread a small grid over host threads (exec/lockstep.hpp).
bool amd_loop_polls(const std::vector<const Inst*>& body, unsigned* kinds = nullptr) {
  enum : uint8_t { Undef, Fixed, Variable };
  constexpr unsigned kRegs = 1024;
  uint8_t state[2][kRegs] = {};
  bool set_in_loop[2][kRegs] = {};
  const auto touch = [](const gcn::Operand& o, const auto& f) {
    const int file = o.kind == gcn::OperandKind::Sgpr ? 0 : o.kind == gcn::OperandKind::Vgpr ? 1 : -1;
    if (file < 0) return;
    for (uint32_t i = 0; i < std::max<uint32_t>(1, o.width) && o.index + i < kRegs; ++i) f(file, o.index + i);
  };
  const auto is_variable = [&](int file, uint32_t r) {
    return state[file][r] == Undef ? set_in_loop[file][r] : state[file][r] == Variable;
  };
  for (const Inst* in : body)
    for (const gcn::Operand& d : in->dst) touch(d, [&](int f, uint32_t r) { set_in_loop[f][r] = true; });
  bool polls = false;
  unsigned found = 0;
  for (const Inst* in : body) {
    const std::string_view n = in->name;
    const bool atomic = n.find("atomic") != std::string_view::npos && is_mem_name(n);
    if (n.rfind("s_swappc", 0) == 0 || n.rfind("s_setpc", 0) == 0 || n.rfind("s_call", 0) == 0) return false;
    if (n.find("store") != std::string_view::npos && n.rfind("scratch_", 0) != 0 && n.rfind("ds_", 0) != 0 && is_mem_name(n))
      return false;   // the loop writes global memory
    if (atomic && in->dst.empty()) return false;   // an atomic with no result is a store
    bool var_src = in->has_saddr && (is_variable(0, in->saddr) || is_variable(0, in->saddr + 1));
    for (const gcn::Operand& s : in->src) touch(s, [&](int f, uint32_t r) { var_src = var_src || is_variable(f, r); });
    const bool load = n.find("load") != std::string_view::npos && is_mem_name(n) && n.rfind("scratch_", 0) != 0 &&
                      n.rfind("ds_", 0) != 0 && n.rfind("s_", 0) != 0;
    const bool poll = (load && in->cache != 0) || (atomic && n.rfind("ds_", 0) != 0);
    if (poll && !var_src) {
      polls = true;
      found |= atomic ? exec::kPollAtomic : exec::kPollLoad;
    }
    const uint8_t now = (is_mem_name(n) || var_src) ? Variable : Fixed;
    for (const gcn::Operand& d : in->dst) touch(d, [&](int f, uint32_t r) { state[f][r] = now; });
  }
  if (polls && kinds) *kinds |= found;
  return polls;
}

// What the kernel's loops poll with (0, or exec::kPollLoad / exec::kPollAtomic, or both); remembered on the kernel.
unsigned amd_kernel_poll_kinds(Machine& m) {
  const Kernel& k = *m.d.kernel;
  const int8_t cached = k.polls.v.load(std::memory_order_relaxed);
  if (cached >= 0) return static_cast<unsigned>(cached);
  unsigned kinds = 0;
  try {
    std::vector<const Inst*> code;   // the kernel's instructions in address order
    const uint64_t lo = m.d.code_base + k.entry, hi = lo + (k.size ? k.size : 4096);
    for (uint64_t pc = lo; pc < hi;) {
      const Inst& in = m.fetch(pc);
      code.push_back(&in);
      pc += std::max<uint32_t>(in.size, 4);
    }
    // (every loop is looked at: one that takes a lock decides what a small grid does, whatever the loops before it wait on)
    for (size_t i = 0; i < code.size() && !(kinds & exec::kPollAtomic); ++i) {
      const Inst& br = *code[i];
      if (br.name.rfind("s_branch", 0) != 0 && br.name.rfind("s_cbranch", 0) != 0) continue;
      if (br.target > br.pc || br.pc - br.target > 4000) continue;
      std::vector<const Inst*> body;
      for (size_t j = 0; j <= i; ++j)
        if (code[j]->pc >= br.target) body.push_back(code[j]);
      amd_loop_polls(body, &kinds);
    }
  } catch (const Error&) {
    kinds = 0;   // code this cannot read as a straight run (data among it, an instruction not known): as before
  }
  k.polls.v.store(static_cast<int8_t>(kinds), std::memory_order_relaxed);
  return kinds;
}

}  // namespace

std::mutex& memory_atomic_lock(uint64_t addr) {
  static std::array<std::mutex, 251> locks;
  return locks[(addr >> 2) % locks.size()];
}

namespace {
std::atomic<bool> g_lock_free_atomics{true}, g_memory_runs{true};
}
bool atomics_lock_free() { return g_lock_free_atomics.load(std::memory_order_relaxed); }
bool memory_runs() { return g_memory_runs.load(std::memory_order_relaxed); }
void set_fast_paths(bool lock_free_atomics, bool runs) {
  g_lock_free_atomics.store(lock_free_atomics);
  g_memory_runs.store(runs);
}

namespace {
std::atomic<bool> g_matrix_fast{true};
}
bool matrix_fast_path() { return g_matrix_fast.load(std::memory_order_relaxed); }
uint64_t matrix_tile_count() { return g_matrix_tiles; }
uint64_t vgpr_files_made() { return g_vgpr_files_made.load(std::memory_order_relaxed); }
unsigned default_workers() { return worker_count(~uint64_t{0}); }
void set_matrix_fast_path(bool on) { g_matrix_fast.store(on); }
namespace {
std::atomic<int> g_cdna2_model{-1};   // -1: as the environment says
}
bool cdna2_matrix_model() {
  const int v = g_cdna2_model.load(std::memory_order_relaxed);
  if (v >= 0) return v != 0;
  static const bool from_env = [] {
    const char* e = std::getenv("VGPU_MFMA_CDNA2");
    return e && (e[0] == 'f' || e[0] == 'F');   // "fttn": off unless asked for
  }();
  return from_env;
}
void set_cdna2_matrix_model(int on) { g_cdna2_model.store(on); }
namespace {
std::atomic<int> g_khattak_model{-1};   // -1: as the environment says
}
bool khattak_matrix_model() {
  const int v = g_khattak_model.load(std::memory_order_relaxed);
  if (v >= 0) return v != 0;
  static const bool from_env = [] {
    const char* e = std::getenv("VGPU_MFMA_MODEL");
    return e && (e[0] == 'k' || e[0] == 'K');   // "khattak": off unless asked for
  }();
  return from_env;
}
void set_khattak_matrix_model(int on) { g_khattak_model.store(on); }
// gfx942's and gfx950's measured binary16 K = 16 form sums as the CDNA3 model by default (an MI300X and an MI350X card, #730); VGPU_MFMA_MODEL=double switches that off.
bool cdna3_card_model() {
  if (g_khattak_model.load(std::memory_order_relaxed) == 0) return false;   // a test that switched the models off
  static const bool on = [] {
    const char* e = std::getenv("VGPU_MFMA_MODEL");
    return !(e && (e[0] == 'd' || e[0] == 'D'));
  }();
  return on;
}

void abandon_dispatches() { g_abandoned.store(true); }
bool dispatches_abandoned() { return g_abandoned.load(); }

DispatchStats execute(const Dispatch& d, MemoryManager& mem) {
  struct InFlight {
    InFlight() {
      // (Counted in first, then wait for a dispatch that ran alone to finish the atomic instruction it is in: Machine::LoneRmw.)
      if (g_dispatches_in_flight.fetch_add(1, std::memory_order_seq_cst) > 0)
        while (g_lone_rmw.load(std::memory_order_seq_cst) != 0) std::this_thread::yield();
    }
    ~InFlight() { g_dispatches_in_flight.fetch_sub(1, std::memory_order_relaxed); }
  } in_flight;
  const exec::DeviceFpScope fp;   // host FP traps do not reach the kernel, nor its flags the host (vgpu/exec/host_fp.hpp, #605)
  if (g_abandoned.load(std::memory_order_relaxed)) abandon();
  if (!d.object || !d.kernel) throw Error::make(Err::InvalidValue, "a dispatch needs a kernel");
  const Kernel& k = *d.kernel;
  // A wave is 64 lanes on CDNA. An RDNA kernel says in its descriptor
  // whether it was built for 32 or 64, and runs so whatever the device's
  // usual size.
  const bool rdna = gcn::is_rdna(gcn::target_of_mach(d.object->mach));
  if (!rdna && d.wave_size != kLanes)
    throw Error::make(Err::InvalidValue, "a CDNA wavefront is ", kLanes, " lanes, not ", d.wave_size);
  (void)rdna;
  const uint64_t threads = uint64_t{d.group_size[0]} * d.group_size[1] * d.group_size[2];
  if (!threads) throw Error::make(Err::InvalidValue, "a work-group has no work-items");
  for (int i = 0; i < 3; ++i)
    if (d.grid_items[i] && d.groups[i] != (d.grid_items[i] + d.group_size[i] - 1) / d.group_size[i])
      throw Error::make(Err::InvalidValue, "a grid of ", d.grid_items[i], " work-items is not ", d.groups[i],
                        " work-groups of ", d.group_size[i]);
  if (d.kernel_limits && k.max_flat_workgroup_size && threads > k.max_flat_workgroup_size)
    throw Error::make(Err::InvalidValue, "a work-group of ", threads, " work-items is past the ",
                      k.max_flat_workgroup_size, " this kernel allows");
  if (threads > 1024)
    throw Error::make(Err::InvalidValue, "a work-group of ", threads, " work-items is past the 1024 a CDNA work-group has");
  // What the work-group's LDS comes to: what the kernel reserved, and what
  // the launch added.
  const uint64_t group_segment = uint64_t{k.group_segment} + d.dynamic_lds;
  if (group_segment > lds_limit(d))
    throw Error::make(Err::InvalidValue, "a work-group asking for ", group_segment, " bytes of LDS is past the ",
                      lds_limit(d), " a work-group has on ", d.object->gfx1250() ? "gfx1250" : d.object->gfx950() ? "gfx950" : "gfx942");

  // What the kernel is told about its grid, and the packet it may read it
  // from. Both are written before any wave starts.
  if (d.kernarg && d.fill_hidden) fill_hidden_arguments(d, k, mem);
  uint64_t packet = 0;
  if (k.dispatch_ptr) packet = write_dispatch_packet(d, k, mem);

  const uint64_t groups = uint64_t{d.groups[0]} * d.groups[1] * d.groups[2];
  auto group_at = [&](uint64_t i, uint32_t* gx, uint32_t* gy, uint32_t* gz) {
    *gx = static_cast<uint32_t>(i % d.groups[0]);
    *gy = static_cast<uint32_t>(i / d.groups[0] % d.groups[1]);
    *gz = static_cast<uint32_t>(i / d.groups[0] / d.groups[1]);
  };
  std::unique_ptr<DecodeCache> own;
  DecodeCache* cache = d.decoded;
  if (!cache) cache = (own = std::make_unique<DecodeCache>(d.object->text.size())).get();
  DispatchStats total;
  // A kernel whose first instruction ends it does the same in every
  // work-group: each wave starts and stops, and nothing else happens. hip-tests
  // launches such empty kernels over the largest grids there are (2^31
  // work-groups and more). One group runs, and what it did is counted once
  // for each. Where the groups differ in shape (a partial last group), and
  // under the debugger or the wave trace, every group runs.
  bool same_shape = true;
  for (int i = 0; i < 3; ++i) same_shape &= !d.grid_items[i] || d.grid_items[i] % d.group_size[i] == 0;
  if (groups > 1 && same_shape && !debug::active() && !Machine::tracing() && !(d.sampler && d.sampler->interval)) {
    Machine m(d, mem, *cache);
    if (OpName(m.fetch(d.code_base + k.entry).name) == "s_endpgm"_op) {
      if (m.blocks_on) run_groups<true>(m, d, packet, group_segment, 0, 1, group_at, nullptr);
      else run_groups<false>(m, d, packet, group_segment, 0, 1, group_at, nullptr);
      total = m.stats;
      total.scale(groups);
      if (packet) mem.free(packet);
      return total;
    }
  }
  const uint32_t* cdims = k.cluster_dims;
  const uint32_t csize = cdims[0] * cdims[1] * cdims[2];
  if (csize > 1 && gcn::target_of_mach(d.object->mach) == gcn::Target::Gfx1250) {
    if (csize > 16) throw Error::make(Err::InvalidValue, "a cluster of ", csize, " work-groups is past the 16 a cluster has");
    for (int i = 0; i < 3; ++i)
      if (d.groups[i] % cdims[i])
        throw Error::make(Err::InvalidValue, "a grid of ", d.groups[i], " work-groups is not whole clusters of ", cdims[i], " (dimension ", i, ")");
    const uint64_t clusters = groups / csize;
    const unsigned nthreads_c = worker_count(clusters);
    if (nthreads_c <= 1) {
      Machine m(d, mem, *cache);
      run_clusters(m, d, packet, group_segment, 0, clusters, nullptr);
      total = m.stats;
    } else {
      std::vector<DispatchStats> per_thread(nthreads_c);
      std::mutex err_mu;
      std::exception_ptr first_error;
      std::atomic<bool> failed{false};
      pool::run(nthreads_c, [&](unsigned t) {
        const uint64_t begin = clusters * t / nthreads_c, end = clusters * (t + 1) / nthreads_c;
        try {
          Machine m(d, mem, *cache);
          m.concurrent = true;
          run_clusters(m, d, packet, group_segment, begin, end, &failed);
          per_thread[t] = m.stats;
        } catch (...) {
          failed = true;
          std::lock_guard<std::mutex> lock(err_mu);
          if (!first_error) first_error = std::current_exception();
        }
      });
      if (first_error) {
        if (packet) mem.free(packet);
        std::rethrow_exception(first_error);
      }
      for (const DispatchStats& p : per_thread) total.add(p);
    }
    if (packet) mem.free(packet);
    return total;
  }
  // Work-groups that may wait on one another (vgpu/exec/lockstep.hpp): a kernel with a loop that polls
  // global memory runs the groups the device holds at once together, taking turns.
  bool lockstep = false, loads_only = false;
  uint64_t capacity = 0;
  if (!d.cooperative && !debug::active() && !Machine::tracing()) {
    const exec::LockstepMode mode = exec::lockstep_mode();
    unsigned kinds = 0;
    if (mode == exec::LockstepMode::All) {
      lockstep = true;
    } else if (mode == exec::LockstepMode::Auto && d.resident_groups) {
      const int8_t known = k.polls.v.load(std::memory_order_relaxed);   // (found the first time the kernel launches)
      if (known >= 0) {
        kinds = static_cast<unsigned>(known);
      } else {
        Machine probe(d, mem, *cache);
        kinds = amd_kernel_poll_kinds(probe);
      }
      lockstep = kinds != 0;
    }
    // Waits on loads only give the same answer whichever thread runs a group, so a small grid may use the host threads too; a
    // kernel that takes locks keeps it on one thread, in a fixed order (exec/lockstep.hpp).
    loads_only = lockstep && exec::lockstep_loads_only(mode, kinds);
    capacity = d.resident_groups ? d.resident_groups : groups;
  }
  const unsigned nthreads = d.cooperative ? 1 : worker_count(groups);
  if (lockstep) {
    const exec::LockstepShape shape = exec::lockstep_shape(groups, capacity, nthreads, /*ranges=*/true, /*small_grid_spreads=*/loads_only);
    exec::lockstep_note(k.name.c_str(), groups, shape);
    std::vector<DispatchStats> per_thread(shape.workers);
    std::atomic<uint64_t> ticket{0}, beat{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::exception_ptr first_error;
    const auto resident = [&](unsigned t) {
      try {
        struct Resident {
          std::unique_ptr<Group> g;
          uint64_t stores = 0;   // the stores the machine made during the group's turns
        };
        Machine m(d, mem, *cache);
        m.concurrent = shape.workers > 1;
        exec::lockstep_worker<Resident>(
            ticket, beat, groups, shape.window, shape.initial, shape.chunk,
            [&](Resident& r, uint64_t i, size_t) {
              r.g = std::make_unique<Group>();   // fresh each time: a group starts from nothing
              uint32_t gx, gy, gz;
              group_at(i, &gx, &gy, &gz);
              set_up_group(*r.g, m, d, packet, group_segment, gx, gy, gz);
            },
            [&](Resident& r) {
              // (atomics are not counted: a polling loop's compare-and-swap is not progress)
              const uint64_t s0 = m.stats.counts.vmem_wr - m.stats.counts.flat_atomic;
              const bool done = run_round_live(m, *r.g, exec::kLockstepSlice);
              r.stores += m.stats.counts.vmem_wr - m.stats.counts.flat_atomic - s0;
              return done;
            },
            [](const Resident& r) { return r.stores; },
            [&](const Resident& r) {
              // What the group's waves hold, to tell a group that waits from one that computes.
              uint64_t h = 0xcbf29ce484222325ull;
              for (const Wave& w : r.g->waves) {
                h = exec::lockstep_fold(h, w.sgpr, sizeof w.sgpr);
                const size_t rows = std::min<size_t>(w.vgpr.r.size(), std::max<uint32_t>(d.kernel->vgpr_count, 1));
                for (size_t i = 0; i < rows; ++i) h = exec::lockstep_fold(h, w.vgpr.r[i].data(), sizeof w.vgpr.r[i]);
                for (const auto& row : w.agpr) h = exec::lockstep_fold(h, row.data(), sizeof row);
                const uint64_t st[6] = {w.vcc, w.exec, w.m0, w.scc, w.pc, uint64_t{w.done} | uint64_t{w.at_barrier} << 1};
                h = exec::lockstep_fold(h, st, sizeof st);
              }
              return exec::lockstep_fold(h, r.g->lds.data(), r.g->lds.size());
            },
            [&](Resident&) {},
            [&] { return failed.load(std::memory_order_relaxed); });
        per_thread[t] = m.stats;
      } catch (...) {
        failed = true;
        std::lock_guard<std::mutex> lock(err_mu);
        if (!first_error) first_error = std::current_exception();
      }
    };
    if (shape.workers <= 1) {
      resident(0);
    } else {
      // (Its workers wait on one another's progress, so one the host would not start cannot be run here in its turn:
      // none starts, and the launch fails.)
      try {
        pool::run_together(shape.workers, resident);
      } catch (const std::system_error& e) {
        if (packet) mem.free(packet);
        throw Error::make(Err::Internal, "the host would not start a thread for the dispatch's work-groups: ", e.what());
      }
    }
    if (first_error) {
      if (packet) mem.free(packet);
      std::rethrow_exception(first_error);
    }
    for (const DispatchStats& p : per_thread) total.add(p);
    if (packet) mem.free(packet);
    return total;
  }
  if (d.cooperative) {
    // A cooperative launch's work-groups may wait on one another (a grid
    // barrier), so every one is resident at once, as the runtime promised when
    // it accepted the launch, and each takes a turn in order until all have
    // finished -- on one thread, so no group's turn ever waits on another's.
    Machine m(d, mem, *cache);
    std::vector<Group> all(groups);
    std::vector<bool> finished(groups, false);
    for (uint64_t i = 0; i < groups; ++i) {
      uint32_t gx, gy, gz;
      group_at(i, &gx, &gy, &gz);
      set_up_group(all[i], m, d, packet, group_segment, gx, gy, gz);
    }
    for (uint64_t left = groups; left;)
      for (uint64_t i = 0; i < groups; ++i)
        if (!finished[i] && run_round_live(m, all[i])) {
          finished[i] = true;
          --left;
        }
    total = m.stats;
  } else if (nthreads <= 1) {
    Machine m(d, mem, *cache);
    if (m.blocks_on) run_groups<true>(m, d, packet, group_segment, 0, groups, group_at, nullptr);
    else run_groups<false>(m, d, packet, group_segment, 0, groups, group_at, nullptr);
    total = m.stats;
  } else {
    // Each thread a range of work-groups and a machine of its own; what they
    // share is device memory. The first failure stops the rest at their next
    // work-group, and is the one reported.
    std::vector<DispatchStats> per_thread(nthreads);
    std::mutex err_mu;
    std::exception_ptr first_error;
    std::atomic<bool> failed{false};
    pool::run(nthreads, [&](unsigned t) {
      const uint64_t begin = groups * t / nthreads, end = groups * (t + 1) / nthreads;
      try {
        Machine m(d, mem, *cache);
        m.concurrent = true;
        if (m.blocks_on) run_groups<true>(m, d, packet, group_segment, begin, end, group_at, &failed);
        else run_groups<false>(m, d, packet, group_segment, begin, end, group_at, &failed);
        per_thread[t] = m.stats;
      } catch (...) {
        failed = true;
        std::lock_guard<std::mutex> lock(err_mu);
        if (!first_error) first_error = std::current_exception();
      }
    });
    if (first_error) {
      if (packet) mem.free(packet);
      std::rethrow_exception(first_error);
    }
    for (const DispatchStats& p : per_thread) total.add(p);
  }
  if (packet) mem.free(packet);
  return total;
}


// ---- the same-bits probe (amd_exec.hpp) -----------------------------------------------------------------------------

namespace {
struct Mix64 {
  uint64_t h = 0x9E3779B97F4A7C15ull;
  void add(uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 29;
  }
  void add_bytes(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      uint64_t v;
      std::memcpy(&v, b + i, 8);
      add(v);
    }
    for (; i < n; ++i) add(b[i]);
  }
};
struct Rng {
  uint64_t s;
  uint64_t next() {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
};
// A 32-bit value of the flavour (16: zero, 20: the integers' edges): 0 any bits, 1 small, 2 a float (finite, special or tiny), 4 every byte 0x3C to 0x41: a small
// finite number whether the word is read as a float, a double, two halves, two bfloat16s or four 8-bit floats (no NaNs, no
// overflow), as a real program's operands are.
uint32_t draw(Rng& r, uint32_t flavour) {
  if (flavour == 16) return 0;   // (every register zero: a test that needs to know what an instruction's operands are)
  if (flavour == 20) {   // (the edges of the integers: a carry, a borrow or an overflow happens at these)
    static constexpr uint32_t kEdge[] = {0u, 1u, 2u, 0x7FFFFFFFu, 0x80000000u, 0x80000001u, 0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFu, 0x10000u};
    return kEdge[r.next() % (sizeof kEdge / sizeof kEdge[0])];
  }
  if (flavour == 4) {
    uint32_t v = 0;
    for (int b = 0; b < 4; ++b) v |= (0x3Cu + static_cast<uint32_t>(r.next() % 6)) << (8 * b);
    return v;
  }
  const uint64_t x = r.next();
  if (flavour == 17) {
    // (Two halves, each a special value one time in four -- infinities, zeros, quiet and signaling NaNs, a subnormal, the largest -- else any bits: the 16-bit
    // instructions of the tier's test, whose NaN rules the other flavours' floats do not reach.)
    static constexpr uint16_t kHalf[] = {0x0000, 0x8000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0xFC01, 0x7D55,
                                         0x0001, 0x03FF, 0x7BFF, 0xFBFF, 0x4248};
    const auto half = [&](uint32_t bits, uint32_t pick) { return (bits >> 14) % 4 == 0 ? kHalf[pick % std::size(kHalf)] : static_cast<uint16_t>(bits); };
    return half(static_cast<uint32_t>(x), static_cast<uint32_t>(x >> 40)) | uint32_t{half(static_cast<uint32_t>(x >> 32), static_cast<uint32_t>(x >> 48))} << 16;
  }
  if (flavour == 1 || flavour == 13) return static_cast<uint32_t>(x) & 0xFF;
  if (flavour >= 36 && flavour <= 38) {
    // (Doubles for the tier's row handlers of register pairs, Round sp74: a word is zero one time in four and the sign bit alone one in
    // eight, so that a pair is a zero of either sign often; otherwise the high word of a number near 1, of either sign, which as a low
    // word is any bits. No NaN, infinity or denormal in 36, so that the rows run whole; in 37 and 38 one word in 64 is the high word of one,
    // or of the largest or the smallest normal number, and half the lanes are off (37) or all but one run of consecutive lanes (38).)
    if (flavour != 36 && (x >> 56) % 64 == 0) {
      static constexpr uint32_t kOdd[] = {0x7FF00000u, 0xFFF00000u, 0x7FF80000u, 0x7FF00001u, 0x000FFFFFu, 0x00000001u, 0x7FEFFFFFu, 0x00100000u};
      return kOdd[(x >> 32) % std::size(kOdd)];
    }
    const uint32_t pick = static_cast<uint32_t>(x >> 40) % 16;
    if (pick < 4) return 0;
    if (pick < 6) return 0x80000000u;
    return (x & 1 ? 0x80000000u : 0u) | (0x3FFu - 8 + static_cast<uint32_t>(x >> 8) % 17) << 20 | (static_cast<uint32_t>(x >> 12) & 0xFFFFFu);
  }
  if (flavour == 10 || flavour == 11) {
    // (The tier's flavours (10 to 15; 4 is the matrix instructions'): floats and doubles' halves with every special value but a NaN, so that the fast paths run rather
    // than hand the instruction back; 5 also switches half the lanes off.)
    static constexpr uint32_t kSpecialNoNan[] = {0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x7F800000u, 0xFF800000u,
                                                 0x00000001u, 0x007FFFFFu, 0x7F7FFFFFu, 0x40490FDBu, 0x3FF00000u, 0x000FFFFFu,
                                                 0x80000001u, 0x3F000000u, 0x40000000u, 0xC0000000u, 0x7F000000u};
    if ((x >> 40) % 4 == 0) return kSpecialNoNan[(x >> 32) % std::size(kSpecialNoNan)];
    const float f = (static_cast<float>(static_cast<uint32_t>(x) >> 8) / 16777216.0f - 0.5f) * 64.0f;
    return as_bits(f);
  }
  if (flavour == 2) {
    static constexpr uint32_t kSpecial[] = {0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x7F800000u, 0xFF800000u,
                                            0x7FC00000u, 0x7F800001u, 0x00000001u, 0x007FFFFFu, 0x7F7FFFFFu, 0x40490FDBu,
                                            0x7FF00000u, 0xFFF00000u, 0x7FF80000u, 0x7FF00001u, 0x3FF00000u, 0x000FFFFFu};
    if ((x >> 40) % 4 == 0) return kSpecial[(x >> 32) % std::size(kSpecial)];
    const float f = (static_cast<float>(static_cast<uint32_t>(x) >> 8) / 16777216.0f - 0.5f) * 64.0f;
    return as_bits(f);
  }
  return static_cast<uint32_t>(x);
}
}  // namespace

uint64_t digest_instruction(const gcn::Inst& in, gcn::Target target, uint64_t seed, uint32_t flavour, std::string* error_out) {
  static constexpr uint32_t kMach[] = {0x4c, 0x3f, 0x4f, 0x41, 0x48, 0x36, 0x49};   // by gcn::Target's order
  CodeObject co;
  co.mach = kMach[static_cast<int>(target)];
  co.text.assign(16, 0);
  Kernel k;
  k.name = "probe";
  k.wave32 = gcn::is_rdna(target);
  Dispatch d;
  d.object = &co;
  d.kernel = &k;
  MemoryManager mem(4ull << 20);
  const uint64_t region = mem.alloc(1 << 16);
  DecodeCache cache(16);
  cache.get(0, [&] { return in; });
  d.decoded = &cache;
  Machine m(d, mem, cache);
  Rng r{seed * 0x2545F4914F6CDD1Dull + flavour};
  Group g;
  g.lds.assign(1 << 16, 0);
  g.scratch_per_lane = 256;
  g.scratch.assign(size_t{256} * kLanes, 0);
  for (uint8_t& b : g.scratch) b = static_cast<uint8_t>(draw(r, 0));
  k.private_segment = 256;
  g.waves.resize(flavour == 12 || flavour == 13 ? 2 : 1);   // (flavours 12 and 13: a work-group of two waves, for the store gate and the waits)
  Wave& w = g.waves[0];
  w.lanes = k.wave32 ? 32 : kLanes;
  w.mode = k.mode;
  w.vgpr.grow(288);
  w.agpr.resize(288);
  for (uint8_t& b : g.lds) b = static_cast<uint8_t>(draw(r, 0));
  {
    std::vector<uint8_t> bytes(1 << 16);
    for (uint8_t& b : bytes) b = static_cast<uint8_t>(draw(r, 0));
    mem.write(region, bytes.data(), bytes.size());
  }
  for (uint32_t& s : w.sgpr) s = draw(r, flavour);
  for (uint32_t& s : w.ttmp) s = draw(r, flavour);
  for (auto& row : w.vgpr.r)
    for (uint32_t& v : row) v = draw(r, flavour);
  for (auto& row : w.agpr)
    for (uint32_t& v : row) v = draw(r, flavour);
  const uint64_t all = w.lanes == 64 ? ~uint64_t{0} : (uint64_t{1} << w.lanes) - 1;
  w.exec = (flavour == 3 || flavour == 11 || flavour == 13 || flavour == 37 ? r.next() : ~uint64_t{0}) & all;
  w.vcc = r.next() & all;
  w.m0 = draw(r, flavour);
  w.scc = r.next() & 1;
  if (flavour == 38) {   // (one run of lanes on, from a random lane: the lanes before it and after it are off)
    const uint32_t start = static_cast<uint32_t>(r.next() % w.lanes), length = 1 + static_cast<uint32_t>(r.next() % (w.lanes - start));
    w.exec = (length == 64 ? ~uint64_t{0} : ((uint64_t{1} << length) - 1)) << start;
  }
  if (flavour >= 36 && flavour <= 38 && in.name.rfind("v_ldexp_f64", 0) == 0 && in.src.size() > 1) {
    // (v_ldexp_f64's exponent: small, so that the result is a normal number; in 37 and 38 one in 64 takes it past either end of them.)
    const auto exponent = [&] {
      const uint64_t x = r.next();
      return static_cast<uint32_t>(flavour != 36 && (x & 63) == 0 ? static_cast<int32_t>((x >> 8) % 4400) - 2200 : static_cast<int32_t>((x >> 8) % 25) - 12);
    };
    if (in.src[1].kind == OperandKind::Vgpr)
      for (uint32_t& v : w.vgpr[in.src[1].index]) v = exponent();
    else if (in.src[1].kind == OperandKind::Sgpr && in.src[1].index < kSgprs) w.sgpr[in.src[1].index] = exponent();
  }
  if ((flavour == 14 || flavour == 15) && in.enc == gcn::Enc::Flat && !in.src.empty() && in.src[0].kind == OperandKind::Vgpr) {
    // Flavours 8 and 9: a global access whose addresses are inside the region (8: consecutive lanes, 9: scattered words), so that the access
    // happens instead of faulting; 9 also has half the lanes off.
    if (flavour == 15) w.exec = r.next() & all;
    if (in.has_saddr && in.saddr + 1 < kSgprs) w.sgpr[in.saddr] = static_cast<uint32_t>(region), w.sgpr[in.saddr + 1] = static_cast<uint32_t>(region >> 32);
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const uint64_t off = flavour == 14 ? uint64_t{lane} * 16 : r.next() & 0x7FFC;
      if (in.has_saddr) {
        w.vgpr[in.src[0].index][lane] = static_cast<uint32_t>(off);
      } else {
        w.vgpr[in.src[0].index][lane] = static_cast<uint32_t>(region + off);
        w.vgpr[in.src[0].index + 1][lane] = static_cast<uint32_t>((region + off) >> 32);
      }
    }
  }
  if ((flavour == 21 || flavour == 22) && in.enc == gcn::Enc::Flat && !in.src.empty() && in.src[0].kind == OperandKind::Vgpr) {
    // Flavours 21 and 22: a global access whose first lanes make a run of consecutive words (or pairs, or quads) and whose later lanes go to
    // a few places (so that some read the same address twice), the wave's every lane on (21) or one of the later lanes off (22): a run
    // and then a gather from the lane the run ended at, the way a column access follows a row's.
    if (in.has_saddr && in.saddr + 1 < kSgprs) w.sgpr[in.saddr] = static_cast<uint32_t>(region), w.sgpr[in.saddr + 1] = static_cast<uint32_t>(region >> 32);
    const uint32_t stride = 4 * std::max<uint32_t>(in.fast.words, 1);
    const uint32_t run = static_cast<uint32_t>(r.next() % (w.lanes + 1));
    uint64_t pool[6];
    for (uint64_t& p : pool) p = r.next() & 0x7FF0;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const uint64_t off = lane < run ? 64 + uint64_t{lane} * stride : pool[r.next() % 6];
      if (in.has_saddr) {
        w.vgpr[in.src[0].index][lane] = static_cast<uint32_t>(off);
      } else {
        w.vgpr[in.src[0].index][lane] = static_cast<uint32_t>(region + off);
        w.vgpr[in.src[0].index + 1][lane] = static_cast<uint32_t>((region + off) >> 32);
      }
    }
    if (flavour == 22 && run < w.lanes) w.exec &= ~(uint64_t{1} << (run + r.next() % (w.lanes - run)));
  }
  if ((flavour == 23 || flavour == 24) && in.enc == gcn::Enc::Flat && !in.src.empty() && in.src[0].kind == OperandKind::Vgpr) {
    // Flavours 23 and 24: a global access whose lanes are a word apart however many words each moves, so that neighbouring lanes' words
    // overlap (a stencil's dwordx2 and dwordx3 loads): from a random word, so that the pairs are on an 8-byte boundary in some lanes and
    // not in others; 24 has the same address in a few neighbouring lanes (the one-read-per-address rule) and one lane off.
    if (in.has_saddr && in.saddr + 1 < kSgprs) w.sgpr[in.saddr] = static_cast<uint32_t>(region), w.sgpr[in.saddr + 1] = static_cast<uint32_t>(region >> 32);
    const uint64_t start = 4 * (r.next() % 64);
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      uint32_t at = lane;
      if (flavour == 24 && lane % 7 == 3) at = lane - 1;
      const uint64_t off = start + 4 * uint64_t{at};
      if (in.has_saddr) {
        w.vgpr[in.src[0].index][lane] = static_cast<uint32_t>(off);
      } else {
        w.vgpr[in.src[0].index][lane] = static_cast<uint32_t>(region + off);
        w.vgpr[in.src[0].index + 1][lane] = static_cast<uint32_t>((region + off) >> 32);
      }
    }
    if (flavour == 24) w.exec &= ~(uint64_t{1} << (r.next() % w.lanes));
  }
  if (flavour == 25 && in.enc == gcn::Enc::Flat && !in.src.empty() && in.src[0].kind == OperandKind::Vgpr) {
    // Flavour 25: a global access whose every lane is at one address (a uniform value read through vector registers), on any word.
    if (in.has_saddr && in.saddr + 1 < kSgprs) w.sgpr[in.saddr] = static_cast<uint32_t>(region), w.sgpr[in.saddr + 1] = static_cast<uint32_t>(region >> 32);
    const uint64_t off = 4 * (r.next() % 256);
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      if (in.has_saddr) {
        w.vgpr[in.src[0].index][lane] = static_cast<uint32_t>(off);
      } else {
        w.vgpr[in.src[0].index][lane] = static_cast<uint32_t>(region + off);
        w.vgpr[in.src[0].index + 1][lane] = static_cast<uint32_t>((region + off) >> 32);
      }
    }
  }
  if ((flavour == 34 || flavour == 35) && in.enc == gcn::Enc::Flat && !in.src.empty() && in.src[0].kind == OperandKind::Vgpr) {
    // Flavours 34 and 35: a global access whose lanes repeat addresses the way a kernel indexed by the thread's row and column does (the
    // wave is two rows of 32 columns). 34: the second half of the wave has the first half's addresses (a column gather); 35: groups of
    // 2, 3, 4, 8, 16, 32 or 64 neighbouring lanes with one address each (a row's broadcast), where a group may share the address of the
    // one before it. Both draw the addresses on a word or on 16 bytes, and switch one lane off one time in two (so the wave is not whole).
    if (in.has_saddr && in.saddr + 1 < kSgprs) w.sgpr[in.saddr] = static_cast<uint32_t>(region), w.sgpr[in.saddr + 1] = static_cast<uint32_t>(region >> 32);
    static constexpr uint32_t kGroup[] = {2, 3, 4, 8, 16, 32, 64};
    const uint32_t group = kGroup[r.next() % (sizeof kGroup / sizeof kGroup[0])];
    const uint64_t mask = r.next() % 2 ? 0x7FFCu : 0x7FF0u;
    uint64_t pool[kLanes];
    for (uint64_t& p : pool) p = r.next() & mask;
    if (r.next() % 4 == 0)
      for (uint32_t k = 1; k < kLanes; ++k)
        if (r.next() % 3 == 0) pool[k] = pool[k - 1];
    uint64_t at[kLanes];
    for (uint32_t lane = 0; lane < kLanes; ++lane) at[lane] = flavour == 34 ? pool[lane % 32] : pool[lane / group];
    // (One time in three, one lane other than the first of a half is somewhere else: a wave that has the shape except for one lane, which
    // the tests that look at a few lanes only must not take for it.)
    if (r.next() % 3 == 0) {
      const uint32_t lane = 1 + static_cast<uint32_t>(r.next() % 63);
      if (lane != 32) at[lane] = r.next() & mask;
    }
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const uint64_t off = at[lane];
      if (in.has_saddr) {
        w.vgpr[in.src[0].index][lane] = static_cast<uint32_t>(off);
      } else {
        w.vgpr[in.src[0].index][lane] = static_cast<uint32_t>(region + off);
        w.vgpr[in.src[0].index + 1][lane] = static_cast<uint32_t>((region + off) >> 32);
      }
    }
    if (r.next() % 2) w.exec &= ~(uint64_t{1} << (r.next() % w.lanes));
  }
  if ((flavour == 18 || flavour == 19) && in.enc == gcn::Enc::Ds && !in.src.empty() && in.src[0].kind == OperandKind::Vgpr) {
    // Flavours 18 and 19: an LDS access whose lanes' addresses are consecutive words (or, for the wide forms, consecutive groups of words)
    // from a random start, inside the LDS, so that the tier's whole-wave copy runs instead of the per-lane loop; 19 has one run of lanes on.
    if (flavour == 19) {   // (one run of lanes on, from a random lane: how a reduction's last steps leave EXEC)
      const unsigned first = static_cast<unsigned>(r.next() % w.lanes), cnt = 1 + static_cast<unsigned>(r.next() % (w.lanes - first));
      w.exec = ((cnt == 64 ? ~uint64_t{0} : (uint64_t{1} << cnt) - 1) << first) & all;
    }
    const uint32_t stride = in.fast.sub <= 1 ? 4u * std::max<uint32_t>(in.fast.words, 1) : 4u;
    const uint32_t start = static_cast<uint32_t>(r.next() & 0x7FFC);
    for (uint32_t lane = 0; lane < kLanes; ++lane) w.vgpr[in.src[0].index][lane] = start + stride * lane;
  }
  if (flavour >= 25 && flavour <= 31 && in.enc == gcn::Enc::Ds && !in.src.empty() && in.src[0].kind == OperandKind::Vgpr) {
    // Flavours 25 to 31 (LDS accesses only): the lane-address shapes of a tiled kernel's shared-memory accesses, with the lanes that are on drawn too.
    // 25 a stride of 2, 4, 6, 64, 128, 130 or 258 bytes a lane (the bank-conflict-heavy ones among them), all lanes on; 26 every lane the same
    // address, odd or even, a few lanes off; 27 neighbouring lanes share an address, odd (so a halfword store straddles its neighbour's), all on;
    // 28 scattered addresses in the LDS, any alignment, half the lanes off; 29 scattered, with one lane (or two) past the end of the LDS;
    // 30 and 31 scattered, with one lane on the last bytes of the LDS an access can have (30) or one byte past them (31).
    static const uint32_t kStrides[] = {2, 4, 6, 64, 128, 130, 258};
    const uint32_t start = static_cast<uint32_t>(r.next() % 0x4000);
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      uint32_t a;
      switch (flavour) {
        case 25: a = start + kStrides[seed % 7] * lane; break;
        case 26: a = start; break;
        case 27: a = (start | 1) + 2 * (lane / 2); break;
        default: a = static_cast<uint32_t>(r.next() % 0xFF00); break;   // (28 to 31)
      }
      w.vgpr[in.src[0].index][lane] = a;
    }
    if (flavour == 26) w.exec &= r.next() | r.next();
    if (flavour == 28) w.exec &= r.next();
    if (flavour == 30 || flavour == 31) {   // (one lane at the last bytes the 64 KiB LDS has, or one byte short of them; the offset is part of the address)
      // (the tier's own idea of the access: its size, and the offset it adds -- the byte and halfword forms' handlers keep the size in `words`)
      const uint32_t bytes = in.fast.sub >= 8 ? in.fast.words : in.fast.sub <= 1 ? 4u * std::max<uint32_t>(in.fast.words, 1) : 4u;
      const uint32_t offs = in.fast.run ? static_cast<uint32_t>(in.fast.off0) : static_cast<uint32_t>(in.offset);
      w.vgpr[in.src[0].index][r.next() % w.lanes] = 0x10000u - bytes + (flavour == 31 ? 1u : 0u) - offs;
    }
    if (flavour == 29) {
      w.vgpr[in.src[0].index][r.next() % w.lanes] = 0xFFFF0u + static_cast<uint32_t>(r.next() & 0xFFFF);   // (well past the 64 KiB)
      if (seed & 1) w.vgpr[in.src[0].index][r.next() % w.lanes] = 0xFFFFFFFEu;
    }
  }
  if ((flavour == 32 || flavour == 33) && in.enc == gcn::Enc::Ds && !in.src.empty() && in.src[0].kind == OperandKind::Vgpr) {
    // Flavours 32 and 33: an LDS access inside the LDS whose lanes' addresses are not a run of consecutive words. 32: scattered words, a few lanes sharing
    // an address (writes that overlap end as the lanes' order says), half the lanes off. 33: lanes 8 bytes apart from a random 8-aligned start (the two
    // 32-bit values of a ds_read2_b32 or the one value of a ds_read2_b64 a lane, with the second offset right after the first or far off), every lane on
    // or a run of them.
    if (flavour == 32) {
      w.exec = r.next() & all;
      for (uint32_t lane = 0; lane < kLanes; ++lane) w.vgpr[in.src[0].index][lane] = (static_cast<uint32_t>(r.next()) & 0x1FFC);
      for (uint32_t lane = 4; lane < kLanes; lane += 9) w.vgpr[in.src[0].index][lane] = w.vgpr[in.src[0].index][lane - 3];
      if (r.next() & 1) {   // (one lane at the end of the LDS: its access, the second one if there are two, ends at or just past the last byte)
        const uint32_t k = 4 * (1 + static_cast<uint32_t>(r.next() % 4)), lane = static_cast<uint32_t>(r.next() % w.lanes);
        w.vgpr[in.src[0].index][lane] = 0x10000u - k - static_cast<uint32_t>(r.next() & 1 ? in.fast.off1 : in.fast.off0);
        w.exec |= uint64_t{1} << lane;
      }
    } else {
      const unsigned first = static_cast<unsigned>(r.next() % w.lanes), cnt = 1 + static_cast<unsigned>(r.next() % (w.lanes - first));
      if (r.next() & 1) w.exec = ((cnt == 64 ? ~uint64_t{0} : (uint64_t{1} << cnt) - 1) << first) & all;
      const uint32_t start = static_cast<uint32_t>(r.next() & 0x7FF8);
      for (uint32_t lane = 0; lane < kLanes; ++lane) w.vgpr[in.src[0].index][lane] = start + 8u * lane;
    }
  }
  if (flavour == 12 || flavour == 13) w.loads_in_flight = 3 + static_cast<uint32_t>(r.next() & 7);   // (loads to wait for)
  w.pc = 0;
  Mix64 h;
  std::string error;
  bool ran = false;
  try {
    ran = m.step(w, g);
  } catch (const Error& e) {
    error = std::string(e.what()) + "|" + std::to_string(static_cast<int>(e.code()));
  } catch (const std::exception& e) {
    error = std::string("std:") + e.what();
  }
  if (std::getenv("VGPU_SAME_BITS_DUMP")) std::fprintf(stderr, "   ran=%d err=[%s] s0=%08x s2=%08x exec=%llx pc=%llx\n", ran, error.c_str(), w.sgpr[0], w.sgpr[2], (unsigned long long)w.exec, (unsigned long long)w.pc);
  if (const char* dv = std::getenv("VGPU_SAME_BITS_DUMP_V")) {
    const int r = std::atoi(dv);
    std::fprintf(stderr, "   v%d:", r);
    for (int l = 0; l < 64; ++l) std::fprintf(stderr, " %08x", w.vgpr[r][l]);
    std::fprintf(stderr, "\n");
  }
  if (error_out) *error_out = error;
  h.add(ran);
  h.add_bytes(error.data(), error.size());
  h.add(w.pc), h.add(w.exec), h.add(w.vcc), h.add(w.m0), h.add(w.scc), h.add(w.done), h.add(w.at_barrier);
  h.add(w.loads_in_flight), h.add(w.soft_yield), h.add(w.vgpr_msb), h.add(w.mode), h.add(w.gpr_idx);
  h.add_bytes(w.sgpr, sizeof w.sgpr);
  h.add_bytes(w.ttmp, sizeof w.ttmp);
  for (const auto& row : w.vgpr.r) h.add_bytes(row.data(), sizeof row);
  for (const auto& row : w.agpr) h.add_bytes(row.data(), sizeof row);
  h.add_bytes(g.lds.data(), g.lds.size());
  h.add_bytes(g.scratch.data(), g.scratch.size());
  {
    std::vector<uint8_t> bytes(1 << 16);
    mem.read(region, bytes.data(), bytes.size());
    h.add_bytes(bytes.data(), bytes.size());
  }
  const InstructionCounts& c = m.stats.counts;
  h.add(m.stats.instructions), h.add(m.stats.barriers);
  h.add(c.valu), h.add(c.mfma), h.add(c.salu), h.add(c.smem), h.add(c.vmem), h.add(c.flat), h.add(c.lds), h.add(c.branch);
  h.add(c.sendmsg), h.add(c.flat_read), h.add(c.flat_write), h.add(c.flat_atomic), h.add(c.vmem_rd), h.add(c.vmem_wr);
  for (uint64_t v : c.mix) h.add(v);
  for (uint64_t v : c.mops) h.add(v);
  return h.h;
}


// ---- a program's digest (amd_exec.hpp) --------------------------------------------------------------------------------

uint64_t digest_program(const std::vector<gcn::Inst>& program, gcn::Target target, uint64_t seed, uint32_t flavour, uint32_t waves,
                        uint64_t slice, ProgramRun* run, uint32_t wave_state) {
  static constexpr uint32_t kMach[] = {0x4c, 0x3f, 0x4f, 0x41, 0x48, 0x36, 0x49};   // by gcn::Target's order
  CodeObject co;
  co.mach = kMach[static_cast<int>(target)];
  uint64_t bytes_of_code = 0;
  for (const gcn::Inst& in : program) bytes_of_code += in.size;
  co.text.assign(bytes_of_code + 16, 0);
  Kernel k;
  k.name = "probe";
  k.wave32 = gcn::is_rdna(target);
  Dispatch d;
  d.object = &co;
  d.kernel = &k;
  MemoryManager mem(4ull << 20);
  const uint64_t region = mem.alloc(1 << 16);
  DecodeCache cache(bytes_of_code + 16);
  {
    uint64_t at = 0;
    for (const gcn::Inst& in : program) {
      cache.get(at / 4, [&] {
        gcn::Inst placed = in;
        placed.pc = at;
        return placed;
      });
      at += in.size;
    }
  }
  d.decoded = &cache;
  Machine m(d, mem, cache);
  Rng r{seed * 0x2545F4914F6CDD1Dull + flavour};
  Group g;
  g.lds.assign(1 << 16, 0);
  g.scratch_per_lane = 256;
  g.scratch.assign(size_t{256} * kLanes * waves, 0);
  for (uint8_t& b : g.scratch) b = static_cast<uint8_t>(draw(r, 0));
  k.private_segment = 256;
  g.waves.resize(waves);
  for (uint8_t& b : g.lds) b = static_cast<uint8_t>(draw(r, 0));
  {
    std::vector<uint8_t> bytes(1 << 16);
    for (uint8_t& b : bytes) b = static_cast<uint8_t>(draw(r, 0));
    mem.write(region, bytes.data(), bytes.size());
  }
  uint32_t first_lane = 0;
  for (Wave& w : g.waves) {
    w.lanes = k.wave32 ? 32 : kLanes;
    w.mode = k.mode;
    w.first_lane = first_lane;
    first_lane += w.lanes;
    w.vgpr.grow(288);
    w.agpr.resize(288);
    for (uint32_t& s : w.sgpr) s = draw(r, flavour);
    for (uint32_t& s : w.ttmp) s = draw(r, flavour);
    for (auto& row : w.vgpr.r)
      for (uint32_t& v : row) v = draw(r, flavour);
    for (auto& row : w.agpr)
      for (uint32_t& v : row) v = draw(r, flavour);
    const uint64_t all = w.lanes == 64 ? ~uint64_t{0} : (uint64_t{1} << w.lanes) - 1;
    w.exec = (flavour == 3 || flavour == 11 || flavour == 13 || flavour == 37 ? r.next() : ~uint64_t{0}) & all;
    w.vcc = r.next() & all;
    w.m0 = draw(r, flavour);
    w.scc = r.next() & 1;
    if (flavour == 12 || flavour == 13) w.loads_in_flight = 3 + static_cast<uint32_t>(r.next() & 7);   // (loads to wait for)
    // The states the tier leaves to the interpreter (tier_step's first line), for a test that wants one from the first instruction on.
    if (wave_state & kProgramVskip) w.vskip = true;
    if (wave_state & kProgramGprIdx) w.gpr_idx = 0xF, w.gpr_idx_en = true, w.m0 = 1 + (w.m0 & 3);   // (every operand one to four registers further on)
    if (wave_state & kProgramRoundToZero) w.mode = (w.mode & ~0xFu) | 0xF;   // (single and double precision both round toward zero)
    // Every flat or global access of the program finds its address register (and scalar base) on the memory region, a lane 16 bytes after the
    // one before it, and every scalar load its base there, as long as no instruction before it writes them.
    if (wave_state & kProgramAddresses)
      for (const gcn::Inst& in : program) {
        if (in.enc == gcn::Enc::Smem && !in.src.empty() && in.src[0].kind == OperandKind::Sgpr && in.src[0].index + 1 < kSgprs)   // (a scalar load's base)
          w.sgpr[in.src[0].index] = static_cast<uint32_t>(region), w.sgpr[in.src[0].index + 1] = static_cast<uint32_t>(region >> 32);
        if (in.enc != gcn::Enc::Flat || in.src.empty() || in.src[0].kind != OperandKind::Vgpr || in.src[0].index + 1 >= 256) continue;
        if (in.has_saddr && in.saddr + 1 < kSgprs) w.sgpr[in.saddr] = static_cast<uint32_t>(region), w.sgpr[in.saddr + 1] = static_cast<uint32_t>(region >> 32);
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
          const uint64_t at = (in.has_saddr ? 0 : region) + uint64_t{lane} * 16 + 256 * (w.first_lane / kLanes);
          w.vgpr[in.src[0].index][lane] = static_cast<uint32_t>(at);
          if (!in.has_saddr) w.vgpr[in.src[0].index + 1][lane] = static_cast<uint32_t>(at >> 32);
        }
      }
    w.pc = 0;
  }
  Mix64 h;
  std::string error;
  uint64_t rounds = 0;
  bool ended = false;
  try {
    for (; rounds < 200 && !ended; ++rounds) {   // (a program that loops ends here)
      ended = run_round_live(m, g, slice);
      // Where the round left each wave and how many steps its turn counted (the next round starts the count again).
      for (const Wave& w : g.waves) h.add(w.round_steps), h.add(w.pc), h.add(w.done), h.add(w.at_barrier), h.add(w.round_stopped);
    }
  } catch (const Error& e) {
    error = std::string(e.what()) + "|" + std::to_string(static_cast<int>(e.code()));
  } catch (const std::exception& e) {
    error = std::string("std:") + e.what();
  }
  if (run)
    run->error = error, run->instructions = m.stats.instructions, run->in_blocks = m.block_instructions, run->machine_in_blocks = m.block_machine, run->bound_in_blocks = m.block_bound,
    run->ended = ended;
  h.add(ended), h.add(rounds);
  h.add_bytes(error.data(), error.size());
  for (const Wave& w : g.waves) {
    h.add(w.pc), h.add(w.exec), h.add(w.vcc), h.add(w.m0), h.add(w.scc), h.add(w.done), h.add(w.at_barrier);
    h.add(w.loads_in_flight), h.add(w.soft_yield), h.add(w.vgpr_msb), h.add(w.mode), h.add(w.gpr_idx), h.add(w.round_steps);
    h.add(w.round_stopped), h.add(w.store_gate), h.add(w.vskip);
    h.add_bytes(w.sgpr, sizeof w.sgpr);
    h.add_bytes(w.ttmp, sizeof w.ttmp);
    for (const auto& row : w.vgpr.r) h.add_bytes(row.data(), sizeof row);
    for (const auto& row : w.agpr) h.add_bytes(row.data(), sizeof row);
  }
  h.add_bytes(g.lds.data(), g.lds.size());
  h.add_bytes(g.scratch.data(), g.scratch.size());
  {
    std::vector<uint8_t> bytes(1 << 16);
    mem.read(region, bytes.data(), bytes.size());
    h.add_bytes(bytes.data(), bytes.size());
  }
  const InstructionCounts& c = m.stats.counts;
  h.add(m.stats.instructions), h.add(m.stats.barriers);
  h.add(c.valu), h.add(c.mfma), h.add(c.salu), h.add(c.smem), h.add(c.vmem), h.add(c.flat), h.add(c.lds), h.add(c.branch);
  h.add(c.sendmsg), h.add(c.flat_read), h.add(c.flat_write), h.add(c.flat_atomic), h.add(c.vmem_rd), h.add(c.vmem_wr);
  for (uint64_t v : c.mix) h.add(v);
  for (uint64_t v : c.mops) h.add(v);
  return h.h;
}

// ---- the timing probe (amd_exec.hpp) ----------------------------------------------------------------------------------

double time_instruction(const gcn::Inst& in, gcn::Target target, uint64_t seed, uint32_t flavour, uint32_t iterations) {
  static constexpr uint32_t kMach[] = {0x4c, 0x3f, 0x4f, 0x41, 0x48, 0x36, 0x49};   // by gcn::Target's order
  CodeObject co;
  co.mach = kMach[static_cast<int>(target)];
  co.text.assign(16, 0);
  Kernel k;
  k.name = "probe";
  k.wave32 = gcn::is_rdna(target);
  Dispatch d;
  d.object = &co;
  d.kernel = &k;
  MemoryManager mem(4ull << 20);
  mem.alloc(1 << 16);
  DecodeCache cache(16);
  cache.get(0, [&] { return in; });
  d.decoded = &cache;
  Machine m(d, mem, cache);
  Rng r{seed * 0x2545F4914F6CDD1Dull + flavour};
  Group g;
  g.lds.assign(1 << 16, 0);
  g.waves.resize(1);
  Wave& w = g.waves[0];
  w.lanes = k.wave32 ? 32 : kLanes;
  w.mode = k.mode;
  w.vgpr.grow(288);
  w.agpr.resize(288);
  for (uint32_t& s : w.sgpr) s = draw(r, flavour);
  for (auto& row : w.vgpr.r)
    for (uint32_t& v : row) v = draw(r, flavour);
  for (auto& row : w.agpr)
    for (uint32_t& v : row) v = draw(r, flavour);
  w.exec = w.lanes == 64 ? ~uint64_t{0} : (uint64_t{1} << w.lanes) - 1;
  if ((flavour == 18 || flavour == 27) && in.enc == gcn::Enc::Ds && !in.src.empty() && in.src[0].kind == OperandKind::Vgpr) {
    // (An LDS access inside the LDS, as the digest's flavours 18 and 27 aim it: the lanes' words consecutive, or 8 bytes apart.)
    const uint32_t stride = flavour == 27 ? 8u : in.fast.sub <= 1 ? 4u * std::max<uint32_t>(in.fast.words, 1) : 4u;
    for (uint32_t lane = 0; lane < kLanes; ++lane) w.vgpr[in.src[0].index][lane] = 256 + stride * lane;
  }
  w.pc = 0;
  m.step(w, g);   // (throws what the instruction throws)
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < iterations; ++i) {
    w.pc = 0;
    m.step(w, g);
  }
  return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / iterations;
}

// The same for memory instructions, with registers aimed at memory: the address registers of the instruction hold
// addresses (or offsets, or a buffer resource) that point into three allocations in the ways `mode` says -- aligned,
// misaligned, on the end of an allocation, past it, wild, in the shared or the private aperture, runs of consecutive
// lanes, the same address in every lane, a buffer whose resource is invalid, swizzled or too small -- and the digest
// holds the three allocations too.
uint64_t digest_memory_instruction(const gcn::Inst& in, gcn::Target target, uint64_t seed, uint32_t mode) {
  static constexpr uint32_t kMach[] = {0x4c, 0x3f, 0x4f, 0x41, 0x48, 0x36, 0x49};   // by gcn::Target's order
  CodeObject co;
  co.mach = kMach[static_cast<int>(target)];
  co.text.assign(16, 0);
  Kernel k;
  k.name = "probe";
  k.wave32 = gcn::is_rdna(target);
  Dispatch d;
  d.object = &co;
  d.kernel = &k;
  MemoryManager mem(16ull << 20);
  const uint64_t sizes[3] = {1 << 16, 4100, 8192};
  uint64_t base[3];
  for (int i = 0; i < 3; ++i) base[i] = mem.alloc(sizes[i]);
  DecodeCache cache(16);
  cache.get(0, [&] { return in; });
  d.decoded = &cache;
  Machine m(d, mem, cache);
  Rng r{seed * 0x2545F4914F6CDD1Dull + mode * 0x9E3779B97F4A7C15ull + 7};
  Group g;
  g.lds.assign(mode % 5 == 4 ? (1 << 12) : (1 << 16), 0);   // (some with less LDS than the addresses reach)
  g.scratch_per_lane = 256;
  g.scratch.assign(size_t{256} * kLanes, 0);
  for (uint8_t& b : g.scratch) b = static_cast<uint8_t>(draw(r, 0));
  k.private_segment = 256;
  g.waves.resize(1);
  Wave& w = g.waves[0];
  w.lanes = k.wave32 ? 32 : kLanes;
  w.mode = k.mode;
  w.vgpr.grow(288);
  w.agpr.resize(288);
  for (uint8_t& b : g.lds) b = static_cast<uint8_t>(draw(r, 0));
  for (int i = 0; i < 3; ++i) {
    std::vector<uint8_t> bytes(sizes[i]);
    for (uint8_t& b : bytes) b = static_cast<uint8_t>(draw(r, 0));
    mem.write(base[i], bytes.data(), bytes.size());
  }
  for (uint32_t& s : w.sgpr) s = draw(r, 0);
  for (uint32_t& s : w.ttmp) s = draw(r, 0);
  for (auto& row : w.vgpr.r)
    for (uint32_t& v : row) v = draw(r, 0);
  for (auto& row : w.agpr)
    for (uint32_t& v : row) v = draw(r, 0);
  const uint64_t all = w.lanes == 64 ? ~uint64_t{0} : (uint64_t{1} << w.lanes) - 1;
  w.exec = ((mode % 3 == 2) ? r.next() : ~uint64_t{0}) & all;
  w.vcc = r.next() & all;
  w.m0 = static_cast<uint32_t>(r.next() % 0x6000);
  w.scc = r.next() & 1;
  w.pc = 0;
  // Where lane `lane` of this access points (an address; also used as an offset from a base).
  const uint64_t run_base = base[0] + 16 * (r.next() % 256);
  const uint64_t run_stride = (uint64_t{4} << (r.next() % 3));
  const uint64_t same = base[0] + 4 * (r.next() % 0x3000);
  const auto address = [&](uint32_t lane) -> uint64_t {
    uint32_t kind = mode % 12;
    if (kind == 3) kind = 100 + static_cast<uint32_t>(r.next() % 8);
    switch (kind) {
      case 0: return base[0] + 4 * (r.next() % 0x3000);
      case 1: return base[0] + r.next() % 0xF000;
      case 2: return base[1] + 4100 - 1 - r.next() % 24;
      case 4: return run_base + lane * run_stride;
      case 5: return same;
      case 6: return run_base + (63 - lane) * 4;
      case 7: return (r.next() & 1) ? base[2] + 8192 + r.next() % 64 : 0xDEAD0000ull + (r.next() & 0xFFFFF);
      case 8: return kSharedBase + r.next() % 0x11000;
      case 9:
        if (target == gcn::Target::Gfx1250 && (r.next() & 1)) return (uint64_t{1} << 58) | (r.next() % 32) << 52 | (r.next() % 80) * 4;
        return kPrivateBase + (r.next() % 80) * 4;
      case 10: return base[0] + lane * 68;
      case 11: return base[0] + 16 * (r.next() % 0xFF0);
      case 100: return base[0] + 4 * (r.next() % 0x3000);
      case 101: return base[0] + r.next() % 0xF000;
      case 102: return base[1] + 4100 - 1 - r.next() % 24;
      case 103: return base[2] + 8192 + r.next() % 64;
      case 104: return r.next();
      case 105: return kSharedBase + r.next() % 0x11000;
      case 106:
        if (target == gcn::Target::Gfx1250 && (r.next() & 1)) return (uint64_t{1} << 58) | (r.next() % 32) << 52 | (r.next() % 80) * 4;
        return kPrivateBase + (r.next() % 80) * 4;
      default: return base[2] + 8 * (r.next() % 1000);
    }
  };
  const auto set_pair = [&](uint32_t reg, uint64_t v) {
    if (reg + 1 < kSgprs) w.sgpr[reg] = static_cast<uint32_t>(v), w.sgpr[reg + 1] = static_cast<uint32_t>(v >> 32);
  };
  const uint32_t scalar_pick = static_cast<uint32_t>(r.next() % 7);
  static constexpr uint32_t kSmall[7] = {0, 4, 64, 256, 4096, 0x7FF0, 0xFFFFFFF8u};
  switch (in.enc) {
    case gcn::Enc::Flat:
      if (!in.src.empty() && in.src[0].kind == OperandKind::Vgpr) {
        const uint32_t a = in.src[0].index;
        if (in.segment == Inst::Segment::Scratch) {
          for (uint32_t lane = 0; lane < kLanes; ++lane) w.vgpr[a][lane] = static_cast<uint32_t>(r.next() % (mode % 4 == 3 ? 400 : 240)) & ~3u;
          if (in.has_saddr && in.saddr < kSgprs) w.sgpr[in.saddr] = kSmall[scalar_pick] & 0xFF;
        } else if (in.has_saddr && in.saddr + 1 < kSgprs) {
          const uint64_t b = base[0];   // (the allocations lie above it, so the offsets are not negative)
          set_pair(in.saddr, b);
          for (uint32_t lane = 0; lane < kLanes; ++lane) w.vgpr[a][lane] = static_cast<uint32_t>(address(lane) - b);
        } else {
          for (uint32_t lane = 0; lane < kLanes; ++lane) {
            const uint64_t v = address(lane);
            w.vgpr[a][lane] = static_cast<uint32_t>(v);
            w.vgpr[a + 1][lane] = static_cast<uint32_t>(v >> 32);
          }
        }
      }
      break;
    case gcn::Enc::Ds:
      if (!in.src.empty() && in.src[0].kind == OperandKind::Vgpr) {
        const uint32_t a = in.src[0].index;
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
          uint32_t v;
          switch (r.next() % 6) {
            case 0: v = static_cast<uint32_t>(r.next() % 0x3F00) & ~3u; break;
            case 1: v = static_cast<uint32_t>(r.next() % 0xF000); break;
            case 2: v = 0xFFF0 + static_cast<uint32_t>(r.next() % 32); break;
            case 3: v = 0x10000 + static_cast<uint32_t>(r.next() % 0x2000); break;
            case 4: v = static_cast<uint32_t>(-8 - 4 * static_cast<int32_t>(r.next() % 4)); break;
            default: v = (mode % 2 ? lane : 0) * 4 + static_cast<uint32_t>(r.next() % 4) * 64; break;
          }
          w.vgpr[a][lane] = v;
        }
      }
      break;
    case gcn::Enc::Mubuf:
    case gcn::Enc::Mtbuf: {
      const bool reads_data = in.dst.empty();
      const size_t ri = reads_data ? 2 : 1;
      if (in.src.size() <= ri + 1 || in.src[ri].kind != OperandKind::Sgpr || in.src[ri].index + 3 >= kSgprs) break;
      const uint32_t rs = in.src[ri].index;
      const bool rdna = gcn::is_rdna(in.arch);
      static constexpr uint32_t kD3[] = {0x00027000u, 0x00020000u, 0x31014000u, 0x00000000u, 0x00A27000u, 0x31004000u, 0x20014000u,
                                         0x10014000u, 0x00014000u, 0x00027000u};
      static constexpr uint32_t kStride[] = {0, 0, 4, 16, 3, 0x3FFF};
      static constexpr uint32_t kRecords[] = {4096, 65536, 65500, 100, 0, 0xFFFFFFFFu, 4100, 8192, 12};
      const uint64_t b = base[mode % 3 == 1 ? 1 : 0];
      uint32_t d1 = static_cast<uint32_t>(b >> 32) & 0xFFFF;
      d1 |= kStride[r.next() % 6] << 16;
      if (r.next() % 9 == 0) d1 |= 1u << (rdna ? 30 : 31);
      uint32_t d3 = rdna ? 0x31014000u : 0x00027000u;
      if (r.next() % 3 == 0) d3 = kD3[r.next() % 10];
      uint32_t d0 = static_cast<uint32_t>(b);
      if (mode == 5 && r.next() % 2) d0 = static_cast<uint32_t>(kScratchResourceBase), d1 = static_cast<uint32_t>(kScratchResourceBase >> 32) | 1u << 31;
      w.sgpr[rs] = d0, w.sgpr[rs + 1] = d1, w.sgpr[rs + 2] = kRecords[r.next() % 9], w.sgpr[rs + 3] = d3;
      const Operand& va = in.src[reads_data ? 1 : 0];
      if (va.kind == OperandKind::Vgpr) {
        const uint32_t regs = (in.idxen ? 1u : 0u) + (in.offen ? 1u : 0u);
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
          uint32_t off = static_cast<uint32_t>(address(lane) - b);
          if (regs == 2) w.vgpr[va.index][lane] = static_cast<uint32_t>(r.next() % 8), w.vgpr[va.index + 1][lane] = off;
          else if (in.idxen) w.vgpr[va.index][lane] = static_cast<uint32_t>(r.next() % 80);
          else w.vgpr[va.index][lane] = off;
        }
      }
      const Operand& so = in.src[reads_data ? 3 : 2];
      if (so.kind == OperandKind::Sgpr && so.index < kSgprs) w.sgpr[so.index] = kSmall[scalar_pick] & 0xFFF;
      break;
    }
    case gcn::Enc::Smem:
      if (!in.src.empty() && in.src[0].kind == OperandKind::Sgpr && in.src[0].index + 3 < kSgprs) {
        const uint32_t rs = in.src[0].index;
        if (in.src[0].width >= 4 || in.name.rfind("s_buffer", 0) == 0) {
          static constexpr uint32_t kRecords[] = {4096, 65536, 100, 0, 4100, 12, 8192};
          set_pair(rs, address(0) & ~uint64_t{3});
          w.sgpr[rs + 1] &= 0xFFFF;
          w.sgpr[rs + 2] = kRecords[r.next() % 7];
        } else {
          set_pair(rs, address(0) & ~uint64_t{(mode % 2) ? 0u : 3u});
        }
      }
      break;
    default: break;
  }
  Mix64 h;
  std::string error;
  bool ran = false;
  try {
    ran = m.step(w, g);
  } catch (const Error& e) {
    error = std::string(e.what()) + "|" + std::to_string(static_cast<int>(e.code()));
  } catch (const std::exception& e) {
    error = std::string("std:") + e.what();
  }
  if (std::getenv("VGPU_MEM_SAME_BITS_DUMP")) std::fprintf(stderr, "   mode %u: ran=%d exec=%llx err=[%s]\n", mode, ran, (unsigned long long)w.exec, error.c_str());
  h.add(ran);
  h.add_bytes(error.data(), error.size());
  h.add(w.pc), h.add(w.exec), h.add(w.vcc), h.add(w.m0), h.add(w.scc), h.add(w.done), h.add(w.at_barrier);
  h.add(w.loads_in_flight), h.add(w.soft_yield);
  h.add_bytes(w.sgpr, sizeof w.sgpr);
  for (const auto& row : w.vgpr.r) h.add_bytes(row.data(), sizeof row);
  h.add_bytes(g.lds.data(), g.lds.size());
  h.add_bytes(g.scratch.data(), g.scratch.size());
  for (int i = 0; i < 3; ++i) {
    std::vector<uint8_t> bytes(sizes[i]);
    mem.read(base[i], bytes.data(), bytes.size());
    h.add_bytes(bytes.data(), bytes.size());
  }
  const InstructionCounts& c = m.stats.counts;
  h.add(m.stats.instructions), h.add(m.stats.barriers);
  h.add(c.valu), h.add(c.mfma), h.add(c.salu), h.add(c.smem), h.add(c.vmem), h.add(c.flat), h.add(c.lds), h.add(c.branch);
  h.add(c.sendmsg), h.add(c.flat_read), h.add(c.flat_write), h.add(c.flat_atomic), h.add(c.vmem_rd), h.add(c.vmem_wr);
  return h.h;
}

}  // namespace vgpu::amd
