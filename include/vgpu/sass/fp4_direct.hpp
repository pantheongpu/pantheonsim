// Enterprise turbo (round 17, patch 0030, docs/ergo-fp4mt.md): a launch of the MXFP4 dequantise-and-multiply decode kernel runs on the host.
//
// The kernel (bench_fp4.cu's `mxfp4_gemv`, which scripts/r16/ergo_real.cu uses for the routed experts of an Ergo layer) is hand-written code, not a
// library call, so nothing names it. It is found like this, and a launch is taken off the simulator only when all three hold:
//
//  1. The launch has the kernel's shape: six parameters (four pointers and two 32-bit integers: W, S, x, y, N, K), a one-dimensional grid
//     and block, whole warps, K a positive multiple of 32, no cluster, no dynamic shared memory.
//  2. The code passes a screen, done once per code (the key is a 128-bit hash of the kernel's code bytes, taken at every launch, so a module
//     loaded at the address of an unloaded one cannot inherit an answer): nothing but the instructions such a kernel is made of -- loads,
//     integer arithmetic, the E2M1 unpack, half-to-float widening, FFMA, FADD, five SHFL, one store -- and no call, no shared or local
//     memory, no atomic, no float comparison or conversion to integer (so no branch can depend on a computed value).
//  3. The simulator has run a launch of this code with this shape (N, K, grid, block, the low bits of the four addresses) and the host
//     function gave the same bits for every output row, the launch having made exactly one 4-byte store per row. Until then a launch runs in
//     the simulator as before and is checked afterwards ("learning"); one difference and the code is never looked at again.
//
// After that a launch with the same key reads W and S where they lie in device memory (MemoryManager::view_run, patch 0024), computes the rows
// with include/vgpu/simd/turbo_fp4_gemv.hpp on the host's threads and stores them as the kernel's own stores (MemoryManager::store_run). It
// returns the LaunchStats the simulator's run of the same key returned: the kernel's control flow depends on the shape alone, and its sector
// counts on the shape and the low address bits, which are in the key, so the counters are the ones the launch would have had.
// VGPU_TURBO_FP4_CHECK=all keeps every launch in the simulator and checks each one (bits and counters) -- the proof mode of scripts/r17.
//
// The launch stays in the simulator whenever something could tell the two apart: a NaN in the result (a card's NaN bit pattern is the
// simulator's business), an operand that is not plain device memory or overlaps the output, fault injection, tracing, the race detector, the
// result cache, VGPU_FASTPATH=0, VGPU_EXACT_THREADS, a part of a launch (host-GPU sampling).
//
// Switches (debugging, measurements): VGPU_TURBO_FP4_DIRECT=0 turns it off; VGPU_TURBO_FP4_CHECK=<n> asks for n checked launches of a key
// (default 1) or `all`; VGPU_TURBO_FP4_TRACE=1 prints one line of counts on stderr at exit.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/exec/launch_env.hpp"
#include "vgpu/host_cpus.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/profile.hpp"
#include "vgpu/sass/exec.hpp"
#include "vgpu/sass/sass.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_fp4_gemv.hpp"

namespace vgpu::sass::fp4_direct {

struct Counts {
  std::atomic<uint64_t> direct{0};         // launches run on the host
  std::atomic<uint64_t> checked{0};        // launches run in the simulator and found equal
  std::atomic<uint64_t> mismatched{0};     // ... and found different (the code is then rejected)
  std::atomic<uint64_t> counters_differ{0};   // a checked launch whose LaunchStats differ from the first of its key (never seen; the proof asks)
  std::atomic<uint64_t> unproven{0};       // a checked launch that proved nothing (a NaN in the result, or the output already held it)
  std::atomic<uint64_t> nan_fallback{0};   // a trusted key whose result had a NaN: run in the simulator
  std::atomic<uint64_t> declined{0};       // candidate launches left to the simulator for an operand or a setting
  std::atomic<uint64_t> screened_out{0};   // codes with the parameter shape that failed the screen
  std::atomic<uint64_t> direct_ns{0};      // time in the host path
};
inline Counts& counts() {
  static Counts c;
  return c;
}

namespace detail {

struct Settings {
  bool on = false, trace = false, all = false;
  uint64_t checks = 1;
};
inline const Settings& settings() {
  static const Settings s = [] {
    Settings v;
    const char* d = std::getenv("VGPU_TURBO_FP4_DIRECT");
    const char* memo = std::getenv("VGPU_MEMO");
    v.on = vgpu::simd::turbo::cpu_turbo_enabled() && !(d && d[0] == '0') && !(memo && *memo && memo[0] != '0');
    if (const char* c = std::getenv("VGPU_TURBO_FP4_CHECK"); c && *c) {
      if (!std::strcmp(c, "all")) v.all = true;
      else v.checks = std::max<long long>(1, std::atoll(c));
    }
    const char* t = std::getenv("VGPU_TURBO_FP4_TRACE");
    v.trace = t && t[0] == '1';
    if (v.trace)
      std::atexit([] {
        const Counts& c = counts();
        std::fprintf(stderr,
                     "vgpu turbo fp4: direct=%llu checked=%llu mismatched=%llu counters_differ=%llu unproven=%llu nan_fallback=%llu declined=%llu "
                     "screened_out=%llu direct_s=%.6f\n",
                     (unsigned long long)c.direct.load(), (unsigned long long)c.checked.load(), (unsigned long long)c.mismatched.load(),
                     (unsigned long long)c.counters_differ.load(), (unsigned long long)c.unproven.load(), (unsigned long long)c.nan_fallback.load(),
                     (unsigned long long)c.declined.load(), (unsigned long long)c.screened_out.load(), double(c.direct_ns.load()) * 1e-9);
      });
    return v;
  }();
  return s;
}

using Hash = std::array<uint64_t, 2>;
// Two 64-bit multiply-and-fold sums over the code bytes, 8 at a time, with different odd multipliers: a few hundred words for this kernel.
inline Hash hash_code(const uint8_t* p, size_t n) {
  uint64_t a = 0x9e3779b97f4a7c15ull ^ n, b = 0xc2b2ae3d27d4eb4full + n;
  const auto mix = [](uint64_t h, uint64_t v, uint64_t m) {
    h = (h ^ v) * m;
    return h ^ (h >> 29);
  };
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t v;
    std::memcpy(&v, p + i, 8);
    a = mix(a, v, 0xff51afd7ed558ccdull);
    b = mix(b, v ^ (v >> 31), 0xc4ceb9fe1a85ec53ull);
  }
  uint64_t v = 0;
  if (i < n) std::memcpy(&v, p + i, n - i);
  a = mix(a, v, 0xff51afd7ed558ccdull);
  b = mix(b, v + 1, 0xc4ceb9fe1a85ec53ull);
  return {a, b};
}

// The screen of rule 2: true when the code is made of nothing but what the decode kernel is made of.
inline bool screen(const Code& code) {
  unsigned unpack = 0, ffma = 0, fadd = 0, shfl = 0, stg = 0, ldg = 0, hadd = 0, hfma = 0;
  for (size_t i = 0; i < code.count; ++i) {
    const Instr& ins = code.instr(i);
    switch (ins.op) {
      case Op::F2FP:
        if (!(ins.f[5] == 4 && ins.f[4] == 14) || ins.f[2]) return false;   // the E2M1 UNPACK_B form only, and not its .RELU
        ++unpack;
        break;
      case Op::FFMA: ++ffma; break;
      case Op::FADD: ++fadd; break;
      case Op::SHFL: ++shfl; break;
      case Op::STG: ++stg; break;
      case Op::LDG: ++ldg; break;
      case Op::HADD2: ++hadd; break;
      case Op::HFMA2: ++hfma; break;   // (ptxas makes a zero with it)
      case Op::LDC: case Op::ULDC: case Op::S2R: case Op::S2UR: case Op::MOV: case Op::UMOV:
      case Op::SHF: case Op::USHF: case Op::LOP3: case Op::ULOP3: case Op::IMAD: case Op::UIMAD: case Op::IADD3: case Op::UIADD3:
      case Op::IADD: case Op::VIADD: case Op::LEA: case Op::ULEA: case Op::ISETP: case Op::UISETP:
      case Op::BRA: case Op::BSSY: case Op::BSYNC: case Op::EXIT: case Op::NOP:
        break;
      default:
        return false;
    }
  }
  return unpack >= 1 && ffma >= 2 * unpack + 1 && hadd >= 2 * unpack && fadd == 5 && shfl == 5 && stg == 1 && ldg >= 3 && hfma <= 1;
}

struct Key {
  Hash code;
  uint32_t n, k, grid, block;
  uint32_t low;   // the low six bits of the four addresses
  bool operator<(const Key& o) const {
    if (code != o.code) return code < o.code;
    if (n != o.n) return n < o.n;
    if (k != o.k) return k < o.k;
    if (grid != o.grid) return grid < o.grid;
    if (block != o.block) return block < o.block;
    return low < o.low;
  }
};
struct Entry {
  uint64_t passes = 0;
  bool have_stats = false;
  exec::LaunchStats stats;
};
struct Table {
  std::mutex mu;
  std::map<Hash, bool> screened;   // code -> passed the screen and has not been rejected since
  std::map<Key, Entry> keys;
};
inline Table& table() {
  static Table* t = new Table;   // (never destroyed: a launch on another thread may be in it at exit)
  return *t;
}

inline bool same_stats(const exec::LaunchStats& a, const exec::LaunchStats& b) {
  return !std::memcmp(&a, &b, exec::kCounterWords * sizeof(uint64_t)) && a.inst_by_opcode == b.inst_by_opcode;
}

inline bool overlap(uint64_t a, uint64_t alen, uint64_t b, uint64_t blen) { return a < b + blen && b < a + alen; }

}  // namespace detail

class Attempt {
 public:
  Attempt(const Module& m, const CubinKernel& k, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
          const DeviceProfile& profile)
      : mem_(mem) {
    const detail::Settings& set = detail::settings();
    if (!set.on) return;
    // Rule 1, cheapest first: nearly every kernel leaves here.
    if (args.size() != 6 || args[0].size() != 8 || args[1].size() != 8 || args[2].size() != 8 || args[3].size() != 8 || args[4].size() != 4 ||
        args[5].size() != 4)
      return;
    if (cfg.grid[1] != 1 || cfg.grid[2] != 1 || cfg.block[1] != 1 || cfg.block[2] != 1 || (cfg.block[0] & 31) || !cfg.block[0] || !cfg.grid[0] ||
        cfg.shared_bytes || cfg.cooperative || cfg.part || cfg.cluster != std::array<uint32_t, 3>{0, 0, 0} || k.explicit_cluster ||
        (cfg.warp_size && cfg.warp_size != 32) || k.shared_bytes > 1024)
      return;
    int32_t n, kk;
    std::memcpy(&w_, args[0].data(), 8);
    std::memcpy(&s_, args[1].data(), 8);
    std::memcpy(&x_, args[2].data(), 8);
    std::memcpy(&y_, args[3].data(), 8);
    std::memcpy(&n, args[4].data(), 4);
    std::memcpy(&kk, args[5].data(), 4);
    if (n <= 0 || kk < 32 || (kk & 31)) return;
    const auto ci = m.code_index.find(k.text_section);
    if (ci == m.code_index.end()) return;
    const Code& code = m.code[ci->second];
    if (!code.bytes || code.count == 0 || code.bytes->size() < code.count * 16) return;
    exec::LaunchEnv own;
    const exec::LaunchEnv& env = exec::launch_env_of(cfg.env, own);
    const auto is_set = [](const char* v) { return v && *v && !(v[0] == '0' && !v[1]); };
    if ((env.fastpath && env.fastpath[0] == '0') || is_set(env.sass_trace) || is_set(env.tier_stats) || is_set(env.trace) || is_set(env.race) ||
        is_set(env.exact_threads) || is_set(env.strict) || is_set(env.scheduler) || is_set(env.fail_launch) || is_set(env.fail_memcpy) ||
        is_set(env.fail_alloc))
      return;
    key_.code = detail::hash_code(code.bytes->data(), code.count * 16);
    key_.n = uint32_t(n);
    key_.k = uint32_t(kk);
    key_.grid = cfg.grid[0];
    key_.block = cfg.block[0];
    key_.low = uint32_t(w_ & 63) | uint32_t(s_ & 63) << 6 | uint32_t(x_ & 63) << 12 | uint32_t(y_ & 63) << 18;
    rows_ = int64_t(std::min<uint64_t>(uint64_t(n), uint64_t(cfg.grid[0]) * (cfg.block[0] >> 5)));
    {
      detail::Table& t = detail::table();
      std::unique_lock<std::mutex> g(t.mu);
      auto sc = t.screened.find(key_.code);
      if (sc == t.screened.end()) {
        g.unlock();
        bool ok = false;
        try {
          ok = detail::screen(code);
        } catch (...) {   // (an instruction that does not decode: the launch will say so)
        }
        if (!ok) counts().screened_out.fetch_add(1, std::memory_order_relaxed);
        g.lock();
        sc = t.screened.emplace(key_.code, ok).first;
      }
      if (!sc->second) return;
      const auto e = t.keys.find(key_);
      if (e != t.keys.end() && !set.all && e->second.passes >= set.checks && e->second.have_stats) {
        trusted_ = true;
        stats_ = e->second.stats;
      }
    }
    if (const char* v = env.threads; v && *v) threads_ = static_cast<unsigned>(std::max(1, std::atoi(v)));
    else threads_ = std::max(1u, vgpu::host_cpus());
    if (const uint32_t sms = profile.limits.multiprocessors) threads_ = std::min<unsigned>(threads_, sms);
    candidate_ = true;
  }

  // The launch on the host. False: the simulator runs it (and check() looks at what it did, when the key is still being learnt).
  bool run(exec::LaunchStats* out) {
    if (!candidate_) return false;
    if (!trusted_) {
      // Learning: keep what the output holds now, so that check() can tell a launch that wrote the rows from one that found them there.
      std::vector<float> host;
      if (!compute(&host)) {
        counts().declined.fetch_add(1, std::memory_order_relaxed);
        candidate_ = false;
        return false;
      }
      before_.resize(size_t(rows_));
      try {
        mem_.read(y_, before_.data(), uint64_t(rows_) * 4);
      } catch (...) {
        candidate_ = false;
        return false;
      }
      host_ = std::move(host);
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> host;
    if (!compute(&host)) {
      counts().declined.fetch_add(1, std::memory_order_relaxed);
      candidate_ = false;
      return false;
    }
    if (turbo_fp4::has_nan(host.data(), rows_)) {
      counts().nan_fallback.fetch_add(1, std::memory_order_relaxed);
      candidate_ = false;
      return false;
    }
    if (!mem_.store_run(y_, host.data(), uint64_t(rows_) * 4, 4)) {
      counts().declined.fetch_add(1, std::memory_order_relaxed);
      candidate_ = false;
      return false;
    }
    *out = stats_;
    counts().direct.fetch_add(1, std::memory_order_relaxed);
    counts().direct_ns.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()),
                                 std::memory_order_relaxed);
    return true;
  }

  // After the simulator's run of a launch that run() left to it.
  // Whether check() will read this launch's counters: then the simulator keeps them in turbo too (patch 0066, vgpu/exec/turbo_counters.hpp).
  bool reads_stats() const { return candidate_ && !trusted_ && !host_.empty(); }

  void check(const exec::LaunchStats& st) {
    if (!candidate_ || trusted_ || host_.empty()) return;
    std::vector<float> now(static_cast<size_t>(rows_));
    try {
      mem_.read(y_, now.data(), uint64_t(rows_) * 4);
    } catch (...) {
      return;
    }
    const size_t bytes = size_t(rows_) * 4;
    detail::Table& t = detail::table();
    if (turbo_fp4::has_nan(host_.data(), rows_) || !std::memcmp(before_.data(), now.data(), bytes)) {
      counts().unproven.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    const bool same = !std::memcmp(host_.data(), now.data(), bytes) && st.global_stores == uint64_t(rows_) && st.global_bytes_written == bytes &&
                      st.shared_stores == 0 && st.local_stores == 0 && st.atomics == 0;
    std::lock_guard<std::mutex> g(t.mu);
    if (!same) {
      counts().mismatched.fetch_add(1, std::memory_order_relaxed);
      t.screened[key_.code] = false;
      for (auto it = t.keys.begin(); it != t.keys.end();) it = it->first.code == key_.code ? t.keys.erase(it) : std::next(it);
      return;
    }
    counts().checked.fetch_add(1, std::memory_order_relaxed);
    detail::Entry& e = t.keys[key_];
    if (!e.have_stats) {
      e.stats = st;
      e.have_stats = true;
    } else if (!detail::same_stats(e.stats, st)) {
      counts().counters_differ.fetch_add(1, std::memory_order_relaxed);
      e.passes = 0;   // (not trusted on counters that move: learn again from this launch's)
      e.stats = st;
      return;
    }
    ++e.passes;
  }

 private:
  // The rows on the host, from the operands as device memory holds them now. False when an operand is not plain device memory, overlaps the
  // output, or the host has no function.
  bool compute(std::vector<float>* out) {
    const uint64_t k = key_.k, nb = k / 32;
    const uint64_t wlen = uint64_t(rows_) * (k / 2), slen = uint64_t(rows_) * nb, xlen = k * 2, ylen = uint64_t(rows_) * 4;
    if (detail::overlap(y_, ylen, w_, wlen) || detail::overlap(y_, ylen, s_, slen) || detail::overlap(y_, ylen, x_, xlen)) return false;
    std::vector<MemoryManager::ViewPiece> vw, vs, vx, vy;
    if (!mem_.view_run(w_, wlen, &vw) || !mem_.view_run(s_, slen, &vs) || !mem_.view_run(x_, xlen, &vx) || !mem_.view_run(y_, ylen, &vy)) return false;
    const auto rows_of = [](const std::vector<MemoryManager::ViewPiece>& v) {
      std::vector<turbo_gemv::Piece> p(v.size());
      for (size_t i = 0; i < v.size(); ++i) p[i] = turbo_gemv::Piece{v[i].host, v[i].len, v[i].fill};
      return turbo_fp4::Rows(p.data(), p.size());
    };
    const turbo_fp4::Rows rw = rows_of(vw), rs = rows_of(vs), rx = rows_of(vx);
    std::vector<uint16_t> x(size_t(k) + 32);
    size_t hint = 0;
    const uint8_t* xp = rx.at(0, xlen, reinterpret_cast<uint8_t*>(x.data()), &hint);
    if (xp != reinterpret_cast<const uint8_t*>(x.data())) std::memcpy(x.data(), xp, xlen);
    out->resize(size_t(rows_));
    // A second thread from a megabyte of packed weights, one more for each half megabyte, VGPU_THREADS at the most.
    const unsigned threads = static_cast<unsigned>(std::min<uint64_t>(threads_, std::max<uint64_t>(1, wlen / (512 * 1024))));
    return turbo_fp4::gemv(rw, rs, x.data(), rows_, int64_t(k), out->data(), vgpu::simd::turbo::detect(), threads);
  }

  MemoryManager& mem_;
  detail::Key key_{};
  uint64_t w_ = 0, s_ = 0, x_ = 0, y_ = 0;
  int64_t rows_ = 0;
  unsigned threads_ = 1;
  bool candidate_ = false, trusted_ = false;
  exec::LaunchStats stats_;
  std::vector<float> host_, before_;
};

}  // namespace vgpu::sass::fp4_direct
