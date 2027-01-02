// Enterprise turbo (round 19, patch 0038, docs/ergo-fp4pre.md): a launch of the MXFP4 dequantise-and-multiply PREFILL kernel runs on the host.
//
// The kernel (bench_fp4.cu's `mxfp4_gemm`, also in scripts/r17/fp4_kernel.cuh for fp4_layer's prefill mode) dequantises 64 x 64 tiles of
// packed E2M1 weights to bfloat16 in shared memory and multiplies them with `wmma` (HMMA.16816.F32.BF16) against 32 x 64 tiles of the
// activations. It is found as patch 0030 finds the decode kernel (vgpu/sass/fp4_direct.hpp), and a launch leaves the simulator only when
// all three hold:
//
//  1. The launch has the kernel's shape: seven parameters (four pointers and three 32-bit integers: W, S, X, Y, M, N, K), a grid of
//     (N / 64, M / 32, 1) blocks of (128, 1, 1) threads, K a positive multiple of 64, no cluster, no dynamic shared memory.
//  2. The code passes a screen, once per code (128-bit hash of the code bytes): nothing but what such a kernel is made of -- loads,
//     shared-memory stores and loads (generic or shared), barriers, integer arithmetic, the E2M1 unpack, half-to-float widening, FMUL, the pack to bf16, HMMA,
//     stores -- and no call, local memory, atomic, float comparison or conversion to integer (no branch can depend on a computed value).
//  3. The simulator has run a launch of this code with this shape (M, N, K, grid, block, the low six bits of the four addresses) under the
//     same turbo tensor-core kernel (vdpbf16ps pairs, or the FMA sum: lanes_turbo_tensor.cpp) and the host function gave the same bits for
//     every element of Y, the launch having written exactly M x N x 4 bytes of global memory and made no atomic or local store. Until then a
//     launch runs in the simulator and is compared afterwards; one difference and the code is never looked at again.
//
// After that a launch with the same key reads W, S and X where they lie (MemoryManager::view_run), computes Y with
// include/vgpu/simd/turbo_fp4_gemm.hpp on up to VGPU_THREADS host threads, stores it through MemoryManager::store_run and returns the
// LaunchStats of the simulator's run of that key (control flow and addresses depend on the key alone).
//
// The launch stays in the simulator whenever something could tell the two apart: a NaN in the result, the user's VGPU_TC_EXACT (the card's
// tensor-core model, not turbo's sum), a host rounding mode other than to nearest, an operand that is not plain device memory or overlaps the
// output, fault injection, tracing, the race detector, the result cache, VGPU_FASTPATH=0, VGPU_EXACT_THREADS, a part of a launch.
//
// Switches: VGPU_TURBO_FP4_GEMM_DIRECT=0 turns it off; VGPU_TURBO_FP4_GEMM_ZROWS=0 multiplies the all-zero rows of X too (round 23);
// VGPU_TURBO_FP4_GEMM_FMA=0 keeps vdpbf16ps on every panel (round 24: turbo_fp4_gemm.hpp does the same products with FMAs where that gives the
// same bits; the trace line counts the panels each way); VGPU_TURBO_FP4_GEMM_CHECK=<n>|all (checked launches per key, default 1);
// VGPU_TURBO_FP4_TRACE=1 also prints this path's counts at exit (=2 adds the first instruction a screened-out code failed on).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/exec/launch_env.hpp"
#include "vgpu/exec/tc_ampere.hpp"
#include "vgpu/host_cpus.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/profile.hpp"
#include "vgpu/sass/exec.hpp"
#include "vgpu/sass/fp4_direct.hpp"   // hash_code, same_stats, overlap
#include "vgpu/sass/sass.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_fp4_gemm.hpp"

namespace vgpu::sass::fp4_gemm_direct {

struct Counts {
  std::atomic<uint64_t> direct{0}, checked{0}, mismatched{0}, counters_differ{0}, unproven{0}, nan_fallback{0}, declined{0}, screened_out{0};
  std::atomic<uint64_t> direct_ns{0};
};
inline Counts& counts() {
  static Counts c;
  return c;
}

namespace detail {

struct Settings {
  bool on = false, all = false;
  bool zero_rows = true;   // round 23: all-zero rows of X computed once (turbo_fp4::gemm); VGPU_TURBO_FP4_GEMM_ZROWS=0 multiplies every row
  int trace = 0;
  uint64_t checks = 1;
};
inline const Settings& settings() {
  static const Settings s = [] {
    Settings v;
    const char* d = std::getenv("VGPU_TURBO_FP4_GEMM_DIRECT");
    const char* memo = std::getenv("VGPU_MEMO");
    v.on = vgpu::simd::turbo::cpu_turbo_enabled() && !(d && d[0] == '0') && !(memo && *memo && memo[0] != '0');
    if (const char* z = std::getenv("VGPU_TURBO_FP4_GEMM_ZROWS"); z && z[0] == '0') v.zero_rows = false;
    if (const char* c = std::getenv("VGPU_TURBO_FP4_GEMM_CHECK"); c && *c) {
      if (!std::strcmp(c, "all")) v.all = true;
      else v.checks = std::max<long long>(1, std::atoll(c));
    }
    if (const char* t = std::getenv("VGPU_TURBO_FP4_TRACE"); t && (t[0] == '1' || t[0] == '2')) v.trace = t[0] - '0';
    if (v.trace)
      std::atexit([] {
        const Counts& c = counts();
        std::fprintf(stderr,
                     "vgpu turbo fp4 gemm: direct=%llu checked=%llu mismatched=%llu counters_differ=%llu unproven=%llu nan_fallback=%llu declined=%llu "
                     "screened_out=%llu direct_s=%.6f fma_tasks=%llu dp_tasks=%llu\n",
                     (unsigned long long)c.direct.load(), (unsigned long long)c.checked.load(), (unsigned long long)c.mismatched.load(),
                     (unsigned long long)c.counters_differ.load(), (unsigned long long)c.unproven.load(), (unsigned long long)c.nan_fallback.load(),
                     (unsigned long long)c.declined.load(), (unsigned long long)c.screened_out.load(), double(c.direct_ns.load()) * 1e-9,
                     (unsigned long long)turbo_fp4::twin_panels().load(), (unsigned long long)turbo_fp4::dp_panels().load());
      });
    return v;
  }();
  return s;
}

// The screen of rule 2. `why` gets the first instruction that is not allowed (for VGPU_TURBO_FP4_TRACE=2).
inline bool screen(const Code& code, const char** why) {
  unsigned unpack = 0, pack = 0, hmma = 0, bar = 0, sts = 0, lds = 0, stg = 0, ldg = 0, fmul = 0, hadd = 0;
  for (size_t i = 0; i < code.count; ++i) {
    const Instr& ins = code.instr(i);
    switch (ins.op) {
      case Op::F2FP:
        if (ins.f[5] == 4 && ins.f[4] == 14 && !ins.f[2]) ++unpack;                                                       // E2M1 UNPACK_B, not .RELU
        else if (ins.f[5] != 4 && ins.f[5] != 2 && ins.f[0] && !ins.f[1] && !ins.f[2] && !ins.f[6] && ins.f[3] < 6) ++pack;   // PACK_AB to bf16, nearest
        else return *why = "F2FP form", false;
        break;
      case Op::HMMA: ++hmma; break;
      case Op::BAR: ++bar; break;
      case Op::STS: ++sts; break;
      case Op::LDS: case Op::LDSM: case Op::LD: ++lds; break;   // (ptxas reads wmma's shared tiles with generic LD)
      case Op::STG: ++stg; break;
      case Op::LDG: ++ldg; break;
      case Op::FMUL: ++fmul; break;
      case Op::HADD2: ++hadd; break;
      case Op::HFMA2:   // (ptxas makes constants with it)
      case Op::LDC: case Op::ULDC: case Op::S2R: case Op::S2UR: case Op::CS2R: case Op::R2UR: case Op::MOV: case Op::UMOV: case Op::PRMT:
      case Op::SHF: case Op::USHF: case Op::LOP3: case Op::ULOP3: case Op::IMAD: case Op::UIMAD: case Op::IADD3: case Op::UIADD3:
      case Op::IADD: case Op::VIADD: case Op::LEA: case Op::ULEA: case Op::ISETP: case Op::UISETP: case Op::SEL: case Op::USEL:
      case Op::BRA: case Op::BSSY: case Op::BSYNC: case Op::EXIT: case Op::NOP: case Op::WARPSYNC: case Op::DEPBAR:
        break;
      default:
        *why = op_name(ins.op);
        return false;
    }
  }
  *why = "counts";
  return unpack >= 1 && pack >= 1 && hmma >= 1 && bar >= 1 && sts >= 1 && lds >= 1 && stg >= 1 && ldg >= 2 && fmul >= 1 && hadd >= 1;
}

struct Key {
  fp4_direct::detail::Hash code;
  uint32_t m, n, k, gx, gy, block, low;
  int tc;
  auto tie() const { return std::tie(code, m, n, k, gx, gy, block, low, tc); }
  bool operator<(const Key& o) const { return tie() < o.tie(); }
};
struct Entry {
  uint64_t passes = 0;
  bool have_stats = false;
  exec::LaunchStats stats;
};
struct Table {
  std::mutex mu;
  std::map<fp4_direct::detail::Hash, bool> screened;
  std::map<Key, Entry> keys;
};
inline Table& table() {
  static Table* t = new Table;   // (never destroyed)
  return *t;
}

}  // namespace detail

class Attempt {
 public:
  Attempt(const Module& m, const CubinKernel& k, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
          const DeviceProfile& profile)
      : mem_(mem) {
    const detail::Settings& set = detail::settings();
    if (!set.on) return;
    // Rule 1, cheapest first.
    if (args.size() != 7 || args[0].size() != 8 || args[1].size() != 8 || args[2].size() != 8 || args[3].size() != 8 || args[4].size() != 4 ||
        args[5].size() != 4 || args[6].size() != 4)
      return;
    if (cfg.grid[2] != 1 || cfg.block[0] != 128 || cfg.block[1] != 1 || cfg.block[2] != 1 || !cfg.grid[0] || !cfg.grid[1] || cfg.shared_bytes ||
        cfg.cooperative || cfg.part || cfg.cluster != std::array<uint32_t, 3>{0, 0, 0} || k.explicit_cluster || (cfg.warp_size && cfg.warp_size != 32) ||
        k.shared_bytes > 48 * 1024)
      return;
    int32_t mm, n, kk;
    std::memcpy(&w_, args[0].data(), 8);
    std::memcpy(&s_, args[1].data(), 8);
    std::memcpy(&x_, args[2].data(), 8);
    std::memcpy(&y_, args[3].data(), 8);
    std::memcpy(&mm, args[4].data(), 4);
    std::memcpy(&n, args[5].data(), 4);
    std::memcpy(&kk, args[6].data(), 4);
    if (mm <= 0 || n <= 0 || kk < 64 || (kk & 63) || uint64_t(n) != uint64_t(cfg.grid[0]) * 64 || uint64_t(mm) != uint64_t(cfg.grid[1]) * 32) return;
    const int tc = turbo_fp4::tc_kind(vgpu::simd::turbo::detect());
    // The HMMA the simulator runs must be turbo's (not the card's model the user asked for with VGPU_TC_EXACT), in a mode this file has.
    if (tc == turbo_fp4::kTcNone || !vgpu::exec::tc86::turbo_cpu() || std::fegetround() != FE_TONEAREST) return;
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
    key_.code = fp4_direct::detail::hash_code(code.bytes->data(), code.count * 16);
    key_.m = uint32_t(mm);
    key_.n = uint32_t(n);
    key_.k = uint32_t(kk);
    key_.gx = cfg.grid[0];
    key_.gy = cfg.grid[1];
    key_.block = cfg.block[0];
    key_.low = uint32_t(w_ & 63) | uint32_t(s_ & 63) << 6 | uint32_t(x_ & 63) << 12 | uint32_t(y_ & 63) << 18;
    key_.tc = tc;
    {
      detail::Table& t = detail::table();
      std::unique_lock<std::mutex> g(t.mu);
      auto sc = t.screened.find(key_.code);
      if (sc == t.screened.end()) {
        g.unlock();
        bool ok = false;
        const char* why = "decode";
        try {
          ok = detail::screen(code, &why);
        } catch (...) {
        }
        if (!ok) {
          counts().screened_out.fetch_add(1, std::memory_order_relaxed);
          if (set.trace == 2) std::fprintf(stderr, "vgpu turbo fp4 gemm: a 7-parameter code screened out at %s\n", why);
        }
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

  bool run(exec::LaunchStats* out) {
    if (!candidate_) return false;
    const uint64_t elems = uint64_t(key_.m) * key_.n;
    if (!trusted_) {
      std::vector<float> host;
      if (!compute(&host)) {
        counts().declined.fetch_add(1, std::memory_order_relaxed);
        candidate_ = false;
        return false;
      }
      before_.resize(size_t(elems));
      try {
        mem_.read(y_, before_.data(), elems * 4);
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
    if (turbo_fp4::has_nan(host.data(), int64_t(elems))) {
      counts().nan_fallback.fetch_add(1, std::memory_order_relaxed);
      candidate_ = false;
      return false;
    }
    if (!mem_.store_run(y_, host.data(), elems * 4, 4)) {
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

  // Whether check() will read this launch's counters: then the simulator keeps them in turbo too (patch 0066, vgpu/exec/turbo_counters.hpp).
  bool reads_stats() const { return candidate_ && !trusted_ && !host_.empty(); }

  void check(const exec::LaunchStats& st) {
    if (!candidate_ || trusted_ || host_.empty()) return;
    const uint64_t elems = uint64_t(key_.m) * key_.n, bytes = elems * 4;
    std::vector<float> now(static_cast<size_t>(elems));
    try {
      mem_.read(y_, now.data(), bytes);
    } catch (...) {
      return;
    }
    detail::Table& t = detail::table();
    if (turbo_fp4::has_nan(host_.data(), int64_t(elems)) || !std::memcmp(before_.data(), now.data(), size_t(bytes))) {
      counts().unproven.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    const bool same = !std::memcmp(host_.data(), now.data(), size_t(bytes)) && st.global_bytes_written == bytes && st.local_stores == 0 && st.atomics == 0;
    std::lock_guard<std::mutex> g(t.mu);
    if (!same) {
      counts().mismatched.fetch_add(1, std::memory_order_relaxed);
      if (detail::settings().trace == 2) {
        size_t i = 0;
        while (i < now.size() && !std::memcmp(&host_[i], &now[i], 4)) ++i;
        std::fprintf(stderr, "vgpu turbo fp4 gemm: mismatch, first at element %zu (host %a, simulator %a), bytes written %llu of %llu\n", i,
                     i < now.size() ? double(host_[i]) : 0.0, i < now.size() ? double(now[i]) : 0.0, (unsigned long long)st.global_bytes_written,
                     (unsigned long long)bytes);
      }
      t.screened[key_.code] = false;
      for (auto it = t.keys.begin(); it != t.keys.end();) it = it->first.code == key_.code ? t.keys.erase(it) : std::next(it);
      return;
    }
    counts().checked.fetch_add(1, std::memory_order_relaxed);
    detail::Entry& e = t.keys[key_];
    if (!e.have_stats) {
      e.stats = st;
      e.have_stats = true;
    } else if (!fp4_direct::detail::same_stats(e.stats, st)) {
      counts().counters_differ.fetch_add(1, std::memory_order_relaxed);
      e.passes = 0;
      e.stats = st;
      return;
    }
    ++e.passes;
  }

 private:
  bool compute(std::vector<float>* out) {
    const uint64_t M = key_.m, N = key_.n, K = key_.k;
    const uint64_t wlen = N * (K / 2), slen = N * (K / 32), xlen = M * K * 2, ylen = M * N * 4;
    using fp4_direct::detail::overlap;
    if (overlap(y_, ylen, w_, wlen) || overlap(y_, ylen, s_, slen) || overlap(y_, ylen, x_, xlen)) return false;
    std::vector<MemoryManager::ViewPiece> vw, vs, vx, vy;
    if (!mem_.view_run(w_, wlen, &vw) || !mem_.view_run(s_, slen, &vs) || !mem_.view_run(x_, xlen, &vx) || !mem_.view_run(y_, ylen, &vy)) return false;
    const auto rows_of = [](const std::vector<MemoryManager::ViewPiece>& v) {
      std::vector<turbo_gemv::Piece> p(v.size());
      for (size_t i = 0; i < v.size(); ++i) p[i] = turbo_gemv::Piece{v[i].host, v[i].len, v[i].fill};
      return turbo_fp4::Rows(p.data(), p.size());
    };
    const turbo_fp4::Rows rw = rows_of(vw), rs = rows_of(vs), rx = rows_of(vx);
    std::vector<uint16_t> x(size_t(M * K) + 32);   // the activations, copied (a few MiB at most; aligned for word reads)
    size_t hint = 0;
    const uint8_t* xp = rx.at(0, xlen, reinterpret_cast<uint8_t*>(x.data()), &hint);
    if (xp != reinterpret_cast<const uint8_t*>(x.data())) std::memcpy(x.data(), xp, xlen);
    out->resize(size_t(M * N));
    return turbo_fp4::gemm(rw, rs, x.data(), int64_t(M), int64_t(N), int64_t(K), out->data(), key_.tc, threads_, detail::settings().zero_rows);
  }

  MemoryManager& mem_;
  detail::Key key_{};
  uint64_t w_ = 0, s_ = 0, x_ = 0, y_ = 0;
  unsigned threads_ = 1;
  bool candidate_ = false, trusted_ = false;
  exec::LaunchStats stats_;
  std::vector<float> host_, before_;
};

}  // namespace vgpu::sass::fp4_gemm_direct
