// Enterprise turbo (round 19, patch 0037, docs/ergo-attn.md): launches of the small kernels around an Ergo layer's experts and attention
// (RMS norm, relu^2, the weighted combine, the q/k norm with rotary) run on the host.
//
// After patch 0030 the MXFP4 products of a decode step are host code, and what is left of the expert stage at 8 to 16 host threads is about
// one third small launches: a one-block RMS norm of 8192 elements, relu^2 of 4096, a combine of 8192 (docs/ergo-fp4mt.md). Each costs the
// simulator a launch's fixed cost plus a few thousand warp instructions on one host thread (one block), 0.1 to 0.3 ms, 17 of them per layer.
// The host does the arithmetic of one in microseconds (vgpu/simd/turbo_small_kernels.hpp).
//
// The kernels are a program's own code (scripts/r16/ergo_real.cu, scripts/r19/ergo_synth.cu, scripts/r17/fp4_layer.cu); nothing names them.
// As in patch 0030 (vgpu/sass/fp4_direct.hpp), a launch leaves the simulator only when all of this holds:
//
//  1. Its parameters have one of the five layouts below (sizes of each parameter), a one-dimensional grid and block, whole warps, no cluster
//     and no dynamic shared memory, and the scalars are in range (n > 0; for qk 80 blocks of 128 threads).
//  2. The code passes a screen, once per code (128-bit hash of the code bytes, at every launch): only loads, stores, integer arithmetic,
//     single-precision arithmetic and comparisons, conversions, MUFU and FCHK (the IEEE division and square root), calls inside the code,
//     shared memory and BAR for the two kinds that reduce through it (rms, qk), none for the other three; no atomic, no 16-bit unpack of a
//     packed format, no texture, no local memory.
//  3. The simulator has run VGPU_TURBO_SMALL_CHECK (default 1) launches of this code with this key -- kind, grid, block, the scalars the
//     control flow depends on (intype, outtype, n, topk, rope, which pointers are null), the low six bits of every pointer -- and every byte of
//     every output range was what the host function computed, with the kernel's stores adding up to exactly those bytes and no atomic. Until
//     then the launch runs in the simulator and is compared afterwards; one difference and the code is never looked at again.
//
// A launch so taken reads its inputs out of device memory, computes the outputs on the calling thread and stores them through
// MemoryManager::store_run (the path of a kernel's own stores), and returns the LaunchStats of the key's checked launch. Those counters are
// right when the kernel's control flow depends on the key alone; the IEEE division and square root take a slow path for rare operands, so
// this path is off whenever counters are asked for (VGPU_COUNTERS, VGPU_COUNTERS_FILE), as patch 0033 does, and also for everything 0030
// stays away from (tracing, race detector, fault injection, VGPU_FASTPATH=0, VGPU_EXACT_THREADS, the result cache, part of a launch).
// A float output that holds a NaN goes back to the simulator (a NaN's bits are the simulated card's); bf16 outputs make every NaN 0x7fc0.
//
// Round 23 (patch 0052): rms, relu2 and the combines run 16 elements at a time where turbo's caps have AVX-512 F/BW/VL, and a launch big
// enough is shared out between host threads (rms by block, the others by runs of elements; same bits for any count, since no element's
// arithmetic crosses a block or an element). VGPU_TURBO_SMALL_MT=0 keeps the calling thread only; VGPU_TURBO_SMALL_RUN=<elements> sets the
// piece size (default 16384; rms takes about four pieces' worth of elements per piece), small for tests (scripts/r19/small_check.sh).
//
// Switches: VGPU_TURBO_SMALL=0 off; VGPU_TURBO_SMALL_CHECK=<n>|all; VGPU_TURBO_SMALL_TRACE=1 prints the counts per kind at exit.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/exec/launch_env.hpp"
#include "vgpu/host_cpus.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/profile.hpp"
#include "vgpu/sass/exec.hpp"
#include "vgpu/sass/sass.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_gemv_mt.hpp"   // Pool (round 23)
#include "vgpu/simd/turbo_small_kernels.hpp"

namespace vgpu::sass::small_direct {

enum Kind : int { kRms = 0, kRelu2, kCombine, kCombine5, kQk, kKinds };
inline const char* kind_name(int k) {
  static const char* n[kKinds] = {"rms", "relu2", "combine", "combine5", "qk"};
  return n[k];
}

struct Counts {
  std::atomic<uint64_t> direct[kKinds]{}, checked[kKinds]{}, mismatched[kKinds]{}, unproven[kKinds]{}, nan_fallback[kKinds]{}, declined[kKinds]{};
  std::atomic<uint64_t> screened_out{0};
};
inline Counts& counts() {
  static Counts c;
  return c;
}

namespace detail {

struct Settings {
  bool on = false, trace = false, all = false;
  bool mt = true, wide = false;   // round 23
  int run = 16384;
  uint64_t checks = 1;
};
inline const Settings& settings() {
  static const Settings s = [] {
    Settings v;
    const char* d = std::getenv("VGPU_TURBO_SMALL");
    const char* memo = std::getenv("VGPU_MEMO");
    const char* c1 = std::getenv("VGPU_COUNTERS");
    const char* c2 = std::getenv("VGPU_COUNTERS_FILE");
    const auto set = [](const char* x) { return x && *x && !(x[0] == '0' && !x[1]); };
    v.on = vgpu::simd::turbo::cpu_turbo_enabled() && !(d && d[0] == '0') && !set(memo) && !set(c1) && !(c2 && *c2);
    if (const char* c = std::getenv("VGPU_TURBO_SMALL_CHECK"); c && *c) {
      if (!std::strcmp(c, "all")) v.all = true;
      else v.checks = std::max<long long>(1, std::atoll(c));
    }
    if (const char* x = std::getenv("VGPU_TURBO_SMALL_MT"); x && x[0] == '0') v.mt = false;
    if (const char* x = std::getenv("VGPU_TURBO_SMALL_RUN"); x && std::atoi(x) > 0) v.run = std::atoi(x);
    if (v.on) {
      const auto& c = vgpu::simd::turbo::detect();
      v.wide = c.avx512f && c.avx512bw && c.avx512vl;
    }
    const char* t = std::getenv("VGPU_TURBO_SMALL_TRACE");
    v.trace = t && t[0] == '1';
    if (v.trace)
      std::atexit([] {
        const Counts& c = counts();
        std::string line = "vgpu turbo small:";
        for (int k = 0; k < kKinds; ++k) {
          char b[256];
          std::snprintf(b, sizeof b, " %s{direct=%llu checked=%llu mismatched=%llu unproven=%llu nan_fallback=%llu declined=%llu}", kind_name(k),
                        (unsigned long long)c.direct[k].load(), (unsigned long long)c.checked[k].load(), (unsigned long long)c.mismatched[k].load(),
                        (unsigned long long)c.unproven[k].load(), (unsigned long long)c.nan_fallback[k].load(), (unsigned long long)c.declined[k].load());
          line += b;
        }
        std::fprintf(stderr, "%s screened_out=%llu\n", line.c_str(), (unsigned long long)c.screened_out.load());
      });
    return v;
  }();
  return s;
}

using Hash = std::array<uint64_t, 2>;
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

// Rule 2. `shared`: the kind reduces through shared memory (rms, qk), so it must have BAR and shared accesses; the others must have none.
inline bool screen(const Code& code, bool shared) {
  unsigned bar = 0, sh = 0, stg = 0, ldg = 0;
  for (size_t i = 0; i < code.count; ++i) {
    const Instr& ins = code.instr(i);
    switch (ins.op) {
      case Op::BAR: ++bar; break;
      case Op::LDS: case Op::STS: ++sh; break;
      case Op::STG: ++stg; break;
      case Op::LDG: ++ldg; break;
      case Op::FADD: case Op::FMUL: case Op::FFMA: case Op::FMNMX: case Op::FSEL: case Op::FSETP: case Op::FCHK: case Op::MUFU: case Op::I2FP:
      case Op::HFMA2: case Op::HADD2: case Op::PRMT: case Op::SEL: case Op::PLOP3:
      case Op::LDC: case Op::ULDC: case Op::S2R: case Op::CS2R: case Op::S2UR: case Op::R2UR: case Op::MOV: case Op::UMOV:
      case Op::SHF: case Op::USHF: case Op::LOP3: case Op::ULOP3: case Op::IMAD: case Op::UIMAD: case Op::IADD3: case Op::UIADD3:
      case Op::IADD: case Op::VIADD: case Op::LEA: case Op::ULEA: case Op::ISETP: case Op::UISETP:
      case Op::BRA: case Op::BSSY: case Op::BSYNC: case Op::EXIT: case Op::NOP: case Op::CALL: case Op::RET:
        break;
      default:
        if (settings().trace) std::fprintf(stderr, "vgpu turbo small: code screened out by %s\n", ins.mnemonic.c_str());
        return false;
    }
  }
  if (!stg || !ldg) return false;
  return shared ? (bar > 0 && sh > 0) : (bar == 0 && sh == 0);
}

struct Key {
  Hash code;
  int kind;
  uint32_t grid, block;
  std::array<int32_t, 6> scal;   // the scalars the kernel's control flow depends on
  uint64_t low;                  // the low six bits of every pointer parameter, and which are null
  bool operator<(const Key& o) const {
    return std::tie(code, kind, grid, block, scal, low) < std::tie(o.code, o.kind, o.grid, o.block, o.scal, o.low);
  }
};
struct Entry {
  uint64_t passes = 0;
  bool have_stats = false;
  exec::LaunchStats stats;
};
struct Table {
  std::mutex mu;
  std::map<Hash, bool> screened;   // code -> passed and not rejected since
  std::map<Key, Entry> keys;
};
inline Table& table() {
  static Table* t = new Table;
  return *t;
}

inline bool overlap(uint64_t a, uint64_t alen, uint64_t b, uint64_t blen) { return a < b + blen && b < a + alen; }

}  // namespace detail

class Attempt {
 public:
  Attempt(const Module& m, const CubinKernel& k, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem)
      : mem_(mem) {
    const detail::Settings& set = detail::settings();
    if (!set.on) return;
    std::vector<uint8_t> sz(args.size());
    for (size_t i = 0; i < args.size(); ++i) sz[i] = uint8_t(std::min<size_t>(args[i].size(), 255));
    static const std::vector<uint8_t> L_rms{8, 4, 8, 4, 4, 8, 4, 8, 8, 8}, L_relu2{8, 4, 8, 4}, L_comb{8, 8, 8, 8, 4, 4}, L_comb5{8, 8, 8, 4, 4},
        L_qk{8, 8, 8, 4, 8, 8, 4, 8, 8, 8, 4, 4};
    if (sz == L_rms) kind_ = kRms;
    else if (sz == L_relu2) kind_ = kRelu2;
    else if (sz == L_comb) kind_ = kCombine;
    else if (sz == L_comb5) kind_ = kCombine5;
    else if (sz == L_qk) kind_ = kQk;
    else return;
    if (cfg.grid[1] != 1 || cfg.grid[2] != 1 || cfg.block[1] != 1 || cfg.block[2] != 1 || (cfg.block[0] & 31) || !cfg.block[0] || !cfg.grid[0] ||
        cfg.shared_bytes || cfg.cooperative || cfg.part || cfg.cluster != std::array<uint32_t, 3>{0, 0, 0} || k.explicit_cluster ||
        (cfg.warp_size && cfg.warp_size != 32))
      return;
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
    G_ = cfg.grid[0], T_ = cfg.block[0];
    a_ = args;
    if (set.mt) threads_ = env.threads && *env.threads ? unsigned(std::max(1, std::atoi(env.threads))) : std::max(1u, vgpu::host_cpus());
    if (!plan()) return;
    key_.code = detail::hash_code(code.bytes->data(), code.count * 16);
    key_.kind = kind_;
    key_.grid = G_;
    key_.block = T_;
    {
      detail::Table& t = detail::table();
      std::unique_lock<std::mutex> g(t.mu);
      auto sc = t.screened.find(key_.code);
      if (sc == t.screened.end()) {
        g.unlock();
        bool ok = false;
        try {
          ok = detail::screen(code, kind_ == kRms || kind_ == kQk);
        } catch (...) {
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
    candidate_ = true;
  }

  bool run(exec::LaunchStats* out) {
    if (!candidate_) return false;
    std::vector<std::vector<uint8_t>> host;
    if (!compute(&host)) {
      counts().declined[kind_].fetch_add(1, std::memory_order_relaxed);
      candidate_ = false;
      return false;
    }
    if (!trusted_) {
      before_.resize(outs_.size());
      try {
        for (size_t i = 0; i < outs_.size(); ++i) {
          before_[i].resize(outs_[i].len);
          mem_.read(outs_[i].addr, before_[i].data(), outs_[i].len);
        }
      } catch (...) {
        candidate_ = false;
        return false;
      }
      host_ = std::move(host);
      return false;
    }
    if (has_nan(host)) {
      counts().nan_fallback[kind_].fetch_add(1, std::memory_order_relaxed);
      candidate_ = false;
      return false;
    }
    for (size_t i = 0; i < outs_.size(); ++i)
      if (!mem_.store_run(outs_[i].addr, host[i].data(), outs_[i].len, outs_[i].unit)) {
        // (a store that cannot be made in one run: the simulator does the launch again from the start, which writes every output)
        counts().declined[kind_].fetch_add(1, std::memory_order_relaxed);
        candidate_ = false;
        return false;
      }
    *out = stats_;
    counts().direct[kind_].fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  // Whether check() will read this launch's counters: then the simulator keeps them in turbo too (patch 0066, vgpu/exec/turbo_counters.hpp).
  bool reads_stats() const { return candidate_ && !trusted_ && !host_.empty(); }

  void check(const exec::LaunchStats& st) {
    if (!candidate_ || trusted_ || host_.empty()) return;
    std::vector<std::vector<uint8_t>> now(outs_.size());
    uint64_t total = 0;
    bool changed = false, same = true;
    try {
      for (size_t i = 0; i < outs_.size(); ++i) {
        now[i].resize(outs_[i].len);
        mem_.read(outs_[i].addr, now[i].data(), outs_[i].len);
        total += outs_[i].len;
        changed = changed || now[i] != before_[i];
        same = same && now[i] == host_[i];
      }
    } catch (...) {
      return;
    }
    // A launch whose outputs held these bytes already (the same launch again) or that has a NaN agrees or not, but does not prove the host
    // code writes what the kernel writes: it is counted as unproven when it agrees and does not make the key trusted.
    if (same && (!changed || has_nan(host_))) {
      counts().unproven[kind_].fetch_add(1, std::memory_order_relaxed);
      return;
    }
    same = same && st.global_bytes_written == total && st.atomics == 0 && st.local_stores == 0;
    detail::Table& t = detail::table();
    std::lock_guard<std::mutex> g(t.mu);
    if (!same) {
      counts().mismatched[kind_].fetch_add(1, std::memory_order_relaxed);
      t.screened[key_.code] = false;
      for (auto it = t.keys.begin(); it != t.keys.end();) it = it->first.code == key_.code ? t.keys.erase(it) : std::next(it);
      return;
    }
    counts().checked[kind_].fetch_add(1, std::memory_order_relaxed);
    detail::Entry& e = t.keys[key_];
    if (!e.have_stats) {
      e.stats = st;
      e.have_stats = true;
    }
    ++e.passes;
  }

 private:
  struct Range {
    uint64_t addr, len;
    uint32_t unit;
  };

  uint64_t ptr(size_t i) const {
    uint64_t p;
    std::memcpy(&p, a_[i].data(), 8);
    return p;
  }
  int32_t i32(size_t i) const {
    int32_t v;
    std::memcpy(&v, a_[i].data(), 4);
    return v;
  }
  float f32(size_t i) const {
    float v;
    std::memcpy(&v, a_[i].data(), 4);
    return v;
  }
  void lowbits(std::initializer_list<size_t> ptrs) {
    uint64_t low = 0;
    int at = 0;
    for (size_t i : ptrs) {
      const uint64_t p = ptr(i);
      low |= ((p & 63) | (p ? 64 : 0)) << (7 * at++);
    }
    key_.low = low;
  }

  // The launch's input and output ranges and its key scalars; false when the launch is outside what the host functions do.
  bool plan() {
    const uint64_t threads = uint64_t(G_) * T_;
    switch (kind_) {
      case kRms: {
        const int intype = i32(1), n = i32(4), outtype = i32(6);
        if (n <= 0 || intype < 0 || intype > 2 || outtype < 0 || outtype > 1 || T_ > 256 || !ptr(0) || !ptr(2) || !ptr(5)) return false;
        const bool gated = ptr(7) != 0;
        if (gated && (!ptr(8) || !ptr(9))) return false;
        const uint64_t elems = uint64_t(G_) * uint64_t(n);
        ins_ = {{ptr(0), elems * (intype == 1 ? 2 : 4), 1}, {ptr(2), uint64_t(n) * 4, 4}};
        if (gated) ins_.push_back({ptr(7), uint64_t(n) * 4, 4}), ins_.push_back({ptr(8), uint64_t(n) * 4, 4}), ins_.push_back({ptr(9), elems * 4, 4});
        outs_ = {{ptr(5), elems * (outtype == 1 ? 2 : 4), uint32_t(outtype == 1 ? 2 : 4)}};
        key_.scal = {intype, n, outtype, gated ? 1 : 0, 0, 0};
        lowbits({0, 2, 5, 7, 8, 9});
        float_out_ = outtype == 0;
        return true;
      }
      case kRelu2: {
        const int intype = i32(1), n = i32(3);
        if (n <= 0 || (intype != 1 && intype != 2) || !ptr(0) || !ptr(2)) return false;
        n_ = int(std::min<uint64_t>(uint64_t(n), threads));
        ins_ = {{ptr(0), uint64_t(n_) * (intype == 1 ? 2 : 4), 1}};
        outs_ = {{ptr(2), uint64_t(n_) * 2, 2}};
        key_.scal = {intype, n, 0, 0, 0, 0};
        lowbits({0, 2});
        return true;
      }
      case kCombine:
      case kCombine5: {
        const bool sh = kind_ == kCombine;
        const int n = i32(sh ? 4 : 3), topk = i32(sh ? 5 : 4);
        const size_t o = sh ? 3 : 2;
        if (n <= 0 || topk < 1 || topk > 4096 || !ptr(0) || !ptr(1) || !ptr(o) || (sh && !ptr(2))) return false;
        n_ = int(std::min<uint64_t>(uint64_t(n), threads));
        // nrm rows j * n + i for i < n_: the span up to the last row's n_ elements
        const uint64_t nrm_len = (uint64_t(topk - 1) * uint64_t(n) + uint64_t(n_)) * 2;
        ins_ = {{ptr(1), uint64_t(topk) * 4, 4}, {ptr(0), nrm_len, 2}};
        if (sh) ins_.push_back({ptr(2), uint64_t(n_) * 2, 2});
        outs_ = {{ptr(o), uint64_t(n_) * 2, 2}};
        key_.scal = {n, topk, 0, 0, 0, 0};
        if (sh) lowbits({0, 1, 2, 3});
        else lowbits({0, 1, 2});
        return true;
      }
      case kQk: {
        namespace ts = vgpu::turbo_small;
        const int rope = i32(6), C = i32(10), pos = i32(11);
        if (G_ != uint32_t(ts::kQkHeadsQ + 2 * ts::kQkHeadsKV) || T_ != uint32_t(ts::kQkDim) || C <= 0 || pos < 0 || pos >= C) return false;
        for (size_t i : {0, 1, 2, 4, 5, 7, 8, 9})
          if (!ptr(i)) return false;
        const uint64_t D = ts::kQkDim, row = D * 2;
        ins_ = {{ptr(0), uint64_t(G_) * row, 2}, {ptr(1), D * 4, 4}, {ptr(2), D * 4, 4}, {ptr(4), D / 2 * 4, 4}, {ptr(5), D / 2 * 4, 4}};
        outs_ = {{ptr(7), uint64_t(ts::kQkHeadsQ) * row, 2}};
        for (int h = 0; h < ts::kQkHeadsKV; ++h) outs_.push_back({ptr(8) + (uint64_t(h) * uint64_t(C) + uint64_t(pos)) * row, row, 2});
        for (int h = 0; h < ts::kQkHeadsKV; ++h) outs_.push_back({ptr(9) + (uint64_t(h) * uint64_t(C) + uint64_t(pos)) * row, row, 2});
        key_.scal = {rope != 0 ? 1 : 0, 0, 0, 0, 0, 0};
        lowbits({0, 1, 2, 4, 5, 7, 8, 9});
        return true;
      }
      default:
        return false;
    }
  }

  bool compute(std::vector<std::vector<uint8_t>>* out) {
    for (size_t i = 0; i < outs_.size(); ++i) {
      for (size_t j = 0; j < outs_.size(); ++j)
        if (i != j && detail::overlap(outs_[i].addr, outs_[i].len, outs_[j].addr, outs_[j].len)) return false;
      for (const Range& r : ins_)
        if (detail::overlap(outs_[i].addr, outs_[i].len, r.addr, r.len)) return false;
    }
    std::vector<std::vector<uint8_t>> in(ins_.size());
    try {
      for (size_t i = 0; i < ins_.size(); ++i) {
        in[i].resize(ins_[i].len + 8);
        mem_.read(ins_[i].addr, in[i].data(), ins_[i].len);
      }
    } catch (...) {
      return false;
    }
    out->assign(outs_.size(), {});
    for (size_t i = 0; i < outs_.size(); ++i) (*out)[i].resize(outs_[i].len);
    namespace ts = vgpu::turbo_small;
    const bool wide = detail::settings().wide;
    const int piece = detail::settings().run;   // elements per piece of relu2 and the combines
    const auto F = [&](size_t i) { return reinterpret_cast<const float*>(in[i].data()); };
    const auto U = [&](size_t i) { return reinterpret_cast<const uint16_t*>(in[i].data()); };
    switch (kind_) {
      case kRms: {
        const int intype = i32(1), n = i32(4), outtype = i32(6);
        const bool gated = ptr(7) != 0;
        const size_t ein = intype == 1 ? 2 : 4, eout = outtype == 1 ? 2 : 4;
        const float eps = f32(3);
        uint8_t* o0 = (*out)[0].data();
        // blocks per piece: about 4 runs of elements (64 K by default)
        par(G_, std::max<uint64_t>(1, 4 * uint64_t(piece) / uint64_t(n)), [&](uint64_t g) {
          ts::rms_block_any(in[0].data() + size_t(g) * size_t(n) * ein, intype, F(1), eps, n, int(T_), o0 + size_t(g) * size_t(n) * eout, outtype,
                            gated ? F(2) : nullptr, gated ? F(3) : nullptr, gated ? F(4) + size_t(g) * size_t(n) : nullptr, wide);
        });
        return true;
      }
      case kRelu2: {
        const int intype = i32(1);
        uint16_t* o0 = reinterpret_cast<uint16_t*>((*out)[0].data());
        par(uint64_t(n_ + piece - 1) / piece, 1, [&](uint64_t p) {
          ts::relu2_range(in[0].data(), intype, o0, int(p * piece), int(std::min<uint64_t>(uint64_t(n_), (p + 1) * piece)), wide);
        });
        return true;
      }
      case kCombine:
      case kCombine5: {
        const bool sh = kind_ == kCombine;
        const int n = i32(sh ? 4 : 3), topk = i32(sh ? 5 : 4);
        // nrm is read with row stride n but only n_ elements of each row matter; the buffer holds the rows from the first.
        uint16_t* o0 = reinterpret_cast<uint16_t*>((*out)[0].data());
        par(uint64_t(n_ + piece - 1) / piece, 1, [&](uint64_t p) {
          ts::combine_range(U(1), size_t(n), F(0), sh ? U(2) : nullptr, o0, int(p * piece), int(std::min<uint64_t>(uint64_t(n_), (p + 1) * piece)), topk,
                            wide);
        });
        return true;
      }
      case kQk: {
        const uint16_t* qkv = U(0);
        for (int g = 0; g < int(G_); ++g) {
          uint16_t* dst = g < ts::kQkHeadsQ ? reinterpret_cast<uint16_t*>((*out)[0].data()) + size_t(g) * ts::kQkDim
                                            : reinterpret_cast<uint16_t*>((*out)[size_t(1 + (g - ts::kQkHeadsQ))].data());
          ts::qk_head(g, qkv + size_t(g) * ts::kQkDim, F(1), F(2), f32(3), F(3), F(4), i32(6), dst);
        }
        return true;
      }
      default:
        return false;
    }
  }

  // Round 23: f(i) for i < count, in pieces of `per`, on up to threads_ host threads (Pool) when there are two pieces or more.
  template <class Fn>
  void par(uint64_t count, uint64_t per, Fn&& f) const {
    const uint64_t pieces = (count + per - 1) / per;
    if (threads_ <= 1 || pieces <= 1) {
      for (uint64_t i = 0; i < count; ++i) f(i);
      return;
    }
    std::atomic<uint64_t> next{0};
    turbo_gemv::Pool::instance().run(unsigned(std::min<uint64_t>(threads_, pieces)), [&] {
      for (uint64_t p; (p = next.fetch_add(1, std::memory_order_relaxed)) < pieces;)
        for (uint64_t i = p * per, e = std::min(count, i + per); i < e; ++i) f(i);
    });
  }

  bool has_nan(const std::vector<std::vector<uint8_t>>& h) const {
    if (!float_out_) return false;
    for (const auto& b : h)
      for (size_t i = 0; i + 4 <= b.size(); i += 4) {
        uint32_t u;
        std::memcpy(&u, b.data() + i, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) return true;
      }
    return false;
  }

  MemoryManager& mem_;
  int kind_ = -1;
  uint32_t G_ = 0, T_ = 0;
  unsigned threads_ = 1;   // round 23: host threads for one launch (env threads, else the host's CPUs; 1 with VGPU_TURBO_SMALL_MT=0)
  int n_ = 0;
  bool float_out_ = false;
  std::vector<std::vector<uint8_t>> a_;
  std::vector<Range> ins_, outs_;
  detail::Key key_{};
  bool candidate_ = false, trusted_ = false;
  exec::LaunchStats stats_;
  std::vector<std::vector<uint8_t>> host_, before_;
};

}  // namespace vgpu::sass::small_direct
