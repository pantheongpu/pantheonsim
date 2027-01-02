// Round 36 wave 7 part A7 (patch 0189, docs/addmm-r36.md): the settings a program's cuBLAS and cuBLASLt calls carry besides their operands, given to the card's library.
//
// The library picks an algorithm for each product, and the pick depends on how much workspace it may use: with 1 MiB cuBLASLt cuts a 512-deep sum into 4 parts, with
// 32 MiB into 5, and the last bits differ. Until this patch the card's library was always offered turbo's own 32 MiB. PyTorch allows its fully connected layers 1 MiB, so
// every such layer was summed in another order than natively, and a training run left native's from its first step on.
//
//  - cuBLASLt: the attributes the program set on the preference it asked the heuristic with. The shim writes a mark into the algorithm it hands back, and the program gives
//    that algorithm to cublasLtMatmul (Choices). A null algorithm is passed on as one, with the program's workspace size.
//  - cuBLAS: the size the program gave cublasSetWorkspace; a handle that never got one is a card's handle that never got one (BlasHandles).
//  - Never more than turbo's own workspace (32 MiB, VGPU_HOST_GPU_LIBS_WS_MIB): larger sizes are cut to it. No shape measured picked differently over 32 MiB.
//
// And the environment of the driver's own C library (env_copy, src/runtime/host_gpu_r26_libs_ns.inc). No CUDA header here (tests/unit/test_turbo_libsettings_r36.cpp).
#pragma once

#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace vgpu::hostgpu::r36ls {

using Attrs = std::vector<std::pair<int32_t, std::vector<uint8_t>>>;
inline constexpr int32_t kPrefMaxWorkspace = 1;   // CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
inline constexpr size_t kAlgoBytes = 64, kMarkAt = 48;   // cublasLtMatmulAlgo_t; the shim's configuration slots end at byte 42

// Preferences seen, by number (a program has a handful), and the mark that names one in an algorithm.
class Choices {
 public:
  void mark(void* algo, const Attrs& a) {
    uint64_t id = 0;
    {
      std::lock_guard<std::mutex> g(mu_);
      while (id < seen_.size() && seen_[id] != a) ++id;
      if (id == seen_.size()) {
        if (id >= kMost) return;   // (no mark: the call is made as before this patch)
        seen_.push_back(a);
      }
    }
    const uint64_t m[2] = {kMagic, id};
    std::memcpy(static_cast<uint8_t*>(algo) + kMarkAt, m, sizeof m);
  }
  bool read(const void* algo, Attrs* out) {
    uint64_t m[2];
    std::memcpy(m, static_cast<const uint8_t*>(algo) + kMarkAt, sizeof m);
    std::lock_guard<std::mutex> g(mu_);
    if (m[0] != kMagic || m[1] >= seen_.size()) return false;
    *out = seen_[m[1]];
    return true;
  }

 private:
  static constexpr uint64_t kMagic = 0x3938317261707476ull;
  static constexpr size_t kMost = 4096;
  std::mutex mu_;
  std::vector<Attrs> seen_;
};

// What a matmul call says about its algorithm (a part of LibLt).
struct Choice {
  int32_t how = 0;   // 0: not known (turbo's own preference), 1: `prefs` are the program's, 2: a null algorithm
  int64_t ws = 0;    // the workspace size given to cublasLtMatmul (how 2)
  Attrs prefs;
};
// Sets the preference's attributes: set(attribute, bytes, size) gives the library's status.
template <class Set>
int set_prefs(const Choice& c, uint64_t own_ws, Set&& set) {
  if (c.how != 1) return set(kPrefMaxWorkspace, &own_ws, sizeof own_ws);
  for (const auto& [attr, bytes] : c.prefs) {
    uint64_t w = 0;
    const bool cut = attr == kPrefMaxWorkspace && bytes.size() == sizeof w;
    if (cut) {
      std::memcpy(&w, bytes.data(), sizeof w);
      w = std::min(w, own_ws);
    }
    if (const int r = set(attr, cut ? static_cast<const void*>(&w) : bytes.data(), bytes.size())) return r;
  }
  return 0;
}

// The card's cuBLAS handles: one that never got a workspace, and one with the size the program's handle has. Each is made when first needed; the one made when the
// library was loaded (adopt) becomes whichever is needed first.
struct BlasHandles {
  void* fresh = nullptr;
  void* h[2] = {nullptr, nullptr};
  int math[2] = {-1, -1};
  int64_t ws = -1;   // the size h[1] has
  void adopt(void* made) { fresh = made; }
  // The handle for a call whose program's handle has workspace `want` (-1: never set) and math mode `mode` (-1: as it is). The library's status.
  template <class Fns>
  int get(const Fns& f, int64_t want, int mode, uint64_t own_ws, uint64_t own_bytes, void** out) {
    const int i = want >= 0;
    if (!h[i]) {
      void* n = std::exchange(fresh, nullptr);
      if (!n)
        if (const int r = f.create(&n)) return r;
      if (!n) return 1;
      if (const int r = f.set_pointer(n, 0)) return r;   // CUBLAS_POINTER_MODE_HOST: the shims pass the values
      h[i] = n;
    }
    if (i) {
      const int64_t size = static_cast<int64_t>(std::min(static_cast<uint64_t>(want), own_bytes));
      if (size != ws) {
        ws = -1;
        if (const int r = f.set_ws(h[i], size ? reinterpret_cast<void*>(own_ws) : nullptr, static_cast<size_t>(size))) return r;
        ws = size;
      }
    }
    if (mode >= 0 && mode != math[i]) {
      math[i] = -1;
      if (const int r = f.set_math(h[i], mode)) return r;
      math[i] = mode;
    }
    *out = h[i];
    return 0;
  }
};

// A copy of an environment that nothing frees: the array, and every string but those in `own` (EnvSlot::entry), which never move and are changed in place.
// A string is copied because a program may free or change what it gave putenv.
inline char** env_copy(char* const* env, const std::vector<const char*>& own = {}) {
  size_t n = 0;
  while (env && env[n]) ++n;
  char** c = new char*[n + 1];
  for (size_t i = 0; i < n; ++i) {
    if (std::find(own.begin(), own.end(), env[i]) != own.end()) {
      c[i] = env[i];
      continue;
    }
    const size_t len = std::strlen(env[i]) + 1;
    c[i] = static_cast<char*>(std::memcpy(new char[len], env[i], len));
  }
  c[n] = nullptr;
  return c;
}

// The same of the program's live environment, while another thread may be in setenv: getenv takes no lock and there is none to take, so the array read may have been freed
// a moment ago. It is read through the kernel, which answers a bad address with an error instead of a fault, until two readings of it and of `where` agree (at most
// kTries times; then what was read last, less what cannot be a variable). A kernel that refuses (a container's filter) leaves the plain copy.
class LiveEnv {
 public:
  static constexpr int kTries = 200;
  static char** copy(char** const* where, const std::vector<const char*>& own = {}) {
    std::vector<const char*> a, b;
    std::vector<std::string> text;
    std::vector<char*> v;
    for (int i = 0; i < kTries; ++i) {
      char* const* p = __atomic_load_n(where, __ATOMIC_ACQUIRE);
      bool refused = false;
      const bool one = array(p, &a, &refused);
      if (refused) return env_copy(p, own);
      text.assign(a.size(), {});
      bool whole = one;
      for (size_t k = 0; k < a.size(); ++k) whole = string(a[k], &text[k]) && text[k].find('=') != std::string::npos && whole;
      if (whole && array(p, &b, &refused) && a == b && __atomic_load_n(where, __ATOMIC_ACQUIRE) == p) break;
    }
    for (size_t k = 0; k < a.size(); ++k) {
      if (std::find(own.begin(), own.end(), a[k]) != own.end()) v.push_back(const_cast<char*>(a[k]));
      else if (text[k].find('=') != std::string::npos) v.push_back(text[k].data());
    }
    v.push_back(nullptr);
    return env_copy(v.data(), own);
  }

 private:
  static constexpr size_t kMostVars = 1 << 16, kMostText = 1 << 21;
  // Up to the end of the page: the bytes read, or -1.
  static ssize_t peek(const void* from, void* to, size_t n) {
    n = std::min(n, size_t{4096} - reinterpret_cast<uintptr_t>(from) % 4096);
    iovec l{to, n}, r{const_cast<void*>(from), n};
    return ::process_vm_readv(::getpid(), &l, 1, &r, 1, 0);
  }
  static bool array(char* const* p, std::vector<const char*>* out, bool* refused) {
    out->clear();
    if (!p) return true;
    const char* got[512];
    if (reinterpret_cast<uintptr_t>(p) % sizeof *p) return false;
    while (out->size() < kMostVars) {
      const ssize_t n = peek(p + out->size(), got, sizeof got);
      if (n < 0 && (errno == ENOSYS || errno == EPERM)) *refused = true;
      if (n < static_cast<ssize_t>(sizeof got[0])) return false;
      for (size_t k = 0; k < static_cast<size_t>(n) / sizeof got[0]; ++k) {
        if (!got[k]) return true;
        out->push_back(got[k]);
      }
    }
    return false;
  }
  static bool string(const char* p, std::string* out) {
    char got[4096];
    while (out->size() < kMostText) {
      const ssize_t n = peek(p + out->size(), got, sizeof got);
      if (n <= 0) break;
      const void* end = std::memchr(got, 0, static_cast<size_t>(n));
      out->append(got, end ? static_cast<size_t>(static_cast<const char*>(end) - got) : static_cast<size_t>(n));
      if (end) return true;
    }
    out->clear();
    return false;
  }
};

}  // namespace vgpu::hostgpu::r36ls
