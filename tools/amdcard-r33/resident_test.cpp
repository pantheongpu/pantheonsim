// Round 37 part V (docs/amdfeat-r37.md): the bytes of VGPU_HOST_GPU_AMD_RESIDENT, _QUEUE and _ADMIT, against the program's own model of its memory. Run by
// run_stub.sh under the simulator with the stand-in card (stub_hip.cpp), and on a real card.
//   resident_test <seed> <operations> [flags]     flags: p pinned and registered host buffers (ADMIT)  s kernels that print (ADMIT)  t two threads, each with
//                                                 a stream and buffers of its own  v module variables
//                                                 l allocations right behind every launch, which may still be being prepared
// A pseudo-random sequence over a handful of allocations: kernels the stand-in card has (affine_card, mix_card, var_card, say_card), kernels it does not have
// (the same code named *_sim, so the simulator runs them), copies in the three directions at any byte offset and length, 2D copies, fills of 1, 2 and 4 byte
// patterns, reads of a few bytes, frees, and new allocations of other sizes, which take the freed addresses. After every operation that reads, and at the end
// for every byte, what the program sees is compared with the model. Each allocation is read whole before its first write now and then: a new one reads zero in
// the simulator, whatever the card holds at its address (that check is left out with the flag r, for a real card without the simulator).
// (round 38 part I) -DSIM_HEAP, for a real card, which has every kernel: the *_sim kernels name malloc, whose heap argument the card path refuses, so the simulator
// runs them there too. -DNO_SAY: no kernel that prints, so no string constants, which without ADMIT or RESIDENT keep the whole module off the card.
// Prints "resident_test checksum=<hex> PASS", or FAIL with the operation and the first wrong byte.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

__device__ uint32_t g_step[4] = {0, 5, 0, 0};

#ifdef SIM_HEAP
#define HEAP(x, n) if (n == 0xFFFFFFFFu) x[0] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(malloc(n)))
#else
#define HEAP(x, n)
#endif
#define ITEM const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x
__global__ void affine_card(uint32_t* x, uint32_t mul, uint32_t add, uint32_t n) { ITEM; if (i < n) x[i] = x[i] * mul + add; }
__global__ void affine_sim(uint32_t* x, uint32_t mul, uint32_t add, uint32_t n) { ITEM; HEAP(x, n); if (i < n) x[i] = x[i] * mul + add; }
__global__ void mix_card(uint32_t* y, const uint32_t* x, uint32_t n) { ITEM; if (i < n) y[i] = y[i] * 3 + x[i]; }
__global__ void mix_sim(uint32_t* y, const uint32_t* x, uint32_t n) { ITEM; HEAP(y, n); if (i < n) y[i] = y[i] * 3 + x[i]; }
__global__ void var_card(uint32_t* x, uint32_t n) { ITEM; const uint32_t s = g_step[1]; if (i < n) x[i] += s; if (i == 0) g_step[0] += 1; }
__global__ void var_sim(uint32_t* x, uint32_t n) { ITEM; HEAP(x, n); const uint32_t s = g_step[1]; if (i < n) x[i] += s; if (i == 0) g_step[0] += 1; }
#ifdef NO_SAY
__global__ void say_card(uint32_t) {}
#else
__global__ void say_card(uint32_t v) { ITEM; if (i == 0) printf("kernel says %u\n", v); }
#endif

#define CK(e)                                                                    \
  do {                                                                           \
    hipError_t r_ = (e);                                                         \
    if (r_ != hipSuccess) {                                                      \
      std::printf("resident_test %s: %s FAIL\n", #e, hipGetErrorString(r_));     \
      std::fflush(stdout), std::_Exit(1);                                        \
    }                                                                            \
  } while (0)

struct Rng {
  uint64_t s;
  uint64_t operator()(uint64_t n) {   // 0 .. n-1
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return (s * 0x2545F4914F6CDD1Dull >> 16) % n;
  }
};
struct Buf {
  uint8_t* p = nullptr;         // device memory, or host memory the device uses
  std::vector<uint8_t> want;
  int kind = 0;                 // 0 device, 1 hipHostMalloc, 2 registered
  void* own = nullptr;
};

struct Worker {
  Rng rng;
  int ops, id;
  std::string flags;
  bool allocs = false;
  bool pinned, says, vars, raw;
  hipStream_t st = nullptr;
  std::vector<Buf> b;
  uint32_t step0 = 0, step1 = 5;
  int op = 0;
  const char* what = "";

  void check(const void* got, const uint8_t* want, size_t n, size_t at) {
    if (!std::memcmp(got, want, n)) return;
    size_t i = 0;
    while (static_cast<const uint8_t*>(got)[i] == want[i]) ++i;
    std::printf("resident_test worker %d operation %d (%s): byte %zu is %02x, want %02x FAIL\n", id, op, what, at + i, static_cast<const uint8_t*>(got)[i], want[i]);
    std::fflush(stdout), std::_Exit(1);
  }
  size_t size() {   // around the 64 KiB chunks' edges, and up to 1.5 MiB
    const uint64_t k = rng(4);
    return k == 0 ? 4 * (1 + rng(2000)) : k == 1 ? 65536 * (1 + rng(4)) : k == 2 ? 65536 * (1 + rng(4)) + 4 * rng(9) - 16 : 4 * (1 + rng(393216));
  }
  void make(Buf& v) {
    v = {};
    const size_t n = size();
    v.want.assign(n, 0);
    v.kind = pinned && rng(3) == 0 ? 1 + static_cast<int>(rng(2)) : 0;
    if (v.kind == 0) CK(hipMalloc(&v.p, n));
    if (v.kind == 1) {
      CK(hipHostMalloc(&v.p, n));
      std::memset(v.p, 0, n);
    }
    if (v.kind == 2) {
      v.own = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096);
      std::memset(v.own, 0, n);
      CK(hipHostRegister(v.own, n, 0));
      void* d = nullptr;
      CK(hipHostGetDevicePointer(&d, v.own, 0));
      v.p = static_cast<uint8_t*>(d);
    }
    if (v.kind == 0 && raw) CK(hipMemset(v.p, 0, n));
    if (v.kind == 0 && !raw && rng(2)) read_all(v);   // (a new allocation reads zero)
  }
  void drop(Buf& v) {
    if (v.kind == 0) CK(hipFree(v.p));
    if (v.kind) CK(hipStreamSynchronize(st));
    if (v.kind == 1) CK(hipHostFree(v.p));
    if (v.kind == 2) {
      CK(hipHostUnregister(v.own));
      std::free(v.own);
    }
  }
  void read(Buf& v, size_t at, size_t n) {
    std::vector<uint8_t> got(n + 1, 0xEE);
    if (rng(2)) CK(hipMemcpyAsync(got.data(), v.p + at, n, v.kind ? hipMemcpyDefault : hipMemcpyDeviceToHost, st));
    else {
      CK(hipStreamSynchronize(st));
      CK(hipMemcpy(got.data(), v.p + at, n, v.kind ? hipMemcpyDefault : hipMemcpyDeviceToHost));
    }
    CK(hipStreamSynchronize(st));
    check(got.data(), v.want.data() + at, n, at);
    if (got[n] != 0xEE) std::printf("resident_test: a copy wrote past its end FAIL\n"), std::_Exit(1);
  }
  void read_all(Buf& v) { read(v, 0, v.want.size()); }
  // a range: any bytes, whole 64 KiB chunks, or all of it
  std::pair<size_t, size_t> range(const Buf& v, size_t unit = 1) {
    const size_t n = v.want.size() / unit;
    if (rng(5) == 0) return {0, n * unit};
    const size_t at = rng(n), len = 1 + rng(rng(3) ? n - at : std::min<size_t>(n - at, 64));
    return {at * unit, len * unit};
  }
  uint32_t get(const Buf& v, size_t i) { uint32_t w; return std::memcpy(&w, v.want.data() + 4 * i, 4), w; }
  void put(Buf& v, size_t i, uint32_t w) { std::memcpy(v.want.data() + 4 * i, &w, 4); }

  void kernel() {
    const bool card = rng(4) != 0;   // three launches in four can go to the card
    Buf& v = b[rng(b.size())];
    const uint32_t words = v.want.size() / 4;
    const uint32_t n = rng(3) ? words : 1 + rng(words);
    const dim3 g((n + 255) / 256), l(256);
    const uint64_t k = rng(vars ? 3 : 2);
    if (k == 0) {
      const uint32_t mul = 2 * rng(1000) + 1, add = rng(1u << 30);
      what = card ? "affine_card" : "affine_sim";
      if (card) affine_card<<<g, l, 0, st>>>(reinterpret_cast<uint32_t*>(v.p), mul, add, n);
      else affine_sim<<<g, l, 0, st>>>(reinterpret_cast<uint32_t*>(v.p), mul, add, n);
      for (uint32_t i = 0; i < n; ++i) put(v, i, get(v, i) * mul + add);
    } else if (k == 1) {
      Buf& x = b[rng(b.size())];
      if (&x == &v) return;
      const uint32_t m = std::min<uint32_t>(n, x.want.size() / 4);
      what = card ? "mix_card" : "mix_sim";
      if (card) mix_card<<<g, l, 0, st>>>(reinterpret_cast<uint32_t*>(v.p), reinterpret_cast<uint32_t*>(x.p), m);
      else mix_sim<<<g, l, 0, st>>>(reinterpret_cast<uint32_t*>(v.p), reinterpret_cast<uint32_t*>(x.p), m);
      for (uint32_t i = 0; i < m; ++i) put(v, i, get(v, i) * 3 + get(x, i));
    } else {
      what = card ? "var_card" : "var_sim";
      if (card) var_card<<<g, l, 0, st>>>(reinterpret_cast<uint32_t*>(v.p), n);
      else var_sim<<<g, l, 0, st>>>(reinterpret_cast<uint32_t*>(v.p), n);
      for (uint32_t i = 0; i < n; ++i) put(v, i, get(v, i) + step1);
      ++step0;
    }
  }
  void variable() {
    CK(hipStreamSynchronize(st));
    if (rng(2)) {
      what = "hipMemcpyFromSymbol";
      uint32_t got[2], want[2] = {step0, step1};
      CK(hipMemcpyFromSymbol(got, HIP_SYMBOL(g_step), 8, 0, hipMemcpyDeviceToHost));
      check(got, reinterpret_cast<uint8_t*>(want), 8, 0);
    } else {
      what = "hipMemcpyToSymbol";
      step1 = rng(1u << 20);
      CK(hipMemcpyToSymbol(HIP_SYMBOL(g_step), &step1, 4, 4, hipMemcpyHostToDevice));
    }
  }
  void copy() {
    Buf& v = b[rng(b.size())];
    const auto [at, n] = range(v);
    const uint64_t k = rng(4);
    if (k == 0) {
      what = "a copy to the device";
      std::vector<uint8_t> src(n);
      for (auto& c : src) c = rng(256);
      std::memcpy(v.want.data() + at, src.data(), n);
      if (rng(2)) CK(hipMemcpyAsync(v.p + at, src.data(), n, v.kind ? hipMemcpyDefault : hipMemcpyHostToDevice, st));   // (from pageable memory: its bytes are taken now)
      else {
        CK(hipStreamSynchronize(st));
        CK(hipMemcpy(v.p + at, src.data(), n, v.kind ? hipMemcpyDefault : hipMemcpyHostToDevice));
      }
    } else if (k == 1) {
      what = "a copy from the device";
      read(v, at, n);
    } else if (k == 2) {
      what = "a copy on the device";
      Buf& x = b[rng(b.size())];
      const size_t from = rng(x.want.size()), len = std::min(n, x.want.size() - from);
      if (&x == &v && from < at + len && at < from + len) return;
      CK(hipMemcpyAsync(v.p + at, x.p + from, len, hipMemcpyDefault, st));
      std::memmove(v.want.data() + at, x.want.data() + from, len);
    } else if (v.want.size() > 5000) {
      what = "a 2D copy to the device";
      const size_t rows = 1 + rng(20), pitch = v.want.size() / rows, width = 1 + rng(std::min<size_t>(pitch, 3000));
      std::vector<uint8_t> src(rows * width);
      for (auto& c : src) c = rng(256);
      for (size_t y = 0; y < rows; ++y) std::memcpy(v.want.data() + y * pitch, src.data() + y * width, width);
      CK(hipStreamSynchronize(st));
      CK(hipMemcpy2D(v.p, pitch, src.data(), width, width, rows, v.kind ? hipMemcpyDefault : hipMemcpyHostToDevice));
    }
  }
  void fill() {
    Buf& v = b[rng(b.size())];
    const uint32_t w = 1u << rng(3);
    auto [at, n] = range(v, w);
    what = "a fill";
    const uint32_t val = rng(1ull << 32);
    if (w == 1) CK(hipMemsetAsync(v.p + at, val & 255, n, st));
    if (w == 2) CK(hipMemsetD16Async(reinterpret_cast<hipDeviceptr_t>(v.p + at), val, n / 2, st));
    if (w == 4) CK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(v.p + at), val, n / 4, st));
    for (size_t i = 0; i < n; ++i) v.want[at + i] = val >> (8 * (i % w));
  }
  void run() {
    CK(hipSetDevice(0));
    CK(hipStreamCreate(&st));
    b.resize(5);
    for (Buf& v : b) make(v);
    for (op = 0; op < ops; ++op) {
      const uint64_t k = rng(100);
      if (k < 45) {
        kernel();
        for (int i = 0; allocs && i < 40; ++i) {   // (never freed: a launch may be reading the list of allocations)
          void* q = nullptr;
          CK(hipMalloc(&q, 4096));
        }
      }
      else if (k < 70) copy();
      else if (k < 80) fill();
      else if (k < 86) {
        what = "a free and an allocation";
        Buf& v = b[rng(b.size())];
        drop(v), make(v);
      } else if (k < 92 && vars) variable();
      else if (k < 95 && says) {
        std::printf("before %d\n", op);
        say_card<<<1, 64, 0, st>>>(op);
        CK(hipStreamSynchronize(st));
        std::printf("after %d\n", op);
      } else if (pinned) {   // the program's own reads and writes of its pinned memory
        what = "the host's own access";
        for (Buf& v : b)
          if (v.kind) {
            CK(hipStreamSynchronize(st));
            check(v.p, v.want.data(), v.want.size(), 0);
            const auto [at, n] = range(v);
            for (size_t i = 0; i < n; ++i) v.p[at + i] = v.want[at + i] = rng(256);
          }
      }
    }
    what = "the end";
    for (Buf& v : b) read_all(v);
  }
};

int main(int argc, char** argv) {
  const uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1;
  const int ops = argc > 2 ? std::atoi(argv[2]) : 200;
  const std::string flags = argc > 3 ? argv[3] : "";
  const auto has = [&](char c) { return flags.find(c) != std::string::npos; };
  std::vector<Worker> w(has('t') ? 2 : 1);
  for (size_t i = 0; i < w.size(); ++i) {
    w[i].rng = {seed * 7919 + i * 104729 + 1}, w[i].ops = ops, w[i].id = i, w[i].flags = flags;
    w[i].pinned = has('p'), w[i].says = has('s') && i == 0, w[i].vars = has('v') && i == 0, w[i].raw = has('r'), w[i].allocs = has('l');
  }
  std::vector<std::thread> t;
  for (size_t i = 1; i < w.size(); ++i) t.emplace_back([&, i] { w[i].run(); });
  w[0].run();
  for (auto& x : t) x.join();
  uint64_t h = 1469598103934665603ull;
  for (Worker& x : w)
    for (Buf& v : x.b)
      for (uint8_t c : v.want) h = (h ^ c) * 1099511628211ull;
  std::printf("resident_test checksum=%016llx PASS\n", (unsigned long long)h);
  return 0;
}
