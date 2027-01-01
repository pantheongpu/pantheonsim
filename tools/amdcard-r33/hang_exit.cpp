// Round 36 part O (docs/amdwatch-r36.md): a small HIP host program that needs no HIP compiler: it launches the page-signature kernel (the one code object the
// repository carries for every AMD processor) <n> times over 64 pages and checks its answer against vgpu::amdcard::card_sig.
//   hang_exit <n> [return|exit|thread|inflight|time]   ends with status 7, by return from main, exit(), exit() on another thread, or return from main 1 s
//                                               after another thread began launching; or prints the time per launch
// Built against the simulator's libamdhip64 by run_stub.sh (the end of a process after the card hung) and scripts/r36-amdwatch/overhead.sh.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/amdcard_r30.hpp"
#include "amdcard_r33_hashco.inc"

extern "C" {
int hipModuleLoadData(void**, const void*);
int hipModuleGetFunction(void**, void*, const char*);
int hipModuleLaunchKernel(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
int hipMalloc(void**, size_t);
int hipMemcpy(void*, const void*, size_t, int);
int hipDeviceSynchronize();
}

struct AtEnd {
  ~AtEnd() { std::cout << "static\n"; }   // (not flushed: cout is not tied to stdio here)
} at_end;

static int run(int argc, char** argv);

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  std::atexit([] { std::cout << "atexit\n"; });
  if (argc > 2 && std::string(argv[2]) == "inflight") {
    std::thread([=] { run(argc, argv); }).detach();
    std::this_thread::sleep_for(std::chrono::seconds(1));
    return 7;
  }
  return run(argc, argv);
}

static int run(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 5;
  const std::string how = argc > 2 ? argv[2] : "return";
  constexpr uint64_t kPages = 64, kBytes = kPages * 4096;
  std::vector<uint8_t> in(kBytes);
  for (uint64_t i = 0; i < kBytes; ++i) in[i] = static_cast<uint8_t>(i * 31 + (i >> 12));
  void *mod = nullptr, *fn = nullptr, *data = nullptr, *out = nullptr;
  if (hipModuleLoadData(&mod, kHashCo) || hipModuleGetFunction(&fn, mod, "vgpu_amdcard_pagehash") || hipMalloc(&data, kBytes) || hipMalloc(&out, kPages * 8) ||
      hipMemcpy(data, in.data(), kBytes, 1))
    return std::cout << "setup failed\n", 1;
  int wrong = 0;
  std::vector<double> us;
  std::vector<uint64_t> got(kPages);
  for (int k = 0; k < n; ++k) {
    struct {
      uint64_t base, size, first;
      void* out;
    } a{reinterpret_cast<uint64_t>(data), kBytes, 0, out};
    size_t nb = sizeof a;
    void* extra[] = {reinterpret_cast<void*>(1), &a, reinterpret_cast<void*>(2), &nb, reinterpret_cast<void*>(3)};
    const auto t0 = std::chrono::steady_clock::now();
    if (hipModuleLaunchKernel(fn, kPages, 1, 1, 256, 1, 1, 0, nullptr, nullptr, extra) || hipDeviceSynchronize()) ++wrong;
    const double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (k >= n / 10) us.push_back(dt);
    if (how == "time" && k) continue;
    if (hipMemcpy(got.data(), out, kPages * 8, 2)) ++wrong;
    for (uint64_t p = 0; p < kPages; ++p) wrong += got[p] != vgpu::amdcard::card_sig(in.data() + p * 4096, 4096);
  }
  if (how == "time") {
    std::sort(us.begin(), us.end());
    double total = 0;
    for (double v : us) total += v;
    std::printf("us_per_launch %.3f median %.3f p90 %.3f p99 %.3f wrong %d\n", total / us.size(), us[us.size() / 2], us[us.size() * 9 / 10], us[us.size() * 99 / 100], wrong);
    return 0;
  }
  std::cout << "launches=" << n << " wrong=" << wrong << "\n";
  if (how == "exit") std::exit(7);
  if (how == "thread") std::thread([] { std::exit(7); }).join();
  return 7;
}
