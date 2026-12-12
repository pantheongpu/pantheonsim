// The fatbin reader loads libzstd the first time it is asked (nvidia/src/fatbin.cpp). Asked by several threads at once, each of them must get it:
// the loader used to mark itself done before the library was loaded, and a second thread arriving meanwhile was told there is no zstd (its
// compressed PTX was then lost). This executable holds nothing else, so the first calls of the process are the concurrent ones.
#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include "fatbin.hpp"
#include "vtest.hpp"

using namespace vgpu;

VTEST(zstd_is_there_for_every_thread_that_asks_first) {
  std::string text;
  for (int i = 0; i < 200; ++i) text += ".visible .entry k" + std::to_string(i) + "() { ret; }\n";
  constexpr int kThreads = 8;
  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::vector<std::string> packed(kThreads);
  std::vector<std::thread> ts;
  for (int i = 0; i < kThreads; ++i)
    ts.emplace_back([&, i] {
      ++ready;
      while (!go.load(std::memory_order_acquire)) {
      }
      packed[static_cast<size_t>(i)] = cuda::compress_zstd(text, false);
    });
  while (ready.load() != kThreads) std::this_thread::yield();
  go.store(true, std::memory_order_release);
  for (std::thread& t : ts) t.join();
  const std::string after = cuda::compress_zstd(text, false);   // (empty: no libzstd on this host, and then for every thread)
  for (const std::string& p : packed) VCHECK(p == after);
}

VTEST_MAIN
