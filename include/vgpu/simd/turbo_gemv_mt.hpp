// CPU turbo, the matrix-vector product of turbo_gemv.hpp read in place and on several host threads (patch 0024, docs/ergo-mt.md).
//
// Patch 0021 copied the matrix out of device memory a 256 KiB row block at a time and ran the rows on the calling thread; after it the copy was
// most of what a decode product cost (docs/ergo-moe.md, "What is left"). Here the caller hands over where the matrix's bytes already are (device
// memory is kept in 64 KiB chunks: MemoryManager::view_run), each row that lies inside one chunk is read where it is, and the rows are shared
// out between host threads.
//
// Same bits as gemv_rows (0021), for any number of threads and any layout of the pieces: a row's result depends on that row and on the vector
// only (one call of the same RowsFn per row, or per run of rows), every row is computed exactly once, and no sum crosses a row. A row that
// straddles two pieces, lies in a piece with no bytes of its own (untouched memory reads as zero, a filled chunk as its byte) or starts on an
// odd address is first put together in a buffer of one row, as 0021 did for every row.
//
// The threads come from Pool, a small pool of this header's own that lives as long as the process: a decode step makes thousands of products
// of about a millisecond each, and starting threads for each (what hostpar::parallel_for does, rightly, for calls that take far longer) costs
// more than some of the products.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>

#include <pthread.h>
#include <signal.h>
#include <unistd.h>

#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_gemv.hpp"

namespace vgpu::turbo_gemv {

// `len` bytes of the operand, in order: at `host` when it is not null, else `len` bytes of the value `fill`.
struct Piece {
  const uint8_t* host;
  uint64_t len;
  uint8_t fill;
};

// Host threads kept between calls. run(n, body) calls body() on the calling thread and on up to n - 1 pool threads at the same time, and
// returns when every call has returned. body is a loop that takes work from a shared counter until none is left, so how many threads get to
// call it (fewer than n when the pool is busy with another caller's product, or the process has forked) changes nothing but the time.
class Pool {
 public:
  static Pool& instance() {
    static Pool* p = new Pool;   // never destroyed: its threads may be asleep in it when the process exits
    return *p;
  }

  template <class Body>
  void run(unsigned n, Body&& body) {
    std::unique_lock<std::mutex> one(caller_mu_, std::try_to_lock);
    // One caller at a time has the pool; another caller's product runs on its own thread (it is not made to wait). A child of fork() has no
    // pool threads (only the forking thread exists there) and starts none: it would be a second pool on a copy of this one's state.
    if (n <= 1 || !one.owns_lock() || ::getpid() != pid_) {
      body();
      return;
    }
    Job job;
    job.call = [](void* b) { (*static_cast<std::remove_reference_t<Body>*>(b))(); };
    job.body = const_cast<void*>(static_cast<const void*>(&body));
    job.slots = n - 1;
    {
      std::lock_guard<std::mutex> g(mu_);
      while (threads_ < n - 1 && threads_ < kMaxThreads) {
        std::thread([this] { worker(); }).detach();
        ++threads_;
      }
      job_ = &job;
      gen_.fetch_add(1, std::memory_order_release);
    }
    wake_.notify_all();
    body();
    std::unique_lock<std::mutex> g(mu_);
    job_ = nullptr;   // closed: a thread that has not joined yet no longer can
    done_.wait(g, [&] { return job.active == 0; });
  }

  // For the tests: how many threads the pool has started so far.
  unsigned threads() {
    std::lock_guard<std::mutex> g(mu_);
    return threads_;
  }

 private:
  static constexpr unsigned kMaxThreads = 255;
  struct Job {
    void (*call)(void*) = nullptr;
    void* body = nullptr;
    unsigned slots = 0;    // pool threads that may still join
    unsigned active = 0;   // pool threads inside call()
  };

  Pool() : pid_(::getpid()) {
    // How long an idle pool thread looks for the next product before it sleeps: the products of a decode step come one after another, and a
    // sleeping thread takes tens of microseconds to wake. VGPU_TURBO_POOL_SPIN_US (debugging, measurements) sets it; 0 sleeps at once.
    if (const char* v = std::getenv("VGPU_TURBO_POOL_SPIN_US"); v && *v) spin_us_ = std::max(0L, std::atol(v));
  }

  void worker() {
    // The program's signals are its own threads' to take: a handler that expects the thread it was installed for never runs on this one.
    sigset_t all;
    sigfillset(&all);
    pthread_sigmask(SIG_BLOCK, &all, nullptr);
    uint64_t seen = 0;
    for (;;) {
      if (spin_us_ > 0) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
        while (gen_.load(std::memory_order_acquire) == seen) {
#if defined(__x86_64__)
          __builtin_ia32_pause();
#endif
          if (std::chrono::steady_clock::now() >= until) break;
        }
      }
      std::unique_lock<std::mutex> g(mu_);
      wake_.wait(g, [&] { return gen_.load(std::memory_order_relaxed) != seen; });
      seen = gen_.load(std::memory_order_relaxed);
      Job* j = job_;
      if (!j || j->slots == 0) continue;
      --j->slots;
      ++j->active;
      g.unlock();
      j->call(j->body);
      g.lock();
      if (--j->active == 0) done_.notify_all();
    }
  }

  const pid_t pid_;
  long spin_us_ = 50;
  std::mutex caller_mu_;
  std::mutex mu_;
  std::condition_variable wake_, done_;
  std::atomic<uint64_t> gen_{0};
  Job* job_ = nullptr;
  unsigned threads_ = 0;
};

// y = A x as gemv_rows computes it, for an m x k matrix whose row r is the k elements at byte r * lda * 2 of the bytes `pieces` describe
// (lda >= k), on up to `threads` host threads. Returns false, with `out` unspecified, when no function applies (pick() is null) or the
// pieces hold fewer bytes than the matrix needs; the caller then takes the path it had.
inline bool gemv_view(Fmt fmt, int64_t m, int64_t k, int64_t lda, const uint16_t* xraw, const Piece* pieces, size_t npieces, float* out,
                      const vgpu::simd::turbo::Caps& caps, unsigned threads) {
  if (m <= 0 || k <= 0 || lda < k || !pieces || !npieces) return false;
  const RowsFn fn = pick(fmt, caps);
  if (!fn) return false;
  const uint64_t row_bytes = uint64_t(k) * 2, pitch = uint64_t(lda) * 2;
  std::unique_ptr<uint64_t[]> start(new uint64_t[npieces + 1]);
  start[0] = 0;
  for (size_t i = 0; i < npieces; ++i) start[i + 1] = start[i] + pieces[i].len;
  if (start[npieces] < uint64_t(m - 1) * pitch + row_bytes) return false;
  std::unique_ptr<float[]> xf(new float[size_t(k) + 16]);
  if (fmt == Fmt::Bf16) {
    for (int64_t p = 0; p < k; ++p) {
      const uint32_t w = uint32_t(xraw[p]) << 16;
      std::memcpy(&xf[p], &w, 4);
    }
  } else {
#if defined(__x86_64__) && defined(__GNUC__)
    detail::widen_f16_vector(xraw, xf.get(), k);
#endif
  }
  // Rows are handed out in runs of about 256 KiB, the size 0021's row block had: small enough that the threads stay evenly loaded when
  // some of them are slower (a core shared with something else), large enough that the counter is not what the threads do.
  const int64_t run_rows = std::max<int64_t>(1, int64_t((256 * 1024) / row_bytes));
  const int64_t runs = (m + run_rows - 1) / run_rows;
  std::atomic<int64_t> next{0};
  const auto body = [&] {
    std::unique_ptr<uint16_t[]> row;   // one row put together, made on first need
    for (;;) {
      const int64_t t = next.fetch_add(1, std::memory_order_relaxed);
      if (t >= runs) break;
      const int64_t r1 = std::min(m, (t + 1) * run_rows);
      int64_t r = t * run_rows;
      size_t pi = size_t(std::upper_bound(start.get(), start.get() + npieces + 1, uint64_t(r) * pitch) - start.get()) - 1;
      while (r < r1) {
        const uint64_t off = uint64_t(r) * pitch;
        while (start[pi + 1] <= off) ++pi;
        const Piece& pc = pieces[pi];
        const uint8_t* at = pc.host ? pc.host + (off - start[pi]) : nullptr;
        if (at && off + row_bytes <= start[pi + 1] && !(reinterpret_cast<uintptr_t>(at) & 1)) {
          // In place. With no gap between rows, every further row that ends inside this piece goes in the same call.
          int64_t n = 1;
          if (pitch == row_bytes) n = std::min<int64_t>(r1 - r, int64_t((start[pi + 1] - off) / row_bytes));
          fn(reinterpret_cast<const uint16_t*>(at), k, n, xraw, xf.get(), out + r);
          r += n;
          continue;
        }
        if (!row) row.reset(new uint16_t[size_t(k) + 64]);
        uint8_t* d = reinterpret_cast<uint8_t*>(row.get());
        size_t pj = pi;
        for (uint64_t o = off, left = row_bytes; left > 0; ++pj) {
          const uint64_t n = std::min(left, start[pj + 1] - o);
          if (pieces[pj].host) std::memcpy(d, pieces[pj].host + (o - start[pj]), n);
          else std::memset(d, pieces[pj].fill, n);
          d += n;
          o += n;
          left -= n;
        }
        fn(row.get(), k, 1, xraw, xf.get(), out + r);
        ++r;
      }
    }
  };
  const unsigned want = static_cast<unsigned>(std::min<int64_t>(std::max(1u, threads), runs));
  Pool::instance().run(want, body);
  return true;
}

}  // namespace vgpu::turbo_gemv
