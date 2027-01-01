// CPU turbo, patch 0042 (round 19, docs/ergo-moe-route.md): the 16-bit products of turbo_gemm16.hpp (patch 0027) with the operator read where
// it lies in device memory instead of copied out of it.
//
// Patch 0027's gemm_tn and gemm_nn take the operator through a callback that copies a piece of it (about 256 KiB) out of device memory with
// cudaMemcpy, for every product: on the mini-Ergo decode that was MemoryManager::read_chunks at 7% of the step and about 66 MB a token
// (docs/ergo-ri.md, "Where the decode goes after the patch"). Here the caller hands over the pieces of the operator's range as patch 0024's
// view gives them (vgpu_turbo_with_device_view_v1: MemoryManager::view_run, 64 KiB chunks, under the API lock a copy would hold), and every line
// of the operator (a row of op(A) for gemm_tn, a column for gemm_nn) that lies whole inside one chunk with bytes of its own is read in place.
// A line that straddles two chunks, lies in a chunk with no bytes of its own (untouched memory reads as zero, a filled chunk as its byte), or
// starts on an odd address is put together in a buffer first, as the copy did for every line.
//
// Same bits as gemm_tn and gemm_nn, by construction: the same kernels are called on the same lines with the same vectors, and
//   gemm_tn: each output is one row kernel's dot product of one line, which depends on that line and the vector only (not on how many lines
//            the call was given, nor on which thread ran it), and the columns meet the four-column kernel or the one-column kernel by their
//            number alone (from the first, in fours), as in gemm_tn;
//   gemm_nn: each output element is one chain of fused multiply-adds in the order of p, stored and reloaded between calls (exact), and the
//            kernel is called on gemm_nn's own segments of columns (so even two NaNs in one step keep the payload gemm_nn keeps).
// tests/unit/test_turbo_gemm16_view.cpp checks both against gemm_tn and gemm_nn bit for bit over random layouts of the pieces.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "vgpu/simd/turbo_gemm16.hpp"
#include "vgpu/simd/turbo_gemv_mt.hpp"
#include "vgpu/runtime/turbo_view.hpp"

namespace vgpu::turbo_gemm16 {

using Piece = turbo_gemv::Piece;

// A run of lines of the operator that lie one after the other, `len` elements each, from `p`: lines first .. first + count - 1.
struct LineRun {
  const uint16_t* p;
  int64_t first, count;
};

// The runs of `lines` lines of `len` 16-bit elements, line i at byte i * pitch * 2 of the bytes `pieces` describe: each line that lies whole in
// one piece with host bytes and starts on an even address is read in place (consecutive such lines of one piece are one run when pitch ==
// len); every other line is put together in `scratch` (consecutive ones are one run there). Every line is in exactly one run, the runs in the
// order of the lines. False when the pieces hold fewer bytes than the lines need.
inline bool line_runs(const Piece* pieces, size_t npieces, int64_t lines, int64_t len, int64_t pitch, std::vector<LineRun>* runs,
                      std::vector<uint16_t>* scratch) {
  runs->clear();
  if (lines <= 0 || len <= 0 || pitch < len || !pieces || !npieces) return false;
  uint64_t total = 0;
  for (size_t i = 0; i < npieces; ++i) total += pieces[i].len;
  const uint64_t line_bytes = uint64_t(len) * 2, pitch_bytes = uint64_t(pitch) * 2;
  if (total < uint64_t(lines - 1) * pitch_bytes + line_bytes) return false;
  // First pass: which lines are assembled (their scratch slot), so scratch is sized once and its pointers stay put.
  struct Plan {
    int64_t line;
    const uint16_t* in_place;   // null: assembled
  };
  thread_local std::vector<Plan> plan;
  plan.clear();
  plan.reserve(size_t(lines));
  size_t pi = 0;
  uint64_t pstart = 0;   // byte offset of pieces[pi]
  int64_t assembled = 0;
  for (int64_t l = 0; l < lines; ++l) {
    const uint64_t off = uint64_t(l) * pitch_bytes;
    while (pi < npieces && pstart + pieces[pi].len <= off) pstart += pieces[pi].len, ++pi;
    const Piece& pc = pieces[pi];
    const uint8_t* at = pc.host ? pc.host + (off - pstart) : nullptr;
    if (at && off + line_bytes <= pstart + pc.len && (reinterpret_cast<uintptr_t>(at) & 1) == 0) {
      plan.push_back({l, reinterpret_cast<const uint16_t*>(at)});
    } else {
      plan.push_back({l, nullptr});
      ++assembled;
    }
  }
  scratch->resize(size_t(assembled) * size_t(len) + 32);
  // Second pass: fill the assembled lines, and cut the runs.
  pi = 0, pstart = 0;
  int64_t slot = 0;
  for (const Plan& e : plan) {
    const uint16_t* p = e.in_place;
    if (!p) {
      uint8_t* dst = reinterpret_cast<uint8_t*>(scratch->data() + size_t(slot) * size_t(len));
      uint64_t off = uint64_t(e.line) * pitch_bytes, left = line_bytes;
      while (pi < npieces && pstart + pieces[pi].len <= off) pstart += pieces[pi].len, ++pi;
      size_t qi = pi;
      uint64_t qstart = pstart;
      while (left) {
        const Piece& pc = pieces[qi];
        const uint64_t in = off - qstart, take = std::min<uint64_t>(left, pc.len - in);
        if (pc.host) std::memcpy(dst, pc.host + in, size_t(take));
        else std::memset(dst, pc.fill, size_t(take));
        dst += take, off += take, left -= take;
        qstart += pc.len, ++qi;
      }
      p = scratch->data() + size_t(slot) * size_t(len);
      ++slot;
    }
    if (!runs->empty()) {
      LineRun& r = runs->back();
      if (r.first + r.count == e.line && r.p + size_t(r.count) * size_t(len) == p) {
        ++r.count;
        continue;
      }
    }
    runs->push_back({p, e.line, 1});
  }
  return true;
}

// gemm_tn's result (bit for bit), the m rows of op(A) (k elements each, row r at element r * lda) read through `pieces`. The rows are shared
// out between threads in blocks of at most a quarter megabyte, as in gemm_tn. False (out unspecified) where gemm_tn would return false, or
// the pieces are short.
template <class PFor>
bool gemm_tn_view(Fmt fmt, int64_t m, int64_t n, int64_t k, int64_t lda, const uint16_t* B, const Piece* pieces, size_t npieces, float* out,
                  int64_t ldo, const Caps& caps, unsigned threads, PFor&& pfor) {
  if (m <= 0 || n <= 0 || k <= 0 || lda < k) return false;
  const turbo_gemv::RowsFn fn = turbo_gemv::pick(fmt, caps);
  if (!fn) return false;
  const Rows4Fn fn4 = pick_rows4(fmt, caps);
  const bool twin = fn4 && n >= 4 && raw_vector(fmt, caps) && detail::twin16_enabled();   // (patch 0054, as in gemm_tn)
  thread_local std::vector<detail::ERange16> tl_xr;
  std::vector<detail::ERange16>& xr = tl_xr;   // (named through a reference: see below)
  if (twin) detail::quad_ranges(B, k, n / 4 * 4, &xr);
  // (thread_local buffers, named through references: a lambda that names a thread_local itself reads the running thread's copy)
  thread_local std::vector<LineRun> tl_runs, tl_items;
  thread_local std::vector<uint16_t> tl_scratch;
  std::vector<LineRun>& runs = tl_runs;
  std::vector<LineRun>& items = tl_items;
  if (!line_runs(pieces, npieces, m, k, lda, &runs, &tl_scratch)) return false;
  const float* xf = nullptr;
  if (!raw_vector(fmt, caps)) {
    std::vector<float>& v = detail::tls_f32(0);
    if (v.size() < size_t(n) * size_t(k) + 16) v.resize(size_t(n) * size_t(k) + 16);
    widen(fmt, B, v.data(), n * k);
    xf = v.data();
  }
  const int64_t sub = std::max<int64_t>(1, detail::kBlockBytes / (k * 2));
  items.clear();
  for (const LineRun& r : runs)
    for (int64_t s0 = 0; s0 < r.count; s0 += sub) items.push_back({r.p + size_t(s0) * size_t(k), r.first + s0, std::min(sub, r.count - s0)});
  run_items(threads, int64_t(items.size()), pfor, [&](int64_t it) {
    const LineRun& b = items[size_t(it)];
    // (round 25: a block of rows read in place off a 64-byte boundary is multiplied from an aligned copy, detail::aligned_rows; the same
    // values. A block of one row read once per column is not worth the copy.)
    const uint16_t* const a = n >= 4 ? detail::aligned_rows(b.p, b.count, k) : b.p;
    int64_t j = 0;
    if (twin) {
      j = n / 4 * 4;
      detail::quads_bf16(fn4, a, k, b.count, B, xr.data(), j, out + b.first, ldo);
    } else if (fn4)
      for (; j + 4 <= n; j += 4) fn4(a, k, b.count, B + j * k, xf ? xf + j * k : nullptr, out + j * ldo + b.first, ldo);
    for (; j < n; ++j) fn(a, k, b.count, B + j * k, xf ? xf + j * k : nullptr, out + j * ldo + b.first);
  });
  return true;
}

// gemm_nn's result (bit for bit), the k columns of op(A) (m elements each, column p at element p * lda) read through `pieces`. The kernel is
// called on the same segments of columns as gemm_nn calls it (from column 0 in steps of `sub`, whatever the threads): the axpy kernel takes
// its columns in fours, and two NaNs meeting in one fused multiply-add keep the payload of the operand the instruction form names first,
// which differs between the four-column body and the one-column tail. A segment whose columns do not lie one after the other in place is put
// together in a buffer first. Threads share out the columns of the output as in gemm_nn; each takes the segments in the order of p.
template <class PFor>
bool gemm_nn_view(Fmt fmt, int64_t m, int64_t n, int64_t k, int64_t lda, const uint16_t* B, const Piece* pieces, size_t npieces, float* out,
                  int64_t ldo, const Caps& caps, unsigned threads, PFor&& pfor) {
  if (m <= 0 || n <= 0 || k <= 0 || lda < m) return false;
  const AxpyFn fn = pick_axpy(fmt, caps);
  if (!fn) return false;
  thread_local std::vector<LineRun> tl_runs, tl_segs;
  thread_local std::vector<uint16_t> tl_scratch, tl_seg_scratch;
  std::vector<LineRun>& runs = tl_runs;   // (named through references: see gemm_tn_view)
  std::vector<LineRun>& segs = tl_segs;
  std::vector<uint16_t>& seg_scratch = tl_seg_scratch;
  if (!line_runs(pieces, npieces, k, m, lda, &runs, &tl_scratch)) return false;
  const int64_t sub = std::max<int64_t>(1, detail::kBlockBytes / (m * 2));
  // The segments: in place where one run holds all their columns, else copied out of the runs (sized first, so the pointers stay put).
  segs.clear();
  int64_t copied = 0;
  {
    size_t ri = 0;
    for (int64_t s0 = 0; s0 < k; s0 += sub) {
      const int64_t sn = std::min(sub, k - s0);
      while (runs[ri].first + runs[ri].count <= s0) ++ri;
      if (runs[ri].first + runs[ri].count >= s0 + sn) segs.push_back({runs[ri].p + size_t(s0 - runs[ri].first) * size_t(m), s0, sn});
      else segs.push_back({nullptr, s0, sn}), copied += sn;
    }
  }
  if (copied) {
    seg_scratch.resize(size_t(copied) * size_t(m) + 32);
    uint16_t* dst = seg_scratch.data();
    size_t ri = 0;
    for (LineRun& g : segs) {
      if (g.p) continue;
      g.p = dst;
      for (int64_t c = g.first; c < g.first + g.count; ++c, dst += m) {
        while (runs[ri].first + runs[ri].count <= c) ++ri;
        std::memcpy(dst, runs[ri].p + size_t(c - runs[ri].first) * size_t(m), size_t(m) * 2);
      }
    }
  }
  std::vector<float>& v = detail::tls_f32(0);
  if (v.size() < size_t(n) * size_t(k) + 16) v.resize(size_t(n) * size_t(k) + 16);
  widen(fmt, B, v.data(), n * k);
  const float* const xf = v.data();
  for (int64_t j = 0; j < n; ++j) std::fill(out + j * ldo, out + j * ldo + m, 0.0f);
  // (patch 0109, NN_ROWS) rows shared out as well when there are fewer columns than threads: the same segments, each call over a run of rows
  const AxpyLdFn fnl = pick_axpy_ld(fmt, caps);
  if (const int64_t rparts = fnl ? nn_row_parts(nn_rows_on(), m, n, k, threads) : 0) {
    nn_rows_products().fetch_add(1, std::memory_order_relaxed);
    pool_items(threads, n * rparts, [&](int64_t it) {
      const int64_t j = it / rparts;
      int64_t i0, i1;
      nn_row_range(m, rparts, it % rparts, &i0, &i1);
      if (i0 >= i1) return;
      for (const LineRun& g : segs) fnl(g.p + i0, i1 - i0, m, g.count, xf + j * k + g.first, out + j * ldo + i0);
    });
    return true;
  }
  const int64_t parts = threads > 1 ? std::min<int64_t>(threads, n) : 1;
  run_items(threads, parts, pfor, [&](int64_t part) {
    const int64_t j0 = part * n / parts, j1 = (part + 1) * n / parts;
    for (const LineRun& g : segs)
      for (int64_t j = j0; j < j1; ++j) fn(g.p, m, g.count, xf + j * k + g.first, out + j * ldo);
  });
  return true;
}

// The switches. VGPU_TURBO_GEMM16_VIEW=0 goes back to the copying pass (debugging, measurements); VGPU_TURBO_GEMM16_TRACE=1 prints at exit how
// many products were read in place, their operator bytes, and how many were not.
struct ViewSwitch {
  bool on = true, trace = false;
  std::atomic<uint64_t> viewed{0}, bytes{0}, declined{0};
  ViewSwitch() {
    if (const char* v = std::getenv("VGPU_TURBO_GEMM16_VIEW"); v && v[0] == '0' && !v[1]) on = false;
    if (const char* v = std::getenv("VGPU_TURBO_GEMM16_TRACE"); v && v[0] == '1' && !v[1]) {
      trace = true;
      std::atexit([] {
        const ViewSwitch& t = view_switch();
        std::fprintf(stderr, "[vgpu] turbo_gemm16: %llu products read in place (%llu operator bytes), %llu not; column quads in the FMA form %llu, "
                     "with vdpbf16ps %llu; row blocks copied to a 64-byte boundary %llu\n",
                     static_cast<unsigned long long>(t.viewed.load()), static_cast<unsigned long long>(t.bytes.load()),
                     static_cast<unsigned long long>(t.declined.load()), static_cast<unsigned long long>(detail::twin16_quads().load()),
                     static_cast<unsigned long long>(detail::dp16_quads().load()), static_cast<unsigned long long>(detail::aligned_blocks().load()));
      });
    }
  }
  static ViewSwitch& view_switch() {
    static ViewSwitch s;
    return s;
  }
};
inline ViewSwitch& view_switch() { return ViewSwitch::view_switch(); }

// out = op(A) * B as gemm_tn (rows: op(A) = A^T, the m rows of k elements at A + r * lda) or gemm_nn (op(A) = A, the k columns of m elements
// at A + p * lda) compute it, with the operator, a device pointer, read in place through vgpu_turbo_with_device_view_v1 (patch 0024): under
// the API lock a cudaMemcpy of the range would hold, so the allocation cannot be freed under the reader. True: `out` holds the result. False:
// nothing was done (the view declined the range, the switch is off, or no kernel applies); the caller copies as before.
template <class PFor>
bool view_products(bool rows, Fmt fmt, int64_t m, int64_t n, int64_t k, int64_t lda, const void* A, const uint16_t* B, float* out,
                   unsigned threads, PFor&& pfor) {
  ViewSwitch& sw = view_switch();
  if (!sw.on || m <= 0 || n <= 0 || k <= 0) return false;
  const int64_t lines = rows ? m : k, len = rows ? k : m;
  if (lda < len) return false;
  const uint64_t span = (uint64_t(lines - 1) * uint64_t(lda) + uint64_t(len)) * 2;
  struct Call {
    bool rows;
    Fmt fmt;
    int64_t m, n, k, lda;
    const uint16_t* B;
    float* out;
    unsigned threads;
    std::remove_reference_t<PFor>* pfor;
    bool ok;
  } c{rows, fmt, m, n, k, lda, B, out, threads, &pfor, false};
  static_assert(sizeof(Piece) == sizeof(vgpu::MemoryManager::ViewPiece));
  const bool used = vgpu_turbo_with_device_view_v1(
      A, static_cast<size_t>(span),
      [](void* ctx, const vgpu::MemoryManager::ViewPiece* vp, size_t count) {
        Call& c = *static_cast<Call*>(ctx);
        thread_local std::vector<Piece> ps;
        ps.resize(count);
        for (size_t i = 0; i < count; ++i) ps[i] = {vp[i].host, vp[i].len, vp[i].fill};
        const Caps& caps = vgpu::simd::turbo::detect();
        c.ok = c.rows ? gemm_tn_view(c.fmt, c.m, c.n, c.k, c.lda, c.B, ps.data(), ps.size(), c.out, c.m, caps, c.threads, *c.pfor)
                      : gemm_nn_view(c.fmt, c.m, c.n, c.k, c.lda, c.B, ps.data(), ps.size(), c.out, c.m, caps, c.threads, *c.pfor);
      },
      &c);
  const bool ok = used && c.ok;
  if (sw.trace) {
    if (ok) sw.viewed.fetch_add(1, std::memory_order_relaxed), sw.bytes.fetch_add(span, std::memory_order_relaxed);
    else sw.declined.fetch_add(1, std::memory_order_relaxed);
  }
  return ok;
}

}  // namespace vgpu::turbo_gemm16
