#include "vgpu/host_gpu_r37_fwspeed.hpp"   // (round 37 part G, patch 0201)
// Round 26 part D (patch 0061, docs/card-libs-r26.md): the cuBLAS shim's products offered to the card's own cuBLAS (turbo with a host GPU).
// A part of cublas_api.cpp (after Handle, scalar and fetch). Each hooked routine makes one R26Try before its host path: when the card takes the call the
// routine returns at once; otherwise the host path runs as before and, when it ends, R26Try tells the runtime what it took (the measured rule) or has it
// compare the two results (VGPU_HOST_GPU_LIBS_VERIFY=1).
#include "vgpu/host_gpu_r26_libs.hpp"
#include "vgpu/host_gpu_r36_cardstay.hpp"   // (round 36 part C4, patch 0166)
#include "vgpu/host_gpu_r37_lane.hpp"       // (round 37 part J, patch 0204)
extern "C" int vgpu_turbo_lane_product_v1(const void* key, const void* A, const void* B, void* C);
extern "C" int vgpu_turbo_lib_call_v1(int device, const void* call);
extern "C" void vgpu_turbo_lib_done_v1(int device, int code, int path, long long rows, double work, double seconds);

namespace {

thread_local int t_r26_depth = 0;   // inside an offered call: the routines it calls on the host are not offered again (a batch as single products)
std::atomic<uint32_t> g_r26_never{0};   // devices (a bit per ordinal under 32) for which the runtime said -2: no card, libraries off, mode ended

// Calls under VGPU_HOST_GPU_LIBS_MIN_WORK multiply-adds (default 65536) are not built at all (the runtime would refuse them).
double r26_min_work() {
  static const double w = [] {
    // (round 30 part I, patch 0108: 0 under VGPU_HOST_GPU_LIBS_SAME unless the variable is set)
    return vgpu::hostgpu::r30ls::min_work(vgpu::hostgpu::r30ls::same_on([](const char* n) -> const char* { return std::getenv(n); }),
                                          std::getenv("VGPU_HOST_GPU_LIBS_MIN_WORK"), 65536.0);
  }();
  return w;
}

bool r26_wanted() {
  static const bool w = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo" && vgpu::hostgpu::lib_env_flag(std::getenv("VGPU_HOST_GPU_LIBS"), true) &&
           vgpu::hostgpu::lib_env_flag(std::getenv("VGPU_HOST_GPU_LIBS_GEMM"), true);
  }();
  return w;
}

struct R26Try {
  int code = -1, dev = 0, path = 0;
  long long rows = 1;
  double work = 0;
  bool entered = false;
  std::chrono::steady_clock::time_point t0;
  R26Try() = default;
  R26Try(const R26Try&) = delete;
  R26Try& operator=(const R26Try&) = delete;
  ~R26Try() {
    if (entered) --t_r26_depth;
    if (code == 0 || code == 2 || code == 3)
      vgpu_turbo_lib_done_v1(dev, code, path, rows, work, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  bool offer(vgpu::hostgpu::LibCall& c) {
    if (t_r26_depth > 0) return false;
    ++t_r26_depth;
    entered = true;
    cudaGetDevice(&dev);
    const uint32_t bit = dev >= 0 && dev < 32 ? 1u << dev : 0u;
    if (g_r26_never.load(std::memory_order_relaxed) & bit) return false;
    code = vgpu_turbo_lib_call_v1(dev, &c);
    if (code == -2) {
      g_r26_never.fetch_or(bit, std::memory_order_relaxed);
      code = -1;
    }
    path = c.path;
    rows = c.rows;
    work = c.work;
    t0 = std::chrono::steady_clock::now();
    return code == 1;
  }
};

bool r26_capturing(cublasHandle_t h) {
  Handle* hh = reinterpret_cast<Handle*>(h);
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  return hh && hh->stream && cudaStreamIsCapturing(hh->stream, &st) == cudaSuccess && st == cudaStreamCaptureStatusActive;
}

// The combinations the card's library is given: 16-bit operands with f32 sums (or f16 sums into f16), and f32 products (any f32 compute type, the handle's
// math mode decides TF32 as it does on a card). Not: int8, double, complex, emulated FP64.
bool r26_types(int at, int bt, int ct, int cp) {
  using namespace vgpu::hostgpu;
  if (at != bt) return false;
  const bool c32 = cp == CUBLAS_COMPUTE_32F || cp == CUBLAS_COMPUTE_32F_PEDANTIC;
  if (at == kLibF16 || at == kLibBf16) {
    if (ct != kLibF16 && ct != kLibBf16 && ct != kLibF32) return false;
    if (c32) return true;
    return at == kLibF16 && ct == kLibF16 && (cp == CUBLAS_COMPUTE_16F || cp == CUBLAS_COMPUTE_16F_PEDANTIC);
  }
  if (at == kLibF32 && ct == kLibF32)
    return c32 || cp == CUBLAS_COMPUTE_32F_FAST_16F || cp == CUBLAS_COMPUTE_32F_FAST_16BF || cp == CUBLAS_COMPUTE_32F_FAST_TF32;
  return false;
}

// alpha and beta as values, in the handle's pointer mode (half under a 16F compute type, else float).
bool r26_scalars(cublasHandle_t h, int cp, const void* alpha, const void* beta, double* a, double* b) {
  if (!alpha || !beta) return false;
  if (cp == CUBLAS_COMPUTE_16F || cp == CUBLAS_COMPUTE_16F_PEDANTIC) {
    *a = __half2float(scalar(h, static_cast<const __half*>(alpha)));
    *b = __half2float(scalar(h, static_cast<const __half*>(beta)));
  } else {
    *a = scalar(h, static_cast<const float*>(alpha));
    *b = scalar(h, static_cast<const float*>(beta));
  }
  return true;
}

int r26_math(cublasHandle_t h) {
  int mm;
  std::memcpy(&mm, &reinterpret_cast<Handle*>(h)->math_mode, sizeof mm);
  return mm;
}

// (round 37 part J, patch 0204, VGPU_HOST_GPU_LAUNCHLANE) A product whose arguments have passed the routine's checks: queued on the card by the launch lane, when it is
// open and has sent one with these settings before. False: nothing was done.
inline bool r37_lane_product(cublasHandle_t h, int ta, int tb, int64_t m, int64_t n, int64_t k, const void* alpha, const void* A, int at, int64_t lda, const void* B, int bt, int64_t ldb,
                             const void* beta, void* C, int ct, int64_t ldc, int cp) {
  if (!vgpu::hostgpu::r37lane::on() || t_r26_depth > 0 || !alpha || !beta || !A || !B || !C) return false;
  const Handle& hh = *reinterpret_cast<Handle*>(h);
  if (hh.pointer_mode != CUBLAS_POINTER_MODE_HOST || cp == CUBLAS_COMPUTE_16F || cp == CUBLAS_COMPUTE_16F_PEDANTIC || ((m | n | k | lda | ldb | ldc) >> 31)) return false;
  vgpu::hostgpu::r37lane::ProductKey key;
  key.ops = vgpu::hostgpu::r37lane::product_ops(ta, tb, r26_math(h));
  key.compute = cp;
  key.types[0] = at, key.types[1] = bt, key.types[2] = ct;
  const int64_t d[6] = {m, n, k, lda, ldb, ldc};
  for (int i = 0; i < 6; ++i) key.dims[i] = static_cast<int32_t>(d[i]);
  std::memcpy(&key.alpha, alpha, 4);
  std::memcpy(&key.beta, beta, 4);
  key.ws = hh.workspace;
  return vgpu_turbo_lane_product_v1(&key, A, B, C) != 0;
}

// (round 31 part C, patch 0114, vgpu/host_gpu_r31_sametf32.hpp) VGPU_HOST_GPU_LIBS_SAME_TF32 and a reduced-precision f32 product: offered at any size.
// (round 33 part C, patch 0123, vgpu/host_gpu_r33_tf32warm.hpp: under VGPU_HOST_GPU_LIBS_TF32_WARM too)
bool r31_same_tf32(int at, int bt, int cp, cublasHandle_t h) {
  static const bool on = vgpu::hostgpu::r31st::on([](const char* n) -> const char* { return std::getenv(n); }) ||
                         vgpu::hostgpu::r33tw::mode([](const char* n) -> const char* { return std::getenv(n); }) != 0 ||
                         (vgpu::hostgpu::r37fw::parts().tf32 && vgpu::hostgpu::r37fw::framework_loaded());   // (patch 0201)
  return on && vgpu::hostgpu::r31st::gemm_reduced(at, bt, cp, r26_math(h));
}

// One hand-over of `gemms` (all of one handle). Fills the regions, the work and the rule's path.
bool r26_offer(R26Try& t, cublasHandle_t h, std::vector<vgpu::hostgpu::LibGemm>&& gemms) {
  using namespace vgpu::hostgpu;
  LibCall c;
  c.kind = LibCall::kGemm;
  c.math_mode = r26_math(h);
  c.ws = reinterpret_cast<Handle*>(h)->workspace;   // (round 36, patch 0189)
  c.gemms = std::move(gemms);
  bool batched = c.gemms.size() > 1;
  for (const LibGemm& g : c.gemms) {
    const double entries = g.pointers() ? static_cast<double>(g.pa.size()) : g.batch;
    c.work += static_cast<double>(g.m) * static_cast<double>(g.n) * static_cast<double>(g.k) * entries;
    batched = batched || entries > 1;
    lib_gemm_regions(g, c.regions);
  }
  const LibGemm& g0 = c.gemms[0];
  c.rows = g0.n;
  c.path = batched ? kLibBatched : g0.atype == kLibF32 ? kLibF32Gemm : g0.n == 1 ? kLibGemv : kLibWide;
  return t.offer(c);
}

// (round 37 part G, patch 0201) A conjugate transpose of a real matrix is its transpose, and every product offered here is of real types: TensorFlow's
// adjoint batched products say C, and stayed on the host.
cublasOperation_t r37_real_op(cublasOperation_t t) { return t == CUBLAS_OP_C && vgpu::hostgpu::r37fw::parts().adjoint ? CUBLAS_OP_T : t; }

// A single, strided or pointer-batched product: the checks every form shares, then the offer.
bool r26_gemm(R26Try& t, cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int64_t m, int64_t n, int64_t k, const void* alpha, const void* A, int at,
              int64_t lda, long long sa, const void* B, int bt, int64_t ldb, long long sb, const void* beta, void* C, int ct, int64_t ldc, long long sc, int batch, int cp,
              int algo, const std::vector<const void*>* pa = nullptr, const std::vector<const void*>* pb = nullptr, const std::vector<void*>* pc = nullptr) {
  if (!r26_wanted() || t_r26_depth > 0 || !valid(h) || m <= 0 || n <= 0 || k <= 0 || batch <= 0) return false;
  ta = r37_real_op(ta), tb = r37_real_op(tb);
  if (ta == CUBLAS_OP_C || tb == CUBLAS_OP_C || !r26_types(at, bt, ct, cp) || r26_capturing(h)) return false;
  if (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX || lda > INT32_MAX || ldb > INT32_MAX || ldc > INT32_MAX) return false;
  if (static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) * batch < r26_min_work() && !vgpu::hostgpu::r36cs::gemm_on() && !r31_same_tf32(at, bt, cp, h)) return false;   // (round 31 part C, patch 0114: not a reduced-precision f32 product under VGPU_HOST_GPU_LIBS_SAME_TF32)
  vgpu::hostgpu::LibGemm g;
  if (!r26_scalars(h, cp, alpha, beta, &g.alpha, &g.beta)) return false;
  g.ta = ta;
  g.tb = tb;
  g.m = m; g.n = n; g.k = k;
  g.atype = at; g.btype = bt; g.ctype = ct; g.compute = cp;
  g.algo = -1;   // (CUBLAS_GEMM_DEFAULT: the program's algorithm numbers are for its own card)
  (void)algo;
  g.lda = lda; g.ldb = ldb; g.ldc = ldc;
  if (pa) {
    if (!pb || !pc || pa->size() != static_cast<size_t>(batch)) return false;
    for (int i = 0; i < batch; ++i) {
      if (!(*pa)[i] || !(*pb)[i] || !(*pc)[i]) return false;
      g.pa.push_back(reinterpret_cast<uint64_t>((*pa)[i]));
      g.pb.push_back(reinterpret_cast<uint64_t>((*pb)[i]));
      g.pc.push_back(reinterpret_cast<uint64_t>((*pc)[i]));
    }
  } else {
    if (!A || !B || !C) return false;
    g.a = reinterpret_cast<uint64_t>(A);
    g.b = reinterpret_cast<uint64_t>(B);
    g.c = reinterpret_cast<uint64_t>(C);
    g.sa = sa; g.sb = sb; g.sc = sc;
    g.batch = batch;
    if (batch > 1 && (sc <= 0 || sc < ldc * n)) return false;   // (entries of C that overlap: as the card, undefined; the host path's order stays)
  }
  std::vector<vgpu::hostgpu::LibGemm> v;
  v.push_back(std::move(g));
  return r26_offer(t, h, std::move(v));
}

// cublasGemmGroupedBatchedEx: one hand-over for every group (one pointer-batched product each). alpha and beta are host arrays (the shim refuses device mode).
template <class I>
bool r26_grouped(R26Try& t, cublasHandle_t h, const cublasOperation_t* ta, const cublasOperation_t* tb, const I* m, const I* n, const I* k, const void* alpha, int at,
                 const I* lda, int bt, const I* ldb, const void* beta, int ct, const I* ldc, I group_count, const I* group_size, int cp,
                 const std::vector<const void*>& a, const std::vector<const void*>& b, const std::vector<void*>& c) {
  using namespace vgpu::hostgpu;
  if (!r26_wanted() || t_r26_depth > 0 || !valid(h) || r26_capturing(h) || !r26_types(at, bt, ct, cp)) return false;
  const bool half = cp == CUBLAS_COMPUTE_16F || cp == CUBLAS_COMPUTE_16F_PEDANTIC;
  const size_t sb = half ? 2 : 4;
  std::vector<LibGemm> gs;
  size_t idx = 0;
  for (I g = 0; g < group_count; ++g) {
    const size_t cnt = static_cast<size_t>(group_size[g]);
    if (cnt == 0) continue;
    if (m[g] <= 0 || n[g] <= 0 || k[g] <= 0 || r37_real_op(ta[g]) == CUBLAS_OP_C || r37_real_op(tb[g]) == CUBLAS_OP_C) return false;
    if (m[g] > INT32_MAX || n[g] > INT32_MAX || k[g] > INT32_MAX || lda[g] > INT32_MAX || ldb[g] > INT32_MAX || ldc[g] > INT32_MAX) return false;
    if (idx + cnt > a.size()) return false;
    LibGemm x;
    const uint8_t* al = static_cast<const uint8_t*>(alpha) + g * sb;
    const uint8_t* be = static_cast<const uint8_t*>(beta) + g * sb;
    if (half) {
      __half ha, hb;
      std::memcpy(&ha, al, 2);
      std::memcpy(&hb, be, 2);
      x.alpha = __half2float(ha);
      x.beta = __half2float(hb);
    } else {
      float fa, fb;
      std::memcpy(&fa, al, 4);
      std::memcpy(&fb, be, 4);
      x.alpha = fa;
      x.beta = fb;
    }
    x.ta = r37_real_op(ta[g]); x.tb = r37_real_op(tb[g]);
    x.m = m[g]; x.n = n[g]; x.k = k[g];
    x.atype = at; x.btype = bt; x.ctype = ct; x.compute = cp; x.algo = -1;
    x.lda = lda[g]; x.ldb = ldb[g]; x.ldc = ldc[g];
    for (size_t i = idx; i < idx + cnt; ++i) {
      if (!a[i] || !b[i] || !c[i]) return false;
      x.pa.push_back(reinterpret_cast<uint64_t>(a[i]));
      x.pb.push_back(reinterpret_cast<uint64_t>(b[i]));
      x.pc.push_back(reinterpret_cast<uint64_t>(c[i]));
    }
    idx += cnt;
    gs.push_back(std::move(x));
  }
  if (gs.empty()) return false;
  return r26_offer(t, h, std::move(gs));
}

}  // namespace
