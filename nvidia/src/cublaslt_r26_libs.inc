// Round 26 part D (patch 0061, docs/card-libs-r26.md): a cuBLASLt matmul offered to the card's own cuBLASLt (turbo with a host GPU), with the descriptor as
// the program set it: every attribute it set (transposes, epilogue, bias pointer and type, FP8 scale pointers, fast accumulation, ...) is set again on a
// descriptor of the card's library, and the four layouts are made again. A part of cublaslt_api.cpp, before matmul_run (which makes one R26LtTry first).
// Taken: per-tensor (scalar) scales only, epilogues none / ReLU / bias / ReLU + bias / GELU / GELU + bias, column-major layouts, host or device scalars (not
// per-row vectors); no auxiliary output, no block-scaled output, no emulation descriptor. Anything else, or a call the card's library refuses, goes the
// host path as before.
#include "vgpu/host_gpu_r26_libs.hpp"
extern "C" int vgpu_turbo_lib_call_v1(int device, const void* call);
extern "C" void vgpu_turbo_lib_done_v1(int device, int code, int path, long long rows, double work, double seconds);

namespace {

thread_local int t_r26_lt_depth = 0;
std::atomic<uint32_t> g_r26_lt_never{0};   // devices (a bit per ordinal under 32) for which the runtime said -2: no card, libraries off, mode ended

bool r26_lt_wanted() {
  static const bool w = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo" && vgpu::hostgpu::lib_env_flag(std::getenv("VGPU_HOST_GPU_LIBS"), true) &&
           vgpu::hostgpu::lib_env_flag(std::getenv("VGPU_HOST_GPU_LIBS_LT"), true);
  }();
  return w;
}

// (Round 36, patch 0189, vgpu/host_gpu_r36_libsettings.hpp.) The preference a program asked the heuristic with, marked in the algorithm it got, and read back when it
// gives that algorithm to cublasLtMatmul. Only in turbo with the card's libraries on: elsewhere an algorithm stays all zeros.
vgpu::hostgpu::r36ls::Choices& r36ls_choices() {
  static auto* c = new vgpu::hostgpu::r36ls::Choices;   // (never destroyed: a captured call may run at exit)
  return *c;
}
template <class Set>
void r36ls_mark(cublasLtMatmulAlgo_t* algo, const Set& set) {
  static_assert(sizeof *algo == vgpu::hostgpu::r36ls::kAlgoBytes);
  if (r26_lt_wanted()) r36ls_choices().mark(algo, vgpu::hostgpu::r36ls::Attrs(set.begin(), set.end()));
}
vgpu::hostgpu::r36ls::Choice r36ls_choice(const cublasLtMatmulAlgo_t* algo, size_t workspace) {
  vgpu::hostgpu::r36ls::Choice c;
  if (!r26_lt_wanted()) return c;
  c.ws = static_cast<int64_t>(workspace);
  c.how = !algo ? 2 : r36ls_choices().read(algo, &c.prefs) ? 1 : 0;
  return c;
}

struct R26LtTry {
  int code = -1, dev = 0, path = 0;
  long long rows = 1;
  double work = 0;
  bool entered = false;
  std::chrono::steady_clock::time_point t0;
  R26LtTry() = default;
  R26LtTry(const R26LtTry&) = delete;
  R26LtTry& operator=(const R26LtTry&) = delete;
  ~R26LtTry() {
    if (entered) --t_r26_lt_depth;
    if (code == 0 || code == 2 || code == 3)
      vgpu_turbo_lib_done_v1(dev, code, path, rows, work, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  bool offer(vgpu::hostgpu::LibCall& c) {
    if (t_r26_lt_depth > 0) return false;
    ++t_r26_lt_depth;
    entered = true;
    cudaGetDevice(&dev);
    const uint32_t bit = dev >= 0 && dev < 32 ? 1u << dev : 0u;
    if (g_r26_lt_never.load(std::memory_order_relaxed) & bit) return false;
    code = vgpu_turbo_lib_call_v1(dev, &c);
    if (code == -2) {
      g_r26_lt_never.fetch_or(bit, std::memory_order_relaxed);
      code = -1;
    }
    path = c.path;
    rows = c.rows;
    work = c.work;
    t0 = std::chrono::steady_clock::now();
    return code == 1;
  }
};

bool r26_lt_type(int t) {
  using namespace vgpu::hostgpu;
  return t == kLibF16 || t == kLibBf16 || t == kLibF32 || t == kLibE4m3 || t == kLibE5m2;
}

// A layout's matrix (each batch entry; entries that follow each other with no gap as one).
bool r26_layout_regions(const void* p, const MatrixLayout& L, bool read, bool write, std::vector<vgpu::hostgpu::LibRegion>& out) {
  using namespace vgpu::hostgpu;
  if (!p || !L.rows || !L.cols) return false;
  const uint64_t addr = reinterpret_cast<uint64_t>(p);
  const uint64_t eb = lib_elem_bytes(L.type);
  const auto [run, lines] = r39lr::lines_of(L.order == CUBLASLT_ORDER_ROW, L.rows, L.cols);   // (patch 0246)
  if (!eb || L.ld < static_cast<int64_t>(run) || L.batch < 1) return false;
  if (L.batch == 1) {
    out.push_back(lib_matrix(addr, run, lines, static_cast<uint64_t>(L.ld), L.type, read, write));
    return true;
  }
  if (L.batch_stride == L.ld * static_cast<int64_t>(lines)) {
    out.push_back(lib_matrix(addr, run, lines * static_cast<uint64_t>(L.batch), static_cast<uint64_t>(L.ld), L.type, read, write));
    return true;
  }
  if (L.batch_stride <= 0 || (write && L.batch_stride < L.ld * static_cast<int64_t>(lines))) return false;
  for (int32_t i = 0; i < L.batch; ++i)
    out.push_back(lib_matrix(addr + static_cast<uint64_t>(i) * static_cast<uint64_t>(L.batch_stride) * eb, run, lines, static_cast<uint64_t>(L.ld), L.type, read, write));
  return true;
}

bool r26_lt(R26LtTry& t, const MatmulDesc& md, const MatrixLayout& la, const MatrixLayout& lb, const MatrixLayout& lc, const MatrixLayout& ld, const void* alpha,
            const void* A, const void* B, const void* beta, const void* C, void* D, const vgpu::hostgpu::r36ls::Choice& choice) {
  using namespace vgpu::hostgpu;
  if (!r26_lt_wanted() || t_r26_lt_depth > 0 || !alpha || !A || !B || !D) return false;
  if (md.emulation || md.d_out_scale || md.aux || md.aux_amax || md.aux_scale) return false;
  if (md.a_scale_mode != kScaleScalar || md.b_scale_mode != kScaleScalar || md.c_scale_mode != kScaleScalar || md.d_scale_mode != kScaleScalar) return false;
  const int ep = md.epilogue;
  const bool bias = ep == CUBLASLT_EPILOGUE_BIAS || ep == CUBLASLT_EPILOGUE_RELU_BIAS || ep == CUBLASLT_EPILOGUE_GELU_BIAS;
  if (!(ep == CUBLASLT_EPILOGUE_DEFAULT || ep == CUBLASLT_EPILOGUE_RELU || ep == CUBLASLT_EPILOGUE_GELU || bias)) return false;
  for (const MatrixLayout* L : {&la, &lb, &lc, &ld})
    if (!r39lr::order_goes(L->order, L == &la || L == &lb, r39lr::on()) || !r26_lt_type(L->type)) return false;
  if (md.transa != CUBLAS_OP_N && md.transa != CUBLAS_OP_T) return false;
  if (md.transb != CUBLAS_OP_N && md.transb != CUBLAS_OP_T) return false;
  const int pm = md.pointer_mode;
  if (pm != CUBLASLT_POINTER_MODE_HOST && pm != CUBLASLT_POINTER_MODE_DEVICE) return false;
  const size_t sbytes = elem_bytes(md.scale);
  if (!sbytes || sbytes > 16) return false;
  LibCall c;
  c.kind = LibCall::kLt;
  LibLt& L = c.lt;
  L.compute = md.compute;
  L.choice = choice;   // (round 36, patch 0189)
  L.scale = md.scale;
  for (const auto& [attr, bytes] : md.raw) L.attrs.emplace_back(attr, bytes);
  const auto lay = [](const MatrixLayout& x) {
    LibLtLayout y;
    y.type = x.type; y.rows = x.rows; y.cols = x.cols; y.ld = x.ld; y.batch = x.batch; y.stride = x.batch_stride; y.order = x.order;
    return y;
  };
  L.la = lay(la); L.lb = lay(lb); L.lc = lay(lc); L.ld = lay(ld);
  bool read_c = false;
  if (pm == CUBLASLT_POINTER_MODE_HOST) {
    std::memcpy(L.alpha, alpha, sbytes);
    if (beta) std::memcpy(L.beta, beta, sbytes);
    read_c = beta && read_scalar(beta, md.scale, false) != 0.0;
  } else {
    if (!beta) return false;
    L.device_scalars = true;
    L.alpha_dev = reinterpret_cast<uint64_t>(alpha);
    L.beta_dev = reinterpret_cast<uint64_t>(beta);
    LibRegion ra, rb;
    ra.addr = L.alpha_dev; ra.col_bytes = ra.ld_bytes = sbytes;
    rb.addr = L.beta_dev; rb.col_bytes = rb.ld_bytes = sbytes;
    c.regions.push_back(ra);
    c.regions.push_back(rb);
    read_c = true;
  }
  const void* cp = C ? C : D;
  if (read_c && !C) return false;
  L.a = reinterpret_cast<uint64_t>(A);
  L.b = reinterpret_cast<uint64_t>(B);
  L.c = reinterpret_cast<uint64_t>(cp);
  L.d = reinterpret_cast<uint64_t>(D);
  if (!r26_layout_regions(A, la, true, false, c.regions) || !r26_layout_regions(B, lb, true, false, c.regions)) return false;
  if (read_c && cp != D && !r26_layout_regions(cp, lc, true, false, c.regions)) return false;
  if (!r26_layout_regions(D, ld, read_c && cp == D, true, c.regions)) return false;
  const int64_t batch = std::max<int64_t>({la.batch, lb.batch, ld.batch});
  if (bias) {
    if (!md.bias || batch > 1) return false;
    int bt = md.bias_type;
    if (bt == -1) {
      if (ld.type == kLibE4m3 || ld.type == kLibE5m2) return false;
      bt = ld.type;
    }
    if (!lib_elem_bytes(bt)) return false;
    c.regions.push_back(lib_matrix(reinterpret_cast<uint64_t>(md.bias), ld.rows, 1, ld.rows, bt, true, false));
  }
  for (const void* sp : {md.a_scale, md.b_scale, md.c_scale, md.d_scale})
    if (sp) c.regions.push_back(lib_matrix(reinterpret_cast<uint64_t>(sp), 1, 1, 1, kLibF32, true, false));
  if (md.amax_d) c.regions.push_back(lib_matrix(reinterpret_cast<uint64_t>(md.amax_d), 1, 1, 1, kLibF32, true, true));   // (read too: kept as it is if the library leaves it)
  const bool ta = md.transa != CUBLAS_OP_N;
  const double m = static_cast<double>(ld.rows), n = static_cast<double>(ld.cols), k = static_cast<double>(ta ? la.rows : la.cols);
  c.work = m * n * k * static_cast<double>(batch);
  c.rows = static_cast<int64_t>(ld.cols);
  c.path = kLibLt;
  return t.offer(c);
}

}  // namespace
