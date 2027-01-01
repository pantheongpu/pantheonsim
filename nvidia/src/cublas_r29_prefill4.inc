// Round 29 part B (patch 0092, docs/qwen4prefill-r29.md): the cuBLAS shim's triangular solves offered to the card's own cuBLAS (turbo with a host GPU,
// VGPU_HOST_GPU_PREFILL4=1, off by default). A part of cublas_api.cpp, after cublas_r26_libs.inc (R26Try, r26_wanted, r26_capturing). trsm and
// trsm_batched make one offer before their host path: when the card takes the call they return at once (B holds the card's result in the simulator's
// memory, or on the card as card-homed memory has it).
#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 29 fold: PREFILL4 on when not set)
#include "vgpu/host_gpu_r29_prefill4.hpp"

namespace {

bool r29p4_wanted() {
  static const bool w = vgpu::hostgpu::r29p4::parse_switch(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_PREFILL4"));
  return w && r26_wanted();
}

// alpha is the value (read in the handle's pointer mode); pa / pb the pointer lists (batched) or null (a, b).
template <class T>
bool r29p4_trsm(R26Try& t, cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, T alpha,
                const void* a, int lda, void* b, int ldb, const std::vector<const T*>* pa = nullptr, const std::vector<T*>* pb = nullptr) {
  using namespace vgpu::hostgpu;
  if (!r29p4_wanted() || t_r26_depth > 0 || !valid(h) || r26_capturing(h)) return false;
  r29p4::R29Trsm x;
  x.side = side; x.uplo = uplo; x.trans = trans; x.diag = diag;
  x.m = m; x.n = n; x.lda = lda; x.ldb = ldb;
  x.type = sizeof(T) == 4 ? kLibF32 : kLibF64;
  x.alpha = static_cast<double>(alpha);
  if (pa) {
    if (!pb || pa->empty() || pa->size() != pb->size()) return false;
    for (size_t i = 0; i < pa->size(); ++i) {
      x.pa.push_back(reinterpret_cast<uint64_t>((*pa)[i]));
      x.pb.push_back(reinterpret_cast<uint64_t>((*pb)[i]));
    }
  } else {
    x.a = reinterpret_cast<uint64_t>(a);
    x.b = reinterpret_cast<uint64_t>(b);
  }
  if (!r29p4::takes(x)) return false;
  LibCall c;
  c.kind = LibCall::kTrsm;
  c.ws = reinterpret_cast<Handle*>(h)->workspace;   // (round 36, patch 0189)
  c.r29 = &x;
  r29p4::regions(x, c.regions);
  c.work = r29p4::work(x);
  c.rows = x.n;
  c.path = kLibBatched;   // (not a sample of the rule: lib_call asks no rule for kTrsm and notes none)
  return t.offer(c);
}

}  // namespace
