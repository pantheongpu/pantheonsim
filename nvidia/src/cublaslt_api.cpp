// libvgpucublasLt — VirtualGPU's implementation of the cuBLASLt API.
//
// cuBLASLt is the descriptor-based matmul interface that modern frameworks
// prefer over the classic cuBLAS calls, so supporting it matters as much as
// cuBLAS itself. The descriptors are opaque handles here, and the arithmetic
// reuses the same host-side GEMM the cuBLAS shim uses -- see nvidia/docs/cublas.md
// for why library math runs on the host rather than through the interpreter.
//
// Types: fp32, fp64, fp16, bf16 and both fp8 formats, in any mix cuBLASLt
// defines, accumulated in double and rounded once into D. FP8 follows the
// documented scaling: D = scaleD * (alpha * scaleA * scaleB * op(A) op(B) +
// beta * scaleC * C), with the absolute maximum of D before scaleD written to
// AMAX_D, and scaleA/scaleB either scalars or, in the outer-vector mode
// torch._scaled_mm uses for rowwise scaling, one per row of op(A) and one per
// column of op(B).
//
// Epilogues -- bias, ReLU and GELU, their auxiliary outputs, and the
// backward ones (DRELU, DGELU, the bias gradients) -- follow the documented
// semantics and an RTX 3060's measured behaviour (see "epilogues" below).
// FP8 is refused as an NVIDIA L4 (sm_89) and an RTX 3060 (sm_86) refuse it, descriptor by
// descriptor, and its arithmetic and epilogues reproduce the L4's (nvidia/docs/lowprec.md,
// nvidia/tests/data/lowprec/lt.*.txt). From sm_90 the kernel table, the FP32-scale modes, the
// auxiliary output's scale and amax and the block-scaled FP8 and FP4 modes (VEC16_UE4M3,
// VEC32_UE8M0, VEC128_32F, BLK128x128_32F, PER_BATCH_SCALAR_32F and the packed
// VEC128/VEC32_MN_K4_UE8M0) are implemented from NVIDIA's documentation alone: no Hopper or
// Blackwell GPU was available, so they are documentation-derived, not card-verified.
// Anything not implemented returns CUBLAS_STATUS_NOT_SUPPORTED so a caller
// falls back rather than receiving a plausible wrong answer.
#include <chrono>
#include <cublasLt.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <type_traits>
#include <vector>

#include <cuda_runtime.h>

#include "gemm_tensor_sum.hpp"
#include "gemm_input_rounding.hpp"
#include "host_gemm.hpp"
#include "vgpu/profiling.hpp"
#include "enum_value.hpp"
#include "vgpu/runtime/capture.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_gemm16.hpp"
#include "vgpu/simd/turbo_gemm16_view.hpp"
#include "vgpu/simd/turbo_amx.hpp"   // (patch 0109)
#include "vgpu/host_gpu_cardops.hpp"
#include <atomic>

#include "vgpu/host_gpu_r26_libs.hpp"   // (round 26 part D)
#include "vgpu/host_gpu_r39_ltrow.hpp"   // (round 39 part f, patch 0246)
#include "vgpu/host_gpu_r38_ltqueue.hpp"   // (round 38 part Z, patch 0235)

extern "C" int vgpu_turbo_stream_wait_sim_v1(void* stream);   // (runtime_api.cpp, round 30 part F: the simulator's work on the stream only)
extern "C" int vgpu_turbo_card_op_v1(int device, const void* op);
extern "C" void vgpu_turbo_note_host_v1(int device, int path, long long rows, double work, double seconds);   // round 18 (runtime_api.cpp)

namespace {

bool quiet() {
  const char* q = std::getenv("VGPU_QUIET");
  return q && q[0] == '1';
}
bool trace() {
  const char* t = std::getenv("VGPU_TRACE");
  return t && t[0] == '1';
}

struct LtHandle { int dummy = 0; };

// The scale modes arrived in CUDA 12.8's header; hosted CI builds against
// 12.0, so they are named by value here.
constexpr int kAScaleMode = 31, kBScaleMode = 32, kCScaleMode = 33, kDScaleMode = 34;
constexpr int32_t kScaleScalar = 0, kScaleOuterVec = 3;

// Attribute numbers newer than the oldest header this builds against (CUDA
// 12.0's), named by value.
constexpr int kDOutScalePointer = 36, kDOutScaleMode = 37, kEmulationDescriptor = 38;
// The block-scaled modes (cublasLtMatmulMatrixScale_t, CUDA 12.8) and the
// narrow types they come with (library_types.h, CUDA 12.8).
constexpr int32_t kScaleVec16UE4M3 = 1, kScaleVec32UE8M0 = 2, kScaleVec128 = 4, kScaleBlk128x128 = 5;
// Newer than CUDA 13.2's header: one scalar per batch (13.2, experimental) and the UE8M0 modes whose scales are
// packed four to a 32-bit word along K (cuBLAS 13.8's header), 128 or 32 elements to a scale.
constexpr int32_t kScalePerBatch = 6, kScaleMnK4_128 = 12, kScaleMnK4_32 = 13;
constexpr int kTypeUE8M0 = 30, kTypeFP4 = 33;

struct MatmulDesc {
  // The enumerated settings are kept as the integers the caller passed: a
  // caller's value need not be one the enum declares (an FP4 type under
  // CUDA 12.0's header, or a deliberately bad one), and loading such a value
  // as the enum type is undefined. Each is checked as an integer.
  int32_t compute = CUBLAS_COMPUTE_32F;
  int32_t scale = CUDA_R_32F;
  int32_t transa = CUBLAS_OP_N, transb = CUBLAS_OP_N;
  int32_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
  const void* bias = nullptr;
  int32_t bias_type = -1;  // -1: the default, which depends on D's type
  int32_t pointer_mode = CUBLASLT_POINTER_MODE_HOST;
  const void *a_scale = nullptr, *b_scale = nullptr, *c_scale = nullptr, *d_scale = nullptr;
  void* amax_d = nullptr;
  const void* aux_scale = nullptr;
  void* aux_amax = nullptr;
  int32_t a_scale_mode = kScaleScalar, b_scale_mode = kScaleScalar;
  int32_t c_scale_mode = kScaleScalar, d_scale_mode = kScaleScalar;
  int8_t fast_accum = 0;
  // The epilogue's auxiliary buffer: ReLU's bit mask or GELU's input.
  void* aux = nullptr;
  int64_t aux_ld = 0, aux_batch_stride = 0, bias_batch_stride = 0;
  int32_t aux_type = -1;   // -1: D's type
  // Block-scaled output: where the scales D's quantization computes go.
  void* d_out_scale = nullptr;
  int32_t d_out_scale_mode = kScaleScalar;
  // CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR (38): a cublasLtEmulationDesc_t, or NULL.
  const void* emulation = nullptr;
  // Every attribute as last set, for cublasLtMatmulDescGetAttribute.
  std::map<int, std::vector<uint8_t>> raw;
};

struct MatrixLayout {
  int32_t type = CUDA_R_32F;   // as the caller passed it; see MatmulDesc
  uint64_t rows = 0, cols = 0;
  int64_t ld = 0;
  int32_t batch = 1;
  int64_t batch_stride = 0;
  int32_t order = CUBLASLT_ORDER_COL;
};

struct Preference {
  std::map<int32_t, std::vector<uint8_t>> set;   // the attributes as set (round 36, patch 0189: for the card's own heuristic)
};

std::mutex g_mu;
std::set<void*> g_live;

template <class T>
T* track(T* p) {
  std::lock_guard<std::mutex> lock(g_mu);
  g_live.insert(p);
  return p;
}
bool known(const void* p) {
  std::lock_guard<std::mutex> lock(g_mu);
  return p && g_live.count(const_cast<void*>(p));
}
void untrack(void* p) {
  std::lock_guard<std::mutex> lock(g_mu);
  g_live.erase(p);
}

template <class T>
std::vector<T> fetch(const void* dev, size_t n) {
  std::vector<T> h(n);
  if (n) cudaMemcpy(h.data(), dev, n * sizeof(T), cudaMemcpyDeviceToHost);
  return h;
}
template <class T>
void store(void* dev, const std::vector<T>& h) {
  if (!h.empty()) cudaMemcpy(dev, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
}
inline size_t idx(int64_t r, int64_t c, int64_t ld) { return static_cast<size_t>(c) * ld + r; }

float gelu(float x) {
  // The tanh approximation, which is what frameworks use for this epilogue.
  const float k = 0.7978845608f;  // sqrt(2/pi)
  return 0.5f * x * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
}

}  // namespace

#define VGPU_EXPORT extern "C" __attribute__((visibility("default")))

/* ---- lifecycle ---- */

VGPU_EXPORT cublasStatus_t cublasLtCreate(cublasLtHandle_t* h) {
  if (!h) return CUBLAS_STATUS_INVALID_VALUE;
  *h = reinterpret_cast<cublasLtHandle_t>(track(new LtHandle()));
  if (!quiet()) std::fprintf(stderr, "[vgpu] cuBLASLt handle created (host-computed)\n");
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtDestroy(cublasLtHandle_t h) {
  if (!known(h)) return CUBLAS_STATUS_NOT_INITIALIZED;
  untrack(h);
  delete reinterpret_cast<LtHandle*>(h);
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT size_t cublasLtGetVersion(void) { return CUBLAS_VERSION; }
VGPU_EXPORT size_t cublasLtGetCudartVersion(void) { return 13000; }
VGPU_EXPORT const char* cublasLtGetStatusName(cublasStatus_t s) {
  return s == CUBLAS_STATUS_SUCCESS ? "CUBLAS_STATUS_SUCCESS" : "CUBLAS_STATUS_ERROR";
}

/* ---- logging ----
 * The library's API-trace logger. The simulator's cuBLASLt has no trace of its
 * own to write, so these take and keep the settings, refusing what an RTX
 * 3060's cuBLASLt refuses (a level outside 0 to 6); nothing is ever logged. */

namespace {
struct LtLogger {
  std::mutex mu;
  int level = 0;
  int mask = 0;
  bool disabled = false;
  cublasLtLoggerCallback_t callback = nullptr;
  FILE* file = nullptr;
  bool owns_file = false;
};
LtLogger& lt_logger() {
  static LtLogger l;
  return l;
}
void set_log_file(LtLogger& l, FILE* f, bool owns) {
  if (l.owns_file && l.file) std::fclose(l.file);
  l.file = f;
  l.owns_file = owns;
}
}  // namespace

VGPU_EXPORT cublasStatus_t cublasLtLoggerSetCallback(cublasLtLoggerCallback_t callback) {
  auto& l = lt_logger();
  std::lock_guard<std::mutex> g(l.mu);
  l.callback = callback;
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtLoggerSetFile(FILE* file) {
  auto& l = lt_logger();
  std::lock_guard<std::mutex> g(l.mu);
  set_log_file(l, file, false);
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtLoggerOpenFile(const char* path) {
  if (!path) return CUBLAS_STATUS_SUCCESS;  // as the card's library answers
  FILE* f = std::fopen(path, "w");
  if (!f) return CUBLAS_STATUS_INVALID_VALUE;
  auto& l = lt_logger();
  std::lock_guard<std::mutex> g(l.mu);
  set_log_file(l, f, true);
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtLoggerSetLevel(int level) {
  if (level < 0 || level > 6) return CUBLAS_STATUS_INVALID_VALUE;
  auto& l = lt_logger();
  std::lock_guard<std::mutex> g(l.mu);
  l.level = level;
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtLoggerSetMask(int mask) {
  auto& l = lt_logger();
  std::lock_guard<std::mutex> g(l.mu);
  l.mask = mask;
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtLoggerForceDisable(void) {
  auto& l = lt_logger();
  std::lock_guard<std::mutex> g(l.mu);
  l.disabled = true;
  return CUBLAS_STATUS_SUCCESS;
}

/* ---- descriptors ---- */

VGPU_EXPORT cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* d,
                                                    cublasComputeType_t compute,
                                                    cudaDataType scale) {
  if (!d) return CUBLAS_STATUS_INVALID_VALUE;
  auto* m = new MatmulDesc();
  m->compute = enum_value(compute);
  m->scale = enum_value(scale);
  *d = reinterpret_cast<cublasLtMatmulDesc_t>(track(m));
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) {
  if (!known(d)) return CUBLAS_STATUS_NOT_INITIALIZED;
  untrack(d);
  delete reinterpret_cast<MatmulDesc*>(d);
  return CUBLAS_STATUS_SUCCESS;
}
// The caller declares how many bytes its buffer holds, and these entry points
// used to ignore that and copy a fixed width either way -- reading past a
// caller's buffer on set, writing past it on get. The size is part of the
// contract, so it is checked.
namespace {
// The width of each attribute this library reads, and its default (what
// cublasLtMatmulDescGetAttribute answers before a set).
struct AttrInfo {
  size_t bytes;
  int64_t def;
};
bool attr_info(int attr, AttrInfo* out) {
  switch (attr) {
    case CUBLASLT_MATMUL_DESC_POINTER_MODE: case CUBLASLT_MATMUL_DESC_TRANSA: case CUBLASLT_MATMUL_DESC_TRANSB:
    case CUBLASLT_MATMUL_DESC_TRANSC: case CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET:
    case kAScaleMode: case kBScaleMode: case kCScaleMode: case kDScaleMode: case 35: case kDOutScaleMode:
      *out = {sizeof(int32_t), 0}; return true;
    case CUBLASLT_MATMUL_DESC_FILL_MODE: *out = {sizeof(int32_t), CUBLAS_FILL_MODE_FULL}; return true;
    case CUBLASLT_MATMUL_DESC_EPILOGUE: *out = {sizeof(uint32_t), CUBLASLT_EPILOGUE_DEFAULT}; return true;
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE: case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE:
      *out = {sizeof(int32_t), -1}; return true;
    case CUBLASLT_MATMUL_DESC_FAST_ACCUM: *out = {sizeof(int8_t), 0}; return true;
    case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD:
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE: case CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE:
      *out = {sizeof(int64_t), 0}; return true;
    case CUBLASLT_MATMUL_DESC_BIAS_POINTER: case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER:
    case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER:
    case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER: case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER:
    case CUBLASLT_MATMUL_DESC_AMAX_D_POINTER: case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER:
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_AMAX_POINTER: case kDOutScalePointer: case kEmulationDescriptor:
      *out = {sizeof(void*), 0}; return true;
    default: return false;
  }
}
}  // namespace

VGPU_EXPORT cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t d,
                                                          cublasLtMatmulDescAttributes_t attr,
                                                          const void* buf, size_t bytes) {
  if (!known(d) || !buf) return CUBLAS_STATUS_INVALID_VALUE;
  auto* m = reinterpret_cast<MatmulDesc*>(d);
  const int a = enum_value(attr);   // attributes newer than the header are not its values
  AttrInfo info;
  if (!attr_info(a, &info)) return CUBLAS_STATUS_SUCCESS;   // attributes not modelled are inert
  if (bytes < info.bytes || (a == kEmulationDescriptor && bytes != info.bytes)) return CUBLAS_STATUS_INVALID_VALUE;
  auto take = [&](void* field) { std::memcpy(field, buf, info.bytes); };
  switch (a) {
    case CUBLASLT_MATMUL_DESC_TRANSA: take(&m->transa); break;
    case CUBLASLT_MATMUL_DESC_TRANSB: take(&m->transb); break;
    case CUBLASLT_MATMUL_DESC_EPILOGUE: take(&m->epilogue); break;
    case CUBLASLT_MATMUL_DESC_BIAS_POINTER: take(&m->bias); break;
    case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: take(&m->bias_type); break;
    case CUBLASLT_MATMUL_DESC_POINTER_MODE: take(&m->pointer_mode); break;
    case CUBLASLT_MATMUL_DESC_FAST_ACCUM: take(&m->fast_accum); break;   // accumulation is exact here either way
    case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: take(&m->a_scale); break;
    case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: take(&m->b_scale); break;
    case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER: take(&m->c_scale); break;
    case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER: take(&m->d_scale); break;
    case CUBLASLT_MATMUL_DESC_AMAX_D_POINTER: take(&m->amax_d); break;
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER: take(&m->aux_scale); break;
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_AMAX_POINTER: take(&m->aux_amax); break;
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER: take(&m->aux); break;
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD: take(&m->aux_ld); break;
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE: take(&m->aux_batch_stride); break;
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE: take(&m->aux_type); break;
    case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: take(&m->bias_batch_stride); break;
    case kAScaleMode: take(&m->a_scale_mode); break;
    case kBScaleMode: take(&m->b_scale_mode); break;
    case kCScaleMode: take(&m->c_scale_mode); break;
    case kDScaleMode: take(&m->d_scale_mode); break;
    case kDOutScalePointer: take(&m->d_out_scale); break;
    case kDOutScaleMode: take(&m->d_out_scale_mode); break;
    case kEmulationDescriptor: take(&m->emulation); break;
    default: break;
  }
  const auto* b = static_cast<const uint8_t*>(buf);
  m->raw[a].assign(b, b + info.bytes);
  return CUBLAS_STATUS_SUCCESS;
}
// What was set, or the attribute's default; the compute and scale types are
// the descriptor's own. With a NULL buffer and zero size it answers the size
// in sizeWritten, as the API documents.
VGPU_EXPORT cublasStatus_t cublasLtMatmulDescGetAttribute(cublasLtMatmulDesc_t d,
                                                          cublasLtMatmulDescAttributes_t attr,
                                                          void* buf, size_t bytes,
                                                          size_t* written) {
  if (!known(d)) return CUBLAS_STATUS_INVALID_VALUE;
  auto* m = reinterpret_cast<MatmulDesc*>(d);
  const int a = enum_value(attr);
  std::vector<uint8_t> v;
  AttrInfo info;
  if (a == CUBLASLT_MATMUL_DESC_COMPUTE_TYPE || a == CUBLASLT_MATMUL_DESC_SCALE_TYPE) {
    const int32_t t = a == CUBLASLT_MATMUL_DESC_COMPUTE_TYPE ? m->compute : m->scale;
    v.assign((const uint8_t*)&t, (const uint8_t*)&t + sizeof t);
  } else if (m->raw.count(a)) {
    v = m->raw[a];
  } else if (attr_info(a, &info)) {
    v.assign(info.bytes, 0);
    std::memcpy(v.data(), &info.def, info.bytes);   // little-endian: the low bytes hold the value
  } else {
    return CUBLAS_STATUS_NOT_SUPPORTED;   // rather than a plausible wrong value
  }
  if (written) *written = v.size();
  if (!buf) return bytes == 0 && written ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
  if (bytes < v.size()) return CUBLAS_STATUS_INVALID_VALUE;
  std::memcpy(buf, v.data(), v.size());
  return CUBLAS_STATUS_SUCCESS;
}

/* ---- cublasLtEmulationDesc_t ----
   The settings of floating-point emulation (cublasLt.h, CUDA 13), held in a
   64-byte opaque structure that the caller may allocate itself
   (cublasLtEmulationDescInit). Measured on an RTX 3060 (cuBLAS 13.0): the
   defaults are strategy 0, special values 0xFFFF, mantissa control 0, max
   mantissa bit count 0, offset 0 and a NULL bit count pointer (8 bytes,
   the others 4); a buffer of the wrong size, a NULL buffer and an unknown
   attribute are INVALID_VALUE; a size query (size 0, NULL buffer) needs a
   sizeWritten; no value is range-checked when it is set -- a strategy of 7 or
   a mantissa control of 5 is taken. cublasLtMatmul checks them: a descriptor
   on a matmul whose compute type is not an emulated one (CUBLAS_COMPUTE_64F
   with one set), or with a negative max mantissa bit count, is INVALID_VALUE.
   NVIDIA's matmul did not emulate with the descriptor on that card (the bit
   count pointer stayed untouched, the result was the plain one), so neither
   does this one. */
// CUDA 13's header declares these with its own types; CUDA 12's declares nothing.
#if CUBLAS_VER_MAJOR >= 13
using vgpu_emu_desc = cublasLtEmulationDesc_t;
using vgpu_emu_attr = cublasLtEmulationDescAttributes_t;
#else
using vgpu_emu_desc = void*;
using vgpu_emu_attr = int;
#endif
namespace {
constexpr uint64_t kEmulationMagic = 0x564755454d553031ULL;   // "VGUEMU01"
struct EmulationDesc {
  uint64_t magic = kEmulationMagic;
  int32_t strategy = 0, special_values = 0xFFFF, mantissa_control = 0, max_bits = 0, bit_offset = 0;
  int32_t* bit_count_pointer = nullptr;
};
static_assert(sizeof(EmulationDesc) <= 64, "an emulation descriptor must fit cublasLtEmulationDescOpaque_t");
bool emulation_known(const void* p) {
  return p && (known(p) || reinterpret_cast<const EmulationDesc*>(p)->magic == kEmulationMagic);
}
}  // namespace

VGPU_EXPORT cublasStatus_t cublasLtEmulationDescInit_internal(vgpu_emu_desc d, size_t size) {
  if (!d) return CUBLAS_STATUS_INVALID_VALUE;
  if (size < 64) return CUBLAS_STATUS_ALLOC_FAILED;
  new (d) EmulationDesc();
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtEmulationDescCreate(vgpu_emu_desc* d) {
  if (!d) return CUBLAS_STATUS_INVALID_VALUE;
  *d = reinterpret_cast<vgpu_emu_desc>(track(new EmulationDesc()));
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtEmulationDescDestroy(vgpu_emu_desc d) {
  if (known(d)) {
    untrack(d);
    delete reinterpret_cast<EmulationDesc*>(d);
  }
  return CUBLAS_STATUS_SUCCESS;
}
namespace {
// An attribute's field and width: 0 to 4 are int32, 5 a pointer.
bool emulation_field(EmulationDesc* e, int attr, void** field, size_t* bytes) {
  switch (attr) {
    case 0: *field = &e->strategy; *bytes = 4; return true;
    case 1: *field = &e->special_values; *bytes = 4; return true;
    case 2: *field = &e->mantissa_control; *bytes = 4; return true;
    case 3: *field = &e->max_bits; *bytes = 4; return true;
    case 4: *field = &e->bit_offset; *bytes = 4; return true;
    case 5: *field = &e->bit_count_pointer; *bytes = sizeof(void*); return true;
    default: return false;
  }
}
}  // namespace
VGPU_EXPORT cublasStatus_t cublasLtEmulationDescSetAttribute(vgpu_emu_desc d, vgpu_emu_attr attr, const void* buf, size_t bytes) {
  if (!emulation_known(d) || !buf) return CUBLAS_STATUS_INVALID_VALUE;
  void* field;
  size_t width;
  if (!emulation_field(reinterpret_cast<EmulationDesc*>(d), enum_value(attr), &field, &width) || bytes != width)
    return CUBLAS_STATUS_INVALID_VALUE;
  std::memcpy(field, buf, width);
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtEmulationDescGetAttribute(vgpu_emu_desc d, vgpu_emu_attr attr, void* buf, size_t bytes, size_t* written) {
  if (!emulation_known(d)) return CUBLAS_STATUS_INVALID_VALUE;
  void* field;
  size_t width;
  if (!emulation_field(reinterpret_cast<EmulationDesc*>(d), enum_value(attr), &field, &width)) return CUBLAS_STATUS_INVALID_VALUE;
  if (bytes == 0) {
    if (!written) return CUBLAS_STATUS_INVALID_VALUE;
    *written = width;
    return CUBLAS_STATUS_SUCCESS;
  }
  if (!buf || bytes != width) return CUBLAS_STATUS_INVALID_VALUE;
  std::memcpy(buf, field, width);
  if (written) *written = width;
  return CUBLAS_STATUS_SUCCESS;
}

VGPU_EXPORT cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* l, cudaDataType type,
                                                      uint64_t rows, uint64_t cols, int64_t ld) {
  if (!l) return CUBLAS_STATUS_INVALID_VALUE;
  auto* m = new MatrixLayout();
  m->type = enum_value(type);
  m->rows = rows;
  m->cols = cols;
  m->ld = ld;
  *l = reinterpret_cast<cublasLtMatrixLayout_t>(track(m));
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) {
  if (!known(l)) return CUBLAS_STATUS_NOT_INITIALIZED;
  untrack(l);
  delete reinterpret_cast<MatrixLayout*>(l);
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t l,
                                                            cublasLtMatrixLayoutAttribute_t attr,
                                                            const void* buf, size_t) {
  if (!known(l) || !buf) return CUBLAS_STATUS_INVALID_VALUE;
  auto* m = reinterpret_cast<MatrixLayout*>(l);
  if (attr == CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT) std::memcpy(&m->batch, buf, sizeof(int32_t));
  else if (attr == CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET)
    std::memcpy(&m->batch_stride, buf, sizeof(int64_t));
  else if (attr == CUBLASLT_MATRIX_LAYOUT_ORDER) {
    std::memcpy(&m->order, buf, sizeof(int32_t));
    if (m->order != CUBLASLT_ORDER_COL && m->order != CUBLASLT_ORDER_ROW) return CUBLAS_STATUS_NOT_SUPPORTED;
  } else if (attr == CUBLASLT_MATRIX_LAYOUT_TYPE) std::memcpy(&m->type, buf, sizeof(int32_t));
  else if (attr == CUBLASLT_MATRIX_LAYOUT_ROWS) std::memcpy(&m->rows, buf, sizeof(uint64_t));
  else if (attr == CUBLASLT_MATRIX_LAYOUT_COLS) std::memcpy(&m->cols, buf, sizeof(uint64_t));
  else if (attr == CUBLASLT_MATRIX_LAYOUT_LD) std::memcpy(&m->ld, buf, sizeof(int64_t));
  return CUBLAS_STATUS_SUCCESS;
}
// Every attribute answers for itself; this used to return the batch count
// whatever was asked.
VGPU_EXPORT cublasStatus_t cublasLtMatrixLayoutGetAttribute(cublasLtMatrixLayout_t l,
                                                            cublasLtMatrixLayoutAttribute_t attr,
                                                            void* buf, size_t bytes, size_t* written) {
  if (!known(l)) return CUBLAS_STATUS_INVALID_VALUE;
  const auto* m = reinterpret_cast<MatrixLayout*>(l);
  auto give = [&](const void* v, size_t n) {
    if (written) *written = n;
    if (!buf) return bytes == 0 ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
    if (bytes < n) return CUBLAS_STATUS_INVALID_VALUE;
    std::memcpy(buf, v, n);
    return CUBLAS_STATUS_SUCCESS;
  };
  const int32_t type = m->type;
  switch (attr) {
    case CUBLASLT_MATRIX_LAYOUT_TYPE: return give(&type, sizeof type);
    case CUBLASLT_MATRIX_LAYOUT_ORDER: return give(&m->order, sizeof m->order);
    case CUBLASLT_MATRIX_LAYOUT_ROWS: return give(&m->rows, sizeof m->rows);
    case CUBLASLT_MATRIX_LAYOUT_COLS: return give(&m->cols, sizeof m->cols);
    case CUBLASLT_MATRIX_LAYOUT_LD: return give(&m->ld, sizeof m->ld);
    case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: return give(&m->batch, sizeof m->batch);
    case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: return give(&m->batch_stride, sizeof m->batch_stride);
    default: return CUBLAS_STATUS_NOT_SUPPORTED;
  }
}

VGPU_EXPORT cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* p) {
  if (!p) return CUBLAS_STATUS_INVALID_VALUE;
  *p = reinterpret_cast<cublasLtMatmulPreference_t>(track(new Preference()));
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) {
  if (!known(p)) return CUBLAS_STATUS_NOT_INITIALIZED;
  untrack(p);
  delete reinterpret_cast<Preference*>(p);
  return CUBLAS_STATUS_SUCCESS;
}
VGPU_EXPORT cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t p,
                                                                cublasLtMatmulPreferenceAttributes_t attr,
                                                                const void* buf, size_t size) {
  if (known(p) && buf && size && size <= 64) {   // (round 36, patch 0189)
    const auto* b = static_cast<const uint8_t*>(buf);
    int32_t a;
    std::memcpy(&a, &attr, sizeof a);
    reinterpret_cast<Preference*>(p)->set[a].assign(b, b + size);
  }
  return CUBLAS_STATUS_SUCCESS;
}

/* ---- the matmul itself ---- */

namespace {

// Element conversions for every type a cuBLASLt matmul takes, by hand so the
// library needs no CUDA half or fp8 header on the host side.
double from_bits_fp8(uint8_t b, bool e4m3) {
  const int sign = b >> 7;
  const int ebits = e4m3 ? 4 : 5, mbits = e4m3 ? 3 : 2, bias = e4m3 ? 7 : 15;
  const int e = (b >> mbits) & ((1 << ebits) - 1), m = b & ((1 << mbits) - 1);
  double v;
  if (e4m3 && e == 15 && m == 7) v = NAN;  // E4M3 has no infinity, one NaN
  else if (!e4m3 && e == 31) v = m ? NAN : INFINITY;
  else if (e == 0) v = std::ldexp((double)m, 1 - bias - mbits);
  else v = std::ldexp((double)(m | (1 << mbits)), e - bias - mbits);
  return sign ? -v : v;
}
// Round to nearest even, saturating to the largest finite value as cuBLASLt's
// FP8 outputs do (448 for E4M3, 57344 for E5M2).
uint8_t to_bits_fp8(double v, bool e4m3) {
  const int mbits = e4m3 ? 3 : 2, bias = e4m3 ? 7 : 15;
  const double maxv = e4m3 ? 448.0 : 57344.0;
  if (std::isnan(v)) return 0x7f;  // the canonical NaN of both formats
  const uint8_t sign = std::signbit(v) ? 0x80 : 0;
  double a = std::fabs(v);
  if (a >= maxv) return sign | (e4m3 ? 0x7e : 0x7b);
  int e;
  std::frexp(a, &e);  // a = f * 2^e, f in [0.5, 1)
  int exp = e - 1;    // a = 1.x * 2^exp
  const int emin = 1 - bias;
  if (exp < emin) exp = emin;  // subnormal range: fixed quantum
  const double quantum = std::ldexp(1.0, exp - mbits);
  double q = std::nearbyint(a / quantum);  // default rounding: to nearest even
  double r = q * quantum;
  if (r >= maxv) return sign | (e4m3 ? 0x7e : 0x7b);
  if (r == 0) return sign;
  int re;
  std::frexp(r, &re);
  int rexp = re - 1;
  if (rexp < emin) {  // subnormal
    return sign | (uint8_t)(int)(r / std::ldexp(1.0, emin - mbits));
  }
  const int mant = (int)(r / std::ldexp(1.0, rexp - mbits)) - (1 << mbits);
  return sign | (uint8_t)(((rexp + bias) << mbits) | mant);
}
double from_half(uint16_t h) {
  const int e = (h >> 10) & 0x1f, m = h & 0x3ff;
  double v = e == 0 ? std::ldexp((double)m, -24)
             : e == 31 ? (m ? NAN : INFINITY)
                       : std::ldexp((double)(m | 0x400), e - 25);
  return (h & 0x8000) ? -v : v;
}
uint16_t to_half(double d) {
  const float f = (float)d;
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000;
  const int e = (int)((x >> 23) & 0xff) - 112;
  uint32_t m = x & 0x7fffff;
  if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00 | (m ? 0x200 : 0));
  if (e >= 31) return (uint16_t)(sign | 0x7c00);
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign;
    m |= 0x800000;
    const int shift = 14 - e;
    uint32_t h = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) ++h;
    return (uint16_t)(sign | h);
  }
  uint32_t h = ((uint32_t)e << 10) | (m >> 13);
  const uint32_t rem = m & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) ++h;
  return (uint16_t)(sign | h);
}
double from_bf16(uint16_t b) {
  const uint32_t x = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}
uint16_t to_bf16(double d) {
  const float f = (float)d;
  uint32_t x;
  std::memcpy(&x, &f, 4);
  if ((x & 0x7fffffff) > 0x7f800000) return (uint16_t)((x >> 16) | 0x40);
  x += 0x7fff + ((x >> 16) & 1);
  return (uint16_t)(x >> 16);
}

size_t elem_bytes(int t) {
  switch (t) {
    case CUDA_R_8F_E4M3: case CUDA_R_8F_E5M2: return 1;
    case CUDA_R_8I: return 1;
    case CUDA_R_16F: case CUDA_R_16BF: return 2;
    case CUDA_R_32F: case CUDA_R_32I: return 4;
    case CUDA_R_64F: return 8;
    default: return 0;
  }
}
// Integer matrices: int8 operands accumulate exactly (in a double: k * 127^2 stays far below 2^53) into int32,
// as CUBLAS_COMPUTE_32I does.
bool is_int(int t) { return t == CUDA_R_8I || t == CUDA_R_32I; }
int32_t to_i32(double v) {   // round to nearest even, saturating
  if (std::isnan(v)) return 0;
  const double r = std::nearbyint(v);
  return r >= 2147483647.0 ? INT32_MAX : r <= -2147483648.0 ? INT32_MIN : (int32_t)r;
}
bool is_fp8(int t) { return t == CUDA_R_8F_E4M3 || t == CUDA_R_8F_E5M2; }

// A device buffer of `n` elements of type `t`, as doubles.
std::vector<double> read_as_double(const void* dev, size_t n, int t) {
  std::vector<double> out(n);
  if (!n) return out;
  std::vector<uint8_t> raw(n * elem_bytes(t));
  cudaMemcpy(raw.data(), dev, raw.size(), cudaMemcpyDeviceToHost);
  for (size_t i = 0; i < n; ++i) {
    const uint8_t* p = raw.data() + i * elem_bytes(t);
    switch (t) {
      case CUDA_R_8F_E4M3: out[i] = from_bits_fp8(*p, true); break;
      case CUDA_R_8F_E5M2: out[i] = from_bits_fp8(*p, false); break;
      case CUDA_R_16F: { uint16_t h; std::memcpy(&h, p, 2); out[i] = from_half(h); break; }
      case CUDA_R_16BF: { uint16_t h; std::memcpy(&h, p, 2); out[i] = from_bf16(h); break; }
      case CUDA_R_32F: { float f; std::memcpy(&f, p, 4); out[i] = f; break; }
      case CUDA_R_8I: out[i] = (int8_t)*p; break;
      case CUDA_R_32I: { int32_t x; std::memcpy(&x, p, 4); out[i] = x; break; }
      default: std::memcpy(&out[i], p, 8); break;
    }
  }
  return out;
}
void encode(double v, int t, uint8_t* p) {
  switch (t) {
    case CUDA_R_8F_E4M3: *p = to_bits_fp8(v, true); break;
    case CUDA_R_8F_E5M2: *p = to_bits_fp8(v, false); break;
    case CUDA_R_16F: { const uint16_t h = to_half(v); std::memcpy(p, &h, 2); break; }
    case CUDA_R_16BF: { const uint16_t h = to_bf16(v); std::memcpy(p, &h, 2); break; }
    case CUDA_R_32F: { const float f = (float)v; std::memcpy(p, &f, 4); break; }
    case CUDA_R_8I: { const int32_t x = to_i32(v); *p = (uint8_t)(int8_t)(x > 127 ? 127 : x < -128 ? -128 : x); break; }
    case CUDA_R_32I: { const int32_t x = to_i32(v); std::memcpy(p, &x, 4); break; }
    default: std::memcpy(p, &v, 8); break;
  }
}

// v rounded to type t and back (the value a store of that type keeps).
double quantize(double v, int t) {
  uint8_t raw[8] = {};
  encode(v, t, raw);
  switch (t) {
    case CUDA_R_8F_E4M3: return from_bits_fp8(raw[0], true);
    case CUDA_R_8F_E5M2: return from_bits_fp8(raw[0], false);
    case CUDA_R_16F: { uint16_t h; std::memcpy(&h, raw, 2); return from_half(h); }
    case CUDA_R_16BF: { uint16_t h; std::memcpy(&h, raw, 2); return from_bf16(h); }
    case CUDA_R_32F: { float f; std::memcpy(&f, raw, 4); return f; }
    default: return v;
  }
}

// The span, in elements, a layout's one matrix occupies.
size_t span(const MatrixLayout& l) {
  if (!l.rows || !l.cols) return 0;
  return l.order == CUBLASLT_ORDER_ROW ? (size_t)(l.rows - 1) * l.ld + l.cols
                                       : (size_t)(l.cols - 1) * l.ld + l.rows;
}
size_t at(const MatrixLayout& l, int64_t r, int64_t c) {
  return l.order == CUBLASLT_ORDER_ROW ? (size_t)r * l.ld + c : (size_t)c * l.ld + r;
}

// alpha and beta are of the scale type; a scale is always fp32.
double read_scalar(const void* p, int t, bool device) {
  if (!p) return 0.0;
  if (device) return read_as_double(p, 1, t)[0];
  switch (t) {
    case CUDA_R_64F: return *static_cast<const double*>(p);
    case CUDA_R_16F: return from_half(*static_cast<const uint16_t*>(p));
    case CUDA_R_16BF: return from_bf16(*static_cast<const uint16_t*>(p));
    case CUDA_R_32I: return *static_cast<const int32_t*>(p);
    default: return *static_cast<const float*>(p);
  }
}

/* ---- FP4 and the block scales' element types ----
   Documentation-derived, not card-verified: an RTX 3060 (sm_86) runs no
   FP4 or block-scaled matmul. E2M1 holds 0, 0.5, 1, 1.5, 2, 3, 4 and 6 and
   a sign, two to a byte, the lower-addressed element in the low nibble;
   UE8M0 is a bare power of two, 2^(e - 127), 255 its NaN; UE4M3 is E4M3
   with the sign bit ignored. */
const double kFp4[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
double from_fp4(uint8_t nib) { return (nib & 8) ? -kFp4[nib & 7] : kFp4[nib & 7]; }
// Round to nearest even (the even code is the one with a zero mantissa bit),
// saturating to 6; NaN becomes 6 as no E2M1 value is NaN.
uint8_t to_fp4(double v) {
  const uint8_t sign = std::signbit(v) ? 8 : 0;
  const double a = std::isnan(v) ? 6.0 : std::fabs(v);
  for (int i = 0; i < 7; ++i) {
    const double mid = (kFp4[i] + kFp4[i + 1]) / 2;
    if (a < mid || (a == mid && i % 2 == 0)) return sign | (uint8_t)i;
  }
  return sign | 7;
}
double from_ue8m0(uint8_t b) { return b == 255 ? NAN : std::ldexp(1.0, (int)b - 127); }
double from_ue4m3(uint8_t b) { return from_bits_fp8(b & 0x7f, true); }

bool is_fp4(int t) { return t == kTypeFP4; }
bool narrow(int t) { return is_fp8(t) || is_fp4(t); }
bool known_type(int t) { return elem_bytes(t) || is_fp4(t); }
size_t elem_bits(int t) { return is_fp4(t) ? 4 : elem_bytes(t) * 8; }

// One matrix's elements, read whole from device memory, decoded and encoded
// in place: FP4 included.
struct Elems {
  std::vector<uint8_t> raw;
  int t = CUDA_R_32F;
  void load(const void* dev, size_t n, int type) {
    t = type;
    raw.assign((n * elem_bits(t) + 7) / 8, 0);
    if (!raw.empty()) cudaMemcpy(raw.data(), dev, raw.size(), cudaMemcpyDeviceToHost);
  }
  void save(void* dev) const {
    if (!raw.empty()) cudaMemcpy(dev, raw.data(), raw.size(), cudaMemcpyHostToDevice);
  }
  double get(size_t i) const {
    if (is_fp4(t)) return from_fp4((raw[i / 2] >> (4 * (i & 1))) & 0xF);
    const uint8_t* p = raw.data() + i * elem_bytes(t);
    switch (t) {
      case CUDA_R_8F_E4M3: return from_bits_fp8(*p, true);
      case CUDA_R_8F_E5M2: return from_bits_fp8(*p, false);
      case CUDA_R_16F: { uint16_t h; std::memcpy(&h, p, 2); return from_half(h); }
      case CUDA_R_16BF: { uint16_t h; std::memcpy(&h, p, 2); return from_bf16(h); }
      case CUDA_R_32F: { float f; std::memcpy(&f, p, 4); return f; }
      case CUDA_R_8I: return (int8_t)*p;
      case CUDA_R_32I: { int32_t x; std::memcpy(&x, p, 4); return x; }
      default: { double d; std::memcpy(&d, p, 8); return d; }
    }
  }
  void set(size_t i, double v) {
    if (is_fp4(t)) {
      uint8_t& b = raw[i / 2];
      const int sh = 4 * (int)(i & 1);
      b = (uint8_t)((b & ~(0xF << sh)) | (to_fp4(v) << sh));
      return;
    }
    encode(v, t, raw.data() + i * elem_bytes(t));
  }
};
size_t batch_offset_bytes(const MatrixLayout& l, int bi) {
  return (size_t)bi * (size_t)l.batch_stride * elem_bits(l.type) / 8;
}

/* ---- the block scales' layouts (cuBLAS documentation, "1D Block Scaling
   Factors Layout" and "Scaling factors layouts"); documentation-derived, not
   card-verified ----
   VEC16_UE4M3 and VEC32_UE8M0: one byte per 16 or 32 elements along the
   inner dimension (K for A and B, M for C and D), in 128 x 4 tiles. Within a
   tile, the scale of outer index o and inner block b sits at
   (o % 32) * 16 + (o % 128 / 32) * 4 + b % 4; tiles are 512 bytes, row-major
   by (outer / 128, inner block / 4), with the inner blocks padded to a
   multiple of 4 and the outer dimension to 128. The layout does not follow a
   transpose: A's outer index is always M, B's N.
   VEC128_32F: one float per 128 elements of K, M-major for A (M x L), N-major
   for B. BLK128x128_32F: one float per 128 x 128 block, K-major with the
   block columns padded to a multiple of 4 (L4 x ceil(rows / 128)). */
struct Scales {
  int mode = kScaleScalar;
  std::vector<uint8_t> bytes;    // the tiled forms
  std::vector<double> values;    // the 32F forms (one value for a scalar)
  size_t inner_blocks = 0, outer = 0, outer_pad = 0;
  int block = 1;
  // The multiplier for the element at (outer index o, inner index k).
  double at(size_t o, size_t k) const {
    switch (mode) {
      case kScaleScalar: case kScalePerBatch: return values.empty() ? 1.0 : values[0];
      case kScaleOuterVec: return values[o];
      case kScaleVec16UE4M3:
      case kScaleVec32UE8M0: {
        const size_t b = k / block, dim = (inner_blocks + 3) / 4 * 4;
        const size_t off = ((b / 4) * 4 + (o / 128) * dim) * 128 + (o % 32) * 16 + (o % 128 / 32) * 4 + b % 4;
        return mode == kScaleVec16UE4M3 ? from_ue4m3(bytes[off]) : from_ue8m0(bytes[off]);
      }
      case kScaleMnK4_128:
      case kScaleMnK4_32: {   // a column-major (outer rounded up to 4) x ceil(K / 4 blocks) matrix of words of four exponents
        const size_t b = k / block;
        return from_ue8m0(bytes[((b / 4) * outer_pad + o) * 4 + b % 4]);
      }
      case kScaleVec128: return values[o + (k / 128) * outer];
      default: return values[(k / 128) + (o / 128) * ((inner_blocks + 3) / 4 * 4)];   // kScaleBlk128x128
    }
  }
};
size_t tiled_bytes(size_t outer, size_t inner_blocks) { return (outer + 127) / 128 * 128 * ((inner_blocks + 3) / 4 * 4); }

// The bytes one scale tensor of this mode takes for `outer` rows and `inner` elements along its blocks; the
// next batch's tensor follows it (documentation-derived: a batched matmul of block-scaled operands has one
// scale tensor per batch, back to back).
size_t scale_tensor_bytes(int mode, size_t outer, size_t inner) {
  switch (mode) {
    case kScaleVec16UE4M3: return tiled_bytes(outer, (inner + 15) / 16);
    case kScaleVec32UE8M0: return tiled_bytes(outer, (inner + 31) / 32);
    case kScaleMnK4_128: return (outer + 3) / 4 * 4 * ((inner + 511) / 512) * 4;
    case kScaleMnK4_32: return (outer + 3) / 4 * 4 * ((inner + 127) / 128) * 4;
    case kScaleVec128: return outer * ((inner + 127) / 128) * 4;
    case kScaleBlk128x128: return (((inner + 127) / 128 + 3) / 4 * 4) * ((outer + 127) / 128) * 4;
    case kScalePerBatch: return 4;
    default: return 0;   // scalar and outer-vector scales are shared by every batch
  }
}

Scales load_scales(const void* p, int mode, size_t outer, size_t inner, int batch_index = 0) {
  Scales s;
  s.mode = mode;
  s.outer = outer;
  if (p) p = static_cast<const uint8_t*>(p) + (size_t)batch_index * scale_tensor_bytes(mode, outer, inner);
  switch (mode) {
    case kScaleScalar: case kScalePerBatch: s.values = p ? read_as_double(p, 1, CUDA_R_32F) : std::vector<double>{1.0}; break;
    case kScaleOuterVec: s.values = p ? read_as_double(p, outer, CUDA_R_32F) : std::vector<double>(outer, 1.0); break;
    case kScaleVec16UE4M3:
    case kScaleVec32UE8M0:
      s.block = mode == kScaleVec16UE4M3 ? 16 : 32;
      s.inner_blocks = (inner + s.block - 1) / s.block;
      s.bytes.assign(tiled_bytes(outer, s.inner_blocks), 0);
      if (p) cudaMemcpy(s.bytes.data(), p, s.bytes.size(), cudaMemcpyDeviceToHost);
      break;
    case kScaleMnK4_128:
    case kScaleMnK4_32:
      s.block = mode == kScaleMnK4_128 ? 128 : 32;
      s.outer_pad = (outer + 3) / 4 * 4;
      s.bytes.assign(scale_tensor_bytes(mode, outer, inner), 0);
      if (p) cudaMemcpy(s.bytes.data(), p, s.bytes.size(), cudaMemcpyDeviceToHost);
      break;
    case kScaleVec128:
      s.inner_blocks = (inner + 127) / 128;
      s.values = read_as_double(p, outer * s.inner_blocks, CUDA_R_32F);
      break;
    default:   // kScaleBlk128x128
      s.inner_blocks = (inner + 127) / 128;
      s.values = read_as_double(p, (s.inner_blocks + 3) / 4 * 4 * ((outer + 127) / 128), CUDA_R_32F);
      break;
  }
  return s;
}

// ---- CPU turbo (patch 0027, docs/ergo-lt.md): what the block-scaled fast path of matmul_run reads ----
// The byte of the 16- or 32-element block `b` of outer index `o` in a tiled scale tensor (the offset Scales::at computes).
inline uint8_t tiled_code(const Scales& s, size_t o, size_t b) {
  const size_t dim = (s.inner_blocks + 3) / 4 * 4;
  return s.bytes[((b / 4) * 4 + (o / 128) * dim) * 128 + (o % 32) * 16 + (o % 128 / 32) * 4 + b % 4];
}
// Every element value and every scale as a float, filled once by the functions the exact path decodes with (so a table entry is that
// path's value, rounded to float: exact for all of them but a UE8M0 scale beyond the float range, which lt_turbo_scales_ok keeps out).
struct LtTurboTables {
  float fp4[16], e4m3[256], e5m2[256], ue4m3[256], ue8m0[256];
  LtTurboTables() {
    for (int i = 0; i < 16; ++i) fp4[i] = (float)from_fp4((uint8_t)i);
    for (int i = 0; i < 256; ++i) {
      e4m3[i] = (float)from_bits_fp8((uint8_t)i, true);
      e5m2[i] = (float)from_bits_fp8((uint8_t)i, false);
      ue4m3[i] = (float)from_ue4m3((uint8_t)i);
      ue8m0[i] = (float)from_ue8m0((uint8_t)i);
    }
  }
};
const LtTurboTables& lt_turbo_tables() {
  static const LtTurboTables t;
  return t;
}
// Whether value * scale is exact in float for every block of a tiled tensor: always for UE4M3 (E2M1 times E4M3 is six bits inside the
// float range); for UE8M0 when every code read is a power of two within 2^-32 .. 2^32 (an E5M2 value times it is then a normal float
// or an exact zero, infinity or NaN). The bytes of the padding are zero or the caller's and are not read by the product; they are
// checked with the rest, so a tensor with odd padding only loses the fast path.
bool lt_turbo_scales_ok(const Scales& s) {
  if (s.mode == kScaleVec16UE4M3) return true;
  if (s.mode != kScaleVec32UE8M0) return false;
  for (size_t o = 0; o < s.outer; ++o)
    for (size_t b = 0; b < s.inner_blocks; ++b) {
      const uint8_t c = tiled_code(s, o, b);
      if (c < 127 - 32 || c > 127 + 32) return false;
    }
  return true;
}

// D's block quantization (documentation's "1D Block Quantization"): each
// run of `block` elements down a column of D shares a scale computed from
// its absolute maximum, written to the D_OUT scale tensor in the tiled
// layout; a partial block is quantized as if the missing values were 0.
//   FP8 with UE8M0 (VEC32): S = amax / max(DType); its exponent field E, and
//     E + 1 if S is normal with a nonzero mantissa and E < 254, or denormal
//     with a mantissa above one half; the scale is 2^(E - 127), stored as E,
//     and each value is multiplied by its reciprocal and rounded.
//   FP4 with UE4M3 (VEC16): the values are first multiplied by D's input
//     scale (D_SCALE_POINTER); S = e4m3(amax / 6), and each value is
//     multiplied by 1 / S and rounded to E2M1.
void quantize_column(Elems& d, const MatrixLayout& l, int64_t j, const std::vector<double>& col, int mode,
                     std::vector<uint8_t>& out_scales, size_t m, size_t out_base = 0) {
  const int block = mode == kScaleVec16UE4M3 ? 16 : 32;
  const size_t blocks = (m + block - 1) / block, dim = (blocks + 3) / 4 * 4;
  const double dmax = is_fp4(d.t) ? 6.0 : d.t == CUDA_R_8F_E4M3 ? 448.0 : 57344.0;
  for (size_t b = 0; b < blocks; ++b) {
    double amax = 0;
    for (size_t i = b * block; i < std::min(m, (b + 1) * block); ++i) amax = std::fmax(amax, std::fabs(col[i]));
    const float s32 = (float)(amax / dmax);
    uint8_t code;
    double scale;
    if (mode == kScaleVec32UE8M0) {
      uint32_t bits;
      std::memcpy(&bits, &s32, 4);
      int e = (int)((bits >> 23) & 0xff);
      const uint32_t mant = bits & 0x7fffff;
      if (e > 0 && e < 254 && mant > 0) ++e;
      else if (e == 0 && mant > 0x400000) ++e;
      code = (uint8_t)e;
      scale = from_ue8m0(code);
    } else {
      code = to_bits_fp8(s32, true) & 0x7f;
      scale = from_ue4m3(code);
    }
    const size_t off = ((b / 4) * 4 + ((size_t)j / 128) * dim) * 128 + ((size_t)j % 32) * 16 + ((size_t)j % 128 / 32) * 4 +
                       b % 4;
    if (out_base + off < out_scales.size()) out_scales[out_base + off] = code;
    // Each value is multiplied by the scale's reciprocal in fp32 (measured on an RTX PRO 6000, cuBLAS 13.3: -300 over
    // an E4M3 scale of 120 reaches the E2M1 rounding as -2.5000002, not as the tie -2.5, and goes to -3; with a
    // double reciprocal the tie went to -2).
    const float r = scale > 0 && std::isfinite(scale) ? 1.0f / (float)scale : 0.0f;
    for (size_t i = b * block; i < std::min(m, (b + 1) * block); ++i) d.set(at(l, (int64_t)i, j), (double)((float)col[i] * r));
  }
}

/* ---- epilogues ----
   Forward: BIAS adds a vector down D's rows; RELU and GELU (the tanh
   approximation) apply pointwise; the _AUX forms also write the epilogue's
   input to the auxiliary buffer -- for ReLU a bit mask, one bit per element
   of D (set where the input is not negative: an input of 0 sets it, as on
   the card), column j starting at bit j * ld;
   for GELU the value itself (bias included), in D's type, column j at
   element j * ld.
   Backward: DRELU multiplies the matmul result by the mask an earlier
   RELU_AUX wrote; DGELU by GELU's derivative at the input an earlier
   GELU_AUX wrote; their _BGRAD forms also write each row's sum of the result
   to the bias pointer. BGRADA writes each row's sum over K of op(A), BGRADB
   each column's sum over K of op(B), to the bias pointer, alongside an
   ordinary matmul.
   What an RTX 3060's cuBLASLt (13.0) does, measured in fp16, bf16, fp32 and
   fp64, and done the same here: the ReLU mask's leading dimension must be a
   multiple of 128 and at least D's rows, GELU's at least D's rows (8
   divides neither requirement, whatever the header says), else
   INVALID_VALUE; GELU's auxiliary type must be D's; BGRADA takes op(A) = N
   only and BGRADB op(B) = T only, anything else NOT_SUPPORTED; a forward
   epilogue with no auxiliary pointer is NOT_SUPPORTED, a backward one with
   none, or a bias gradient with no bias pointer, INVALID_VALUE. The mask's
   bits past D's rows are left as they were. beta C is added before the mask
   or derivative is applied, and the bias gradient is not scaled by alpha.
   GELU and its derivative are computed exactly (std::tanh); the card's in
   fp32 differ from that by up to about 5e-5 relative, an approximate tanh,
   so those values agree to a tolerance rather than bit for bit. */
struct Epilogue {
  bool known = true, bias = false, relu = false, gelu = false, aux_out = false;
  bool drelu = false, dgelu = false, bgrad = false, bgrada = false, bgradb = false;
  bool relu_aux() const { return (relu && aux_out) || drelu; }
  bool gelu_aux() const { return (gelu && aux_out) || dgelu; }
};
Epilogue epilogue_of(int e) {
  Epilogue x;
  switch (e) {
    case CUBLASLT_EPILOGUE_DEFAULT: break;
    case CUBLASLT_EPILOGUE_RELU: x.relu = true; break;
    case CUBLASLT_EPILOGUE_BIAS: x.bias = true; break;
    case CUBLASLT_EPILOGUE_RELU_BIAS: x.relu = x.bias = true; break;
    case CUBLASLT_EPILOGUE_RELU_AUX: x.relu = x.aux_out = true; break;
    case CUBLASLT_EPILOGUE_RELU_AUX_BIAS: x.relu = x.aux_out = x.bias = true; break;
    case CUBLASLT_EPILOGUE_GELU: x.gelu = true; break;
    case CUBLASLT_EPILOGUE_GELU_BIAS: x.gelu = x.bias = true; break;
    case CUBLASLT_EPILOGUE_GELU_AUX: x.gelu = x.aux_out = true; break;
    case CUBLASLT_EPILOGUE_GELU_AUX_BIAS: x.gelu = x.aux_out = x.bias = true; break;
    case CUBLASLT_EPILOGUE_DRELU: x.drelu = true; break;
    case CUBLASLT_EPILOGUE_DRELU_BGRAD: x.drelu = x.bgrad = true; break;
    case CUBLASLT_EPILOGUE_DGELU: x.dgelu = true; break;
    case CUBLASLT_EPILOGUE_DGELU_BGRAD: x.dgelu = x.bgrad = true; break;
    case CUBLASLT_EPILOGUE_BGRADA: x.bgrada = true; break;
    case CUBLASLT_EPILOGUE_BGRADB: x.bgradb = true; break;
    default: x.known = false; break;
  }
  return x;
}

float gelu_grad(float x) {
  const float k = 0.7978845608f, c = 0.044715f;
  const float t = std::tanh(k * (x + c * x * x * x));
  return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * k * (1.0f + 3.0f * c * x * x);
}

bool block_mode(int m) { return m == kScaleVec16UE4M3 || m == kScaleVec32UE8M0; }
bool hopper_mode(int m) { return m == kScaleVec128 || m == kScaleBlk128x128; }


/* ---- what an FP8/FP4 matmul is refused for, by the descriptor and by the card ----
   Measured on an NVIDIA L4 (sm_89, cuBLAS 13.3 from CUDA 13.2) and an RTX 3060 (sm_86) with
   nvidia/tests/e2e/lowprec_lt.cu, 1247 descriptors on each (nvidia/tests/data/lowprec/lt.*.txt);
   cuBLAS 13.0 answers the same but for PER_BATCH_SCALAR_32F, which only 13.2 knows. Two layers,
   in this order, as the card has them:
     the descriptor's own consistency, whatever the GPU (INVALID_VALUE, and a few NOT_SUPPORTED that
     are made before any kernel is looked for), then
     whether a kernel exists on this GPU (NOT_SUPPORTED).
   Below compute capability 8.9 there is no FP8 kernel at all. On 8.9 the kernels are the table below
   (every row measured). On 12.0 (an RTX PRO 6000 Blackwell Server Edition, cuBLAS 13.3, 1278 descriptors of
   lt.rtx-pro-6000-server.txt) it is the same table with the differences listed in sm120_layout_ok and the
   block-scaled kernels (MXFP8 and NVFP4, TN only). From 9.0 up the other GPUs get the descriptor layer and
   the kernel layer is the documentation's, not a card's: the older permissive checks that follow decide, and
   the features only those GPUs have (outer-vector and 128-element scales, auxiliary scale and amax, the
   block-scaled MXFP8 and NVFP4 modes) are implemented from NVIDIA's documentation, not checked against a card. */
int device_cc() {
  int dev = 0, major = 0, minor = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
  return major * 10 + minor;
}

// The cuBLASLt rules the current device's profile carries (numerics.cublaslt_outer_vector_align = bit 1,
// numerics.cublaslt_hopper_scale_n_any = bit 2, numerics.cublaslt_outer_vector_refused = bit 4, numerics.cublaslt_fp8_out_align = bit 8; the runtime shim exports them, absent means none).
int profile_lt_rules() {
  using Fn = int (*)(int);
  static const Fn fn = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "vgpu_cublaslt_rules_v1"));
  if (!fn) return 0;
  int dev = 0;
  cudaGetDevice(&dev);
  return fn(dev);
}

// The scale-mode families the card keeps apart: modes of different families cannot be A's and B's.
// -1: a mode the library does not know.
int scale_family(int mode, int cc) {
  switch (mode) {
    // cuBLAS 13.8's UE8M0 modes: Blackwell's block-scaled kernels. cuBLAS 13.3 on an RTX PRO 6000 (12.0) answers
    // INVALID_VALUE for both, as it does on an L4, so they are taken from 10.0 up but not on 12.x.
    case kScaleMnK4_128: return cc >= 100 && cc / 10 != 12 ? 5 : -1;
    case kScaleMnK4_32: return cc >= 100 && cc / 10 != 12 ? 6 : -1;
    case kScaleScalar: return 0;
    case kScaleVec16UE4M3: return 1;
    case kScaleVec32UE8M0: return 2;
    case kScaleOuterVec: case kScaleVec128: case kScaleBlk128x128: return 3;
    case 6: return 4;   // PER_BATCH_SCALAR_32F (CUDA 13.2)
    default: return -1;
  }
}

bool narrow_involved(const MatmulDesc& md, const MatrixLayout& la, const MatrixLayout& lb, const MatrixLayout& lc,
                     const MatrixLayout& ld) {
  return narrow(la.type) || narrow(lb.type) || narrow(lc.type) || narrow(ld.type) || md.a_scale_mode != kScaleScalar ||
         md.b_scale_mode != kScaleScalar || md.d_out_scale_mode != kScaleScalar || md.amax_d || md.aux_scale || md.aux_amax;
}

// The descriptor layer. Returns SUCCESS when nothing in the descriptor is wrong in itself.
cublasStatus_t narrow_descriptor_check(const MatmulDesc& md, const MatrixLayout& la, const MatrixLayout& lb,
                                       const MatrixLayout& lc, const MatrixLayout& ld, int cc) {
  const int at = la.type, bt = lb.type, dt = ld.type;
  if (at == CUDA_R_8F_E5M2 && bt == CUDA_R_8F_E5M2) return CUBLAS_STATUS_NOT_SUPPORTED;   // no E5M2 x E5M2 kernel anywhere
  const bool compute32 = md.compute == CUBLAS_COMPUTE_32F || md.compute == CUBLAS_COMPUTE_32F_FAST_16F ||
                         md.compute == CUBLAS_COMPUTE_32F_FAST_16BF || md.compute == CUBLAS_COMPUTE_32F_FAST_TF32;
  if (compute32 && md.scale != CUDA_R_32F) return CUBLAS_STATUS_INVALID_VALUE;
  if (md.amax_d && (dt == CUDA_R_16F || dt == CUDA_R_16BF || dt == CUDA_R_32F)) return CUBLAS_STATUS_INVALID_VALUE;
  // (Measured on an L4 and on an RTX PRO 6000: neither takes an auxiliary scale or amax. Hopper and the data-center
  // Blackwell GPUs are taken to, from the documentation.)
  if ((md.aux_scale || md.aux_amax) && (cc < 90 || cc == 120)) return CUBLAS_STATUS_INVALID_VALUE;
  const int e = enum_value(md.epilogue);
  const bool aux = (e & 128) != 0, relu = (e & 2) != 0 || (e & 8) != 0;
  if (aux && md.aux_type >= 0) {
    if (relu) return CUBLAS_STATUS_INVALID_VALUE;   // the mask has no type to choose
    const int allowed = is_fp8(dt) ? CUDA_R_16BF : dt;
    // From sm_90 an E4M3 output's auxiliary buffer may also be E4M3 or fp16 (cublasLt.h's description of
    // EPILOGUE_AUX_DATA_TYPE; documentation-derived, an L4 and an RTX 3060 take only the types above).
    const bool fp8_aux = cc >= 90 && cc != 120 && dt == CUDA_R_8F_E4M3 && (md.aux_type == CUDA_R_8F_E4M3 || md.aux_type == CUDA_R_16F);
    if (md.aux_type != allowed && !fp8_aux) return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (lc.order != ld.order) return CUBLAS_STATUS_INVALID_VALUE;
  const int fa = scale_family(md.a_scale_mode, cc), fb = scale_family(md.b_scale_mode, cc);
  if (fa < 0 || fb < 0) return CUBLAS_STATUS_INVALID_VALUE;
  const bool compatible = fa == fb || ((fa == 0 || fa == 4) && (fb == 0 || fb == 4));
  if (!compatible) return CUBLAS_STATUS_INVALID_VALUE;
  if (is_fp4(at) && md.a_scale_mode != kScaleVec16UE4M3) return CUBLAS_STATUS_INVALID_VALUE;
  if (md.a_scale_mode == kScaleVec16UE4M3 && !is_fp4(at)) return CUBLAS_STATUS_INVALID_VALUE;
  if (md.a_scale_mode == kScaleVec32UE8M0 && !is_fp8(at)) return CUBLAS_STATUS_INVALID_VALUE;
  if ((fa == 1 || fa == 2 || fa == 5 || fa == 6) && (!md.a_scale || !md.b_scale)) return CUBLAS_STATUS_INVALID_VALUE;
  if ((fa == 5 || fa == 6) && !is_fp8(at)) return CUBLAS_STATUS_INVALID_VALUE;
  if (is_fp4(dt) && md.d_out_scale_mode == kScaleVec32UE8M0) return CUBLAS_STATUS_INVALID_VALUE;
  if (dt == CUDA_R_8F_E4M3 && (fa == 2 || fa == 3) && md.d_out_scale_mode == kScaleScalar) return CUBLAS_STATUS_INVALID_VALUE;
  if ((fa == 1 || fa == 2) && aux) return CUBLAS_STATUS_INVALID_VALUE;
  return CUBLAS_STATUS_SUCCESS;
}

// The kernel layer for GPUs the card was measured on: below 8.9 nothing; on 8.9 and 12.0 these tables.
cublasStatus_t narrow_kernel_check(const MatmulDesc& md, const MatrixLayout& la, const MatrixLayout& lb,
                                   const MatrixLayout& lc, const MatrixLayout& ld, int cc) {
  if (cc < 89) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (cc > 89 && cc != 120) {
    // Hopper and later: documentation-derived, not checked against a card. The FP32-scale modes (outer
    // vector, 128-element, 128x128) and the auxiliary scale and amax are Hopper's and later; the UE8M0 and
    // UE4M3 block scales (MXFP8, NVFP4, and cuBLAS 13.8's packed forms) and FP4 are Blackwell's (cc 10.0 and up).
    const int fa = scale_family(md.a_scale_mode, cc);
    const bool blackwell = cc >= 100;
    // Measured on an H100 (nvidia/tests/data/card/h100/probes/lt_rowwise_sweep.txt, 576 rows, 0 violations): an E4M3 x E4M3 matmul with
    // outer-vector scales for both A and B is refused (NOT_SUPPORTED, no algorithm) exactly when m % 8 != 0 or an operand's leading dimension
    // is not a multiple of 16 elements; the tensor-wise control was accepted in all 576. Only profiles that name it
    // (numerics.cublaslt_outer_vector_align) refuse; the others keep accepting every shape. The sweep had A and B share one leading
    // dimension, so refusing on either one is inferred, and its D was BF16, so the rule is held to that. A B200 refused all 576 rows of the same sweep
    // (nvidia/tests/data/card/b200/probes/lt_rowwise_sweep.txt.gz): numerics.cublaslt_outer_vector_refused refuses at every shape.
    if (md.a_scale_mode == kScaleOuterVec && md.b_scale_mode == kScaleOuterVec && is_fp8(la.type) && is_fp8(lb.type) && ld.type == CUDA_R_16BF &&
        (((profile_lt_rules() & 1) && (ld.rows % 8 || la.ld % 16 || lb.ld % 16)) || (profile_lt_rules() & 4)))
      return CUBLAS_STATUS_NOT_SUPPORTED;
    // Measured on an H100 (nvidia/tests/data/card/h100/probes/lt_fp8d_sweep.txt, 576 rows, 0 violations): E4M3 x E4M3 with tensor-wise scales into an
    // E4M3 D (D scale and amax, BF16 C) is refused (NOT_SUPPORTED, no algorithm) unless m, k and the leading dimensions of A, B, C and D are multiples of 16;
    // n is free. The sweep had lda = ldb and ldc = ldd, and m a multiple of 16 whenever ldc was, so refusing on each of them separately is inferred.
    if ((profile_lt_rules() & 8) && fa == 0 && md.b_scale_mode == kScaleScalar && is_fp8(la.type) && is_fp8(lb.type) && ld.type == CUDA_R_8F_E4M3) {
      const int64_t kdim = md.transa != CUBLAS_OP_N ? la.rows : la.cols;
      if (ld.rows % 16 || kdim % 16 || la.ld % 16 || lb.ld % 16 || lc.ld % 16 || ld.ld % 16) return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if ((fa == 1 || fa == 2 || fa == 5 || fa == 6) && !blackwell) return CUBLAS_STATUS_NOT_SUPPORTED;
    if ((is_fp4(la.type) || is_fp4(lb.type) || is_fp4(ld.type)) && !blackwell) return CUBLAS_STATUS_NOT_SUPPORTED;
    return CUBLAS_STATUS_SUCCESS;
  }
  // 12.0 (an RTX PRO 6000 Blackwell Server Edition, cuBLAS 13.3; 1278 descriptors) answers as the L4 does, with
  // these differences, all measured:
  //  * layout: with a column-major D, B must be contiguous along K (op(A) is free); with a row-major D, A must
  //    be (D^T = op(B)^T op(A)^T swaps the roles); the L4 wants both, whatever D is. The block-scaled kernels
  //    want both (TN only).
  //  * alignment: C and D take any leading dimension (the L4 wants 16 bytes for all four).
  //  * block-scaled matmuls (UE8M0 per 32 for FP8, UE4M3 per 16 for FP4) have kernels: A and B of the same
  //    kind, C and D of one type (bf16, f16, f32), an FP8 D of E4M3 or an FP4 D with a bf16/f16 C, and
  //    EPILOGUE_DEFAULT, RELU, BIAS and GELU; a block-quantized D needs at least 32 rows.
  const bool s120 = cc == 120;
  const int at = la.type, bt = lb.type, ct = lc.type, dt = ld.type;
  const bool fp4in = s120 && is_fp4(at) && is_fp4(bt);
  const bool blocked = s120 && (block_mode(md.a_scale_mode) || block_mode(md.b_scale_mode));
  auto e4 = [](int t) { return t == CUDA_R_8F_E4M3; };
  auto e5 = [](int t) { return t == CUDA_R_8F_E5M2; };
  // Types: E4M3 x E4M3, E4M3 x E5M2 or E5M2 x E4M3, into the output below (C is D's type, or BF16/FP16 under FP8).
  if (!(is_fp8(at) && is_fp8(bt)) && !fp4in) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (md.compute != CUBLAS_COMPUTE_32F && md.compute != CUBLAS_COMPUTE_32F_FAST_16F && md.compute != CUBLAS_COMPUTE_32F_FAST_TF32)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  bool types = false;
  if (fp4in) {
    if (ct == dt && (ct == CUDA_R_16BF || ct == CUDA_R_16F || ct == CUDA_R_32F)) types = true;
    if (is_fp4(dt) && (ct == CUDA_R_16BF || ct == CUDA_R_16F)) types = true;
  } else {
    if (ct == CUDA_R_16BF && dt == CUDA_R_16BF) types = true;
    if (ct == CUDA_R_16F && dt == CUDA_R_16F) types = true;
    if (ct == CUDA_R_32F && dt == CUDA_R_32F) types = true;
    if ((ct == CUDA_R_16BF || ct == CUDA_R_16F) && e4(dt)) types = true;
    if ((ct == CUDA_R_16BF || ct == CUDA_R_16F) && e5(dt) && (e5(at) != e5(bt))) types = true;
  }
  if (!types) return CUBLAS_STATUS_NOT_SUPPORTED;
  // Layout: A and B both contiguous along K (op(A) = T and op(B) = N for column-major storage).
  const bool ta = md.transa != CUBLAS_OP_N, tb = md.transb != CUBLAS_OP_N;
  const bool ka = ta != (la.order == CUBLASLT_ORDER_ROW), kb = (!tb) != (lb.order == CUBLASLT_ORDER_ROW);
  if (s120 && !blocked) {
    if (!(ld.order == CUBLASLT_ORDER_ROW ? ka : kb)) return CUBLAS_STATUS_NOT_SUPPORTED;
  } else if (!ka || !kb) {
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  if (!blocked && (md.a_scale_mode != kScaleScalar || md.b_scale_mode != kScaleScalar)) return CUBLAS_STATUS_NOT_SUPPORTED;
  // Alignment: every leading dimension a multiple of 16 bytes. On 12.0 that holds for A and B; C and D need a
  // contiguous extent (D's rows, 16 elements of E4M3 at least: fp8dims 8x8x16 and 17x16x16) of 16 bytes and any
  // leading dimension (fp8ld pad_d1: a D with 65 columns of leading dimension is taken).
  for (const MatrixLayout* l : {&la, &lb, &lc, &ld}) {
    const bool cd = s120 && (l == &lc || l == &ld);
    const int64_t extent = cd ? (l->order == CUBLASLT_ORDER_ROW ? (int64_t)l->cols : (int64_t)l->rows) : l->ld;
    if ((extent * (int64_t)elem_bits(l->type) / 8) % 16) return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  // The backward epilogues read an auxiliary buffer along with A and B and want both operands contiguous along K.
  if (s120 && !blocked && (enum_value(md.epilogue) & (8 | 64)) && !(ka && kb)) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (blocked && block_mode(md.d_out_scale_mode) && ld.rows < 32) return CUBLAS_STATUS_NOT_SUPPORTED;
  // Epilogues, by output type; the bias is BF16 under an FP8 or fp32 D, else D's type.
  const int e = enum_value(md.epilogue);
  const bool bias = (e & 4) != 0;
  const int bias_ok = (dt == CUDA_R_16F) ? CUDA_R_16F : CUDA_R_16BF;
  if (bias && md.bias_type >= 0 && md.bias_type != bias_ok) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (dt == CUDA_R_32F && (e == (CUBLASLT_EPILOGUE_GELU_BIAS) || e == CUBLASLT_EPILOGUE_RELU_AUX_BIAS ||
                           e == CUBLASLT_EPILOGUE_GELU_AUX_BIAS))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (is_fp8(dt) && (e == CUBLASLT_EPILOGUE_DRELU || e == CUBLASLT_EPILOGUE_DRELU_BGRAD || e == CUBLASLT_EPILOGUE_DGELU ||
                     e == CUBLASLT_EPILOGUE_DGELU_BGRAD))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (dt == CUDA_R_32F && (e == CUBLASLT_EPILOGUE_DRELU_BGRAD || e == CUBLASLT_EPILOGUE_DGELU_BGRAD))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (e == CUBLASLT_EPILOGUE_BGRADA || e == CUBLASLT_EPILOGUE_BGRADB) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (e5(dt) && e != CUBLASLT_EPILOGUE_DEFAULT && e != CUBLASLT_EPILOGUE_RELU && e != CUBLASLT_EPILOGUE_BIAS &&
      e != CUBLASLT_EPILOGUE_RELU_BIAS)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  return CUBLAS_STATUS_SUCCESS;
}

// Everything that can be refused before the matmul runs, shared with
// cublasLtMatmulAlgoGetHeuristic (which on the card refuses the same
// descriptors); `at_matmul` adds the pointer checks the card makes only
// there.
cublasStatus_t validate(const MatmulDesc& md, const MatrixLayout& la, const MatrixLayout& lb, const MatrixLayout& lc,
                        const MatrixLayout& ld, bool at_matmul) {
  if (!known_type(la.type) || !known_type(lb.type) || !known_type(lc.type) || !known_type(ld.type))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  // Measured on an RTX 3060 (every type, int8 included): a scale or amax pointer, an auxiliary scale, or a
  // scale mode other than the scalar one on a matmul with no FP8 or FP4 operand or output is INVALID_VALUE.
  if (!narrow(la.type) && !narrow(lb.type) && !narrow(lc.type) && !narrow(ld.type) &&
      (md.a_scale || md.b_scale || md.c_scale || md.d_scale || md.amax_d || md.aux_scale || md.aux_amax || md.d_out_scale ||
       md.a_scale_mode != kScaleScalar || md.b_scale_mode != kScaleScalar || md.c_scale_mode != kScaleScalar ||
       md.d_scale_mode != kScaleScalar || md.d_out_scale_mode != kScaleScalar))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (narrow_involved(md, la, lb, lc, ld)) {
    const int cc = device_cc();
    if (cc) {
      if (const cublasStatus_t st = narrow_descriptor_check(md, la, lb, lc, ld, cc)) return st;
      if (const cublasStatus_t st = narrow_kernel_check(md, la, lb, lc, ld, cc)) return st;
    }
  }
  // Integer matmul (PyTorch's torch._int_mm): int8 x int8 into int32 with CUBLAS_COMPUTE_32I, and nothing else
  // mixes integer and floating types.
  const bool any_int = is_int(la.type) || is_int(lb.type) || is_int(lc.type) || is_int(ld.type);
  if (any_int || md.compute == CUBLAS_COMPUTE_32I) {
    if (!(la.type == CUDA_R_8I && lb.type == CUDA_R_8I && lc.type == CUDA_R_32I && ld.type == CUDA_R_32I &&
          md.compute == CUBLAS_COMPUTE_32I && md.scale == CUDA_R_32I))
      return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  const bool ta = md.transa != CUBLAS_OP_N, tb = md.transb != CUBLAS_OP_N;
  const int64_t m = (int64_t)ld.rows, n = (int64_t)ld.cols, k = ta ? (int64_t)la.rows : (int64_t)la.cols;
  if ((ta ? (int64_t)la.cols : (int64_t)la.rows) != m || (tb ? (int64_t)lb.cols : (int64_t)lb.rows) != k ||
      (tb ? (int64_t)lb.rows : (int64_t)lb.cols) != n || (int64_t)lc.rows != m || (int64_t)lc.cols != n)
    return CUBLAS_STATUS_INVALID_VALUE;
  const Epilogue ep = epilogue_of(md.epilogue);
  if (!ep.known) return CUBLAS_STATUS_NOT_SUPPORTED;
  if ((ep.bgrada && ta) || (ep.bgradb && !tb)) return CUBLAS_STATUS_NOT_SUPPORTED;
  // The auxiliary buffer's shape is checked only once there is a buffer: with
  // none, the card's heuristic finds an algorithm and the matmul refuses.
  if (md.aux && ep.relu_aux() && (md.aux_ld <= 0 || md.aux_ld % 128 || md.aux_ld < m))
    return CUBLAS_STATUS_INVALID_VALUE;
  // (Under an FP8 or block-scaled matmul the auxiliary type has its own rule, in narrow_descriptor_check.)
  const bool narrow_path = narrow_involved(md, la, lb, lc, ld);
  if (md.aux && ep.gelu_aux() &&
      (md.aux_ld <= 0 || md.aux_ld < m || (!narrow_path && md.aux_type >= 0 && md.aux_type != (int32_t)ld.type)))
    return CUBLAS_STATUS_INVALID_VALUE;
  // The scaling modes (documentation-derived for the block forms).
  const int am = md.a_scale_mode, bm = md.b_scale_mode;
  auto mnk4 = [](int x) { return x == kScaleMnK4_128 || x == kScaleMnK4_32; };
  auto mode_ok = [&](int x) {
    return x == kScaleScalar || x == kScaleOuterVec || x == kScalePerBatch || block_mode(x) || hopper_mode(x) || mnk4(x);
  };
  if (!mode_ok(am) || !mode_ok(bm) || !(md.c_scale_mode == kScaleScalar || block_mode(md.c_scale_mode)) ||
      !(md.d_scale_mode == kScaleScalar || md.d_scale_mode == kScalePerBatch) ||
      !(md.d_out_scale_mode == kScaleScalar || block_mode(md.d_out_scale_mode)))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (block_mode(am) || block_mode(bm)) {
    // FP4 with UE4M3 per 16, or FP8 with UE8M0 per 32; A and B alike. One scale tensor per batch.
    if (am != bm) return CUBLAS_STATUS_NOT_SUPPORTED;
    const bool fp4 = am == kScaleVec16UE4M3;
    if (fp4 ? !(is_fp4(la.type) && is_fp4(lb.type)) : !(is_fp8(la.type) && is_fp8(lb.type)))
      return CUBLAS_STATUS_NOT_SUPPORTED;
  } else if (mnk4(am) || mnk4(bm)) {
    if (am != bm || !is_fp8(la.type) || !is_fp8(lb.type)) return CUBLAS_STATUS_NOT_SUPPORTED;
  } else if (hopper_mode(am) || hopper_mode(bm)) {
    if (!hopper_mode(am) || !hopper_mode(bm) || (am == kScaleBlk128x128 && bm == kScaleBlk128x128) ||
        !is_fp8(la.type) || !is_fp8(lb.type) || narrow(ld.type))
      return CUBLAS_STATUS_NOT_SUPPORTED;
    // An H100 answered status 0 at m 8, n 3 (session-lt_blockscaled_paths.txt.gz): numerics.cublaslt_hopper_scale_n_any lifts the N half only.
    if (m % 4 || (n % 4 && !(profile_lt_rules() & 2))) return CUBLAS_STATUS_INVALID_VALUE;
  } else if (is_fp4(la.type) || is_fp4(lb.type)) {
    return CUBLAS_STATUS_NOT_SUPPORTED;   // FP4 operands come only with their block scales
  }
  if (block_mode(md.c_scale_mode) &&
      (md.c_scale_mode == kScaleVec16UE4M3 ? !is_fp4(lc.type) : !is_fp8(lc.type)))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (block_mode(md.d_out_scale_mode)
          ? (md.d_out_scale_mode == kScaleVec16UE4M3 ? !is_fp4(ld.type) : !is_fp8(ld.type))
          : is_fp4(ld.type))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  const int pm = md.pointer_mode;
  if (pm < CUBLASLT_POINTER_MODE_HOST || pm > CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (md.emulation) {
    // An emulation descriptor goes with an emulated compute type
    // (CUBLAS_COMPUTE_32F_EMULATED_16BFX9 = 78 or _64F_EMULATED_FIXEDPOINT = 79), and a negative max mantissa bit count is refused.
    if (md.compute != 78 && md.compute != 79) return CUBLAS_STATUS_INVALID_VALUE;
    if (emulation_known(md.emulation) && reinterpret_cast<const EmulationDesc*>(md.emulation)->max_bits < 0)
      return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (at_matmul) {
    if (ep.aux_out && !md.aux) return CUBLAS_STATUS_NOT_SUPPORTED;
    if ((ep.drelu || ep.dgelu) && !md.aux) return CUBLAS_STATUS_INVALID_VALUE;
    if ((ep.bgrad || ep.bgrada || ep.bgradb) && !md.bias) return CUBLAS_STATUS_INVALID_VALUE;
    if (block_mode(md.d_out_scale_mode) && !md.d_out_scale) return CUBLAS_STATUS_INVALID_VALUE;
    if ((block_mode(am) || hopper_mode(am) || mnk4(am)) && (!md.a_scale || !md.b_scale)) return CUBLAS_STATUS_INVALID_VALUE;
  }
  return CUBLAS_STATUS_SUCCESS;
}

}  // namespace

namespace {

// ---- Operand loaders for host_gemm.hpp ----
//
// The product reads its operands through these, converting each element to double as a panel of it is packed
// (host_gemm.hpp), so no double-precision copy of A or B is ever made: all that is held is the raw bytes of the
// device matrix (Elems) and, per thread, a few panels. Each returns exactly the double that Elems::get returned
// (times the operand's scale for A, where it has one), so the sums are those of the loops that built whole copies.
// The arguments are the element's index in the stored matrix and its (row, k) position, which a scale needs.
struct Bf16Loader {
  const uint8_t* raw;
  double operator()(int64_t idx, int64_t, int64_t) const {
    uint16_t h;
    std::memcpy(&h, raw + (size_t)idx * 2, 2);
    return from_bf16(h);
  }
};
// fp16 -> double by table: from_half (with its ldexp) is the reference, the table is built from it, and it is the
// same 65536 values; a lookup is far cheaper than a library call per element, which packing makes many times.
const double* half_table() {
  struct Table {
    double v[65536];
    Table() {
      for (uint32_t h = 0; h < 65536; ++h) v[h] = from_half((uint16_t)h);
    }
  };
  static const Table t;
  return t.v;
}
struct HalfLoader {
  const uint8_t* raw;
  const double* table;
  double operator()(int64_t idx, int64_t, int64_t) const {
    uint16_t h;
    std::memcpy(&h, raw + (size_t)idx * 2, 2);
    return table[h];
  }
};
struct F32Loader {
  const uint8_t* raw;
  double operator()(int64_t idx, int64_t, int64_t) const {
    float f;
    std::memcpy(&f, raw + (size_t)idx * 4, 4);
    return f;
  }
};
struct F64Loader {
  const uint8_t* raw;
  double operator()(int64_t idx, int64_t, int64_t) const {
    double d;
    std::memcpy(&d, raw + (size_t)idx * 8, 8);
    return d;
  }
};
// Every other type (FP8, FP4, the integers), and an operand with a scale: Elems::get, then the scale.
struct GenericLoader {
  const Elems* e;
  const Scales* scale;   // null: the operand's scale is 1 and not applied (as when it is exactly 1)
  double operator()(int64_t idx, int64_t outer, int64_t k) const {
    const double a = e->get((size_t)idx);
    return scale ? a * scale->at((size_t)outer, (size_t)k) : a;
  }
};
// A loader seen from a column offset: a strip of B's columns starts `off` elements into the stored matrix.
template <class L>
struct Shifted {
  L inner;
  int64_t off;
  double operator()(int64_t idx, int64_t outer, int64_t k) const { return inner(idx + off, outer, k); }
};

// Whether the sums of columns [j0, j0 + w) of op(A) * op(B) can be had: calls go(loaderA, loaderB) with the loaders
// that fit the operands' types, the plain ones when both are the same common type and A has no scale.
template <class F>
void with_loaders(const Elems& ea, const Scales* sa_or_null, const Elems& eb, F&& go) {
  if (!sa_or_null && ea.t == eb.t) {
    switch (ea.t) {
      case CUDA_R_16BF: go(Bf16Loader{ea.raw.data()}, Bf16Loader{eb.raw.data()}); return;
      case CUDA_R_16F: go(HalfLoader{ea.raw.data(), half_table()}, HalfLoader{eb.raw.data(), half_table()}); return;
      case CUDA_R_32F: go(F32Loader{ea.raw.data()}, F32Loader{eb.raw.data()}); return;
      case CUDA_R_64F: go(F64Loader{ea.raw.data()}, F64Loader{eb.raw.data()}); return;
      default: break;
    }
  }
  go(GenericLoader{&ea, sa_or_null}, GenericLoader{&eb, nullptr});
}

// The matrix product itself, on the host (see cublasLtMatmul).
#include "cublaslt_r26_libs.inc"   // (round 26 part D, docs/card-libs-r26.md: the matmul on the card's own cuBLASLt in turbo mode)

cublasStatus_t matmul_run(const MatmulDesc& md, const MatrixLayout& la, const MatrixLayout& lb, const MatrixLayout& lc,
                          const MatrixLayout& ld, const void* alpha, const void* A, const void* B, const void* beta,
                          const void* C, void* D, cudaStream_t stream, const vgpu::hostgpu::r36ls::Choice& choice) {
  // The copies this routine makes to reach its operands on the host are not
  // the program's (see cublasLtMatmul); a recorded launch runs this too.
  vgpu::profiling::Silence silent;
  const bool ta = md.transa != CUBLAS_OP_N, tb = md.transb != CUBLAS_OP_N;
  const int64_t m = (int64_t)ld.rows, n = (int64_t)ld.cols;
  const int64_t k = ta ? (int64_t)la.rows : (int64_t)la.cols;
  const Epilogue ep = epilogue_of(md.epilogue);
  const int pm = md.pointer_mode;

  // The inputs are complete once the stream has reached this call.
  const bool r38_queue = vgpu::hostgpu::r38lt::on();   // (round 38 part Z, patch 0235: what is queued on the host GPU is waited for only when the product is not the card's)
  if (r38_queue) vgpu_turbo_stream_wait_sim_v1(stream);
  else cudaStreamSynchronize(stream);
  R26LtTry r26;   // (round 26)
  if (r26_lt(r26, md, la, lb, lc, ld, alpha, A, B, beta, C, D, choice)) return CUBLAS_STATUS_SUCCESS;
  if (r38_queue) cudaStreamSynchronize(stream);

  // alpha and beta: scalars on the host or device, or per-row vectors on the device.
  const bool alpha_vec = pm >= CUBLASLT_POINTER_MODE_DEVICE_VECTOR;
  const bool beta_vec = pm == CUBLASLT_POINTER_MODE_DEVICE_VECTOR;
  const bool beta_zero = pm == CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO;
  const std::vector<double> alphas = alpha_vec ? read_as_double(alpha, (size_t)m, md.scale)
                                               : std::vector<double>{alpha ? read_scalar(alpha, md.scale, pm == CUBLASLT_POINTER_MODE_DEVICE) : 1.0};
  const std::vector<double> betas =
      beta_zero ? std::vector<double>{0.0}
      : beta_vec ? read_as_double(beta, (size_t)m, md.scale)
                 : std::vector<double>{beta ? read_scalar(beta, md.scale, pm == CUBLASLT_POINTER_MODE_DEVICE) : 0.0};
  bool any_beta = false;
  for (double b : betas) any_beta = any_beta || b != 0.0;
  if (any_beta && !C) return CUBLAS_STATUS_INVALID_VALUE;   // measured: beta != 0 with no C

  // A's and B's scales (row-wise, column-wise or by block along K; an unset
  // scale is 1), C's (scalar, or by block down C's columns, for a narrow C),
  // and D's: its tensor-wide scale for an FP8 D, or the input scale an FP4 D
  // is quantized with.
  const bool c_blocks = block_mode(md.c_scale_mode);
  const bool d_blocks = block_mode(md.d_out_scale_mode);
  // (Each batch's scales are read in its turn below: block scales and per-batch scalars have one tensor per batch.)

  int bias_type = md.bias_type;
  // Measured (L4, cuBLAS 13.3): under FP8 operands the default bias is BF16 for an fp32 or FP8 D, as the header's exceptions say.
  if (md.bias_type < 0)
    bias_type = (narrow(ld.type) || (ld.type == CUDA_R_32F && (narrow(la.type) || narrow(lb.type)))) ? CUDA_R_16BF : ld.type;
  if ((ep.bias || ep.bgrad || ep.bgrada || ep.bgradb) && !elem_bytes(bias_type)) return CUBLAS_STATUS_NOT_SUPPORTED;

  // The epilogue runs in fp32 for the floating-point compute types (an fp64 or int32 matmul keeps its width).
  const bool f32_epilogue = md.compute == CUBLAS_COMPUTE_32F || md.compute == CUBLAS_COMPUTE_32F_FAST_16F ||
                            md.compute == CUBLAS_COMPUTE_32F_FAST_16BF || md.compute == CUBLAS_COMPUTE_32F_FAST_TF32 ||
                            md.compute == CUBLAS_COMPUTE_32F_PEDANTIC;
  auto rnd32 = [f32_epilogue](double x) { return f32_epilogue ? (double)(float)x : x; };
  const int batch = ld.batch;
  if ((la.batch != 1 && la.batch != batch) || (lb.batch != 1 && lb.batch != batch)) return CUBLAS_STATUS_INVALID_VALUE;
  double amax = 0.0;
  std::vector<uint8_t> out_scales;
  const size_t out_tensor = d_blocks ? scale_tensor_bytes(md.d_out_scale_mode, (size_t)n, (size_t)m) : 0;
  // The scale tensor keeps the bytes the library does not write: the padding of its tiles (measured on an RTX PRO 6000:
  // a buffer pre-filled with 0xEE keeps the 0xEE outside the scales of D's blocks).
  if (d_blocks) {
    out_scales.assign(out_tensor * (size_t)batch, 0);
    if (md.d_out_scale && !out_scales.empty())
      cudaMemcpy(out_scales.data(), md.d_out_scale, out_scales.size(), cudaMemcpyDeviceToHost);
  }
  // The auxiliary buffer's element type, and (for an FP8 one) its scale and the amax it reports.
  // (Measured on an L4: under an FP8 D the default auxiliary type is BF16, while the product is rounded to fp16 before
  // the bias of RELU_AUX_BIAS and GELU_AUX_BIAS is added.)
  const int auxt = md.aux_type >= 0 ? md.aux_type : (narrow(ld.type) ? (int)CUDA_R_16BF : ld.type);
  double aux_amax = 0.0;
  double aux_scale = 1.0;
  if (md.aux_scale && narrow(auxt)) aux_scale = read_as_double(md.aux_scale, 1, CUDA_R_32F)[0];
  std::vector<double> strip;   // the sums of a strip of columns (see below)
  for (int bi = 0; bi < batch; ++bi) {
    auto base = [&](const void* p, const MatrixLayout& l) { return static_cast<const uint8_t*>(p) + batch_offset_bytes(l, bi); };
    // A's, B's and C's scales and D's, for this batch (an unset scale is 1).
    const Scales sa = load_scales(md.a_scale, md.a_scale_mode, (size_t)m, (size_t)k, bi);
    const Scales sb = load_scales(md.b_scale, md.b_scale_mode, (size_t)n, (size_t)k, bi);
    const Scales sc = c_blocks ? load_scales(md.c_scale, md.c_scale_mode, (size_t)n, (size_t)m, bi)
                               : load_scales(narrow(lc.type) ? md.c_scale : nullptr, kScaleScalar, 1, 1);
    const double sd = (is_fp8(ld.type) && !d_blocks) || (is_fp4(ld.type) && d_blocks)
                          ? load_scales(md.d_scale, md.d_scale_mode == kScalePerBatch ? kScalePerBatch : kScaleScalar, 1, 1, bi).values[0]
                          : 1.0;
    Elems ea, eb, ec, ed;
    // CPU turbo (patch 0027, docs/ergo-lt.md). Kind 1 and 2: half or bfloat16 operands with no scale (PyTorch's addmm and linear with a
    // bias, any epilogue but the two that sum an operand); the operator is then streamed from device memory by the kernels of
    // turbo_gemm16.hpp and never copied whole (1: its rows are contiguous along K; 2: its columns are). Kind 3: block-scaled FP4 or FP8
    // operands (NVFP4, MXFP8) with both operands contiguous along K, dequantised a block at a time. The sums replace those of the strict
    // chain; the epilogue below is the same code for all paths. Last-bit differences are allowed in turbo (docs/modes.md).
    const bool lt_gta = ta != (la.order == CUBLASLT_ORDER_ROW), lt_gtb = tb != (lb.order == CUBLASLT_ORDER_ROW);
    int lt_kind = 0;
    if (m > 0 && n > 0 && k > 0 && f32_epilogue && !ep.bgrada && !ep.bgradb && vgpu::simd::turbo::cpu_turbo_enabled() &&
        vgpu::turbo_gemm16::available(vgpu::simd::turbo::detect())) {
      const bool unit_a = (sa.mode == kScaleScalar || sa.mode == kScalePerBatch) && (sa.values.empty() || sa.values[0] == 1.0);
      const bool unit_b = (sb.mode == kScaleScalar || sb.mode == kScalePerBatch) && (sb.values.empty() || sb.values[0] == 1.0);
      if (la.type == lb.type && (la.type == CUDA_R_16F || la.type == CUDA_R_16BF) && unit_a && unit_b)
        lt_kind = lt_gta ? 1 : (m >= 64 || n <= 8) ? 2 : 0;   // short columns with a wide batch: the exact path is faster (measured)
      else if (block_mode(sa.mode) && sa.mode == sb.mode && lt_gta && !lt_gtb && narrow(la.type) && narrow(lb.type) &&
               is_fp4(la.type) == is_fp4(lb.type) && lt_turbo_scales_ok(sa) && lt_turbo_scales_ok(sb))
        lt_kind = 3;
    }
    if (lt_kind != 1 && lt_kind != 2) ea.load(base(A, la), span(la), la.type);
    eb.load(base(B, lb), span(lb), lb.type);
    // FAST_TF32, FAST_16F and FAST_16BF: a tensor-core kernel converts the FP32 inputs first (see gemm_input_rounding.hpp;
    // the handle's math mode is not read here, as on the card).
    if (md.compute == CUBLAS_COMPUTE_32F_FAST_TF32 || md.compute == CUBLAS_COMPUTE_32F_FAST_16F ||
        md.compute == CUBLAS_COMPUTE_32F_FAST_16BF) {
      using vgpu::gemmround::Kind;
      const Kind want = md.compute == CUBLAS_COMPUTE_32F_FAST_TF32 ? Kind::Tf32
                        : md.compute == CUBLAS_COMPUTE_32F_FAST_16F ? Kind::Fp16 : Kind::Bf16;
      int dev = 0;
      cudaGetDevice(&dev);
      Kind rk = vgpu::gemmround::effective(want, true, false, 0, m, n, k, vgpu_cublas_tf32_min_mnk_v1(dev));
      // No TF32 tensor core before Ampere: the plain FP32 product (as in cublas_api.cpp's gemm_round_kind).
      if (rk == Kind::Tf32) {
        if (vgpu::gemmtc::model_of(dev).cc < 80) rk = Kind::None;
      }
      const bool even = vgpu_cublas_tf32_ties_even_v1(dev) != 0;
      auto round_f32 = [rk, even](Elems& e) {
        if (e.t != CUDA_R_32F || e.raw.size() < 4) return;
        for (size_t i = 0; i < e.raw.size() / 4; ++i) {
          float x;
          std::memcpy(&x, e.raw.data() + 4 * i, 4);
          x = vgpu::gemmround::round_to(x, rk, even);
          std::memcpy(e.raw.data() + 4 * i, &x, 4);
        }
      };
      if (rk != Kind::None) {
        round_f32(ea);
        round_f32(eb);
      }
    }
    if (C && any_beta) ec.load(base(C, lc), span(lc), lc.type);
    // D is read too, so the gaps a leading dimension leaves come back untouched.
    uint8_t* dptr = static_cast<uint8_t*>(D) + batch_offset_bytes(ld, bi);
    ed.load(dptr, span(ld), ld.type);

    // The auxiliary buffer and the bias (or its gradient) of this batch.
    const bool relu_aux = ep.relu_aux(), gelu_aux = ep.gelu_aux();
    const int64_t aux_ld = md.aux_ld;
    std::vector<uint8_t> mask;
    Elems aux;
    uint8_t* aux_base = nullptr;
    if (relu_aux) {
      aux_base = static_cast<uint8_t*>(md.aux) + (size_t)bi * (size_t)md.aux_batch_stride / 8;
      mask.assign((size_t)((n - 1) * aux_ld + m + 7) / 8, 0);
      cudaMemcpy(mask.data(), aux_base, mask.size(), cudaMemcpyDeviceToHost);
    } else if (gelu_aux) {
      aux_base = static_cast<uint8_t*>(md.aux) + (size_t)bi * (size_t)md.aux_batch_stride * elem_bytes(auxt);
      aux.load(aux_base, (size_t)((n - 1) * aux_ld + m), auxt);
    }
    std::vector<double> hbias;
    if (ep.bias && md.bias)
      hbias = read_as_double(static_cast<const uint8_t*>(md.bias) + (size_t)bi * md.bias_batch_stride * elem_bytes(bias_type),
                             (size_t)m, bias_type);
    std::vector<double> bgrad((size_t)(ep.bgradb ? n : m), 0.0);

    // Every output is the chain  acc = acc + (((a*sa) * b) * sb)  over p in order, in double. When B's scale is 1 the
    // last factor is exact, so the chain is acc + (a' * b) with a' = a*sa: the same chain host_gemm.hpp runs for many
    // outputs at once, without changing a bit of it. (A scale on B that is not 1 keeps the loop below: its rounding
    // cannot be moved out of the chain.)
    //
    // host_gemm.hpp converts the operands to double as it packs a panel at a time (see the loaders above), so nothing
    // the size of A or B is made; its sums come a strip of columns at a time, into `strip`, and the epilogue below
    // takes each column from it in order, as it took them from the whole product: the strip's size does not depend on
    // n or k, so what is held beside the device matrices' own bytes is a few MiB at any size.
    const bool unit_sb = (sb.mode == kScaleScalar || sb.mode == kScalePerBatch) && (sb.values.empty() || sb.values[0] == 1.0);
    const bool unit_sa = (sa.mode == kScaleScalar || sa.mode == kScalePerBatch) && (sa.values.empty() || sa.values[0] == 1.0);
    const bool fast = (unit_sb || lt_kind == 3) && m > 0 && n > 0 && k > 0;
    // A stored matrix's element (r, c) is at r + c*ld, or at r*ld + c in a row-major layout, which reads as the
    // transposed operand of the column-major form host_gemm.hpp takes.
    const bool gta = ta != (la.order == CUBLASLT_ORDER_ROW), gtb = tb != (lb.order == CUBLASLT_ORDER_ROW);
    // Fills strip with the sums of columns [j0, j0 + w) of op(A) * op(B), column-major with leading dimension m.
    // The turbo sums of columns [j0, j0 + w) into strip; false (nothing usable written) when a device copy fails.
    auto lt_turbo_sums = [&](int64_t j0, int64_t w) {
      namespace tg = vgpu::turbo_gemm16;
      const auto& caps = vgpu::simd::turbo::detect();
      const size_t sk = (size_t)k, sm = (size_t)m, sw = (size_t)w;
      // (patch 0109, VGPU_TURBO_NN_ROWS=1) kind 2 (columns contiguous) with fewer than 4 output columns shares its rows out (same bits).
      const unsigned threads = w >= 4                                   ? vgpu::hostpar::plan((uint64_t)sm * sk * sw, std::numeric_limits<int64_t>::max(), 1u << 25)
                               : lt_kind == 2 && tg::nn_rows_on() ? vgpu::hostpar::thread_cap()
                                                                  : 1u;
      const auto pfor = [](unsigned nt, int64_t items, const auto& fn) { vgpu::hostpar::parallel_for(nt, items, fn); };
      if (lt_kind == 3) {
        const LtTurboTables& T = lt_turbo_tables();
        const bool fp4 = is_fp4(la.type);
        const float* const stab = sa.mode == kScaleVec16UE4M3 ? T.ue4m3 : T.ue8m0;
        const float* const atab = fp4 ? T.fp4 : la.type == CUDA_R_8F_E4M3 ? T.e4m3 : T.e5m2;
        const float* const btab = fp4 ? T.fp4 : lb.type == CUDA_R_8F_E4M3 ? T.e4m3 : T.e5m2;
        // A UE4M3 code keeps its low seven bits (from_ue4m3); the table is indexed by the byte and holds the same value for both.
        auto row = [&](const Elems& e, const Scales& s, const float* tab, size_t first, size_t outer, float* dst) {
          const auto scale = [&](int64_t b) { return stab[tiled_code(s, outer, (size_t)b)]; };
          if (fp4) tg::dequant_fp4(e.raw.data(), first, k, s.block, tab, scale, dst, caps);
          else tg::dequant_fp8(e.raw.data() + first, k, s.block, tab, scale, dst);
        };
        std::vector<float> bf(sw * sk);
        for (size_t j = 0; j < sw; ++j) row(eb, sb, btab, ((size_t)j0 + j) * (size_t)lb.ld, (size_t)j0 + j, bf.data() + j * sk);
        return tg::gemm_tn_f32d(m, w, k, bf.data(),
                                [&](float* dst, int64_t r0, int64_t nr) {
                                  for (int64_t r = 0; r < nr; ++r) row(ea, sa, atab, (size_t)(r0 + r) * (size_t)la.ld, (size_t)(r0 + r), dst + (size_t)r * sk);
                                },
                                strip.data(), m, caps, threads, pfor);
      }
      const tg::Fmt fmt = la.type == CUDA_R_16F ? tg::Fmt::F16 : tg::Fmt::Bf16;
      // Turbo with a host GPU (patch 0034, docs/ergo-cardops.md): the sums of a large strip come from the card, which keeps the operator; the epilogue below
      // is the host's as before. 0 means nothing was touched.
      int offered_dev = -1;   // (round 18: the card was offered the strip and declined; the host's time below is given to its rule)
      if ((double)sm * (double)sw * (double)sk >= 2097152.0 && m <= INT32_MAX && k <= INT32_MAX) {
        vgpu::hostgpu::CardOp c;
        c.kind = vgpu::hostgpu::CardOp::kSums;
        c.bf16 = la.type == CUDA_R_16BF;
        c.ta = lt_gta, c.tb = lt_gtb;
        c.m = (int)m, c.n = (int)w, c.kk = (int)k;
        c.a = reinterpret_cast<uintptr_t>(base(A, la)), c.lda = (int64_t)la.ld;
        c.b = reinterpret_cast<uintptr_t>(base(B, lb)) + (size_t)j0 * (lt_gtb ? 1 : (size_t)lb.ld) * 2, c.ldb = (int64_t)lb.ld;
        std::vector<float> cs(sm * sw);
        c.out = cs.data();
        int dev = 0;
        cudaGetDevice(&dev);
        if (vgpu_turbo_card_op_v1(dev, &c) == 1) {
          for (size_t i = 0; i < cs.size(); ++i) strip[i] = (double)cs[i];
          return true;
        }
        offered_dev = dev;
      }
      const auto host_t0 = std::chrono::steady_clock::now();
      // op(B)'s columns j0 .. j0 + w - 1 as contiguous runs of k elements: in place when B is stored that way.
      const uint16_t* bcols = nullptr;
      std::vector<uint16_t> bn;
      if (!lt_gtb && (int64_t)lb.ld == k) {
        bcols = reinterpret_cast<const uint16_t*>(eb.raw.data()) + (size_t)j0 * sk;
      } else {
        bn.resize(sw * sk);
        const uint16_t* const b16 = reinterpret_cast<const uint16_t*>(eb.raw.data());
        for (size_t j = 0; j < sw; ++j)
          for (size_t p = 0; p < sk; ++p)
            bn[j * sk + p] = b16[lt_gtb ? ((size_t)j0 + j) + p * (size_t)lb.ld : p + ((size_t)j0 + j) * (size_t)lb.ld];
        bcols = bn.data();
      }
      const uint16_t* const a16 = reinterpret_cast<const uint16_t*>(base(A, la));
      const auto copy = [&](uint16_t* dst, int64_t first, int64_t lines, size_t len) {
        if ((size_t)la.ld == len)
          return cudaMemcpy(dst, a16 + (size_t)first * len, (size_t)lines * len * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int64_t r = 0; r < lines; ++r)
          if (cudaMemcpy(dst + (size_t)r * len, a16 + (size_t)(first + r) * (size_t)la.ld, len * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        return true;
      };
      std::vector<float> facc(sm * sw);
      // (patch 0109, docs/cpuamx-r30.md, VGPU_TURBO_AMX=1) at least 16 rows and 16 columns: the whole operator to the host once, then the tile
      // product; an infinity or a NaN in an operand, or a host without AMX, keeps the paths below.
      if (m >= vgpu::turbo_amx::kMinCols && w >= vgpu::turbo_amx::kMinCols && vgpu::turbo_amx::usable(caps)) {
        std::vector<uint16_t> ah(sm * sk);
        if ((lt_kind == 1 ? copy(ah.data(), 0, m, sk) : copy(ah.data(), 0, k, sm)) &&
            vgpu::turbo_amx::gemm16(fmt, lt_kind == 1, m, w, k, ah.data(), lt_kind == 1 ? k : m, bcols, facc.data(), m, caps, vgpu::hostpar::thread_cap())) {
          if (offered_dev >= 0)
            vgpu_turbo_note_host_v1(offered_dev, 2, (long long)sw, (double)sm * (double)sw * (double)sk,
                                    std::chrono::duration<double>(std::chrono::steady_clock::now() - host_t0).count());
          for (size_t i = 0; i < facc.size(); ++i) strip[i] = (double)facc[i];
          return true;
        }
      }
      // Patch 0042 (docs/ergo-moe-route.md): the operator read where it lies (0024's view), the same bits as the copying pass.
      const bool ok = tg::view_products(lt_kind == 1, fmt, m, w, k, (int64_t)la.ld, a16, bcols, facc.data(), threads, pfor) ||
                      (lt_kind == 1
                           ? tg::gemm_tn(fmt, m, w, k, bcols, [&](uint16_t* d, int64_t r0, int64_t nr) { return copy(d, r0, nr, sk); }, facc.data(), m, caps, threads, pfor)
                           : tg::gemm_nn(fmt, m, w, k, bcols, [&](uint16_t* d, int64_t p0, int64_t np) { return copy(d, p0, np, sm); }, facc.data(), m, caps, threads, pfor));
      if (!ok) return false;
      if (offered_dev >= 0)
        vgpu_turbo_note_host_v1(offered_dev, 2, (long long)sw, (double)sm * (double)sw * (double)sk,
                                std::chrono::duration<double>(std::chrono::steady_clock::now() - host_t0).count());
      for (size_t i = 0; i < facc.size(); ++i) strip[i] = (double)facc[i];
      return true;
    };
    auto strip_sums = [&](int64_t j0, int64_t w) {
      if (lt_kind) {
        if (lt_turbo_sums(j0, w)) return;
        // The exact path from here on: it needs the whole operator (kinds 1 and 2 did not load it), and for a block-scaled B its own loop.
        if (ea.raw.empty()) ea.load(base(A, la), span(la), la.type);
        if (lt_kind == 3) {
          for (int64_t jj = 0; jj < w; ++jj)
            for (int64_t i = 0; i < m; ++i) {
              double acc = 0.0;
              for (int64_t p = 0; p < k; ++p)
                acc += ea.get(ta ? at(la, p, i) : at(la, i, p)) * sa.at((size_t)i, (size_t)p) *
                       eb.get(tb ? at(lb, j0 + jj, p) : at(lb, p, j0 + jj)) * sb.at((size_t)(j0 + jj), (size_t)p);
              strip[(size_t)(i + jj * m)] = acc;
            }
          return;
        }
      }
      double* const out = strip.data();
      const int64_t boff = gtb ? j0 : j0 * (int64_t)lb.ld;
      with_loaders(ea, unit_sa ? nullptr : &sa, eb, [&](const auto& LA, const auto& LB) {
        vgpu::hostgemm::gemm_with<double>(gta, gtb, m, w, k, LA, (int64_t)la.ld, Shifted<std::decay_t<decltype(LB)>>{LB, boff},
                                          (int64_t)lb.ld, [=](int64_t i, int64_t j, double acc) { out[(size_t)(i + j * m)] = acc; });
      });
    };
    int64_t strip_width = 0, strip_j0 = 0, strip_end = 0;
    if (fast) {
      constexpr int64_t kStripBytes = int64_t(8) << 20;
      strip_width = std::max<int64_t>(1, kStripBytes / (int64_t)(sizeof(double) * (size_t)m));
      strip_width = strip_width >= 128 ? strip_width - strip_width % 128 : strip_width >= 32 ? strip_width - strip_width % 32 : 32;
      strip_width = std::min<int64_t>(strip_width, n);
      if (strip.size() < (size_t)m * (size_t)strip_width) strip.resize((size_t)m * (size_t)strip_width);
    }
    std::vector<double> col((size_t)m);
    for (int64_t j = 0; j < n; ++j) {
      if (fast && j >= strip_end) {   // the next strip of columns
        strip_j0 = j;
        strip_end = std::min<int64_t>(n, j + strip_width);
        strip_sums(j, strip_end - j);
      }
      for (int64_t i = 0; i < m; ++i) {
        double acc = 0.0;
        if (fast) {
          acc = strip[(size_t)(i + (j - strip_j0) * m)];
        } else {
          for (int64_t p = 0; p < k; ++p)
            acc += ea.get(ta ? at(la, p, i) : at(la, i, p)) * sa.at((size_t)i, (size_t)p) *
                   eb.get(tb ? at(lb, j, p) : at(lb, p, j)) * sb.at((size_t)j, (size_t)p);
        }
        const double al = alphas[alpha_vec ? (size_t)i : 0], be = betas[beta_vec ? (size_t)i : 0];
        // The epilogue runs in fp32 as the card's does: the product, the C term and the bias are each rounded to
        // fp32 (measured on an L4: a bias that is not exact in fp32 moves FP8 rounding ties).
        double v = rnd32(al * acc);
        if (be != 0.0 && !ec.raw.empty()) v = rnd32(v + rnd32(be * sc.at((size_t)j, (size_t)i) * ec.get(at(lc, i, j))));
        // RELU_AUX_BIAS and GELU_AUX_BIAS add the bias to the product already rounded to the output type (measured: a bf16 D
        // rounds 9.21875 to 9.25 before adding -2, where RELU_BIAS and BIAS keep 7.21875; an FP8 D rounds to fp16).
        if (!hbias.empty() && (ep.relu || ep.gelu) && ep.aux_out) v = quantize(v, narrow(ld.type) ? (int)CUDA_R_16F : ld.type);
        if (!hbias.empty()) v = rnd32(v + rnd32(hbias[(size_t)i]));
        const size_t ax = (size_t)(j * aux_ld + i);
        if (ep.relu) {
          if (relu_aux) {
            uint8_t& byte = mask[ax / 8];
            byte = (uint8_t)((byte & ~(1u << (ax % 8))) | ((v < 0.0 ? 0u : 1u) << (ax % 8)));
          }
          v = v > 0.0 ? v : 0.0;
        } else if (ep.gelu) {
          if (gelu_aux) {
            aux.set(ax, v * aux_scale);   // an FP8 auxiliary output is scaled by EPILOGUE_AUX_SCALE (documentation-derived)
            aux_amax = std::fmax(aux_amax, std::fabs(v));
          }
          v = gelu((float)v);
        } else if (ep.drelu) {
          if (!((mask[ax / 8] >> (ax % 8)) & 1)) v = 0.0;
        } else if (ep.dgelu) {
          v *= gelu_grad((float)aux.get(ax));
        }
        // The bias gradient sums the values as stored in D's type, in fp32 (measured: DRELU_BGRAD into bf16).
        if (ep.bgrad) bgrad[(size_t)i] = rnd32(bgrad[(size_t)i] + quantize(v, narrow(ld.type) ? (int)CUDA_R_16BF : ld.type));
        amax = std::fmax(amax, std::fabs(v));
        col[(size_t)i] = v;
      }
      if (d_blocks) {   // an FP4 D's input scale applies before the quantization
        if (sd != 1.0)
          for (auto& v : col) v *= sd;
        quantize_column(ed, ld, j, col, md.d_out_scale_mode, out_scales, (size_t)m, (size_t)bi * out_tensor);
      } else {
        for (int64_t i = 0; i < m; ++i) ed.set(at(ld, i, j), rnd32(col[(size_t)i] * sd));
      }
    }
    ed.save(dptr);
    if (relu_aux && ep.relu) cudaMemcpy(aux_base, mask.data(), mask.size(), cudaMemcpyHostToDevice);
    if (gelu_aux && ep.gelu) aux.save(aux_base);
    // The bias gradients: of the epilogue's output, or of op(A) or op(B) over K.
    if (ep.bgrada)
      for (int64_t i = 0; i < m; ++i)
        for (int64_t p = 0; p < k; ++p) bgrad[(size_t)i] += ea.get(ta ? at(la, p, i) : at(la, i, p));
    if (ep.bgradb)
      for (int64_t j = 0; j < n; ++j)
        for (int64_t p = 0; p < k; ++p) bgrad[(size_t)j] += eb.get(tb ? at(lb, j, p) : at(lb, p, j));
    if (ep.bgrad || ep.bgrada || ep.bgradb) {
      Elems g;
      g.t = bias_type;
      g.raw.assign(bgrad.size() * elem_bytes(bias_type), 0);
      for (size_t i = 0; i < bgrad.size(); ++i) g.set(i, bgrad[i]);
      g.save(static_cast<uint8_t*>(const_cast<void*>(md.bias)) + (size_t)bi * md.bias_batch_stride * elem_bytes(bias_type));
    }
  }
  if (d_blocks) cudaMemcpy(md.d_out_scale, out_scales.data(), out_scales.size(), cudaMemcpyHostToDevice);
  if (md.amax_d) {
    const float a = (float)amax;
    cudaMemcpy(md.amax_d, &a, sizeof a, cudaMemcpyHostToDevice);
  }
  if (md.aux_amax && ep.gelu_aux() && ep.gelu) {   // the largest magnitude written to the auxiliary buffer, before its scale
    const float a = (float)aux_amax;
    cudaMemcpy(md.aux_amax, &a, sizeof a, cudaMemcpyHostToDevice);
  }
  return CUBLAS_STATUS_SUCCESS;
}

}  // namespace

VGPU_EXPORT cublasStatus_t cublasLtMatmul(cublasLtHandle_t h, cublasLtMatmulDesc_t desc,
                                          const void* alpha, const void* A,
                                          cublasLtMatrixLayout_t Adesc, const void* B,
                                          cublasLtMatrixLayout_t Bdesc, const void* beta,
                                          const void* C, cublasLtMatrixLayout_t Cdesc, void* D,
                                          cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t* algo,
                                          void*, size_t workspace, cudaStream_t stream) {
  // The copies this routine makes to reach its operands on the host are not
  // the program's: on a card the product is a kernel and whatever it moves is
  // inside it. (No kernel record is made for it either.)
  vgpu::profiling::Silence silent;
  // Any handle will do, not only one cublasLtCreate made: a cuBLAS handle is
  // a valid cuBLASLt handle, and PyTorch passes its cuBLAS handle here. This
  // library keeps nothing in a handle.
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!known(desc) || !known(Adesc) || !known(Bdesc) || !known(Ddesc)) return CUBLAS_STATUS_INVALID_VALUE;
  const auto& md = *reinterpret_cast<MatmulDesc*>(desc);
  const auto& la = *reinterpret_cast<MatrixLayout*>(Adesc);
  const auto& lb = *reinterpret_cast<MatrixLayout*>(Bdesc);
  const auto& ld = *reinterpret_cast<MatrixLayout*>(Ddesc);
  const auto& lc = known(Cdesc) ? *reinterpret_cast<MatrixLayout*>(Cdesc) : ld;

  // Measured on an RTX 3060 and an L4: beta != 0 with no C is refused before any algorithm is looked for.
  if (!C && beta && md.pointer_mode == CUBLASLT_POINTER_MODE_HOST && read_scalar(beta, md.scale, false) != 0.0)
    return CUBLAS_STATUS_INVALID_VALUE;
  const cublasStatus_t verdict = validate(md, la, lb, lc, ld, true);
  if (verdict != CUBLAS_STATUS_SUCCESS) {
    if (trace() || (!quiet() && verdict == CUBLAS_STATUS_NOT_SUPPORTED))
      std::fprintf(stderr, "[vgpu] cublasLtMatmul: refused, status %d (A=%d B=%d C=%d D=%d, epilogue %d)\n",
                   (int)verdict, (int)la.type, (int)lb.type, (int)lc.type, (int)ld.type, (int)md.epilogue);
    return verdict;
  }
  const vgpu::hostgpu::r36ls::Choice choice = r36ls_choice(algo, workspace);   // (round 36, patch 0189)
  // Inside a captured region the call is recorded, not run: it executes at each
  // launch of the graph, over what the graph's kernels have produced by then
  // (cudaStreamSynchronize and the host copies in matmul_run are not allowed on
  // a capturing stream, and would read operands that do not exist yet). The
  // descriptors the caller destroys after the capture, and host-side alpha and
  // beta, are copied into the closure; device pointers are read at launch.
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (stream && cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusActive) {
    auto md2 = std::make_shared<MatmulDesc>(md);
    auto la2 = std::make_shared<MatrixLayout>(la), lb2 = std::make_shared<MatrixLayout>(lb);
    auto lc2 = std::make_shared<MatrixLayout>(lc), ld2 = std::make_shared<MatrixLayout>(ld);
    const bool host_scalars = md.pointer_mode == CUBLASLT_POINTER_MODE_HOST;
    const size_t sbytes = elem_bytes(md.scale) ? elem_bytes(md.scale) : 16;
    auto hold = [&](const void* p) {
      std::shared_ptr<std::vector<uint8_t>> v;
      if (p && host_scalars) {
        const auto* b = static_cast<const uint8_t*>(p);
        v = std::make_shared<std::vector<uint8_t>>(b, b + sbytes);
      }
      return v;
    };
    auto ha = hold(alpha), hb = hold(beta);
    const void *dalpha = alpha, *dbeta = beta;
    if (vgpu_record_host_op_if_capturing(stream, [=] {
          matmul_run(*md2, *la2, *lb2, *lc2, *ld2, ha ? ha->data() : dalpha, A, B, hb ? hb->data() : dbeta, C, D, stream, choice);
        }))
      return CUBLAS_STATUS_SUCCESS;
  }
  return matmul_run(md, la, lb, lc, ld, alpha, A, B, beta, C, D, stream, choice);
}

// One algorithm is offered: there is nothing to tune when the math runs on the
// host, and callers only need a valid heuristic result to proceed. A
// descriptor the matmul would refuse gets no algorithm and the matmul's
// answer, as on the card.
VGPU_EXPORT cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t, cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
    cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc, cublasLtMatmulPreference_t pref, int requested,
    cublasLtMatmulHeuristicResult_t* results, int* returned) {
  if (!results || !returned || requested < 1) return CUBLAS_STATUS_INVALID_VALUE;
  *returned = 0;
  if (known(desc) && known(Adesc) && known(Bdesc) && known(Ddesc)) {
    const auto& ld = *reinterpret_cast<MatrixLayout*>(Ddesc);
    const cublasStatus_t st =
        validate(*reinterpret_cast<MatmulDesc*>(desc), *reinterpret_cast<MatrixLayout*>(Adesc),
                 *reinterpret_cast<MatrixLayout*>(Bdesc), known(Cdesc) ? *reinterpret_cast<MatrixLayout*>(Cdesc) : ld,
                 ld, false);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
  }
  std::memset(&results[0], 0, sizeof(results[0]));
  results[0].state = CUBLAS_STATUS_SUCCESS;
  results[0].workspaceSize = 0;
  results[0].wavesCount = 1.0f;
  if (known(pref)) r36ls_mark(&results[0].algo, reinterpret_cast<Preference*>(pref)->set);   // (round 36, patch 0189)
  *returned = 1;
  return CUBLAS_STATUS_SUCCESS;
}

// ---- an algorithm's configuration (what a tuner builds) ----------------------
//
// The math runs on the host, so every algorithm computes the same thing and
// nothing in a configuration changes it: a configuration is a record that can
// be set, read back and checked. The 64-byte algo holds its id in the first 4
// bytes and each configuration attribute in a slot of its own after them.
// A tuner that tries every tile or stage count finds them all accepted, and
// all equally fast.
namespace {
size_t algo_attr_size(cublasLtMatmulAlgoConfigAttributes_t a) {
  switch (static_cast<int>(a)) {
    case CUBLASLT_ALGO_CONFIG_ID: case CUBLASLT_ALGO_CONFIG_TILE_ID: case CUBLASLT_ALGO_CONFIG_SPLITK_NUM:
    case CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME: case CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING:
    case CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION: case CUBLASLT_ALGO_CONFIG_STAGES_ID: return 4;
    case CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID: case CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID: return 2;
    default: return 0;
  }
}
size_t algo_attr_offset(cublasLtMatmulAlgoConfigAttributes_t a) {
  return static_cast<int>(a) == CUBLASLT_ALGO_CONFIG_ID ? 0 : 8 + 4 * static_cast<size_t>(a);
}
}  // namespace

VGPU_EXPORT cublasStatus_t cublasLtMatmulAlgoInit(cublasLtHandle_t, cublasComputeType_t, cudaDataType_t,
                                                  cudaDataType_t, cudaDataType_t, cudaDataType_t, cudaDataType_t,
                                                  int algoId, cublasLtMatmulAlgo_t* algo) {
  if (!algo || algoId < 0) return CUBLAS_STATUS_INVALID_VALUE;
  std::memset(algo, 0, sizeof(*algo));
  const uint32_t id = static_cast<uint32_t>(algoId);
  std::memcpy(algo, &id, sizeof id);
  return CUBLAS_STATUS_SUCCESS;
}

VGPU_EXPORT cublasStatus_t cublasLtMatmulAlgoConfigSetAttribute(cublasLtMatmulAlgo_t* algo,
                                                                cublasLtMatmulAlgoConfigAttributes_t attr,
                                                                const void* buf, size_t sizeInBytes) {
  const size_t n = algo_attr_size(attr);
  if (!algo || !buf || n == 0 || sizeInBytes != n) return CUBLAS_STATUS_INVALID_VALUE;
  std::memcpy(reinterpret_cast<char*>(algo) + algo_attr_offset(attr), buf, n);
  return CUBLAS_STATUS_SUCCESS;
}

VGPU_EXPORT cublasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t* algo,
                                                                cublasLtMatmulAlgoConfigAttributes_t attr,
                                                                void* buf, size_t sizeInBytes,
                                                                size_t* sizeWritten) {
  const size_t n = algo_attr_size(attr);
  if (!algo || n == 0) return CUBLAS_STATUS_INVALID_VALUE;
  if (sizeWritten) *sizeWritten = n;
  if (sizeInBytes == 0 && !buf) return CUBLAS_STATUS_SUCCESS;   // a size query
  if (!buf || sizeInBytes < n) return CUBLAS_STATUS_INVALID_VALUE;
  std::memcpy(buf, reinterpret_cast<const char*>(algo) + algo_attr_offset(attr), n);
  return CUBLAS_STATUS_SUCCESS;
}

// What the matmul itself would say about these descriptors; the algorithm adds
// no requirement of its own (no workspace, one wave). The algo is not touched.
VGPU_EXPORT cublasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t, cublasLtMatmulDesc_t desc,
                                                   cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
                                                   cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
                                                   const cublasLtMatmulAlgo_t* algo,
                                                   cublasLtMatmulHeuristicResult_t* result) {
  if (!algo || !result) return CUBLAS_STATUS_INVALID_VALUE;
  if (known(desc) && known(Adesc) && known(Bdesc) && known(Ddesc)) {
    const auto& ld = *reinterpret_cast<MatrixLayout*>(Ddesc);
    const cublasStatus_t st =
        validate(*reinterpret_cast<MatmulDesc*>(desc), *reinterpret_cast<MatrixLayout*>(Adesc),
                 *reinterpret_cast<MatrixLayout*>(Bdesc), known(Cdesc) ? *reinterpret_cast<MatrixLayout*>(Cdesc) : ld,
                 ld, false);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
  } else {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  const cublasLtMatmulAlgo_t keep = result->algo;   // "algo field is never updated"
  std::memset(result, 0, sizeof(*result));
  result->algo = keep;
  result->state = CUBLAS_STATUS_SUCCESS;
  result->workspaceSize = 0;
  result->wavesCount = 1.0f;
  return CUBLAS_STATUS_SUCCESS;
}

// The two stream forms cublasLt.h of CUDA 13.5 declares (cublasLtMatmulAlgoGetHeuristicForStream, cublasLtMatmulAlgoCheckForStream;
// read from that header, 2026-12-08, not run against NVIDIA's library). The header says the stream gives "the execution context"
// and "context limitations", and the status codes are those of the calls without it; the device here has one context and no
// limitation a stream could change, so each answers what the call without the stream answers.
VGPU_EXPORT cublasStatus_t cublasLtMatmulAlgoGetHeuristicForStream(
    cublasLtHandle_t h, cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
    cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc, cublasLtMatmulPreference_t pref, int requested,
    cublasLtMatmulHeuristicResult_t* results, int* returned, cudaStream_t) {
  return cublasLtMatmulAlgoGetHeuristic(h, desc, Adesc, Bdesc, Cdesc, Ddesc, pref, requested, results, returned);
}
VGPU_EXPORT cublasStatus_t cublasLtMatmulAlgoCheckForStream(cublasLtHandle_t h, cublasLtMatmulDesc_t desc,
                                                            cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
                                                            cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
                                                            const cublasLtMatmulAlgo_t* algo,
                                                            cublasLtMatmulHeuristicResult_t* result, cudaStream_t) {
  return cublasLtMatmulAlgoCheck(h, desc, Adesc, Bdesc, Cdesc, Ddesc, algo, result);
}
