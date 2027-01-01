/* Round 28 part Q (patch 0073, docs/libs2-r28.md): stand-in card libraries for run_host_gpu_r28_libs2_stub.sh. One source, built three times: as
 * libcublasLt.so.13 and libcublas.so.13 (the entry points patch 0061's loader asks for, which do nothing) and as libcufft.so.12, whose "transform" is
 * out[i] = in[i] + 1 over the floats of the plan, computed in the stand-in driver's card memory (STUB_KEEP_MEMORY=1) through the driver's own copies. So a
 * program's output shows which side computed a transform, with no card. STUB_LIBS2_PLAN_FAIL=<status>: the plan is refused with that status. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void* g_handle = (void*)0x1;
#define NOP(name) int name(void) { return 0; }
int cublasCreate_v2(void** h) { *h = g_handle; return 0; }
int cublasLtCreate(void** h) { *h = g_handle; return 0; }
NOP(cublasSetMathMode) NOP(cublasSetPointerMode_v2) NOP(cublasSetWorkspace_v2) NOP(cublasGemmEx) NOP(cublasGemmStridedBatchedEx) NOP(cublasGemmBatchedEx)
NOP(cublasLtMatmulDescCreate) NOP(cublasLtMatmulDescSetAttribute) NOP(cublasLtMatmulDescDestroy) NOP(cublasLtMatrixLayoutCreate)
NOP(cublasLtMatrixLayoutSetAttribute) NOP(cublasLtMatrixLayoutDestroy) NOP(cublasLtMatmulPreferenceCreate) NOP(cublasLtMatmulPreferenceSetAttribute)
NOP(cublasLtMatmulPreferenceDestroy) NOP(cublasLtMatmulAlgoGetHeuristic) NOP(cublasLtMatmul)

/* The driver of this namespace: the stand-in driver, by the path the test gave the simulator (already loaded here, so this is the same object). */
static int (*g_dtoh)(void*, uint64_t, size_t);
static int (*g_htod)(uint64_t, const void*, size_t);
static int driver(void) {
  if (g_dtoh && g_htod) return 0;
  const char* path = getenv("VGPU_HOST_GPU_LIBCUDA");
  void* d = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : 0;
  if (!d) return 1;
  g_dtoh = (int (*)(void*, uint64_t, size_t))dlsym(d, "cuMemcpyDtoH_v2");
  g_htod = (int (*)(uint64_t, const void*, size_t))dlsym(d, "cuMemcpyHtoD_v2");
  return g_dtoh && g_htod ? 0 : 1;
}
static struct { long long floats; } g_plans[16];
static int g_nplans;
int cufftCreate(int* plan) {
  if (g_nplans == 16) return 2;
  *plan = g_nplans++;
  return 0;
}
int cufftMakePlanMany64(int plan, int rank, long long* n, long long* inembed, long long istride, long long idist, long long* onembed, long long ostride, long long odist,
                        int type, long long batch, size_t* work) {
  (void)inembed; (void)istride; (void)idist; (void)onembed; (void)ostride; (void)odist;
  const char* f = getenv("STUB_LIBS2_PLAN_FAIL");
  if (f && *f) return atoi(f);
  if (plan < 0 || plan >= g_nplans || type != 0x29) return 3;   /* CUFFT_C2C only */
  long long pts = batch;
  for (int i = 0; i < rank; ++i) pts *= n[i];
  g_plans[plan].floats = 2 * pts;
  if (work) *work = 0;
  return 0;
}
int cufftXtExec(int plan, void* in, void* out, int direction) {
  (void)direction;
  if (plan < 0 || plan >= g_nplans || driver()) return 11;
  const size_t bytes = (size_t)g_plans[plan].floats * sizeof(float);
  float* v = (float*)malloc(bytes);
  if (!v || g_dtoh(v, (uint64_t)(uintptr_t)in, bytes)) { free(v); return 11; }
  for (long long i = 0; i < g_plans[plan].floats; ++i) v[i] += 1.0f;
  const int r = g_htod((uint64_t)(uintptr_t)out, v, bytes);
  free(v);
  return r ? 11 : 0;
}
int cufftDestroy(int plan) { (void)plan; return 0; }
