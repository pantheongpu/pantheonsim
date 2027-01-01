// Driver API only (no libcudart): cuModuleLoadData of a PTX string, cuLaunchKernel, cuMemAlloc/cuMemcpy, events.
// Built with: gcc driver_vadd.c -I/usr/local/cuda/include -lcuda   (links libcuda.so.1 -> our shim)
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static const char *ptx =
".version 8.0\n.target sm_80\n.address_size 64\n"
".visible .entry vadd(.param .u64 a, .param .u64 b, .param .u64 c, .param .u32 n)\n{\n"
" .reg .pred %p<2>; .reg .f32 %f<4>; .reg .b32 %r<6>; .reg .b64 %rd<11>;\n"
" ld.param.u64 %rd1, [a]; ld.param.u64 %rd2, [b]; ld.param.u64 %rd3, [c]; ld.param.u32 %r2, [n];\n"
" mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ntid.x; mov.u32 %r5, %tid.x; mad.lo.s32 %r1, %r3, %r4, %r5;\n"
" setp.ge.s32 %p1, %r1, %r2;\n @%p1 bra DONE;\n"
" cvta.to.global.u64 %rd4, %rd1; mul.wide.s32 %rd5, %r1, 4; add.s64 %rd6, %rd4, %rd5;\n"
" cvta.to.global.u64 %rd7, %rd2; add.s64 %rd8, %rd7, %rd5;\n"
" ld.global.f32 %f1, [%rd6]; ld.global.f32 %f2, [%rd8]; add.f32 %f3, %f1, %f2;\n"
" cvta.to.global.u64 %rd9, %rd3; add.s64 %rd10, %rd9, %rd5; st.global.f32 [%rd10], %f3;\n"
"DONE:\n ret;\n}\n";

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char *s_ = "?"; cuGetErrorName(r_, &s_); fprintf(stderr, "CUDA driver error %d (%s) at line %d\n", (int)r_, s_, __LINE__); return 1; } } while (0)

int main(void) {
  CK(cuInit(0));
  int n_dev = 0; CK(cuDeviceGetCount(&n_dev));
  CUdevice dev; CK(cuDeviceGet(&dev, 0));
  char name[256]; CK(cuDeviceGetName(name, sizeof name, dev));
  int warp = 0; CK(cuDeviceGetAttribute(&warp, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev));
  printf("devices=%d warpSize=%d\n", n_dev, warp);
  CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CUmodule mod; CK(cuModuleLoadData(&mod, ptx));
  CUfunction fn; CK(cuModuleGetFunction(&fn, mod, "vadd"));
  const int n = 4096; size_t bytes = n * sizeof(float);
  float *a = malloc(bytes), *b = malloc(bytes), *c = malloc(bytes);
  for (int i = 0; i < n; i++) { a[i] = (float)i; b[i] = 0.5f * (float)i; }
  CUdeviceptr da, db, dc;
  CK(cuMemAlloc(&da, bytes)); CK(cuMemAlloc(&db, bytes)); CK(cuMemAlloc(&dc, bytes));
  CK(cuMemcpyHtoD(da, a, bytes)); CK(cuMemcpyHtoD(db, b, bytes)); CK(cuMemsetD32(dc, 0, n));
  CUstream st; CK(cuStreamCreate(&st, 0));
  CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  int nn = n; void *args[] = { &da, &db, &dc, &nn };
  CK(cuEventRecord(e0, st));
  CK(cuLaunchKernel(fn, n / 256, 1, 1, 256, 1, 1, 0, st, args, NULL));
  CK(cuEventRecord(e1, st));
  CK(cuStreamSynchronize(st));
  float ms = -1; CK(cuEventElapsedTime(&ms, e0, e1));
  CK(cuMemcpyDtoH(c, dc, bytes));
  int bad = 0; for (int i = 0; i < n; i++) if (c[i] != a[i] + b[i]) bad++;
  printf("mismatches=%d c[4095]=%.1f elapsed_ok=%d\n", bad, c[n - 1], ms >= 0);
  /* the rest of the driver calls the shim implements */
  int dv = 0; CK(cuDriverGetVersion(&dv)); size_t tot = 0; CK(cuDeviceTotalMem(&tot, dev));
  size_t fr = 0, tt = 0; CK(cuMemGetInfo(&fr, &tt)); CK(cuCtxSynchronize());
  CUcontext cur = NULL; CK(cuCtxGetCurrent(&cur));
  printf("driver version %d, total mem ok=%d, meminfo ok=%d, current ctx set=%d\n", dv, tot > 0, fr > 0 && fr <= tt, cur != NULL);
  CUdeviceptr dd; CK(cuMemAlloc(&dd, bytes));
  CK(cuMemcpyDtoD(dd, dc, bytes)); CK(cuMemsetD8(dc, 0, bytes)); CK(cuMemsetD32Async(dc, 0x3f800000u, n, st));
  float *pin; CK(cuMemAllocHost((void **)&pin, bytes));
  CK(cuMemcpyDtoHAsync(pin, dc, bytes, st)); CK(cuStreamSynchronize(st));
  int ones = 0; for (int i = 0; i < n; i++) ones += pin[i] == 1.0f;
  CK(cuMemcpyHtoDAsync(dd, a, bytes, st)); CK(cuStreamQuery(st) == CUDA_ERROR_NOT_READY ? CUDA_SUCCESS : cuStreamSynchronize(st));
  CK(cuMemcpyDtoH(c, dd, bytes)); for (int i = 0; i < n; i++) if (c[i] != a[i]) bad++;
  CUevent e2; CK(cuEventCreate(&e2, 0)); CK(cuEventRecord(e2, st)); CK(cuStreamWaitEvent(st, e2, 0));
  CK(cuEventSynchronize(e2)); CK(cuEventQuery(e2)); CK(cuEventDestroy(e2)); CK(cuEventDestroy(e0)); CK(cuEventDestroy(e1));
  CK(cuStreamDestroy(st)); CK(cuMemFreeHost(pin)); CK(cuMemFree(dd));
  printf("memset32 ones=%d of %d\n", ones, n);
  CUmodule mod2; CK(cuModuleLoadDataEx(&mod2, ptx, 0, NULL, NULL)); CK(cuModuleUnload(mod2));
  const char *es = NULL, *en = NULL; cuGetErrorString(CUDA_ERROR_INVALID_VALUE, &es); cuGetErrorName(CUDA_ERROR_INVALID_VALUE, &en);
  printf("error strings: %s | %s\n", en, es);
  CK(cuMemFree(da)); CK(cuMemFree(db)); CK(cuMemFree(dc)); CK(cuModuleUnload(mod));
  printf(bad ? "Test FAILED\n" : "Test PASSED\n");
  return bad != 0;
}
