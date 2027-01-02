// Round 30 part B (patch 0101, docs/ollbig-r30.md): a cuBLAS product whose B lies across two mappings of the virtual memory API, as ggml's memory pool
// maps its buffer in 2 MiB pieces (gpt-oss:20b's activations of 2.8-4 MiB). For run_host_gpu_r28_libs2_stub.sh step 8 (VGPU_HOST_GPU_LIBSPAN).
// Reserve 8 MiB, map two 2 MiB handles back to back, put B (512 x 512 floats, 1 MiB) 512 KiB below the second one's start; A and C are ordinary
// allocations. C = A B (16 x 512 x 512, small integers: exact in floats in any order of the sums). Prints the status, C's sum, its first element, and
// marked=1 when C's elements are over 100000 (the stand-in card library's STUB_GEMM_MARK).
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { std::printf("FAIL %s -> %d\n", #x, static_cast<int>(r_)); return 1; } } while (0)

int main() {
  const size_t G = 2u << 20;
  const int m = 16, n = 512, k = 512;
  cudaFree(0);
  CUdeviceptr va = 0;
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  CK(cuMemAddressReserve(&va, 4 * G, 0, 0, 0));
  CUmemGenericAllocationHandle h0 = 0, h1 = 0;
  CK(cuMemCreate(&h0, G, &prop, 0));
  CK(cuMemCreate(&h1, G, &prop, 0));
  CK(cuMemMap(va, G, 0, h0, 0));
  CK(cuMemMap(va + G, G, 0, h1, 0));
  CUmemAccessDesc rw = {};
  rw.location = prop.location;
  rw.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CK(cuMemSetAccess(va, 2 * G, &rw, 1));
  std::vector<float> ha((size_t)m * k), hb((size_t)k * n), hc((size_t)m * n);
  for (size_t i = 0; i < ha.size(); ++i) ha[i] = (float)((int)(i % 5) - 2);
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = (float)((int)(i % 7) - 3);
  float *a = nullptr, *c = nullptr;
  cudaMalloc(&a, ha.size() * 4);
  cudaMalloc(&c, hc.size() * 4);
  float* b = reinterpret_cast<float*>(va + G - (512u << 10));
  cudaMemcpy(a, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(b, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice);
  cudaMemset(c, 0, hc.size() * 4);
  cublasHandle_t h;
  if (cublasCreate(&h)) return 2;
  const float one = 1.0f, zero = 0.0f;
  const int st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, a, CUDA_R_32F, m, b, CUDA_R_32F, k, &zero, c, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT);
  cudaDeviceSynchronize();
  cudaMemcpy(hc.data(), c, hc.size() * 4, cudaMemcpyDeviceToHost);
  double s = 0;
  bool marked = false;
  for (float v : hc) {
    s += v;
    marked = marked || v > 100000.0f;
  }
  std::printf("libspan status=%d sum=%.1f c0=%.1f marked=%d\n", st, s, hc[0], marked ? 1 : 0);
  return 0;
}
