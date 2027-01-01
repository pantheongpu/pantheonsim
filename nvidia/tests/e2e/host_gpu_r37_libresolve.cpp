// Round 37 part N (docs/libresolve-r37.md): one call of every CUDA library turbo can send to the card, so that the loader's log shows what each opens.
//   g++ -O1 -I$CUDA/include host_gpu_r37_libresolve.cpp -L$CUDA/lib64 -lcublas -lcublasLt -lcufft -lcusolver -lcusparse -lcurand -lnvrtc -lcuda -lcudart -o libs
//   libs [blas|lt|fft|solver|sparse|rand|nvrtc|all]...      prints one line per library: a sum over the result, to compare with native
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cufft.h>
#include <curand.h>
#include <cusolverDn.h>
#include <cusparse.h>
#include <nvrtc.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define OK(x) do { int r_ = static_cast<int>(x); if (r_) { std::printf("FAIL %s:%d %s = %d\n", __FILE__, __LINE__, #x, r_); std::exit(1); } } while (0)

template <class T> T* put(const std::vector<T>& v) { T* p; OK(cudaMalloc(&p, v.size() * sizeof(T))); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> double sum(const T* p, size_t n) { std::vector<T> v(n); OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); double s = 0; for (T x : v) s += std::fabs(double(x)); return s; }
std::vector<float> noise(size_t n, unsigned s = 1) { std::vector<float> v(n); for (auto& x : v) { s = s * 1664525u + 1013904223u; x = float(s >> 8) / (1 << 24) - .5f; } return v; }

void blas() {
  const int n = 1024; cublasHandle_t h; OK(cublasCreate(&h)); float *a = put(noise(n * n)), *b = put(noise(n * n, 2)), *c = put(noise(n * n, 3)); const float one = 1, zero = 0;
  for (int k = 0; k < 8; ++k) OK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a, n, b, n, &zero, c, n));
  std::printf("blas %.9g\n", sum(c, n * n));
}
void lt() {
  const int n = 1024; cublasLtHandle_t h; OK(cublasLtCreate(&h)); float *a = put(noise(n * n)), *b = put(noise(n * n, 2)), *c = put(noise(n * n, 3)); const float one = 1, zero = 0;
  cublasLtMatmulDesc_t d; cublasLtMatrixLayout_t l; cublasLtMatmulPreference_t p; OK(cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F)); OK(cublasLtMatrixLayoutCreate(&l, CUDA_R_32F, n, n, n)); OK(cublasLtMatmulPreferenceCreate(&p));
  cublasLtEpilogue_t e = CUBLASLT_EPILOGUE_RELU; OK(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof e));
  cublasLtMatmulHeuristicResult_t r; int got = 0; OK(cublasLtMatmulAlgoGetHeuristic(h, d, l, l, l, l, p, 1, &r, &got));
  void* ws = nullptr; if (r.workspaceSize) OK(cudaMalloc(&ws, r.workspaceSize));
  for (int k = 0; k < 8; ++k) OK(cublasLtMatmul(h, d, &one, a, l, b, l, &zero, c, l, c, l, &r.algo, ws, r.workspaceSize, 0));
  OK(cudaDeviceSynchronize()); std::printf("lt %.9g\n", sum(c, n * n));
}
void fft() {
  double s = 0; int refused = 0;
  for (int type : {CUFFT_C2C, CUFFT_R2C, CUFFT_Z2Z})
    for (int n : {64, 243, 1000, 1024, 1025, 2187, 4096, 6561, 8191, 16384, 16807, 65536, 65537, 177147, 1 << 20}) {
      const int batch = std::max(1, (1 << 20) / n); cufftHandle p; size_t w; OK(cufftCreate(&p));
      if (cufftMakePlan1d(p, n, static_cast<cufftType>(type), batch, &w)) { ++refused; continue; }
      const size_t el = size_t(n) * batch * (type == CUFFT_Z2Z ? 4 : 2) ; float* a = put(noise(type == CUFFT_Z2Z ? 1 : el)); float* o; OK(cudaMalloc(&o, (el + 2 * batch) * 4));
      if (type == CUFFT_Z2Z) { std::vector<double> z(el / 2); for (size_t i = 0; i < z.size(); ++i) z[i] = std::sin(double(i)); a = reinterpret_cast<float*>(put(z)); }
      OK(cudaMemset(o, 0, (el + 2 * batch) * 4));
      if (type == CUFFT_C2C) OK(cufftExecC2C(p, (cufftComplex*)a, (cufftComplex*)o, CUFFT_FORWARD)); else if (type == CUFFT_R2C) OK(cufftExecR2C(p, a, (cufftComplex*)o)); else OK(cufftExecZ2Z(p, (cufftDoubleComplex*)a, (cufftDoubleComplex*)o, CUFFT_FORWARD));
      OK(cudaDeviceSynchronize()); s += type == CUFFT_Z2Z ? sum((double*)o, el / 2) : sum(o, type == CUFFT_R2C ? size_t(n / 2 + 1) * 2 * batch : el);
      cufftDestroy(p); cudaFree(a); cudaFree(o);
    }
  for (int n : {96, 256, 384}) { cufftHandle p; OK(cufftPlan3d(&p, n / 2, n / 2, n, CUFFT_C2C)); const size_t el = size_t(n / 2) * (n / 2) * n; float* a = put(noise(2 * el)); OK(cufftExecC2C(p, (cufftComplex*)a, (cufftComplex*)a, CUFFT_FORWARD)); s += sum(a, 2 * el); cufftDestroy(p); cudaFree(a); }
  std::printf("fft %.9g refused %d\n", s, refused);
}
void solver() {
  const int n = 512; auto v = noise(n * n); std::vector<double> m(n * n); for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) m[i * n + j] = double(v[i * n + j]) + v[j * n + i] + (i == j ? n : 0);
  double* a = put(m); cusolverDnHandle_t h; OK(cusolverDnCreate(&h)); int lw, info = 0, *inf = put(std::vector<int>(1)); double* w = put(std::vector<double>(n));
  OK(cusolverDnDsyevd_bufferSize(h, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, a, n, w, &lw)); double* wk; OK(cudaMalloc(&wk, size_t(lw) * 8)); OK(cusolverDnDsyevd(h, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, a, n, w, wk, lw, inf));
  double* b = put(m); OK(cusolverDnDpotrf_bufferSize(h, CUBLAS_FILL_MODE_LOWER, n, b, n, &lw)); double* w2; OK(cudaMalloc(&w2, size_t(lw) * 8)); OK(cusolverDnDpotrf(h, CUBLAS_FILL_MODE_LOWER, n, b, n, w2, lw, inf));
  OK(cudaMemcpy(&info, inf, 4, cudaMemcpyDeviceToHost)); std::printf("solver %.9g %.9g info %d\n", sum(w, n), sum(b, n * n), info);
}
void sparse() {
  const int n = 20000, k = 32; std::vector<int> rp(n + 1), ci; for (int i = 0; i < n; ++i) { rp[i] = int(ci.size()); for (int j = 0; j < k; ++j) ci.push_back((i + j * 601) % n); std::sort(ci.end() - k, ci.end()); } rp[n] = int(ci.size());
  int *r = put(rp), *c = put(ci); float *v = put(noise(ci.size())), *x = put(noise(size_t(n) * 16)), *y = put(noise(size_t(n) * 16)); cusparseHandle_t h; OK(cusparseCreate(&h)); cusparseSpMatDescr_t A; cusparseDnMatDescr_t X, Y; const float one = 1, zero = 0; size_t bs;
  OK(cusparseCreateCsr(&A, n, n, ci.size(), r, c, v, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F)); OK(cusparseCreateDnMat(&X, n, 16, n, x, CUDA_R_32F, CUSPARSE_ORDER_COL)); OK(cusparseCreateDnMat(&Y, n, 16, n, y, CUDA_R_32F, CUSPARSE_ORDER_COL));
  OK(cusparseSpMM_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, A, X, &zero, Y, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &bs)); void* b = nullptr; if (bs) OK(cudaMalloc(&b, bs));
  OK(cusparseSpMM_preprocess(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, A, X, &zero, Y, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, b)); OK(cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, A, X, &zero, Y, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, b));
  std::printf("sparse %.9g\n", sum(y, size_t(n) * 16));
}
void rnd() { curandGenerator_t g; OK(curandCreateGenerator(&g, CURAND_RNG_PSEUDO_PHILOX4_32_10)); float* p = put(std::vector<float>(1 << 20)); OK(curandGenerateUniform(g, p, 1 << 20)); OK(cudaDeviceSynchronize()); std::printf("rand %.9g\n", sum(p, 1 << 20)); }
void rtc() {   // compiled as the program runs, once to PTX and once to a cubin; the kernels go to the card like any other
  static const char* src = "template <int R> __global__ void iter(float* y, const float* x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; float v = x[i]; for (int k = 0; k < R; ++k) v = v * v - 0.25f * v + 0.1f; y[i] = v; }";
  const int n = 1 << 20; float *x = put(noise(n)), *y = put(noise(n)); int dev, maj, min; OK(cudaGetDevice(&dev)); cudaDeviceProp dp; OK(cudaGetDeviceProperties(&dp, dev)); maj = dp.major, min = dp.minor;
  for (int cubin = 0; cubin < 2; ++cubin) {
    nvrtcProgram p; OK(nvrtcCreateProgram(&p, src, "iter.cu", 0, nullptr, nullptr)); OK(nvrtcAddNameExpression(p, "iter<256>"));
    const std::string arch = std::string(cubin ? "--gpu-architecture=sm_" : "--gpu-architecture=compute_") + std::to_string(maj) + std::to_string(min); const char* o[] = {arch.c_str()};
    if (nvrtcCompileProgram(p, 1, o)) { size_t l; nvrtcGetProgramLogSize(p, &l); std::string s(l, 0); nvrtcGetProgramLog(p, &s[0]); std::printf("FAIL nvrtc: %s\n", s.c_str()); std::exit(1); }
    const char* name; OK(nvrtcGetLoweredName(p, "iter<256>", &name)); size_t sz; std::string img; if (cubin) { OK(nvrtcGetCUBINSize(p, &sz)); img.resize(sz); OK(nvrtcGetCUBIN(p, &img[0])); } else { OK(nvrtcGetPTXSize(p, &sz)); img.resize(sz); OK(nvrtcGetPTX(p, &img[0])); }
    CUmodule m; CUfunction f; OK(cuModuleLoadData(&m, img.data())); OK(cuModuleGetFunction(&f, m, name)); int cnt = n; void* a[] = {&y, &x, &cnt};
    for (int k = 0; k < 20; ++k) OK(cuLaunchKernel(f, (n + 255) / 256, 1, 1, 256, 1, 1, 0, 0, a, nullptr));
    OK(cudaDeviceSynchronize()); std::printf("nvrtc %s %.9g\n", cubin ? "cubin" : "ptx", sum(y, n)); nvrtcDestroyProgram(&p);
  }
}
int main(int c, char** v) {
  std::vector<std::string> w(v + 1, v + c); if (w.empty()) w = {"all"};
  const auto on = [&](const char* n) { for (auto& s : w) if (s == n || s == "all") return true; return false; };
  OK(cudaSetDevice(0));
  if (on("blas")) blas();
  if (on("lt")) lt();
  if (on("fft")) fft();
  if (on("solver")) solver();
  if (on("sparse")) sparse();
  if (on("rand")) rnd();
  if (on("nvrtc")) rtc();
  std::printf("END\n");
}
