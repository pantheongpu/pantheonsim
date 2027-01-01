// blas_more.cu -- the round-2 gap closers: GemmEx/SgemmEx on f16/bf16/int8, Ex family by type, grouped gemm, tpttr/trttp, 3M gemm, complex nrm2 and device-mode
// nrm2 (overflow-safe), iamax with NaN, gemv with negative sizes. Integer data and hashes where exact; %.6g text where a norm is printed.
// A10G and RX 6800 outputs are diffed (results/blas_more.diff).
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %d at line %d\n", (int)e_, __LINE__); exit(2); } } while (0)
static cublasHandle_t H;
static uint64_t rs = 99172645463325252ull;
static int rnd(int lo, int hi) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return lo + (int)(rs % (uint64_t)(hi - lo + 1)); }
static uint64_t fnv(const void* p, size_t n) { uint64_t h = 1469598103934665603ull; const unsigned char* c = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; } return h; }
template <class T> static T* dev(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
static const char* S(cublasStatus_t s) { return cublasGetStatusName(s); }
// hash the device buffer; lane = size of the float lanes whose -0.0 is canonicalised to +0.0 (0 = integer data)
static void rep(const char* name, cublasStatus_t s, const void* d, size_t bytes, int lane) {
  CK(cudaDeviceSynchronize()); std::vector<unsigned char> h(bytes); CK(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost));
  for (size_t i = 0; lane && i + lane <= bytes; i += lane) { bool neg0 = h[i + lane - 1] == 0x80; for (int k = 0; k + 1 < lane; k++) neg0 = neg0 && h[i + k] == 0; if (neg0) h[i + lane - 1] = 0; }
  printf("%-44s %-32s %016llx\n", name, S(s), (unsigned long long)fnv(h.data(), bytes));
}
template <class T> static std::vector<T> mat(size_t n, int lo = -2, int hi = 2) { std::vector<T> v(n); for (auto& x : v) x = (T)rnd(lo, hi); return v; }

int main() {
  cublasCreate(&H);
  char nm[120];
  // ---- GemmEx on other types
  { int n = 16; std::vector<float> a = mat<float>(n * n), b = mat<float>(n * n), c = mat<float>(n * n);
    std::vector<__half> ah(n * n), bh(n * n), ch(n * n); std::vector<__nv_bfloat16> ab(n * n), bb(n * n); std::vector<int8_t> ai(n * n), bi(n * n); std::vector<int32_t> ci(n * n);
    for (int i = 0; i < n * n; i++) { ah[i] = __float2half(a[i]); bh[i] = __float2half(b[i]); ch[i] = __float2half(c[i]); ab[i] = __float2bfloat16(a[i]); bb[i] = __float2bfloat16(b[i]); ai[i] = (int8_t)a[i]; bi[i] = (int8_t)b[i]; ci[i] = (int32_t)c[i]; }
    __half *dah = dev(ah), *dbh = dev(bh), *dch = dev(ch); __nv_bfloat16 *dab = dev(ab), *dbb = dev(bb); int8_t *dai = dev(ai), *dbi = dev(bi); int32_t* dci = dev(ci);
    float *dcf = dev(c), al = 2.f, be = -1.f; __half alh = __float2half(2.f), beh = __float2half(-1.f); int32_t ali = 2, bei = -1;
    rep("GemmEx f16,f16->f16 compute 16F", cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alh, dah, CUDA_R_16F, n, dbh, CUDA_R_16F, n, &beh, dch, CUDA_R_16F, n, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT), dch, n * n * 2, 2);
    CK(cudaMemcpy(dcf, c.data(), n * n * 4, cudaMemcpyHostToDevice));
    rep("GemmEx f16,f16->f32 compute 32F", cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &al, dah, CUDA_R_16F, n, dbh, CUDA_R_16F, n, &be, dcf, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), dcf, n * n * 4, 4);
    CK(cudaMemcpy(dcf, c.data(), n * n * 4, cudaMemcpyHostToDevice));
    rep("GemmEx bf16,bf16->f32 compute 32F", cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &al, dab, CUDA_R_16BF, n, dbb, CUDA_R_16BF, n, &be, dcf, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), dcf, n * n * 4, 4);
    CK(cudaMemcpy(dcf, c.data(), n * n * 4, cudaMemcpyHostToDevice));
    rep("SgemmEx f16,f16->f32", cublasSgemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, dah, CUDA_R_16F, n, dbh, CUDA_R_16F, n, &be, dcf, CUDA_R_32F, n), dcf, n * n * 4, 4);
    rep("GemmEx int8,int8->int32 compute 32I", cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &ali, dai, CUDA_R_8I, n, dbi, CUDA_R_8I, n, &bei, dci, CUDA_R_32I, n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT), dci, n * n * 4, 0);
  }
  // ---- Ex family by element type
  { int n = 13; for (int t = 0; t < 4; t++) { int dt[4] = {CUDA_R_32F, CUDA_R_64F, CUDA_C_32F, CUDA_C_64F}; size_t es[4] = {4, 8, 8, 16}; int lane[4] = {4, 8, 4, 8}; const char* tn[4] = {"R_32F", "R_64F", "C_32F", "C_64F"};
      std::vector<double> xh(64 * 2), yh(64 * 2); for (auto& v : xh) v = rnd(-3, 3); for (auto& v : yh) v = rnd(-3, 3);
      std::vector<float> xf(xh.begin(), xh.end()), yf(yh.begin(), yh.end()); void *dx, *dy; if (es[t] == 4 || es[t] == 8) { /* float or complex float: use float buffers when 4/8 bytes per element is float/cfloat */ }
      bool isf = (t == 0 || t == 2); std::vector<char> xb(es[t] * 64), yb(es[t] * 64); size_t lanes = es[t] / lane[t] * 64;
      for (size_t i = 0; i < lanes; i++) { if (isf) { ((float*)xb.data())[i] = xf[i]; ((float*)yb.data())[i] = yf[i]; } else { ((double*)xb.data())[i] = xh[i]; ((double*)yb.data())[i] = yh[i]; } }
      CK(cudaMalloc(&dx, xb.size())); CK(cudaMalloc(&dy, yb.size())); auto reset = [&]() { CK(cudaMemcpy(dx, xb.data(), xb.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dy, yb.data(), yb.size(), cudaMemcpyHostToDevice)); };
      reset(); snprintf(nm, sizeof nm, "CopyEx %s n=13 inc 2,3", tn[t]); rep(nm, cublasCopyEx(H, n, dx, (cudaDataType)dt[t], 2, dy, (cudaDataType)dt[t], 3), dy, yb.size(), lane[t]);
      reset(); snprintf(nm, sizeof nm, "SwapEx %s n=13 inc 2,3 (y)", tn[t]); rep(nm, cublasSwapEx(H, n, dx, (cudaDataType)dt[t], 2, dy, (cudaDataType)dt[t], 3), dy, yb.size(), lane[t]); rep("  (x)", CUBLAS_STATUS_SUCCESS, dx, xb.size(), lane[t]);
      double r[2] = {-1, -1}; float rf[2] = {-1, -1}; int rt = (t == 0 || t == 2) ? CUDA_R_32F : CUDA_R_64F; void* rp = isf ? (void*)rf : (void*)r;
      cublasStatus_t s = cublasAsumEx(H, n, dx, (cudaDataType)dt[t], 1, rp, (cudaDataType)rt, (cudaDataType)rt); snprintf(nm, sizeof nm, "AsumEx %s n=13", tn[t]); printf("%-44s %-32s %g\n", nm, S(s), isf ? (double)rf[0] : r[0]);
      int ix = -1; s = cublasIamaxEx(H, n, dx, (cudaDataType)dt[t], 1, &ix); snprintf(nm, sizeof nm, "IamaxEx %s n=13", tn[t]); printf("%-44s %-32s %d\n", nm, S(s), ix);
      ix = -1; s = cublasIaminEx(H, n, dx, (cudaDataType)dt[t], 1, &ix); snprintf(nm, sizeof nm, "IaminEx %s n=13", tn[t]); printf("%-44s %-32s %d\n", nm, S(s), ix);
    } }
  // ---- grouped gemm (3 groups, mixed ops)
  { const int G = 3; cublasOperation_t ta[G] = {CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_N}, tb[G] = {CUBLAS_OP_N, CUBLAS_OP_N, CUBLAS_OP_T}; int m[G] = {4, 5, 2}, n[G] = {3, 5, 6}, k[G] = {2, 5, 3}, gs[G] = {2, 1, 3};
    int lda[G] = {4, 5, 2}, ldb[G] = {2, 5, 6}, ldc[G] = {4, 5, 2}; // ta=T: A is k x m -> lda = k
    lda[1] = 5; ldb[0] = 2; ldb[2] = 6; float al[G] = {1, 2, -1}, be[G] = {0, 1, 2}; double ald[G] = {1, 2, -1}, bed[G] = {0, 1, 2};
    for (int dbl = 0; dbl < 2; dbl++) {
      std::vector<void*> pa, pb, pc; std::vector<size_t> csz; int total = 0;
      for (int g = 0; g < G; g++) for (int j = 0; j < gs[g]; j++) { size_t es = dbl ? 8 : 4; std::vector<double> a(64), b(64), c(64); for (auto& v : a) v = rnd(-2, 2); for (auto& v : b) v = rnd(-2, 2); for (auto& v : c) v = rnd(-2, 2);
        std::vector<float> af(a.begin(), a.end()), bf(b.begin(), b.end()), cf(c.begin(), c.end()); void *A, *B, *C; CK(cudaMalloc(&A, 64 * es)); CK(cudaMalloc(&B, 64 * es)); CK(cudaMalloc(&C, 64 * es));
        if (dbl) { CK(cudaMemcpy(A, a.data(), 512, cudaMemcpyHostToDevice)); CK(cudaMemcpy(B, b.data(), 512, cudaMemcpyHostToDevice)); CK(cudaMemcpy(C, c.data(), 512, cudaMemcpyHostToDevice)); }
        else { CK(cudaMemcpy(A, af.data(), 256, cudaMemcpyHostToDevice)); CK(cudaMemcpy(B, bf.data(), 256, cudaMemcpyHostToDevice)); CK(cudaMemcpy(C, cf.data(), 256, cudaMemcpyHostToDevice)); }
        pa.push_back(A); pb.push_back(B); pc.push_back(C); total++; }
      void **dpa, **dpb, **dpc; CK(cudaMalloc(&dpa, total * 8)); CK(cudaMalloc(&dpb, total * 8)); CK(cudaMalloc(&dpc, total * 8));
      CK(cudaMemcpy(dpa, pa.data(), total * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dpb, pb.data(), total * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dpc, pc.data(), total * 8, cudaMemcpyHostToDevice));
      cublasStatus_t s = dbl ? cublasDgemmGroupedBatched(H, ta, tb, m, n, k, ald, (const double* const*)dpa, lda, (const double* const*)dpb, ldb, bed, (double* const*)dpc, ldc, G, gs)
                             : cublasSgemmGroupedBatched(H, ta, tb, m, n, k, al, (const float* const*)dpa, lda, (const float* const*)dpb, ldb, be, (float* const*)dpc, ldc, G, gs);
      CK(cudaDeviceSynchronize()); uint64_t h = 1469598103934665603ull; for (int i = 0; i < total; i++) { std::vector<char> c(64 * (dbl ? 8 : 4)); CK(cudaMemcpy(c.data(), pc[i], c.size(), cudaMemcpyDeviceToHost)); h ^= fnv(c.data(), c.size()); h *= 1099511628211ull; }
      printf("%-44s %-32s %016llx\n", dbl ? "DgemmGroupedBatched 3 groups" : "SgemmGroupedBatched 3 groups", S(s), (unsigned long long)h); } }
  // ---- tpttr / trttp
  { int n = 6, ld = 8; for (int up = 0; up < 2; up++) { cublasFillMode_t f = up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER; const char* FN = up ? "U" : "L";
      { std::vector<float> ap = mat<float>(21), a(ld * n, 99.f); float *dap = dev(ap), *da = dev(a); snprintf(nm, sizeof nm, "Stpttr %s", FN); rep(nm, cublasStpttr(H, f, n, dap, da, ld), da, ld * n * 4, 4);
        std::vector<float> a2 = mat<float>(ld * n), ap2(21, 77.f); float *da2 = dev(a2), *dap2 = dev(ap2); snprintf(nm, sizeof nm, "Strttp %s", FN); rep(nm, cublasStrttp(H, f, n, da2, ld, dap2), dap2, 21 * 4, 4); }
      { std::vector<double> ap = mat<double>(21), a(ld * n, 99.0); double *dap = dev(ap), *da = dev(a); snprintf(nm, sizeof nm, "Dtpttr %s", FN); rep(nm, cublasDtpttr(H, f, n, dap, da, ld), da, ld * n * 8, 8);
        std::vector<double> a2 = mat<double>(ld * n), ap2(21, 77.0); double *da2 = dev(a2), *dap2 = dev(ap2); snprintf(nm, sizeof nm, "Dtrttp %s", FN); rep(nm, cublasDtrttp(H, f, n, da2, ld, dap2), dap2, 21 * 8, 8); }
      { std::vector<float> ap = mat<float>(42), a(ld * n * 2, 99.f); cuComplex *dap = (cuComplex*)dev(ap), *da = (cuComplex*)dev(a); snprintf(nm, sizeof nm, "Ctpttr %s", FN); rep(nm, cublasCtpttr(H, f, n, dap, da, ld), da, ld * n * 8, 4);
        std::vector<float> a2 = mat<float>(ld * n * 2), ap2(42, 77.f); cuComplex *da2 = (cuComplex*)dev(a2), *dap2 = (cuComplex*)dev(ap2); snprintf(nm, sizeof nm, "Ctrttp %s", FN); rep(nm, cublasCtrttp(H, f, n, da2, ld, dap2), dap2, 21 * 8, 4); }
      { std::vector<double> ap = mat<double>(42), a(ld * n * 2, 99.0); cuDoubleComplex *dap = (cuDoubleComplex*)dev(ap), *da = (cuDoubleComplex*)dev(a); snprintf(nm, sizeof nm, "Ztpttr %s", FN); rep(nm, cublasZtpttr(H, f, n, dap, da, ld), da, ld * n * 16, 8);
        std::vector<double> a2 = mat<double>(ld * n * 2), ap2(42, 77.0); cuDoubleComplex *da2 = (cuDoubleComplex*)dev(a2), *dap2 = (cuDoubleComplex*)dev(ap2); snprintf(nm, sizeof nm, "Ztrttp %s", FN); rep(nm, cublasZtrttp(H, f, n, da2, ld, dap2), dap2, 21 * 16, 8); }
    } }
  // ---- 3M gemm (integer data: equals the plain complex gemm exactly)
  { int m = 5, n = 4, k = 6, ld = 8; std::vector<float> A = mat<float>(2 * ld * 8), B = mat<float>(2 * ld * 8), C = mat<float>(2 * ld * 8); cuComplex *dA = (cuComplex*)dev(A), *dB = (cuComplex*)dev(B), *dC = (cuComplex*)dev(C); cuComplex a = make_cuComplex(2, 1), b = make_cuComplex(1, -1);
    rep("Cgemm3m N,N", cublasCgemm3m(H, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &a, dA, ld, dB, ld, &b, dC, ld), dC, 2 * ld * 8 * 4, 4);
    std::vector<double> Ad(A.begin(), A.end()), Bd(B.begin(), B.end()), Cd(C.begin(), C.end()); cuDoubleComplex *zA = (cuDoubleComplex*)dev(Ad), *zB = (cuDoubleComplex*)dev(Bd), *zC = (cuDoubleComplex*)dev(Cd); cuDoubleComplex za = make_cuDoubleComplex(2, 1), zb = make_cuDoubleComplex(1, -1);
    rep("Zgemm3m C,N", cublasZgemm3m(H, CUBLAS_OP_C, CUBLAS_OP_N, m, n, k, &za, zA, ld, zB, ld, &zb, zC, ld), zC, 2 * ld * 8 * 8, 8);
    CK(cudaMemcpy(dC, C.data(), C.size() * 4, cudaMemcpyHostToDevice));
    rep("Cgemm3mStridedBatched 2 batches", cublasCgemm3mStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, 3, 3, 3, &a, dA, 3, 9, dB, 3, 9, &b, dC, 3, 9, 2), dC, 2 * 9 * 8, 4); }
  // ---- nrm2: overflow-safe for complex and in device pointer mode; iamax with NaN; gemv with negative sizes
  { float xc[4] = {3e30f, 4e30f, 0, 0}; cuComplex* dc = (cuComplex*)dev(std::vector<float>(xc, xc + 4)); float r = 0; cublasStatus_t s = cublasScnrm2(H, 1, dc, 1, &r); printf("Scnrm2 {3e30+4e30i} (squares overflow): %s %.6g\n", S(s), r);
    float xs[2] = {3e-30f, 4e-30f}; cuComplex* ds = (cuComplex*)dev(std::vector<float>(xs, xs + 2)); s = cublasScnrm2(H, 1, ds, 1, &r); printf("Scnrm2 {3e-30+4e-30i} (squares underflow): %s %.6g\n", S(s), r);
    double xz[2] = {3e200, 4e200}; cuDoubleComplex* dz = (cuDoubleComplex*)dev(std::vector<double>(xz, xz + 2)); double rd = 0; s = cublasDznrm2(H, 1, dz, 1, &rd); printf("Dznrm2 {3e200+4e200i}: %s %.6g\n", S(s), rd);
    float xb[3] = {3e30f, 4e30f, 0}; float* db = dev(std::vector<float>(xb, xb + 3)); float* dr; CK(cudaMalloc(&dr, 16)); cublasSetPointerMode(H, CUBLAS_POINTER_MODE_DEVICE);
    s = cublasSnrm2(H, 3, db, 1, dr); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&r, dr, 4, cudaMemcpyDeviceToHost)); printf("Snrm2 device pointer mode {3e30,4e30}: %s %.6g\n", S(s), r);
    double* ddr; CK(cudaMalloc(&ddr, 16)); double xd[3] = {3e200, 4e200, 0}; double* dd = dev(std::vector<double>(xd, xd + 3)); s = cublasDnrm2(H, 3, dd, 1, ddr); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&rd, ddr, 8, cudaMemcpyDeviceToHost)); printf("Dnrm2 device pointer mode {3e200,4e200}: %s %.6g\n", S(s), rd);
    cublasSetPointerMode(H, CUBLAS_POINTER_MODE_HOST);
    float nn = nanf(""); float cases[6][5] = {{1, nn, 3, 4, 0}, {nn, 1, 2, 0, 0}, {1, 2, nn, 0, 0}, {nn, nn, 0, 0, 0}, {nn, 5, -7, nn, 0}, {2, nn, -9, 9, 1}}; int lens[6] = {4, 3, 3, 2, 4, 4};
    for (int c = 0; c < 6; c++) { float* d = dev(std::vector<float>(cases[c], cases[c] + 5)); int ix = -1; s = cublasIsamax(H, lens[c], d, 1, &ix); printf("Isamax NaN case %d: %s %d\n", c, S(s), ix);
      std::vector<double> dv(cases[c], cases[c] + 5); double* d2 = dev(dv); ix = -1; s = cublasIdamax(H, lens[c], d2, 1, &ix); printf("Idamax NaN case %d: %s %d\n", c, S(s), ix); }
    { float v[6] = {1, nn, 3, nn, 9, 2}; float* d = dev(std::vector<float>(v, v + 6)); int ix = -1; s = cublasIsamax(H, 3, d, 2, &ix); printf("Isamax NaN incx=2: %s %d\n", S(s), ix); }
    float* a = dev(std::vector<float>(64, 1.f)); float al = 1, be = 0; double ad = 1, bd = 0; cuComplex ca = make_cuComplex(1, 0), cb = make_cuComplex(0, 0); cuDoubleComplex za = make_cuDoubleComplex(1, 0), zb = make_cuDoubleComplex(0, 0);
    printf("Sgemv m=-1: %s, n=-1: %s, m=0: %s\n", S(cublasSgemv(H, CUBLAS_OP_N, -1, 4, &al, a, 4, a, 1, &be, a, 1)), S(cublasSgemv(H, CUBLAS_OP_N, 4, -1, &al, a, 4, a, 1, &be, a, 1)), S(cublasSgemv(H, CUBLAS_OP_N, 0, 4, &al, a, 4, a, 1, &be, a, 1)));
    printf("Dgemv m=-1: %s, n=-1: %s\n", S(cublasDgemv(H, CUBLAS_OP_N, -1, 4, &ad, (double*)a, 4, (double*)a, 1, &bd, (double*)a, 1)), S(cublasDgemv(H, CUBLAS_OP_N, 4, -1, &ad, (double*)a, 4, (double*)a, 1, &bd, (double*)a, 1)));
    printf("Cgemv m=-1: %s, Zgemv n=-1: %s\n", S(cublasCgemv(H, CUBLAS_OP_N, -1, 4, &ca, (cuComplex*)a, 4, (cuComplex*)a, 1, &cb, (cuComplex*)a, 1)), S(cublasZgemv(H, CUBLAS_OP_N, 4, -1, &za, (cuDoubleComplex*)a, 4, (cuDoubleComplex*)a, 1, &zb, (cuDoubleComplex*)a, 1)));
  }
  cublasDestroy(H); printf("done\n"); return 0;
}
