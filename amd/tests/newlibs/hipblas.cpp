// hipBLAS of a ROCm release, unmodified, on a simulated MI300X: saxpy (a kernel built into rocBLAS beneath it) and sgemm,
// each checked against the same arithmetic on the host. Built by that release's hipcc against its libhipblas; prints one line
// per check and PASS or FAIL. (Run by run_rocm_libraries_new.sh.)
#include <hip/hip_runtime.h>
#if __has_include(<hipblas/hipblas.h>)
#include <hipblas/hipblas.h>
#else
#include <hipblas.h>
#endif

#include <cmath>
#include <cstdio>
#include <vector>

#define CK(call)                                                                                     \
  do {                                                                                               \
    auto st_ = (call);                                                                               \
    if (st_ != 0) { std::printf("FAIL %s:%d: %s -> %d\n", __FILE__, __LINE__, #call, (int)st_); return 1; } \
  } while (0)

int main() {
  hipblasHandle_t h;
  CK(hipblasCreate(&h));
#ifdef HIPBLAS_VERSION_MAJOR
  std::printf("hipBLAS version %d.%d.%d\n", HIPBLAS_VERSION_MAJOR, HIPBLAS_VERSION_MINOR, HIPBLAS_VERSION_PATCH);
#endif
  const int n = 1000;
  std::vector<float> x(n), y(n), want(n);
  for (int i = 0; i < n; ++i) { x[i] = float(i % 13); y[i] = float(i % 7); want[i] = 2.5f * x[i] + y[i]; }
  float *dx, *dy;
  CK(hipMalloc(&dx, n * 4));
  CK(hipMalloc(&dy, n * 4));
  CK(hipMemcpy(dx, x.data(), n * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dy, y.data(), n * 4, hipMemcpyHostToDevice));
  const float alpha = 2.5f;
  CK(hipblasSaxpy(h, n, &alpha, dx, 1, dy, 1));
  CK(hipMemcpy(y.data(), dy, n * 4, hipMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; ++i) bad += y[i] != want[i];
  std::printf("saxpy: %d of %d right\n", n - bad, n);
  if (bad) { std::printf("FAIL\n"); return 1; }

  const int m = 33, k = 17, nn = 29;   // ragged on purpose
  std::vector<float> a(m * k), b(k * nn), c(m * nn, 0.f), ref(m * nn, 0.f);
  for (int i = 0; i < m * k; ++i) a[i] = float((i * 3) % 11) - 5.f;
  for (int i = 0; i < k * nn; ++i) b[i] = float((i * 5) % 7) - 3.f;
  for (int col = 0; col < nn; ++col)
    for (int row = 0; row < m; ++row) {
      float s = 0;
      for (int t = 0; t < k; ++t) s += a[t * m + row] * b[col * k + t];
      ref[col * m + row] = s;
    }
  float *da, *db, *dc;
  CK(hipMalloc(&da, a.size() * 4));
  CK(hipMalloc(&db, b.size() * 4));
  CK(hipMalloc(&dc, c.size() * 4));
  CK(hipMemcpy(da, a.data(), a.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(db, b.data(), b.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemset(dc, 0, c.size() * 4));
  const float one = 1.f, zero = 0.f;
  CK(hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, m, nn, k, &one, da, m, db, k, &zero, dc, m));
  CK(hipMemcpy(c.data(), dc, c.size() * 4, hipMemcpyDeviceToHost));
  bad = 0;
  for (size_t i = 0; i < c.size(); ++i) bad += std::fabs(c[i] - ref[i]) > 1e-3f;
  std::printf("sgemm %dx%dx%d: %zu of %zu right\n", m, nn, k, c.size() - bad, c.size());
  if (bad) { std::printf("FAIL\n"); return 1; }
  CK(hipblasDestroy(h));
  std::printf("PASS\n");
  return 0;
}
