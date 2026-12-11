// MIOpen of a ROCm release, unmodified, on a simulated MI300X: a ReLU forward over a 1x3x16x16 tensor (a kernel MIOpen
// builds at run time with the compiler its install carries), then a 3x3 convolution of a 1x2x8x8 input by one filter,
// each checked against the same arithmetic on the host. Prints one line per check and PASS or FAIL.
#include <hip/hip_runtime.h>
#include <miopen/miopen.h>

#include <cmath>
#include <cstdio>
#include <vector>

#define CK(call)                                                                                     \
  do {                                                                                               \
    auto st_ = (call);                                                                               \
    if (st_ != 0) { std::printf("FAIL %s:%d: %s -> %d\n", __FILE__, __LINE__, #call, (int)st_); return 1; } \
  } while (0)

int main() {
  miopenHandle_t h;
  CK(miopenCreate(&h));
  size_t major = 0, minor = 0, patch = 0;
  CK(miopenGetVersion(&major, &minor, &patch));
  std::printf("MIOpen version %zu.%zu.%zu\n", major, minor, patch);
  {
    const int n = 1, c = 3, hh = 16, w = 16, count = n * c * hh * w;
    miopenTensorDescriptor_t t;
    CK(miopenCreateTensorDescriptor(&t));
    CK(miopenSet4dTensorDescriptor(t, miopenFloat, n, c, hh, w));
    miopenActivationDescriptor_t act;
    CK(miopenCreateActivationDescriptor(&act));
    CK(miopenSetActivationDescriptor(act, miopenActivationRELU, 0, 0, 0));
    std::vector<float> x(count), y(count, -1.f);
    for (int i = 0; i < count; ++i) x[i] = float(i % 9) - 4.f;
    float *dx, *dy;
    CK(hipMalloc(&dx, count * 4));
    CK(hipMalloc(&dy, count * 4));
    CK(hipMemcpy(dx, x.data(), count * 4, hipMemcpyHostToDevice));
    const float alpha = 1.f, beta = 0.f;
    CK(miopenActivationForward(h, act, &alpha, t, dx, &beta, t, dy));
    CK(hipMemcpy(y.data(), dy, count * 4, hipMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < count; ++i) bad += y[i] != (x[i] > 0 ? x[i] : 0.f);
    std::printf("relu: %d of %d right\n", count - bad, count);
    if (bad) { std::printf("FAIL\n"); return 1; }
  }
  {
    const int c = 2, hh = 8, w = 8, k = 1, r = 3;
    miopenTensorDescriptor_t xd, wd, yd;
    miopenConvolutionDescriptor_t conv;
    CK(miopenCreateTensorDescriptor(&xd));
    CK(miopenCreateTensorDescriptor(&wd));
    CK(miopenCreateTensorDescriptor(&yd));
    CK(miopenCreateConvolutionDescriptor(&conv));
    CK(miopenInitConvolutionDescriptor(conv, miopenConvolution, 1, 1, 1, 1, 1, 1));
    CK(miopenSet4dTensorDescriptor(xd, miopenFloat, 1, c, hh, w));
    CK(miopenSet4dTensorDescriptor(wd, miopenFloat, k, c, r, r));
    int on, oc, oh, ow;
    CK(miopenGetConvolutionForwardOutputDim(conv, xd, wd, &on, &oc, &oh, &ow));
    CK(miopenSet4dTensorDescriptor(yd, miopenFloat, on, oc, oh, ow));
    std::vector<float> x(c * hh * w), f(k * c * r * r), y(on * oc * oh * ow, 0.f), ref(y.size(), 0.f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float((i * 7) % 5) - 2.f;
    for (size_t i = 0; i < f.size(); ++i) f[i] = float((i * 3) % 4) - 1.f;
    for (int oy = 0; oy < oh; ++oy)
      for (int ox = 0; ox < ow; ++ox) {
        float s = 0;
        for (int ch = 0; ch < c; ++ch)
          for (int ky = 0; ky < r; ++ky)
            for (int kx = 0; kx < r; ++kx) {
              const int iy = oy + ky - 1, ix = ox + kx - 1;
              if (iy < 0 || iy >= hh || ix < 0 || ix >= w) continue;
              s += x[(ch * hh + iy) * w + ix] * f[(ch * r + ky) * r + kx];
            }
        ref[oy * ow + ox] = s;
      }
    float *dx, *df, *dy;
    CK(hipMalloc(&dx, x.size() * 4));
    CK(hipMalloc(&df, f.size() * 4));
    CK(hipMalloc(&dy, y.size() * 4));
    CK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(df, f.data(), f.size() * 4, hipMemcpyHostToDevice));
    size_t ws_size = 0;
    CK(miopenConvolutionForwardGetWorkSpaceSize(h, wd, xd, conv, yd, &ws_size));
    void* ws = nullptr;
    if (ws_size) CK(hipMalloc(&ws, ws_size));
    miopenConvAlgoPerf_t perf[4];
    int found = 0;
    CK(miopenFindConvolutionForwardAlgorithm(h, xd, dx, wd, df, conv, yd, dy, 4, &found, perf, ws, ws_size, false));
    std::printf("convolution: %d algorithm(s) found, best %d\n", found, found ? (int)perf[0].fwd_algo : -1);
    if (!found) { std::printf("FAIL\n"); return 1; }
    const float alpha = 1.f, beta = 0.f;
    CK(miopenConvolutionForward(h, &alpha, xd, dx, wd, df, conv, perf[0].fwd_algo, &beta, yd, dy, ws, ws_size));
    CK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    int bad = 0;
    for (size_t i = 0; i < y.size(); ++i) bad += std::fabs(y[i] - ref[i]) > 1e-3f;
    std::printf("convolution 3x3: %zu of %zu right\n", y.size() - bad, y.size());
    if (bad) { std::printf("FAIL\n"); return 1; }
  }
  CK(miopenDestroy(h));
  std::printf("PASS\n");
  return 0;
}
