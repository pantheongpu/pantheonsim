// double precision: IEEE ops (exact on both vendors), conversions, directed conversion
extern "C" __global__ void fp64_ops(const double* a, const double* b, const double* c, double* o_arith, double* o_div,
                                    double* o_sqrt, double* o_rcp, double* o_fma, double* o_cvt, float* o_f32, double* o_misc,
                                    int* o_cmp, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x = a[i], y = b[i], z = c[i];
  o_arith[i] = x + y - z * 0.5;
  o_div[i] = x / y;
  o_sqrt[i] = sqrt(fabs(x));
  o_rcp[i] = 1.0 / x;
  o_fma[i] = fma(x, y, z);
  o_cvt[i] = (double)(float)x + (double)(long long)(y * 0.001) + (double)(unsigned)(z * 0.0001 > 0 ? z * 0.0001 : 0);
  o_f32[i] = (float)x + __double2float_rn(y) + (float)__double2int_rz(z * 0.01);
  o_misc[i] = fmin(x, y) + fmax(x, z) + copysign(y, z) + floor(x) + ceil(y) + trunc(z) + rint(x * 0.37);
  o_cmp[i] = (x < y) + 2 * (x == y) + 4 * (x != x) + 8 * (x >= z) + 16 * (fabs(x) > 1e300);
}
