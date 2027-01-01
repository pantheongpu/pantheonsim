// float semantics: IEEE basics, ftz, directed rounding, approximate intrinsics, conversions, edge values.
extern "C" __global__ void fp_ops(const float* a, const float* b, const float* c, const int* ia, float* o_add, float* o_mul,
    float* o_fma, float* o_div, float* o_sqrt, float* o_rcp, float* o_rsqrt, float* o_exp, float* o_log, float* o_sin,
    float* o_cos, float* o_exp2, float* o_minmax, float* o_round, int* o_f2i, float* o_i2f, double* o_cvtd, float* o_dr0, float* o_dr1, float* o_dr2, float* o_dr3, float* o_dr4, float* o_dr5, float* o_dr6, float* o_dr7,
    float* o_cmp, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i], y = b[i], z = c[i];
  o_add[i] = x + y;
  o_mul[i] = x * y;
  o_fma[i] = fmaf(x, y, z);
  o_div[i] = x / y;
  o_sqrt[i] = sqrtf(x);
  o_rcp[i] = 1.0f / x;
  o_rsqrt[i] = rsqrtf(x);
  o_exp[i] = __expf(x * 0.01f);
  o_log[i] = __logf(x);
  o_sin[i] = __sinf(x * 0.1f);
  o_cos[i] = __cosf(x * 0.1f);
  o_exp2[i] = exp2f(x * 0.05f);
  o_minmax[i] = fminf(x, y) + 2.0f * fmaxf(x, y) + fabsf(x) + copysignf(y, x);
  o_round[i] = floorf(x) + 2.0f * ceilf(x) + 4.0f * truncf(x) + 8.0f * rintf(x) + 16.0f * __saturatef(x);
  o_f2i[i] = (int)x + __float2int_rd(x) + __float2int_ru(x) + __float2int_rn(x);
  o_i2f[i] = __int2float_rz(ia[i]) + __int2float_rd(ia[i]) + __int2float_ru(ia[i]) + (float)ia[i];
  o_cvtd[i] = (double)x * (double)y + (double)__double2float_rz((double)x * 1.0000001);
#ifndef __HIPCC__   // hipcc has no __fadd_rz & co: the native-AMD column is not available for these buffers
  o_dr0[i] = __fadd_rz(x, y); o_dr1[i] = __fadd_rd(x, z); o_dr2[i] = __fadd_ru(y, z); o_dr3[i] = __fmul_rz(x, y);
  o_dr4[i] = __fmul_ru(y, z); o_dr5[i] = __fmaf_rz(x, y, z); o_dr6[i] = __fmaf_rd(x, y, z); o_dr7[i] = __fmaf_ru(x, y, z);
#else
  o_dr0[i] = o_dr1[i] = o_dr2[i] = o_dr3[i] = o_dr4[i] = o_dr5[i] = o_dr6[i] = o_dr7[i] = 0.0f;
#endif
  o_cmp[i] = (x < y ? 1.0f : 0.0f) + (x == y ? 2.0f : 0.0f) + (x != x ? 4.0f : 0.0f) + ((x >= y) ? 8.0f : 0.0f);
}
