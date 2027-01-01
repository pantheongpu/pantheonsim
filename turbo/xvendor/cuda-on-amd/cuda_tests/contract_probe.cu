// contract_probe.cu -- which plain `mul.f32` + `add.f32` (no rounding modifier) pairs does ptxas contract into an FMA?
// PTX leaves plain mul/add/sub open to contraction (ptxas --fmad=true is the default), `.rn` forms are never contracted.
// Per pattern the kernel stores the result of the pattern and the two explicit-.rn references (fused / unfused); the host
// classifies every lane. Run natively on the A10G (and through the shim on the RX 6800: the classification must be the same).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#define NP 18
__global__ void probe(const float* A, const float* B, const float* C, const float* D, float* res, float* fused, float* unfused, int n, int sel) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float a = A[i], b = B[i], c = C[i], d = D[i];
  float r = 0, f = 0, u = 0, r2 = 0;
#define FUSED(x, y, z) asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(f) : "f"(x), "f"(y), "f"(z))
#define UNF(op, x, y, z) asm("{\n\t.reg .f32 t;\n\tmul.rn.f32 t, %1, %2;\n\t" op ".rn.f32 %0, t, %3;\n}" : "=f"(u) : "f"(x), "f"(y), "f"(z))
  switch (sel) {
  case 0: asm("{\n\t.reg .f32 t;\n\tmul.f32 t, %1, %2;\n\tadd.f32 %0, t, %3;\n}" : "=f"(r) : "f"(a), "f"(b), "f"(c)); FUSED(a, b, c); UNF("add", a, b, c); break;      // t*+c
  case 1: asm("{\n\t.reg .f32 t;\n\tmul.f32 t, %1, %2;\n\tadd.f32 %0, %3, t;\n}" : "=f"(r) : "f"(a), "f"(b), "f"(c)); FUSED(a, b, c); UNF("add", a, b, c); break;      // c+t
  case 2: asm("{\n\t.reg .f32 t;\n\tmul.f32 t, %1, %2;\n\tsub.f32 %0, t, %3;\n}" : "=f"(r) : "f"(a), "f"(b), "f"(c)); { float nc = -c; FUSED(a, b, nc); } UNF("sub", a, b, c); break;   // t-c
  case 3: asm("{\n\t.reg .f32 t;\n\tmul.f32 t, %1, %2;\n\tsub.f32 %0, %3, t;\n}" : "=f"(r) : "f"(a), "f"(b), "f"(c)); { float na = -a; FUSED(na, b, c); } asm("{\n\t.reg .f32 t;\n\tmul.rn.f32 t, %1, %2;\n\tsub.rn.f32 %0, %3, t;\n}" : "=f"(u) : "f"(a), "f"(b), "f"(c)); break; // c-t
  case 4: asm("{\n\t.reg .f32 t, e;\n\tmul.f32 t, %2, %3;\n\tadd.f32 %0, t, %4;\n\tadd.f32 %1, t, %5;\n}" : "=f"(r), "=f"(r2) : "f"(a), "f"(b), "f"(c), "f"(d)); FUSED(a, b, c); UNF("add", a, b, c); break; // t used twice, both adds
  case 5: asm("{\n\t.reg .f32 t;\n\tmul.f32 t, %2, %3;\n\tadd.f32 %0, t, %4;\n\tmov.f32 %1, t;\n}" : "=f"(r), "=f"(r2) : "f"(a), "f"(b), "f"(c)); FUSED(a, b, c); UNF("add", a, b, c); break; // t also stored
  case 6: asm("{\n\t.reg .f32 t;\n\tmul.rn.f32 t, %1, %2;\n\tadd.rn.f32 %0, t, %3;\n}" : "=f"(r) : "f"(a), "f"(b), "f"(c)); FUSED(a, b, c); UNF("add", a, b, c); break;    // explicit .rn both
  case 7: asm("{\n\t.reg .f32 t;\n\tmul.f32 t, %1, %2;\n\tadd.rn.f32 %0, t, %3;\n}" : "=f"(r) : "f"(a), "f"(b), "f"(c)); FUSED(a, b, c); UNF("add", a, b, c); break;     // plain mul, .rn add
  case 8: asm("{\n\t.reg .f32 t;\n\tmul.rn.f32 t, %1, %2;\n\tadd.f32 %0, t, %3;\n}" : "=f"(r) : "f"(a), "f"(b), "f"(c)); FUSED(a, b, c); UNF("add", a, b, c); break;     // .rn mul, plain add
  case 9: asm("{\n\t.reg .f32 t1, t2;\n\tmul.f32 t1, %1, %2;\n\tmul.f32 t2, %3, %4;\n\tadd.f32 %0, t1, t2;\n}" : "=f"(r) : "f"(a), "f"(b), "f"(c), "f"(d));            // a*b + c*d: which product is fused?
          { float t2; asm("mul.rn.f32 %0, %1, %2;" : "=f"(t2) : "f"(c), "f"(d)); FUSED(a, b, t2); } { float t1; asm("mul.rn.f32 %0, %1, %2;" : "=f"(t1) : "f"(a), "f"(b)); float ff; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(ff) : "f"(c), "f"(d), "f"(t1)); u = ff; } break;
  case 10: { float t; asm("mul.f32 %0, %1, %2;" : "=f"(t) : "f"(a), "f"(b)); if (c > 0.5f) r = t + d; else r = t - d; FUSED(a, b, d); { float nd = -d; float g; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(g) : "f"(a), "f"(b), "f"(nd)); if (!(c > 0.5f)) f = g; } UNF("add", a, b, d); } break; // across a branch (plain C ops here)
  case 11: { float t = a * b; r = t + c; FUSED(a, b, c); UNF("add", a, b, c); } break;   // plain C: what nvcc itself emits (nvcc -fmad=true default)
  case 12: { float t = a * b; r = t - c; float nc = -c; FUSED(a, b, nc); UNF("sub", a, b, c); } break;
  case 13: { float t1 = a * b + c; r = t1 * d + a; float g; FUSED(a, b, c); asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(g) : "f"(f), "f"(d), "f"(a)); f = g; float h; asm("{\n\t.reg .f32 t;\n\tmul.rn.f32 t, %1, %2;\n\tadd.rn.f32 %0, t, %3;\n}" : "=f"(h) : "f"(a), "f"(b), "f"(c)); asm("{\n\t.reg .f32 t;\n\tmul.rn.f32 t, %1, %2;\n\tadd.rn.f32 %0, t, %3;\n}" : "=f"(u) : "f"(h), "f"(d), "f"(a)); } break; // chain
  case 14: { float t = __fmul_rn(a, b); r = t + c; FUSED(a, b, c); UNF("add", a, b, c); } break;   // __fmul_rn then plain C add: never fused
  case 15: { float t = __fmul_rn(a, b); r = __fadd_rn(t, c); FUSED(a, b, c); UNF("add", a, b, c); } break;
  case 16: asm("{\n\t.reg .f32 t;\n\tmul.ftz.f32 t, %1, %2;\n\tadd.ftz.f32 %0, t, %3;\n}" : "=f"(r) : "f"(a), "f"(b), "f"(c)); FUSED(a, b, c); UNF("add", a, b, c); break;
  case 17: { double da = a, db = b, dc = c, t = da * db; double rr = t + dc; r = (float)(rr - (double)(float)rr == 0 ? 0 : 0); double fd, ud; asm("fma.rn.f64 %0, %1, %2, %3;" : "=d"(fd) : "d"(da), "d"(db), "d"(dc)); (void)fd; ud = 0; (void)ud; r = 0; f = 0; u = 0; } break;  // placeholder (f64 handled in probe64)
  }
  res[i] = r; fused[i] = f; unfused[i] = u; res[n + i] = r2;
}
__global__ void probe64(const double* A, const double* B, const double* C, double* res, double* fused, double* unfused, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  double a = A[i], b = B[i], c = C[i], r, f, u;
  asm("{\n\t.reg .f64 t;\n\tmul.f64 t, %1, %2;\n\tadd.f64 %0, t, %3;\n}" : "=d"(r) : "d"(a), "d"(b), "d"(c));
  asm("fma.rn.f64 %0, %1, %2, %3;" : "=d"(f) : "d"(a), "d"(b), "d"(c));
  asm("{\n\t.reg .f64 t;\n\tmul.rn.f64 t, %1, %2;\n\tadd.rn.f64 %0, t, %3;\n}" : "=d"(u) : "d"(a), "d"(b), "d"(c));
  res[i] = r; fused[i] = f; unfused[i] = u;
}
static const char* names[] = {"mul;add (t,c)", "mul;add (c,t)", "mul;sub (t-c)", "mul;sub (c-t)", "mul used by 2 adds", "mul used by add and a copy", "mul.rn;add.rn", "mul;add.rn", "mul.rn;add",
  "a*b + c*d (which product?)", "across a branch", "plain C t=a*b; t+c", "plain C t=a*b; t-c", "chain (a*b+c)*d+a", "__fmul_rn then C add", "__fmul_rn;__fadd_rn", "mul.ftz;add.ftz", "(unused)"};
int main() {
  const int n = 4096; float *h[8]; float *d[7];
  for (int k = 0; k < 4; k++) { h[k] = (float*)malloc(n * 4); for (int i = 0; i < n; i++) { unsigned x = (unsigned)(i * 2654435761u + k * 40503u); x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15; h[k][i] = 1.0f + (x & 0xffffff) / 16777216.0f + (k == 2 ? (float)(i % 5) : 0.f); } }
  for (int k = 0; k < 4; k++) { cudaMalloc(&d[k], n * 4); cudaMemcpy(d[k], h[k], n * 4, cudaMemcpyHostToDevice); }
  float *res, *fu, *un; cudaMalloc(&res, 2 * n * 4); cudaMalloc(&fu, n * 4); cudaMalloc(&un, n * 4);
  float* hr = (float*)malloc(2 * n * 4); float* hf = (float*)malloc(n * 4); float* hu = (float*)malloc(n * 4);
  for (int sel = 0; sel < 17; sel++) {
    cudaMemset(res, 0, 2 * n * 4); cudaMemset(fu, 0, n * 4); cudaMemset(un, 0, n * 4);
    probe<<<n / 128, 128>>>(d[0], d[1], d[2], d[3], res, fu, un, n, sel); cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(hr, res, 2 * n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hf, fu, n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hu, un, n * 4, cudaMemcpyDeviceToHost);
    int nf = 0, nu = 0, both = 0, other = 0, fo = 0; for (int i = 0; i < n; i++) { bool f = !memcmp(&hr[i], &hf[i], 4), u = !memcmp(&hr[i], &hu[i], 4); nf += f && !u; nu += u && !f; both += f && u; other += !f && !u; if (!memcmp(&hf[i], &hu[i], 4)) fo++; }
    printf("pattern %2d %-30s err=%d  fused-only=%4d unfused-only=%4d same=%4d neither=%4d  (lanes where fma!=mul+add: %d)\n", sel, names[sel], (int)e, nf, nu, both, other, n - fo);
  }
  double *hd[3], *dd[3], *dr, *dfu, *dun; for (int k = 0; k < 3; k++) { hd[k] = (double*)malloc(n * 8); for (int i = 0; i < n; i++) hd[k][i] = 1.0 + (double)((unsigned)(i * 2654435761u + k * 99991u) % 1000003) / 1000003.0; cudaMalloc(&dd[k], n * 8); cudaMemcpy(dd[k], hd[k], n * 8, cudaMemcpyHostToDevice); }
  cudaMalloc(&dr, n * 8); cudaMalloc(&dfu, n * 8); cudaMalloc(&dun, n * 8);
  probe64<<<n / 128, 128>>>(dd[0], dd[1], dd[2], dr, dfu, dun, n); cudaError_t e = cudaDeviceSynchronize();
  double *r64 = (double*)malloc(n * 8), *f64 = (double*)malloc(n * 8), *u64 = (double*)malloc(n * 8);
  cudaMemcpy(r64, dr, n * 8, cudaMemcpyDeviceToHost); cudaMemcpy(f64, dfu, n * 8, cudaMemcpyDeviceToHost); cudaMemcpy(u64, dun, n * 8, cudaMemcpyDeviceToHost);
  int nf = 0, nu = 0, both = 0, other = 0; for (int i = 0; i < n; i++) { bool f = !memcmp(&r64[i], &f64[i], 8), u = !memcmp(&r64[i], &u64[i], 8); nf += f && !u; nu += u && !f; both += f && u; other += !f && !u; }
  printf("pattern f64 mul.f64;add.f64                 err=%d  fused-only=%4d unfused-only=%4d same=%4d neither=%4d\n", (int)e, nf, nu, both, other);
  return 0;
}
