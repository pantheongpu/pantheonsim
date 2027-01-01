// Compute-bound kernels, identical source for HIP (gfx1030 -> lifted) and CUDA (nvcc -> native sm_86).
extern "C" __global__ void spin_fma(float* out, int iters, float a, float b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = (float)i * 1e-6f, y = x + 1.0f;
  for (int k = 0; k < iters; k++) { x = x * a + b; y = y * b + a; }     // two independent FMA chains
  out[i] = x + y;
}
extern "C" __global__ void gemm_naive(const float* A, const float* B, float* C, int n) {
  int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i < n && j < n) { float s = 0.f; for (int k = 0; k < n; k++) s += A[i * n + k] * B[k * n + j]; C[i * n + j] = s; }
}
extern "C" __global__ void tile_gemm(const float* A, const float* B, float* C, int n) {   // 16x16 shared-memory tiles, barriers
  __shared__ float As[16][16], Bs[16][16];
  int tx = threadIdx.x, ty = threadIdx.y, j = blockIdx.x * 16 + tx, i = blockIdx.y * 16 + ty; float s = 0.f;
  for (int t = 0; t < n; t += 16) {
    As[ty][tx] = A[i * n + t + tx]; Bs[ty][tx] = B[(t + ty) * n + j]; __syncthreads();
    for (int k = 0; k < 16; k++) s += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  C[i * n + j] = s;
}
extern "C" __global__ void divsqrt(const float* x, float* out, int n) {        // f32 divide + correctly rounded sqrt expansions
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float a = x[i]; float r = 0.f;
  for (int k = 0; k < 64; k++) { r += a / (r + 1.5f + k); a = sqrtf(a + r) + 1.0f; }
  out[i] = r + a;
}
