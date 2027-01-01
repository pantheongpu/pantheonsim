// benchmark-shaped kernels (algorithms re-implemented from the PolyBench/GPU and CUDA reduction patterns)
extern "C" __global__ void gemm_k(int ni, int nj, int nk, float alpha, float beta, const float* A, const float* B, float* C) {
  int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i < ni && j < nj) {
    C[i * nj + j] *= beta;
    for (int k = 0; k < nk; k++) C[i * nj + j] += alpha * A[i * nk + k] * B[k * nj + j];
  }
}
extern "C" __global__ void jacobi2d(int n, const float* A, float* B) {
  int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= 1 && i < n - 1 && j >= 1 && j < n - 1)
    B[i * n + j] = 0.2f * (A[i * n + j] + A[i * n + j - 1] + A[i * n + j + 1] + A[(i + 1) * n + j] + A[(i - 1) * n + j]);
}
extern "C" __global__ void reduce256(const float* in, float* out, int n) {
  __shared__ float sdata[256];
  int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
  sdata[tid] = (i < n) ? in[i] : 0.0f;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < (int)s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = sdata[0];
}
extern "C" __global__ void scan_blk(const int* in, int* out, int n) {   // Hillis-Steele inclusive scan per block, ping-pong in shared memory
  __shared__ int buf[2][256];
  int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid, p = 0;
  buf[0][tid] = i < n ? in[i] : 0;
  __syncthreads();
  for (int off = 1; off < blockDim.x; off <<= 1) {
    int q = p ^ 1;
    buf[q][tid] = buf[p][tid] + (tid >= off ? buf[p][tid - off] : 0);
    p = q;
    __syncthreads();
  }
  if (i < n) out[i] = buf[p][tid];
}
