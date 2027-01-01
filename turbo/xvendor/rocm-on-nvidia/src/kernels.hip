#include <hip/hip_runtime.h>

extern "C" __global__ void vector_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// Grid-stride loop (control flow) + LDS tree reduction + s_barrier.
// 256 threads per block. out[blockIdx.x] = sum of the elements this block owns.
extern "C" __global__ void block_sum(const float* in, float* out, int n) {
    __shared__ float sm[256];
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = blockIdx.x * 256 + tid; i < n; i += gridDim.x * 256)
        acc += in[i];
    sm[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = sm[0];
}

// Per-lane divergent trip counts (0..15), integer + float mix, select, early return.
extern "C" __global__ void mix(const int* in, float* outf, int* outi, int n, float alpha) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int x = in[i];
    int steps = x & 15;
    int h = x;
    float f = alpha;
    for (int k = 0; k < steps; k++) {
        h = h * 1664525 + 1013904223;
        h ^= (int)((unsigned)h >> 13);
        f = f * 1.0009765625f + (float)(h & 255) * 0.001f;
    }
    outi[i] = h;
    outf[i] = (x > 1000) ? f : -f;
}
