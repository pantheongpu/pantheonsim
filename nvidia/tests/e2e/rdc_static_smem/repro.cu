// pantheonsim #791 (reported with tuero/tinytensor): minimal repro of tinytensor variadic_param_kernel<float, OpUniformReal<float>, DeviceSpan<const float> x2>
#include <cstdint>
#include <cstdio>
#include <cstddef>
#include <nvfunctional>
#include <vector>
#include <cuda_runtime.h>

template <typename T> struct Span {
    T *p = nullptr; std::size_t n = 0;
    __host__ __device__ Span() = default;
    __host__ __device__ Span(T *p_, std::size_t n_) : p(p_), n(n_) {}
    __host__ __device__ T &operator[](int i) const { return p[i]; }
};
template <typename T> struct DataInfo {
    Span<T> data; Span<const int> shape{}; Span<const int> stride{}; int offset = 0;
};
struct Gen {
    uint64_t s;
    __host__ __device__ static Gen from_state(uint64_t st);
    __host__ __device__ uint64_t operator()();
};
template <typename T> struct OpUniformReal {
    nvstd::function<T(T, T, Gen)> __host__ __device__ operator()() const {
        return [](T low, T high, Gen gen) {
            float r = (float)(gen() >> 40) / 16777216.0f;
            return r * (high - low) + low;
        };
    }
};
__device__ __forceinline__ int flat(int rank, const Span<const int> &sh, const Span<const int> &st, int off) {
    if (sh.n == 0 || st.n == 0) return rank + off;
    int f = off;
    for (int i = (int)sh.n - 1; i >= 0; --i) { f += (rank % sh[i]) * st[i]; rank /= sh[i]; }
    return f;
}
template <typename T, typename OP, typename... TS>
__global__ void variadic_param_kernel(const Span<const uint64_t> gen_states, DataInfo<T> res, OP op, int N, TS... params) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < N) {
        Gen gen = Gen::from_state(gen_states[i]);
        const auto idx = flat(i, res.shape, res.stride, res.offset);
        res.data[idx] = op()(params[i]..., gen);
    }
}
// Never launched: only their static shared memory declarations matter.
template <int I> __global__ void smem_tmpl(int *o) { __shared__ int a[12000]; a[threadIdx.x] = threadIdx.x + I; __syncthreads(); o[threadIdx.x] = a[(threadIdx.x + 1) % 256]; }
#if NK >= 1
template __global__ void smem_tmpl<1>(int*);
#endif
#if NK >= 2
template __global__ void smem_tmpl<2>(int*);
#endif
#if NK >= 3
template __global__ void smem_tmpl<3>(int*);
#endif
#if NK >= 4
template __global__ void smem_tmpl<4>(int*);
#endif
#if NK >= 5
template __global__ void smem_tmpl<5>(int*);
#endif
#if NK >= 6
template __global__ void smem_tmpl<6>(int*);
#endif
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)
int main() {
    const int N = 100;
    std::vector<uint64_t> hs(N); for (int i = 0; i < N; ++i) hs[i] = 12345 + i;
    std::vector<float> lo(N, 0.f), hi(N, 1.f);
    uint64_t *ds; float *dl, *dh, *dr;
    CK(cudaMalloc(&ds, N * 8)); CK(cudaMalloc(&dl, N * 4)); CK(cudaMalloc(&dh, N * 4)); CK(cudaMalloc(&dr, N * 4));
    CK(cudaMemcpy(ds, hs.data(), N * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dl, lo.data(), N * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dh, hi.data(), N * 4, cudaMemcpyHostToDevice));
    DataInfo<float> res{Span<float>(dr, N)};
    Span<const float> a(dl, N), b(dh, N);
    variadic_param_kernel<float, OpUniformReal<float>, Span<const float>, Span<const float>>
        <<<1, 512>>>(Span<const uint64_t>(ds, N), res, OpUniformReal<float>{}, N, a, b);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> out(N); CK(cudaMemcpy(out.data(), dr, N * 4, cudaMemcpyDeviceToHost));
    int bad = 0; for (float v : out) if (!(v >= 0.f && v < 1.f)) ++bad;
    printf("out[0]=%f out[99]=%f bad=%d\n", out[0], out[99], bad);
    cudaFree(ds); cudaFree(dl); cudaFree(dh); cudaFree(dr);
    return bad != 0;
}
