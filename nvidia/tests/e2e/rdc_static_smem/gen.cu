// pantheonsim #791: the second translation unit, whose function the kernel in repro.cu calls (what makes the build separate).
#include <cstdint>
#include <cuda_runtime.h>
struct Gen {
    uint64_t s;
    __host__ __device__ static Gen from_state(uint64_t st);
    __host__ __device__ uint64_t operator()();
};
__host__ __device__ Gen Gen::from_state(uint64_t st) { return Gen{st}; }
__host__ __device__ uint64_t Gen::operator()() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
