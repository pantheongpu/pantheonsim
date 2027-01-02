// Round 33 part G (docs/amddelta-r33.md): the card's page signature, vgpu::amdcard::card_sig (include/vgpu/amdcard_r33.hpp), on the card.
// One work-group of 256 per 4 KiB page of an allocation: the sum (mod 2^64) over the page's 64-bit words w_i (the last zero-padded) of
// mix64(w_i ^ K * (i + 1)), plus the page's length. A sum, so the order the threads add in does not change the answer.
// Built into a code-object bundle by build-hashco.sh, embedded in amd/src/amdcard_r33_hashco.inc; never part of the engine build.
// No HIP headers (built with -nogpuinc -nogpulib): the few attributes and builtins it needs, by hand.
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(n) __attribute__((amdgpu_flat_work_group_size(1, n)))
__device__ __forceinline__ unsigned tid() { return __builtin_amdgcn_workitem_id_x(); }
__device__ __forceinline__ unsigned bid() { return __builtin_amdgcn_workgroup_id_x(); }
__device__ __forceinline__ void barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

typedef unsigned long long u64;

__device__ __forceinline__ u64 mix64(u64 x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  x ^= x >> 31;
  return x;
}

extern "C" __global__ void __launch_bounds__(256) vgpu_amdcard_pagehash(const unsigned char* base, u64 size, u64 first_page, u64* out) {
  __shared__ u64 part[256];
  const u64 page = first_page + bid();
  const u64 off = page * 4096ull;
  const u64 n = size - off < 4096ull ? size - off : 4096ull;
  const u64 words = (n + 7) / 8;
  const unsigned char* p = base + off;
  u64 s = 0;
  for (u64 i = tid(); i < words; i += 256) {
    u64 w = 0;
    if ((i + 1) * 8 <= n) {
      w = *reinterpret_cast<const u64*>(p + i * 8);
    } else {
      for (u64 b = i * 8; b < n; ++b) w |= static_cast<u64>(p[b]) << (8 * (b - i * 8));
    }
    s += mix64(w ^ (0x9e3779b97f4a7c15ull * (i + 1)));
  }
  part[tid()] = s;
  barrier();
  for (unsigned k = 128; k > 0; k >>= 1) {
    if (tid() < k) part[tid()] += part[tid() + k];
    barrier();
  }
  if (tid() == 0) out[bid()] = part[0] + n;
}
