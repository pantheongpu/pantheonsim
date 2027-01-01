// Round 2 warp-primitive test kernels, written as ordinary CUDA.  The PTX that nvcc
// emits for them (kernels/*.ptx) is the input of ptx2gcn; the same PTX is loaded by the
// CUDA driver on the A10G (the oracle).  All kernels share one signature:
//   (const unsigned* in, unsigned* out, unsigned n, unsigned arg)
// n = number of input words, arg = per-test parameter.  Output goes to out[], which the host
// pre-fills with 0xCD bytes so untouched words are deterministic too.
#include <cstdint>
#define FULL 0xffffffffu
typedef unsigned u32;

__device__ __forceinline__ u32 laneid() { u32 r; asm volatile("mov.u32 %0, %%laneid;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 warpid() { u32 r; asm volatile("mov.u32 %0, %%warpid;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 nwarpid() { u32 r; asm volatile("mov.u32 %0, %%nwarpid;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 lanemask_lt() { u32 r; asm volatile("mov.u32 %0, %%lanemask_lt;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 lanemask_eq() { u32 r; asm volatile("mov.u32 %0, %%lanemask_eq;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 lanemask_le() { u32 r; asm volatile("mov.u32 %0, %%lanemask_le;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 lanemask_gt() { u32 r; asm volatile("mov.u32 %0, %%lanemask_gt;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 lanemask_ge() { u32 r; asm volatile("mov.u32 %0, %%lanemask_ge;" : "=r"(r)); return r; }

// ---- special registers: out[8*i..] = laneid, tid&31, lanemask_{lt,eq,le,gt,ge}, activemask
extern "C" __global__ void k_special(const u32* in, u32* out, u32 n, u32 arg) {
  u32 lt = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
  u32 i = blockIdx.x * (blockDim.x * blockDim.y * blockDim.z) + lt;
  u32* o = out + 8 * i;
  o[0] = laneid();
  o[1] = lt & 31;
  o[2] = lanemask_lt(); o[3] = lanemask_eq(); o[4] = lanemask_le(); o[5] = lanemask_gt(); o[6] = lanemask_ge();
  o[7] = __activemask();
}
// warpid/nwarpid: hardware slot values on NVIDIA; recorded, compared informationally
extern "C" __global__ void k_warpid(const u32* in, u32* out, u32 n, u32 arg) {
  u32 lt = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
  u32 i = blockIdx.x * (blockDim.x * blockDim.y * blockDim.z) + lt;
  out[3 * i] = warpid(); out[3 * i + 1] = lt >> 5; out[3 * i + 2] = nwarpid();
}

// ---- shfl sweeps through the CUDA intrinsics: out[(i*4+mode)*40 + d] for delta d = 0..39
// arg = width (1,2,4,8,16,32).  Float variant: same bits through float.
extern "C" __global__ void k_shfl_sweep(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 v = in[i];
  int w = (int)arg;
  for (int d = 0; d < 40; d++) {
    out[(i * 4 + 0) * 40 + d] = __shfl_up_sync(FULL, v, d, w);
    out[(i * 4 + 1) * 40 + d] = __shfl_down_sync(FULL, v, d, w);
    out[(i * 4 + 2) * 40 + d] = __shfl_xor_sync(FULL, v, d, w);
    out[(i * 4 + 3) * 40 + d] = __shfl_sync(FULL, v, d, w);
  }
}
extern "C" __global__ void k_shfl_f32(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  float f = __uint_as_float((in[i] & 0x007fffffu) | 0x3f000000u) + 0.25f;
  float a = __shfl_up_sync(FULL, f, 3, 32);
  float b = __shfl_down_sync(FULL, f, 5, 16);
  float c = __shfl_xor_sync(FULL, f, 7, 32);
  float d = __shfl_sync(FULL, f, (int)arg, 32);
  float* o = (float*)out + 4 * i;
  o[0] = a; o[1] = b; o[2] = c; o[3] = d;
}

// ---- warp reduction (shfl.down tree), int and float; all lanes' values kept
extern "C" __global__ void k_warp_reduce(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 v = in[i];
  float f = (float)(int)(v & 0xffff) * 0.125f - 4096.0f;
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_down_sync(FULL, v, o);
    f += __shfl_down_sync(FULL, f, o);
  }
  out[2 * i] = v; out[2 * i + 1] = __float_as_uint(f);
}
// butterfly all-reduce (max and xor-sum)
extern "C" __global__ void k_warp_butterfly(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 m = in[i], s = in[i];
  for (int o = 16; o > 0; o >>= 1) {
    u32 t = __shfl_xor_sync(FULL, m, o); m = t > m ? t : m;
    s += __shfl_xor_sync(FULL, s, o);
  }
  out[2 * i] = m; out[2 * i + 1] = s;
}

// ---- warp inclusive scan (Kogge-Stone, shfl.up), int and float, plus exclusive
extern "C" __global__ void k_warp_scan(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  u32 v = in[i];
  float f = (float)(int)(v & 0xffff) * 0.125f - 4096.0f;
  u32 x = v; float fx = f;
  for (int o = 1; o < 32; o <<= 1) {
    u32 t = __shfl_up_sync(FULL, x, o);
    float ft = __shfl_up_sync(FULL, fx, o);
    if (lane >= (u32)o) { x += t; fx += ft; }
  }
  u32 ex = __shfl_up_sync(FULL, x, 1);
  if (lane == 0) ex = 0;
  out[4 * i] = x; out[4 * i + 1] = __float_as_uint(fx); out[4 * i + 2] = ex; out[4 * i + 3] = __shfl_sync(FULL, x, 31);
}

// ---- ballot compaction: per-warp (fixed slot) and per-block (smem prefix of warp counts)
extern "C" __global__ void k_compact_warp(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31, warp = i >> 5;
  u32 v = in[i];
  bool pred = (v % 7u) < arg;                       // arg = 0..7 selects density
  u32 m = __ballot_sync(FULL, pred);
  u32 pos = __popc(m & lanemask_lt());
  if (pred) out[warp * 33 + 1 + pos] = v;
  if (lane == 0) out[warp * 33] = __popc(m);
}
extern "C" __global__ void k_compact_block(const u32* in, u32* out, u32 n, u32 arg) {
  __shared__ u32 cnt[32];
  u32 t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  u32 lane = t & 31, warp = t >> 5;
  u32 v = in[i];
  bool pred = (v % 5u) < arg;
  u32 m = __ballot_sync(FULL, pred);
  if (lane == 0) cnt[warp] = __popc(m);
  __syncthreads();
  u32 base = 0;
  for (u32 w = 0; w < warp; w++) base += cnt[w];
  u32 pos = base + __popc(m & lanemask_lt());
  if (pred) out[blockIdx.x * (blockDim.x + 1) + 1 + pos] = v;
  if (t == blockDim.x - 1) out[blockIdx.x * (blockDim.x + 1)] = base + __popc(m);
}

// ---- votes through the CUDA intrinsics; arg picks the predicate density
extern "C" __global__ void k_vote(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  bool p = ((in[i] * 2654435761u) >> 24) < arg;
  u32 r = 0;
  r |= __all_sync(FULL, p) ? 1u : 0u;
  r |= __any_sync(FULL, p) ? 2u : 0u;
  r |= (__ballot_sync(FULL, p) == FULL ? 4u : 0u);
  r |= (__activemask() == FULL ? 8u : 0u);
  out[2 * i] = r;
  out[2 * i + 1] = __ballot_sync(FULL, p);
}
// vote with a sub-warp mask supplied per lane (each half-warp votes within itself)
extern "C" __global__ void k_vote_half(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  u32 M = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
  bool p = ((in[i] * 2654435761u) >> 24) < arg;
  u32 r = 0;
  r |= __all_sync(M, p) ? 1u : 0u;
  r |= __any_sync(M, p) ? 2u : 0u;
  out[3 * i] = r;
  out[3 * i + 1] = __ballot_sync(M, p);
  out[3 * i + 2] = __ballot_sync(FULL, p);
}

// ---- divergent cases (every shuffle uses a mask equal to the active set, as PTX requires)
// A: odd/even lanes in separate branches, masks from a convergent ballot
extern "C" __global__ void k_div_a(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  u32 v = in[i], r;
  bool odd = lane & 1;
  u32 mo = __ballot_sync(FULL, odd), me = __ballot_sync(FULL, !odd);
  if (odd) {
    r = __shfl_down_sync(mo, v, 2);                 // sources are odd lanes (in mask)
    r += __shfl_xor_sync(mo, v, 4) * 3u;
  } else {
    r = __shfl_up_sync(me, v, 2) ^ 0x5a5a5a5au;
    r += __shfl_sync(me, v, 6) * 5u;
  }
  out[i] = r;
}
// B: nested divergence; the innermost group (lanes 0,4,8,12) exchanges among itself
extern "C" __global__ void k_div_b(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  u32 v = in[i], r = v;
  if (lane < 16) {
    u32 m1 = __activemask();
    u32 s = __shfl_xor_sync(m1, v, 1);
    r = v + s;
    if ((lane & 3) == 0) {
      u32 m2 = __activemask();
      u32 a = __shfl_xor_sync(m2, r, 4);            // 0<->4, 8<->12: partner always in the mask
      r += a;
      u32 b = __shfl_xor_sync(m2, r, 8);            // 0<->8, 4<->12
      r ^= b * 7u;
    }
    r += __popc(m1) << 16;
  } else {
    r = __popc(__activemask()) + (v & 0xff00);
  }
  out[i] = r;
}
// UB on purpose (not compared across vendors): lanes 0..19 shuffle from lane+16, so lanes 4..19 read a
// lane that is outside the membermask / inactive.  --membermask=check must flag it.
extern "C" __global__ void k_div_ub(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  u32 v = in[i], r = 0;
  if (lane < 20) { u32 m = __activemask(); r = __shfl_sync(m, v, lane + 16); }
  out[i] = r;
}
// C: shuffle in a divergent loop whose lanes drop out at different iterations, each iteration
// recomputes the active mask with a ballot over the still-looping lanes.
extern "C" __global__ void k_div_c(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  u32 v = in[i], acc = v;
  u32 trips = (in[i] >> 8) % 5u;                    // 0..4 iterations per lane
  u32 it = 0;
  while (true) {
    bool cont = it < trips;
    u32 m = __ballot_sync(FULL, cont);              // convergent: all lanes get here every iteration
    if (!cont) break;
    // lowest participating lane broadcasts its running value
    u32 src = __popc((m & (0u - m)) - 1u);   // index of the lowest set bit
    u32 b = __shfl_sync(m, acc, src);
    acc = acc * 31u + b + __popc(m);
    it++;
  }
  out[2 * i] = acc; out[2 * i + 1] = it;
}
// D: early exit: lanes >= arg leave; the rest vote/shuffle with the full mask (exited threads are ignored)
extern "C" __global__ void k_div_exit(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  if (lane >= arg) return;
  u32 v = in[i];
  bool p = (v & 3) != 0;
  u32 b = __ballot_sync(FULL, p);
  u32 act = __activemask();
  bool all = __all_sync(FULL, p), any = __any_sync(FULL, !p);
  u32 first = __shfl_sync(FULL, v, 0);              // lane 0 is active (arg >= 1)
  out[4 * i] = b; out[4 * i + 1] = act; out[4 * i + 2] = (all ? 1u : 0u) | (any ? 2u : 0u); out[4 * i + 3] = first;
}

// ---- match.sync / redux.sync / syncwarp
extern "C" __global__ void k_match(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 v = in[i] % arg;                              // arg distinct values
  int pred;
  u32 all = __match_all_sync(FULL, v, &pred);
  out[3 * i] = __match_any_sync(FULL, v);
  out[3 * i + 1] = all;
  out[3 * i + 2] = pred;
}
extern "C" __global__ void k_redux(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 v = in[i];
  int s = (int)v;
  out[10 * i + 0] = __reduce_add_sync(FULL, v);
  out[10 * i + 1] = __reduce_min_sync(FULL, v);
  out[10 * i + 2] = __reduce_max_sync(FULL, v);
  out[10 * i + 3] = (u32)__reduce_min_sync(FULL, s);
  out[10 * i + 4] = __reduce_and_sync(FULL, v | 0x0f0f0000u);
  out[10 * i + 5] = __reduce_or_sync(FULL, v & 0x0000f0f0u);
  out[10 * i + 6] = __reduce_xor_sync(FULL, v);
  out[10 * i + 7] = (u32)__reduce_add_sync(FULL, s);
  out[10 * i + 8] = (u32)__reduce_max_sync(FULL, s);
  out[10 * i + 9] = (u32)__reduce_min_sync(FULL, -(int)(v >> 1));
}
extern "C" __global__ void k_syncwarp(const u32* in, u32* out, u32 n, u32 arg) {
  __shared__ u32 buf[1024];
  u32 t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  u32 lane = t & 31, wbase = t & ~31u;
  buf[t] = in[i];
  __syncwarp();                                     // bar.warp.sync with the full mask
  u32 a = buf[wbase + ((lane + 1) & 31)];
  __syncwarp();
  buf[t] = a * 3u + lane;
  __syncwarp(FULL);
  out[i] = buf[wbase + ((lane + 31) & 31)] + a;
}

// ---- 64-bit shuffles (nvcc splits them into mov.b64 {lo,hi} + two shfl.sync.b32)
extern "C" __global__ void k_shfl64(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long x = ((const unsigned long long*)in)[i] * 0x9e3779b97f4a7c15ull;
  double d = (double)(int)((in[i] >> 5) & 0xffff) * 0.5 - 1000.0;
  for (int o = 16; o > 0; o >>= 1) {
    x += __shfl_down_sync(FULL, x, o);
    d += __shfl_down_sync(FULL, d, o);
  }
  unsigned long long y = __shfl_xor_sync(FULL, x, 3);
  unsigned long long* o64 = (unsigned long long*)(out + 6 * i);
  o64[0] = x;
  ((double*)o64)[1] = d;
  o64[2] = y;
}
// ---- bit helpers on ballots (__ffs/__clz/__brev/__popc)
extern "C" __global__ void k_bits(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 v = in[i];
  u32 m = __ballot_sync(FULL, (v & 0x30) != 0);
  out[8 * i + 0] = __ffs(m); out[8 * i + 1] = __clz(m); out[8 * i + 2] = __brev(m); out[8 * i + 3] = __popc(m);
  out[8 * i + 4] = __ffs(v); out[8 * i + 5] = __clz(v); out[8 * i + 6] = __brev(v); out[8 * i + 7] = __popc(v);
}
// ---- match / redux / vote / syncwarp inside a divergent branch (mask = ballot of the branch condition)
extern "C" __global__ void k_div_d(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  u32 v = in[i];
  bool odd = (lane & 1) != 0 || lane == 10;
  u32 m = __ballot_sync(FULL, odd);
  u32 r0, r1, r2, r3, r4;
  if (odd) {
    r0 = __match_any_sync(m, v % 3u);
    r1 = __reduce_add_sync(m, v >> 4);
    r2 = __ballot_sync(m, (v & 4) != 0);
    r3 = __all_sync(m, (v & 8) != 0) ? 1u : 0u;
    r3 |= __any_sync(m, (v & 8) != 0) ? 2u : 0u;
    r4 = __reduce_max_sync(m, v);
  } else {
    unsigned me = ~m;
    r0 = __match_any_sync(me, v % 2u);
    r1 = __reduce_xor_sync(me, v);
    r2 = __ballot_sync(me, (v & 2) != 0);
    r3 = __activemask();
    r4 = __reduce_min_sync(me, v);
  }
  out[5 * i] = r0; out[5 * i + 1] = r1; out[5 * i + 2] = r2; out[5 * i + 3] = r3; out[5 * i + 4] = r4;
}
extern "C" __global__ void k_syncwarp_div(const u32* in, u32* out, u32 n, u32 arg) {
  __shared__ u32 buf[1024];
  u32 t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  u32 lane = t & 31;
  u32 v = in[i], r = v;
  bool odd = (lane & 1) != 0;
  u32 m = __ballot_sync(FULL, odd);
  if (odd) {
    buf[t] = v;
    __syncwarp(m);                                   // bar.warp.sync with the branch mask
    r = buf[t ^ 2] * 3u + buf[(t & ~31u) + 1];       // partner lane^2 is odd too; lane 1 always in the branch
    __syncwarp(m);
    buf[t] = r;
    __syncwarp(m);
    r += buf[t ^ 6];
  } else {
    u32 me = ~m;
    buf[t] = v + 1;
    __syncwarp(me);
    r = buf[t ^ 4] ^ buf[(t & ~31u)];
  }
  out[i] = r;
}

// ---- divergence followed by full-mask shuffles after the paths rejoin
extern "C" __global__ void k_div_join(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  u32 x = in[i], v;
  if ((x & 3) == 0) v = x * 3u + 1u;
  else if ((x & 3) == 1) { v = x >> 3; v ^= v << 5; }
  else v = lane * 77u;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);   // all lanes rejoined
  u32 w = __shfl_up_sync(FULL, v, 1);
  out[i] = (lane == 0) ? v : v ^ w;
}
// lanes loop a different number of times; the loop condition is warp-uniform (any), the body is guarded,
// and every iteration ends with a full-mask shuffle after the guarded part
extern "C" __global__ void k_div_loop(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  u32 trips = (in[i] >> 9) % 6u, it = 0, acc = in[i];
  while (__any_sync(FULL, it < trips)) {
    if (it < trips) acc = acc * 3u + it;
    u32 nb = __shfl_down_sync(FULL, acc, 1);
    acc ^= (lane == 31) ? 0u : nb;
    it++;
  }
  out[2 * i] = acc; out[2 * i + 1] = it;
}
// block-wide reduce and scan built from warp shuffles + shared memory + bar.sync
extern "C" __global__ void k_block_reduce(const u32* in, u32* out, u32 n, u32 arg) {
  __shared__ u32 ws[32];
  u32 t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  u32 lane = t & 31, w = t >> 5;
  u32 v = in[i];
  float f = (float)(int)(v & 0x3ff) * 0.5f - 100.0f;
  for (int o = 16; o > 0; o >>= 1) { v += __shfl_down_sync(FULL, v, o); f += __shfl_down_sync(FULL, f, o); }
  __shared__ float wf[32];
  if (lane == 0) { ws[w] = v; wf[w] = f; }
  __syncthreads();
  u32 nw = (blockDim.x + 31) >> 5;
  v = (t < nw) ? ws[lane] : 0u;
  f = (t < nw) ? wf[lane] : 0.0f;
  if (w == 0) for (int o = 16; o > 0; o >>= 1) { v += __shfl_down_sync(FULL, v, o); f += __shfl_down_sync(FULL, f, o); }
  if (t == 0) { out[2 * blockIdx.x] = v; out[2 * blockIdx.x + 1] = __float_as_uint(f); }
}
extern "C" __global__ void k_block_scan(const u32* in, u32* out, u32 n, u32 arg) {
  __shared__ u32 ws[32];
  u32 t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  u32 lane = t & 31, w = t >> 5;
  u32 v = in[i], x = v;
  for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(FULL, x, o); if (lane >= (u32)o) x += y; }
  if (lane == 31) ws[w] = x;
  __syncthreads();
  if (w == 0) {
    u32 s = ws[lane], y = s;
    for (int o = 1; o < 32; o <<= 1) { u32 z = __shfl_up_sync(FULL, y, o); if (lane >= (u32)o) y += z; }
    ws[lane] = y - s;                               // exclusive prefix of the warp sums
  }
  __syncthreads();
  out[i] = x + ws[w];
}

// ---- sub-warp groups with their own (non-full) member masks; every lane executes, sources stay inside the group
extern "C" __global__ void k_shfl_half(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  u32 M = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
  u32 v = in[i];
  u32 a = __shfl_down_sync(M, v, 1, 16);            // lane 15/31: out of segment, keeps own value
  u32 b = __shfl_xor_sync(M, v, 5, 16);
  u32 c = __shfl_sync(M, v, 3, 16);                 // idx within the half
  u32 d = 0;
  if (lane < 16) d = __shfl_xor_sync(0x0000ffffu, v, 1);      // constant partial mask inside a branch
  else d = __shfl_up_sync(0xffff0000u, v, 2, 16);
  out[4 * i] = a; out[4 * i + 1] = b; out[4 * i + 2] = c; out[4 * i + 3] = d;
}
// 2D/3D blocks: the warp is formed from the linearised thread id
extern "C" __global__ void k_lin_scan(const u32* in, u32* out, u32 n, u32 arg) {
  u32 lt = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
  u32 i = blockIdx.x * (blockDim.x * blockDim.y * blockDim.z) + lt;
  u32 lane = laneid();
  u32 x = in[i];
  for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(__activemask(), x, o); if (lane >= (u32)o) x += y; }
  u32 b = __ballot_sync(__activemask(), (in[i] & 1) != 0);
  out[3 * i] = x; out[3 * i + 1] = b; out[3 * i + 2] = (lt & 31) == lane ? 1u : 0u;
}

// warp-uniform divergence: different warps of a block take different paths (on a wave64 machine two warps
// share one wave and the paths are serialised with half the lanes active)
extern "C" __global__ void k_div_warp(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  u32 v = in[i], r;
  if (w & 1) {
    u32 x = v;
    for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(FULL, x, o); if (lane >= (u32)o) x += y; }
    r = x ^ __ballot_sync(FULL, (v & 1) != 0);
  } else {
    u32 s = v;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
    r = s + __popc(__activemask()) + __reduce_max_sync(FULL, v) + (u32)__any_sync(FULL, (v & 7) == 0);
  }
  __syncwarp();
  r += __shfl_sync(FULL, r, 31);
  out[i] = r;
}

// INFO, not legal PTX: full-mask shuffles on both sides of a lane-divergent branch.  PTX says "undefined unless all
// threads in the mask evaluate the condition identically"; Volta+ hardware may still give the intuitive answer
// because the threads of the mask wait for each other at the instruction.  A wave machine cannot.
extern "C" __global__ void k_info_div_full(const u32* in, u32* out, u32 n, u32 arg) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 lane = threadIdx.x & 31;
  u32 v = in[i], r;
  if (lane & 1) r = __shfl_xor_sync(FULL, v, 1) + 7u;                 // wants the even partner (other branch)
  else r = __shfl_sync(FULL, v, (lane + 1) & 31) * 3u;                // wants the odd partner (other branch)
  out[i] = r;
}
