// PTX-level ops with no CUDA C spelling (carry chains, bit-field extract/insert, cache operators, fences).
// Inline PTX is not valid HIP, so the hipcc-native build gets a stub: the A10G is the oracle for these.
#ifndef __HIPCC__
extern "C" __global__ void carry_chain(const unsigned* x, unsigned* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned a0 = x[4 * i], a1 = x[4 * i + 1], b0 = x[4 * i + 2], b1 = x[4 * i + 3];
  unsigned s0, s1, s2, d0, d1, p0, p1, p2, p3, q0, q1;
  // 64-bit + 64-bit with carry out into a third word
  asm("add.cc.u32 %0, %3, %5;\n\taddc.cc.u32 %1, %4, %6;\n\taddc.u32 %2, 0, 0;"
      : "=r"(s0), "=r"(s1), "=r"(s2) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  // 64-bit - 64-bit with borrow
  asm("sub.cc.u32 %0, %2, %4;\n\tsubc.u32 %1, %3, %5;" : "=r"(d0), "=r"(d1) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  // 64x64 -> 128 schoolbook with mad.lo/hi.cc / madc
  asm("{\n\tmul.lo.u32 %0, %4, %6;\n\tmul.hi.u32 %1, %4, %6;\n\tmad.lo.cc.u32 %1, %4, %7, %1;\n\tmadc.hi.u32 %2, %4, %7, 0;\n\t"
      "mad.lo.cc.u32 %1, %5, %6, %1;\n\tmadc.hi.cc.u32 %2, %5, %6, %2;\n\taddc.u32 %3, 0, 0;\n\t"
      "mad.lo.cc.u32 %2, %5, %7, %2;\n\tmadc.hi.u32 %3, %5, %7, %3;\n}"
      : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  asm("mad.hi.cc.u32 %0, %2, %3, %4;\n\tmadc.lo.u32 %1, %2, %3, 7;" : "=r"(q0), "=r"(q1) : "r"(a0), "r"(b1), "r"(a1));
  unsigned* o = out + 12 * i;
  o[0] = s0; o[1] = s1; o[2] = s2; o[3] = d0; o[4] = d1; o[5] = p0; o[6] = p1; o[7] = p2; o[8] = p3; o[9] = q0; o[10] = q1; o[11] = 0;
}

extern "C" __global__ void bitfield(const unsigned* x, const int* y, unsigned* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned a = x[i], b = x[(i + 5) % n];
  unsigned pos = a & 63, len = (b >> 3) & 63;
  unsigned r0, r1, r2, r3, r4;
  int sv = y[i];
  asm("bfe.u32 %0, %1, %2, %3;" : "=r"(r0) : "r"(a), "r"(pos), "r"(len));
  asm("bfe.s32 %0, %1, %2, %3;" : "=r"(r1) : "r"(sv), "r"(pos), "r"(len));
  asm("bfi.b32 %0, %1, %2, %3, %4;" : "=r"(r2) : "r"(a), "r"(b), "r"(pos), "r"(len));
  asm("shf.l.clamp.b32 %0, %1, %2, %3;" : "=r"(r3) : "r"(a), "r"(b), "r"(pos));
  asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(r4) : "r"(a), "r"(b), "r"(pos));
  unsigned* o = out + 5 * i;
  o[0] = r0; o[1] = r1; o[2] = r2; o[3] = r3; o[4] = r4;
}
#else
extern "C" __global__ void carry_chain(const unsigned* x, unsigned* out, int n) {}
extern "C" __global__ void bitfield(const unsigned* x, const int* y, unsigned* out, int n) {}
#endif

// cache operators, read-only loads, fences, volatile
extern "C" __global__ void cache_ops(const float* in, float* out, volatile int* flag, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
#ifndef __HIPCC__
  float v = __ldg(&in[i]) + __ldcg(&in[(i + 1) % n]) + __ldca(&in[(i + 2) % n]) + __ldcs(&in[(i + 3) % n]);
  __stcg(&out[i], v);
#else   // hipcc has no cache-operator intrinsics here; the fences below are what the native run is for
  float v = __ldg(&in[i]) + in[(i + 1) % n] + in[(i + 2) % n] + in[(i + 3) % n];
  out[i] = v;
#endif
  __threadfence();
  __threadfence_block();
  flag[i] = i;          // volatile store
  out[i] = out[i] + (float)flag[i] * 0.0f;
}
