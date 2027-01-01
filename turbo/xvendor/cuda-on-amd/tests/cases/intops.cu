// integer / bit manipulation / 64-bit arithmetic with carry chains / predicates
extern "C" __global__ void int_ops(const unsigned* u, const int* s, const unsigned long long* w, unsigned* o1, int* o2,
                                   unsigned long long* o3, unsigned* o4, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned x = u[i], y = u[(i + 1) % n];
  int a = s[i], b = s[(i + 7) % n];
  unsigned long long p = w[i], q = w[(i + 3) % n];
  o1[i] = __popc(x) + (__clz(x) << 8) + (__brev(x) ^ y) + __byte_perm(x, y, 0x3201) + __umul24(x, y) + __umulhi(x, y);
  o2[i] = __mul24(a, b) + (a >> 3) + (b << 2) + abs(a) + min(a, b) * max(a, b) + (a % (b | 1)) + (a / (b | 1)) + __mulhi(a, b);
  o3[i] = p * q + (p >> (x & 63)) + (q << (y & 63)) + (p / (q | 1)) + (p % (q | 1)) + (p - q);
  bool c1 = x < y, c2 = a > b, c3 = (x & 4) != 0;
  o4[i] = (c1 && c2) + 2 * (c1 || c3) + 4 * (c2 ^ c3) + 8 * (!c1) + (c3 ? x : y) + (unsigned)__funnelshift_l(x, y, 5) + (unsigned)__funnelshift_r(x, y, 9);
}
