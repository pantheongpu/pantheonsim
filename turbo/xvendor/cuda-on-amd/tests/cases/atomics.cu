// atomics: global + shared, int + float.  extern "C" so the symbol name is the kernel name on both vendors.
extern "C" __global__ void atom_int(unsigned* acc, int* sacc, unsigned* hist, const unsigned* in, int n) {
  __shared__ unsigned sh[64];
  if (threadIdx.x < 64) sh[threadIdx.x] = 0;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned v = in[i];
    atomicAdd(&acc[0], v);
    atomicMin(&acc[1], v);
    atomicMax(&acc[2], v);
    atomicAnd(&acc[3], v | 0xF0F0F0F0u);
    atomicOr(&acc[4], v);
    atomicXor(&acc[5], v);
    atomicInc(&acc[6], 7u);
    atomicDec(&acc[7], 9u);
    atomicAdd(&sacc[0], (int)v - 50000);
    atomicMin(&sacc[1], (int)v - 50000);
    atomicMax(&sacc[2], (int)v - 50000);
    atomicAdd(&sh[v & 63], 1u);
    unsigned cur = acc[10], assumed;
    do { assumed = cur; cur = atomicCAS(&acc[10], assumed, assumed + v); } while (assumed != cur);
  }
  __syncthreads();
  if (threadIdx.x < 64) atomicAdd(&hist[threadIdx.x], sh[threadIdx.x]);
}

// exchange: sum of returned old values + final slot == sum of all written values (order independent)
extern "C" __global__ void atom_exch(unsigned* slot, unsigned* sumold, const unsigned* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned old = atomicExch(&slot[0], in[i]);
    atomicAdd(&sumold[0], old);
  }
}

// 64-bit and float atomics (all values are small integers, so float sums are exact)
extern "C" __global__ void atom_wide(unsigned long long* a64, float* af, double* ad, float* aex, const unsigned* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned v = in[i] & 1023;
    atomicAdd(&a64[0], (unsigned long long)v * 4294967311ull);
    atomicMax(&a64[1], (unsigned long long)v << 20);
    atomicMin(&a64[2], (unsigned long long)v + 7);
    atomicOr(&a64[3], 1ull << (v & 63));
    atomicAdd(&af[0], (float)v);
    atomicAdd(&af[1], 0.5f);
    atomicAdd(&ad[0], (double)v * 2.0);
    float old = atomicExch(&aex[0], (float)v);
    atomicAdd(&aex[1], old);
  }
}
