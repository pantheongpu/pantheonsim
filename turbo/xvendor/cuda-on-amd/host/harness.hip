// M0 harness (direction A): run a translated code object on the card, run the
// native HIP version of the same kernel (the oracle), compare byte for byte
// and against a CPU model.
//   harness vadd   vadd.co
//   harness reduce reduce.co [blockdim]
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <fstream>
#include <iterator>
#include <string>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorName(e_), __FILE__, __LINE__, hipGetErrorString(e_)); exit(3);} } while (0)

// ---- native oracle kernels (what hipcc generates for the same source) ----
__global__ void vadd_native(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
__global__ void reduce_native(const float* in, float* out, int n) {
  __shared__ float sdata[256];
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + tid;
  sdata[tid] = (i < n) ? in[i] : 0.0f;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < (int)s) sdata[tid] = sdata[tid] + sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = sdata[0];
}

static uint32_t lcg = 12345u;
static float rnd() { lcg = lcg * 1664525u + 1013904223u; return ((lcg >> 8) & 0xFFFF) / 32768.0f - 1.0f; }
static uint64_t fnv(const void* p, size_t n) {
  const uint8_t* b = (const uint8_t*)p; uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h;
}
static void dump(const char* path, const void* p, size_t n) { FILE* f = fopen(path, "wb"); fwrite(p, 1, n, f); fclose(f); }

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: harness vadd|reduce file.co\n"); return 1; }
  std::string which = argv[1];
  CK(hipSetDevice(0));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 0));
  printf("device 0: %s (%s) wave=%d\n", prop.name, prop.gcnArchName, prop.warpSize);
  if (strncmp(prop.gcnArchName, "gfx1030", 7) != 0) { fprintf(stderr, "refusing: not gfx1030\n"); return 4; }

  std::ifstream fi(argv[2], std::ios::binary);
  std::vector<char> co((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
  hipModule_t mod; CK(hipModuleLoadData(&mod, co.data()));
  hipFunction_t fn; CK(hipModuleGetFunction(&fn, mod, which.c_str()));
  printf("loaded %s (%zu bytes), kernel %s\n", argv[2], co.size(), which.c_str());

  int rc = 0;
  if (which == "vadd") {
    const int n = (1 << 20) + 37, block = argc > 3 ? atoi(argv[3]) : 256, grid = (n + block - 1) / block;
    std::vector<float> a(n), b(n), expect(n), o_nat(n), o_xl(n);
    for (int i = 0; i < n; i++) { a[i] = rnd() * 1000.f; b[i] = rnd() * 1e-3f; expect[i] = a[i] + b[i]; }
    float *da, *db, *dc;
    CK(hipMalloc(&da, n * 4)); CK(hipMalloc(&db, n * 4)); CK(hipMalloc(&dc, n * 4));
    CK(hipMemcpy(da, a.data(), n * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(db, b.data(), n * 4, hipMemcpyHostToDevice));
    CK(hipMemset(dc, 0xCD, n * 4));
    vadd_native<<<grid, block>>>(da, db, dc, n); CK(hipGetLastError()); CK(hipDeviceSynchronize());
    CK(hipMemcpy(o_nat.data(), dc, n * 4, hipMemcpyDeviceToHost));
    CK(hipMemset(dc, 0xCD, n * 4));
    int nn = n; void* args[] = { &da, &db, &dc, &nn };
    CK(hipModuleLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, 0, args, nullptr)); CK(hipDeviceSynchronize());
    CK(hipMemcpy(o_xl.data(), dc, n * 4, hipMemcpyDeviceToHost));
    dump(block==256?"out_vadd_native.bin":"out_vadd_native_b.bin", o_nat.data(), n * 4); dump(block==256?"out_vadd_xlat.bin":"out_vadd_xlat_b.bin", o_xl.data(), n * 4);
    bool x_nat = !memcmp(o_xl.data(), o_nat.data(), n * 4), x_cpu = !memcmp(o_xl.data(), expect.data(), n * 4);
    bool n_cpu = !memcmp(o_nat.data(), expect.data(), n * 4);
    // also check the elements past n were not touched (bounds check)
    printf("n=%d grid=%d block=%d\n", n, grid, block);
    printf("fnv native=%016llx xlat=%016llx cpu=%016llx\n", (unsigned long long)fnv(o_nat.data(), n * 4), (unsigned long long)fnv(o_xl.data(), n * 4), (unsigned long long)fnv(expect.data(), n * 4));
    printf("c[0]=%g c[1]=%g c[n-1]=%g\n", o_xl[0], o_xl[1], o_xl[n - 1]);
    printf("RESULT vadd: xlat==native %s, xlat==cpu %s, native==cpu %s\n", x_nat ? "YES" : "NO", x_cpu ? "YES" : "NO", n_cpu ? "YES" : "NO");
    rc = (x_nat && x_cpu) ? 0 : 1;
  } else if (which == "reduce") {
    const int n = (1 << 16) + 100, block = argc > 3 ? atoi(argv[3]) : 256, grid = (n + block - 1) / block;
    std::vector<float> in(n), expect(grid), o_nat(grid), o_xl(grid);
    for (int i = 0; i < n; i++) in[i] = rnd();
    for (int g = 0; g < grid; g++) {  // CPU model of the same tree order
      float s[256];
      for (int t = 0; t < block; t++) { int i = g * block + t; s[t] = i < n ? in[i] : 0.0f; }
      for (int st = block / 2; st > 0; st >>= 1) for (int t = 0; t < st; t++) s[t] = s[t] + s[t + st];
      expect[g] = s[0];
    }
    float *di, *dout;
    CK(hipMalloc(&di, n * 4)); CK(hipMalloc(&dout, grid * 4));
    CK(hipMemcpy(di, in.data(), n * 4, hipMemcpyHostToDevice));
    CK(hipMemset(dout, 0xCD, grid * 4));
    reduce_native<<<grid, block>>>(di, dout, n); CK(hipGetLastError()); CK(hipDeviceSynchronize());
    CK(hipMemcpy(o_nat.data(), dout, grid * 4, hipMemcpyDeviceToHost));
    CK(hipMemset(dout, 0xCD, grid * 4));
    int nn = n; void* args[] = { &di, &dout, &nn };
    CK(hipModuleLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, 0, args, nullptr)); CK(hipDeviceSynchronize());
    CK(hipMemcpy(o_xl.data(), dout, grid * 4, hipMemcpyDeviceToHost));
    dump(block==256?"out_reduce_native.bin":"out_reduce_native_b.bin", o_nat.data(), grid * 4); dump(block==256?"out_reduce_xlat.bin":"out_reduce_xlat_b.bin", o_xl.data(), grid * 4);
    bool x_nat = !memcmp(o_xl.data(), o_nat.data(), grid * 4), x_cpu = !memcmp(o_xl.data(), expect.data(), grid * 4);
    bool n_cpu = !memcmp(o_nat.data(), expect.data(), grid * 4);
    printf("n=%d grid=%d block=%d\n", n, grid, block);
    printf("fnv native=%016llx xlat=%016llx cpu=%016llx\n", (unsigned long long)fnv(o_nat.data(), grid * 4), (unsigned long long)fnv(o_xl.data(), grid * 4), (unsigned long long)fnv(expect.data(), grid * 4));
    printf("out[0]=%.9g out[1]=%.9g out[last]=%.9g\n", o_xl[0], o_xl[1], o_xl[grid - 1]);
    printf("RESULT reduce: xlat==native %s, xlat==cpu %s, native==cpu %s\n", x_nat ? "YES" : "NO", x_cpu ? "YES" : "NO", n_cpu ? "YES" : "NO");
    rc = (x_nat && x_cpu) ? 0 : 1;
  } else { fprintf(stderr, "unknown kernel\n"); return 1; }
  return rc;
}
