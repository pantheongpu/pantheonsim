// LD_PRELOAD interposer for the numerics study (section 26): after every kernel launch, copy every live
// cudaMalloc allocation to the host and
//   NUM_MODE=hash : print "L<launch> A<alloc> <size> <fnv1a-64>" (one line per launch and allocation)
//   NUM_MODE=dump : write launch NUM_L, allocation NUM_A to NUM_OUT as raw bytes (and exit after it)
// Used on a real card and on the simulator, with the same binary; the outputs are compared by cmp.py.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
struct A { void* p; size_t n; bool live; };
static std::vector<A> g;
static int launch = 0;
template <class F> static F real(const char* n) { return (F)dlsym(RTLD_NEXT, n); }
extern "C" cudaError_t cudaMalloc(void** p, size_t n) {
  auto f = real<cudaError_t (*)(void**, size_t)>("cudaMalloc");
  cudaError_t e = f(p, n);
  if (e == cudaSuccess) g.push_back({*p, n, true});
  return e;
}
extern "C" cudaError_t cudaFree(void* p) {
  auto f = real<cudaError_t (*)(void*)>("cudaFree");
  for (auto& a : g) if (a.p == p) a.live = false;
  return f(p);
}
static uint64_t fnv(const unsigned char* b, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
  return h;
}
static void after() {
  auto sync = real<cudaError_t (*)()>("cudaDeviceSynchronize");
  auto cpy = real<cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind)>("cudaMemcpy");
  sync();
  const char* mode = getenv("NUM_MODE");
  if (!mode) return;
  int L = launch++;
  if (!strcmp(mode, "hash")) {
    std::vector<unsigned char> b;
    for (size_t i = 0; i < g.size(); i++) {
      if (!g[i].live) continue;
      b.resize(g[i].n);
      if (cpy(b.data(), g[i].p, g[i].n, cudaMemcpyDeviceToHost) != cudaSuccess) continue;
      printf("NUM L%d A%zu %zu %016llx\n", L, i, g[i].n, (unsigned long long)fnv(b.data(), b.size()));
    }
    fflush(stdout);
  } else if (!strcmp(mode, "dump") && L == atoi(getenv("NUM_L"))) {
    size_t i = atoi(getenv("NUM_A"));
    std::vector<unsigned char> b(g[i].n);
    cpy(b.data(), g[i].p, g[i].n, cudaMemcpyDeviceToHost);
    FILE* f = fopen(getenv("NUM_OUT"), "wb");
    fwrite(b.data(), 1, b.size(), f);
    fclose(f);
    _Exit(0);
  }
}
static int depth = 0;
extern "C" cudaError_t __cudaLaunchKernel(void* k, dim3 gd, dim3 bd, void** args, size_t sm, cudaStream_t s) {
  auto f = real<cudaError_t (*)(void*, dim3, dim3, void**, size_t, cudaStream_t)>("__cudaLaunchKernel");
  depth++;
  cudaError_t e = f(k, gd, bd, args, sm, s);
  depth--;
  if (!depth) after();
  return e;
}
extern "C" cudaError_t cudaLaunchKernel(const void* fn, dim3 gd, dim3 bd, void** args, size_t sm, cudaStream_t s) {
  auto f = real<cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t)>("cudaLaunchKernel");
  depth++;
  cudaError_t e = f(fn, gd, bd, args, sm, s);
  depth--;
  if (!depth) after();
  return e;
}
