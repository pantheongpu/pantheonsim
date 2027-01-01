/* driver start with CUDA_DEVICE_MAX_CONNECTIONS=1 set, then removed at a chosen point: mode n (never), i (after cuInit), r (after ctx retain), z (never set) */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char** argv) {
  char m = argv[1][0]; double t0 = now();
  if (m != 'z') setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1", 1);
  void* h = dlopen("/usr/lib/x86_64-linux-gnu/libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  int (*cuInit)(unsigned) = dlsym(h, "cuInit");
  int (*cuDeviceGet)(int*, int) = dlsym(h, "cuDeviceGet");
  int (*retain)(void**, int) = dlsym(h, "cuDevicePrimaryCtxRetain");
  int (*setcur)(void*) = dlsym(h, "cuCtxSetCurrent");
  int (*memalloc)(unsigned long long*, size_t) = dlsym(h, "cuMemAlloc_v2");
  int (*scr)(void**, unsigned) = dlsym(h, "cuStreamCreate");
  cuInit(0); if (m == 'i') unsetenv("CUDA_DEVICE_MAX_CONNECTIONS");
  int d; cuDeviceGet(&d, 0); void* ctx; double a = now(); retain(&ctx, d); double b = now(); setcur(ctx);
  if (m == 'r') unsetenv("CUDA_DEVICE_MAX_CONNECTIONS");
  unsigned long long p; memalloc(&p, 1 << 20); void* s; scr(&s, 0);
  double t1 = now();
  printf("mode=%c retain=%.1f ms total_to_stream=%.1f ms\n", m, (b - a) * 1e3, (t1 - t0) * 1e3);
  return 0;
}
