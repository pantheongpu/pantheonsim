/* zmem.c -- LD_PRELOAD helper: posix_memalign/aligned_alloc/memalign return ZEROED memory (malloc is zeroed by MALLOC_PERTURB_=255).
   Some benchmarks (PolyBench's polybench_alloc_data uses posix_memalign) read host arrays they never initialise; which bytes
   they see then depends on the process heap history, not on the GPU. With this preload every machine sees zeros. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <string.h>
#include <stdlib.h>
int posix_memalign(void** p, size_t a, size_t n) {
  static int (*real)(void**, size_t, size_t);
  if (!real) real = (int (*)(void**, size_t, size_t))dlsym(RTLD_NEXT, "posix_memalign");
  int r = real(p, a, n);
  if (!r && *p) memset(*p, 0, n);
  return r;
}
void* aligned_alloc(size_t a, size_t n) {
  static void* (*real)(size_t, size_t);
  if (!real) real = (void* (*)(size_t, size_t))dlsym(RTLD_NEXT, "aligned_alloc");
  void* p = real(a, n);
  if (p) memset(p, 0, n);
  return p;
}
void* memalign(size_t a, size_t n) {
  static void* (*real)(size_t, size_t);
  if (!real) real = (void* (*)(size_t, size_t))dlsym(RTLD_NEXT, "memalign");
  void* p = real(a, n);
  if (p) memset(p, 0, n);
  return p;
}
