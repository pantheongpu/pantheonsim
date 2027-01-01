// LD_PRELOAD interposer: dumps the bytes of every hipMemcpy(DeviceToHost) (first 8 MiB) to $DUMP_DIR/<seq>.bin so the same unmodified
// program can be compared byte for byte between the AMD GPU (stock runtime) and the NVIDIA GPU (shim).
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" int hipMemcpy(void* dst, const void* src, size_t n, int kind) {
  typedef int (*fn_t)(void*, const void*, size_t, int);
  static fn_t real = (fn_t)dlsym(RTLD_NEXT, "hipMemcpy");
  int r = real(dst, src, n, kind);
  if (r == 0 && kind == 2) {
    static int seq = 0; const char* d = getenv("DUMP_DIR");
    if (d) { char p[512]; snprintf(p, sizeof p, "%s/%04d.bin", d, seq); FILE* f = fopen(p, "wb"); if (f) { fwrite(dst, 1, n < (8u << 20) ? n : (8u << 20), f); fclose(f); } }
    seq++;
  }
  return r;
}
