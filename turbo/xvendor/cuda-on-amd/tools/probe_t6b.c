// probe_t6b: sweep (version, ts) on the real driver's integrity slot, print "v ts w0 w1" in hex.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef int (*GET)(const void**, const unsigned char*);
int main(int argc, char** argv) {
  void* h = dlopen("libcuda.so.1", RTLD_NOW);
  GET get = (GET)dlsym(h, "cuGetExportTable");
  int (*init)(unsigned) = dlsym(h, "cuInit");
  unsigned char U[16] = {0xd4,0x08,0x20,0x55,0xbd,0xe6,0x70,0x4b,0x8d,0x34,0xba,0x12,0x3c,0x66,0xe1,0xf2};
  const void* T; get(&T, U); init(0);
  typedef int (*F)(unsigned, uint64_t, void*);
  F f = ((F*)T)[1];
  unsigned v0 = strtoul(argv[1], 0, 0), v1 = strtoul(argv[2], 0, 0);
  uint64_t t0 = strtoull(argv[3], 0, 0), t1 = strtoull(argv[4], 0, 0), step = strtoull(argv[5], 0, 0);
  for (unsigned v = v0; v <= v1; v++)
    for (uint64_t t = t0; t <= t1; t += step) {
      uint64_t o[2] = {0, 0};
      int r = f(v, t, o);
      printf("%u %llu %d %016llx %016llx\n", v, (unsigned long long)t, r, (unsigned long long)o[0], (unsigned long long)o[1]);
    }
  return 0;
}
