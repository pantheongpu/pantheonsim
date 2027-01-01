// probe_t6.c: black-box experiments on the real driver's "integrity" table slot (d4082055...: slot 1).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
typedef int (*GET)(const void**, const unsigned char*);
static unsigned char U[7][16] = {
 {0xf8,0xcf,0xf9,0x51,0x21,0x46,0x8b,0x4e,0xb9,0xe2,0xfb,0x46,0x9e,0x7c,0x0d,0xd9},
 {0x6b,0xd5,0xfb,0x6c,0x5b,0xf4,0xe7,0x4a,0x89,0x87,0xd9,0x39,0x12,0xfd,0x9d,0xf9},
 {0xa0,0x94,0x79,0x8c,0x2e,0x74,0x2e,0x74,0x93,0xf2,0x08,0x00,0x20,0x0c,0x0a,0x66},
 {0x42,0xd8,0x5a,0x81,0x23,0xf6,0xcb,0x47,0x82,0x98,0xf6,0xe7,0x8a,0x3a,0xec,0xdc},
 {0xc6,0x93,0x33,0x6e,0x11,0x21,0xdf,0x11,0xa8,0xc3,0x68,0xf3,0x55,0xd8,0x95,0x93},
 {0x26,0x3e,0x88,0x60,0x7c,0xd2,0x61,0x43,0x92,0xf6,0xbb,0xd5,0x00,0x6d,0xfa,0x7e},
 {0xd4,0x08,0x20,0x55,0xbd,0xe6,0x70,0x4b,0x8d,0x34,0xba,0x12,0x3c,0x66,0xe1,0xf2}};
int main(int argc, char** argv) {
  void* h = dlopen("libcuda.so.1", RTLD_NOW);
  GET get = (GET)dlsym(h, "cuGetExportTable");
  int (*init)(unsigned) = dlsym(h, "cuInit");
  const void* T[7];
  for (int i = 0; i < 7; i++) { int r = get(&T[i], U[i]); printf("T%d rc=%d %p\n", i, r, T[i]); }
  init(0);
  typedef int (*F)(unsigned, uint64_t, void*);
  F f = ((F*)T[6])[1];
  uint64_t ts = argc > 1 ? strtoull(argv[1], 0, 0) : (uint64_t)time(0);
  for (unsigned v = 13018; v < 13030; v++) {
    for (int pat = 0; pat < 2; pat++) {
      unsigned char out[32]; memset(out, pat ? 0xAA : 0, 32);
      int r = f(v, ts, out);
      printf("v=%u ts=%llu pat=%d rc=%d out=", v, (unsigned long long)ts, pat, r);
      for (int i = 0; i < 24; i++) printf("%02x", out[i]);
      printf("\n");
    }
  }
  for (uint64_t t2 = ts; t2 < ts + 3; t2++) { unsigned char out[16] = {0}; f(13020, t2, out); printf("ts=%llu v=13020: ", (unsigned long long)t2); for (int i=0;i<16;i++) printf("%02x", out[i]); printf("\n"); }
  {
    typedef int (*F6)(unsigned, uint64_t, void*, uint64_t, void*, uint64_t);
    F6 g = (F6)f;
    unsigned char arr[32] = {4,0,2,0,6,0,4,0, 1,0,7,0,2,0,4,0, 0,0,1,0,1,0,1,0, 0,0,0,0,0,0,2,0};
    unsigned char arr0[32] = {0};
    for (int k = 0; k < 6; k++) {
      unsigned char out[32] = {0};
      uint64_t a3 = (k & 1) ? 1 : 4; void* a4 = (k >= 2) ? (void*)(k >= 4 ? arr0 : arr) : (void*)0; 
      int r = g(13022, ts, out, a3, a4, 7);
      printf("v=13022 a3=%llu a4=%s -> rc=%d ", (unsigned long long)a3, k>=4 ? "zeros" : k>=2 ? "arr" : "null", r);
      for (int i = 0; i < 16; i++) printf("%02x", out[i]);
      printf("\n");
    }
  }
  return 0;
}
