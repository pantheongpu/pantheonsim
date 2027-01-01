// probe_hooks.c: black-box calls of tools-related export table slots on the real driver (what do they return / write?)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef int (*GET)(const void**, const unsigned char*);
static void dump(const char* tag, const void* p, int n) { printf("%s:", tag); for (int i = 0; i < n; i++) printf("%s%02x", i % 8 == 0 ? " " : "", ((const unsigned char*)p)[i]); printf("\n"); }
int main() {
  void* h = dlopen("libcuda.so.1", RTLD_NOW);
  GET get = (GET)dlsym(h, "cuGetExportTable");
  ((int (*)(unsigned))dlsym(h, "cuInit"))(0);
  unsigned char U2[16] = {0xa0,0x94,0x79,0x8c,0x2e,0x74,0x2e,0x74,0x93,0xf2,0x08,0x00,0x20,0x0c,0x0a,0x66};
  unsigned char U3[16] = {0x42,0xd8,0x5a,0x81,0x23,0xf6,0xcb,0x47,0x82,0x98,0xf6,0xe7,0x8a,0x3a,0xec,0xdc};
  const void **T2, **T3;
  get((const void**)&T2, U2); get((const void**)&T3, U3);
  printf("T2 size %lu T3 size %lu\n", (unsigned long)T2[0], (unsigned long)T3[0]);
  for (int rep = 0; rep < 2; rep++) {
    unsigned char b1[256], b2[256];
    memset(b1, 0xAB, sizeof b1); memset(b2, 0xCD, sizeof b2);
    long (*tls2)(void*, void*, long) = (long (*)(void*, void*, long))T3[2];
    long r = tls2(b1, b2, 0x38);
    printf("TLS.slot2(b1,b2,0x38) -> %ld\n", r); dump("b1", b1, 80); dump("b2", b2, 32);
    memset(b1, 0xAB, sizeof b1);
    long (*h4)(long, void*) = (long (*)(long, void*))T2[4];
    r = h4(0, b1); printf("HOOKS.slot4(0,b1) -> %ld\n", r); dump("b1", b1, 32);
    memset(b1, 0xAB, sizeof b1);
    long (*h1)(long, void*) = (long (*)(long, void*))T2[1];
    r = h1(0x1b8, b1); printf("HOOKS.slot1(0x1b8,b1) -> %ld\n", r); dump("b1", b1, 32);
    r = h1(0x5, b1); printf("HOOKS.slot1(5,b1) -> %ld\n", r); dump("b1", b1, 32);
  }
  return 0;
}
