// probe_hash.cpp -- validates shim/xv_dark_hash.hpp against the real NVIDIA driver's integrity slot on an NVIDIA GPU box.
// Build: g++ -O1 -I../shim probe_hash.cpp -o probe_hash -ldl -lpthread
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <vector>
#include "xv_dark_hash.hpp"
typedef int (*GET)(const void**, const unsigned char*);
static const unsigned char U1[16] = {0x6b,0xd5,0xfb,0x6c,0x5b,0xf4,0xe7,0x4a,0x89,0x87,0xd9,0x39,0x12,0xfd,0x9d,0xf9};
static const unsigned char U6[16] = {0xd4,0x08,0x20,0x55,0xbd,0xe6,0x70,0x4b,0x8d,0x34,0xba,0x12,0x3c,0x66,0xe1,0xf2};
static void* thr(void*);
static const void *T1, *T6;
static int bad = 0, total = 0;
static void check(const char* tag) {
  void* h = dlopen("libcuda.so.1", RTLD_NOW);
  int (*count)(int*) = (int (*)(int*))dlsym(h, "cuDeviceGetCount");
  int (*uuid)(void*, int) = (int (*)(void*, int))dlsym(h, "cuDeviceGetUuid_v2");
  int (*attr)(int*, int, int) = (int (*)(int*, int, int))dlsym(h, "cuDeviceGetAttribute");
  int (*dver)(int*) = (int (*)(int*))dlsym(h, "cuDriverGetVersion");
  int n = 0; count(&n);
  std::vector<xv_dark::DeviceHashInfo> d(n);
  for (int i = 0; i < n; i++) { uuid(d[i].uuid, i); attr(&d[i].pci_domain, 50, i); attr(&d[i].pci_bus, 33, i); attr(&d[i].pci_device, 34, i); }
  int dv = 0; dver(&dv);
  typedef int (*F)(unsigned, uint64_t, void*);
  F f = ((F*)T6)[1];
  for (unsigned v = 13020; v < 13040; v++) {
    uint64_t ts = (uint64_t)time(0) + v * 7;
    uint64_t real[2] = {0, 0}, mine[2] = {1, 1};
    int rc = f(v, ts, real);
    xv_dark::integrity(v, ts, dv, (uint32_t)getpid(), (uint32_t)pthread_self(), T6, T1, (const void*)f, d.data(), n, mine);
    total++;
    int ok = rc == 0 && real[0] == mine[0] && real[1] == mine[1];
    if (!ok) bad++;
    if (v < 13024 || !ok) printf("%s v=%u rc=%d real=%016llx%016llx mine=%016llx%016llx %s\n", tag, v, rc, (unsigned long long)real[0], (unsigned long long)real[1], (unsigned long long)mine[0], (unsigned long long)mine[1], ok ? "OK" : "MISMATCH");
  }
}
static void* thr(void*) { check("thread"); return nullptr; }
int main() {
  void* h = dlopen("libcuda.so.1", RTLD_NOW);
  GET get = (GET)dlsym(h, "cuGetExportTable");
  ((int (*)(unsigned))dlsym(h, "cuInit"))(0);
  get(&T1, U1); get(&T6, U6);
  check("main");
  pthread_t t; pthread_create(&t, nullptr, thr, nullptr); pthread_join(t, nullptr);
  printf("%d of %d match\n", total - bad, total);
  return bad != 0;
}
