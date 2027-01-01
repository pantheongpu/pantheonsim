// dark_tables.c -- behaviour of the cuGetExportTable tables, as seen by a plain C program (no nvcc, no runtime): run
// against the real NVIDIA driver and against the shim; the outputs must be identical. Prints no pointers.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef int (*GET)(const void**, const unsigned char*);
static void hex(const char* s, unsigned char* o) { for (int i = 0; i < 16; i++) { unsigned v; sscanf(s + 2 * i, "%2x", &v); o[i] = v; } }
static const char* ID[] = {"f8cff95121468b4eb9e2fb469e7c0dd9", "6bd5fb6c5bf4e74a8987d93912fd9df9", "a094798c2e742e7493f20800200c0a66", "42d85a8123f6cb478298f6e78a3aecdc",
                           "c693336e1121df11a8c368f355d89593", "263e88607cd2614392f6bbd5006dfa7e", "d4082055bde6704b8d34ba123c66e1f2"};
static int dtor_calls; static void *dtor_key, *dtor_val; static void* dtor_ctx_seen;
static void dtor(void* ctx, void* key, void* val) { dtor_calls++; dtor_key = key; dtor_val = val; dtor_ctx_seen = ctx; }
int main() {
  void* h = dlopen("libcuda.so.1", RTLD_NOW);
  GET get = (GET)dlsym(h, "cuGetExportTable");
  int (*init)(unsigned) = dlsym(h, "cuInit");
  int (*devget)(int*, int) = dlsym(h, "cuDeviceGet");
  int (*pret)(void**, int) = dlsym(h, "cuDevicePrimaryCtxRetain");
  int (*preset)(int) = dlsym(h, "cuDevicePrimaryCtxReset_v2");
  int (*setcur)(void*) = dlsym(h, "cuCtxSetCurrent");
  int (*getcur)(void**) = dlsym(h, "cuCtxGetCurrent");
  const void* T[7];
  printf("cuInit %d\n", init(0));
  for (int i = 0; i < 7; i++) { unsigned char u[16]; hex(ID[i], u); T[i] = 0; int r = get(&T[i], u); printf("table %d rc=%d %s", i, r, T[i] ? "served" : "null"); if (i != 4 && T[i]) printf(" size=0x%lx", ((unsigned long*)T[i])[0]); printf("\n"); }
  { unsigned char u[16]; hex("00112233445566778899aabbccddeeff", u); const void* t = (void*)1; int r = get(&t, u); printf("unknown uuid rc=%d table=%s\n", r, t ? "non-null" : "null"); }
  // integrity: the two constant modes
  { typedef int (*F)(unsigned, uint64_t, void*); F f = ((F*)T[6])[1]; uint64_t o[2] = {0, 0};
    f(13020, 1, o); printf("integrity(13020) %016llx %016llx\n", (unsigned long long)o[0], (unsigned long long)o[1]);
    f(13021, 1, o); printf("integrity(13021) %016llx %016llx\n", (unsigned long long)o[0], (unsigned long long)o[1]); }
  // hook buffers
  { typedef void (*F)(void**, size_t*); void *p = 0; size_t n = 0; unsigned char* b; int z = 1;
    F f2 = ((F*)T[2])[2], f6 = ((F*)T[2])[6];
    f2(&p, &n); b = p; for (size_t i = 0; i < n; i++) if (b[i]) z = 0; printf("hooks buf1 size=%zu zero=%d nonnull=%d\n", n, z, p != 0);
    z = 1; p = 0; f6(&p, &n); b = p; for (size_t i = 0; i < n; i++) if (b[i]) z = 0; printf("hooks buf2 size=%zu zero=%d nonnull=%d\n", n, z, p != 0); }
  // tools state slots (nothing attached)
  { void* out = (void*)0x1; long r = ((long (*)(void**, void*, long))((void**)T[3])[2])(&out, &out, 0x38); printf("tls slot2 rc=%ld out=%s\n", r, out ? "non-null" : "null");
    out = (void*)0x1; r = ((long (*)(long, void**))((void**)T[2])[4])(0, &out); printf("hooks slot4 rc=%ld out=%s\n", r, out ? "non-null" : "null");
    r = ((long (*)(long, void*))((void**)T[2])[1])(0x1b8, &out); printf("hooks slot1 rc=%ld\n", r); }
  // context-local storage
  typedef int (*PUT)(void*, void*, void*, void*); typedef int (*DEL)(void*, void*); typedef int (*GETV)(void**, void*, void*);
  PUT put = ((PUT*)T[4])[0]; DEL del = ((DEL*)T[4])[1]; GETV getv = ((GETV*)T[4])[2];
  char k1, k2; void* v = 0;
  void* cur = (void*)1; getcur(&cur); printf("current ctx before: %s\n", cur ? "set" : "null");
  printf("cls get, no ctx: rc=%d\n", getv(&v, 0, &k1));
  printf("cls put, no ctx: rc=%d\n", put(0, &k1, (void*)0x1234, dtor));
  int dev = -1; devget(&dev, 0); void* ctx = 0; printf("retain rc=%d\n", pret(&ctx, dev)); printf("setcurrent rc=%d\n", setcur(ctx));
  { typedef int (*F)(void**, int); F f = ((F*)T[1])[2]; void* c2 = 0; int r = f(&c2, dev); printf("cudart slot2 rc=%d same-as-current=%d\n", r, c2 == ctx); }
  printf("cls get, ctx current, absent: rc=%d\n", getv(&v, 0, &k1));
  printf("cls put: rc=%d\n", put(0, &k1, (void*)0x1234, dtor));
  { v = 0; int r = getv(&v, 0, &k1); printf("cls get: rc=%d value-ok=%d\n", r, v == (void*)0x1234); }
  { v = 0; int r = getv(&v, ctx, &k1); printf("cls get with explicit ctx: rc=%d value-ok=%d\n", r, v == (void*)0x1234); }
  printf("cls put second key: rc=%d\n", put(ctx, &k2, (void*)0x5678, dtor));
  printf("cls delete second key: rc=%d\n", del(0, &k2));
  printf("cls get second key after delete: rc=%d\n", getv(&v, 0, &k2));
  { typedef int (*F)(void*, unsigned*, void**); F f = ((F*)T[5])[2]; unsigned r1 = 99; void* r2 = (void*)7; int r = f(ctx, &r1, &r2); printf("context_check rc=%d r1=%u r2-untouched=%d\n", r, r1, r2 == (void*)7); }
  { unsigned (*f)(void) = ((unsigned (**)(void))T[5])[3]; printf("check_fn3 -> %u\n", f()); }
  printf("primary ctx reset rc=%d\n", preset(dev));
  printf("dtor calls=%d key-ok=%d value-ok=%d ctx-ok=%d\n", dtor_calls, dtor_key == &k1, dtor_val == (void*)0x1234, dtor_ctx_seen == ctx);
  { void* c3 = (void*)1; getcur(&c3); printf("current ctx after reset: %s\n", c3 ? "set" : "null"); }
  { int r = getv(&v, 0, &k1); printf("cls get after reset: rc=%d\n", r); }
  return 0;
}
