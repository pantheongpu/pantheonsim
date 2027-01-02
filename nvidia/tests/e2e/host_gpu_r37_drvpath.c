/* Round 37 part J (patch 0204, docs/qwen4bypass-r37.md): launches through the driver's own cuLaunchKernel and cuLaunchKernelEx (Triton's launchers make these), many of one shape with other argument values,
 * and the changes a kept launch site must notice. Prints one line a step; the lines are the real driver's too.   host_gpu_r37_drvpath [launches] [check: 1 compares what the kernels wrote] */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
typedef unsigned long long u64;
int cuInit(unsigned); int cuDevicePrimaryCtxRetain(void**, int); int cuCtxSetCurrent(void*); int cuCtxSynchronize(void); int cuMemAlloc_v2(u64*, size_t); int cuMemsetD8_v2(u64, unsigned char, size_t);
int cuModuleLoadData(void**, const void*); int cuModuleUnload(void*); int cuModuleGetFunction(void**, void*, const char*); int cuFuncSetAttribute(void*, int, int); int cuMemcpyDtoH_v2(void*, u64, size_t);
int cuLaunchKernel(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
int cuLaunchKernelEx(const void*, void*, void**, void**);
int cuStreamCreate(void**, unsigned); int cuStreamBeginCapture_v2(void*, int); int cuStreamEndCapture(void*, void**); int cuGraphInstantiate_v2(void**, void*, void**, char*, size_t); int cuGraphLaunch(void*, void*);
struct config { unsigned gx, gy, gz, bx, by, bz, shared; void* stream; const void* attrs; unsigned num; };
/* k(p, v): p[thread] = p[thread] * 3 + v + ADD, so a launch that is lost, sent twice, out of order or with another's arguments shows */
static const char kText[] = ".version 7.1\n.target sm_86\n.address_size 64\n.visible .entry k(.param .u64 p, .param .u32 v) {\n .reg .b32 %%r<8>; .reg .b64 %%d<4>;\n"
  " ld.param.u64 %%d0, [p]; ld.param.u32 %%r5, [v]; cvta.to.global.u64 %%d1, %%d0;\n mov.u32 %%r0, %%ctaid.x; mov.u32 %%r1, %%ntid.x; mov.u32 %%r2, %%tid.x; mad.lo.s32 %%r3, %%r0, %%r1, %%r2;\n"
  " mul.wide.u32 %%d2, %%r3, 4; add.s64 %%d3, %%d1, %%d2;\n ld.global.u32 %%r4, [%%d3]; mad.lo.s32 %%r4, %%r4, 3, %%r5; add.s32 %%r4, %%r4, %d; st.global.u32 [%%d3], %%r4; ret; }\n";
enum { N = 1 << 18 };
static unsigned out[N], want;
static u64 d;
static int check;
struct attr { unsigned id, pad; union { char room[64]; int value; unsigned dim[3]; } u; };
static int launch(void* f, unsigned v, unsigned blocks, unsigned shared, void* stream) {
  void* args[] = {&d, &v};
  struct attr at[2] = {{6, 0, {{0}}}, {2, 0, {{0}}}};   /* programmatic stream serialization, as Triton gives it; cooperative: no */
  at[0].u.value = 1;
  const struct config k = {blocks, 1, 1, 256, 1, 1, shared, stream, at, v % 4 == 3 ? 2 : v % 4 == 1 ? 1 : 0};
  return v & 1 ? cuLaunchKernelEx(&k, f, args, 0) : cuLaunchKernel(f, blocks, 1, 1, 256, 1, 1, shared, stream, args, 0);
}
static void see(const char* step) {
  const int r = cuCtxSynchronize() || cuMemcpyDtoH_v2(out, d, sizeof out);
  unsigned bad = 0;
  for (int i = 0; i < N; ++i) bad += out[i] != want;
  if (check) printf("%s: rc %d, %u words wrong\n", step, r, bad);
  else printf("%s: rc %d\n", step, r);
}
static void* no_context(void* f) { printf("a thread with no context: %d\n", launch(f, 1, N / 256, 0, 0)); return 0; }
int main(int c, char** v) {
  const int n = c > 1 ? atoi(v[1]) : 60;
  check = c > 2 && atoi(v[2]);
  void *ctx = 0, *m = 0, *m2 = 0, *f = 0, *g = 0;
  char text[2048];
  int e = 0;
  if (cuInit(0) || cuDevicePrimaryCtxRetain(&ctx, 0) || cuCtxSetCurrent(ctx) || cuMemAlloc_v2(&d, sizeof out) || cuMemsetD8_v2(d, 0, sizeof out)) return 2;
  snprintf(text, sizeof text, kText, 0);
  if (cuModuleLoadData(&m, text) || cuModuleGetFunction(&f, m, "k")) return 2;
  for (int i = 1; i <= n; ++i) { e += launch(f, i, N / 256, 0, 0) != 0; want = want * 3 + i; }
  printf("%d launches: %d refused\n", n, e);
  see("one shape");
  for (int i = 1; i <= n; ++i) { e += launch(f, i * 7, N / 256, 0, (void*)(size_t)(i % 3)) != 0; want = want * 3 + i * 7; if (i % 5 == 0) { e += launch(f, i, N / 256, 512, 0) != 0; want = want * 3 + i; } }
  printf("two shapes, streams 0 1 2: %d refused\n", e);
  see("two shapes");
  void* none[] = {&d, 0};
  printf("no argument array: %d\n", cuLaunchKernel(f, N / 256, 1, 1, 256, 1, 1, 0, 0, 0, 0));
  if (!check) printf("a null argument: %d\n", cuLaunchKernel(f, N / 256, 1, 1, 256, 1, 1, 0, 0, none, 0));   /* (the real driver reads it) */
  pthread_t t;
  if (!pthread_create(&t, 0, no_context, f)) pthread_join(t, 0);
  printf("shared memory up to 256: %d\n", cuFuncSetAttribute(f, 8, 256));   /* CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES */
  printf("launch with 512: %d\n", launch(f, 1, N / 256, 512, 0));
  e = launch(f, 5, N / 256, 0, 0); want = want * 3 + 5;
  printf("launch with none: %d\n", e);
  see("after the attribute");
  if (cuModuleUnload(m)) return 2;
  snprintf(text, sizeof text, kText, 1000);
  if (cuModuleLoadData(&m2, text) || cuModuleGetFunction(&g, m2, "k")) return 2;
  e = 0;
  for (int i = 1; i <= n; ++i) { e += launch(g, i, N / 256, 0, 0) != 0; want = want * 3 + i + 1000; }
  if (!check) printf("the unloaded module's function: %s\n", launch(f, 1, N / 256, 0, 0) ? "refused" : "ran");   /* (undefined on the real driver) */
  printf("another module: %d refused\n", e);
  see("another module");
  if (c > 3) {   /* (round 39, patch 0246, VGPU_HOST_GPU_DRVSTREAM) streams of the program's own, one of them capturing for a while */
    void *st[2], *gr = 0, *ex = 0;
    e = cuStreamCreate(&st[0], 0) + cuStreamCreate(&st[1], 0);
    for (int i = 1; i <= n; ++i) { e += launch(g, i, N / 256, 0, st[i % 2]) != 0; want = want * 3 + i + 1000; }
    see("its own streams");
    e += cuStreamBeginCapture_v2(st[0], 0) != 0;
    for (int i = 1; i <= 3; ++i) e += launch(g, i, N / 256, 0, st[0]) != 0;
    e += cuStreamEndCapture(st[0], &gr) != 0;
    see("captured, not run");
    e += cuGraphInstantiate_v2(&ex, gr, 0, 0, 0) != 0 || cuGraphLaunch(ex, st[0]) != 0;
    for (int i = 1; i <= 3; ++i) want = want * 3 + i + 1000;
    for (int i = 1; i <= n; ++i) { e += launch(g, i, N / 256, 0, st[0]) != 0; want = want * 3 + i + 1000; }
    printf("its own streams: %d refused\n", e);
    see("the graph and what follows");
  }
  return 0;
}
