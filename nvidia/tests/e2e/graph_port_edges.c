/* cuGraphAddNode_v2 with an edge from a kernel's other ports, as XLA joins two kernels from compute capability 9.0 on. Prints the driver's answer for each kind of edge and what the node keeps
 * of it; then runs graphs joined by such edges and compares the memory with the same launches made one after another. The lines for an sm_120 device are the real driver's
 * (620.70.10, RTX PRO 6000 Blackwell, run natively). */
#include <stdio.h>
#include <string.h>
typedef unsigned long long u64;
struct edge { unsigned char from, to, type, reserved[5]; };
struct params { int type, reserved0[3]; union { struct { void* f; unsigned bx, by, bz, gx, gy, gz, shared; void** args; void** extra; void* kern; void* ctx; } kernel; long long room[29]; } u; long long reserved2; };
int cuInit(unsigned); int cuDevicePrimaryCtxRetain(void**, int); int cuCtxSetCurrent(void*); int cuCtxSynchronize(void); int cuMemAlloc_v2(u64*, size_t); int cuMemsetD32_v2(u64, unsigned, size_t);
int cuModuleLoadData(void**, const void*); int cuModuleGetFunction(void**, void*, const char*); int cuMemcpyDtoH_v2(void*, u64, size_t);
int cuLaunchKernel(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
int cuGraphCreate(void**, unsigned); int cuGraphAddNode_v2(void**, void*, void* const*, const struct edge*, size_t, struct params*); int cuGraphGetNodes(void*, void**, size_t*);
int cuGraphNodeGetDependencies_v2(void*, void**, struct edge*, size_t*); int cuGraphInstantiate_v2(void**, void*, void**, char*, size_t); int cuGraphLaunch(void*, void*);
/* k(p, v): p[thread] = p[thread] * 3 + v */
static const char kText[] = ".version 7.1\n.target sm_86\n.address_size 64\n.visible .entry k(.param .u64 p, .param .u32 v) {\n .reg .b32 %r<8>; .reg .b64 %d<4>;\n"
  " ld.param.u64 %d0, [p]; ld.param.u32 %r5, [v]; cvta.to.global.u64 %d1, %d0;\n mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.s32 %r3, %r0, %r1, %r2;\n"
  " mul.wide.u32 %d2, %r3, 4; add.s64 %d3, %d1, %d2;\n ld.global.u32 %r4, [%d3]; mad.lo.s32 %r4, %r4, 3, %r5; st.global.u32 [%d3], %r4; ret; }\n";
enum { N = 1 << 16 };
static unsigned out[N];
static u64 mem;
static struct params node(void* f, unsigned* v) {
  static void* args[16][2];
  static int at;
  struct params p;
  memset(&p, 0, sizeof p);
  void** a = args[at++ % 16];
  a[0] = &mem, a[1] = v;
  p.u.kernel.f = f, p.u.kernel.bx = 256, p.u.kernel.by = p.u.kernel.bz = 1, p.u.kernel.gx = N / 256, p.u.kernel.gy = p.u.kernel.gz = 1, p.u.kernel.args = a;
  return p;
}
int main(void) {
  void *ctx, *m, *f, *g, *empty, *a, *b, *c, *exec, *bad;
  unsigned one = 1, two = 2, five = 5;
  if (cuInit(0) || cuDevicePrimaryCtxRetain(&ctx, 0) || cuCtxSetCurrent(ctx) || cuMemAlloc_v2(&mem, sizeof out) || cuMemsetD32_v2(mem, 7, N) || cuModuleLoadData(&m, kText) || cuModuleGetFunction(&f, m, "k")) return 2;
  if (cuGraphCreate(&g, 0)) return 2;
  struct params e, pa = node(f, &one), pb = node(f, &two), pc = node(f, &five);
  memset(&e, 0, sizeof e);
  e.type = 5;
  if (cuGraphAddNode_v2(&empty, g, 0, 0, 0, &e) || cuGraphAddNode_v2(&a, g, &empty, 0, 1, &pa)) return 2;
  static const struct edge no[] = {{1, 0, 0}, {0, 0, 1}, {3, 0, 1}, {1, 1, 1}, {0, 1, 0}, {1, 0, 2}};
  size_t n = 0;
  for (int i = 0; i < 6; ++i) printf("edge %d %d %d: %d\n", no[i].from, no[i].to, no[i].type, cuGraphAddNode_v2(&bad, g, &a, &no[i], 1, &pb));
  const struct edge pdl = {1, 0, 1}, order = {2, 0, 1};
  printf("from an empty node: %d\n", cuGraphAddNode_v2(&bad, g, &empty, &pdl, 1, &pb));
  cuGraphGetNodes(g, 0, &n);
  printf("nodes: %zu\n", n);
  const int r = cuGraphAddNode_v2(&b, g, &a, &pdl, 1, &pb);
  printf("programmatic: %d\n", r);
  if (r) return 0;
  void* both[] = {b, empty};
  const struct edge mixed[] = {order, {0, 0, 0}};
  printf("launch order, and a plain one: %d\n", cuGraphAddNode_v2(&c, g, both, mixed, 2, &pc));
  void* from[2] = {0, 0};
  struct edge data[2];
  memset(data, 9, sizeof data);
  n = 2;
  printf("dependencies: %d", cuGraphNodeGetDependencies_v2(c, from, data, &n));
  for (size_t i = 0; i < 2; ++i) for (size_t j = 0; j < n; ++j) if (from[j] == both[i]) printf(" %s:%d,%d,%d", i ? "empty" : "b", data[j].from, data[j].to, data[j].type);
  printf("\n");
  /* A chain of six kernels, every edge a programmatic one, and then a kernel behind the last by one and behind the third by a plain edge. k never triggers, so its port opens when it ends, and
   * x*3+v does not commute: a node out of order changes every word. */
  static unsigned v[7] = {1, 2, 5, 11, 17, 23, 31}, want[N];
  void *g2, *at[7];
  int bads = cuGraphCreate(&g2, 0);
  for (int i = 0; i < 7; ++i) {
    struct params p = node(f, &v[i]);
    void* deps[] = {i ? at[i - 1] : 0, at[2]};
    const struct edge e2[] = {pdl, {0, 0, 0}};
    bads += cuGraphAddNode_v2(&at[i], g2, i ? deps : 0, i ? e2 : 0, i == 6 ? 2 : i > 0, &p) != 0;
  }
  printf("a chain of seven: %d refused\n", bads);
  const int i2 = cuGraphInstantiate_v2(&exec, g2, 0, 0, 0);
  for (int round = 0; round < 3; ++round) {
    int rc = cuMemsetD32_v2(mem, 7 + round, N);
    for (int i = 0; i < 7; ++i) { void* a2[] = {&mem, &v[i]}; rc += cuLaunchKernel(f, N / 256, 1, 1, 256, 1, 1, 0, 0, a2, 0) + cuCtxSynchronize(); }
    rc += cuMemcpyDtoH_v2(want, mem, sizeof want) + cuMemsetD32_v2(mem, 7 + round, N);
    const int l = i2 ? -1 : cuGraphLaunch(exec, 0), s = cuCtxSynchronize();
    rc += cuMemcpyDtoH_v2(out, mem, sizeof out);
    unsigned x = 7 + round, wrong = 0, other = 0;
    for (int i = 0; i < 7; ++i) x = x * 3 + v[i];
    for (int k = 0; k < N; ++k) wrong += out[k] != want[k], other += want[k] != x;
    printf("run %d: %d %d %d, %u words are not the launches', %u of the launches' wrong\n", round, rc, l, s, wrong, other);
  }
  return 0;
}
