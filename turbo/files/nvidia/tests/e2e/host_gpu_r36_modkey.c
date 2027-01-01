/* Round 36 part C7 (patch 0193, docs/modkey-r36.md): loads a module, runs its kernel, checks what it wrote and unloads it, again and again. Every module's kernel has the same name and
 * writes its own number, as the variants a compiler (XLA, a program with a runtime compiler) tries do.   host_gpu_r36_modkey <modules> [work] [keep]
 * work: the kernel's loop count; keep: 1 leaves the modules loaded. Exits 1 when an answer is wrong or a call fails. stderr: this process's resident memory before and after. */
#include <stdio.h>
#include <stdlib.h>
typedef unsigned long long u64;
int cuInit(unsigned); int cuDevicePrimaryCtxRetain(void**, int); int cuCtxSetCurrent(void*); int cuMemAlloc_v2(u64*, size_t); int cuModuleLoadData(void**, const void*); int cuModuleUnload(void*);
int cuModuleGetFunction(void**, void*, const char*); int cuMemcpyDtoH_v2(void*, u64, size_t);
int cuLaunchKernel(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
static const char kText[] = ".version 7.1\n.target sm_86\n.address_size 64\n.visible .entry k(.param .u64 p) {\n .reg .b32 %%r<8>; .reg .b64 %%d<4>; .reg .pred %%p<2>;\n"
  " ld.param.u64 %%d0, [p]; cvta.to.global.u64 %%d1, %%d0;\n mov.u32 %%r0, %%ctaid.x; mov.u32 %%r1, %%ntid.x; mov.u32 %%r2, %%tid.x; mad.lo.s32 %%r3, %%r0, %%r1, %%r2;\n"
  " mul.wide.u32 %%d2, %%r3, 4; add.s64 %%d3, %%d1, %%d2;\n mov.u32 %%r4, 0; mov.u32 %%r5, 0;\nlp: mad.lo.s32 %%r4, %%r4, 3, %%r5; add.s32 %%r5, %%r5, 1; setp.lt.u32 %%p1, %%r5, %d;\n"
  " @%%p1 bra lp;\n and.b32 %%r4, %%r4, 0; add.s32 %%r4, %%r4, %d; st.global.u32 [%%d3], %%r4; ret; }\n";
static long rss(void) { long a = 0, b = 0; FILE* f = fopen("/proc/self/statm", "r"); if (f) { if (fscanf(f, "%ld %ld", &a, &b) != 2) b = 0; fclose(f); } return b * 4; }
int main(int c, char** v) {
  const int n = c > 1 ? atoi(v[1]) : 40, work = c > 2 ? atoi(v[2]) : 100, keep = c > 3 && atoi(v[3]);
  enum { N = 1 << 18 };
  static unsigned out[N];
  void *ctx = 0, *m = 0, *f = 0;
  u64 d = 0;
  char text[2048];
  int wrong = 0, errors = 0;
  long first = 0;
  if (cuInit(0) || cuDevicePrimaryCtxRetain(&ctx, 0) || cuCtxSetCurrent(ctx) || cuMemAlloc_v2(&d, sizeof out)) return 2;
  for (int i = 1; i <= n; ++i) {
    void* args[] = {&d};
    snprintf(text, sizeof text, kText, work, i);
    const int r = cuModuleLoadData(&m, text) || cuModuleGetFunction(&f, m, "k") || cuLaunchKernel(f, N / 256, 1, 1, 256, 1, 1, 0, 0, args, 0) || cuMemcpyDtoH_v2(out, d, sizeof out);
    errors += r;
    if (!r && (out[0] != (unsigned)i || out[N - 1] != (unsigned)i)) {
      if (++wrong <= 3) printf("module %d wrote %u .. %u\n", i, out[0], out[N - 1]);
    }
    if (!keep) cuModuleUnload(m);
    if (i == 10) first = rss();
  }
  printf("modules %d wrong %d errors %d\n", n, wrong, errors);
  if (n > 10) fprintf(stderr, "rss_kib after 10: %ld, at the end: %ld, per module: %.1f\n", first, rss(), (double)(rss() - first) / (n - 10));
  return wrong || errors;
}
