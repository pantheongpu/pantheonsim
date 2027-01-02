/* A stand-in for the real driver (libcuda.so.1) for run_host_gpu_stub.sh: the host-GPU mode loads it through VGPU_HOST_GPU_LIBCUDA and starts it exactly as it
 * starts the real one, so the mode's start-up logic is tested on machines with no card. It reports the card the script says (STUB_SM, STUB_MP), backs the
 * reserved window without memory, sleeps STUB_INIT_MS in cuInit (the real driver's context creation takes about 150 ms), and refuses to load a module, so a
 * launch that reaches it falls back to the simulator and the program's output cannot change. Every call is appended to $STUB_LOG, one name per line. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <ctype.h>
#include <pthread.h>
#include <unistd.h>

typedef unsigned long long u64;
/* (round 34 part B, docs/coldlock-r34.md) while a PTX text is being "compiled" (the STUB_PTX_LOAD_MS sleep of cuModuleLoadData), every call another
 * thread makes is also logged as "during_ptx_load <name>": which card calls run beside a compile on patch 0075's worker.
 * STUB_PTX_HOLD=<n> (round 36 part K, patch 0160, docs/stubflake-r36.md): the n-th "compile" of the process (1 is the first) lasts until another thread's
 * cuLaunchKernel has been logged, not for a time. "ptx_hold" is logged once every later call of another thread counts as beside it (a program can wait for
 * that line), then "ptx_hold_end launch"; or "ptx_hold_end expired" after 30 s, when no launch comes: a launch that waits for the compile.
 * With STUB_PTX_RELEASE=<file> the compile lasts until that file exists ("ptx_hold_end file") and STUB_PTX_LOAD_MS more. */
static int g_ptx_busy;
static pthread_t g_ptx_thread;
static int g_ptx_count, g_ptx_hold, g_ptx_launched;
static void note(const char* name) {
  const char* f = getenv("STUB_LOG");
  if (!f) return;
  FILE* o = fopen(f, "a");
  if (!o) return;
  fprintf(o, "%s\n", name);
  if (__atomic_load_n(&g_ptx_busy, __ATOMIC_ACQUIRE) && !pthread_equal(pthread_self(), g_ptx_thread)) fprintf(o, "during_ptx_load %s\n", name);
  fclose(o);
}
static int env_int(const char* n, int d) { const char* v = getenv(n); return v && *v ? atoi(v) : d; }

int cuInit(unsigned flags) {
  (void)flags;
  note("cuInit");
  /* What the real driver would read from the environment at this point (docs/perf-design/12-host-gpu-turbo.md section 17): written beside the call log, one line a call. */
  if (getenv("STUB_LOG")) {
    char path[4096];
    snprintf(path, sizeof path, "%s.env", getenv("STUB_LOG"));
    FILE* o = fopen(path, "a");
    if (o) {
      const char* a = getenv("CUDA_DEVICE_MAX_CONNECTIONS");
      const char* b = getenv("CUDA_CACHE_PATH");
      fprintf(o, "connections=%s cache=%s\n", a ? a : "(unset)", b ? b : "(unset)");
      fclose(o);
    }
  }
  const int ms = env_int("STUB_INIT_MS", 0);
  if (ms > 0) { struct timespec t = {ms / 1000, (long)(ms % 1000) * 1000000L}; nanosleep(&t, 0); }
  return env_int("STUB_FAIL_INIT", 0) ? 100 : 0;
}
/* Several cards (run_host_gpu_multi_stub.sh): STUB_DEVICES machine cards (default 1), each its own context. The stand-in reads CUDA_VISIBLE_DEVICES as the real
 * driver does at cuInit (a list of decimal numbers, which ends at the first entry that is not a card of the machine or repeats one), and numbers the cards it shows
 * by their place in it. STUB_SM_<n> gives machine card n another architecture than STUB_SM. Every context call that tells the test which card was used is logged on a
 * line of its own ("ctx_retain n", "reserve 0x.. on n", "launch on n": n is the machine's card, not the driver's number). */
static int g_vis[64], g_nvis = -1;
/* Once per process, whichever thread asks first (pthread_once): the real driver's device calls are thread-safe, and with round 26 patch 0061 several
   devices' start threads ask at the same time; a thread that came in while another was filling the list saw no card. */
static void vis_fill(void);
static pthread_once_t g_vis_once = PTHREAD_ONCE_INIT;
static void vis_init(void) { pthread_once(&g_vis_once, vis_fill); }
static void vis_fill(void) {
  const int machine = env_int("STUB_DEVICES", 1);
  const char* c = getenv("CUDA_VISIBLE_DEVICES");
  g_nvis = 0;
  if (!c) { for (int i = 0; i < machine && i < 64; ++i) g_vis[g_nvis++] = i; return; }
  const char* p = c;
  while (*p) {
    char* e; long v = strtol(p, &e, 10);
    if (e == p || (*e && *e != ',') || v < 0 || v >= machine) break;
    int dup = 0; for (int k = 0; k < g_nvis; ++k) dup |= g_vis[k] == v;
    if (dup || g_nvis == 64) break;
    g_vis[g_nvis++] = (int)v;
    p = *e ? e + 1 : e;
  }
}
/* The machine card of the calling thread's current context: per thread, as the real driver's cuCtxSetCurrent is (round 26 patch 0061: the card
   libraries' start and warm threads set their own context while another device's runtime reserves its window on its own thread). */
static __thread int g_cur = -1;
static int ctx_card(void* c) { return (int)(((unsigned long)c - 0x1000) / 0x10); }
int cuDeviceGetCount(int* n) { note("cuDeviceGetCount"); vis_init(); *n = g_nvis; return 0; }
int cuDeviceGet(int* d, int i) { note("cuDeviceGet"); vis_init(); if (i < 0 || i >= g_nvis) return 101; *d = g_vis[i]; return 0; }
/* The card's launch limits (turbo mode's fit check): an sm_86 card's by default (RTX 3060: 1024 threads a block, dimensions 1024 x 1024 x 64, a grid of
 * 2^31-1 x 65535 x 65535, 99 KiB of shared memory a block with the opt-in, 65536 registers a block), each overridable to put a launch outside the card. */
int cuDeviceGetAttribute(int* v, int attr, int d) {
  char sm_name[16];
  snprintf(sm_name, sizeof sm_name, "STUB_SM_%d", d);
  const int sm = env_int(sm_name, env_int("STUB_SM", 86));
  switch (attr) {
    case 1: *v = env_int("STUB_MAX_THREADS", 1024); break;
    case 2: *v = env_int("STUB_MAX_BLOCK_X", 1024); break;
    case 3: *v = 1024; break;
    case 4: *v = 64; break;
    case 5: *v = env_int("STUB_MAX_GRID_X", 2147483647); break;
    case 6: *v = 65535; break;
    case 7: *v = 65535; break;
    case 12: *v = env_int("STUB_REGS_PER_BLOCK", 65536); break;
    case 16: *v = env_int("STUB_MP", 28); break;
    case 75: *v = sm / 10; break;
    case 76: *v = sm % 10; break;
    case 95: *v = env_int("STUB_COOP", 1); break;
    case 97: *v = env_int("STUB_SHARED_OPTIN", 101376); break;
    default: *v = 0;
  }
  return 0;
}
/* A function's attributes: its registers, static shared memory and the most threads it can run (cuFuncGetAttribute 4, 1, 0). */
int cuFuncGetAttribute(int* v, int attr, void* f) {
  (void)f;
  note("cuFuncGetAttribute");
  *v = attr == 0 ? env_int("STUB_FUNC_MAX_THREADS", 1024) : attr == 1 ? env_int("STUB_FUNC_SHARED", 0) : attr == 4 ? env_int("STUB_FUNC_REGS", 32) : 0;
  return 0;
}
int cuDevicePrimaryCtxRetain(void** c, int d) {
  char l[48];
  note("cuDevicePrimaryCtxRetain");
  snprintf(l, sizeof l, "ctx_retain %d", d);
  note(l);
  if (env_int("STUB_CTX_FAIL", 0)) return env_int("STUB_CTX_FAIL", 0);
  *c = (void*)(0x1000ul + 0x10ul * (unsigned long)d);
  return 0;
}
int cuCtxSetCurrent(void* c) { g_cur = c ? ctx_card(c) : -1; return 0; }
/* STUB_SYNC_MS: the wait for the kernel takes this long (a kernel that does not come back, for the mode's VGPU_HOST_GPU_TIMEOUT). */
/* STUB_SYNC_FAIL=<error> (round 28 part O): a wait that follows a launch fails with this error (a queued kernel that asserted, 710, or trapped, 719: the real
 * driver reports it at the synchronisation, not at the launch); every later wait fails too (the context is gone). */
static int g_pending_launches, g_sync_failed;
int cuCtxSynchronize(void) {
  { char l[48]; snprintf(l, sizeof l, "sync on %d", g_cur); note(l); }
  if (env_int("STUB_SYNC_FAIL", 0) && (g_pending_launches || g_sync_failed)) { g_pending_launches = 0; g_sync_failed = 1; return env_int("STUB_SYNC_FAIL", 0); }
  g_pending_launches = 0;
  const int ms = env_int("STUB_SYNC_MS", 0);
  if (ms > 0) { struct timespec t = {ms / 1000, (long)(ms % 1000) * 1000000L}; nanosleep(&t, 0); }
  return 0;
}
#ifdef STUB_UNMAP
static u64 handle_new(size_t size, int host);   /* (round 37 part F, patch 0200) */
#endif
static struct { u64 lo, size; int card; } g_res[64];   /* (round 28 part Z, patch 0082) the windows reserved at an address asked for, and on which card */
static int g_nres;
/* (Round 33 part I, patch 0127) the reservations made with no address asked for (the mode's scratch: patch 0127's peer check blocks), and on which card. */
static struct { u64 lo, size; int card; } g_sres[64];
static int g_nsres;
static int sres_card(u64 a) {
  for (int i = 0; i < g_nsres; ++i)
    if (a >= g_sres[i].lo && a < g_sres[i].lo + g_sres[i].size) return g_sres[i].card;
  return -2;
}
int cuMemAddressReserve(u64* p, size_t size, size_t align, u64 addr, u64 flags) {
  char l[64];
  (void)size; (void)align; (void)flags;
  note("cuMemAddressReserve");
  snprintf(l, sizeof l, "reserve 0x%llx on %d", addr, g_cur);
  note(l);
  /* (patch 0076: a reservation with no address asked for gets one of the stand-in's own, as the real driver gives one: the mode's scratch buffers) */
  static u64 g_next_free = 0x7e0000000000ull;
  /* (round 33 part I: the tables and the free address under a lock: several devices' start threads reserve at once, and an entry lost to the race made
   * a later card copy "peer copy wrong card" now and then) */
  static pthread_mutex_t res_mu = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_lock(&res_mu);
  if (!addr) {
    addr = g_next_free; g_next_free += (size + 0xffffffull) & ~0xffffffull;
    if (g_nsres < 64) { g_sres[g_nsres].lo = addr; g_sres[g_nsres].size = size; g_sres[g_nsres].card = g_cur; ++g_nsres; }   /* (round 33 part I: scratch blocks' card) */
  }
  else if (g_nres < 64) { g_res[g_nres].lo = addr; g_res[g_nres].size = size; g_res[g_nres].card = g_cur; ++g_nres; }   /* (round 28 part Z: which card holds a window) */
  pthread_mutex_unlock(&res_mu);
  *p = addr;
  return 0;
}
int cuMemCreate(u64* h, size_t size, const void* prop, u64 flags) {
  char l[64];
  (void)size; (void)flags;
  snprintf(l, sizeof l, "mem_create on %d for %d", g_cur, ((const int*)prop)[3]);   /* CUmemAllocationProp.location.id */
  note(l);
  *h = 1;
#ifdef STUB_UNMAP
  const int host = ((const int*)prop)[2] == 2;   /* (round 38 part B: location.type) */
  *h = handle_new(size, host);
  if (!*h) return 2;
  if (host) note("mem_create in host memory");
#endif
  return 0;
}
/* STUB_KEEP_MEMORY=1: the card has memory. Every mapped range is backed (zeros, as the mode fills a new mapping), copies to the card are kept and copies
 * from it give them back. With STUB_CARD_OK=1 this is a card whose kernels compute nothing: after a launch "on the card" the program reads exactly what
 * was pushed for it, which is how run_host_gpu_stub.sh sees WHICH bytes the mode pushed for a launch it moved from the simulator. */
/* The map and pin tables are changed by several devices' threads at once (round 26 patch 0061); one lock, as the real driver's calls are thread-safe. */
static pthread_mutex_t g_tab_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { u64 lo, size; unsigned char* bytes; } g_maps[1024];   /* (round 38 part A, patch 0217: 64 before; more made cuMemUnmap lose the bytes above) */
static int g_nmaps;
static unsigned char* backing_locked(u64 p, size_t n) {
  for (int i = 0; i < g_nmaps; ++i)
    if (p >= g_maps[i].lo && p + n <= g_maps[i].lo + g_maps[i].size) return g_maps[i].bytes + (p - g_maps[i].lo);
  return 0;
}
#ifdef STUB_UNMAP
static int stub_covered(u64 p, size_t n);
#endif
static unsigned char* backing(u64 p, size_t n) {
  pthread_mutex_lock(&g_tab_mu); unsigned char* b = backing_locked(p, n); pthread_mutex_unlock(&g_tab_mu);
#ifdef STUB_UNMAP
  if (!b && n) {   /* (round 38 part A, patch 0217: a real card faults where no mapping is; "split": all of it is mapped and the stand-in cannot copy it) */
    char l[96];
    snprintf(l, sizeof l, "access of %s mapping 0x%llx %llu", stub_covered(p, n) ? "a split" : "no", p, (u64)n);
    note(l);
  }
#endif
  return b;
}
static int mem_map_locked(u64 p, size_t size) {
  if (env_int("STUB_KEEP_MEMORY", 0)) {
    if (g_nmaps == 1024) return 2;
    /* (the mode grows its mapping upwards, one range after another: a copy never spans two unless they are joined, so adjacent ranges are) */
    if (g_nmaps && g_maps[g_nmaps - 1].lo + g_maps[g_nmaps - 1].size == p) {
      unsigned char* b = realloc(g_maps[g_nmaps - 1].bytes, g_maps[g_nmaps - 1].size + size);
      if (!b) return 2;
      memset(b + g_maps[g_nmaps - 1].size, 0, size);
      g_maps[g_nmaps - 1].bytes = b;
      g_maps[g_nmaps - 1].size += size;
    } else {
      g_maps[g_nmaps].lo = p;
      g_maps[g_nmaps].size = size;
      g_maps[g_nmaps].bytes = calloc(1, size);
      if (!g_maps[g_nmaps].bytes) return 2;
      ++g_nmaps;
    }
  }
  return 0;
}
#ifdef STUB_UNMAP
/* Round 36 part B7 (patch 0194, run_host_gpu_vmm_stub.sh step 7): a card whose memory runs out and comes back. Only when built with -DSTUB_UNMAP. A mapping can only be
 * unmapped whole, as on the real driver; cuMemGetInfo takes what is created from STUB_TOTAL_MIB; the unmapped bytes are gone (a mapping made there again is zeros).
 * (round 37 part F, patch 0200) A handle can be mapped at many addresses: only its first mapping has bytes here, unmapping one of several is logged "cuMemUnmap shared", and a part of it cannot be mapped.
 * STUB_HOLES=1: a launch while an address between the window's first and the highest mapping has no mapping is logged "hole in the window". */
static struct { u64 lo, size, h; } g_pieces[2048];
static struct { size_t size; int maps, shared, host; unsigned char* bytes; } g_handles[4096];   /* (round 38 part B, patch 0218) host: CU_MEM_LOCATION_TYPE_HOST; bytes: what a mapping taken away held, there again in the handle's next one */
static int g_nhandles;
static int g_npieces;
static size_t g_mapped, g_most;
static u64 handle_new(size_t size, int host) {
  u64 h = 0;
  pthread_mutex_lock(&g_tab_mu);
  if (g_nhandles + 1 < 4096) {
    g_handles[h = ++g_nhandles].size = size;
    g_handles[h].host = host;
    if (!host) g_mapped += size;
    if (g_mapped > g_most) { char l[64]; g_most = g_mapped; snprintf(l, sizeof l, "most mapped %llu MiB", (u64)(g_most >> 20)); note(l); }
  }
  pthread_mutex_unlock(&g_tab_mu);
  return h;
}
static int by_lo(const void* a, const void* b) { const u64 x = *(const u64*)a, y = *(const u64*)b; return x < y ? -1 : x > y; }
static void look_for_holes(void) {
  static u64 v[2048][2];
  if (!g_nres) return;
  pthread_mutex_lock(&g_tab_mu);
  const int n = g_npieces;
  for (int i = 0; i < n; ++i) { v[i][0] = g_pieces[i].lo; v[i][1] = g_pieces[i].lo + g_pieces[i].size; }
  qsort(v, n, sizeof v[0], by_lo);
  u64 at = g_res[0].lo;
  int hole = 0;
  for (int i = 0; i < n; ++i) { if (v[i][0] < g_res[0].lo || v[i][0] >= g_res[0].lo + g_res[0].size) continue; hole |= v[i][0] != at; at = v[i][1]; }
  pthread_mutex_unlock(&g_tab_mu);
  if (hole) note("hole in the window");
}
static int stub_covered(u64 p, size_t n) {   /* whether mappings cover [p, p + n), each step from the one that holds `p` */
  const u64 end = p + n;
  pthread_mutex_lock(&g_tab_mu);
  for (int i = 0; i < g_npieces && p < end;)
    if (p >= g_pieces[i].lo && p < g_pieces[i].lo + g_pieces[i].size) p = g_pieces[i].lo + g_pieces[i].size, i = 0; else ++i;
  pthread_mutex_unlock(&g_tab_mu);
  return p >= end;
}
static int stub_map(u64 p, size_t size, u64 h) {
  if (g_npieces == 2048 || !h || h > (u64)g_nhandles) return 2;
  if (size != g_handles[h].size) { note("map of a part of a handle"); return 801; }   /* (as driver 620.70.10 on an A10G) */
  for (int i = 0; i < g_npieces; ++i)
    if (p < g_pieces[i].lo + g_pieces[i].size && g_pieces[i].lo < p + size) { note("map over a mapping"); return 208; }
  for (int i = 0; i + 1 < g_nmaps; ++i)   /* (the range it goes on from is made the last one, which mem_map_locked joins with) */
    if (g_maps[i].lo + g_maps[i].size == p) { const __typeof__(g_maps[0]) t = g_maps[i]; g_maps[i] = g_maps[g_nmaps - 1]; g_maps[g_nmaps - 1] = t; break; }
  if (g_handles[h].maps) g_handles[h].shared = 1;
  const int r = g_handles[h].shared ? 0 : mem_map_locked(p, size);
  if (r) return r;
  if (!g_handles[h].shared) {   /* (round 38 part B) the handle's bytes; and one range with the one that goes on from it, as a copy may span both */
    unsigned char* const at = backing_locked(p, size);
    if (at && g_handles[h].bytes) memcpy(at, g_handles[h].bytes, size);
    free(g_handles[h].bytes);
    g_handles[h].bytes = 0;
    int k = -1, next = -1;
    for (int i = 0; i < g_nmaps; ++i) {
      if (p >= g_maps[i].lo && p < g_maps[i].lo + g_maps[i].size) k = i;
      if (g_maps[i].lo == p + size) next = i;
    }
    unsigned char* const b = k >= 0 && next >= 0 && k != next ? realloc(g_maps[k].bytes, g_maps[k].size + g_maps[next].size) : 0;
    if (b) {
      memcpy(b + g_maps[k].size, g_maps[next].bytes, g_maps[next].size);
      g_maps[k].bytes = b;
      g_maps[k].size += g_maps[next].size;
      free(g_maps[next].bytes);
      g_maps[next] = g_maps[--g_nmaps];
    }
  }
  ++g_handles[h].maps;
  g_pieces[g_npieces].lo = p; g_pieces[g_npieces].h = h; g_pieces[g_npieces++].size = size;
  return 0;
}
int cuMemUnmap(u64 p, size_t size) {
  int at = -1;
  pthread_mutex_lock(&g_tab_mu);
  for (int i = 0; i < g_npieces; ++i) if (g_pieces[i].lo == p && g_pieces[i].size == size) at = i;
  if (at < 0 || g_pending_launches) { pthread_mutex_unlock(&g_tab_mu); note(at < 0 ? "unmap of no mapping" : "unmap under a launch"); return 1; }
  const u64 h = g_pieces[at].h;
  --g_handles[h].maps;
  g_pieces[at] = g_pieces[--g_npieces];
  if (!g_handles[h].shared) {   /* (round 38 part B) */
    const unsigned char* const held = backing_locked(p, size);
    if (held && (g_handles[h].bytes = malloc(size))) memcpy(g_handles[h].bytes, held, size);
  }
  for (int i = 0; i < g_nmaps; ++i) {
    const u64 lo = g_maps[i].lo, hi = lo + g_maps[i].size;
    unsigned char* const b = g_maps[i].bytes;
    if (p < lo || p + size > hi) continue;
    g_maps[i].size = p - lo;
    if (hi > p + size && g_nmaps < 1024) {   /* what lies above it is a range of its own */
      g_maps[g_nmaps].lo = p + size; g_maps[g_nmaps].size = hi - (p + size); g_maps[g_nmaps].bytes = malloc(hi - (p + size));
      memcpy(g_maps[g_nmaps].bytes, b + (p + size - lo), hi - (p + size)); ++g_nmaps;
    }
    if (!g_maps[i].size) { free(b); g_maps[i] = g_maps[--g_nmaps]; }
    break;
  }
  pthread_mutex_unlock(&g_tab_mu);
  note(g_handles[h].shared ? "cuMemUnmap shared" : "cuMemUnmap");
  return 0;
}
/* (round 38 part B) every kernel here has one parameter, a pointer */
int cuFuncGetParamInfo(void* f, size_t i, size_t* off, size_t* size) {
  (void)f;
  if (i) return 1;
  *off = 0; *size = 8;
  return 0;
}
int cuMemRelease(u64 h) {
  pthread_mutex_lock(&g_tab_mu);
  if (h && h <= (u64)g_nhandles) { if (!g_handles[h].host) g_mapped -= g_handles[h].size; g_handles[h].size = 0; free(g_handles[h].bytes); g_handles[h].bytes = 0; }
  pthread_mutex_unlock(&g_tab_mu);
  note("cuMemRelease");
  return 0;
}
#endif
int cuMemMap(u64 p, size_t size, size_t off, u64 h, u64 flags) {
  (void)off; (void)h; (void)flags;
#ifdef STUB_UNMAP
  pthread_mutex_lock(&g_tab_mu); const int u = stub_map(p, size, h); pthread_mutex_unlock(&g_tab_mu); return u;
#endif
  pthread_mutex_lock(&g_tab_mu); const int r = mem_map_locked(p, size); pthread_mutex_unlock(&g_tab_mu); return r;
}
/* Round 29 part G (patch 0111, run_host_gpu_multi_stub.sh step 17): a grant of a window's range to another card than the one that reserved the window is
 * logged "peer grant <window's card> to <card>"; STUB_PEER_GRANT_FAIL=<error> refuses it. cuDeviceCanAccessPeer: STUB_P2P=1 gives every pair of two cards a
 * peer path (default: none, as the L4s of g6.12xlarge and two RTX 3060s answer). */
static int res_card(u64 a);
struct stub_access_desc { int type; int id; int flags; };
int cuMemSetAccess(u64 p, size_t size, const void* d, size_t n) {
  const struct stub_access_desc* ad = (const struct stub_access_desc*)d;
  const int sowner = sres_card(p), owner = sowner >= 0 ? sowner : res_card(p);
  (void)size;
  for (size_t i = 0; i < n; ++i)
    if (owner >= 0 && ad[i].id != owner) {
      char l[64];
      snprintf(l, sizeof l, sowner >= 0 ? "peer grant scratch %d to %d" : "peer grant %d to %d", owner, ad[i].id);   /* (patch 0127's check blocks: "scratch") */
      note(l);
      if (env_int("STUB_PEER_GRANT_FAIL", 0)) return env_int("STUB_PEER_GRANT_FAIL", 0);
    }
  return 0;
}
int cuDeviceCanAccessPeer(int* can, int a, int b) { note("cuDeviceCanAccessPeer"); *can = a != b && env_int("STUB_P2P", 0) ? 1 : 0; return 0; }
/* (Round 28 part Q, patch 0073.) The card's own allocations, which the card libraries' callers make for workspaces (patch 0061's and 0073's loaders ask
 * for these two): addresses of a range of their own, far from the reserved window, backed like a mapping under STUB_KEEP_MEMORY=1. Only when built with
 * -DSTUB_CARD_ALLOC (run_host_gpu_r28_libs2_stub.sh): the other tests' stand-in driver is as it was, without them. */
#ifdef STUB_CARD_ALLOC
static u64 g_alloc_next = 0x400000000000ull;
int cuMemAlloc_v2(u64* p, size_t n) {
  note("cuMemAlloc");
  n = (n + 0xfffff) & ~(size_t)0xfffff;
  pthread_mutex_lock(&g_tab_mu);
  *p = g_alloc_next;
  const int r = mem_map_locked(*p, n);
  g_alloc_next += n + 0x100000;   /* (a gap: two allocations are never joined into one mapping) */
  pthread_mutex_unlock(&g_tab_mu);
  return r;
}
int cuMemFree_v2(u64 p) { (void)p; note("cuMemFree"); return 0; }
#endif
int cuMemsetD8_v2(u64 p, unsigned char v, size_t n) { unsigned char* b = backing(p, n); if (b) memset(b, v, n); return 0; }
int cuMemcpyHtoD_v2(u64 d, const void* s, size_t n) { unsigned char* b = backing(d, n); note("cuMemcpyHtoD"); if (b) memcpy(b, s, n); return 0; }
/* Round 29 part C (patch 0093, run_host_gpu_stub.sh step 93): the copy queued on a stream; the stand-in does it at once. STUB_HTOD_ASYNC_FAIL=1: it fails (999). */
int cuMemcpyHtoDAsync_v2(u64 d, const void* s, size_t n, void* st) {
  (void)st;
  note("cuMemcpyHtoDAsync");
  if (env_int("STUB_HTOD_ASYNC_FAIL", 0)) return 999;
  unsigned char* b = backing(d, n);
  if (b) memcpy(b, s, n);
  return 0;
}
/* Round 34 part U (patch 0141, run_host_gpu_stub.sh step 141): pinned host memory, events and the queued copy back, for the push pipe (round 23) and
 * VGPU_HOST_GPU_PULLPIPE. Only with STUB_PINNED=1: without it cuMemHostAlloc fails, so the mode copies without staging, as it did against this stand-in
 * before (the other steps' call counts are unchanged). The stand-in does each copy at once; STUB_DTOH_ASYNC_FAIL=1: the queued copy back fails (999). */
int cuMemHostAlloc(void** p, size_t n, unsigned flags) { (void)flags; if (!env_int("STUB_PINNED", 0)) return 2; *p = malloc(n); return *p ? 0 : 2; }
int cuMemFreeHost(void* p) { free(p); return 0; }
int cuEventCreate(void** e, unsigned flags) { static int ev; (void)flags; *e = &ev; return 0; }
int cuEventRecord(void* e, void* st) { (void)e; (void)st; return 0; }
int cuEventSynchronize(void* e) { (void)e; return 0; }
int cuMemcpyDtoHAsync_v2(void* d, u64 s, size_t n, void* st) {
  (void)st;
  note("cuMemcpyDtoHAsync");
  if (env_int("STUB_DTOH_ASYNC_FAIL", 0)) return 999;
  unsigned char* b = backing(s, n);
  if (b) memcpy(d, b, n);
  return 0;
}
/* STUB_DTOH_FAIL_AFTER=<n>: the card answers n reads of its memory and fails every later one (999), as a card that died holding data. */
int cuMemcpyDtoH_v2(void* d, u64 s, size_t n) {
  static int calls;
  const int after = env_int("STUB_DTOH_FAIL_AFTER", -1);
  if (after >= 0 && __sync_fetch_and_add(&calls, 1) >= after) return 999;
  unsigned char* b = backing(s, n);
  if (b) memcpy(d, b, n);
  return 0;
}
/* STUB_USED_MIB (round 38 part J, patch 0227): another process holds this much of it. STUB_CTX_FAIL=<error>: no context can be made (2: no memory left, 46: exclusive mode). */
/* STUB_TOTAL_MIB: the card has this much memory (all of it free), for a window of the simulator's memory the card cannot hold. */
int cuMemGetInfo_v2(size_t* f, size_t* t) {
  const int mib = env_int("STUB_TOTAL_MIB", 0);
  *f = *t = mib ? (size_t)mib << 20 : 1ull << 40;
#ifdef STUB_UNMAP
  *f = *t > g_mapped ? *t - g_mapped : 0;
#endif
  { const size_t used = (size_t)env_int("STUB_USED_MIB", 0) << 20; *f = *f > used ? *f - used : 0; }
  return 0;
}
/* STUB_CARD_OK=1: the module loads and a launch succeeds without doing anything (the card's memory is whatever the stub's copies left: nothing). For a run that only
 * needs the mode to believe a launch ran on the card, such as VGPU_HOST_GPU_VERIFY=1, whose result is the simulator's whatever the card did. Never for a run whose
 * output matters in the plain mode: the offloaded launches would not have run at all. */
/* The image the mode loads (Round sp66): the stand-in reads its symbols and relocations, logs "relocs_to_variables <n>" -- the relocations whose symbol lies
 * in a section of variables (.nv.global, .nv.global.init, .nv.constant3), which the mode applies itself, with the simulator's addresses, and takes out -- and
 * answers cuModuleGetGlobal from the symbol table: a variable of section s at offset v is at 0x7f0000000000 + (s << 24) + v. */
static const unsigned char* g_img;
static u64 rd(const unsigned char* p, int n) { u64 v = 0; memcpy(&v, p, n); return v; }
static const char* sec_name(const unsigned char* img, u64 i) {
  const u64 shoff = rd(img + 0x28, 8), es = rd(img + 0x3a, 2), str = rd(img + 0x3e, 2);
  return (const char*)img + rd(img + shoff + str * es + 24, 8) + rd(img + shoff + i * es, 4);
}
static int var_section(const char* n) { return !strcmp(n, ".nv.global") || !strcmp(n, ".nv.global.init") || !strcmp(n, ".nv.constant3"); }
static void count_relocs(const unsigned char* img) {
  const u64 shoff = rd(img + 0x28, 8), es = rd(img + 0x3a, 2), num = rd(img + 0x3c, 2);
  unsigned long n = 0;
  for (u64 i = 0; i < num; ++i) {
    const unsigned char* h = img + shoff + i * es;
    const u64 type = rd(h + 4, 4), off = rd(h + 24, 8), size = rd(h + 32, 8), link = rd(h + 40, 4);
    if (type != 9 && type != 4) continue;
    const u64 ee = type == 4 ? 24 : 16;
    const unsigned char* sh = img + shoff + link * es;
    const u64 symoff = rd(sh + 24, 8), syment = rd(sh + 56, 8);
    for (u64 o = off; o + ee <= off + size; o += ee) {
      const u64 sym = rd(img + o + 8, 8) >> 32, shndx = rd(img + symoff + sym * syment + 6, 2);
      if (shndx && shndx < num && var_section(sec_name(img, shndx))) ++n;
    }
  }
  char line[64];
  snprintf(line, sizeof line, "relocs_to_variables %lu", n);
  note(line);
}
/* Round 27 (patch 0065): the driver's version (STUB_DRIVER_VERSION; unset: the call fails, as with no version, and the mode lowers no .version).
 * STUB_PTX_ISA=<X*10+Y>: PTX whose .version is newer is refused with 222 (CUDA_ERROR_UNSUPPORTED_PTX_VERSION). */
int cuDriverGetVersion(int* v) {
  note("cuDriverGetVersion");
  const int d = env_int("STUB_DRIVER_VERSION", 0);
  if (!d) return 1;
  *v = d;
  return 0;
}
static int stub_ptx_isa(const char* t) {
  const char* v = strstr(t, ".version");
  if (!v) return 0;
  v += 8;
  while (*v == ' ') ++v;
  int a = 0, b = 0;
  while (*v >= '0' && *v <= '9') a = a * 10 + (*v++ - '0');
  if (*v++ != '.') return 0;
  while (*v >= '0' && *v <= '9') b = b * 10 + (*v++ - '0');
  return a * 10 + b;
}
/* (round 28 part S) the last ".entry" of a text: the same as the first when the text holds one kernel (STUB_PTX_ONE_FAILS: such a text does not load). */
static const char* strrstr_entry(const char* t) {
  const char* last = 0;
  for (const char* e = t; (e = strstr(e, ".entry")) != 0; e += 6) last = e;
  return last;
}
int cuModuleLoadData(void** m, const void* image) {
  { char l[48]; snprintf(l, sizeof l, "module_load on %d", g_cur); note(l); }
  note("cuModuleLoadData");
  if (getenv("STUB_CTYPE")) { volatile int sp = isspace(*(const unsigned char*)image); (void)sp; }   /* (round 28 part AB) the real PTX compiler reads the C library's character tables on the calling thread */
  g_img = (const unsigned char*)image;
  if (memcmp(g_img, "\x7f" "ELF", 4) != 0) {   /* PTX text: the driver compiles it (turbo mode gives the card PTX when no cubin of its own runs) */
    note("image ptx");
    {   /* (round 27) the PTX version the driver is given, and a driver older than it */
      const int isa = stub_ptx_isa((const char*)image), max = env_int("STUB_PTX_ISA", 0);
      char line[48];
      snprintf(line, sizeof line, "ptx_version %d.%d", isa / 10, isa % 10);
      note(line);
      if (max && isa > max) { g_img = 0; return 222; }
    }
    {   /* the target line the driver is given: a retargeted module says sm_86 on an sm_86 card */
      const char* t = strstr((const char*)image, ".target");
      char line[48] = "ptx_target ?";
      if (t) { int i = 0; const char* e = t + 7; while (*e == ' ') ++e; while (e[i] && e[i] != '\n' && e[i] != ',' && i < 20) ++i; snprintf(line, sizeof line, "ptx_target %.*s", i, e); }
      note(line);
    }
    {   /* (round 28 part S) how many kernels the text holds, and the driver's compile time: STUB_PTX_LOAD_MS a module */
      int n = 0;
      for (const char* e = (const char*)image; (e = strstr(e, ".entry")) != 0; e += 6) ++n;
      char line[48];
      snprintf(line, sizeof line, "ptx_entries %d", n);
      note(line);
      const int ms = env_int("STUB_PTX_LOAD_MS", 0), hold = env_int("STUB_PTX_HOLD", 0);
      if (__atomic_add_fetch(&g_ptx_count, 1, __ATOMIC_ACQ_REL) == hold) {
        g_ptx_thread = pthread_self();
        __atomic_store_n(&g_ptx_busy, 1, __ATOMIC_RELEASE);
        __atomic_store_n(&g_ptx_hold, 1, __ATOMIC_RELEASE);
        note("ptx_hold");
        const struct timespec t = {0, 1000000L};
        int left = 30000;
        const char* file = getenv("STUB_PTX_RELEASE");
        while (!(file ? access(file, F_OK) == 0 : __atomic_load_n(&g_ptx_launched, __ATOMIC_ACQUIRE)) && --left > 0) nanosleep(&t, 0);
        __atomic_store_n(&g_ptx_hold, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&g_ptx_busy, 0, __ATOMIC_RELEASE);
        note(left <= 0 ? "ptx_hold_end expired" : file ? "ptx_hold_end file" : "ptx_hold_end launch");
        const struct timespec more = {ms / 1000, (long)(ms % 1000) * 1000000L};
        if (file) nanosleep(&more, 0);
      } else if (ms > 0) {
        g_ptx_thread = pthread_self();
        __atomic_store_n(&g_ptx_busy, 1, __ATOMIC_RELEASE);
        struct timespec t = {ms / 1000, (long)(ms % 1000) * 1000000L};
        nanosleep(&t, 0);
        __atomic_store_n(&g_ptx_busy, 0, __ATOMIC_RELEASE);
      }
      note("ptx_loaded");
    }
    g_img = 0;
    if (env_int("STUB_CARD_OK", 0) && !(env_int("STUB_PTX_ONE_FAILS", 0) && strstr((const char*)image, ".entry") == strrstr_entry((const char*)image))) { *m = (void*)0x2000; return 0; }
    return 1;
  }
  {   /* the architecture of the cubin: e_flags' second byte from ELF ABI version 8 (CUDA 13), its low byte before */
    const unsigned eflags = (unsigned)rd(g_img + 0x30, 4);
    char line[48];
    snprintf(line, sizeof line, "image elf sm_%u", g_img[7] == 0x33 ? eflags & 0xff : (eflags >> 8) & 0xff);
    note(line);
  }
  count_relocs(g_img);
  if (env_int("STUB_CARD_OK", 0)) { *m = (void*)0x2000; return 0; }
  return 1;
}
int cuModuleGetGlobal_v2(u64* dptr, size_t* bytes, void* m, const char* name) {
  (void)m;
  note("cuModuleGetGlobal");
  if (!g_img) return 400;
  const u64 shoff = rd(g_img + 0x28, 8), es = rd(g_img + 0x3a, 2), num = rd(g_img + 0x3c, 2);
  for (u64 i = 0; i < num; ++i) {
    const unsigned char* h = g_img + shoff + i * es;
    if (rd(h + 4, 4) != 2) continue;   /* SHT_SYMTAB */
    const u64 off = rd(h + 24, 8), size = rd(h + 32, 8), ent = rd(h + 56, 8), str = rd(g_img + shoff + rd(h + 40, 4) * es + 24, 8);
    for (u64 o = off; ent && o + ent <= off + size; o += ent) {
      const u64 shndx = rd(g_img + o + 6, 2);
      if (!shndx || shndx >= num || strcmp((const char*)g_img + str + rd(g_img + o, 4), name)) continue;
      *dptr = 0x7f0000000000ull + (shndx << 24) + rd(g_img + o + 8, 8);
      if (bytes) *bytes = rd(g_img + o + 16, 8);
      return 0;
    }
  }
  return 500;   /* CUDA_ERROR_NOT_FOUND */
}
int cuMemcpyDtoD_v2(u64 d, u64 s, size_t n) {
  unsigned char* b = backing(d, n);
  unsigned char* a = backing(s, n);
  note("cuMemcpyDtoD");
  if (a && b) memmove(b, a, n);
  return 0;
}
/* Round 28 part Z (patch 0082, run_host_gpu_multi_stub.sh step 16): a copy between two cards. Logged "peer copy <source card> to <destination card> <bytes>";
 * each address must be in a window its own context's card reserved ("peer copy wrong card" and error 1 otherwise, as the real driver refuses a copy
 * issued with another card's context: va_probe step 5d). With STUB_KEEP_MEMORY=1 the bytes move from one card's memory to the other's.
 * STUB_PEER_FAIL=<error>: the copy is refused and nothing moves. */
static int res_card(u64 a) {
  for (int i = 0; i < g_nres; ++i)
    if (a >= g_res[i].lo && a < g_res[i].lo + g_res[i].size) return g_res[i].card;
  return -2;
}
int cuMemcpyPeer(u64 d, void* dctx, u64 s, void* sctx, size_t n) {
  char l[96];
  const int sc = sctx ? ctx_card(sctx) : -1, dc = dctx ? ctx_card(dctx) : -1;
  snprintf(l, sizeof l, "peer copy %d to %d %zu", sc, dc, n);
  note(l);
  if (res_card(s) != sc || res_card(d) != dc) { note("peer copy wrong card"); return 1; }
  if (env_int("STUB_PEER_FAIL", 0)) return env_int("STUB_PEER_FAIL", 0);
  unsigned char* b = backing(d, n);
  unsigned char* a = backing(s, n);
  if (!a || !b) { note("peer copy unbacked"); return 1; }
  memmove(b, a, n);
  return 0;
}
/* Round 33 part I (patch 0127, run_host_gpu_multi_stub.sh step 18): the peer check's copy between two scratch blocks, on a stream. Logged "peer check copy
 * <source card> to <destination card> <bytes>"; each block must be on its own context's card. STUB_PEER_BAD=1: the copy "succeeds" and writes wrong bytes
 * (what the RunPod 2x A6000 host did, docs/multi3-r32.md); STUB_PEER_HANG=1: the copy never ends (cuStreamQuery says not ready, 600, from then on). */
static int g_peer_hung;
int cuMemcpyPeerAsync(u64 d, void* dctx, u64 s, void* sctx, size_t n, void* st) {
  char l[96];
  const int sc = sctx ? ctx_card(sctx) : -1, dc = dctx ? ctx_card(dctx) : -1;
  (void)st;
  snprintf(l, sizeof l, "peer check copy %d to %d %zu", sc, dc, n);
  note(l);
  if (sres_card(s) != sc || sres_card(d) != dc) { note("peer check copy wrong card"); return 1; }
  if (env_int("STUB_PEER_HANG", 0)) { g_peer_hung = 1; return 0; }
  unsigned char* b = backing(d, n);
  unsigned char* a = backing(s, n);
  if (!a || !b) { note("peer check copy unbacked"); return 1; }
  if (env_int("STUB_PEER_BAD", 0)) memset(b, 0x5a, n);
  else memmove(b, a, n);
  return 0;
}
int cuStreamQuery(void* st) { (void)st; return g_peer_hung ? 600 : 0; }
int cuStreamDestroy_v2(void* st) { (void)st; note("cuStreamDestroy"); return 0; }
int cuModuleGetFunction(void** f, void* m, const char* name) { (void)m; (void)name; if (env_int("STUB_CARD_OK", 0)) { *f = (void*)0x3000; return 0; } return 1; }
/* (round 36 part C7, patch 0193, run_host_gpu_r36_modkey_stub.sh) */
int cuModuleUnload(void* m) { (void)m; note("cuModuleUnload"); return 0; }
int cuFuncSetAttribute(void* f, int a, int v) { (void)f; (void)a; (void)v; return 0; }
/* Round 26 (patch 0062, run_host_gpu_graph_stub.sh): CUDA graphs on the stand-in card. A launch on a stream being captured is recorded, not run (with
 * STUB_CARD_BUMP its pointer is kept), and each cuGraphLaunch of the graph made from it "computes" every recorded launch again, in order. Logged lines:
 * "capture launch", "cuGraphLaunch", "graph_nodes <n>". STUB_GRAPH_LAUNCH_FAIL=<error>: every graph launch fails with it. */
static void* g_capturing;
/* Round 28 part T (patch 0076, run_host_gpu_fusion_stub.sh): a device-to-device copy queued on a stream. On a capturing stream it is recorded
 * ("capture copy") and made again at each cuGraphLaunch ("graph_copies <n>"); else it is made now ("cuMemcpyDtoDAsync"). In the fold the copy is
 * 0077's node below (one cuMemcpyDtoDAsync_v2 for both parts: made in its place among the launches, which for 0076's copy is right ahead of its
 * kernel); g_cap_ncopy counts the copies of the capture for 0076's log line. */
static int g_cap_ncopy;
static u64 g_cap_ptr[4096];
static int g_cap_n, g_cap_bad;
/* Round 28 part U (patch 0077): a device-to-device copy on a capturing stream is a node too (len != 0: ptr <- src), logged "capture copy". */
static u64 g_cap_src[4096], g_cap_len[4096];
struct stub_graph { int n; u64 ptr[4096]; u64 src[4096]; u64 len[4096]; int ncopy; };
int cuMemcpyDtoDAsync_v2(u64 d, u64 s, size_t n, void* stream) {
  if (g_capturing && stream == g_capturing) {
    note("capture copy");
    ++g_cap_ncopy;
    if (g_cap_n < 4096) { g_cap_ptr[g_cap_n] = d; g_cap_src[g_cap_n] = s; g_cap_len[g_cap_n++] = n; }
    else g_cap_bad = 1;
    return 0;
  }
  note("cuMemcpyDtoDAsync");
  unsigned char* b = backing(d, n);
  unsigned char* a = backing(s, n);
  if (a && b) memmove(b, a, n);
  return 0;
}
int cuLaunchKernel(void* f, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned g, unsigned sh, void* s, void** p, void** x) {
  (void)f; (void)a; (void)b; (void)c; (void)d; (void)e; (void)g; (void)sh; (void)s; (void)p; (void)x;
  if (g_capturing && s == g_capturing) {
    note("capture launch");
    if (g_cap_n < 4096) { g_cap_len[g_cap_n] = 0; g_cap_ptr[g_cap_n++] = p && p[0] ? *(u64*)p[0] : 0; }
    else g_cap_bad = 1;
    return env_int("STUB_CARD_OK", 0) ? 0 : 1;
  }
  note("cuLaunchKernel");
  if (__atomic_load_n(&g_ptx_hold, __ATOMIC_ACQUIRE)) __atomic_store_n(&g_ptx_launched, 1, __ATOMIC_RELEASE);   /* (STUB_PTX_HOLD: after the note above) */
  { char l[48]; snprintf(l, sizeof l, "launch on %d", g_cur); note(l); }
  ++g_pending_launches;
#ifdef STUB_UNMAP
  if (env_int("STUB_HOLES", 0)) look_for_holes();
#endif
  if (env_int("STUB_LOG_ARG0", 0) && p && p[0]) { char l[64]; snprintf(l, sizeof l, "arg0 0x%llx", *(u64*)p[0]); note(l); }   /* (patch 0076) */
  /* STUB_CARD_BUMP=1 (with STUB_KEEP_MEMORY=1 and STUB_CARD_OK=1): the card "computes" host_gpu_multi.cu's `bump`: it adds 1 to the first four ints of the first pointer
   * argument, in its own memory, so what the program prints shows whether the card held the memory it was sent and whether the simulator pulled it back. */
  if (env_int("STUB_CARD_BUMP", 0) && p && p[0]) {
    unsigned char* b = backing(*(u64*)p[0], 16);
    if (b) { int* v = (int*)b; for (int i = 0; i < 4; ++i) v[i] += 1; }
  }
  /* STUB_LAUNCH_FAIL=<error>: the card takes the module and the function and then refuses the launch with this error (701, too many resources, say) */
  if (env_int("STUB_LAUNCH_FAIL", 0)) return env_int("STUB_LAUNCH_FAIL", 0);
  return env_int("STUB_CARD_OK", 0) ? 0 : 1;
}

/* (round 38 part S, patch 0229) cuLaunchKernelEx: "capture programmatic" for a launch on a capturing stream with the programmatic stream serialization attribute (6) set; else as
 * cuLaunchKernel. The structure is CUlaunchConfig's: grid, block, shared bytes, stream, attributes (72 bytes each: id, then the value at 8), their number. */
int cuLaunchKernelEx(const void* cfg, void* f, void** p, void** x) {
  const unsigned* u = cfg;
  void* s = *(void* const*)((const char*)cfg + 32);
  const char* at = *(const char* const*)((const char*)cfg + 40);
  const unsigned n = *(const unsigned*)((const char*)cfg + 48);
  for (unsigned i = 0; i < n; ++i)
    if (*(const int*)(at + 72 * i) == 6 && *(const int*)(at + 72 * i + 8) && g_capturing && s == g_capturing) note("capture programmatic");
  return cuLaunchKernel(f, u[0], u[1], u[2], u[3], u[4], u[5], u[6], s, p, x);
}

/* A cooperative launch (STUB_OCC: the blocks of the function one SM holds at once), and mapped host memory: a registration is logged, an overlap is refused as
 * the real driver does (712), STUB_HOSTREG_FAIL refuses every one, and STUB_HOSTPTR_SHIFT makes a device pointer differ from the host pointer. */
int cuLaunchCooperativeKernel(void* f, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned g, unsigned sh, void* s, void** p) {
  (void)f; (void)a; (void)b; (void)c; (void)d; (void)e; (void)g; (void)sh; (void)s; (void)p; note("cuLaunchCooperativeKernel");
  return env_int("STUB_CARD_OK", 0) ? 0 : 1;
}
int cuOccupancyMaxActiveBlocksPerMultiprocessor(int* n, void* f, int threads, size_t shared) { (void)f; (void)threads; (void)shared; note("cuOccupancyMaxActiveBlocksPerMultiprocessor"); *n = env_int("STUB_OCC", 4); return 0; }
static struct { char* lo; size_t n; } g_pins[32];
static int g_npins;
static int host_register_locked(void* p, size_t n) {
  for (int i = 0; i < g_npins; ++i)
    if (g_pins[i].n && (char*)p < g_pins[i].lo + g_pins[i].n && g_pins[i].lo < (char*)p + n) return 712;
  if (g_npins == 32) return 2;
  g_pins[g_npins].lo = p;
  g_pins[g_npins++].n = n;
  return 0;
}
int cuMemHostRegister_v2(void* p, size_t n, unsigned flags) {
  (void)flags;
  note("cuMemHostRegister");
  if (env_int("STUB_HOSTREG_FAIL", 0)) return 801;
  pthread_mutex_lock(&g_tab_mu); const int r = host_register_locked(p, n); pthread_mutex_unlock(&g_tab_mu); return r;
}
static int host_unregister_locked(void* p) {
  for (int i = 0; i < g_npins; ++i)
    if (g_pins[i].n && g_pins[i].lo == (char*)p) { g_pins[i].n = 0; return 0; }
  return 713;
}
int cuMemHostUnregister(void* p) {
  note("cuMemHostUnregister");
  pthread_mutex_lock(&g_tab_mu); const int r = host_unregister_locked(p); pthread_mutex_unlock(&g_tab_mu); return r;
}
int cuMemHostGetDevicePointer_v2(u64* d, void* p, unsigned flags) { (void)flags; *d = (u64)p + (u64)env_int("STUB_HOSTPTR_SHIFT", 0); return 0; }

int cuStreamCreate(void** s, unsigned flags) { (void)flags; note("cuStreamCreate"); *s = (void*)0x5000; return 0; }
int cuStreamBeginCapture_v2(void* s, int mode) { (void)mode; note("cuStreamBeginCapture"); g_capturing = s; g_cap_n = 0; g_cap_bad = 0; g_cap_ncopy = 0; return 0; }
int cuStreamEndCapture(void* s, void** g) {
  note("cuStreamEndCapture");
  if (s != g_capturing) return 1;
  g_capturing = 0;
  if (g_cap_bad) return 999;
  struct stub_graph* gr = calloc(1, sizeof *gr);
  if (!gr) return 2;
  gr->n = g_cap_n;
  memcpy(gr->ptr, g_cap_ptr, sizeof(u64) * (size_t)g_cap_n);
  gr->ncopy = g_cap_ncopy;
  memcpy(gr->src, g_cap_src, sizeof(u64) * (size_t)g_cap_n);
  memcpy(gr->len, g_cap_len, sizeof(u64) * (size_t)g_cap_n);
  *g = gr;
  return 0;
}
int cuGraphInstantiateWithFlags(void** e, void* g, unsigned long long flags) {
  (void)flags;
  note("cuGraphInstantiateWithFlags");
  struct stub_graph* c = malloc(sizeof *c);
  if (!c) return 2;
  memcpy(c, g, sizeof *c);
  *e = c;
  return 0;
}
int cuGraphLaunch(void* e, void* s) {
  (void)s;
  const struct stub_graph* gr = e;
  note("cuGraphLaunch");
  { char l[48]; snprintf(l, sizeof l, "graph_nodes %d", gr->n); note(l); }
  if (env_int("STUB_GRAPH_LAUNCH_FAIL", 0)) return env_int("STUB_GRAPH_LAUNCH_FAIL", 0);   /* (refused: nothing ran) */
  if (gr->ncopy) { char l[48]; snprintf(l, sizeof l, "graph_copies %d", gr->ncopy); note(l); }   /* (patch 0076) */
  const int bump = env_int("STUB_CARD_BUMP", 0);
  for (int i = 0; i < gr->n; ++i) {
    if (gr->len[i]) {   /* (a copy node, in its place: 0077's and, in the fold, 0076's, which is made with or without STUB_CARD_BUMP) */
      unsigned char* to = backing(gr->ptr[i], gr->len[i]);
      unsigned char* from = backing(gr->src[i], gr->len[i]);
      if (to && from) memmove(to, from, gr->len[i]);
      continue;
    }
    if (!bump) continue;
    unsigned char* b = gr->ptr[i] ? backing(gr->ptr[i], 16) : 0;
    if (b) { int* v = (int*)b; for (int k = 0; k < 4; ++k) v[k] += 1; }
  }
  return 0;
}
/* Round 28 part AE (patch 0084, VGPU_HOST_GPU_GRAPHSHAPE): an exec given a graph of the same kernels with other values: the graph's launches become
 * the exec's ("cuGraphExecUpdate"). STUB_GRAPH_UPDATE_FAIL=1 refuses every update (the runtime then makes a new exec from the same graph). */
int cuGraphExecUpdate_v2(void* e, void* g, void* info) {
  (void)info;
  note("cuGraphExecUpdate");
  if (env_int("STUB_GRAPH_UPDATE_FAIL", 0)) return 910;   /* (CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE) */
  const struct stub_graph* gr = g;
  struct stub_graph* ex = e;
  if (gr->n != ex->n) return 910;
  memcpy(ex, gr, sizeof *ex);
  return 0;
}
int cuGraphExecDestroy(void* e) { free(e); return 0; }
int cuGraphDestroy(void* g) { free(g); return 0; }
