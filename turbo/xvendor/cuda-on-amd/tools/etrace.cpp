// etrace.cpp -- discovery tool, NOT part of the shim. A fake libcuda.so.1 that sits in front of the real NVIDIA
// driver and records everything a statically linked cudart does through cuGetExportTable:
//   * the UUID asked for, the table's first words (hex dump, the first word is the table's size in bytes)
//   * every function pointer in the table is replaced by a tracing trampoline that logs call order, the six
//     integer register arguments plus eight stack words, 32 bytes behind every argument that is a readable
//     pointer (before and after the call), and the return value
//   * cuGetProcAddress(_v2) results are passed through untouched (driver functions are not traced; set
//     XV_ETRACE_DRV=1 to also trace the driver functions the runtime fetches, by the same trampolines)
// Build (on the A10G):  g++ -O1 -fPIC -shared -std=c++17 etrace.cpp -o libcuda.so.1 -Wl,-soname,libcuda.so.1 -ldl
// Run:  LD_LIBRARY_PATH=<dir with this libcuda.so.1> XV_ETRACE_REAL=/usr/lib/x86_64-linux-gnu/libcuda.so.1 ./prog
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <deque>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

typedef uintptr_t u64;
static void* real_lib() {
  static void* h = nullptr;
  if (!h) {
    const char* p = getenv("XV_ETRACE_REAL");
    h = dlopen(p ? p : "/usr/lib/x86_64-linux-gnu/libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "etrace: cannot load real libcuda: %s\n", dlerror()); _exit(3); }
  }
  return h;
}
template <class F> static F real(const char* n) {
  void* f = dlsym(real_lib(), n);
  if (!f) { fprintf(stderr, "etrace: real libcuda has no %s\n", n); _exit(3); }
  return (F)f;
}

static std::mutex g_mu;
static FILE* g_log() {
  static FILE* f = nullptr;
  if (!f) {
    const char* p = getenv("XV_ETRACE_LOG");
    f = p ? fopen(p, "w") : stderr;
    if (!f) f = stderr;
    setvbuf(f, nullptr, _IOLBF, 0);
  }
  return f;
}
static thread_local int t_depth = 0;
static long tid() { return (long)syscall(SYS_gettid); }
#define LOG(...) do { std::lock_guard<std::mutex> l(g_mu); FILE* f_ = g_log(); fprintf(f_, "[t%ld] ", tid()); \
  for (int i_ = 0; i_ < t_depth; i_++) fputs("  ", f_); fprintf(f_, __VA_ARGS__); fputc('\n', f_); } while (0)

static bool safe_read(u64 p, void* buf, size_t n) {
  struct iovec l = {buf, n}, r = {(void*)p, n};
  return process_vm_readv(getpid(), &l, 1, &r, 1, 0) == (ssize_t)n;
}
static std::string hex(const unsigned char* b, size_t n) {
  std::string s;
  char t[4];
  for (size_t i = 0; i < n; i++) { snprintf(t, 4, "%02x", b[i]); s += t; if (i % 8 == 7 && i + 1 < n) s += ' '; }
  return s;
}
static std::string peek(u64 v) {
  unsigned char b[32];
  if (v < 0x10000 || v > 0x7fffffffffffULL) return "";
  if (!safe_read(v, b, 32)) return "";
  return " -> [" + hex(b, 32) + "]";
}

// executable ranges, to tell function pointers from data pointers in a table
struct Range { u64 lo, hi; };
static std::vector<Range> exec_ranges() {
  std::vector<Range> r;
  FILE* f = fopen("/proc/self/maps", "r");
  char line[512];
  while (f && fgets(line, sizeof line, f)) {
    unsigned long lo, hi; char perms[8];
    if (sscanf(line, "%lx-%lx %7s", &lo, &hi, perms) == 3 && perms[2] == 'x') r.push_back({lo, hi});
  }
  if (f) fclose(f);
  return r;
}
static bool is_code(const std::vector<Range>& r, u64 v) {
  for (auto& x : r) if (v >= x.lo && v < x.hi) return true;
  return false;
}
static std::string where(u64 v) {
  Dl_info i;
  if (dladdr((void*)v, &i) && i.dli_fname) {
    char b[600];
    snprintf(b, sizeof b, "%s+0x%lx", i.dli_fname, (unsigned long)(v - (u64)i.dli_fbase));
    return b;
  }
  return "?";
}

struct Slot { u64 orig; int table; int idx; const char* name; };
static const int kMaxSlots = 512;
static Slot g_slots[kMaxSlots];
static int g_nslots = 0;

template <int ID>
static u64 tramp(u64 a0, u64 a1, u64 a2, u64 a3, u64 a4, u64 a5, u64 s0, u64 s1, u64 s2, u64 s3, u64 s4, u64 s5, u64 s6, u64 s7) {
  Slot& s = g_slots[ID];
  u64 args[6] = {a0, a1, a2, a3, a4, a5};
  std::string in;
  char t[96];
  for (int i = 0; i < 6; i++) {
    snprintf(t, sizeof t, " a%d=0x%lx%s", i, (unsigned long)args[i], peek(args[i]).c_str());
    in += t;
  }
  snprintf(t, sizeof t, " | stack 0x%lx 0x%lx 0x%lx 0x%lx 0x%lx 0x%lx 0x%lx 0x%lx", (unsigned long)s0, (unsigned long)s1, (unsigned long)s2,
           (unsigned long)s3, (unsigned long)s4, (unsigned long)s5, (unsigned long)s6, (unsigned long)s7);
  in += t;
  LOG("CALL T%d.slot%d (%s)%s", s.table, s.idx, s.name, in.c_str());
  t_depth++;
  typedef u64 (*Fn)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64);
  u64 r = ((Fn)s.orig)(a0, a1, a2, a3, a4, a5, s0, s1, s2, s3, s4, s5, s6, s7);
  t_depth--;
  std::string out;
  for (int i = 0; i < 6; i++)
    if (!peek(args[i]).empty()) { snprintf(t, sizeof t, " a%d", i); out += t + peek(args[i]); }
  if (s.table == 2 && (s.idx == 2 || s.idx == 6)) {   // buffer-returning hooks: dump what the driver hands back
    u64 bp = 0, bs = 0; unsigned char buf[1100];
    if (safe_read(a0, &bp, 8) && safe_read(a1, &bs, 8) && bs <= 1100 && bp && safe_read(bp, buf, bs)) {
      bool zero = true; for (u64 i = 0; i < bs; i++) if (buf[i]) zero = false;
      LOG("BUF  T2.slot%d ptr=0x%lx size=%lu all_zero=%d first64=%s", s.idx, (unsigned long)bp, (unsigned long)bs, (int)zero, hex(buf, bs < 64 ? bs : 64).c_str());
    }
  }
  {   // did the driver-owned hook buffers change behind our back? (they are read by the runtime later)
    static std::vector<std::pair<u64, u64>> bufs;
    static std::vector<std::string> last;
    if (s.table == 2 && (s.idx == 2 || s.idx == 6)) {
      u64 bp = 0, bs = 0;
      if (safe_read(a0, &bp, 8) && safe_read(a1, &bs, 8) && bp) { bufs.push_back({bp, bs}); last.push_back(std::string(bs, '\0')); }
    }
    for (size_t i = 0; i < bufs.size(); i++) {
      std::string cur(bufs[i].second, '\0');
      if (safe_read(bufs[i].first, &cur[0], bufs[i].second) && cur != last[i]) {
        for (size_t k = 0; k < cur.size(); k++) if (cur[k] != last[i][k]) { LOG("BUFCHANGE buf%zu[%zu] 0x%02x -> 0x%02x (after T%d.slot%d)", i, k, (unsigned char)last[i][k], (unsigned char)cur[k], s.table, s.idx); }
        last[i] = cur;
      }
    }
  }
  LOG("RET  T%d.slot%d = 0x%lx%s%s", s.table, s.idx, (unsigned long)r, r ? peek(r).c_str() : "", out.c_str());
  return r;
}
typedef u64 (*TrampFn)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64);
template <int... I> static std::vector<TrampFn> make(std::integer_sequence<int, I...>) { return {&tramp<I>...}; }
static std::vector<TrampFn>& tramps() { static auto v = make(std::make_integer_sequence<int, kMaxSlots>{}); return v; }

struct TableRec { unsigned char uuid[16]; const void* wrapped; };
static std::vector<TableRec> g_tables;

static u64 wrap_fn(u64 orig, int table, int idx, const char* name) {
  if (g_nslots >= kMaxSlots) return orig;
  int id = g_nslots++;
  g_slots[id] = {orig, table, idx, name};
  return (u64)tramps()[id];
}

extern "C" {
int cuGetProcAddress_v2(const char*, void**, int, unsigned long long, int*);
int cuGetProcAddress(const char*, void**, int, unsigned long long);

__attribute__((visibility("default"))) int cuGetExportTable(const void** table, const unsigned char* uuid) {
  typedef int (*Fn)(const void**, const unsigned char*);
  static auto rf = real<Fn>("cuGetExportTable");
  int rc = rf(table, uuid);
  std::string u = hex(uuid, 16);
  std::string ud;
  for (char c : u) if (c != ' ') ud += c;
  if (rc != 0 || !*table) { LOG("cuGetExportTable(%s) -> rc=%d", ud.c_str(), rc); return rc; }
  for (auto& t : g_tables)
    if (!memcmp(t.uuid, uuid, 16)) { *table = t.wrapped; LOG("cuGetExportTable(%s) -> cached wrapped table %p", ud.c_str(), t.wrapped); return rc; }
  int tno = (int)g_tables.size();
  const u64* orig = (const u64*)*table;
  u64 first = orig[0];
  // table length: first word is the size in bytes (checked: it is small and 8-aligned), else dump 16 words
  size_t nwords = (first >= 16 && first <= 4096 && first % 8 == 0) ? first / 8 : 16;
  LOG("cuGetExportTable(%s) -> table #%d at %p first word 0x%lx => %zu words", ud.c_str(), tno, *table, (unsigned long)first, nwords);
  if (getenv("XV_ETRACE_INPLACE")) { u64 pg = (u64)*table & ~4095UL; if (mprotect((void*)pg, 8192, PROT_READ | PROT_WRITE | PROT_EXEC)) perror("mprotect"); }
  auto ranges = exec_ranges();
  u64* w = getenv("XV_ETRACE_INPLACE") ? (u64*)const_cast<void*>(*table) : (u64*)calloc(nwords + 1, 8);
  for (size_t i = 0; i < nwords; i++) {
    u64 v = orig[i];
    bool code = (i > 0 || first > 0x10000) && is_code(ranges, v);
    LOG("  T%d word %zu = 0x%lx %s %s", tno, i, (unsigned long)v, code ? "CODE" : "data", code ? where(v).c_str() : "");
    bool skip = false;
    if (const char* sk = getenv("XV_ETRACE_SKIP")) {   // e.g. "6.1,5.3" or "all"
      char key[32]; snprintf(key, sizeof key, "%d.%zu", tno, i);
      skip = !strcmp(sk, "all") || strstr(sk, key) != nullptr;
    }
    w[i] = (code && !skip) ? wrap_fn(v, tno, (int)i, "") : v;
  }
  TableRec rec;
  memcpy(rec.uuid, uuid, 16);
  rec.wrapped = getenv("XV_ETRACE_NOWRAP") ? (const void*)orig : (const void*)w;
  g_tables.push_back(rec);
  *table = rec.wrapped;
  return rc;
}

__attribute__((visibility("default"))) int cuInit(unsigned f) {
  typedef int (*Fn)(unsigned);
  static auto rf = real<Fn>("cuInit");
  int rc = rf(f);
  LOG("cuInit(%u) = %d", f, rc);
  return rc;
}
__attribute__((visibility("default"))) int cuDriverGetVersion(int* v) {
  typedef int (*Fn)(int*);
  static auto rf = real<Fn>("cuDriverGetVersion");
  int rc = rf(v);
  LOG("cuDriverGetVersion = %d (%d)", rc, v ? *v : -1);
  return rc;
}
__attribute__((visibility("default"))) int cuGetErrorString(int e, const char** s) {
  typedef int (*Fn)(int, const char**);
  static auto rf = real<Fn>("cuGetErrorString");
  return rf(e, s);
}
__attribute__((visibility("default"))) int cuGetErrorName(int e, const char** s) {
  typedef int (*Fn)(int, const char**);
  static auto rf = real<Fn>("cuGetErrorName");
  return rf(e, s);
}
static std::deque<std::string>& pa_names() { static std::deque<std::string> v; return v; }
static int getproc(const char* sym, void** pfn, int version, unsigned long long flags, int* status, bool v2) {
  typedef int (*Fn2)(const char*, void**, int, unsigned long long, int*);
  typedef int (*Fn1)(const char*, void**, int, unsigned long long);
  int rc;
  if (v2) { static auto rf = real<Fn2>("cuGetProcAddress_v2"); rc = rf(sym, pfn, version, flags, status); }
  else { static auto rf = real<Fn1>("cuGetProcAddress"); rc = rf(sym, pfn, version, flags); }
  if (getenv("XV_ETRACE_PA")) LOG("cuGetProcAddress%s(%s, ver %d, flags %llu) = %d -> %p", v2 ? "_v2" : "", sym, version, flags, rc, pfn ? *pfn : nullptr);
  if (rc == 0 && pfn && !strcmp(sym, "cuGetExportTable")) { *pfn = (void*)&cuGetExportTable; return rc; }
  if (rc == 0 && pfn && !strcmp(sym, "cuGetProcAddress")) { *pfn = version >= 12000 ? (void*)&cuGetProcAddress_v2 : (void*)&cuGetProcAddress; return rc; }
  static bool all = getenv("XV_ETRACE_DRV") != nullptr;
  if (all && rc == 0 && pfn && *pfn) {
    pa_names().push_back(sym);
    *pfn = (void*)wrap_fn((u64)*pfn, 99, (int)pa_names().size(), pa_names().back().c_str());
  }
  return rc;
}
__attribute__((visibility("default"))) int cuGetProcAddress_v2(const char* s, void** p, int v, unsigned long long f, int* st) { return getproc(s, p, v, f, st, true); }
__attribute__((visibility("default"))) int cuGetProcAddress(const char* s, void** p, int v, unsigned long long f) { return getproc(s, p, v, f, nullptr, false); }

}   // extern "C"
