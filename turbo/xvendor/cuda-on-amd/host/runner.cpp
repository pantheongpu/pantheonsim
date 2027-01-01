// xv generic runner: load a code object (AMD) or cubin (NVIDIA), launch one kernel described by a spec
// file, dump the output buffers.  One source, two backends:
//   AMD    : hipcc -O2 --offload-arch=gfx1030 -o runner_amd runner.cpp
//   NVIDIA : g++ -O2 -DXV_NVIDIA -I/usr/local/cuda/include -o runner_nv runner.cpp -L/usr/local/cuda/lib64/stubs -lcuda
//
//   runner <module.co|module.cubin> <spec> <outdir>
//
// spec lines ('#' comments):
//   kernel NAME
//   grid X [Y [Z]]        block X [Y [Z]]        shared BYTES (dynamic)
//   buf NAME TYPE COUNT INIT      TYPE = f32 f64 i32 u32 i64 u64 i16 u16 i8 u8
//   arg buf NAME | arg i32|u32|i64|u64|f32|f64 VALUE | arg buflen NAME
//   out NAME ...                  buffers dumped to outdir/NAME.bin after the launch
//   sym NAME TYPE COUNT INIT      module-scope __device__/__constant__ variable, initialised before the launch
//   outsym NAME TYPE COUNT        module variable dumped after the launch (outdir/sym_NAME.bin)
//   repeat N                      launch N times (default 1)
// INIT: zeros | iota[:start[:step]] | const:V | list:a,b,c | lcg:lo:hi (ints or floats) | edge:lo:hi (float mix with
//       zeros, denormals, inf, nan every 8th element) | bytes:fill (memset byte)
#ifdef XV_NVIDIA
#include <cuda.h>
#define hipModule_t CUmodule
#define hipFunction_t CUfunction
#define hipDeviceptr_t CUdeviceptr
#define CK(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char* s_ = "?"; cuGetErrorString(e_, &s_); \
  fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)e_, s_, __FILE__, __LINE__); exit(3);} } while (0)
#else
#include <hip/hip_runtime.h>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorName(e_), __FILE__, __LINE__, hipGetErrorString(e_)); exit(3);} } while (0)
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <map>
#include <fstream>
#include <sstream>
#include <iterator>

struct Buf { std::string type; size_t n = 0, esz = 0; std::vector<uint8_t> host; void* dev = nullptr; };

static size_t esize(const std::string& t) {
  if (t == "f32" || t == "i32" || t == "u32") return 4;
  if (t == "f64" || t == "i64" || t == "u64") return 8;
  if (t == "i16" || t == "u16") return 2;
  if (t == "i8" || t == "u8") return 1;
  fprintf(stderr, "bad type %s\n", t.c_str()); exit(2);
}
static uint64_t lcg_state;
static uint32_t lcg32() { lcg_state = lcg_state * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(lcg_state >> 33); }
static double lcgd() { return lcg32() / 2147483648.0; }  // [0,1)

static void store(std::vector<uint8_t>& h, const std::string& t, size_t i, double v, bool isint, long long iv) {
  size_t es = esize(t);
  uint8_t* p = h.data() + i * es;
  if (t == "f32") { float f = (float)v; memcpy(p, &f, 4); }
  else if (t == "f64") { memcpy(p, &v, 8); }
  else { long long x = isint ? iv : (long long)v; memcpy(p, &x, es); }
}

static void fill(Buf& b, const std::string& name, std::string init) {
  b.host.assign(b.n * b.esz, 0);
  lcg_state = 0x9E3779B97F4A7C15ull;
  for (char c : name) lcg_state = lcg_state * 131 + (unsigned char)c;
  bool isf = b.type[0] == 'f';
  std::vector<std::string> tok;
  { std::stringstream ss(init); std::string t; while (std::getline(ss, t, ':')) tok.push_back(t); }
  if (tok[0] == "zeros") return;
  if (tok[0] == "bytes") { memset(b.host.data(), (int)strtol(tok[1].c_str(), 0, 0), b.host.size()); return; }
  if (tok[0] == "const") { for (size_t i = 0; i < b.n; i++) store(b.host, b.type, i, atof(tok[1].c_str()), !isf, atoll(tok[1].c_str())); return; }
  if (tok[0] == "iota") {
    long long s = tok.size() > 1 ? atoll(tok[1].c_str()) : 0, st = tok.size() > 2 ? atoll(tok[2].c_str()) : 1;
    for (size_t i = 0; i < b.n; i++) store(b.host, b.type, i, (double)(s + st * (long long)i), true, s + st * (long long)i);
    return;
  }
  if (tok[0] == "list") {
    std::stringstream ss(tok[1]); std::string t; size_t i = 0;
    while (std::getline(ss, t, ',') && i < b.n) { store(b.host, b.type, i, atof(t.c_str()), !isf, atoll(t.c_str())); i++; }
    return;
  }
  if (tok[0] == "lcg" || tok[0] == "edge") {
    double lo = atof(tok[1].c_str()), hi = atof(tok[2].c_str());
    for (size_t i = 0; i < b.n; i++) {
      if (isf) {
        double v = lo + (hi - lo) * lcgd();
        if (tok[0] == "edge" && b.type == "f32" && (i % 8) == 7) {
          static const uint32_t e[] = {0x00000000, 0x80000000, 0x00000001, 0x80000003, 0x007fffff, 0x00800000, 0x807fffff,
                                       0x7f7fffff, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc00000,
                                       0x00400000, 0x1e3ce508, 0x40490fdb};
          uint32_t u = e[(i / 8) % 16]; memcpy(b.host.data() + i * 4, &u, 4); continue;
        }
        if (tok[0] == "edge" && b.type == "f64" && (i % 8) == 7) {
          static const uint64_t e[] = {0x0ull, 0x8000000000000000ull, 0x1ull, 0x8000000000000003ull, 0x000fffffffffffffull,
                                       0x0010000000000000ull, 0x7fefffffffffffffull, 0x3ff0000000000000ull, 0xbff0000000000000ull,
                                       0x7ff0000000000000ull, 0xfff0000000000000ull, 0x7ff8000000000000ull, 0x0008000000000000ull,
                                       0x400921fb54442d18ull, 0x3ca0000000000000ull, 0xc024000000000000ull};
          uint64_t u = e[(i / 8) % 16]; memcpy(b.host.data() + i * 8, &u, 8); continue;
        }
        store(b.host, b.type, i, v, false, 0);
      } else {
        long long span = (long long)(hi - lo);
        long long x = (long long)lo + (span > 0 ? (long long)(lcg32() % (uint64_t)(span + 1)) : 0);
        store(b.host, b.type, i, (double)x, true, x);
      }
    }
    return;
  }
  fprintf(stderr, "bad init %s\n", init.c_str()); exit(2);
}

static uint64_t fnv(const void* p, size_t n) {
  const uint8_t* b = (const uint8_t*)p; uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h;
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: runner module spec outdir\n"); return 1; }
  std::map<std::string, Buf> bufs, syms;
  std::vector<std::string> order, outs, symorder;
  struct Arg { std::string kind, name; std::vector<uint8_t> val; };
  std::vector<Arg> args;
  std::string kname; unsigned grid[3] = {1, 1, 1}, block[3] = {1, 1, 1}; size_t shared = 0; int repeat = 1;
  std::vector<std::string> outsyms;
  {
    std::ifstream f(argv[2]); std::string line;
    while (std::getline(f, line)) {
      size_t h = line.find('#'); if (h != std::string::npos) line = line.substr(0, h);
      std::stringstream ss(line); std::string w; if (!(ss >> w)) continue;
      if (w[0] == '@') continue;  // orchestrator-only directives
      if (w == "kernel") ss >> kname;
      else if (w == "grid") { for (int i = 0; i < 3 && (ss >> grid[i]); i++); }
      else if (w == "block") { for (int i = 0; i < 3 && (ss >> block[i]); i++); }
      else if (w == "shared") ss >> shared;
      else if (w == "repeat") ss >> repeat;
      else if (w == "buf" || w == "sym") {
        std::string name, type, init; size_t n; ss >> name >> type >> n >> init;
        Buf b; b.type = type; b.n = n; b.esz = esize(type); fill(b, name, init);
        if (w == "buf") { bufs[name] = b; order.push_back(name); } else { syms[name] = b; symorder.push_back(name); }
      }
      else if (w == "outsym") { std::string name, type; size_t n; ss >> name >> type >> n; Buf b; b.type = type; b.n = n; b.esz = esize(type); b.host.assign(n * b.esz, 0); syms["out:" + name] = b; outsyms.push_back(name); }
      else if (w == "out") { std::string n; while (ss >> n) outs.push_back(n); }
      else if (w == "arg") {
        Arg a; ss >> a.kind;
        if (a.kind == "buf" || a.kind == "buflen") ss >> a.name;
        else { std::string v; ss >> v; a.val.assign(8, 0);
          if (a.kind == "i32" || a.kind == "u32") { int32_t x = (int32_t)atoll(v.c_str()); memcpy(a.val.data(), &x, 4); }
          else if (a.kind == "i64" || a.kind == "u64") { int64_t x = (int64_t)strtoll(v.c_str(), 0, 0); memcpy(a.val.data(), &x, 8); }
          else if (a.kind == "f32") { float x = (float)atof(v.c_str()); memcpy(a.val.data(), &x, 4); }
          else if (a.kind == "f64") { double x = atof(v.c_str()); memcpy(a.val.data(), &x, 8); }
          else { fprintf(stderr, "bad arg kind %s\n", a.kind.c_str()); return 2; } }
        args.push_back(a);
      }
      else { fprintf(stderr, "bad spec line: %s\n", line.c_str()); return 2; }
    }
  }
#ifdef XV_NVIDIA
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuCtxCreate(&ctx, nullptr, 0, dev));
  char nm[256]; cuDeviceGetName(nm, 256, dev); printf("device: %s\n", nm);
  std::ifstream fi(argv[1], std::ios::binary); std::vector<char> img((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
  CUmodule mod; CK(cuModuleLoadData(&mod, img.data())); CUfunction fn; CK(cuModuleGetFunction(&fn, mod, kname.c_str()));
#else
  CK(hipSetDevice(0)); hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 0));
  printf("device: %s (%s)\n", prop.name, prop.gcnArchName);
  if (strncmp(prop.gcnArchName, "gfx1030", 7) != 0) { fprintf(stderr, "refusing: not gfx1030\n"); return 4; }
  std::ifstream fi(argv[1], std::ios::binary); std::vector<char> img((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
  hipModule_t mod; CK(hipModuleLoadData(&mod, img.data())); hipFunction_t fn; CK(hipModuleGetFunction(&fn, mod, kname.c_str()));
#endif
  for (auto& n : order) {  // dump the initial contents so CPU models can read the exact inputs
    std::ofstream o(std::string(argv[3]) + "/in_" + n + ".bin", std::ios::binary);
    o.write((const char*)bufs[n].host.data(), bufs[n].host.size());
  }
  for (auto& n : symorder) {
    std::ofstream o(std::string(argv[3]) + "/in_sym_" + n + ".bin", std::ios::binary);
    o.write((const char*)syms[n].host.data(), syms[n].host.size());
  }
  for (auto& n : order) {
    Buf& b = bufs[n]; size_t bytes = b.host.size() ? b.host.size() : 4;
#ifdef XV_NVIDIA
    CUdeviceptr p; CK(cuMemAlloc(&p, bytes)); CK(cuMemcpyHtoD(p, b.host.data(), b.host.size())); b.dev = (void*)p;
#else
    CK(hipMalloc(&b.dev, bytes)); CK(hipMemcpy(b.dev, b.host.data(), b.host.size(), hipMemcpyHostToDevice));
#endif
  }
  auto symptr = [&](const std::string& n, size_t* sz) {
#ifdef XV_NVIDIA
    CUdeviceptr p; size_t s; CK(cuModuleGetGlobal(&p, &s, mod, n.c_str())); *sz = s; return (void*)p;
#else
    hipDeviceptr_t p; size_t s; CK(hipModuleGetGlobal(&p, &s, mod, n.c_str())); *sz = s; return (void*)p;
#endif
  };
  for (auto& n : symorder) {
    Buf& b = syms[n]; size_t sz; void* p = symptr(n, &sz);
    if (sz < b.host.size()) { fprintf(stderr, "symbol %s is %zu bytes, init needs %zu\n", n.c_str(), sz, b.host.size()); return 5; }
#ifdef XV_NVIDIA
    CK(cuMemcpyHtoD((CUdeviceptr)p, b.host.data(), b.host.size()));
#else
    CK(hipMemcpyHtoD((hipDeviceptr_t)p, b.host.data(), b.host.size()));
#endif
  }
  std::vector<std::vector<uint8_t>> store_;  // stable arg storage
  std::vector<void*> params;
  store_.reserve(args.size() * 2);
  for (auto& a : args) {
    std::vector<uint8_t> v(8, 0);
    if (a.kind == "buf") { void* p = bufs.at(a.name).dev; memcpy(v.data(), &p, 8); }
    else if (a.kind == "buflen") { int32_t x = (int32_t)bufs.at(a.name).n; memcpy(v.data(), &x, 4); }
    else v = a.val;
    store_.push_back(v);
  }
  for (auto& v : store_) params.push_back(v.data());
  for (int r = 0; r < repeat; r++) {
#ifdef XV_NVIDIA
    CK(cuLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], (unsigned)shared, 0, params.data(), nullptr));
    CK(cuCtxSynchronize());
#else
    CK(hipModuleLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], (unsigned)shared, 0, params.data(), nullptr));
    CK(hipDeviceSynchronize());
#endif
  }
  std::string od = argv[3];
  for (auto& n : outs) {
    Buf& b = bufs.at(n); std::vector<uint8_t> h(b.host.size());
#ifdef XV_NVIDIA
    CK(cuMemcpyDtoH(h.data(), (CUdeviceptr)b.dev, h.size()));
#else
    CK(hipMemcpy(h.data(), b.dev, h.size(), hipMemcpyDeviceToHost));
#endif
    std::ofstream o(od + "/" + n + ".bin", std::ios::binary); o.write((const char*)h.data(), h.size());
    printf("out %s %s[%zu] fnv=%016llx\n", n.c_str(), b.type.c_str(), b.n, (unsigned long long)fnv(h.data(), h.size()));
  }
  for (auto& n : outsyms) {
    Buf& b = syms["out:" + n]; size_t sz; void* p = symptr(n, &sz); std::vector<uint8_t> h(b.host.size());
#ifdef XV_NVIDIA
    CK(cuMemcpyDtoH(h.data(), (CUdeviceptr)p, h.size()));
#else
    CK(hipMemcpyDtoH(h.data(), (hipDeviceptr_t)p, h.size()));
#endif
    std::ofstream o(od + "/sym_" + n + ".bin", std::ios::binary); o.write((const char*)h.data(), h.size());
    printf("outsym %s %s[%zu] fnv=%016llx\n", n.c_str(), b.type.c_str(), b.n, (unsigned long long)fnv(h.data(), h.size()));
  }
  return 0;
}
