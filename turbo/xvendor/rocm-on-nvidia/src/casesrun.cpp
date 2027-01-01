// Generic case runner for kernels2.hip: loads a code object with hipModuleLoad, runs each directed case, and dumps the
// requested buffers.  An unmodified HIP program: run it natively on the RX 6800 and, through the shim, on the A10G.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <functional>
#define CK(x) do{hipError_t e=(x); if(e!=hipSuccess){fprintf(stderr,"%s:%d %s -> %d\n",__FILE__,__LINE__,#x,(int)e); exit(2);}}while(0)
static const size_t NW = 262144;                      // words per buffer (1 MiB)
static std::map<std::string, void*> dev;              // device buffers
static std::map<std::string, std::string> kind;       // init kind per buffer

static uint32_t hash32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
static void init_buf(const std::string& name) {
  std::vector<uint32_t> h(NW); const std::string& k = kind[name];
  for (size_t i = 0; i < NW; i++) {
    float f; uint32_t u = 0;
    if (k == "f32seq")   { f = (float)(i % 977) * 0.37f - 11.f; memcpy(&u, &f, 4); }
    else if (k == "f32pos") { f = (float)(i % 131) * 0.037f + 0.25f; memcpy(&u, &f, 4); }
    else if (k == "f32spec") {                      // specials every so often, otherwise moderate values
      static const float sp[] = {0.f, -0.f, INFINITY, -INFINITY, NAN, 1e-40f, -1e-40f, 3e9f, -3e9f, 4294967296.f, 1e30f, -1e30f, 2147483648.f, -2147483904.f, 0.5f, 1.f};
      f = (i % 7 == 0) ? sp[(i / 7) % 16] : ((float)(hash32(i) % 20000) - 10000.f) * 0.011f; memcpy(&u, &f, 4); }
    else if (k == "i32rand") u = hash32((uint32_t)i * 2654435761u);
    else if (k == "i32small") u = (hash32((uint32_t)i + 77) % 2000) - 1000;
    else if (k == "bytes") u = hash32((uint32_t)i + 12345);
    else if (k == "half") { float g = ((float)(hash32(i) % 4000) - 2000.f) * 0.01f; _Float16 hh = (_Float16)g; uint16_t b; memcpy(&b, &hh, 2); uint16_t c; _Float16 h2 = (_Float16)(g * 0.5f + 1.f); memcpy(&c, &h2, 2); u = b | ((uint32_t)c << 16); }
    else if (k == "sentinel") u = 0xdeadbeef;
    else u = 0;
    h[i] = u;
  }
  CK(hipMemcpy(dev[name], h.data(), NW * 4, hipMemcpyHostToDevice));
}
struct Arg { char t; std::string b; long long i; float f; };
static Arg B(const char* n) { return {'b', n, 0, 0}; }
static Arg I(long long v) { return {'i', "", v, 0}; }
static Arg F(float v) { return {'f', "", 0, v}; }
static Arg L(long long v) { return {'l', "", v, 0}; }
struct Case { std::string name, kern; unsigned grid, block; std::vector<Arg> args; std::vector<std::pair<std::string, size_t>> dumps; unsigned shm = 0; };

int main(int argc, char** argv) {
  const char* co = argv[1]; std::string od = argv[2]; const char* only = argc > 3 ? argv[3] : nullptr;
  hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0)); printf("device: %s\n", pr.name);
  hipModule_t mod; CK(hipModuleLoad(&mod, co));
  const char* names[] = {"F1","F2","F3","I1","I2","BY","HF","O1","O2","O3","O4","O5"};
  const char* kinds[] = {"f32seq","f32pos","f32spec","i32rand","i32small","bytes","half","sentinel","sentinel","sentinel","sentinel","sentinel"};
  for (int i = 0; i < 12; i++) { void* p; CK(hipMalloc(&p, NW * 4)); dev[names[i]] = p; kind[names[i]] = kinds[i]; }
  const int n = 10000; const unsigned g = (n + 255) / 256;
  std::vector<Case> cases = {
    {"scalar_a", "k_scalar", g, 256, {B("O1"), I(n), I(13), I(0x2b5a), I(0xdeadbeefu)}, {{"O1", n * 4}}},
    {"scalar_b", "k_scalar", g, 256, {B("O1"), I(n), I(7), I(-5), I(12345)}, {{"O1", n * 4}}},
    {"scalar_c", "k_scalar", g, 256, {B("O1"), I(n), I(0), I(9), I(1)}, {{"O1", n * 4}}},
    {"vint", "k_vint", g, 256, {B("I1"), B("I2"), B("O1"), I(n)}, {{"O1", n * 4}}},
    {"float_seq", "k_float", g, 256, {B("F1"), B("F2"), B("O1"), B("O2"), B("O3"), I(n)}, {{"O1", n * 4}, {"O2", n * 4}, {"O3", n * 4}}},
    {"float_spec", "k_float", g, 256, {B("F3"), B("F2"), B("O1"), B("O2"), B("O3"), I(n)}, {{"O1", n * 4}, {"O2", n * 4}, {"O3", n * 4}}},
    {"mem", "k_mem", g, 256, {B("BY"), B("BY"), B("BY"), B("BY"), B("F1"), B("F2"), B("O1"), B("O2"), B("O3"), B("O4"), B("O5"), I(n)},
      {{"O1", n * 4}, {"O2", n * 8}, {"O3", n * 16}, {"O4", n}, {"O5", n * 2}}},
    {"lds2", "k_lds2", g, 256, {B("F1"), B("O1"), I(n)}, {{"O1", n * 4}}},
    {"transc", "k_transc", g, 256, {B("F2"), B("O1"), I(n)}, {{"O1", n * 24}}},
    {"libm_a", "k_libm", g, 256, {B("F2"), B("F3"), B("O1"), I(n)}, {{"O1", n * 16}}},
    {"libm_b", "k_libm", g, 256, {B("F3"), B("F2"), B("O1"), I(n)}, {{"O1", n * 16}}},
    {"lane", "k_lane", g, 256, {B("I1"), B("O1"), I(n)}, {{"O1", n * 8}}},
    {"atomic", "k_atomic", g, 256, {B("I1"), B("O1"), B("O2"), B("O3"), B("O4"), B("O5"), I(n)}, {{"O1", 200 * 4}, {"O2", 8 * 4}, {"O3", 4 * 4}, {"O4", 2 * 4}, {"O5", 100 * 4}}},
    {"misc", "k_misc", (n + 63) / 64, 64, {B("I1"), B("I2"), B("I2"), B("O1"), I(n)}, {{"O1", n * 32}}},
    {"libm_c", "k_libm", g, 256, {B("F3"), B("F3"), B("O1"), I(n)}, {{"O1", n * 16}}},
    {"u64", "k_u64", g, 256, {B("O1"), I(n), L(0x123456789abcdef0LL), L(0x0fedcba987654321LL), I(5)}, {{"O1", n * 8}}},
    {"u64b", "k_u64", g, 256, {B("O1"), I(n), L(5), L(0xfffffffffffffff0LL), I(63)}, {{"O1", n * 8}}},
    {"lds2p", "k_lds2p", n / 100, 100, {B("I1"), B("O1"), I(n)}, {{"O1", n * 4}}},
    {"pk", "k_pk", g, 256, {B("HF"), B("HF"), B("O1"), I(n)}, {{"O1", n * 4}}},
    {"pk2", "k_pk2", g, 256, {B("HF"), B("I2"), B("O1"), I(n)}, {{"O1", n * 20}}},
    {"hupper", "k_hupper", g, 256, {B("I1"), B("I2"), B("O1"), I(n)}, {{"O1", n * 24}}},
    {"dynlds", "k_dynlds", 40, 256, {B("F1"), B("O1"), I(10240)}, {{"O1", 10240 * 4}}, 1024},
    {"dynlds2", "k_dynlds2", 40, 256, {B("F1"), B("O1"), I(10240)}, {{"O1", 10240 * 4}}, 1024},
    {"half", "k_half", g, 256, {B("HF"), B("HF"), B("O1"), B("O2"), I(n)}, {{"O1", n * 2}, {"O2", n * 4}}},
  };
  int fails = 0;
  for (auto& c : cases) {
    if (only && c.name != only) continue;
    hipFunction_t f; hipError_t e = hipModuleGetFunction(&f, mod, c.kern.c_str());
    if (e != hipSuccess) { printf("%-12s SKIP (no kernel %s)\n", c.name.c_str(), c.kern.c_str()); continue; }
    for (auto& kv : dev) init_buf(kv.first);
    std::vector<void*> ptrs; std::vector<long long> iv(c.args.size()); std::vector<float> fv(c.args.size()); std::vector<void*> pv(c.args.size());
    std::vector<int> i32(c.args.size());
    for (size_t k = 0; k < c.args.size(); k++) {
      auto& a = c.args[k];
      if (a.t == 'b') { pv[k] = dev[a.b]; ptrs.push_back(&pv[k]); }
      else if (a.t == 'i') { i32[k] = (int)a.i; ptrs.push_back(&i32[k]); }
      else if (a.t == 'l') { iv[k] = a.i; ptrs.push_back(&iv[k]); }
      else { fv[k] = a.f; ptrs.push_back(&fv[k]); }
    }
    e = hipModuleLaunchKernel(f, c.grid, 1, 1, c.block, 1, 1, c.shm, 0, ptrs.data(), nullptr);
    if (e != hipSuccess) { printf("%-12s LAUNCH FAILED %d\n", c.name.c_str(), (int)e); fails++; continue; }
    CK(hipDeviceSynchronize());
    for (auto& d : c.dumps) {
      std::vector<char> h(d.second); CK(hipMemcpy(h.data(), dev[d.first], d.second, hipMemcpyDeviceToHost));
      std::string path = od + "/" + c.name + "." + d.first + ".bin"; FILE* fo = fopen(path.c_str(), "wb"); fwrite(h.data(), 1, h.size(), fo); fclose(fo);
    }
    printf("%-12s ok\n", c.name.c_str());
  }
  return fails ? 1 : 0;
}
