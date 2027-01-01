// Round 2 host: runs the warp-primitive test cases on either vendor through the *driver* API and
// writes each case's output buffer to <outdir>/<case>.bin, so the two vendors' outputs can be
// compared byte for byte.
//   NVIDIA (A10G):  nvcc -O2 -o xvhost host/xvhost.cpp -lcuda     ./xvhost kernels.ptx outdir [case...]
//   AMD (gfx1030):  hipcc -O2 -o xvhost host/xvhost.cpp          ./xvhost kernels.co  outdir [case...]
// The kernel module is PTX text on NVIDIA (JIT'd by the driver) and the translated code object on AMD.
// Every kernel has the signature (const u32* in, u32* out, u32 n, u32 arg).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <fstream>
#include <iterator>
#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define XV_AMD 1
#include <hip/hip_runtime.h>
#define VENDOR "amd"
#define GPU_ERR hipError_t
#define GPU_OK hipSuccess
#define gpuMalloc(p, n) hipMalloc((void**)(p), n)
#define gpuMemcpyHtoD(d, h, n) hipMemcpy(d, h, n, hipMemcpyHostToDevice)
#define gpuMemcpyDtoH(h, d, n) hipMemcpy(h, d, n, hipMemcpyDeviceToHost)
#define gpuMemset(d, v, n) hipMemset(d, v, n)
#define gpuFree hipFree
#define gpuSync() hipDeviceSynchronize()
#define gpuErrStr(e) hipGetErrorString(e)
typedef hipFunction_t GFn; typedef hipModule_t GMod;
#define gpuModuleLoad(m, data) hipModuleLoadData(m, data)
#define gpuGetFn(f, m, n) hipModuleGetFunction(f, m, n)
#define gpuLaunch(f, gx, gy, gz, bx, by, bz, args) hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, 0, 0, args, nullptr)
#else
#include <cuda.h>
#include <cuda_runtime.h>
#define VENDOR "nvidia"
#define GPU_ERR CUresult
#define GPU_OK CUDA_SUCCESS
#define gpuMalloc(p, n) cuMemAlloc((CUdeviceptr*)(p), n)
#define gpuMemcpyHtoD(d, h, n) cuMemcpyHtoD((CUdeviceptr)(d), h, n)
#define gpuMemcpyDtoH(h, d, n) cuMemcpyDtoH(h, (CUdeviceptr)(d), n)
#define gpuMemset(d, v, n) cuMemsetD8((CUdeviceptr)(d), v, n)
#define gpuFree(d) cuMemFree((CUdeviceptr)(d))
#define gpuSync() cuCtxSynchronize()
static const char* gpuErrStr(CUresult e) { const char* s = "?"; cuGetErrorString(e, &s); return s; }
typedef CUfunction GFn; typedef CUmodule GMod;
#define gpuModuleLoad(m, data) cuModuleLoadData(m, data)
#define gpuGetFn(f, m, n) cuModuleGetFunction(f, m, n)
#define gpuLaunch(f, gx, gy, gz, bx, by, bz, args) cuLaunchKernel(f, gx, gy, gz, bx, by, bz, 0, 0, args, nullptr)
#endif

#define CK(x) do { GPU_ERR e_ = (x); if (e_ != GPU_OK) { fprintf(stderr, "GPU error %d at %s:%d: %s\n", (int)e_, __FILE__, __LINE__, gpuErrStr(e_)); exit(3);} } while (0)

typedef uint32_t u32;
enum Out { PER_THREAD, SHFL_SWEEP, COMPACT_WARP, COMPACT_BLOCK, IN3 };
struct Case { const char* name; const char* kernel; int gx, bx, by, bz; u32 arg; Out kind; int wpt; };
// wpt = output words per thread for PER_THREAD
static const Case CASES[] = {
  {"special_b128", "k_special", 4, 128, 1, 1, 0, PER_THREAD, 8},
  {"special_b48", "k_special", 3, 48, 1, 1, 0, PER_THREAD, 8},
  {"special_b33", "k_special", 2, 33, 1, 1, 0, PER_THREAD, 8},
  {"special_3d", "k_special", 2, 8, 4, 3, 0, PER_THREAD, 8},
  {"special_b1", "k_special", 3, 1, 1, 1, 0, PER_THREAD, 8},
  {"warpid_b256", "k_warpid", 2, 256, 1, 1, 0, PER_THREAD, 3},
  {"warpid_b96", "k_warpid", 2, 96, 1, 1, 0, PER_THREAD, 3},
  {"shfl_w1", "k_shfl_sweep", 1, 128, 1, 1, 1, SHFL_SWEEP, 0},
  {"shfl_w2", "k_shfl_sweep", 1, 128, 1, 1, 2, SHFL_SWEEP, 0},
  {"shfl_w4", "k_shfl_sweep", 1, 128, 1, 1, 4, SHFL_SWEEP, 0},
  {"shfl_w8", "k_shfl_sweep", 1, 128, 1, 1, 8, SHFL_SWEEP, 0},
  {"shfl_w16", "k_shfl_sweep", 1, 128, 1, 1, 16, SHFL_SWEEP, 0},
  {"shfl_w32", "k_shfl_sweep", 1, 128, 1, 1, 32, SHFL_SWEEP, 0},
  {"shfl_f32_a5", "k_shfl_f32", 2, 64, 1, 1, 5, PER_THREAD, 4},
  {"shfl_f32_a31", "k_shfl_f32", 2, 64, 1, 1, 31, PER_THREAD, 4},
  {"raw_shfl", "k_rawshfl", 8, 128, 1, 1, 0, PER_THREAD, 8},
  {"raw_vote_g1", "k_rawvote", 4, 128, 1, 1, 1, PER_THREAD, 4},
  {"raw_vote_g2", "k_rawvote", 4, 128, 1, 1, 2, PER_THREAD, 4},
  {"raw_vote_g4", "k_rawvote", 4, 128, 1, 1, 4, PER_THREAD, 4},
  {"raw_vote_g8", "k_rawvote", 4, 128, 1, 1, 8, PER_THREAD, 4},
  {"raw_vote_g16", "k_rawvote", 4, 128, 1, 1, 16, PER_THREAD, 4},
  {"raw_vote_g32", "k_rawvote", 4, 128, 1, 1, 32, PER_THREAD, 4},
  {"warp_reduce", "k_warp_reduce", 4, 128, 1, 1, 0, PER_THREAD, 2},
  {"warp_butterfly", "k_warp_butterfly", 4, 128, 1, 1, 0, PER_THREAD, 2},
  {"warp_scan", "k_warp_scan", 4, 128, 1, 1, 0, PER_THREAD, 4},
  {"compact_warp_d1", "k_compact_warp", 4, 128, 1, 1, 1, COMPACT_WARP, 0},
  {"compact_warp_d4", "k_compact_warp", 4, 128, 1, 1, 4, COMPACT_WARP, 0},
  {"compact_warp_d7", "k_compact_warp", 4, 128, 1, 1, 7, COMPACT_WARP, 0},
  {"compact_warp_d0", "k_compact_warp", 4, 128, 1, 1, 0, COMPACT_WARP, 0},
  {"compact_block_d2", "k_compact_block", 4, 256, 1, 1, 2, COMPACT_BLOCK, 0},
  {"compact_block_d5", "k_compact_block", 4, 256, 1, 1, 5, COMPACT_BLOCK, 0},
  {"vote_d0", "k_vote", 4, 128, 1, 1, 0, PER_THREAD, 2},
  {"vote_d1", "k_vote", 4, 128, 1, 1, 1, PER_THREAD, 2},
  {"vote_d64", "k_vote", 4, 128, 1, 1, 64, PER_THREAD, 2},
  {"vote_d250", "k_vote", 4, 128, 1, 1, 250, PER_THREAD, 2},
  {"vote_d256", "k_vote", 4, 128, 1, 1, 256, PER_THREAD, 2},
  {"vote_d256_b48", "k_vote", 3, 48, 1, 1, 256, PER_THREAD, 2},
  {"vote_half_d3", "k_vote_half", 4, 128, 1, 1, 3, PER_THREAD, 3},
  {"vote_half_d128", "k_vote_half", 4, 128, 1, 1, 128, PER_THREAD, 3},
  {"vote_half_d256", "k_vote_half", 4, 128, 1, 1, 256, PER_THREAD, 3},
  {"div_a", "k_div_a", 4, 128, 1, 1, 0, PER_THREAD, 1},
  {"div_b", "k_div_b", 4, 128, 1, 1, 0, PER_THREAD, 1},
  {"ub_div", "k_div_ub", 4, 128, 1, 1, 0, PER_THREAD, 1},
  {"div_c", "k_div_c", 4, 128, 1, 1, 0, PER_THREAD, 2},
  {"div_exit_a1", "k_div_exit", 4, 128, 1, 1, 1, PER_THREAD, 4},
  {"div_exit_a7", "k_div_exit", 4, 128, 1, 1, 7, PER_THREAD, 4},
  {"div_exit_a20", "k_div_exit", 4, 128, 1, 1, 20, PER_THREAD, 4},
  {"div_exit_a32", "k_div_exit", 4, 128, 1, 1, 32, PER_THREAD, 4},
  {"match_a1", "k_match", 4, 128, 1, 1, 1, PER_THREAD, 3},
  {"match_a2", "k_match", 4, 128, 1, 1, 2, PER_THREAD, 3},
  {"match_a3", "k_match", 4, 128, 1, 1, 3, PER_THREAD, 3},
  {"match_a5", "k_match", 4, 128, 1, 1, 5, PER_THREAD, 3},
  {"match_a32", "k_match", 4, 128, 1, 1, 32, PER_THREAD, 3},
  {"match_a1000", "k_match", 4, 128, 1, 1, 1000, PER_THREAD, 3},
  {"shfl64", "k_shfl64", 4, 128, 1, 1, 0, PER_THREAD, 6},
  {"bits", "k_bits", 4, 128, 1, 1, 0, PER_THREAD, 8},
  {"div_d", "k_div_d", 4, 128, 1, 1, 0, PER_THREAD, 5},
  {"syncwarp_div", "k_syncwarp_div", 4, 128, 1, 1, 0, PER_THREAD, 1},
  {"info_shfl_p48", "k_shfl_sweep", 1, 48, 1, 1, 32, SHFL_SWEEP, 0},
  {"info_shfl_p33", "k_shfl_sweep", 1, 33, 1, 1, 16, SHFL_SWEEP, 0},
  {"div_join", "k_div_join", 4, 128, 1, 1, 0, PER_THREAD, 1},
  {"div_loop", "k_div_loop", 4, 128, 1, 1, 0, PER_THREAD, 2},
  {"block_reduce_b256", "k_block_reduce", 4, 256, 1, 1, 0, PER_THREAD, 0},
  {"block_reduce_b1024", "k_block_reduce", 2, 1024, 1, 1, 0, PER_THREAD, 0},
  {"block_scan_b256", "k_block_scan", 4, 256, 1, 1, 0, PER_THREAD, 1},
  {"block_scan_b1024", "k_block_scan", 2, 1024, 1, 1, 0, PER_THREAD, 1},
  {"shfl_half", "k_shfl_half", 4, 128, 1, 1, 0, PER_THREAD, 4},
  {"lin_scan_3d", "k_lin_scan", 3, 8, 4, 3, 0, PER_THREAD, 3},
  {"lin_scan_2d_p35", "k_lin_scan", 3, 5, 7, 1, 0, PER_THREAD, 3},
  {"lin_scan_2d_16x4", "k_lin_scan", 2, 16, 4, 1, 0, PER_THREAD, 3},
  {"div_warp", "k_div_warp", 4, 128, 1, 1, 0, PER_THREAD, 1},
  {"div_warp_b96", "k_div_warp", 3, 96, 1, 1, 0, PER_THREAD, 1},
  {"hang_div_full", "k_info_div_full", 4, 128, 1, 1, 0, PER_THREAD, 1},
  {"redux", "k_redux", 4, 128, 1, 1, 0, PER_THREAD, 10},
  {"syncwarp", "k_syncwarp", 4, 128, 1, 1, 0, PER_THREAD, 1},
};

static uint32_t lcg = 0x12345678u;
static u32 rnd() { lcg = lcg * 1664525u + 1013904223u; return lcg; }
static uint64_t fnv(const void* p, size_t n) {
  const uint8_t* b = (const uint8_t*)p; uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: xvhost module outdir [case...]\n"); return 1; }
#ifdef XV_AMD
  CK(hipSetDevice(0));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 0));
  printf("vendor=%s device=%s (%s) wave=%d\n", VENDOR, prop.name, prop.gcnArchName, prop.warpSize);
  if (strncmp(prop.gcnArchName, "gfx1030", 7) != 0) { fprintf(stderr, "refusing: not gfx1030\n"); return 4; }
#else
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  char nm[128]; cuDeviceGetName(nm, 128, dev); int maj, mnr; cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev); cuDeviceGetAttribute(&mnr, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  printf("vendor=%s device=%s (sm_%d%d)\n", VENDOR, nm, maj, mnr);
#endif
  // argv[1]: one or more module files separated by commas (each loaded as its own module)
  std::vector<GMod> mods; std::vector<std::vector<char>> imgs;
  { std::string l = argv[1]; size_t p0 = 0; while (p0 <= l.size()) { size_t p1 = l.find(',', p0); if (p1 == std::string::npos) p1 = l.size();
      std::ifstream fi(l.substr(p0, p1 - p0), std::ios::binary); if (!fi) { fprintf(stderr, "cannot open %s\n", l.substr(p0, p1 - p0).c_str()); return 1; }
      imgs.emplace_back((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>()); imgs.back().push_back(0);
      GMod m; CK(gpuModuleLoad(&m, imgs.back().data())); mods.push_back(m); p0 = p1 + 1; } }
  std::string outdir = argv[2];
  int ran = 0, failed = 0;
  for (const Case& c : CASES) {
    if (argc <= 3 && !strncmp(c.name, "hang_", 5)) continue;   // cases known to deadlock a vendor: only when named explicitly
    if (argc > 3) { bool want = false; for (int a = 3; a < argc; a++) { size_t L = strlen(argv[a]); bool star = L && argv[a][L - 1] == '*'; want = want || (star ? !strncmp(c.name, argv[a], L - 1) : !strcmp(c.name, argv[a])); } if (!want) continue; }
    GFn fn;
    GPU_ERR ge = (GPU_ERR)1;
    for (GMod m : mods) { ge = gpuGetFn(&fn, m, c.kernel); if (ge == GPU_OK) break; }
    if (ge != GPU_OK) { printf("%-18s SKIP (kernel %s not in module)\n", c.name, c.kernel); continue; }
    u32 tpb = c.bx * c.by * c.bz, total = c.gx * tpb;
    size_t nin = (size_t)total * 3 + 64, nout;
    switch (c.kind) {
      case PER_THREAD: nout = c.wpt ? (size_t)total * c.wpt : (size_t)c.gx * 2; break;
      case SHFL_SWEEP: nout = (size_t)total * 160; break;
      case COMPACT_WARP: nout = (size_t)(total / 32) * 33; break;
      case COMPACT_BLOCK: nout = (size_t)c.gx * (tpb + 1); break;
      default: nout = total;
    }
    std::vector<u32> in(nin), out(nout);
    lcg = 0x12345678u ^ (u32)(fnv(c.name, strlen(c.name)));
    for (auto& v : in) v = rnd();
    if (!strcmp(c.kernel, "k_rawshfl")) {          // b: offsets/lanes incl. >31 and junk high bits; c: clamp + segmask + junk
      for (u32 i = 0; i < total; i++) {
        u32 r = rnd(); u32 b = r & 63; if ((r >> 8) % 16 == 0) b |= (rnd() & 0xffffffe0u);
        in[total + i] = b;
        u32 cl = rnd(); u32 cv = cl & 31, sm = (cl >> 5) & 31; u32 junk = (cl >> 10) << 13;
        if ((cl >> 28) % 4 == 0) { cv = 31; }        // common CUDA forms: segmask in bits 12:8
        if ((cl >> 28) % 4 == 1) { sm = 0; }
        in[2 * total + i] = cv | (sm << 8) | ((cl >> 30) ? 0 : junk);
      }
    }
    u32 *din, *dout;
    CK(gpuMalloc(&din, nin * 4)); CK(gpuMalloc(&dout, nout * 4));
    CK(gpuMemcpyHtoD(din, in.data(), nin * 4));
    CK(gpuMemset(dout, 0xCD, nout * 4));
    u32 n = total, arg = c.arg;
    void* args[] = { &din, &dout, &n, &arg };
    GPU_ERR le = gpuLaunch(fn, c.gx, 1, 1, c.bx, c.by, c.bz, args);
    if (le == GPU_OK) le = gpuSync();
    if (le != GPU_OK) { printf("%-18s LAUNCH FAILED: %s\n", c.name, gpuErrStr(le)); failed++; exit(5); }
    CK(gpuMemcpyDtoH(out.data(), dout, nout * 4));
    int viol = 0;
#ifdef XV_AMD
    for (GMod m : mods) {      // membermask check mode: translated code records PTX-precondition violations here
      hipDeviceptr_t gp; size_t gsz;
      if (hipModuleGetGlobal(&gp, &gsz, m, "__xv_warp_violation") == hipSuccess) {
        int v = 0; CK(hipMemcpyDtoH(&v, gp, 4)); viol |= v; int z = 0; CK(hipMemcpyHtoD(gp, &z, 4));
      }
    }
#endif
    std::string path = outdir + "/" + c.name + ".bin";
    FILE* f = fopen(path.c_str(), "wb"); fwrite(out.data(), 4, nout, f); fclose(f);
    printf("%-18s words=%-7zu fnv=%016llx%s\n", c.name, nout, (unsigned long long)fnv(out.data(), nout * 4), viol ? "  MEMBERMASK-VIOLATION" : "");
    gpuFree(din); gpuFree(dout);
    ran++;
  }
  printf("ran %d cases\n", ran);
  return failed ? 1 : 0;
}
