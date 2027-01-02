// Round 23 (ptxhyb), patch 0051: the PTX hybrid (include/vgpu/exec/ptx_hybrid.inc, docs/ptx-hybrid.md) against the interpreter.
//
// Every case runs one launch three times in one process, each in a fresh memory: with VGPU_TURBO_PTXHYB=0 (the interpreter), then
// with the hybrid on twice. Under `vgpu-enterprise --mode turbo` the first hybrid launch of each kernel is the CHECKED one (every
// translated instruction run both ways and compared, the interpreter's result kept) and the later ones run the translated code; in
// simple mode all three are the interpreter (the test is registered both ways). All three must give the same bytes. Patch 0031/0039/
// 0040's host kernels are off (VGPU_TURBO_PTX_KERNELS=0), so the hybrid gets the ggml kernels they would take. The launch log
// (VGPU_TURBO_PTXHYB_LOG) says whether a launch ran translated code and how many instructions ran inline; in turbo with a pack (or the
// JIT) every hybrid launch must have, in simple mode none may.
//
// The kernels: ggml-cuda's k_bin_bcast mul/add, rms_norm_f32<1024/256> (rsqrt.approx, div.approx: call-outs), scale_f32 and
// convert_unary half<->float (cvt.rn.f16.f32: a call-out) as Ollama v0.21.0's cuda_v13 library has them (ggml_elem.ptx.inc), its
// mul_mat_vec_q<Q8_0> in both forms (ggml_mmvq_q8_0.ptx.inc; the fused one has ex2.approx and div), a PyTorch inductor (Triton)
// element-wise kernel (triton_add_mul_relu.ptx.inc), and kernels written for the SIMT rules: a data-dependent loop that leaves lanes
// diverged, an if/else, bar.sync with shared memory, shfl.down with its predicate, max.NaN; every warp of a block loading, adding one
// to and storing one word (the store gate decides the answer); one lane looping 3,000 times while the others wait at a higher pc (the
// starvation rule); a guarded first write that leaves lanes out (the register's zeroing); and the check itself, which must catch a
// deliberately wrong result (VGPU_TURBO_PTXHYB_FAULT=1) and turn the kernel's translation off.
//
// Tools: `test_turbo_ptx_hybrid pack <out.cpp> [file.ptx ...]` writes the source of a pack (every kernel of the test's PTX, or of the
// files given; the build compiles the test's one into ptxhyb_test_pack), `coverage <file.ptx>...` prints each kernel's static share
// of inline instructions and the forms left to call-outs, `bench <case> <variant 0|1|2> <reps>` times one variant (0 interpreter, 1 translated, 2 hand-written paths) (scripts/r23/ptxhyb_ab.py).
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

#include <unistd.h>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

// The emitter alone, for `pack` and `coverage`.
#define PTXHYB_EMITTER_ONLY 1
namespace vgpu::exec::gen {
#include "vgpu/exec/ptx_hybrid.inc"
}
#undef PTXHYB_EMITTER_ONLY

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

const char* kElemPtx =
#include "ggml_elem.ptx.inc"
    ;
const char* kMmvqPtx =
#include "ggml_mmvq_q8_0.ptx.inc"
    ;
const char* kTritonPtx =
#include "triton_add_mul_relu.ptx.inc"
    ;

const char* kSimtPtx = R"PTX(.version 8.0
.target sm_80
.address_size 64
.visible .entry simt_mix(.param .u64 out, .param .u64 in)
{
  .reg .pred %p<4>;
  .reg .b32 %r<20>;
  .reg .f32 %f<12>;
  .reg .b64 %rd<8>;
  .shared .align 4 .b8 sm[512];
  ld.param.u64 %rd1, [out];
  ld.param.u64 %rd2, [in];
  cvta.to.global.u64 %rd1, %rd1;
  cvta.to.global.u64 %rd2, %rd2;
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mad.lo.s32 %r4, %r2, %r3, %r1;
  mul.wide.u32 %rd3, %r4, 4;
  add.s64 %rd4, %rd2, %rd3;
  ld.global.f32 %f1, [%rd4];
  and.b32 %r5, %r1, 7;
  mov.f32 %f2, 0f00000000;
  mov.u32 %r6, 0;
$Lloop:
  setp.ge.u32 %p1, %r6, %r5;
  @%p1 bra $Ldone;
  fma.rn.f32 %f2, %f1, 0f3F000000, %f2;
  add.f32 %f1, %f1, 0f3F800000;
  add.s32 %r6, %r6, 1;
  bra.uni $Lloop;
$Ldone:
  setp.lt.u32 %p2, %r1, 16;
  @%p2 bra $Lthen;
  mul.ftz.f32 %f2, %f2, 0f40000000;
  bra.uni $Ljoin;
$Lthen:
  sub.f32 %f2, %f2, 0f3F800000;
$Ljoin:
  shl.b32 %r7, %r1, 2;
  mov.u32 %r8, sm;
  add.s32 %r9, %r8, %r7;
  st.shared.f32 [%r9], %f2;
  bar.sync 0;
  add.s32 %r10, %r1, 1;
  and.b32 %r10, %r10, 127;
  shl.b32 %r11, %r10, 2;
  add.s32 %r12, %r8, %r11;
  ld.shared.f32 %f3, [%r12];
  add.f32 %f4, %f2, %f3;
  mov.b32 %r13, %f4;
  shfl.sync.down.b32 %r14|%p3, %r13, 1, 31, -1;
  mov.b32 %f5, %r14;
  max.NaN.f32 %f6, %f4, %f5;
  selp.f32 %f7, %f6, %f4, %p3;
  ex2.approx.ftz.f32 %f8, %f7;
  div.rn.f32 %f9, %f8, %f4;
  setp.gt.u32 %p2, %r1, 40;
  @%p2 mov.f32 %f10, %f9;
  add.f32 %f11, %f10, %f7;
  add.s64 %rd5, %rd1, %rd3;
  st.global.f32 [%rd5], %f11;
  ret;
}
.visible .entry every_warp_adds(.param .u64 p)
{
  .reg .b32 %r<4>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd1, [p];
  ld.global.u32 %r1, [%rd1];
  add.s32 %r1, %r1, 1;
  st.global.u32 [%rd1], %r1;
  ret;
}
.visible .entry starve(.param .u64 p)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<4>;
  .reg .pred %p<3>;
  ld.param.u64 %rd1, [p];
  mov.u32 %r1, %tid.x;
  setp.ne.u32 %p1, %r1, 0;
  @%p1 bra $Lother;
  mov.u32 %r2, 0;
$Lloop2:
  add.s32 %r2, %r2, 1;
  setp.lt.u32 %p2, %r2, 3000;
  @%p2 bra $Lloop2;
  ld.global.u32 %r3, [%rd1+4];
  st.global.u32 [%rd1], %r3;
  bra.uni $Lend;
$Lother:
  mov.u32 %r4, 7;
  st.global.u32 [%rd1+4], %r4;
$Lend:
  ret;
}
.visible .entry fault_probe(.param .u64 p)
{
  .reg .b32 %r<4>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [p];
  mov.u32 %r1, %tid.x;
  mul.wide.u32 %rd2, %r1, 4;
  add.s64 %rd3, %rd1, %rd2;
  mul.lo.s32 %r2, %r1, 3;
  add.s32 %r3, %r2, 11;
  st.global.u32 [%rd3], %r3;
  ret;
}
)PTX";

constexpr char kMul[] =
    "_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3_";
constexpr char kAdd[] =
    "_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3_";
constexpr char kRms1024[] = "_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_";
constexpr char kRms256[] = "_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_";
constexpr char kScale[] = "_Z9scale_f32PKfPfffl";
constexpr char kH2F[] = "_Z13convert_unaryI6__halffEvPKvPT0_llllll";
constexpr char kF2H[] = "_Z13convert_unaryIf6__halfEvPKvPT0_llllll";

const std::string kLog = "/tmp/test_turbo_ptx_hybrid." + std::to_string(static_cast<long>(getpid())) + ".log";
[[maybe_unused]] const int kLogSet = (std::remove(kLog.c_str()), setenv("VGPU_TURBO_PTXHYB_LOG", kLog.c_str(), 1),
                                      setenv("VGPU_TURBO_PTX_KERNELS", "0", 1),
                                      // (every launch after the check translated; the measured rule has its own test, which unsets it)
                                      setenv("VGPU_TURBO_PTXHYB_RULE", "always", 1));

bool turbo_mode() {
  const char* mode = std::getenv("VGPU_ENTERPRISE_MODE");
  const char* opt = std::getenv("VGPU_TURBO_CPU");
  return mode && std::strcmp(mode, "turbo") == 0 && !(opt && std::strcmp(opt, "0") == 0);
}
// Whether translated code is expected: turbo, and a pack that exists or the JIT with a compiler.
bool expect_hybrid() {
  if (!turbo_mode()) return false;
  if (const char* p = std::getenv("VGPU_TURBO_PTXHYB_PACK"); p && access(p, R_OK) == 0) return true;
  const char* j = std::getenv("VGPU_TURBO_PTXHYB_JIT");
  if (!j || !*j || std::strcmp(j, "0") == 0) return false;
  const char* cxx = std::getenv("VGPU_TURBO_PTXHYB_CXX");
  return std::system((std::string(cxx && *cxx ? cxx : "c++") + " --version > /dev/null 2>&1").c_str()) == 0;
}

std::map<const char*, ptx::Module>& modules() {
  static std::map<const char*, ptx::Module> m;
  return m;
}
const ptx::Module& module(const char* text) {
  auto& mods = modules();
  auto it = mods.find(text);
  if (it == mods.end()) it = mods.emplace(text, ptx::parse(text)).first;
  return it->second;
}
const ptx::EntryFn& entry(const char* text, const std::string& name) {
  for (const auto& e : module(text).entries)
    if (e.name == name) return e;
  for (const auto& e : module(text).entries)
    if (e.name.find(name) != std::string::npos) return e;
  throw vtest::Failure("no entry " + name);
}

struct Rng {
  uint64_t x;
  uint32_t next() {
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    return static_cast<uint32_t>(x >> 16);
  }
};
template <typename T>
std::vector<uint8_t> bytes_of(const T& v) {
  std::vector<uint8_t> b(sizeof v);
  std::memcpy(b.data(), &v, sizeof v);
  return b;
}
struct U3 {
  uint32_t mp, l, d;
};
U3 fastdiv(uint32_t d) {   // ggml's init_fastdiv_values
  uint32_t l = 0;
  while (l < 32 && (uint64_t{1} << l) < d) ++l;
  return {static_cast<uint32_t>((uint64_t{1} << 32) * ((uint64_t{1} << l) - d) / d + 1), l, d};
}
uint32_t odd_float(Rng& r, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint32_t kOdd[] = {0x7FC00000, 0x7F800001, 0x7F800000, 0xFF800000, 0x00000000, 0x80000000, 0x00000001,
                                        0x807FFFFF, 0x7F7FFFFF, 0x00800000, 0x477FF000, 0x477FEFFF, 0x33000000, 0x33000001, 0x38800000};
    return kOdd[r.next() % 15];
  }
  return std::bit_cast<uint32_t>(std::ldexp(1.0f + static_cast<float>(r.next() % 100000) / 100000.0f, int(r.next() % 20) - 10) *
                                 (r.next() % 4 ? 1.0f : -1.0f));
}
uint64_t put(MemoryManager& mem, const std::vector<uint32_t>& v) {
  const uint64_t a = mem.alloc(4 * v.size() + 256);
  mem.write(a, v.data(), 4 * v.size());
  return a;
}
std::vector<uint32_t> floats(Rng& r, size_t n, uint32_t odd) {
  std::vector<uint32_t> v(n);
  for (auto& e : v) e = odd_float(r, odd);
  return v;
}

// ---- one case: a fresh memory with the case's data, the launch, the bytes compared after it ----
struct Launch {
  const char* ptx = nullptr;
  std::string kernel;
  LaunchConfig cfg;
  std::vector<std::vector<uint8_t>> args;
  uint64_t out = 0, out_len = 0;
};
using Build = std::function<Launch(MemoryManager&)>;

struct LogLine {
  int hyb = 0, sample = -1;
  uint64_t instr = 0, inl = 0, callouts = 0;
};
std::vector<LogLine> read_log() {
  std::vector<LogLine> v;
  std::ifstream f(kLog);
  std::string line;
  auto num = [&](const std::string& key) -> uint64_t {
    const size_t at = line.find("\"" + key + "\":");
    return at == std::string::npos ? 0 : std::strtoull(line.c_str() + at + key.size() + 3, nullptr, 10);
  };
  auto snum = [&](const std::string& key) -> int {
    const size_t at = line.find("\"" + key + "\":");
    return at == std::string::npos ? -1 : static_cast<int>(std::strtol(line.c_str() + at + key.size() + 3, nullptr, 10));
  };
  while (std::getline(f, line)) v.push_back({static_cast<int>(num("hyb")), snum("sample"), num("instr"), num("inline"), num("callouts")});
  return v;
}
struct Result {
  std::vector<uint8_t> out;
  exec::LaunchStats st;
  bool logged = false;
  LogLine log;
  double seconds = 0;
};
// variant 0: the interpreter (VGPU_TURBO_PTXHYB=0); 1: the hybrid.
Result run(const Build& b, int variant) {
  if (variant == 0) setenv("VGPU_TURBO_PTXHYB", "0", 1);
  else unsetenv("VGPU_TURBO_PTXHYB");
  MemoryManager mem{1ull << 30};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  Launch l = b(mem);
  const size_t before = read_log().size();
  Result r;
  const auto t0 = std::chrono::steady_clock::now();
  r.st = exec::launch(entry(l.ptx, l.kernel), l.cfg, l.args, mem, prof);
  r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  r.out.resize(l.out_len);
  mem.read(l.out, r.out.data(), r.out.size());
  const std::vector<LogLine> after = read_log();
  if (after.size() > before) r.logged = true, r.log = after.back();
  unsetenv("VGPU_TURBO_PTXHYB");
  return r;
}
void same(const Result& a, const Result& b, const std::string& what) {
  if (a.out == b.out) return;
  size_t i = 0;
  while (a.out[i] == b.out[i]) ++i;
  uint32_t va = 0, vb = 0;
  std::memcpy(&va, a.out.data() + i / 4 * 4, 4);
  std::memcpy(&vb, b.out.data() + i / 4 * 4, 4);
  char m[128];
  std::snprintf(m, sizeof m, ": interpreter 0x%08x, hybrid 0x%08x at word %zu", va, vb, i / 4);
  throw vtest::Failure(what + m);
}
// The three runs; returns the share of the last run's warp instructions that ran inline.
double three_ways(const Build& b, const std::string& what) {
  Result a, h1, h2;
  try {
    a = run(b, 0), h1 = run(b, 1), h2 = run(b, 1);
  } catch (const std::exception& e) {
    throw vtest::Failure(what + ": " + e.what());
  }
  VCHECK(a.st.instructions > 0);
  same(a, h1, what + " (checked launch)");
  same(a, h2, what);
  if (a.st.instructions != h2.st.instructions) throw vtest::Failure(what + ": the instruction count differs");
  if (!turbo_mode()) {
    if (h1.logged || h2.logged) throw vtest::Failure(what + ": simple mode logged a hybrid launch");
    return 0;
  }
  if (expect_hybrid() && (!h2.logged || !h2.log.hyb || h2.log.inl == 0)) throw vtest::Failure(what + ": no translated code ran");
  return h2.log.instr ? static_cast<double>(h2.log.inl) / static_cast<double>(h2.log.instr) : 0.0;
}

// ---- k_bin_bcast, rms_norm, scale, convert_unary (the builders of test_turbo_ptx_elem.cpp) ----
Build bin_case(bool mul, uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t ne3, uint32_t ne10, uint32_t ne11, uint32_t ne12, uint32_t ne13,
               bool in_place, uint32_t gx_cap, uint32_t odd, uint64_t seed) {
  return [=](MemoryManager& mem) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 3};
    const uint64_t n = uint64_t{ne0} * ne1 * ne2 * ne3, n1 = uint64_t{ne10} * ne11 * ne12 * ne13;
    const uint64_t s0 = put(mem, floats(r, n, odd)), s1 = put(mem, floats(r, n1, odd));
    const uint64_t d = in_place ? s0 : put(mem, std::vector<uint32_t>(n + 64, 0xA5A5A5A5u));
    const uint32_t s01 = ne0, s02 = ne0 * ne1, s03 = s02 * ne2, s11 = ne10, s12 = ne10 * ne11, s13 = s12 * ne12;
    const U3 fz = fastdiv(ne3), f10 = fastdiv(ne10), f11 = fastdiv(ne11), f12 = fastdiv(ne12), f13 = fastdiv(ne13);
    Launch l;
    l.ptx = kElemPtx;
    l.kernel = mul ? kMul : kAdd;
    const uint32_t bx = std::min<uint32_t>(ne0, 128), by = std::min<uint32_t>(ne1, 128 / bx), bz = std::min<uint32_t>({ne2 * ne3, 128 / bx / by, 64});
    uint32_t gx = (ne0 + bx - 1) / bx;
    if (gx_cap) gx = std::min(gx, gx_cap);
    l.cfg.block = {bx, by, bz};
    l.cfg.grid = {gx, (ne1 + by - 1) / by, (ne2 * ne3 + bz - 1) / bz};
    l.args = {bytes_of(s0), bytes_of(s1), bytes_of(d), bytes_of(ne0), bytes_of(ne1), bytes_of(ne2), bytes_of(fz), bytes_of(f10),
              bytes_of(f11), bytes_of(f12), bytes_of(f13), bytes_of(s01), bytes_of(s02), bytes_of(s03), bytes_of(s01), bytes_of(s02),
              bytes_of(s03), bytes_of(s11), bytes_of(s12), bytes_of(s13), bytes_of(s1)};
    l.out = d;
    l.out_len = 4 * (n + (in_place ? 0 : 64));
    return l;
  };
}
Build rms_case(uint32_t B, int32_t ncols, uint32_t rows, uint32_t chans, uint32_t samples, bool in_place, uint32_t odd, uint64_t seed) {
  return [=](MemoryManager& mem) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 5};
    const uint64_t n = uint64_t(ncols) * rows * chans * samples;
    const uint64_t x = put(mem, floats(r, n, odd)), w = put(mem, floats(r, uint64_t(ncols), odd));
    const uint64_t d = in_place ? x : put(mem, std::vector<uint32_t>(n + 64, 0xA5A5A5A5u));
    const int64_t sr = ncols, sc = sr * rows, ss = sc * chans, zero = 0;
    const float eps = 1e-6f;
    const U3 fcol = fastdiv(uint32_t(ncols)), f1 = fastdiv(1);
    const uint64_t null = 0;
    Launch l;
    l.ptx = kElemPtx;
    l.kernel = B == 1024 ? kRms1024 : kRms256;
    l.cfg.block = {B, 1, 1};
    l.cfg.grid = {rows, chans, samples};
    l.args = {bytes_of(x),    bytes_of(d),    bytes_of(ncols), bytes_of(sr), bytes_of(sc), bytes_of(ss), bytes_of(eps), bytes_of(w),
              bytes_of(zero), bytes_of(zero), bytes_of(zero),  bytes_of(fcol), bytes_of(f1), bytes_of(f1), bytes_of(f1), bytes_of(null),
              bytes_of(zero), bytes_of(zero), bytes_of(zero),  bytes_of(f1), bytes_of(f1), bytes_of(f1), bytes_of(f1)};
    l.out = d;
    l.out_len = 4 * (n + (in_place ? 0 : 64));
    return l;
  };
}
Build scale_case(int64_t n, uint32_t block, uint32_t grid, uint32_t odd, uint64_t seed) {
  return [=](MemoryManager& mem) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 9};
    const uint64_t x = put(mem, floats(r, uint64_t(n), odd));
    const uint64_t d = put(mem, std::vector<uint32_t>(uint64_t(n) + 64, 0xA5A5A5A5u));
    const float sc = 0.125f, bias = -0.75f;
    Launch l;
    l.ptx = kElemPtx;
    l.kernel = kScale;
    l.cfg.block = {block, 1, 1};
    l.cfg.grid = {grid, 1, 1};
    l.args = {bytes_of(x), bytes_of(d), bytes_of(sc), bytes_of(bias), bytes_of(n)};
    l.out = d;
    l.out_len = 4 * (uint64_t(n) + 64);
    return l;
  };
}
Build cvt_case(bool h2f, int64_t ne00, int64_t ne01, int64_t ne02, uint32_t block, uint64_t seed) {
  return [=](MemoryManager& mem) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 11};
    const uint64_t n = uint64_t(ne00 * ne01 * ne02);
    std::vector<uint32_t> src;
    if (h2f) {
      std::vector<uint16_t> h(n);
      for (uint64_t i = 0; i < n; ++i) h[i] = static_cast<uint16_t>(i * 7 + seed);   // every half
      src.resize((n + 1) / 2);
      std::memcpy(src.data(), h.data(), 2 * n);
    } else {
      src.resize(n);
      for (uint64_t i = 0; i < n; ++i) src[i] = i % 3 ? 0x33000000u + static_cast<uint32_t>(i * 977u + seed) % 0x14800000u : odd_float(r, 5);
    }
    const uint64_t x = put(mem, src);
    const uint64_t osz = h2f ? 4 : 2;
    const uint64_t d = mem.alloc(osz * n + 256);
    std::vector<uint8_t> f(osz * n + 256, 0xA5);
    mem.write(d, f.data(), f.size());
    const int64_t s01 = ne00, s02 = ne00 * ne01, s03 = s02 * ne02, one = 1;
    Launch l;
    l.ptx = kElemPtx;
    l.kernel = h2f ? kH2F : kF2H;
    l.cfg.block = {block, 1, 1};
    l.cfg.grid = {static_cast<uint32_t>((ne00 + block - 1) / block), static_cast<uint32_t>(ne01), static_cast<uint32_t>(ne02)};
    l.args = {bytes_of(x), bytes_of(d), bytes_of(ne00), bytes_of(ne01), bytes_of(ne02), bytes_of(s01), bytes_of(s02), bytes_of(s03)};
    (void)one;
    l.out = d;
    l.out_len = osz * n + 64;
    return l;
  };
}

// ---- mul_mat_vec_q<Q8_0> (the prototype's setup) ----
void fastdiv_values(uint32_t d, uint32_t out[3]) {
  const U3 u = fastdiv(d);
  out[0] = u.mp, out[1] = u.l, out[2] = u.d;
}
uint16_t scale_half(Rng& r, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint16_t kOdd[] = {0x7E00, 0x7C01, 0x7C00, 0xFC00, 0x0000, 0x8000, 0x0001, 0x83FF, 0x7BFF, 0xFBFF};
    return kOdd[r.next() % 10];
  }
  return static_cast<uint16_t>(((5 + r.next() % 13) << 10) | (r.next() & 0x3FF) | (r.next() % 16 == 0 ? 0x8000 : 0));
}
Build mmvq_case(bool fusion, uint32_t ncols, uint32_t rows, uint32_t chan, uint32_t odd, uint64_t seed) {
  return [=](MemoryManager& mem) {
    const uint32_t n = ncols / 32;
    Rng r{seed * 0x9E3779B97F4A7C15ull + 1};
    const uint64_t x_blocks = uint64_t{chan} * rows * n, y_blocks = uint64_t{chan} * n, out_elems = uint64_t{chan} * rows;
    std::vector<uint8_t> x(x_blocks * 34 + 64);
    for (uint64_t b = 0; b < x_blocks; ++b) {
      const uint16_t d = scale_half(r, odd);
      std::memcpy(x.data() + b * 34, &d, 2);
      for (int i = 0; i < 32; ++i) x[b * 34 + 2 + i] = static_cast<uint8_t>(r.next() % 7 == 0 ? (r.next() & 1 ? 0x80 : 0x7F) : r.next());
    }
    std::vector<uint8_t> y(y_blocks * 36 + 64);
    for (uint64_t b = 0; b < y_blocks; ++b) {
      const uint16_t d = scale_half(r, odd), sm = static_cast<uint16_t>(r.next());
      std::memcpy(y.data() + b * 36, &d, 2);
      std::memcpy(y.data() + b * 36 + 2, &sm, 2);
      for (int i = 0; i < 32; ++i) y[b * 36 + 4 + i] = static_cast<uint8_t>(r.next() % 5 == 0 ? (r.next() & 1 ? 0x80 : 0x7F) : r.next());
    }
    auto putb = [&](const void* p, uint64_t len) {
      const uint64_t a = mem.alloc(len + 64);
      mem.write(a, p, len);
      return a;
    };
    const uint64_t px = putb(x.data(), x.size()), py = putb(y.data(), y.size());
    Launch l;
    l.ptx = kMmvqPtx;
    l.kernel = fusion ? "Lb1EE" : "Lb0EE";
    l.out_len = out_elems * 4;
    l.out = mem.alloc(l.out_len + 64);
    std::vector<uint8_t> fill(l.out_len + 64, 0xA5);
    mem.write(l.out, fill.data(), fill.size());
    uint64_t gate = 0;
    if (fusion) gate = putb(x.data(), x.size());   // (a gate matrix: the fused path's ex2/div run)
    struct Fusion {
      uint64_t x_bias, gate, gate_bias;
      uint32_t glu_op, pad;
    } fu{0, gate, 0, 0, 0};
    uint32_t nchan_y[3], chan_ratio[3], sample_ratio[3];
    fastdiv_values(chan, nchan_y);
    fastdiv_values(1, chan_ratio);
    fastdiv_values(1, sample_ratio);
    const uint64_t pdst = l.out;
    l.args = {bytes_of(px), bytes_of(py), bytes_of(uint64_t{0}), bytes_of(fu), bytes_of(pdst), bytes_of(ncols), bytes_of(nchan_y),
              bytes_of(n), bytes_of(n), bytes_of(rows), bytes_of(chan_ratio), bytes_of(static_cast<uint32_t>(rows * n)), bytes_of(n),
              bytes_of(rows), bytes_of(sample_ratio), bytes_of(static_cast<uint32_t>(chan * rows * n)),
              bytes_of(static_cast<uint32_t>(chan * n)), bytes_of(static_cast<uint32_t>(chan * rows))};
    l.cfg.grid = {rows, chan, 1};
    l.cfg.block = {32, 4, 1};
    return l;
  };
}
// ---- the inductor kernel: out = relu(x + 2 y); its mask is the constant 1000003 (xnumel), so N is that ----
Build triton_case(uint32_t N, uint64_t seed) {
  return [=](MemoryManager& mem) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 3};
    const uint64_t px = put(mem, floats(r, N, 7)), py = put(mem, floats(r, N, 7));
    Launch l;
    l.ptx = kTritonPtx;
    l.kernel = "triton_poi";
    l.out_len = uint64_t{N} * 4;
    l.out = put(mem, std::vector<uint32_t>(N, 0xA5A5A5A5u));
    l.args = {bytes_of(px), bytes_of(py), bytes_of(l.out), bytes_of(N), bytes_of(uint64_t{0}), bytes_of(uint64_t{0})};
    l.cfg.grid = {(N + 1023) / 1024, 1, 1};
    l.cfg.block = {128, 1, 1};
    return l;
  };
}

// ---- the SIMT kernels ----
Build simt_case(uint32_t blocks, uint64_t seed) {
  return [=](MemoryManager& mem) {
    Rng r{seed};
    const uint32_t n = blocks * 128;
    Launch l;
    l.ptx = kSimtPtx;
    l.kernel = "simt_mix";
    const uint64_t pin = put(mem, floats(r, n, 6));
    l.out = put(mem, std::vector<uint32_t>(n, 0));
    l.out_len = uint64_t{n} * 4;
    l.cfg.grid = {blocks, 1, 1};
    l.cfg.block = {128, 1, 1};
    l.args = {bytes_of(l.out), bytes_of(pin)};
    return l;
  };
}
Build word_case(const char* kernel, uint32_t blocks, uint32_t threads) {
  return [=](MemoryManager& mem) {
    Launch l;
    l.ptx = kSimtPtx;
    l.kernel = kernel;
    l.out = put(mem, std::vector<uint32_t>(64, 0));
    l.out_len = 4 * 64;
    l.cfg.grid = {blocks, 1, 1};
    l.cfg.block = {threads, 1, 1};
    l.args = {bytes_of(l.out)};
    return l;
  };
}

void report(const char* what, double inl) {
  if (turbo_mode()) std::printf("  %s: %.1f%% of warp instructions inline\n", what, 100.0 * inl);
}

int tool(int argc, char** argv);

}  // namespace

VTEST(ggml_elementwise_kernels_give_the_interpreters_bytes) {
  uint64_t seed = 1;
  report("k_bin_bcast mul", three_ways(bin_case(true, 1024, 7, 1, 1, 1024, 1, 1, 1, false, 0, 0, seed++), "bin mul"));
  three_ways(bin_case(false, 1024, 7, 1, 1, 1024, 7, 1, 1, false, 0, 0, seed++), "bin add");
  three_ways(bin_case(true, 2048, 5, 3, 1, 2048, 5, 3, 1, false, 0, 5, seed++), "bin mul odd");
  three_ways(bin_case(false, 64, 9, 4, 2, 64, 1, 4, 1, false, 0, 0, seed++), "bin add broadcast");
  three_ways(bin_case(true, 1000, 3, 1, 1, 1, 1, 1, 1, false, 0, 0, seed++), "bin scalar per row");
  three_ways(bin_case(true, 4096, 2, 1, 1, 4096, 1, 1, 1, false, 3, 3, seed++), "bin strided loop");
  three_ways(bin_case(false, 576, 31, 1, 1, 576, 31, 1, 1, true, 0, 0, seed++), "bin add in place");
  report("rms_norm<1024>", three_ways(rms_case(1024, 2048, 7, 1, 1, false, 0, seed++), "rms 1024"));
  three_ways(rms_case(1024, 1500, 3, 1, 1, false, 7, seed++), "rms 1024 tail odd");
  three_ways(rms_case(1024, 100, 4, 1, 1, false, 0, seed++), "rms fewer columns than threads");
  report("rms_norm<256>", three_ways(rms_case(256, 576, 31, 1, 1, false, 0, seed++), "rms 256"));
  three_ways(rms_case(256, 200, 5, 1, 2, true, 5, seed++), "rms 256 in place");
  report("scale_f32", three_ways(scale_case(100003, 256, 391, 6, seed++), "scale"));
  three_ways(scale_case(5000, 256, 3, 0, seed++), "scale strided");
  report("convert_unary half->float", three_ways(cvt_case(true, 70000, 3, 1, 256, seed++), "cvt h2f"));
  report("convert_unary float->half", three_ways(cvt_case(false, 70000, 3, 1, 256, seed++), "cvt f2h"));
  three_ways(cvt_case(false, 577, 5, 2, 128, seed++), "cvt f2h tail");
}

VTEST(mmvq_both_forms_give_the_interpreters_bytes) {
  uint64_t seed = 1;
  report("mul_mat_vec_q", three_ways(mmvq_case(false, 1024, 5, 1, 0, seed++), "mmvq 1024x5"));
  three_ways(mmvq_case(false, 1056, 7, 1, 9, seed++), "mmvq 1056 odd");
  three_ways(mmvq_case(false, 96, 3, 2, 2, seed++), "mmvq 96 two channels");
  three_ways(mmvq_case(false, 4224, 24, 1, 60, seed++), "mmvq 4224");
  report("mul_mat_vec_q fused", three_ways(mmvq_case(true, 2048, 6, 1, 0, seed++), "mmvq fused"));
}

VTEST(inductor_kernel_gives_the_interpreters_bytes) {
  report("inductor relu(x+2y)", three_ways(triton_case(1000003, 1), "inductor 1000003"));
  three_ways(triton_case(1000003, 2), "inductor seed 2");
}

VTEST(simt_rules_are_the_interpreters) {
  report("simt_mix", three_ways(simt_case(5, 1), "simt_mix"));
  three_ways(simt_case(1, 2), "simt_mix one block");
  // the store gate: every warp of a block loads, adds one and stores one word
  three_ways(word_case("every_warp_adds", 1, 256), "every_warp_adds 8 warps");
  // (blocks on different host threads race for the one word in the interpreter too: one host thread makes the answer a fact)
  setenv("VGPU_THREADS", "1", 1);
  three_ways(word_case("every_warp_adds", 3, 64), "every_warp_adds 3 blocks");
  unsetenv("VGPU_THREADS");
  // the starvation rule
  three_ways(word_case("starve", 1, 32), "starve");
}

VTEST(one_host_thread_gives_the_same_bytes) {
  setenv("VGPU_THREADS", "1", 1);
  three_ways(bin_case(true, 2048, 9, 1, 1, 2048, 1, 1, 1, false, 0, 4, 77), "bin mul one thread");
  three_ways(triton_case(1000003, 78), "inductor one thread");
  unsetenv("VGPU_THREADS");
}

VTEST(the_check_catches_a_wrong_result) {
  // VGPU_TURBO_PTXHYB_FAULT=1 flips a bit of the translated result in a checked launch: the check must see it, keep the
  // interpreter's bytes, and turn the kernel's translation off (the next launch runs no translated code).
  setenv("VGPU_TURBO_PTXHYB_FAULT", "1", 1);
  Result a = run(word_case("fault_probe", 1, 64), 0);
  Result h1 = run(word_case("fault_probe", 1, 64), 1);
  unsetenv("VGPU_TURBO_PTXHYB_FAULT");
  Result h2 = run(word_case("fault_probe", 1, 64), 1);
  same(a, h1, "fault_probe checked");
  same(a, h2, "fault_probe after the check");
  if (expect_hybrid()) {
    VCHECK(h1.logged && h1.log.hyb == 1);
    VCHECK(h2.logged && h2.log.hyb == 0);
  }
}

VTEST(the_measured_rule_keeps_one_side) {
  // VGPU_TURBO_PTXHYB_RULE=measure (the default): after the checked launch, launches alternate translated / interpreter (the log's
  // "sample" 1 / 0) until each side has 3 launches and 60000 warp instructions, then every launch takes the side that was faster a
  // warp instruction. Every launch keeps the interpreter's bytes either way.
  unsetenv("VGPU_TURBO_PTXHYB_RULE");
  const Build k = triton_case(1000003, 91);
  const Result a = run(k, 0);
  std::vector<Result> rs;
  for (int i = 0; i < 12; ++i) rs.push_back(run(k, 1));
  setenv("VGPU_TURBO_PTXHYB_RULE", "always", 1);
  for (size_t i = 0; i < rs.size(); ++i) same(a, rs[i], "rule launch " + std::to_string(i));
  if (!expect_hybrid()) return;
  size_t i = 0;
  while (i < rs.size() && rs[i].log.sample < 0) ++i;   // (the checked launch, if this kernel had not run before)
  VCHECK(i <= 1);
  int last = -1, n[2] = {0, 0};
  for (; i < rs.size() && rs[i].log.sample >= 0; ++i) {
    VCHECK(rs[i].logged);
    VCHECK(rs[i].log.sample != last);   // (in turn)
    VCHECK(rs[i].log.hyb == rs[i].log.sample);
    last = rs[i].log.sample;
    ++n[last];
  }
  VCHECK(n[0] >= 3 && n[1] >= 3 && n[0] + n[1] <= 8);   // (1000003 elements: far more than 20000 warp instructions a launch)
  VCHECK(i + 2 <= rs.size());
  for (size_t j = i; j < rs.size(); ++j) VCHECK(rs[j].log.sample < 0 && rs[j].log.hyb == rs[i].log.hyb);
  std::printf("  measured rule: %d translated and %d interpreter samples, then %s\n", n[1], n[0], rs[i].log.hyb ? "translated" : "interpreter");
}

int main(int argc, char** argv) {
  if (argc >= 2 && (std::strcmp(argv[1], "pack") == 0 || std::strcmp(argv[1], "coverage") == 0 || std::strcmp(argv[1], "bench") == 0))
    return tool(argc, argv);
  return vtest::run_all(argc, argv);
}

namespace {

std::string slurp(const char* path) {
  std::ifstream f(path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int tool(int argc, char** argv) {
  const std::string what = argv[1];
  if (what == "pack" || what == "coverage") {
    // (run under VGPU_ENTERPRISE_MODE=turbo: the pre-decoded forms the engine translates are turbo's)
    std::vector<std::string> texts;
    for (int i = (what == "pack" ? 3 : 2); i < argc; ++i) texts.push_back(slurp(argv[i]));
    if (what == "pack" && argc < 3) return 2;
    if (texts.empty()) texts = {kElemPtx, kMmvqPtx, kTritonPtx, kSimtPtx};
    std::vector<ptx::Module> mods;
    for (const std::string& t : texts) {
      try {
        mods.push_back(ptx::parse(t));
      } catch (const std::exception& e) {
        std::fprintf(stderr, "skipped a module: %s\n", e.what());
      }
    }
    std::vector<std::unique_ptr<exec::gen::ptxhyb::Translation>> ts;
    // PTXHYB_PACK_NAMES=<file>: only the kernels named in it, one name a line (the ones a profile run launched)
    std::set<std::string> names;
    if (const char* nf = std::getenv("PTXHYB_PACK_NAMES"); nf && *nf) {
      std::ifstream f(nf);
      for (std::string line; std::getline(f, line);)
        if (!line.empty()) names.insert(line);
    }
    std::set<uint64_t> seen;
    uint64_t max_instr = 6000;
    if (const char* m = std::getenv("VGPU_TURBO_PTXHYB_MAX"); m && *m) max_instr = std::strtoull(m, nullptr, 10);
    uint64_t total = 0, inl = 0;
    std::map<std::string, size_t> forms;
    for (const ptx::Module& m : mods)
      for (const ptx::EntryFn& fn : m.entries) {
        if (!names.empty() && !names.count(fn.name)) continue;
        auto t = std::make_unique<exec::gen::ptxhyb::Translation>();
        exec::gen::ptxhyb::Emitter em(fn);
        if (fn.body.size() > max_instr || !em.run(*t)) {
          if (what == "coverage") std::printf("%s\trefused\t%s\n", fn.name.c_str(), fn.body.size() > max_instr ? "too large" : em.why().c_str());
          continue;
        }
        total += t->inline_at.size(), inl += t->inline_count;
        if (what == "coverage") {
          std::string co;
          for (const auto& [f, c] : t->callout_forms) co += f + "x" + std::to_string(c) + " ";
          std::printf("%s\t%zu\t%zu\t%s\n", fn.name.c_str(), t->inline_at.size(), t->inline_count, co.c_str());
          for (const auto& [f, c] : t->callout_forms) forms[f] += c;
        }
        if (t->inline_count && seen.insert(t->key).second) ts.push_back(std::move(t));   // (the same kernel in several files: one copy)
      }
    if (what == "coverage") {
      std::printf("# %llu instructions, %llu inline (%.1f%%)\n", static_cast<unsigned long long>(total), static_cast<unsigned long long>(inl),
                  total ? 100.0 * inl / total : 0.0);
      std::vector<std::pair<size_t, std::string>> by;
      for (const auto& [f, c] : forms) by.push_back({c, f});
      std::sort(by.rbegin(), by.rend());
      for (size_t i = 0; i < by.size() && i < 40; ++i) std::printf("# call-out %8zu %s\n", by[i].first, by[i].second.c_str());
      return 0;
    }
    std::vector<const exec::gen::ptxhyb::Translation*> ptrs;
    for (const auto& t : ts) ptrs.push_back(t.get());
    const std::string src = exec::gen::ptxhyb::object_source(ptrs);
    std::ofstream out(argv[2]);
    out << src;
    std::fprintf(stderr, "pack: %zu kernels, %llu instructions, %llu inline\n", ptrs.size(), static_cast<unsigned long long>(total),
                 static_cast<unsigned long long>(inl));
    return out ? 0 : 1;
  }
  // bench <case> <variant 0|1> <reps>: one process, a warm-up launch then `reps` timed ones; prints the median and the output's hash.
  if (argc < 5) return 2;
  const std::string c = argv[2];
  int variant = std::atoi(argv[3]);
  const int reps = std::atoi(argv[4]);
  // variant 2: the hand-written host kernels of 0031/0040 (where they take the case), translation off
  if (variant == 2) unsetenv("VGPU_TURBO_PTX_KERNELS");
  const int shown = variant;
  if (variant == 2) variant = 0;
  Build b;
  if (c == "bin") b = bin_case(true, 4096, 64, 1, 1, 4096, 1, 1, 1, false, 0, 0, 1);
  else if (c == "rms") b = rms_case(1024, 4096, 64, 1, 1, false, 0, 1);
  else if (c == "cvt") b = cvt_case(false, 4096, 64, 1, 256, 1);
  else if (c == "scale") b = scale_case(262144, 256, 1024, 0, 1);
  else if (c == "inductor") b = triton_case(1000003, 1);
  else if (c == "mmvq") b = mmvq_case(false, 4096, 1024, 1, 0, 1);
  else if (c == "simt") b = simt_case(256, 1);
  else return 2;
  std::vector<double> t;
  Result last;
  for (int i = 0; i <= reps; ++i) {
    last = run(b, variant);
    if (i) t.push_back(last.seconds);
  }
  std::sort(t.begin(), t.end());
  uint64_t h = 0xcbf29ce484222325ull;
  for (uint8_t x : last.out) h = (h ^ x) * 0x100000001b3ull;
  std::printf("{\"case\":\"%s\",\"variant\":%d,\"median_ms\":%.4f,\"min_ms\":%.4f,\"max_ms\":%.4f,\"hash\":\"%016llx\",\"instr\":%llu,\"inline\":%llu,"
              "\"callouts\":%llu,\"hyb\":%d}\n",
              c.c_str(), shown, 1e3 * t[t.size() / 2], 1e3 * t.front(), 1e3 * t.back(), static_cast<unsigned long long>(h),
              static_cast<unsigned long long>(last.st.instructions), static_cast<unsigned long long>(last.log.inl),
              static_cast<unsigned long long>(last.log.callouts), last.log.hyb);
  return 0;
}

}  // namespace
