// Round 36 part J5 (docs/libaudit-r36.md, patch 0174): VGPU_HOST_GPU_LIBS2_MORE (vgpu/host_gpu_r36_libs2more.hpp) without the card: the switch, what the recurrent
// passes read and write, their work, and a routine called by name with every kind of argument.
#include <map>
#include <string>

#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r36lm;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
struct Seen {
  void* h;
  int a[7];
  double d;
  float f;
  const void* p;
  int64_t last;
} g_seen;
// A routine as the libraries declare theirs: a handle, ints and pointers mixed with a double and a float, more than fit the registers.
int routine(void* h, int a0, int a1, double d, const void* p, int a2, int a3, float f, int a4, int a5, int a6, int64_t last) {
  g_seen = {h, {a0, a1, a2, a3, a4, a5, a6}, d, f, p, last};
  return 7;
}
Lib2Tensor span(uint64_t at) { return lib2_span(at, kLibF32, 16); }
// Which of the tensors 0x1000 * (k + 1) the call reads and writes, as masks.
void masks(const Lib2Call& c, uint32_t* rd, uint32_t* wr) {
  *rd = *wr = 0;
  for (const LibRegion& r : c.regions) {
    const uint32_t bit = 1u << (r.addr / 0x1000 - 1);
    if (r.read) *rd |= bit;
    if (r.write) *wr |= bit;
  }
}
}  // namespace

VTEST(libs2more_switch) {
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!switches_with(env).on && !switches_with(env).dnn && !switches_with(env).flat);
  g_env.clear();   // (on when not set: docs/round36.md, "defaults proved together")
  VCHECK(switches_with(env).on && switches_with(env).dnn && switches_with(env).flat);
  g_env["VGPU_HOST_GPU_LIBS2_MORE"] = "1";
  VCHECK(switches_with(env).on && switches_with(env).dnn && switches_with(env).flat);
  g_env["VGPU_HOST_GPU_LIBS2_MORE_DNN"] = "0";
  VCHECK(switches_with(env).on && !switches_with(env).dnn && switches_with(env).flat);
  g_env["VGPU_HOST_GPU_LIBS2_MORE_FLAT"] = "0";
  VCHECK(!switches_with(env).flat);
  g_env["VGPU_HOST_GPU_LIBS2_MORE"] = "0";
  g_env.erase("VGPU_HOST_GPU_LIBS2_MORE_DNN");
  VCHECK(!switches_with(env).on && !switches_with(env).dnn);
}

VTEST(libs2more_families) {
  VCHECK(std::string(lib2_family_name(kL2Dnn)) == "dnn" && std::string(lib2_family_name(kL2Blas)) == "blas");
  VCHECK(lib2_files(kL2Dnn).size() == lib2_files(kL2Conv).size() && lib2_files(kL2Blas).empty());   // (cuDNN's files; 0061's cuBLAS)
}

VTEST(libs2more_rnn_regions) {
  uint32_t rd, wr;
  Lib2Call c;
  for (int k = 0; k < 12; ++k) c.t.push_back(span(0x1000u * static_cast<unsigned>(k + 1)));
  lib2_regions(c, kDataReads, kDataWrites);   // {y, dy, dx, hx, dhy, dhx, cx, dcy, dcx, w, reserve, states}
  masks(c, &rd, &wr);
  VCHECK(wr == ((1u << 2) | (1u << 5) | (1u << 8) | (1u << 10)));
  VCHECK(rd == ((1u << 0) | (1u << 1) | (1u << 3) | (1u << 4) | (1u << 6) | (1u << 7) | (1u << 9) | (1u << 10)));
  c.t.resize(9);   // {x, y, hx, hy, cx, cy, w, reserve, states}
  lib2_regions(c, kFwdReads, fwd_writes(true));
  masks(c, &rd, &wr);
  VCHECK(rd == ((1u << 0) | (1u << 2) | (1u << 4) | (1u << 6) | (1u << 8)));
  VCHECK(wr == ((1u << 1) | (1u << 3) | (1u << 5) | (1u << 7) | (1u << 8)));
  VCHECK((fwd_writes(false) & (1u << 7)) == 0);   // inference has no reserve
  VCHECK((weight_reads(true) & kWeightWrites) && !(weight_reads(false) & kWeightWrites));   // dw is read only to be added to
}

VTEST(libs2more_rnn_work) {
  VCHECK(rnn_work(2, 256, 512, 512, 2, 1, 2048) == 4.0 * 512 * (256 + 512 + 512 + 512) * 2048);
  VCHECK(rnn_work(3, 40, 256, 256, 1, 2, 800) == 3.0 * 256 * (40 + 256) * 2 * 800);
  VCHECK(rnn_work(0, 8, 8, 8, 1, 1, 1) == 8.0 * 16);
}

VTEST(libs2more_flat_call) {
  int h = 0;
  Flat f;
  f.args = {fi(1), fi(-2), {kF64, 0, 2.5}, ft(3), fi(3), fi(4), {kF32, 0, -0.75}, fi(5), fi(6), fk(kWorkCount), fi(int64_t{1} << 40)};
  FlatSlots s;
  VCHECK(flat_slots(f.args, &h, [](const FlatArg& a) { return a.k == kTensor ? int64_t{0x7000} + a.v : int64_t{77}; }, &s));
  VCHECK(flat_call(reinterpret_cast<void*>(&routine), s) == 7);
  VCHECK(g_seen.h == &h && g_seen.p == reinterpret_cast<void*>(0x7003) && g_seen.d == 2.5 && g_seen.f == -0.75f && g_seen.last == int64_t{1} << 40);
  VCHECK(g_seen.a[0] == 1 && g_seen.a[1] == -2 && g_seen.a[2] == 3 && g_seen.a[3] == 4 && g_seen.a[4] == 5 && g_seen.a[5] == 6 && g_seen.a[6] == 77);
  VCHECK(!flat_slots(std::vector<FlatArg>(kFlatInts, fi(0)), &h, [](const FlatArg&) { return int64_t{0}; }, &s));
  VCHECK(!flat_slots(std::vector<FlatArg>(kFlatReals + 1, FlatArg{kF64, 0, 1.0}), &h, [](const FlatArg&) { return int64_t{0}; }, &s));
}

// A routine of each library as its header declares it, called with the arguments the shim sends: every parameter must arrive in its own place.
namespace {
bool g_ok = false;
void* at(uint64_t a) { return reinterpret_cast<void*>(a); }
int64_t value(const FlatArg& a) {   // the runtime's side of flat_slots: tensor k at 0x1000 (k + 1), a mark for each other kind
  switch (a.k) {
    case kTensor: return 0x1000 * (a.v + 1);
    case kWork: return 0xa000;
    case kWorkCount: return 64;
    case kHostWork: return 0xb000;
    case kHostBytes: return 128;
    case kParams: return 0xc000;
    case kJacobi: return 0xd000;
    default: return -1;
  }
}
int call(void* fn, const std::vector<FlatArg>& args) {
  static int h;
  FlatSlots s;
  g_ok = false;
  return flat_slots(args, &h, value, &s) ? flat_call(fn, s) : -1;
}
int geqrf64(void*, void* params, int64_t m, int64_t n, int ta, void* A, int64_t lda, int tt, void* tau, int tc, void* w, size_t wb, void* hw, size_t hb, int* info) {
  g_ok = params == at(0xc000) && m == 40 && n == 25 && ta == 1 && A == at(0x1000) && lda == 41 && tt == 1 && tau == at(0x2000) && tc == 1 && w == at(0xa000) && wb == 64 && hw == at(0xb000) &&
         hb == 128 && info == at(0x3000);
  return 0;
}
int gesvdj(void*, int job, int m, int n, float* A, int lda, float* S, float* U, int ldu, float* V, int ldv, float* w, int lw, int* info, void* jp, int batch) {
  g_ok = job == 1 && m == 16 && n == 12 && A == at(0x1000) && lda == 17 && S == at(0x2000) && U == at(0x3000) && ldu == 18 && V == at(0x4000) && ldv == 19 && w == at(0xa000) && lw == 64 &&
         info == at(0x5000) && jp == at(0xd000) && batch == 64;
  return 0;
}
int gemm_strided(void*, int ta, int tb, int m, int n, int k, const void* al, const void* A, int lda, long long sA, const void* B, int ldb, long long sB, const void* be, void* C, int ldc,
                 long long sC, int batch) {
  g_ok = ta == 2 && tb == 0 && m == 3 && n == 4 && k == 5 && al == at(0x77) && A == at(0x1000) && lda == 6 && sA == (1LL << 33) && B == at(0x2000) && ldb == 7 && sB == 70 && be == at(0x88) &&
         C == at(0x3000) && ldc == 8 && sC == 80 && batch == 9;
  return 0;
}
int coo2csr(void*, const int* rows, int nnz, int m, int* off, int base) {
  g_ok = rows == at(0x1000) && nnz == 100 && m == 10 && off == at(0x2000) && base == 1;
  return 0;
}
}  // namespace

VTEST(libs2more_solver_call) {
  VCHECK(call(reinterpret_cast<void*>(&geqrf64), {fk(kParams), fi(40), fi(25), fi(1), ft(0), fi(41), fi(1), ft(1), fi(1), fk(kWork), fk(kWorkCount), fk(kHostWork), fk(kHostBytes), ft(2)}) == 0 && g_ok);
  VCHECK(call(reinterpret_cast<void*>(&gesvdj), {fi(1), fi(16), fi(12), ft(0), fi(17), ft(1), ft(2), fi(18), ft(3), fi(19), fk(kWork), fk(kWorkCount), ft(4), fk(kJacobi), fi(64)}) == 0 && g_ok);
}

VTEST(libs2more_blas_call) {
  VCHECK(call(reinterpret_cast<void*>(&gemm_strided), {fi(2), fi(0), fi(3), fi(4), fi(5), fi(0x77), ft(0), fi(6), fi(1LL << 33), ft(1), fi(7), fi(70), fi(0x88), ft(2), fi(8), fi(80), fi(9)}) == 0 && g_ok);
}

VTEST(libs2more_sparse_call) {
  VCHECK(call(reinterpret_cast<void*>(&coo2csr), {ft(0), fi(100), fi(10), ft(1), fi(1)}) == 0 && g_ok);
  const Lib2Tensor c = lib2_span(0x1000, kLibF32, 10, 2), r = lib2_span(0x1000, kLibF32, 10);   // complex values: twice the bytes, so twice the region
  VCHECK(c.comps == 2 && c.bytes() == 80 && r.bytes() == 40);
}

VTEST(libs2more_ops) {   // the codes are the runtime's and the shims': one each, and those with a fixed form come before the ones called by name
  VCHECK(kL2RnnForward == 50 && kL2Ctc == 53 && kL2StGridBack == 57 && kL2SpGemm == 58 && kL2Flat == 60);
}

VTEST_MAIN
