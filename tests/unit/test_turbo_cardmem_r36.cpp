// Round 36 part V7 (patch 0185, docs/gcnfno-r36.md): VGPU_HOST_GPU_CARDMEM's switch and the one-byte test of a fill (vgpu/host_gpu_r36_cardmem.hpp).
// The copies, fills and reads themselves are run_host_gpu_r36_cardmem_stub.sh's. No driver, no card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r36_cardmem.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
bool part(const char* v, const char* name) {
  g_env = {{"VGPU_HOST_GPU_CARDMEM", v}};
  return r36cm::part_with(name, env);
}
const char* const kParts[] = {"keep", "bar", "fill", "read", "queue", "lazy"};
}  // namespace

VTEST(unset_follows_the_default_list_and_defaults_0_is_off) {
  g_env = {};
  for (const char* p : kParts) VCHECK(r36cm::part_with(p, env) == r28_default_on("VGPU_HOST_GPU_CARDMEM"));
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  for (const char* p : kParts) VCHECK(!r36cm::part_with(p, env));
}

VTEST(one_or_all_is_every_part_and_a_list_is_its_parts) {
  for (const char* v : {"1", "all"})
    for (const char* p : kParts) VCHECK(part(v, p));
  for (const char* v : {"", "0", "off", "fil", "fills", "11"})
    for (const char* p : kParts) VCHECK(!part(v, p));
  VCHECK(part("keep,fill", "keep"));
  VCHECK(part("keep,fill", "fill"));
  VCHECK(!part("keep,fill", "bar"));
  VCHECK(part("other,,read", "read"));
  VCHECK(!part("keep,bar,fill,read,queue", "lazy"));   // (round 37: the set of round 36, by name)
}

VTEST(a_pattern_of_one_repeated_byte_is_a_byte_fill) {
  const uint8_t zero[4] = {0, 0, 0, 0}, ff[4] = {255, 255, 255, 255}, one[4] = {1, 0, 0, 0};
  VCHECK(r36cm::one_byte(zero, 4) == 0);
  VCHECK(r36cm::one_byte(ff, 2) == 255);
  VCHECK(r36cm::one_byte(one, 1) == 1);
  VCHECK(r36cm::one_byte(one, 2) == -1);
  VCHECK(r36cm::one_byte(one, 4) == -1);
  VCHECK(r36cm::one_byte(zero, 0) == -1);
}

VTEST(only_calls_that_write_no_host_memory_are_queued) {
  const auto flat = [](int32_t fam, const char* name, const char* size = "") {
    Lib2Call c;
    c.family = fam, c.op = kL2Flat, c.flat.name = name, c.flat.size_name = size;
    return c;
  };
  for (const char* n : {"cublasCgemmStridedBatched", "cublasSgemm_v2", "cublasZgemv_v2", "cublasDdot_v2", "cublasCdotc_v2"})
    VCHECK(r36cm::queue_family(flat(kL2Blas, n), true) == kL2Fft && r36cm::queue_family(flat(kL2Blas, n), false) == kL2Blas);
  VCHECK(r36cm::queue_family(flat(kL2Sparse, "cusparseXcoo2csr"), true) == kL2Fft);
  for (const char* n : {"cublasSgetrfBatched", "cublasDgeqrfBatched", "cublasXgemm_v2", "cublas", ""}) VCHECK(r36cm::queue_family(flat(kL2Blas, n), true) == kL2Blas);
  VCHECK(r36cm::queue_family(flat(kL2Solver, "cusolverDnXgetrf"), true) == kL2Solver);
  VCHECK(r36cm::queue_family(flat(kL2Sparse, "cusparseXcoo2csr", "a_size"), true) == kL2Sparse);
  Lib2Call c;
  c.family = kL2Sparse;
  for (int32_t op : {kL2SpMV, kL2SpMM}) {
    c.op = op;
    VCHECK(r36cm::queue_family(c, true) == kL2Fft && r36cm::queue_family(c, false) == kL2Sparse);
  }
  c.op = kL2SpGemm;
  VCHECK(r36cm::queue_family(c, true) == kL2Sparse);
}

VTEST_MAIN
