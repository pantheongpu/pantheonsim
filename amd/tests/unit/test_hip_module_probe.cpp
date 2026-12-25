// Issue #636: Tensile (rocBLAS, hipBLASLt) finds a GEMM kernel by asking each module it has loaded, in turn, with
// hipModuleGetFunction, takes hipErrorNotFound from the ones that do not hold it as "ask the next", and clears the error
// with hipGetLastError (Tensile's SolutionAdapter::getKernel). ROCm's HIP says nothing on such a miss; the simulator wrote
// "the code object has no kernel named ..." to stderr for every probe, which read as a failed GEMM in a run whose GEMMs
// were right. A miss is now said only when no loaded module has the kernel (a name the program got wrong); the error
// code and hipGetLastError are as before. The code objects are amd/tests/data/vector_add.gfx942.hsaco (vector_add,
// reduce_sum) and linked.gfx942.hsaco (scalar, vector, group_z); no ROCm library is needed.
// Kpack coverage uses a tiny, uncompressed archive made from the same real
// code objects. It runs when ROCm's optional librocm_kpack is available.
#include <cstdio>
#include <dlfcn.h>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

#include <unistd.h>

#include "vgpu/hip_abi.hpp"
#include "vgpu_hip.h"

extern "C" {
void** __hipRegisterFatBinary(const void*);
void __hipRegisterFunction(void**, const void*, char*, const char*, unsigned, void*, void*, void*, void*, int*);
void __hipUnregisterFatBinary(void**);
hipError_t hipGetFuncBySymbol(hipFunction_t*, const void*);
}

namespace {
int failures = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
  if (!ok) ++failures;
}

std::string fixture(const char* name) {
  std::ifstream in(std::string(VGPU_SOURCE_DIR) + "/amd/tests/data/" + name, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

// What `call` writes to stderr, through an unnamed temporary file.
template <typename F>
std::string stderr_of(F call) {
  std::fflush(stderr);
  FILE* tmp = std::tmpfile();
  if (!tmp) return "<no temporary file>";
  const int saved = dup(2);
  dup2(fileno(tmp), 2);
  call();
  std::fflush(stderr);
  dup2(saved, 2);
  close(saved);
  std::string out;
  std::rewind(tmp);
  for (int c; (c = std::fgetc(tmp)) != EOF;) out.push_back(static_cast<char>(c));
  std::fclose(tmp);
  return out;
}

// A two-TU KPAK with no compression, encoded independently of the loader.
void mp_string(std::string& out, const std::string& s) {
  if (s.size() < 32) out.push_back(static_cast<char>(0xa0 | s.size()));
  else { out.push_back(static_cast<char>(0xd9)); out.push_back(static_cast<char>(s.size())); }
  out += s;
}
void mp_uint(std::string& out, uint64_t n) {
  out.push_back(static_cast<char>(0xcf));
  for (int i = 7; i >= 0; --i) out.push_back(static_cast<char>(n >> (8 * i)));
}

vgpu::amd::abi::FatbinWrapper packed[2] = {{0x4b504948, 1, nullptr, nullptr},
                                            {0x4b504948, 1, nullptr, nullptr}};  // executable's file-backed data
char packed_host[2];

void check_kpack(const std::string& first, const std::string& second) {
  void* lib = dlopen("librocm_kpack.so.0", RTLD_LAZY | RTLD_LOCAL);
  if (!lib) { std::printf("skip HIPK: librocm_kpack.so.0 is not available\n"); return; }
  dlclose(lib);
  char path[] = "/tmp/vgpu-kpack-XXXXXX";
  int fd = mkstemp(path);
  if (fd < 0) { check(false, "create kpack fixture"); return; }
  close(fd);
  std::string archive(64, '\0');
  archive.replace(0, 4, "KPAK"); archive[4] = 1;
  archive += first; archive += second;
  const uint64_t toc_offset = archive.size();
  for (int i = 0; i < 8; ++i) archive[8 + i] = static_cast<char>(toc_offset >> (8 * i));
  auto str = [&](const std::string& s) { mp_string(archive, s); };
  auto num = [&](uint64_t n) { mp_uint(archive, n); };
  archive.push_back('\x84');
  str("compression_scheme"); str("none");
  str("gfx_arches"); archive.push_back('\x91'); str("gfx942");
  str("blobs"); archive.push_back('\x92');
  for (unsigned i = 0; i < 2; ++i) {
    archive.push_back('\x82'); str("offset"); num(64 + (i ? first.size() : 0));
    str("size"); num(i ? second.size() : first.size());
  }
  str("toc"); archive.push_back('\x82');
  for (unsigned i = 0; i < 2; ++i) {
    str(i ? "test#1" : "test#0"); archive.push_back('\x81'); str("gfx942");
    archive.push_back('\x83'); str("type"); str("hsaco"); str("ordinal"); num(i);
    str("original_size"); num(i ? second.size() : first.size());
  }
  std::ofstream out(path, std::ios::binary); out.write(archive.data(), archive.size()); out.close();
  std::string metadata(1, '\x82');
  mp_string(metadata, "kernel_name"); mp_string(metadata, "test");
  mp_string(metadata, "kpack_search_paths"); metadata.push_back('\x91'); mp_string(metadata, path);
  for (unsigned i = 0; i < 2; ++i) {
    packed[i] = {0x4b504948, 1, metadata.data(), reinterpret_cast<void*>(static_cast<uintptr_t>(i))};
    void** handle = __hipRegisterFatBinary(&packed[i]);
    const char* kernel = i ? "group_z" : "vector_add";
    __hipRegisterFunction(handle, &packed_host[i], nullptr, kernel, 0, nullptr, nullptr, nullptr, nullptr, nullptr);
    hipFunction_t f = nullptr;
    check(hipGetFuncBySymbol(&f, &packed_host[i]) == hipSuccess && f,
          i ? "HIPK loads the second translation unit" : "HIPK loads the first translation unit");
    __hipUnregisterFatBinary(handle);
  }
  packed[0].unused = reinterpret_cast<void*>(2);
  void** missing = __hipRegisterFatBinary(&packed[0]);
  __hipRegisterFunction(missing, &packed_host[0], nullptr, "vector_add", 0, nullptr, nullptr, nullptr, nullptr, nullptr);
  hipFunction_t f = nullptr;
  check(hipGetFuncBySymbol(&f, &packed_host[0]) != hipSuccess, "HIPK rejects a missing translation unit");
  __hipUnregisterFatBinary(missing);
  unlink(path);
}
}  // namespace

int main() {
  setenv("VGPU_QUIET", "0", 1);   // the message under test is the one VGPU_QUIET silences
  const std::string first = fixture("vector_add.gfx942.hsaco"), second = fixture("linked.gfx942.hsaco");
  if (first.empty() || second.empty()) {
    std::printf("FAIL no code object fixtures\n");
    return 1;
  }
  hipModule_t a = nullptr, b = nullptr;
  if (hipModuleLoadData(&a, first.data()) != hipSuccess || hipModuleLoadData(&b, second.data()) != hipSuccess) {
    std::printf("FAIL could not load the code objects\n");
    return 1;
  }
  check_kpack(first, second);

  // Tensile's loop: each module in load order until one has the kernel.
  hipFunction_t f = nullptr;
  hipError_t miss = hipSuccess, cleared = hipSuccess, after = hipErrorUnknown, hit = hipErrorUnknown;
  const std::string probe = stderr_of([&] {
    miss = hipModuleGetFunction(&f, a, "group_z");
    cleared = hipGetLastError();
    after = hipGetLastError();
    hit = hipModuleGetFunction(&f, b, "group_z");
  });
  check(miss == hipErrorNotFound, "a module without the kernel answers hipErrorNotFound");
  check(cleared == hipErrorNotFound && after == hipSuccess, "which hipGetLastError reports once and clears");
  check(hit == hipSuccess && f != nullptr, "the next module has it");
  check(probe.empty(), "and the probe of the first module says nothing on stderr");
  if (!probe.empty()) std::printf("  stderr was: %s", probe.c_str());

  // A kernel no loaded module has is a name the program got wrong, and is still said.
  hipError_t wrong = hipSuccess;
  const std::string said = stderr_of([&] { wrong = hipModuleGetFunction(&f, a, "no_such_kernel"); });
  check(wrong == hipErrorNotFound, "a kernel in no module answers hipErrorNotFound");
  check(said.find("no kernel named no_such_kernel") != std::string::npos, "and is said on stderr");
  (void)hipGetLastError();

  // Once the module that has it is unloaded, a miss is said again.
  check(hipModuleUnload(b) == hipSuccess, "the second module unloads");
  const std::string gone = stderr_of([&] { wrong = hipModuleGetFunction(&f, a, "group_z"); });
  check(wrong == hipErrorNotFound && gone.find("no kernel named group_z") != std::string::npos,
        "a kernel whose module was unloaded is said missing");
  (void)hipGetLastError();
  check(hipModuleUnload(a) == hipSuccess, "the first module unloads");

  std::printf("%s\n", failures ? "FAILED" : "PASSED");
  return failures ? 1 : 0;
}
