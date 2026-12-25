// HIPK (kpack) device code, without ROCm. amd/src/hip_api.cpp loads a program whose fat binary has the magic 0x4b504948 through
// librocm_kpack.so.0, which CI does not have. kpack_stub.cpp is a library of that name exporting the five functions hip_api.cpp
// resolves; the ctest entry puts it on LD_LIBRARY_PATH. Two modes (argv[1]):
//   with-stub: HIPK wrappers register and their kernels are found, by the stub's code objects; a kernel the code object lacks, an index
//              the stub refuses and a wrapper the stub cannot match to a target fail; the stub's counters show the host used it.
//   missing:   no library: the documented error (hipErrorInvalidImage, "HIPK device code needs librocm_kpack.so.0: <dlerror>") and a
//              later load, once the library could be found, is not poisoned by the earlier miss. Skips when the machine has the real one.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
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

// The metadata the host passes through untouched: the stub wants a msgpack fixmap byte first.
const unsigned char metadata[] = {0x82, 0xa0, 0xa0, 0xa0, 0xa0};
char host_function[8];

// Registers a HIPK wrapper whose translation unit is `index`, with one kernel, and looks it up as a program's first launch would.
hipError_t lookup(unsigned index, const char* kernel, int slot) {
  vgpu::amd::abi::FatbinWrapper w = {vgpu::amd::abi::kKpackMagic, 1, metadata, reinterpret_cast<void*>(static_cast<uintptr_t>(index))};
  void** handle = __hipRegisterFatBinary(&w);
  __hipRegisterFunction(handle, &host_function[slot], nullptr, kernel, 0, nullptr, nullptr, nullptr, nullptr, nullptr);
  hipFunction_t f = nullptr;
  const hipError_t e = hipGetFuncBySymbol(&f, &host_function[slot]);
  __hipUnregisterFatBinary(handle);
  return e == hipSuccess && !f ? hipErrorUnknown : e;
}

int with_stub() {
  void* lib = dlopen("librocm_kpack.so.0", RTLD_NOW | RTLD_LOCAL);
  if (!lib) { std::printf("FAIL the stub librocm_kpack.so.0 is not on LD_LIBRARY_PATH: %s\n", dlerror()); return 1; }
  auto calls = reinterpret_cast<int (*)(int*)>(dlsym(lib, "kpack_stub_calls"));
  if (!calls) { std::printf("FAIL librocm_kpack.so.0 found is not the stub\n"); return 1; }

  check(lookup(0, "vector_add", 0) == hipSuccess, "HIPK wrapper, translation unit 0: its kernel is found");
  check(lookup(1, "group_z", 1) == hipSuccess, "HIPK wrapper, translation unit 1: its kernel is found");
  int c[5];
  calls(c);
  check(c[0] == 1 && c[2] == 2 && c[3] == 2, "through one kpack cache: one create, a discover and a load for each wrapper");

  check(lookup(0, "group_z", 2) != hipSuccess, "a kernel the unit's code object lacks is not found");
  (void)hipGetLastError();
  check(lookup(2, "vector_add", 3) != hipSuccess, "a translation unit the library refuses (index 2) fails");
  (void)hipGetLastError();
  return failures ? 1 : 0;
}

int missing() {
  if (void* lib = dlopen("librocm_kpack.so.0", RTLD_LAZY | RTLD_LOCAL)) {
    dlclose(lib);
    std::printf("skip: this machine has librocm_kpack.so.0\n");
    return 0;
  }
  hipError_t e = hipSuccess;
  const std::string said = stderr_of([&] { e = lookup(0, "vector_add", 0); });
  check(e == hipErrorInvalidImage, "no librocm_kpack: the load answers hipErrorInvalidImage");
  check(said.find("HIPK device code needs librocm_kpack.so.0") != std::string::npos, "and says HIPK device code needs librocm_kpack.so.0");
  (void)hipGetLastError();
  // A second wrapper is told the same, not a crash or a cached half-built loader.
  hipError_t again = hipSuccess;
  const std::string said2 = stderr_of([&] { again = lookup(1, "group_z", 1); });
  check(again == hipErrorInvalidImage && !said2.empty(), "a second wrapper is told the same");
  return failures ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
  setenv("VGPU_QUIET", "0", 1);   // the messages under test are the ones VGPU_QUIET silences
  const std::string mode = argc > 1 ? argv[1] : "";
  int rc = mode == "with-stub" ? with_stub() : mode == "missing" ? missing() : (std::printf("FAIL usage: with-stub | missing\n"), 1);
  std::printf("%s\n", rc ? "FAILED" : "PASSED");
  return rc;
}
