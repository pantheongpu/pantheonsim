// A stand-in for ROCm's librocm_kpack.so.0, for the HIPK tests (test_hip_kpack_stub.cpp). CI has no ROCm, so the real library is
// never there; this one exports exactly the five functions amd/src/hip_api.cpp resolves with dlsym (struct Kpack), with the
// signatures it casts them to, and answers a HIPK load from canned data instead of reading a KPAK archive:
//
//   int  kpack_cache_create(void** cache)
//   void kpack_cache_destroy(void* cache)
//   int  kpack_discover_binary_path(const void* wrapper, char* path, size_t capacity, size_t* needed)
//   int  kpack_load_code_object(void* cache, const void* metadata, const char* path, uint32_t index,
//                               const char* const* targets, size_t target_count, void** bytes, size_t* size)
//   void kpack_free_code_object(void* bytes)
//
// What it does (only what the test needs, not what the real library does):
//   * discover writes the path "kpack-stub-binary".
//   * load wants the metadata to start with msgpack's fixmap byte 0x82 (the test's own metadata does), the path discover gave,
//     and the device's own target "amdgcn-amd-amdhsa--gfx942[:features]" among the targets; otherwise it answers 13 (no code object for the
//     targets, which the host turns into hipErrorNoBinaryForGpu). Index 0 gives vector_add.gfx942.hsaco, index 1 linked.gfx942.hsaco
//     (read from the directory in KPACK_STUB_DATA); any other index answers 5 (a bad index, hipErrorInvalidImage).
//   * kpack_stub_calls() (not part of the real API) says how many times each entry point ran, so a test can see the host used it.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

namespace {
struct Calls { int create = 0, destroy = 0, discover = 0, load = 0, free = 0; } calls;
}

extern "C" {
int kpack_cache_create(void** cache) {
  ++calls.create;
  *cache = new int(0);
  return 0;
}
void kpack_cache_destroy(void* cache) {
  ++calls.destroy;
  delete static_cast<int*>(cache);
}
int kpack_discover_binary_path(const void* wrapper, char* path, size_t capacity, size_t* needed) {
  ++calls.discover;
  static const char name[] = "kpack-stub-binary";
  if (needed) *needed = sizeof name;
  if (!wrapper || capacity < sizeof name) return 4;
  std::memcpy(path, name, sizeof name);
  return 0;
}
int kpack_load_code_object(void* cache, const void* metadata, const char* path, uint32_t index, const char* const* targets,
                           size_t target_count, void** bytes, size_t* size) {
  ++calls.load;
  if (!cache || !metadata || !path || !bytes || !size) return 1;
  if (static_cast<const unsigned char*>(metadata)[0] != 0x82 || std::strcmp(path, "kpack-stub-binary") != 0) return 2;
  bool native = false;
  // hip_api.cpp passes "amdgcn-amd-amdhsa--" + the device's full gfx name, feature-qualified ("...--gfx942:sramecc+:xnack-"); match the
  // architecture before the first ':'.
  const char* want = "amdgcn-amd-amdhsa--gfx942";
  const size_t n = std::strlen(want);
  for (size_t i = 0; i < target_count; ++i)
    native = native || (std::strncmp(targets[i], want, n) == 0 && (targets[i][n] == '\0' || targets[i][n] == ':'));
  if (!native) return 13;
  if (index > 1) return 5;
  const char* dir = std::getenv("KPACK_STUB_DATA");
  if (!dir) return 3;
  std::ifstream in(std::string(dir) + (index ? "/linked.gfx942.hsaco" : "/vector_add.gfx942.hsaco"), std::ios::binary);
  const std::string data((std::istreambuf_iterator<char>(in)), {});
  if (data.empty()) return 3;
  *bytes = std::malloc(data.size());
  std::memcpy(*bytes, data.data(), data.size());
  *size = data.size();
  return 0;
}
void kpack_free_code_object(void* bytes) {
  ++calls.free;
  std::free(bytes);
}
// The counts, as "create destroy discover load free".
int kpack_stub_calls(int* out) {
  out[0] = calls.create, out[1] = calls.destroy, out[2] = calls.discover, out[3] = calls.load, out[4] = calls.free;
  return 5;
}
}
