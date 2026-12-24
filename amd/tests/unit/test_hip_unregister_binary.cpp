// __hipUnregisterFatBinary takes away what was registered against that binary and nothing else. Each binary keeps the
// keys of its own functions and variables, so unregistering one does not walk every binary's entries: a PyTorch process
// registers thousands of kernels over hundreds of binaries and unregisters each binary at exit.
//   - a binary's functions are gone after it is unregistered, another binary's stay;
//   - a host function registered again by a second binary belongs to the second: unregistering the first leaves it;
//   - a handle that was never given, or was given back already, is ignored;
//   - many binaries with many functions each unregister in either order with every lookup right.
#include <cstdio>
#include <cstring>
#include <vector>

#include "vgpu/hip_abi.hpp"
#include "vgpu_hip.h"

extern "C" {
void** __hipRegisterFatBinary(const void* data);
void __hipRegisterFunction(void** modules, const void* host_function, char* hip_deviceFunction, const char* device_name, unsigned int hip_threadLimit,
                           void* hip_tid, void* hip_bid, void* hip_blockDim, void* hip_gridDim, int* hip_wSize);
void __hipUnregisterFatBinary(void** modules);
const char* hipKernelNameRefByPtr(const void* host_function, hipStream_t stream);
}

namespace {
int g_fails = 0;
void check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL %s\n", what);
    ++g_fails;
  }
}
bool named(const void* host_function, const char* name) {
  const char* n = hipKernelNameRefByPtr(host_function, nullptr);
  return name ? (n && !std::strcmp(n, name)) : !n;
}
// A wrapper with the kpack magic: registered without device code being read. (Nothing here launches.)
vgpu::amd::abi::FatbinWrapper wrapper(const void* metadata) {
  vgpu::amd::abi::FatbinWrapper w{};
  w.magic = vgpu::amd::abi::kKpackMagic;
  w.version = 1;
  w.binary = metadata;
  return w;
}
void reg(void** binary, const void* host_function, const char* name) {
  __hipRegisterFunction(binary, host_function, nullptr, name, 0, nullptr, nullptr, nullptr, nullptr, nullptr);
}
}  // namespace

int main() {
  static const char metadata[16] = {};
  static char keys[8];   // the host functions' addresses
  const auto wa = wrapper(metadata), wb = wrapper(metadata);
  void** a = __hipRegisterFatBinary(&wa);
  void** b = __hipRegisterFatBinary(&wb);
  check(a && b && a != b, "two binaries, two handles");
  reg(a, &keys[0], "a0");
  reg(a, &keys[1], "a1");
  reg(b, &keys[2], "b0");
  reg(a, &keys[3], "shared_by_a");
  reg(b, &keys[3], "shared_by_b");   // registered again: it is the second binary's now
  check(named(&keys[0], "a0") && named(&keys[1], "a1") && named(&keys[2], "b0") && named(&keys[3], "shared_by_b"), "what was registered is found");

  __hipUnregisterFatBinary(a);
  check(named(&keys[0], nullptr) && named(&keys[1], nullptr), "the unregistered binary's functions are gone");
  check(named(&keys[2], "b0"), "the other binary's function stays");
  check(named(&keys[3], "shared_by_b"), "a function the other binary registered again stays");

  __hipUnregisterFatBinary(a);         // given back already
  __hipUnregisterFatBinary(nullptr);
  int never_given = 0;
  __hipUnregisterFatBinary(reinterpret_cast<void**>(&never_given));
  check(named(&keys[2], "b0") && named(&keys[3], "shared_by_b"), "a handle that names no binary changes nothing");

  __hipUnregisterFatBinary(b);
  check(named(&keys[2], nullptr) && named(&keys[3], nullptr), "the second binary's functions are gone");

  // Many binaries, many functions each: unregister the even ones forwards, the odd ones backwards.
  constexpr int kBinaries = 300, kEach = 100;
  static char many[kBinaries * kEach];
  std::vector<vgpu::amd::abi::FatbinWrapper> ws(kBinaries, wrapper(metadata));
  std::vector<void**> hs;
  for (int i = 0; i < kBinaries; ++i) {
    hs.push_back(__hipRegisterFatBinary(&ws[i]));
    for (int j = 0; j < kEach; ++j) reg(hs[i], &many[i * kEach + j], i % 2 ? "odd" : "even");
  }
  for (int i = 0; i < kBinaries; i += 2) __hipUnregisterFatBinary(hs[i]);
  bool ok = true;
  for (int i = 0; i < kBinaries; ++i)
    for (int j = 0; j < kEach; ++j) ok = ok && named(&many[i * kEach + j], i % 2 ? "odd" : nullptr);
  check(ok, "half of 300 binaries unregistered: theirs gone, the others' 15,000 functions stay");
  for (int i = kBinaries - 1; i > 0; i -= 2) __hipUnregisterFatBinary(hs[i]);
  ok = true;
  for (int i = 0; i < kBinaries * kEach; ++i) ok = ok && named(&many[i], nullptr);
  check(ok, "all unregistered: nothing is left");

  if (!g_fails) std::printf("ok unregistering a binary takes its own functions and no others\n");
  return g_fails ? 1 : 0;
}
