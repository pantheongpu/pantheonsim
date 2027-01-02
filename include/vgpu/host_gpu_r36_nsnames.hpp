// Round 36 part C7 (patch 0195, docs/nsnames-r36.md; no switch): a library that NVIDIA's cuDNN opens by name in the driver's namespace must be NVIDIA's.
//
// The cuDNN of a CUDA 12 wheel (PyTorch cu12x, jax[cuda12], TensorFlow) opens "libcublasLt.so.12" at the first call that needs it. The card's cuBLAS that turbo mode
// has loaded there is version 13, so the search went on to LD_LIBRARY_PATH, where a simulator built with CUDA 12 has its own library of that name. That brought the
// whole simulator into the namespace a second time: it took every thread key set apart there, the card's cuSOLVER was then refused (PyTorch: its calls on the host) and a
// library that does not look at the error used key 0, which is Python's (JAX: "Check failed: PyGILState_Check()"). NVIDIA's file, loaded before by its path, is
// found first by its name.
// Since round 37 (patch 0208) vgpu/host_gpu_r37_libresolve.hpp has the list of all such names and where NVIDIA's own are looked for; this file has its two tests.
#pragma once

#include <cstdio>
#include <functional>
#include <string>

namespace vgpu::hostgpu::r36nn {

inline constexpr const char* kLt12 = "libcublasLt.so.12";

// Whether a search by name can end at a file of that name in `ld` (the value of LD_LIBRARY_PATH): only then is there anything to do.
inline bool in_path(const char* ld, const std::string& name, const std::function<bool(const std::string&)>& there) {
  const std::string s = ld ? ld : "";
  for (size_t p = 0; p <= s.size();) {
    size_t q = s.find_first_of(":;", p);
    if (q == std::string::npos) q = s.size();
    if (q > p && there(s.substr(p, q - p) + "/" + name)) return true;
    p = q + 1;
  }
  return false;
}

// Whether the file has the name in it (a cuDNN for CUDA 13 does not). Asked only when NVIDIA's own was not found: these files have hundreds of MB.
inline bool names_it(const std::string& path, const std::string& name) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::string buf(1 << 20, 0), keep;
  bool hit = false;
  for (size_t n; !hit && (n = std::fread(buf.data(), 1, buf.size(), f)) > 0;) {
    keep.append(buf, 0, n);
    hit = keep.find(name) != std::string::npos;
    if (keep.size() >= name.size()) keep.erase(0, keep.size() - name.size() + 1);
  }
  std::fclose(f);
  return hit;
}

}  // namespace vgpu::hostgpu::r36nn
