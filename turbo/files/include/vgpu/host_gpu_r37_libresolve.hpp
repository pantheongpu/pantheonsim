// Round 37 part N (patch 0208, docs/libresolve-r37.md; no switch): a library that NVIDIA's libraries open by name in the driver's namespace must be NVIDIA's.
//
// NVIDIA's libraries ask for others by name (a dlopen, or an entry of the file's own list), and the loader looks in LD_LIBRARY_PATH before the directories their files
// name. The simulator's directory is in LD_LIBRARY_PATH, with libraries of the same names. Patch 0195 (vgpu/host_gpu_r36_nsnames.hpp) loaded NVIDIA's libcublasLt.so.12
// ahead of cuDNN. The audit of every library turbo loads found the same for libcublasLt.so.13 (cuBLAS 12 loaded, a cuDNN for CUDA 13: the whole simulator a second time,
// and an abort) and for libnvrtc (cuDNN's engines that compile their kernels were dropped), and three more names that can go the same way. Here is the whole list: what each
// file asks for, and where NVIDIA's own is looked for. A file loaded by its path is found first by its name.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r36_nsnames.hpp"

namespace vgpu::hostgpu::r37lr {

struct Ask {
  std::string name;
  bool must;   // the simulator's copy brings the whole simulator with it: without NVIDIA's own, a library that asks for the name is not used
};

// What a library of the card's asks for by name, in the order to load it. `file`: its path or name. The driver's own libraries ask for none the simulator has.
inline std::vector<Ask> asks(const std::string& file) {
  const std::string f = file.substr(file.rfind('/') + 1);
  if (f == "libcublasLt.so.12" || f == "libcublasLt.so.13") return {{"libnvrtc" + f.substr(f.find(".so.")), false}};
  if (f == "libcufft.so.12") return {{"libnvJitLink.so.13", false}, {"libnvrtc.so.13", false}};
  if (f == "libcusparse.so.12") return {{"libnvJitLink.so.13", false}};
  if (f == "libcusolver.so.12") return {{"libnvJitLink.so.13", false}, {"libcublasLt.so.13", true}, {"libcublas.so.13", true}};
  if (f == "libcudnn_graph.so.9")   // (loaded first of cuDNN's files; which of the two versions it is for is known only from its text)
    return {{"libcublasLt.so.12", true}, {"libcublasLt.so.13", true}, {"libnvrtc.so.12", false}, {"libnvrtc.so.13", false}};
  return {};
}

// The file whose text says whether `file` asks for a `must` name at all: cuDNN's is in its engines, the others' in their own.
inline std::string text_of(const std::string& file) {
  const size_t s = file.rfind('/') + 1;
  return file.compare(s, std::string::npos, "libcudnn_graph.so.9") == 0 ? file.substr(0, s) + "libcudnn_engines_precompiled.so.9" : file;
}

// Where NVIDIA's own `name` may be, for a library in `dir`: in the wheels beside the program's PyTorch (`wheels`, the site-packages/nvidia directory, "" without one) when the
// library is not from there itself, beside it, in the wheels beside its wheel, then in the directories turbo mode searches (`dirs`).
inline std::vector<std::string> places(const std::string& name, const std::string& dir, const std::string& wheels, const std::vector<std::string>& dirs) {
  std::vector<std::string> v;
  const auto beside = [&](const std::string& nv) {
    for (const char* w : {"cublas", "cuda_nvrtc", "nvjitlink", "cu12", "cu13"}) v.push_back(nv + "/" + w + "/lib/" + name);
  };
  // (One NVRTC serves every library of the namespace. The one PyTorch's wheels bring is the one its cuDNN was made for; a toolkit's may be older.)
  if (!wheels.empty() && name.compare(0, 8, "libnvrtc") == 0) beside(wheels);
  v.push_back(dir + "/" + name);
  beside(dir + "/../..");
  for (const std::string& d : dirs) v.push_back(d + "/" + name);
  return v;
}

struct Loader {
  std::function<bool(const std::string&)> there;    // the file can be read
  std::function<bool(const std::string&)> loaded;   // a library of that name is in the namespace
  std::function<bool(const std::string&)> load;     // loads the file into it
  std::function<bool(const std::string&, const std::string&)> names;   // r36nn::names_it
  bool room = true;   // the namespace has thread keys set apart for NVRTC and nvJitLink. Each takes 38 to 41 at its load; without LIBS2 there are 12 in all, and a library
                      // whose load runs over them is refused (r26_ns_keys_ok): loaded ahead, NVRTC would take cuBLASLt off the card. Then they are found as before.
};

// Before `file` is loaded: NVIDIA's own of every name it asks for whose search would end in LD_LIBRARY_PATH (`ld`). Why `file` cannot be used, or "".
inline std::string first(const std::string& file, const char* ld, const std::string& wheels, const std::vector<std::string>& dirs, const Loader& l) {
  const std::string dir = file.substr(0, file.rfind('/'));
  for (const Ask& a : asks(file)) {
    if ((!a.must && !l.room) || !r36nn::in_path(ld, a.name, l.there) || l.loaded(a.name)) continue;
    bool ok = false;
    for (const std::string& p : places(a.name, dir, wheels, dirs))
      if (l.there(p) && l.load(p)) {
        ok = true;
        break;
      }
    if (!ok && a.must && l.names(text_of(file), a.name)) return file + " needs NVIDIA's " + a.name + ", and only the simulator's was found";
  }
  return "";
}

// NVRTC opens libnvrtc-builtins.so.<version> by name at its first compile, and a toolkit's NVRTC names no directory for it. The files to load with the NVRTC at `path`.
inline bool is_builtins(const std::string& name) { return name.compare(0, 21, "libnvrtc-builtins.so.") == 0; }

}  // namespace vgpu::hostgpu::r37lr
