// Round 37 part N (patch 0208, docs/libresolve-r37.md): the rule for the names NVIDIA's libraries ask for in the driver's namespace, on a made-up file system.
#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vgpu/host_gpu_r37_libresolve.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
struct World {
  std::set<std::string> files, in_ns;            // what is on the disk; the names loaded
  std::set<std::string> text;                    // "<file>|<name>": the file has the name in it
  std::vector<std::string> got;                  // the paths loaded, in order
  bool room = true;
  std::string first(const std::string& file, const std::string& ld, const std::string& wheels = "", const std::vector<std::string>& dirs = {}) {
    r37lr::Loader l;
    l.there = [&](const std::string& p) { return files.count(p) != 0; };
    l.loaded = [&](const std::string& n) { return in_ns.count(n) != 0; };
    l.load = [&](const std::string& p) { return got.push_back(p), in_ns.insert(p.substr(p.rfind('/') + 1)), true; };
    l.names = [&](const std::string& f, const std::string& n) { return text.count(f + "|" + n) != 0; };
    l.room = room;
    return r37lr::first(file, ld.c_str(), wheels, dirs, l);
  }
};
using V = std::vector<std::string>;
const std::string kTk = "/usr/local/cuda/lib64", kNv = "/v/site-packages/nvidia", kDnn = kNv + "/cudnn/lib", kUp = kDnn + "/../..";
World sim(const char* major) {   // a simulator built with CUDA `major`: its shim directory is in LD_LIBRARY_PATH
  World w;
  for (const char* n : {"libcublas", "libcublasLt", "libnvrtc", "libnvJitLink"}) w.files.insert(std::string("/sim/shim/") + n + ".so." + major);
  return w;
}
}  // namespace

VTEST(cudnn_of_cuda_12_gets_nvidias_cublaslt_and_nvrtc) {
  World w = sim("12");
  w.files.insert({kUp + "/cublas/lib/libcublasLt.so.12", kUp + "/cuda_nvrtc/lib/libnvrtc.so.12"});
  VCHECK(w.first(kDnn + "/libcudnn_graph.so.9", "/sim/shim").empty());
  VCHECK((w.got == V{kUp + "/cublas/lib/libcublasLt.so.12", kUp + "/cuda_nvrtc/lib/libnvrtc.so.12"}));
}

VTEST(cudnn_of_cuda_13_gets_them_when_cublas_12_is_loaded) {   // CUDA_HOME names a CUDA 12 toolkit: this aborted
  World w = sim("13");
  w.in_ns = {"libcublasLt.so.12", "libcublas.so.12", "libnvrtc.so.12"};
  w.files.insert({kUp + "/cu13/lib/libcublasLt.so.13", kUp + "/cu13/lib/libnvrtc.so.13"});
  VCHECK(w.first(kDnn + "/libcudnn_graph.so.9", "/sim/shim").empty());
  VCHECK((w.got == V{kUp + "/cu13/lib/libcublasLt.so.13", kUp + "/cu13/lib/libnvrtc.so.13"}));
}

VTEST(nothing_is_loaded_that_no_search_would_get_wrong) {
  World w;
  w.files = {kUp + "/cu13/lib/libcublasLt.so.13", kUp + "/cu13/lib/libnvrtc.so.13"};
  VCHECK(w.first(kDnn + "/libcudnn_graph.so.9", "/sim/shim").empty() && w.got.empty());   // the simulator has no library of the name
  World x = sim("13");
  x.files.insert(kTk + "/libnvrtc.so.13");
  VCHECK(x.first(kTk + "/libcublasLt.so.13", "/usr/lib").empty() && x.got.empty());        // or is not in the path
  x.in_ns.insert("libnvrtc.so.13");
  VCHECK(x.first(kTk + "/libcublasLt.so.13", "/sim/shim").empty() && x.got.empty());       // or NVIDIA's is there already
}

VTEST(without_nvidias_own_only_a_library_that_brings_the_simulator_is_refused) {
  World w = sim("13");
  VCHECK(w.first(kDnn + "/libcudnn_graph.so.9", "/sim/shim").empty());   // (no name in its text: a cuDNN of the other version)
  w.text.insert(kDnn + "/libcudnn_engines_precompiled.so.9|libcublasLt.so.13");
  VCHECK(w.first(kDnn + "/libcudnn_graph.so.9", "/sim/shim").find("libcublasLt.so.13") != std::string::npos);
  w.text.insert(kTk + "/libcusolver.so.12|libcublas.so.13");
  VCHECK(!w.first(kTk + "/libcusolver.so.12", "/sim/shim").empty());
  VCHECK(w.first(kTk + "/libcublasLt.so.13", "/sim/shim").empty() && w.first(kTk + "/libcufft.so.12", "/sim/shim").empty() && w.got.empty());
}

VTEST(without_keys_for_it_nvrtc_is_not_loaded_ahead) {   // LIBS2=0: 12 keys, NVRTC takes 38, and cuBLASLt was refused with it (stand-in suites libs2 and warm-exit)
  World w = sim("13");
  w.room = false;
  w.files.insert({kTk + "/libnvrtc.so.13", kUp + "/cu13/lib/libcublasLt.so.13", kUp + "/cu13/lib/libnvrtc.so.13"});
  VCHECK(w.first(kTk + "/libcublasLt.so.13", "/sim/shim").empty() && w.got.empty());
  VCHECK(w.first(kDnn + "/libcudnn_graph.so.9", "/sim/shim").empty() && (w.got == V{kUp + "/cu13/lib/libcublasLt.so.13"}));   // (cuBLASLt takes none)
}

VTEST(cusolver_gets_cublaslt_before_cublas) {   // (libcublas asks for libcublasLt itself)
  World w = sim("13");
  w.files.insert({kTk + "/libcublas.so.13", kTk + "/libcublasLt.so.13", kTk + "/libnvJitLink.so.13"});
  VCHECK(w.first(kTk + "/libcusolver.so.12", "/sim/shim").empty());
  VCHECK((w.got == V{kTk + "/libnvJitLink.so.13", kTk + "/libcublasLt.so.13", kTk + "/libcublas.so.13"}));
}

VTEST(the_nvrtc_of_pytorchs_wheels_comes_before_the_toolkits) {
  World w = sim("13");
  w.files.insert({kNv + "/cu13/lib/libnvrtc.so.13", kTk + "/libnvrtc.so.13", kNv + "/cu13/lib/libnvJitLink.so.13", kTk + "/libnvJitLink.so.13"});
  VCHECK(w.first(kTk + "/libcublasLt.so.13", "/sim/shim", kNv).empty() && (w.got == V{kNv + "/cu13/lib/libnvrtc.so.13"}));
  VCHECK(w.first(kTk + "/libcufft.so.12", "/sim/shim", kNv).empty() && w.got.size() == 2 && w.got[1] == kTk + "/libnvJitLink.so.13");   // (its own directory's)
  World x = sim("13");
  x.files.insert("/opt/c/libnvrtc.so.13");
  VCHECK(x.first(kTk + "/libcublasLt.so.13", "/sim/shim", kNv, {"/opt/c"}).empty() && (x.got == V{"/opt/c/libnvrtc.so.13"}));
}

VTEST(every_family_has_its_names) {   // what the audit found in the files turbo loads; a family with a new file needs a look at docs/libresolve-r37.md
  const auto names = [](const std::string& f) {
    V v;
    for (const auto& a : r37lr::asks("/x/" + f)) v.push_back(a.name);
    return v;
  };
  VCHECK((names("libcublasLt.so.12") == V{"libnvrtc.so.12"}) && (names("libcublasLt.so.13") == V{"libnvrtc.so.13"}));
  std::set<std::string> asked;
  for (int f = 0; f < kL2Families; ++f)
    for (const Lib2File& l : lib2_files(f))
      for (const std::string& n : names(l.name)) asked.insert(n);
  VCHECK((asked == std::set<std::string>{"libcublas.so.13", "libcublasLt.so.12", "libcublasLt.so.13", "libnvJitLink.so.13", "libnvrtc.so.12", "libnvrtc.so.13"}));
  VCHECK(r37lr::is_builtins("libnvrtc-builtins.so.13.0") && !r37lr::is_builtins("libnvrtc-builtins.alt.so.13.0") && !r37lr::is_builtins("libnvrtc.so.13"));
}
VTEST_MAIN
