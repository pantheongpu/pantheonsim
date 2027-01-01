// Round 37 part N (patch 0208, docs/libresolve-r37.md): before a library of the card's is loaded into the namespace `ns`, NVIDIA's own of the names it asks for that a search
// would end at the simulator's (vgpu/host_gpu_r37_libresolve.hpp). Why it cannot be used, or "". `torch`: the directory of the program's libtorch_cuda.so, or "".
// A part of host_gpu.cpp, included before the helper's loader.
std::string r37lr_first(Lmid_t ns, const std::string& file, const std::string& libs_dir, const std::string& torch) {
  r37lr::Loader l;
  l.there = [](const std::string& p) { return access(p.c_str(), R_OK) == 0; };
  l.loaded = [ns](const std::string& n) {
    void* h = dlmopen(ns, n.c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (h) dlclose(h);
    return h != nullptr;
  };
  l.load = [&](const std::string& p) {
    if (!dlmopen(ns, p.c_str(), RTLD_NOW | RTLD_LOCAL)) return false;
    if (logging()) std::fprintf(stderr, "host_gpu: %s before the card's %s\n", p.c_str(), file.c_str() + file.rfind('/') + 1);
    if (p.find("/libnvrtc.so.") == std::string::npos) return true;
    const std::string dir = p.substr(0, p.rfind('/'));
    if (DIR* d = opendir(dir.c_str())) {
      while (const dirent* e = readdir(d))
        if (r37lr::is_builtins(e->d_name)) dlmopen(ns, (dir + "/" + e->d_name).c_str(), RTLD_NOW | RTLD_LOCAL);
      closedir(d);
    }
    return true;
  };
  l.names = r36nn::names_it;
  l.room = r28_ns_block2();   // (the keys over 31 are the namespace's too)
  return r37lr::first(file, std::getenv("LD_LIBRARY_PATH"), torch.empty() ? "" : torch + "/../../nvidia",
                      lib2_dirs(std::getenv("VGPU_HOST_GPU_LIBS2_DIR"), std::getenv("VGPU_HOST_GPU_LIBS_DIR"), libs_dir, torch, std::getenv("CUDA_HOME")), l);
}
