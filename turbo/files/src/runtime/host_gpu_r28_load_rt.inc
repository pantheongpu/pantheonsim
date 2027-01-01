// ---- round 28 part R (patch 0074, docs/load-r28.md): the process's part of the text prepared ahead (vgpu/host_gpu_r28_load.hpp) -----------------------
// Included once by host_gpu.cpp at namespace vgpu::hostgpu. The object is made at the first call and never destroyed (its workers may outlive main's
// statics); r28load_drain leaves no worker running.
namespace r28load {
namespace {
std::atomic<Process*> g_process{nullptr};
}
Process& process() {
  static Process* const made = [] {
    auto* p = new Process;
    const bool on = env_on(std::getenv("VGPU_HOST_GPU_LOAD")) && turbo_selected();
    std::string dir, cmdline;
    if (on) {
      dir = r27::table_dir(std::getenv("VGPU_HOST_GPU_ROUTE_DIR"), std::getenv("XDG_CACHE_HOME"), std::getenv("HOME"));
      if (FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && cmdline.size() < (1u << 16)) cmdline.append(buf, n);
        std::fclose(f);
      }
    }
    // (the driver's version line and the first card's model line, as r27_table_path reads them: the driver's own files, no driver call)
    std::string driver, card;
    if (on) {
      if (FILE* f = std::fopen("/proc/driver/nvidia/version", "rb")) {
        char buf[256] = {};
        if (std::fgets(buf, sizeof buf, f)) driver = buf;
        std::fclose(f);
      }
      if (DIR* d = ::opendir("/proc/driver/nvidia/gpus")) {
        while (const dirent* e = ::readdir(d)) {
          if (e->d_name[0] == '.') continue;
          if (FILE* f = std::fopen((std::string("/proc/driver/nvidia/gpus/") + e->d_name + "/information").c_str(), "rb")) {
            char buf[256] = {};
            if (std::fgets(buf, sizeof buf, f)) card = buf;
            std::fclose(f);
          }
          break;
        }
        ::closedir(d);
      }
    }
    p->start(on, dir, record_key(r27::program_key(cmdline, {}), driver, card, "0074 " __DATE__ " " __TIME__), env_threads(std::getenv("VGPU_HOST_GPU_LOAD_THREADS"), std::thread::hardware_concurrency()));
    p->wait = env_on(std::getenv("VGPU_HOST_GPU_LOAD_WAIT"));
    g_process.store(p, std::memory_order_release);
    return p;
  }();
  return *made;
}
}  // namespace r28load

bool r28load_wants(const void* fatbin_wrapper) {
  r28load::Process& p = r28load::process();
  uint64_t d = 0;
  return p.on && p.old.valid && r28load::fatbin_digest(fatbin_wrapper, &d) && p.wants(d);
}
void r28load_ahead(std::shared_ptr<const CardSource> source) {
  r28load::Process& p = r28load::process();
  if (!p.on || !source || !p.store.submit(std::move(source), p.old.p)) return;
  if (p.wait) p.store.idle();
}
void r28load_drain() {
  if (r28load::Process* p = r28load::g_process.load(std::memory_order_acquire)) p->store.drain();
}
