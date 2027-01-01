// Round 36 part V (patch 0158, docs/helper-r36.md): VGPU_HOST_GPU_HELPER, the driver kept up between programs by a helper process
// (vgpu/host_gpu_r36_helper.hpp). A part of host_gpu.cpp, included after its Api table and g_runtimes. With the switch off nothing here runs.
//
// The start thread asks for a waiting helper before it loads the driver (r36h_connect). With one, the Api table is filled with calls through it, and
// api.lib stays null: what asks the driver's library for more (card graphs, pass-through, the card's cuBLAS and cuDNN) finds none and stays off, so a
// program that has a cuBLAS or cuDNN library, PyTorch or ggml loaded starts its own driver as before.
r36h::Client* g_r36h = nullptr;       // the process's session: set by the start thread before the start is done, never deleted (the Api table calls it)
std::atomic<bool> g_r36h_own{false};  // the driver was started here, by a program the helper could have served
std::string g_r36h_base, g_r36h_cli, g_r36h_lib;
std::vector<std::string> g_r36h_env;
double g_r36h_connect_s = 0;
const char* g_r36h_no = "-";          // why this program is not one for the helper

inline bool r36h_remote() { return g_r36h && g_r36h->remote(); }

// (patch 0170, docs/helperlibs-r36.md) VGPU_HOST_GPU_HELPER_LIBS: a program with cuBLAS may use the helper too, which keeps the card's cuBLAS loaded.
bool r36hl_on() {
  static const bool v = r36h::on() && r36hl::on();
  return v;
}

std::string g_r36hl_mark;   // the file that says this program is a long one

bool r36h_has_library() {
  const r37env::Walk walk;
  if (r36hl_on() && r36hl::own_settings(r37env::entries())) return true;
  bool found = false;
  dl_iterate_phdr(
      [](dl_phdr_info* i, size_t, void* out) {
        const char* n = i->dlpi_name ? i->dlpi_name : "";
        if (const char* s = std::strrchr(n, '/')) n = s + 1;
        for (const char* p : {"libcublas", "libcudnn", "libtorch", "libggml"})
          if (std::strncmp(n, p, std::strlen(p)) == 0 && !(r36hl_on() && std::strcmp(p, "libggml") != 0)) return *static_cast<bool*>(out) = true, 1;
        return 0;
      },
      &found);
  return found;
}

// Where this program's helper is (once): its command, directory and key. False: there can be none (g_r36h_no says why).
bool r36h_place(const std::string& lib, int slot) {
  if (!r36h::on() || slot != 0) return false;
  static std::once_flag once;
  std::call_once(once, [&] {
    if (r36h_has_library()) return void(g_r36h_no = "library");
    const std::string dir = r36h::run_dir();
    if (r36hl_on() && !dir.empty()) {   // (patch 0170)
      g_r36hl_mark = r36hl::long_mark(dir, r36hl::own_cmdline());
      if (r36hl::is_long(g_r36hl_mark)) return void(g_r36h_no = "long");
    }
    g_r36h_cli = r34sr::cli_path();
    g_r36h_lib = lib;
    if (g_r36h_cli.empty() || dir.empty()) return void(g_r36h_no = dir.empty() ? "no_dir" : "no_cli");
    driver_queue_count_begin();   // (the driver's variables as its start sees them)
    const r37env::Walk walk;
    for (char** e = r37env::entries(); *e; ++e)
      if (std::strncmp(*e, "CUDA_", 5) == 0) g_r36h_env.push_back(*e);
    std::vector<char*> env;
    for (std::string& v : g_r36h_env) env.push_back(v.data());
    env.push_back(nullptr);
    driver_queue_count_end();
    g_r36h_base = dir + "/" + r36h::key(g_r36h_cli, lib, 0, env.data());
  });
  return !g_r36h_base.empty();
}
double g_r36h_start_s = 0.002;   // what is left of the driver's start (patch 0206: with only the driver up in the helper, its context: 46-53 ms [measured, A10G])
bool g_r36h_waited = false;      // (patch 0206) one waited for this program
// Whether one waits: the driver's start costs this program next to nothing (hist_init).
bool r36h_waits(const std::string& lib, int slot) {
  if (!r36h_place(lib, slot) || g_runtimes.load(std::memory_order_relaxed) > 1) return false;
  const char c = r36h::state(g_r36h_base);
  g_r36h_start_s = c == 'd' ? 0.05 : 0.002;
  return g_r36h_waited = (c == 'w' || c == 'f' || c == 'd') && r36h::alive(g_r36h_base);
}

// (patch 0170) What a helper this program starts loads before it listens: the libraries this program loaded itself, or had from the helper it lost.
r36h::LibsAhead g_r36hl_ahead;
void r36hl_note(const std::string& dir, size_t workspace, uint64_t window, size_t window_bytes) {
  std::string d;
  int ver = 0;
  if (r36hl_on() && r36hl::find_libs({dir}, &d, &ver)) g_r36hl_ahead = {d, ver, workspace, window, window_bytes, ""};
}
void r36hl_note_dnn(const std::string& dir) {
  if (r36hl_on()) g_r36hl_ahead.dnn_dir = dir;
}
// The libraries for a program whose driver is the helper's. Null: ready; otherwise why not.
const char* r36hl_load(std::string* dir, size_t workspace) {
  int ver = 0;
  if (!r36hl_on()) return "the driver is the helper's";
  if (!r36hl::find_libs(lib_dirs(std::getenv("VGPU_HOST_GPU_LIBS_DIR"), std::getenv("CUDA_HOME")), dir, &ver)) return "no libcublas.so.13/12 with its libcublasLt in the search list";
  g_r36h->set_loader(r36hl::loads([](const char* f) -> void* {
    std::lock_guard<std::mutex> g(g_r26_ns_mu);
    Lmid_t ns = 0;
    if (!g_r26_driver || dlinfo(g_r26_driver, RTLD_DI_LMID, &ns)) return nullptr;
    return r37lr_first(ns, f, "", "").empty() ? dlmopen(ns, f, RTLD_NOW | RTLD_LOCAL) : nullptr;   // (round 37 part N, patch 0208)
  }));
  return g_r36h->lib_open(*dir, ver, workspace) ? "neither the helper nor this process could load it" : nullptr;
}

// The start thread, the driver's variables shown (driver_queue_count_begin): the helper for them. False: the caller starts the driver.
bool r36h_connect(Api& a, const std::string& lib, int slot) {
  if (!r36h_place(lib, slot)) return false;
  if (g_runtimes.load(std::memory_order_relaxed) > 1) return g_r36h_no = "devices", false;
  const auto t0 = std::chrono::steady_clock::now();
  auto* c = new r36h::Client;
  const bool ok = c->connect(
      g_r36h_base,
      [lib](r36h::Drv* d, int* dev, void** ctx) {
        driver_queue_count_begin();
        void* h = r26_open_driver(lib.c_str());
        r26_thread_enter();
        const bool up = h && d->load(h) && d->cuInit(0) == 0;
        driver_queue_count_end();
        return up && d->cuDeviceGet(dev, 0) == 0 && d->cuDevicePrimaryCtxRetain(ctx, *dev) == 0 && d->cuCtxSetCurrent(*ctx) == 0;
      },
      [] { r26_thread_enter(); });
  g_r36h_connect_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  // (several cards: their windows, spreading and peer copies need the driver here)
  if (!ok || c->cards() != 1) {
    if (ok) c->bye(), g_r36h_no = "cards";
    delete c;
    return false;
  }
  g_r36h = c;
  a = Api{};
  a.cuInit = [](unsigned) -> CUresult { return 0; };
  a.cuDeviceGet = [](CUdevice* d, int n) { return g_r36h->device_get(d, n); };
  a.cuDeviceGetCount = [](int* n) { return g_r36h->device_count(n); };
  a.cuDeviceGetAttribute = [](int* v, int attr, CUdevice) { return g_r36h->attribute(v, attr); };
  a.cuDevicePrimaryCtxRetain = [](CUcontext* c2, CUdevice) { return g_r36h->ctx_retain(reinterpret_cast<void**>(c2)); };
  a.cuCtxSetCurrent = [](CUcontext) { return g_r36h->ctx_set(); };
  a.cuCtxSynchronize = [] { return g_r36h->sync(); };
  a.cuMemAddressReserve = [](CUdeviceptr* p, size_t n, size_t, CUdeviceptr at, unsigned long long) { return g_r36h->reserve(p, n, at); };
  a.cuMemCreate = [](CUhandle* h, size_t n, const CUmemAllocationProp*, unsigned long long) { return g_r36h->create(h, n); };
  a.cuMemMap = [](CUdeviceptr p, size_t n, size_t, CUhandle h, unsigned long long) { return g_r36h->map(p, n, h); };
  a.cuMemSetAccess = [](CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) { return g_r36h->access(); };
  a.cuMemsetD8 = [](CUdeviceptr p, unsigned char v, size_t n) { return g_r36h->set(p, v, n); };
  a.cuMemcpyHtoD = [](CUdeviceptr p, const void* h, size_t n) { return g_r36h->htod(p, h, n); };
  a.cuMemcpyDtoH = [](void* h, CUdeviceptr p, size_t n) { return g_r36h->dtoh(h, p, n); };
  a.cuMemcpyDtoD = [](CUdeviceptr to, CUdeviceptr from, size_t n) { return g_r36h->dtod(to, from, n); };
  a.cuMemGetInfo = [](size_t* f, size_t* t) { return g_r36h->mem_info(f, t); };
  a.cuModuleLoadData = [](CUmodule* m, const void* image) { return g_r36h->load(reinterpret_cast<void**>(m), image); };
  a.cuModuleGetFunction = [](CUfunction* f, CUmodule m, const char* n) { return g_r36h->function(reinterpret_cast<void**>(f), m, n); };
  a.cuModuleGetGlobal = [](CUdeviceptr* p, size_t* n, CUmodule m, const char* s) { return g_r36h->global(p, n, m, s); };
  a.cuFuncSetAttribute = [](CUfunction f, int attr, int v) { return g_r36h->set_attr(f, attr, v); };
  a.cuFuncGetAttribute = [](int* v, int attr, CUfunction f) { return g_r36h->get_attr(v, attr, f); };
  a.cuOccupancyMaxActiveBlocksPerMultiprocessor = [](int* v, CUfunction f, int block, size_t sh) { return g_r36h->occupancy(v, f, block, sh); };
  a.cuLaunchKernel = [](CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sh, void*, void** p, void**) {
    return g_r36h->launch(f, {gx, gy, gz, bx, by, bz, sh}, p, false);
  };
  a.cuLaunchCooperativeKernel = [](CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sh, void*, void** p) {
    return g_r36h->launch(f, {gx, gy, gz, bx, by, bz, sh}, p, true);
  };
  a.cuMemHostRegister = [](void* p, size_t n, unsigned f) { return g_r36h->host_register(p, n, f); };
  a.cuMemHostUnregister = [](void* p) { return g_r36h->host_unregister(p); };
  a.cuMemHostGetDevicePointer = [](CUdeviceptr* d, void* p, unsigned f) { return g_r36h->host_pointer(d, p, f); };
  a.cuMemAlloc = [](CUdeviceptr* p, size_t n) { return g_r36h->alloc(p, n); };
  a.cuMemHostAlloc = [](void** p, size_t n, unsigned) { return g_r36h->host_alloc(p, n); };
  a.cuMemcpyHtoDAsync = [](CUdeviceptr p, const void* h, size_t n, CUstream) { return g_r36h->htod_async(p, h, n); };
  a.cuEventCreate = [](CUevent* e, unsigned f) { return g_r36h->event_create(reinterpret_cast<void**>(e), f); };
  a.cuEventRecord = [](CUevent e, CUstream) { return g_r36h->event_record(e); };
  a.cuEventSynchronize = [](CUevent e) { return g_r36h->event_sync(e); };
  a.cuDriverGetVersion = [](int* v) { return g_r36h->driver_version(v); };
  return true;
}

// (patch 0206) Seconds since this process began (its program's exec does not start it anew: a shell's `exec` counts from the shell's start).
double r36h_life_s() {
  std::FILE* f = std::fopen("/proc/self/stat", "re");
  if (!f) return 0;
  char b[1024];
  const size_t n = std::fread(b, 1, sizeof b - 1, f);
  std::fclose(f);
  b[n] = 0;
  const char* p = std::strrchr(b, ')');   // (field 2, the name, may hold anything; the start is field 22)
  for (int i = 2; p && i < 22; ++i) p = std::strchr(p + 1, ' ');
  timespec up{};
  ::clock_gettime(CLOCK_BOOTTIME, &up);
  return p ? static_cast<double>(up.tv_sec) + 1e-9 * static_cast<double>(up.tv_nsec) - std::strtod(p + 1, nullptr) / static_cast<double>(::sysconf(_SC_CLK_TCK)) : 0;
}

// The program's end, after its last card work: the helper is free for the next one; when none lives, one is started for a program that needed the driver.
void r36h_at_exit() {
  if (!r36h::on()) return;
  if (g_r36h) g_r36h->bye();
  const char* start = "none";
  if (!g_r36h_base.empty() && std::strcmp(g_r36h_no, "-") == 0 && (g_r36h ? g_r36h->lost() : g_r36h_own.load())) {
    const double after = r36h::after_s(), life = r36h_life_s();   // (patch 0206)
    if (after >= 0 && life > r36h::kShortProgram) start = "long";
    else if (after >= 0 && !r36h::in_a_row(g_r36h_base, life, after)) start = "first";
    else if (r36h::alive(g_r36h_base)) start = "alive";
    else start = r36h::start_helper(g_r36h_cli, g_r36h_base, g_r36h_lib, 0, r36h::Life(r36h::idle_s(std::getenv("VGPU_HOST_GPU_HELPER_IDLE_S")), r36h::card_s()), g_r36h_env, g_r36hl_ahead.args());
  }
  const r36h::Stats st = g_r36h ? g_r36h->stats() : r36h::Stats{};
  if (!g_r36hl_mark.empty() && std::strcmp(st.why, "long") == 0) r36hl::mark_long(g_r36hl_mark);   // (patch 0170)
  if (quiet()) return;
  std::fprintf(stderr, "host_gpu_helper: used=%d pid=%d connect_s=%.6f calls=%llu launches=%llu shadows=%llu shadow_mib=%.1f replayed=%llu left=%s local_s=%.6f start=%s not=%s\n", g_r36h ? 1 : 0,
               g_r36h ? g_r36h->helper_pid() : 0, g_r36h_connect_s, static_cast<unsigned long long>(st.calls), static_cast<unsigned long long>(st.launches),
               static_cast<unsigned long long>(st.shadows), st.shadow_mib, static_cast<unsigned long long>(st.replayed), st.why, st.local_s, start, g_r36h_no);
  if (r36hl_on())   // (patch 0170)
    std::fprintf(stderr, "host_gpu_helper_libs: on=1 calls=%llu local=%llu dir=%s\n", static_cast<unsigned long long>(st.libs), static_cast<unsigned long long>(st.libs_local),
                 g_r36hl_ahead.dir.empty() ? "-" : g_r36hl_ahead.dir.c_str());
}
