// Round 26 part D (patch 0061, docs/card-libs-r26.md): the real driver in a link namespace of its own, so that the card's cuBLAS and cuBLASLt can be loaded
// next to it (host_gpu_r26_libs_members.inc). A part of host_gpu.cpp, included before its driver table (Api::load calls r26_open_driver).
//
// Why a namespace: the program runs on the simulator's libcuda.so.1, libcublas.so.13 and libcublasLt.so.13 (same sonames as the real ones, found first
// through LD_LIBRARY_PATH). The real libcublas needs the real libcublasLt (DT_NEEDED) and the real driver (its static CUDA runtime dlopens "libcuda.so.1"),
// and in the program's namespace both names already belong to the simulator. In a namespace made by dlmopen the real driver is loaded first, then the real
// libcublasLt and libcublas by their paths, and every name they look up resolves there. host_gpu itself uses that same driver: there is one driver, one
// context, and the library works on the card's window of the simulator's addresses.
// Only in turbo mode with VGPU_HOST_GPU_LIBS not 0 (vgpu/host_gpu_r26_libs.hpp lib_driver_in_namespace); exact mode and VGPU_HOST_GPU_LIBS=0 load the
// driver as before. If dlmopen fails the driver is loaded as before and the libraries are not used (the reason is in the host_gpu_libs line).
// (dlmopen, dlinfo and LM_ID_NEWLM are in <dlfcn.h> with _GNU_SOURCE; vgpu/host_gpu_r26_libs.hpp is included at the top of host_gpu.cpp.)
//
// Thread keys. A namespace has its own copy of the C library, and each copy hands out pthread keys from its own table, lowest free first, while the values
// live in the thread, which both copies share: the namespace's key 0 is the program's key 0. The driver keeps its per-thread state under the keys it makes,
// so a program that already holds keys (Python does from its start) had its values read as the driver's: cuInit crashed inside its first
// pthread_getspecific (measured: python3 with only ctypes, segmentation fault; the same in a C program with no keys, fine). The two tables are kept apart:
// at load (a constructor, before the program makes keys) the program's copy reserves the highest free keys under 32 (kR26NsKeys of them), which it then
// never uses; before the driver loads, the namespace's copy takes every key under 32 except those, so the driver, cuBLASLt and cuBLAS get them (4 were
// used on the L4 rig). Keys under 32 live in the thread itself; above, the C library allocates a block per thread with its own allocator, which the other
// copy would free at the thread's end. r26_ns_keys_ok tells whether the namespace stayed inside its keys; when it did not the libraries are not used.
constexpr int kR26NsKeys = 12;
NsKeys g_r26_keys;   // the program's reserved keys, which are the namespace's (vgpu/host_gpu_r36_nskeys.hpp)
// Round 28 part Q (patch 0073, docs/libs2-r28.md): with VGPU_HOST_GPU_LIBS2=1 the namespace also holds cuDNN, cuFFT, cuSOLVER and cuSPARSE, and cuDNN alone
// makes more keys than a program has free under 32 (measured with PyTorch: with 15 set apart the namespace ran out, 17 were not free, and with 16 the
// constructor of libcudnn_graph got a key over 32 that Python's copy also had, read Python's value for it and crashed). So the keys 32 to 63, the second
// block of 32, are set apart for the namespace too, whole: the program's copy reserves every one of them that is free at load, the
// namespace's copy takes every key under 64 except the reserved. The block of a thread's values for keys 32 to 63 is memory the C library allocates on
// the first non-null value and frees at the thread's end with its own allocator: r26_thread_enter has the PROGRAM's copy store a value under one of the
// reserved keys first, on every thread the program started that reaches the namespace, so the block is the program's and the program's copy frees it.
// (A thread the namespace's libraries start is the namespace's from start to end.) Without the switch nothing here changes.
// Round 36 part E4 (patch 0168, docs/convlib-r36.md): the keys 64 to 127 as well, all handled as the second block is. 44 keys were one too few when the driver
// had to compile a PTX before cuDNN's load was checked, and two too few for cuDNN's own later libraries, which then shared two numbers with the program's.
// (Round 37 part N, patch 0208: 128 to 255 too, for NVRTC and nvJitLink.)
// The namespace's copy also takes every key it was not given, up to the end of its table, so it cannot hand out one the program may hold.
inline void* r28_ns_mark(int i) { return reinterpret_cast<void*>(static_cast<uintptr_t>(0x52386b6579730000ull + static_cast<unsigned>(i))); }
// The calling thread's values of the reserved keys over 31 set to null by the PROGRAM's C library (which makes the thread's blocks of values for
// them the program's, and removes the constructor's marks): before the namespace runs anything on the thread.
void r28_ns_clear_thread() {
  ns_keys_own_blocks([](unsigned k, const void* v) { pthread_setspecific(k, v); }, g_r26_keys);
}
bool r28_ns_block2() {
  static const bool on = lib2_switches([](const char* n) -> const char* { return vgpu::hostgpu::r28_env(n); }).on;
  return on;
}
using R26KeyCreate = int (*)(pthread_key_t*, void (*)(void*));
using R26KeyDelete = int (*)(pthread_key_t);
R26KeyCreate g_r26_ns_key_create = nullptr;
R26KeyDelete g_r26_ns_key_delete = nullptr;
// The namespace's C library sets up its per-thread character tables (__ctype_init) on the threads it starts and on the main thread; a thread the program
// started has none there, and the first isspace on it crashed (measured: cuBLASLt on the warm thread; the driver's PTX compiler on Ollama's main thread).
// r26_thread_enter does it once per thread: in Runtime::for_device (every runtime.cpp entry), on the start and warm threads, before a pull from the card
// (the gate) and before the libraries run.
std::atomic<void (*)()> g_r26_ns_ctype_init{nullptr};
void r26_thread_enter() {
  thread_local bool done = false;   // (set only once it is done: a thread that came here before the namespace existed comes again)
  if (done) return;
  if (void (*f)() = g_r26_ns_ctype_init.load(std::memory_order_acquire)) {
    r28_ns_clear_thread();   // (round 28)
    f();
    done = true;
  }
}

__attribute__((constructor)) void r26_reserve_keys() {
  if (!lib_driver_in_namespace(std::getenv("VGPU_HOST_GPU"), std::getenv("VGPU_HOST_GPU_LIBS"))) return;
  g_r26_keys = ns_keys_reserve([](unsigned* k) { return pthread_key_create(k, nullptr); }, [](unsigned k) { pthread_key_delete(k); }, kR26NsKeys, r28_ns_block2());
  // (Round 28.) The runtime is linked into two of the shim libraries (libcudart and libcuda), so this constructor runs twice in a process, both times on
  // the main thread, and the first run takes every key over 31. It leaves a mark as the main thread's value of each key it took; the other copy,
  // which got none, finds them there. (Not the environment: a setenv here makes the environment a heap array that the program's next setenv frees
  // while the namespace's C library still reads it.) r28_ns_clear_thread takes the marks away before the namespace runs anything on a thread.
  if (r28_ns_block2()) {
    const bool first = g_r26_keys.upper();
    for (unsigned k = 32; k < 32 * kNsKeyBlocks; ++k) {
      if (first && g_r26_keys.has(k)) pthread_setspecific(k, r28_ns_mark(static_cast<int>(k)));
      if (!first && pthread_getspecific(k) == r28_ns_mark(static_cast<int>(k))) g_r26_keys.add(k);
    }
  }
  if (!g_r26_keys.m[0]) g_r26_keys = NsKeys{};   // (not enough under 32: this copy loads the driver as before; the keys over 31 stay set apart for the other copy)
}

// The namespace's C library, first in a new namespace, its keys set apart; the namespace (LM_ID_NEWLM's) or -1 on failure with the reason.
char** r36ls_take_env();   // (host_gpu.cpp)
Lmid_t r26_ns_with_keys(std::string& why) {
  if (!g_r26_keys.m[0]) {
    why = "the program had no free thread keys under 32 at load";
    return -1;
  }
  void* lc = dlmopen(LM_ID_NEWLM, "libc.so.6", RTLD_NOW | RTLD_LOCAL);
  Lmid_t ns = -1;
  if (!lc || dlinfo(lc, RTLD_DI_LMID, &ns)) {
    const char* e = dlerror();
    why = std::string("dlmopen of the C library failed: ") + (e ? e : "?");
    return -1;
  }
  g_r26_ns_key_create = reinterpret_cast<R26KeyCreate>(dlsym(lc, "pthread_key_create"));
  g_r26_ns_key_delete = reinterpret_cast<R26KeyDelete>(dlsym(lc, "pthread_key_delete"));
  g_r26_ns_ctype_init = reinterpret_cast<void (*)()>(dlsym(lc, "__ctype_init"));   // (set before the driver loads; read by any thread)
  if (!g_r26_ns_key_create || !g_r26_ns_key_delete || !g_r26_ns_ctype_init) {
    why = "the namespace's C library has no pthread_key_create";
    return -1;
  }
  // (Round 36, patch 0189, docs/addmm-r36.md.) The namespace's C library starts with the address of the program's array of variables. The program's next setenv of a new name
  // may free that array: the driver's getenv then read freed memory and the process crashed. The namespace gets a copy that nothing frees or changes.
  if (char*** env = reinterpret_cast<char***>(dlsym(lc, "environ"))) *env = r36ls_take_env();
  r28_ns_clear_thread();   // (round 28: the loading thread, before the namespace's libraries make keys)
  ns_keys_confine([](unsigned* k) { return g_r26_ns_key_create(k, nullptr); }, [](unsigned k) { g_r26_ns_key_delete(k); }, g_r26_keys);
  return ns;
}

int r26_ns_next_key() {   // (-1: no namespace, or no key left in the table)
  return g_r26_ns_key_create ? ns_keys_next([](unsigned* k) { return g_r26_ns_key_create(k, nullptr); }, [](unsigned k) { g_r26_ns_key_delete(k); }) : -1;
}

// Whether the namespace's next key is still one of the reserved (so all it took so far were).
bool r26_ns_keys_ok() {
  const int k = r26_ns_next_key();
  return k >= 0 && g_r26_keys.has(static_cast<unsigned>(k));
}

// The keys set apart, those of them the namespace holds and its next one: for the message when it ran out (round 28) and the summary (round 36).
std::string r28_ns_keys_text() {
  const int next = r26_ns_next_key();
  char buf[96];
  std::snprintf(buf, sizeof buf, "set apart: %u, used: %u, its next key: %d", g_r26_keys.count(), next < 0 ? g_r26_keys.count() : g_r26_keys.below(static_cast<unsigned>(next)), next);
  return buf;
}

std::mutex g_r26_ns_mu;
// This thread's library call was answered 3 (its shape is being warmed, lib_warm_start): patch 0029 takes its products as before, until lib_done.
thread_local bool t_r26_old_path = false;
void* g_r26_driver = nullptr;     // the driver loaded in its own namespace (one for every simulated device)
std::string g_r26_driver_path;
std::string g_r26_ns_why;         // why the driver is not in a namespace of its own, when it is not

void* r26_open_driver(const char* path) {
  if (!lib_driver_in_namespace(std::getenv("VGPU_HOST_GPU"), std::getenv("VGPU_HOST_GPU_LIBS"))) {
    std::lock_guard<std::mutex> g(g_r26_ns_mu);
    g_r26_ns_why = "VGPU_HOST_GPU_LIBS=0 or not turbo mode";
    return dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
  }
  std::lock_guard<std::mutex> g(g_r26_ns_mu);
  if (g_r26_driver && g_r26_driver_path == path) return g_r26_driver;
  if (!g_r26_driver) {
    const Lmid_t ns = r26_ns_with_keys(g_r26_ns_why);
    if (ns != -1) {
      if (void* h = dlmopen(ns, path, RTLD_NOW | RTLD_LOCAL)) {
        g_r26_driver = h;
        g_r26_driver_path = path;
        return h;
      }
      const char* e = dlerror();
      g_r26_ns_why = std::string("dlmopen of the driver failed: ") + (e ? e : "?");
    }
  }
  return dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
}
