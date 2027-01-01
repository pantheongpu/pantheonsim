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
uint32_t g_r26_key_mask = 0;   // the program's reserved keys, which are the namespace's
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
    f();
    done = true;
  }
}

__attribute__((constructor)) void r26_reserve_keys() {
  if (!lib_driver_in_namespace(std::getenv("VGPU_HOST_GPU"), std::getenv("VGPU_HOST_GPU_LIBS"))) return;
  pthread_key_t got[32];
  int n = 0;
  pthread_key_t k;
  while (n < 32 && pthread_key_create(&k, nullptr) == 0) {
    if (k >= 32) {
      pthread_key_delete(k);
      break;
    }
    got[n++] = k;
  }
  if (n < kR26NsKeys) {   // (not enough: nothing reserved, the driver loads as before)
    for (int i = 0; i < n; ++i) pthread_key_delete(got[i]);
    return;
  }
  for (int i = 0; i < n; ++i) {
    if (i >= n - kR26NsKeys) g_r26_key_mask |= 1u << got[i];
    else pthread_key_delete(got[i]);
  }
}

// The namespace's C library, first in a new namespace, its keys set apart; the namespace (LM_ID_NEWLM's) or -1 on failure with the reason.
Lmid_t r26_ns_with_keys(std::string& why) {
  if (!g_r26_key_mask) {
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
  pthread_key_t k;
  while (g_r26_ns_key_create(&k, nullptr) == 0) {   // (every key under 32; the reserved ones go back)
    if (k >= 32) {
      g_r26_ns_key_delete(k);
      break;
    }
  }
  for (pthread_key_t i = 0; i < 32; ++i)
    if (g_r26_key_mask >> i & 1) g_r26_ns_key_delete(i);
  return ns;
}

// Whether the namespace's next key is still one of the reserved (so all it took so far were).
bool r26_ns_keys_ok() {
  if (!g_r26_ns_key_create) return false;
  pthread_key_t k;
  if (g_r26_ns_key_create(&k, nullptr)) return false;
  g_r26_ns_key_delete(k);
  return k < 32 && (g_r26_key_mask >> k & 1);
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
