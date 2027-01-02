// Round 36 part V (patch 0158, docs/helper-r36.md): VGPU_HOST_GPU_HELPER, a process that keeps the card's driver up between programs. Off unless set.
//
// Why: a process pays about 0.13 s for the driver's start (cuInit, the context, pinned memory) and 0.07 s for its teardown at exit [measured, A10G,
// driver 620.70.10]. A program of 0.2 to 1 s pays them every time it runs. The driver cannot be used in a forked child of an initialised process
// (error 3 [measured]), so a warm process cannot hand its context over: it has to make the calls itself.
//
// What: `vgpu __turbo-helper` holds a started driver and an empty context, and waits on a socket. A program that finds it makes the driver calls of the
// card path (the runtime's Api table) through it: the call's arguments in shared memory, the bulk data in pinned shared memory. One program at a time;
// a second one finds no socket and starts its own driver, as without the switch. When the program ends the helper frees everything it made and waits
// again; after VGPU_HOST_GPU_HELPER_IDLE_S (60) seconds with no program it exits. A program that finds no helper starts one at its exit.
//
// The program never depends on it (Client::go_local): the card memory of a session is made exportable and its descriptors are sent to the program,
// which keeps the memory alive when the helper dies [measured: 256 MiB read back whole after a SIGKILL of the owner]. When the helper is gone, or a
// call needs what it does not serve, the program starts its own driver, maps the same memory at the same addresses, loads its modules again and goes on.
//  * One call at a time is out, a launch among them, and each is waited for in the helper: between two the memory is what the finished launches made of it.
//  * A launch in flight when the helper dies has written part of its output. Before a launch the program says whether the simulator still has every byte
//    (`clean`): then the launch is answered as failed and the simulator runs it. Otherwise the memory was copied aside on the card before
//    (Client::shadow, one copy for up to kJournal launches and small host writes); it is put back and what came since is done again on the program's own driver.
// Who may connect: the socket is in a directory of mode 0700 owned by the user, and both ends check the other's uid (SO_PEERCRED).
//
// No CUDA header and no simulator here: the driver is a table of functions (Drv), so tests/unit/test_turbo_helper_r36.cpp runs both ends on a fake one.
#pragma once

#include <dlfcn.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/eventfd.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r34_secondrun.hpp"   // (cli_path, hash_text)
#include "vgpu/host_gpu_r36_helperlibs.hpp"   // (patch 0170: VGPU_HOST_GPU_HELPER_LIBS, the card's cuBLAS kept in the helper)

extern char** environ;

namespace vgpu::hostgpu::r36h {

using u64 = unsigned long long;

inline bool on_value(const char* v) { return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
// (patch 0206, docs/helperdef-r37.md) VGPU_HOST_GPU_HELPER_AUTO: the helper as a default could be. Only while VGPU_HOST_GPU_HELPER is not set at all, whose
// value then says it: the helper starts for the second short program in a row (kAutoAfter), and keeps the card's memory for kAutoCard seconds, not for its life.
inline bool auto_on() { return !std::getenv("VGPU_HOST_GPU_HELPER") && on_value(r28_env("VGPU_HOST_GPU_HELPER_AUTO")); }
inline bool on() { return on_value(r28_env("VGPU_HOST_GPU_HELPER")) || auto_on(); }
constexpr double kAutoAfter = 60, kAutoCard = 1;
constexpr double kLook = 0.02;         // seconds between an idle helper's looks at whether another process has come to the card (0.15 ms each)
constexpr double kShortProgram = 10;   // seconds a program may live and still count as a short one
inline double seconds(const char* v, double unset) {
  if (!v || !*v) return unset;
  char* end = nullptr;
  const double s = std::strtod(v, &end);
  return *end || !(s >= 0) ? unset : std::min(s, 3600.0);
}
// VGPU_HOST_GPU_HELPER_CARD_S: seconds after a program for which an idle helper keeps its context, which is all the card memory it holds (250 MiB [measured,
// A10G]); after that only the driver is up, and the next program waits for a new context. Less than 0: for the helper's life, as patch 0158.
inline double card_s() { return seconds(r28_env("VGPU_HOST_GPU_HELPER_CARD_S"), auto_on() ? kAutoCard : -1); }
// VGPU_HOST_GPU_HELPER_AFTER: a program starts a helper only when another short one ended at most this many seconds before it began. Less than 0: always.
inline double after_s() { return seconds(r28_env("VGPU_HOST_GPU_HELPER_AFTER"), auto_on() ? kAutoAfter : -1); }
// Seconds a helper waits for a program before it exits (1 to 3600).
inline int idle_s(const char* v) {
  if (!v || !*v) return 60;
  char* end = nullptr;
  const long s = std::strtol(v, &end, 10);
  return *end || s < 1 ? 60 : static_cast<int>(std::min(s, 3600L));
}
inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr int kAsserted = 710, kTrapped = 719;   // CUDA_ERROR_ASSERT, CUDA_ERROR_LAUNCH_FAILED
constexpr int kGone = 999;          // (CUDA_ERROR_UNKNOWN) the helper died and the program could not go on by itself, or a clean launch was lost
constexpr uint32_t kProtocol = 3;   // (2: patch 0170's library calls; 3: patch 0189's settings in them)
constexpr size_t kGranule = 2ull << 20;
constexpr size_t kPayload = 1ull << 20;                             // arguments, names
constexpr size_t kStaging = 48ull << 20, kScratch = 4ull << 20, kHalf = kScratch / 2;     // the runtime's pinned 16 MiB blocks; the synchronous copies and the images
constexpr size_t kJournal = 512, kJournalWrite = 1u << 20, kJournalBytes = 8u << 20;   // launches and host writes done again at most; the writes' bytes
constexpr uint64_t kLongProgram = 8192;                             // launches after which the program's own driver takes over (each call here costs a few us)

struct Mem { int type, handles, loc_type, loc_id; void* w; unsigned char flags[8]; };   // CUmemAllocationProp
struct Access { int loc_type, loc_id, flags; };                                        // CUmemAccessDesc
static_assert(sizeof(Mem) == 32 && sizeof(Access) == 12);

// The driver's entries used on both sides.
#define VGPU_R36H_CALLS(X)                                                                                                                                   \
  X(cuInit, "cuInit", (unsigned))                                                                                                                            \
  X(cuDeviceGet, "cuDeviceGet", (int*, int))                                                                                                                 \
  X(cuDeviceGetCount, "cuDeviceGetCount", (int*))                                                                                                            \
  X(cuDeviceGetAttribute, "cuDeviceGetAttribute", (int*, int, int))                                                                                          \
  X(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain", (void**, int))                                                                                     \
  X(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2", (int))                                                                                        \
  X(cuCtxSetCurrent, "cuCtxSetCurrent", (void*))                                                                                                             \
  X(cuCtxSynchronize, "cuCtxSynchronize", ())                                                                                                                \
  X(cuMemAddressReserve, "cuMemAddressReserve", (u64*, size_t, size_t, u64, u64))                                                                            \
  X(cuMemAddressFree, "cuMemAddressFree", (u64, size_t))                                                                                                     \
  X(cuMemCreate, "cuMemCreate", (u64*, size_t, const Mem*, u64))                                                                                             \
  X(cuMemRelease, "cuMemRelease", (u64))                                                                                                                     \
  X(cuMemMap, "cuMemMap", (u64, size_t, size_t, u64, u64))                                                                                                   \
  X(cuMemUnmap, "cuMemUnmap", (u64, size_t))                                                                                                                 \
  X(cuMemSetAccess, "cuMemSetAccess", (u64, size_t, const Access*, size_t))                                                                                  \
  X(cuMemExportToShareableHandle, "cuMemExportToShareableHandle", (void*, u64, int, u64))                                                                    \
  X(cuMemImportFromShareableHandle, "cuMemImportFromShareableHandle", (u64*, void*, int))                                                                    \
  X(cuMemsetD8, "cuMemsetD8_v2", (u64, unsigned char, size_t))                                                                                               \
  X(cuMemcpyHtoD, "cuMemcpyHtoD_v2", (u64, const void*, size_t))                                                                                             \
  X(cuMemcpyDtoH, "cuMemcpyDtoH_v2", (void*, u64, size_t))                                                                                                   \
  X(cuMemcpyDtoD, "cuMemcpyDtoD_v2", (u64, u64, size_t))                                                                                                     \
  X(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", (u64, const void*, size_t, void*))                                                                            \
  X(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2", (void*, u64, size_t, void*))                                                                                  \
  X(cuMemAlloc, "cuMemAlloc_v2", (u64*, size_t))                                                                                                             \
  X(cuMemFree, "cuMemFree_v2", (u64))                                                                                                                        \
  X(cuMemGetInfo, "cuMemGetInfo_v2", (size_t*, size_t*))                                                                                                     \
  X(cuMemHostRegister, "cuMemHostRegister_v2", (void*, size_t, unsigned))                                                                                    \
  X(cuMemHostUnregister, "cuMemHostUnregister", (void*))                                                                                                     \
  X(cuMemHostGetDevicePointer, "cuMemHostGetDevicePointer_v2", (u64*, void*, unsigned))                                                                      \
  X(cuEventCreate, "cuEventCreate", (void**, unsigned))                                                                                                      \
  X(cuEventRecord, "cuEventRecord", (void*, void*))                                                                                                          \
  X(cuEventSynchronize, "cuEventSynchronize", (void*))                                                                                                       \
  X(cuEventDestroy, "cuEventDestroy_v2", (void*))                                                                                                            \
  X(cuModuleLoadData, "cuModuleLoadData", (void**, const void*))                                                                                             \
  X(cuModuleUnload, "cuModuleUnload", (void*))                                                                                                               \
  X(cuModuleGetFunction, "cuModuleGetFunction", (void**, void*, const char*))                                                                                \
  X(cuModuleGetGlobal, "cuModuleGetGlobal_v2", (u64*, size_t*, void*, const char*))                                                                          \
  X(cuFuncSetAttribute, "cuFuncSetAttribute", (void*, int, int))                                                                                             \
  X(cuFuncGetAttribute, "cuFuncGetAttribute", (int*, int, void*))                                                                                            \
  X(cuOccupancyMaxActiveBlocksPerMultiprocessor, "cuOccupancyMaxActiveBlocksPerMultiprocessor", (int*, void*, int, size_t))                                  \
  X(cuLaunchKernel, "cuLaunchKernel", (void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**))                   \
  X(cuLaunchCooperativeKernel, "cuLaunchCooperativeKernel", (void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**))    \
  X(cuDriverGetVersion, "cuDriverGetVersion", (int*))

struct Drv {
#define X(n, sym, args) int(*n) args = nullptr;
  VGPU_R36H_CALLS(X)
#undef X
  bool load(void* lib) {
#define X(n, sym, args) \
  if (!(n = reinterpret_cast<decltype(n)>(::dlsym(lib, sym)))) return false;
    VGPU_R36H_CALLS(X)
#undef X
    return true;
  }
};
// A driver that is not there: every call fails.
template <class... A>
int gone_call(A...) { return kGone; }
inline Drv dead_driver() {
  Drv d;
#define X(n, sym, args) d.n = &gone_call;
  VGPU_R36H_CALLS(X)
#undef X
  return d;
}
// The bytes of an image given to cuModuleLoadData, which takes no size: a cubin (ELF64), a fatbin container, else PTX text.
inline size_t image_size(const void* image) {
  const auto* p = static_cast<const uint8_t*>(image);
  const auto at = [&](size_t off, auto v) { return std::memcpy(&v, p + off, sizeof v), v; };
  if (std::memcmp(p, "\x7f" "ELF", 4) == 0) {
    const uint64_t phoff = at(32, uint64_t{}), shoff = at(40, uint64_t{});
    const uint64_t phes = at(54, uint16_t{}), phn = at(56, uint16_t{}), shes = at(58, uint16_t{}), shn = at(60, uint16_t{});
    uint64_t end = std::max(phoff + phes * phn, shoff + shes * shn);
    for (uint64_t i = 0; i < shn; ++i) {
      const uint64_t h = shoff + i * shes;
      if (at(h + 4, uint32_t{}) != 8 /* SHT_NOBITS */) end = std::max(end, at(h + 24, uint64_t{}) + at(h + 32, uint64_t{}));
    }
    return end;
  }
  if (at(0, uint32_t{}) == 0xBA55ED50u) return at(6, uint16_t{}) + at(8, uint64_t{});
  return std::strlen(reinterpret_cast<const char*>(image)) + 1;
}
constexpr int kFdHandle = 1;   // CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

// ---- the shared memory: one call at a time ----------------------------------------------------------------------------------------------------------

enum Op : uint32_t {
  kAttr = 1, kInfo, kReserve, kCreate, kMap, kAccess, kSet, kHtoD, kDtoH, kDtoD, kHtoDAsync, kDtoHAsync, kEvCreate, kEvRecord, kEvSync, kImage, kLoad, kGetFn,
  kGetGlobal, kSetAttr, kGetAttr, kOccupancy, kLaunch, kSync, kCopyAll, kLibOpen, kLib,
};
struct Ctl {
  std::atomic<uint32_t> req, rsp;               // counters: a call is out while they differ
  std::atomic<uint32_t> req_sleeps, rsp_sleeps; // the reader sleeps on the futex and must be woken
  uint32_t op, len;
  int32_t result, has_fd;
  u64 a[10];
};
constexpr size_t kCtl = 4096, kShm = kCtl + kPayload + kStaging + kScratch;
constexpr size_t kBulk = kCtl + kPayload;   // pinned from here

struct Hello {
  uint32_t magic, protocol;
  int32_t pid, version, count, device;
  u64 shm;
};
constexpr uint32_t kMagic = 0x48505647;

inline void futex_wait(std::atomic<uint32_t>& w, uint32_t seen, int ms) {
  timespec ts{ms / 1000, (ms % 1000) * 1000000L};
  ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&w), FUTEX_WAIT, seen, &ts, nullptr, 0);
}
inline void futex_wake(std::atomic<uint32_t>& w) { ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&w), FUTEX_WAKE, 1, nullptr, nullptr, 0); }
inline void relax() {
#if defined(__x86_64__)
  __builtin_ia32_pause();
#endif
}
// Waits until `w` is no longer `seen`: a short spin, then the futex. False: `gone` said the other side is not there.
template <class Gone>
bool wait_change(std::atomic<uint32_t>& w, uint32_t seen, std::atomic<uint32_t>& sleeps, Gone&& gone, double spin_s = 50e-6) {
  const double until = now_s() + spin_s;
  for (;;) {
    for (int i = 0; i < 64; ++i) {
      if (w.load(std::memory_order_acquire) != seen) return true;
      relax();
    }
    if (now_s() >= until) break;
  }
  for (;;) {
    sleeps.store(1, std::memory_order_seq_cst);
    if (w.load(std::memory_order_seq_cst) == seen) futex_wait(w, seen, 20);
    sleeps.store(0, std::memory_order_relaxed);
    if (w.load(std::memory_order_acquire) != seen) return true;
    if (gone()) return w.load(std::memory_order_acquire) != seen;
  }
}
inline void post(std::atomic<uint32_t>& w, std::atomic<uint32_t>& sleeps) {
  w.fetch_add(1, std::memory_order_seq_cst);
  if (sleeps.load(std::memory_order_seq_cst)) futex_wake(w);
}
inline bool hung_up(int sock) {
  pollfd p{sock, POLLRDHUP, 0};
  return ::poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL));
}
inline bool same_user(int sock) {
  ucred c{};
  socklen_t n = sizeof c;
  return ::getsockopt(sock, SOL_SOCKET, SO_PEERCRED, &c, &n) == 0 && c.uid == ::geteuid();
}
inline bool send_msg(int sock, const void* p, size_t n, int fd) {
  iovec io{const_cast<void*>(p), n};
  alignas(cmsghdr) char cb[CMSG_SPACE(sizeof(int))] = {};
  msghdr m{};
  m.msg_iov = &io, m.msg_iovlen = 1;
  if (fd >= 0) {
    m.msg_control = cb, m.msg_controllen = sizeof cb;
    cmsghdr* c = CMSG_FIRSTHDR(&m);
    c->cmsg_level = SOL_SOCKET, c->cmsg_type = SCM_RIGHTS, c->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(c), &fd, sizeof fd);
  }
  ssize_t r;
  while ((r = ::sendmsg(sock, &m, MSG_NOSIGNAL)) < 0 && errno == EINTR) {}
  return r == static_cast<ssize_t>(n);
}
// One message of n bytes with a descriptor, within `ms`. Returns the descriptor, or -1.
inline int recv_msg(int sock, void* p, size_t n, int ms) {
  pollfd pf{sock, POLLIN, 0};
  if (::poll(&pf, 1, ms) <= 0) return -1;
  iovec io{p, n};
  alignas(cmsghdr) char cb[CMSG_SPACE(sizeof(int))] = {};
  msghdr m{};
  m.msg_iov = &io, m.msg_iovlen = 1, m.msg_control = cb, m.msg_controllen = sizeof cb;
  const ssize_t r = ::recvmsg(sock, &m, MSG_CMSG_CLOEXEC);
  int fd = -1;
  if (r > 0)
    for (cmsghdr* c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c))
      if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS && c->cmsg_len == CMSG_LEN(sizeof(int))) std::memcpy(&fd, CMSG_DATA(c), sizeof fd);
  if (r != static_cast<ssize_t>(n) && fd >= 0) ::close(fd), fd = -1;
  return fd;
}

// ---- where the socket is ----------------------------------------------------------------------------------------------------------------------------

// A directory only this user can enter: made if it is not there; refused if it is a link, another user's, or open to others.
inline bool private_dir(const std::string& d) {
  if (::mkdir(d.c_str(), 0700) != 0 && errno != EEXIST) return false;
  struct stat st;
  return ::lstat(d.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == ::geteuid() && (st.st_mode & 077) == 0;
}
// "" when there is none. VGPU_HOST_GPU_HELPER_DIR (tests), $XDG_RUNTIME_DIR/vgpu-helper, else /tmp/vgpu-helper-<uid>.
inline std::string run_dir() {
  if (const char* v = std::getenv("VGPU_HOST_GPU_HELPER_DIR"); v && *v) return private_dir(v) ? v : "";
  if (const char* v = std::getenv("XDG_RUNTIME_DIR"); v && *v == '/')
    if (const std::string d = std::string(v) + "/vgpu-helper"; private_dir(d)) return d;
  const std::string d = "/tmp/vgpu-helper-" + std::to_string(::geteuid());
  return private_dir(d) ? d : "";
}
// What a helper is good for: this build, this driver library, this device, this driver environment.
inline std::string key(const std::string& cli, const std::string& lib, int device, char** env = environ) {
  struct stat st{};
  ::stat(cli.c_str(), &st);
  std::string t = std::to_string(kProtocol) + "\n" + cli + "\n" + std::to_string(st.st_size) + "\n" + std::to_string(st.st_mtim.tv_sec) + "." + std::to_string(st.st_mtim.tv_nsec) + "\n" + lib +
                  "\n" + std::to_string(device) + "\n";
  std::vector<std::string> v;
  for (char** e = env; e && *e; ++e)
    if (std::strncmp(*e, "CUDA_", 5) == 0) v.push_back(*e);
  std::sort(v.begin(), v.end());
  for (const std::string& s : v) t += s + "\n";
  return r34sr::hash_text(t.data(), t.size());
}
inline bool socket_name(const std::string& path, sockaddr_un* a) {
  std::memset(a, 0, sizeof *a);
  a->sun_family = AF_UNIX;
  if (path.size() >= sizeof a->sun_path) return false;
  std::memcpy(a->sun_path, path.c_str(), path.size());
  return true;
}
// The first byte of <base>.lock: 's' starting, 'w' waits for a program, 'b' serves one, 'f' frees what the last one left, 'e' ends (idle); (patch 0206) 'd'
// waits with only the driver up, or is giving its context back, 't' makes the context for a program that has come.
inline void set_state(int lock, char c) {
  if (::pwrite(lock, &c, 1, 0) != 1) {}
}
inline char state(const std::string& base) {
  const int fd = ::open((base + ".lock").c_str(), O_RDONLY | O_CLOEXEC);
  char c = 0;
  if (fd >= 0) {
    if (::pread(fd, &c, 1, 0) != 1) c = 0;
    ::close(fd);
  }
  return c;
}
// Whether a helper lives (it holds <base>.lock for its life).
inline bool alive(const std::string& base) {
  const int fd = ::open((base + ".lock").c_str(), O_RDWR | O_CLOEXEC);
  if (fd < 0) return false;
  const bool held = ::flock(fd, LOCK_EX | LOCK_NB) != 0;
  ::close(fd);
  return held;
}
// (patch 0206) A short program that needed the driver has ended now, and lived `life` seconds. Whether another one ended at most `after` seconds before this
// one began: <base>.seen, whose time is the last such end. (A clock that was set back: no.)
inline bool in_a_row(const std::string& base, double life, double after) {
  const int fd = ::open((base + ".seen").c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd < 0) return false;
  struct stat st{};
  timespec now{};
  ::clock_gettime(CLOCK_REALTIME, &now);
  const bool have = ::fstat(fd, &st) == 0 && st.st_size > 0;
  const double ago = static_cast<double>(now.tv_sec - st.st_mtim.tv_sec) + 1e-9 * static_cast<double>(now.tv_nsec - st.st_mtim.tv_nsec);
  if (::pwrite(fd, "1", 1, 0) != 1) {}
  ::futimens(fd, nullptr);
  ::close(fd);
  return have && ago >= -0.1 && ago - life <= after;
}
// (patch 0206) What the program's history says after this run. It weighs the simulator against the driver's start, which a run with a helper waiting does not
// see: its card path is dearer and its start next to free. Such a run leaves the verdict as it was; else a program that is shorter in the simulator would start
// the driver again in every later run without a helper (Rodinia pathfinder, A10G: 1.03 s instead of 0.95 s).
template <class V>
V kept_verdict(bool waited, V was, V now) {
  return waited ? was : now;
}
// How long a helper lives without a program, and for how much of that it keeps the card's memory; one string, the command's fifth word.
struct Life {
  int idle = 60;
  double card = -1;   // seconds; less than 0: all of it
  int lock = -1;      // the lock's descriptor, from the helper this one goes on for (Server::give)
  double left = -1;   // seconds of `idle` left to that one; less than 0: all
  Life(int i = 60, double c = -1, int l = -1, double r = -1) : idle(i), card(c), lock(l), left(r) {}
  std::string text() const { return std::to_string(idle) + "," + std::to_string(card) + "," + std::to_string(lock) + "," + std::to_string(left); }
  static Life from(const std::string& t) {
    Life l;
    const size_t a = t.find(','), b = a == std::string::npos ? a : t.find(',', a + 1), c = b == std::string::npos ? b : t.find(',', b + 1);
    l.idle = idle_s(t.substr(0, a).c_str());
    if (a != std::string::npos) l.card = std::strtod(t.c_str() + a + 1, nullptr);
    if (b != std::string::npos) l.lock = std::atoi(t.c_str() + b + 1);
    if (c != std::string::npos) l.left = std::strtod(t.c_str() + c + 1, nullptr);
    return l;
  }
};
// Starts a helper, detached, with the driver environment `env` (its CUDA_ variables, HOME, PATH; nothing else of the program's reaches it).
// `more`: arguments after the fifth (patch 0170: the card's libraries to load before the first program comes).
inline const char* start_helper(const std::string& cli, const std::string& base, const std::string& lib, int device, const Life& life, const std::vector<std::string>& cuda_env,
                                const std::vector<std::string>& more = {}) {
  if (cli.empty()) return "no_cli";
  std::vector<std::string> args = {cli, "__turbo-helper", lib, std::to_string(device), base, life.text()};
  args.insert(args.end(), more.begin(), more.end());
  std::vector<std::string> env = cuda_env;
  for (const char* k : {"HOME", "PATH"})
    if (const char* v = std::getenv(k)) env.push_back(std::string(k) + "=" + v);
  std::vector<char*> argv, envp;
  for (std::string& s : args) argv.push_back(s.data());
  for (std::string& s : env) envp.push_back(s.data());
  argv.push_back(nullptr), envp.push_back(nullptr);
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
  posix_spawn_file_actions_t fa;
  posix_spawnattr_t at;
  if (::posix_spawn_file_actions_init(&fa)) return "spawn_failed";
  if (::posix_spawnattr_init(&at)) return ::posix_spawn_file_actions_destroy(&fa), "spawn_failed";
  sigset_t none, all;
  sigemptyset(&none), sigfillset(&all);
  bool ok = ::posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSID | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF) == 0 && ::posix_spawnattr_setsigmask(&at, &none) == 0 &&
            ::posix_spawnattr_setsigdefault(&at, &all) == 0;
  for (int fd : {0, 1, 2}) ok = ok && ::posix_spawn_file_actions_addopen(&fa, fd, "/dev/null", O_RDWR, 0) == 0;
  ok = ok && ::posix_spawn_file_actions_addclosefrom_np(&fa, 3) == 0;   // (none of the program's descriptors)
  pid_t pid = 0;
  ok = ok && ::posix_spawn(&pid, argv[0], &fa, &at, argv.data(), envp.data()) == 0;
  ::posix_spawnattr_destroy(&at);
  ::posix_spawn_file_actions_destroy(&fa);
  return ok ? "started" : "spawn_failed";
#else
  return "no_spawn";   // (glibc before 2.34: no closefrom action; the switch does nothing)
#endif
}

// ---- the helper -------------------------------------------------------------------------------------------------------------------------------------

// (patch 0170) What a helper loads before it listens: the directory and version of the card's cuBLAS, its workspace, and the simulator's window.
struct LibsAhead {
  std::string dir;
  int ver = 0;
  size_t workspace = 0;
  u64 window = 0;
  size_t window_bytes = 0;
  std::string dnn_dir;   // "": no cuDNN
  std::vector<std::string> args() const {
    if (dir.empty()) return {};
    return {dir, std::to_string(ver), std::to_string(workspace), std::to_string(window), std::to_string(window_bytes), dnn_dir.empty() ? "-" : dnn_dir};
  }
  static LibsAhead from(const std::vector<std::string>& a, size_t at) {
    LibsAhead l;
    if (a.size() != at + 6) return l;
    const auto n = [&](size_t i) { return std::strtoull(a[at + i].c_str(), nullptr, 10); };
    l.dir = a[at], l.ver = static_cast<int>(n(1)), l.workspace = n(2), l.window = n(3), l.window_bytes = n(4);
    if (a[at + 5] != "-") l.dnn_dir = a[at + 5];
    return l;
  }
};

class Server {
 public:
  Server(const Drv& d, int device, int device_handle, int lock, r36hl::Loads load = {}) : d_(d), dev_(device), dev_h_(device_handle), lock_(lock), load_(std::move(load)) {}

  // (patch 0170) The card's cuBLAS, loaded before a program asks for it. Its memory must not lie where a program's window will be: the window is held meanwhile.
  void preload(const LibsAhead& l) {
    u64 p = 0;
    if (!l.window || d_.cuMemAddressReserve(&p, l.window_bytes, 0, l.window, 0)) return;
    if (p == l.window) {
      blas_.open(card(), load_.blas, l.dir, l.ver, l.workspace);
      if (!l.dnn_dir.empty()) dnn_.open(card(), load_.dnn, l.dnn_dir);
    }
    d_.cuMemAddressFree(p, l.window_bytes);
  }

  // The shared memory; take() pins its bulk part.
  bool prepare() {
    shm_fd_ = static_cast<int>(::syscall(SYS_memfd_create, "vgpu-helper", 3u /* MFD_CLOEXEC | MFD_ALLOW_SEALING */));
    if (shm_fd_ < 0 || ::ftruncate(shm_fd_, kShm) != 0) return false;
    ::fcntl(shm_fd_, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW);   // (a program cannot take the pages away under the helper)
    void* p = ::mmap(nullptr, kShm, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd_, 0);
    if (p == MAP_FAILED) return false;
    m_ = static_cast<uint8_t*>(p);
    c_ = reinterpret_cast<Ctl*>(m_);
    return true;
  }

  // (patch 0206) The context, current on this thread: all the card memory an idle helper has. The staging is pinned beside the program's first calls (a copy
  // from memory not pinned yet is right, only slower). False: the card has no room for it, and nothing is held.
  bool take() {
    if (ctx_) return true;
    if (d_.cuDevicePrimaryCtxRetain(&ctx_, dev_h_) || !ctx_) return ctx_ = nullptr, false;
    if (d_.cuCtxSetCurrent(ctx_)) return drop_ctx(), false;
    scratch_pinned_ = d_.cuMemHostRegister(m_ + kBulk + kStaging, kScratch, 0) == 0;
    pin_ = std::thread([this] {
      ::madvise(m_ + kBulk, kStaging, 23 /* MADV_POPULATE_WRITE */);   // (30 of the 37 ms are the pages', which must not keep the driver from the program's calls [measured, A10G])
      staging_pinned_ = d_.cuCtxSetCurrent(ctx_) == 0 && d_.cuMemHostRegister(m_ + kBulk, kStaging, 0) == 0;
    });
    return true;
  }
  bool has() const { return ctx_ != nullptr; }
  // The context given back, no program being served; the staging's pages too. False: a library was loaded, which holds the context for as long as this process
  // lives, or the driver refused; the process must end to give the memory back.
  bool give() {
    if (!ctx_) return true;
    pinned();
    if (blas_.tried() || dnn_.tried()) return false;
    if (staging_pinned_) d_.cuMemHostUnregister(m_ + kBulk);
    if (scratch_pinned_) d_.cuMemHostUnregister(m_ + kBulk + kStaging);
    staging_pinned_ = scratch_pinned_ = false;
    if (!drop_ctx()) return false;
    ::madvise(m_ + kBulk, kShm - kBulk, MADV_REMOVE);
    return true;
  }
  // Waits until the staging is pinned.
  void pinned() {
    if (pin_.joinable()) pin_.join();
  }
  // Whether another process has come to the card since the last calls: its free memory fell by more than kOther below the most it was.
  bool crowded() {
    size_t f = 0, t = 0;
    if (!ctx_ || d_.cuMemGetInfo(&f, &t)) return false;
    free_most_ = std::max(free_most_, f);
    return free_most_ - f > kOther;
  }
  void alone() { free_most_ = 0; }   // (a program has just left: counted anew)
  // The libraries' files mapped, no handle made (that takes a context): the next program that asks for them finds them read.
  void map_libs(const LibsAhead& l) {
    r36hl::Fns f;
    r36hl::DnnFns g;
    if (!l.dir.empty() && load_.blas) load_.blas(&f, l.dir, l.ver);
    if (!l.dnn_dir.empty() && load_.dnn) load_.dnn(&g, l.dnn_dir);
  }
  ~Server() { pinned(); }

  // One program, until it hangs up. False: the context can no longer be trusted (a launch failed, something could not be freed); the helper must exit.
  bool serve(int sock) {
    Hello h{kMagic, kProtocol, ::getpid(), 0, 0, dev_, kShm};
    d_.cuDriverGetVersion(&h.version);
    d_.cuDeviceGetCount(&h.count);
    c_->req = c_->rsp = 0;
    c_->req_sleeps = c_->rsp_sleeps = 0;
    bad_ = false;
    if (!send_msg(sock, &h, sizeof h, shm_fd_)) return true;
    // The program's end is seen at once (the socket hangs up). A kernel that never ends holds this thread: when the call is still out, or the freeing
    // not done, 5 s after the program's end, the process ends, which stops the kernel.
    const int stop = ::eventfd(0, EFD_CLOEXEC);
    if (stop < 0) return false;
    std::thread watch([&] {
      pollfd p[2] = {{sock, POLLRDHUP, 0}, {stop, POLLIN, 0}};
      while (::poll(p, 2, -1) < 0 && errno == EINTR) {}
      if (p[1].revents) return;
      set_state(lock_, 'f');
      futex_wake(c_->req);
      while (::poll(p + 1, 1, 5000) < 0 && errno == EINTR) {}
      if (!p[1].revents) ::_exit(3);
    });
    uint32_t seen = 0;
    for (bool go = true; go;) {
      if (!wait_change(c_->req, seen, c_->req_sleeps, [&] { return hung_up(sock); })) break;
      seen = c_->req.load(std::memory_order_acquire);
      int fd = -1;
      c_->result = call(&fd);
      c_->has_fd = fd >= 0;
      if (fd >= 0) {
        if (!send_msg(sock, "f", 1, fd)) go = false;
        ::close(fd);
      }
      post(c_->rsp, c_->rsp_sleeps);
    }
    set_state(lock_, 'f');
    const bool clean = free_all();
    const uint64_t one = 1;
    if (::write(stop, &one, sizeof one) != sizeof one) ::_exit(3);
    watch.join();
    ::close(stop);
    return clean && !bad_;
  }

 private:
  static constexpr size_t kOther = 1ull << 20;   // (another process's cuInit takes 3 MiB of the card, 50 ms and more before its context is made [measured, A10G])
  bool drop_ctx() {
    const bool ok = d_.cuDevicePrimaryCtxRelease(dev_h_) == 0;
    d_.cuCtxSetCurrent(nullptr);
    return ctx_ = nullptr, ok;
  }
  uint8_t* payload() { return m_ + kCtl; }
  uint8_t* bulk(u64 off, u64 n) { return off <= kShm - kBulk && n <= kShm - kBulk - off ? m_ + kBulk + off : nullptr; }
  template <class T>
  static T* known(std::vector<T*>& v, u64 h) {
    const auto it = std::find(v.begin(), v.end(), reinterpret_cast<T*>(h));
    return it == v.end() ? nullptr : *it;
  }
  const char* name() {
    payload()[kPayload - 1] = 0;
    return reinterpret_cast<const char*>(payload());
  }

  int call(int* fd) {
    u64* a = c_->a;
    constexpr int kInvalid = 1;
    switch (c_->op) {
      case kAttr: {
        int v = 0;
        const int r = d_.cuDeviceGetAttribute(&v, static_cast<int>(a[0]), dev_h_);
        return a[0] = static_cast<u64>(static_cast<int64_t>(v)), r;
      }
      case kInfo: {
        size_t f = 0, t = 0;
        const int r = d_.cuMemGetInfo(&f, &t);
        return a[0] = f, a[1] = t, r;
      }
      case kReserve: {
        u64 p = 0;
        const u64 n = a[1];
        const int r = d_.cuMemAddressReserve(&p, n, 0, a[0], 0);
        if (!r) reserved_.emplace_back(p, n);
        return a[0] = p, r;
      }
      case kCreate: {
        Mem m{1, kFdHandle, 1, dev_, nullptr, {}};
        u64 h = 0;
        int r = d_.cuMemCreate(&h, a[0], &m, 0);
        if (r) return r;
        if ((r = d_.cuMemExportToShareableHandle(fd, h, kFdHandle, 0))) return d_.cuMemRelease(h), *fd = -1, r;
        handles_.push_back(h);
        return a[0] = h, 0;
      }
      case kMap: {
        if (std::find(handles_.begin(), handles_.end(), a[2]) == handles_.end()) return kInvalid;
        int r = d_.cuMemMap(a[0], a[1], 0, a[2], 0);
        if (r) return r;
        maps_.emplace_back(a[0], a[1]);
        const Access ac{1, dev_, 3};
        return d_.cuMemSetAccess(a[0], a[1], &ac, 1);
      }
      case kSet: {
        const int r = d_.cuMemsetD8(a[0], static_cast<unsigned char>(a[1]), a[2]);
        return r ? r : d_.cuCtxSynchronize();
      }
      case kHtoD: {
        const uint8_t* p = bulk(a[1], a[2]);
        return p ? d_.cuMemcpyHtoD(a[0], p, a[2]) : kInvalid;
      }
      case kDtoH: {
        uint8_t* p = bulk(a[0], a[2]);
        return p ? d_.cuMemcpyDtoH(p, a[1], a[2]) : kInvalid;
      }
      case kDtoD: {
        const int r = d_.cuMemcpyDtoD(a[0], a[1], a[2]);
        return r ? r : d_.cuCtxSynchronize();
      }
      case kCopyAll: {   // `len` bytes of (destination, source, bytes) triples: the copy aside, waited for
        const u64* t = reinterpret_cast<const u64*>(payload());
        int r = 0;
        for (size_t i = 0; !r && i + 3 <= std::min<size_t>(c_->len, kPayload) / 8; i += 3) r = d_.cuMemcpyDtoD(t[i], t[i + 1], t[i + 2]);
        return r ? r : d_.cuCtxSynchronize();
      }
      case kHtoDAsync: {
        const uint8_t* p = bulk(a[1], a[2]);
        return p ? d_.cuMemcpyHtoDAsync(a[0], p, a[2], nullptr) : kInvalid;
      }
      case kDtoHAsync: {
        uint8_t* p = bulk(a[0], a[2]);
        return p ? d_.cuMemcpyDtoHAsync(p, a[1], a[2], nullptr) : kInvalid;
      }
      case kEvCreate: {
        void* e = nullptr;
        const int r = d_.cuEventCreate(&e, static_cast<unsigned>(a[0]));
        if (!r) events_.push_back(e);
        return a[0] = reinterpret_cast<u64>(e), r;
      }
      case kEvRecord:
      case kEvSync: {
        void* e = known(events_, a[0]);
        return !e ? kInvalid : c_->op == kEvRecord ? d_.cuEventRecord(e, nullptr) : d_.cuEventSynchronize(e);
      }
      case kImage: {   // a[0] offset in the image, a[1] bulk offset, a[2] bytes, a[3] the image's size
        const uint8_t* p = bulk(a[1], a[2]);
        if (!p || a[3] > (1ull << 31) || a[0] > a[3] || a[2] > a[3] - a[0]) return kInvalid;
        if (a[0] == 0) image_.assign(a[3] + 1, 0);   // (PTX ends with a 0)
        if (image_.size() != a[3] + 1) return kInvalid;
        std::memcpy(image_.data() + a[0], p, a[2]);
        return 0;
      }
      case kLoad: {
        void* m = nullptr;
        const int r = d_.cuModuleLoadData(&m, image_.data());
        if (!r) modules_.push_back(m);
        std::vector<char>().swap(image_);
        return a[0] = reinterpret_cast<u64>(m), r;
      }
      case kGetFn: {
        void *m = known(modules_, a[0]), *f = nullptr;
        if (!m) return kInvalid;
        const int r = d_.cuModuleGetFunction(&f, m, name());
        if (!r) fns_.push_back(f);
        return a[0] = reinterpret_cast<u64>(f), r;
      }
      case kGetGlobal: {
        void* m = known(modules_, a[0]);
        if (!m) return kInvalid;
        u64 p = 0;
        size_t n = 0;
        const int r = d_.cuModuleGetGlobal(&p, &n, m, name());
        return a[0] = p, a[1] = n, r;
      }
      case kSetAttr: {
        void* f = known(fns_, a[0]);
        return f ? d_.cuFuncSetAttribute(f, static_cast<int>(a[1]), static_cast<int>(a[2])) : kInvalid;
      }
      case kGetAttr: {
        void* f = known(fns_, a[0]);
        if (!f) return kInvalid;
        int v = 0;
        const int r = d_.cuFuncGetAttribute(&v, static_cast<int>(a[1]), f);
        return a[0] = static_cast<u64>(static_cast<int64_t>(v)), r;
      }
      case kOccupancy: {
        void* f = known(fns_, a[0]);
        if (!f) return kInvalid;
        int v = 0;
        const int r = d_.cuOccupancyMaxActiveBlocksPerMultiprocessor(&v, f, static_cast<int>(a[1]), a[2]);
        return a[0] = static_cast<u64>(static_cast<int64_t>(v)), r;
      }
      case kLaunch: {   // a: function, grid, block, shared, cooperative; the payload: count, then (size, bytes padded to 8) each
        void* f = known(fns_, a[0]);
        const size_t len = std::min<size_t>(c_->len, kPayload);
        if (!f || len < 8) return kInvalid;
        std::vector<void*> params;
        const u64 n = *reinterpret_cast<const u64*>(payload());
        size_t at = 8;
        for (u64 i = 0; i < n; ++i) {
          if (at + 8 > len) return kInvalid;
          const u64 s = *reinterpret_cast<const u64*>(payload() + at);
          at += 8;
          if (s > len - at) return kInvalid;
          params.push_back(payload() + at);
          at = std::min<u64>(len, at + ((s + 7) & ~u64{7}));
        }
        const auto u = [&](int i) { return static_cast<unsigned>(a[i]); };
        int r = a[8] ? d_.cuLaunchCooperativeKernel(f, u(1), u(2), u(3), u(4), u(5), u(6), u(7), nullptr, params.data())
                     : d_.cuLaunchKernel(f, u(1), u(2), u(3), u(4), u(5), u(6), u(7), nullptr, params.data(), nullptr);
        if (!r) r = d_.cuCtxSynchronize();
        bad_ = bad_ || r != 0;
        return r;
      }
      case kSync: return d_.cuCtxSynchronize();
      case kLibOpen: {   // (patch 0170) a: version, workspace; the payload: the directory
        const int ver = static_cast<int>(a[0]);
        return ver ? blas_.open(card(), load_.blas, name(), ver, a[1]) : dnn_.open(card(), load_.dnn, name());   // (0: cuDNN)
      }
      case kLib: {   // a[0]: the library's status (its kernels are waited for whatever it is); the payload: the call
        const size_t len = std::min<size_t>(c_->len, kPayload);
        r36hl::Call k;
        Lib2Call k2;
        const bool dnn = r36hl::kind_of(payload(), len) == r36hl::kDnnKind;
        if (dnn ? !r36hl::decode(payload(), len, &k2) : !r36hl::decode(payload(), len, &k)) return kInvalid;
        const int st = dnn ? dnn_.run(k2) : blas_.run(k.c);
        const int r = d_.cuCtxSynchronize();
        bad_ = bad_ || r != 0;
        return a[0] = static_cast<u64>(static_cast<int64_t>(st)), r;
      }
      default: return kInvalid;
    }
  }

  bool free_all() {
    bool ok = d_.cuCtxSynchronize() == 0;
    for (void* e : events_) ok = d_.cuEventDestroy(e) == 0 && ok;
    for (void* m : modules_) ok = d_.cuModuleUnload(m) == 0 && ok;
    for (const auto& [p, n] : maps_) ok = d_.cuMemUnmap(p, n) == 0 && ok;
    for (u64 h : handles_) ok = d_.cuMemRelease(h) == 0 && ok;
    for (const auto& [p, n] : reserved_) ok = d_.cuMemAddressFree(p, n) == 0 && ok;
    events_.clear(), modules_.clear(), fns_.clear(), maps_.clear(), handles_.clear(), reserved_.clear();
    std::vector<char>().swap(image_);
    std::memset(m_ + kCtl, 0, kPayload);   // (the staging keeps the last program's bytes; only this user's next program can map it)
    return ok;
  }

  r36hl::Card card() const { return {d_.cuMemAlloc, d_.cuMemFree, d_.cuMemcpyHtoD, d_.cuCtxSynchronize}; }

  Drv d_;
  int dev_, dev_h_, lock_;
  r36hl::Loads load_;
  r36hl::Dnn dnn_;
  r36hl::Blas blas_;   // (for the helper's life: free_all leaves it alone)
  int shm_fd_ = -1;
  uint8_t* m_ = nullptr;
  Ctl* c_ = nullptr;
  void* ctx_ = nullptr;
  std::thread pin_;
  bool scratch_pinned_ = false, staging_pinned_ = false;   // (the second is pin_'s until it is joined)
  size_t free_most_ = 0;
  bool bad_ = false;
  std::vector<char> image_;
  std::vector<void*> events_, modules_, fns_;
  std::vector<u64> handles_;
  std::vector<std::pair<u64, u64>> maps_, reserved_;
};

// The helper's life: `start` brings the driver up and gives the table and the device's handle. `again`: the same helper as a new process, without a context,
// for the life that is left (it does not return when it can; patch 0206).
template <class Start>
int helper_life(const std::string& base, int device, Life life, Start&& start, r36hl::Loads load = {}, const LibsAhead& ahead = {}, const std::function<void(const Life&)>& again = {}) {
  ::signal(SIGPIPE, SIG_IGN);
  const bool goes_on = life.lock >= 0;
  const int lock = goes_on ? life.lock : ::open((base + ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (lock < 0 || ::flock(lock, LOCK_EX | LOCK_NB) != 0) return 0;   // (another one lives)
  if (goes_on) ::fcntl(lock, F_SETFD, FD_CLOEXEC);
  set_state(lock, 's');
  Drv d;
  int dev = 0;
  void* ctx = nullptr;
  if (!start(&d, &dev, &ctx)) return 1;
  Server s(d, device, dev, lock, std::move(load));
  if (!s.prepare()) return 1;
  if (life.card != 0 && !goes_on) {
    if (!s.take()) return 1;
    s.preload(ahead);
  } else {
    s.map_libs(ahead);
  }
  const std::string path = base + ".sock";
  sockaddr_un a;
  if (!socket_name(path, &a)) return 1;
  for (;;) {
    ::unlink(path.c_str());   // (a killed helper's; the lock is ours)
    const int l = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (l < 0 || ::bind(l, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || ::chmod(path.c_str(), 0600) != 0 || ::listen(l, 1) != 0) return 1;
    set_state(lock, s.has() ? 'w' : 'd');
    int c = -1;
    const double from = now_s(), until = from + (life.left >= 0 ? life.left : life.idle), keep = life.card < 0 ? until : std::min(until, from + life.card);
    life.left = -1;   // (after the next program: all of its idle time)
    s.alone();
    while (c < 0) {
      const double now = now_s();
      double next = until;
      if (s.has() && life.card >= 0) {   // (the context goes when its time is over, or when somebody else has come to the card)
        if (now >= keep || s.crowded()) {
          set_state(lock, 'd');
          if (!s.give()) {
            set_state(lock, 's'), ::unlink(path.c_str()), ::close(l);
            if (again) again(Life(life.idle, life.card, lock, std::max(0.0, until - now)));
            return 2;
          }
          continue;
        }
        next = std::min(keep, now + kLook);
      }
      const int ms = static_cast<int>(std::ceil(std::max(0.0, next - now) * 1e3));
      pollfd p{l, POLLIN, 0};
      const int r = ::poll(&p, 1, ms);
      if (r == 0 && now_s() >= until) return set_state(lock, 'e'), ::unlink(path.c_str()), 0;   // (idle: the driver's own exit frees the card)
      if (r < 0 && errno != EINTR) return 1;
      if (r > 0) c = ::accept4(l, nullptr, nullptr, SOCK_CLOEXEC);
      if (c >= 0 && !same_user(c)) ::close(c), c = -1;
    }
    if (!s.has()) set_state(lock, 't');
    ::unlink(path.c_str());   // (one program at a time: the next one finds no socket and starts its own driver)
    ::close(l);
    if (!s.take()) {   // (no room on the card: the program is told by the hang-up, and starts its own driver)
      ::close(c);
      continue;
    }
    set_state(lock, 'b');
    const bool ok = s.serve(c);
    ::close(c);
    if (!ok) return 2;
  }
}

// vgpu __turbo-helper <driver library> <device> <socket base> <Life::text> [<cuBLAS directory> <version> <workspace> <window> <window bytes> <cuDNN directory or ->]
inline int helper_main(const std::vector<std::string>& a) {
  if (a.size() != 5 && a.size() != 11) return 2;
  ::umask(077);
  if (::chdir("/") != 0) {}
  const int device = std::atoi(a[2].c_str());
  return helper_life(a[3], device, Life::from(a[4]), [&](Drv* d, int* dev, void**) {
    void* lib = ::dlopen(a[1].c_str(), RTLD_NOW | RTLD_LOCAL);
    return lib && d->load(lib) && d->cuInit(0) == 0 && d->cuDeviceGet(dev, device) == 0;
  }, r36hl::loads([](const char* f) { return ::dlopen(f, RTLD_NOW | RTLD_LOCAL); }), LibsAhead::from(a, 5), [&](const Life& l) {   // (the libraries find the driver by its name: the one loaded above)
    std::vector<std::string> w = a;
    w[4] = l.text();
    char exe[4096];
    const ssize_t n = ::readlink("/proc/self/exe", exe, sizeof exe);
    w.insert(w.begin(), n > 0 ? std::string(exe, static_cast<size_t>(n)) : "vgpu");
    std::vector<char*> v;
    for (std::string& x : w) v.push_back(x.data());
    v.push_back(nullptr);
    ::fcntl(l.lock, F_SETFD, 0);
    ::execv("/proc/self/exe", v.data());
  });
}

// ---- the program's side -----------------------------------------------------------------------------------------------------------------------------

struct Module {
  std::vector<char> image;
  u64 remote = 0;
  void* local = nullptr;
};
struct Function {
  Module* m = nullptr;
  std::string name;
  u64 remote = 0;
  void* local = nullptr;
  std::map<int, int> attrs;   // what was set
};
struct Event {
  u64 remote = 0;
  void* local = nullptr;
  unsigned flags = 0;
};
struct Stats {
  uint64_t calls = 0, launches = 0, shadows = 0, replayed = 0;
  uint64_t libs = 0, libs_local = 0;   // (patch 0170) library calls made in the helper, and on the program's own driver after it
  double shadow_mib = 0, local_s = 0;
  const char* why = "-";   // why the program's own driver took over
};

class Client {
 public:
  // Brings the program's own driver up (its table, the device's handle, the context); called at most once, on the thread that needs it.
  using StartLocal = std::function<bool(Drv*, int* dev, void** ctx)>;
  // A thread's first call into the program's own driver (its namespace's C library).
  using EnterThread = std::function<void()>;

  // Connects to a waiting helper: false (at once) when there is none.
  bool connect(const std::string& base, StartLocal start, EnterThread enter) {
    sockaddr_un a;
    if (!socket_name(base + ".sock", &a)) return false;
    int s = -1;
    for (const double until = now_s() + 0.1;;) {   // (a helper that is freeing the last program's memory listens again in a few ms: worth the wait)
      if ((s = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0)) < 0) return false;
      if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0) break;
      ::close(s);
      const char st = state(base);   // ('w': it began to listen after the refusal above)
      if ((st != 'f' && st != 'w' && st != 'd') || !alive(base) || now_s() >= until) return false;
      std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    Hello h{};
    int fd = -1;
    if (same_user(s)) {
      pollfd pf{s, POLLIN, 0};
      int r = ::poll(&pf, 1, 100);
      for (int i = 0; r == 0 && i < 9 && (state(base) == 'd' || state(base) == 't'); ++i) r = ::poll(&pf, 1, 100);   // (patch 0206: its context is on the way)
      if (r > 0) fd = recv_msg(s, &h, sizeof h, 0);
    }
    void* p = MAP_FAILED;
    if (fd >= 0 && h.magic == kMagic && h.protocol == kProtocol && h.shm == kShm) p = ::mmap(nullptr, kShm, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (fd >= 0) ::close(fd);
    if (p == MAP_FAILED) return ::close(s), false;
    sock_ = s, m_ = static_cast<uint8_t*>(p), c_ = reinterpret_cast<Ctl*>(p), hello_ = h, pid_ = ::getpid();
    base_ = base, start_ = std::move(start), enter_ = std::move(enter);
    remote_ = true;
    return true;
  }
  // The program ends: the helper is free for the next one now (a forked child may keep the socket open).
  void bye() {
    if (sock_ < 0 || ::getpid() != pid_) return;
    say_freeing();
    ::shutdown(sock_, SHUT_RDWR);
  }
  int cards() const { return hello_.count; }
  bool lost() const { return lost_; }   // the helper died during the session
  bool remote() const { return remote_.load(std::memory_order_acquire); }
  int helper_pid() const { return hello_.pid; }
  const Stats& stats() const { return st_; }
  const Drv& local() const { return d_; }

  // The launch this thread makes next: its arguments (their sizes), and whether the simulator has every byte of memory the card has. `trap` (patch 0170): it
  // may assert or trap; when it does, it is made again on the program's own driver, which then says so to the program as ever.
  void next_launch(const std::vector<std::vector<uint8_t>>* args, bool clean, bool trap = false) { t_args() = args, t_clean() = clean && !trap, t_trap() = trap; }

  // The program's own driver takes over now (something the helper does not serve). True: it is up.
  bool leave(const char* why) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    return !remote() ? up_ : !tried_ && go_local(why);
  }

  // -- the calls (the runtime's Api table points at these through VGPU_R36H's wrappers) --
  int init() { return 0; }
  int device_get(int* d, int ordinal) {
    return *d = 0, ordinal == hello_.device ? 0 : 101;   // (CUDA_ERROR_INVALID_DEVICE: only the helper's device is served)
  }
  int device_count(int* n) { return *n = hello_.count, 0; }
  int driver_version(int* v) { return *v = hello_.version, 0; }
  int ctx_retain(void** c) { return *c = this, 0; }
  int ctx_set() { return remote() ? 0 : (lt(), 0); }
  int attribute(int* v, int attr) {
    return value_call(v, [&] { return rpc(kAttr, {static_cast<u64>(attr)}); }, [&] { return d_.cuDeviceGetAttribute(v, attr, dev_); });
  }
  int mem_info(size_t* f, size_t* t) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (remote()) {
      const int r = rpc(kInfo, {});
      if (!lost_) return *f = c_->a[0], *t = c_->a[1], r;
      if (!go_local("died")) return kGone;
    }
    return lt(), d_.cuMemGetInfo(f, t);
  }
  int sync() {   // (a copy's failure is its event's)
    {
      std::lock_guard<std::recursive_mutex> g(mu_);
      if (remote()) {
        if (finish()) return error_;
        return go_local("died") ? 0 : kGone;
      }
    }
    return lt(), d_.cuCtxSynchronize();
  }

  int reserve(u64* p, size_t n, u64 at) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (remote()) {
      const int r = rpc(kReserve, {at, n});
      if (!lost_) {
        *p = c_->a[0];
        if (!r) regions_.push_back(Region{*p, n, 0});
        return r;
      }
      if (!go_local("died")) return kGone;
    }
    return lt(), d_.cuMemAddressReserve(p, n, 0, at, 0);
  }
  int create(u64* h, size_t n) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (remote()) {
      Block b;
      const int r = remote_create(n, &b);
      if (!lost_) {
        if (r) return r;
        blocks_.push_back(b);
        return *h = b.remote, 0;
      }
      if (!go_local("died")) return kGone;
    }
    Mem m{1, 0, 1, hello_.device, nullptr, {}};
    return lt(), d_.cuMemCreate(h, n, &m, 0);
  }
  // cuMemMap and cuMemSetAccess in one (the runtime always makes both; access() below then has nothing to do).
  int map(u64 va, size_t n, u64 h) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (remote()) {
      const int r = rpc(kMap, {va, n, h});
      if (!lost_) {
        for (Block& b : blocks_)
          if (!r && b.remote == h) b.va = va, stale_ = true;
        return r;
      }
      for (Block& b : blocks_)
        if (b.remote == h) b.va = va;   // (mapped with the others)
      return go_local("died") ? 0 : kGone;
    }
    for (const Block& b : blocks_)   // (made in the helper, mapped after it was left)
      if (b.remote == h && b.local) h = b.local;
    int r = (lt(), d_.cuMemMap(va, n, 0, h, 0));
    const Access ac{1, hello_.device, 3};
    return r ? r : d_.cuMemSetAccess(va, n, &ac, 1);
  }
  int access() { return 0; }
  // cuMemAlloc: memory of the runtime's own (the write map, a module's table), from a region of its own so that it outlives the helper like the rest.
  int alloc(u64* p, size_t n) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    n = std::max<size_t>(1, (n + kGranule - 1) / kGranule) * kGranule;
    constexpr u64 kPrivate = 1ull << 36;
    int r = 0;
    if (!private_) r = reserve(&private_, kPrivate, regions_.empty() ? 0 : regions_[0].va + regions_[0].n);   // (after the window: free in both processes)
    if (r) return private_ = 0, r;
    if (n > kPrivate - private_used_) return 2;   // (CUDA_ERROR_OUT_OF_MEMORY)
    u64 h = 0;
    if ((r = create(&h, n))) return r;
    if ((r = map(private_ + private_used_, n, h))) return r;
    *p = private_ + private_used_;
    private_used_ += n;
    return 0;
  }

  int set(u64 va, unsigned char v, size_t n) {
    if (in_global(va)) note_global(va, std::vector<uint8_t>(n, v));
    return write_call(Write{va, 0, n, v, nullptr}, [&] { return rpc(kSet, {va, v, n}); }, [&](u64 at) { return d_.cuMemsetD8(at, v, n); });
  }
  int htod(u64 va, const void* p, size_t n) {
    if (in_global(va)) note_global(va, std::vector<uint8_t>(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n));
    return write_call(Write{va, 0, n, 0, p}, [&] {
      if (u64 off = 0; staged(p, n, &off)) return rpc(kHtoD, {va, off, n});
      if (::getpid() != pid_ || !finish()) return kGone;
      if (error_) return error_;
      bool out = false;   // (two halves: one is filled while the helper sends the other)
      for (size_t at = 0, half = 0; at < n; at += kHalf, half ^= 1) {
        const size_t k = std::min(n - at, kHalf);
        std::memcpy(m_ + kBulk + kStaging + half * kHalf, static_cast<const uint8_t*>(p) + at, k);
        if (out)
          if (const int r = answer()) return r;
        post_call(kHtoD, {va + at, kStaging + half * kHalf, k}, 0);
        out = true;
      }
      return out ? answer() : 0;
    }, [&](u64 at) { return d_.cuMemcpyHtoD(at, p, n); });
  }
  int dtoh(void* p, u64 va, size_t n) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (remote()) {
      int r = 0;
      if (u64 off = 0; staged(p, n, &off)) r = rpc(kDtoH, {off, va, n});
      else if (n) r = dtoh_halves(static_cast<uint8_t*>(p), va, n);
      if (!lost_) return r;
      if (!go_local("died")) return kGone;
    }
    return lt(), d_.cuMemcpyDtoH(p, moved(va), n);
  }
  int dtod(u64 to, u64 from, size_t n) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (remote()) {
      const int r = rpc(kDtoD, {to, from, n});
      const bool bank = in_global(to);
      if (bank) {   // (a constant bank of a module, filled from the program's memory: the module's own memory is not kept, so the copy is made again)
        bool have = false;
        for (Copy& c : banks_)
          if (c.to == to) c = Copy{to, from, n}, have = true;
        if (!have) banks_.push_back(Copy{to, from, n});
      } else {
        note_write(Write{to, from, n, 0, nullptr}, r == 0);
      }
      if (!lost_) return r;
      if (!go_local("died")) return kGone;
    }
    return lt(), d_.cuMemcpyDtoD(moved(to), moved(from), n);
  }
  // The pinned staging: blocks of the shared memory, in the order asked for; when there is no more, no staging (the runtime then copies without).
  int host_alloc(void** p, size_t n) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (n > kStaging - staging_used_) return 2;
    *p = m_ + kBulk + staging_used_;
    staging_used_ += n;
    return 0;
  }
  int htod_async(u64 va, const void* p, size_t n) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    u64 off = 0;
    if (remote() && !staged(p, n, &off)) return htod(va, p, n);
    if (remote()) {
      stale_ = true;
      async_.push_back(Async{va, off, n, true, ++async_seq_});
      const int r = rpc(kHtoDAsync, {va, off, n});
      if (!lost_) return r;
      return go_local("died") ? 0 : kGone;   // (made again with the others in flight)
    }
    return lt(), d_.cuMemcpyHtoDAsync(moved(va), p, n, nullptr);
  }
  int dtoh_async(void* p, u64 va, size_t n) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    u64 off = 0;
    if (remote() && !staged(p, n, &off)) return dtoh(p, va, n);
    if (remote()) {
      async_.push_back(Async{va, off, n, false, ++async_seq_});
      const int r = rpc(kDtoHAsync, {off, va, n});
      if (!lost_) return r;
      return go_local("died") ? 0 : kGone;
    }
    return lt(), d_.cuMemcpyDtoHAsync(p, moved(va), n, nullptr);
  }
  int event_create(void** out, unsigned flags) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    auto e = std::make_unique<Event>();
    e->flags = flags;
    if (remote()) {
      const int r = rpc(kEvCreate, {flags});
      if (!lost_ && r) return r;
      if (!lost_) e->remote = c_->a[0];
      else if (!go_local("died")) return kGone;
    }
    *out = e.get();
    events_.push_back(std::move(e));
    return 0;
  }
  int event_record(void* ev) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    Event& e = *static_cast<Event*>(ev);
    if (remote()) {
      const int r = rpc(kEvRecord, {e.remote});
      if (!lost_) return event_at_[&e] = async_seq_, r;
      return go_local("died") ? 0 : kGone;   // (every copy before it is done)
    }
    lt();
    if (!e.local)
      if (const int r = d_.cuEventCreate(&e.local, e.flags)) return r;
    return d_.cuEventRecord(e.local, nullptr);
  }
  int event_sync(void* ev) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    Event& e = *static_cast<Event*>(ev);
    if (remote()) {
      const int r = rpc(kEvSync, {e.remote});
      if (!lost_) {
        const uint64_t upto = event_at_[&e];
        if (!r) std::erase_if(async_, [&](const Async& x) { return x.seq <= upto; });
        return r;
      }
      return go_local("died") ? 0 : kGone;
    }
    return !up_ ? kGone : e.local ? (lt(), d_.cuEventSynchronize(e.local)) : 0;
  }

  int load(void** out, const void* bytes) {
    const size_t n = image_size(bytes);
    std::lock_guard<std::recursive_mutex> g(mu_);
    auto m = std::make_unique<Module>();
    m->image.assign(static_cast<const char*>(bytes), static_cast<const char*>(bytes) + n);
    m->image.push_back(0);
    if (remote()) {
      int r = 0;
      for (size_t at = 0; at < n && !r && !lost_; at += kScratch) {
        const size_t k = std::min(n - at, kScratch);
        std::memcpy(m_ + kBulk + kStaging, static_cast<const char*>(bytes) + at, k);
        r = rpc(kImage, {at, kStaging, k, n});
      }
      if (!r && !lost_) r = rpc(kLoad, {});
      if (!lost_) {
        if (r) return r;
        m->remote = c_->a[0];
      } else if (!go_local("died")) return kGone;
    }
    if (!remote())
      if (const int r = (lt(), d_.cuModuleLoadData(&m->local, m->image.data()))) return r;
    *out = m.get();
    modules_.push_back(std::move(m));
    return 0;
  }
  int function(void** out, void* mod, const char* name) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    auto f = std::make_unique<Function>();
    f->m = static_cast<Module*>(mod), f->name = name;
    if (remote()) {
      const int r = named(kGetFn, f->m->remote, name);
      if (!lost_) {
        if (r) return r;
        f->remote = c_->a[0];
      } else if (!go_local("died")) return kGone;
    }
    if (!remote())
      if (const int r = (lt(), d_.cuModuleGetFunction(&f->local, f->m->local, name))) return r;
    *out = f.get();
    functions_.push_back(std::move(f));
    return 0;
  }
  int global(u64* p, size_t* n, void* mod, const char* name) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    Module& m = *static_cast<Module*>(mod);
    if (remote()) {
      const int r = named(kGetGlobal, m.remote, name);
      if (!lost_) {
        if (r) return r;
        *p = c_->a[0], *n = c_->a[1];
        globals_.push_back(Global{*p, *n, &m, name, 0});
        return 0;
      }
      if (!go_local("died")) return kGone;
    }
    return lt(), d_.cuModuleGetGlobal(p, n, m.local, name);
  }
  int set_attr(void* fn, int attr, int v) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    Function& f = *static_cast<Function*>(fn);
    if (remote()) {
      const auto it = f.attrs.find(attr);
      if (it != f.attrs.end() && it->second == v) return 0;
      const int r = rpc(kSetAttr, {f.remote, static_cast<u64>(attr), static_cast<u64>(v)});
      if (!lost_) {
        if (!r) f.attrs[attr] = v;
        return r;
      }
      if (!go_local("died")) return kGone;
    }
    return lt(), d_.cuFuncSetAttribute(f.local, attr, v);
  }
  int get_attr(int* v, int attr, void* fn) {
    Function& f = *static_cast<Function*>(fn);
    return value_call(v, [&] { return rpc(kGetAttr, {f.remote, static_cast<u64>(attr)}); }, [&] { return d_.cuFuncGetAttribute(v, attr, f.local); });
  }
  int occupancy(int* v, void* fn, int block, size_t shared) {
    Function& f = *static_cast<Function*>(fn);
    return value_call(v, [&] { return rpc(kOccupancy, {f.remote, static_cast<u64>(block), shared}); },
                      [&] { return d_.cuOccupancyMaxActiveBlocksPerMultiprocessor(v, f.local, block, shared); });
  }

  int launch(void* fn, const unsigned (&shape)[7], void** params, bool coop) {
    const auto* args = t_args();
    const bool clean = t_clean(), trap = t_trap();
    t_args() = nullptr, t_clean() = false, t_trap() = false;
    std::unique_lock<std::recursive_mutex> g(mu_);
    if (remote() && !args && !leave("arguments")) return kGone;   // (a launch of the runtime's own kernels: their arguments' sizes are not known here)
    if (remote() && st_.launches + st_.libs >= kLongProgram) leave("long");
    Launch l;
    l.f = static_cast<Function*>(fn), l.coop = coop;
    std::copy(std::begin(shape), std::end(shape), l.shape);
    if (remote()) {
      l.args = *args;
      if (!clean && (stale_ || journal_.size() >= kJournal) && !shadow()) {
        if (lost_) go_local("died");
        else if (!leave("no_shadow")) bare_ = true;   // (no room for the copy aside, and no driver of its own: a helper that dies now ends the program)
      }
    }
    if (!remote()) {
      if (!up_) return kGone;
      g.unlock();
      return lt(), local_launch(l.f, shape, params, coop);
    }
    if (clean) {   // (waited for: when it is lost, the simulator has all it needs and runs it, and no driver is started)
      const int r = remote_launch(l, true);
      if (lost_) return st_.why = "died", drop(), kGone;
      ++st_.launches;
      async_.clear();   // (waited for with the launch)
      if (r) return r;
      if (stale_ || journal_.size() >= kJournal) stale_ = true, journal_.clear();   // (no copy was needed)
      else journal_.push_back(std::move(l));
      return 0;
    }
    if (!finish() && !go_local("died")) return kGone;
    if (!remote()) {
      g.unlock();
      return lt(), local_launch(l.f, shape, params, coop);
    }
    const int r = remote_launch(l, trap);
    if (trap && (lost_ || r == kAsserted || r == kTrapped)) {
      const bool died = lost_;
      lost_ = pending_ = true;   // (a context whose kernel failed is of no more use: the helper ends itself)
      trapped_ = !died;
      journal_.push_back(std::move(l));
      return go_local(died ? "died" : "trap") ? 0 : kGone;
    }
    if (r) return r;
    ++st_.launches;
    async_.clear();
    journal_.push_back(std::move(l));
    return 0;
  }

  // ---- (patch 0170) the card's cuBLAS ----
  // How this process loads the libraries when it has to (next to its own driver).
  void set_loader(r36hl::Loads load) { load_ = std::move(load); }
  // The libraries in the helper (loaded there already, or now): cuBLAS of version `ver`, or cuDNN (0; after cuBLAS, which it needs). 0: calls may be made.
  int lib_open(const std::string& dir, int ver, size_t workspace) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (ver) lib_dir_ = dir, lib_ver_ = ver, lib_ws_ = workspace;
    else dnn_dir_ = dir;
    if (remote()) {
      if (dir.size() + 1 > kPayload || !finish()) return go_local("died") ? local_open(!ver) : kGone;
      std::memcpy(m_ + kCtl, dir.c_str(), dir.size() + 1);
      const int r = rpc(kLibOpen, {static_cast<u64>(ver), workspace}, dir.size() + 1);
      if (!lost_ && r == 0) return 0;
      if (lost_ ? !go_local("died") : !leave("libraries")) return kGone;   // (another program's libraries, or it cannot load them)
    }
    return local_open(!ver);
  }
  // One library call, waited for. `clean` as next_launch's. The answer is the driver's; *status is the library's (not 0: it refused the call, and the
  // caller computes it).
  template <class Call>   // LibCall or Lib2Call
  int lib(const Call& c, bool clean, int* status) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    *status = 0;
    if (remote() && st_.launches + st_.libs >= kLongProgram) leave("long");
    Launch l;
    if (remote() && (!r36hl::encode(c, &l.lib) || l.lib.size() > kPayload) && !leave("library_call")) return *status = r36hl::kNotSupported, 0;
    if (remote() && !clean && (stale_ || journal_.size() >= kJournal) && !shadow()) {
      if (lost_) go_local("died");
      else if (!leave("no_shadow")) bare_ = true;
    }
    if (remote() && !finish()) {
      if (clean) return st_.why = "died", drop(), kGone;
      go_local("died");
    }
    if (!remote()) return up_ ? local_lib(c, status) : kGone;
    if (error_) return error_;
    std::memcpy(m_ + kCtl, l.lib.data(), l.lib.size());
    const int r = rpc(kLib, {}, l.lib.size());
    if (lost_) {
      if (clean) return st_.why = "died", drop(), kGone;   // (the simulator has all of it)
      journal_.push_back(std::move(l));
      pending_ = true;   // (again() makes it with the others)
      return go_local("died") ? 0 : kGone;
    }
    if (r) return error_ = r;
    ++st_.libs;
    async_.clear();   // (waited for with the call)
    *status = static_cast<int>(static_cast<int64_t>(c_->a[0]));
    if (*status || (clean && (stale_ || journal_.size() >= kJournal))) stale_ = true, journal_.clear();   // (a refused call may have written some of its products)
    else journal_.push_back(std::move(l));
    return 0;
  }

  int host_register(void* p, size_t n, unsigned flags) { return leave("host_memory") ? (lt(), d_.cuMemHostRegister(p, n, flags)) : kGone; }
  int host_unregister(void* p) { return remote() ? kGone : (lt(), d_.cuMemHostUnregister(p)); }
  int host_pointer(u64* d, void* p, unsigned flags) { return remote() ? kGone : (lt(), d_.cuMemHostGetDevicePointer(d, p, flags)); }

 private:
  struct Region { u64 va, n, shadow; };
  struct Block { u64 remote = 0, n = 0, va = 0, local = 0; int fd = -1; u64 sh_remote = 0; int sh_fd = -1; };
  struct Async { u64 va, off, n; bool to_card; uint64_t seq; };
  struct Copy { u64 to, from, n; };
  struct Global { u64 va, n; Module* m; std::string name; u64 local; };
  struct Write { u64 to = 0, from = 0; size_t n = 0; unsigned char v = 0; const void* host = nullptr; };   // bytes of the host's, of the card's (`from`), or `v`
  struct Launch { Write write; Function* f = nullptr; unsigned shape[7] = {}; bool coop = false; std::vector<std::vector<uint8_t>> args; std::vector<uint8_t> lib; };   // (`lib`: a library call, encoded)

  static const std::vector<std::vector<uint8_t>>*& t_args() { static thread_local const std::vector<std::vector<uint8_t>>* a = nullptr; return a; }
  static bool& t_clean() { static thread_local bool c = false; return c; }
  static bool& t_trap() { static thread_local bool c = false; return c; }

  // The first call of a thread into the program's own driver.
  void lt() {
    static thread_local const Client* entered = nullptr;
    if (entered == this) return;
    if (enter_) enter_();
    d_.cuCtxSetCurrent(ctx_);
    entered = this;
  }

  // One call (mu_ held). lost_: the helper is gone and the answer is nothing.
  int rpc(Op op, std::initializer_list<u64> a, size_t len = 0) {
    if (::getpid() != pid_ || !finish()) return kGone;   // (a forked child: the session is its parent's)
    if (error_) return error_;                           // (as a driver whose context a kernel broke)
    post_call(op, a, len);
    if (!wait_change(c_->rsp, seen_, c_->rsp_sleeps, [&] { return hung_up(sock_); })) return lost_ = true, kGone;
    return c_->result;
  }
  // The answer to the call just posted. (A launch that fails is told apart from it: error_ is not set.)
  int answer() {
    if (!wait_change(c_->rsp, seen_, c_->rsp_sleeps, [&] { return hung_up(sock_); })) return lost_ = true, kGone;
    return c_->result;
  }
  // From the card through the scratch's two halves: the helper reads the next piece while this one is copied out.
  int dtoh_halves(uint8_t* p, u64 va, size_t n) {
    if (::getpid() != pid_ || !finish()) return kGone;
    if (error_) return error_;
    const auto ask = [&](size_t at, size_t half) { post_call(kDtoH, {kStaging + half * kHalf, va + at, std::min(n - at, kHalf)}, 0); };
    ask(0, 0);
    for (size_t at = 0, half = 0;; at += kHalf, half ^= 1) {
      if (const int r = answer()) return r;
      const bool more = n - at > kHalf;
      if (more) ask(at + kHalf, half ^ 1);
      std::memcpy(p + at, m_ + kBulk + kStaging + half * kHalf, std::min(n - at, kHalf));
      if (!more) return 0;
    }
  }
  // The launch still out, waited for. False: the helper is gone (with it, when pending_ is still set).
  bool finish() {
    if (lost_) return false;
    if (!pending_) return true;
    if (!wait_change(c_->rsp, seen_, c_->rsp_sleeps, [&] { return hung_up(sock_); })) return lost_ = true, false;
    pending_ = false;
    if (c_->result && !error_) error_ = c_->result;
    return true;
  }
  void post_call(Op op, std::initializer_list<u64> a, size_t len) {
    ++st_.calls;
    c_->op = op, c_->len = static_cast<uint32_t>(len);
    std::copy(a.begin(), a.end(), c_->a);
    seen_ = c_->rsp.load(std::memory_order_relaxed);
    post(c_->req, c_->req_sleeps);
  }
  int named(Op op, u64 h, const char* name) {
    const size_t n = std::strlen(name) + 1;
    if (n > kPayload) return 1;
    if (!finish()) return kGone;   // (the payload may still hold a launch's arguments)
    std::memcpy(m_ + kCtl, name, n);
    return rpc(op, {h}, n);
  }
  int remote_create(size_t n, Block* b) {
    const int r = rpc(kCreate, {n});
    if (r || lost_) return r;
    b->remote = c_->a[0], b->n = n;
    char x;
    b->fd = c_->has_fd ? recv_msg(sock_, &x, 1, 1000) : -1;
    if (b->fd < 0) lost_ = true;   // (memory that would die with the helper: not used)
    return 0;
  }
  bool staged(const void* p, size_t n, u64* off) const {
    const uint8_t *q = static_cast<const uint8_t*>(p), *b = m_ + kBulk;
    if (q < b || q >= b + kStaging || n > static_cast<size_t>(b + kStaging - q)) return false;
    return *off = static_cast<u64>(q - b), true;
  }
  template <class R, class L>
  int value_call(int* v, R&& r, L&& l) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (remote()) {
      const int e = r();
      if (!lost_) return *v = static_cast<int>(static_cast<int64_t>(c_->a[0])), e;
      if (!go_local("died")) return kGone;
    }
    return lt(), l();
  }
  template <class R, class L>
  int write_call(const Write& w, R&& r, L&& l) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (remote()) {
      const int e = r();
      if (!lost_) return note_write(w, e == 0), e;
      if (!go_local("died")) return kGone;
    }
    return lt(), l(moved(w.to));
  }
  // A write into the card's memory since the copy aside: kept to be done again after it, when it is small; else the copy is made anew before it is needed.
  void note_write(const Write& w, bool ok) {
    if (stale_ || in_global(w.to)) return;   // (a module's own memory: note_global)
    if (!ok || (w.host && w.n > kJournalWrite) || journal_.size() >= kJournal || journal_bytes_ + w.n > kJournalBytes) return void(stale_ = true);
    Launch x;
    x.write = w;
    if (w.host) {
      if (arena_.empty()) arena_.resize(kJournalBytes);   // (kept for the session: new memory for every write costs more than the copy)
      x.write.host = arena_.data() + journal_bytes_;
      std::memcpy(arena_.data() + journal_bytes_, w.host, w.n);
      journal_bytes_ += w.n;
    }
    journal_.push_back(std::move(x));
  }
  // `wait`: for the launch's result; else it is posted, and the next call (or sync) waits for it, as a driver's queue would.
  int remote_launch(const Launch& l, bool wait) {
    if (!finish()) return kGone;
    if (error_) return error_;
    uint8_t* p = m_ + kCtl;
    size_t need = 8;
    for (const auto& a : l.args) need += 8 + ((a.size() + 7) & ~size_t{7});
    if (need > kPayload) return 1;
    const u64 n = l.args.size();
    std::memcpy(p, &n, 8);
    size_t at = 8;
    for (const auto& a : l.args) {
      const u64 s = a.size();
      std::memcpy(p + at, &s, 8);
      std::memcpy(p + at + 8, a.data(), s);
      at += 8 + ((s + 7) & ~u64{7});
    }
    const unsigned* s = l.shape;
    const std::initializer_list<u64> a = {l.f->remote, s[0], s[1], s[2], s[3], s[4], s[5], s[6], l.coop ? 1u : 0u};
    if (wait) return rpc(kLaunch, a, need);
    post_call(kLaunch, a, need);
    return pending_ = true, 0;
  }
  int local_launch(Function* f, const unsigned* s, void** params, bool coop) {
    return coop ? d_.cuLaunchCooperativeKernel(f->local, s[0], s[1], s[2], s[3], s[4], s[5], s[6], nullptr, params)
                : d_.cuLaunchKernel(f->local, s[0], s[1], s[2], s[3], s[4], s[5], s[6], nullptr, params, nullptr);
  }

  int local_open(bool dnn) {
    lt();
    const r36hl::Card card{d_.cuMemAlloc, d_.cuMemFree, d_.cuMemcpyHtoD, d_.cuCtxSynchronize};
    if (lib_dir_.empty() || blas_.open(card, load_.blas, lib_dir_, lib_ver_, lib_ws_)) return 1;
    return dnn ? dnn_dir_.empty() || dnn_.open(card, load_.dnn, dnn_dir_) : 0;
  }
  // On the program's own driver, its libraries loaded at the first call. Not waited for.
  int local_lib(const LibCall& c, int* status) {
    *status = local_open(false) ? r36hl::kNotSupported : blas_.run(c);
    ++st_.libs_local;
    return 0;
  }
  int local_lib(const Lib2Call& c, int* status) {
    *status = local_open(true) ? r36hl::kNotSupported : dnn_.run(c);
    ++st_.libs_local;
    return 0;
  }

  Region* region_of(u64 va) {
    for (Region& r : regions_)
      if (va >= r.va && va - r.va < r.n) return &r;
    return nullptr;
  }
  // The card's memory copied aside, on the card (mu_ held). False: no room, or the helper is gone.
  bool shadow() {
    std::vector<u64> t;
    for (Block& b : blocks_) {
      if (!b.va) continue;
      Region* r = region_of(b.va);
      if (!r) return false;
      if (!r->shadow) {
        if (rpc(kReserve, {0, r->n}) || lost_) return false;
        r->shadow = c_->a[0];
      }
      const u64 to = r->shadow + (b.va - r->va);
      if (!b.sh_remote) {
        Block s;
        if (remote_create(b.n, &s) || lost_) return false;
        if (rpc(kMap, {to, b.n, s.remote}) || lost_) return ::close(s.fd), false;
        b.sh_remote = s.remote, b.sh_fd = s.fd;
      }
      t.insert(t.end(), {to, b.va, b.n});
      st_.shadow_mib += static_cast<double>(b.n) / (1 << 20);
    }
    if (t.size() * 8 > kPayload || !finish()) return false;
    std::memcpy(m_ + kCtl, t.data(), t.size() * 8);
    if (rpc(kCopyAll, {}, t.size() * 8) || lost_) return false;
    journal_.clear();
    journal_bytes_ = 0;
    stale_ = false;
    ++st_.shadows;
    bare_ = false;
    return true;
  }
  // The copy aside put back, in the program's own driver.
  bool restore() {
    std::map<const Region*, u64> at;
    for (Block& b : blocks_) {
      if (!b.va || b.sh_fd < 0) continue;
      const Region* r = region_of(b.va);
      if (!at.count(r) && d_.cuMemAddressReserve(&at[r], r->n, 0, 0, 0)) return false;
      const u64 from = at[r] + (b.va - r->va);
      if (!import(b.sh_fd, from, b.n, nullptr) || d_.cuMemcpyDtoD(b.va, from, b.n)) return false;
    }
    return d_.cuCtxSynchronize() == 0;
  }
  bool import(int fd, u64 va, u64 n, u64* handle) {
    u64 h = 0;
    if (d_.cuMemImportFromShareableHandle(&h, reinterpret_cast<void*>(static_cast<intptr_t>(fd)), kFdHandle)) return false;
    if (handle) *handle = h;
    const Access ac{1, hello_.device, 3};
    return !va || (d_.cuMemMap(va, n, 0, h, 0) == 0 && d_.cuMemSetAccess(va, n, &ac, 1) == 0);
  }
  bool in_global(u64 va) const {
    for (const Global& g : globals_)
      if (va >= g.va && va - g.va < g.n) return true;
    return false;
  }
  // What the runtime wrote into a module's own memory, written again when the module is loaded again.
  void note_global(u64 va, std::vector<uint8_t> bytes) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (!remote()) return;
    for (auto& [at, b] : global_bytes_)
      if (at == va && b.size() == bytes.size()) {
        if (b != bytes) stale_ = true;   // (the launches in the journal ran on the old ones)
        return void(b = std::move(bytes));
      }
    stale_ = true;
    global_bytes_.emplace_back(va, std::move(bytes));
  }
  // An address the runtime was given by the helper, as the program's own driver has it (only a module's own memory moves).
  u64 moved(u64 va) const {
    for (const Global& g : globals_)
      if (g.local && va >= g.va && va - g.va < g.n) return g.local + (va - g.va);
    return va;
  }

  // The program's own driver takes over (mu_ held): the same memory at the same addresses, the modules loaded again. When it cannot and the helper is
  // there, the helper stays in use.
  bool go_local(const char* why) {
    if (!remote()) return up_;
    const double t0 = now_s();
    tried_ = true;
    if (finish() && !async_.empty()) {   // (copies still on their way: done before the memory is looked at from elsewhere)
      rpc(kSync, {});
      if (!lost_) async_.clear();
    }
    up_ = start_ && start_(&d_, &dev_, &ctx_) && take_over();
    if (!up_ && !lost_) return false;
    st_.why = why;
    // The runtime holds pointers into the staging, and the helper's next program gets the same pages: this program's become its own.
    {
      std::vector<uint8_t> keep(m_ + kBulk, m_ + kBulk + staging_used_);
      if (::mmap(m_, kShm, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED) ::abort();
      std::copy(keep.begin(), keep.end(), m_ + kBulk);
    }
    if (up_)
      for (const Async& x : async_) {   // (made again: the staging block still holds the bytes, or takes them)
        uint8_t* p = m_ + kBulk + x.off;
        if (x.to_card ? d_.cuMemcpyHtoD(x.va, p, x.n) : d_.cuMemcpyDtoH(p, x.va, x.n)) up_ = false;
      }
    async_.clear();
    if (up_ && pending_) up_ = !bare_ && again();
    pending_ = false;
    if (!up_) return drop(), false;
    remote_.store(false, std::memory_order_release);
    hang_up();
    st_.local_s = now_s() - t0;
    return true;
  }
  // A launch was out when the helper died: the memory as it was at the copy aside, then every write and launch since, that one included.
  bool again() {
    if (!restore()) return false;
    for (Launch& x : journal_) {
      if (!x.lib.empty()) {
        r36hl::Call k;
        Lib2Call k2;
        int st = 0;
        if (r36hl::kind_of(x.lib.data(), x.lib.size()) == r36hl::kDnnKind ? !r36hl::decode(x.lib.data(), x.lib.size(), &k2) || local_lib(k2, &st)
                                                                          : !r36hl::decode(x.lib.data(), x.lib.size(), &k) || local_lib(k.c, &st)) return false;
        if (st || d_.cuCtxSynchronize()) return false;
        ++st_.replayed;
        continue;
      }
      if (!x.f) {
        const Write& w = x.write;
        if (w.host ? d_.cuMemcpyHtoD(w.to, w.host, w.n) : w.from ? d_.cuMemcpyDtoD(w.to, w.from, w.n) : d_.cuMemsetD8(w.to, w.v, w.n)) return false;
        continue;
      }
      std::vector<void*> ps;
      for (auto& a : x.args) ps.push_back(a.data());
      for (const Copy& c : banks_)
        if (d_.cuMemcpyDtoD(moved(c.to), moved(c.from), c.n)) return false;
      if (local_launch(x.f, x.shape, ps.data(), x.coop)) return false;
      if (trapped_ && &x == &journal_.back()) return ++st_.replayed, true;   // (its failure is the next synchronize's; the arguments are the driver's already)
      if (d_.cuCtxSynchronize()) return false;
      ++st_.replayed;
    }
    journal_.clear();
    return true;
  }
  // No driver at all from now on: every call fails.
  void drop() {
    d_ = dead_driver();
    up_ = false;
    remote_.store(false, std::memory_order_release);
    hang_up();
  }
  bool take_over() {
    lt();
    for (const Region& r : regions_) {
      u64 p = 0;
      if (d_.cuMemAddressReserve(&p, r.n, 0, r.va, 0) || p != r.va) return false;
    }
    for (Block& b : blocks_)
      if (!import(b.fd, b.va, b.n, &b.local)) return false;
    for (auto& m : modules_)
      if (d_.cuModuleLoadData(&m->local, m->image.data())) return false;
    for (auto& f : functions_) {
      if (d_.cuModuleGetFunction(&f->local, f->m->local, f->name.c_str())) return false;
      for (const auto& [a, v] : f->attrs)
        if (d_.cuFuncSetAttribute(f->local, a, v)) return false;
    }
    for (Global& g : globals_) {
      size_t n = 0;
      if (d_.cuModuleGetGlobal(&g.local, &n, g.m->local, g.name.c_str()) || n != g.n) return false;
    }
    for (const auto& [va, bytes] : global_bytes_)
      if (d_.cuMemcpyHtoD(moved(va), bytes.data(), bytes.size())) return false;
    for (const Copy& c : banks_)
      if (d_.cuMemcpyDtoD(moved(c.to), moved(c.from), c.n)) return false;
    return true;
  }
  // (before the hang-up, so that a program started right after this one waits for the freeing instead of taking the helper for busy)
  void say_freeing() {
    const int fd = ::open((base_ + ".lock").c_str(), O_WRONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return;
    set_state(fd, 'f');
    ::close(fd);
  }
  void hang_up() {
    if (sock_ < 0) return;
    if (::getpid() == pid_) {
      if (!lost_) say_freeing();
      ::shutdown(sock_, SHUT_RDWR);
    }
    ::close(sock_);
    sock_ = -1;
  }

  std::string base_;
  int sock_ = -1;
  uint8_t* m_ = nullptr;   // (never unmapped: the runtime holds pointers into the staging)
  Ctl* c_ = nullptr;
  Hello hello_{};
  pid_t pid_ = 0;
  std::atomic<bool> remote_{false};
  bool lost_ = false, up_ = false;
  bool pending_ = false;   // the last launch is out: nobody has waited for it (the journal's last entry)
  int error_ = 0;          // what a launch nobody waited for ended with
  uint32_t seen_ = 0;
  bool tried_ = false;   // the own driver was tried (once)
  bool trapped_ = false;   // (patch 0170) the journal's last launch asserted or trapped in the helper
  bool bare_ = false;    // launches with nothing to go back to
  StartLocal start_;
  EnterThread enter_;
  Drv d_;
  int dev_ = 0;
  void* ctx_ = nullptr;
  std::recursive_mutex mu_;
  Stats st_;
  std::vector<Region> regions_;
  std::vector<Block> blocks_;
  std::vector<std::unique_ptr<Module>> modules_;
  std::vector<std::unique_ptr<Function>> functions_;
  std::vector<std::unique_ptr<Event>> events_;
  std::map<Event*, uint64_t> event_at_;
  std::vector<Global> globals_;
  std::vector<Copy> banks_;
  std::vector<std::pair<u64, std::vector<uint8_t>>> global_bytes_;
  std::vector<Async> async_;
  uint64_t async_seq_ = 0;
  std::vector<Launch> journal_;
  size_t journal_bytes_ = 0;
  std::vector<uint8_t> arena_;
  bool stale_ = true;
  u64 private_ = 0, private_used_ = 0;
  size_t staging_used_ = 0;
  r36hl::Loads load_;   // (patch 0170)
  r36hl::Blas blas_;
  r36hl::Dnn dnn_;
  std::string lib_dir_, dnn_dir_;
  int lib_ver_ = 0;
  size_t lib_ws_ = 0;
};

}  // namespace vgpu::hostgpu::r36h
