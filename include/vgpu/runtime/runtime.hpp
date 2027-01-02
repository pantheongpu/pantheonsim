// The VirtualGPU runtime: devices, memory, modules, launches.
//
// This is the internal, C++-typed layer that both the CLI and the C driver-API
// shim (libvgpucuda) sit on. It models CUDA's *primary context* world: one
// context per device, owned by the device. Explicit context stacks can be
// layered on later without changing this core.
//
// Everything is synchronous and deterministic today: launches and copies
// complete before returning. Streams (M8) will introduce async on top of this
// without changing these semantics for the default stream.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <list>
#include <map>
#include <unordered_map>
#include <vector>

#include "vgpu/host_gpu_r36_launchpath.hpp"   // (patch 0184)
#include "vgpu/exec/launch.hpp"
#include "vgpu/memo.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/profile.hpp"
#include "vgpu/ptx/ast.hpp"
#include "vgpu/telemetry.hpp"

namespace vgpu::hostgpu {
class Runtime;       // (vgpu/host_gpu_rt.hpp)
struct CardSource;   // (vgpu/host_gpu_source.hpp)
struct CardOp;       // (vgpu/host_gpu_cardops.hpp, round 17)
struct LibCall;      // (vgpu/host_gpu_r26_libs.hpp, round 26 part D)
struct Lib2Call;     // (vgpu/host_gpu_r28_libs2.hpp, round 28 part Q)
namespace r36cp { struct Query; }   // (round 36 part N6, patch 0178)
}
namespace vgpu::memo {
class DeviceMemo;
struct Config;
}  // namespace vgpu::memo

namespace vgpu::runtime {

class Device {
 public:
  // Defined with the fault hook it installs, which is only complete there.
  // `physical` is which of the machine's devices this one is, where a
  // visible-devices list shows the program only some of them in another
  // order (-1: the same as its ordinal). It names the device everywhere
  // outside the program -- its identity, its telemetry, the faults armed for
  // it, and its address window, so processes shown it differently agree on
  // where its memory is.
  Device(DeviceProfile profile, int ordinal, telemetry::Publisher* telemetry, int physical = -1);

  ~Device();

  const DeviceProfile& profile() const { return profile_; }
  int ordinal() const { return ordinal_; }
  int physical() const { return physical_; }
  // How many devices the machine has, for device-side cudaGetDeviceCount.
  void set_device_count(int n) { device_count_ = n; }
  MemoryManager& memory() { return mem_; }

  // Launch-level result caching (vgpu/runtime/memo.hpp): opt-in, made from VGPU_MEMO and its knobs when the device is
  // made; this makes (or replaces) it with a configuration of a test's own. Null when it is off.
  void enable_memo(const memo::Config& cfg);
  memo::DeviceMemo* memo() { return memo_.get(); }

  // Reports device-busy time to telemetry without running a kernel. Used by
  // `vgpu serve` to present a rack under a chosen synthetic load.
  void note_busy(double seconds) {
    if (telemetry_) telemetry_->note_kernel(static_cast<uint32_t>(physical_), seconds);
  }

  // Reports host<->device traffic to telemetry (bytes and the time it took).
  // `now_ns`: the steady clock in nanoseconds, if the caller has just read it (telemetry::Publisher::note_transfer).
  void note_transfer(uint64_t bytes, double seconds, int64_t now_ns = -1) {
    if (telemetry_) telemetry_->note_transfer(static_cast<uint32_t>(physical_), bytes, seconds, now_ns);
  }

  // Reports a peer copy from this device to the device `dst_physical` (its machine ordinal) to telemetry.
  void note_peer_copy(int dst_physical, uint64_t bytes) {
    if (telemetry_ && dst_physical >= 0)
      telemetry_->note_peer_copy(static_cast<uint32_t>(physical_), static_cast<uint32_t>(dst_physical), bytes);
  }

  // Hands the bytes this device's kernels loaded from and stored to other devices' memory through peer pointers since the last call to
  // telemetry as peer traffic (MemoryManager::take_peer_access): a load moves bytes from the owner to this device, a store the other
  // way. Called when a launch ends; one relaxed load when no kernel touched a peer.
  void flush_peer_access() {
    uint64_t rd[kDeviceVaWindows], wr[kDeviceVaWindows];
    if (!telemetry_ || !mem_.take_peer_access(rd, wr)) return;
    for (uint32_t w = 0; w < kDeviceVaWindows; ++w) {
      if (rd[w]) telemetry_->note_peer_copy(w, static_cast<uint32_t>(physical_), rd[w]);
      if (wr[w]) telemetry_->note_peer_copy(static_cast<uint32_t>(physical_), w, wr[w]);
    }
  }

  // Destroys everything this device holds -- loaded modules and their globals,
  // texture objects, every allocation -- as cudaDeviceReset documents. Handles
  // issued before the reset are invalid afterwards; the device itself stays
  // usable, and modules load again on next use.
  void reset();

  // Loads a PTX module; returns a module handle valid for this device.
  // PTX errors are augmented with the device's profile id.
  uint64_t load_module(const std::string& ptx_src);
  // (round 36 part R6, patch 0181, docs/newlen-r36.md) load_module's work up to the module's addresses, for a worker (it reads the device's profile and
  // nothing else of it; throws what load_module throws), and the rest of it. `digest`: the module's fatbin, for VGPU_HOST_GPU_PARSEKEEP's record;
  // note_module_digest tells it of a module load_module loaded.
  struct PreparedModule;
  std::shared_ptr<PreparedModule> prepare_module(const std::string& ptx_src, uint64_t digest = 0) const;
  uint64_t load_prepared(std::shared_ptr<PreparedModule> prepared);
  void note_module_digest(uint64_t module_id, uint64_t digest);
  // Loads a module a frontend built without PTX text (ptx::KernelBuilder and
  // ptx::ModuleBuilder, vgpu/ptx/builder.hpp): its globals are given device
  // memory, its kernels and device functions addresses, and the module a
  // handle, exactly as for a parsed one. The kernels are then found with
  // get_function and run with launch. Module::target is not checked against the
  // device (there is no PTX version to be too new); the module is as portable
  // as the lowering that made it.
  uint64_t load_built_module(ptx::Module module);
  // Loads a cubin (the SASS a fatbin carries for this architecture). Its
  // kernels are looked up and launched like a PTX module's.
  uint64_t load_cubin(const uint8_t* image, size_t size);
  // Records the images of a module's fatbin that the host GPU could run (turbo mode, vgpu/host_gpu_source.hpp): every kernel of the module, parsed now
  // or when first looked up, carries it as ptx::EntryFn::card. The module the simulator runs is unchanged.
  void set_card_source(uint64_t module_id, std::shared_ptr<const hostgpu::CardSource> source);
  // Round 15 (enterprise turbo, docs/ergo-card.md): C = alpha * op(A) * op(B) + beta * C with half (bf16 = 0) or bfloat16 operands on the host GPU, when turbo
  // mode has one and the product is worth it. False: nothing was done; the caller computes it.
  bool card_gemm(bool ta, bool tb, bool bf16, int m, int n, int k, uint64_t a, int64_t lda, uint64_t b, int64_t ldb, uint64_t c, int64_t ldc, float alpha, float beta);
  // Round 17 (enterprise turbo, docs/ergo-cardops.md): attention or the sums of a 16-bit product on the host GPU. False: nothing was done.
  bool card_op(const hostgpu::CardOp& op);
  // Round 18 (enterprise turbo, docs/card-rule.md): the time a shim's host path took for work the host GPU did not take (the measured card rule).
  void note_host(int path, int64_t rows, double work, double seconds);
  // Round 26 part D (enterprise turbo, docs/card-libs-r26.md): a library shim's call on the host GPU's own cuBLAS / cuBLASLt (hostgpu::Runtime::lib_call's
  // codes; -1 when there is no host GPU), and what the host path then took or wrote (lib_done).
  int lib_call(const hostgpu::LibCall& c);
  void lib_done(int code, int path, int64_t rows, double work, double seconds);
  // Round 28 part Q (enterprise turbo, docs/libs2-r28.md): the same for a cuDNN / cuFFT / cuSOLVER / cuSPARSE call.
  int lib2_call(const hostgpu::Lib2Call& c);
  int lib2_engines(hostgpu::r36cp::Query* q, int64_t plan);   // (round 36 part N6, patch 0178)
  void lib2_done(int code, int family, int64_t rows, double work, double seconds);
  // Round 26 (enterprise turbo, docs/card-home-r26.md): the program waits for the device (a synchronize of the context, a stream or an event): launches
  // turbo queued on the host GPU end first, and a failure of one is thrown here (vgpu::Error). Nothing when there is none.
  void card_settle();
  int64_t card_stamp(int64_t ticket, bool* spinning);   // (round 37 part G, patch 0201: hostgpu::Runtime's; 0, false and nothing without a card)
  void card_unstamp(int64_t ticket);
  bool card_elapsed(int64_t a, int64_t b, float* ms);
  void card_module_unloaded(uint64_t module_id);   // (patch 0193, docs/modkey-r36.md: before unload_module, when it is the program that unloads)
  void unload_module(uint64_t module_id);

  // Looks up a kernel. The returned pointer lives as long as the module.
  const ptx::EntryFn* get_function(uint64_t module_id, const std::string& name) const;

  // The virtual architecture the module was compiled for, from its ".target"
  // directive: 86 for ".target sm_86". Zero when the module does not say.
  // Reported through cudaFuncGetAttributes::ptxVersion, which CUB reads to pick
  // a kernel policy, so it has to be an architecture and not an ISA version.
  int module_arch(uint64_t module_id) const;

  // The bytes of constant memory a kernel of the module has, which cudaFuncGetAttributes calls constSizeBytes:
  // the module's __constant__ variables (.const globals laid out in order with their alignment; a cubin's
  // .nv.constant3) and, from a cubin, the constants ptxas made for the kernel (.nv.constant2.<kernel>).
  // Zero for a module that is not loaded.
  uint64_t module_const_bytes(uint64_t module_id, const std::string& kernel) const;

  // The module's global-variable addresses (valid while the module is loaded).
  const exec::SymbolTable* symbols(uint64_t module_id) const;

  // Whether this device remembers what it works out for a launch (the table of every loaded kernel, and, in the
  // API shims, which function a kernel handle names) instead of working it out again at every launch. On unless
  // VGPU_LAUNCH_CACHE=0; the answer must not depend on it, which is what turning it off is for (A/B timing, and
  // tests/unit/test_launch_cache.cpp, which runs one sequence both ways and requires the same results).
  bool launch_cache() const { return launch_cache_; }
  void set_launch_cache(bool on) {
    launch_cache_ = on;
    forget_kernel_table();
  }

  // Counts the modules this device has unloaded. A caller that keeps what
  // get_function returned for a module id may keep it for as long as this has
  // not changed: module ids are never reused, so a function of a module that is
  // still loaded stays where it is, and an unload anywhere on the device is
  // the one thing that can take one away.
  uint64_t unload_epoch() const { return unload_epoch_.load(std::memory_order_acquire); }
  // A module's global variable by name: its address and its declared size.
  // False when the module declares no global of that name.
  bool global(uint64_t module_id, const std::string& name, uint64_t* addr, uint64_t* size) const;
  // Points a module's global at `addr` instead of the device memory it was
  // given at load: a __managed__ variable lives in host memory every device
  // maps, at one address for the host and all devices, and the runtime moves
  // each device's copy of the module onto it. Kernels launched afterwards use
  // the new address, as do globals initialised with this one's address.
  void rebind_global(uint64_t module_id, const std::string& name, uint64_t addr);
  // The names of a module's __managed__ globals (".attribute(.managed)"), which
  // whoever loaded the module moves onto host-shared memory with rebind_global.
  std::vector<std::string> managed_globals(uint64_t module_id) const;
  // Whether the module defines a kernel of that name.
  bool has_kernel(uint64_t module_id, const std::string& name) const;
  // The names of the kernels the module defines, in the order it declares them.
  // Empty for a module that is not loaded.
  std::vector<std::string> kernel_names(uint64_t module_id) const;

  void launch(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg,
              const std::vector<std::vector<uint8_t>>& args,
              const exec::SymbolTable* syms = nullptr);
  // Round 36 part M5 (patch 0177, VGPU_HOST_GPU_LAUNCHREP): a launch prepared before (the same kernel, plain), sent by host-GPU pass-through. False:
  // nothing was done, call launch().
  bool launch_repeat(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, const exec::SymbolTable* syms);
  // Round 36 part U7, patch 0184 (VGPU_HOST_GPU_LAUNCHPATH, vgpu/host_gpu_r36_launchpath.hpp): the card's half of a launch site, and a launch of it.
  bool learn_site(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, hostgpu::r36lp::CardSite* c);
  hostgpu::r36lp::Sent launch_site(hostgpu::r36lp::Site& s, void** args);
  // Round 37 part J, patch 0204 (VGPU_HOST_GPU_LAUNCHLANE, vgpu/host_gpu_r37_lane.hpp): nothing of the device's own bars the lane; its launches' telemetry.
  // Another number once a module was unloaded or the texture table was asked for to change it (a launch site needs an empty one; read here without the API lock).
  uint64_t r37lane_epoch() const { return unload_epoch() + (textures_asked_.load(std::memory_order_acquire) << 40); }
  void r37lane_kernels(uint32_t n) { if (telemetry_) telemetry_->note_kernels_later(static_cast<uint32_t>(physical_), n, hostgpu::r36lp::kTelemetryBatch); }
  // The checks launch() makes on the configuration before anything runs (grid, block, cluster, shared memory,
  // registers), throwing Err::LaunchConfig and the like exactly as launch() would. A caller that runs the
  // launch later (the runtime's asynchronous launches) calls this first, so those refusals stay the launch's own.
  void check_launch(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg) const;

  // Texture and surface objects live for as long as the device, not the
  // module: the host creates them, kernels receive them as parameters, and
  // nothing ties them to the code that reads them.
  exec::TextureTable& textures() {
    textures_asked_.fetch_add(1, std::memory_order_release);   // (patch 0204)
    return textures_;
  }
  const exec::TextureTable& textures() const { return textures_; }

 private:
  // Delivers faults armed with `vgpu fault arm` to this device: to its kernel
  // accesses, and a hang to its next launch. It also logs the Xid a kernel's
  // own fault raises.
  void install_fault_hook();
  // Host-GPU mode's sample (runtime.cpp): the launch's first blocks in a forked copy of the process. False: the copy did not answer.
  bool sample_in_copy(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args,
                      const exec::SymbolTable* syms, uint64_t limit, uint64_t stride, double budget_s, double timeout_s, const exec::BlockProbe* probe,
                      exec::LaunchPart* part, double* wall_s, double* fork_s, hostgpu::Runtime* driver_up = nullptr);
  void run_kernel(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg,
                  const std::vector<std::vector<uint8_t>>& args, const exec::SymbolTable* syms, exec::LaunchStats* stats_out = nullptr);
  struct LoadedModule;
  const ptx::EntryFn* lazy_function(LoadedModule& lm, const std::string& name) const;
  std::unique_ptr<class FaultHook> fault_;
  DeviceProfile profile_;
  int ordinal_;
  int physical_;
  int device_count_ = 1;
  MemoryManager mem_;
  telemetry::Publisher* telemetry_ = nullptr;
  uint64_t next_module_id_ = 1;
  uint64_t next_kernel_va_ = kKernelVaBase;   // every kernel ever loaded has its own
  exec::TextureTable textures_;
  std::atomic<uint64_t> textures_asked_{0};   // (patch 0204)
  // A large module is not parsed whole (see load_module): its kernels are
  // parsed one at a time, the first time each is looked up.
  struct LazyModule;
  uint64_t install_module(std::shared_ptr<ptx::Module> mod, std::shared_ptr<LazyModule> lazy, const memo::Hash128* code = nullptr);
  struct LoadedModule {
    uint64_t id = 0;
    std::shared_ptr<ptx::Module> mod;   // the whole module, or only its declarations when lazy
    exec::SymbolTable symbols;          // .global variables -> device VAs
    std::vector<uint64_t> global_vas;   // to free on unload
    // address -> kernel; a lazy module's kernels are null until parsed
    std::vector<std::pair<uint64_t, const ptx::EntryFn*>> kernels;
    std::shared_ptr<LazyModule> lazy;
    std::shared_ptr<sass::Module> sass;   // a cubin's: its code, banks and variables
    std::shared_ptr<const hostgpu::CardSource> card;   // turbo mode: the images the host GPU could run (set_card_source)
    // A cubin's kernels by name, to the first entry of that name (ptx::Module::find_entry's answer).
    // A cubin can carry thousands, and looking one up by name was a search of all of them.
    std::unordered_map<std::string, size_t> entry_index;
  };
  // A list, not a vector: a function handle keeps a pointer to its module's
  // symbol table, and a vector moved every module whenever another loaded, so
  // a kernel launched after that read a freed table (PyTorch's jiterator
  // loads a module per kernel and launches earlier ones again).
  // mutable: a lazy module parses kernels on lookup.
  mutable std::list<LoadedModule> modules_;
  // modules_ by module id (list elements do not move), so the per-launch lookups are not a walk of every
  // module the program has loaded. Kept with modules_: load_module, load_cubin and unload_module.
  std::unordered_map<uint64_t, std::list<LoadedModule>::iterator> module_index_;
  LoadedModule* find_module(uint64_t module_id) const {
    const auto it = module_index_.find(module_id);
    return it == module_index_.end() ? nullptr : &*it->second;
  }
  // Every kernel loaded on the device, by address, which a launch hands the
  // kernel for the child grids it launches (LaunchConfig::kernels). It was
  // rebuilt, a node per kernel, at every launch, so a launch cost as much as
  // the number of kernels the program had loaded. Now it is built when
  // something has changed what it holds -- a module loaded or unloaded, or a
  // lazy module's kernel parsed -- and a launch takes a reference to the
  // current one (a snapshot: a launch running while another thread loads a
  // module keeps the table it started with).
  std::shared_ptr<const exec::KernelTable> kernel_table() const;
  void forget_kernel_table() const;
  std::atomic<uint64_t> unload_epoch_{0};
  bool launch_cache_ = true;
  mutable std::mutex kernel_table_mu_;
  mutable std::shared_ptr<const exec::KernelTable> kernel_table_;
  // What launch-level result caching knows of each loaded module, by its symbol table (which a launch passes): a hash of
  // the module's source or image, and the addresses of its global variables (built when first asked for).
  struct MemoModule {
    memo::Hash128 code;
    bool ok = false;
    std::vector<uint64_t> globals;
    bool globals_built = false;
  };
  std::unordered_map<const exec::SymbolTable*, MemoModule> memo_modules_;
  std::mutex memo_modules_mu_;
  // Last: destroyed first, while the memory it reports on is whole.
  std::unique_ptr<memo::DeviceMemo> memo_;
  bool r36_hostmemo_ = false;   // (round 36 part L, patch 0161: the cache of a run planned on the CPU side, VGPU_HOST_GPU_HOSTMEMO)
};

// A range of host memory CUDA knows about, and the device that was current
// when it was set up (the one whose cudaDeviceReset releases it). `flags` are
// the ones the caller passed, which cuMemHostGetFlags and cudaHostGetFlags
// report back.
struct HostRange {
  size_t size = 0;
  int device = 0;
  unsigned flags = 0;
};

class Runtime;
// The process's simulated machine, made from the environment (VGPU_GPU,
// VGPU_DEVICE_COUNT) the first time either CUDA library asks, and the same
// one for both (shared_runtime.cpp).
Runtime* shared_runtime();
// The lock both CUDA libraries take around every API call, so that calls into
// the one machine from either never overlap (shared_runtime.cpp).
std::recursive_mutex& shared_api_mutex();

class Runtime {
 public:
  // Creates `device_count` identical virtual devices of the given profile.
  // (Heterogeneous multi-GPU topologies are a planned profile extension.)
  // `physical`, where given, says which machine device each one is (see
  // Device), and `machine` how many the machine has. `shown`, where given, is
  // what the devices are to the program while the machine is described by
  // `profile`: a MIG slice of it (vgpu/mig.hpp).
  explicit Runtime(const DeviceProfile& profile, int device_count = 1, std::vector<int> physical = {},
                   int machine = 0, const DeviceProfile* shown = nullptr);

  int device_count() const { return static_cast<int>(devices_.size()); }
  Device& device(int ordinal);
  // Registers a module built without PTX text on a device (Device::load_built_module).
  uint64_t load_built_module(int ordinal, ptx::Module module) {
    return device(ordinal).load_built_module(std::move(module));
  }

  // Host memory registered with cudaHostRegister or cuMemHostRegister, by its
  // base. One record for both libraries, as the card keeps one: memory either
  // API registered is already registered to the other, and either may
  // unregister it. Callers hold shared_api_mutex().
  std::map<void*, HostRange>& host_registrations() { return host_registrations_; }
  // Pinned host memory either library allocated (cudaMallocHost, cudaHostAlloc,
  // cuMemHostAlloc), by its base: one record, as the card keeps one, so the
  // driver reports the flags of memory the runtime pinned and either library
  // frees what the other allocated. Callers hold shared_api_mutex().
  std::map<void*, HostRange>& host_allocations() { return host_allocations_; }

  // The fault a kernel left the context with, as the CUDA error code it is
  // reported as (the runtime's and the driver's codes for these are the same
  // numbers), or 0. A kernel that hits an illegal address, a trap or a failed
  // assert leaves the context unusable, and every later call that needs it
  // fails with that code until a reset -- whichever library launched the
  // kernel and whichever is asked, since they share one context. Atomic: it is
  // read without the API lock.
  // The error every CUDA call answers when CUDA_VISIBLE_DEVICES shows the
  // program no device (cudaErrorNoDevice) or a bad list (cudaErrorInvalidDevice):
  // 0 otherwise (runtime/visible_devices.hpp). A machine still exists then,
  // one device of it, so the calls that report the error have something to ask.
  int visibility_error() const { return visibility_error_; }
  void set_visibility_error(int code) { visibility_error_ = code; }
  // The MIG instance this process runs on, for the tools' process lists.
  void set_mig_instance(int physical, unsigned gi, unsigned ci) {
    if (auto* d = telemetry_.device(static_cast<uint32_t>(physical))) d->mig_gi = gi + 1, d->mig_ci = ci + 1;
  }
  int context_fault() const { return context_fault_.load(); }
  void set_context_fault(int code) { context_fault_.store(code); }

 private:
  void publish_identity(const DeviceProfile& profile, int ordinal);

  telemetry::Publisher telemetry_;
  std::vector<std::unique_ptr<Device>> devices_;
  std::map<void*, HostRange> host_registrations_;
  std::map<void*, HostRange> host_allocations_;
  std::atomic<int> context_fault_{0};
  int visibility_error_ = 0;
};

// The "by opcode" line of the VGPU_COUNTERS report for per-opcode issue counts
// indexed by opcode id (ptx::opcode_names()): empty when nothing was issued.
std::string opcode_summary(const std::vector<uint64_t>& issues, const std::vector<std::string>& names);

}  // namespace vgpu::runtime
