// Loading a cubin onto a simulated device and running its kernels' SASS.
//
// A loaded module is the cubin's code, each section decoded the first time
// it runs, plus the device memory
// the driver would set up for it: every constant bank but bank 0 (bank 0 is
// written per launch: the launch fields and the parameters), the module's
// __device__ variables, and relocations resolved against those addresses.
// Functions the module calls but does not define -- vprintf, malloc, free,
// __assertfail -- get addresses the executor recognises and runs itself.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/profile.hpp"
#include "vgpu/sass/cubin.hpp"
#include "vgpu/sass/sass.hpp"
#include "vgpu/turbo_modkey.hpp"

namespace vgpu::sass {

namespace tier {
struct Program;   // src/sass/tier.hpp: the pre-decoded execution tier of one code section
}

// Generic-address windows. The same values the PTX interpreter uses, so a
// pointer means the same thing to either engine.
inline constexpr uint64_t kSharedWindow = 0x6ffe'0000'0000ull;
inline constexpr uint64_t kLocalWindow = 0x6fff'0000'0000ull;
// Where the module's code sits for function pointers and CALL.ABS, and the
// addresses of the functions the executor provides.
inline constexpr uint64_t kCodeBase = 0x6ffb'0000'0000ull;
// Constant bank 0 of the running kernel, read-only: what a pointer to a
// __grid_constant__ parameter points into (bank 0 holds the window's
// address for the kernel to add a parameter's offset to).
inline constexpr uint64_t kParamWindow = 0x6ffd'0000'0000ull;
// Where the user's __constant__ data (constant bank 3) shows in the global address space. ptxas forms a
// pointer to a __constant__ variable as bank 0's word at 0x50 plus the variable's offset
// (`IMAD.WIDE R2, R3, R2, c[0x0][0x50]`, `ULDC.64 UR4, c[0x0][0x50]`) and reads it with an ordinary
// global load. It is the lowest of the windows, so it is also the bound below which an address is global.
inline constexpr uint64_t kConstWindow = 0x6ff9'0000'0000ull;
inline constexpr uint64_t kBuiltinBase = 0x6ffa'0000'0000ull;

// One .text section: a kernel's code, or a device function's.
// Decoded the first time one of its instructions is fetched: a PyTorch cubin
// holds hundreds of kernels, of which a program launches a few, and decoded
// instructions take many times the bytes they are decoded from.
struct Code {
  std::string section;
  uint64_t base = 0;             // its address in the code window
  size_t count = 0;              // instructions; instruction i is at byte offset 16 * i
  int sm = 0;
  const std::vector<uint8_t>* bytes = nullptr;   // the section's, in the module's cubin
  const Instr& instr(size_t i) const;
  // The section's execution tier (on unless VGPU_TIER=0, src/sass/tier.hpp), built the first time it is asked for; null for
  // a section with no code. Defined in exec.cpp.
  const tier::Program* tier_program() const;
 private:
  struct Decoded {
    std::once_flag once;
    std::atomic<bool> ready{false};   // set once decoding is done: the fast check before call_once
    std::vector<Instr> instrs;
    std::once_flag tier_once;
    std::atomic<const tier::Program*> tier{nullptr};
    std::shared_ptr<tier::Program> tier_owner;
  };
  std::unique_ptr<Decoded> decoded_ = std::make_unique<Decoded>();
};

// Round 18 (turbo patch 0036): the bytes of a loaded cubin, a copy or (borrow_next_image) the caller's own bytes, which live as long as the process.
struct ImageBytes {
  ImageBytes() = default;
  ImageBytes(const ImageBytes& o) { *this = o; }
  ImageBytes& operator=(const ImageBytes& o) {
    if (this == &o) return *this;
    own_ = o.own_;
    p_ = o.p_ == o.own_.data() ? own_.data() : o.p_;
    n_ = o.n_;
    return *this;
  }
  void assign(const uint8_t* b, const uint8_t* e) {
    own_.assign(b, e);
    p_ = own_.data();
    n_ = own_.size();
  }
  void borrow(const uint8_t* b, size_t n) {
    std::vector<uint8_t>().swap(own_);
    p_ = b;
    n_ = n;
  }
  const uint8_t* data() const { return p_; }
  size_t size() const { return n_; }
  bool empty() const { return n_ == 0; }

 private:
  std::vector<uint8_t> own_;
  const uint8_t* p_ = nullptr;
  size_t n_ = 0;
};
// The next load on this thread keeps a view of the bytes it is given instead of a copy (the CUDA shim's registered modules, whose cubin it keeps).
void borrow_next_image(bool on);

struct Module {
  Cubin cubin;
  ModKey uid;   // (patch 0193)
  // The cubin as it was loaded, kept only when host-GPU mode is on (VGPU_HOST_GPU, vgpu/host_gpu_rt.hpp): the real driver loads
  // it for a launch on the card. `cubin` is patched with this device's addresses as it loads. (Round 18: a view of the shim's own copy for a
  // registered module, which was the copy of every module PyTorch loads: 0.055 s of mini-Ergo's first forward on the RTX PRO 6000 rig.)
  ImageBytes image;
  int sm = 0;
  std::vector<Code> code;                     // one per .text section
  std::map<std::string, size_t> code_index;   // section name -> code
  std::map<std::string, size_t> kernel_index; // kernel name -> cubin.kernels
  // Constant banks backed by device memory: module banks (".nv.constantN")
  // and per-kernel ones (".nv.constantN.<kernel>"), by section name.
  std::map<std::string, uint64_t> bank_va;
  std::map<std::string, uint64_t> symbol_va;  // __device__ and __constant__ variables
  std::map<std::string, uint64_t> symbol_size;
  std::vector<std::string> managed;           // the __managed__ ones among them
  std::map<std::string, uint64_t> section_va; // banks and variables, by section name
  std::vector<uint64_t> allocations;          // freed on unload
  std::map<uint64_t, std::string> builtins;   // magic address -> vprintf, malloc, ...
  bool device_launches = false;               // it can launch kernels (dynamic parallelism)
  // Whether a kernel has a loop that polls global memory, so that its resident blocks may wait on one
  // another and a launch runs them together (vgpu/exec/lockstep.hpp). Found the first time a kernel
  // launches, from its code and the functions it calls.
  mutable std::mutex polling_mu;
  mutable std::map<std::string, unsigned> polling;   // 0, or kPollLoad / kPollAtomic (src/sass/exec.cpp)
  // Enterprise turbo (vgpu/sass/block_order.hpp): whether a kernel can see the order its blocks ran in (an atomic that hands back a value
  // or is not an integer sum, minimum, maximum, and, or, xor; its SM number). Found the first time the kernel launches in turbo. Under polling_mu.
  mutable std::map<std::string, bool> block_order;
  // VGPU_EXACT_THREADS (docs/exact-threads.md): a kernel whose trial was stopped is run in order for `first` launches before it is
  // tried again, and waits `second` launches after the next stop (twice as many each time, 4096 at most; a trial that commits puts
  // it back to 1). Under polling_mu. Which launches are tried moves time only: a launch leaves the same bits tried or not.
  mutable std::map<std::string, std::pair<uint32_t, uint32_t>> exact_hold;
  // What a kernel's trials note by word from the start (MemoryManager::SpecPlan): the allocations in which a note by page stopped
  // an earlier trial of the kernel. Under polling_mu. Which grain a trial notes at moves time only.
  mutable std::map<std::string, MemoryManager::SpecPlan> exact_plan;

  // What a launch of a kernel finds out about it from the module, the same every time: which constant banks are backed by device
  // memory, where and how big (a bank is named by 5 bits of an instruction), the kernel's own bank 0 template and where its code
  // starts. Worked out by the first launch (sass::launch, exec.cpp) and kept, by position in cubin.kernels, in slots load() makes.
  struct KernelStatics {
    uint64_t bank_va[32] = {}, bank_size[32] = {};
    uint32_t bank_bound = 0;                  // bit b: bank b is backed by device memory
    const CubinSection* bank0_template = nullptr;
    uint64_t entry = 0;
    // Launch set-up kept between launches (enterprise round 15, docs/ergo-launch.md): what every launch of the kernel used to work out again
    // from the module's names. The two symbols of the Tensor Memory allocation handshake (sm_100 and later; ~0u: the module has none), whether
    // the module can allocate on the device (malloc or free among its externs), and the answers of kernel_poll_kinds and
    // kernel_sees_block_order (-1: not asked yet; each is a pure function of the module's code, so a slot filled twice holds the same value).
    uint32_t alloc_handshake = ~0u, alloc_mbar = ~0u;
    bool heap_externs = false;
    mutable std::atomic<int> poll_kinds{-1};
    mutable std::atomic<int> block_order{-1};
  };
  // VGPU_LAUNCH_SETUP=0: every launch works the set-up above out again, as before round 15 (for tests and A/B runs; the results are the same).
  static bool launch_setup_kept();
  mutable std::unique_ptr<std::atomic<const KernelStatics*>[]> statics_slots;
  mutable std::mutex statics_mu;
  mutable std::vector<std::unique_ptr<const KernelStatics>> statics_owner;

  // The section holding a code address, or null for an address in no section (before the first, past the last, or
  // in the padding between two). load() places the sections in ascending order, never overlapping, each on a 256-byte
  // boundary, so a table with an entry for each 256 bytes of the code window says which section (if any) holds a
  // page, and the lookup is one load and one range check. index_code() builds the table; for a module it cannot (the
  // sections out of order, overlapping, off a boundary, or spread over more than 64 MB) it builds a sorted list of
  // the sections' start addresses instead, searched in log n steps, and for one that is not even in order, nothing,
  // and code_at scans. In every case the answer is the one code_at_linear gives -- the original first-match scan,
  // kept as the reference the unit test (tests/unit/test_sass_code_at.cpp) compares with.
  const Code* code_at(uint64_t addr) const;
  const Code* code_at_linear(uint64_t addr) const;
  // Builds the lookup structures above. Called by load() once the sections are placed.
  void index_code();
  std::vector<uint64_t> code_bases;           // code[i].base, when index_code() found the sections in order
  std::vector<uint32_t> code_pages;           // per 256 bytes from code_page_base: 1 + the section index, or 0
  uint64_t code_page_base = 0;                // the first section's base, when code_pages is in use
};

// Loads a cubin (checked against the device: it must be one the profile's
// architecture runs). Throws vgpu::Error on a malformed image or one this
// executor cannot run.
std::shared_ptr<Module> load(const uint8_t* image, size_t size, MemoryManager& mem, const DeviceProfile& profile);
void unload(Module& m, MemoryManager& mem);
// A module for analysis only: the cubin parsed and its code placed and relocated as load() does, but for no device (nothing is checked against a
// profile, no device memory is taken, no bytes of a bank or variable are written, and the addresses of the variables are made up). What the host-GPU
// mode reads the code of an image it will give the card from (src/runtime/host_gpu.cpp). Throws vgpu::Error on a malformed image.
std::shared_ptr<Module> analyze(const uint8_t* image, size_t size);
// Moves variable `name` to `va` (a __managed__ one onto managed memory): every
// relocation against it, in a constant bank, a variable's initialiser or the
// code, is applied again with the new address. Done before the module's first
// launch, as its code is decoded when it first runs.
void rebind(Module& m, MemoryManager& mem, const std::string& name, uint64_t va);

// Whether a cubin built for `cubin_sm` (arch_specific: an sm_XYa image) runs
// on a device of compute capability `device_sm`, by the driver's rule: the
// same major and a minor at least as new, or exactly the architecture for an
// 'a' image.
bool runs_on(int cubin_sm, bool arch_specific, int device_sm);

// Every function a kernel can reach through calls, from the call graph --
// externs such as vprintf and malloc included.
std::vector<std::string> reachable(const Module& m, const std::string& kernel);
// Enterprise turbo (vgpu/sass/block_order.hpp): whether the kernel, or a function it calls, has an instruction that shows it the order its
// blocks ran in. Worked out once a kernel and kept in Module::block_order. (src/sass/module.cpp)
bool kernel_sees_block_order(const Module& m, const CubinKernel& k);

// The first instruction in a cubin's code that this executor cannot run
// (one it does not decode, or an op or form it does not implement yet),
// described; empty when it runs all of it. Decodes only: no device needed.
std::string unsupported(const uint8_t* image, size_t size);

// How many calls of unsupported() were answered "runs in full" from the file of images an earlier call (of this or
// another process, by this build) had found to run in full, without decoding (src/sass/ok_cache.cpp; for tests).
uint64_t unsupported_cache_hits();

// Runs one kernel of a loaded module over the grid.
// VGPU_EXACT_THREADS: how many launches of this process were tried on several threads, and how the trials ended (for tests and
// reports; the counts change no result).
struct ExactCounts {
  uint64_t trials = 0, committed = 0, stopped = 0;
  uint64_t again = 0;   // trials stopped by a coarse note and run a second time with the allocation noted by word (not in `trials`)
};
ExactCounts exact_counts();

exec::LaunchStats launch(const Module& m, const std::string& kernel, const exec::LaunchConfig& cfg,
                         const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                         const DeviceProfile& profile);

}  // namespace vgpu::sass
