// Virtual device memory.
//
// Design:
//  - Device pointers live in a fake VA range starting at kDeviceVaBase so they
//    can never be confused with host pointers.
//  - Backing is sparse: 64 KiB chunks materialize on first write. A virtual
//    H200 can advertise 141 GB of VRAM on a 16 GB laptop; only touched pages
//    cost host RAM -- or disk, past VGPU_MEMORY_RAM_MB (memory_backing.hpp).
//  - A chunk that holds one byte value throughout costs nothing at all: it is
//    stored as that value. A memory stress test fills the whole card with one
//    pattern and then works a small part of it, so a 12 GB fill becomes a table
//    of tags, and only the chunks written with other data take RAM or disk. Untouched device memory reads as zero (documented
//    VirtualGPU behavior; real GPUs leave it undefined).
//  - Virtual addresses are handed out monotonically and never reused, so a
//    freed pointer can never alias a later allocation.
//  - Freed allocations are remembered in a bounded quarantine (the most recent
//    kQuarantineEntries frees) so use-after-free and double-free stay
//    detectable without growing without limit: workloads that cycle millions
//    of allocations would otherwise leak one record per free. Beyond the
//    quarantine a stale pointer is reported as an invalid pointer rather than
//    a use-after-free -- still an error, with a hint that it may be stale.
//  - Every access is bounds-checked and produces a rich diagnostic on failure
//    (these diagnostics are a product feature for CI, not just debug aids).
#pragma once

// The memory manager's own unit (src/core/memory.cpp, compiled outside link-time optimization) inlines the host-map range tests into its
// hot paths; every other unit keeps the compiler's own choice, so the code of the executors around it is what it was.
#ifdef VGPU_MEMORY_UNIT
#define VGPU_MEMORY_UNIT_INLINE [[gnu::always_inline]]
#else
#define VGPU_MEMORY_UNIT_INLINE
#endif


#include <type_traits>
#include <sys/mman.h>
#include <unistd.h>
#include <mutex>
#include "vgpu/brlock.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <functional>
#include <deque>
#include <map>
#include <memory>
#include <vector>

#include "vgpu/memo.hpp"
#include "vgpu/memory_backing.hpp"

namespace vgpu::hostgpu::r36fw { struct VmmRange; }   // (round 36 part C7, patch 0192: vgpu/host_gpu_r36_frameworks.hpp)

namespace vgpu {

// Device windows are 0x2000'0000'0000 to 0x3000'0000'0000. They used to start
// at 0x7fff'0000'0000, which is where Linux puts the stack: a stack buffer at
// 0x7fff'4d6e'2190 passed to cudaMemcpyDefault was taken for device memory, and
// a copy failed one run in five. Every range this can collide with is
// elsewhere: the stack and shared libraries near 0x7fff'…/0x7f…, a PIE program
// and its heap near 0x55…–0x56…, a non-PIE one near 0x40'0000, and the engine's
// own private windows at 0x6ffb'…–0x6fff'…. Every check is bounded above too.
inline constexpr uint64_t kDeviceVaBase = 0x2000'0000'0000ull;
// Device functions get addresses in their own window so a function pointer is
// a real value that can be stored, loaded and compared -- and so an indirect
// call can find the function again. The index is the address: nothing is ever
// loaded *from* this range, and giving it a window of its own means a stray
// dereference of a function pointer is diagnosable rather than a wild read.
inline constexpr uint64_t kFuncVaBase = 0x6ffb'0000'0000ull;
inline constexpr uint64_t kFuncVaStride = 8;
inline constexpr uint64_t kFuncVaSize = 1ull << 20;
// Kernels get addresses in a window of their own for the same reason: a
// device-side launch (dynamic parallelism) names its child grid by the
// kernel's address, which the runtime's kernel table turns back into the
// kernel. Nothing is loaded from here either.
inline constexpr uint64_t kKernelVaBase = 0x6ffc'0000'0000ull;
inline constexpr uint64_t kKernelVaStride = 8;
// Each device owns a disjoint 1 TiB window above that base. CUDA guarantees
// unified virtual addressing -- a device pointer is unique process-wide and
// identifies the device that owns it -- and without separate windows two
// devices hand out the same numeric address for different memory, so a
// cross-device copy silently reads the wrong buffer instead of failing.
inline constexpr uint64_t kDeviceVaStride = 0x100'0000'0000ull;  // 1 TiB
// One window per device, as many as a rack may hold (telemetry::kMaxDevices).
inline constexpr uint64_t kDeviceVaWindows = 16;
inline constexpr uint64_t kDeviceVaEnd = kDeviceVaBase + kDeviceVaWindows * kDeviceVaStride;
// Whether an address is in some device's window. "At or above the base" alone
// claimed every higher address -- the stack included -- for the devices.
inline constexpr bool is_device_va(uint64_t addr) { return addr >= kDeviceVaBase && addr < kDeviceVaEnd; }
// Spike instrumentation (docs/perf-design/09-host-gpu-spike.md, step A): when a hook is set, every allocation ('A' base size), free ('F' base size) and
// host-side copy into ('W'), out of ('R') or fill ('Z') of device memory ('W'/'R'/'Z' addr len) is reported. Null: one relaxed load per such call.
using MemTraceHook = void (*)(char op, uint64_t a, uint64_t b);
void set_mem_trace(MemTraceHook hook);

// Host-GPU mode with a card copy that outlives a launch (vgpu/host_gpu_rt.hpp, docs/perf-design/09-host-gpu-spike.md section 4): an allocation
// whose card copy is valid is kept out of the threads' lookup memories, so every access to it takes resolve(), which asks the gate first. The gate
// brings back what the access needs (a read: the chunks only the card holds) and records what it makes stale (a write). Null gate: nothing here runs.
class CardGate {
 public:
  virtual ~CardGate() = default;
  // An access of [addr, addr + len) is about to look an allocation up (any access path that is not a thread's remembered allocation).
  virtual void before_access(uint64_t addr, uint64_t len, bool write) = 0;
  // The allocation at `base` is about to be freed; UINT64_MAX: all of them.
  virtual void before_free(uint64_t base) = 0;
};
inline constexpr uint64_t kAllocAlign = 256;  // matches CUDA's documented minimum alignment
inline constexpr uint64_t kChunkSize = 64 * 1024;
// How many freed allocations stay individually diagnosable. Bounded so that
// long-running alloc/free loops do not grow memory forever.
inline constexpr size_t kQuarantineEntries = 4096;

// An atomic that a moved MemoryManager carries over by value (std::atomic is neither copyable nor movable).
template <class T>
struct MovableAtomic : std::atomic<T> {
  using std::atomic<T>::atomic;
  MovableAtomic(MovableAtomic&& o) noexcept : std::atomic<T>(o.load(std::memory_order_relaxed)) {}
  MovableAtomic& operator=(MovableAtomic&& o) noexcept {
    this->store(o.load(std::memory_order_relaxed), std::memory_order_relaxed);
    return *this;
  }
};

class MemoryManager {
 public:
  explicit MemoryManager(uint64_t capacity_bytes, uint32_t device_ordinal = 0)
      : capacity_(capacity_bytes),
        va_base_(kDeviceVaBase + static_cast<uint64_t>(device_ordinal) * kDeviceVaStride),
        next_va_(va_base_),
        high_water_va_(va_base_) {}

  // The device's window in the process-wide address space, and whether an
  // address falls inside it.
  uint64_t va_base() const { return va_base_; }
  bool owns(uint64_t addr) const {
    if (addr >= va_base_ && addr < va_base_ + kDeviceVaStride) return true;
    // Managed buffers live at their real host address, outside every device
    // window, and are still device-addressable.
    return host_maps_ && is_host_mapped(addr);
  }

  // Peer access (cudaDeviceEnablePeerAccess, cuCtxEnablePeerAccess): while it is enabled from this device to `peer`, an access of this
  // device's that lands in `peer`'s window resolves against `peer`'s allocations (unified addressing), as a kernel on a card reaches its
  // peer's memory. Without it such an access is the invalid-pointer error it always was ("belongs to a different device"): a kernel that
  // dereferences a peer's pointer before peer access is enabled faults on a card too. Counted, so the runtime and the driver API may
  // each enable the same pair; the link goes when both have disabled it. Only the miss path of resolve() looks: nothing else changes.
  void set_peer(MemoryManager& peer, bool enabled);
  // Whether any peer link is enabled from or to this device (the launch cache cannot see such accesses: memo_untrackable).
  // cuMemSetAccess granted this device access to a mapping of `owner`'s: a kernel here may now reach that owner's mapped memory (and
  // nothing else of it) whether or not peer access is enabled, as on a card. Idempotent.
  void link_vmm_owner(MemoryManager& owner);
  bool peer_linked() const { return peers_->links.load(std::memory_order_relaxed) != 0; }
  // The bytes this device's kernels have loaded from and stored to each other device's window (a load, store or atomic through a peer
  // pointer: unified addressing makes it one pointer), per window, since the last call. Counted where a kernel's access resolves in
  // another device's window (resolve_scalar and, for a 16-byte vector access, resolve_bulk): an access of the device's own window never
  // reaches the count, so a program without peer access pays nothing. The runtime hands the counts to telemetry when a launch ends
  // (Device::flush_peer_access). False (and the arrays untouched) when nothing was counted.
  bool take_peer_access(uint64_t read[kDeviceVaWindows], uint64_t written[kDeviceVaWindows]);
  // What an atomic in progress on this thread sends to a peer, set around the instruction. Its word is loaded and stored here, but
  // the link carries a request with the operands and, where the kernel takes the old value, a reply (measured on NVLink 2,
  // docs/design/nvlink-traffic.md): one operand out and one word back, two operands out for a compare-and-swap, nothing back for RED.
  enum class PeerAtomic : uint8_t { None, NoReply, Reply, CasReply, CasNoReply };
  class PeerAtomicScope {
   public:
    PeerAtomicScope(bool cas, bool reply) : was_(peer_atomic_) {
      peer_atomic_ = cas ? (reply ? PeerAtomic::CasReply : PeerAtomic::CasNoReply) : reply ? PeerAtomic::Reply : PeerAtomic::NoReply;
    }
    ~PeerAtomicScope() { peer_atomic_ = was_; }
    PeerAtomicScope(const PeerAtomicScope&) = delete;
    PeerAtomicScope& operator=(const PeerAtomicScope&) = delete;

   private:
    const PeerAtomic was_;
  };

  // Allocates `size` bytes of virtual device memory. size == 0 is invalid.
  // `align` (a power of two) starts the allocation on a multiple of it if that
  // is more than the allocator's own alignment.
  uint64_t alloc(uint64_t size, uint64_t align = 0);

  // AMD's HIP hands device memory out a 4 KB page at a time, so a kernel that
  // reads a little past the end of a buffer reads the rest of its page, and
  // libraries count on it: hipSPARSELt's sparse GEMMs read a byte past their
  // compressed matrix. With a page size set, allocations start on a page and
  // a kernel's read of the rest of the last one is served; a copy or a write
  // past the end is still refused. 0 -- the default, and NVIDIA's -- keeps
  // every access to the bytes allocated.
  void set_page_size(uint64_t bytes) { page_ = bytes; }

  // The alignment cudaMalloc-style allocations start on, kAllocAlign unless set. NVIDIA's runtime promises a
  // pointer from cudaMalloc binds to a texture with no offset (cudaDeviceProp::textureAlignment, 512 bytes), and
  // programs rely on it: convolutionFFT2D makes a texture over each buffer it allocates. `bytes` is a power of two.
  void set_alloc_alignment(uint64_t bytes) { alloc_align_ = bytes; }

  // Frees an allocation. `ptr` must be the exact base returned by alloc().
  void free(uint64_t ptr);

  // Frees every live allocation, as a device reset does. Each goes through
  // free(), so the pointers stay in the quarantine and a program that uses one
  // afterwards is told it was freed. The device heap starts over empty.
  void free_all();

  // ---- the device heap ----
  //
  // malloc() and free() in a kernel, for both engines (the PTX interpreter's
  // call and the SASS executor's): one heap per device, kept here with the
  // memory it hands out, so a block one kernel allocates another may free,
  // whichever code each ran, and a reset takes the heap's blocks and its
  // budget with everything else. Blocks are ordinary allocations, so a kernel
  // that overruns one or uses it after free() is told so.
  //
  // `limit` is cudaLimitMallocHeapSize as the launch saw it. Returns the
  // block, or 0 -- not an error, as on the device -- for 0 bytes, for a
  // request past what is left of the limit, and for one the device's memory
  // cannot hold.
  uint64_t heap_alloc(uint64_t size, uint64_t limit);
  // Gives a block back to the heap and frees it. False, with nothing changed,
  // when `ptr` is not a live heap block (the caller reports it with its own
  // context); a null `ptr` is not passed here.
  bool heap_free(uint64_t ptr);
  // Bytes the heap has handed out and not had back.
  uint64_t heap_used() const;
  // Whether `addr` lies in a live heap block. The host API refuses those: an
  // RTX 3060's cudaFree and cuMemFree of a device-malloc'd block return
  // InvalidValue and leave it live (the device's free() still works), and
  // cuMemGetAddressRange answers NOT_FOUND -- they are the device heap's,
  // not allocations the host made.
  bool heap_contains(uint64_t addr) const;
  // A NUL-terminated copy of `text` in device memory, made once and kept until
  // the device resets: what the device runtime's cudaGetErrorString and
  // cudaGetErrorName point a kernel at.
  uint64_t intern_string(const std::string& text);

  // Bulk copies (the H2D/D2H/D2D building blocks).
  void write(uint64_t dst, const void* src, uint64_t len);
  void read(uint64_t src, void* dst, uint64_t len) const;
  // Turbo (round 30 part E, patch 0104): whether write(dst, src, len) may be made as several writes of disjoint runs of whole chunks by several threads
  // at once with the same result: a range wholly inside one ordinary allocation, with nothing listening to writes (result cache, speculation, a fault
  // armed), no host mapping in reach and no card copy of any allocation (the card gate is asked on the calling thread only).
  bool write_parallel_ok(uint64_t dst, uint64_t len) const;
  // A device-to-device copy made chunk to chunk, with no staging buffer: what read(src, tmp, len) followed by
  // dst_mm.write(dst, tmp, len) leaves in the destination, chunk for chunk (a destination chunk that already holds
  // the bytes being written as one repeated byte stays unmaterialized, as write() leaves it). Returns true having done
  // the copy, or false having done nothing -- whenever the pair could differ or fail: a fault armed (copies included),
  // a host mapping in reach of either range, a range not wholly inside one ordinary allocation (freed, mapped,
  // exported, out of range), or two ranges of one allocation that overlap. The caller then makes the pair of calls,
  // and meets any error where it would have.
  bool copy_to(MemoryManager& dst_mm, uint64_t dst, uint64_t src, uint64_t len) const;
  // Where the bytes of [addr, addr + len) are, for a reader that takes them in place instead of copying them out (CPU turbo's library paths,
  // patch 0024: a matrix-vector product reads its matrix where it lies). One piece per chunk the range touches, in order: `host` points at
  // the piece's bytes when the chunk is real, and is null for a chunk that is untouched (fill 0) or holds one byte value throughout (fill).
  // Reading the pieces gives what read(addr, dst, len) would have put in dst. Returns true with `out` filled, or false having done nothing
  // wherever read() could differ from that or fail: a trial in progress, a fault armed (copies and stuck cells included), a host mapping in
  // reach of either end, a range not wholly inside one ordinary allocation (freed, mapped, exported, out of range). The caller then calls
  // read(), and meets any error there. The pointers are good until the allocation is freed; a kernel or a copy that writes the range
  // meanwhile is seen or not, as on a card.
  struct ViewPiece {
    const uint8_t* host;
    uint64_t len;
    uint8_t fill;
  };
  bool view_run(uint64_t addr, uint64_t len, std::vector<ViewPiece>* out) const;
  // Turbo (patch 0051, the PTX hybrid): the materialised 64 KiB chunk of an ordinary allocation holding `addr`, as [*lo, *hi) (cut at the
  // allocation's end) and where its bytes are (*host). A relaxed access of its bytes, aligned and inside it, is what load_batch /
  // store_batch make there. False, having done nothing, wherever they could do more: a trial, a fault armed, a host mapping in reach of the
  // allocation, an external or card-copied allocation, an untouched or uniform chunk. Good until the allocation is freed.
  bool view_window(uint64_t addr, uint64_t* lo, uint64_t* hi, uint8_t** host) const;
  // A kernel's run of `unit`-byte loads or stores (TMA's box rows), done at
  // once: exactly what load_scalar / store_scalar would do element by
  // element, each element still one relaxed atomic access, for a run wholly
  // inside one ordinary device allocation. Returns false, having done
  // nothing, whenever the two could differ -- fault injection attached, a host
  // mapping possibly in range, a run not inside one allocation, or one not
  // aligned to `unit` -- and the caller then goes element by element, errors
  // and all.
  // `hint`, here and in the batch calls below: the way of the lookup memory to ask first (find_ordinary), kept by the caller for one instruction -- an
  // instruction reads the same allocation every time, where the thread's last lookup is the allocation of whatever instruction came before it. A hint
  // is only where to look first: the answer is the same with any value, with none, or with another thread's (it is read and written relaxed).
  bool load_run(uint64_t addr, void* dst, uint64_t len, uint32_t unit, uint8_t* hint = nullptr) const;
  bool store_run(uint64_t addr, const void* src, uint64_t len, uint32_t unit, uint8_t* hint = nullptr);
  // load_run / store_run for a run wholly inside ONE host-mapped buffer (zero-copy, managed): each element the relaxed atomic access of its
  // width that load_scalar / store_scalar make there, in order, one lookup for the lot. False, having done nothing, for anything else (no
  // mapping, a run that leaves it or is misaligned, a fault armed, a store to a read-only mapping): the caller then goes lane by lane.
  bool load_host_run(uint64_t addr, void* dst, uint64_t len, uint32_t unit) const;
  bool store_host_run(uint64_t addr, const void* src, uint64_t len, uint32_t unit);

  // The accesses of one warp-wide load or store, made together, for the ordinary
  // case: `count` accesses of `size` bytes, in order. They return true having
  // done every one exactly as load_scalar / store_scalar would, in that order,
  // or false having done nothing to memory (load_batch may have written its `out`) -- whenever any access could differ (a fault
  // armed, a host mapping in range, a misaligned access or one outside the
  // allocation the first is in, an address that is no allocation's), in which
  // case the caller makes them one at a time and meets any error where it
  // would have. One lookup serves the lot.
  bool load_batch(const uint64_t* addrs, size_t count, uint32_t size, uint64_t* out, uint8_t* hint = nullptr) const;
  // `count` (<= 64) 16-byte loads, each as the two 8-byte relaxed loads of the two load_batch calls of 8-byte pieces at addrs[i] and addrs[i] + 8 (lo[i],
  // hi[i]), in one lookup and one pass. False, having done nothing to memory (lo and hi may be written), wherever the caller's two load_batch calls
  // could differ or decline: an address not 8-byte aligned, a 16 bytes not wholly inside the allocation the first is in, a load across the end of a
  // chunk, a host mapping in reach, a fault armed. The caller then makes those two calls, and the lane loop after them, as before.
  bool load_batch16(const uint64_t* addrs, size_t count, uint64_t* lo, uint64_t* hi, uint8_t* hint = nullptr) const;
  // load_batch for `count` lanes that all load the same address: one lookup and one load, the word in every out[i]. False (out may be written) for
  // anything load_batch would decline (a fault armed, a host mapping, a misaligned or no-allocation address).
  bool load_broadcast(uint64_t addr, size_t count, uint32_t size, uint64_t* out, uint8_t* hint = nullptr) const;
  // load_batch for the accesses a0 + i * stride (i < count <= 32; a stride up to half a chunk and not zero, a0 and the stride multiples of `size`): the two
  // ends are tested against the allocation once (the lanes between them are then inside), the chunk is looked up once for the lanes that share it, and
  // each lane is the relaxed load of its width load_batch makes (zero from an untouched chunk, the byte of a uniform one). False, having written nothing,
  // for anything load_batch would decline or do more for: a trial in progress (load_batch notes every read), a fault armed, a host mapping in reach, an
  // end outside the allocation the first address is in, a misaligned address or stride, a stride of zero or over half a chunk. The caller then calls load_batch.
  bool load_strided(uint64_t a0, int64_t stride, size_t count, uint32_t size, uint64_t* out, uint8_t* hint = nullptr) const;
  // A warp's 4-byte loads in the shape of a tensor-core fragment's row-major tile: lane 4g + t (g < 8, t < 4) loads the word at a0 + g * stride + 4 t, the
  // words 0..3 of a row g of 16 bytes (an 8 x 8 tile of 16-bit elements, `stride` the row pitch). The same words as load_batch gives, stored straight to out[4g + t]
  // (the lane's register) as 32-bit words. Taken when all 8 rows lie in ONE real (not untouched, not uniform) chunk that lies wholly inside the allocation of
  // a0; a0 and the stride multiples of 4, the stride positive. False, having written nothing, for anything else, and for what load_batch would decline
  // (a trial in progress, a fault armed, a host mapping in reach): the caller then calls load_batch.
  bool load_tile_rows(uint64_t a0, uint64_t stride, uint32_t* out, uint8_t* hint = nullptr) const;
  // store_batch for the accesses a0 + i * stride (i < count <= 32; a stride up to half a chunk, a0 and the stride multiples of `size`): where a chunk is real the
  // lanes in it are plain stores after one lookup, where it is untouched or uniform each lane is store_batch's (a uniform chunk left
  // alone by a store of its own byte, any other materialized, a failure to do so reported through `*failed_at` and thrown as there).
  bool store_strided(uint64_t a0, int64_t stride, size_t count, uint32_t size, const uint64_t* vals, size_t* failed_at = nullptr, uint8_t* hint = nullptr);
  // A store that cannot get host memory for a chunk throws what store_scalar
  // would, with `*failed_at` the index of the access that did.
  bool store_batch(const uint64_t* addrs, size_t count, uint32_t size, const uint64_t* vals,
                   size_t* failed_at = nullptr, uint8_t* hint = nullptr);

  // The same for accesses that all lie in ONE host-mapped buffer (cudaHostAlloc mapped memory, managed memory, IPC): each is the
  // relaxed atomic access of its width that load_scalar / store_scalar make there (no device fault applies to host memory), one lookup
  // for the lot. False, having done nothing, for anything else -- no mapping at the first address, an access outside that mapping
  // or misaligned, a store to a read-only one -- and the caller makes the accesses one at a time.
  bool host_load_batch(const uint64_t* addrs, size_t count, uint32_t size, uint64_t* out) const;
  bool host_store_batch(const uint64_t* addrs, size_t count, uint32_t size, const uint64_t* vals);

  // load_batch and store_batch for a caller that does both on the same addresses (a warp's atomics: it loads the words, works out
  // what each lane leaves, stores them): the checks of both -- and the one lookup -- made once. batch_window is true when load_batch
  // and store_batch would each take these accesses (it is false, having done nothing, where either would decline); batch_load and
  // batch_store then do what they do, with the window in place of their own checks.
  struct BatchWindow {
    const void* alloc = nullptr;
    uint64_t base = 0;
  };
  bool batch_window(const uint64_t* addrs, size_t count, uint32_t size, BatchWindow* window) const;
  void batch_load(const BatchWindow& window, const uint64_t* addrs, size_t count, uint32_t size, uint64_t* out) const;
  void batch_store(const BatchWindow& window, const uint64_t* addrs, size_t count, uint32_t size, const uint64_t* vals,
                   size_t* failed_at = nullptr);

  // Fills a range by repeating a 1/2/4-byte pattern, without building a host
  // copy of the range first. Staging a buffer the size of the fill is what
  // made a memset of N bytes cost 2N of host RAM: the staging buffer is live
  // at the same time as the chunks it is being copied into. A zero pattern
  // skips untouched chunks entirely, since those already read as zero.
  void fill(uint64_t dst, const uint8_t* pattern, uint32_t pattern_len, uint64_t len);

  // Scalar access for the interpreter. size must be 1/2/4/8 and the address
  // naturally aligned. Values are zero-extended into the returned u64.
  uint64_t load_scalar(uint64_t addr, uint32_t size) const;
  void store_scalar(uint64_t addr, uint32_t size, uint64_t value);
  // An atomic's memory side: the load_scalar of `size` bytes at `addr`, `compute(old)`, and the store_scalar of its
  // result, with the address resolved once. Returns true having done all three (`*old_out` the value loaded, which
  // `compute` also got); a `compute` that throws leaves memory as it was and the exception passes through. Returns
  // false having done nothing -- and not called `compute` -- whenever the pair of calls could differ from this:
  // a fault or stuck cell armed, a host mapping possibly in range, a size that is not 1/2/4/8, a misaligned address,
  // or an access not wholly inside one ordinary allocation (freed, out of range, mapped, no lookup cache). The
  // caller then makes the two calls as before and meets any error where it would have. A chunk that cannot get host
  // memory throws what store_scalar would (the store is the only thing here that can).
  using RmwFn = uint64_t (*)(void* ctx, uint64_t old);
  bool rmw_scalar_fn(uint64_t addr, uint32_t size, RmwFn compute, void* ctx, uint64_t* old_out);
  template <class F>
  bool rmw_scalar(uint64_t addr, uint32_t size, F&& compute, uint64_t* old_out) {
    return rmw_scalar_fn(
        addr, size, [](void* c, uint64_t old) -> uint64_t { return (*static_cast<std::remove_reference_t<F>*>(c))(old); },
        const_cast<std::remove_const_t<std::remove_reference_t<F>>*>(&compute), old_out);
  }

  // The load, `compute(old)` and a store of the result where it differs (the executors' atomics on one thread), for a word in a
  // chunk that is real in the last allocation this thread found: one lookup for the two. Returns false, having done nothing, for
  // any other word (an untouched or uniform chunk, another allocation, a fault armed, a host mapping in reach, a misaligned
  // address) and the caller then makes the two calls.
  bool rmw_if_changed_fn(uint64_t addr, uint32_t size, RmwFn compute, void* ctx, uint64_t* old_out);
  template <class F>
  bool rmw_if_changed(uint64_t addr, uint32_t size, F&& compute, uint64_t* old_out) {
    return rmw_if_changed_fn(
        addr, size, [](void* c, uint64_t old) -> uint64_t { return (*static_cast<std::remove_reference_t<F>*>(c))(old); },
        const_cast<std::remove_const_t<std::remove_reference_t<F>>*>(&compute), old_out);
  }
  // Whether `addr` may be in a host mapping (false is a sure no, and the usual answer: nothing is mapped near a device window).
  bool host_map_possible(uint64_t addr) const { return host_maps_ && host_maps_->may_contain(addr); }
  // The numbers that test reads, for a caller with many addresses to ask about (round 36 part U7, patch 0184: r36lp::may_point_to_host).
  struct HostMapRange {
    uint64_t lo = 0, hi = 0, dev_lo = 0, dev_hi = 0;
    bool in_device_window = false;
  };
  HostMapRange host_map_range() const {
    if (!host_maps_) return {};
    return {host_maps_->lo.load(std::memory_order_relaxed), host_maps_->hi.load(std::memory_order_relaxed), kDeviceVaBase, kDeviceVaEnd, host_maps_->in_device_window.load(std::memory_order_relaxed)};
  }

  // A lock-free atomic read-modify-write on a 4- or 8-byte naturally aligned word: `compute(old)` is applied with a
  // compare-and-swap loop on the word itself (the value it is called with is the one the swap replaces, so it is
  // called again when another thread got in between, and must be pure). Returns true with `*old_out` the value the
  // successful swap replaced; the result is stored only where load_scalar / store_scalar under a lock would have
  // stored it: when it differs from the old value, or (`always_store`) always -- a store that changes nothing still
  // makes a never-written chunk real. A chunk that is not real yet is made so first (a uniform chunk is left alone
  // by a store of its own byte). Returns false, having done nothing and not called `compute`, whenever the plain
  // pair of calls could differ: a fault armed, a host mapping possibly in range, another size, a misaligned
  // address, or an access not wholly inside one ordinary allocation; the caller then takes its lock and goes as
  // before. Every thread that reaches the same address takes the same road, so the two never meet on one word.
  bool atomic_rmw_fn(uint64_t addr, uint32_t size, RmwFn compute, void* ctx, uint64_t* old_out, bool always_store);
  template <class F>
  bool atomic_rmw(uint64_t addr, uint32_t size, F&& compute, uint64_t* old_out, bool always_store = false) {
    return atomic_rmw_fn(
        addr, size, [](void* c, uint64_t old) -> uint64_t { return (*static_cast<std::remove_reference_t<F>*>(c))(old); },
        const_cast<std::remove_const_t<std::remove_reference_t<F>>*>(&compute), old_out, always_store);
  }

  // The bytes of a warp's 4- or 8-byte words for the CPU's own atomics (the executors' lock-free atomics, which then run the compare-and-swap
  // loops inline): out[i] is the word at addrs[i] inside its chunk, or null where the chunk is untouched or uniform (nothing real to swap on:
  // atomic_rmw does that word, making the chunk real only where the result differs, or at all with always_store). False, having done
  // nothing, wherever rmw_batch(lock_free) would decline: a fault armed, a host mapping in reach, a misaligned address or one outside the
  // one allocation the first is in. The pointers are good until the allocation is freed.
  bool atomic_word_ptrs(const uint64_t* addrs, size_t count, uint32_t size, uint8_t** out) const;

  // A wave's read-modify-writes at once: `count` accesses of `size` bytes in order, access i loading the word, `compute(i, old)` and
  // storing the result where it differs (`lock_free`: as atomic_rmw does, a compare-and-swap on the word, for 4 and 8 bytes; else
  // the plain load and store of rmw_if_changed), with one lookup for the lot. `olds[i]` is what access i loaded; `*done` is how many
  // were made (all of them, or those before a store that could not get host memory and threw). Returns false, having done nothing,
  // wherever any access could differ from the calls these stand for: a fault armed, a host mapping in reach, an address misaligned or
  // outside the one allocation the first is in, a size that is not 1/2/4/8 (4/8 when lock_free).
  using RmwLaneFn = uint64_t (*)(void* ctx, size_t i, uint64_t old);
  // `always_store`: store the result even where it equals what was loaded, as rmw_scalar does (a store makes an untouched chunk
  // real, which a store of an unchanged value skips).
  bool rmw_batch_fn(const uint64_t* addrs, size_t count, uint32_t size, RmwLaneFn compute, void* ctx, uint64_t* olds, size_t* done,
                    bool lock_free, bool always_store);
  template <class F>
  bool rmw_batch(const uint64_t* addrs, size_t count, uint32_t size, F&& compute, uint64_t* olds, size_t* done, bool lock_free,
                 bool always_store = false) {
    return rmw_batch_fn(
        addrs, count, size,
        [](void* c, size_t i, uint64_t old) -> uint64_t { return (*static_cast<std::remove_reference_t<F>*>(c))(i, old); },
        const_cast<std::remove_const_t<std::remove_reference_t<F>>*>(&compute), olds, done, lock_free, always_store);
  }

  // The fields of one record (a texel's channels), `n` of them end to end from `addr`, field i `sizes[i]` bytes
  // (0, 1, 2, 4 or 8; a 0 reads nothing and gives 0), each one load_scalar of its width. Returns true with
  // `out[i]` set, or false having done nothing -- a fault or stuck cell armed, a host mapping possibly in range,
  // a field not naturally aligned or not wholly inside the one ordinary allocation the record lies in -- and the
  // caller then reads the fields one at a time and meets any error where it would have. One lookup serves the lot.
  bool load_fields(uint64_t addr, const uint8_t* sizes, unsigned n, uint64_t* out) const;

  // The texels of one filtered fetch: `n` (1 to 16) records of `channels` (1 to 4) fields of `size` bytes (1, 2, 4 or 8) end
  // to end, record i at addrs[i]; out[i * channels + c] is field c of record i, as load_fields would give it. One lookup of
  // the allocation serves them all, which is the point: a bilinear fetch has four texels, a trilinear one eight. Returns
  // false, having done nothing, in every case load_fields would for any one of the records, and when the records do not
  // lie in one ordinary allocation together (the caller then reads them one at a time).
  bool load_texels(const uint64_t* addrs, unsigned n, uint32_t size, unsigned channels, uint64_t* out) const;

  // Sixteen naturally aligned bytes as one access, as a GPU moves a wide load
  // or store (global_load_dwordx4): a kernel on another host thread sees them
  // all old or all new, never half of each. rocPRIM's decoupled look-back
  // packs a tile's flag and 64-bit prefix into sixteen bytes and trusts the
  // prefix once it sees the flag. One instruction where the host has one
  // that is atomic (x86-64 with AVX, whose aligned 16-byte SSE accesses Intel
  // and AMD guarantee are), a lock striped by address elsewhere. With a fault
  // armed (not merely attached, as the runtime attaches its faults to every
  // device) or a host mapping possibly in range, two 8-byte accesses, as
  // load_scalar and store_scalar make them.
  void load_quad(uint64_t addr, uint64_t out[2]) const;
  void store_quad(uint64_t addr, const uint64_t in[2]);

  // `count` consecutive naturally aligned sixteen-byte values from `addr`, each made exactly as load_quad / store_quad
  // make it (one access each, in order), for a run wholly inside one ordinary allocation, with one lookup for the lot.
  // Returns false, having done nothing, whenever the calls could differ -- a fault armed or cells stuck, a host mapping
  // possibly in range, a misaligned address, or a run not wholly inside one allocation (load_quad lets a read run on
  // into the last page of an allocation; the caller then goes one at a time and gets that).
  bool load_quad_run(uint64_t addr, size_t count, uint64_t* out) const;
  bool store_quad_run(uint64_t addr, size_t count, const uint64_t* in);

  // Notified with the new total whenever allocated bytes change. Used to feed
  // live memory telemetry; optional and unset by default.
  void set_usage_observer(std::function<void(uint64_t)> obs) { usage_observer_ = std::move(obs); }

  // Faults taken on a kernel's accesses (`vgpu fault arm`): its device-memory
  // loads and stores, and its shared-memory loads. While an access's pending
  // word reads zero -- nearly always -- the access costs that one read. Each
  // returns the value to use in place of `value`, or throws.
  struct AccessFault {
    virtual ~AccessFault() = default;
    virtual uint64_t on_load(uint64_t addr, uint32_t size, uint64_t value) = 0;
    virtual uint64_t on_store(uint64_t addr, uint32_t size, uint64_t value) = 0;
    virtual uint64_t on_shared_load(uint64_t offset, uint32_t size, uint64_t value) = 0;
    // Stuck cells: forces the bits stuck in `len` bytes read from `offset`,
    // counted from the start of this device's memory. Every read of device
    // memory goes through it, copies included.
    virtual void on_read(uint64_t offset, uint8_t* bytes, uint64_t len) = 0;
    // An arithmetic result `bits` wide, as a kernel computed it.
    virtual uint64_t on_alu(uint64_t value, uint32_t bits) = 0;
    // `len` bytes a copy read from device memory at `addr`, about to be
    // delivered; may change them, or throw.
    virtual void on_copy(uint64_t addr, uint8_t* bytes, uint64_t len) = 0;
    const uint64_t* copy_pending = nullptr;
    const uint64_t* stuck_pending = nullptr;
    const uint64_t* alu_pending = nullptr;
    const uint64_t* load_pending = nullptr;
    const uint64_t* store_pending = nullptr;
    const uint64_t* shared_pending = nullptr;
  };
  void set_access_fault(AccessFault* f) { access_fault_ = f; }

  // A kernel's shared-memory load, at `offset` in its block's shared memory.
  // Shared memory is the SM's, not this manager's, but its faults are armed
  // with the device's.
  // Faults on arithmetic results reach kernels through here too, since this
  // is the device's one link to its armed faults. True while any is armed.
  bool alu_fault_armed() const {
    return access_fault_ && access_fault_->alu_pending &&
           __atomic_load_n(access_fault_->alu_pending, __ATOMIC_RELAXED);
  }
  uint64_t alu_result(uint64_t value, uint32_t bits) const { return access_fault_->on_alu(value, bits); }
  // The word alu_fault_armed reads (null: no fault hook), for a caller that asks per instruction and keeps it
  // rather than following the hook and its pointer each time. It does not change once the hook is set.
  const uint64_t* alu_pending_flag() const { return access_fault_ ? access_fault_->alu_pending : nullptr; }

  // Whether a shared-memory load could come back changed; while none is,
  // shared_loaded returns its value as it is.
  bool shared_fault_armed() const {
    return access_fault_ && access_fault_->shared_pending &&
           __atomic_load_n(access_fault_->shared_pending, __ATOMIC_RELAXED);
  }
  uint64_t shared_loaded(uint64_t offset, uint32_t size, uint64_t value) const {
    if (access_fault_ && access_fault_->shared_pending &&
        __atomic_load_n(access_fault_->shared_pending, __ATOMIC_RELAXED))
      return access_fault_->on_shared_load(offset, size, value);
    return value;
  }

  // Whether a kernel's scalar accesses use resolve_scalar's per-thread memory of
  // recent lookups (on unless VGPU_LOOKUP_CACHE=0 when the manager is made).
  // Nothing observable depends on it -- values, errors and their text are
  // the same either way, which tests/unit/test_memfast.cpp checks -- so it is
  // there to be switched off and compared against, never to be tuned.
  void set_lookup_cache(bool on) { lookup_cache_ = on; }
  bool lookup_cache() const { return lookup_cache_; }
  // Turbo's memory of mapped (cuMemMap) lookups, on by default exactly under `vgpu-enterprise --mode turbo`; a test sets it.
  void set_mapped_lookups(bool on) { mapped_lookups_ = on; }
  bool mapped_lookups() const { return mapped_lookups_; }

  // Locates the live allocation containing `addr`. Returns false if none.
  bool find_allocation(uint64_t addr, uint64_t* base, uint64_t* size) const;

  // ---- virtual memory management ----
  //
  // What the cuMem* mapping API needs, and the shape CUDA documents: address
  // space is *reserved* without memory behind it, memory is *created* as a
  // handle that has no address, a handle is *mapped* into a reservation, and a
  // mapping is unusable until access is granted for a device. That is how
  // PyTorch's expandable segments and NCCL's window allocations grow a buffer
  // without moving it, and it needs physical allocations separable from
  // addresses -- which is why the sparse chunk model alone could not answer it.
  //
  // Every state a real device faults on faults here, with a diagnostic saying
  // which one it was: reserved with nothing mapped, mapped with no access
  // granted, written through a read-only mapping, or touched after unmap.
  //
  // Sizes and addresses are multiples of kVmmGranularity, which is what
  // cuMemGetAllocationGranularity reports: 2 MiB, the minimum and the recommended one alike (an RTX 3060 under
  // NVIDIA's driver answers 2 MiB for every property it was asked about, and cuMemCreate of a smaller or
  // unaligned size is CUDA_ERROR_INVALID_VALUE). The sparse chunks are smaller than that and fit in it evenly.
  static constexpr uint64_t kVmmGranularity = 2 * 1024 * 1024;
  static_assert(kVmmGranularity % kChunkSize == 0, "a granule is a whole number of chunks");

  // Address space with nothing behind it. `alignment` 0 means the granularity, and so does a smaller one (the
  // card aligns every reservation to at least 2 MiB); it must be a power of two.
  uint64_t reserve(uint64_t size, uint64_t alignment);
  // Whether any part of [va, va + size) has a handle mapped into it.
  bool range_mapped(uint64_t va, uint64_t size) const;
  // (round 36 part C7, patch 0192) The cuMemAddressReserve range holding `va` and the mapping under it; false outside every reservation.
  bool vmm_range(uint64_t va, hostgpu::r36fw::VmmRange* out) const;
  // What the mapping API knows of an address inside a reservation.
  struct VmmInfo {
    uint64_t reserved_base = 0, reserved_size = 0;   // the reservation around it
    uint64_t mapped_base = 0, mapped_size = 0;       // the mapping under it; size 0: nothing is mapped there
    uint64_t mapping_id = 0;     // this mapping's own number, never given to another in the process
    uint64_t handle = 0;         // the memory mapped there
    bool accessible = false;     // some device was granted access (cuMemSetAccess)
  };
  // False for an address in no reservation.
  bool vmm_info(uint64_t va, VmmInfo* out) const;
  // Gives a reservation back. It must have nothing mapped in it.
  void address_free(uint64_t va, uint64_t size);

  // Physical memory with no address, counted against the device's capacity.
  // Returns a handle; handles are never 0 and are never reused.
  // `shareable_types` is the handle types the memory was asked to be exportable as (CUmemAllocationHandleType
  // bits); only the POSIX file descriptor (1) can be exported.
  // `compressible` is the request for generic memory compression (cuMemCreate's compressionType). The bytes
  // read and write the same either way; the handle only remembers that it was granted, which a program reads
  // back from cuMemGetAllocationPropertiesFromHandle.
  uint64_t create_handle(uint64_t size, int shareable_types = 0, bool compressible = false);
  uint64_t handle_size(uint64_t handle) const;
  int handle_types(uint64_t handle) const;
  bool handle_compressible(uint64_t handle) const;
  // A file descriptor another process can map to reach a handle's memory (cuMemExportToShareableHandle):
  // the memory moves into an anonymous file the first time, and every descriptor made from it
  // (a dup) names that file. Throws InvalidValue for a handle not made shareable.
  int export_handle(uint64_t handle);
  // A new handle over the memory behind a descriptor export_handle made, in this process or another.
  uint64_t import_handle(int fd);
  // The handle mapped at `va` (retaining a reference), or 0 when nothing is.
  uint64_t retain_handle_at(uint64_t va);
  void retain_handle(uint64_t handle);
  // One reference. The memory goes when the last reference and the last
  // mapping are gone, in either order -- CUDA lets a handle be released while
  // it is still mapped, and the mapping keeps working.
  void release_handle(uint64_t handle);

  // Puts `handle`'s memory at `va`. `offset` into the handle must be 0, as
  // cuMemMap documents.
  void map(uint64_t va, uint64_t size, uint64_t offset, uint64_t handle);
  // Takes it away again. The range must be exactly one mapping.
  void unmap(uint64_t va, uint64_t size);
  // Grants (or withdraws) a device's access to mapped address space.
  void set_access(uint64_t va, uint64_t size, bool readable, bool writable);
  // The access flags at `va`; false when nothing is mapped there.
  bool access_at(uint64_t va, bool* readable, bool* writable) const;
  // What cuMemSetAccess's descriptors name: device `dev` gets read-write, read-only or no access (the others keep what they had).
  struct DeviceAccess {
    int dev = 0;
    bool readable = false, writable = false;
  };
  // Applies descriptors to every mapping in [va, va + size) (checked as set_access checks) on a node of `device_count` devices.
  void set_access_for(uint64_t va, uint64_t size, const DeviceAccess* d, size_t count, int device_count);
  // The access device `dev` has at `va`: per device where the mapping has per-device access, the mapping's own flags otherwise.
  bool access_for(uint64_t va, int dev, bool* readable, bool* writable) const;
  // Reservations, mappings and handles that exist now, for tests and `vgpu`.
  size_t reservations() const { return reserved_.size(); }
  size_t mappings() const { return maps_.size(); }
  size_t handles() const { return handles_.size(); }

  // ---- memory another process can map (IPC) ----
  //
  // Device memory here is this process's own sparse chunks, which is why a
  // handle to it used to be refused: a pointer means nothing in another
  // process. What can be shared is a file, and the backing store already maps
  // its spill slices MAP_SHARED -- so an allocation that is exported is moved
  // into a file of its own, mapped shared, and put back at the same device
  // address. Its bytes then live somewhere another process can map them, and
  // every read, write and kernel access reaches them through the same path
  // managed memory uses.
  //
  // `share` moves the allocation at `ptr` into `path` and keeps the address
  // working. Returns the number of bytes now shared. Called once per
  // allocation; a second call returns the same size and changes nothing.
  uint64_t share(uint64_t ptr, const std::string& path);
  // Whether `ptr` is the base of an allocation this process has exported.
  bool is_shared(uint64_t ptr) const;
  // Maps `path` (`size` bytes, already shared by another process) at a device
  // address of this device's own, and returns it. The bytes are not copied:
  // both processes see the same memory.
  uint64_t adopt(const std::string& path, uint64_t size);
  // Gives up a mapping `adopt` returned. The file stays; the process that
  // exported it owns it.
  void abandon(uint64_t va);
  // Removes the file behind a region this process shared, keeping the
  // mapping: once every importer has opened it, nothing needs the name, and a
  // process that dies before freeing the region then leaves no file behind.
  // False if `ptr` is not the base of a region this process shared.
  bool unlink_shared(uint64_t ptr);

  // ---- managed memory ----
  //
  // One buffer both the host and a kernel can address, which is what
  // cudaMallocManaged promises. Everywhere else in this engine a device
  // pointer is a virtual address with no host meaning, so host code cannot
  // dereference it -- that is exactly why cudaMallocManaged used to refuse.
  //
  // The way out is available only to a simulator: allocate real host memory
  // and tell the device side to address it at its own real address. The host
  // dereferences it because it is an ordinary pointer, and a kernel reaches it
  // because these two calls put it on the map that read/write consult.
  //
  // Cost when unused is one relaxed atomic load, so a program with no managed
  // memory pays nothing.
  //
  // `read_only` is memory registered with cudaHostRegisterReadOnly: the device may read it, and a
  // store or atomic to it faults (an RTX 3060: cudaErrorLaunchFailure at the next synchronize).
  void map_host(uint64_t addr, void* host, uint64_t len, bool read_only = false);
  void unmap_host(uint64_t addr);
  // True when `addr` falls in a mapped host buffer rather than device VA.
  bool is_host_mapped(uint64_t addr) const;
  // The host buffers mapped now (the card path registers them with the real driver), and how many mappings were ever removed (a buffer freed and
  // mapped again at the same address is new memory).
  struct HostSpan {
    uint64_t base;
    uint64_t len;
    uint8_t* host;
    bool read_only;
  };
  std::vector<HostSpan> host_spans() const;
  uint64_t host_unmaps() const;
  // Where [addr, addr + len) is in host memory, when one mapped host buffer
  // holds all of it; null otherwise. An atomic on host memory the host also
  // updates has to be made with the CPU's own atomics, there.
  uint8_t* host_address(uint64_t addr, uint64_t len) const;

  // Host memory actually backing this device's allocations: chunks that have
  // been materialized, times the chunk size. This is the quantity the sparse
  // backing exists to keep small, and unlike the process's resident size it is
  // exact and unaffected by the allocator, the page cache, or a sanitizer's
  // shadow memory -- which makes it something a test can assert on.
  uint64_t resident_bytes() const;

  uint64_t used() const { return used_; }
  uint64_t capacity() const { return capacity_; }
  size_t live_allocations() const { return live_.size(); }
  // --- card residency (CardGate above) ---
  void set_card_gate(CardGate* g) { card_gate_.store(g, std::memory_order_release); }
  // The count of chunks of the allocation at `base` whose card copy is valid, or null if there is no such allocation. Zero keeps the allocation
  // in the threads' lookup memories; above zero it is out of them. The pointer lives until the allocation is freed (before_free comes first).
  std::atomic<uint32_t>* card_slot(uint64_t base) const;
  // How many allocations have a valid card copy: the one load the access paths make before they ask the gate.
  std::atomic<int32_t>& card_resident_count() { return card_resident_; }
  // Voids what threads remember of these allocations (call after their slots went above zero).
  void card_void_lookups(const std::vector<uint64_t>& bases);
  // Every live allocation's (base, size), in address order: what a host-GPU launch has to make resident.
  std::vector<std::pair<uint64_t, uint64_t>> live_ranges() const;
  // Why some of this device's memory is not in the allocation table that live_ranges() lists (so a card holding a copy of that table would lack it):
  // VMM mappings (cuMemMap), memory exported or imported for another process (IPC), blocks of the device heap (kernel malloc). nullptr when every
  // device byte is in a live allocation. Host-mapped memory (pinned, managed, registered) is outside the device windows and is the caller's check.
  const char* card_blocker(bool allow_vmm = false) const;
  // Turbo mode (docs/perf-design/12-host-gpu-turbo.md section 25): with `allow_vmm` the VMM mappings are not a blocker and are part of the card copy,
  // as ranges of their own (card_ranges), when every one of them is a plain one: the only mapping of its handle, from offset 0, readable and writable,
  // the handle not exported or imported. Names the first mapping that is not (nullptr when all are).
  const char* vmm_card_blocker() const;
  // live_ranges() plus, with `with_vmm`, the (address, size) of every VMM mapping, in address order. The card_slot of a mapping's address is its handle's.
  std::vector<std::pair<uint64_t, uint64_t>> card_ranges(bool with_vmm) const;
  // Round 15 (docs/ergo-card.md): a number that changes whenever what card_ranges() lists may have changed (an allocation or a handle made or freed, a
  // mapping made or removed, a reset). While it has not changed, the list a caller holds is the current one and the card_slot of each entry is the same.
  uint64_t card_layout_generation() const { return card_layout_gen_.load(std::memory_order_acquire); }
  // (round 36 part U7, patch 0184) A number that changes with everything else card_blocker reads of the tables: a mapping's access, a handle exported, imported or
  // mapped, shared memory made, opened or closed. (The device heap and the peers are not in it: heap_used, peer_linked.)
  uint64_t card_blocker_generation() const { return card_blocker_gen_.load(std::memory_order_acquire); }
  // Round 15: where the bytes of chunks [first, first + count) of the range card_ranges() lists at `base` are in host memory now, one pointer per 64 KiB chunk:
  // the chunk's own memory, or what the chunk table holds for a chunk without any (null: untouched, reads as zero; an odd value: one byte value throughout).
  // Returns 0 when there is no such range, 1 for heap chunks (each pointer is one chunk of memory_backing.hpp), 2 when the range is one host mapping (a
  // virtual-memory handle: the pointers are consecutive). The pointers say where the bytes are, not that they may be touched: only the write watch of the
  // host-GPU mode (vgpu/host_gpu_resident.hpp) uses them, to mark pages and to see that a chunk still has the memory it had.
  int card_chunk_ptrs(uint64_t base, uint64_t first, uint64_t count, const uint8_t** out) const;
  // How many address reservations (cuMemAddressReserve) exist: the card backs the window range by range, not as one run, while any does (section 25).
  size_t reserved_ranges() const { return reserved_.size(); }

  // ---- support for launch-level result caching (vgpu/memo.hpp, src/runtime/memo.cpp) ----
  // The sink hears of every host-side change (write, fill, copy, allocation, free) and of whatever its history cannot
  // describe. Null (the default): nothing is reported and nothing here costs more than a null test.
  void set_memo_sink(memo::EventSink* s) { memo_sink_ = s; }
  // Whether the device holds state a launch's diff cannot see: virtual-memory reservations, mappings and handles,
  // exported or imported (shared-file) memory, an allocation backed by a file. The cache refuses every launch then.
  bool memo_untrackable() const;
  // Whether any host memory (pinned, managed, registered) is mapped for the device.
  bool memo_host_maps() const;
  // Whether `addr` is host memory a kernel can address (a mapping, not a device window).
  bool memo_is_host_addr(uint64_t addr) const { return is_host_mapped(addr); }
  // Whether any access has resolved into a pinned, managed or registered mapping since this was last called with `clear`: a kernel that
  // touched host memory did something the history cannot describe, whatever its arguments were.
  bool memo_host_touched(bool clear);
  // Whether a fault is armed that could change what a kernel loads, stores, computes or what a copy delivers.
  bool memo_faults_armed() const;
  // The 64-bit hash of each 4 KiB page (the last may be shorter) of the allocation at `base`, in order; the bytes a
  // chunk the program never wrote or wrote with one byte value would read are hashed without reading memory.
  // `*materialized` is the bytes in real chunks (what hashing cost). False when there is no such allocation or its
  // bytes live in a file.
  bool memo_page_hashes(uint64_t base, std::vector<uint64_t>* out, uint64_t* materialized) const;
  // The bytes in real chunks of the allocation at `base` (0 when none): what a hash of it would read.
  uint64_t memo_materialized(uint64_t base) const;
  // Whether a memory-trace hook (the race detector, a trace) is installed in this process.
  static bool memo_trace_active();
  static constexpr uint64_t kMemoPage = 4096;

  // ---- exact parallel launches (VGPU_EXACT_THREADS; docs/exact-threads.md, src/core/memory_spec.cpp) ----
  // A launch whose blocks must give the bits of one host thread running them in order may still run them on several, on trial:
  // while the trial lasts every access of a block to device memory is noted in a shadow of the device's address range (one word
  // for four bytes: untouched, read by one block, read by several, written by one block), a block that would read what another
  // wrote, or write what another read or wrote, stops the trial before it makes that access, and the first write of a block to
  // a word keeps the bytes that were there. A trial that ends with no such access ran blocks that each saw the memory of
  // before the launch and their own stores only, on disjoint bytes: any order of them, the serial one too, leaves the same
  // bytes and the same counts. Any other trial is undone (the kept bytes go back) and the launch runs in order as it always did.
  //
  // What stops a trial is thrown as this, from the access that found it, and by every later access of the trial.
  struct SpecStop {};
  class Spec;   // the shadow and the undo log (src/core/memory_spec.cpp)
  //
  // The note is kept at two grains (src/core/memory_spec.cpp). A 4 KiB page that blocks only read is noted as a whole: one
  // state for the page (untouched, read by one block, read by several) and nothing per word. A page a block writes in is
  // noted by word from then on. A block that writes in a page it alone has read by page state takes every word of the page as
  // read by it, which is more than it read; a stop that such a page, or a page state, may have made by itself is "coarse": the
  // trial is undone like any other, and the caller may try again with the allocation noted by word from the start.
  struct SpecPlan {
    bool pages = true;   // false: every page is noted by word from its first touch
    std::vector<std::pair<uint64_t, uint64_t>> by_word;   // [first, end) address ranges noted by word from the first touch
  };
  // What the notes of a trial cost, for VGPU_EXACT_STATS and the tests (sums over the workers).
  struct SpecStats {
    uint64_t hooks = 0;                 // calls of the hooks
    uint64_t pages_read = 0;            // pages a block took as their first reader, by page state
    uint64_t pages_shared = 0;          // ... that a second block then read (several readers)
    uint64_t pages_by_word = 0;         // pages noted by word from their first touch
    uint64_t pages_coarse = 0;          // pages their only reader went on to write in (every word marked read by it)
    uint64_t page_looks = 0;            // reads that had to look at the shadow (no memory of the page, the run or the words)
    uint64_t words_read = 0;            // words looked at for a read in pages noted by word
    uint64_t words_read_first = 0;      // ... taken by compare-and-swap as their first reader
    uint64_t words_read_shared = 0;     // ... moved to several readers by compare-and-swap
    uint64_t words_written = 0;         // words looked at for a write
    uint64_t words_written_first = 0;   // ... taken by compare-and-swap (their bytes are kept)
    uint64_t keeps = 0;                 // pieces kept for undoing
    uint64_t runs_known = 0;            // accesses inside a run of words the worker remembered its block had noted
    uint64_t word_pages = 0;            // pages of words put in place
    void add(const SpecStats& o);
  };
  struct SpecOutcome {
    bool committed = false;
    const char* why = "";          // what stopped the trial ("" when it committed)
    uint64_t kept_bytes = 0;       // bytes kept for undoing
    uint64_t shadow_pages = 0;     // 4 KiB pages of device memory the blocks touched
    bool coarse = false;           // stopped, and a note coarser than the words may have made the stop
    std::vector<std::pair<uint64_t, uint64_t>> by_word;   // the allocations of the coarse stops: what to add to the next trial's SpecPlan
    SpecStats stats;
  };
  // Whether the device's memory can be shadowed at all: nothing mapped twice or outside the chunk tables (virtual-memory
  // reservations and handles, shared-file memory), no fault armed, no card behind it, no result cache or trace listening.
  bool spec_possible() const;
  // The launching thread, before the blocks: starts a trial for `workers` host threads. Nothing else may use the device until spec_end.
  // `plan` (null: every page may be noted as a whole) says what is noted by word from the start.
  void spec_begin(unsigned workers, const SpecPlan* plan = nullptr);
  // A host thread of the trial says which worker it is (0 .. workers-1), then which block it is about to run; spec_leave when it has no more.
  void spec_enter(unsigned worker);
  void spec_block(uint64_t block);
  void spec_leave();
  bool spec_active() const { return spec_ != nullptr; }
  bool spec_stopped() const;
  // Stops the trial for a reason of the caller's (a block failed, the kernel asked for something that depends on the thread).
  void spec_stop(const char* why);
  // The launching thread, after every worker left: keeps the trial's memory, or puts back what was there. The shadow is cleared.
  SpecOutcome spec_end();

 private:
  AccessFault* access_fault_ = nullptr;
  memo::EventSink* memo_sink_ = nullptr;
  // The trial in progress (null outside one: every hook below is this null test), and the shadow kept between trials.
  Spec* spec_ = nullptr;
  std::shared_ptr<Spec> spec_kept_;
  // The hooks: every method that reads or writes device bytes calls one first when a trial is on. They throw SpecStop.
  void spec_read(uint64_t addr, uint64_t len) const;
  void spec_write(uint64_t addr, uint64_t len) const;
  void spec_read_each(const uint64_t* addrs, size_t count, uint32_t size) const;
  void spec_write_each(const uint64_t* addrs, size_t count, uint32_t size) const;
  void spec_write_strided(uint64_t a0, int64_t stride, size_t count, uint32_t size) const;
  [[noreturn]] void spec_refuse(const char* why) const;
  void spec_read_in(Spec& s, void* worker, uint64_t addr, uint64_t len) const;
  void spec_write_in(Spec& s, void* worker, uint64_t addr, uint64_t len) const;
  void* spec_worker() const;
  // The bytes of ordinary allocations in [addr, addr + len), for the undo log: appends (address, bytes) pieces to the calling worker's log.
  void spec_keep(uint64_t addr, uint64_t len) const;
  size_t memo_host_map_count() const;
  MovableAtomic<CardGate*> card_gate_{nullptr};
  MovableAtomic<int32_t> card_resident_{0};
  mutable MovableAtomic<uint64_t> card_layout_gen_{0};   // card_layout_generation()
  MovableAtomic<uint64_t> card_blocker_gen_{0};   // card_blocker_generation()
  bool any_stuck() const {
    return access_fault_ && access_fault_->stuck_pending &&
           __atomic_load_n(access_fault_->stuck_pending, __ATOMIC_RELAXED);
  }
  // Chunks are a flat array of owning pointers rather than a map: a lookup is
  // then an index instead of a red-black tree walk, which is the difference
  // between one instruction and a cache-missing traversal on every scalar
  // access. Making them atomic also lets blocks run on several threads without
  // a lock on the fast path -- a chunk is created once and never moves, so a
  // reader either sees null (reads as zero) or the final pointer.
  struct Allocation {
    uint64_t size = 0;
    size_t chunk_count = 0;
    size_t chunk_capacity = 0;   // entries chunks has room for: a recycled allocation keeps its array
    std::unique_ptr<std::atomic<uint8_t*>[]> chunks;
    uint8_t* external = nullptr;
    size_t external_len = 0;
    std::atomic<uint32_t> card_valid{0};   // chunks whose card copy is valid (host-GPU mode)

    Allocation() = default;
    Allocation(Allocation&& o) noexcept
        : size(o.size), chunk_count(o.chunk_count), chunk_capacity(o.chunk_capacity), chunks(std::move(o.chunks)),
          external(o.external), external_len(o.external_len) {
      card_valid.store(o.card_valid.load(std::memory_order_relaxed), std::memory_order_relaxed);
      o.size = 0;
      o.chunk_count = 0;
      o.chunk_capacity = 0;
      o.external = nullptr;
    }
    Allocation& operator=(Allocation&& o) noexcept {
      if (this != &o) {
        release();
        size = o.size;
        chunk_count = o.chunk_count;
        chunk_capacity = o.chunk_capacity;
        chunks = std::move(o.chunks);
        external = o.external;
        external_len = o.external_len;
        card_valid.store(o.card_valid.load(std::memory_order_relaxed), std::memory_order_relaxed);
        o.size = 0;
        o.chunk_count = 0;
        o.chunk_capacity = 0;
        o.external = nullptr;
      }
      return *this;
    }
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    ~Allocation() { release(); }

    // Gives the chunks back and leaves an empty allocation that still owns its (small) array, ready
    // for set_up().
    void recycle() {
      release();
      if (chunks && chunk_capacity <= kRecycledChunkEntries && !external) {
        for (size_t i = 0; i < chunk_count; ++i) chunks[i].store(nullptr, std::memory_order_relaxed);
      } else {
        chunks.reset();
        chunk_capacity = 0;
      }
      size = 0;
      chunk_count = 0;
      external = nullptr;
      external_len = 0;
    }
    // A fresh allocation of `bytes`: every chunk untouched.
    void set_up(uint64_t bytes) {
      size = bytes;
      card_valid.store(0, std::memory_order_relaxed);
      chunk_count = static_cast<size_t>((bytes + kChunkSize - 1) / kChunkSize);
      if (!chunks || chunk_capacity < chunk_count) {
        chunks = std::make_unique<std::atomic<uint8_t*>[]>(chunk_count);
        chunk_capacity = chunk_count;
      }
    }

   private:
    static constexpr size_t kRecycledChunkEntries = 16;
    void release() {
      if (!chunks) return;
      if (external) {
        ::munmap(external, external_len);
        external = nullptr;
        return;
      }
      for (size_t i = 0; i < chunk_count; ++i) {
        uint8_t* c = chunks[i].load(std::memory_order_relaxed);
        if (is_uniform(c)) continue;
        // What may be non-zero in this chunk: all of it, or for the last only the part below the
        // allocation's end, because every write is bounds-checked against the size, and the one
        // write that goes past it, a chunk made from a uniform chunk of one byte, is of a whole
        // chunk, which only a whole chunk of the allocation can be (fill makes uniform chunks of
        // whole chunks only).
        const uint64_t dirty = i + 1 < chunk_count ? kChunkSize : size - i * kChunkSize;
        backing::release(c, dirty);
      }
    }

   public:
  };
  struct FreedRecord {
    uint64_t size = 0;
    uint64_t seq = 0;  // eviction order
  };

  // A uniform chunk is a tagged value in the chunk table: the byte, shifted up,
  // with the low bit set. Real chunks come from new[] or mmap and are always
  // aligned, so their low bit is clear and the two can never be confused.
  static bool is_uniform(const uint8_t* c) { return (reinterpret_cast<uintptr_t>(c) & 1) != 0; }
  static uint8_t uniform_byte(const uint8_t* c) {
    return static_cast<uint8_t>(reinterpret_cast<uintptr_t>(c) >> 1);
  }
  static uint8_t* uniform_chunk(uint8_t b) {
    return reinterpret_cast<uint8_t*>((static_cast<uintptr_t>(b) << 1) | 1);
  }

  // Makes chunk `chunk_idx` real -- from nothing, or from a uniform chunk's byte --
  // and returns the chunk that won the race; safe to call from several block
  // threads at once.
  static uint8_t* materialize(Allocation& a, uint64_t chunk_idx);
  const Allocation* run_allocation(uint64_t addr, uint64_t len, uint32_t unit, uint64_t* base, uint8_t* hint = nullptr) const;
  // rmw_scalar's parts. The slot holds where the access is; a chunk that is real stays the same pointer.
  struct RmwSlot {
    Allocation* a;
    uint64_t chunk_idx;
    uint64_t coff;      // offset in the chunk
    uint8_t* chunk;     // as read by rmw_locate: null, a uniform tag, or the bytes
  };
  bool rmw_locate(uint64_t addr, uint32_t size, RmwSlot* s) const;
  // atomic_rmw's swap loop on a located slot.
  void atomic_rmw_slot(RmwSlot& s, uint32_t size, RmwFn compute, void* ctx, uint64_t* old_out, bool always_store);
  uint64_t rmw_load(const RmwSlot& s, uint32_t size) const;
  void rmw_store(RmwSlot& s, uint32_t size, uint64_t value);
  // Whether a fault is armed that load_scalar or store_scalar would apply.
  bool access_faults_armed() const {
    const auto armed = [](const uint64_t* pending) { return pending && __atomic_load_n(pending, __ATOMIC_RELAXED); };
    return access_fault_ && (armed(access_fault_->stuck_pending) || armed(access_fault_->load_pending) ||
                             armed(access_fault_->store_pending));
  }

  // Maps addr to (allocation base, allocation); throws with diagnostics.
  // `writing` picks the diagnostic for a read-only mapping.
  // `page_slack` lets a read run on into the rest of the allocation's last
  // page (set_page_size).
  const Allocation& resolve(uint64_t addr, uint64_t len, const char* op, uint64_t* base_out,
                            bool writing = false, bool page_slack = false, const MemoryManager* accessor = nullptr) const;
  // resolve() for a kernel's scalar access, where the lookup is nearly all the
  // access costs. A thread remembers the last few ordinary allocations it
  // resolved, with the table lock's epoch (vgpu/brlock.hpp) it found them
  // under; while no allocation, free or mapping has changed the table, an
  // access wholly inside one of them needs no lock and no map walk. Everything
  // else -- a miss, a range that runs off the end, a mapped or freed address --
  // takes resolve(), so every diagnostic is the one resolve() makes.
  // The ordinary allocation holding [addr, addr + len), from the memory of
  // recent lookups or the table; null if there is none or the memory is off.
  // `card_ok` (the scalar path while a card gate is in play): an allocation with a valid card copy is answered too (from the table, never remembered), and the caller
  // asks the gate for it; without it such an allocation is a miss, which takes resolve().
  const Allocation* find_ordinary(uint64_t addr, uint64_t len, uint64_t* base_out, uint8_t* hint = nullptr, bool card_ok = false) const;
  uint8_t* hot_location(uint64_t addr, uint32_t size) const;
  // True when no address in [base, base + size) can be in a host mapping, by the one range test that covers them all: the span is
  // wholly in the device windows and no host buffer has ever been mapped inside one. (False says nothing: ask each address.)
  VGPU_MEMORY_UNIT_INLINE bool host_map_free_span(uint64_t base, uint64_t size) const {
    return !host_maps_ || (is_device_va(base) && is_device_va(base + size - 1) &&
                           !host_maps_->in_device_window.load(std::memory_order_relaxed));
  }
  // What a lookup found: the allocation (null for none) and its base, returned in registers so the callers keep no address-taken local.
  struct Found {
    const Allocation* a;
    uint64_t base;
  };
  // `memory` is the calling thread's lookup memory (found by the caller, which has just looked in it).
  Found find_ordinary_miss(uint64_t addr, uint64_t len, void* memory, bool card_ok = false) const;
  bool batch_ok(const uint64_t* addrs, size_t count, uint32_t size, bool store, const Allocation** alloc,
                uint64_t* base, uint8_t* hint = nullptr) const;
  // The part of batch_ok that is about armed faults, for a load or for a store, and the part that is about the addresses.
  bool batch_faults_clear(bool store) const;
  bool batch_addresses_ok(const uint64_t* addrs, size_t count, uint32_t size, const Allocation** alloc, uint64_t* base, uint8_t* hint = nullptr) const;
  void load_batch_in(const Allocation& a, uint64_t base, const uint64_t* addrs, size_t count, uint32_t size, uint64_t* out) const;
  void store_batch_in(Allocation& a, uint64_t base, const uint64_t* addrs, size_t count, uint32_t size, const uint64_t* vals,
                      size_t* failed_at);
  const Allocation& resolve_scalar(uint64_t addr, uint64_t len, const char* op, uint64_t* base_out,
                                   bool writing, bool page_slack) const;
  const Allocation& resolve_bulk(uint64_t addr, uint64_t len, const char* op, uint64_t* base_out, bool writing) const;
  // Adds a kernel's access of [addr, addr + len) to the peer counts when it lies in another device's window (take_peer_access).
  void note_peer_access(uint64_t addr, uint64_t len, bool writing) const;
  static inline constinit thread_local PeerAtomic peer_atomic_ = PeerAtomic::None;
  // The mapped-memory half of resolve: a hit returns the handle's allocation,
  // a miss returns null so the caller can carry on with its own diagnostics.
  // `accessor` is the device manager whose kernel reached this one's window (null: this device itself, or a host-side call): a
  // mapping with per-device access (Mapping::restricted) is checked against it.
  const Allocation* resolve_mapped(uint64_t addr, uint64_t len, const char* op, uint64_t* base_out,
                                   bool writing, const MemoryManager* accessor = nullptr) const;
  // Copies `len` bytes at offset `off` in allocation `a` out to `d`.
  void read_chunks(const Allocation& a, uint64_t off, uint8_t* d, uint64_t len) const;
  // How many leading bytes of [addr, addr + len) lie in the one cuMemMap mapping that holds `addr`, when the range runs on past it into a
  // mapping that starts where this one ends; 0 when the range needs no splitting (not in a mapping, ends inside it, or runs into a gap). Each mapping is an allocation of its own, so a bulk read, write
  // or fill over several back-to-back mappings of one reserved range (PyTorch's expandable segments, vLLM's sleep mode) is made a piece
  // at a time (#686); a range that runs into a gap is an overrun of the mapping before it, as it was.
  uint64_t mapped_run(uint64_t addr, uint64_t len) const;
  Allocation& resolve_mut(uint64_t addr, uint64_t len, const char* op, uint64_t* base_out);

  static bool lookup_cache_default();
  bool lookup_cache_ = lookup_cache_default();
  // Turbo: whether the memory of recent lookups also remembers whole-handle cuMemMap mappings (find_ordinary_miss; docs/ergo-ptx.md).
  static bool mapped_lookups_default();
  bool mapped_lookups_ = mapped_lookups_default();
  uint64_t capacity_;
  uint64_t va_base_;
  uint64_t used_ = 0;
  uint64_t next_va_;
  uint64_t page_ = 0;   // set_page_size
  uint64_t alloc_align_ = kAllocAlign;   // set_alloc_alignment
  void notify_usage() const {
    card_layout_gen_.fetch_add(1, std::memory_order_release);   // (round 15: an allocation or a handle came or went)
    if (usage_observer_) usage_observer_(used_);
  }

  std::function<void(uint64_t)> usage_observer_;

  // ---- virtual memory management state ----
  // A reservation is address space and nothing else. A handle is memory and no
  // address: its chunks are an Allocation like any other, which is what lets a
  // mapped range use the same read, write and fault paths. A mapping joins the
  // two, and carries the access a device was granted.
  struct Reservation {
    uint64_t size = 0;
  };
  struct Handle {
    uint64_t size = 0;
    uint32_t refs = 1;      // cuMemCreate's own reference, plus every retain
    uint32_t mapped = 0;    // mappings pointing at it
    int types = 0;          // the handle types it can be exported as
    bool compressible = false;   // created with generic compression
    int fd = -1;            // the anonymous file holding it once exported or imported (owned)
    Allocation mem;
    Handle() = default;
    Handle(Handle&& o) noexcept
        : size(o.size), refs(o.refs), mapped(o.mapped), types(o.types), compressible(o.compressible), fd(o.fd),
          mem(std::move(o.mem)) {
      o.fd = -1;
    }
    ~Handle() {
      if (fd >= 0) ::close(fd);
    }
  };
  struct Mapping {
    uint64_t size = 0;
    uint64_t offset = 0;    // into the handle
    uint64_t handle = 0;
    bool readable = false;  // until cuMemSetAccess, a mapping is unusable
    bool writable = false;
    // Per-device access (cuMemSetAccess names a device per descriptor): bit d of each mask is device d. `readable` / `writable` stay
    // "some device may", which is all a mapping that every device was treated alike on needs. `restricted` is true only while the
    // masks are not uniform (some devices granted and others not, or read for some and read-write for others): the one branch the
    // mapped-memory path pays, and only for an access from another device.
    uint32_t read_mask = 0;
    uint32_t write_mask = 0;
    bool restricted = false;
    uint64_t id = 0;        // VmmInfo::mapping_id
  };
  std::map<uint64_t, Reservation> reserved_;   // by address
  std::map<uint64_t, Mapping> maps_;           // by address
  std::map<uint64_t, Handle> handles_;         // by handle id
  uint64_t next_handle_ = 1;
  // Drops a handle when its last reference and last mapping are gone.
  void collect_handle(uint64_t handle);
  void card_release_mappings(uint64_t va, uint64_t size, bool pull);

  // An allocation moved into a file for another process to map, or a mapping of
  // one this process did not export. Both are host mappings as far as reads and
  // writes are concerned; this is what free and close need to undo them.
  struct SharedRegion {
    uint64_t va = 0;
    uint64_t size = 0;
    void* host = nullptr;    // the MAP_SHARED mapping
    std::string path;
    bool owner = false;      // this process exported it, so it unlinks the file
  };
  std::map<uint64_t, SharedRegion> shared_;
  // Unmaps a shared region and forgets it; unlinks the file if we own it.
  void drop_shared(std::map<uint64_t, SharedRegion>::iterator it);

  // Managed buffers: real host memory the device can also address. Rare and
  // written only at allocation, so a flag keeps the read path free for the
  // programs that never use it.
  struct HostMap {
    uint64_t base = 0;
    uint64_t len = 0;
    uint8_t* host = nullptr;
    bool read_only = false;
  };
  // Behind a pointer, and not for indirection's sake: a mutex and an atomic as
  // direct members make MemoryManager non-movable, and it is moved (a test
  // returns one by value). The pointer is also the fast-path check -- null
  // means no managed memory, which is almost every program.
  struct HostMaps {
    std::vector<HostMap> maps;
    // Recently unmapped buffers, so a kernel that touches one after it was
    // freed is told it is a use-after-free rather than "not a device pointer".
    // Bounded like the device-memory quarantine; a new mapping over the same
    // range retires the record, because the allocator reuses host addresses.
    std::vector<HostMap> retired;
    std::mutex mu;
    // The lowest and highest address ever mapped. Pinned buffers make host
    // maps common rather than rare, and without these every scalar access a
    // kernel makes to ordinary device memory would take the lock above to
    // learn it is not in a host map. Device windows sit far above the host
    // heap, so a relaxed range check sends those straight to the chunk table.
    // Only ever widened, so a stale read is conservative, never wrong.
    std::atomic<uint64_t> lo{UINT64_MAX};
    std::atomic<uint64_t> hi{0};
    // Which version of `maps` this is. A kernel's scalar access to mapped host memory used to take `mu` and scan
    // `maps` every time (a 1M-element vector add over three mapped buffers ran 1.7x slower than over engine memory
    // on one thread and 3.9x slower on three; PantheonZE's docs/exec-address-model.md has the table); lookup_host() now
    // keeps each thread's last few hits and trusts them while this has not moved. Every change to `maps` takes a
    // value no HostMaps has had before (process-wide counter), so an entry cached for a destroyed manager whose
    // HostMaps lived at the same address can never be taken for a current one.
    std::atomic<uint64_t> gen;
    std::atomic<uint64_t> unmaps{0};
    HostMaps();
    // The range alone is not enough: a PIE program's heap (0x55...) and the
    // mmap area (0x7f...) sit either side of the device windows, so a pinned
    // buffer in each -- PyTorch and CUTLASS's tests both make them -- spans
    // every device address, and each scalar access a kernel made took the
    // lock (a third of a CUTLASS blockwise GEMM's time, most of it waiting).
    // A host buffer inside a device window would need ~95 TiB of mappings
    // below the mmap base first; if one is ever mapped there, this is set and
    // device addresses go through the range check again.
    std::atomic<bool> in_device_window{false};
    // Set whenever an access resolves into a mapping (see memo_host_touched).
    std::atomic<bool> touched{false};
    // Whether any address from `first` to `last` (inclusive, first <= last) may_contain would not rule out: a range wholly in
    // the device windows (one interval) is ruled out as one address is.
    VGPU_MEMORY_UNIT_INLINE bool may_overlap(uint64_t first, uint64_t last) const {
      if (is_device_va(first) && is_device_va(last) && !in_device_window.load(std::memory_order_relaxed)) return false;
      return first < hi.load(std::memory_order_relaxed) && last >= lo.load(std::memory_order_relaxed);
    }
    VGPU_MEMORY_UNIT_INLINE bool may_contain(uint64_t addr) const {
      if (is_device_va(addr) && !in_device_window.load(std::memory_order_relaxed)) return false;
      return addr >= lo.load(std::memory_order_relaxed) &&
             addr < hi.load(std::memory_order_relaxed);
    }
  };
  static constexpr size_t kRetiredHostMaps = 256;
  // Made with the manager rather than on the first mapping: a kernel's worker
  // thread reads this pointer while the program maps a buffer (hipHostMalloc
  // while a launch runs), so it must never change after construction.
  std::unique_ptr<HostMaps> host_maps_ = std::make_unique<HostMaps>();
  // set_peer: the peer whose window an access may resolve in, one slot per device window (null: none), how many times each was
  // enabled, and the links from and to this device. Made with the manager, as host_maps_ is: a kernel's thread reads it while the
  // program enables a peer.
  struct Peers {
    std::mutex mu;
    std::atomic<const MemoryManager*> by_window[kDeviceVaWindows] = {};
    unsigned enabled[kDeviceVaWindows] = {};
    // link_vmm_owner: the device whose cuMemSetAccess granted this one access to a mapping, per window. Looked at only for mapped memory
    // (the grant itself makes it reachable, without cuCtxEnablePeerAccess), and never for the owner's ordinary allocations.
    std::atomic<const MemoryManager*> vmm_owner[kDeviceVaWindows] = {};
    std::atomic<int> links{0};
    // Kernel accesses through a peer pointer, in bytes per window of the owner (take_peer_access); `dirty` says there is something to take.
    std::atomic<uint64_t> read_bytes[kDeviceVaWindows] = {};
    std::atomic<uint64_t> written_bytes[kDeviceVaWindows] = {};
    std::atomic<bool> dirty{false};
  };
  std::unique_ptr<Peers> peers_ = std::make_unique<Peers>();
  const HostMap* find_host_map_locked(uint64_t addr, uint64_t len) const;
  // The mapping that holds [addr, addr + len), without taking the lock when this thread has just used it (a
  // small per-thread cache validated by HostMaps::gen). False where nothing is mapped over the whole range.
  struct HostHit {
    uint8_t* host;
    uint64_t base, len;
    bool read_only;
  };
  bool lookup_host(uint64_t addr, uint64_t len, HostHit* out) const;
  bool lookup_host_core(uint64_t addr, uint64_t len, HostHit* out) const;
  bool host_batch_hit(const uint64_t* addrs, size_t count, uint32_t size, bool store, HostHit* h) const;
  bool host_run_hit(uint64_t addr, uint64_t len, uint32_t unit, bool store, HostHit* h) const;
  static uint64_t fresh_generation();
 public:
  // The cache is on unless VGPU_HOSTMAP_CACHE=0. This switches it for the whole process (a benchmark compares the
  // two; nothing else needs to).
  static void set_host_lookup_cache(bool on);
 private:
  // Host memory mapped over the whole of [addr, addr + len), perhaps as
  // several mappings placed end to end: the pieces, in order, as (host
  // address, offset into the range, length). False where any byte is not.
  struct HostPiece {
    uint8_t* host;
    uint64_t offset, len;
  };
  bool host_pieces(uint64_t addr, uint64_t len, std::vector<HostPiece>* pieces, bool for_write = false) const;
  // Where a kernel's scalar access lands: bytes in a chunk, memory nothing has
  // written (a load reads zero and must not copy), a uniform chunk (a load reads
  // its byte; a store of that same byte changes nothing), or a managed host
  // mapping. `store` is the value being stored, or null for a load.
  enum class ScalarAt { Chunk, Untouched, Uniform, Unchanged, HostMap };
  ScalarAt scalar_location(uint64_t addr, uint32_t size, const uint64_t* store,
                           const uint8_t** where) const;
  // Guards the tables below (and the mapping tables above) against a host
  // thread allocating, freeing or mapping while kernels on other threads
  // look addresses up in them (vgpu/brlock.hpp). Behind a pointer so the
  // manager stays movable.
  std::unique_ptr<BigReaderLock> table_lock_ = std::make_unique<BigReaderLock>();
  std::map<uint64_t, Allocation> live_;        // base -> allocation
  // base -> record, bounded to kQuarantineEntries (oldest evicted first).
  std::map<uint64_t, FreedRecord> freed_;
  // The frees, oldest first, as their entries in freed_ (a node of a map keeps its place): the
  // quarantine's eviction order. The entry at the front has sequence number freed_front_seq_, the
  // next one that of the entry after it, and so on.
  std::deque<std::map<uint64_t, FreedRecord>::iterator> freed_order_;
  uint64_t freed_front_seq_ = 0;
  // A node of live_ and one of freed_ kept from the last free and eviction, for the next allocation
  // and free to put back without asking the heap (used under the table's writer lock only).
  std::map<uint64_t, Allocation>::node_type spare_live_;
  std::map<uint64_t, FreedRecord>::node_type spare_freed_;
  void remember_freed(uint64_t ptr, uint64_t size);
  // Highest VA ever handed out, so a pointer inside the retired range can be
  // called out as stale even after it leaves the quarantine.
  uint64_t high_water_va_;

  // The device heap (heap_alloc): the bytes handed out and each block's size.
  // Its own lock, taken before the table lock and never inside it; behind a
  // pointer so the manager stays movable.
  struct DeviceHeap {
    std::mutex mu;
    uint64_t used = 0;
    std::map<uint64_t, uint64_t> blocks;   // base -> bytes asked for
    std::map<std::string, uint64_t> strings;   // intern_string's
  };
  std::unique_ptr<DeviceHeap> heap_ = std::make_unique<DeviceHeap>();
};

}  // namespace vgpu
