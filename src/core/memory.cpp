asm(".pushsection .text,\"ax\",@progbits\n.p2align 12\n.popsection");
// (The line above puts this unit's code on a 4096-byte boundary: where it starts modulo a page no longer depends on the units linked ahead of it. docs/perf-design/rounds/08-rounds-sp11-sp15.md, Round sp14, combined.)
#define VGPU_MEMORY_UNIT 1
#include "vgpu/memory.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "vgpu/error.hpp"
#include "vgpu/host_gpu_r36_frameworks.hpp"   // (round 36 part C7, patch 0192)

namespace vgpu::simd::turbo { bool cpu_turbo_enabled(); }   // turbo/files/include/vgpu/simd/turbo.hpp: the one gate (VGPU_ENTERPRISE_MODE=turbo)

namespace vgpu {
namespace {

// A kernel's scalar access, as an atomic on the backing bytes. The chunk is an
// unsigned-char array, which C++20 lets hold objects of other trivial types.
template <typename T>
uint64_t relaxed_load(const uint8_t* p) {
  return std::atomic_ref<T>(*reinterpret_cast<T*>(const_cast<uint8_t*>(p)))
      .load(std::memory_order_relaxed);
}
template <typename T>
void relaxed_store(uint8_t* p, uint64_t v) {
  std::atomic_ref<T>(*reinterpret_cast<T*>(p)).store(static_cast<T>(v), std::memory_order_relaxed);
}

// A scalar in place, as an atomic of its own width -- or byte by byte when the
// chunk's storage is not aligned for that width, so no path copies the bytes a
// concurrent store is writing. The aligned access is the whole of the hot path
// and is inlined; the byte-by-byte one is a cold call of its own.
[[gnu::cold, gnu::noinline]] uint64_t load_unaligned(const uint8_t* p, uint32_t size) {
  uint64_t v = 0;
  for (uint32_t i = 0; i < size; ++i) v |= relaxed_load<uint8_t>(p + i) << (8 * i);
  return v;
}
[[gnu::cold, gnu::noinline]] void store_unaligned(uint8_t* p, uint32_t size, uint64_t v) {
  for (uint32_t i = 0; i < size; ++i) relaxed_store<uint8_t>(p + i, (v >> (8 * i)) & 0xff);
}
[[gnu::always_inline]] inline uint64_t load_at(const uint8_t* p, uint32_t size) {
  // `size` is 1, 2, 4 or 8 in every caller: a mask, not a division.
  if (__builtin_expect((reinterpret_cast<uintptr_t>(p) & (size - 1)) == 0, 1)) {
    switch (size) {
      case 1: return relaxed_load<uint8_t>(p);
      case 2: return relaxed_load<uint16_t>(p);
      case 4: return relaxed_load<uint32_t>(p);
      default: return relaxed_load<uint64_t>(p);
    }
  }
  return load_unaligned(p, size);
}
[[gnu::always_inline]] inline void store_at(uint8_t* p, uint32_t size, uint64_t v) {
  if (__builtin_expect((reinterpret_cast<uintptr_t>(p) & (size - 1)) == 0, 1)) {
    switch (size) {
      case 1: relaxed_store<uint8_t>(p, v); return;
      case 2: relaxed_store<uint16_t>(p, v); return;
      case 4: relaxed_store<uint32_t>(p, v); return;
      default: relaxed_store<uint64_t>(p, v); return;
    }
  }
  store_unaligned(p, size, v);
}

// Sixteen aligned bytes in place, as one access (MemoryManager::load_quad).
// x86-64 with AVX moves them in one SSE instruction, which Intel and AMD
// guarantee is atomic when aligned; without it, or elsewhere, each side takes
// one of a set of locks striped by address.
bool quad_is_one_instruction() {
#if defined(__x86_64__)
  static const bool avx = __builtin_cpu_supports("avx");
  return avx;
#else
  return false;
#endif
}
std::mutex& quad_lock(const uint8_t* p) {
  static std::array<std::mutex, 64> locks;
  return locks[(reinterpret_cast<uintptr_t>(p) >> 4) % locks.size()];
}
void load16(const uint8_t* p, uint64_t out[2]) {
#if defined(__x86_64__)
  if (quad_is_one_instruction() && reinterpret_cast<uintptr_t>(p) % 16 == 0) {
    __m128i v;
    asm volatile("movdqa %1, %0" : "=x"(v) : "m"(*reinterpret_cast<const __m128i*>(p)));
    std::memcpy(out, &v, 16);
    return;
  }
#endif
  std::lock_guard<std::mutex> lock(quad_lock(p));
  out[0] = load_at(p, 8), out[1] = load_at(p + 8, 8);
}
void store16(uint8_t* p, const uint64_t in[2]) {
#if defined(__x86_64__)
  if (quad_is_one_instruction() && reinterpret_cast<uintptr_t>(p) % 16 == 0) {
    __m128i v;
    std::memcpy(&v, in, 16);
    asm volatile("movdqa %1, %0" : "=m"(*reinterpret_cast<__m128i*>(p)) : "x"(v));
    return;
  }
#endif
  std::lock_guard<std::mutex> lock(quad_lock(p));
  store_at(p, 8, in[0]), store_at(p + 8, 8, in[1]);
}

// A `size`-byte scalar whose every byte is `b`, and whether `v` is one.
uint64_t repeated(uint8_t b, uint32_t size) {
  const uint64_t all = 0x0101010101010101ull * b;
  return size == 8 ? all : all & ((uint64_t{1} << (8 * size)) - 1);
}
bool all_bytes(const uint8_t* p, uint64_t n, uint8_t b) {
  for (uint64_t i = 0; i < n; ++i)
    if (p[i] != b) return false;
  return true;
}

// Formats an address as 0x-prefixed hex for diagnostics.
struct Hex {
  uint64_t v;
};
std::ostream& operator<<(std::ostream& os, Hex h) {
  auto f = os.flags();
  os << "0x" << std::hex << h.v;
  os.flags(f);
  return os;
}

}  // namespace

static std::atomic<MemTraceHook> g_mem_trace{nullptr};
void set_mem_trace(MemTraceHook hook) { g_mem_trace.store(hook, std::memory_order_relaxed); }
#define VGPU_MEM_TRACE(op, a, b) \
  do { if (MemTraceHook h_ = g_mem_trace.load(std::memory_order_relaxed)) h_(op, a, b); } while (0)

uint64_t MemoryManager::alloc(uint64_t size, uint64_t request) {
  if (spec_) [[unlikely]] spec_refuse("an allocation during the launch");
  // A new entry in the table makes no answer a thread remembered wrong, so readers' memories stay.
  ExclusiveGuard table_guard(table_lock_.get(), /*quiet=*/true);
  if (size == 0) throw Error::make(Err::InvalidValue, "cudaMalloc-style allocation of 0 bytes is invalid");
  if (used_ + size > capacity_ || used_ + size < used_)
    throw Error::make(Err::OutOfMemory, "device out of memory: requested ", size, " bytes, ", used_,
                      " of ", capacity_, " bytes already in use");
  const uint64_t align = std::max({alloc_align_, page_, request});
  uint64_t base = (next_va_ + align - 1) / align * align;
  uint64_t padded = (size + align - 1) / align * align;
  next_va_ = base + padded;
  high_water_va_ = next_va_;
  used_ += size;
  // The node of the last freed allocation, with its array of chunk slots, when there is one.
  auto node = std::move(spare_live_);
  if (node.empty()) {
    Allocation a;
    a.set_up(size);
    live_.emplace_hint(live_.end(), base, std::move(a));
  } else {
    node.key() = base;
    node.mapped().set_up(size);
    live_.insert(live_.end(), std::move(node));   // the newest address is the highest
  }
  notify_usage();
  VGPU_MEM_TRACE('A', base, size);
  if (memo_sink_) memo_sink_->on_alloc(base, size);
  return base;
}

void MemoryManager::remember_freed(uint64_t ptr, uint64_t size) {
  const FreedRecord record{size, freed_front_seq_ + freed_order_.size()};
  // Frees mostly come in the order of allocation, which is the order of address: the end is the place.
  auto at = freed_.empty() || ptr > freed_.rbegin()->first ? freed_.end() : freed_.lower_bound(ptr);
  std::map<uint64_t, FreedRecord>::iterator entry;
  if (at != freed_.end() && at->first == ptr) {
    at->second = record;
    entry = at;
  } else if (!spare_freed_.empty()) {
    spare_freed_.key() = ptr;
    spare_freed_.mapped() = record;
    entry = freed_.insert(at, std::move(spare_freed_));
  } else {
    entry = freed_.emplace_hint(at, ptr, record);
  }
  freed_order_.push_back(entry);
  // Evict the oldest entries once the bound is reached; the node of the last goes to the next free.
  while (freed_order_.size() > kQuarantineEntries) {
    const auto stale = freed_order_.front();
    // Only drop it if this record is the one that entry refers to.
    if (stale->second.seq == freed_front_seq_) spare_freed_ = freed_.extract(stale);
    freed_order_.pop_front();
    ++freed_front_seq_;
  }
}

void MemoryManager::free(uint64_t ptr) {
  if (spec_) [[unlikely]] spec_refuse("a free during the launch");
  if (memo_sink_) memo_sink_->on_free(ptr);
  // The gate is told of every free, not only while some allocation holds a card copy: it tracks allocations that have none (a launch the size rule
  // refused still registers them), and an entry that outlives its allocation points into a freed record and reads freed memory.
  if (CardGate* gate = card_gate_.load(std::memory_order_acquire)) gate->before_free(ptr);
  // Quiet: a free says which allocation it takes (note_free) and leaves every other answer a thread
  // remembered as it was.
  ExclusiveGuard table_guard(table_lock_.get(), /*quiet=*/true);
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  // An allocation that was exported for another process lives in a file now,
  // not in chunks. Freeing it takes the mapping and the file with it, which is
  // what the exporting process owns.
  if (const auto sh = shared_.find(ptr); sh != shared_.end() && sh->second.owner) {
    used_ -= sh->second.size;
    remember_freed(ptr, sh->second.size);
    table_lock_->note_free(ptr);
    drop_shared(sh);
    notify_usage();
    return;
  }
  auto it = live_.find(ptr);
  if (it != live_.end()) {
    VGPU_MEM_TRACE('F', ptr, it->second.size);
    used_ -= it->second.size;
    // Quarantine the freed range so use-after-free stays diagnosable, evicting
    // the oldest entry once the bound is reached.
    remember_freed(ptr, it->second.size);
    table_lock_->note_free(ptr);
    auto node = live_.extract(it);
    node.mapped().recycle();
    spare_live_ = std::move(node);
    notify_usage();
    return;
  }
  if (freed_.count(ptr))
    throw Error::make(Err::DoubleFree, "double free of device pointer ", Hex{ptr}, " (allocation of ",
                      freed_.at(ptr).size, " bytes was already freed)");
  // Interior pointer into a live allocation?
  auto up = live_.upper_bound(ptr);
  if (up != live_.begin()) {
    auto prev = std::prev(up);
    if (ptr < prev->first + prev->second.size)
      throw Error::make(Err::InvalidFree, "free of interior device pointer ", Hex{ptr},
                        ": allocation starts at ", Hex{prev->first}, " (", prev->second.size,
                        " bytes); pass the base pointer");
  }
  if (ptr >= va_base_ && ptr < high_water_va_)
    throw Error::make(Err::InvalidPointer, "free of device pointer ", Hex{ptr},
                      " that is not a live allocation; it is inside the retired address range, so "
                      "it was most likely freed earlier (beyond the ", kQuarantineEntries,
                      "-entry double-free quarantine)");
  throw Error::make(Err::InvalidPointer, "free of unknown device pointer ", Hex{ptr},
                    " (never returned by an allocation)");
}

uint64_t MemoryManager::heap_alloc(uint64_t size, uint64_t limit) {
  if (spec_) [[unlikely]] spec_refuse("a device allocation during the launch");
  std::lock_guard<std::mutex> guard(heap_->mu);
  // Out of heap is a null pointer, not a failure, as on the device: each
  // thread's malloc stands alone, and the program is expected to check it.
  // Compared without the sum, which a huge request would wrap.
  if (size == 0 || heap_->used > limit || size > limit - heap_->used) return 0;
  uint64_t p = 0;
  try {
    p = alloc(size);
  } catch (const Error&) {
    return 0;   // the device's memory is full before the heap is
  }
  heap_->used += size;
  heap_->blocks.emplace(p, size);
  return p;
}

bool MemoryManager::heap_free(uint64_t ptr) {
  if (spec_) [[unlikely]] spec_refuse("a device free during the launch");
  std::lock_guard<std::mutex> guard(heap_->mu);
  const auto it = heap_->blocks.find(ptr);
  if (it == heap_->blocks.end()) return false;
  heap_->used -= it->second;
  heap_->blocks.erase(it);
  free(ptr);
  return true;
}

uint64_t MemoryManager::heap_used() const {
  std::lock_guard<std::mutex> guard(heap_->mu);
  return heap_->used;
}

uint64_t MemoryManager::intern_string(const std::string& text) {
  if (spec_) [[unlikely]] spec_refuse("a string made during the launch");
  std::lock_guard<std::mutex> guard(heap_->mu);
  const auto it = heap_->strings.find(text);
  if (it != heap_->strings.end()) return it->second;
  const uint64_t va = alloc(text.size() + 1);
  write(va, text.c_str(), text.size() + 1);
  heap_->strings[text] = va;
  return va;
}

bool MemoryManager::heap_contains(uint64_t addr) const {
  std::lock_guard<std::mutex> guard(heap_->mu);
  auto it = heap_->blocks.upper_bound(addr);
  if (it == heap_->blocks.begin()) return false;
  --it;
  return addr - it->first < it->second;
}

const MemoryManager::Allocation* MemoryManager::resolve_mapped(uint64_t addr, uint64_t len,
                                                               const char* op, uint64_t* base_out,
                                                               bool writing, const MemoryManager* accessor) const {
  if (maps_.empty() && reserved_.empty()) return nullptr;
  auto mu = maps_.upper_bound(addr);
  if (mu != maps_.begin()) {
    auto prev = std::prev(mu);
    const uint64_t va = prev->first;
    const Mapping& m = prev->second;
    if (addr - va < m.size) {
      const uint64_t remaining = va + m.size - addr;
      if (len > remaining)
        throw Error::make(Err::OutOfBounds, op, " of ", len, " bytes at ", Hex{addr},
                          " runs past the end of the ", m.size, "-byte mapping at ", Hex{va},
                          " (mapped address space ends at ", Hex{va + m.size - 1}, ")");
      // Mapped is not yet usable: CUDA grants access separately, and a device
      // faults on memory it was never given access to.
      if (!m.readable && !m.writable)
        throw Error::make(Err::InvalidPointer, op, " at ", Hex{addr},
                          " is mapped but no device has been given access to it "
                          "(cuMemSetAccess)");
      if (writing && !m.writable)
        throw Error::make(Err::InvalidPointer, op, " at ", Hex{addr},
                          " is through a read-only mapping (cuMemSetAccess granted read access "
                          "only)");
      // Per-device access: only another device's kernel is held to it (the owner's own and host-side accesses stay as the flags above say).
      if (__builtin_expect(m.restricted, 0) && accessor && accessor != this) {
        const unsigned dev = static_cast<unsigned>((accessor->va_base_ - kDeviceVaBase) / kDeviceVaStride);
        if (!((m.read_mask >> dev) & 1))
          throw Error::make(Err::InvalidPointer, op, " at ", Hex{addr}, " is mapped but device ", dev,
                            " has not been given access to it (cuMemSetAccess)");
        if (writing && !((m.write_mask >> dev) & 1))
          throw Error::make(Err::InvalidPointer, op, " at ", Hex{addr}, " is through a mapping device ", dev,
                            " may only read (cuMemSetAccess granted it read access only)");
      }
      const auto h = handles_.find(m.handle);
      if (h == handles_.end())
        throw Error::make(Err::Internal, op, " at ", Hex{addr}, ": mapping has no handle");
      // The handle's own offset 0 sits this far below the mapping's address, so
      // the caller's `addr - base` lands at the right offset in its chunks.
      if (base_out) *base_out = va - m.offset;
      return &h->second.mem;
    }
  }
  auto ru = reserved_.upper_bound(addr);
  if (ru != reserved_.begin()) {
    auto prev = std::prev(ru);
    if (addr - prev->first < prev->second.size)
      throw Error::make(Err::InvalidPointer, op, " at ", Hex{addr},
                        " is inside reserved address space with nothing mapped there (cuMemMap)");
  }
  return nullptr;
}

uint64_t MemoryManager::mapped_run(uint64_t addr, uint64_t len) const {
  if (maps_.empty()) return 0;
  SharedGuard table_guard(table_lock_.get());
  auto mu = maps_.upper_bound(addr);
  if (mu == maps_.begin()) return 0;
  const auto prev = std::prev(mu);
  if (addr - prev->first >= prev->second.size) return 0;
  const uint64_t end = prev->first + prev->second.size;
  const uint64_t remaining = end - addr;
  if (len <= remaining) return 0;
  // Only when the next mapping starts where this one ends: past a gap the range is an overrun of this mapping, as before.
  return mu != maps_.end() && mu->first == end ? remaining : 0;
}

const MemoryManager::Allocation& MemoryManager::resolve(uint64_t addr, uint64_t len, const char* op,
                                                        uint64_t* base_out, bool writing, bool page_slack,
                                                        const MemoryManager* accessor) const {
  if (card_resident_.load(std::memory_order_relaxed) > 0)
    if (CardGate* gate = card_gate_.load(std::memory_order_acquire))
      // A kernel-style scalar store asks for "device memory write" without the writing flag (which would also change the read-only checks).
      gate->before_access(addr, len, writing || (op && std::strcmp(op, "device memory write") == 0));
  SharedGuard table_guard(table_lock_.get());
  auto up = live_.upper_bound(addr);
  if (up != live_.begin()) {
    auto prev = std::prev(up);
    uint64_t base = prev->first;
    const Allocation& a = prev->second;
    // A kernel's read may run on to the end of the last page (set_page_size),
    // which never passes the allocation's last chunk: a chunk is a whole
    // number of pages.
    const uint64_t extent = page_slack && page_ ? (a.size + page_ - 1) / page_ * page_ : a.size;
    if (addr < base + extent) {
      // Computed as a remaining-length rather than an end-address: `addr + len`
      // wraps for a length near UINT64_MAX, and a wrapped sum compares *below*
      // the end, so the check passed exactly the accesses it exists to stop.
      const uint64_t remaining = base + extent - addr;
      if (len > remaining)
        throw Error::make(Err::OutOfBounds, op, " of ", len, " bytes at ", Hex{addr},
                          " runs past the end of the ", a.size, "-byte allocation at ", Hex{base},
                          " (last valid byte: ", Hex{base + a.size - 1}, ")");
      if (base_out) *base_out = base;
      return a;
    }
    // The VA range up to the alignment-padded end belongs to this allocation:
    // an access there is an overrun, which deserves a better diagnosis than
    // "unknown pointer".
    const uint64_t align = std::max(alloc_align_, page_);
    uint64_t padded = (a.size + align - 1) / align * align;
    if (addr < base + padded)
      throw Error::make(Err::OutOfBounds, op, " at ", Hex{addr}, " is ", addr - (base + a.size),
                        " bytes past the end of the ", a.size, "-byte allocation at ", Hex{base});
  }
  if (const Allocation* mapped = resolve_mapped(addr, len, op, base_out, writing, accessor)) return *mapped;
  // Another device's window, with peer access enabled to it (set_peer): that device's allocation, and its diagnostics.
  if (is_device_va(addr) && (addr < va_base_ || addr - va_base_ >= kDeviceVaStride)) {
    const size_t w = (addr - kDeviceVaBase) / kDeviceVaStride;
    if (const MemoryManager* peer = peers_->by_window[w].load(std::memory_order_acquire))
      return peer->resolve(addr, len, op, base_out, writing, page_slack, accessor ? accessor : this);
    // No peer access, but cuMemSetAccess may have granted this device a mapping there: that mapping only.
    if (const MemoryManager* owner = peers_->vmm_owner[w].load(std::memory_order_acquire)) {
      SharedGuard owner_guard(owner->table_lock_.get());
      if (const Allocation* mapped = owner->resolve_mapped(addr, len, op, base_out, writing, accessor ? accessor : this))
        return *mapped;
    }
  }
  // Freed allocation?
  auto fup = freed_.upper_bound(addr);
  if (fup != freed_.begin()) {
    auto prev = std::prev(fup);
    if (addr < prev->first + prev->second.size)
      throw Error::make(Err::UseAfterFree, op, " at ", Hex{addr}, " touches freed allocation ",
                        Hex{prev->first}, " (", prev->second.size, " bytes); device memory was freed");
  }
  if (addr >= va_base_ && addr < high_water_va_)
    throw Error::make(Err::UseAfterFree, op, " at ", Hex{addr},
                      " is inside the retired address range: the allocation it belonged to was "
                      "freed (older than the ", kQuarantineEntries,
                      "-entry quarantine, so its size is no longer recorded)");
  // A managed or pinned buffer that has since been freed lives at a host
  // address, outside every device window; without this a kernel touching it
  // was told it had a stray host pointer rather than a freed one.
  if (host_maps_ && !is_device_va(addr)) {
    std::lock_guard<std::mutex> lock(host_maps_->mu);
    for (const HostMap& r : host_maps_->retired)
      if (addr >= r.base && addr - r.base < r.len)
        throw Error::make(Err::UseAfterFree, op, " at ", Hex{addr}, " touches host buffer ",
                          Hex{r.base}, " (", r.len, " bytes), which has been freed or unregistered");
  }
  throw Error::make(Err::InvalidPointer, op, " at ", Hex{addr},
                    ": address is not inside any device allocation",
                    !is_device_va(addr)  ? " (looks like a host pointer, not a device pointer)"
                    : !owns(addr)      ? " (belongs to a different device)"
                                       : "");
}

namespace {
// What one thread remembers of its lookups in resolve_scalar. Zero-initialised,
// so it needs no construction; an epoch of zero is one no lock has.
struct LookupMemory {
  static constexpr unsigned kWays = 8;
  struct Entry {
    uint64_t epoch = 0;
    uint64_t base = 0;
    uint64_t size = 0;
    const void* allocation = nullptr;
  };
  Entry way[kWays];
  Entry card;            // the allocation with a valid card copy this thread's scalar accesses found last (resolve_scalar, while a card gate is in play):
                         // kept apart from the ways, whose hits never look at the card copy
  unsigned last = 0;     // the way that answered last: the next lookup tries it first
  unsigned prev = 0;     // the way that answered before it: the miss path tries it second (a kernel that reads one allocation and
                         // writes another alternates between two)
  uint32_t victim = 1;   // which way a new entry replaces: pseudo-random (xorshift), so a
                         // kernel cycling through more allocations than there are ways
                         // still hits some of the time instead of never
};
// A thread's memory is made on its first lookup and given back when it ends. It is found by the
// thread pointer in a table of slots, with no thread-local on the way: this code is linked into every
// shim library, a thread-local that is not general-dynamic would take static TLS from each (glibc has
// about 1.6 KB for all libraries loaded late) and a general-dynamic one is a call on every access.
// A slot belongs to the thread whose pointer it holds: only that thread writes its memory or takes
// the slot away, so the others' compare-and-swaps into other slots are all it can see. A thread that
// finds no room (all probes taken), or that is ending, reads an empty memory that is never written
// (`g_ended_lookups`), and so finds nothing and takes the table: slower, not wrong.
LookupMemory g_ended_lookups;
constexpr size_t kLookupSlots = 1024, kLookupProbes = 8;
struct LookupSlot {
  std::atomic<uintptr_t> thread{0};
  LookupMemory* memory = nullptr;
};
LookupSlot g_lookup_slots[kLookupSlots];
inline uintptr_t this_thread() { return reinterpret_cast<uintptr_t>(__builtin_thread_pointer()); }
inline size_t first_slot(uintptr_t t) { return static_cast<size_t>((t >> 6) ^ (t >> 16)) % 1024; }   // control blocks are 64-byte aligned
struct LookupOwner {   // gives the slot and the memory back when the thread ends
  uintptr_t thread = 0;
  LookupMemory* memory = nullptr;
  size_t slot = 0;
  bool ended = false;
  ~LookupOwner() {
    ended = true;
    if (!memory) return;
    g_lookup_slots[slot].thread.store(0, std::memory_order_release);
    delete memory;
  }
};
[[gnu::noinline]] LookupMemory* make_lookups() {
  thread_local LookupOwner owner;
  if (owner.ended || owner.memory) return &g_ended_lookups;
  const uintptr_t t = this_thread();
  for (size_t p = 0; p < kLookupProbes; ++p) {
    const size_t i = (first_slot(t) + p) % kLookupSlots;
    uintptr_t free_slot = 0;
    if (g_lookup_slots[i].thread.compare_exchange_strong(free_slot, t, std::memory_order_acq_rel)) {
      owner.memory = g_lookup_slots[i].memory = new LookupMemory;
      owner.thread = t;
      owner.slot = i;
      return owner.memory;
    }
  }
  return &g_ended_lookups;
}
// The thread's memory when its own slot (the first probe) holds it, the case every lookup but the thread's first is in; the probes after it
// and the making of the memory are the function below (not inlined: it was the call and the loop's set-up that every lookup paid).
[[gnu::noinline]] LookupMemory& lookups_probe(uintptr_t t, size_t h) {
  for (size_t p = 1; p < kLookupProbes; ++p) {
    const LookupSlot& s = g_lookup_slots[(h + p) % kLookupSlots];
    if (s.thread.load(std::memory_order_relaxed) == t) return *s.memory;
  }
  return *make_lookups();
}
[[gnu::always_inline]] inline LookupMemory& lookups() {
  const uintptr_t t = this_thread();
  const size_t h = first_slot(t);
  const LookupSlot& s = g_lookup_slots[h];
  if (__builtin_expect(s.thread.load(std::memory_order_relaxed) == t, 1)) return *s.memory;
  return lookups_probe(t, h);
}
}  // namespace

bool MemoryManager::lookup_cache_default() {
  const char* v = std::getenv("VGPU_LOOKUP_CACHE");
  return !(v && v[0] == '0' && v[1] == '\0');
}

// Turbo only (vgpu-enterprise --mode turbo); VGPU_TURBO_MAPPED_LOOKUP=0 is a debug opt-out.
bool MemoryManager::mapped_lookups_default() {
  const char* v = std::getenv("VGPU_TURBO_MAPPED_LOOKUP");
  return vgpu::simd::turbo::cpu_turbo_enabled() && !(v && v[0] == '0' && v[1] == '\0');
}

// The table lookup behind a miss in the memory of recent lookups.
[[gnu::noinline]] MemoryManager::Found MemoryManager::find_ordinary_miss(uint64_t addr, uint64_t len, void* memory, bool card_ok) const {
  BigReaderLock* lock = table_lock_.get();
  LookupMemory& mem = *static_cast<LookupMemory*>(memory);
  const uint64_t epoch = lock->epoch();
  // The way before the last one first, then all of them in order (a way already tried fails the same test again).
  for (unsigned n = 0; n <= LookupMemory::kWays; ++n) {
    const unsigned i = n == 0 ? mem.prev : n - 1;
    LookupMemory::Entry& e = mem.way[i];
    const uint64_t off = addr - e.base;
    if (off >= e.size || len > e.size - off) continue;
    if (e.epoch != epoch) {
      // Stale, but perhaps only by the frees of other allocations (a launch frees its argument block
      // every time): then it is still right, and is remembered under the new epoch.
      uint64_t now = 0;
      if (&mem == &g_ended_lookups || e.epoch == 0 || !lock->still_valid(e.epoch, e.base, &now)) continue;
      e.epoch = now;
    }
    if (i != mem.last) mem.prev = mem.last;
    mem.last = i;
    return {static_cast<const Allocation*>(e.allocation), e.base};
  }
  if (lock->written_by_me()) return {nullptr, 0};
  SharedGuard table_guard(lock);
  const Allocation* found = nullptr;
  uint64_t found_base = 0;
  auto up = live_.upper_bound(addr);
  if (up != live_.begin()) {
    auto prev = std::prev(up);
    const Allocation& a = prev->second;
    const uint64_t off = addr - prev->first;
    if (off < a.size && len <= a.size - off) {
      if (a.card_valid.load(std::memory_order_relaxed) != 0) {   // a card copy: every access asks the gate
        if (card_ok) return {&a, prev->first};   // (the scalar path asks it itself, and never remembers this answer)
        return {nullptr, 0};   // everything else takes resolve(), which asks it
      }
      found = &a;
      found_base = prev->first;
    } else if (!mapped_lookups_) {
      return {nullptr, 0};
    } else {
      // Turbo's mapped look-up below is only for an address resolve() would hand to resolve_mapped(): not one in this
      // allocation's own range up to its padded end (resolve() answers or reports those itself).
      const uint64_t align = std::max(alloc_align_, page_);
      if (off < (a.size + align - 1) / align * align) return {nullptr, 0};
    }
  }
  if (!found) {
    // Turbo (patch 0028, docs/ergo-ptx.md): a cuMemMap mapping that is a whole handle, mapped from its first byte with read and write access,
    // is remembered like an ordinary allocation, under the same epoch (every change to a mapping, its access or its handle takes the table
    // lock in full, which voids it). resolve() gives exactly this allocation and base for an access wholly inside such a mapping, and
    // nothing else (no page slack, no gate while no card copy is valid); every other mapped access is still resolve()'s.
    if (!mapped_lookups_ || maps_.empty()) return {nullptr, 0};
    auto mu = maps_.upper_bound(addr);
    if (mu == maps_.begin()) return {nullptr, 0};
    auto mp = std::prev(mu);
    const Mapping& m = mp->second;
    const uint64_t off = addr - mp->first;
    if (!(off < m.size && len <= m.size - off) || m.offset != 0 || !m.readable || !m.writable) return {nullptr, 0};
    const auto h = handles_.find(m.handle);
    if (h == handles_.end() || h->second.mem.size != m.size || h->second.mem.external || h->second.fd >= 0 ||
        h->second.mem.card_valid.load(std::memory_order_relaxed) != 0)
      return {nullptr, 0};
    found = &h->second.mem;
    found_base = mp->first;
  }
  if (&mem == &g_ended_lookups) return {found, found_base};
  // The epoch read under the shared lock cannot move while it is held.
  uint32_t v = mem.victim;
  v ^= v << 13, v ^= v >> 17, v ^= v << 5;
  mem.victim = v;
  mem.prev = mem.last;
  mem.last = v % LookupMemory::kWays;
  LookupMemory::Entry& e = mem.way[mem.last];
  e.epoch = lock->epoch();
  e.base = found_base;
  e.size = found->size;
  e.allocation = found;
  return {found, found_base};
}

[[gnu::always_inline]] inline const MemoryManager::Allocation* MemoryManager::find_ordinary(
    uint64_t addr, uint64_t len, uint64_t* base_out, uint8_t* hint, bool card_ok) const {
  BigReaderLock* lock = table_lock_.get();
  if (!lock || !lookup_cache_) return nullptr;
  LookupMemory& mem = lookups();
  const uint64_t epoch = lock->epoch();
  // The way asked first: the caller's hint (the way this instruction's last access was in), else the way that answered last.
  static_assert((LookupMemory::kWays & (LookupMemory::kWays - 1)) == 0);
  const unsigned first = hint ? (__atomic_load_n(hint, __ATOMIC_RELAXED) & (LookupMemory::kWays - 1)) : mem.last;
  const LookupMemory::Entry& e = mem.way[first];
  const uint64_t off = addr - e.base;
  // Written as a remaining length, as resolve() does: addr + len wraps.
  if (e.epoch == epoch && off < e.size && len <= e.size - off) {
    if (base_out) *base_out = e.base;
    return static_cast<const Allocation*>(e.allocation);
  }
  const Found f = find_ordinary_miss(addr, len, &mem, card_ok);
  if (f.a) {
    if (base_out) *base_out = f.base;
    if (hint) __atomic_store_n(hint, static_cast<uint8_t>(mem.last), __ATOMIC_RELAXED);
  }
  return f.a;
}

// The bytes of a naturally aligned scalar in a chunk that is real, when the last allocation this
// thread found holds it and nothing else needs a say (no host mapping in reach): the answer the
// general path gives for such an access, without its calls. Null for anything else -- another
// allocation, an untouched or uniform chunk, a miss -- and the caller takes the general path.
[[gnu::always_inline]] inline uint8_t* MemoryManager::hot_location(uint64_t addr, uint32_t size) const {
  BigReaderLock* lock = table_lock_.get();
  if (!lock || !lookup_cache_ || (host_maps_ && host_maps_->may_contain(addr))) return nullptr;
  const LookupMemory& mem = lookups();
  const LookupMemory::Entry& e = mem.way[mem.last];
  const uint64_t off = addr - e.base;
  if (e.epoch != lock->epoch() || off >= e.size || size > e.size - off) return nullptr;
  const Allocation* a = static_cast<const Allocation*>(e.allocation);
  uint8_t* chunk = a->chunks[off / kChunkSize].load(std::memory_order_acquire);
  if (!chunk || is_uniform(chunk)) return nullptr;
  return chunk + off % kChunkSize;
}

const MemoryManager::Allocation& MemoryManager::resolve_scalar(uint64_t addr, uint64_t len, const char* op,
                                                               uint64_t* base_out, bool writing,
                                                               bool page_slack) const {
  if (card_resident_.load(std::memory_order_relaxed) > 0) {
    // A card gate is in play (host-GPU mode). resolve() asks the gate and then looks the allocation up, and the lookup above has already found a card-valid
    // allocation's record under the table lock for nothing (it is never remembered, so every access repeated it): ask the gate here, for the allocation
    // that lookup found, and return it as resolve() would (an access wholly inside it; anything else is resolve()'s, diagnostics and all).
    // The thread remembers the card-valid allocation it found last (the way the lookup memory does for the others, under the table lock's epoch), so an access to
    // it takes neither the table lock nor the map; the gate is asked on every access, as before.
    BigReaderLock* lock = table_lock_.get();
    LookupMemory* mem = lock && lookup_cache_ ? &lookups() : nullptr;
    const uint64_t epoch = mem ? lock->epoch() : 0;   // (read before the lookup: a table that changes after it voids the entry made below)
    if (mem && epoch != 0 && mem->card.epoch == epoch) {
      const uint64_t off = addr - mem->card.base;
      if (off < mem->card.size && len <= mem->card.size - off) {
        const Allocation* a = static_cast<const Allocation*>(mem->card.allocation);
        if (a->card_valid.load(std::memory_order_relaxed) != 0)
          if (CardGate* gate = card_gate_.load(std::memory_order_acquire))
            gate->before_access(addr, len, writing || (op && std::strcmp(op, "device memory write") == 0));
        if (base_out) *base_out = mem->card.base;
        return *a;
      }
    }
    uint64_t base = 0;
    if (const Allocation* a = find_ordinary(addr, len, &base, nullptr, /*card_ok=*/true)) {
      if (a->card_valid.load(std::memory_order_relaxed) != 0) {
        if (CardGate* gate = card_gate_.load(std::memory_order_acquire))
          gate->before_access(addr, len, writing || (op && std::strcmp(op, "device memory write") == 0));
        if (mem && mem != &g_ended_lookups) {
          mem->card.epoch = epoch;
          mem->card.base = base;
          mem->card.size = a->size;
          mem->card.allocation = a;
        }
      }
      if (base_out) *base_out = base;
      return *a;
    }
    const Allocation& a = resolve(addr, len, op, base_out, writing, page_slack);
    note_peer_access(addr, len, writing);   // a miss only, as below: a peer's allocation is never one of this device's own
    return a;
  }
  if (const Allocation* a = find_ordinary(addr, len, base_out)) return *a;
  const Allocation& a = resolve(addr, len, op, base_out, writing, page_slack);
  note_peer_access(addr, len, writing);   // a miss only: the thread's memory holds this device's own allocations, never a peer's
  return a;
}

void MemoryManager::note_peer_access(uint64_t addr, uint64_t len, bool writing) const {
  if (!is_device_va(addr) || (addr >= va_base_ && addr - va_base_ < kDeviceVaStride)) return;
  const size_t w = (addr - kDeviceVaBase) / kDeviceVaStride;
  if (peer_atomic_ != PeerAtomic::None) {   // the whole atomic is counted at its load; its store adds nothing
    if (writing) return;
    const bool cas = peer_atomic_ == PeerAtomic::CasReply || peer_atomic_ == PeerAtomic::CasNoReply;
    peers_->written_bytes[w].fetch_add(cas ? 2 * len : len, std::memory_order_relaxed);
    if (peer_atomic_ == PeerAtomic::Reply || peer_atomic_ == PeerAtomic::CasReply)
      peers_->read_bytes[w].fetch_add(len, std::memory_order_relaxed);
  } else {
    (writing ? peers_->written_bytes : peers_->read_bytes)[w].fetch_add(len, std::memory_order_relaxed);
  }
  if (!peers_->dirty.load(std::memory_order_relaxed)) peers_->dirty.store(true, std::memory_order_relaxed);
}

bool MemoryManager::take_peer_access(uint64_t read[kDeviceVaWindows], uint64_t written[kDeviceVaWindows]) {
  if (!peers_->dirty.load(std::memory_order_relaxed)) return false;
  peers_->dirty.store(false, std::memory_order_relaxed);
  bool any = false;
  for (size_t w = 0; w < kDeviceVaWindows; ++w) {
    read[w] = peers_->read_bytes[w].exchange(0, std::memory_order_relaxed);
    written[w] = peers_->written_bytes[w].exchange(0, std::memory_order_relaxed);
    any |= (read[w] | written[w]) != 0;
  }
  return any;
}

// The allocation a read() or write() of `len` bytes at `addr` lies in. A kernel's 16-byte access (LDG.128, STG.128, and an unaligned
// one) comes here once per lane, so it asks the thread's memory of recent lookups first, as a scalar access does (resolve_scalar), and
// takes the shared table lock only on a miss: the answer is the allocation resolve() finds (a hit is an allocation of live_ that holds
// the whole access, with nothing a table lookup adds: page slack is not asked here), and an access that is not one is resolve()'s, errors
// and all. Not while a card gate is in play (card_resident_): resolve() asks the gate before it looks.
const MemoryManager::Allocation& MemoryManager::resolve_bulk(uint64_t addr, uint64_t len, const char* op, uint64_t* base_out,
                                                             bool writing) const {
  if (card_resident_.load(std::memory_order_relaxed) <= 0)
    if (const Allocation* a = find_ordinary(addr, len, base_out)) return *a;
  const Allocation& a = resolve(addr, len, op, base_out, writing);
  // A kernel's 16-byte vector access comes here per lane; a longer one is a host copy (or a bulk instruction), which is not counted.
  if (len <= 16) note_peer_access(addr, len, writing);
  return a;
}

bool MemoryManager::batch_faults_clear(bool store) const {
  if (store) {
    if (access_fault_ && access_fault_->store_pending &&
        __atomic_load_n(access_fault_->store_pending, __ATOMIC_RELAXED))
      return false;
  } else if (access_fault_ &&
             (any_stuck() || (access_fault_->load_pending &&
                              __atomic_load_n(access_fault_->load_pending, __ATOMIC_RELAXED)))) {
    return false;
  }
  return true;
}

bool MemoryManager::batch_addresses_ok(const uint64_t* addrs, size_t count, uint32_t size, const Allocation** alloc,
                                       uint64_t* base, uint8_t* hint) const {
  const Allocation* a = find_ordinary(addrs[0], size, base, hint);
  if (!a) return false;
  // One pass for the two tests every address must pass: aligned, and inside the allocation (an address below its base wraps to
  // an offset far above any size). Not in reach of a host mapping, the third test, follows from them where the whole allocation
  // lies in the device windows and nothing is mapped in one; otherwise each address is asked.
  const uint64_t limit = a->size - size + 1;   // (the first access is inside, so size <= a->size)
  uint64_t bits = 0, outside = 0;
  for (size_t i = 0; i < count; ++i) {
    bits |= addrs[i];
    outside |= static_cast<uint64_t>(addrs[i] - *base >= limit);
  }
  if ((bits & (size - 1)) || outside) return false;
  if (!host_map_free_span(*base, a->size))
    for (size_t i = 0; i < count; ++i)
      if (host_maps_->may_contain(addrs[i])) return false;
  *alloc = a;
  return true;
}

// A warp's accesses at once -- the lanes of one load or store instruction -- for
// the case where nothing can differ from doing them one by one: no fault armed,
// no host mapping in reach, every access aligned and inside the one ordinary
// allocation the first lies in. Anything else returns false having changed
// nothing, and the caller makes the accesses one at a time, errors and all.
bool MemoryManager::batch_ok(const uint64_t* addrs, size_t count, uint32_t size, bool store,
                             const Allocation** alloc, uint64_t* base, uint8_t* hint) const {
  if (count == 0 || (size != 1 && size != 2 && size != 4 && size != 8)) return false;
  if (!batch_faults_clear(store)) return false;
  return batch_addresses_ok(addrs, count, size, alloc, base, hint);
}

bool MemoryManager::batch_window(const uint64_t* addrs, size_t count, uint32_t size, BatchWindow* window) const {
  if (spec_) [[unlikely]] return false;   // (a trial takes the plain path, which is noted)
  if (count == 0 || (size != 1 && size != 2 && size != 4 && size != 8)) return false;
  if (!batch_faults_clear(false) || !batch_faults_clear(true)) return false;
  const Allocation* a = nullptr;
  if (!batch_addresses_ok(addrs, count, size, &a, &window->base)) return false;
  window->alloc = a;
  return true;
}

void MemoryManager::load_batch_in(const Allocation& a, uint64_t base, const uint64_t* addrs, size_t count, uint32_t size,
                                  uint64_t* out) const {
  // (The width a constant, so each load is the one instruction.)
  const auto each = [&](auto width) {
    constexpr uint32_t kSize = decltype(width)::value;
    for (size_t i = 0; i < count; ++i) {
      const uint64_t off = addrs[i] - base;
      const uint8_t* chunk = a.chunks[off / kChunkSize].load(std::memory_order_acquire);
      if (!chunk) out[i] = 0;
      else if (is_uniform(chunk)) out[i] = repeated(uniform_byte(chunk), kSize);
      else out[i] = load_at(chunk + off % kChunkSize, kSize);
    }
  };
  switch (size) {
    case 1: each(std::integral_constant<uint32_t, 1>()); break;
    case 2: each(std::integral_constant<uint32_t, 2>()); break;
    case 4: each(std::integral_constant<uint32_t, 4>()); break;
    default: each(std::integral_constant<uint32_t, 8>()); break;
  }
}

namespace {
// A warp's loads (1 to 32 accesses of kSize bytes) with the tests of MemoryManager::batch_addresses_ok made in the same pass: for
// each lane, its offset into the allocation (an address below the base wraps to far above any size, so one comparison with `limit`,
// size - kSize + 1, finds both ends), the chunk it is in, and the load itself. Alignment and the bounds are known when the pass has
// ended, and a lane past the end reads the allocation's first byte instead, so the pass reads nothing it should not; false then says
// some lane failed (`out` is then of no use: a copy through a buffer, to leave it as it was, cost 4% of a gather-bound kernel). A lane in a chunk that is untouched or uniform is `slow(chunk, offset)`, the
// whole of one lane's load. One pass rather than the tests and then the loads, or the chunk lookups and then the loads: a gather's
// cache misses are what this waits on, and each of those splits ended up holding the loads back (measured: 13% slower).
template <uint32_t kSize, class Slow>
[[gnu::always_inline]] inline bool gather_loads(const std::atomic<uint8_t*>* chunks, uint64_t base, uint64_t limit, const uint64_t* addrs,
                                                size_t n, uint64_t* out, Slow&& slow) {
  using Word = std::conditional_t<kSize == 1, uint8_t, std::conditional_t<kSize == 2, uint16_t, std::conditional_t<kSize == 4, uint32_t, uint64_t>>>;
  uint64_t bits = 0, outside = 0;
  for (size_t i = 0; i < n; ++i) {
    uint64_t off = addrs[i] - base;
    bits |= addrs[i];
    const bool past = off >= limit;
    outside |= past;
    off = past ? 0 : off;
    const uint8_t* chunk = chunks[off / kChunkSize].load(std::memory_order_acquire);
    if (__builtin_expect(chunk != nullptr && !(reinterpret_cast<uintptr_t>(chunk) & 1), 1)) out[i] = relaxed_load<Word>(chunk + (off & ~uint64_t{kSize - 1}) % kChunkSize);   // (a misaligned lane's result is not used)
    else out[i] = slow(chunk, off);
  }
  return !((bits & (kSize - 1)) || outside);
}
}  // namespace

bool MemoryManager::load_batch(const uint64_t* addrs, size_t count, uint32_t size, uint64_t* out, uint8_t* hint) const {
  if (spec_) [[unlikely]] spec_read_each(addrs, count, size);
  if (count == 0 || (size != 1 && size != 2 && size != 4 && size != 8)) return false;
  if (!batch_faults_clear(/*store=*/false)) return false;
  const Allocation* a = nullptr;
  uint64_t base = 0;
  // A warp's loads where no host mapping is in reach: the tests of batch_addresses_ok and the loads of load_batch_in in one pass.
  // Anything else (more than a warp, a host mapping that may be in the allocation) takes the two steps.
  if (count <= 64 && (a = find_ordinary(addrs[0], size, &base, hint)) && host_map_free_span(base, a->size)) {
    const uint64_t limit = a->size - size + 1;   // (the first access is inside, so size <= a->size)
    const std::atomic<uint8_t*>* chunks = a->chunks.get();
    // The lanes all in one chunk that lies wholly inside the allocation, which is what a warp's loads nearly always are (the fragments of a tensor
    // operand, a few elements of a row): one pass over the addresses finds that and their alignment without a branch or a lookup, and then the chunk is
    // looked up once and each lane is its load alone. The pass below does a bounds test and a chunk lookup for every lane; it stays for every other
    // warp (lanes in two chunks, a lane outside the allocation or misaligned, the allocation's last, partial chunk), with its answer for each.
    {
      const uint64_t off0 = addrs[0] - base;
      uint64_t bits = 0, differ = 0;
      for (size_t i = 0; i < count; ++i) {
        bits |= addrs[i];
        differ |= (addrs[i] - base) ^ off0;
      }
      const uint64_t first = off0 / kChunkSize;
      if (differ < kChunkSize && !(bits & (size - 1)) && (first + 1) * kChunkSize <= a->size) {
        const uint8_t* chunk = chunks[first].load(std::memory_order_acquire);
        if (__builtin_expect(chunk != nullptr && !is_uniform(chunk), 1)) {
          const uint64_t start = base + first * kChunkSize;   // (the address of the chunk's first byte)
          const auto lanes = [&](auto width) {
            constexpr uint32_t kSize = decltype(width)::value;
            using Word = std::conditional_t<kSize == 1, uint8_t, std::conditional_t<kSize == 2, uint16_t, std::conditional_t<kSize == 4, uint32_t, uint64_t>>>;
            for (size_t i = 0; i < count; ++i) out[i] = relaxed_load<Word>(chunk + (addrs[i] - start));
          };
          switch (size) {
            case 1: lanes(std::integral_constant<uint32_t, 1>()); break;
            case 2: lanes(std::integral_constant<uint32_t, 2>()); break;
            case 4: lanes(std::integral_constant<uint32_t, 4>()); break;
            default: lanes(std::integral_constant<uint32_t, 8>()); break;
          }
        } else {
          const uint64_t v = chunk ? repeated(uniform_byte(chunk), size) : 0;   // (untouched, or uniform)
          for (size_t i = 0; i < count; ++i) out[i] = v;
        }
        return true;
      }
    }
    const auto each = [&](auto width) {
      constexpr uint32_t kSize = decltype(width)::value;
      return gather_loads<kSize>(chunks, base, limit, addrs, count, out, [&](const uint8_t* chunk, uint64_t) -> uint64_t {
        return chunk ? repeated(uniform_byte(chunk), kSize) : 0;   // (untouched, or uniform: the real chunks were read in the pass)
      });
    };
    switch (size) {
      case 1: return each(std::integral_constant<uint32_t, 1>());
      case 2: return each(std::integral_constant<uint32_t, 2>());
      case 4: return each(std::integral_constant<uint32_t, 4>());
      default: return each(std::integral_constant<uint32_t, 8>());
    }
  }
  if (!batch_addresses_ok(addrs, count, size, &a, &base, hint)) return false;
  load_batch_in(*a, base, addrs, count, size, out);
  return true;
}

// A warp's 16-byte loads (LDG.E.128), each as the two relaxed 8-byte loads that two load_batch calls of 8-byte pieces make (lo[i] the first, hi[i] the
// second), in one lookup and one pass over the lanes where those two calls made two. Everything load_batch(addrs, n, 8) and load_batch(addrs + 8, n, 8)
// would accept and a lane could still differ in is declined (false, `lo` and `hi` of no use, nothing else changed) and the caller runs those calls: an
// address that is not 8-byte aligned, a piece outside the allocation the first lies in (the whole 16 bytes must be inside it), a 16-byte access that
// crosses the end of a chunk (its halves are in two chunks, either of which may be untouched, uniform or real), a host mapping in reach, a fault armed.
bool MemoryManager::load_batch16(const uint64_t* addrs, size_t count, uint64_t* lo, uint64_t* hi, uint8_t* hint) const {
  if (spec_) [[unlikely]] spec_read_each(addrs, count, 16);
  if (count == 0 || count > 64) return false;
  if (!batch_faults_clear(/*store=*/false)) return false;
  uint64_t base = 0;
  const Allocation* a = find_ordinary(addrs[0], 16, &base, hint);
  if (!a || !host_map_free_span(base, a->size)) return false;
  const uint64_t limit = a->size - 16 + 1;   // (the first access is inside, so 16 <= a->size)
  const std::atomic<uint8_t*>* chunks = a->chunks.get();
  uint64_t bits = 0, bad = 0;
  for (size_t i = 0; i < count; ++i) {
    uint64_t off = addrs[i] - base;
    bits |= addrs[i];
    const bool past = off >= limit;
    off = past ? 0 : off;
    uint64_t in_chunk = off % kChunkSize;
    const bool crosses = in_chunk > kChunkSize - 16;
    bad |= static_cast<uint64_t>(past) | static_cast<uint64_t>(crosses);
    in_chunk = crosses ? 0 : in_chunk;   // (a lane that crosses the chunk's end has no result either, and its second word must not be read past the chunk: ASan)
    const uint8_t* chunk = chunks[off / kChunkSize].load(std::memory_order_acquire);
    if (__builtin_expect(chunk != nullptr && !(reinterpret_cast<uintptr_t>(chunk) & 1), 1)) {
      const uint8_t* p = chunk + (in_chunk & ~uint64_t{7});   // (a misaligned lane's result is not used)
      lo[i] = relaxed_load<uint64_t>(p);
      hi[i] = relaxed_load<uint64_t>(p + 8);
    } else {
      lo[i] = hi[i] = chunk ? repeated(uniform_byte(chunk), 8) : 0;   // (untouched, or uniform)
    }
  }
  return !((bits & 7) || bad);
}

// The same address for `count` lanes (a warp's load of one word, as a kernel's uniform index or loop-invariant makes): one lookup, one load, the word
// copied to every lane. The word is a legal outcome of the lanes' loads one by one (a store from another thread between them could show different
// words to different lanes; the lanes of one warp are one instruction).
bool MemoryManager::load_broadcast(uint64_t addr, size_t count, uint32_t size, uint64_t* out, uint8_t* hint) const {
  if (spec_) [[unlikely]] spec_read(addr, size);
  if (count == 0 || count > 32 || (size != 1 && size != 2 && size != 4 && size != 8) || (addr & (size - 1))) return false;
  if (!batch_faults_clear(/*store=*/false)) return false;
  uint64_t base = 0;
  const Allocation* a = find_ordinary(addr, size, &base, hint);
  if (!a || !host_map_free_span(base, a->size)) return false;
  const uint64_t off = addr - base;   // (the access is inside: find_ordinary asked for `size` bytes)
  const uint8_t* chunk = a->chunks[off / kChunkSize].load(std::memory_order_acquire);
  uint64_t v;
  if (!chunk) v = 0;
  else if (is_uniform(chunk)) v = repeated(uniform_byte(chunk), size);
  else v = load_at(chunk + off % kChunkSize, size);
  if (count == 32) {   // (a warp: sixteen stores, no count to test between them)
    for (size_t i = 0; i < 32; ++i) out[i] = v;
  } else {
    for (size_t i = 0; i < count; ++i) out[i] = v;
  }
  return true;
}

// A warp's loads in the shape of a fragment's tile (see the declaration): load_batch's one-chunk pass for these addresses without its passes over them
// (alignment, offsets, the 64-bit buffer and the widening after it): the 8 rows are tested as one span, the chunk looked up once, each lane one relaxed
// 32-bit load, stored where the register's word goes.
bool MemoryManager::load_tile_rows(uint64_t a0, uint64_t stride, uint32_t* out, uint8_t* hint) const {
  if (spec_) [[unlikely]] return false;   // (a trial: load_batch notes each lane's read)
  if (((a0 | stride) & 3) || stride == 0 || stride >= kChunkSize) return false;
  if (!batch_faults_clear(/*store=*/false)) return false;
  uint64_t base = 0;
  const Allocation* a = find_ordinary(a0, 4, &base, hint);
  if (!a || !host_map_free_span(base, a->size)) return false;
  const uint64_t off0 = a0 - base;
  const uint64_t first = off0 / kChunkSize;
  if ((off0 + 7 * stride + 15) / kChunkSize != first || (first + 1) * kChunkSize > a->size) return false;
  const uint8_t* chunk = a->chunks[first].load(std::memory_order_acquire);
  if (!chunk || is_uniform(chunk)) return false;   // (untouched or uniform: load_batch's)
  const uint8_t* p = chunk + off0 % kChunkSize;
  for (unsigned g = 0; g < 8; ++g)
    for (unsigned t = 0; t < 4; ++t) out[4 * g + t] = relaxed_load<uint32_t>(p + g * stride + 4 * t);
  return true;
}

// A warp's loads on a constant stride (a column of a row-major array, every second element, one field of an array of records): what load_batch does for
// those addresses, without its per-lane work. load_batch tests every lane against the allocation and looks every lane's chunk up; here the first and the
// last lane are tested (the stride is at most half a chunk, so the offsets between them neither wrap nor leave the allocation) and a chunk is looked up
// once for the lanes in it. Each lane is still one relaxed load of its width, in lane order.
bool MemoryManager::load_strided(uint64_t a0, int64_t stride, size_t count, uint32_t size, uint64_t* out, uint8_t* hint) const {
  if (spec_) [[unlikely]] return false;   // (a trial: load_batch, which the caller asks next, notes each lane's read)
  constexpr int64_t kHalf = static_cast<int64_t>(kChunkSize / 2);
  if (count < 2 || count > 32 || (size != 1 && size != 2 && size != 4 && size != 8) || stride == 0 || stride > kHalf || stride < -kHalf) return false;
  if ((a0 | static_cast<uint64_t>(stride)) & (size - 1)) return false;
  if (!batch_faults_clear(/*store=*/false)) return false;
  uint64_t base = 0;
  const Allocation* a = find_ordinary(a0, size, &base, hint);
  if (!a || !host_map_free_span(base, a->size)) return false;
  const uint64_t limit = a->size - size + 1;   // (the first access is inside, so size <= a->size)
  const uint64_t off0 = a0 - base;
  const uint64_t step = static_cast<uint64_t>(stride);
  if (off0 + step * (count - 1) >= limit) return false;   // (a last lane below the base wraps to far above any size)
  const std::atomic<uint8_t*>* chunks = a->chunks.get();
  // (The width a constant, so each load is the one instruction.)
  const auto each = [&](auto width) {
    constexpr uint32_t kSize = decltype(width)::value;
    using Word = std::conditional_t<kSize == 1, uint8_t, std::conditional_t<kSize == 2, uint16_t, std::conditional_t<kSize == 4, uint32_t, uint64_t>>>;
    size_t l = 0;
    uint64_t off = off0;
    do {
      const uint8_t* chunk = chunks[off / kChunkSize].load(std::memory_order_acquire);
      // The lanes in this chunk: all that are left when the last lane is in it too (nearly every warp: no division then), else from this one to the
      // last whose offset is still in it (going up, or going down).
      const uint64_t io = off % kChunkSize;
      size_t end = count;
      if ((off0 + step * (count - 1)) / kChunkSize != off / kChunkSize) {
        const uint64_t room = stride > 0 ? (kChunkSize - 1 - io) / step : io / (0 - step);
        end = l + std::min<uint64_t>(room + 1, count - l);
      }
      if (__builtin_expect(chunk != nullptr && !is_uniform(chunk), 1)) {
        const uint8_t* p = chunk + io;
        for (; l < end; ++l, p += stride) out[l] = relaxed_load<Word>(p);
      } else {
        const uint64_t v = chunk ? repeated(uniform_byte(chunk), kSize) : 0;   // (untouched, or uniform)
        for (; l < end; ++l) out[l] = v;
      }
      off = off0 + step * l;
    } while (l < count);
  };
  switch (size) {
    case 1: each(std::integral_constant<uint32_t, 1>()); break;
    case 2: each(std::integral_constant<uint32_t, 2>()); break;
    case 4: each(std::integral_constant<uint32_t, 4>()); break;
    default: each(std::integral_constant<uint32_t, 8>()); break;
  }
  return true;
}

bool MemoryManager::store_strided(uint64_t a0, int64_t stride, size_t count, uint32_t size, const uint64_t* vals, size_t* failed_at, uint8_t* hint) {
  if (spec_) [[unlikely]] spec_write_strided(a0, stride, count, size);
  constexpr int64_t kHalf = static_cast<int64_t>(kChunkSize / 2);
  if (count < 2 || count > 32 || (size != 1 && size != 2 && size != 4 && size != 8) || stride > kHalf || stride < -kHalf) return false;
  if ((a0 | static_cast<uint64_t>(stride)) & (size - 1)) return false;
  if (!batch_faults_clear(/*store=*/true)) return false;
  uint64_t base = 0;
  const Allocation* ca = find_ordinary(a0, size, &base, hint);
  if (!ca || !host_map_free_span(base, ca->size)) return false;
  const uint64_t limit = ca->size - size + 1;
  const uint64_t off0 = a0 - base;
  if (off0 + static_cast<uint64_t>(stride) * (count - 1) >= limit) return false;   // (the ends are in, so the lanes between are: the stride is small, so the offset arithmetic does not wrap)
  Allocation& a = const_cast<Allocation&>(*ca);
  size_t l = 0;
  uint64_t off = off0;
  while (l < count) {
    uint8_t* chunk = a.chunks[off / kChunkSize].load(std::memory_order_acquire);
    uint64_t io = off % kChunkSize;
    if (__builtin_expect(chunk != nullptr && !is_uniform(chunk), 1)) {
      do {
        store_at(chunk + io, size, vals[l++]);
        io += static_cast<uint64_t>(stride);
      } while (l < count && io < kChunkSize);
    } else {
      // An untouched or uniform chunk: this lane as store_batch_in does it, and the chunk is asked again for the next (it is real now,
      // unless the store left it as it was).
      if (!(is_uniform(chunk) && vals[l] == repeated(uniform_byte(chunk), size))) {
        try {
          chunk = materialize(a, off / kChunkSize);
        } catch (...) {
          if (failed_at) *failed_at = l;
          throw;
        }
        store_at(chunk + io, size, vals[l]);
      }
      ++l;
    }
    off = off0 + static_cast<uint64_t>(stride) * l;
  }
  return true;
}

void MemoryManager::store_batch_in(Allocation& a, uint64_t base, const uint64_t* addrs, size_t count, uint32_t size,
                                   const uint64_t* vals, size_t* failed_at) {
  for (size_t i = 0; i < count; ++i) {
    const uint64_t off = addrs[i] - base;
    const uint64_t idx = off / kChunkSize;
    uint8_t* chunk = a.chunks[idx].load(std::memory_order_acquire);
    // As store_scalar: a uniform chunk is left alone by a store of its own byte.
    if (is_uniform(chunk) && vals[i] == repeated(uniform_byte(chunk), size)) continue;
    if (!chunk || is_uniform(chunk)) {
      try {
        chunk = materialize(a, idx);
      } catch (...) {
        // Out of host memory for the chunk: as at this access in a one-by-one
        // store, with the earlier ones done. The caller adds its context to the
        // error for the access that failed.
        if (failed_at) *failed_at = i;
        throw;
      }
    }
    store_at(chunk + off % kChunkSize, size, vals[i]);
  }
}

bool MemoryManager::view_window(uint64_t addr, uint64_t* lo, uint64_t* hi, uint8_t** host) const {
  if (spec_) return false;
  if (!batch_faults_clear(false) || !batch_faults_clear(true)) return false;
  const Allocation* a = nullptr;
  uint64_t base = 0;
  if (!batch_addresses_ok(&addr, 1, 1, &a, &base)) return false;
  if (a->external || a->card_valid.load(std::memory_order_relaxed) != 0 || !host_map_free_span(base, a->size)) return false;
  const uint64_t ci = (addr - base) / kChunkSize;
  if (ci >= a->chunk_count) return false;
  uint8_t* chunk = a->chunks[ci].load(std::memory_order_acquire);
  if (!chunk || is_uniform(chunk)) return false;
  *lo = base + ci * kChunkSize;
  *hi = std::min(base + a->size, *lo + kChunkSize);
  *host = chunk;
  return true;
}

bool MemoryManager::store_batch(const uint64_t* addrs, size_t count, uint32_t size, const uint64_t* vals,
                                size_t* failed_at, uint8_t* hint) {
  if (spec_) [[unlikely]] spec_write_each(addrs, count, size);
  const Allocation* ca = nullptr;
  uint64_t base = 0;
  if (!batch_ok(addrs, count, size, /*store=*/true, &ca, &base, hint)) return false;
  store_batch_in(const_cast<Allocation&>(*ca), base, addrs, count, size, vals, failed_at);
  return true;
}

// The mapping of the first address, and whether every access is aligned and inside it (an address below its base wraps to an offset far
// above its length).
bool MemoryManager::host_batch_hit(const uint64_t* addrs, size_t count, uint32_t size, bool store, HostHit* h) const {
  if (count == 0 || (size != 1 && size != 2 && size != 4 && size != 8)) return false;
  if (!host_maps_ || !host_maps_->may_contain(addrs[0]) || !lookup_host(addrs[0], size, h)) return false;
  if (store && h->read_only) return false;
  const uint64_t limit = h->len - size + 1;   // (the first access is inside, so size <= len)
  uint64_t bits = 0, outside = 0;
  for (size_t i = 0; i < count; ++i) {
    bits |= addrs[i];
    outside |= static_cast<uint64_t>(addrs[i] - h->base >= limit);
  }
  return !((bits & (size - 1)) || outside);
}

bool MemoryManager::host_load_batch(const uint64_t* addrs, size_t count, uint32_t size, uint64_t* out) const {
  HostHit h;
  if (!host_batch_hit(addrs, count, size, /*store=*/false, &h)) return false;
  const auto each = [&](auto width) {
    constexpr uint32_t kSize = decltype(width)::value;
    for (size_t i = 0; i < count; ++i) out[i] = load_at(h.host + (addrs[i] - h.base), kSize);
  };
  switch (size) {
    case 1: each(std::integral_constant<uint32_t, 1>()); break;
    case 2: each(std::integral_constant<uint32_t, 2>()); break;
    case 4: each(std::integral_constant<uint32_t, 4>()); break;
    default: each(std::integral_constant<uint32_t, 8>()); break;
  }
  return true;
}

bool MemoryManager::host_store_batch(const uint64_t* addrs, size_t count, uint32_t size, const uint64_t* vals) {
  if (spec_) [[unlikely]] spec_write_each(addrs, count, size);
  HostHit h;
  if (!host_batch_hit(addrs, count, size, /*store=*/true, &h)) return false;
  const auto each = [&](auto width) {
    constexpr uint32_t kSize = decltype(width)::value;
    for (size_t i = 0; i < count; ++i) store_at(h.host + (addrs[i] - h.base), kSize, vals[i]);
  };
  switch (size) {
    case 1: each(std::integral_constant<uint32_t, 1>()); break;
    case 2: each(std::integral_constant<uint32_t, 2>()); break;
    case 4: each(std::integral_constant<uint32_t, 4>()); break;
    default: each(std::integral_constant<uint32_t, 8>()); break;
  }
  return true;
}

void MemoryManager::batch_load(const BatchWindow& window, const uint64_t* addrs, size_t count, uint32_t size, uint64_t* out) const {
  if (spec_) [[unlikely]] spec_read_each(addrs, count, size);
  load_batch_in(*static_cast<const Allocation*>(window.alloc), window.base, addrs, count, size, out);
}

void MemoryManager::batch_store(const BatchWindow& window, const uint64_t* addrs, size_t count, uint32_t size, const uint64_t* vals,
                                size_t* failed_at) {
  if (spec_) [[unlikely]] spec_write_each(addrs, count, size);
  store_batch_in(const_cast<Allocation&>(*static_cast<const Allocation*>(window.alloc)), window.base, addrs, count, size, vals, failed_at);
}

MemoryManager::Allocation& MemoryManager::resolve_mut(uint64_t addr, uint64_t len, const char* op,
                                                      uint64_t* base_out) {
  return const_cast<Allocation&>(resolve(addr, len, op, base_out, /*writing=*/true));
}

uint8_t* MemoryManager::materialize(Allocation& a, uint64_t chunk_idx) {
  // A chunk becomes real on the first write that needs its bytes: from nothing,
  // which reads as zero, or from a uniform chunk, which reads as its byte. Two
  // threads can race here; the loser gives its copy back and uses the winner's,
  // so the pointer a reader sees is always the one that stays -- and a reader
  // that saw the tag read the same byte the real chunk starts with. The backing
  // hands chunks out zeroed, from the heap or, past its RAM limit, from disk.
  uint8_t* expected = a.chunks[chunk_idx].load(std::memory_order_acquire);
  while (!expected || is_uniform(expected)) {
    uint8_t* fresh = backing::acquire();
    const bool wide = expected && uniform_byte(expected);
    if (wide) std::memset(fresh, uniform_byte(expected), kChunkSize);
    if (a.chunks[chunk_idx].compare_exchange_strong(expected, fresh, std::memory_order_acq_rel))
      return fresh;
    backing::release(fresh, wide ? backing::kAllBytesDirty : 0);
  }
  return expected;
}

// A device store, atomic or copy into memory registered read-only. The card faults the kernel and
// the context ends (cudaErrorLaunchFailure), so this is a trap, not a bad pointer.
[[noreturn]] static void throw_read_only_host_write(uint64_t addr, uint64_t len) {
  throw Error::make(Err::Trap, "write of ", len, " bytes at ", Hex{addr},
                    " to host memory registered with cudaHostRegisterReadOnly");
}

void MemoryManager::fill(uint64_t dst, const uint8_t* pattern, uint32_t pattern_len, uint64_t len) {
  if (spec_) [[unlikely]] spec_write(dst, len);
  if (len == 0) return;
  // A range over several mappings is filled a mapping at a time, the pattern's phase running on (#686).
  if (const uint64_t head = mapped_run(dst, len)) {
    fill(dst, pattern, pattern_len, head);
    std::vector<uint8_t> rotated(pattern_len);
    for (uint32_t i = 0; i < pattern_len; ++i) rotated[i] = pattern[(i + head) % pattern_len];
    fill(dst + head, rotated.data(), pattern_len, len - head);
    return;
  }
  if (memo_sink_) memo_sink_->on_fill(dst, pattern, pattern_len, len);
  VGPU_MEM_TRACE('Z', dst, len);
  // Host memory mapped here is filled where it is, the pattern's phase
  // running on across pieces.
  if (std::vector<HostPiece> pieces; host_pieces(dst, len, &pieces, true)) {
    for (const HostPiece& p : pieces)
      for (uint64_t i = 0; i < p.len; ++i) p.host[i] = pattern[(p.offset + i) % pattern_len];
    return;
  }
  uint64_t base = 0;
  Allocation& a = resolve_mut(dst, len, "device memory fill", &base);
  bool all_zero = true;
  for (uint32_t i = 0; i < pattern_len; ++i)
    if (pattern[i] != 0) all_zero = false;
  uint64_t off = dst - base;
  uint64_t done = 0;  // bytes filled so far; fixes the pattern's phase
  while (len > 0) {
    uint64_t chunk_idx = off / kChunkSize;
    uint64_t chunk_off = off % kChunkSize;
    uint64_t n = std::min(len, kChunkSize - chunk_off);
    uint8_t* chunk = a.chunks[chunk_idx].load(std::memory_order_acquire);
    if (pattern_len == 1 && chunk_off == 0 && n == kChunkSize && !a.external) {
      // A whole chunk of one byte is that byte: no RAM, no disk. Whatever it
      // held goes back to the backing, and zero is simply untouched memory.
      // Host calls do not run beside kernels -- launches are synchronous -- so
      // nothing is reading the chunk being replaced.
      uint8_t* old = a.chunks[chunk_idx].exchange(pattern[0] ? uniform_chunk(pattern[0]) : nullptr,
                                                  std::memory_order_acq_rel);
      if (old && !is_uniform(old)) backing::release(old);
    } else if (pattern_len == 1 && is_uniform(chunk) && uniform_byte(chunk) == pattern[0]) {
      // Already that byte throughout.
    } else if (chunk || !all_zero) {
      // Zeroing a chunk that was never touched is a no-op that would otherwise
      // cost 64 KiB of host RAM to express.
      if (!chunk || is_uniform(chunk)) chunk = materialize(a, chunk_idx);
      if (pattern_len == 1) {
        std::memset(chunk + chunk_off, pattern[0], static_cast<size_t>(n));
      } else {
        // The pattern repeats with its own length, so write one period at the right phase and
        // double it with memcpy rather than taking a remainder per byte.
        uint8_t* p = chunk + chunk_off;
        const uint64_t first = std::min<uint64_t>(n, pattern_len);
        for (uint64_t i = 0; i < first; ++i) p[i] = pattern[(done + i) % pattern_len];
        for (uint64_t filled = first; filled < n;) {
          const uint64_t c = std::min(filled, n - filled);
          std::memcpy(p + filled, p, static_cast<size_t>(c));
          filled += c;
        }
      }
    }
    off += n;
    done += n;
    len -= n;
  }
}

uint64_t MemoryManager::resident_bytes() const {
  SharedGuard table_guard(table_lock_.get());
  uint64_t chunks = 0;
  for (const auto& [base, a] : live_) {
    (void)base;
    if (!a.chunks) continue;
    for (size_t i = 0; i < a.chunk_count; ++i) {
      const uint8_t* c = a.chunks[i].load(std::memory_order_relaxed);
      if (c && !is_uniform(c)) ++chunks;
    }
  }
  return chunks * kChunkSize;
}

void MemoryManager::write(uint64_t dst, const void* src, uint64_t len) {
  if (spec_) [[unlikely]] spec_write(dst, len);
  if (len == 0) return;
  // A range over several mappings is written a mapping at a time (#686).
  if (src)
    if (const uint64_t head = mapped_run(dst, len)) {
      write(dst, src, head);
      write(dst + head, static_cast<const uint8_t*>(src) + head, len - head);
      return;
    }
  if (memo_sink_) memo_sink_->on_write(dst, src, len);
  VGPU_MEM_TRACE('W', dst, len);
  if (host_maps_ && host_maps_->may_contain(dst)) {
    if (HostHit h; lookup_host(dst, len, &h)) {
      if (h.read_only) throw_read_only_host_write(dst, len);
      std::memcpy(h.host + (dst - h.base), src, len);
      return;
    }
  }
  if (std::vector<HostPiece> pieces; src && host_pieces(dst, len, &pieces, true)) {
    for (const HostPiece& p : pieces) std::memcpy(p.host, static_cast<const uint8_t*>(src) + p.offset, p.len);
    return;
  }
  // A null host buffer would be dereferenced by the memcpy below and take the
  // process down with a signal, losing the diagnosis. Saying which argument was
  // null is the whole point of running on a simulator.
  if (!src)
    throw Error::make(Err::InvalidPointer,
                      "device memory write from a NULL host pointer (", len, " bytes to ",
                      Hex{dst}, ")");
  uint64_t base = 0;
  Allocation& a = const_cast<Allocation&>(resolve_bulk(dst, len, "device memory write", &base, /*writing=*/true));
  const uint8_t* s = static_cast<const uint8_t*>(src);
  uint64_t off = dst - base;
  while (len > 0) {
    uint64_t chunk_idx = off / kChunkSize;
    uint64_t chunk_off = off % kChunkSize;
    uint64_t n = std::min(len, kChunkSize - chunk_off);
    uint8_t* chunk = a.chunks[chunk_idx].load(std::memory_order_acquire);
    // Writing a uniform chunk's own byte changes nothing, and must not turn
    // 64 KiB of nothing into a chunk: a stress test rewrites its fill pattern.
    if (!(is_uniform(chunk) && all_bytes(s, n, uniform_byte(chunk)))) {
      if (!chunk || is_uniform(chunk)) chunk = materialize(a, chunk_idx);
      std::memcpy(chunk + chunk_off, s, n);
    }
    s += n;
    off += n;
    len -= n;
  }
}

bool MemoryManager::write_parallel_ok(uint64_t dst, uint64_t len) const {
  if (!len || spec_ || memo_sink_ || card_resident_.load(std::memory_order_relaxed) > 0) return false;
  if (host_maps_ && (host_maps_->may_contain(dst) || host_maps_->may_contain(dst + len - 1))) return false;
  if (mapped_run(dst, len) || !batch_faults_clear(true)) return false;
  uint64_t base = 0;
  return find_ordinary(dst, len, &base) != nullptr;
}

bool MemoryManager::host_pieces(uint64_t addr, uint64_t len, std::vector<HostPiece>* pieces,
                                bool for_write) const {
  if (!host_maps_ || !host_maps_->may_contain(addr)) return false;
  std::lock_guard<std::mutex> lock(host_maps_->mu);
  pieces->clear();
  for (uint64_t at = addr, left = len; left;) {
    const HostMap* m = find_host_map_locked(at, 1);
    if (!m) return false;
    if (for_write && m->read_only) throw_read_only_host_write(at, left);
    const uint64_t n = std::min(left, m->base + m->len - at);
    pieces->push_back({m->host + (at - m->base), at - addr, n});
    at += n;
    left -= n;
  }
  host_maps_->touched.store(true, std::memory_order_relaxed);
  return true;
}

uint64_t MemoryManager::fresh_generation() {
  static std::atomic<uint64_t> counter{0};
  return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

MemoryManager::HostMaps::HostMaps() : gen(MemoryManager::fresh_generation()) {}

namespace {
std::atomic<bool> g_host_lookup_cache{[] {
  const char* e = std::getenv("VGPU_HOSTMAP_CACHE");
  return !(e && e[0] == '0' && e[1] == 0);
}()};
}  // namespace

void MemoryManager::set_host_lookup_cache(bool on) { g_host_lookup_cache.store(on, std::memory_order_relaxed); }

bool MemoryManager::lookup_host(uint64_t addr, uint64_t len, HostHit* out) const {
  if (!lookup_host_core(addr, len, out)) return false;
  if (!host_maps_->touched.load(std::memory_order_relaxed)) host_maps_->touched.store(true, std::memory_order_relaxed);
  return true;
}

bool MemoryManager::lookup_host_core(uint64_t addr, uint64_t len, HostHit* out) const {
  if (!g_host_lookup_cache.load(std::memory_order_relaxed)) {   // VGPU_HOSTMAP_CACHE=0: the table, under its mutex, every time
    std::lock_guard<std::mutex> lock(host_maps_->mu);
    const HostMap* m = find_host_map_locked(addr, len);
    if (!m) return false;
    *out = HostHit{m->host, m->base, m->len, m->read_only};
    return true;
  }
  struct Entry {
    const HostMaps* owner = nullptr;
    uint64_t gen = 0;
    HostHit hit{};
  };
  thread_local Entry cache[4];
  thread_local unsigned next = 0;
  const uint64_t g = host_maps_->gen.load(std::memory_order_acquire);
  for (const Entry& e : cache)
    if (e.owner == host_maps_.get() && e.gen == g && addr >= e.hit.base && addr + len <= e.hit.base + e.hit.len) {
      *out = e.hit;
      return true;
    }
  std::lock_guard<std::mutex> lock(host_maps_->mu);
  const HostMap* m = find_host_map_locked(addr, len);
  if (!m) return false;
  *out = HostHit{m->host, m->base, m->len, m->read_only};
  cache[next++ % 4] = Entry{host_maps_.get(), host_maps_->gen.load(std::memory_order_relaxed), *out};
  return true;
}

const MemoryManager::HostMap* MemoryManager::find_host_map_locked(uint64_t addr,
                                                                   uint64_t len) const {
  if (!host_maps_) return nullptr;
  for (const HostMap& m : host_maps_->maps)
    if (addr >= m.base && addr + len <= m.base + m.len) return &m;
  return nullptr;
}

void MemoryManager::map_host(uint64_t addr, void* host, uint64_t len, bool read_only) {
  std::lock_guard<std::mutex> lock(host_maps_->mu);
  host_maps_->maps.push_back(HostMap{addr, len, static_cast<uint8_t*>(host), read_only});
  // The allocator hands freed host addresses out again, so an old record of a
  // free at this address now describes someone else's live buffer.
  std::erase_if(host_maps_->retired, [&](const HostMap& r) {
    return r.base < addr + len && addr < r.base + r.len;
  });
  if (addr < host_maps_->lo.load(std::memory_order_relaxed))
    host_maps_->lo.store(addr, std::memory_order_relaxed);
  if (addr + len > host_maps_->hi.load(std::memory_order_relaxed))
    host_maps_->hi.store(addr + len, std::memory_order_relaxed);
  if (addr < kDeviceVaEnd && addr + len > kDeviceVaBase)
    host_maps_->in_device_window.store(true, std::memory_order_relaxed);
  host_maps_->gen.store(fresh_generation(), std::memory_order_release);
}

void MemoryManager::unmap_host(uint64_t addr) {
  if (!host_maps_) return;
  std::lock_guard<std::mutex> lock(host_maps_->mu);
  auto& v = host_maps_->maps;
  for (size_t i = 0; i < v.size(); ++i)
    if (v[i].base == addr) {
      auto& retired = host_maps_->retired;
      if (retired.size() >= kRetiredHostMaps) retired.erase(retired.begin());
      retired.push_back(HostMap{v[i].base, v[i].len, nullptr});
      v.erase(v.begin() + static_cast<long>(i));
      host_maps_->unmaps.fetch_add(1, std::memory_order_relaxed);
      host_maps_->gen.store(fresh_generation(), std::memory_order_release);
      break;
    }
}

void MemoryManager::free_all() {
  if (memo_sink_) memo_sink_->on_poison("free_all");
  if (CardGate* gate = card_gate_.load(std::memory_order_acquire)) gate->before_free(UINT64_MAX);
  // The heap's blocks go in the sweep below with every other allocation; its
  // record of them, and the budget they held, go here.
  std::lock_guard<std::mutex> heap_guard(heap_->mu);
  heap_->used = 0;
  heap_->blocks.clear();
  heap_->strings.clear();   // the allocations go in the sweep below
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  // A reset takes mapped memory, reservations and handles with it, as it takes
  // allocations: nothing survives it on a real device either.
  maps_.clear();
  card_layout_gen_.fetch_add(1, std::memory_order_release);
  reserved_.clear();
  for (auto& [id, h] : handles_) used_ -= h.size;
  handles_.clear();

  // Exported allocations first: they are not in live_, and a reset takes them.
  while (true) {
    auto it = std::find_if(shared_.begin(), shared_.end(),
                           [](const auto& kv) { return kv.second.owner; });
    if (it == shared_.end()) break;
    used_ -= it->second.size;
    drop_shared(it);
  }
  std::vector<uint64_t> bases;
  bases.reserve(live_.size());
  for (const auto& [base, a] : live_) bases.push_back(base);
  for (uint64_t base : bases) free(base);
}

// ---- virtual memory management ------------------------------------------------
//
// Validation is CUDA's: sizes and addresses are multiples of the granularity,
// a mapping goes inside a reservation, and nothing overlaps.

namespace {
uint64_t round_up(uint64_t v, uint64_t to) { return (v + to - 1) / to * to; }
}  // namespace

uint64_t MemoryManager::reserve(uint64_t size, uint64_t alignment) {
  if (memo_sink_) memo_sink_->on_poison("reserve");
  ExclusiveGuard table_guard(table_lock_.get());
  if (size == 0 || size % kVmmGranularity)
    throw Error::make(Err::InvalidValue, "reserving ", size,
                      " bytes of address space: the size must be a non-zero multiple of the ",
                      kVmmGranularity, "-byte granularity");
  // Measured on an RTX 3060: every reservation lands on a 2 MiB boundary at least, whatever smaller
  // alignment was asked for; one that is not a power of two is refused, a larger one honoured.
  if (alignment & (alignment - 1))
    throw Error::make(Err::InvalidValue, "address space alignment ", alignment, " is not a power of two");
  if (alignment < kVmmGranularity) alignment = kVmmGranularity;
  const uint64_t base = round_up(next_va_, alignment);
  // Address space is this device's 1 TiB window; a reservation past it would
  // hand out addresses another device owns.
  if (base + size > va_base_ + kDeviceVaStride || base + size < base)
    throw Error::make(Err::OutOfMemory, "reserving ", size,
                      " bytes of address space would run past this device's window");
  next_va_ = base + size;
  high_water_va_ = next_va_;
  reserved_.emplace(base, Reservation{size});
  return base;
}

bool MemoryManager::vmm_range(uint64_t va, hostgpu::r36fw::VmmRange* out) const {   // (round 36 part C7, patch 0192)
  SharedGuard table_guard(table_lock_.get());
  auto r = reserved_.upper_bound(va);
  if (r == reserved_.begin() || va - (--r)->first >= r->second.size) return false;
  *out = {r->first, r->second.size, 0, 0, false};
  auto m = maps_.upper_bound(va);
  if (m != maps_.begin() && va - (--m)->first < m->second.size) {
    out->map_base = m->first;
    out->map_size = m->second.size;
    out->readable = m->second.readable;
  }
  return true;
}

bool MemoryManager::range_mapped(uint64_t va, uint64_t size) const {
  SharedGuard table_guard(table_lock_.get());
  auto after = maps_.lower_bound(va);
  if (after != maps_.end() && after->first < va + size) return true;
  if (after != maps_.begin()) {
    auto before = std::prev(after);
    if (va - before->first < before->second.size) return true;
  }
  return false;
}

bool MemoryManager::vmm_info(uint64_t va, VmmInfo* out) const {
  SharedGuard table_guard(table_lock_.get());
  const auto after_r = reserved_.upper_bound(va);
  if (after_r == reserved_.begin()) return false;
  const auto r = std::prev(after_r);
  if (va - r->first >= r->second.size) return false;
  *out = VmmInfo{};
  out->reserved_base = r->first;
  out->reserved_size = r->second.size;
  if (const auto after_m = maps_.upper_bound(va); after_m != maps_.begin()) {
    const auto m = std::prev(after_m);
    if (va - m->first < m->second.size) {
      out->mapped_base = m->first;
      out->mapped_size = m->second.size;
      out->mapping_id = m->second.id;
      out->handle = m->second.handle;
      out->accessible = m->second.readable || m->second.writable;
    }
  }
  return true;
}

void MemoryManager::address_free(uint64_t va, uint64_t size) {
  if (memo_sink_) memo_sink_->on_poison("address_free");
  ExclusiveGuard table_guard(table_lock_.get());
  auto it = reserved_.find(va);
  if (it == reserved_.end() || it->second.size != size)
    throw Error::make(Err::InvalidValue, "freeing address space at ", Hex{va}, " of ", size,
                      " bytes: no reservation of exactly that address and size");
  auto m = maps_.lower_bound(va);
  if (m != maps_.end() && m->first < va + size)
    throw Error::make(Err::InvalidValue, "freeing address space at ", Hex{va},
                      " while ", Hex{m->first}, " is still mapped (cuMemUnmap first)");
  reserved_.erase(it);
}

uint64_t MemoryManager::create_handle(uint64_t size, int shareable_types, bool compressible) {
  if (memo_sink_) memo_sink_->on_poison("create_handle");
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  if (size == 0 || size % kVmmGranularity)
    throw Error::make(Err::InvalidValue, "creating ", size,
                      " bytes of device memory: the size must be a non-zero multiple of the ",
                      kVmmGranularity, "-byte granularity");
  if (used_ + size > capacity_ || used_ + size < used_)
    throw Error::make(Err::OutOfMemory, "device out of memory: requested ", size, " bytes, ", used_,
                      " of ", capacity_, " bytes already in use");
  used_ += size;
  Handle h;
  h.size = size;
  h.types = shareable_types;
  h.compressible = compressible;
  h.mem.size = size;
  h.mem.chunk_count = static_cast<size_t>((size + kChunkSize - 1) / kChunkSize);
  h.mem.chunks = std::make_unique<std::atomic<uint8_t*>[]>(h.mem.chunk_count);
  const uint64_t id = next_handle_++;
  handles_.emplace(id, std::move(h));
  notify_usage();
  return id;
}

int MemoryManager::handle_types(uint64_t handle) const {
  SharedGuard table_guard(table_lock_.get());
  auto it = handles_.find(handle);
  if (it == handles_.end())
    throw Error::make(Err::InvalidValue, "no such memory handle: ", handle);
  return it->second.types;
}

bool MemoryManager::handle_compressible(uint64_t handle) const {
  SharedGuard table_guard(table_lock_.get());
  auto it = handles_.find(handle);
  if (it == handles_.end())
    throw Error::make(Err::InvalidValue, "no such memory handle: ", handle);
  return it->second.compressible;
}

// Moves a handle's memory into an anonymous file mapped shared, once. The chunks become pieces of
// that one mapping (Allocation::external), so reads, writes and kernels reach it as they reach any
// handle's memory, and a process that maps the file reaches the same bytes.
int MemoryManager::export_handle(uint64_t handle) {
  if (memo_sink_) memo_sink_->on_poison("export_handle");
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  auto it = handles_.find(handle);
  if (it == handles_.end())
    throw Error::make(Err::InvalidValue, "no such memory handle: ", handle);
  Handle& h = it->second;
  if (!(h.types & 1))
    throw Error::make(Err::InvalidValue, "exporting memory handle ", handle,
                      ", which was not created with a handle type to export it as");
  if (h.fd < 0) {
    const int fd = ::memfd_create("vgpu-vmm", MFD_CLOEXEC);
    if (fd < 0)
      throw Error::make(Err::Internal, "exporting a memory handle: memfd_create: ", std::strerror(errno));
    void* host = nullptr;
    if (::ftruncate(fd, static_cast<off_t>(h.size)) == 0) {
      host = ::mmap(nullptr, h.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (host == MAP_FAILED) host = nullptr;
    }
    if (!host) {
      const int err = errno;
      ::close(fd);
      throw Error::make(Err::Internal, "exporting a memory handle: could not map the file: ",
                        std::strerror(err));
    }
    // What is there now goes into the file; a file reads as zeros, so only what differs is written.
    Allocation& a = h.mem;
    for (size_t i = 0; i < a.chunk_count; ++i) {
      uint8_t* old = a.chunks[i].load(std::memory_order_acquire);
      uint8_t* dst = static_cast<uint8_t*>(host) + i * kChunkSize;
      const uint64_t n = std::min<uint64_t>(kChunkSize, h.size - i * kChunkSize);
      if (old && is_uniform(old)) {
        if (uniform_byte(old)) std::memset(dst, uniform_byte(old), n);
      } else if (old) {
        std::memcpy(dst, old, n);
        backing::release(old);
      }
      a.chunks[i].store(dst, std::memory_order_release);
    }
    a.external = static_cast<uint8_t*>(host);
    a.external_len = h.size;
    h.fd = fd;
  }
  const int out = ::dup(h.fd);
  if (out < 0)
    throw Error::make(Err::Internal, "exporting a memory handle: dup: ", std::strerror(errno));
  return out;
}

uint64_t MemoryManager::import_handle(int fd) {
  if (memo_sink_) memo_sink_->on_poison("import_handle");
  struct stat st;
  if (fd < 0 || ::fstat(fd, &st) != 0 || st.st_size <= 0)
    throw Error::make(Err::NotFound, "importing a memory handle: ", fd, " is not an exported handle");
  const uint64_t size = static_cast<uint64_t>(st.st_size);
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  if (size % kVmmGranularity)
    throw Error::make(Err::NotFound, "importing a memory handle: the file is ", size,
                      " bytes, not a whole number of the ", kVmmGranularity, "-byte granularity");
  if (used_ + size > capacity_ || used_ + size < used_)
    throw Error::make(Err::OutOfMemory, "device out of memory: requested ", size, " bytes, ", used_,
                      " of ", capacity_, " bytes already in use");
  void* host = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (host == MAP_FAILED)
    throw Error::make(Err::NotFound, "importing a memory handle: could not map ", fd, ": ", std::strerror(errno));
  const int keep = ::fcntl(fd, F_DUPFD_CLOEXEC, 0);   // the importer's own reference to the file
  used_ += size;
  Handle h;
  h.size = size;
  h.types = 1;
  h.fd = keep;
  h.mem.size = size;
  h.mem.chunk_count = static_cast<size_t>((size + kChunkSize - 1) / kChunkSize);
  h.mem.chunks = std::make_unique<std::atomic<uint8_t*>[]>(h.mem.chunk_count);
  for (size_t i = 0; i < h.mem.chunk_count; ++i)
    h.mem.chunks[i].store(static_cast<uint8_t*>(host) + i * kChunkSize, std::memory_order_relaxed);
  h.mem.external = static_cast<uint8_t*>(host);
  h.mem.external_len = size;
  const uint64_t id = next_handle_++;
  handles_.emplace(id, std::move(h));
  notify_usage();
  return id;
}

uint64_t MemoryManager::handle_size(uint64_t handle) const {
  SharedGuard table_guard(table_lock_.get());
  auto it = handles_.find(handle);
  if (it == handles_.end())
    throw Error::make(Err::InvalidValue, "no such memory handle: ", handle);
  return it->second.size;
}

void MemoryManager::retain_handle(uint64_t handle) {
  if (memo_sink_) memo_sink_->on_poison("retain_handle");
  ExclusiveGuard table_guard(table_lock_.get());
  auto it = handles_.find(handle);
  if (it == handles_.end())
    throw Error::make(Err::InvalidValue, "no such memory handle: ", handle);
  ++it->second.refs;
}

uint64_t MemoryManager::retain_handle_at(uint64_t va) {
  if (memo_sink_) memo_sink_->on_poison("retain_handle_at");
  ExclusiveGuard table_guard(table_lock_.get());
  auto mu = maps_.upper_bound(va);
  if (mu == maps_.begin()) return 0;
  auto prev = std::prev(mu);
  if (va - prev->first >= prev->second.size) return 0;
  const uint64_t handle = prev->second.handle;
  retain_handle(handle);
  return handle;
}

void MemoryManager::release_handle(uint64_t handle) {
  if (memo_sink_) memo_sink_->on_poison("release_handle");
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  auto it = handles_.find(handle);
  if (it == handles_.end())
    throw Error::make(Err::InvalidValue, "releasing memory handle ", handle,
                      ", which does not exist (already released?)");
  if (it->second.refs == 0)
    throw Error::make(Err::InvalidValue, "releasing memory handle ", handle,
                      ", which holds no references");
  --it->second.refs;
  collect_handle(handle);
}

void MemoryManager::collect_handle(uint64_t handle) {
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  auto it = handles_.find(handle);
  if (it == handles_.end() || it->second.refs || it->second.mapped) return;
  used_ -= it->second.size;
  handles_.erase(it);
  notify_usage();
}

void MemoryManager::map(uint64_t va, uint64_t size, uint64_t offset, uint64_t handle) {
  if (memo_sink_) memo_sink_->on_poison("map");
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  if (size == 0 || size % kVmmGranularity || va % kVmmGranularity)
    throw Error::make(Err::InvalidValue, "mapping ", size, " bytes at ", Hex{va},
                      ": the address and size must be multiples of the ", kVmmGranularity,
                      "-byte granularity");
  // cuMemMap documents that the offset into the handle must be zero.
  if (offset != 0)
    throw Error::make(Err::InvalidValue, "mapping at an offset of ", offset,
                      " bytes into a handle: cuMemMap takes an offset of 0");
  auto h = handles_.find(handle);
  if (h == handles_.end())
    throw Error::make(Err::InvalidValue, "mapping memory handle ", handle, ", which does not exist");
  if (size > h->second.size - offset)
    throw Error::make(Err::InvalidValue, "mapping ", size, " bytes of memory handle ", handle,
                      ", which holds ", h->second.size, " bytes");
  // Inside one reservation, and it must be.
  auto ru = reserved_.upper_bound(va);
  bool inside = false;
  if (ru != reserved_.begin()) {
    auto prev = std::prev(ru);
    inside = va - prev->first < prev->second.size && va + size <= prev->first + prev->second.size;
  }
  if (!inside)
    throw Error::make(Err::InvalidValue, "mapping ", size, " bytes at ", Hex{va},
                      ": the range is not inside one reservation (cuMemAddressReserve)");
  // Nothing else may be mapped there.
  auto after = maps_.lower_bound(va);
  if (after != maps_.end() && after->first < va + size)
    throw Error::make(Err::InvalidValue, "mapping ", size, " bytes at ", Hex{va},
                      ": ", Hex{after->first}, " is already mapped");
  if (after != maps_.begin()) {
    auto before = std::prev(after);
    if (va - before->first < before->second.size)
      throw Error::make(Err::InvalidValue, "mapping ", size, " bytes at ", Hex{va},
                        ": it overlaps the mapping at ", Hex{before->first});
  }
  static std::atomic<uint64_t> next_mapping_id{1};
  Mapping mapping{size, offset, handle, false, false};
  mapping.id = next_mapping_id.fetch_add(1, std::memory_order_relaxed);
  maps_.emplace(va, mapping);
  card_layout_gen_.fetch_add(1, std::memory_order_release);
  ++h->second.mapped;
}

// The card copy of the mappings in [va, va + size) (turbo mode, section 25) goes before the mapping does: what only the card holds comes back into the handle's
// memory, which outlives the mapping and may be mapped again elsewhere, and the gate drops its entry for the address (a later mapping there is another record).
// Called with no table lock held: the gate's pulls write through resolve(). `pull`: false when only the entry is dropped (nothing is read).
void MemoryManager::card_release_mappings(uint64_t va, uint64_t size, bool pull) {
  CardGate* gate = card_gate_.load(std::memory_order_acquire);
  if (!gate) return;
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  {
    SharedGuard table_guard(table_lock_.get());
    for (auto it = maps_.lower_bound(va); it != maps_.end() && it->first < va + size; ++it) spans.emplace_back(it->first, it->second.size);
  }
  for (const auto& [a, n] : spans) {
    if (pull && card_resident_.load(std::memory_order_relaxed) > 0) gate->before_access(a, n, false);
    gate->before_free(a);
  }
}

void MemoryManager::unmap(uint64_t va, uint64_t size) {
  if (memo_sink_) memo_sink_->on_poison("unmap");
  card_release_mappings(va, size, true);
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  // The range is whole mappings, one after another: a program that maps a
  // pool a chunk at a time (ggml's VMM pool) unmaps it all in one call.
  std::vector<uint64_t> handles;
  uint64_t at = va;
  while (size && at < va + size) {
    auto it = maps_.find(at);
    if (it == maps_.end() || at + it->second.size > va + size)
      throw Error::make(Err::InvalidValue, "unmapping ", size, " bytes at ", Hex{va},
                        ": no mapping of exactly that address and size (a range is whole mappings, and no mapping ",
                        it == maps_.end() ? "starts at " : "ends where the range does at ", Hex{at}, ")");
    handles.push_back(it->second.handle);
    at += it->second.size;
  }
  if (handles.empty())
    throw Error::make(Err::InvalidValue, "unmapping ", size, " bytes at ", Hex{va}, ": no mapping of exactly that address and size");
  for (uint64_t a = va; a < va + size;) {
    auto it = maps_.find(a);
    a += it->second.size;
    maps_.erase(it);
  }
  card_layout_gen_.fetch_add(1, std::memory_order_release);
  for (uint64_t handle : handles) {
    auto h = handles_.find(handle);
    if (h != handles_.end() && h->second.mapped) --h->second.mapped;
    collect_handle(handle);
  }
}

void MemoryManager::set_access(uint64_t va, uint64_t size, bool readable, bool writable) {
  if (memo_sink_) memo_sink_->on_poison("set_access");
  // A mapping that stops being readable and writable keeps nothing on the card that only the card holds (the gate's pulls write through the mapping).
  if (!(readable && writable)) card_release_mappings(va, size, true);
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  if (size == 0 || size % kVmmGranularity || va % kVmmGranularity)
    throw Error::make(Err::InvalidValue, "granting access to ", size, " bytes at ", Hex{va},
                      ": the address and size must be multiples of the ", kVmmGranularity,
                      "-byte granularity");
  // Every byte of the range has to be mapped: granting access to address space
  // with nothing behind it would leave a pointer that faults on first use.
  uint64_t at = va;
  while (at < va + size) {
    auto it = maps_.find(at);
    if (it == maps_.end() || it->second.size > va + size - at)
      throw Error::make(Err::InvalidValue, "granting access to ", size, " bytes at ", Hex{va},
                        ": ", Hex{at}, " is not the start of a mapping inside that range");
    it->second.readable = readable;
    it->second.writable = writable;
    it->second.read_mask = readable ? 0xffffffffu : 0;   // every device alike: not restricted
    it->second.write_mask = writable ? 0xffffffffu : 0;
    it->second.restricted = false;
    at += it->second.size;
  }
}

void MemoryManager::set_access_for(uint64_t va, uint64_t size, const DeviceAccess* d, size_t count, int device_count) {
  if (memo_sink_) memo_sink_->on_poison("set_access");
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  if (size == 0 || size % kVmmGranularity || va % kVmmGranularity)
    throw Error::make(Err::InvalidValue, "granting access to ", size, " bytes at ", Hex{va},
                      ": the address and size must be multiples of the ", kVmmGranularity,
                      "-byte granularity");
  for (uint64_t at = va; at < va + size;) {
    auto it = maps_.find(at);
    if (it == maps_.end() || it->second.size > va + size - at)
      throw Error::make(Err::InvalidValue, "granting access to ", size, " bytes at ", Hex{va},
                        ": ", Hex{at}, " is not the start of a mapping inside that range");
    at += it->second.size;
  }
  const uint32_t all = device_count >= 32 ? 0xffffffffu : ((1u << device_count) - 1);
  for (uint64_t at = va; at < va + size;) {
    Mapping& m = maps_.find(at)->second;
    for (size_t i = 0; i < count; ++i) {
      const uint32_t bit = 1u << d[i].dev;
      m.read_mask = d[i].readable || d[i].writable ? (m.read_mask | bit) : (m.read_mask & ~bit);
      m.write_mask = d[i].writable ? (m.write_mask | bit) : (m.write_mask & ~bit);
    }
    m.readable = m.read_mask != 0;
    m.writable = m.write_mask != 0;
    // Uniform when every device has the same answer for reading and for writing: then the flags above are the whole story.
    const bool uniform_r = m.read_mask == 0 || (m.read_mask & all) == all;
    const bool uniform_w = m.write_mask == 0 || (m.write_mask & all) == all;
    m.restricted = !(uniform_r && uniform_w);
    at += m.size;
  }
}

bool MemoryManager::access_for(uint64_t va, int dev, bool* readable, bool* writable) const {
  SharedGuard table_guard(table_lock_.get());
  auto mu = maps_.upper_bound(va);
  if (mu == maps_.begin()) return false;
  auto prev = std::prev(mu);
  if (va - prev->first >= prev->second.size) return false;
  const Mapping& m = prev->second;
  // Uniform mapping: every device has the mapping's flags. Restricted: the masks say.
  const bool r = m.restricted ? ((m.read_mask >> dev) & 1) : m.readable;
  const bool w = m.restricted ? ((m.write_mask >> dev) & 1) : m.writable;
  if (readable) *readable = r;
  if (writable) *writable = w;
  return true;
}

bool MemoryManager::access_at(uint64_t va, bool* readable, bool* writable) const {
  SharedGuard table_guard(table_lock_.get());
  auto mu = maps_.upper_bound(va);
  if (mu == maps_.begin()) return false;
  auto prev = std::prev(mu);
  if (va - prev->first >= prev->second.size) return false;
  if (readable) *readable = prev->second.readable;
  if (writable) *writable = prev->second.writable;
  return true;
}

// ---- memory another process can map -------------------------------------------

uint64_t MemoryManager::share(uint64_t ptr, const std::string& path) {
  if (memo_sink_) memo_sink_->on_poison("share");
  // The exported file is the allocation from here on: whatever only the card holds comes back first.
  // (the allocation leaves live_ below, for a file: the gate drops what it tracks of it as well)
  if (CardGate* gate = card_gate_.load(std::memory_order_acquire)) {
    if (card_resident_.load(std::memory_order_relaxed) > 0) gate->before_access(ptr, UINT64_MAX / 2, false);
    gate->before_free(ptr);
  }
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  if (const auto it = shared_.find(ptr); it != shared_.end()) return it->second.size;
  const auto live = live_.find(ptr);
  if (live == live_.end())
    throw Error::make(Err::InvalidPointer, "sharing device pointer ", Hex{ptr},
                      " that is not the base of a live allocation");
  const uint64_t size = live->second.size;
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
  if (fd < 0)
    throw Error::make(Err::Internal, "sharing device memory: could not create ", path, ": ",
                      std::strerror(errno));
  // Sparse: the file is as large as the allocation, and costs only the pages
  // that are written -- the same property the sparse chunks have.
  void* host = nullptr;
  if (::ftruncate(fd, static_cast<off_t>(size)) == 0) {
    host = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (host == MAP_FAILED) host = nullptr;
  }
  const int err = errno;
  ::close(fd);
  if (!host) {
    ::unlink(path.c_str());
    throw Error::make(Err::Internal, "sharing device memory: could not map ", path, ": ",
                      std::strerror(err));
  }
  // Move what is there now, then let the allocation's chunks go: from here on
  // the file is the memory, at the same device address. The new file reads
  // as zeros, so only chunks that hold something else are copied: writing the
  // zeros of chunks never touched would make every page of a sparse file
  // real (a 1 GiB NVSHMEM heap filled a 2.4 GiB tmpfs that way).
  for (uint64_t off = 0; off < size; off += kChunkSize) {
    const uint8_t* chunk = live->second.chunks[off / kChunkSize].load(std::memory_order_acquire);
    if (!chunk || (is_uniform(chunk) && uniform_byte(chunk) == 0)) continue;
    read_chunks(live->second, off, static_cast<uint8_t*>(host) + off, std::min(kChunkSize, size - off));
  }
  live_.erase(live);
  card_layout_gen_.fetch_add(1, std::memory_order_release);
  map_host(ptr, host, size);
  shared_[ptr] = SharedRegion{ptr, size, host, path, /*owner=*/true};
  return size;
}

bool MemoryManager::is_shared(uint64_t ptr) const {
  SharedGuard table_guard(table_lock_.get());
  return shared_.count(ptr) != 0;
}

uint64_t MemoryManager::adopt(const std::string& path, uint64_t size) {
  if (memo_sink_) memo_sink_->on_poison("adopt");
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  const int fd = ::open(path.c_str(), O_RDWR);
  if (fd < 0)
    throw Error::make(Err::InvalidValue, "opening shared device memory ", path, ": ",
                      std::strerror(errno));
  void* host = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  const int err = errno;
  ::close(fd);
  if (host == MAP_FAILED)
    throw Error::make(Err::Internal, "mapping shared device memory ", path, ": ",
                      std::strerror(err));
  // An address of this device's own, never reused, so the imported buffer can
  // never be confused with a local allocation -- present or freed.
  const uint64_t va = next_va_;
  next_va_ += (size + kAllocAlign - 1) / kAllocAlign * kAllocAlign;
  high_water_va_ = next_va_;
  map_host(va, host, size);
  shared_[va] = SharedRegion{va, size, host, path, /*owner=*/false};
  return va;
}

bool MemoryManager::unlink_shared(uint64_t ptr) {
  if (memo_sink_) memo_sink_->on_poison("unlink_shared");
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  const auto it = shared_.find(ptr);
  if (it == shared_.end() || !it->second.owner) return false;
  ::unlink(it->second.path.c_str());
  return true;
}

void MemoryManager::abandon(uint64_t va) {
  if (memo_sink_) memo_sink_->on_poison("abandon");
  ExclusiveGuard table_guard(table_lock_.get());
  card_blocker_gen_.fetch_add(1, std::memory_order_release);   // (patch 0184)
  const auto it = shared_.find(va);
  if (it == shared_.end() || it->second.owner)
    throw Error::make(Err::InvalidPointer, "closing shared device memory at ", Hex{va},
                      ": this process did not map it from another");
  drop_shared(it);
}

void MemoryManager::drop_shared(std::map<uint64_t, SharedRegion>::iterator it) {
  unmap_host(it->second.va);
  ::munmap(it->second.host, it->second.size);
  if (it->second.owner) ::unlink(it->second.path.c_str());
  shared_.erase(it);
}

uint8_t* MemoryManager::host_address(uint64_t addr, uint64_t len) const {
  if (spec_) [[unlikely]] spec_write(addr, len);
  if (!host_maps_->may_contain(addr)) return nullptr;
  HostHit h;
  if (!lookup_host(addr, len, &h)) return nullptr;
  // The one caller that gets a pointer to write through is an atomic.
  if (h.read_only) throw_read_only_host_write(addr, len);
  return h.host + (addr - h.base);
}

std::vector<MemoryManager::HostSpan> MemoryManager::host_spans() const {
  std::vector<HostSpan> out;
  std::lock_guard<std::mutex> lock(host_maps_->mu);
  for (const HostMap& m : host_maps_->maps) out.push_back(HostSpan{m.base, m.len, m.host, m.read_only});
  return out;
}

uint64_t MemoryManager::host_unmaps() const { return host_maps_->unmaps.load(std::memory_order_relaxed); }

bool MemoryManager::is_host_mapped(uint64_t addr) const {
  // Nothing mapped near it: no lock, as before any buffer was mapped at all.
  if (!host_maps_->may_contain(addr)) return false;
  HostHit h;
  return lookup_host(addr, 1, &h);
}

void MemoryManager::read(uint64_t src, void* dst, uint64_t len) const {
  if (spec_) [[unlikely]] spec_read(src, len);
  if (len == 0) return;
  // A range over several mappings is read a mapping at a time (#686).
  if (dst)
    if (const uint64_t head = mapped_run(src, len)) {
      read(src, dst, head);
      read(src + head, static_cast<uint8_t*>(dst) + head, len - head);
      return;
    }
  VGPU_MEM_TRACE('R', src, len);
  // Managed memory is the caller's own buffer; there is no chunk table to walk.
  if (host_maps_ && host_maps_->may_contain(src)) {
    if (HostHit h; lookup_host(src, len, &h)) {
      std::memcpy(dst, h.host + (src - h.base), len);
      return;
    }
  }
  if (std::vector<HostPiece> pieces; dst && host_pieces(src, len, &pieces)) {
    for (const HostPiece& p : pieces) std::memcpy(static_cast<uint8_t*>(dst) + p.offset, p.host, p.len);
    return;
  }
  if (!dst)
    throw Error::make(Err::InvalidPointer,
                      "device memory read into a NULL host pointer (", len, " bytes from ",
                      Hex{src}, ")");
  uint64_t base = 0;
  const Allocation& a = resolve_bulk(src, len, "device memory read", &base, /*writing=*/false);
  uint8_t* d = static_cast<uint8_t*>(dst);
  read_chunks(a, src - base, d, len);
  if (any_stuck()) access_fault_->on_read(src - va_base_, d, len);
  // Only copies read device memory in bulk -- kernels read it a scalar at a
  // time -- so this is where a fault armed on copies is taken.
  if (access_fault_ && access_fault_->copy_pending &&
      __atomic_load_n(access_fault_->copy_pending, __ATOMIC_RELAXED))
    access_fault_->on_copy(src, d, len);
}

namespace {
// The first `size` (1, 2, 4 or 8) bytes of a word, with the size a constant in each case: a memcpy of a size known only at run time
// is a call into libc, and into the fortified __memcpy_chk when the other end is a local object (a call costs more than the copy).
inline void word_to(uint8_t* d, uint64_t v, uint32_t size) {
  switch (size) {
    case 1: __builtin_memcpy(d, &v, 1); break;
    case 2: __builtin_memcpy(d, &v, 2); break;
    case 4: __builtin_memcpy(d, &v, 4); break;
    default: __builtin_memcpy(d, &v, 8); break;
  }
}
inline uint64_t word_from(const uint8_t* s, uint32_t size) {
  uint64_t v = 0;
  switch (size) {
    case 1: __builtin_memcpy(&v, s, 1); break;
    case 2: __builtin_memcpy(&v, s, 2); break;
    case 4: __builtin_memcpy(&v, s, 4); break;
    default: __builtin_memcpy(&v, s, 8); break;
  }
  return v;
}
// A run's bytes between chunk memory and a buffer, as relaxed atomics: an
// element (`unit` bytes, aligned) at a time up to an 8-byte boundary, whole
// words -- which never split an aligned element -- and elements again.
void run_out(const uint8_t* c, uint8_t* d, uint64_t n, uint32_t unit) {
  uint64_t i = 0;
  for (; i < n && reinterpret_cast<uintptr_t>(c + i) % 8; i += unit) word_to(d + i, load_at(c + i, unit), unit);
  for (; i + 8 <= n; i += 8) {
    const uint64_t v = relaxed_load<uint64_t>(c + i);
    __builtin_memcpy(d + i, &v, 8);
  }
  for (; i < n; i += unit) word_to(d + i, load_at(c + i, unit), unit);
}
void run_in(uint8_t* c, const uint8_t* s, uint64_t n, uint32_t unit) {
  auto one = [&](uint64_t i, uint32_t size) { store_at(c + i, size, word_from(s + i, size)); };
  uint64_t i = 0;
  for (; i < n && reinterpret_cast<uintptr_t>(c + i) % 8; i += unit) one(i, unit);
  for (; i + 8 <= n; i += 8) one(i, 8);
  for (; i < n; i += unit) one(i, unit);
}
}  // namespace

// The ordinary allocation holding [addr, addr + len), or null. Mapped
// (cuMemMap) ranges are not in live_, so they are never found here.
const MemoryManager::Allocation* MemoryManager::run_allocation(uint64_t addr, uint64_t len, uint32_t unit,
                                                               uint64_t* base, uint8_t* hint) const {
  if (unit != 1 && unit != 2 && unit != 4 && unit != 8) return nullptr;
  // A fault armed for loads or stores, or stuck cells, change what an access returns or stores, and
  // load_scalar / store_scalar apply them; the runtime attaches its faults to every device, so it is
  // whether one is armed that counts, not whether any is attached (as load_quad decides).
  const auto armed = [](const uint64_t* pending) { return pending && __atomic_load_n(pending, __ATOMIC_RELAXED); };
  if (access_fault_ && (armed(access_fault_->stuck_pending) || armed(access_fault_->load_pending) ||
                        armed(access_fault_->store_pending)))
    return nullptr;
  // (`unit` is a power of two here: a mask where it was two divisions.)
  if (((addr | len) & (unit - 1)) || (host_maps_ && host_maps_->may_contain(addr))) return nullptr;
  if (const Allocation* a = find_ordinary(addr, len, base, hint)) return a;
  SharedGuard table_guard(table_lock_.get());
  auto up = live_.upper_bound(addr);
  if (up == live_.begin()) return nullptr;
  auto prev = std::prev(up);
  *base = prev->first;
  if (addr - *base >= prev->second.size || len > prev->second.size - (addr - *base)) return nullptr;
  if (prev->second.card_valid.load(std::memory_order_relaxed) != 0) return nullptr;
  return &prev->second;
}

bool MemoryManager::load_run(uint64_t addr, void* dst, uint64_t len, uint32_t unit, uint8_t* hint) const {
  if (spec_) [[unlikely]] spec_read(addr, len);
  if (len == 0) return true;
  uint64_t base = 0;
  const Allocation* a = run_allocation(addr, len, unit, &base, hint);
  if (!a) return false;
  uint8_t* d = static_cast<uint8_t*>(dst);
  for (uint64_t off = addr - base; len > 0;) {
    const uint64_t n = std::min(len, kChunkSize - off % kChunkSize);
    const uint8_t* chunk = a->chunks[off / kChunkSize].load(std::memory_order_acquire);
    if (!chunk) std::memset(d, 0, n);   // untouched: reads zero
    else if (is_uniform(chunk)) std::memset(d, uniform_byte(chunk), n);
    else run_out(chunk + off % kChunkSize, d, n, unit);
    d += n;
    off += n;
    len -= n;
  }
  return true;
}

bool MemoryManager::store_run(uint64_t addr, const void* src, uint64_t len, uint32_t unit, uint8_t* hint) {
  if (spec_) [[unlikely]] spec_write(addr, len);
  if (len == 0) return true;
  uint64_t base = 0;
  auto* a = const_cast<Allocation*>(run_allocation(addr, len, unit, &base, hint));
  if (!a) return false;
  const uint8_t* s = static_cast<const uint8_t*>(src);
  for (uint64_t off = addr - base; len > 0;) {
    const uint64_t n = std::min(len, kChunkSize - off % kChunkSize);
    const uint64_t idx = off / kChunkSize;
    uint8_t* chunk = a->chunks[idx].load(std::memory_order_acquire);
    // As store_scalar: storing a uniform chunk's own byte changes nothing;
    // anything else makes the chunk real first.
    if (!(is_uniform(chunk) && all_bytes(s, n, uniform_byte(chunk)))) {
      if (!chunk || is_uniform(chunk)) chunk = materialize(*a, idx);
      run_in(chunk + off % kChunkSize, s, n, unit);
    }
    s += n;
    off += n;
    len -= n;
  }
  return true;
}

// The mapping that holds the whole run [addr, addr + len) of `unit`-byte elements, when each element is the relaxed atomic access of its width
// that load_scalar / store_scalar make there. False, having done nothing, for anything the lane-by-lane path must meet: a fault armed (as
// run_allocation declines it), a run that is misaligned, not wholly inside one mapping, or on host bytes that are not `unit`-aligned, and a store
// to a read-only mapping (which throws there).
bool MemoryManager::host_run_hit(uint64_t addr, uint64_t len, uint32_t unit, bool store, HostHit* h) const {
  if (!host_maps_ || !host_maps_->may_contain(addr) || (unit != 1 && unit != 2 && unit != 4 && unit != 8)) return false;
  if (((addr | len) & (unit - 1)) || access_faults_armed() || !lookup_host(addr, len, h)) return false;
  if (store && h->read_only) return false;
  return !((reinterpret_cast<uintptr_t>(h->host) + (addr - h->base)) & (unit - 1));
}

bool MemoryManager::load_host_run(uint64_t addr, void* dst, uint64_t len, uint32_t unit) const {
  HostHit h;
  if (len == 0 || !host_run_hit(addr, len, unit, /*store=*/false, &h)) return false;
  run_out(h.host + (addr - h.base), static_cast<uint8_t*>(dst), len, unit);
  return true;
}

bool MemoryManager::store_host_run(uint64_t addr, const void* src, uint64_t len, uint32_t unit) {
  if (spec_) [[unlikely]] spec_write(addr, len);
  HostHit h;
  if (len == 0 || !host_run_hit(addr, len, unit, /*store=*/true, &h)) return false;
  run_in(h.host + (addr - h.base), static_cast<const uint8_t*>(src), len, unit);
  return true;
}

// (cold and out of line: a large copy is rare beside the kernels' accesses, and its code stays out of the hot text, whose layout moves the
// interpreters' rows by a few percent at equal instructions)
[[gnu::cold, gnu::noinline]] bool MemoryManager::copy_to(MemoryManager& dst_mm, uint64_t dst, uint64_t src, uint64_t len) const {
  if (spec_ || dst_mm.spec_) [[unlikely]] (spec_ ? this : &dst_mm)->spec_refuse("a device-to-device copy during the launch");
  if (len == 0) return true;
  const uint64_t len_in = len;
  // read() takes a fault armed on copies and write() none; run_allocation declines the others (loads, stores, stuck cells).
  const auto armed = [](const uint64_t* pending) { return pending && __atomic_load_n(pending, __ATOMIC_RELAXED); };
  const auto copy_armed = [&](const MemoryManager& m) { return m.access_fault_ && armed(m.access_fault_->copy_pending); };
  if (copy_armed(*this) || copy_armed(dst_mm)) return false;
  // A managed or pinned buffer in a device window is host memory behind a lock; both ends are asked, as a range can start
  // outside the mapping and run into it.
  const auto host_in_reach = [len](const MemoryManager& m, uint64_t addr) {
    return m.host_maps_ && (m.host_maps_->may_contain(addr) || m.host_maps_->may_contain(addr + len - 1));
  };
  if (host_in_reach(*this, src) || host_in_reach(dst_mm, dst)) return false;
  uint64_t sbase = 0, dbase = 0;
  const Allocation* sa = run_allocation(src, len, 1, &sbase);
  Allocation* da = const_cast<Allocation*>(dst_mm.run_allocation(dst, len, 1, &dbase));
  if (!sa || !da || sa->external || da->external) return false;
  // Ranges of one allocation that overlap need the whole source read before the first byte is written.
  if (sa == da && src < dst + len && dst < src + len) return false;
  // What a chunk that reads as one byte (untouched: zero) is copied from. Per thread, and out of line from the stack: a
  // call whose chunks are all real never touches it.
  static thread_local uint8_t fill[kChunkSize];
  int filled = -1;
  uint64_t soff = src - sbase, doff = dst - dbase;
  while (len > 0) {
    const uint64_t n = std::min({len, kChunkSize - soff % kChunkSize, kChunkSize - doff % kChunkSize});
    const uint8_t* sc = sa->chunks[soff / kChunkSize].load(std::memory_order_acquire);
    const uint8_t* s;
    if (sc && !is_uniform(sc)) {
      s = sc + soff % kChunkSize;
    } else {
      const int byte = sc ? uniform_byte(sc) : 0;   // (untouched memory reads as zero)
      if (filled != byte) std::memset(fill, byte, kChunkSize), filled = byte;
      s = fill;
    }
    const uint64_t didx = doff / kChunkSize;
    uint8_t* dc = da->chunks[didx].load(std::memory_order_acquire);
    // As write(): a uniform chunk is not made real to be given its own byte again.
    if (!(is_uniform(dc) && all_bytes(s, n, uniform_byte(dc)))) {
      if (!dc || is_uniform(dc)) dc = dst_mm.materialize(*da, didx);
      std::memcpy(dc + doff % kChunkSize, s, n);
    }
    soff += n;
    doff += n;
    len -= n;
  }
  if (dst_mm.memo_sink_) dst_mm.memo_sink_->on_copy(dst, src, len_in);
  return true;
}

// (cold and out of line, as copy_to is: a library call's question, not a kernel's access)
[[gnu::cold, gnu::noinline]] bool MemoryManager::view_run(uint64_t addr, uint64_t len, std::vector<ViewPiece>* out) const {
  if (spec_ || len == 0 || !out) return false;
  const auto armed = [](const uint64_t* pending) { return pending && __atomic_load_n(pending, __ATOMIC_RELAXED); };
  if (access_fault_ && armed(access_fault_->copy_pending)) return false;   // (run_allocation declines loads, stores and stuck cells)
  if (host_maps_ && (host_maps_->may_contain(addr) || host_maps_->may_contain(addr + len - 1))) return false;
  uint64_t base = 0;
  const Allocation* a = run_allocation(addr, len, 1, &base);
  if (!a || a->external) return false;
  VGPU_MEM_TRACE('R', addr, len);
  out->clear();
  out->reserve(static_cast<size_t>(len / kChunkSize) + 2);
  for (uint64_t off = addr - base; len > 0;) {
    const uint64_t n = std::min(len, kChunkSize - off % kChunkSize);
    const uint8_t* chunk = a->chunks[off / kChunkSize].load(std::memory_order_acquire);
    if (!chunk) out->push_back({nullptr, n, 0});   // untouched: reads zero
    else if (is_uniform(chunk)) out->push_back({nullptr, n, uniform_byte(chunk)});
    else out->push_back({chunk + off % kChunkSize, n, 0});
    off += n;
    len -= n;
  }
  return true;
}

void MemoryManager::read_chunks(const Allocation& a, uint64_t off, uint8_t* d, uint64_t len) const {
  while (len > 0) {
    uint64_t chunk_idx = off / kChunkSize;
    uint64_t chunk_off = off % kChunkSize;
    uint64_t n = std::min(len, kChunkSize - chunk_off);
    const uint8_t* chunk = a.chunks[chunk_idx].load(std::memory_order_acquire);
    if (!chunk)
      std::memset(d, 0, n);  // untouched device memory reads as zero (documented)
    else if (is_uniform(chunk))
      std::memset(d, uniform_byte(chunk), n);
    else
      std::memcpy(d, chunk + chunk_off, n);
    d += n;
    off += n;
    len -= n;
  }
}

std::atomic<uint32_t>* MemoryManager::card_slot(uint64_t base) const {
  SharedGuard table_guard(table_lock_.get());
  const auto it = live_.find(base);
  if (it != live_.end()) return const_cast<std::atomic<uint32_t>*>(&it->second.card_valid);
  // A VMM mapping's address (turbo mode with VGPU_HOST_GPU_VMM): the count of its handle's memory, which is where the mapping's bytes are.
  if (const auto m = maps_.find(base); m != maps_.end())
    if (const auto h = handles_.find(m->second.handle); h != handles_.end())
      return const_cast<std::atomic<uint32_t>*>(&h->second.mem.card_valid);
  return nullptr;
}

int MemoryManager::card_chunk_ptrs(uint64_t base, uint64_t first, uint64_t count, const uint8_t** out) const {
  SharedGuard table_guard(table_lock_.get());
  const Allocation* a = nullptr;
  if (const auto it = live_.find(base); it != live_.end()) a = &it->second;
  else if (const auto m = maps_.find(base); m != maps_.end())
    if (const auto h = handles_.find(m->second.handle); h != handles_.end()) a = &h->second.mem;
  if (!a) return 0;
  for (uint64_t i = 0; i < count; ++i) {
    const uint64_t c = first + i;
    if (a->external) out[i] = (c + 1) * kChunkSize <= a->external_len ? a->external + c * kChunkSize : nullptr;
    else out[i] = c < a->chunk_count ? a->chunks[c].load(std::memory_order_acquire) : nullptr;
  }
  return a->external ? 2 : 1;
}

const char* MemoryManager::vmm_card_blocker() const {
  SharedGuard table_guard(table_lock_.get());
  for (const auto& [va, m] : maps_) {
    if (m.offset != 0) return "a virtual memory mapping starts inside its handle";
    if (!m.readable || !m.writable) return "a virtual memory mapping has no read and write access granted";
    const auto h = handles_.find(m.handle);
    if (h == handles_.end()) return "a virtual memory mapping has no handle";
    if (h->second.mapped != 1) return "a virtual memory handle is mapped at more than one address";
    if (h->second.fd >= 0 || h->second.mem.external) return "a virtual memory handle is exported or imported (IPC)";
  }
  return nullptr;
}

std::vector<std::pair<uint64_t, uint64_t>> MemoryManager::card_ranges(bool with_vmm) const {
  SharedGuard table_guard(table_lock_.get());
  std::vector<std::pair<uint64_t, uint64_t>> out;
  out.reserve(live_.size() + (with_vmm ? maps_.size() : 0));
  for (const auto& [base, a] : live_) out.emplace_back(base, a.size);
  if (with_vmm && !maps_.empty()) {
    for (const auto& [va, m] : maps_) out.emplace_back(va, m.size);
    std::sort(out.begin(), out.end());
  }
  return out;
}

void MemoryManager::card_void_lookups(const std::vector<uint64_t>& bases) {
  ExclusiveGuard table_guard(table_lock_.get(), /*quiet=*/true);
  for (uint64_t b : bases) table_lock_->note_free(b);
}

std::vector<std::pair<uint64_t, uint64_t>> MemoryManager::live_ranges() const {
  SharedGuard table_guard(table_lock_.get());
  std::vector<std::pair<uint64_t, uint64_t>> out;
  out.reserve(live_.size());
  for (const auto& [base, a] : live_) out.emplace_back(base, a.size);
  return out;
}

const char* MemoryManager::card_blocker(bool allow_vmm) const {
  if (allow_vmm) {
    if (const char* why = vmm_card_blocker()) return why;
  }
  {
    SharedGuard table_guard(table_lock_.get());
    if (!allow_vmm && !maps_.empty()) return "virtual memory mappings (cuMemMap) hold device memory the card copy would lack";
    if (!shared_.empty()) return "memory shared with another process (IPC) is outside the card copy";
  }
  if (heap_used() != 0) return "the device heap (kernel malloc) holds device memory the card copy would lack";
  if (peer_linked()) return "peer access links this device's memory with another device's, which the card copy would lack";
  return nullptr;
}

void MemoryManager::set_peer(MemoryManager& peer, bool enabled) {
  if (&peer == this) return;
  const uint64_t w = (peer.va_base_ - kDeviceVaBase) / kDeviceVaStride;
  if (w >= kDeviceVaWindows) return;
  std::lock_guard<std::mutex> g(peers_->mu);
  unsigned& n = peers_->enabled[w];
  if (enabled) {
    if (n++ == 0) {
      peers_->by_window[w].store(&peer, std::memory_order_release);
      peers_->links.fetch_add(1, std::memory_order_relaxed);
      peer.peers_->links.fetch_add(1, std::memory_order_relaxed);
    }
  } else if (n && --n == 0) {
    peers_->by_window[w].store(nullptr, std::memory_order_release);
    peers_->links.fetch_sub(1, std::memory_order_relaxed);
    peer.peers_->links.fetch_sub(1, std::memory_order_relaxed);
  }
}

void MemoryManager::link_vmm_owner(MemoryManager& owner) {
  if (&owner == this) return;
  const uint64_t w = (owner.va_base_ - kDeviceVaBase) / kDeviceVaStride;
  if (w >= kDeviceVaWindows) return;
  std::lock_guard<std::mutex> g(peers_->mu);
  if (peers_->vmm_owner[w].load(std::memory_order_relaxed)) return;
  peers_->vmm_owner[w].store(&owner, std::memory_order_release);
  // Counted as a link so the launch cache stops trusting its history of both devices' memory, as set_peer does.
  peers_->links.fetch_add(1, std::memory_order_relaxed);
  owner.peers_->links.fetch_add(1, std::memory_order_relaxed);
}

bool MemoryManager::find_allocation(uint64_t addr, uint64_t* base, uint64_t* size) const {
  SharedGuard table_guard(table_lock_.get());
  auto up = live_.upper_bound(addr);
  if (up != live_.begin()) {
    auto prev = std::prev(up);
    if (addr < prev->first + prev->second.size) {
      if (base) *base = prev->first;
      if (size) *size = prev->second.size;
      return true;
    }
  }
  // Memory exported for another process to map (cudaIpcGetMemHandle) leaves the chunk table for
  // a file of its own, and an imported one lives only there; both are still allocations.
  auto sh = shared_.upper_bound(addr);
  if (sh == shared_.begin()) return false;
  --sh;
  if (addr >= sh->second.va + sh->second.size) return false;
  if (base) *base = sh->second.va;
  if (size) *size = sh->second.size;
  return true;
}

uint64_t MemoryManager::load_scalar(uint64_t addr, uint32_t size) const {
  if (spec_) [[unlikely]] spec_read(addr, size);
  if (size != 1 && size != 2 && size != 4 && size != 8)
    throw Error::make(Err::Internal, "load_scalar: bad size ", size);
  if ((addr & (size - 1)) != 0)   // size is 1, 2, 4 or 8, checked above
    throw Error::make(Err::MisalignedAccess, "load of ", size, " bytes at ", Hex{addr},
                      " is not naturally aligned (real GPUs fault on this)");
  const uint8_t* p = nullptr;
  uint64_t v = 0;
  if ((p = hot_location(addr, size)) != nullptr) {
    v = load_at(p, size);
  } else switch (scalar_location(addr, size, /*store=*/nullptr, &p)) {
    case ScalarAt::Chunk:
      v = load_at(p, size);
      break;
    case ScalarAt::Uniform:
      v = repeated(uniform_byte(p), size);
      break;
    case ScalarAt::Untouched:
      // Zero, answered here. Falling back to read() instead was a race: a
      // first store on another thread could materialize the chunk between
      // this check and read()'s copy, which then memcpy'd bytes an atomic
      // store was writing. ThreadSanitizer caught it on main.
      v = 0;
      break;
    case ScalarAt::Unchanged:  // only answered for a store
      read(addr, &v, size);    // (never reached for a load; the plain copy is the safe answer)
      return v;
    case ScalarAt::HostMap:
      // Host memory, mapped: no device ECC covers it, so no fault is taken.
      // Read as an atomic of its width, as a chunk's scalar is: the host, or
      // another process's kernels on shared memory, may be updating it with
      // the CPU's atomics -- which is how the engines make a device atomic on
      // such memory (vgpu/exec/host_atomic.hpp) -- and a memcpy racing those
      // is a data race (ThreadSanitizer, e2e_host_atomics).
      return load_at(p, size);
  }
  // What the cells hold, stuck bits included (little-endian, as above), and
  // then whatever fault is armed for the load.
  if (any_stuck()) access_fault_->on_read(addr - va_base_, reinterpret_cast<uint8_t*>(&v), size);
  if (access_fault_ && access_fault_->load_pending &&
      __atomic_load_n(access_fault_->load_pending, __ATOMIC_RELAXED))
    return access_fault_->on_load(addr, size, v);
  return v;
}

void MemoryManager::store_scalar(uint64_t addr, uint32_t size, uint64_t value) {
  if (spec_) [[unlikely]] spec_write(addr, size);
  if (size != 1 && size != 2 && size != 4 && size != 8)
    throw Error::make(Err::Internal, "store_scalar: bad size ", size);
  if ((addr & (size - 1)) != 0)   // size is 1, 2, 4 or 8, checked above
    throw Error::make(Err::MisalignedAccess, "store of ", size, " bytes at ", Hex{addr},
                      " is not naturally aligned (real GPUs fault on this)");
  // A fault armed on stores changes what reaches device memory, so every later
  // read finds it. Mapped host memory has no device ECC and takes none.
  if (access_fault_ && access_fault_->store_pending &&
      __atomic_load_n(access_fault_->store_pending, __ATOMIC_RELAXED) && !is_host_mapped(addr))
    value = access_fault_->on_store(addr, size, value);
  if (uint8_t* hot = hot_location(addr, size)) {
    store_at(hot, size, value);
    return;
  }
  const uint8_t* p = nullptr;
  switch (scalar_location(addr, size, &value, &p)) {
    case ScalarAt::Chunk:
      store_at(const_cast<uint8_t*>(p), size, value);
      return;
    case ScalarAt::Unchanged:
      return;
    case ScalarAt::HostMap:
      // An atomic store of its width, as load_scalar's load is. scalar_location found the bytes (and refused a
      // read-only mapping), so there is no second lookup.
      store_at(const_cast<uint8_t*>(p), size, value);
      return;
    default:
      break;
  }
  write(addr, &value, size);  // a managed host mapping, behind its own lock
}

void MemoryManager::load_quad(uint64_t addr, uint64_t out[2]) const {
  if (spec_) [[unlikely]] spec_read(addr, 16);
  // A fault armed for loads, or stuck cells, change what a load returns, and
  // load_scalar applies them; the runtime attaches its faults to every device,
  // so it is whether one is armed that counts, not whether any is attached.
  const bool faulted = access_fault_ && (any_stuck() || (access_fault_->load_pending &&
                                                         __atomic_load_n(access_fault_->load_pending, __ATOMIC_RELAXED)));
  if (addr % 16 || faulted || (host_maps_ && host_maps_->may_contain(addr))) {
    out[0] = load_scalar(addr, 8), out[1] = load_scalar(addr + 8, 8);
    return;
  }
  // Sixteen aligned bytes never straddle a chunk (kChunkSize is a multiple
  // of 16).
  uint64_t base = 0;
  const Allocation& a = resolve_scalar(addr, 16, "device memory read", &base, /*writing=*/false, /*page_slack=*/true);
  const uint64_t off = addr - base;
  const uint8_t* chunk = a.chunks[off / kChunkSize].load(std::memory_order_acquire);
  if (!chunk) {
    out[0] = out[1] = 0;
  } else if (is_uniform(chunk)) {
    out[0] = out[1] = repeated(uniform_byte(chunk), 8);
  } else {
    load16(chunk + off % kChunkSize, out);
  }
}

void MemoryManager::store_quad(uint64_t addr, const uint64_t in[2]) {
  if (spec_) [[unlikely]] spec_write(addr, 16);
  const bool faulted = access_fault_ && access_fault_->store_pending &&
                       __atomic_load_n(access_fault_->store_pending, __ATOMIC_RELAXED);
  if (addr % 16 || faulted || (host_maps_ && host_maps_->may_contain(addr))) {
    store_scalar(addr, 8, in[0]), store_scalar(addr + 8, 8, in[1]);
    return;
  }
  uint64_t base = 0;
  auto& a = const_cast<Allocation&>(
      resolve_scalar(addr, 16, "device memory write", &base, /*writing=*/true, /*page_slack=*/false));
  const uint64_t off = addr - base;
  const uint64_t chunk_idx = off / kChunkSize;
  uint8_t* chunk = a.chunks[chunk_idx].load(std::memory_order_acquire);
  if (is_uniform(chunk) && in[0] == in[1] && in[0] == repeated(uniform_byte(chunk), 8)) return;
  if (!chunk || is_uniform(chunk)) chunk = materialize(a, chunk_idx);
  store16(chunk + off % kChunkSize, in);
}

bool MemoryManager::load_quad_run(uint64_t addr, size_t count, uint64_t* out) const {
  if (spec_) [[unlikely]] spec_read(addr, uint64_t{count} * 16);
  if (!count || addr % 16 || (host_maps_ && host_maps_->may_contain(addr + 16 * (count - 1)))) return false;
  uint64_t base = 0;
  const Allocation* a = run_allocation(addr, 16 * count, 8, &base);   // (also declines while a fault is armed)
  if (!a || (host_maps_ && host_maps_->may_contain(addr))) return false;
  for (size_t i = 0; i < count; ++i) {
    const uint64_t off = addr + 16 * i - base;
    const uint8_t* chunk = a->chunks[off / kChunkSize].load(std::memory_order_acquire);
    if (!chunk) {
      out[2 * i] = out[2 * i + 1] = 0;
    } else if (is_uniform(chunk)) {
      out[2 * i] = out[2 * i + 1] = repeated(uniform_byte(chunk), 8);
    } else {
      load16(chunk + off % kChunkSize, out + 2 * i);
    }
  }
  return true;
}

bool MemoryManager::store_quad_run(uint64_t addr, size_t count, const uint64_t* in) {
  if (spec_) [[unlikely]] spec_write(addr, uint64_t{count} * 16);
  if (!count || addr % 16 || (host_maps_ && host_maps_->may_contain(addr + 16 * (count - 1)))) return false;
  uint64_t base = 0;
  Allocation* a = const_cast<Allocation*>(run_allocation(addr, 16 * count, 8, &base));
  if (!a || (host_maps_ && host_maps_->may_contain(addr))) return false;
  for (size_t i = 0; i < count; ++i) {
    const uint64_t off = addr + 16 * i - base;
    const uint64_t chunk_idx = off / kChunkSize;
    uint8_t* chunk = a->chunks[chunk_idx].load(std::memory_order_acquire);
    if (is_uniform(chunk) && in[2 * i] == in[2 * i + 1] && in[2 * i] == repeated(uniform_byte(chunk), 8)) continue;
    if (!chunk || is_uniform(chunk)) chunk = materialize(*a, chunk_idx);
    store16(chunk + off % kChunkSize, in + 2 * i);
  }
  return true;
}

// Where a kernel's scalar load or store lives: bytes in a chunk (materialized
// first when this is a store), memory nothing has written (only ever answered
// for a load), or managed memory -- the caller's own buffer, which takes the
// general path behind its lock.
//
// Why this exists. Blocks run on several host threads, and a kernel is allowed
// to share memory between blocks -- CUB's decoupled look-back scan, under
// Thrust's sort and CUB's radix sort, publishes each block's prefix for later
// blocks to spin on. These accesses used to be a plain memcpy, which made that
// a C++ data race: undefined behaviour, reported by ThreadSanitizer the first
// time CI ran it. It worked in release builds because an aligned 8-byte copy
// is one instruction on x86, which nothing promises -- a torn read of a tile
// status is a wrong prefix or a spin that never ends. A GPU's accesses are
// atomic at this granularity; so are these now, relaxed, which on x86 is the
// same single instruction and costs nothing. Ordering is the fences' job (see
// the interpreter), not the load's.
//
// A naturally aligned scalar cannot straddle a chunk -- kChunkSize is a
// multiple of 8 -- so it is always one location in one chunk.
MemoryManager::ScalarAt MemoryManager::scalar_location(uint64_t addr, uint32_t size,
                                                       const uint64_t* store,
                                                       const uint8_t** where) const {
  const bool create = store != nullptr;
  if (host_maps_ && host_maps_->may_contain(addr)) {
    if (HostHit h; lookup_host(addr, size, &h)) {
      if (create && h.read_only) throw_read_only_host_write(addr, size);
      *where = h.host + (addr - h.base);
      return ScalarAt::HostMap;
    }
  }
  uint64_t base = 0;
  auto& a = const_cast<Allocation&>(resolve_scalar(addr, size, create ? "device memory write" : "device memory read",
                                                   &base, /*writing=*/create, /*page_slack=*/!create));
  const uint64_t off = addr - base;
  const uint64_t chunk_idx = off / kChunkSize;
  uint8_t* chunk = a.chunks[chunk_idx].load(std::memory_order_acquire);
  if (is_uniform(chunk)) {
    if (!create) { *where = chunk; return ScalarAt::Uniform; }
    if (*store == repeated(uniform_byte(chunk), size)) return ScalarAt::Unchanged;
  }
  if (!chunk || is_uniform(chunk)) {
    if (!chunk && !create) return ScalarAt::Untouched;
    chunk = const_cast<MemoryManager*>(this)->materialize(a, chunk_idx);
  }
  *where = chunk + off % kChunkSize;
  return ScalarAt::Chunk;
}

// ---- read-modify-write and multi-field reads: load_scalar / store_scalar with one lookup ----

bool MemoryManager::rmw_locate(uint64_t addr, uint32_t size, RmwSlot* s) const {
  if ((size != 1 && size != 2 && size != 4 && size != 8) || (addr & (size - 1))) return false;
  if (access_faults_armed()) return false;
  if (host_maps_ && host_maps_->may_contain(addr)) return false;
  uint64_t base = 0;
  const Allocation* a = find_ordinary(addr, size, &base);
  if (!a) return false;
  const uint64_t off = addr - base;
  s->a = const_cast<Allocation*>(a);
  s->chunk_idx = off / kChunkSize;
  s->coff = off % kChunkSize;
  s->chunk = a->chunks[s->chunk_idx].load(std::memory_order_acquire);
  return true;
}

[[gnu::always_inline]] inline uint64_t MemoryManager::rmw_load(const RmwSlot& s, uint32_t size) const {
  if (!s.chunk) return 0;
  if (is_uniform(s.chunk)) return repeated(uniform_byte(s.chunk), size);
  return load_at(s.chunk + s.coff, size);
}

[[gnu::always_inline]] inline void MemoryManager::rmw_store(RmwSlot& s, uint32_t size, uint64_t value) {
  uint8_t* chunk = s.chunk;
  // A chunk that was real stays so; one that was not may have been made real since.
  if (!chunk || is_uniform(chunk)) chunk = s.a->chunks[s.chunk_idx].load(std::memory_order_acquire);
  if (is_uniform(chunk)) {
    // As store_scalar: a uniform chunk is left alone by a store of its own byte.
    if (value == repeated(uniform_byte(chunk), size)) return;
  }
  if (!chunk || is_uniform(chunk)) chunk = materialize(*s.a, s.chunk_idx);
  store_at(chunk + s.coff, size, value);
}

bool MemoryManager::rmw_scalar_fn(uint64_t addr, uint32_t size, RmwFn compute, void* ctx, uint64_t* old_out) {
  if (spec_) [[unlikely]] spec_write(addr, size);
  RmwSlot s;
  if (!rmw_locate(addr, size, &s)) return false;
  const uint64_t old = rmw_load(s, size);
  *old_out = old;
  rmw_store(s, size, compute(ctx, old));
  return true;
}

bool MemoryManager::rmw_if_changed_fn(uint64_t addr, uint32_t size, RmwFn compute, void* ctx, uint64_t* old_out) {
  if (spec_) [[unlikely]] spec_write(addr, size);
  if ((size != 1 && size != 2 && size != 4 && size != 8) || (addr & (size - 1)) || access_faults_armed()) return false;
  // The word in a chunk that is real and the last allocation found holds it (as load_scalar and store_scalar take it first);
  // anything else -- an untouched or uniform chunk, another allocation -- is the general path's.
  uint8_t* p = hot_location(addr, size);
  if (!p) return false;
  const uint64_t old = load_at(p, size);
  *old_out = old;
  const uint64_t now = compute(ctx, old);
  if (now != old) store_at(p, size, now);
  return true;
}

bool MemoryManager::atomic_rmw_fn(uint64_t addr, uint32_t size, RmwFn compute, void* ctx, uint64_t* old_out,
                                  bool always_store) {
  if (spec_) [[unlikely]] spec_write(addr, size);
  if (size != 4 && size != 8) return false;
  RmwSlot s;
  if (!rmw_locate(addr, size, &s)) return false;
  atomic_rmw_slot(s, size, compute, ctx, old_out, always_store);
  return true;
}

bool MemoryManager::atomic_word_ptrs(const uint64_t* addrs, size_t count, uint32_t size, uint8_t** out) const {
  if (spec_) [[unlikely]] return false;   // (a trial takes the plain path, which is noted)
  if (count == 0 || (size != 4 && size != 8)) return false;
  if (access_faults_armed()) return false;
  const Allocation* a = nullptr;
  uint64_t base = 0;
  if (!batch_ok(addrs, count, size, /*store=*/true, &a, &base)) return false;
  for (size_t i = 0; i < count; ++i) {
    const uint64_t off = addrs[i] - base;
    uint8_t* chunk = a->chunks[off / kChunkSize].load(std::memory_order_acquire);
    out[i] = chunk && !is_uniform(chunk) ? chunk + off % kChunkSize : nullptr;
  }
  return true;
}

bool MemoryManager::rmw_batch_fn(const uint64_t* addrs, size_t count, uint32_t size, RmwLaneFn compute, void* ctx,
                                 uint64_t* olds, size_t* done, bool lock_free, bool always_store) {
  if (spec_) [[unlikely]] spec_write_each(addrs, count, size);
  *done = 0;
  if (count == 0) return true;
  if (lock_free && size != 4 && size != 8) return false;
  if (access_faults_armed()) return false;
  const Allocation* ca = nullptr;
  uint64_t base = 0;
  if (!batch_ok(addrs, count, size, /*store=*/true, &ca, &base)) return false;
  Allocation& a = const_cast<Allocation&>(*ca);
  struct Lane {
    RmwLaneFn fn;
    void* ctx;
    size_t i;
  } lane{compute, ctx, 0};
  const auto trampoline = [](void* c, uint64_t old) -> uint64_t {
    const Lane* l = static_cast<const Lane*>(c);
    return l->fn(l->ctx, l->i, old);
  };
  // (The width a constant in the plain loop, so each access is the one instruction.)
  const auto plain = [&](auto width) {
    constexpr uint32_t kSize = decltype(width)::value;
    for (size_t i = 0; i < count; ++i) {
      const uint64_t off = addrs[i] - base;
      // (The chunk is read for each lane: an earlier lane's store may have made it real.)
      RmwSlot s{&a, off / kChunkSize, off % kChunkSize, nullptr};
      s.chunk = a.chunks[s.chunk_idx].load(std::memory_order_acquire);
      const uint64_t old = rmw_load(s, kSize);
      olds[i] = old;
      const uint64_t now = compute(ctx, i, old);
      if (now != old || always_store) rmw_store(s, kSize, now);
      *done = i + 1;
    }
  };
  if (!lock_free) {
    switch (size) {
      case 1: plain(std::integral_constant<uint32_t, 1>()); break;
      case 2: plain(std::integral_constant<uint32_t, 2>()); break;
      case 4: plain(std::integral_constant<uint32_t, 4>()); break;
      default: plain(std::integral_constant<uint32_t, 8>()); break;
    }
    return true;
  }
  for (size_t i = 0; i < count; ++i) {
    const uint64_t off = addrs[i] - base;
    RmwSlot s{&a, off / kChunkSize, off % kChunkSize, nullptr};
    s.chunk = a.chunks[s.chunk_idx].load(std::memory_order_acquire);
    lane.i = i;
    atomic_rmw_slot(s, size, trampoline, &lane, &olds[i], always_store);
    *done = i + 1;
  }
  return true;
}

void MemoryManager::atomic_rmw_slot(RmwSlot& s, uint32_t size, RmwFn compute, void* ctx, uint64_t* old_out,
                                    bool always_store) {
  for (;;) {
    if (s.chunk && !is_uniform(s.chunk)) {
      uint8_t* p = s.chunk + s.coff;
      if (size == 4) {
        uint32_t* w = reinterpret_cast<uint32_t*>(p);
        uint32_t old = __atomic_load_n(w, __ATOMIC_RELAXED);
        for (;;) {
          const uint32_t now = static_cast<uint32_t>(compute(ctx, old));
          if (now == old) break;   // nothing to change: the load was the whole operation
          if (__atomic_compare_exchange_n(w, &old, now, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) break;
        }
        *old_out = old;
      } else {
        uint64_t* w = reinterpret_cast<uint64_t*>(p);
        uint64_t old = __atomic_load_n(w, __ATOMIC_RELAXED);
        for (;;) {
          const uint64_t now = compute(ctx, old);
          if (now == old) break;
          if (__atomic_compare_exchange_n(w, &old, now, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) break;
        }
        *old_out = old;
      }
      return;
    }
    // Nothing real to swap on: what the chunk reads as, and whether the result would change it.
    const uint64_t old = rmw_load(s, size);
    const uint64_t now = compute(ctx, old);
    const bool uniform = s.chunk != nullptr;
    if (uniform ? now == old : (now == old && !always_store)) {
      *old_out = old;
      return;
    }
    // The store makes the chunk real; the swap then runs on it, from whatever it holds by then.
    s.chunk = materialize(*s.a, s.chunk_idx);
  }
}

bool MemoryManager::load_fields(uint64_t addr, const uint8_t* sizes, unsigned n, uint64_t* out) const {
  uint64_t total = 0;
  for (unsigned i = 0; i < n; ++i) {
    const uint32_t sz = sizes[i];
    if (sz == 0) continue;
    if ((sz != 1 && sz != 2 && sz != 4 && sz != 8) || ((addr + total) & (sz - 1))) return false;
    if (host_maps_ && host_maps_->may_contain(addr + total)) return false;
    total += sz;
  }
  if (total == 0) {
    for (unsigned i = 0; i < n; ++i) out[i] = 0;
    return true;
  }
  if (spec_) [[unlikely]] spec_read(addr, total);
  if (access_faults_armed()) return false;
  uint64_t base = 0;
  const Allocation* a = find_ordinary(addr, total, &base);
  if (!a) return false;
  uint64_t off = addr - base;
  for (unsigned i = 0; i < n; ++i) {
    const uint32_t sz = sizes[i];
    if (sz == 0) {
      out[i] = 0;
      continue;
    }
    const uint8_t* chunk = a->chunks[off / kChunkSize].load(std::memory_order_acquire);
    if (!chunk) out[i] = 0;
    else if (is_uniform(chunk)) out[i] = repeated(uniform_byte(chunk), sz);
    else out[i] = load_at(chunk + off % kChunkSize, sz);
    off += sz;
  }
  return true;
}

bool MemoryManager::load_texels(const uint64_t* addrs, unsigned n, uint32_t size, unsigned channels, uint64_t* out) const {
  if (spec_) [[unlikely]] spec_read_each(addrs, n, size * channels);
  const uint64_t total = uint64_t{size} * channels;
  uint64_t lo = addrs[0], hi = addrs[0];
  uint64_t misaligned = 0;
  for (unsigned i = 0; i < n; ++i) {
    const uint64_t a = addrs[i];
    misaligned |= a;
    lo = a < lo ? a : lo;
    hi = a > hi ? a : hi;
  }
  if (misaligned & (size - 1)) return false;
  // (One range test where load_fields tests each field's start: it refuses whenever one of those would, and so is the
  // same answer by the slower road in the rare case it refuses more.)
  if (host_maps_ && host_maps_->may_overlap(lo, hi + total - 1)) return false;
  if (access_faults_armed()) return false;
  uint64_t base = 0;
  const Allocation* a = find_ordinary(lo, hi - lo + total, &base);
  if (!a) return false;
  for (unsigned i = 0; i < n; ++i) {
    uint64_t off = addrs[i] - base;
    for (unsigned c = 0; c < channels; ++c, off += size) {
      const uint8_t* chunk = a->chunks[off / kChunkSize].load(std::memory_order_acquire);
      uint64_t v;
      if (!chunk) v = 0;
      else if (is_uniform(chunk)) v = repeated(uniform_byte(chunk), size);
      else v = load_at(chunk + off % kChunkSize, size);
      out[i * channels + c] = v;
    }
  }
  return true;
}

}  // namespace vgpu

// ---- support for launch-level result caching (vgpu/memo.hpp) ----

namespace vgpu {

bool MemoryManager::memo_untrackable() const {
  // (a peer's kernel may write this device's memory, and this device's kernels a peer's, out of sight of the history)
  if (peer_linked()) return true;
  SharedGuard table_guard(table_lock_.get());
  return !maps_.empty() || !handles_.empty() || !reserved_.empty() || !shared_.empty();
}

size_t MemoryManager::memo_host_map_count() const {
  if (!host_maps_) return 0;
  std::lock_guard<std::mutex> lock(host_maps_->mu);
  return host_maps_->maps.size();
}

bool MemoryManager::memo_host_maps() const { return host_maps_ && memo_host_map_count() != 0; }

bool MemoryManager::memo_host_touched(bool clear) {
  if (!host_maps_) return false;
  return clear ? host_maps_->touched.exchange(false, std::memory_order_relaxed) : host_maps_->touched.load(std::memory_order_relaxed);
}

bool MemoryManager::memo_faults_armed() const {
  if (!access_fault_) return false;
  const auto armed = [](const uint64_t* pending) { return pending && __atomic_load_n(pending, __ATOMIC_RELAXED); };
  return armed(access_fault_->copy_pending) || armed(access_fault_->stuck_pending) || armed(access_fault_->alu_pending) ||
         armed(access_fault_->load_pending) || armed(access_fault_->store_pending) || armed(access_fault_->shared_pending);
}

bool MemoryManager::memo_trace_active() { return g_mem_trace.load(std::memory_order_relaxed) != nullptr; }

uint64_t MemoryManager::memo_materialized(uint64_t base) const {
  SharedGuard table_guard(table_lock_.get());
  const auto it = live_.find(base);
  if (it == live_.end() || !it->second.chunks) return 0;
  const Allocation& a = it->second;
  uint64_t n = 0;
  for (size_t i = 0; i < a.chunk_count; ++i) {
    const uint8_t* c = a.chunks[i].load(std::memory_order_relaxed);
    if (c && !is_uniform(c)) n += i + 1 < a.chunk_count ? kChunkSize : a.size - i * kChunkSize;
  }
  return n;
}

bool MemoryManager::memo_page_hashes(uint64_t base, std::vector<uint64_t>* out, uint64_t* materialized) const {
  SharedGuard table_guard(table_lock_.get());
  const auto it = live_.find(base);
  if (it == live_.end() || !it->second.chunks) return false;
  const Allocation& a = it->second;
  if (a.external) return false;
  const uint64_t pages = (a.size + kMemoPage - 1) / kMemoPage;
  out->assign(static_cast<size_t>(pages), 0);
  uint64_t real = 0;
  // What a page of one repeated byte hashes to, for a whole page (the common case) and, computed on the spot, for a
  // short last page.
  static thread_local uint64_t uni[256];
  static thread_local bool have[256];
  static thread_local uint8_t buf[kMemoPage];
  const auto uniform_hash = [&](uint8_t b, uint64_t len) -> uint64_t {
    if (len == kMemoPage) {
      if (!have[b]) {
        std::memset(buf, b, kMemoPage);
        uni[b] = memo::page_hash(buf, kMemoPage);
        have[b] = true;
      }
      return uni[b];
    }
    std::memset(buf, b, static_cast<size_t>(len));
    return memo::page_hash(buf, static_cast<size_t>(len));
  };
  for (uint64_t p = 0; p < pages; ++p) {
    const uint64_t off = p * kMemoPage;
    const uint64_t len = std::min<uint64_t>(kMemoPage, a.size - off);
    const uint8_t* c = a.chunks[off / kChunkSize].load(std::memory_order_acquire);
    if (!c) {
      (*out)[p] = uniform_hash(0, len);
    } else if (is_uniform(c)) {
      (*out)[p] = uniform_hash(uniform_byte(c), len);
    } else {
      (*out)[p] = memo::page_hash(c + off % kChunkSize, static_cast<size_t>(len));
      real += len;
    }
  }
  if (materialized) *materialized = real;
  return true;
}

}  // namespace vgpu
