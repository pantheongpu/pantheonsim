// Round 37 part V (patch 0214, docs/amdfeat-r37.md): VGPU_HOST_GPU_AMD_ADMIT=1. Included by amdcard_r30.inc inside namespace amdcard_r30.
//
// Pinned, registered and managed host memory: a kernel may hold a pointer to any of it, in its arguments or in memory, and the address is the program's own
// (the shim maps such a buffer for the device at the address the host has). What the shim allocates itself (hipHostMalloc, hipMallocManaged) comes from the
// card's hipHostMalloc, whose memory has one address for both sides (host_make: the card starts there, about 0.2 s). The program's own memory that it registers,
// and buffers made before that was possible, are registered with the card's HIP and are usable only if the card's address for them is the same one: it was
// on an MI300X host and was not on an MI350X host (docs/mi300x-r32.md, docs/amdcard-r32.md). While one is not, launches stay in the simulator (host_memory), as without the switch. A card
// launch then reads and writes the program's memory directly. That memory has no second copy: a launch that hangs or fails with such buffers alive ends the
// program (host_half_done), because the simulator could not run it again from the state before it.
//
// Kernels that can print or assert (hidden_hostcall_buffer): the card's HIP fills the argument and serves the calls itself, from its own namespace, whose
// stdout has a buffer of its own: the program's stdout is flushed before such a launch and the namespace's after it, so the order is the program's.

// (round 37 part U: hipBLASLt's kernels name their processor in the ELF header only)
std::string isa_of(Card&, const Module& m) {
  if (!m.object.isa.empty()) return m.object.isa;
  return m.object.target.empty() ? vgpu::amdcard::isa_of_mach(m.object.mach) : m.object.target;
}

struct Admit {
  std::map<uint64_t, uint64_t> registered;   // base -> length, with the card's HIP
  std::map<uint64_t, uint64_t> made;         // base -> length, allocated by the card's HIP for the program
  uint64_t unmaps = 0;                       // MemoryManager::host_unmaps when `registered` was last brought up to date
  bool same_address = true;                  // false: the card gave a buffer another address; not tried again in this process
  uint64_t n_registered = 0, n_dropped = 0, print_launches = 0, span_launches = 0;
};
Admit& admit() {
  static Admit* a = new Admit;
  return *a;
}

bool unregister_one(Card& c, uint64_t base) {
  ++admit().n_dropped;
  return guarded(c, "a buffer's release", c.watch.call_limit(0), [h = &c.h, base] {
           h->hipDeviceSynchronize();   // (no launch still uses it)
           return h->hipHostUnregister(reinterpret_cast<void*>(base));
         }) == 0;
}

// Before main (the registration of __managed__ variables) the card is not started: those buffers are registered with it later.
thread_local int t_before_main = 0;
struct BeforeMain {
  BeforeMain() { ++t_before_main; }
  ~BeforeMain() { --t_before_main; }
};
// Host memory of `n` bytes (whole pages) for the program, from the card's HIP. Null: the shim allocates it, as without the switch.
void* host_make(vgpu::MemoryManager& mem, const std::string& profile_arch, size_t n) {
  if (!enabled() || t_before_main || !vgpu::amdcard::admit_on()) return nullptr;
  Card& c = card();
  std::lock_guard<std::mutex> g(c.mu);
  if (c.hung || !start(c, mem, profile_arch) || !c.h.hipHostMalloc || !c.h.hipHostFree) return nullptr;
  auto at = std::make_shared<void*>(nullptr);
  if (guarded(c, "a host allocation", c.watch.call_limit(n), [h = &c.h, at, n] { return h->hipHostMalloc(at.get(), n, 0); }) || !*at) return nullptr;
  admit().made[reinterpret_cast<uint64_t>(*at)] = n;
  return *at;
}
// Gives back what host_make gave. False: it is not host_make's. (After a hang it is left alone: the card may still write it.)
bool host_release(void* p) {
  if (!enabled() || !vgpu::amdcard::admit_on()) return false;
  Card& c = card();
  std::lock_guard<std::mutex> g(c.mu);
  if (!admit().made.erase(reinterpret_cast<uint64_t>(p))) return false;
  if (!c.hung)
    guarded(c, "a host buffer's release", c.watch.call_limit(0), [h = &c.h, p] {
      h->hipDeviceSynchronize();
      return h->hipHostFree(p);
    });
  return true;
}

// The shim is about to unmap (and free) the host buffer at `base`. The caller may hold the shim's locks; Card::mu is taken after them, as note_image does.
void host_gone(uint64_t base) {
  if (!enabled() || !vgpu::amdcard::admit_on()) return;
  Card& c = card();
  std::lock_guard<std::mutex> g(c.mu);
  auto& reg = admit().registered;
  const auto it = reg.find(base);
  if (it == reg.end()) return;
  reg.erase(it);
  if (!c.hung) unregister_one(c, base);
}

// Every host buffer of `spans` is the card's at its own address. Card::mu is held and the card has started.
bool host_on_card(Card& c, vgpu::MemoryManager& mem, const std::vector<vgpu::MemoryManager::HostSpan>& spans) {
  Admit& a = admit();
  if (const uint64_t n = mem.host_unmaps(); n != a.unmaps) {   // (a buffer that went another way than host_gone, or changed its length)
    a.unmaps = n;
    for (auto it = a.registered.begin(); it != a.registered.end();) {
      const bool there = std::any_of(spans.begin(), spans.end(), [&](const auto& s) { return s.base == it->first && s.len == it->second; });
      if (there) ++it;
      else unregister_one(c, it->first), it = a.registered.erase(it);
      if (c.hung) return false;
    }
  }
  for (const auto& s : spans) {
    if (reinterpret_cast<uint64_t>(s.host) != s.base || s.read_only) return false;   // (virtual memory backed by the host, an imported buffer: not the program's own address)
    if (const auto it = a.made.find(s.base); it != a.made.end() && it->second == s.len) continue;
    if (!a.same_address || !c.h.hipHostRegister || !c.h.hipHostUnregister || !c.h.hipHostGetDevicePointer) return false;
    if (const auto it = a.registered.find(s.base); it != a.registered.end() && it->second == s.len) continue;
    auto at = std::make_shared<void*>(nullptr);
    const int e = guarded(c, "a buffer's registration", c.watch.call_limit(s.len), [h = &c.h, at, p = s.host, n = s.len] {
      if (const int r = h->hipHostRegister(p, n, 0)) return r;
      if (const int r = h->hipHostGetDevicePointer(at.get(), p, 0)) return h->hipHostUnregister(p), r;
      if (*at != p) return h->hipHostUnregister(p), -1;
      return 0;
    });
    if (e) {
      if (e == -1) a.same_address = false;
      if (logging() && e != kAbandoned)
        std::fprintf(stderr, "amdcard: host buffer 0x%llx + %llu bytes: %s\n", static_cast<unsigned long long>(s.base), static_cast<unsigned long long>(s.len),
                     e == -1 ? "the card has it at another address, so no launch of this program can use it" : c.h.hipGetErrorString(e));
      return false;
    }
    a.registered[s.base] = s.len;
    ++a.n_registered;
  }
  ++a.span_launches;
  return true;
}

// A kernel that can print or assert is about to run on the card.
bool admit_hostcall(Card&, const Kernel& k) {
  if (!vgpu::amdcard::admit_on()) return false;
  for (const vgpu::amd::KernelArg& a : k.args)
    if (a.kind == "hidden_hostcall_buffer") {
      std::fflush(stdout);
      ++admit().print_launches;
      return true;
    }
  return false;
}

// A launch that could write the program's own memory did not end as it should: that memory is neither its old state nor its new one.
[[noreturn]] void host_half_done(Card& c, const char* what) {
  std::fprintf(stderr,
               "amdcard: %s on the card: %s. The program has pinned, registered or managed memory, which the kernel may have changed in part, so the simulator cannot run the launch "
               "again: the program ends here (status 124). VGPU_HOST_GPU_AMD_ADMIT=0 keeps such launches in the simulator.\n",
               c.kernel.c_str(), what);
  std::fflush(nullptr);
  _exit(124);
}
