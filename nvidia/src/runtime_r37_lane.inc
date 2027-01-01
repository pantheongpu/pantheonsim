// Round 37 part J (patch 0204, docs/qwen4bypass-r37.md; vgpu/host_gpu_r37_lane.hpp, VGPU_HOST_GPU_LAUNCHLANE): the launch lane, the runtime shim's side.
// Included in runtime_api.cpp after the launch sites of patch 0184.
static bool r37lane_async_used();   // (g_async_used, with the stream lanes below)
static inline bool r37lane_flags_clear() {
  return !vgpu::profiling::enabled() && !vgpu::profiling::hooked() && !r36td_capturing() && !r37lane_async_used() && g_deferred_count.load(std::memory_order_relaxed) == 0;
}
// The thread's own numbers go when it ends; the lane may not read them after that.
struct R37LaneThread {
  bool gone = false;
  ~R37LaneThread() {
    gone = true;
    uintptr_t me = reinterpret_cast<uintptr_t>(__builtin_thread_pointer());
    vgpu::hostgpu::r37lane::g_lane.thread.compare_exchange_strong(me, 0);
  }
};
static thread_local R37LaneThread t_r37lane_thread;

// After a site launch was sent (API lock held): the lane is this thread's, if nothing has had the card's lock since.
static void r37lane_open(vgpu::runtime::Device& dev, const vgpu::hostgpu::r36lp::Site& site) {
  namespace ln = vgpu::hostgpu::r37lane;
  ln::Lane& l = ln::g_lane;
  vgpu::hostgpu::GateLock* const gate = l.card.gate.load(std::memory_order_acquire);
  if (!gate || t_r37lane_thread.gone || r37lane_async_used()) return;
  const uint64_t env = vgpu::r37env::generation();   // (the site launch has just asked what it says)
  if (!gate->lane_lock()) return;
  if (l.card.gate.load(std::memory_order_relaxed) == gate && gate->generation() == l.card.gate_gen && l.card.mem == &dev.memory()) {   // (the lane is this very launch's, not another device's)
    const uint64_t names[4] = {vgpu::hostgpu::r34lc::g_module_gen.load(std::memory_order_acquire), g_r36lp_regs.load(std::memory_order_acquire), g_driver_loads.load(std::memory_order_acquire), dev.r37lane_epoch()};
    if (std::memcmp(names, l.names, sizeof names) != 0 || l.d != &dev || l.dev != t_current_device) {
      std::memcpy(l.names, names, sizeof names);
      l.d = &dev;
      l.telemetry = [](vgpu::runtime::Device* d, uint32_t n) { d->r37lane_kernels(n); };
      l.dev = t_current_device;
      ++l.answers;
    }
    l.depth[0] = &t_api_depth;
    l.depth[1] = &t_traced_depth;
    l.device = &t_current_device;
    l.env = env;
    if (!l.tables) l.tables = ln::new_tables();
    if (l.tables) {
      ln::Entry& e = l.tables->place(ln::set_of(site.stub, site.shape), site.stub, site.shape, l.answers);
      if (e.answers != l.answers || e.stub != site.stub || e.shape != site.shape || e.f != site.card.f || e.key != site.card.key) l.filled += ln::fill(&e, site, l.answers);
    }
    ++l.armed;
    if (l.tables) l.thread.store(reinterpret_cast<uintptr_t>(__builtin_thread_pointer()), std::memory_order_relaxed);
  }
  gate->lane_unlock();
}

// Whether the thread has a driver context, as bind_driver_context asks. Asked before the card's lock is taken: the driver's shim answers under its own lock, and a call of the driver API
// (cuModuleUnload) holds that one while it waits for the card's. What a thread has current
// only it changes; another may destroy that context at the same time, and the launch is then before or after it, as with the lock.
static inline bool r37lane_has_context() {
  const DriverHasContext has = g_driver_has_context.load(std::memory_order_acquire);
  return !has || has();
}

// Whether the lane is open for this thread (the card's lock held by lane_lock): -1, or what has changed since.
static inline int r37lane_open_now(const vgpu::hostgpu::r37lane::Lane& l, const vgpu::hostgpu::GateLock* gate, uint64_t now) {
  namespace ln = vgpu::hostgpu::r37lane;
  const ln::CardHalf& c = l.card;
  if (l.thread.load(std::memory_order_relaxed) != reinterpret_cast<uintptr_t>(__builtin_thread_pointer()) || c.gate.load(std::memory_order_relaxed) != gate) return ln::kThread;   // (another thread's since)
  if (c.gate_gen != gate->generation()) return ln::kChanged;
  if ((*l.depth[0] | *l.depth[1]) != 0 || *l.device != l.dev) return ln::kCall;
  if (!r37lane_flags_clear()) return ln::kFlag;
  if (l.names[0] != vgpu::hostgpu::r34lc::g_module_gen.load(std::memory_order_acquire) || l.names[1] != g_r36lp_regs.load(std::memory_order_acquire) || l.names[2] != g_driver_loads.load(std::memory_order_acquire) || l.d->r37lane_epoch() != l.names[3] ||
      l.env != vgpu::r37env::generation())
    return ln::kNames;
  if (l.n >= ln::kBatch || now - l.last > ln::kPause) return ln::kFull;
  if (c.mem->card_layout_generation() != c.layout || c.mem->card_blocker_generation() != c.blockers || c.mem->peer_linked() || vgpu::hostgpu::Residency::epoch() != c.residency || *c.ctx_note != c.ctx) return ln::kMemory;
  return -1;
}

// The program's cudaLaunchKernel, before patch 0184's way. True: `rc` is the call's result. False: nothing was done.
static inline bool r37lane_launch(const void* func, const dim3& grid, const dim3& block, void** args, size_t shared, cudaStream_t stream, cudaError_t* rc) {
  namespace ln = vgpu::hostgpu::r37lane;
  ln::Lane& l = ln::g_lane;
  if (l.thread.load(std::memory_order_relaxed) != reinterpret_cast<uintptr_t>(__builtin_thread_pointer())) return false;
  const vgpu::hostgpu::r36lp::Shape shape{grid.x, grid.y, grid.z, block.x, block.y, block.z, static_cast<uint32_t>(shared)};
  const size_t set = ln::set_of(func, shape);
  __builtin_prefetch(&l.tables->entries[set][0]);
  __builtin_prefetch(reinterpret_cast<const char*>(&l.tables->entries[set][0]) + 64);
  vgpu::hostgpu::GateLock* const gate = l.card.gate.load(std::memory_order_acquire);
  if (!gate || !r37lane_has_context() || !gate->lane_lock()) return false;
  const uint64_t now = ln::ticks();
  const ln::Entry* e = nullptr;
  const auto why = [&]() -> int {
    if (const int w = r37lane_open_now(l, gate, now); w >= 0) return w;
    if (shared > vgpu::hostgpu::r36lp::kMaxShared || reinterpret_cast<uintptr_t>(stream) > 2) return ln::kCall;
    if (!(e = l.tables->find(set, func, shape, l.answers))) return ln::kSite;
    if ((e->nargs && !args) || !ln::args_plain(*e, args, l.card.mem->host_map_range())) return ln::kArgs;
    return -1;
  }();
  if (why >= 0) {
    ++l.why[why];
    gate->lane_unlock();
    return false;
  }
  const ln::CardHalf& c = l.card;
  c.watch_name->store(e->name, std::memory_order_relaxed);
  const int r = c.launch(e->f, shape[0], shape[1], shape[2], shape[3], shape[4], shape[5], shape[6], nullptr, args, nullptr);
  if (!r) [[likely]] {
    c.last_name->keep(e->name);
    if (e->trap) *c.trap_queued = true;
    l.keys[l.n++] = e->key;
    gate->lane_n.store(1, std::memory_order_relaxed);
    l.last = now;
    gate->lane_unlock();
    *rc = cudaSuccess;
    return true;
  }
  const std::string* const name = e->name;
  void* const impl = c.impl;
  const auto failed = c.failed;
  l.thread.store(0, std::memory_order_relaxed);
  gate->lane_unlock();
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    failed(impl, r, name);
  } catch (const vgpu::Error& x) {
    *rc = set_error(s, x, "cudaLaunchKernel");
  }
  return true;
}

// The cuBLAS shim's product with these settings, before anything is built for it. 1: queued on the card. 0: nothing was done.
extern "C" __attribute__((visibility("default"))) int vgpu_turbo_lane_product_v1(const void* key, const void* A, const void* B, void* C) {
  namespace ln = vgpu::hostgpu::r37lane;
  ln::Lane& l = ln::g_lane;
  if (l.thread.load(std::memory_order_relaxed) != reinterpret_cast<uintptr_t>(__builtin_thread_pointer())) return 0;
  const ln::ProductKey& k = *static_cast<const ln::ProductKey*>(key);
  vgpu::hostgpu::GateLock* const gate = l.card.gate.load(std::memory_order_acquire);
  if (!gate || !r37lane_has_context() || !gate->lane_lock()) return 0;
  const ln::Product& p = l.tables->products[ln::product_slot(k)];
  const uint64_t now = ln::ticks();
  const bool sent = r37lane_open_now(l, gate, now) < 0 && l.card.product && p.answers == l.answers && p.key == k &&
                    l.card.product(l.card.impl, p, reinterpret_cast<uint64_t>(A), reinterpret_cast<uint64_t>(B), reinterpret_cast<uint64_t>(C)) == 0;
  if (sent) {
    ++l.np;
    gate->lane_n.store(1, std::memory_order_relaxed);
    l.last = now;
  } else {
    ++l.products_left;
  }
  gate->lane_unlock();
  return sent;
}
