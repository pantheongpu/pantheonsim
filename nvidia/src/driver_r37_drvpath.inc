// Round 37 part J (patch 0204, docs/qwen4bypass-r37.md; vgpu/host_gpu_r37_drvpath.hpp, VGPU_HOST_GPU_DRVPATH): the driver shim's launch sites.
// Included in driver_api.cpp's unnamed namespace, before launch_kernel_common. The API lock (ShimState::mu) is held wherever the table is used.
using R37CapturingFn = bool (*)(void*);
std::atomic<R37CapturingFn> g_r37dp_capturing{nullptr};   // (launch_kernel_common's, found at the first launch)
thread_local bool t_r37dp_learn = false;                  // the launch being made is the program's own plain cuLaunchKernel or cuLaunchKernelEx: keep its site

vgpu::hostgpu::r36lp::Sites& r37dp_sites() {
  static auto* n = new vgpu::hostgpu::r36lp::Sites;   // (never destroyed: a launch may come from a static destructor)
  return *n;
}
// (as runtime_api.cpp's r36lp_env_plain: by the generation of the thread's checked entries, patch 0207. A walk over `environ` itself reads an array that a setenv on
// another thread may have freed: found by ThreadSanitizer in round 38, docs/proofs-a10g-r38.md)
bool r37dp_env_plain() {
  static thread_local uint64_t gen = 0;
  static thread_local bool plain = false;
  const uint64_t now = vgpu::r37env::generation();
  if (now == gen) [[likely]] return plain;
  const vgpu::exec::LaunchEnv env = vgpu::exec::read_launch_env();
  gen = now;
  return plain = !(env.fail_alloc || env.fail_launch || env.fail_memcpy || env.trace || env.race || env.race_continue || env.max_steps || env.strict || env.sass_trace);
}
bool r37dp_plain(CUstream st, void** extra, unsigned shared) {
  return vgpu::hostgpu::r37dp::plain_call(reinterpret_cast<uintptr_t>(st), extra != nullptr, shared, vgpu::hostgpu::r37dp::any_stream()) && !vgpu::profiling::enabled() && !vgpu::profiling::hooked() && !vgpu::faults::enabled() && !trace_calls();
}
// The program's launch call `name`. True: `rc` is its result. False: nothing was done (or the router has answered for this launch, which the ordinary way takes).
bool r37dp_launch(const char* name, CUfunction f, const vgpu::hostgpu::r36lp::Shape& shape, CUstream st, void** args, CUresult* rc) {
  namespace lp = vgpu::hostgpu::r36lp;
  const StreamOrder stream_order(st);   // (as cuLaunchKernel_impl)
  bool sent = false;
  *rc = api(name, true, true, [&](ShimState& s) {
    lp::Sites& sites = r37dp_sites();
    const uint64_t h = lp::Sites::hash(f, shape);
    sites.ahead(h);
    const R37CapturingFn capturing = g_r37dp_capturing.load(std::memory_order_relaxed);
    ++vgpu::hostgpu::r37dp::g_counts.ordinary;   // (taken back when a site sends it)
    if (!capturing || capturing(st) || !r37dp_env_plain()) return CUDA_SUCCESS;
    lp::Site* const n = sites.find(f, shape, h);
    if (!n || (n->nargs && !args) || n->gen != vgpu::hostgpu::r37dp::g_attr_gen.load(std::memory_order_acquire)) return CUDA_SUCCESS;
    if ((reinterpret_cast<uintptr_t>(f) & 7) == kTagKernel && current_device(s) != n->device) return CUDA_SUCCESS;   // (a CUkernel runs on the current device)
    lp::ahead(n->card.key, lp::kKeyLines);
    vgpu::runtime::Device& dev = s.rt->device(n->device);
    if (n->epoch != dev.unload_epoch()) return CUDA_SUCCESS;
    sent = dev.launch_site(*n, args) == lp::Sent::Yes;
    vgpu::hostgpu::r37dp::g_counts.sent += sent;
    vgpu::hostgpu::r37dp::g_counts.ordinary -= sent;
    return CUDA_SUCCESS;
  });
  return sent || *rc != CUDA_SUCCESS;
}
// CUlaunchConfig's fixed part, as cuLaunchKernelEx_impl reads it.
struct R37dpLaunchConfig {
  unsigned gx, gy, gz, bx, by, bz;
  unsigned shared_bytes;
  CUstream stream;
  const void* attrs;
  unsigned num_attrs;
};
// The entry's: the launch, or (false) leave for the ordinary way to keep its site, which ends with the call.
struct R37dpLearn {
  ~R37dpLearn() { t_r37dp_learn = false; }
};
bool r37dp_sent(const char* name, CUfunction f, const vgpu::hostgpu::r36lp::Shape& shape, CUstream st, void** args, void** extra, CUresult* rc) {
  if (!r37dp_plain(st, extra, shape[6])) return false;
  if (r37dp_launch(name, f, shape, st, args, rc)) return true;
  t_r37dp_learn = true;
  return false;
}
// Whether every launch of the function can go by a site: what it calls and what its parameters are. Asked once a site.
bool r37dp_kernel_plain(const vgpu::ptx::EntryFn& fn) {
  const auto bars = [](const std::string& c) {
    const vgpu::exec::devrt::Fn d = vgpu::exec::devrt::lookup(c);
    return vgpu::hostgpu::r37dp::bars(c, d == vgpu::exec::devrt::Fn::Malloc || d == vgpu::exec::devrt::Fn::Free);
  };
  if (fn.req_cluster != std::array<uint32_t, 3>{0, 0, 0}) return false;
  for (const auto& p : fn.params)
    if (p.local_mem) return false;
  if (fn.sass)
    for (const std::string& c : vgpu::sass::reachable(*fn.sass, fn.name))
      if (bars(c)) return false;
  std::set<const vgpu::ptx::EntryFn*> seen;
  std::vector<const vgpu::ptx::EntryFn*> todo{&fn};
  while (!todo.empty()) {
    const vgpu::ptx::EntryFn* const g = todo.back();
    todo.pop_back();
    if (!seen.insert(g).second) continue;
    for (const auto& ins : g->body)
      if (const auto* c = std::get_if<vgpu::ptx::OpCall>(&ins.op)) {
        if (bars(c->callee)) return false;
        if (c->target) todo.push_back(c->target);
      }
  }
  return true;
}
// After the ordinary way has sent a plain launch: its site, when the card's side knows the kernel.
void r37dp_keep(ShimState& s, CUfunction f, const FuncRec& rec, const vgpu::exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args) {
  namespace lp = vgpu::hostgpu::r36lp;
  if (args.size() > lp::kMaxArgs || args.size() != rec.fn->params.size()) return;
  lp::CardSite card;
  vgpu::runtime::Device& dev = s.rt->device(rec.device);
  if (!dev.learn_site(*rec.fn, cfg, args, &card) || !r37dp_kernel_plain(*rec.fn)) return;
  const lp::Shape shape{cfg.grid[0], cfg.grid[1], cfg.grid[2], cfg.block[0], cfg.block[1], cfg.block[2], static_cast<uint32_t>(cfg.shared_bytes)};
  lp::Site& n = r37dp_sites().slot(f, shape);
  n = lp::Site{};
  n.stub = f;
  n.shape = shape;
  n.device = rec.device;
  n.nargs = static_cast<uint32_t>(args.size());
  n.gen = vgpu::hostgpu::r37dp::g_attr_gen.load(std::memory_order_acquire);
  n.epoch = dev.unload_epoch();
  n.card = card;
  for (size_t i = 0; i < args.size(); ++i) n.size[i] = static_cast<uint16_t>(args[i].size());
  ++vgpu::hostgpu::r37dp::g_counts.learned;
}
