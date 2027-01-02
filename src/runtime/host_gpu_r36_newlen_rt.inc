// ---- round 36 part R6 (patch 0181, docs/newlen-r36.md): the process's part of VGPU_HOST_GPU_PARSENEXT / _PARSEKEEP (vgpu/host_gpu_r36_newlen.hpp) --------------
// Included once by host_gpu.cpp at namespace vgpu::hostgpu.
namespace r36nl {
static Keep* keep_file(bool on, const char* stem) {   // (never destroyed: a worker may read it while main's statics go)
  std::string dir;
  if (on && turbo_selected()) dir = r27::table_dir(std::getenv("VGPU_HOST_GPU_ROUTE_DIR"), std::getenv("XDG_CACHE_HOME"), std::getenv("HOME"));
  if (dir.empty()) return new Keep("");
  std::string cmdline;
  if (FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && cmdline.size() < (1u << 16)) cmdline.append(buf, n);
    std::fclose(f);
  }
  r27::make_dirs(dir);
  char name[40];
  std::snprintf(name, sizeof name, "/%s-%016llx.r36", stem, static_cast<unsigned long long>(r38rk::side_key(cmdline, r27::program_key(cmdline, {}))));
  return new Keep(dir + name);
}
Keep& keep() {
  static Keep* const k = keep_file(keep_on(), "parse");
  return *k;
}
Keep& card_keep() {   // (round 38 part Z, patch 0235)
  static Keep* const k = keep_file(r38fr::cardkeep_on(), "card");
  return *k;
}
void ahead_summary() {
  if (!next_on() && !keep_on()) return;
  const AheadStats& s = ahead_stats();
  const auto ull = [](const std::atomic<uint64_t>& x) { return static_cast<unsigned long long>(x.load()); };
  const r33pa::PoolStats p = r33pa::Pool::get().stats();
  std::fprintf(stderr, "host_gpu_parsenext: next=%d keep=%d siblings=%llu kept=%llu parsed=%llu failed=%llu dropped=%llu work_s=%.3f taken=%llu waited=%llu wait_s=%.6f self=%llu modules=%llu taken=%llu waited=%llu late=%llu failed=%llu\n",
               next_on() ? 1 : 0, keep_on() ? 1 : 0, ull(s.siblings), ull(s.kept), static_cast<unsigned long long>(p.parsed), static_cast<unsigned long long>(p.failed),
               static_cast<unsigned long long>(p.dropped), p.work_s, ull(r33pa::stats().taken), ull(r33pa::stats().waited), r33pa::stats().wait_ns.load() * 1e-9, ull(r33pa::stats().self),
               ull(s.prepared), ull(s.prepared_taken), ull(s.prepared_waited), ull(s.prepared_late), ull(s.prepared_failed));
}
}  // namespace r36nl
