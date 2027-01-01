// Round 34 part S (patch 0139, docs/coldstart-r34.md): VGPU_HOST_GPU_COLDSTART, members of Runtime::Impl (vgpu/host_gpu_r34_coldstart.hpp).
// lib_warm_loop calls r34cs_before(job) on the warm thread, with no lock held, before it warms the job's shape; libs_summary prints the line.
int r34cs_state = 0;   // 0 not asked, 1 on, -1 off (asked on the warm thread only)
std::string r34cs_dir, r34cs_cache, r34cs_cli;
std::vector<std::string> r34cs_seen;   // (hashes met in the process, sorted; warm thread only)
r34cs::Stats r34cs_st;                 // (written on the warm thread; the summary reads it after the warms stopped or settled)
std::atomic<bool> r34cs_busy{false};   // a helper in flight: libs_summary does not wait for it (it may outlive the process; its shapes stay unmarked)
// (round 35 part A, patch 0145) The warm thread's wait for helpers, read by the router at each save from another thread: the finished waits' seconds,
// and the steady clock (seconds) when the one in flight began, < 0 none.
std::atomic<double> r34cs_wait_s{0}, r34cs_wait_t0{-1};
std::atomic<bool> r34cs_working{false};   // (round 36 part Q, patch 0152) r34cs_state is 1, for other threads
static double r34cs_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// Seconds this process has waited on helpers so far, the one in flight included.
double r34cs_waited() const {
  const double t0 = r34cs_wait_t0.load();
  return r34cs_wait_s.load() + (t0 >= 0 ? std::max(0.0, r34cs_now() - t0) : 0.0);
}

bool r34cs_ready() {
  if (r34cs_state == 0) {
    r34cs_state = -1;
    const std::string h = history_dir(), cache = h + "/cuda-cache";
    const char* cp = std::getenv("CUDA_CACHE_PATH");
    if (mode != Mode::Turbo || !r34cs::on()) r34cs_st.off_why = "off";
    else if (!r35cr::coldstart_card_ok(host_sm, r35cr::coldstart_user_set())) r34cs_st.off_why = "card";   // (round 35 part A, patch 0145)
    else if (h.empty() || !g_cache_slot.planted() || !cp || cache != cp || std::getenv("CUDA_CACHE_DISABLE")) r34cs_st.off_why = "not_turbos_cache";
    else if (lib_path.empty() || libs_dir.empty()) r34cs_st.off_why = "no_driver";
    else if ((r34cs_cli = r34sr::cli_path()).empty()) r34cs_st.off_why = "no_cli";
    else {
      r34cs_dir = h + "/secondrun", r34cs_cache = cache;
      if (!r34sr::mkdir1(r34cs_dir) || !r34sr::mkdir1(r34cs_dir + "/done") || !r34sr::mkdir1(r34cs_dir + "/cs")) r34cs_st.off_why = "no_dir";
      else if (r36ar_short(r34cs_dir)) r34cs_st.off_why = "short";   // (round 36 part Q, patch 0152: the last run ended before its helper; this one warms itself)
      else r34cs_state = 1, r34cs_working.store(true);
    }
  }
  return r34cs_state == 1;
}

// (warm thread, no lock held) The shapes of `j` and of the jobs queued behind it that the history does not mark done: one helper process replays
// them into the driver's cache, then they are marked done. True: skip the warm (the program is exiting and its helper was killed).
bool r34cs_before(const LibWarmJob& j) {
  if (!r34cs_ready()) return false;
  if (r34cs::exiting().load()) return true;
  std::vector<r34sr::LibShape> shapes;
  for (const LibGemm& g : j.gemms) shapes.push_back(r34cs::shape_of(g, j.math));
  {
    std::lock_guard<std::mutex> q(lib_warm_qmu);
    for (const LibWarmJob& o : lib_warm_q) {
      if (shapes.size() >= 4 * r34cs::kChunk) break;
      for (const LibGemm& g : o.gemms) shapes.push_back(r34cs::shape_of(g, o.math));
    }
  }
  const std::string done = r34cs_dir + "/done/L";
  auto todo = r34cs::pick(libs_dir, lib_ws_bytes, shapes, r34cs_seen, [&](const std::string& h) { return r34sr::exists(done + h); }, r34cs::kChunk,
                          &r34cs_st.already);
  if (todo.empty()) return false;
  for (const auto& [h, rec] : todo) r36ar_open.add(h, rec);   // (round 36 part Q, patch 0152: open until a helper finished them)
  r36ar_wait(r34cs_dir, todo);
  if (lib_warm_stop.load() || r34cs::exiting().load()) return true;
  if (todo.empty()) return false;
  api.cuCtxSetCurrent(ctx);
  size_t freeb = 0, total = 0;
  if (api.cuMemGetInfo(&freeb, &total) != 0 || !r34cs::mem_ok(freeb, r34cs::min_free_mib())) {
    ++r34cs_st.low_mem;
    r34cs_state = -1, r34cs_st.off_why = "low_memory";
    r34cs_working.store(false);   // (nor a helper after the run)
    return false;
  }
  std::vector<std::string> args = {r34cs_cli, "__turbo-secondrun-lib", lib_path, std::to_string(card_dev)};
  for (const auto& [h, rec] : todo) {
    const std::string f = r34cs_dir + "/cs/" + h + "." + std::to_string(::getpid()) + ".txt";
    if (r34sr::write_file(f, rec.data(), rec.size())) args.push_back(f);
  }
  if (args.size() == 4) return false;
  const auto t0 = std::chrono::steady_clock::now();
  r34cs_st.sent += args.size() - 4;
  if (r34cs::kill_at_exit() && !r34cs_st.helpers && !r34cs_busy.load()) {
    static std::once_flag once;
    std::call_once(once, [] { std::atexit(&r34cs::kill_helper_at_exit); });
  }
  r34cs_busy.store(true);
  const double w0 = r34cs_now();
  r34cs_wait_t0.store(w0);
  const int rc = r34cs::run_wait(args, r34cs::helper_env(r34cs_cache), r34cs::cap_s(), r34cs::idle(), &r34cs::helper_pid());
  const double waited = std::max(0.0, r34cs_now() - w0);
  r34cs_wait_t0.store(-1);
  r34cs_wait_s.store(r34cs_wait_s.load() + waited);   // (the warm thread is the only writer)
  r34cs_busy.store(false);
  r34cs_st.helper_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  ++r34cs_st.helpers;
  r34cs_st.last_rc = rc;
  if (rc == -2) ++r34cs_st.killed;
  if (r34cs::marks_done(rc)) {
    r34cs_st.shapes += args.size() - 4;
    for (const auto& [h, rec] : todo) {
      if (FILE* f = std::fopen((done + h).c_str(), "w")) std::fclose(f);
      r36ar_open.done(h);
      ::unlink((r34cs_dir + "/lq/" + h + ".txt").c_str());   // (round 36 part Q: queued by an earlier run whose helper did not get to it)
    }
  } else ++r34cs_st.failed;
  for (size_t i = 4; i < args.size(); ++i) ::unlink(args[i].c_str());
  return r34cs::exiting().load();
}

void r34cs_summary() const {
  if (r34cs_state == 0 && !r34cs_st.helpers) return;   // (no warm was asked for)
  std::fprintf(stderr, "host_gpu_coldstart: on=%d in_flight=%d helpers=%llu sent=%llu shapes=%llu already=%llu failed=%llu killed=%llu low_mem=%llu last_rc=%d helper_s=%.6f why=%s\n",
               r34cs_state == 1 ? 1 : 0, r34cs_busy.load() ? 1 : 0, static_cast<unsigned long long>(r34cs_st.helpers), static_cast<unsigned long long>(r34cs_st.sent), static_cast<unsigned long long>(r34cs_st.shapes),
               static_cast<unsigned long long>(r34cs_st.already), static_cast<unsigned long long>(r34cs_st.failed), static_cast<unsigned long long>(r34cs_st.killed),
               static_cast<unsigned long long>(r34cs_st.low_mem), r34cs_st.last_rc, r34cs_st.helper_s, *r34cs_st.off_why ? r34cs_st.off_why : "-");
}
