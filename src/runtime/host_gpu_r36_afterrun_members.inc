// Round 36 part Q (patch 0152, docs/coldstart-r36.md): members of Runtime::Impl (vgpu/host_gpu_r36_afterrun.hpp has the rules). Included before
// host_gpu_r34_coldstart_members.inc, whose r34cs_before adds and removes the open shapes.
r36ar::Pending r36ar_open;
r36ar::Stats r36ar_st;   // (written on the warm thread; the exit reads it after lib_warm_halt)
static bool r36ar_on() {
  static const bool v = r36ar::on();
  return v;
}

// (6) Whether an earlier run was too short for its helper: asked once, by the start thread (r35cr_sw_skip) or the warm thread (r34cs_ready).
std::atomic<int> r36ar_short_st{0};   // 0 not asked, 1 yes, -1 no
std::atomic<uint64_t> r36ar_short_marks{0};
bool r36ar_short(const std::string& dir) {
  int v = r36ar_short_st.load();
  if (v) return v == 1;
  const int now = !r36ar_on() && r36ar::short_said(dir) ? 1 : -1;
  return (r36ar_short_st.compare_exchange_strong(v, now) ? now : v) == 1;
}
// (start thread or warm thread) A warm of such a run went well: its kernels are in the driver's cache, so no helper needs to do them.
void r36ar_warmed(const std::vector<LibGemm>& gemms, int math) {
  if (r36ar_short_st.load() != 1) return;
  const std::string h = history_dir();
  const char* cp = std::getenv("CUDA_CACHE_PATH");
  if (h.empty() || !g_cache_slot.planted() || !cp || h + "/cuda-cache" != cp || std::getenv("CUDA_CACHE_DISABLE")) return;
  for (const LibGemm& g : gemms) {
    const std::string rec = r34sr::lib_record(libs_dir, lib_ws_bytes, r34cs::shape_of(g, math));
    if (FILE* f = std::fopen((h + "/secondrun/done/L" + r34sr::hash_text(rec.data(), rec.size())).c_str(), "w")) std::fclose(f), ++r36ar_short_marks;
  }
}

// (warm thread, no lock held) An earlier run's helper works on shapes of `todo`: waits until it ends, has done them all, or this process exits, then
// drops from `todo` what is done.
void r36ar_wait(const std::string& dir, std::vector<std::pair<std::string, std::string>>& todo) {
  if (!r36ar::wait_for_queue(dir, todo)) return;
  const double t0 = r34cs_now();
  r34cs_wait_t0.store(t0);
  r34cs_busy.store(true);
  const auto drop = [&] {
    std::erase_if(todo, [&](const auto& x) {
      if (!r36ar::marked(dir, x.first)) return false;
      r36ar_open.done(x.first);
      return true;
    });
  };
  while (!lib_warm_stop.load() && !r34cs::exiting().load() && r34cs_now() - t0 < r34cs::cap_s()) {
    drop();
    if (todo.empty() || !r36ar::helper_busy(dir)) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  drop();
  const double s = std::max(0.0, r34cs_now() - t0);
  r34cs_wait_t0.store(-1);
  r34cs_wait_s.store(r34cs_wait_s.load() + s);   // (the warm thread is the only writer)
  r34cs_busy.store(false);
  ++r36ar_st.waits;
  r36ar_st.wait_s += s;
}

// lib_warm_halt, lib_warm_qmu held, before it empties the queue: the shapes the warm thread never reached.
void r36ar_take_queue() {
  if (!r36ar_on() || !r34cs_working.load()) return;
  for (const LibWarmJob& j : lib_warm_q)
    for (const LibGemm& g : j.gemms) {
      const std::string rec = r34sr::lib_record(libs_dir, lib_ws_bytes, r34cs::shape_of(g, j.math));
      r36ar_open.add(r34sr::hash_text(rec.data(), rec.size()), rec);
    }
}

// The exit, before 0132's own step, after every warm stopped: the open shapes of every device to the queue, and its helper started. With SECONDRUN on in
// the run its step does that: it is given the shapes, and loses those a helper finished since it noted them.
static void r36ar_finish(const std::vector<Impl*>& all) {
  Impl *first = nullptr, *second = nullptr;
  r34sr::LibNotes notes;
  uint64_t waits = 0;
  double wait_s = 0;
  for (Impl* im : all) {
    if (im->r34sr_state == 1 && !second) second = im;
    if (const uint64_t n = im->r36ar_short_marks.load()) {
      r36ar::say_short(history_dir() + "/secondrun", false);
      std::fprintf(stderr, "host_gpu_afterrun: short_marks=%llu\n", static_cast<unsigned long long>(n));
    }
    if (!im->r34cs_working.load()) continue;
    if (const int v = r36ar::short_verdict(r36ar_on(), im->r34cs_st.sent, im->r34cs_st.shapes)) r36ar::say_short(im->r34cs_dir, v > 0);
    if (!first) first = im;
    for (auto& x : im->r36ar_open.take(im->r34cs_dir)) notes.recs.push_back(std::move(x));
    waits += im->r36ar_st.waits, wait_s += im->r36ar_st.wait_s;
  }
  if (!first) return;
  const std::string dir = first->r34cs_dir;
  const size_t open = notes.recs.size();
  r34sr::Stats st;
  if (second) {
    for (Impl* im : all) std::erase_if(im->r34sr_libs.recs, [&](const auto& x) { return r36ar::marked(dir, x.first); });
    for (auto& x : notes.recs) second->r34sr_libs.recs.push_back(std::move(x));   // (a shape both noted is one file)
    st.helper = "secondrun";
  } else if (r36ar_on()) {
    std::vector<r34sr::Noted> none;
    r34sr::finish(dir, first->r34cs_cache, first->lib_path, first->card_dev, none, st, &notes);
  } else st.helper = "off";
  std::fprintf(stderr, "host_gpu_afterrun: on=%d open=%zu helper=%s write_s=%.6f spawn_s=%.6f waits=%llu wait_s=%.3f\n", r36ar_on() ? 1 : 0, open, st.helper, st.write_s,
               st.spawn_s, static_cast<unsigned long long>(waits), wait_s);
}

// Before the router reads its plan: whether a helper of an earlier run still works (r28route2::Session::set_defer).
bool r36ar_defer() const {
  if (mode != Mode::Turbo || !r35cr::on() || !r34cs::on()) return false;
  const std::string h = history_dir();
  return !h.empty() && r36ar::helper_busy(h + "/secondrun");
}
