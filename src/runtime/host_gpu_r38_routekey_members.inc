  // ---- round 38 part T (patch 0230, docs/routekey-r38.md; vgpu/host_gpu_r38_routekey.hpp): VGPU_HOST_GPU_ROUTEKEY ----------------------------------------
  // Included from host_gpu_r28_route2_members.inc (inside Runtime::Impl). A program with no record under its own key is lent the record of its family's variant
  // whose arguments are most like its own, and gives it back when what it does is not what that variant did. mu held by the callers.
  bool r38rk_on = false;
  r38rk::Self r38rk_self;
  std::vector<uint16_t> r38rk_args;
  uint64_t r38rk_family = 0, r38rk_own = 0, r38rk_from = 0, r38rk_left_at = 0;
  bool r38rk_lent = false, r38rk_moved = false, r38rk_exact = false, r38rk_wrote = false, r38rk_left_now = false;
  const char* r38rk_left = "";
  double r38rk_alike = 0;
  size_t r38rk_variants = 0;
  r38rk::Variant r38rk_v;          // the lender, as it was
  r28route2::Record2 r38rk_rec;    // its record, as it was
  r38rk::Watch r38rk_watch;
  const MemoryManager* r38rk_mem = nullptr;   // the last launch's: what the program allocated, whatever the policy (res has only what the card's side tracks)
  std::string r38rk_path() const { return r28route2_path() + "k"; }

  // From r28route2_init, before the record is looked for.
  void r38rk_init() {
    r38rk_on = r29r3_on && r27_table_on && r27_table_read && !r28route2->user() && r38rk::on();
    if (!r38rk_on) return;
    r38rk_self = r38rk::make_self(r38rk::own_exe(), r27_cmdline);
    r38rk_args = r38rk::arg_marks(r38rk_self.argv, r38rk_self.prog.args);
  }
  void r38rk_take(const r28route2::Record2& r) {
    r28route2->set_defer(r36ar_defer());   // (as for the program's own record)
    r28route2->take(r, std::getenv("VGPU_HOST_GPU_ROUTE2_RETRY") && std::string(std::getenv("VGPU_HOST_GPU_ROUTE2_RETRY")) == "1", r37stop_over(r));
  }
  // The table was read and looked in for this run's own key (r27_sig, from the data files `files`); `found`: it is there. True: another variant's record was taken.
  bool r38rk_look(r38rf::File& t, const std::vector<std::pair<std::string, uint64_t>>& files, bool found) {
    if (!r38rk_on) return false;
    r38rk_own = r27_sig;
    r38rk_exact = found;
    r38rk_family = r38rk_self.family(files);
    if (found || !r38rk_family) return false;
    const r38rk::Families f = r38rk::read(r38rk_path());
    const bool began = r38rk_watch.sketch().units > 0;   // (a key found late: what has run so far is asked at once)
    const r38rk::Variant* v = r38rk::pick(f, r38rk_family, r38rk_args, [&](const r38rk::Variant& q) {
      const r28route2::Record2* it = t.find(q.key);
      return it && it->runs > 0 && (!began || !*r38rk_watch.differs_from(q.s));
    });
    if (!v) return false;
    r38rk_v = *v;
    r38rk_rec = *t.find(v->key);
    r38rk_alike = r38rk::alike(v->args, r38rk_args);
    r38rk_from = r27_sig = v->key;
    r38rk_lent = true;
    r38rk_watch.against(&r38rk_v.s);
    r38rk_take(r38rk_rec);
    return true;
  }
  // A unit was begun and has not run: `work` threads of the kernel `name` (r27_names; 0: a graph, or not told). The router's policy may change here.
  void r38rk_unit(uint64_t work, uint64_t name) {
    if (!r38rk_on) return;
    const bool point = r38rk_watch.unit(work, name);
    if (point) r38rk_watch.at_point(r38rk_mem ? r38rk_mem->used() : 0);
    if (!r38rk_lent) return;
    const char* why = r38rk_watch.differs(point);
    if (!*why && r28route2->slower_than_before()) why = "time";
    if (*why) r38rk_leave(why);
  }
  bool r38rk_take_left() { return std::exchange(r38rk_left_now, false); }   // (the caller asks the router again for the unit that is about to run)
  void r38rk_leave(const char* why) {
    r38rf::File t(r28route2_path(), r29r3_on, r38rf_on);
    if (r38rk_wrote) {   // (this run's first checkpoints are not the lender's)
      t.edit(r38rk_from) = r38rk_rec;
      t.write(r27_dir);
    }
    r38rk_lent = false;
    r38rk_left_now = true;
    r38rk_left = why;
    r38rk_left_at = r38rk_watch.sketch().units;
    r38rk_watch.against(nullptr);
    const r38rk::Families f = r38rk::read(r38rk_path());
    const r38rk::Variant* v = r38rk::pick(f, r38rk_family, r38rk_args, [&](const r38rk::Variant& q) {
      const r28route2::Record2* it = t.find(q.key);
      return q.key != r38rk_from && it && it->runs > 0 && !*r38rk_watch.differs_from(q.s);
    });
    const bool carded = r28route2->whole_run_of(r27::kCard);
    if (v) {   // (another variant is what this run is: its policy from here on. The run is not one policy's from its start: it prices nothing)
      r38rk_from = r27_sig = v->key;
      r38rk_moved = true;
      r28route2->move_to(*t.find(v->key));
    } else {
      r27_sig = r38rk_own;
      r38rk_from = 0;
      r28route2->disown();
      if (r36tf_on && r36tf::torch_loaded()) {   // (what a first run does: the card, when it has the simulated architecture)
        if (!start_sh) begin_start();
        if (r36tf_card_sm() == want_sm) {
          if (carded) r36tf_acted = r28route2->first_from_start(r27::kCard);
          else if (r28route2->go(r27::kCard)) {
            r36tf_acted = r36tf_moved = true;
            r36tf_pred0 = r28route2->predicted_cpu();
            r36tf_changes0 = side.changes, r36tf_side0 = side.moved, r36tf_runs0 = stats.card_runs;
          }
          if (r36tf_acted) r36tf_state = R36Tf::Card;
        }
      }
    }
    if (logging())
      std::fprintf(stderr, "host_gpu_routekey: unit %llu: not the lent record's workload (%s): %s\n", static_cast<unsigned long long>(r38rk_left_at), why,
                   r38rk_moved ? "another variant's" : "a program with no record");
  }
  // From r28route2_save, once the record is written (or not: a moved run): the families' file.
  void r38rk_note() {
    if (!r38rk_on || !r38rk_family) return;
    if (r38rk_watch.sketch().units != r28route2->meter().units()) r38rk_watch.hole();   // (units written down later, LAUNCHLANE: their work is not known)
    r38rk_wrote = true;
    r38rk::Families f = r38rk::read(r38rk_path());   // (another run may have written since)
    const std::vector<uint64_t> gone = r38rk::note(&f, r38rk_family, r27_sig, r38rk_args, r38rk_watch.sketch(), r27_sig == r38rk_own);
    if (!gone.empty()) {
      r38rf::File t(r28route2_path(), r29r3_on, r38rf_on);
      for (uint64_t k : gone) t.erase(k);
      t.write(r27_dir);
    }
    r38rk_variants = static_cast<size_t>(std::count_if(f.begin(), f.end(), [&](const r38rk::Variant& q) { return q.family == r38rk_family; }));
    r38rk::write(r38rk_path(), f);
  }
  void r38rk_summary() const {
    if (!r38rk_on) return;
    const r38rk::Sketch& s = r38rk_watch.sketch();
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr, "host_gpu_routekey: on=1 family=%016llx own=%016llx exact=%d lent=%d from=%016llx alike=%.2f left=%s left_at=%llu moved=%d variants=%zu units=%llu work=%llu points=%d holes=%d live_mib=%.1f\n",
                 ull(r38rk_family), ull(r38rk_own), r38rk_exact ? 1 : 0, r38rk_lent ? 1 : 0, ull(r38rk_from), r38rk_alike, *r38rk_left ? r38rk_left : "-", ull(r38rk_left_at), r38rk_moved ? 1 : 0,
                 r38rk_variants, ull(s.units), ull(s.work), s.n, s.holes ? 1 : 0, s.n ? s.live[s.n - 1] / 1048576.0 : 0.0);
  }
