  // ---- round 26 part home (patch 0064, docs/card-home-r26.md; vgpu/host_gpu_r26_home.hpp): the launch path's bookkeeping per launch ----
  // Members of Runtime::Impl, included in its body after host_gpu_r26_graph_members.inc.
  bool home_fast = true;                // VGPU_HOST_GPU_HOME_FAST=0: the walks of round 25 (every allocation, every launch)
  uint64_t home_backed_syncs = 0;       // the layout (syncs + 1) whose sparse window an earlier launch backed in full
  std::vector<Res*> home_touched;       // the allocations this launch pushed to
  std::vector<void*> home_params;       // the launch's argument pointers (into `args`, no copy)
  std::vector<Res*> home_dirty, home_todo;   // allocations noted by update_slot since the last push, and the push's list
  uint64_t home_epoch = 1, home_dirty_epoch = 0;   // moves when entries come or go: the noted list is then not vouched for
  struct HomeStats {
    uint64_t full_walks = 0, listed_walks = 0, fn_hits = 0, program_settles = 0, table_same = 0;
  } hs;

  // update_slot: an allocation with chunks only the simulator holds is noted for the next push.
  void home_note_dirty(Res& a) {
    if (!home_fast || home_dirty_epoch != home_epoch || a.r.count(Where::Host) == 0) return;
    home_dirty.push_back(&a);
    if (home_list_full(home_dirty.size(), res.size())) {
      home_dirty.clear();
      home_dirty_epoch = 0;
    }
  }

  // The push's list (Impl::launch): the noted allocations, or all of them (home_walk_all). The list is restarted for the next push.
  std::vector<Res*>& home_push_list() {
    std::vector<Res*>& todo = home_todo;
    todo.clear();
    if (!home_walk_all(home_fast, home_dirty_epoch, home_epoch)) {
      todo.swap(home_dirty);
      ++hs.listed_walks;
    } else {
      for (auto& [b, a] : res) todo.push_back(&a);
      ++hs.full_walks;
    }
    home_dirty.clear();
    home_dirty_epoch = home_epoch;
    return todo;
  }

  // The card's function of each kernel the card ran. Modules are never unloaded from the card (modules), so a CUfunction stays valid.
  struct HomeFn {
    const void* key;
    std::string name;
    CUfunction f;
  };
  std::unordered_map<const ptx::EntryFn*, HomeFn> home_fns;
  CUfunction home_function(const ptx::EntryFn& fn, const void* key) {
    const auto it = home_fns.find(&fn);
    if (it == home_fns.end() || !home_fn_same(it->second.key, key, it->second.name.size(), it->second.name.data(), fn.name.size(), fn.name.data())) return nullptr;
    ++hs.fn_hits;
    return it->second.f;
  }

  // sync_ptx_table's question without building the table: does the card's table hold the write map and each variable's address of this launch already?
  bool home_table_same(const ModuleCard& mc) {
    if (!launch_syms || mc.tab_vals.size() != 1 + mc.pc.globals.size() || mc.tab_vals[0] != wmap) return false;
    for (size_t i = 0; i < mc.pc.globals.size(); ++i) {
      const auto it = launch_syms->find(mc.pc.globals[i]);
      if (it == launch_syms->end() || it->second != mc.tab_vals[1 + i]) return false;
    }
    ++hs.table_same;
    return true;
  }

  void home_summary() {
    std::fprintf(stderr, "host_gpu_home: fast=%d tracked=%zu full_walks=%llu listed_walks=%llu program_settles=%llu fn_hits=%llu table_same=%llu\n", home_fast ? 1 : 0, res.size(),
                 static_cast<unsigned long long>(hs.full_walks), static_cast<unsigned long long>(hs.listed_walks), static_cast<unsigned long long>(hs.program_settles),
                 static_cast<unsigned long long>(hs.fn_hits), static_cast<unsigned long long>(hs.table_same));
  }
