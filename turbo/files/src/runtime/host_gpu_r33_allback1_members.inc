  // ---- round 33 part E (patch 0124, docs/allback1-r33.md): the all-card back-off from launch 1 (vgpu/host_gpu_r33_allback1.hpp) ----
  // r33allback1_start: for_device, after all_on is read and before the router (r27_init), so a run that starts backed off makes the router (=route)
  // or keeps all_on off (=1) before its first allocation. r33allback1_note: from r32allback_check when 0119 acts, mu held.
  const r33allback1::Mode r33allback1_mode = r33allback1::mode();
  bool r33allback1_started = false;   // this run started backed off from the record
  bool r33allback1_route = false;     // =route: r27_init makes the router whatever VGPU_HOST_GPU_ALL says
  bool r33allback1_wrote = false;
  std::string r33allback1_path;
  r33allback1::Record r33allback1_rec;
  void r33allback1_start(const std::string& profile_id) {
    if (r33allback1_mode == r33allback1::kOff || !r32allback_sw || !all_on || verify) return;
    const std::string dir = r27::table_dir(std::getenv("VGPU_HOST_GPU_ROUTE_DIR"), std::getenv("XDG_CACHE_HOME"), std::getenv("HOME"));
    if (dir.empty()) return;
    std::string cmdline, driver, card;   // (as r27_table_path and 0074 read them: the driver's own files, no driver call)
    if (FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
      char buf[4096];
      size_t n;
      while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && cmdline.size() < (1u << 16)) cmdline.append(buf, n);
      std::fclose(f);
    }
    if (FILE* f = std::fopen("/proc/driver/nvidia/version", "rb")) {
      char buf[256] = {};
      if (std::fgets(buf, sizeof buf, f)) driver = buf;
      std::fclose(f);
    }
    if (DIR* d = ::opendir("/proc/driver/nvidia/gpus")) {
      while (const dirent* e = ::readdir(d)) {
        if (e->d_name[0] == '.') continue;
        if (FILE* f = std::fopen((std::string("/proc/driver/nvidia/gpus/") + e->d_name + "/information").c_str(), "rb")) {
          char buf[256] = {};
          if (std::fgets(buf, sizeof buf, f)) card = buf;
          std::fclose(f);
        }
        break;
      }
      ::closedir(d);
    }
    r33allback1_path = dir + "/" + r33allback1::record_name(r27::program_key(cmdline, {}), profile_id, driver, card, "0124 " __DATE__ " " __TIME__);
    std::string text;
    if (FILE* f = std::fopen(r33allback1_path.c_str(), "rb")) {
      char buf[512];
      const size_t n = std::fread(buf, 1, sizeof buf, f);
      text.assign(buf, n);
      std::fclose(f);
    }
    r33allback1_rec = r33allback1::parse_record(text);
    if (!r33allback1::starts_backed(r33allback1_mode, r32allback_sw, all_on, verify != 0, r33allback1_rec)) return;
    r33allback1_started = true;
    r32allback_done = true;   // (0119's state: r27_apply and r28torchk_lib leave all_on off)
    all_on = false;
    steady_epoch = ~0ull;
    if (r33allback1_mode == r33allback1::kRoute) r33allback1_route = true;   // (the router decides; r32allback_host stays off)
    else r32allback_host = r32allback_to_cpu;
    if (logging())
      std::fprintf(stderr, "host_gpu_allback1: the record says all-card lost on this program (backed at launch %llu): it starts backed off (%s)\n",
                   static_cast<unsigned long long>(r33allback1_rec.at_launch), r33allback1_route ? "router" : r32allback_to_cpu ? "cpu" : "size rules");
  }
  void r33allback1_note() {
    if (!r33allback1::writes(r33allback1_mode, r33allback1_started) || r33allback1_path.empty() || r33allback1_wrote) return;
    r33allback1::Record r;
    r.valid = true, r.at_launch = r32allback_launch, r.at_changes = r32allback_changes, r.at_card = r32allback_card;
    const std::string dir = r33allback1_path.substr(0, r33allback1_path.rfind('/'));
    if (!r27::make_dirs(dir)) return;
    const std::string tmp = r33allback1_path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    const std::string s = r33allback1::format_record(r);
    const bool ok = std::fwrite(s.data(), 1, s.size(), f) == s.size();
    if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), r33allback1_path.c_str()) != 0) {
      ::unlink(tmp.c_str());
      return;
    }
    r33allback1_wrote = true;
  }
  void r33allback1_summary() const {
    if (r33allback1_mode == r33allback1::kOff && !logging()) return;
    std::fprintf(stderr, "host_gpu_allback1: on=%d route=%d record=%d started=%d wrote=%d rec_at_launch=%llu\n", static_cast<int>(r33allback1_mode), r33allback1_route ? 1 : 0,
                 r33allback1_rec.valid ? 1 : 0, r33allback1_started ? 1 : 0, r33allback1_wrote ? 1 : 0, static_cast<unsigned long long>(r33allback1_rec.at_launch));
  }
