// Round 36 part C7 (patch 0192, docs/frameworks-r36.md): a cuDNN execution plan written out and read back, with VGPU_HOST_GPU_FRAMEWORKS=1. XLA (JAX, and
// TensorFlow's XLA) builds a convolution's plan while it compiles, keeps the text cudnn-frontend makes of it, and builds the plan again from that text before
// it runs it. Without this the text names no graph and the second build fails. The text holds the whole engine configuration (the operation graph with it), so
// another process can read it (XLA's compilation cache). A configuration that stands for one of the card's (VGPU_HOST_GPU_CONVPLAN) is read back only in the
// process that wrote it: its name means nothing elsewhere, and the build is refused there.
struct R36Text {
  static constexpr const char* kHead = "{\"library\":\"VirtualGPU\",\"engine_config\":\"";
  static std::mutex& mu() { static std::mutex m; return m; }
  static std::map<int64_t, std::shared_ptr<const R36Card>>& cards() { static auto* m = new std::map<int64_t, std::shared_ptr<const R36Card>>; return *m; }

  std::string out;
  template <class T> void put(T v) { out.append(reinterpret_cast<const char*>(&v), sizeof v); }
  void put_desc(const Desc* d) {
    put<int32_t>(d->type);
    put<uint8_t>(d->finalized);
    put<int64_t>(d->r36_card ? d->r36_card->id : 0);
    put<int64_t>(d->r36_card ? ::getpid() : 0);
    if (d->r36_card) { std::lock_guard<std::mutex> l(mu()); cards()[d->r36_card->id] = d->r36_card; }
    uint32_t n = 0;
    for (const auto& [name, a] : d->attrs) n += kept(a);
    put(n);
    for (const auto& [name, a] : d->attrs) {
      if (!kept(a)) continue;
      put<int32_t>(name), put<int32_t>(a.type), put<int64_t>(a.count);
      if (a.type != CUDNN_TYPE_BACKEND_DESCRIPTOR) { put<uint64_t>(a.bytes.size()); out.append(reinterpret_cast<const char*>(a.bytes.data()), a.bytes.size()); continue; }
      for (int64_t i = 0; i < a.count; ++i) {
        const Desc* c = d->desc(name, static_cast<size_t>(i));
        put<uint8_t>(c != nullptr);
        if (c) put_desc(c);
      }
    }
  }
  static bool kept(const Attr& a) { return a.type != CUDNN_TYPE_HANDLE && a.type != CUDNN_TYPE_VOID_PTR; }   // (addresses of this process)

  const uint8_t* at = nullptr;
  const uint8_t* end = nullptr;
  template <class T> bool get(T* v) {
    if (static_cast<size_t>(end - at) < sizeof *v) return false;
    std::memcpy(v, at, sizeof *v);
    at += sizeof *v;
    return true;
  }
  bool get_desc(Desc* d, int depth) {
    int32_t type = 0;
    uint8_t fin = 0;
    int64_t card = 0, pid = 0;
    uint32_t n = 0;
    if (depth > 16 || !get(&type) || !get(&fin) || !get(&card) || !get(&pid) || !get(&n)) return false;
    d->type = static_cast<cudnnBackendDescriptorType_t>(type);
    d->finalized = fin;
    if (card) {
      std::lock_guard<std::mutex> l(mu());
      const auto it = cards().find(card);
      if (pid != ::getpid() || it == cards().end()) return false;
      d->r36_card = it->second;
    }
    for (uint32_t k = 0; k < n; ++k) {
      int32_t name = 0, t = 0;
      int64_t count = 0;
      if (!get(&name) || !get(&t) || !get(&count) || count < 0 || count > (int64_t{1} << 24)) return false;
      const auto aname = static_cast<cudnnBackendAttributeName_t>(name);
      const auto atype = static_cast<cudnnBackendAttributeType_t>(t);
      if (atype != CUDNN_TYPE_BACKEND_DESCRIPTOR) {
        uint64_t bytes = 0;
        if (!get(&bytes) || bytes > static_cast<uint64_t>(end - at) || bytes != elem_size(atype) * static_cast<uint64_t>(count)) return false;
        d->set(aname, atype, count, at);
        at += bytes;
        continue;
      }
      std::vector<Desc*> kids;
      for (int64_t i = 0; i < count; ++i) {
        uint8_t have = 0;
        if (!get(&have)) return false;
        kids.push_back(nullptr);
        if (!have) continue;
        d->owned.push_back(std::make_unique<Desc>());
        if (!get_desc(kids.back() = d->owned.back().get(), depth + 1)) return false;
      }
      if (count) d->set(aname, atype, count, kids.data());
    }
    return true;
  }
};

// The text of a plan (with its terminating zero counted by the caller), "" when it has no configuration.
// (Since the move into one tree the plan text is cudnn_backend.cpp's own plan_text and load_plan; these two are kept for the round's notes.)
[[maybe_unused]] static std::string r36_plan_text(const Desc* plan) {
  const Desc* cfg = plan->desc(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG);
  if (!cfg) return "";
  R36Text t;
  t.put_desc(cfg);
  std::string s = R36Text::kHead;
  for (const char c : t.out) s += "0123456789abcdef"[static_cast<uint8_t>(c) >> 4], s += "0123456789abcdef"[c & 15];
  return s + "\"}";
}
// A plan that was given such a text and no configuration gets the configuration in it. False: the text is not one of ours, or is cut short.
[[maybe_unused]] static bool r36_plan_from_text(Desc* plan) {
  const Attr* a = plan->get(CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION);
  if (!a) return false;
  const std::string s(a->bytes.begin(), a->bytes.end()), head = R36Text::kHead;
  const size_t stop = s.find('"', head.size());
  if (s.compare(0, head.size(), head) != 0 || stop == std::string::npos || (stop - head.size()) % 2) return false;
  const auto hex = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
  std::vector<uint8_t> raw;
  for (size_t i = head.size(); i < stop; i += 2) {
    if (hex(s[i]) < 0 || hex(s[i + 1]) < 0) return false;
    raw.push_back(static_cast<uint8_t>(hex(s[i]) << 4 | hex(s[i + 1])));
  }
  R36Text t;
  t.at = raw.data(), t.end = raw.data() + raw.size();
  auto cfg = std::make_unique<Desc>();
  if (!t.get_desc(cfg.get(), 0) || t.at != t.end || cfg->type != CUDNN_BACKEND_ENGINECFG_DESCRIPTOR) return false;
  Desc* p = cfg.get();
  plan->owned.push_back(std::move(cfg));
  plan->set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &p);
  return true;
}
