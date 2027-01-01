  // Enterprise turbo (round 23, patch 0052, docs/ergo-profile-r23.md), included inside struct Runner in cudnn_backend.cpp: patch 0026's attention
  // (vgpu::turbo_sdpa) with K and V read where they lie in device memory instead of copied out a chunk at a time on the calling thread.
  //
  // A decode step of a global Ergo layer at a context of 32768 reads 128 MiB of K and V; 0026 copied it with cudaMemcpy on the calling thread
  // (about 12 GB/s on one core) before its pieces of work ran, and cut the product with V by query rows (16 pieces for 64 query heads over 8
  // value heads). Here both operands are held open with patch 0024's view (vgpu_turbo_with_device_view_v1: MemoryManager::view_run, under the
  // API lock a copy would hold, which is recursive, so the second view nests in the first), and turbo_sdpa runs with copy_anywhere: each piece
  // of work copies its own block of 256 keys out of the pieces, and the product with V is cut by block of keys. turbo_sdpa computes the same
  // function either way (tests/unit/test_turbo_sdpa.cpp, "however cut"), so the bits are 0026's.
  //
  // Returns 1 when the operation ran this way (res filled), 0 when it ran and attention() refused (an operand not finite: the caller then
  // returns false as before, and the exact path runs), -1 when a view was not given (memory that is not plain device memory, a fault
  // injection armed, VGPU_TURBO_GATTN_VIEW=0): the caller then copies as 0026 does.
  template <class Par>
  int gattn_viewed(vgpu::turbo_sdpa::Shape s, const std::vector<float>& qf, const GTensor& tk, const GTensor& tv, Par& par, vgpu::turbo_sdpa::Result* res) {
    static const bool on = [] {
      const char* v = std::getenv("VGPU_TURBO_GATTN_VIEW");
      return !(v && v[0] == '0');
    }();
    if (!on) return -1;
    struct Side {
      const GTensor* t;
      std::unique_ptr<vgpu::turbo_fp4::Rows> rows;
    };
    // The span from the tensor's first element to the end of the last kept key of its last (batch, head): what the copies can ask for.
    const auto span = [&](const GTensor& t) {
      const vc::Layout& l = t.l;
      return static_cast<size_t>((s.B - 1) * l.strides[0] + (l.dims[1] - 1) * l.strides[1] + s.c1 * l.strides[2]) * 2;
    };
    struct Ctx {
      const void* vptr;
      vgpu::turbo_sdpa::Shape* s;
      const std::vector<float>* qf;
      Side k, v;
      Par* par;
      vgpu::turbo_sdpa::Result* res;
      size_t vspan;
      int rc = -1;
    } c{ptr_of(tv.uid), &s, &qf, {&tk, nullptr}, {&tv, nullptr}, &par, res, span(tv)};
    vgpu_turbo_with_device_view_v1(ptr_of(tk.uid), span(tk), [](void* vk, const vgpu::MemoryManager::ViewPiece* kp, size_t kn) {
      Ctx& c = *static_cast<Ctx*>(vk);
      std::vector<vgpu::turbo_gemv::Piece> ks(kn);
      for (size_t i = 0; i < kn; ++i) ks[i] = {kp[i].host, kp[i].len, kp[i].fill};
      c.k.rows = std::make_unique<vgpu::turbo_fp4::Rows>(ks.data(), ks.size());
      vgpu_turbo_with_device_view_v1(c.vptr, c.vspan, [](void* vv, const vgpu::MemoryManager::ViewPiece* vp, size_t vn) {
        Ctx& c = *static_cast<Ctx*>(vv);
        std::vector<vgpu::turbo_gemv::Piece> vs(vn);
        for (size_t i = 0; i < vn; ++i) vs[i] = {vp[i].host, vp[i].len, vp[i].fill};
        c.v.rows = std::make_unique<vgpu::turbo_fp4::Rows>(vs.data(), vs.size());
        const auto copier = [](const Side& side) {
          return [&side](uint16_t* dst, int64_t b, int64_t h, int64_t key0, int64_t n) {
            const vc::Layout& l = side.t->l;
            const uint64_t off = static_cast<uint64_t>(b * l.strides[0] + h * l.strides[1] + key0 * l.strides[2]) * 2;
            const uint64_t len = static_cast<uint64_t>(n * l.dims[3]) * 2;
            if (off + len > side.rows->bytes()) return false;
            thread_local size_t hint = 0;   // (any value is a valid start: Rows::at starts over when it is past the offset)
            const uint8_t* p = side.rows->at(off, len, reinterpret_cast<uint8_t*>(dst), &hint);
            if (p != reinterpret_cast<const uint8_t*>(dst)) std::memcpy(dst, p, static_cast<size_t>(len));
            return true;
          };
        };
        c.s->copy_anywhere = true;
        c.rc = vgpu::turbo_sdpa::attention(*c.s, c.qf->data(), copier(c.k), copier(c.v), *c.par, c.res, vgpu::simd::turbo::detect()) ? 1 : 0;
      }, &c);
    }, &c);
    if (c.rc >= 0 && std::getenv("VGPU_TURBO_GATTN_TRACE"))   // for tests: K and V were read in place
      std::fprintf(stderr, "[gattn-view] K and V read in place: %s\n", c.rc == 1 ? "computed" : "refused");
    return c.rc;
  }

  // try_gattn's host computation (patch 0026's ts::attention call): in place when the views are given, else with 0026's copies.
  template <class Par, class Copier>
  bool gattn_host(const vgpu::turbo_sdpa::Shape& s, const std::vector<float>& qf, const GTensor& tk, const GTensor& tv, Par& par, vgpu::turbo_sdpa::Result* res,
                  Copier& copier) {
    if (const int rc = gattn_viewed(s, qf, tk, tv, par, res); rc >= 0) return rc == 1;
    return vgpu::turbo_sdpa::attention(s, qf.data(), copier(tk), copier(tv), par, res, vgpu::simd::turbo::detect());
  }
