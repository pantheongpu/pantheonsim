// pick_cubin: the cubin the driver runs from a fatbin. Apart from fatbin.cpp
// because it asks the SASS executor what it can run, and nvJitLink and
// nvFatbin, which are built from fatbin.cpp, carry no simulator.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "fatbin.hpp"
#include "vgpu/error.hpp"
#include "vgpu/host_gpu_rt.hpp"
#include "vgpu/host_gpu_r28_parse1.hpp"   // (round 28 part AE, patch 0084: VGPU_HOST_GPU_PARSE1)
#include "vgpu/host_gpu_r29_start.hpp"   // (round 29 part E, patch 0095: VGPU_HOST_GPU_START)
#include "vgpu/host_gpu_r30_firstfwd.hpp"   // (round 30 part H, patch 0107: VGPU_HOST_GPU_FIRSTFWD)
#include "vgpu/host_gpu_r33_parseahead.hpp"   // (round 34, patch 0144: the fill under _PICK)
#include "vgpu/sass/cubin.hpp"
#include "vgpu/sass/exec.hpp"

namespace vgpu::cuda {

// Round 28 part AE (patch 0084, VGPU_HOST_GPU_PARSE1): the images pick_cubin and extract_registered_ptx decompressed, kept for the card's fill.
vgpu::hostgpu::r28p1::DecodedKeep<FatbinPtx>& parse1_keep() {
  static vgpu::hostgpu::r28p1::DecodedKeep<FatbinPtx> k;
  return k;
}
bool parse1_keeping() { return vgpu::hostgpu::r28p1::parse1_on() && vgpu::hostgpu::turbo_selected(); }
namespace {
void parse1_put(const vgpu::hostgpu::r28p1::Key& k, std::vector<FatbinPtx>&& v) {
  parse1_keep().put(k, std::move(v));
  ++vgpu::hostgpu::r28p1::counts().kept;
}
// The kept list for `k` (true), counted; false: the caller decompresses.
bool parse1_take(const vgpu::hostgpu::r28p1::Key& k, std::vector<FatbinPtx>* out) {
  vgpu::hostgpu::r28p1::Counts& c = vgpu::hostgpu::r28p1::counts();
  if (!parse1_keep().take(k, out)) {
    ++c.missed;
    return false;
  }
  ++c.taken;
  for (const FatbinPtx& e : *out) c.taken_bytes += e.text.size();
  return true;
}
}  // namespace

std::string pick_cubin(const void* fatbin, uint32_t cc) {
  if (const char* v = std::getenv("VGPU_SASS"); v && v[0] == '0') return {};
  std::vector<FatbinPtx> elfs;
  try {
    // (round 29 part E, patch 0095: only the architecture the pick below takes is decompressed; if that leaves nothing it can run, the old walk)
    const uint32_t best_arch = vgpu::hostgpu::r29_start_on() ? best_elf_arch(fatbin, cc) : 0;
    if (best_arch) elfs = extract_elf_best_for(fatbin, best_arch);
    if (!best_arch || !std::any_of(elfs.begin(), elfs.end(), [&](const FatbinPtx& e) {
          return e.text.size() >= 64 && e.text[0] == 0x7f &&
                 vgpu::sass::runs_on(static_cast<int>(e.arch),
                                     vgpu::sass::cubin_arch_specific(reinterpret_cast<const uint8_t*>(e.text.data()), e.text.size()),
                                     static_cast<int>(cc));
        }))
      elfs = extract_elf_for(fatbin, cc);
  } catch (const Error&) {
    return {};
  }
  // The image the driver runs: the newest the device can run (the same major
  // and a minor no newer than the device's), where an sm_XYa image runs on XY
  // alone -- so on a cc 10.3 or 10.7 profile an sm_100a cubin is no candidate,
  // and the fatbin's PTX (when it has some the device can use) is what runs.
  // Of two images for one architecture the arch-specific one wins, as for PTX
  // (pick_ptx).
  const FatbinPtx* best = nullptr;
  bool best_specific = false;
  for (const FatbinPtx& e : elfs) {
    if (e.text.size() < 64 || e.text[0] != 0x7f) continue;
    uint16_t type;
    std::memcpy(&type, e.text.data() + 16, 2);
    if (type != 2 /* ET_EXEC */) continue;
    const bool specific =
        vgpu::sass::cubin_arch_specific(reinterpret_cast<const uint8_t*>(e.text.data()), e.text.size());
    if (!vgpu::sass::runs_on(static_cast<int>(e.arch), specific, static_cast<int>(cc))) continue;
    if (!best || e.arch > best->arch || (e.arch == best->arch && specific && !best_specific)) {
      best = &e;
      best_specific = specific;
    }
  }
  if (!best) return {};
  // SASS the executor cannot run all of yet gives way to the fatbin's PTX,
  // when it has some; VGPU_SASS=1 insists on the SASS (to find what is
  // missing), and VGPU_SASS_LOG=1 says when a fatbin falls back.
  const char* force = std::getenv("VGPU_SASS");
  if (!(force && force[0] == '1')) {
    std::string why;
    try {
      why = vgpu::sass::unsupported(reinterpret_cast<const uint8_t*>(best->text.data()), best->text.size());
    } catch (const Error& e) {
      why = e.message();
    }
    if (!why.empty()) {
      // PTX this device can JIT, that is: a fatbin whose only PTX is for a newer architecture (an sm_80 build
      // that also embeds compute_90) has nothing to fall back on here, and the SASS runs.
      bool has_ptx = false;
      try {
        for (const FatbinPtx& p : extract_ptx(fatbin)) has_ptx = has_ptx || ptx_runs_on(p, cc);
      } catch (const Error&) {
      }
      if (has_ptx) {
        if (const char* log = std::getenv("VGPU_SASS_LOG"); log && log[0] == '1')
          std::fprintf(stderr, "[vgpu] running PTX instead of SASS: %s\n", why.c_str());
        return {};
      }
    }
  }
  if (const char* log = std::getenv("VGPU_SASS_LOG"); log && log[0] == '1')
    std::fprintf(stderr, "[vgpu] running SASS: an sm_%u cubin\n", best->arch);
  // (round 30 part H, patch 0107: with FIRSTFWD the card is given the cut a kernel runs from, so nothing is kept for a fill that would not come)
  if (parse1_keeping() && !vgpu::hostgpu::r30ff::switch_on()) {   // (round 28 part AE: the card's fill for this architecture takes the decompressed cubins)
    std::string out = best->text;
    parse1_put({fatbin, cc, vgpu::hostgpu::r28p1::Walk::Elf}, std::move(elfs));
    return out;
  }
  return best->text;
}

bool parse1_take_ptx_for_sim(const void* fatbin, uint32_t cc, std::vector<FatbinPtx>* out) {
  return parse1_take({fatbin, cc, vgpu::hostgpu::r28p1::Walk::PtxSim}, out);
}

void parse1_keep_ptx(const void* fatbin, const std::vector<FatbinPtx>& ptxs) {
  std::vector<FatbinPtx> copy = ptxs;   // (a memory copy: the caller moves its text out; zstd costs far more)
  parse1_put({fatbin, 0, vgpu::hostgpu::r28p1::Walk::Ptx}, std::move(copy));
}

// ---- host-GPU turbo mode ----

namespace {
bool turbo_selected() { return vgpu::hostgpu::turbo_selected(); }

void add_cubin(vgpu::hostgpu::CardSource& src, const char* data, size_t n, uint32_t arch_hint) {
  if (n < 64 || static_cast<unsigned char>(data[0]) != 0x7f) return;
  uint16_t type;
  std::memcpy(&type, data + 16, 2);
  if (type != 2 /* ET_EXEC: a linked image; the driver cannot load a relocatable one */) return;
  vgpu::hostgpu::CardCandidate c;
  c.kind = vgpu::hostgpu::CardCandidate::Cubin;
  const uint32_t arch = arch_hint ? arch_hint : cubin_arch(data, n);
  if (!arch) return;
  c.arch = static_cast<int>(arch);
  c.suffix = vgpu::sass::cubin_arch_specific(reinterpret_cast<const uint8_t*>(data), n) ? 'a' : 0;
  c.bytes.assign(data, n);
  src.candidates.push_back(std::move(c));
}

void add_ptx(vgpu::hostgpu::CardSource& src, const std::string& text, uint32_t header_arch) {
  vgpu::hostgpu::CardCandidate c;
  c.kind = vgpu::hostgpu::CardCandidate::Ptx;
  int arch = 0;
  char suffix = 0;
  if (!vgpu::hostgpu::ptx_target_of(text, &arch, &suffix)) arch = static_cast<int>(header_arch);
  if (!arch) return;
  c.arch = arch;
  c.suffix = suffix;
  c.bytes = text;
  src.candidates.push_back(std::move(c));
}

std::shared_ptr<const vgpu::hostgpu::CardSource> finish(std::shared_ptr<vgpu::hostgpu::CardSource> s) {
  if (s->candidates.empty()) return nullptr;
  return s;
}
}  // namespace

std::shared_ptr<const vgpu::hostgpu::CardSource> card_source_from_fatbin(const void* fatbin) {
  if (!turbo_selected() || !fatbin) return nullptr;
  auto s = std::make_shared<vgpu::hostgpu::CardSource>();
  try {
    for (const FatbinPtx& e : extract_elf(fatbin)) add_cubin(*s, e.text.data(), e.text.size(), e.arch);
  } catch (const Error&) {
  }
  try {
    for (const FatbinPtx& p : extract_ptx(fatbin)) add_ptx(*s, p.text, p.arch);
  } catch (const Error&) {
  }
  return finish(std::move(s));
}

// Round 18 (patch 0036): the same images, read when the card first needs them and only those a card of `host_sm` can run (the cubins of its major and no
// newer, by extract_elf_for, which skips the others without decompressing them; every PTX, which may be retargeted). For a fatbin the program registered,
// whose bytes stay where they are while its kernels can be launched.
namespace {
// Round 34 (patch 0144): with only the image the card takes decompressed, whether that is possible. True: `s` holds the cubins and that image (or the
// cubins alone). False: nothing added, the caller reads every PTX image. Counted in host_gpu_parseahead's fill_one/fill_cubin/fill_all. With PARSE1
// keeping (`keep_sim`), the image is also kept for the simulator's walk when it is the one that walk picks on a card of host_sm (fill_sim): the walk
// took the whole list's runnable images before, and pick_ptx over those and over the one image give the same image.
bool fill_ptx_picked(const void* fatbin, int host_sm, bool keep_sim, vgpu::hostgpu::CardSource& s) {
  const size_t ncub = s.candidates.size();
  long sim_index = -1;
  std::vector<long> head_of;   // (meta's PTX entries -> the fatbin's PTX image index; add_ptx skips an image with no architecture)
  FatbinPtx one;
  long index = -1;
  bool none = false;
  const auto pick = [&](const std::vector<FatbinPtx>& heads) -> long {
    vgpu::hostgpu::CardSource meta;   // (the whole list's kinds and targets, as pick_card_image reads them; no bytes)
    for (size_t i = 0; i < ncub; ++i) {
      vgpu::hostgpu::CardCandidate c;
      c.kind = s.candidates[i].kind, c.arch = s.candidates[i].arch, c.suffix = s.candidates[i].suffix;
      meta.candidates.push_back(std::move(c));
    }
    for (size_t h = 0; h < heads.size(); ++h) {
      const size_t before = meta.candidates.size();
      add_ptx(meta, heads[h].text, heads[h].arch);
      if (meta.candidates.size() > before) {
        meta.candidates.back().bytes.clear();
        head_of.push_back(static_cast<long>(h));
      }
    }
    if (keep_sim && !heads.empty()) {   // (the image the simulator's own pick takes on a card of host_sm: pick_ptx skips what does not run)
      const size_t q = pick_ptx(heads, static_cast<uint32_t>(host_sm));
      if (q < heads.size() && ptx_runs_on(heads[q], static_cast<uint32_t>(host_sm))) sim_index = static_cast<long>(q);
    }
    const int p = vgpu::hostgpu::pick_card_image(meta.candidates, host_sm);
    if (p < 0) {
      none = true;
      return -1;
    }
    if (static_cast<size_t>(p) < ncub) return -1;   // (a cubin: no PTX image is read)
    return head_of[static_cast<size_t>(p) - ncub];
  };
  try {
    if (!extract_ptx_picked_by(fatbin, pick, &one, &index) || none) return false;
  } catch (const Error&) {
    return false;
  }
  vgpu::hostgpu::r33pa::Stats& st = vgpu::hostgpu::r33pa::stats();
  if (index < 0) {
    ++st.fill_cubin;
    return true;
  }
  if (keep_sim && sim_index == index) {   // (PARSE1: the fill came first; the simulator's walk takes this image, as it took the whole list's runnable ones)
    std::vector<FatbinPtx> sim{one};
    parse1_put({fatbin, static_cast<uint32_t>(host_sm), vgpu::hostgpu::r28p1::Walk::PtxSim}, std::move(sim));
    ++st.fill_sim;
  }
  add_ptx(s, one.text, one.arch);
  ++st.fill_one;
  return true;
}
}  // namespace

void card_fill_from_fatbin(const void* fatbin, int host_sm, bool pick, std::vector<vgpu::hostgpu::CardCandidate>* out) {
  vgpu::hostgpu::CardSource s;
  const bool keep = parse1_keeping();   // (round 28 part AE: what the simulator's walk decompressed, when it is kept)
  try {
    std::vector<FatbinPtx> elfs;
    if (!keep || !parse1_take({fatbin, static_cast<uint32_t>(host_sm), vgpu::hostgpu::r28p1::Walk::Elf}, &elfs)) elfs = extract_elf_for(fatbin, static_cast<uint32_t>(host_sm));
    for (const FatbinPtx& e : elfs) add_cubin(s, e.text.data(), e.text.size(), e.arch);
  } catch (const Error&) {
  }
  try {
    std::vector<FatbinPtx> ptxs;
    const bool taken = keep && parse1_take({fatbin, 0, vgpu::hostgpu::r28p1::Walk::Ptx}, &ptxs);
    // (round 34, patch 0144: under _PICK the simulator's walk keeps nothing here, and every PTX image read for a list the card takes one of was
    // the LOAD workers' 16 CPU-seconds on Ollama's 153 fatbins of 12 images: only the image it takes is read)
    if (!taken && pick && fill_ptx_picked(fatbin, host_sm, keep, s)) {
      *out = std::move(s.candidates);
      return;
    }
    if (!taken && pick) ++vgpu::hostgpu::r33pa::stats().fill_all;
    if (!taken) ptxs = extract_ptx(fatbin);
    for (const FatbinPtx& p : ptxs) add_ptx(s, p.text, p.arch);
    if (keep && !taken) {   // (the fill came first: the simulator's walk takes the images that run on the card's architecture)
      std::vector<FatbinPtx> sim;
      for (FatbinPtx& p : ptxs)
        if (ptx_runs_on(p, static_cast<uint32_t>(host_sm))) sim.push_back(std::move(p));
      if (!sim.empty()) parse1_put({fatbin, static_cast<uint32_t>(host_sm), vgpu::hostgpu::r28p1::Walk::PtxSim}, std::move(sim));
    }
  } catch (const Error&) {
  }
  *out = std::move(s.candidates);
}

namespace {
void fill_from_fatbin(const void* fatbin, int host_sm, std::vector<vgpu::hostgpu::CardCandidate>* out) {
  card_fill_from_fatbin(fatbin, host_sm, vgpu::hostgpu::r33pa::pick_on() && turbo_selected(), out);
}
// Round 30 part H (patch 0107): card_source_for_cut's fill (`ctx` is the CutCardCtx).
void fill_for_cut(const void* ctx, int host_sm, std::vector<vgpu::hostgpu::CardCandidate>* out) {
  const auto* c = static_cast<const CutCardCtx*>(ctx);
  const char* b = c->image->data();
  const size_t n = c->image->size();
  const uint32_t arch = cubin_arch(b, n);
  const bool specific = vgpu::sass::cubin_arch_specific(reinterpret_cast<const uint8_t*>(b), n);
  uint32_t best = 0;
  try {
    best = best_elf_arch(c->fatbin, static_cast<uint32_t>(host_sm));
  } catch (const Error&) {
  }
  const bool no_cut = vgpu::hostgpu::r30ff::cuts_refused().load(std::memory_order_relaxed);   // (round 36, patch 0155)
  if (!no_cut && arch && static_cast<uint32_t>(host_sm) == c->sim_cc && best == arch && vgpu::hostgpu::cubin_runs_on(static_cast<int>(arch), specific, host_sm)) {
    vgpu::hostgpu::CardSource s;
    add_cubin(s, b, n, arch);
    if (!s.candidates.empty()) {
      ++vgpu::hostgpu::r30ff::stats().card_same;
      *out = std::move(s.candidates);
      return;
    }
  }
  ++vgpu::hostgpu::r30ff::stats().card_fatbin;
  fill_from_fatbin(c->fatbin, host_sm, out);
}
// Round 36 part S (patch 0155): the images of the module a cut was made of, for a card whose driver refused the cut.
void whole_for_cut(const void* ctx, int host_sm, std::vector<vgpu::hostgpu::CardCandidate>* out) {
  fill_from_fatbin(static_cast<const CutCardCtx*>(ctx)->fatbin, host_sm, out);
}
}  // namespace

std::shared_ptr<const vgpu::hostgpu::CardSource> card_source_for_cut(const CutCardCtx* ctx) {
  if (!turbo_selected() || !ctx || !ctx->fatbin || !ctx->image) return nullptr;
  auto s = std::make_shared<vgpu::hostgpu::CardSource>();
  s->fatbin = ctx;
  s->fill = fill_for_cut;
  if (vgpu::hostgpu::r30ff::fallback_on()) s->whole = whole_for_cut;   // (round 36, patch 0155)
  return s;
}

std::shared_ptr<const vgpu::hostgpu::CardSource> card_source_from_registered_fatbin(const void* fatbin) {
  if (!turbo_selected() || !fatbin) return nullptr;
  if (const char* v = std::getenv("VGPU_HOST_GPU_LAZY_IMAGES"); v && v[0] == '0') return card_source_from_fatbin(fatbin);
  auto s = std::make_shared<vgpu::hostgpu::CardSource>();
  s->fatbin = fatbin;
  s->fill = fill_from_fatbin;
  return s;
}

std::shared_ptr<const vgpu::hostgpu::CardSource> card_source_from_cubin(const void* cubin, size_t bytes) {
  if (!turbo_selected() || !cubin) return nullptr;
  auto s = std::make_shared<vgpu::hostgpu::CardSource>();
  add_cubin(*s, static_cast<const char*>(cubin), bytes, 0);
  return finish(std::move(s));
}

std::shared_ptr<const vgpu::hostgpu::CardSource> card_source_from_ptx(const std::string& ptx) {
  if (!turbo_selected() || ptx.empty()) return nullptr;
  auto s = std::make_shared<vgpu::hostgpu::CardSource>();
  add_ptx(*s, ptx, 0);
  return finish(std::move(s));
}

}  // namespace vgpu::cuda
