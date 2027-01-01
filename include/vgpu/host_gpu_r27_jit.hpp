// Round 27 part H (patch 0065, docs/card-eligible-r27.md): the card runs kernels whose module has no image the card can load as it is.
//
// Before this patch (vgpu/host_gpu_source.hpp pick_card_image / pick_retarget_image) a module stayed in the simulator, with `refuse_is_image`, when
// it held only cubins for another architecture and PTX whose target is newer than the card (an sm_90 build on an sm_89 card: moe_ergo, swa_decode),
// unless the card was an sm_80/86/87 and the PTX said exactly `.target sm_90`. This header widens that, with no simulator state and no CUDA (unit
// tested on any machine, tests/unit/test_turbo_card_jit_r27.cpp):
//
//   1. any PTX whose target is newer than the card (`sm_90`, `sm_90a`, `sm_100f`, `sm_120a`, ...) is given to the card with its `.target` rewritten to
//      the card's, provided its text uses no form the card's architecture lacks (r27_retarget_refusal: the sm_90-and-later forms scan_ptx_for_card
//      already refuses, plus the forms ptxas rejects below sm_90 / sm_89 / sm_80). Of several, the lowest target above the card is taken (it can use
//      the fewest forms the card lacks); a plain target before an `f` before an `a` one.
//   2. PTX whose `.version` is newer than the card's driver takes has its `.version` lowered to the driver's (r27_lower_ptx_version). The driver's own
//      compiler is the feature check: if the text uses anything newer, the load fails and the module stays in the simulator as before (load_failed).
//
// (A cache of the card's compiled image on disk was tried and dropped: the driver's own compute cache, which turbo plants beside the history, already
// keeps it, and it was as fast warm and 3.7 s faster cold on granite3.1-moe:1b; docs/card-eligible-r27.md section 2.)
//
// Switch: VGPU_HOST_GPU_JIT_WIDE=0 restores the rule before this patch (only plain sm_90 PTX on an sm_80/86/87 card).
#pragma once

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "vgpu/host_gpu_source.hpp"

namespace vgpu::hostgpu {

// ---- the switches -------------------------------------------------------------------------------------------------------------------------
inline bool r27_env_off(const char* name) {
  const char* v = std::getenv(name);
  return v && v[0] == '0' && !v[1];
}
inline bool r27_wide_on() { return !r27_env_off("VGPU_HOST_GPU_JIT_WIDE"); }

// ---- PTX ISA versions -----------------------------------------------------------------------------------------------------------------------
// `.version X.Y` of a PTX text as X*10+Y (8.7 -> 87, 9.0 -> 90); 0 when the text has none or it cannot be read.
inline int r27_ptx_isa_of(const std::string& text, size_t* at_out = nullptr, size_t* len_out = nullptr) {
  for (size_t at = text.find(".version"); at != std::string::npos; at = text.find(".version", at + 8)) {
    if (at > 0 && text[at - 1] != '\n' && text[at - 1] != ' ' && text[at - 1] != '\t' && text[at - 1] != '\r') continue;
    size_t i = at + 8;
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t')) ++i;
    const size_t b = i;
    int major = 0, minor = 0;
    bool dig = false;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') major = major * 10 + (text[i++] - '0'), dig = true;
    if (!dig || i >= text.size() || text[i] != '.') return 0;
    ++i;
    dig = false;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') minor = minor * 10 + (text[i++] - '0'), dig = true;
    if (!dig || minor > 9) return 0;
    if (at_out) *at_out = b;
    if (len_out) *len_out = i - b;
    return major * 10 + minor;
  }
  return 0;
}

// The newest PTX ISA a driver of `driver_version` (cuDriverGetVersion: 12080 is CUDA 12.8) compiles, as X*10+Y; 0 when not known (then nothing is
// lowered). From the PTX ISA release notes: CUDA 11.x -> 7.x, 12.0-12.5 -> 8.0-8.5, 12.6 -> 8.5, 12.8 -> 8.7, 12.9 -> 8.8, 13.x -> 9.x.
inline int r27_driver_ptx_isa(int driver_version) {
  if (driver_version <= 0) return 0;
  const int major = driver_version / 1000, minor = (driver_version % 1000) / 10;
  if (major == 11) return 70 + minor;
  if (major == 12) return minor <= 5 ? 80 + minor : minor == 6 ? 85 : 80 + minor - 1;
  if (major == 13) return 90 + minor;
  return 0;   // (an older driver, or a newer one: not lowered)
}

// The text with its `.version` lowered to `isa` (X*10+Y) when it is newer; the text as it is otherwise. `*lowered` says whether it changed.
inline std::string r27_lower_ptx_version(const std::string& text, int isa, bool* lowered = nullptr) {
  if (lowered) *lowered = false;
  size_t at = 0, len = 0;
  const int have = r27_ptx_isa_of(text, &at, &len);
  if (!have || isa <= 0 || have <= isa) return text;
  if (lowered) *lowered = true;
  return text.substr(0, at) + std::to_string(isa / 10) + "." + std::to_string(isa % 10) + text.substr(at + len);
}

// ---- the wider retarget -------------------------------------------------------------------------------------------------------------------
// The PTX image to retarget for a card of `host_sm`: the lowest target newer than the card (a plain one first, then `f`, then `a`), or -1. Only for
// cards of sm_70 and newer (the oldest PantheonSim's driver path supports), and only when pick_card_image found nothing.
inline int r27_pick_wide_retarget(const std::vector<CardCandidate>& c, int host_sm) {
  if (host_sm < 70) return -1;
  const auto rank = [](char s) { return s == 0 ? 0 : s == 'f' ? 1 : 2; };
  int best = -1;
  for (size_t i = 0; i < c.size(); ++i) {
    if (c[i].kind != CardCandidate::Ptx || c[i].arch <= host_sm) continue;
    if (best < 0 || c[i].arch < c[best].arch || (c[i].arch == c[best].arch && rank(c[i].suffix) < rank(c[best].suffix))) best = static_cast<int>(i);
  }
  return best;
}

// The text with the architecture of its `.target` line (`sm_90`, `sm_90a`, `sm_100f`, ...) rewritten to `sm_<host_sm>`; the rest of the line (`, debug`,
// `, texmode_independent`) kept. Empty when the text has no `.target sm_` line.
inline std::string r27_retarget_text(const std::string& text, int host_sm) {
  for (size_t at = text.find(".target"); at != std::string::npos; at = text.find(".target", at + 7)) {
    const size_t eol = text.find('\n', at);
    const size_t sm = text.find("sm_", at);
    if (sm == std::string::npos || (eol != std::string::npos && sm > eol)) continue;
    size_t e = sm + 3;
    while (e < text.size() && text[e] >= '0' && text[e] <= '9') ++e;
    if (e == sm + 3) continue;
    if (e < text.size() && (text[e] == 'a' || text[e] == 'f')) ++e;
    if (e < text.size() && (std::isalnum(static_cast<unsigned char>(text[e])) || text[e] == '_')) continue;
    return text.substr(0, sm) + "sm_" + std::to_string(host_sm) + text.substr(e);
  }
  return {};
}

// Why PTX written for a newer architecture cannot be compiled for a card of `host_sm` (empty: no such form was found). A statement scan like
// scan_ptx_for_card's (comments skipped, a statement ends at `;`, `{`, `}` or a line end). It adds to scan_ptx_for_card's own refusals (which every PTX
// the card is given gets: wgmma, setmaxnreg, cp.async.bulk, clusters, tensor maps ...) the forms ptxas rejects on older targets: the list of
// scan_ptx_for_card's `retarget` (measured on sm_86, docs/perf-design/12-host-gpu-turbo.md section 15), with fp8 converts and fp8 mma allowed on
// sm_89, and the sm_100 and later forms (tcgen05, mma `kind::`, fp4/fp6 types, block-scaled mma) for every card older than sm_100.
inline std::string r27_retarget_refusal(const std::string& text, int host_sm) {
  std::string cur;
  std::string why;
  const auto check = [&](const std::string& st) {
    if (!why.empty() || st.empty()) return;
    for (const char* d : {".reqnctapercluster", ".maxclusterrank", ".explicitcluster"})   // (performance directives of an entry: anywhere in its header statement)
      if (st.find(d) != std::string::npos) {
        why = std::string("the PTX uses the cluster directive ") + d + ", which sm_" + std::to_string(host_sm) + " lacks";
        return;
      }
    size_t i = 0;
    while (i < st.size() && (st[i] == ' ' || st[i] == '\t' || st[i] == '\r')) ++i;
    // the first word that is not a label or a guard
    size_t b = i;
    while (b < st.size()) {
      size_t e = b;
      while (e < st.size() && st[e] != ' ' && st[e] != '\t' && st[e] != '\r') ++e;
      const std::string w = st.substr(b, e - b);
      b = e;
      while (b < st.size() && (st[b] == ' ' || st[b] == '\t' || st[b] == '\r')) ++b;
      if (w.empty()) break;
      if (w.back() == ':' || w[0] == '@') continue;
      const std::string& op = w;
      const std::string base = op.substr(0, op.find('.'));
      const auto has = [&](const char* p) { return op.find(p) != std::string::npos; };
      if (host_sm < 100 && (op.rfind("tcgen05", 0) == 0 || has("kind::") || has(".e2m1") || has(".e2m3") || has(".e3m2") || has(".ue8m0") || has(".ue4m3") ||
                                 has("block_scale") || op.rfind("clusterlaunchcontrol", 0) == 0))
        why = "an sm_100 or later form (" + op + ")";
      else if (host_sm < 90) {
        if (op.rfind("mbarrier.try_wait", 0) == 0) why = "mbarrier.try_wait";
        else if (base == "griddepcontrol") why = "griddepcontrol";   // (round 28: scan_ptx_for_card admits it for a card of its own architecture, patch 0070)
        else if (base == "stmatrix") why = "stmatrix";   // (round 28: the same, patch 0070)
        else if (has("expect_tx") || has("complete_tx")) why = "mbarrier expect_tx/complete_tx";
        else if ((base == "atom" || base == "red") && (has(".v2") || has(".v4") || has(".v8") || has(".b128"))) why = "a vector or 128-bit atomic";
        else if (op.rfind("fence.proxy.async", 0) == 0) why = "fence.proxy.async";
        else if (st.find("%aggr_smem_size") != std::string::npos) why = "%aggr_smem_size";
        else if ((base == "max" || base == "min") && has(".relu")) why = "min/max with .relu";
        else if ((base == "add" || base == "sub" || base == "min" || base == "max") && (has(".s16x2") || has(".u16x2"))) why = "packed 16-bit integer arithmetic";
        else if (host_sm < 89 && base == "cvt" && (has(".e4m3") || has(".e5m2"))) why = "an fp8 convert";
        else if (host_sm < 89 && base == "mma" && (has(".e4m3") || has(".e5m2"))) why = "an fp8 mma";
        else if (op.rfind("mbarrier.arrive", 0) == 0) {   // (with a count operand: sm_90)
          int words = 0;
          for (size_t k = b, in = 0; k <= st.size(); ++k) {
            const bool sep = k == st.size() || st[k] == ' ' || st[k] == '\t' || st[k] == ',';
            if (!sep && !in) ++words, in = 1;
            else if (sep) in = 0;
          }
          if (words >= 3) why = "mbarrier.arrive with a count";
        }
      }
      if (!why.empty()) why = "the PTX uses " + why + ", which sm_" + std::to_string(host_sm) + " lacks";
      break;
    }
  };
  for (size_t i = 0; i < text.size() && why.empty(); ++i) {
    const char c = text[i];
    if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
      while (i < text.size() && text[i] != '\n') ++i;
      check(cur);
      cur.clear();
    } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '*') {
      i += 2;
      while (i + 1 < text.size() && !(text[i] == '*' && text[i + 1] == '/')) ++i;
      ++i;
      cur += ' ';
    } else if (c == ';' || c == '{' || c == '}' || c == '\n') {
      check(cur);
      cur.clear();
    } else {
      cur += c;
    }
  }
  check(cur);
  return why;
}

}  // namespace vgpu::hostgpu
