// Round 34 part X (docs/ci-review.md section 7): the records turbo keeps between runs, read back from damaged text. A record file can be torn (a
// run killed mid-write, a full disk), left by another build, or edited by hand; each reader must refuse what it cannot trust and never crash or read
// past the text. The per-format tests (test_turbo_load_r28, test_turbo_amdroute_r34, test_turbo_route_r27, test_turbo_allback1_r33) check chosen bad
// texts; this one runs every prefix and every one-byte change of a written record through each reader:
//   - r28load::parse_record (patch 0074): strict, every strict prefix refused; a refused text leaves *out invalid.
//   - amdcard::route_parse (round 34 part R): a prefix that ends inside a line is refused and leaves *out untouched; one that ends at a line end
//     is a record of whole lines, so every shape it gives is the original's, same values.
//   - r27::parse_table (patch 0067): a refused text leaves the table empty; a prefix of whole lines gives a subset of the original's records.
//   - r33allback1::parse_record (round 33 part B): no record until the last field has a digit.
// No driver, no device.
#include <cstdint>
#include <cstring>
#include <string>

#include "vgpu/amdcard_r30.hpp"
#include "vgpu/host_gpu_r27_route_table.hpp"
#include "vgpu/host_gpu_r28_load.hpp"
#include "vgpu/host_gpu_r33_allback1.hpp"
#include "vtest.hpp"

namespace hg = vgpu::hostgpu;
namespace ac = vgpu::amdcard;

namespace {
// Every one-byte change of `t` to each of these bytes (a NUL, a line end, a sign, a letter, a digit, a space, a dot, a high byte).
constexpr char kSubs[] = {'\0', '\n', '-', 'x', '9', ' ', '.', '\xff'};
template <class F>
void each_change(const std::string& t, F f) {
  for (size_t i = 0; i < t.size(); ++i)
    for (char c : kSubs) {
      if (t[i] == c) continue;
      std::string u = t;
      u[i] = c;
      f(u);
    }
}
}  // namespace

VTEST(r28load_record_damaged) {
  hg::r28load::Record r;
  r.valid = true;
  r.p.sm = 89, r.p.scan = true, r.p.ptxcard = true, r.p.rewrite = true, r.p.record = true, r.p.base = 0x7f0000000000ull, r.p.cells = 4096;
  r.mods[0x0123456789abcdefull] = 0;
  r.mods[42] = 2;
  const std::string t = hg::r28load::record_text(r);
  hg::r28load::Record back;
  VCHECK(hg::r28load::parse_record(t, &back) && back.valid && back.mods == r.mods && back.p == r.p);
  for (size_t cut = 0; cut < t.size(); ++cut) VCHECK(!hg::r28load::parse_record(t.substr(0, cut), &back) && !back.valid);
  each_change(t, [&](const std::string& u) {   // (a digit for a digit can be a valid other record; nothing may crash or grow)
    const bool ok = hg::r28load::parse_record(u, &back);
    VCHECK(ok == back.valid);
    if (ok) VCHECK(back.mods.size() <= r.mods.size());
  });
  VCHECK(!hg::r28load::parse_record(std::string(t.size(), '\0'), &back));
  VCHECK(!hg::r28load::parse_record(t + t, &back));
}

VTEST(amd_route_record_damaged) {
  ac::RouteRecord r;
  r.start_s = 0.25;
  ac::RouteShape s;
  s.launches = 5, s.sim_s = 0.125, s.card_s = -1, s.est_sim_s = 0.13, s.est_card_s = 0.01;
  r.shapes[0xabcdef0123456789ull] = s;
  s.launches = 1, s.sim_s = -1, s.card_s = 0.5, s.est_sim_s = 2, s.est_card_s = 0.25;
  r.shapes[0x77] = s;
  const std::string t = ac::route_format(r);
  ac::RouteRecord back;
  VCHECK(ac::route_parse(t, &back) && back.shapes.size() == 2);
  for (size_t cut = 0; cut < t.size(); ++cut) {
    const std::string p = t.substr(0, cut);
    ac::RouteRecord out;
    out.start_s = 9;
    const bool ok = ac::route_parse(p, &out);
    if (cut == 0 || t[cut - 1] != '\n') {
      VCHECK(!ok);
      VCHECK(out.start_s == 9 && out.shapes.empty());   // untouched
    } else if (ok) {
      VCHECK(out.start_s == r.start_s);
      for (const auto& [k, v] : out.shapes) {
        VCHECK(r.shapes.count(k) == 1);
        VCHECK(v.launches == r.shapes[k].launches && v.sim_s == r.shapes[k].sim_s && v.card_s == r.shapes[k].card_s);
      }
    }
  }
  each_change(t, [&](const std::string& u) {
    ac::RouteRecord out;
    out.start_s = 9;
    if (!ac::route_parse(u, &out)) VCHECK(out.start_s == 9 && out.shapes.empty());
    else VCHECK(out.shapes.size() <= 2);
  });
}

VTEST(route_table_damaged) {
  using namespace hg::r27;
  Table t;
  for (uint64_t sig : {uint64_t{0x1234}, uint64_t{0xfeedface00000001ull}}) {
    Learned l;
    l.runs = 3;
    l.steady = 0;
    l.prior = -1;
    for (int p = 0; p < kPolicies; ++p) l.gate_s[p] = 0.5 * (p + 1), l.gate_n[p] = static_cast<uint32_t>(p + 1);
    t[sig] = l;
  }
  const std::string text = format_table(t);
  Table back;
  VCHECK(parse_table(text, &back) && back.size() == 2);
  const size_t magic_end = text.find('\n');
  for (size_t cut = 0; cut < text.size(); ++cut) {
    const bool ok = parse_table(text.substr(0, cut), &back);
    if (cut <= magic_end) VCHECK(!ok);
    if (!ok) VCHECK(back.empty());
    if (ok && cut > 0 && text[cut - 1] == '\n') {
      for (const auto& [sig, l] : back) {
        VCHECK(t.count(sig) == 1);
        VCHECK(l.runs == t[sig].runs && l.steady == t[sig].steady && l.prior == t[sig].prior);
      }
    }
  }
  each_change(text, [&](const std::string& u) {
    if (!parse_table(u, &back)) VCHECK(back.empty());
    else VCHECK(back.size() <= 2);
  });
}

VTEST(allback1_record_damaged) {
  hg::r33allback1::Record r;
  r.valid = true, r.at_launch = 484, r.at_changes = 64, r.at_card = 453;
  const std::string t = hg::r33allback1::format_record(r);
  VCHECK(hg::r33allback1::parse_record(t).valid);
  const size_t last = t.find("at_card=") + std::strlen("at_card=");
  for (size_t cut = 0; cut <= last; ++cut) VCHECK(!hg::r33allback1::parse_record(t.substr(0, cut)).valid);
  each_change(t, [&](const std::string& u) { (void)hg::r33allback1::parse_record(u); });   // (no crash, no read past the text)
  VCHECK(!hg::r33allback1::parse_record(std::string("\n") + t).valid);
}

VTEST_MAIN
