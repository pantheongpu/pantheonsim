// Round 33 part I (patch 0127, docs/multi3-r33.md): the rules of vgpu/host_gpu_r33_multi3chk.hpp: the check's switches (on unless "0", read through
// r28_env), the wait, the pattern (no two directions alike, no zero/0xA5 block or shifted copy matches), the first mismatch, which verdicts keep a pair a
// peer pair. No driver, no card (the runtime side is step 18 of nvidia/tests/e2e/run_host_gpu_multi_stub.sh, with the stand-in).
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r33_multi3chk.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
r33m3chk::Switches with(std::map<std::string, std::string> e) {
  g_env = std::move(e);
  return r33m3chk::switches(env);
}
}  // namespace

VTEST(the_check_is_on_unless_turned_off) {
  const r33m3chk::Switches s = with({});
  VCHECK(s.on && s.timeout_ms == r33m3chk::kDefaultMs && !s.fault);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTI3_CHECK", "0"}}).on);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTI3_CHECK", "off"}}).on);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI3_CHECK", "1"}}).on);
  // (VGPU_HOST_GPU_DEFAULTS=0 does not turn a safety check off: it is not one of 0090's speed defaults)
  VCHECK(with({{"VGPU_HOST_GPU_DEFAULTS", "0"}}).on);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI3_CHECK_MS", "50"}}).timeout_ms == 50);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI3_CHECK_MS", "0"}}).timeout_ms == r33m3chk::kDefaultMs);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI3_CHECK_MS", "5x"}}).timeout_ms == r33m3chk::kDefaultMs);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI3_CHECK_MS", "700000"}}).timeout_ms == r33m3chk::kDefaultMs);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI3_CHECK_FAULT", "1"}}).fault);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTI3_CHECK_FAULT", "yes"}}).fault);
}

VTEST(the_pattern_tells_every_wrong_copy) {
  const uint64_t n = r33m3chk::kCopyBytes;
  const std::vector<uint32_t> a = r33m3chk::pattern(n, 0x51A7u), b = r33m3chk::pattern(n, 0xC0DEu);
  VCHECK(a.size() == n / 4);
  VCHECK(r33m3chk::first_mismatch(a, 0x51A7u) == a.size());
  VCHECK(r33m3chk::first_mismatch(a, 0xC0DEu) == 0);   // (the other direction's pattern: wrong from the first word)
  VCHECK(r33m3chk::first_mismatch(b, 0x51A7u) == 0);
  // A block left as it was (0xA5 fill or zeros), a copy shifted by a word, a copy cut short, one word flipped: all caught, at the right word.
  VCHECK(r33m3chk::first_mismatch(std::vector<uint32_t>(n / 4, 0xA5A5A5A5u), 0x51A7u) == 0);
  VCHECK(r33m3chk::first_mismatch(std::vector<uint32_t>(n / 4, 0u), 0x51A7u) == 0);
  std::vector<uint32_t> s(a.begin() + 1, a.end());
  s.push_back(0);
  VCHECK(r33m3chk::first_mismatch(s, 0x51A7u) == 0);
  std::vector<uint32_t> cut = a;
  for (uint64_t i = cut.size() / 2; i < cut.size(); ++i) cut[i] = 0xA5A5A5A5u;
  VCHECK(r33m3chk::first_mismatch(cut, 0x51A7u) == cut.size() / 2);
  std::vector<uint32_t> one = a;
  one[12345] ^= 1u;
  VCHECK(r33m3chk::first_mismatch(one, 0x51A7u) == 12345);
  // Neighbouring words differ (a copy that repeated one word would not match).
  uint64_t same = 0;
  for (uint64_t i = 1; i < a.size(); ++i) same += a[i] == a[i - 1];
  VCHECK(same == 0);
}

VTEST(only_a_good_check_or_none_keeps_a_peer_pair) {
  using V = r33m3chk::Verdict;
  VCHECK(r33m3chk::pair_keeps_p2p(V::Ok));
  VCHECK(r33m3chk::pair_keeps_p2p(V::NoSymbols));   // (a driver without the calls: the driver's answer stands, counted)
  VCHECK(!r33m3chk::pair_keeps_p2p(V::Mismatch));
  VCHECK(!r33m3chk::pair_keeps_p2p(V::Timeout));
  VCHECK(!r33m3chk::pair_keeps_p2p(V::DriverError));
  VCHECK(std::string(r33m3chk::verdict_name(V::Mismatch)) == "mismatch");
  VCHECK(std::string(r33m3chk::verdict_name(V::DriverError)) == "driver_error");
  VCHECK(r33m3chk::kCopyBytes <= r33m3chk::kBlockBytes);
}

VTEST_MAIN
