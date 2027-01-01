// Round 34 part U (patch 0141, docs/copyoverlap-r34.md): VGPU_HOST_GPU_PULLPIPE and VGPU_HOST_GPU_PUSHFILL (vgpu/host_gpu_r34_copyov.hpp). The switches as
// r28_env reads them (0090 defaults: on unless "0" / "off" or VGPU_HOST_GPU_DEFAULTS=0), a push's plan (fills and copies cover every byte once, in order, short
// fills copied, neighbours joined, a view that does not add up refused) and the pull's blocks. No driver, no card.
#include <cstring>
#include <vector>

#include "vgpu/host_gpu_r34_copyov.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_pull = nullptr;
const char* g_fill = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_PULLPIPE")) return g_pull;
  if (!std::strcmp(n, "VGPU_HOST_GPU_PUSHFILL")) return g_fill;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}
constexpr uint64_t K64 = 64ull << 10;
r34co::Piece real(uint64_t len) { return r34co::Piece{true, len, 0}; }
r34co::Piece uni(uint64_t len, uint8_t b) { return r34co::Piece{false, len, b}; }
r34co::Step copy(uint64_t off, uint64_t len) { return r34co::Step{false, off, len, 0}; }
r34co::Step fill(uint64_t off, uint64_t len, uint8_t b) { return r34co::Step{true, off, len, b}; }
// Every byte once, in order.
bool covers(const std::vector<r34co::Step>& s, uint64_t total) {
  uint64_t at = 0;
  for (const auto& x : s) {
    if (x.off != at || !x.len) return false;
    at += x.len;
  }
  return at == total;
}
}  // namespace

VTEST(on_unless_off) {   // (0090 defaults: on when not set; "0" / "off" or VGPU_HOST_GPU_DEFAULTS=0 turn them off; a set value wins)
  g_pull = g_fill = g_defaults = nullptr;
  VCHECK(r34co::pullpipe_on(fake) && r34co::pushfill_on(fake));
  g_defaults = "0";
  VCHECK(!r34co::pullpipe_on(fake) && !r34co::pushfill_on(fake));
  g_pull = "1", g_fill = "1";   // (set beats DEFAULTS=0)
  VCHECK(r34co::pullpipe_on(fake) && r34co::pushfill_on(fake));
  g_defaults = nullptr;
  g_pull = "0", g_fill = "off";
  VCHECK(!r34co::pullpipe_on(fake) && !r34co::pushfill_on(fake));
  g_pull = "", g_fill = "";
  VCHECK(!r34co::pullpipe_on(fake) && !r34co::pushfill_on(fake));
  g_pull = g_fill = g_defaults = nullptr;
}

VTEST(plan_all_real_is_one_copy) {
  const auto s = r34co::plan({real(K64), real(K64), real(1000)}, 2 * K64 + 1000);
  VCHECK(s.size() == 1 && s[0] == copy(0, 2 * K64 + 1000));
  VCHECK(r34co::fill_bytes(s) == 0);
}

VTEST(plan_untouched_output_is_one_fill) {   // vadd's c: never written, reads zero
  std::vector<r34co::Piece> p(512, uni(K64, 0));
  const auto s = r34co::plan(p, 512 * K64);
  VCHECK(s.size() == 1 && s[0] == fill(0, 512 * K64, 0));
  VCHECK(r34co::fill_bytes(s) == 512 * K64);
}

VTEST(plan_mixed_in_order) {
  const auto s = r34co::plan({real(K64), uni(K64, 0), uni(K64, 0), real(K64), uni(K64, 0xAB), uni(K64, 0), real(100)}, 6 * K64 + 100);
  VCHECK(covers(s, 6 * K64 + 100));
  VCHECK(s.size() == 6);
  VCHECK(s[0] == copy(0, K64) && s[1] == fill(K64, 2 * K64, 0) && s[2] == copy(3 * K64, K64));
  VCHECK(s[3] == fill(4 * K64, K64, 0xAB) && s[4] == fill(5 * K64, K64, 0) && s[5] == copy(6 * K64, 100));   // (two bytes: two fills)
  VCHECK(r34co::fill_bytes(s) == 4 * K64);
}

VTEST(plan_short_fill_is_copied_and_joined) {   // a range that starts or ends inside a uniform chunk
  const auto s = r34co::plan({uni(4096, 0), real(K64), uni(100, 7), real(K64), uni(K64 - 1, 0)}, 4096 + 2 * K64 + 100 + K64 - 1);
  VCHECK(s.size() == 1 && s[0] == copy(0, 4096 + 2 * K64 + 100 + K64 - 1));
  const auto t = r34co::plan({uni(4096, 0), uni(K64, 0), real(K64)}, 4096 + 2 * K64);   // (the short piece joins the fill of its own byte first)
  VCHECK(t.size() == 2 && t[0] == fill(0, 4096 + K64, 0) && t[1] == copy(4096 + K64, K64));
}

VTEST(plan_refuses_a_view_that_does_not_add_up) {
  VCHECK(r34co::plan({real(K64), uni(K64, 0)}, 3 * K64).empty());
  VCHECK(r34co::plan({}, K64).empty());
  VCHECK(r34co::plan({}, 0).empty());
  const auto s = r34co::plan({real(0), uni(K64, 0), real(0)}, K64);   // (empty pieces are skipped)
  VCHECK(s.size() == 1 && s[0] == fill(0, K64, 0));
}

VTEST(pull_blocks) {
  VCHECK(r34co::block_count(0) == 0);
  VCHECK(r34co::block_count(1) == 1);
  VCHECK(r34co::block_count(r34co::kBlock) == 1);
  VCHECK(r34co::block_count(r34co::kBlock + 1) == 2);
  VCHECK(r34co::block_count(256ull << 20) == 16);
  VCHECK(r34co::kMinPipe <= r34co::kBlock && r34co::kMinFill == K64);
}

VTEST_MAIN
