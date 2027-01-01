// Round 29 part B (patch 0092, docs/qwen4prefill-r29.md): the pure parts of VGPU_HOST_GPU_VERIFY_NARROW (vgpu/host_gpu_r29_verify.hpp): the switch, the
// allocations a launch's argument bytes name, and the byte runs of a chunk list. No driver, no card (the card side is step 59c of
// nvidia/tests/e2e/run_host_gpu_stub.sh, with the stand-in driver).
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

#include "vgpu/host_gpu_r29_verify.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::vector<uint8_t> word(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}
// live allocations: base -> size
const std::map<uint64_t, uint64_t> kLive = {{0x1000000, 0x20000}, {0x2000000, 0x100}, {0x3000000, 0x50000}};
bool find(uint64_t v, uint64_t* b, uint64_t* s) {
  auto it = kLive.upper_bound(v);
  if (it == kLive.begin()) return false;
  --it;
  if (v - it->first >= it->second) return false;
  *b = it->first;
  *s = it->second;
  return true;
}
}  // namespace

VTEST(the_switch_reads_on_and_check) {
  VCHECK(!r29v::parse_switch(nullptr).on);
  VCHECK(!r29v::parse_switch("0").on);
  VCHECK(!r29v::parse_switch("").on);
  VCHECK(r29v::parse_switch("1").on && !r29v::parse_switch("1").check);
  VCHECK(r29v::parse_switch("on").on);
  VCHECK(r29v::parse_switch("check").on && r29v::parse_switch("check").check);
}

VTEST(the_allocations_the_arguments_point_into_once_each_sorted) {
  std::vector<std::vector<uint8_t>> args;
  args.push_back(word(0x3000010));   // inside the third
  args.push_back(word(0x1000000));   // the first's base
  std::vector<uint8_t> st(24, 0);    // a struct argument: a 4-byte scalar pair, then two pointers into the first
  const uint64_t p1 = 0x1000040, p2 = 0x101ffff;
  std::memcpy(st.data() + 8, &p1, 8);
  std::memcpy(st.data() + 16, &p2, 8);
  args.push_back(st);
  args.push_back(word(0x5000000));   // no allocation
  args.push_back({1, 2, 3, 4});      // a 4-byte scalar: no word
  const auto got = r29v::arg_allocations(args, find);
  VCHECK(got.size() == 2);
  VCHECK(got[0].first == 0x1000000 && got[0].second == 0x20000);
  VCHECK(got[1].first == 0x3000000 && got[1].second == 0x50000);
  VCHECK(r29v::named(got, 0x1000000));
  VCHECK(!r29v::named(got, 0x2000000));
  VCHECK(r29v::named(got, 0x3000000));
}

VTEST(a_pointer_past_the_end_is_not_the_allocation) {
  std::vector<std::vector<uint8_t>> args{word(0x2000100)};   // one past the second (size 0x100)
  VCHECK(r29v::arg_allocations(args, find).empty());
}

VTEST(chunk_runs_become_byte_ranges_with_a_short_last_chunk) {
  const uint64_t ch = 0x10000;
  const auto r = r29v::chunk_byte_runs(0x3000000, 0x50000 - 0x100, {0, 1, 3, 4}, ch);
  VCHECK(r.size() == 2);
  VCHECK(r[0].first == 0x3000000 && r[0].second == 2 * ch);
  VCHECK(r[1].first == 0x3000000 + 3 * ch && r[1].second == 2 * ch - 0x100);
  VCHECK(r29v::chunk_byte_runs(0x3000000, 0x50000, {}, ch).empty());
}

VTEST(the_size_limit_reads_mib_and_drops_the_larger_allocations) {
  VCHECK(r29v::parse_max(nullptr) == (uint64_t{64} << 20));
  VCHECK(r29v::parse_max("0") == 0);
  VCHECK(r29v::parse_max("256") == (uint64_t{256} << 20));
  VCHECK(r29v::parse_max("x") == (uint64_t{64} << 20));
  std::vector<std::pair<uint64_t, uint64_t>> set{{0x1000, 0x100}, {0x2000, uint64_t{1} << 30}, {0x3000, uint64_t{64} << 20}};
  r29v::drop_large(set, uint64_t{64} << 20);
  VCHECK(set.size() == 2 && set[0].first == 0x1000 && set[1].first == 0x3000);
  r29v::drop_large(set, 0);
  VCHECK(set.empty());
}
VTEST_MAIN
