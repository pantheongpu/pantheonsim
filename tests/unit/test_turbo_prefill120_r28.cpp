// Round 28 part AA (patch 0083, docs/prefill120-r28.md): what the direct device-to-host copy decides without a driver or a card: the switch, the
// smallest copy, when the runtime may take one, and which chunk states let the card answer. The copy itself is tested with the stand-in driver
// (nvidia/tests/e2e/run_host_gpu_stub.sh, step 83).
#include <cstdint>
#include <string>
#include <vector>

#include "vgpu/host_gpu_ptxcard.hpp"
#include "vgpu/host_gpu_r28_prefill.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r28pf;

VTEST(the_switch_is_off_unless_it_is_exactly_1) {
  VCHECK(!switch_on(nullptr));
  VCHECK(!switch_on(""));
  VCHECK(!switch_on("0"));
  VCHECK(!switch_on("on"));
  VCHECK(!switch_on("11"));
  VCHECK(switch_on("1"));
}

VTEST(the_smallest_copy_is_a_chunk_unless_a_number_says_otherwise) {
  VCHECK(min_bytes(nullptr) == 64 * 1024);
  VCHECK(min_bytes("") == kMinBytes);
  VCHECK(min_bytes("1") == 1);
  VCHECK(min_bytes("1048576") == 1048576);
  VCHECK(min_bytes("0") == kMinBytes);
  VCHECK(min_bytes("x") == kMinBytes);
  VCHECK(min_bytes("12x") == kMinBytes);
}

VTEST(a_copy_is_taken_only_in_turbo_with_resident_memory_and_a_live_card) {
  Ask a;
  a.on = a.turbo = a.resident = true;
  a.len = kMinBytes;
  VCHECK(wanted(a));
  for (int i = 0; i < 8; ++i) {
    Ask x = a;
    switch (i) {
      case 0: x.on = false; break;
      case 1: x.turbo = false; break;
      case 2: x.resident = false; break;
      case 3: x.verify = true; break;        // a verify run: the simulator's memory is the truth
      case 4: x.dead = true; break;          // the card failed
      case 5: x.sample_copy = true; break;   // a sample's copy of the process never calls the driver
      case 6: x.lazy = true; break;          // part P's lazy pulls answer their own chunks
      case 7: x.len = kMinBytes - 1; break;  // a small read: its chunk comes back once, the old way
    }
    VCHECK(!wanted(x));
  }
  Ask small = a;
  small.len = 100, small.min = 100;
  VCHECK(wanted(small));
}

VTEST(the_card_answers_when_it_holds_every_chunk_and_one_of_them_alone) {
  const auto ask = [](const std::vector<Where>& w, uint64_t first, uint64_t last) { return card_answers(first, last, w.size(), [&](uint64_t c) { return w[c]; }); };
  const Where H = Where::Host, C = Where::Card, B = Where::Both;
  VCHECK(ask({C}, 0, 0));
  VCHECK(ask({C, C, C}, 0, 2));
  VCHECK(ask({B, C, B}, 0, 2));       // one chunk is the card's alone: the old way would pull
  VCHECK(!ask({B, B, B}, 0, 2));      // the simulator holds everything: its memory answers, no driver call
  VCHECK(!ask({C, H, C}, 0, 2));      // a chunk the simulator alone holds: the card's copy of it is stale
  VCHECK(!ask({H}, 0, 0));
  VCHECK(ask({H, C, H}, 1, 1));       // only the chunks of the copy count
  VCHECK(ask({H, C, B, H}, 1, 2));
  VCHECK(!ask({H, C, B, H}, 1, 3));
  VCHECK(!ask({C, C}, 1, 0));         // no chunks
  VCHECK(!ask({C, C}, 0, 2));         // past the allocation
}

VTEST(the_copy_lies_inside_one_allocation) {
  VCHECK(inside(0x1000, 0x100, 0x1000, 0x100));
  VCHECK(inside(0x1000, 0x100, 0x10ff, 1));
  VCHECK(!inside(0x1000, 0x100, 0x1000, 0x101));
  VCHECK(!inside(0x1000, 0x100, 0x1100, 1));
  VCHECK(!inside(0x1000, 0x100, 0xfff, 2));
  VCHECK(!inside(0x1000, 0x100, 0x1000, 0));
  VCHECK(!inside(0x1000, 0x100, 0x1080, ~0ull));   // (no overflow)
}

// Parse once (the same patch, VGPU_HOST_GPU_PARSE_ONCE): a text's parse is kept for the next call with an equal text, handed over once, and the
// scan and rewrite made from a kept parse are the ones made from a fresh one.
static const char* kMod =
    ".version 8.0\n.target sm_86\n.address_size 64\n"
    ".global .align 4 .u32 counter;\n"
    ".global .align 4 .b8 table[8] = {1, 2, 3, 4,\n 5, 6, 7, 8};\n"
    ".visible .entry k(.param .u64 p)\n{\n  .reg .b64 %rd<4>;\n  .reg .b32 %r<4>;\n"
    "  mov.u64 %rd1, counter;\n  ld.global.u32 %r1, [%rd1];\n  add.u32 %r1, %r1, 1;\n  st.global.u32 [%rd1], %r1;\n  ret;\n}\n";

VTEST(parse_once_hands_a_kept_parse_to_the_next_equal_text_once) {
  using namespace vgpu::hostgpu::ptxcard;
  ParseKeep& k = parse_keep();
  const std::string a = kMod, b = std::string(kMod) + "// another text\n";
  const uint64_t h0 = k.hits, m0 = k.misses;
  const auto off = parse_shared(a, false);   // (switch off: nothing kept, nothing counted)
  VCHECK(k.hits == h0 && k.misses == m0 && k.kept.empty());
  const auto p1 = parse_shared(a, true);
  VCHECK(k.misses == m0 + 1 && k.kept.size() == 1);
  const auto p2 = parse_shared(b, true);   // a different text is not the kept one
  VCHECK(k.misses == m0 + 2 && k.kept.size() == 2);
  const auto p3 = parse_shared(a, true);
  VCHECK(k.hits == h0 + 1 && p3.get() == p1.get() && k.kept.size() == 1);
  const auto p4 = parse_shared(a, true);   // handed over once: parsed again
  VCHECK(k.misses == m0 + 3 && p4.get() != p1.get());
  VCHECK(p1->ok == off->ok && p1->globals == off->globals && p1->named == off->named && p1->stores == off->stores && p1->functions.size() == off->functions.size());
  VCHECK(p2.get() != p1.get());
  while (!k.kept.empty()) parse_shared(k.kept.front().text, true);   // (empty the keep for the next case)
  VCHECK(k.bytes == 0);
}

VTEST(parse_once_keeps_at_most_kParseKeep_texts) {
  using namespace vgpu::hostgpu::ptxcard;
  ParseKeep& k = parse_keep();
  for (size_t i = 0; i < kParseKeep + 5; ++i) parse_shared(std::string(kMod) + "// " + std::to_string(i) + "\n", true);
  VCHECK(k.kept.size() == kParseKeep);
  const uint64_t m0 = k.misses;
  parse_shared(std::string(kMod) + "// 0\n", true);   // the oldest was pushed out
  VCHECK(k.misses == m0 + 1);
  const uint64_t h0 = k.hits;
  parse_shared(std::string(kMod) + "// " + std::to_string(kParseKeep + 4) + "\n", true);   // the newest is still there
  VCHECK(k.hits == h0 + 1);
}

VTEST(scan_and_rewrite_are_the_same_from_a_kept_parse) {
  using namespace vgpu::hostgpu;
  const std::string t = kMod;
  const PtxCardScan s0 = ptx_card_scan(t);   // (the process's switch is not set in the test: these parse afresh)
  const PtxCardText r0 = ptx_card_rewrite(t, true, 0x200000000000ull, 1u << 20);
  ptxcard::parse_shared(t, true);   // kept, as a scan with the switch on keeps it
  const auto kept = ptxcard::parse_shared(t, true);
  VCHECK(kept->ok == s0.ok && kept->stores == s0.stores && kept->functions.size() == s0.functions);
  VCHECK(r0.ok == s0.ok);
}

VTEST_MAIN
