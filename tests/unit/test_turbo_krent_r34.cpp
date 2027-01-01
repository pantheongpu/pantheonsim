// Round 34 part N (patch 0135, docs/qwen4speed-r34.md): VGPU_HOST_GPU_KRENT's rules (vgpu/host_gpu_r34_krent.hpp): the switch and its scope (read
// through r28_env), which kept launches are priced again, and a kernel's own rent on part N's Qwen4 numbers (the FP8 expert matmul: no static
// instruction count, 57 GB to push, 1.84 s a launch measured), with another kernel's account left alone. No driver, no card (the runtime's hook,
// Impl::r34kr_keeps, is one call into these rules with the kernel's account; it is measured on the rig, docs/qwen4speed-r34.md).
#include <cstdint>
#include <map>
#include <string>

#include "vgpu/host_gpu_ptxcard.hpp"
#include "vgpu/host_gpu_r34_krent.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
r34krent::Scope with(std::map<std::string, std::string> e) {
  g_env = std::move(e);
  return r34krent::scope_with(env);
}
}  // namespace

VTEST(the_switch_and_its_scope) {
  VCHECK(r34krent::parse(nullptr) == r34krent::Scope::Off);
  VCHECK(r34krent::parse("") == r34krent::Scope::Off);
  VCHECK(r34krent::parse("0") == r34krent::Scope::Off);
  VCHECK(r34krent::parse("1") == r34krent::Scope::Unpriced);
  VCHECK(r34krent::parse("all") == r34krent::Scope::All);
  VCHECK(r34krent::parse("yes") == r34krent::Scope::Off);
  VCHECK(with({{"VGPU_HOST_GPU_KRENT", "1"}}) == r34krent::Scope::Unpriced);
  VCHECK(with({{"VGPU_HOST_GPU_KRENT", "0"}}) == r34krent::Scope::Off);
  VCHECK(with({{"VGPU_HOST_GPU_KRENT", "1"}, {"VGPU_HOST_GPU_DEFAULTS", "0"}}) == r34krent::Scope::Unpriced);   // (a set value wins)
  // unset: whatever 0090's list says, and never under DEFAULTS=0
  VCHECK(with({}) == (r28_default_on("VGPU_HOST_GPU_KRENT") ? r34krent::Scope::Unpriced : r34krent::Scope::Off));
  VCHECK(with({{"VGPU_HOST_GPU_DEFAULTS", "0"}}) == r34krent::Scope::Off);
  VCHECK(std::string(r34krent::scope_name(r34krent::Scope::Unpriced)) == "unpriced");
}

VTEST(the_card_policy_helpers_switch) {
  g_env = {{"VGPU_HOST_GPU_CARDHELP", "1"}};
  VCHECK(r34krent::card_helpers_with(env));
  g_env = {{"VGPU_HOST_GPU_CARDHELP", "0"}};
  VCHECK(!r34krent::card_helpers_with(env));
  g_env = {};
  VCHECK(r34krent::card_helpers_with(env) == r28_default_on("VGPU_HOST_GPU_CARDHELP"));
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!r34krent::card_helpers_with(env));
}

VTEST(the_push_less_the_kept_chunks) {
  VCHECK(r34krent::push_after_keeps(57352ull << 20, 57095ull << 20) == 257ull << 20);   // (part N: 257 MiB pushed after the buy)
  VCHECK(r34krent::push_after_keeps(100, 100) == 0);
  VCHECK(r34krent::push_after_keeps(100, 250) == 0);
  VCHECK(r34krent::push_after_keeps(100, 0) == 100);
}

VTEST(only_unpriced_kernels_unless_all) {
  VCHECK(r34krent::applies(r34krent::Scope::Unpriced, 0));
  VCHECK(!r34krent::applies(r34krent::Scope::Unpriced, 1));
  VCHECK(!r34krent::applies(r34krent::Scope::Unpriced, 4000));
  VCHECK(r34krent::applies(r34krent::Scope::All, 4000));
  VCHECK(r34krent::applies(r34krent::Scope::All, 0));
  VCHECK(!r34krent::applies(r34krent::Scope::Off, 0));
}

VTEST(the_qwen4_expert_matmul_buys_its_push_and_a_small_kernel_does_not) {
  const Costs c;
  // w8a8_block_dynamic_fp8_matmul_grouped_kernel as part N logged it: "57352.3 MiB to push, 0 instructions", 1.84 s a launch measured; the runtime's
  // measured push rate 12.03 GB/s (5.0 s for the push; x2 margin: 10 s, so the price alone keeps it)
  const uint64_t push = 57352ull << 20, tracked = push, blocks = 1536;
  const double rate = 12.03e9, launch_s = 1.84;
  VCHECK(!policy_pays(blocks, 128, 0, tracked, true, c));   // the cost test keeps it (static bound 0 s)
  r34mp::Rent matmul, fill;
  // its first two launches teach the history (no prediction): not rented (under the floor), kept
  for (int k = 0; k < 2; ++k) VCHECK(r34krent::price(blocks, 128, 0, tracked, push, -1.0, rate, true, c, &matmul).keep);
  VCHECK(matmul.kept == 0);
  // then rented: 1.84, 3.68, 5.52 s >= 5.0 s: the fourth priced launch buys
  int sent_at = -1;
  for (int k = 0; k < 8 && sent_at < 0; ++k) {
    const r34mp::PolicyVerdict v = r34krent::price(blocks, 128, 0, tracked, push, launch_s, rate, true, c, &matmul);
    if (!v.keep) {
      VCHECK(v.by_rent && !v.by_price);
      sent_at = k;
    }
  }
  VCHECK(sent_at == 3);
  VCHECK(matmul.bought == 1 && matmul.spent == 0);
  // after the buy the weights are the card's: what is left to push is the activations (a few MiB): sent by the price
  const r34mp::PolicyVerdict after = r34krent::price(blocks, 128, 0, tracked, 6ull << 20, launch_s, rate, true, c, &matmul);
  VCHECK(!after.keep && after.by_price);
  // a fill kernel of 0.03 ms behind the same 57 GB: under the floor (min_sim_s), never rented, kept in 10,000 launches; the matmul's account does not buy it
  for (int k = 0; k < 10000; ++k) VCHECK(r34krent::price(1, 256, 0, tracked, push, 3e-5, rate, true, c, &fill).keep);
  VCHECK(fill.bought == 0 && fill.kept == 0);
  // a 1 ms kernel: rented, but its own 1 ms a launch would take 5,000 launches to buy the push
  r34mp::Rent mid;
  for (int k = 0; k < 1000; ++k) VCHECK(r34krent::price(64, 256, 0, tracked, push, 1e-3, rate, true, c, &mid).keep);
  VCHECK(mid.kept == 1000 && mid.bought == 0);
  // the driver's start, while unpaid, is part of the cost: the same launches keep longer
  r34mp::Rent cold;
  int cold_at = -1;
  for (int k = 0; k < 20 && cold_at < 0; ++k)
    if (!r34krent::price(blocks, 128, 0, tracked, push, launch_s, rate, false, c, &cold).keep) cold_at = k;
  VCHECK(cold_at >= sent_at);
}

// Round 36 part S (docs/keepwalk-r36.md): VGPU_HOST_GPU_KRENT_GUARD, on Qwen4's weight loading as round 35 part B saw it (0.7 GB/s into 57 GB, with a
// 50 ms cat among the loader's writes) and on its decode.
VTEST(the_guard_switch) {
  g_env = {};
  VCHECK(r34krent::guard_with(env));
  g_env = {{"VGPU_HOST_GPU_KRENT_GUARD", "0"}};
  VCHECK(!r34krent::guard_with(env));
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!r34krent::guard_with(env));
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}, {"VGPU_HOST_GPU_KRENT_GUARD", "1"}};
  VCHECK(r34krent::guard_with(env));
}

VTEST(the_guard_keeps_a_load_time_kernel_and_lets_it_buy_afterwards) {
  const Costs c;
  const uint64_t push = 57352ull << 20;
  const double rate = 12.03e9, cat_s = 0.05;
  r34mp::Rent rent;
  r34krent::Guard g;
  uint64_t ram = 0;
  int filling = 0, sent = 0;
  const auto launch = [&](uint64_t grows) {
    ram += grows;
    VCHECK(!r34krent::guard_barred(g, 0, rate));
    const uint64_t before = rent.kept;
    const r34mp::PolicyVerdict v = r34krent::price(4096, 256, 0, push, push, cat_s, rate, true, c, &rent);
    if (v.keep) {
      if (rent.kept != before) r34krent::guard_kept(g, ram);
    } else if (r34krent::guard_send(g, push, ram, 0, cat_s, rate, &rent) == r34krent::GuardSays::Send) {
      ++sent;
    } else {
      ++filling;
      VCHECK(rent.spent == 0);
    }
  };
  while (ram < push) launch(250ull << 20);   // (0.35 s of loading between two cats)
  VCHECK(sent == 0 && filling >= 1);
  for (int k = 0; k < 400 && !sent; ++k) launch(0);   // the memory stays: bought one account later, or two when loading ended inside one
  VCHECK(sent == 1);
}

VTEST(the_guard_bars_a_kernel_whose_push_keeps_coming_back) {
  const double rate = 10e9;
  const uint64_t push = 10ull << 30;   // 1.07 s
  r34mp::Rent rent;
  r34krent::Guard g;
  r34krent::guard_kept(g, 1000);
  VCHECK(r34krent::guard_send(g, push, 1000, 5ull << 30, 0.1, rate, &rent) == r34krent::GuardSays::Send);
  VCHECK(!r34krent::guard_barred(g, 5ull << 30, rate));             // nothing came back since
  VCHECK(!r34krent::guard_barred(g, (5ull << 30) + push, rate));     // the push once: what it cost
  VCHECK(r34krent::guard_barred(g, (5ull << 30) + 2 * push, rate));
  VCHECK(r34krent::guard_barred(g, 5ull << 30, rate));               // for good
  VCHECK(r34krent::guard_send(g, 1, 1000, 0, 0.1, rate, &rent) == r34krent::GuardSays::Barred);
  // launches that save more than they bring back stay on the card
  r34krent::Guard d;
  r34krent::guard_kept(d, 1000);
  uint64_t pulled = 0;
  for (int k = 0; k < 10000; ++k) {
    VCHECK(!r34krent::guard_barred(d, pulled, rate));
    VCHECK(r34krent::guard_send(d, k ? 6ull << 20 : push, 1000, pulled, 1.84, rate, &rent) == r34krent::GuardSays::Send);
    pulled += 257ull << 20;
  }
}

VTEST(the_guard_asks_a_large_push_sent_by_its_price_twice) {
  r34krent::Guard g;
  r34mp::Rent rent;
  const uint64_t push = 4ull << 30;
  VCHECK(r34krent::guard_send(g, push, 1ull << 30, 0, 20, 10e9, &rent) == r34krent::GuardSays::Filling);
  VCHECK(r34krent::guard_send(g, push, 2ull << 30, 0, 20, 10e9, &rent) == r34krent::GuardSays::Filling);
  VCHECK(r34krent::guard_send(g, push, 2ull << 30, 0, 20, 10e9, &rent) == r34krent::GuardSays::Send);
  r34krent::Guard s;   // a small push goes at once
  VCHECK(r34krent::guard_send(s, 6ull << 20, 1ull << 30, 0, 20, 10e9, &rent) == r34krent::GuardSays::Send);
}

// The card's PTX parser (vgpu/host_gpu_ptxcard.hpp) refused every Triton module: LLVM's NVPTX back end writes `.loc` lines (no `;`, each with a comment),
// stores as `[ %rd211 + 0 ]` and DWARF `.section` blocks after the functions. Refused, a card launch of the expert matmul had no write map, every tracked
// chunk became the card's and the simulator's next launch pulled them all back (part N's screen: 64% of the process in pull_chunks). The real Qwen4
// kernels (the Triton cache of a Qwen4-35B-A3B-FP8 run, unchanged) now parse, and every store records its byte of the map.
namespace {
const char* kGrouped =
#include "fp8_grouped.ptx.inc"
    ;
const char* kBatched =
#include "fp8_batched.ptx.inc"
    ;
}  // namespace

VTEST(the_card_reads_tritons_ptx_and_records_its_stores) {
  using namespace vgpu::hostgpu;
  // VGPU_HOST_GPU_PTXLLVM off: the module is refused as before the round. (The flag is fixed for a process; 0083's parse cache keeps a result by its
  // text, so the off check reads copies with one more newline.)
  ptxcard::llvm_text_state() = 0;
  VCHECK(!ptx_card_scan(std::string(kGrouped) + "\n").ok && !ptx_card_scan(std::string(kBatched) + "\n").ok);
  ptxcard::llvm_text_state() = 1;
  for (const char* text : {kGrouped, kBatched}) {
    const PtxCardScan s = ptx_card_scan(text);
    VCHECK(s.ok);
    VCHECK(s.stores > 0 && s.costs.size() == 1);
    VCHECK(s.costs.begin()->second.instrs > 100 && s.costs.begin()->second.loop);
    const PtxCardText r = ptx_card_rewrite(text, true, 0x7f0000000000ull, 1u << 20);
    VCHECK(r.ok && r.table);
    VCHECK(r.recorded == s.stores);
    VCHECK(r.text.find(".section\t.debug_abbrev") != std::string::npos || r.text.find(".section .debug_abbrev") != std::string::npos);
  }
  // Each piece alone, on a small module.
  const std::string head = ".version 8.7\n.target sm_90a\n.address_size 64\n\n.visible .entry k(\n\t.param .u64 k_param_0\n)\n{\n\t.reg .b64 \t%rd<3>;\n";
  const std::string loc = head + "\t.loc\t1 147 0                         // grouped.py:147:0\n\tld.param.u64 \t%rd1, [k_param_0];\n\tret;\n}\n";
  VCHECK(ptx_card_scan(loc).ok && ptx_card_scan(loc).costs.at("k").instrs == 2);
  const std::string plus = head + "\tld.param.u64 \t%rd1, [k_param_0];\n\tst.global.b32 [ %rd1 + 0 ], 0;\n\tst.global.b32 [ %rd1 + -8 ], 0;\n\tret;\n}\n";
  VCHECK(ptx_card_scan(plus).ok && ptx_card_scan(plus).stores == 2);
  VCHECK(ptx_card_rewrite(plus, true, 0, 16).recorded == 2);
  const std::string dwarf = loc + "\t.file\t1 \"/x/grouped.py\"\n\t.section\t.debug_abbrev\n\t{\n.b8 1                                   // Abbreviation Code\n.b8 0\n\t}\n\t.section\t.debug_info\n\t{\n\t}\n";
  VCHECK(ptx_card_scan(dwarf).ok);
  // What is still refused: a `{` at module level that no `.section` opened, and a comment inside a statement.
  VCHECK(!ptx_card_scan(loc + "{\n}\n").ok);
  VCHECK(!ptx_card_scan(head + "\tld.param.u64 // a comment\n\t%rd1, [k_param_0];\n\tret;\n}\n").ok);
}

VTEST_MAIN
