// The PTX ISA 9.5 additions: what the parser takes and refuses, and what each does when run.
//
// The refusals are ptxas 13.5's for the same text (each checked with it) (the target and .version each instruction needs); the forms that are
// performance hints or orderings stronger here than the ISA asks run as nothing, and the tests check that a kernel around
// them still computes. sin/cos.approx.2pi are checked against the card in test_mufu_model; the allocation class against
// what ptxas 13.5 makes of tensormap.replace and tensormap.query (bit 21 of the map's word at 0x08).
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/exec/tensormap.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

std::vector<uint8_t> arg_u64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}

std::string module(const std::string& version, const std::string& target, const std::string& body,
                   const std::string& params = ".param .u64 pout", const std::string& top = "") {
  return ".version " + version + "\n.target " + target + "\n.address_size 64\n" + top + ".visible .entry k(" + params +
         ")\n{\n  .reg .b64 %rd<8>; .reg .b32 %r<8>; .reg .pred %p<4>;\n  ld.param.u64 %rd1, [pout];\n" + body +
         "\n  ret;\n}\n";
}

// Parses `ptx` and expects it refused with `why` in the message.
void refused(const std::string& ptx, const std::string& why) {
  auto err = VCAPTURE(Error, ptx::parse(ptx));
  VCHECK_CONTAINS(err.message(), why);
}

// Runs the one-kernel module, one thread, and returns the first `n` words of `out` (filled with 0xdeadbeef first).
std::vector<uint32_t> run(const std::string& ptx, size_t n = 2) {
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(64);
  for (size_t i = 0; i < 16; ++i) mem.store_scalar(out + 4 * i, 4, 0xdeadbeefu);
  auto m = ptx::parse(ptx);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, mem, load_gpu("nvidia/b200"));
  std::vector<uint32_t> r(n);
  mem.read(out, r.data(), 4 * n);
  return r;
}

const char* kMetadata = R"(.metadata_section {
  .metadata_domain 1
  .metadata 1 { "kernel: event1", "init portion", .b32 1 }
  .metadata 2 { "kernel: event2", "compute intense portion" }
  .metadata 4 { "associate_label1_event1", .b32 0, .metadata_label "event_label1", .metadata_index 1 }
  .metadata 5 { "associate_label2_event2", .b32 0, .metadata_label "event_label2", .metadata_index 2 }
}
)";

}  // namespace

// ---- sin / cos .approx.2pi ---------------------------------------------------------------------------------------------

VTEST(sin_and_cos_2pi_need_isa_95_ftz_and_f32) {
  const std::string body = "  mov.b32 %r1, 0f3E800000;\n  sin.approx.2pi.ftz.f32 %r2, %r1;\n  cos.approx.2pi.ftz.f32 %r3, %r1;\n"
                           "  st.global.v2.u32 [%rd1], {%r2, %r3};";
  // A quarter turn: sin within an ulp of 1 (the unit's exact bits are test_mufu_model's), cos near 0.
  const auto r = run(module("9.5", "sm_75", body));
  VCHECK(r[0] == 0x3f800000u || r[0] == 0x3f7fffffu);
  VCHECK((r[1] & 0x7fffffffu) < 0x38000000u);
  refused(module("9.4", "sm_75", body), "9.5");
  // "error: .ftz modifier required for instruction 'sin' with modifier '.2pi'" (ptxas 13.5)
  refused(module("9.5", "sm_75", "  sin.approx.2pi.f32 %r2, %r1;"), ".ftz");
  refused(module("9.5", "sm_75", "  ex2.approx.2pi.ftz.f32 %r2, %r1;"), "2pi");
}

// ---- trace.mark and .metadata_section ----------------------------------------------------------------------------------

VTEST(trace_mark_forms_parse_and_run_as_nothing) {
  const std::string body = R"(  mov.u32 %r1, 7;
  mov.u64 %rd2, 9;
  setp.eq.u32 %p1, %r1, 7;
  trace.mark 0, event_label1;
  trace.mark.b32 1, %r1, event_label2;
  trace.mark.cond.b64 2, !%p1, %rd2;
  trace.mark.cond 3, %p1;
  trace.mark 4095;
  st.global.v2.u32 [%rd1], {%r1, %r1};)";
  for (const char* target : {"sm_107f", "sm_107a"}) {
    const auto r = run(module("9.5", target, body, ".param .u64 pout", kMetadata));
    VCHECK_EQ(r[0], 7u);
  }
  // Without labels, no .metadata_section is needed.
  VCHECK_EQ(run(module("9.5", "sm_107f", "  trace.mark 5;\n  mov.u32 %r1, 3;\n  st.global.u32 [%rd1], %r1;"))[0], 3u);
}

VTEST(trace_mark_refusals) {
  refused(module("9.5", "sm_107f", "  trace.mark 4096;"), "0 to 4095");
  refused(module("9.5", "sm_107f", "  trace.mark %r1;"), "0 to 4095");
  refused(module("9.4", "sm_107f", "  trace.mark 0;"), "9.5");
  refused(module("9.5", "sm_100a", "  trace.mark 0;"), "sm_107f");
  refused(module("9.5", "sm_107", "  trace.mark 0;"), "sm_107f");
  // A label no .metadata_label declares.
  refused(module("9.5", "sm_107f", "  trace.mark 0, event_label9;", ".param .u64 pout", kMetadata), "event_label9");
  refused(module("9.5", "sm_107f", "  trace.mark 0, event_label1;"), "event_label1");
}

VTEST(metadata_section_refusals) {
  const std::string twice = std::string(kMetadata) + kMetadata;
  refused(module("9.5", "sm_107f", "", ".param .u64 pout", twice), "more than once");
  refused(module("9.4", "sm_107f", "", ".param .u64 pout", kMetadata), "9.5");
  refused(module("9.5", "sm_100a", "", ".param .u64 pout", kMetadata), "sm_107f");
  refused(module("9.5", "sm_107f", "", ".param .u64 pout",
                 ".metadata_section {\n .metadata_domain 2\n}\n"), "metadata domain");
  refused(module("9.5", "sm_107f", "", ".param .u64 pout",
                 ".metadata_section {\n .metadata_domain 1\n .metadata 1 { \"a\", .metadata_index 3 }\n}\n"),
          ".metadata_index 3");
  refused(module("9.5", "sm_107f", "", ".param .u64 pout",
                 ".metadata_section {\n .metadata_domain 1\n .metadata 1 { \"a\", .metadata_label \"x\" }\n"
                 " .metadata 2 { \"b\", .metadata_label \"x\" }\n}\n"),
          "more than once");
  refused(module("9.5", "sm_107f", "", ".param .u64 pout",
                 ".metadata_section {\n .metadata_domain 1\n .metadata 1 { \"a\" }\n .metadata 1 { \"b\" }\n}\n"),
          "not unique");
}

// ---- fabric, cp.async.bulk and fence.alias -----------------------------------------------------------------------------

VTEST(fabric_bulk_wait_and_alias_fence_run_as_nothing) {
  const std::string body = R"(  mov.u32 %r1, 11;
  fabric.submit.commit_group;
  fabric.wait.sync_restrict::read 0;
  fabric.wait.sync_restrict::read 3;
  fabric.wait.sync_restrict::reads;
  fabric.submit;
  fabric.submit.op_restrict::fetching;
  cp.async.bulk.commit_group;
  cp.async.bulk.wait_group.sync_restrict::proxy::async 0;
  cp.async.bulk.wait_group.sync_restrict::proxy::async 2;
  fence.alias.sync_restrict::read.release.sys;
  st.global.u32 [%rd1], %r1;)";
  VCHECK_EQ(run(module("9.5", "sm_100a", body))[0], 11u);
  VCHECK_EQ(run(module("9.5", "sm_90", "  cp.async.bulk.wait_group.sync_restrict::proxy::async 1;\n  mov.u32 %r1, 6;\n"
                       "  st.global.u32 [%rd1], %r1;"))[0], 6u);
  VCHECK_EQ(run(module("9.5", "sm_90a", "  fence.alias.sync_restrict::read.release.sys;\n  mov.u32 %r1, 5;\n  st.global.u32 [%rd1], %r1;"))[0], 5u);
}

VTEST(fabric_bulk_wait_and_alias_fence_refusals) {
  refused(module("9.4", "sm_100a", "  fabric.submit.commit_group;"), "9.5");
  refused(module("9.5", "sm_90a", "  fabric.submit.commit_group;"), "sm_100");
  refused(module("9.4", "sm_100a", "  fabric.wait.sync_restrict::read 0;"), "9.5");
  refused(module("9.5", "sm_90a", "  fabric.wait.sync_restrict::read 0;"), "sm_100");
  refused(module("9.5", "sm_100a", "  fabric.wait.sync_restrict::read %r1;"), "non-negative integer constant");
  refused(module("9.5", "sm_90a", "  fabric.submit;"), "sm_100");
  refused(module("9.4", "sm_100a", "  cp.async.bulk.wait_group.sync_restrict::proxy::async 0;"), "9.5");
  refused(module("9.5", "sm_89", "  cp.async.bulk.wait_group.sync_restrict::proxy::async 0;"), "sm_90");
  refused(module("9.4", "sm_90a", "  fence.alias.sync_restrict::read.release.sys;"), "9.5");
  refused(module("9.5", "sm_89", "  fence.alias.sync_restrict::read.release.sys;"), "sm_90");
}

// ---- %locality_domain_id, %locality_domain_supplemental_sm -------------------------------------------------------------

VTEST(locality_registers_are_one_domain_of_guaranteed_sms) {
  const std::string body = "  mov.u32 %r1, %locality_domain_id;\n  mov.u32 %r2, %locality_domain_supplemental_sm;\n"
                           "  st.global.v2.u32 [%rd1], {%r1, %r2};";
  const auto r = run(module("9.5", "sm_100a", body));
  VCHECK_EQ(r[0], 0u);
  VCHECK_EQ(r[1], 0u);
  refused(module("9.4", "sm_100a", body), "9.5");
  refused(module("9.5", "sm_90a", body), "sm_100");
}

// ---- the tensor map's allocation class ---------------------------------------------------------------------------------

VTEST(tensormap_alloc_class_is_set_kept_and_queried) {
  MemoryManager mem{1 << 20};
  const uint64_t g = mem.alloc(4096), map = mem.alloc(128 + 64), out = mem.alloc(64);
  const uint64_t m64 = (map + 63) & ~uint64_t{63};
  exec::TensorMap t;
  t.address = g;
  t.rank = 2;
  t.type = exec::TmapType::U16;
  t.dim = {32, 16, 1, 1, 1};
  t.stride = {2, 64, 0, 0, 0};
  t.box = {32, 8, 1, 1, 1};
  t.elem_stride = {1, 1, 1, 1, 1};
  uint8_t bytes[128];
  t.encode(bytes);
  const auto word8 = [&] { uint32_t w; mem.read(m64 + 8, &w, 4); return w; };
  // What ptxas 13.5 makes of each form for sm_90a (bit 21 of the word at 0x08), in order:
  // alloc_large sets it, the query reads it, alloc_small clears it, a global_address with .alloc_large sets it, with
  // .alloc_same keeps it, and with no class clears it.
  const struct { const char* insn; bool large; } steps[] = {
      {"tensormap.replace.tile.alloc_large.global.b1024 [%rd2];", true},
      {"tensormap.replace.tile.alloc_small.global.b1024 [%rd2];", false},
      {"tensormap.replace.tile.global_address.alloc_large.global.b1024.b64 [%rd2], %rd3;", true},
      {"tensormap.replace.tile.global_address.alloc_same.global.b1024.b64 [%rd2], %rd3;", true},
      {"tensormap.replace.tile.global_address.global.b1024.b64 [%rd2], %rd3;", false},
  };
  {
    mem.write(m64, bytes, 128);
    VCHECK_EQ(word8() >> 21 & 1, 0u);
    bool was = false;
    for (const auto& s : steps) {
      const std::string body = std::string("  ld.param.u64 %rd2, [pmap];\n  ld.param.u64 %rd3, [paddr];\n"
                                           "  tensormap.query.alloc_class_large.global.b1024 %p1, [%rd2];\n  ") +
                               s.insn +
                               "\n  tensormap.query.alloc_class_large.global.b1024 %p2, [%rd2];\n"
                               "  selp.u32 %r1, 1, 0, %p1;\n  selp.u32 %r2, 1, 0, %p2;\n  st.global.v2.u32 [%rd1], {%r1, %r2};";
      auto m = ptx::parse(module("9.5", "sm_90a", body, ".param .u64 pout, .param .u64 pmap, .param .u64 paddr"));
      exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out), arg_u64(m64), arg_u64(g)}, mem, load_gpu("nvidia/h100"));
      uint32_t r[2];
      mem.read(out, r, 8);
      VCHECK_EQ(r[0], uint32_t{was});
      VCHECK_EQ(r[1], uint32_t{s.large});
      VCHECK_EQ(word8() >> 21 & 1, uint32_t{s.large});
      was = s.large;
    }
  }
  // The map's other fields are untouched by the class (decode, re-encode: the same bytes but bit 21).
  exec::TensorMap back;
  uint64_t q[16];
  mem.read(m64, q, 128);
  VCHECK(back.decode(q));
  VCHECK(!back.alloc_large);
  VCHECK_EQ(back.address, g);
  VCHECK_EQ(back.box[0], 32u);
}

VTEST(tensormap_alloc_class_refusals) {
  const std::string params = ".param .u64 pout";
  refused(module("9.4", "sm_90a", "  tensormap.replace.tile.alloc_large.global.b1024 [%rd1];", params), "9.5");
  refused(module("9.5", "sm_90a", "  tensormap.replace.tile.alloc_same.global.b1024 [%rd1];", params), ".alloc_same");
  refused(module("9.5", "sm_90a", "  tensormap.replace.tile.box_dim.alloc_large.global.b1024.b32 [%rd1], 1, 8;", params),
          ".global_address");
  refused(module("9.4", "sm_90a", "  tensormap.query.alloc_class_large.global.b1024 %p1, [%rd1];", params), "9.5");
  refused(module("9.5", "sm_90", "  tensormap.query.alloc_class_large.global.b1024 %p1, [%rd1];", params), "arch-specific");
  refused(module("9.5", "sm_90a", "  tensormap.query.alloc_class_large.global %p1, [%rd1];", params), ".b1024");
}

VTEST_MAIN
