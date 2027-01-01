// Round 30 part L (patch 0110, docs/amdcard-r30.md): the rules of the AMD card path that need no card. Which code objects run on which card as
// they are, which launches stay in the simulator and why, how many argument bytes are the program's, and the granule a mapping ends on.
// The card side (amd/src/amdcard_r30.inc) is run on a real RX 6800 (docs/amdcard-r30.md); this test runs anywhere.
#include <string>
#include <vector>

#include "vgpu/amdcard_r30.hpp"
#include "vtest.hpp"

using namespace vgpu::amdcard;

VTEST(switch_reads_set_and_not_zero) {
  VCHECK(!switch_on(nullptr));
  VCHECK(!switch_on(""));
  VCHECK(!switch_on("0"));
  VCHECK(switch_on("1"));
  VCHECK(switch_on("yes"));
  VCHECK(switch_on("00"));   // (only a lone "0" is off, as every host-GPU switch reads)
}

VTEST(base_isa_strips_triple_and_features) {
  VCHECK_EQ(base_isa("amdgcn-amd-amdhsa--gfx1030"), std::string("gfx1030"));
  VCHECK_EQ(base_isa("amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-"), std::string("gfx90a"));
  VCHECK_EQ(base_isa("gfx1031"), std::string("gfx1031"));
  VCHECK_EQ(base_isa("gfx10-3-generic"), std::string("gfx10-3-generic"));
}

VTEST(kernel_descriptors_are_not_variables) {
  VCHECK(kernel_descriptor("_Z4vaddPKfS0_Pfi.kd"));
  VCHECK(!kernel_descriptor("_Z4vaddPKfS0_Pfi"));
  VCHECK(!kernel_descriptor(".kd"));
  VCHECK(!kernel_descriptor("table"));
}

VTEST(processor_from_the_elf_header) {   // (round 37 part U)
  VCHECK_EQ(isa_of_mach(0x4f), std::string("gfx950"));
  VCHECK_EQ(isa_of_mach(0x4c), std::string("gfx942"));
  VCHECK_EQ(isa_of_mach(0x36), std::string("gfx1030"));
  VCHECK(isa_runs_on(isa_of_mach(0x4f), "gfx950:sramecc+:xnack-"));
  VCHECK(!isa_runs_on(isa_of_mach(0x4c), "gfx950:sramecc+:xnack-"));
  VCHECK(!isa_runs_on(isa_of_mach(0), "gfx950:sramecc+:xnack-"));   // (unknown: refused)
}

VTEST(cdna_processor_and_gfx9_4_generic) {
  VCHECK(isa_runs_on("amdgcn-amd-amdhsa--gfx950", "gfx950:sramecc+:xnack-"));
  VCHECK(isa_runs_on("gfx942", "gfx942:sramecc+:xnack-"));
  VCHECK(isa_runs_on("gfx9-4-generic", "gfx950"));
  VCHECK(isa_runs_on("gfx9-4-generic", "gfx942"));
  VCHECK(!isa_runs_on("gfx942", "gfx950"));
  VCHECK(!isa_runs_on("gfx950", "gfx942"));
  VCHECK(!isa_runs_on("gfx9-4-generic", "gfx90a"));
}

VTEST(same_processor_or_covering_generic_only) {
  VCHECK(isa_runs_on("gfx1030", "gfx1030"));
  VCHECK(isa_runs_on("amdgcn-amd-amdhsa--gfx1030", "gfx1030"));
  VCHECK(isa_runs_on("gfx1031", "gfx1031:xnack-"));
  VCHECK(isa_runs_on("gfx10-3-generic", "gfx1030"));
  VCHECK(isa_runs_on("gfx10-3-generic", "gfx1031"));
  VCHECK(isa_runs_on("gfx11-generic", "gfx1100"));
  // Never translated: another processor of the same family, another family, a generic that does not cover the card.
  VCHECK(!isa_runs_on("gfx1030", "gfx1031"));
  VCHECK(!isa_runs_on("gfx1031", "gfx1030"));
  VCHECK(!isa_runs_on("gfx942", "gfx1030"));
  VCHECK(!isa_runs_on("gfx10-1-generic", "gfx1030"));
  VCHECK(!isa_runs_on("gfx11-generic", "gfx1030"));
  VCHECK(!isa_runs_on("", "gfx1030"));
  VCHECK(!isa_runs_on("gfx1030", ""));
}

VTEST(launch_shapes_the_card_refuses) {
  LaunchShape s;
  VCHECK(shape_refusal(s) == Refusal::None);
  s.hidden_kinds = {"hidden_block_count_x", "hidden_group_size_x", "hidden_dynamic_lds_size"};
  VCHECK(shape_refusal(s) == Refusal::None);
  LaunchShape p = s;
  p.hidden_kinds.push_back("hidden_hostcall_buffer");
  VCHECK(shape_refusal(p) == Refusal::Hostcall);
  p = s;
  p.hidden_kinds.push_back("hidden_printf_buffer");
  VCHECK(shape_refusal(p) == Refusal::Hostcall);
  p = s;
  p.hidden_kinds.push_back("hidden_heap_v1");
  VCHECK(shape_refusal(p) == Refusal::Heap);
  p = s;
  p.hidden_kinds.push_back("hidden_multigrid_sync_arg");
  VCHECK(shape_refusal(p) == Refusal::Multigrid);
  // The order: the launch's own shape before the kernel's arguments.
  p.cooperative = true;
  VCHECK(shape_refusal(p) == Refusal::Cooperative);
  p.hsa_packet = true;
  VCHECK(shape_refusal(p) == Refusal::HsaPacket);
  LaunchShape q;
  q.grid_items = true;
  VCHECK(shape_refusal(q) == Refusal::GridItems);
  q = {};
  q.peers = true;
  VCHECK(shape_refusal(q) == Refusal::Peers);
  q = {};
  q.linked = true;
  VCHECK(shape_refusal(q) == Refusal::Linked);
  q = {};
  q.profiler = true;
  VCHECK(shape_refusal(q) == Refusal::Profiler);
  q = {};
  q.host_memory = true;
  VCHECK(shape_refusal(q) == Refusal::HostMemory);
}

VTEST(every_refusal_has_a_name) {
  for (int i = 0; i < static_cast<int>(Refusal::Count); ++i) VCHECK(std::string(refusal_name(static_cast<Refusal>(i))) != "?");
}

VTEST(explicit_argument_bytes) {
  // vadd(const float*, const float*, float*, int): 28 bytes of the program's, then the hidden block counts at 32.
  std::vector<ArgSpan> a = {{0, 8, false}, {8, 8, false}, {16, 8, false}, {24, 4, false}, {32, 4, true}, {36, 4, true}};
  VCHECK_EQ(explicit_bytes(a, 288), 28u);
  VCHECK_EQ(explicit_bytes({}, 288), 288u);                       // no metadata: all of it
  VCHECK_EQ(explicit_bytes({{0, 4, true}, {8, 8, true}}, 64), 0u);   // hidden only
  VCHECK_EQ(explicit_bytes({{16, 8, false}, {0, 4, false}}, 64), 24u);   // out of order
}

VTEST(granules) {
  const uint64_t g = 2ull << 20;
  VCHECK_EQ(granule_end(0, g), 0ull);
  VCHECK_EQ(granule_end(1, g), g);
  VCHECK_EQ(granule_end(g, g), g);
  VCHECK_EQ(granule_end(g + 1, g), 2 * g);
}

// (round 36 part T) copies stop at the edges of the window's mapped pieces, and only inside the window
VTEST(copies_stay_inside_one_mapped_piece) {
  const uint64_t base = 0x200000000000ull, k = 64ull << 20, end = base + 3 * k;
  VCHECK_EQ(piece_len(base, 10, base, end, k), 10ull);
  VCHECK_EQ(piece_len(base, 2 * k, base, end, k), k);
  VCHECK_EQ(piece_len(base + k - 1, 100, base, end, k), 1ull);
  VCHECK_EQ(piece_len(base + k, 100, base, end, k), 100ull);
  VCHECK_EQ(piece_len(base + k + 5, k, base, end, k), k - 5);
  VCHECK_EQ(piece_len(base - 8, 5 * k, base, end, k), 5 * k);   // (a module variable: not in the window)
  VCHECK_EQ(piece_len(end, 5 * k, base, end, k), 5 * k);
}

VTEST_MAIN
