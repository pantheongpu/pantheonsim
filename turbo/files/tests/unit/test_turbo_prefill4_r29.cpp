// Round 29 part B (patch 0092, docs/qwen4prefill-r29.md): the pure parts of VGPU_HOST_GPU_PREFILL4 (vgpu/host_gpu_r29_prefill4.hpp): the switch, the
// triangular solve's regions, work and the shapes the card's call takes. No driver, no card.
#include <cstdint>
#include <vector>

#include "vgpu/host_gpu_r29_prefill4.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(the_switch_is_off_unless_one_or_on) {
  VCHECK(!r29p4::parse_switch(nullptr));
  VCHECK(!r29p4::parse_switch(""));
  VCHECK(!r29p4::parse_switch("0"));
  VCHECK(!r29p4::parse_switch("yes"));
  VCHECK(!r29p4::parse_switch("10"));
  VCHECK(r29p4::parse_switch("1"));
  VCHECK(r29p4::parse_switch("on"));
}

VTEST(a_single_solve_reads_a_and_reads_and_writes_b) {
  r29p4::R29Trsm t;
  t.side = 0; t.m = 64; t.n = 128; t.lda = 64; t.ldb = 64; t.a = 0x10000; t.b = 0x40000;
  std::vector<LibRegion> rs;
  r29p4::regions(t, rs);
  VCHECK(rs.size() == 2);
  VCHECK(rs[0].addr == 0x10000 && rs[0].read && !rs[0].write && rs[0].bytes() == 64ull * 64 * 4);
  VCHECK(rs[1].addr == 0x40000 && rs[1].read && rs[1].write && rs[1].bytes() == 64ull * 128 * 4);
  VCHECK(r29p4::work(t) == 0.5 * 64 * 64 * 128);
  VCHECK(r29p4::takes(t));
  // side right: A is n x n
  t.side = 1; t.lda = 128;
  rs.clear();
  r29p4::regions(t, rs);
  VCHECK(rs[0].bytes() == 128ull * 128 * 4 && t.k() == 128);
  VCHECK(r29p4::work(t) == 0.5 * 128 * 128 * 64);
  t.lda = 64;   // (smaller than the n x n matrix it holds)
  VCHECK(!r29p4::takes(t));
}

VTEST(a_batched_solve_has_two_regions_an_entry_and_strided_leading_dimensions) {
  r29p4::R29Trsm t;
  t.m = 4; t.n = 2; t.lda = 8; t.ldb = 6; t.type = kLibF64;
  for (int i = 0; i < 3; ++i) {
    t.pa.push_back(0x1000 + i * 0x1000);
    t.pb.push_back(0x9000 + i * 0x100);
  }
  std::vector<LibRegion> rs;
  r29p4::regions(t, rs);
  VCHECK(rs.size() == 6);
  VCHECK(rs[1].cols == 2 && rs[1].col_bytes == 4 * 8 && rs[1].ld_bytes == 6 * 8 && rs[1].write);
  VCHECK(rs[0].cols == 4 && rs[0].ld_bytes == 8 * 8 && !rs[0].write);
  VCHECK(!lib_regions_clash(rs));
  VCHECK(r29p4::work(t) == 0.5 * 4 * 4 * 2 * 3);
  VCHECK(r29p4::takes(t));
  t.pb[1] = 0;
  VCHECK(!r29p4::takes(t));
}

VTEST(shapes_the_card_call_does_not_take) {
  r29p4::R29Trsm t;
  t.m = 4; t.n = 4; t.lda = 4; t.ldb = 4; t.a = 1; t.b = 2;
  VCHECK(r29p4::takes(t));
  t.trans = 2;   // (conjugate transpose: the shim maps it to T for real types first)
  VCHECK(!r29p4::takes(t));
  t.trans = 1;
  t.type = kLibF16;
  VCHECK(!r29p4::takes(t));
  t.type = kLibF32;
  t.m = 0;
  VCHECK(!r29p4::takes(t));
  t.m = 4;
  t.ldb = 3;
  VCHECK(!r29p4::takes(t));
}
VTEST_MAIN
