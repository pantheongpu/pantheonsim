// Round 39 part f (patch 0246, docs/frameworks-r39.md): tensor maps in the card's own form (VGPU_HOST_GPU_TMAP=1): the bytes against maps
// NVIDIA's driver made (620.70, RTX PRO 6000), read back by the simulator, and which PTX the switch admits. The switch is set before the first use.
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "vgpu/exec/tensormap.hpp"
#include "vgpu/host_gpu_r39_tmap.hpp"
#include "vgpu/host_gpu_source.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace r39 = vgpu::hostgpu::r39tm;

namespace {
const bool g_env = (setenv("VGPU_HOST_GPU_TMAP", "1", 1), true);
using Words = std::array<uint32_t, 32>;
struct Args {
  unsigned type, rank;
  uint64_t addr;
  unsigned long long dim[5], stride[4];
  unsigned box[5], es[5], swizzle, l2, oob;
};
exec::TmapResult encode(const Args& a, Words* w, bool card) {
  alignas(64) uint8_t b[128];
  std::memset(b, 0xEE, sizeof b);
  std::string why;
  const auto r = exec::encode_tiled(b, a.type, a.rank, reinterpret_cast<void*>(a.addr), a.dim, a.stride, a.box, a.es, 0, a.swizzle, a.l2, a.oob, &why, card);
  std::memcpy(w->data(), b, 128);
  return r;
}
std::string ptx(const std::string& body, const std::string& target = "sm_120a") {
  return ".version 9.0\n.target " + target + "\n.address_size 64\n.visible .entry k(.param .align 64 .b8 m[128])\n{\n" + body + "\nret;\n}\n";
}
hostgpu::PtxScan scan(const std::string& text, bool forms) { return hostgpu::scan_ptx_for_card(text, false, false, true, true, nullptr, forms); }
}  // namespace

// Words the driver wrote for these arguments.
VTEST(tmap_r39_bytes_are_the_drivers) {
  VCHECK(g_env && r39::on());
  const Args a = {7, 2, 0x7f0000010000, {1024, 1024}, {4096}, {16, 64}, {1, 1}, 3, 0, 0};
  Words w, want{};
  want[0] = 0x00010000, want[1] = 0x00007f00, want[2] = 0x00206390, want[3] = 0x100, want[8] = 0x3ff, want[9] = 0x3ff, want[13] = 0x0f000000, want[14] = 0x3f;
  want[16] = 0x1000, want[18] = 0x400;
  VCHECK(encode(a, &w, true) == exec::TmapResult::Ok);
  VCHECK(w == want);
  // Three dimensions, a gap after the first, element stride 2 along it, the 64-byte atom.
  const Args b = {6, 3, 0x255bd239e940, {6931, 3629, 3777}, {13872, 50341488}, {32, 10, 28}, {2, 1, 1}, 6, 0, 0};
  Words v;
  VCHECK(encode(b, &v, true) == exec::TmapResult::Ok);
  VCHECK(v[2] == 0x00186320 && v[3] == 0x363 && v[4] == 0x00300267 && v[8] == 0x1b12 && v[9] == 0xe2c && v[10] == 0xec0);
  VCHECK(v[13] == 0x1f000001 && v[14] == 0x1b09 && v[16] == 0x2300 && v[18] == 0x400 && v[30] == 0 && v[31] == 0);
}

VTEST(tmap_r39_allocation_class) {
  const uint64_t es4[] = {4, 4096, 4096 * 32, 0, 0};
  const uint64_t d32[] = {1024, 32}, d31[] = {1024, 31}, d3[] = {1024, 16, 2}, gap[] = {4, 4112};
  VCHECK(r39::large_class(2, d32, es4));      // 128 KiB
  VCHECK(!r39::large_class(2, d31, es4));     // less
  VCHECK(!r39::large_class(2, d32, gap));     // rows with a gap
  VCHECK(!r39::large_class(3, d3, es4));      // the second dimension has one: 64 KiB lie without
  VCHECK(!r39::large_class(1, d32, es4));
  const uint64_t row[] = {32768, 5};
  VCHECK(r39::large_class(1, row, es4) && r39::large_class(2, row, gap));   // (one dimension alone holds 128 KiB)
}

VTEST(tmap_r39_the_simulator_reads_it) {
  for (unsigned l2 = 0; l2 < 4; ++l2)
    for (unsigned swz : {0u, 1u, 2u, 3u, 4u, 6u}) {
      const Args a = {7, 4, 0x200000012340, {77, 8, 1000, 5}, {320, 2560, 2560000}, {4, 8, 256, 3}, {1, 8, 2, 3}, swz, l2, 1};
      Words c, s;
      VCHECK(encode(a, &c, true) == exec::TmapResult::Ok && encode(a, &s, false) == exec::TmapResult::Ok);
      exec::TensorMap m, o;
      VCHECK(m.decode(c.data()) && o.decode(s.data()));
      VCHECK(m.card && !o.card && m.l2 == l2);
      VCHECK(m.address == o.address && m.rank == o.rank && m.type == o.type && m.swizzle == o.swizzle && m.oob_nan == o.oob_nan && m.dim == o.dim &&
             m.stride == o.stride && m.box == o.box && m.elem_stride == o.elem_stride && !m.im2col);
      Words again{};
      m.encode(again.data());
      VCHECK(again == c);
      std::string why;
      alignas(64) Words moved = c;
      VCHECK(exec::replace_address(moved.data(), reinterpret_cast<void*>(0x300000000040), &why) == exec::TmapResult::Ok);
      VCHECK(moved[0] == 0x40 && moved[1] == 0x3000);
      moved[0] = c[0], moved[1] = c[1];
      VCHECK(moved == c);
    }
}

// Every setting cuTensorMapEncodeTiled takes: both forms are made or refused alike, and the simulator reads the same map from both.
VTEST(tmap_r39_every_setting) {
  int made = 0;
  for (unsigned type = 0; type < 16; ++type)
    for (unsigned rank = 1; rank <= 5; ++rank)
      for (unsigned swz = 0; swz < 7; ++swz)
        for (unsigned l2 = 0; l2 < 4; ++l2)
          for (unsigned oob = 0; oob < 2; ++oob)
            for (unsigned inter = 0; inter < 3; ++inter) {
              const bool packed = type > 12;
              const unsigned eb = packed ? 0 : exec::TensorMap::type_bytes(static_cast<exec::TmapType>(type));
              Args a = {type, rank, 0x7f0000000040, {1280, 9, 33, 7, 3}, {16384, 163840, 6553600, 65536000}, {packed ? 128 : 32 / eb, 7, 5, 2, 1}, {1, 3, 1, 8, 1}, swz, l2, oob};
              alignas(64) uint8_t c[128] = {}, s[128] = {};
              std::string why;
              const auto enc = [&](uint8_t* to, bool card) {
                return exec::encode_tiled(to, a.type, a.rank, reinterpret_cast<void*>(a.addr), a.dim, a.stride, a.box, a.es, inter, a.swizzle, a.l2, a.oob, &why, card);
              };
              const auto rc = enc(c, true);
              VCHECK(rc == enc(s, false));
              if (rc != exec::TmapResult::Ok) continue;
              ++made;
              exec::TensorMap m, o;
              VCHECK(m.decode(c) && o.decode(s) && m.card && !o.card);
              VCHECK(m.address == a.addr && m.rank == rank && static_cast<unsigned>(m.type) == type && static_cast<unsigned>(m.swizzle) == swz && m.oob_nan == oob && m.l2 == l2);
              for (unsigned i = 0; i < rank; ++i) VCHECK(m.dim[i] == a.dim[i] && m.box[i] == a.box[i] && m.elem_stride[i] == a.es[i]);
              for (unsigned i = 0; i + 1 < rank; ++i) VCHECK(m.stride[i + 1] == a.stride[i]);
              VCHECK(m.stride == o.stride && m.dim == o.dim && m.box == o.box && m.elem_stride == o.elem_stride && m.interleave == o.interleave && m.im2col == o.im2col);
            }
  VCHECK(made > 1000);
}

VTEST(tmap_r39_what_is_no_map) {
  exec::TensorMap m;
  Words w{};
  VCHECK(!m.decode(w.data()));
  w.fill(0xffffffff);
  VCHECK(!m.decode(w.data()));
  const Args a = {7, 2, 0x7f0000010000, {1024, 1024}, {4096}, {16, 64}, {1, 1}, 3, 0, 0};
  VCHECK(encode(a, &w, true) == exec::TmapResult::Ok);
  for (int i : {15, 17, 18, 19, 31}) {
    Words x = w;
    x[i] ^= 1;
    VCHECK(!m.decode(x.data()));
  }
}

VTEST(tmap_r39_scan) {
  const std::string load = "elect.sync %r1|%p1, -1;\n@%p1 cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd1, {%r3, %r4}], [%r5];\ngriddepcontrol.launch_dependents;";
  VCHECK(!scan(ptx(load), false).refuse.empty() && scan(ptx(load), false).never);
  VCHECK(scan(ptx(load), true).refuse.empty());
  VCHECK(scan(ptx("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%rd1, {%r1, %r2, %r3}], [%r4];\ncp.async.bulk.commit_group;\ncp.async.bulk.wait_group 0;"), true).refuse.empty());
  // A cluster's forms.
  VCHECK(scan(ptx("mov.u32 %r1, %cluster_nctaid.x;\nmapa.shared::cluster.u32 %r2, %r3, %r1;\nbarrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n"
                  "cp.async.bulk.tensor.2d.shared::cluster.global.tile.multicast::cluster.mbarrier::complete_tx::bytes [%r2], [%rd1, {%r3, %r4}], [%r5], %r6;"), true).refuse.empty());
  VCHECK(!scan(ptx("mov.u32 %r1, %cluster_nctaid.x;"), false).refuse.empty());
  // Still refused: an im2col map, a warpgroup product, a reduction, a map changed by the kernel.
  for (const char* s : {"cp.async.bulk.tensor.3d.im2col.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd1, {%r3, %r4, %r6}, {%r7}], [%r5];",
                        "wgmma.fence.sync.aligned;",
                        "cp.reduce.async.bulk.global.shared.add.f32 [%rd1], [%r1], %r2;", "tensormap.replace.tile.rank.generic::b64.b32 [%rd1], %r1;", "st.async.shared::cluster.b32 [%r1], %r2;"})
    VCHECK(!scan(ptx(s), true).refuse.empty());
}

VTEST(tmap_r39_cluster_shape) {
  using D = std::array<uint32_t, 3>;
  VCHECK(r39::cluster_fits(D{2, 1, 1}, D{2, 1, 1}) && r39::cluster_fits(D{2, 2, 2}, D{4, 2, 6}) && r39::cluster_fits(D{1, 1, 1}, D{5, 1, 1}));
  VCHECK(!r39::cluster_fits(D{0, 0, 0}, D{2, 1, 1}) && !r39::cluster_fits(D{2, 1, 1}, D{3, 1, 1}) && !r39::cluster_fits(D{16, 1, 1}, D{16, 1, 1}) && !r39::cluster_fits(D{2, 0, 1}, D{2, 1, 1}));
}

VTEST(tmap_r39_target_and_stores) {
  VCHECK(r39::target_120(ptx("")) && r39::target_120(ptx("", "sm_120")) && !r39::target_120(ptx("", "sm_100a")) && !r39::target_120(ptx("", "sm_90")) && !r39::target_120("sm_120"));
  VCHECK(r39::has_forms("x elect.sync y") && r39::has_forms("cp.async.bulk.wait_group 0") && !r39::has_forms("cp.async.ca.shared.global [%r1], [%rd1], 16;"));
  VCHECK(!r39::bulk_stores("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, %r3}], [%r4];\ncp.async.bulk.commit_group;"));
  VCHECK(!r39::bulk_stores("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd1], 64, [%r4];"));
  VCHECK(r39::bulk_stores("cp.async.bulk.commit_group;\ncp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r1, %r2}], [%r3];"));
  VCHECK(r39::bulk_stores("cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r3], 64;"));
}

VTEST_MAIN
