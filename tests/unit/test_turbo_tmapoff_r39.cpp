// Round 39 part f (patch 0246, docs/frameworks-r39.md): without VGPU_HOST_GPU_TMAP the card's form of a tensor map is no map to the simulator, as before.
#include <cstdint>
#include <cstdlib>
#include <string>

#include "vgpu/exec/tensormap.hpp"
#include "vtest.hpp"

using namespace vgpu;

VTEST(tmapoff_r39) {
  unsetenv("VGPU_HOST_GPU_TMAP");
  alignas(64) uint8_t c[128], s[128];
  const unsigned long long dim[] = {1024, 1024}, stride[] = {4096};
  const unsigned box[] = {16, 64}, es[] = {1, 1};
  std::string why;
  VCHECK(exec::encode_tiled(c, 7, 2, reinterpret_cast<void*>(0x10000), dim, stride, box, es, 0, 3, 0, 0, &why, true) == exec::TmapResult::Ok);
  VCHECK(exec::encode_tiled(s, 7, 2, reinterpret_cast<void*>(0x10000), dim, stride, box, es, 0, 3, 0, 0, &why) == exec::TmapResult::Ok);
  exec::TensorMap m;
  VCHECK(!hostgpu::r39tm::on() && !m.decode(c) && m.decode(s) && !m.card);
}

VTEST_MAIN
