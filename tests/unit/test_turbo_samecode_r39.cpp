// Round 39 part c (patch 0253, docs/splitbig-r39.md): when two sections are the same code (vgpu/host_gpu_r39_samecode.hpp), and what BIGCARD then admits. The verdicts themselves are
// run_host_gpu_r39_samecode_stub.sh. No driver, no card.
#include <map>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_bigcard.hpp"
#include "vgpu/host_gpu_r39_samecode.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
struct Code {
  int sm;
  std::string section;
  const std::vector<uint8_t>* bytes;
};
}  // namespace

VTEST(off_unless_one) {
  g_env = {};
  VCHECK(!r39sc::on_with(env));
  for (const char* v : {"", "0", "11", "on"}) {
    g_env = {{"VGPU_HOST_GPU_SAMECODE", v}};
    VCHECK(!r39sc::on_with(env));
  }
  g_env = {{"VGPU_HOST_GPU_SAMECODE", "1"}};
  VCHECK(r39sc::on_with(env));
}

VTEST(the_same_code_is_one_architecture_one_section_and_every_byte) {
  const std::vector<uint8_t> a(64, 7), b(64, 7), none;
  std::vector<uint8_t> last = a, longer = a;
  last.back() = 8;
  longer.resize(80, 0);
  const Code x{120, ".text.k", &a};
  VCHECK(r39sc::same(x, Code{120, ".text.k", &b}));
  VCHECK(!r39sc::same(x, Code{121, ".text.k", &b}));   // (another architecture's build, whatever its bytes)
  VCHECK(!r39sc::same(x, Code{120, ".text.j", &b}));
  VCHECK(!r39sc::same(x, Code{120, ".text.k", &last}));
  VCHECK(!r39sc::same(x, Code{120, ".text.k", &longer}));
  VCHECK(!r39sc::same(x, Code{120, ".text.k", nullptr}));
  VCHECK(!r39sc::same(Code{120, ".text.k", &none}, Code{120, ".text.k", &none}));   // (a section a cut left empty)
  VCHECK(!r39sc::same(Code{0, ".text.k", &a}, Code{0, ".text.k", &b}));             // (not known)
}

VTEST(what_it_admits_is_bigcards_list) {
  VCHECK(r28bigcard_class(InsnClass::Never, "ENDCOLLECTIVE", {}, true, true) == InsnClass::Extra);
  VCHECK(r28bigcard_class(InsnClass::Never, "SYNCS", {"CCTL", "IVALL"}, true, true) == InsnClass::Extra);
  VCHECK(r28bigcard_class(InsnClass::Never, "SYNCS", {"CCTL", "IVALL"}, true, false) == InsnClass::Never);   // (BIGCARD off)
  VCHECK(r28bigcard_class(InsnClass::Never, "ENDCOLLECTIVE", {}, false, true) == InsnClass::Never);          // (other code)
  for (const char* never : {"UTMALDG", "UCGABAR", "LDTM", "HGMMA"}) VCHECK(r28bigcard_class(InsnClass::Never, never, {}, true, true) == InsnClass::Never);
}

VTEST_MAIN
