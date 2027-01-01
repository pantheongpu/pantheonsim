// Round 29 part E (patch 0095, docs/start-r29.md): VGPU_HOST_GPU_START. Registered twice (CMakeLists.txt): _off (unset) and _on (=1); each half
// checks what its setting must give. What it pins:
//   - best_elf_arch reads the newest cubin architecture a device could run from the entry headers alone (0 for none or a bad header), and
//     extract_elf_best_for returns exactly that architecture's cubins (the plain and the arch-specific one), byte for byte as extract_elf has them;
//   - pick_cubin picks the same cubin with the switch on as the old walk does, over every capability, both orders of a plain and an "a" cubin,
//     an "a" cubin that does not run where the plain one does, and a damaged cubin of another architecture (the fallback to the old walk);
//   - the "runs in full" cache: under a cache directory made 0775 (what the host-GPU history leaves under umask 002), a remembered image is known
//     again with the switch on (its file in <cache>/pantheonsim/sass-ok/, a directory made 0700) and is not with it off (the old place is refused).
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../../src/sass/ok_cache.hpp"
#include "fatbin.hpp"
#include "vgpu/host_gpu_r29_start.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/sass/cubin.hpp"
#include "vtest.hpp"

using namespace vgpu;
using vgpu::cuda::FatbinImage;

namespace {

template <class T>
void put(std::string& s, T v) {
  s.append(reinterpret_cast<const char*>(&v), sizeof v);
}

// A linked (ET_EXEC) CUDA 13 cubin for sm_<sm>, arch-specific or not. `via_eflags` marks "a" the way
// CUDA 12.8's ptxas does -- e_flags bit 3, with no .nv.compat record -- instead of CUDA 13's record.
std::string make_cubin(uint32_t sm, bool arch_specific, bool via_eflags = false) {
  const std::string names = std::string("\0.shstrtab\0.nv.compat\0", 21);   // .shstrtab at 1, .nv.compat at 11
  std::string compat;
  const uint8_t recs[] = {0x02, 0x09, static_cast<uint8_t>(arch_specific && !via_eflags ? 1 : 0), 0x00,   // the flag
                          0x02, 0x02, 0x01, 0x00};                                                         // another record
  compat.assign(reinterpret_cast<const char*>(recs), sizeof recs);

  std::string out(64, '\0');
  const uint64_t names_off = out.size();
  out += names;
  while (out.size() % 8) out.push_back('\0');
  const uint64_t compat_off = out.size();
  out += compat;
  while (out.size() % 8) out.push_back('\0');
  const uint64_t shoff = out.size();
  auto shdr = [&](uint32_t name, uint32_t type, uint64_t off, uint64_t size) {
    put<uint32_t>(out, name);
    put<uint32_t>(out, type);
    put<uint64_t>(out, 0);      // flags
    put<uint64_t>(out, 0);      // addr
    put<uint64_t>(out, off);
    put<uint64_t>(out, size);
    put<uint32_t>(out, 0);      // link
    put<uint32_t>(out, 0);      // info
    put<uint64_t>(out, 4);      // align
    put<uint64_t>(out, 0);      // entsize
  };
  shdr(0, 0, 0, 0);
  shdr(1, 3, names_off, names.size());      // .shstrtab, SHT_STRTAB
  shdr(11, 1, compat_off, compat.size());   // .nv.compat
  out[0] = 0x7f;
  out[1] = 'E';
  out[2] = 'L';
  out[3] = 'F';
  out[4] = 2;       // 64-bit
  out[5] = 1;
  out[6] = 1;
  out[7] = 0x41;    // the CUDA OS ABI
  out[8] = 8;       // ABI version 8: e_flags' second byte names the architecture
  const uint16_t type = 2, machine = 190, shentsize = 64, shnum = 3, shstrndx = 1;
  const uint32_t flags = 0x06000002u | (sm << 8) | (arch_specific && via_eflags ? 0x8u : 0u);
  std::memcpy(&out[16], &type, 2);
  std::memcpy(&out[18], &machine, 2);
  std::memcpy(&out[0x28], &shoff, 8);
  std::memcpy(&out[0x30], &flags, 4);
  std::memcpy(&out[0x3a], &shentsize, 2);
  std::memcpy(&out[0x3c], &shnum, 2);
  std::memcpy(&out[0x3e], &shstrndx, 2);
  return out;
}

FatbinImage cubin_image(uint32_t sm, bool arch_specific) {
  FatbinImage im;
  im.kind = cuda::kFatbinElf;
  im.arch = sm;
  im.major = 8;
  im.data = make_cubin(sm, arch_specific);
  return im;
}

FatbinImage ptx_image(uint32_t sm, const char* target) {
  FatbinImage im;
  im.kind = cuda::kFatbinPtx;
  im.arch = sm;
  im.major = 8;
  im.minor = 8;
  im.name = "k.ptx";
  im.data = std::string(".version 8.8\n.target ") + target + "\n.address_size 64\n";
  return im;
}

uint32_t cc_of(const char* id) {
  const DeviceProfile p = load_gpu(id);
  return static_cast<uint32_t>(p.cc_major * 10 + p.cc_minor);
}

bool picks(const std::string& fatbin, uint32_t cc, const std::string& cubin) {
  return cuda::pick_cubin(fatbin.data(), cc) == cubin;
}

bool on() {   // (round 29 fold: on when not set, host_gpu_r28_defaults.hpp)
  const char* v = hostgpu::r28_env("VGPU_HOST_GPU_START");
  return v && std::strcmp(v, "1") == 0;
}

}  // namespace

VTEST(the_switch_is_read_as_set) { VCHECK(hostgpu::r29_start_on() == on()); }

VTEST(best_elf_arch_is_the_newest_runnable_architecture_from_the_headers) {
  std::vector<FatbinImage> images;
  for (uint32_t sm : {75u, 80u, 86u, 90u, 100u, 103u, 120u}) images.push_back(cubin_image(sm, false));
  images.push_back(ptx_image(120, "sm_120"));
  const std::string fb = cuda::write_fatbin(images);
  const struct { uint32_t cc, best; } want[] = {{75, 75}, {80, 80}, {86, 86}, {87, 86}, {89, 86}, {90, 90}, {100, 100}, {103, 103},
                                                {107, 103}, {120, 120}, {121, 120}, {70, 0}, {0, 0}};
  for (const auto& w : want) VCHECK(cuda::best_elf_arch(fb.data(), w.cc) == w.best);
  // The wrapper nvcc's host code registers points at the container.
  struct { uint32_t magic, version; const void* data; void* rest; } wrap{0x466243B1u, 1u, fb.data(), nullptr};
  VCHECK(cuda::best_elf_arch(&wrap, 86) == 86);
  // Not a fatbin, a header that does not advance, a container that claims too much: 0, and the caller takes the old walk.
  const std::string junk(256, 'x');
  VCHECK(cuda::best_elf_arch(junk.data(), 86) == 0);
  std::string bad = fb;
  const uint32_t zero = 0;
  std::memcpy(&bad[16 + 4], &zero, 4);   // the first entry's header_size
  VCHECK(cuda::best_elf_arch(bad.data(), 86) == 0);
  VCHECK(cuda::best_elf_arch(nullptr, 86) == 0);
}

VTEST(extract_elf_best_for_returns_that_architecture_only) {
  const FatbinImage p80 = cubin_image(80, false), p86 = cubin_image(86, false), p100 = cubin_image(100, false), a100 = cubin_image(100, true);
  const std::string fb = cuda::write_fatbin({p80, p86, a100, p100, ptx_image(100, "sm_100")});
  const auto all = cuda::extract_elf(fb.data(), fb.size());
  for (uint32_t arch : {80u, 86u, 100u, 90u}) {
    std::vector<std::string> want, got;
    for (const auto& e : all)
      if (e.arch == arch) want.push_back(e.text);
    for (const auto& e : cuda::extract_elf_best_for(fb.data(), arch)) got.push_back(e.text);
    VCHECK(got == want);
  }
  VCHECK(cuda::extract_elf_best_for(fb.data(), 100).size() == 2);
  // The filter is the walk's alone: the next extract_elf_for is the old one again.
  VCHECK(cuda::extract_elf_for(fb.data(), 86).size() == 2);
}

VTEST(pick_cubin_picks_what_the_old_walk_picked) {
  unsetenv("VGPU_SASS");
  const FatbinImage p75 = cubin_image(75, false), p80 = cubin_image(80, false), p86 = cubin_image(86, false), p90 = cubin_image(90, false),
                    a90 = cubin_image(90, true), p100 = cubin_image(100, false), a100 = cubin_image(100, true), p103 = cubin_image(103, false);
  const std::string torch = cuda::write_fatbin({p75, p80, p86, p90, a90, p100, ptx_image(100, "sm_100")});
  VCHECK(picks(torch, 75, p75.data));
  VCHECK(picks(torch, 80, p80.data));
  VCHECK(picks(torch, 86, p86.data));
  VCHECK(picks(torch, 89, p86.data));
  VCHECK(picks(torch, 90, a90.data));
  VCHECK(picks(torch, 100, p100.data));
  VCHECK(picks(torch, 103, p100.data));
  VCHECK(picks(torch, 120, ""));
  // Plain and "a" of one architecture, both orders; the "a" one does not run on 10.3, the plain one does.
  for (const std::string& fb : {cuda::write_fatbin({p100, a100}), cuda::write_fatbin({a100, p100})}) {
    VCHECK(picks(fb, 100, a100.data));
    VCHECK(picks(fb, 103, p100.data));
  }
  VCHECK(picks(cuda::write_fatbin({p100, p103}), 103, p103.data));
  // Only an "a" cubin, on a part it does not run on: no cubin (the PTX is what loads), after the fallback to the old walk.
  VCHECK(picks(cuda::write_fatbin({a100, ptx_image(100, "sm_100")}), 103, ""));
  // A damaged cubin of the architecture the headers name: nothing of that architecture decompresses, so the old walk is taken, which drops it.
  FatbinImage damaged = cubin_image(86, false);
  damaged.flags |= cuda::kFatbinZstd;
  damaged.uncompressed_size = damaged.data.size();
  damaged.data = "not a zstd frame, and not a cubin either";
  const std::string fbd = cuda::write_fatbin({p80, damaged, ptx_image(86, "sm_86")});
  VCHECK(picks(fbd, 86, p80.data));   // both walks fall back to sm_80, the newest cubin that decompresses
}

VTEST(the_ok_cache_is_used_under_a_group_writable_cache_directory) {
  char tmpl[] = "/tmp/r29start.XXXXXX";
  const char* root = mkdtemp(tmpl);
  VCHECK(root != nullptr);
  if (!root) return;
  const std::string ps = std::string(root) + "/pantheonsim";
  VCHECK(mkdir(ps.c_str(), 0775) == 0);
  VCHECK(chmod(ps.c_str(), 0775) == 0);   // (the umask may have taken the group's write)
  setenv("XDG_CACHE_HOME", root, 1);
  unsetenv("VGPU_SASS_CACHE");
  unsetenv("VGPU_SASS_REFUSE");
  const std::string image = "r29 part E: an image of no importance " + std::to_string(getpid());
  const auto k = sass::okcache::key_of(reinterpret_cast<const uint8_t*>(image.data()), image.size());
  VCHECK(!sass::okcache::known(k));
  sass::okcache::remember(k);
  struct stat st {};
  const bool dir = stat((ps + "/sass-ok").c_str(), &st) == 0;
  if (on()) {
    VCHECK(sass::okcache::known(k));
    VCHECK(dir && S_ISDIR(st.st_mode) && (st.st_mode & 0777) == 0700);
  } else {
    VCHECK(!sass::okcache::known(k));   // the old place: <cache>/pantheonsim is group-writable, so the file is never made or read
    VCHECK(!dir);
  }
  const std::string rm = std::string("rm -rf ") + root;
  VCHECK(std::system(rm.c_str()) == 0);
}

VTEST_MAIN
