// Round 36 part C7 (patch 0195, docs/nsnames-r36.md): where NVIDIA's own libcublasLt.so.12 is looked for before the card's cuDNN is loaded.
#include <unistd.h>

#include <cstdio>
#include <string>

#include "vgpu/host_gpu_r36_nsnames.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(only_a_library_of_that_name_in_the_path_matters) {
  const auto there = [](const std::string& p) { return p == "/sim/shim/libcublasLt.so.12"; };
  VCHECK(r36nn::in_path("/a:/sim/shim", r36nn::kLt12, there));
  VCHECK(r36nn::in_path("/sim/shim:", r36nn::kLt12, there));
  VCHECK(r36nn::in_path("::/sim/shim;/b", r36nn::kLt12, there));
  VCHECK(!r36nn::in_path("/a:/sim", r36nn::kLt12, there));
  VCHECK(!r36nn::in_path("", r36nn::kLt12, there) && !r36nn::in_path(nullptr, r36nn::kLt12, there));
}

VTEST(the_name_is_found_across_the_blocks_read) {
  char path[] = "/tmp/vgpu-nsnames-XXXXXX";
  const int fd = mkstemp(path);
  VCHECK(fd >= 0);
  std::string s((1 << 20) - 5, 'x');
  s += r36nn::kLt12;
  s += std::string(100, 'y');
  VCHECK(write(fd, s.data(), s.size()) == static_cast<ssize_t>(s.size()));
  close(fd);
  VCHECK(r36nn::names_it(path, r36nn::kLt12) && !r36nn::names_it(path, "libcublasLt.so.13") && !r36nn::names_it("/nonexistent", r36nn::kLt12));
  unlink(path);
}
VTEST_MAIN
