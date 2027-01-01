// Round 36 part K (docs/stubflake-r36.md, patch 0173): when host_gpu_lean: and host_gpu_launchcost_cut: are said (vgpu/host_gpu_r36_exitlines.hpp).
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include <string>

#include "vgpu/host_gpu_r34_launchcost.hpp"
#include "vgpu/host_gpu_r36_exitlines.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
// What the launchcost exit object writes to stderr when it is destroyed.
std::string said(bool (*quiet)()) {
  FILE* f = tmpfile();
  if (!f) return "no temporary file";
  fflush(stderr);
  const int keep = dup(2);
  dup2(fileno(f), 2);
  { r34lc::Exit e{quiet}; }
  fflush(stderr);
  dup2(keep, 2);
  close(keep);
  rewind(f);
  std::string out;
  for (int c; (c = fgetc(f)) != EOF;) out += static_cast<char>(c);
  fclose(f);
  return out;
}
}  // namespace

VTEST(exitlines_rule) {
  VCHECK(!r36el::say(false, false, false));   // no card was ever started, no log asked for: nothing
  VCHECK(r36el::say(true, false, false));
  VCHECK(r36el::say(false, true, false));
  VCHECK(r36el::say(true, true, false));
  for (int i = 0; i < 4; ++i) VCHECK(!r36el::say(i & 1, i & 2, true));   // VGPU_QUIET hides them, as before
  VCHECK(!r36el::log_value_on(nullptr) && !r36el::log_value_on("") && !r36el::log_value_on("0") && r36el::log_value_on("1") && r36el::log_value_on("2"));
}

VTEST(exitlines_launchcost_object) {
  // (the switch is read once in the process; this program sets it before anything asks)
  setenv("VGPU_ENTERPRISE_MODE", "turbo", 1);
  setenv("VGPU_HOST_GPU_LAUNCHCOST", "1", 1);
  unsetenv("VGPU_HOST_GPU_LOG");
  VCHECK(r34lc::cut_on());
  const auto loud = [] { return false; };
  const auto hush = [] { return true; };
  VCHECK(!r36el::driver_started());
  VCHECK(said(loud).empty());
  setenv("VGPU_HOST_GPU_LOG", "1", 1);
  VCHECK(said(loud).rfind("host_gpu_launchcost_cut: on=1 ", 0) == 0);
  VCHECK(said(hush).empty());
  unsetenv("VGPU_HOST_GPU_LOG");
  r36el::note_driver_start();
  VCHECK(r36el::driver_started());
  VCHECK(said(loud).rfind("host_gpu_launchcost_cut: on=1 ", 0) == 0);
  VCHECK(said(hush).empty());
}

VTEST_MAIN
