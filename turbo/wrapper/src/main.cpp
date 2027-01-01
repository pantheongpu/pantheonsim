// vgpu-enterprise: pick a mode, set up the environment for it, run the open vgpu CLI.
//
//   vgpu-enterprise [--mode simple|turbo] [--license <file>] <vgpu arguments>
//   vgpu-enterprise --machine-id                    print this machine's id (to send to the issuer)
//   vgpu-enterprise [--license <file>] --license-info   print the license and whether turbo would run
//   vgpu-enterprise --version                       this product's version, then the engine's
//
// The wrapper's options count only before the first vgpu argument; they are consumed here and never
// passed on. From the first vgpu argument on, everything is passed on untouched, so a wrapped program
// may have a --mode or --license of its own. Turbo mode needs a valid license
// (docs/license.md); simple mode, bit accurate, needs none and never reads one. The open `vgpu`
// binary must sit next to this one (the build puts it there).
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <libgen.h>
#include <string>
#include <unistd.h>
#include <vector>

#include "license.hpp"
#include "mode.hpp"

namespace {

constexpr int kUsage = 2;

enum class Command { Run, MachineId, LicenseInfo };

// Split argv into the mode, the license path and the arguments for vgpu.
// Returns an exit code, or -1 to continue. A repeated flag: the last one wins.
// The first argument that is not an option of the wrapper is the first vgpu argument: it and
// everything after it go to vgpu as they are.
int parse_args(int argc, char** argv, enterprise::Mode& mode, std::string& license, Command& command,
               std::vector<char*>& rest) {
  for (int i = 1; i < argc; ++i) {
    const char* value = nullptr;
    if (!rest.empty()) { rest.push_back(argv[i]); continue; }
    if (!std::strcmp(argv[i], "--machine-id")) { command = Command::MachineId; continue; }
    if (!std::strcmp(argv[i], "--license-info")) { command = Command::LicenseInfo; continue; }
    if (!std::strcmp(argv[i], "--license") || !std::strncmp(argv[i], "--license=", 10)) {
      if (argv[i][9] == '=') license = argv[i] + 10;
      else if (i + 1 < argc) license = argv[++i];
      else { std::fprintf(stderr, "vgpu-enterprise: --license needs a file name\n"); return kUsage; }
      continue;
    }
    if (!std::strcmp(argv[i], "--mode")) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "vgpu-enterprise: --mode needs a value (simple or turbo)\n");
        return kUsage;
      }
      value = argv[++i];
    } else if (!std::strncmp(argv[i], "--mode=", 7)) {
      value = argv[i] + 7;
    }
    if (!value) { rest.push_back(argv[i]); continue; }
    if (!enterprise::parse_mode(value, mode)) {
      std::fprintf(stderr, "vgpu-enterprise: --mode must be simple or turbo, got '%s'\n", value);
      return kUsage;
    }
  }
  return -1;
}

// Path of the vgpu binary beside this executable.
bool sibling_vgpu(std::string& path) {
  char self[PATH_MAX];
  ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  if (n >= static_cast<ssize_t>(sizeof self) - 1) { n = -1; errno = ENAMETOOLONG; }   // may be cut short
  if (n < 0) return false;
  self[n] = '\0';
  path = std::string(dirname(self)) + "/vgpu";
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  enterprise::Mode mode = enterprise::Mode::Simple;
  std::string license;
  std::vector<char*> rest;
  Command command = Command::Run;
  if (int rc = parse_args(argc, argv, mode, license, command, rest); rc >= 0) return rc;

  // The release version (the CMake project version: docs/release.md). vgpu then prints the engine's own.
  if (!rest.empty() && !std::strcmp(rest[0], "--version")) {
    std::printf("vgpu-enterprise %s\n", VGPU_ENTERPRISE_VERSION);
    std::fflush(stdout);
  }

  if (command == Command::MachineId) {
    const std::string id = enterprise::machine_id();
    if (id.empty()) { std::fprintf(stderr, "vgpu-enterprise: this machine has no id (/etc/machine-id is missing or empty)\n"); return 1; }
    std::puts(id.c_str());
    return 0;
  }
  if (command == Command::LicenseInfo) return enterprise::print_license_info(license);

  if (mode == enterprise::Mode::Turbo) {
    enterprise::License l;
    std::string error;
    if (!enterprise::check_license_file(mode, license, l, error)) {
      std::fprintf(stderr, "vgpu-enterprise: %s\n", error.c_str());
      return enterprise::kLicenseExit;
    }
    // Names the licensee in every turbo log, so a shared license file can be traced.
    const char* quiet = std::getenv("VGPU_QUIET");   // the same switch as the turbo notice (mode.cpp)
    if (!(quiet && *quiet && std::strcmp(quiet, "0") != 0)) {
      std::fprintf(stderr, "vgpu-enterprise: turbo mode licensed to %s (license %s, expires %s)\n",
                   l.customer.c_str(), l.id.c_str(), l.expires.c_str());
    }
  }
  enterprise::apply_mode(mode);

  std::string vgpu;
  if (!sibling_vgpu(vgpu)) { std::perror("vgpu-enterprise: readlink"); return 1; }
  std::vector<char*> args{const_cast<char*>(vgpu.c_str())};
  args.insert(args.end(), rest.begin(), rest.end());
  args.push_back(nullptr);
  execv(vgpu.c_str(), args.data());
  std::fprintf(stderr, "vgpu-enterprise: cannot run %s: %s\n", vgpu.c_str(), std::strerror(errno));
  return 1;
}
