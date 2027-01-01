// The two run modes and the engine settings each one stands for (docs/modes.md).
#pragma once
#include <string>
#include <vector>

namespace vgpu::mode {

// Simple: bit accurate. Turbo: may differ in bits from simple.
enum class Mode { Simple, Turbo };

// "simple" or "turbo"; false for anything else.
bool parse_mode(const std::string& name, Mode& out);

const char* mode_name(Mode m);

// Sets the environment variables the engine reads, for `m`, and says on stderr that the
// run is turbo (unless VGPU_QUIET is set). A variable the caller already set is never overwritten:
// explicit beats default. Nothing here can fail: a cache directory that cannot be made only
// means results are not kept between runs.
void apply_mode(Mode m);

// Takes a leading `--mode <name>` or `--mode=<name>` off `args` and applies it. Returns an exit code, or -1 to go on.
int take_mode(std::vector<std::string>& args);

}  // namespace vgpu::mode
