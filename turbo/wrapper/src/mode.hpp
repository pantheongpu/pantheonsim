// The two run modes and the engine settings each one stands for (docs/modes.md).
#pragma once
#include <string>

namespace enterprise {

// Simple: bit accurate. Turbo: may differ in bits from simple, and needs a license.
enum class Mode { Simple, Turbo };

// "simple" or "turbo"; false for anything else.
bool parse_mode(const std::string& name, Mode& out);

const char* mode_name(Mode m);

// Sets the environment variables the open engine reads, for `m`, and says on stderr that the
// run is turbo (unless VGPU_QUIET is set). A variable the caller already set is never overwritten:
// explicit beats default. Nothing here can fail: a cache directory that cannot be made only
// means results are not kept between runs.
void apply_mode(Mode m);

}  // namespace enterprise
