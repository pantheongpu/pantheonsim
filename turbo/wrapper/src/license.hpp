// Offline license check for turbo mode (see docs/license.md). No network, no clock but the local one.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "mode.hpp"

namespace enterprise {

// Exit code of vgpu-enterprise when turbo mode has no valid license.
constexpr int kLicenseExit = 3;

// Hex helpers shared with tools/sign_license.cpp. from_hex needs exactly 2*n hex digits.
bool from_hex(const std::string& hex, uint8_t* out, size_t n);
std::string to_hex(const uint8_t* bytes, size_t n);

// True for a real calendar date written YYYY-MM-DD.
bool valid_date(const std::string& date);

// Today's date in UTC, YYYY-MM-DD.
std::string today_utc();

// A license can name at most this many machines.
constexpr size_t kMaxMachines = 16;

// The signed fields of a version 2 license (docs/license.md).
struct License {
  std::string id;        // the issuer's number for this license; with `customer` it traces a leaked file
  std::string customer;
  std::string issued;    // YYYY-MM-DD (UTC)
  std::string expires;   // YYYY-MM-DD, good through that whole day (UTC)
  std::string modes;     // comma-separated: simple, turbo
  std::string machines;  // "any", or a comma-separated list of machine ids
};

// What the check knows about the machine it runs on. An empty string means "not known".
struct Host {
  std::string today;       // YYYY-MM-DD (UTC)
  std::string machine;     // machine_id()
  std::string last_seen;   // the latest date a turbo run was allowed here, from the state file
  std::string state_file;  // where last_seen came from; only named in the error message
};

// The id of a machine whose /etc/machine-id holds `raw`: 32 hex digits, a salted hash, so the
// raw value never leaves the machine. Empty when `raw` is blank.
std::string machine_id_from(const std::string& raw);

// The id of this machine; empty when it has no usable /etc/machine-id.
std::string machine_id();

// True for the text of a `machines` field: "any", or 1 to kMaxMachines machine ids.
bool valid_machines(const std::string& list);

// Checks the signature of a license file's text against `key` (an Ed25519 public key) and reads
// its fields into `out`. Pure: no file, clock or network. On failure returns false and fills
// `error` with a message for the customer.
bool read_license(const std::string& text, const uint8_t key[32], License& out, std::string& error);

// Checks a license that read_license accepted against `host`: the clock (not before the issue
// date, not before the last allowed run), the expiry, the machine and the mode. Pure. Same
// failure contract.
bool check_license(const License& license, const Host& host, Mode mode, std::string& error);

// Finds the license file (`flag_path`, else $VGPU_ENTERPRISE_LICENSE, else
// $XDG_CONFIG_HOME or ~/.config /pantheonsim-turbo/license), reads it, checks it against
// the public key compiled in and against this machine, and on success records today's date in
// the state file ($XDG_STATE_HOME or ~/.local/state /pantheonsim-turbo/license-state; a
// state file that cannot be read or written is ignored). Same failure contract. The license and
// the state file are read from the pre-rename pantheonsim-enterprise directory when the
// pantheonsim-turbo one does not exist; the state file is always written under pantheonsim-turbo.
bool check_license_file(Mode mode, const std::string& flag_path, License& out, std::string& error);

// `vgpu-enterprise --license-info`: prints the license's fields and whether turbo mode would
// run with it here. Changes nothing. Returns the exit code (0, or kLicenseExit).
int print_license_info(const std::string& flag_path);

}  // namespace enterprise
