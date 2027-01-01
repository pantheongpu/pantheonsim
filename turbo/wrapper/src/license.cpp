#include "license.hpp"

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <map>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

extern "C" {
#include "monocypher-ed25519.h"
#include "monocypher.h"
}

// The Ed25519 public key licenses are checked against, as 64 hex digits. CMake sets it
// (VGPU_LICENSE_PUBLIC_KEY; the default is the test key, which only a test build may use).
#ifndef VGPU_LICENSE_PUBKEY_HEX
#error "VGPU_LICENSE_PUBKEY_HEX must be defined (see CMakeLists.txt)"
#endif

namespace enterprise {
namespace {

constexpr size_t kMaxLicenseBytes = 64 * 1024;
const char kSignatureKey[] = "signature=";

// One "key=value" line per field; a field is split at the first '='. Called on signed text only.
bool parse_fields(const std::string& body, std::map<std::string, std::string>& fields, std::string& error) {
  std::istringstream in(body);
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    // The signing tool writes printable text only. A NUL or an escape in a name would be shown cut short or acted on by a terminal.
    for (unsigned char c : line) if (c < 0x20 || c == 0x7f) { error = "a line has a control character"; return false; }
    size_t eq = line.find('=');
    if (eq == std::string::npos || eq == 0) { error = "malformed line '" + line + "'"; return false; }
    if (!fields.emplace(line.substr(0, eq), line.substr(eq + 1)).second) {
      error = "field '" + line.substr(0, eq) + "' appears twice";
      return false;
    }
  }
  return true;
}

// True when `name` is one of the comma-separated items of `list`.
bool in_list(const std::string& list, const std::string& name) {
  std::istringstream in(list);
  std::string item;
  while (std::getline(in, item, ',')) if (item == name) return true;
  return false;
}

// The numbers of a date written exactly as four digits, '-', two digits, '-', two digits. No
// sign, space or other form is taken: dates are also compared as text, which needs one spelling.
bool split_date(const std::string& date, int& y, int& m, int& d) {
  if (date.size() != 10 || date[4] != '-' || date[7] != '-') return false;
  int v[10] = {};
  for (size_t i = 0; i < 10; ++i) {
    if (i == 4 || i == 7) continue;
    if (date[i] < '0' || date[i] > '9') return false;
    v[i] = date[i] - '0';
  }
  y = v[0] * 1000 + v[1] * 100 + v[2] * 10 + v[3];
  m = v[5] * 10 + v[6];
  d = v[8] * 10 + v[9];
  return true;
}

// Days since 1970-01-01 for a valid YYYY-MM-DD date (proleptic Gregorian calendar).
long day_number(const std::string& date) {
  int y = 1970, m = 1, d = 1;
  split_date(date, y, m, d);
  y -= m <= 2;
  const long era = y / 400;
  const int yoe = y - static_cast<int>(era) * 400;
  const int doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
  return era * 146097 + yoe * 365L + yoe / 4 - yoe / 100 + doy - 719468;
}

// True when the clock (`today`) is more than a day behind `reference`. The spare day covers a
// clock that is a little off, or stepped back by time synchronisation, around midnight UTC.
bool clock_behind(const std::string& today, const std::string& reference) {
  return day_number(today) + 1 < day_number(reference);
}

std::string trimmed(const std::string& s) {
  const char* space = " \t\r\n";
  size_t a = s.find_first_not_of(space), b = s.find_last_not_of(space);
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// mkdir -p, mode 0700 for what it creates.
bool make_dirs(const std::string& path) {
  for (size_t i = 1; i <= path.size(); ++i) {
    if (i != path.size() && path[i] != '/') continue;
    if (::mkdir(path.substr(0, i).c_str(), 0700) != 0 && errno != EEXIST) return false;
  }
  return true;
}

// The value of a directory variable; null unless it is an absolute path (the XDG rule: a
// relative one is ignored, so nothing is read from or written under the current directory).
const char* dir_from_env(const char* name) {
  const char* value = std::getenv(name);
  return value && *value == '/' ? value : nullptr;
}

// The directory the state file is written to; empty when there is no place for it.
std::string state_dir() {
  if (const char* xdg = dir_from_env("XDG_STATE_HOME")) return std::string(xdg) + "/pantheonsim-turbo";
  if (const char* home = dir_from_env("HOME")) return std::string(home) + "/.local/state/pantheonsim-turbo";
  return "";
}

// Before the product was renamed PantheonSim Turbo its directory was pantheonsim-enterprise: an
// install from then keeps its license and state there. Those are read from the old directory when
// the new one has none; everything is written under the new name.
std::string old_state_dir() {
  if (const char* xdg = dir_from_env("XDG_STATE_HOME")) return std::string(xdg) + "/pantheonsim-enterprise";
  if (const char* home = dir_from_env("HOME")) return std::string(home) + "/.local/state/pantheonsim-enterprise";
  return "";
}

// `now`, unless it does not exist and `old` does (lstat: a link counts as existing, whatever it points at).
std::string new_or_old(const std::string& now, const std::string& old) {
  struct stat st;
  if (::lstat(now.c_str(), &st) == 0 || ::lstat(old.c_str(), &st) != 0) return now;
  return old;
}

const char kStateName[] = "license-state";
const char kLastSeenKey[] = "last-seen=";

// Reads at most `max` bytes of `path` into `out`. `flags` are added to the open; `regular_only`
// refuses anything but a regular file (a FIFO or device would block, or never end). False, with
// errno set, when the file cannot be opened or read.
bool read_head(const std::string& path, size_t max, int flags, bool regular_only, std::string& out) {
  out.clear();
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | flags);
  if (fd < 0) return false;
  struct stat st;
  bool ok = true;
  if (regular_only && (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))) { ok = false; errno = EINVAL; }
  char buf[4096];
  while (ok && out.size() < max) {
    const size_t want = max - out.size() < sizeof buf ? max - out.size() : sizeof buf;
    const ssize_t n = ::read(fd, buf, want);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) ok = false;
    if (n <= 0) break;
    out.append(buf, static_cast<size_t>(n));
  }
  const int saved = errno;
  ::close(fd);
  errno = saved;
  return ok;
}

// The date in the state file `path`; empty when the file is missing, unreadable or not ours.
// Only a regular file is read (never through a link), and only its first bytes.
std::string read_last_seen(const std::string& path) {
  std::string line;
  if (!read_head(path, 64, O_NOFOLLOW | O_NONBLOCK, true, line)) return "";
  line = line.substr(0, line.find('\n'));
  if (line.compare(0, sizeof kLastSeenKey - 1, kLastSeenKey) != 0) return "";
  line = trimmed(line.substr(sizeof kLastSeenKey - 1));
  return valid_date(line) ? line : "";
}

// Records `today` in the state file of `dir`, through a rename so a reader never sees half a file.
// Every failure is ignored: a host with no writable state directory only loses the clock guard.
// The directory must be a real directory of this user, and the temporary file is made new and
// never opened through a link: a run as root with another user's HOME, or a state directory
// someone else can write to, must not be steered into writing over another file.
void write_last_seen(const std::string& dir, const std::string& today) {
  if (!make_dirs(dir)) return;
  const int d = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (d < 0) return;
  struct stat st;
  if (::fstat(d, &st) == 0 && st.st_uid == ::geteuid()) {
    const std::string tmp = std::string(kStateName) + "." + std::to_string(::getpid());
    const std::string text = kLastSeenKey + today + "\n";
    ::unlinkat(d, tmp.c_str(), 0);   // left by a run that died, or planted: removed, never opened
    const int fd = ::openat(d, tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd >= 0) {
      bool ok = ::write(fd, text.data(), text.size()) == static_cast<ssize_t>(text.size());
      ok = ::close(fd) == 0 && ok;
      if (!ok || ::renameat(d, tmp.c_str(), d, kStateName) != 0) ::unlinkat(d, tmp.c_str(), 0);
    }
  }
  ::close(d);
}

// What is known about this machine now.
Host this_host() {
  Host h;
  h.today = today_utc();
  h.machine = machine_id();
  // Read from the new directory, or from the old one when only that has the file; written to the new one.
  const std::string dir = state_dir();
  if (!dir.empty()) {
    h.state_file = new_or_old(dir + "/" + kStateName, old_state_dir() + "/" + kStateName);
    h.last_seen = read_last_seen(h.state_file);
  }
  return h;
}

// Never reads more than one byte past the size limit, whatever the path names.
bool read_file(const std::string& path, std::string& text, std::string& error) {
  if (!read_head(path, kMaxLicenseBytes + 1, 0, false, text)) { error = "cannot read " + path + ": " + std::strerror(errno); return false; }
  if (text.size() > kMaxLicenseBytes) { error = path + " is too large to be a license"; return false; }
  return true;
}

// The license file to read: the flag, else the environment, else the per-user default.
// `explicit_path` says the customer named it, so a missing file is an error about that name.
std::string license_path(const std::string& flag, bool& explicit_path) {
  explicit_path = true;
  if (!flag.empty()) return flag;
  const char* env = std::getenv("VGPU_ENTERPRISE_LICENSE");
  if (env && *env) return env;
  explicit_path = false;
  // The pre-rename directory is read when the new one has no license (old_state_dir has why).
  if (const char* xdg = dir_from_env("XDG_CONFIG_HOME")) {
    return new_or_old(std::string(xdg) + "/pantheonsim-turbo/license", std::string(xdg) + "/pantheonsim-enterprise/license");
  }
  if (const char* home = dir_from_env("HOME")) {
    return new_or_old(std::string(home) + "/.config/pantheonsim-turbo/license", std::string(home) + "/.config/pantheonsim-enterprise/license");
  }
  return "";
}

}  // namespace

bool from_hex(const std::string& hex, uint8_t* out, size_t n) {
  if (hex.size() != 2 * n) return false;
  for (size_t i = 0; i < n; ++i) {
    unsigned v = 0;
    for (int j = 0; j < 2; ++j) {
      char c = hex[2 * i + j];
      if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
      v = v * 16 + (std::isdigit(static_cast<unsigned char>(c)) ? c - '0' : (std::tolower(c) - 'a' + 10));
    }
    out[i] = static_cast<uint8_t>(v);
  }
  return true;
}

std::string to_hex(const uint8_t* bytes, size_t n) {
  std::string hex;
  char two[3];
  for (size_t i = 0; i < n; ++i) { std::snprintf(two, sizeof two, "%02x", bytes[i]); hex += two; }
  return hex;
}

bool valid_date(const std::string& d) {
  int y, m, day;
  if (!split_date(d, y, m, day)) return false;
  static const int days[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
  return m >= 1 && m <= 12 && day >= 1 && day <= days[m - 1] + (m == 2 && leap);
}

std::string today_utc() {
  std::time_t now = std::time(nullptr);
  std::tm tm{};
  gmtime_r(&now, &tm);
  char buf[16];
  std::strftime(buf, sizeof buf, "%Y-%m-%d", &tm);
  return buf;
}

std::string machine_id_from(const std::string& raw) {
  const std::string id = trimmed(raw);
  if (id.empty() || id == "uninitialized") return "";   // systemd writes that word during first boot
  // The salt keeps the product's old name on purpose: every issued license lists machine ids
  // hashed with it, so changing it would invalidate them all. Never rename it.
  const std::string salted = "pantheonsim-enterprise machine id 1\n" + id;
  uint8_t hash[16];
  crypto_blake2b(hash, sizeof hash, reinterpret_cast<const uint8_t*>(salted.data()), salted.size());
  return to_hex(hash, sizeof hash);
}

std::string machine_id() {
  // The first line, and no more than 4096 bytes of it: a real machine id is 33 bytes.
  for (const char* path : {"/etc/machine-id", "/var/lib/dbus/machine-id"}) {
    std::string raw;
    if (!read_head(path, 4096, O_NONBLOCK, true, raw)) continue;
    raw = raw.substr(0, raw.find('\n'));
    if (!machine_id_from(raw).empty()) return machine_id_from(raw);
  }
  return "";
}

bool valid_machines(const std::string& list) {
  if (list == "any") return true;
  if (list.empty() || list.back() == ',') return false;
  std::istringstream in(list);
  std::string item;
  size_t n = 0;
  uint8_t id[16];
  while (std::getline(in, item, ',')) {
    if (!from_hex(item, id, sizeof id) || to_hex(id, sizeof id) != item || ++n > kMaxMachines) return false;
  }
  return true;
}

// File layout (docs/license.md): "key=value" lines, the last one "signature=<128 hex digits>".
// The signature covers every byte before that last line.
bool read_license(const std::string& text, const uint8_t key[32], License& out, std::string& error) {
  size_t end = text.find_last_not_of("\r\n");
  if (end == std::string::npos) { error = "the license file is empty"; return false; }
  size_t start = text.rfind('\n', end);
  start = start == std::string::npos ? 0 : start + 1;
  std::string last = text.substr(start, end + 1 - start);
  uint8_t sig[64];
  if (last.compare(0, sizeof kSignatureKey - 1, kSignatureKey) != 0 ||
      !from_hex(last.substr(sizeof kSignatureKey - 1), sig, sizeof sig)) {
    error = "the license file does not end in a signature= line";
    return false;
  }

  const std::string body = text.substr(0, start);
  if (crypto_ed25519_check(sig, key, reinterpret_cast<const uint8_t*>(body.data()), body.size()) != 0) {
    error = "the license signature is not valid (file edited, or signed by another issuer)";
    return false;
  }

  std::map<std::string, std::string> f;
  std::string why;
  if (!parse_fields(body, f, why)) { error = "the license is malformed: " + why; return false; }
  if (f.count("version") && f["version"] != "2") {
    error = "the license has version " + f["version"] + "; this build reads version 2";
    if (f["version"] == "1") error += " (version 1 names no machine and no issue date: ask the issuer for a new file)";
    return false;
  }
  for (const char* required : {"version", "id", "customer", "issued", "expires", "modes", "machines"}) {
    if (!f.count(required)) { error = std::string("the license is malformed: no ") + required + " field"; return false; }
  }
  for (const char* date : {"issued", "expires"}) {
    if (!valid_date(f[date])) { error = std::string("the license is malformed: ") + date + " is not YYYY-MM-DD"; return false; }
  }
  if (!valid_machines(f["machines"])) {
    error = "the license is malformed: machines is not 'any' or a list of up to " + std::to_string(kMaxMachines) + " machine ids";
    return false;
  }
  out = {f["id"], f["customer"], f["issued"], f["expires"], f["modes"], f["machines"]};
  return true;
}

bool check_license(const License& l, const Host& host, Mode mode, std::string& error) {
  const std::string who = "the license for " + l.customer + " (" + l.id + ")";

  // The clock first: a clock set back would make every date check below pass.
  if (!valid_date(host.today)) { error = "the system clock gives no usable date (" + host.today + "): correct the clock"; return false; }
  if (clock_behind(host.today, l.issued)) {
    error = "the system clock says " + host.today + ", before " + who + " was issued (" + l.issued + "): correct the clock";
    return false;
  }
  if (valid_date(host.last_seen) && clock_behind(host.today, host.last_seen)) {
    error = "the system clock says " + host.today + ", but turbo mode last ran here on " + host.last_seen +
            ": correct the clock (if it is right now, delete " + host.state_file + ")";
    return false;
  }
  // YYYY-MM-DD compares correctly as text. A license is good through the whole day it names (UTC).
  if (host.today > l.expires) { error = who + " expired on " + l.expires; return false; }

  if (l.machines != "any" && !in_list(l.machines, host.machine)) {
    error = who + " does not cover this machine: ";
    error += host.machine.empty()
        ? "it has no machine id (/etc/machine-id is missing or empty; in a container, mount the host's file read-only)"
        : "its id is " + host.machine + " (send that to the issuer)";
    return false;
  }
  if (!in_list(l.modes, mode_name(mode))) {
    error = who + " does not allow " + mode_name(mode) + " mode (allowed: " + l.modes + ")";
    return false;
  }
  return true;
}

namespace {

// Finds and reads the license file and checks its signature; `path` is the file used.
bool load_license(Mode mode, const std::string& flag_path, License& out, std::string& path, std::string& error) {
  bool explicit_path;
  path = license_path(flag_path, explicit_path);
  std::string text;
  if (path.empty()) { error = "no license: set --license, VGPU_ENTERPRISE_LICENSE or HOME"; return false; }
  if (!explicit_path && access(path.c_str(), R_OK) != 0) {
    error = std::string(mode_name(mode)) + " mode needs a license, and none was found at " + path +
            " (use --license <file> or VGPU_ENTERPRISE_LICENSE)";
    return false;
  }
  if (!read_file(path, text, error)) return false;

  uint8_t key[32];
  if (!from_hex(VGPU_LICENSE_PUBKEY_HEX, key, sizeof key)) { error = "this build has a bad license public key"; return false; }
  if (!read_license(text, key, out, error)) { error += " [" + path + "]"; return false; }
  return true;
}

}  // namespace

bool check_license_file(Mode mode, const std::string& flag_path, License& out, std::string& error) {
  std::string path;
  if (!load_license(mode, flag_path, out, path, error)) return false;
  const Host host = this_host();
  if (!check_license(out, host, mode, error)) { error += " [" + path + "]"; return false; }
  // Day granularity: at most one write a day, and none when the clock has not moved forward.
  if (!host.state_file.empty() && host.today > host.last_seen) write_last_seen(state_dir(), host.today);
  return true;
}

int print_license_info(const std::string& flag_path) {
  License l;
  std::string path, error;
  if (!load_license(Mode::Turbo, flag_path, l, path, error)) {
    std::fprintf(stderr, "vgpu-enterprise: %s\n", error.c_str());
    return kLicenseExit;
  }
  const Host host = this_host();
  const bool ok = check_license(l, host, Mode::Turbo, error);
  std::printf("file:         %s\nid:           %s\ncustomer:     %s\nissued:       %s\nexpires:      %s\nmodes:        %s\n"
              "machines:     %s\nthis machine: %s\nturbo mode:   %s\n",
              path.c_str(), l.id.c_str(), l.customer.c_str(), l.issued.c_str(), l.expires.c_str(), l.modes.c_str(),
              l.machines.c_str(), host.machine.empty() ? "(no machine id)" : host.machine.c_str(),
              ok ? "allowed" : ("refused: " + error).c_str());
  return ok ? 0 : kLicenseExit;
}

}  // namespace enterprise
