// Framework-free unit tests for the license check (src/license.cpp).
// Licenses are signed here with the test keys (tests/keys); the date, machine id and last-seen date
// are passed in, so no file, clock or network is involved except in the check_license_file
// cases at the end, which read a path that does not exist or files in a temporary HOME.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

extern "C" {
#include "monocypher-ed25519.h"
}
#include "license.hpp"

using enterprise::Mode;

namespace {

int failures = 0;

void check(const char* name, bool ok) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
  if (!ok) failures = 1;
}

// A key pair from a seed.
struct Keys {
  uint8_t secret[64], pub[32];
  explicit Keys(const char* seed_hex) {
    uint8_t seed[32];
    enterprise::from_hex(seed_hex, seed, sizeof seed);
    crypto_ed25519_key_pair(secret, pub, seed);
  }
};

const Keys test_key("695bc7350ad4332302ce9fd5e9d46fa3aa138b85cd9eb5a61441832d5a4bf960");   // tests/keys/test-private-key.hex
const Keys other_key("9a45a448d8d8c0395ea5dde41d62c3521795620f2564afb807dfbcf156f56960");  // tests/keys/other-private-key.hex

// "body" plus a signature line made with `k`.
std::string signed_by(const Keys& k, const std::string& body) {
  uint8_t sig[64];
  crypto_ed25519_sign(sig, k.secret, reinterpret_cast<const uint8_t*>(body.data()), body.size());
  return body + "signature=" + enterprise::to_hex(sig, sizeof sig) + "\n";
}

const char kThis[] = "000102030405060708090a0b0c0d0e0f";    // the machine the checks run on
const char kOther[] = "ffeeddccbbaa99887766554433221100";   // some other machine

std::string body(const char* expires = "2030-06-30", const char* modes = "simple,turbo", const std::string& machines = "any") {
  return std::string("version=2\nid=T-1\ncustomer=Acme Corp\nissued=2026-11-01\nexpires=") + expires + "\nmodes=" + modes +
         "\nmachines=" + machines + "\n";
}

// Reads and checks a license with the test key on machine kThis; `last_seen` is the state file's date.
bool verify(const std::string& text, Mode mode, const char* today, std::string& error, const char* last_seen = "") {
  enterprise::License l;
  return enterprise::read_license(text, test_key.pub, l, error) &&
         enterprise::check_license(l, {today, kThis, last_seen, "/state/file"}, mode, error);
}

bool rejects(const std::string& text, Mode mode, const char* today, const char* message_has, const char* last_seen = "") {
  std::string error;
  return !verify(text, mode, today, error, last_seen) && error.find(message_has) != std::string::npos;
}

}  // namespace

int main() {
  std::string err;
  const std::string good = signed_by(test_key, body());
  const std::string bound = signed_by(test_key, body("2030-06-30", "simple,turbo", std::string(kOther) + "," + kThis));

  check("valid", verify(good, Mode::Turbo, "2026-11-18", err));
  check("valid_on_last_day", verify(good, Mode::Turbo, "2030-06-30", err));
  check("expired", rejects(good, Mode::Turbo, "2030-07-01", "expired on 2030-06-30"));
  check("tampered_field", rejects(std::string(good).replace(good.find("Acme"), 4, "Evil"), Mode::Turbo, "2026-11-18", "signature"));
  check("tampered_expiry", rejects(std::string(good).replace(good.find("2030"), 4, "2099"), Mode::Turbo, "2026-11-18", "signature"));
  check("tampered_signature", rejects(std::string(good).replace(good.size() - 3, 1, good[good.size() - 3] == '0' ? "1" : "0"),
                                      Mode::Turbo, "2026-11-18", "signature"));
  check("wrong_key", rejects(signed_by(other_key, body()), Mode::Turbo, "2026-11-18", "signature"));
  check("mode_not_allowed", rejects(signed_by(test_key, body("2030-06-30", "simple")), Mode::Turbo, "2026-11-18", "does not allow turbo"));
  check("simple_only_license_allows_simple", verify(signed_by(test_key, body("2030-06-30", "simple")), Mode::Simple, "2026-11-18", err));

  // Machine binding.
  check("machine_in_list", verify(bound, Mode::Turbo, "2026-11-18", err));
  check("machine_not_in_list", rejects(signed_by(test_key, body("2030-06-30", "turbo", kOther)), Mode::Turbo, "2026-11-18",
                                       (std::string("does not cover this machine: its id is ") + kThis).c_str()));
  check("tampered_machine", rejects(std::string(bound).replace(bound.find(kOther), 32, kThis), Mode::Turbo, "2026-11-18", "signature"));
  {
    enterprise::License l;
    check("machine_unknown_refused_when_bound", enterprise::read_license(bound, test_key.pub, l, err) &&
          !enterprise::check_license(l, {"2026-11-18", "", "", ""}, Mode::Turbo, err) && err.find("no machine id") != std::string::npos);
    check("machine_unknown_ok_for_any", enterprise::read_license(good, test_key.pub, l, err) &&
          enterprise::check_license(l, {"2026-11-18", "", "", ""}, Mode::Turbo, err));
  }
  std::string many;
  for (int i = 0; i < 17; ++i) many += (i ? "," : "") + std::string(kOther);
  check("valid_machines", enterprise::valid_machines("any") && enterprise::valid_machines(kThis) &&
                          enterprise::valid_machines(many.substr(0, 16 * 33 - 1)) && !enterprise::valid_machines(many) &&
                          !enterprise::valid_machines("") && !enterprise::valid_machines("abc") &&
                          !enterprise::valid_machines(std::string(kThis) + ",") && !enterprise::valid_machines("any," + std::string(kThis)));
  check("malformed_machines", rejects(signed_by(test_key, body("2030-06-30", "turbo", "this-one")), Mode::Turbo, "2026-11-18", "machines is not"));
  const std::string id = enterprise::machine_id_from("0123456789abcdef0123456789abcdef\n");
  check("machine_id_is_a_stable_hash", id.size() == 32 && id != "0123456789abcdef0123456789abcdef" && enterprise::valid_machines(id) &&
                                       id == enterprise::machine_id_from("0123456789abcdef0123456789abcdef") &&
                                       id != enterprise::machine_id_from("1123456789abcdef0123456789abcdef"));
  // Pinned: issued licenses list ids hashed with the salt "pantheonsim-enterprise machine id 1", which keeps
  // the product's old name on purpose. A different value here means every issued license stops working.
  check("machine_id_salt_unchanged", id == "7e3ecce3a8fe2f9a9c3ac66954d5a8a7");
  check("machine_id_blank_is_none", enterprise::machine_id_from("").empty() && enterprise::machine_id_from(" \n").empty() &&
                                    enterprise::machine_id_from("uninitialized\n").empty());

  // Clock guard: the issue date and the last allowed run, each with one day to spare.
  check("clock_before_issue", rejects(good, Mode::Turbo, "2026-10-30", "before the license for Acme Corp (T-1) was issued (2026-11-01)"));
  check("clock_one_day_before_issue_ok", verify(good, Mode::Turbo, "2026-10-31", err));
  check("clock_behind_last_run", rejects(good, Mode::Turbo, "2026-11-18", "last ran here on 2026-12-25", "2026-12-25"));
  check("clock_behind_last_run_names_state_file", rejects(good, Mode::Turbo, "2026-11-18", "delete /state/file", "2026-12-25"));
  check("clock_one_day_behind_last_run_ok", verify(good, Mode::Turbo, "2026-12-31", err, "2027-01-01"));
  check("clock_set_back_inside_license_period_refused", rejects(good, Mode::Turbo, "2030-06-01", "correct the clock", "2030-06-30"));
  check("clock_after_last_run_ok", verify(good, Mode::Turbo, "2026-11-18", err, "2026-11-17"));

  check("malformed_empty", rejects("", Mode::Turbo, "2026-11-18", "empty"));
  check("malformed_no_signature", rejects(body(), Mode::Turbo, "2026-11-18", "signature="));
  check("malformed_short_signature", rejects(body() + "signature=abcd\n", Mode::Turbo, "2026-11-18", "signature="));
  check("malformed_no_expires", rejects(signed_by(test_key, "version=2\nid=1\ncustomer=A\nissued=2026-01-01\nmodes=turbo\nmachines=any\n"), Mode::Turbo, "2026-11-18", "no expires"));
  check("malformed_no_machines", rejects(signed_by(test_key, "version=2\nid=1\ncustomer=A\nissued=2026-01-01\nexpires=2030-01-01\nmodes=turbo\n"), Mode::Turbo, "2026-11-18", "no machines"));
  check("malformed_bad_date", rejects(signed_by(test_key, body("2030-13-01")), Mode::Turbo, "2026-11-18", "YYYY-MM-DD"));
  check("malformed_duplicate_field", rejects(signed_by(test_key, body() + "customer=Other\n"), Mode::Turbo, "2026-11-18", "twice"));
  check("malformed_line", rejects(signed_by(test_key, body() + "junk\n"), Mode::Turbo, "2026-11-18", "malformed line"));
  check("version_1_refused", rejects(signed_by(test_key, "version=1\ncustomer=A\nexpires=2030-01-01\nmodes=turbo\n"), Mode::Turbo, "2026-11-18", "version 1; this build reads version 2"));
  check("unknown_version", rejects(signed_by(test_key, "version=3\n" + body().substr(10)), Mode::Turbo, "2026-11-18", "version 3"));
  check("crlf_line_endings_in_signed_text_ok", verify(signed_by(test_key, "version=2\r\nid=1\r\ncustomer=A\r\nissued=2026-01-01\r\nexpires=2030-01-01\r\nmodes=turbo\r\nmachines=any\r\n"), Mode::Turbo, "2026-11-18", err));

  // What is signed: every byte before the signature line. Nothing can be added, moved, repeated or
  // appended without the issuer's key; what is not signed changes no field.
  const size_t sig_at = good.rfind("signature=");
  const std::string sig_line = good.substr(sig_at);
  const size_t id_at = good.find("id=T-1\n"), cust_at = good.find("customer=");
  const std::string swapped = good.substr(0, id_at) + good.substr(cust_at, good.find("issued=") - cust_at) + "id=T-1\n" + good.substr(good.find("issued="));
  check("unsigned_field_added", rejects(good.substr(0, sig_at) + "note=x\n" + sig_line, Mode::Turbo, "2026-11-18", "signature"));
  check("unsigned_field_repeated", rejects(good.substr(0, sig_at) + "machines=any\n" + sig_line, Mode::Turbo, "2026-11-18", "signature"));
  check("fields_reordered", rejects(swapped, Mode::Turbo, "2026-11-18", "signature"));
  check("version_line_removed", rejects(good.substr(10), Mode::Turbo, "2026-11-18", "signature"));
  check("data_after_signature", rejects(good + "expires=2099-12-31\n", Mode::Turbo, "2026-11-18", "signature="));
  check("field_before_signed_text", rejects("expires=2099-12-31\n" + good, Mode::Turbo, "2026-11-18", "signature"));
  check("second_signature_line", rejects(good + sig_line, Mode::Turbo, "2026-11-18", "signature"));
  check("zero_signature", rejects(body() + "signature=" + std::string(128, '0') + "\n", Mode::Turbo, "2026-11-18", "signature"));
  check("non_hex_signature", rejects(body() + "signature=" + std::string(128, 'g') + "\n", Mode::Turbo, "2026-11-18", "signature="));
  check("long_signature", rejects(good.substr(0, good.size() - 1) + "00\n", Mode::Turbo, "2026-11-18", "signature="));
  check("no_final_newline_ok", verify(good.substr(0, good.size() - 1), Mode::Turbo, "2026-11-18", err));
  check("blank_lines_after_signature_ok", verify(good + "\r\n\n", Mode::Turbo, "2026-11-18", err));

  // Every truncation and every one-bit change of a good file: refused, or (a newline cut off after
  // the signature, a hex digit of the signature in the other case) read to exactly the same fields.
  {
    enterprise::License ref, l;
    bool ok = enterprise::read_license(bound, test_key.pub, ref, err);
    const size_t bound_sig = bound.rfind("signature=");
    for (size_t i = 0; i < bound.size() && ok; ++i) {
      std::string mutants[4] = {bound.substr(0, i), bound, bound, bound};
      const char bits[] = {0x01, 0x20, char(0x80)};
      for (int b = 0; b < 3; ++b) mutants[b + 1][i] ^= bits[b];
      for (const std::string& m : mutants) {
        if (!enterprise::read_license(m, test_key.pub, l, err)) continue;
        ok = ok && i >= bound_sig && l.id == ref.id && l.customer == ref.customer && l.issued == ref.issued &&
             l.expires == ref.expires && l.modes == ref.modes && l.machines == ref.machines;
      }
    }
    check("no_mutation_changes_a_field", ok);
  }

  // Malformed input, unsigned and signed (a signed one gets past the signature to the field parser).
  // The sanitizer run (tests/sanitize.sh) is what makes "no crash" mean something here.
  {
    enterprise::License l;
    const std::string nul(1, '\0');
    const std::string unsigned_texts[] = {
        "\n", "\r\n\r\n", nul, nul + "\n" + nul, "signature=", "signature=\n", "=\n", "signature", std::string(70000, 'A'),
        std::string(70000, '\n'), "signature=" + std::string(127, 'a'), "signature=" + std::string(128, 'a') + nul,
        "signature=" + std::string(64, '\xff') + std::string(64, 'a'), body() + nul + sig_line, body() + "signature= " + sig_line.substr(10)};
    bool ok = true;
    for (const std::string& t : unsigned_texts) ok = ok && !enterprise::read_license(t, test_key.pub, l, err);
    check("malformed_unsigned_corpus_refused", ok);

    const std::string signed_bodies[] = {
        "", "\n\n", "=\n", "=2\n" + body(), "version\n", "version=2", "version=2\n" + std::string(60000, 'A') + "\n",
        nul + body(), body() + nul, "version=2\nid=" + nul + "\n" + body().substr(body().find("customer=")), body() + "\rversion=2\n",
        " version=2\n" + body().substr(10), "version= 2\n" + body().substr(10), "version=02\n" + body().substr(10),
        "version=2\n", body() + "version=2\n", body() + "machines=any\n", body("2030-06-31"), body(" 030-06-30"), body("2030- 6-30"),
        body("+030-06-30"), body("2030-06-30 "), body("2030-06-30", "turbo", "any "), body("2030-06-30", "turbo", std::string(kThis) + ",,"),
        body("2030-06-30", "turbo", std::string(kThis).substr(1)), body("2030-06-30", "turbo", "ANY")};
    ok = true;
    for (const std::string& b : signed_bodies) ok = ok && !enterprise::read_license(signed_by(test_key, b), test_key.pub, l, err);
    check("malformed_signed_corpus_refused", ok);
    // Odd but well formed: a 60,000 character value, an unknown field, a '#' line, '=' in a value.
    check("odd_signed_text_ok", verify(signed_by(test_key, "# note\nseats=5\n" + body() + "note=a=b\nlong=" + std::string(60000, 'x') + "\n"), Mode::Turbo, "2026-11-18", err));
  }

  // RFC 8032 section 7.1, test 1 (empty message): the vendored code is standard Ed25519.
  const Keys rfc("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
  uint8_t rfc_sig[64];
  crypto_ed25519_sign(rfc_sig, rfc.secret, reinterpret_cast<const uint8_t*>(""), 0);
  check("rfc8032_vector",
        enterprise::to_hex(rfc.pub, 32) == "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a" &&
        enterprise::to_hex(rfc_sig, 64) == "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b");

  check("valid_date", enterprise::valid_date("2028-02-29") && !enterprise::valid_date("2027-02-29") && !enterprise::valid_date("2027-1-01") &&
                      !enterprise::valid_date("2027-01-01x"));
  // One spelling only: dates are compared as text, so a sign or a space in place of a digit is not a date.
  check("valid_date_one_spelling", !enterprise::valid_date(" 027-01-01") && !enterprise::valid_date("+027-01-01") && !enterprise::valid_date("-027-01-01") &&
                                   !enterprise::valid_date("2027- 1-01") && !enterprise::valid_date("2027-+1-01") && !enterprise::valid_date("2027-01- 1") &&
                                   !enterprise::valid_date("2027/01/01") && !enterprise::valid_date(std::string("2027-01-1\0", 10)) &&
                                   !enterprise::valid_date("2027-00-01") && !enterprise::valid_date("2027-01-00") && !enterprise::valid_date("2027-04-31") &&
                                   !enterprise::valid_date("2100-02-29") && enterprise::valid_date("2000-02-29") && enterprise::valid_date("2027-12-31"));
  // The one-day allowance counts calendar days: across a leap day, a month end and a year end.
  check("clock_grace_counts_days", verify(good, Mode::Turbo, "2027-02-28", err, "2027-03-01") && rejects(good, Mode::Turbo, "2028-02-28", "correct the clock", "2028-03-01") &&
                                   verify(good, Mode::Turbo, "2028-02-29", err, "2028-03-01") && rejects(good, Mode::Turbo, "2027-12-30", "correct the clock", "2028-01-01"));
  check("no_grace_after_expiry", rejects(good, Mode::Turbo, "2030-07-01", "expired") && rejects(good, Mode::Turbo, "2031-01-01", "expired"));
  // A date that is not one never reaches the arithmetic: no usable clock refuses, a bad last-run date is ignored.
  check("unusable_clock_refused", rejects(good, Mode::Turbo, "", "no usable date") && rejects(good, Mode::Turbo, "10000-01-01", "no usable date") &&
                                  rejects(good, Mode::Turbo, "2026-11-", "no usable date"));
  check("bad_last_run_date_ignored", verify(good, Mode::Turbo, "2026-11-18", err, "2099-13-45") && verify(good, Mode::Turbo, "2026-11-18", err, "soon"));
  check("today_is_a_date", enterprise::valid_date(enterprise::today_utc()));

  // Missing file: a named path that does not exist, and the default location with nothing there.
  ::unsetenv("VGPU_ENTERPRISE_LICENSE");
  ::unsetenv("XDG_CONFIG_HOME");
  enterprise::License none;
  check("missing_named_file", !enterprise::check_license_file(Mode::Turbo, "/nonexistent/license", none, err) &&
                              err.find("cannot read /nonexistent/license") != std::string::npos);
  ::setenv("HOME", "/nonexistent-home", 1);
  check("missing_default_file", !enterprise::check_license_file(Mode::Turbo, "", none, err) &&
                                err.find("none was found at /nonexistent-home/.config/pantheonsim-turbo/license") != std::string::npos);

  // The default license is read from the pre-rename directory (pantheonsim-enterprise) only when the
  // pantheonsim-turbo one does not exist. The files are not licenses, so the error names the file read.
  char home[] = "/tmp/license-test-XXXXXX";
  if (::mkdtemp(home)) {
    const std::string h = home, old_dir = h + "/.config/pantheonsim-enterprise", new_dir = h + "/.config/pantheonsim-turbo";
    ::mkdir((h + "/.config").c_str(), 0700);
    ::mkdir(old_dir.c_str(), 0700);
    if (FILE* f = std::fopen((old_dir + "/license").c_str(), "w")) { std::fputs("customer=nobody\n", f); std::fclose(f); }
    ::setenv("HOME", home, 1);
    check("old_license_dir_read", !enterprise::check_license_file(Mode::Turbo, "", none, err) &&
                                  err.find("[" + old_dir + "/license]") != std::string::npos);
    ::mkdir(new_dir.c_str(), 0700);
    if (FILE* f = std::fopen((new_dir + "/license").c_str(), "w")) { std::fputs("customer=nobody\n", f); std::fclose(f); }
    check("new_license_dir_first", !enterprise::check_license_file(Mode::Turbo, "", none, err) &&
                                   err.find("[" + new_dir + "/license]") != std::string::npos);
    ::unlink((new_dir + "/license").c_str());
    ::unlink((old_dir + "/license").c_str());
    ::rmdir(new_dir.c_str());
    ::rmdir(old_dir.c_str());
    ::rmdir((h + "/.config").c_str());
    ::rmdir(home);
  } else {
    check("license_dir_fallback (no temporary directory)", false);
  }
  return failures;
}
