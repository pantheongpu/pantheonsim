// sign-license: make and sign a license file for vgpu-enterprise (format: docs/license.md).
//
//   sign-license --key <private-key-file> --id <license-id> --customer <name>
//                --expires YYYY-MM-DD --machines any|<machine-id>[,<machine-id>...]
//                [--issued YYYY-MM-DD] [--modes turbo|simple,turbo] [-o <license-file>]
//   sign-license --key <private-key-file> --public     print the matching public key
//
// The private key file holds the 32-byte Ed25519 seed as 64 hex digits. The real one is kept
// off this repository; tests/keys/ has a test-only pair.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

extern "C" {
#include "monocypher-ed25519.h"
}
#include "license.hpp"

namespace {

int fail(const std::string& why) {
  std::fprintf(stderr, "sign-license: %s\n", why.c_str());
  return 2;
}

// A field value is one line of printable text (ASCII control characters are refused).
bool plain(const std::string& s) {
  if (s.empty()) return false;
  for (unsigned char c : s) if (c < 0x20 || c == 0x7f) return false;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string key_file, id, customer, expires, machines, out_file;
  std::string issued = enterprise::today_utc(), modes = "simple,turbo";
  bool print_public = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto value = [&](std::string& into) { if (i + 1 >= argc) return false; into = argv[++i]; return true; };
    if (a == "--public") print_public = true;
    else if (a == "--key" && value(key_file)) {}
    else if (a == "--id" && value(id)) {}
    else if (a == "--customer" && value(customer)) {}
    else if (a == "--issued" && value(issued)) {}
    else if (a == "--machines" && value(machines)) {}
    else if (a == "--expires" && value(expires)) {}
    else if (a == "--modes" && value(modes)) {}
    else if (a == "-o" && value(out_file)) {}
    else return fail("unknown or incomplete argument '" + a + "'");
  }
  if (key_file.empty()) return fail("--key <private-key-file> is required");

  std::ifstream kin(key_file);
  std::string hex;
  uint8_t seed[32], secret[64], pub[32];
  if (!(kin >> hex) || !enterprise::from_hex(hex, seed, sizeof seed)) return fail("the key file must hold 64 hex digits");
  crypto_ed25519_key_pair(secret, pub, seed);  // also wipes the seed
  if (print_public) { std::puts(enterprise::to_hex(pub, sizeof pub).c_str()); return 0; }

  if (!plain(id)) return fail("--id is required (the license number, one line of text)");
  if (!plain(customer)) return fail("--customer is required (one line of text)");
  if (!enterprise::valid_date(issued)) return fail("--issued must be a date, YYYY-MM-DD");
  if (!enterprise::valid_date(expires)) return fail("--expires must be a date, YYYY-MM-DD");
  if (expires < issued) return fail("--expires is before the issue date " + issued);
  // No default: a license for any machine is a decision, never an omission.
  if (!enterprise::valid_machines(machines)) {
    return fail("--machines is required: 'any', or up to " + std::to_string(enterprise::kMaxMachines) +
                " ids from `vgpu-enterprise --machine-id`, comma-separated");
  }
  std::istringstream list(modes);
  std::string item;
  while (std::getline(list, item, ',')) {
    enterprise::Mode m;
    if (!enterprise::parse_mode(item, m)) return fail("--modes takes simple and/or turbo, got '" + item + "'");
  }

  const std::string body = "version=2\nid=" + id + "\ncustomer=" + customer + "\nissued=" + issued + "\nexpires=" + expires +
                           "\nmodes=" + modes + "\nmachines=" + machines + "\n";
  uint8_t sig[64];
  crypto_ed25519_sign(sig, secret, reinterpret_cast<const uint8_t*>(body.data()), body.size());
  const std::string text = body + "signature=" + enterprise::to_hex(sig, sizeof sig) + "\n";

  if (out_file.empty()) { std::fputs(text.c_str(), stdout); return 0; }
  std::ofstream out(out_file, std::ios::binary);
  if (!(out << text)) return fail("cannot write " + out_file);
  return 0;
}
