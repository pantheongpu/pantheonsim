// A machine's GPU-to-GPU topology, read from a text file named by VGPU_TOPOLOGY (pantheonsim #787, step 2).
//
// Without the variable nothing here applies and every answer is what it was: two devices of one profile that
// names its NVLinks are NV<links>, every other pair PHB (telemetry.hpp, nvlink_pair_links). With it, the pairs the
// file lists are answered from the file by `nvidia-smi topo -m`, nvmlDeviceGetTopologyCommonAncestor,
// nvmlDeviceGetP2PStatus, cudaDeviceCanAccessPeer / cuDeviceCanAccessPeer and the P2P attributes, and the NVLink
// remote-device-type query. A pair the file does not list keeps the default.
//
// The file, one directive per line, '#' starts a comment:
//
//   fabric nvswitch                    optional: the NVLinks end at NVSwitch chips (an HGX board)
//   link <a> <b> <type> [pcie=<type>] [p2p=0]
//
//   <a> <b>    device ordinals of the machine (VGPU_DEVICE_COUNT), a != b; the pair is symmetric, listed once
//   <type>     NV<n> (n bonded NVLinks, 1..255), PIX, PXB, PHB, NODE or SYS: the names `nvidia-smi topo -m`
//              prints, with the meanings of its legend
//   pcie=      for an NV<n> pair, the PCIe path between the two devices (default PHB); it is what
//              nvmlDeviceGetTopologyCommonAncestor answers, because NVML's topology levels have no NVLink level
//   p2p=0      the pair has no peer path: cudaDeviceCanAccessPeer is 0 and the NVML peer capabilities are
//              not supported, whatever the profiles say
//
// Provenance: the format and the way each type maps to an NVML level are documented (nvidia-smi's legend and
// nvml.h's nvmlGpuTopologyLevel_t). Which layout a given machine has is the file's author's claim; a layout
// copied from a real machine's `nvidia-smi topo -m` is `measured`, one written from a data sheet is `documented`
// or `inferred`, and the file says nothing about it. Not modelled: link bandwidth and latency (functional-only).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace vgpu::topology {

enum class Kind : uint8_t { Nv, Pix, Pxb, Phb, Node, Sys };

struct Link {
  Kind kind = Kind::Phb;
  uint32_t nvlinks = 0;     // for Kind::Nv
  Kind pcie = Kind::Phb;    // for Kind::Nv: the PCIe path between the two devices
  bool no_p2p = false;      // p2p=0
};

struct Table {
  std::map<std::pair<uint32_t, uint32_t>, Link> links;   // keyed (low, high)
  bool nvswitch = false;
};

inline const char* kind_name(Kind k) {
  switch (k) {
    case Kind::Nv: return "NV";
    case Kind::Pix: return "PIX";
    case Kind::Pxb: return "PXB";
    case Kind::Phb: return "PHB";
    case Kind::Node: return "NODE";
    case Kind::Sys: return "SYS";
  }
  return "PHB";
}

namespace detail {
inline bool parse_uint(const std::string& s, uint32_t max, uint32_t* out) {
  if (s.empty() || s.size() > 9) return false;
  uint64_t v = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    v = v * 10 + static_cast<uint64_t>(c - '0');
  }
  if (v > max) return false;
  *out = static_cast<uint32_t>(v);
  return true;
}
// A PCIe-only type name.
inline bool parse_pcie(const std::string& s, Kind* out) {
  if (s == "PIX") *out = Kind::Pix;
  else if (s == "PXB") *out = Kind::Pxb;
  else if (s == "PHB") *out = Kind::Phb;
  else if (s == "NODE") *out = Kind::Node;
  else if (s == "SYS") *out = Kind::Sys;
  else return false;
  return true;
}
}  // namespace detail

// Parses the file's text into *out. Returns "" on success, else "line <n>: <what is wrong>".
inline std::string parse(const std::string& text, Table* out) {
  Table t;
  std::istringstream in(text);
  std::string line;
  int n = 0;
  auto fail = [&](const std::string& what) { return "line " + std::to_string(n) + ": " + what; };
  while (std::getline(in, line)) {
    ++n;
    if (const size_t hash = line.find('#'); hash != std::string::npos) line.resize(hash);
    std::istringstream ls(line);
    std::vector<std::string> w;
    for (std::string tok; ls >> tok;) w.push_back(tok);
    if (w.empty()) continue;
    if (w[0] == "fabric") {
      if (w.size() != 2 || (w[1] != "nvswitch" && w[1] != "none")) return fail("expected `fabric nvswitch` or `fabric none`");
      t.nvswitch = w[1] == "nvswitch";
      continue;
    }
    if (w[0] != "link") return fail("unknown directive `" + w[0] + "` (expected `fabric` or `link`)");
    if (w.size() < 4) return fail("expected `link <a> <b> <type> [pcie=<type>] [p2p=0]`");
    uint32_t a = 0, b = 0;
    if (!detail::parse_uint(w[1], 255, &a) || !detail::parse_uint(w[2], 255, &b)) return fail("device ordinals must be numbers");
    if (a == b) return fail("a device is not linked to itself");
    Link l;
    if (w[3].size() > 2 && w[3].compare(0, 2, "NV") == 0) {
      l.kind = Kind::Nv;
      if (!detail::parse_uint(w[3].substr(2), 255, &l.nvlinks) || l.nvlinks == 0)
        return fail("`" + w[3] + "`: NV<n> needs a link count of 1 to 255");
    } else if (!detail::parse_pcie(w[3], &l.kind)) {
      return fail("unknown link type `" + w[3] + "` (NV<n>, PIX, PXB, PHB, NODE, SYS)");
    }
    for (size_t i = 4; i < w.size(); ++i) {
      if (w[i].compare(0, 5, "pcie=") == 0) {
        if (l.kind != Kind::Nv) return fail("pcie= is for NV<n> links; the type is already a PCIe path");
        if (!detail::parse_pcie(w[i].substr(5), &l.pcie)) return fail("unknown PCIe path `" + w[i].substr(5) + "`");
      } else if (w[i] == "p2p=0") {
        l.no_p2p = true;
      } else {
        return fail("unknown option `" + w[i] + "`");
      }
    }
    const std::pair<uint32_t, uint32_t> key{a < b ? a : b, a < b ? b : a};
    if (!t.links.emplace(key, l).second) return fail("pair " + w[1] + " " + w[2] + " is listed twice");
  }
  *out = std::move(t);
  return "";
}

// Checks the table against the machine: every ordinal exists, and an NV<n> pair has n links on both devices
// (nvlink_counts[i] is device i's link count from its profile, 0 for none). Returns "" or what is wrong.
inline std::string validate(const Table& t, uint32_t device_count, const uint32_t* nvlink_counts) {
  for (const auto& [key, l] : t.links) {
    const std::string pair = std::to_string(key.first) + " " + std::to_string(key.second);
    if (key.second >= device_count)
      return "link " + pair + ": the machine has " + std::to_string(device_count) + " device(s)";
    if (l.kind == Kind::Nv) {
      if (nvlink_counts[key.first] < l.nvlinks || nvlink_counts[key.second] < l.nvlinks)
        return "link " + pair + ": NV" + std::to_string(l.nvlinks) + " needs that many NVLinks on both profiles (they have " +
               std::to_string(nvlink_counts[key.first]) + " and " + std::to_string(nvlink_counts[key.second]) + ")";
    }
  }
  return "";
}

// The process's table: VGPU_TOPOLOGY read once, on first use. nullptr when the variable is unset or the file is
// unusable (load_error() says which); a caller that finds an error should say so and keep the defaults.
struct Loaded {
  bool set = false;
  Table table;
  std::string error;
};
inline const Loaded& loaded() {
  static Loaded L;
  static std::once_flag once;
  std::call_once(once, [] {
    const char* path = std::getenv("VGPU_TOPOLOGY");
    if (!path || !*path) return;
    L.set = true;
    std::ifstream f(path);
    if (!f) { L.error = std::string("cannot read ") + path; return; }
    std::stringstream ss;
    ss << f.rdbuf();
    if (const std::string e = parse(ss.str(), &L.table); !e.empty()) {
      L.error = std::string(path) + ": " + e;
      L.table = Table{};
    }
  });
  return L;
}
inline const Table* active() {
  const Loaded& L = loaded();
  return L.set && L.error.empty() ? &L.table : nullptr;
}

// The file's entry for a pair, or nullptr when there is none (no file, or the pair is not listed).
inline const Link* find(uint32_t a, uint32_t b) {
  const Table* t = active();
  if (!t) return nullptr;
  const auto it = t->links.find({a < b ? a : b, a < b ? b : a});
  return it == t->links.end() ? nullptr : &it->second;
}

// Whether the file takes the peer path away from a pair (p2p=0).
inline bool blocks_peer(uint32_t a, uint32_t b) {
  const Link* l = find(a, b);
  return l && l->no_p2p;
}

// nvmlGpuTopologyLevel_t for a PCIe path type (the values of nvml.h's NVML_TOPOLOGY_*).
inline int nvml_level(Kind k) {
  switch (k) {
    case Kind::Pix: return 10;    // SINGLE
    case Kind::Pxb: return 20;    // MULTIPLE
    case Kind::Node: return 40;   // NODE
    case Kind::Sys: return 50;    // SYSTEM
    case Kind::Phb:
    case Kind::Nv: return 30;     // HOSTBRIDGE
  }
  return 30;
}
inline int nvml_level(const Link& l) { return nvml_level(l.kind == Kind::Nv ? l.pcie : l.kind); }

}  // namespace vgpu::topology
