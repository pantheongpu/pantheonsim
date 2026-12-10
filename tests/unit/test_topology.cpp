// The VGPU_TOPOLOGY file format (include/vgpu/topology.hpp, pantheonsim #787 step 2): what parses, what is refused
// and with which line, the check against a machine's profiles, and the NVML level of each type.
#include "vgpu/topology.hpp"

#include <string>

#include "vtest.hpp"

using namespace vgpu;

namespace {
topology::Table parse_ok(const std::string& text) {
  topology::Table t;
  const std::string err = topology::parse(text, &t);
  VCHECK_EQ(err, std::string());
  return t;
}
std::string parse_err(const std::string& text) {
  topology::Table t;
  return topology::parse(text, &t);
}
}  // namespace

VTEST(a_file_of_every_type_parses) {
  const auto t = parse_ok(
      "# a comment\n"
      "fabric nvswitch\n"
      "link 0 1 NV12 pcie=PIX   # trailing comment\n"
      "link 2 0 SYS p2p=0\n"
      "\n"
      "link 1 2 PXB\n"
      "link 1 3 NODE\n"
      "link 2 3 PHB\n"
      "link 0 3 PIX\n");
  VCHECK(t.nvswitch);
  VCHECK_EQ(t.links.size(), 6u);
  const auto& nv = t.links.at({0, 1});
  VCHECK(nv.kind == topology::Kind::Nv);
  VCHECK_EQ(nv.nvlinks, 12u);
  VCHECK(nv.pcie == topology::Kind::Pix);
  VCHECK(!nv.no_p2p);
  const auto& sys = t.links.at({0, 2});   // listed as "2 0": keyed low, high
  VCHECK(sys.kind == topology::Kind::Sys);
  VCHECK(sys.no_p2p);
  VCHECK(t.links.at({1, 3}).kind == topology::Kind::Node);
}

VTEST(an_empty_file_is_an_empty_table_and_fabric_none_clears_the_switch) {
  VCHECK(parse_ok("").links.empty());
  VCHECK(!parse_ok("fabric none\n").nvswitch);
}

VTEST(mistakes_are_refused_with_their_line) {
  VCHECK_EQ(parse_err("link 0 1 FAST\n"), std::string("line 1: unknown link type `FAST` (NV<n>, PIX, PXB, PHB, NODE, SYS)"));
  VCHECK_EQ(parse_err("\n\nbandwidth 0 1 3\n"), std::string("line 3: unknown directive `bandwidth` (expected `fabric` or `link`)"));
  VCHECK(!parse_err("link 0 0 PIX\n").empty());                  // itself
  VCHECK(!parse_err("link 0 1 PIX\nlink 1 0 SYS\n").empty());    // twice, either way round
  VCHECK(!parse_err("link 0 1 NV0\n").empty());                  // no links
  VCHECK(!parse_err("link 0 1 NV\n").empty());
  VCHECK(!parse_err("link 0 1 NV256\n").empty());
  VCHECK(!parse_err("link 0 1 NV2x\n").empty());
  VCHECK(!parse_err("link 0 1 PIX pcie=SYS\n").empty());         // pcie= is for NV pairs
  VCHECK(!parse_err("link 0 1 NV2 pcie=NV2\n").empty());
  VCHECK(!parse_err("link 0 1 PIX p2p=1\n").empty());            // only p2p=0 exists
  VCHECK(!parse_err("link 0 1 PIX fast\n").empty());
  VCHECK(!parse_err("link a 1 PIX\n").empty());
  VCHECK(!parse_err("link 0 1\n").empty());
  VCHECK(!parse_err("fabric ring\n").empty());
}

VTEST(validate_checks_ordinals_and_link_counts_against_the_machine) {
  const uint32_t a100[4] = {12, 12, 12, 12};
  const uint32_t t4[4] = {0, 0, 0, 0};
  VCHECK_EQ(topology::validate(parse_ok("link 0 1 NV12\nlink 2 3 PIX\n"), 4, a100), std::string());
  VCHECK(!topology::validate(parse_ok("link 0 1 NV13\n"), 4, a100).empty());     // more links than the profile has
  VCHECK(!topology::validate(parse_ok("link 0 1 NV2\n"), 4, t4).empty());        // a profile with none
  VCHECK(!topology::validate(parse_ok("link 0 4 PIX\n"), 4, a100).empty());      // no device 4
  VCHECK_EQ(topology::validate(parse_ok("link 0 1 PIX\n"), 4, t4), std::string());
}

VTEST(each_type_maps_to_its_nvml_level) {
  using topology::Kind;
  VCHECK_EQ(topology::nvml_level(Kind::Pix), 10);
  VCHECK_EQ(topology::nvml_level(Kind::Pxb), 20);
  VCHECK_EQ(topology::nvml_level(Kind::Phb), 30);
  VCHECK_EQ(topology::nvml_level(Kind::Node), 40);
  VCHECK_EQ(topology::nvml_level(Kind::Sys), 50);
  // NVML has no NVLink level: an NVLink pair answers its PCIe path, the host bridge unless pcie= says otherwise.
  VCHECK_EQ(topology::nvml_level(parse_ok("link 0 1 NV4\n").links.at({0, 1})), 30);
  VCHECK_EQ(topology::nvml_level(parse_ok("link 0 1 NV4 pcie=NODE\n").links.at({0, 1})), 40);
}

VTEST_MAIN
