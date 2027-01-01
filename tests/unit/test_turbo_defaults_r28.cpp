// Round 28 fold (patch 0090, docs/fold-r28.md section 8): the switches that are on when they are not set. r28_env gives a set value as it is,
// "1" for an unset switch of the list, nothing for any other unset name, and with VGPU_HOST_GPU_DEFAULTS=0 (or "off") nothing for every unset
// name. The paths are tested with the stand-in driver (nvidia/tests/e2e/run_host_gpu_stub.sh, step 90).
#include <cstring>
#include <map>
#include <string>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vtest.hpp"

using vgpu::hostgpu::r28_default_on;
using vgpu::hostgpu::r28_env_with;

namespace {
std::map<std::string, std::string> g_env;
const char* fake_get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
bool is(const char* v, const char* want) { return v && want ? std::strcmp(v, want) == 0 : v == want; }
}  // namespace

VTEST(the_list_is_the_recommended_one) {
  for (const char* n : {"VGPU_HOST_GPU_LAUNCHQ", "VGPU_HOST_GPU_PASSTHRU", "VGPU_HOST_GPU_LOAD", "VGPU_HOST_GPU_COLD", "VGPU_HOST_GPU_FUSION",
                        "VGPU_HOST_GPU_PARSE_ONCE", "VGPU_HOST_GPU_PARSE1", "VGPU_HOST_GPU_GRAPHSHAPE", "VGPU_HOST_GPU_LIBS2", "VGPU_HOST_GPU_SETTLE2", "VGPU_HOST_GPU_TORCHK",
                        "VGPU_HOST_GPU_CALLABS", "VGPU_HOST_GPU_LEAN",   // (LEAN: round 29 part F, docs/timing-r29.md)
                        "VGPU_HOST_GPU_ROUTE_GATEBOUND", "VGPU_HOST_GPU_PREFILL4", "VGPU_HOST_GPU_START",   // (round 29 fold, docs/fold-r29.md)
                        "VGPU_HOST_GPU_LAUNCH", "VGPU_HOST_GPU_LIBQ", "VGPU_HOST_GPU_FIRSTFWD", "VGPU_HOST_GPU_LOADALL", "VGPU_HOST_GPU_LIBSPAN", "VGPU_HOST_GPU_ROUTE3", "VGPU_HOST_GPU_ROUTE3_ASFIXED",   // (round 30 fold, docs/fold-r30.md)
                        "VGPU_HOST_GPU_WMAPSCAN",   // (round 33 part A, docs/wmapdef-r33.md)
                        "VGPU_HOST_GPU_MULTIPOLICY",   // (round 34 part E, docs/multipol-r34.md)
                        "VGPU_HOST_GPU_PARSEAHEAD",   // (round 34 part C, docs/pickdef-r34.md)
                        "VGPU_HOST_GPU_SAFEWARM",   // (round 34 parts D+H, docs/safewarm-r34.md)
                        "VGPU_HOST_GPU_LAUNCHCOST",   // (round 34 part T, docs/launchcost-r34.md)
                        "VGPU_HOST_GPU_PULLPIPE", "VGPU_HOST_GPU_PUSHFILL",   // (round 34 part U, docs/copyoverlap-r34.md)
                        "VGPU_HOST_GPU_GRAPHBOUND",   // (round 34 part V, docs/cards-r34.md)
                        "VGPU_HOST_GPU_GRAPHPRED",   // (round 35 part D, docs/t4prefill-r35.md)
                        "VGPU_HOST_GPU_CARDHELP", "VGPU_HOST_GPU_PTXLLVM",   // (round 34 part N, docs/qwen4speed-r34.md)
                        "VGPU_HOST_GPU_STEADYLOAD", "VGPU_HOST_GPU_LIBS2_PLAN",   // (round 35 part C, docs/triton-r35.md)
                        "VGPU_HOST_GPU_COLDROUTE",   // (round 35 part A, docs/coldroute-r35.md)
                        "VGPU_HOST_GPU_HEAPWARM",   // (round 35 part E, docs/gptoss-r35.md)
                        "VGPU_HOST_GPU_SETTLESCAN", "VGPU_HOST_GPU_SIMFLOOR",   // (round 35 part B, docs/qwen4b-r35.md)
                        "VGPU_HOST_GPU_CONVHOT",   // (round 36 part R, docs/resnet-r36.md)
                        "VGPU_HOST_GPU_GRAPHWHOLE",   // (round 36 part L, docs/router-r36.md, docs/routerconf-r36.md)
                        "VGPU_HOST_GPU_EVENTTIME",   // (round 36 part U, docs/qwen4-r36.md)
                        "VGPU_HOST_GPU_PRINTQ", "VGPU_HOST_GPU_FRONT",   // (round 36 part K5, docs/prefill-r36.md)
                        "VGPU_HOST_GPU_TRAIN", "VGPU_HOST_GPU_LATETHREADS", "VGPU_HOST_GPU_CUTVER",   // (round 36 part D4, docs/train-r36.md)
                        "VGPU_HOST_GPU_LIBS2_MORE", "VGPU_HOST_GPU_TORCHHELP", "VGPU_HOST_GPU_CONVPLAN",   // (round 36, docs/round36.md, "defaults proved together")
                        "VGPU_HOST_GPU_LIBS2_MORE_SPARSE", "VGPU_HOST_GPU_LIBSTAY",   // (round 37 part H, docs/spmv-r37.md)
                        "VGPU_HOST_GPU_CARDSTAY", "VGPU_HOST_GPU_CARDREGS",   // (round 36 parts C4 and P6, docs/qwen4dec-r36.md, docs/granitetext-r36.md)
                        "VGPU_HOST_GPU_UNBACK",   // (round 37 part F, docs/queues-r37.md)
                        "VGPU_HOST_GPU_DRVPATH", "VGPU_HOST_GPU_LAUNCHLANE",   // (round 38 part E1, docs/proofs-a10g-r38.md)
                        "VGPU_HOST_GPU_NOTICE",   // (round 38 part J, docs/notice-r38.md)
                        "VGPU_HOST_GPU_GRAPHSEG", "VGPU_HOST_GPU_HOSTREG",   // (round 38 part C, docs/prefill-r38.md)
                        "VGPU_HOST_GPU_BIGROUTE",   // (round 38 part A, docs/bigroute-r38.md)
                        "VGPU_HOST_GPU_CUTGUARD",   // (round 38 part E2, docs/proofs-120-r38.md)
                        "VGPU_HOST_GPU_LAUNCHPATH",   // (round 37 part A, docs/launchpath-a10g-r37.md)
                        "VGPU_HOST_GPU_TORCHFIRST",   // (round 36 parts L5 and T7, docs/torchfirst-a10g-r37.md)
                        "VGPU_HOST_GPU_CARDMEM",   // (round 37 part B, docs/cardmem-120-r37.md)
                        "VGPU_HOST_GPU_WARMBITS",   // (round 38 part Y, docs/warmbits-r38.md)
                        "VGPU_HOST_GPU_READQ", "VGPU_HOST_GPU_LATESITE",   // (round 38 part D, docs/ptdecode-r38.md)
                        "VGPU_HOST_GPU_CARDSTORES", "VGPU_HOST_GPU_CARDEDGES", "VGPU_HOST_GPU_GRAPHSAME", "VGPU_HOST_GPU_PINREAD", "VGPU_HOST_GPU_ROUTE_SERVER", "VGPU_HOST_GPU_CARDSTORES_ONCE",   // (round 38 part S, docs/smallbig-r38.md)
                        "VGPU_HOST_GPU_ROUTE_FIRSTUSE",   // (round 37 part C, docs/settle-r37.md)
                        "VGPU_HOST_GPU_ROUTEFILE"})   // (round 38 part T, docs/routefile-r38.md)
    VCHECK(r28_default_on(n));
  for (const char* n : {"VGPU_HOST_GPU_MEMTRACK", "VGPU_HOST_GPU_ROUTE2", "VGPU_HOST_GPU_PREFILL120", "VGPU_HOST_GPU_BIGCARD",
                        "VGPU_HOST_GPU_MULTI2", "VGPU_HOST_GPU_MULTI2_PEER", "VGPU_HOST_GPU_ALL", "VGPU_HOST_GPU_LIBS2_VERIFY", "VGPU_HOST_GPU_LIBS2_FORCE", "VGPU_HOST_GPU", "VGPU_HOST_GPU_LAUNCHQX",
                        "VGPU_HOST_GPU_MEMTRACK_USER", "VGPU_HOST_GPU_ERGOCARD", "VGPU_HOST_GPU_ERGO2", "VGPU_HOST_GPU_THIN",
                        "VGPU_HOST_GPU_VERIFY_NARROW", "VGPU_HOST_GPU_VERIFY",
                        "VGPU_HOST_GPU_LIBS_SAME", "VGPU_HOST_GPU_SIM_NAMES", "VGPU_TURBO_AMX", "VGPU_TURBO_NN_ROWS", "VGPU_HOST_GPU_LIBQ_LIB2", "VGPU_HOST_GPU_WLOAD", "VGPU_HOST_GPU_LAUNCHREP", "VGPU_HOST_GPU_HELPKEEP",
                        "VGPU_HOST_GPU_QUEUES", "VGPU_HOST_GPU_UNBACK_FILL",   // (QUEUES: `auto` when not set, not "1": test_turbo_queues_r36)
                        "VGPU_HOST_GPU_HELPER", "VGPU_HOST_GPU_HELPER_LIBS", "VGPU_HOST_GPU_HELPER_CARD_S", "VGPU_HOST_GPU_HELPER_AFTER",
                        "VGPU_HOST_GPU_HELPER_AUTO", "VGPU_HOST_GPU_ROUTEKEY"})   // (round 30 fold: off; HELPER_AUTO: round 37 part L, off until its default is decided)
    VCHECK(!r28_default_on(n));
}

// (round 29 fold) ERGO2 and THIN on when not set while ALL is on; VERIFY_NARROW while VERIFY is set; DEFAULTS=0 and a set value win.
VTEST(the_switches_on_alongside_another) {
  g_env.clear();
  for (const char* n : {"VGPU_HOST_GPU_ERGO2", "VGPU_HOST_GPU_THIN", "VGPU_HOST_GPU_VERIFY_NARROW", "VGPU_HOST_GPU_ERGOCARD"}) VCHECK(is(r28_env_with(n, fake_get), nullptr));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_ROUTE_GATEBOUND", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_PREFILL4", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_START", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_ROUTE3", fake_get), "1"));   // (round 30 fold: route3 + ASFIXED the default router)
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_WLOAD", fake_get), nullptr));   // (round 30 fold: with ALL only)
  g_env["VGPU_HOST_GPU_ALL"] = "1";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_WLOAD", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_ERGO2", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_THIN", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_ERGOCARD", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_VERIFY_NARROW", fake_get), nullptr));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_BIGCARD", fake_get), "1"));   // (round 31 part A, patch 0112: all-card brings its helpers)
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_MEMTRACK", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_MEMTRACK_USER", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_MEMTRACK_TEST", fake_get), nullptr));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_MULTI2", fake_get), nullptr));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_PREFILL120", fake_get), nullptr));
  g_env["VGPU_HOST_GPU_ERGO2"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_ERGO2", fake_get), "0"));
  g_env["VGPU_HOST_GPU_ERGOCARD"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_ERGOCARD", fake_get), "0"));
  for (const char* off : {"0", ""}) {
    g_env["VGPU_HOST_GPU_ALL"] = off;
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_THIN", fake_get), nullptr));
    for (const char* n : {"VGPU_HOST_GPU_BIGCARD", "VGPU_HOST_GPU_MEMTRACK", "VGPU_HOST_GPU_MEMTRACK_USER"}) VCHECK(is(r28_env_with(n, fake_get), nullptr));
  }
  g_env.clear();
  for (const char* v : {"1", "all"}) {
    g_env["VGPU_HOST_GPU_VERIFY"] = v;
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_VERIFY_NARROW", fake_get), "1"));
  }
  g_env["VGPU_HOST_GPU_VERIFY"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_VERIFY_NARROW", fake_get), nullptr));
  g_env["VGPU_HOST_GPU_VERIFY"] = "1";
  g_env["VGPU_HOST_GPU_ALL"] = "1";
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  for (const char* n : {"VGPU_HOST_GPU_ERGO2", "VGPU_HOST_GPU_THIN", "VGPU_HOST_GPU_VERIFY_NARROW", "VGPU_HOST_GPU_PREFILL4", "VGPU_HOST_GPU_START", "VGPU_HOST_GPU_ERGOCARD",
                        "VGPU_HOST_GPU_ROUTE_GATEBOUND", "VGPU_HOST_GPU_WLOAD", "VGPU_HOST_GPU_BIGCARD", "VGPU_HOST_GPU_MEMTRACK", "VGPU_HOST_GPU_MEMTRACK_USER"})
    VCHECK(is(r28_env_with(n, fake_get), nullptr));
}

// (round 31 part A, patch 0112, docs/allhelp-r31.md) BIGCARD, MEMTRACK and MEMTRACK_USER: off when not set without ALL, on with ALL, a set value wins
// ("0" stays "0", MEMTRACK's own forms "exact" and "lazy" are kept), and VGPU_HOST_GPU_DEFAULTS=0 turns the three off again.
VTEST(all_brings_its_helpers) {
  const char* helpers[] = {"VGPU_HOST_GPU_BIGCARD", "VGPU_HOST_GPU_MEMTRACK", "VGPU_HOST_GPU_MEMTRACK_USER"};
  g_env.clear();
  for (const char* n : helpers) VCHECK(is(r28_env_with(n, fake_get), nullptr));
  for (const char* n : helpers) VCHECK(!r28_default_on(n));
  for (const char* v : {"1", "on"}) {
    g_env["VGPU_HOST_GPU_ALL"] = v;
    for (const char* n : helpers) VCHECK(is(r28_env_with(n, fake_get), "1"));
  }
  g_env["VGPU_HOST_GPU_MEMTRACK"] = "exact";
  g_env["VGPU_HOST_GPU_BIGCARD"] = "0";
  g_env["VGPU_HOST_GPU_MEMTRACK_USER"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_MEMTRACK", fake_get), "exact"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_BIGCARD", fake_get), "0"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_MEMTRACK_USER", fake_get), "0"));
  g_env.clear();
  g_env["VGPU_HOST_GPU_ALL"] = "1";
  for (const char* off : {"0", "off"}) {
    g_env["VGPU_HOST_GPU_DEFAULTS"] = off;
    for (const char* n : helpers) VCHECK(is(r28_env_with(n, fake_get), nullptr));
  }
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "1";
  for (const char* n : helpers) VCHECK(is(r28_env_with(n, fake_get), "1"));
}

VTEST(an_unset_switch_of_the_list_reads_as_one) {
  g_env.clear();
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_PASSTHRU", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_LEAN", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_ROUTE2", fake_get), nullptr));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_LIBS2_VERIFY", fake_get), nullptr));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "1";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_COLD", fake_get), "1"));
}

VTEST(a_set_value_is_the_value) {
  g_env.clear();
  g_env["VGPU_HOST_GPU_PASSTHRU"] = "0";
  g_env["VGPU_HOST_GPU_FUSION"] = "report";
  g_env["VGPU_HOST_GPU_LOAD"] = "";
  g_env["VGPU_HOST_GPU_LEAN"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_PASSTHRU", fake_get), "0"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_FUSION", fake_get), "report"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_LOAD", fake_get), ""));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_LEAN", fake_get), "0"));
}

VTEST(defaults_off_gives_the_old_defaults_back) {
  for (const char* off : {"0", "off"}) {
    g_env.clear();
    g_env["VGPU_HOST_GPU_DEFAULTS"] = off;
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_LAUNCHQ", fake_get), nullptr));
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_TORCHK", fake_get), nullptr));
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_LEAN", fake_get), nullptr));
    g_env["VGPU_HOST_GPU_TORCHK"] = "1";
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_TORCHK", fake_get), "1"));
  }
}

// (round 30 fold, docs/fold-r30.md) LAUNCH, LIBQ, FIRSTFWD, LOADALL, LIBSPAN, ROUTE3 and ROUTE3_ASFIXED read "1" when not set; VGPU_HOST_GPU_DEFAULTS=0 (or "off") turns them off; a value
// that is set wins either way. LIBS_SAME, SIM_NAMES, TURBO_AMX and TURBO_NN_ROWS stay off when not set, and a set value still turns them on.
VTEST(round30_defaults) {
  const char* on30[] = {"VGPU_HOST_GPU_LAUNCH", "VGPU_HOST_GPU_LIBQ", "VGPU_HOST_GPU_FIRSTFWD", "VGPU_HOST_GPU_LOADALL", "VGPU_HOST_GPU_LIBSPAN",
                        "VGPU_HOST_GPU_ROUTE3", "VGPU_HOST_GPU_ROUTE3_ASFIXED"};
  const char* off30[] = {"VGPU_HOST_GPU_LIBS_SAME", "VGPU_HOST_GPU_SIM_NAMES", "VGPU_TURBO_AMX", "VGPU_TURBO_NN_ROWS"};
  g_env.clear();
  for (const char* n : on30) VCHECK(is(r28_env_with(n, fake_get), "1"));
  for (const char* n : off30) VCHECK(is(r28_env_with(n, fake_get), nullptr));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "1";
  for (const char* n : on30) VCHECK(is(r28_env_with(n, fake_get), "1"));
  for (const char* off : {"0", "off"}) {
    g_env.clear();
    g_env["VGPU_HOST_GPU_DEFAULTS"] = off;
    for (const char* n : on30) VCHECK(is(r28_env_with(n, fake_get), nullptr));
    for (const char* n : off30) VCHECK(is(r28_env_with(n, fake_get), nullptr));
    for (const char* n : on30) {   // the user's "1" wins over DEFAULTS=0
      g_env[n] = "1";
      VCHECK(is(r28_env_with(n, fake_get), "1"));
    }
  }
  g_env.clear();
  for (const char* n : on30) {   // the user's "0" wins over the default
    g_env[n] = "0";
    VCHECK(is(r28_env_with(n, fake_get), "0"));
  }
  for (const char* n : off30) {   // and the off ones can still be asked for
    g_env[n] = "1";
    VCHECK(is(r28_env_with(n, fake_get), "1"));
  }
}

// (round 33 part A, docs/wmapdef-r33.md) WMAPSCAN (patch 0120) reads "1" when not set, nothing with VGPU_HOST_GPU_DEFAULTS=0 (or "off"), and a set
// value wins either way; its statistics switch WMAPSCAN_STATS is not a default.
VTEST(round33_wmapscan_default) {
  g_env.clear();
  VCHECK(r28_default_on("VGPU_HOST_GPU_WMAPSCAN"));
  VCHECK(!r28_default_on("VGPU_HOST_GPU_WMAPSCAN_STATS"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_WMAPSCAN", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_WMAPSCAN_STATS", fake_get), nullptr));
  g_env["VGPU_HOST_GPU_WMAPSCAN"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_WMAPSCAN", fake_get), "0"));
  for (const char* off : {"0", "off"}) {
    g_env.clear();
    g_env["VGPU_HOST_GPU_DEFAULTS"] = off;
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_WMAPSCAN", fake_get), nullptr));
    g_env["VGPU_HOST_GPU_WMAPSCAN"] = "1";
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_WMAPSCAN", fake_get), "1"));
  }
}

// (round 34 part G, docs/amddelta-r34.md) AMD_DELTA reads "1" when not set only while VGPU_HOST_GPU_AMD is on; "0" turns it off; VGPU_HOST_GPU_DEFAULTS=0
// (or "off") gives the round 33 default (off) back; VGPU_HOST_GPU_AMD itself is never a default.
VTEST(round34_amd_delta_with_amd) {
  g_env.clear();
  VCHECK(!r28_default_on("VGPU_HOST_GPU_AMD_DELTA"));
  VCHECK(!r28_default_on("VGPU_HOST_GPU_AMD"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD", fake_get), nullptr));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_DELTA", fake_get), nullptr));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_GATE", fake_get), nullptr));
  g_env["VGPU_HOST_GPU_AMD"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_DELTA", fake_get), nullptr));
  g_env["VGPU_HOST_GPU_AMD"] = "1";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_DELTA", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_GATE", fake_get), "1"));   // (round 34 part R: the gate and its record are AMD=1's default)
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_GATE_FLOPS", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_ROUTE", fake_get), "1"));
  g_env["VGPU_HOST_GPU_AMD_DELTA"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_DELTA", fake_get), "0"));
  g_env.erase("VGPU_HOST_GPU_AMD_DELTA");
  for (const char* off : {"0", "off"}) {
    g_env["VGPU_HOST_GPU_DEFAULTS"] = off;
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_DELTA", fake_get), nullptr));
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_GATE", fake_get), nullptr));
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_ROUTE", fake_get), nullptr));
  }
}

// (round 34 part R, docs/amdroute-r34.md) GATE, GATE_FLOPS and ROUTE are on when not set only while AMD is on; a set value wins; GATE_FLOPS is
// still on with an explicit GATE=1 alone (round 34 part G's rule).
VTEST(round34_amd_gate_and_route_with_amd) {
  g_env.clear();
  for (const char* n : {"VGPU_HOST_GPU_AMD_GATE", "VGPU_HOST_GPU_AMD_GATE_FLOPS", "VGPU_HOST_GPU_AMD_ROUTE"}) {
    VCHECK(!r28_default_on(n));
    VCHECK(is(r28_env_with(n, fake_get), nullptr));
  }
  g_env["VGPU_HOST_GPU_AMD_GATE"] = "1";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_GATE_FLOPS", fake_get), "1"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_ROUTE", fake_get), nullptr));
  g_env.clear();
  g_env["VGPU_HOST_GPU_AMD"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_GATE", fake_get), nullptr));
  g_env["VGPU_HOST_GPU_AMD"] = "1";
  g_env["VGPU_HOST_GPU_AMD_ROUTE"] = "0";
  g_env["VGPU_HOST_GPU_AMD_GATE"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_ROUTE", fake_get), "0"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_GATE", fake_get), "0"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_GATE_FLOPS", fake_get), "1"));   // (read only while the gate is on)
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_AMD_DELTA", fake_get), "1"));
}

// (round 34 part E, docs/multipol-r34.md) MULTIPOLICY (patch 0131) reads "1" when not set, nothing with VGPU_HOST_GPU_DEFAULTS=0, a set value wins;
// its sub-switches are on while it is (they default to on inside r34mp::switches), and none of them is a default of its own.
VTEST(round34_multipolicy_default) {
  g_env.clear();
  VCHECK(r28_default_on("VGPU_HOST_GPU_MULTIPOLICY"));
  for (const char* n : {"VGPU_HOST_GPU_MULTIPOLICY_PEER", "VGPU_HOST_GPU_MULTIPOLICY_PRICE", "VGPU_HOST_GPU_MULTIPOLICY_RENT", "VGPU_HOST_GPU_MULTIPOLICY_GATE_C",
                        "VGPU_HOST_GPU_MULTI2", "VGPU_HOST_GPU_MULTI3"})
    VCHECK(!r28_default_on(n));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_MULTIPOLICY", fake_get), "1"));
  g_env["VGPU_HOST_GPU_MULTIPOLICY"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_MULTIPOLICY", fake_get), "0"));
  g_env.clear();
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_MULTIPOLICY", fake_get), nullptr));
}

// Round 34 part C (docs/pickdef-r34.md): PARSEAHEAD (patch 0122's picked-image extract) is on when not set; its sub-switches are not defaults (_POOL,
// the workers, stays off unless named; _PICK and _STATS are read by getenv). "0" and "off" win, DEFAULTS=0 / "off" turn it off, a set "1" still wins.
VTEST(round34_parseahead_default) {
  g_env.clear();
  VCHECK(r28_default_on("VGPU_HOST_GPU_PARSEAHEAD"));
  for (const char* sub : {"VGPU_HOST_GPU_PARSEAHEAD_POOL", "VGPU_HOST_GPU_PARSEAHEAD_PICK", "VGPU_HOST_GPU_PARSEAHEAD_STATS",
                          "VGPU_HOST_GPU_PARSEAHEAD_THREADS", "VGPU_HOST_GPU_PARSEAHEAD_MIB"}) {
    VCHECK(!r28_default_on(sub));
    VCHECK(is(r28_env_with(sub, fake_get), nullptr));
  }
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_PARSEAHEAD", fake_get), "1"));
  for (const char* v : {"0", "off"}) {
    g_env["VGPU_HOST_GPU_PARSEAHEAD"] = v;
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_PARSEAHEAD", fake_get), v));
  }
  for (const char* off : {"0", "off"}) {
    g_env.clear();
    g_env["VGPU_HOST_GPU_DEFAULTS"] = off;
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_PARSEAHEAD", fake_get), nullptr));
    g_env["VGPU_HOST_GPU_PARSEAHEAD"] = "1";
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_PARSEAHEAD", fake_get), "1"));
  }
}

// Round 34 part N (docs/qwen4speed-r34.md): CARDHELP and PTXLLVM (patch 0135) read "1" when not set, nothing with VGPU_HOST_GPU_DEFAULTS=0; KRENT is
// not in the list (a set value is read as it is).
VTEST(round34_qwen4speed_defaults) {
  g_env.clear();
  VCHECK(!r28_default_on("VGPU_HOST_GPU_KRENT"));
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_KRENT", fake_get), nullptr));
  for (const char* v : {"1", "all"}) {
    g_env["VGPU_HOST_GPU_KRENT"] = v;
    VCHECK(is(r28_env_with("VGPU_HOST_GPU_KRENT", fake_get), v));
  }
  g_env.clear();
  for (const char* n : {"VGPU_HOST_GPU_CARDHELP", "VGPU_HOST_GPU_PTXLLVM"}) {
    VCHECK(r28_default_on(n));
    VCHECK(is(r28_env_with(n, fake_get), "1"));
  }
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  for (const char* n : {"VGPU_HOST_GPU_CARDHELP", "VGPU_HOST_GPU_PTXLLVM"}) VCHECK(is(r28_env_with(n, fake_get), nullptr));
  g_env.clear();
  g_env["VGPU_HOST_GPU_PTXLLVM"] = "0";
  VCHECK(is(r28_env_with("VGPU_HOST_GPU_PTXLLVM", fake_get), "0"));
}

// Round 34 part U (docs/copyoverlap-r34.md): PULLPIPE and PUSHFILL (patch 0141) are on when not set; "0" and "off" win, DEFAULTS=0 / "off" turn them
// off, a set "1" still wins.
VTEST(round34_copyov_default) {
  for (const char* n : {"VGPU_HOST_GPU_PULLPIPE", "VGPU_HOST_GPU_PUSHFILL"}) {
    g_env.clear();
    VCHECK(r28_default_on(n));
    VCHECK(is(r28_env_with(n, fake_get), "1"));
    for (const char* v : {"0", "off"}) {
      g_env[n] = v;
      VCHECK(is(r28_env_with(n, fake_get), v));
    }
    for (const char* off : {"0", "off"}) {
      g_env.clear();
      g_env["VGPU_HOST_GPU_DEFAULTS"] = off;
      VCHECK(is(r28_env_with(n, fake_get), nullptr));
      g_env[n] = "1";
      VCHECK(is(r28_env_with(n, fake_get), "1"));
    }
  }
  g_env.clear();
}

// (round 36 part T, docs/rdna2-r36.md) the gate's per-card start comes with VGPU_HOST_GPU_AMD, goes with DEFAULTS=0, and is no default of its own
VTEST(round36_amd_card_start_with_amd) {
  const char* n = "VGPU_HOST_GPU_AMD_GATE_CARDSTART";
  g_env.clear();
  VCHECK(!r28_default_on(n));
  VCHECK(is(r28_env_with(n, fake_get), nullptr));
  g_env["VGPU_HOST_GPU_AMD"] = "1";
  VCHECK(is(r28_env_with(n, fake_get), "1"));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(is(r28_env_with(n, fake_get), nullptr));
  g_env.clear();
  g_env["VGPU_HOST_GPU_AMD"] = "1";
  g_env[n] = "0";
  VCHECK(is(r28_env_with(n, fake_get), "0"));
}

VTEST_MAIN
