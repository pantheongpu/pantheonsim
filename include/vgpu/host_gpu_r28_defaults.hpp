// Round 28 fold (patch 0090, docs/fold-r28.md section 8): the round's switches that are on when they are not set.
//
// Each switch below is read through r28_env: a value that is set (to anything, "0" included) is the value; one that is not set reads as "1",
// unless VGPU_HOST_GPU_DEFAULTS=0 (or "off"), which gives every round 28 switch its old default (off) back. The other round 28 switches
// (MEMTRACK, ROUTE2, PREFILL120, BIGCARD, MULTI2, ALL) keep their own defaults (off); VGPU_HOST_GPU_GRAPH_PDL was already on unless "0".
// LEAN joined the list in round 29 (part F, docs/timing-r29.md: decode 2-4% faster on every LLM row of the A10G, never slower; it acts only with PASSTHRU).
// Round 29 fold (docs/fold-r29.md): ROUTE_GATEBOUND (part A), PREFILL4 (part B) and START (part E) joined the list. Three more are on when not set
// only alongside another switch (kR29DefaultWith): VERIFY_NARROW whenever VGPU_HOST_GPU_VERIFY is set (part B), ERGOCARD (0086; route3's card
// policy already implied it), ERGO2 (part D) and THIN (part C) whenever VGPU_HOST_GPU_ALL is on. VGPU_HOST_GPU_DEFAULTS=0 turns those off too. BIGCARD, MULTI2, MEMTRACK and PREFILL120 stay off (ROUTE3 too until the round 30 fold).
// Round 30 fold (docs/fold-r30.md): LAUNCH (part A, patch 0100), LOADALL and LIBSPAN (part B, patch 0101), LIBQ (part F, patch 0105; its sub-switch LIBQ_LIB2 is on whenever LIBQ is) and
// FIRSTFWD (part H, patch 0107) joined the list; WLOAD (part E, patch 0104) is on when not set while ALL is on (kR29DefaultWith).
// ROUTE3 and ROUTE3_ASFIXED (round 29 part A / round 30 part G, patch 0106) joined the list: route3 + ASFIXED is the default router (ASFIXED's parts
// _LIB, _PROBE, _FIRST and its again ratio come with it unless set to "0"; ROUTE3 implies ROUTE2). LIBS_SAME and SIM_NAMES (part I, 0108; a diagnostic), TURBO_AMX and TURBO_NN_ROWS (part J, 0109) stay off.
// Round 31 part A (patch 0112, docs/allhelp-r31.md): BIGCARD, MEMTRACK and MEMTRACK_USER are on when not set while ALL is on (kR29DefaultWith; fold-r29
// section 6: Qwen4 under ALL alone on sm_120 gave no token in 2400 s, with the three 114-120 s). Nothing changes while ALL is not set.
// Round 33 part A (docs/wmapdef-r33.md): WMAPSCAN (round 32 part D, patch 0120, docs/prefill2-r32.md: the write map read from its set cells; the same
// marks, unit-tested against wmap_written_chunks) joined the list.
// Round 34 part G (docs/amddelta-r34.md): AMD_DELTA (round 33 part G, delta copies of the AMD card path; amddelta-r33: never slower than write-through,
// same outputs) is on when not set while VGPU_HOST_GPU_AMD is on (kR29DefaultWith). VGPU_HOST_GPU_AMD itself stays off and outside this list.
// Round 34 part C (docs/pickdef-r34.md): PARSEAHEAD (round 33 part B, patch 0122, docs/parseahead-r33.md: the picked-image extract, _PICK) joined the
// list. Its workers (_POOL) stay off unless VGPU_HOST_GPU_PARSEAHEAD_POOL=1 is set (read by getenv, not r28_env).
// Round 35 part C (docs/triton-r35.md): STEADYLOAD (vgpu/host_gpu_r35_steadyload.hpp: route3's rule 4 judges by the steady part only while the parts
// before the steady parts cost the candidates within 1.5x of each other; a clang-built program settled 3.6x slower than its card run) joined the list.
// So did LIBS2_PLAN (vgpu/host_gpu_r35_libs2plan.hpp, patch 0151: LIBS2's forward convolutions through a kept cuDNN backend plan that writes the
// legacy call's bytes; resnet18 under torch.compile 3.5 -> 2.0 ms a call on the A10G).
// Round 34 part N (docs/qwen4speed-r34.md, patch 0135): PTXLLVM (the card's PTX parser reads the text LLVM's NVPTX back end writes, so Triton's kernels
// get a write map and an instruction count; Qwen4's warm token ~580 s -> ~41 s) and CARDHELP (route3's card policy turns on ALL's helpers BIGCARD,
// MEMTRACK and MEMTRACK_USER where they are not set) joined the list as "1". KRENT (a kept kernel with no static instruction count buys its push with
// its own rent) is not in the list: with PTXLLVM no Qwen4 kernel reaches it; set VGPU_HOST_GPU_KRENT=1 (or "all") to use it.
// Public VGPU_PTX_EXACT is "0" under turbo unless set (part H, src/exec/launch_env.cpp in patch 0090; VGPU_HOST_GPU_DEFAULTS=0 gives public's back).
// Round 34 part R (docs/amdroute-r34.md): AMD_GATE, AMD_GATE_FLOPS and AMD_ROUTE (the gate decides per program from the run's own record) are on
// when not set while VGPU_HOST_GPU_AMD is on (kR29DefaultWith).
// Round 34 part U (docs/copyoverlap-r34.md): PULLPIPE and PUSHFILL (patch 0141: pulls through the push pipe's pinned buffers, uniform chunks set on the
// Round 34 part V (docs/cards-r34.md): GRAPHBOUND (patch 0142: a CPU challenger window's graph replay handed back to the incumbent once it costs
// card instead of copied; same bits) joined the list.
// more than 3x the incumbent's price, CPU then ruled out) is on when not set; _RATIO and _FLOOR_S are tuning values, not switches.
// Round 35 part D (docs/t4prefill-r35.md): GRAPHPRED (patch 0148: 0142's bound asked before each node with the node's CPU price; a loop kernel never
// measured is not started) joined the list.
// Round 35 part E (docs/gptoss-r35.md): HEAPWARM (patch 0149: a helper thread faults in the main heap's free top, so PARSEAHEAD's pick no longer
// leaves the requests' heap growth to fresh pages; writes nothing, same bits) joined the list.
// Round 35 part B (docs/qwen4b-r35.md): SETTLESCAN (patch 0146: the keep walk in few joined scans) and SIMFLOOR (a launch the size floor keeps
// passes it on a measured simulator time of at least 5 ms, then meets the cost test) joined the list; Qwen4 cold 168.4 -> 145.1 s.
// No driver, no device; a pure function of the environment (tests/unit/test_turbo_defaults_r28.cpp).
#pragma once

#include <cstdlib>
#include <cstring>

namespace vgpu::hostgpu {

inline constexpr const char* kR28DefaultOn[] = {
    "VGPU_HOST_GPU_LAUNCHQ",  "VGPU_HOST_GPU_PASSTHRU", "VGPU_HOST_GPU_LOAD",    "VGPU_HOST_GPU_COLD",   "VGPU_HOST_GPU_FUSION",
    "VGPU_HOST_GPU_PARSE_ONCE", "VGPU_HOST_GPU_PARSE1", "VGPU_HOST_GPU_GRAPHSHAPE", "VGPU_HOST_GPU_LIBS2", "VGPU_HOST_GPU_SETTLE2",
    "VGPU_HOST_GPU_TORCHK",   "VGPU_HOST_GPU_CALLABS",  "VGPU_HOST_GPU_LEAN",
    "VGPU_HOST_GPU_ROUTE_GATEBOUND", "VGPU_HOST_GPU_PREFILL4", "VGPU_HOST_GPU_START",   // (round 29 fold)
    "VGPU_HOST_GPU_LAUNCH",   "VGPU_HOST_GPU_LIBQ",     "VGPU_HOST_GPU_FIRSTFWD",                // (round 30 fold)
    "VGPU_HOST_GPU_LOADALL",  "VGPU_HOST_GPU_LIBSPAN",
    "VGPU_HOST_GPU_ROUTE3",   "VGPU_HOST_GPU_ROUTE3_ASFIXED",   // (round 30 fold: route3 + ASFIXED the default router)
    "VGPU_HOST_GPU_WMAPSCAN",                                    // (round 33 part A: patch 0120's read of the write map)
    "VGPU_HOST_GPU_MULTIPOLICY",                                 // (round 34 part E: patch 0131, the multi-card cost rule, docs/multipol-r34.md)
    "VGPU_HOST_GPU_PARSEAHEAD",                                  // (round 34 part C: patch 0122's picked-image extract; _POOL stays off)
    "VGPU_HOST_GPU_SAFEWARM",                                    // (round 34 parts D+H: patch 0130 hold mode, docs/safewarm-r34.md, docs/keepfix-r34.md)
    "VGPU_HOST_GPU_LAUNCHCOST",                                  // (round 34 part T: patch 0140, the per-launch cuts, docs/launchcost-r34.md)
    "VGPU_HOST_GPU_PULLPIPE", "VGPU_HOST_GPU_PUSHFILL",          // (round 34 part U: patch 0141, pipelined pulls and filled pushes, docs/copyoverlap-r34.md)
    "VGPU_HOST_GPU_GRAPHBOUND",                                  // (round 34 part V: patch 0142, a CPU window's graph replay bounded, docs/cards-r34.md)
    "VGPU_HOST_GPU_GRAPHPRED",                                   // (round 35 part D: patch 0148, that bound asked before each node, docs/t4prefill-r35.md)
    "VGPU_HOST_GPU_CARDHELP",                                    // (round 34 part N: patch 0135, the router's card policy brings ALL's helpers)
    "VGPU_HOST_GPU_PTXLLVM",                                     // (round 34 part N: patch 0135, the card's PTX parser reads Triton's LLVM text)
    "VGPU_HOST_GPU_COLDROUTE",                                   // (round 35 part A: patch 0145, held work out of the router's prices and plans)
    "VGPU_HOST_GPU_STEADYLOAD",                                  // (round 35 part C: route3's rule 4 only over a common load, docs/triton-r35.md)
    "VGPU_HOST_GPU_LIBS2_PLAN",                                  // (round 35 part C: a cuDNN backend plan kept per forward conv shape, docs/triton-r35.md)
    "VGPU_HOST_GPU_HEAPWARM",                                    // (round 35 part E: patch 0149, the main heap's free top faulted in by a helper)
    "VGPU_HOST_GPU_SETTLESCAN",                                  // (round 35 part B: patch 0146, the keep walk in few joined scans)
    "VGPU_HOST_GPU_SIMFLOOR",                                    // (round 35 part B: patch 0146, the size floor passed on measured simulator time)
    "VGPU_HOST_GPU_CONVHOT",                                     // (round 36 part R: patch 0153, per-plan convolution work done once, docs/resnet-r36.md; sm_120 rows in docs/cut120-r36.md)
    "VGPU_HOST_GPU_GRAPHWHOLE",                                  // (round 36 part L: patch 0161, a CPU trial's graph replay priced whole first; RTX PRO 6000 and T4 rows in docs/routerconf-r36.md)
    "VGPU_HOST_GPU_EVENTTIME",                                   // (round 36 part U: patch 0157, an event is stamped after the queued card work it follows; docs/qwen4-r36.md)
    "VGPU_HOST_GPU_PRINTQ", "VGPU_HOST_GPU_FRONT",               // (round 36 part K5: launches of kernels that can print are queued; patch 0175, a cheaper first use of a kernel; docs/prefill-r36.md)
    "VGPU_HOST_GPU_TRAIN", "VGPU_HOST_GPU_LATETHREADS", "VGPU_HOST_GPU_CUTVER",                                       // (round 36 part D4: patch 0167, batch-norm backward and kept backward convolution plans on the card; docs/train-r36.md)
    "VGPU_HOST_GPU_LIBS2_MORE",                                  // (round 36 part J5: patch 0174, more library routines on the card; proved with the next one, docs/round36.md "defaults proved together")
    "VGPU_HOST_GPU_LIBS2_MORE_SPARSE",                           // (round 36 part W7: patch 0186, sparse products and solves on the card; proved with the next one, docs/spmv-r37.md)
    "VGPU_HOST_GPU_LIBSTAY",                                     // (round 37 part H: patch 0202, a program that only calls libraries keeps its results on the card)
    "VGPU_HOST_GPU_TORCHHELP",                                   // (round 36 part Q6: patch 0180, a library call's card admission brings the helpers, docs/minib3-r36.md)
    "VGPU_HOST_GPU_CONVPLAN",                                    // (round 36 parts N6 and B7: patches 0178 and 0190, the program's own cuDNN configuration on the card, docs/convplan-r36.md, docs/plancache-r36.md)
    "VGPU_HOST_GPU_CARDSTAY",                                    // (round 36 part C4: patch 0166, a card-first program's data stays on the card between its launches; docs/qwen4dec-r36.md, docs/granitetext-r36.md section 8)
    "VGPU_HOST_GPU_LAUNCHPATH",                                  // (round 36 part U7, patch 0184, docs/launchpath-r36.md; round 37 part A, docs/launchpath-a10g-r37.md: a repeated launch goes to the card from a cached site)
    "VGPU_HOST_GPU_CARDREGS",                                    // (round 36 part P6: patch 0179, occupancy answers from the card driver's register count; docs/granitetext-r36.md)
    "VGPU_HOST_GPU_TORCHFIRST",                                  // (round 36 parts L5 and T7: patches 0176 and 0183, a PyTorch program's first run on the card; docs/torchfirst-a10g-r37.md)
    "VGPU_HOST_GPU_CARDMEM",                                     // (round 36 part V7: patch 0185, small touches of memory the card holds stay on the card; docs/gcnfno-r36.md, sm_120 rows and proofs in docs/cardmem-120-r37.md)
    "VGPU_HOST_GPU_ROUTE_FIRSTUSE",                              // (round 37 part C: patch 0198, a policy that lost its one priced run by its first-use loads runs once more; docs/settle-r37.md)
    "VGPU_HOST_GPU_UNBACK",                                      // (round 36 part B7: patch 0194, and round 37 part F: patch 0200, freed allocations' card memory given back; docs/queues-r37.md)
    "VGPU_HOST_GPU_TRIALBOUND",                                  // (round 38 part U: patch 0232, a CPU trial held by its launches, not by a share of the whole run; docs/trial-r38.md)
    "VGPU_HOST_GPU_ROUTEFILE",                                   // (round 38 part T: patch 0231, the router's table read and written by the record, docs/routefile-r38.md)
    "VGPU_HOST_GPU_SIBLING",                                     // (round 38 part H: patch 0225, a kernel the card has only as a stub runs as the sibling made for the card; docs/pttrain-r38.md)
    "VGPU_HOST_GPU_NOTICE",                                      // (round 38 part J: patch 0227, one line on stderr per reason why turbo runs on the CPU; docs/notice-r38.md)
    "VGPU_HOST_GPU_DRVPATH", "VGPU_HOST_GPU_LAUNCHLANE",          // (round 37 part J: patch 0204, driver-API launches by a kept site, and the launch lane; proofs on a second card, two devices and training in docs/proofs-a10g-r38.md)
    "VGPU_HOST_GPU_GRAPHSEG", "VGPU_HOST_GPU_HOSTREG",           // (round 38 part C: patch 0219, graphs with library calls in segments, copies into registered buffers, docs/prefill-r38.md)
    "VGPU_HOST_GPU_BIGROUTE",                                    // (round 38 part A: patch 0217, a program larger than the card: its library products share the card; docs/bigroute-r38.md)
    "VGPU_HOST_GPU_READQ",                                       // (round 38 part D: patch 0220, a small read is queued behind the launches it follows; docs/ptdecode-r38.md)
    "VGPU_HOST_GPU_LATESITE",                                    // (round 38 part D: patch 0220, launch sites in a run whose route record is found late; docs/ptdecode-r38.md)
    "VGPU_HOST_GPU_PARSEKEEP",                                   // (round 36 part R6: patch 0181, the kernels a program used are parsed ahead in its next run; sm_120 rows and 2 vCPUs in docs/firstreq-r38.md)
    "VGPU_HOST_GPU_LTQUEUE",                                     // (round 38 part Z: patch 0235, a cuBLASLt product is queued behind the launches without a wait before it; docs/firstreq-r38.md)
    "VGPU_HOST_GPU_WARMAPPEND",                                  // (round 38 part Z: patch 0235, the library warm records grow a line at a time; docs/firstreq-r38.md. Its CARDKEEP is off: docs/firstreq-r39.md)
    "VGPU_HOST_GPU_CUTGUARD",                                    // (round 36 part Z7: patch 0191, a trimmed image is tried in a helper process first; sm_100+ cards only; docs/proofs-120-r38.md)
    "VGPU_HOST_GPU_CARDSTORES", "VGPU_HOST_GPU_CARDEDGES",       // (round 38 part S: patch 0229, a program settled on the card runs its kernels as written, with its own programmatic edges;
    "VGPU_HOST_GPU_GRAPHSAME", "VGPU_HOST_GPU_PINREAD",          //  an unchanged graph is launched without being read, large reads go into the program's page-locked memory;
    "VGPU_HOST_GPU_ROUTE_SERVER",                                //  a server that waited for a request keeps its settled plan; docs/smallbig-r38.md)
    "VGPU_HOST_GPU_CARDSTORES_ONCE",                             // (round 38 part S: patch 0237, the first compile of the kernels CARDSTORES loads is one-time cost to the router; docs/smallbig-r38.md)
    "VGPU_HOST_GPU_WARMBITS",                                    // (round 38 part Y: patch 0234, cuBLAS and cuBLASLt calls have the card library's bits, a new shape's first too; docs/warmbits-r38.md)
    "VGPU_TURBO_CREW",                                           // (round 39 part h: patch 0248, the threads of the Ollama host kernels work with their caller; no card needed; docs/cpuollama-r39.md)
    // VGPU_HOST_GPU_QUEUES is on too (`auto`), but not here: "1" is one queue there. Its default is r36q::kNotSet (vgpu/host_gpu_r36_queues.hpp; round 37 part F).
};

// (round 29 fold) A switch on when not set only while the switch `with` is on (set, not empty, not "0").
struct R29DefaultWith {
  const char* name;
  const char* with;
};
inline constexpr R29DefaultWith kR29DefaultWith[] = {
    {"VGPU_HOST_GPU_VERIFY_NARROW", "VGPU_HOST_GPU_VERIFY"},
    {"VGPU_HOST_GPU_ERGOCARD", "VGPU_HOST_GPU_ALL"},
    {"VGPU_HOST_GPU_ERGO2", "VGPU_HOST_GPU_ALL"},
    {"VGPU_HOST_GPU_THIN", "VGPU_HOST_GPU_ALL"},
    {"VGPU_HOST_GPU_WLOAD", "VGPU_HOST_GPU_ALL"},   // (round 30 fold: part E, patch 0104)
    {"VGPU_HOST_GPU_BIGCARD", "VGPU_HOST_GPU_ALL"},   // (round 31 part A, patch 0112: all-card brings its helpers)
    {"VGPU_HOST_GPU_MEMTRACK", "VGPU_HOST_GPU_ALL"},
    {"VGPU_HOST_GPU_MEMTRACK_USER", "VGPU_HOST_GPU_ALL"},
    {"VGPU_HOST_GPU_AMD_DELTA", "VGPU_HOST_GPU_AMD"},   // (round 34 part G: the AMD card path copies deltas whenever it is on)
    {"VGPU_HOST_GPU_AMD_GATE_FLOPS", "VGPU_HOST_GPU_AMD_GATE"},   // (round 34 part G: the opt-in gate prices GEMM kernels by their work)
    {"VGPU_HOST_GPU_AMD_GATE", "VGPU_HOST_GPU_AMD"},         // (round 34 part R: the gate, with its GEMM pricing and the per-program record,
    {"VGPU_HOST_GPU_AMD_GATE_FLOPS", "VGPU_HOST_GPU_AMD"},   //  is the AMD card path's default; docs/amdroute-r34.md)
    {"VGPU_HOST_GPU_AMD_ROUTE", "VGPU_HOST_GPU_AMD"},
    {"VGPU_HOST_GPU_AMD_GATE_CARDSTART", "VGPU_HOST_GPU_AMD"},   // (round 36 part T: the gate's start as measured for the card, docs/rdna2-r36.md)
};
inline bool r29_with_on(const char* v) { return v && *v && !(v[0] == '0' && !v[1]); }

inline bool r28_default_on(const char* name) {
  for (const char* n : kR28DefaultOn)
    if (std::strcmp(n, name) == 0) return true;
  return false;
}

inline bool r28_defaults_off(const char* v) { return v && ((v[0] == '0' && !v[1]) || std::strcmp(v, "off") == 0); }

// The value of the switch `name` as its reader should see it, with `get` as the environment.
inline const char* r28_env_with(const char* name, const char* (*get)(const char*)) {
  if (const char* v = get(name)) return v;
  if (r28_defaults_off(get("VGPU_HOST_GPU_DEFAULTS"))) return nullptr;
  if (r28_default_on(name)) return "1";
  for (const R29DefaultWith& d : kR29DefaultWith)
    if (std::strcmp(d.name, name) == 0 && r29_with_on(get(d.with))) return "1";
  return nullptr;
}

inline const char* r28_env(const char* name) {
  return r28_env_with(name, [](const char* n) -> const char* { return std::getenv(n); });
}

}  // namespace vgpu::hostgpu
