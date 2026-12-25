// Running a CDNA kernel: work-groups of wavefronts over the decoded
// instructions of a code object (vgpu/amd_gcn.hpp).
//
// A wavefront is 64 lanes that share one instruction stream. What the PTX
// interpreter has no model for, and what this adds, is the rest of the
// machine the ISA exposes: the scalar registers a wave keeps beside its
// vector ones, and the EXEC mask that says which lanes an instruction writes.
// Divergence here is not a path stack -- it is code saving EXEC, narrowing
// it, and putting it back.
//
// One kernel launch at a time, on a device's memory. This is the layer a HIP
// runtime will sit on.
#pragma once

#include <iterator>

#include "vgpu/amd_gcn.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "vgpu/amd_codeobject.hpp"
#include "vgpu/amd_gcn.hpp"
#include "vgpu/memory.hpp"

namespace vgpu::amd {

class Hostcall;
class DecodeCache;

// One PC sample: a wave, and the instruction it was about to issue.
struct PcSample {
  uint64_t pc = 0;          // the instruction's address (in device memory for a linked object)
  uint64_t exec = 0;        // the wave's EXEC mask (a wave32 wave: its low 32 bits)
  uint32_t group[3] = {};   // the wave's work-group
  uint32_t wave_in_group = 0;
  // Where the work-group runs (Dispatch::Layout), the same placement HW_ID
  // reads back: the compute die, the shader engine, the shader array and the
  // unit (compute unit, or RDNA's workgroup processor).
  uint32_t die = 0, engine = 0, array = 0, unit = 0;
};

// Samples the program counters of the waves of a dispatch, by instruction
// count. The simulator has no timing model, so there is no clock to sample
// on: each wave is sampled when it is about to issue its 1st, its
// (1 + interval)th, its (1 + 2*interval)th ... instruction, counting every
// instruction it issues, a retried wait included. The samples are therefore
// exact and repeatable for a given kernel, and say nothing of how long a card
// would spend where. `sample` runs on the host threads that run the
// work-groups, concurrently, and must be thread safe.
struct PcSampler {
  uint64_t interval = 0;   // instructions a wave issues between samples; 0: not sampling
  void* user = nullptr;
  void (*sample)(void* user, const PcSample& s) = nullptr;
};

// A launch, as the packet a HIP runtime writes describes one.
struct Dispatch {
  const CodeObject* object = nullptr;
  const Kernel* kernel = nullptr;
  uint64_t kernarg = 0;        // where the kernel's arguments are in device memory
  uint32_t groups[3] = {1, 1, 1};    // work-groups
  uint32_t group_size[3] = {1, 1, 1};   // work-items in each
  uint32_t wave_size = 64;
  // Count LDS bank conflicts (InstructionCounts::lds_bank_conflicts): set where something reads them, because it costs a pass over every
  // lane's address on each LDS instruction.
  bool count_lds_banks = false;
  // Count the cache lines vector memory accesses touch (InstructionCounts::vmem_lines_*), for the same reason.
  bool count_lines = false;
  // The grid in work-items, where it is not a whole number of work-groups
  // (an HSA dispatch packet may ask for that; HIP never does): the last
  // work-group in a dimension then has only what is left over. Zero is a
  // grid of `groups` whole work-groups.
  uint32_t grid_items[3] = {0, 0, 0};
  // Whether a work-group larger than the kernel's metadata allows
  // (max_flat_workgroup_size) is refused, as a HIP runtime refuses the launch.
  // An AQL packet goes to the hardware as it is, and the hardware knows only
  // its own limit, 1024 work-items: an HSA runtime turns this off (ROCm's own
  // copy kernels are launched past what their metadata says).
  bool kernel_limits = true;
  // Whether the hidden arguments are written into the kernarg segment, as a
  // HIP runtime does. An HSA runtime passes the segment to the hardware as the
  // program wrote it, and the runtime above (ROCm's HIP) fills them itself.
  bool fill_hidden = true;
  // LDS the launch adds to what the kernel reserves, which is what a HIP
  // program passes as its third launch parameter.
  uint32_t dynamic_lds = 0;
  // Where a linked code object's image was placed on the device (its
  // `image`), so the program counter runs in device addresses and the code
  // reaches its own constants and variables. Zero for an object not yet
  // linked, whose code is run where its .text says it is.
  uint64_t code_base = 0;
  // The object's instructions as already decoded (vgpu/amd_decode_cache.hpp),
  // for the code where code_base puts it: a runtime keeps one a module, which
  // every launch of its kernels shares. Null makes each launch decode afresh.
  DecodeCache* decoded = nullptr;
  // Where the kernel calls the host (device-side printf), if the runtime gave
  // it anywhere: its hidden_hostcall_buffer argument, and what answers when
  // the kernel raises the doorbell.
  Hostcall* hostcall = nullptr;
  // Other devices' memory the kernel may reach, by device ordinal: those the
  // program enabled peer access to (hipDeviceEnablePeerAccess), null for the
  // rest. Empty for none.
  std::vector<MemoryManager*> peers;
  // A cooperative launch (hipLaunchCooperativeKernel): every work-group is
  // resident at once, so they can wait on one another, and grid_sync is where
  // the device library's grid barrier keeps its count -- ROCm's mg_info, which
  // the kernel finds through its hidden_multigrid_sync_arg argument.
  bool cooperative = false;
  uint64_t grid_sync = 0;
  // How many work-groups of this kernel the device holds at once (its compute units times what each
  // holds: the figure hipOccupancyMaxActiveBlocksPerMultiprocessor gives), which the runtime fills in.
  // A kernel with a loop that polls global memory runs that many of its work-groups together
  // (vgpu/exec/lockstep.hpp). Zero: not known; the groups run as they did, one after another.
  uint64_t resident_groups = 0;
  // How the device is laid out, which says where each work-group runs: what
  // the hardware registers a wave reads to learn that (HW_ID, HW_ID1 and
  // XCC_ID, which HIP's __smid reads) hold. Its compute dies, the shader
  // engines in each, the shader arrays in each engine, and the units of each
  // die -- compute units, or on RDNA the workgroup processors, each two
  // compute units. Work-groups go to the dies in turn, and on each die to its
  // engines in turn, then its arrays, then the units in them.
  struct Layout {
    uint32_t dies = 1, engines = 1, arrays = 1, units = 1;
  } layout;
  // A profiler sampling the waves' program counters (PcSampler); null for none.
  const PcSampler* sampler = nullptr;
  // The scratch each work-item is given, in bytes, where the launch asks for more than the kernel's static size
  // (Kernel::private_segment): an AQL packet's private_segment_size, which ROCm's HIP makes at least the device's stack size
  // (hipLimitStackSize) for a kernel that uses a dynamic stack. 0, or anything less than the static size: the static size.
  uint32_t private_segment = 0;
};

// What the GPU's performance counters would count for a dispatch: every
// instruction a wave issues, by the unit that takes it -- the sequencer's
// SQ_INSTS_* counters -- and the flat instructions the texture addresser
// takes (TA_FLAT_*). Each is exact, because every instruction a wave issues
// passes through the interpreter once. What a counter measures in cycles,
// stalls or cache hits has no model here and is not counted at all.
struct InstructionCounts {
  uint64_t valu = 0;      // vector ALU, matrix instructions included
  uint64_t mfma = 0;      // matrix fused multiply-add
  uint64_t salu = 0;      // scalar ALU (SOP1, SOP2, SOPK, SOPC)
  uint64_t smem = 0;      // scalar memory
  uint64_t vmem = 0;      // vector memory: buffer, and every flat, global and scratch access
  uint64_t flat = 0;      // flat, global and scratch
  uint64_t lds = 0;       // LDS, and a flat access that reached it
  uint64_t branch = 0;    // s_branch and s_cbranch_*
  uint64_t sendmsg = 0;
  uint64_t gds = 0;       // never issued: GDS is not modelled, and a kernel using it is refused
  uint64_t flat_read = 0, flat_write = 0, flat_atomic = 0;
  // The vector instructions by operation and type (gcn::Mix), matrix work
  // in 512-operation units by input type (gcn::MopsType), and vector memory
  // instructions that read and that write (an atomic both writes and, where
  // it returns, reads; it counts as a write).
  uint64_t mix[static_cast<int>(gcn::Mix::Count)] = {};
  uint64_t mops[static_cast<int>(gcn::MopsType::Count)] = {};
  uint64_t vmem_rd = 0, vmem_wr = 0;
  // The bytes the active lanes of vector memory instructions ask for, read and written (an atomic counts as written), and the
  // same for LDS: active lanes times the bytes a lane moves (vgpu/amd_memtraffic.hpp says what is and is not counted).
  uint64_t vmem_bytes_rd = 0, vmem_bytes_wr = 0, lds_bytes_rd = 0, lds_bytes_wr = 0;
  // The passes through LDS's banks beyond the first an access needed (SQC_LDS_BANK_CONFLICT on RDNA2: vgpu/amd_memtraffic.hpp says
  // how and what was checked). Counted only when Dispatch::count_lds_banks is set, since it reads every lane's address: 0 otherwise.
  uint64_t lds_bank_conflicts = 0;
  // The vector L1 cache lines the active lanes of global and flat accesses touch, reads and writes (an atomic counts as a write):
  // MODELLED, not checked against a card (vgpu/amd_memtraffic.hpp). Counted only when Dispatch::count_lines is set: 0 otherwise.
  uint64_t vmem_lines_rd = 0, vmem_lines_wr = 0;
};

// What a dispatch did, which is what a launch reports and what the tests
// check the work by.
struct DispatchStats {
  uint64_t waves = 0;
  uint64_t instructions = 0;
  uint64_t barriers = 0;
  InstructionCounts counts;
  // Waves by how many of their lanes were work-items when they started: a
  // group whose size is not a multiple of 64 ends in a wave with fewer.
  uint64_t waves_lt16 = 0, waves_lt32 = 0, waves_lt48 = 0, waves_lt64 = 0, waves_eq64 = 0;

  // What another share of the same dispatch did, added in.
  void add(const DispatchStats& o) {
    waves += o.waves;
    instructions += o.instructions;
    barriers += o.barriers;
    InstructionCounts& c = counts;
    const InstructionCounts& a = o.counts;
    c.valu += a.valu, c.mfma += a.mfma, c.salu += a.salu, c.smem += a.smem, c.vmem += a.vmem;
    c.flat += a.flat, c.lds += a.lds, c.branch += a.branch, c.sendmsg += a.sendmsg, c.gds += a.gds;
    c.flat_read += a.flat_read, c.flat_write += a.flat_write, c.flat_atomic += a.flat_atomic;
    for (size_t i = 0; i < std::size(c.mix); ++i) c.mix[i] += a.mix[i];
    for (size_t i = 0; i < std::size(c.mops); ++i) c.mops[i] += a.mops[i];
    c.vmem_rd += a.vmem_rd, c.vmem_wr += a.vmem_wr;
    c.vmem_bytes_rd += a.vmem_bytes_rd, c.vmem_bytes_wr += a.vmem_bytes_wr;
    c.lds_bytes_rd += a.lds_bytes_rd, c.lds_bytes_wr += a.lds_bytes_wr, c.lds_bank_conflicts += a.lds_bank_conflicts;
    c.vmem_lines_rd += a.vmem_lines_rd, c.vmem_lines_wr += a.vmem_lines_wr;
    waves_lt16 += o.waves_lt16, waves_lt32 += o.waves_lt32, waves_lt48 += o.waves_lt48;
    waves_lt64 += o.waves_lt64, waves_eq64 += o.waves_eq64;
  }
  // The same, done `n` times over: each count multiplied.
  void scale(uint64_t n) {
    waves *= n, instructions *= n, barriers *= n;
    InstructionCounts& c = counts;
    c.valu *= n, c.mfma *= n, c.salu *= n, c.smem *= n, c.vmem *= n;
    c.flat *= n, c.lds *= n, c.branch *= n, c.sendmsg *= n, c.gds *= n;
    c.flat_read *= n, c.flat_write *= n, c.flat_atomic *= n;
    for (uint64_t& v : c.mix) v *= n;
    for (uint64_t& v : c.mops) v *= n;
    c.vmem_rd *= n, c.vmem_wr *= n;
    c.vmem_bytes_rd *= n, c.vmem_bytes_wr *= n, c.lds_bytes_rd *= n, c.lds_bytes_wr *= n, c.lds_bank_conflicts *= n;
    c.vmem_lines_rd *= n, c.vmem_lines_wr *= n;
    waves_lt16 *= n, waves_lt32 *= n, waves_lt48 *= n, waves_lt64 *= n, waves_eq64 *= n;
  }
};

// Runs the dispatch to completion. Throws Err::Unsupported naming the
// instruction where one is decoded but not implemented, and
// Err::InvalidValue for a dispatch the kernel cannot take (a work-group
// larger than it allows, or more LDS than the device has).
DispatchStats execute(const Dispatch& d, MemoryManager& mem);

// For tests (amd/tests/unit/test_gcn_same_bits.cpp): one decoded instruction run on a fresh wave whose
// registers, EXEC, VCC, LDS and a memory region hold pseudo-random values drawn from `seed` (`flavour`
// picks the kind: 0 any bits, 1 small integers, 2 floats with the special values among them, 3 half the
// lanes off; 4 and 5, the tier's: floats without a NaN, and the same with half the lanes off; 6 and 7: a work-group of two waves with
// loads in flight, any bits, and small integers with half the lanes off; 8 and 9: a global access with addresses inside the memory region, consecutive lanes and
// scattered words with half the lanes off), and a digest of everything it changed or threw: all registers, the lane masks, SCC, M0,
// the program counter, LDS, the memory, the instruction counts, or the error's text. Two builds that
// interpret the instruction alike give the same digest.
// (`error`, if given, receives the error's text, empty where the instruction ran.)
uint64_t digest_instruction(const gcn::Inst& in, gcn::Target target, uint64_t seed, uint32_t flavour,
                            std::string* error = nullptr);

// For tests (amd/tests/unit/test_gcn_blocks_same_bits.cpp): a program -- the decoded instructions laid one after another from address 0
// (each one's `pc` set to where it lands; a branch's `target` is the caller's to aim) -- run by the executor's own loop over rounds
// (turns of `slice` instructions a wave; 0: no limit, for programs that end) on a work-group of `waves` waves whose registers, masks,
// LDS and a memory region are drawn from `seed` as digest_instruction's flavours draw them. The digest holds everything the run left:
// every wave's registers, masks and program counter, LDS, scratch, the region, the counters, how many rounds it took, the error's text if it
// threw, and after each round where every wave was and how many steps its turn had counted. `run` says what happened, for a test to see that it tested something.
struct ProgramRun {
  std::string error;
  uint64_t instructions = 0;   // DispatchStats::instructions
  uint64_t in_blocks = 0;      // ... of which ran inside blocks (VGPU_AMD_BLOCKS)
  uint64_t machine_in_blocks = 0;   // ... and of those, the Machine's instructions (memory accesses and the like)
  uint64_t bound_in_blocks = 0;     // ... and the integer instructions that ran as bound operations
  bool ended = false;          // every wave reached the end of the program
};
// `wave_state`: bits that put every wave in a state the tier leaves to the interpreter before the first instruction runs.
// kProgramAddresses is not such a state: it aims the address registers of the program's flat and global accesses at the memory region.
inline constexpr uint32_t kProgramVskip = 1, kProgramGprIdx = 2, kProgramRoundToZero = 4, kProgramAddresses = 8;
uint64_t digest_program(const std::vector<gcn::Inst>& program, gcn::Target target, uint64_t seed, uint32_t flavour, uint32_t waves,
                        uint64_t slice, ProgramRun* run = nullptr, uint32_t wave_state = 0);

// For tools/benchmarks (amd/tools/matrix-bench.cpp): the nanoseconds one execution of the instruction takes on a wave
// set up as digest_instruction's is (all lanes on), averaged over `iterations` runs of it. Throws what it throws.
double time_instruction(const gcn::Inst& in, gcn::Target target, uint64_t seed, uint32_t flavour, uint32_t iterations);

// And a memory instruction run with its address registers aimed at memory in the ways `mode` says (see gcn_exec.cpp):
// the digest also holds the three allocations the addresses point into. For amd/tests/unit/test_gcn_memory_same_bits.cpp.
uint64_t digest_memory_instruction(const gcn::Inst& in, gcn::Target target, uint64_t seed, uint32_t mode);

// The process is exiting: every dispatch still running stops within a few
// thousand instructions a wave, throwing Err::DeviceLost, and none starts.
// A card abandons a kernel the process leaves behind; here its thread must
// stop before the process's static objects, which it reads, are destroyed.
void abandon_dispatches();
bool dispatches_abandoned();

// The lock a device read-modify-write at this address takes while work-groups
// run on several threads -- what the host takes too when it changes memory a
// kernel changes with atomics (vgpu/amd_hostcall.hpp).
std::mutex& memory_atomic_lock(uint64_t addr);
// Whether those read-modify-writes are made lock-free (a compare-and-swap on the word itself, where it is an ordinary
// word of device memory) rather than under that lock; a host thread that changes memory a kernel changes with atomics
// takes the same road as the kernel does. And whether the lanes of a global load or store that run over consecutive
// addresses are made as one call to the memory manager. Both are on; the tests that hold each against the way it was
// done before turn them off (set_fast_paths) for a dispatch, and must not run dispatches on other threads meanwhile.
bool atomics_lock_free();
bool memory_runs();
void set_fast_paths(bool lock_free_atomics, bool memory_runs);
// Whether the matrix instructions (MFMA, SMFMAC, WMMA) are worked out a whole tile at a time (amd/src/mfma_math.hpp) rather than
// an element at a time, as they were; the results are the same to the bit, and the tests that hold one against the other turn
// it off. Read as a machine is made (a dispatch), not per instruction.
bool matrix_fast_path();
void set_matrix_fast_path(bool on);
// Whether gfx90a's (an MI250X's) binary16 and bfloat16 MFMA forms sum as the FTTN paper's summary of that card reads: subnormal
// inputs and outputs as zero, and one binary32 rounding to nearest even after every product, in the order of K
// (amd/src/mfma_math.hpp, docs/matrix-numerics.md). OFF by default: it rests on that paper alone (no card of ours, and the published
// bit-level model of the same card, MMA-Sim's, is a different sum). VGPU_MFMA_CDNA2=fttn turns it on. Off, the sum is what every
// release has had: the instruction's K products and the accumulator summed in double and rounded once, subnormals kept. Read as a
// machine is made (a dispatch). set_cdna2_matrix_model(1 / 0) overrides the environment for the tests, -1 gives it back.
bool cdna2_matrix_model();
void set_cdna2_matrix_model(int on);
// Whether the matrix instructions of gfx90a (an MI250X: CDNA2) and gfx942 (an MI300X: CDNA3) sum as the models of Khattak, Mikaitis and
// Graziani (arXiv 2609.14845; amd/src/mfma_models.hpp) say: binary16 and bfloat16 on both, xf32 and fp8 on gfx942. OFF by default: the
// models are published, no card of ours has run them. VGPU_MFMA_MODEL=khattak turns it on; on gfx90a it takes the place of
// VGPU_MFMA_CDNA2=fttn. Read as a machine is made (a dispatch). set_khattak_matrix_model(1 / 0) overrides the environment for the tests, -1 gives it back.
bool khattak_matrix_model();
void set_khattak_matrix_model(int on);
// gfx942 and gfx950: the binary16 K = 16 matrix form sums as the CDNA3 model by default, as an MI300X and an MI350X were measured (#730); VGPU_MFMA_MODEL=double turns that off.
bool cdna3_card_model();
// How many matrix instructions the tile path has done on the calling thread since it began (those it does not do go to the reference path).
uint64_t matrix_tile_count();
// How many vector register files (64 KB each) the process has made new -- allocated and zeroed whole -- rather than taken from a
// host thread's pool of the files earlier waves gave back. For the test that holds the pool to what a thread keeps resident.
uint64_t vgpr_files_made();
// How many host threads a dispatch with more work-groups than threads is spread over: VGPU_THREADS, or without it one a physical
// core the process may use (vgpu/host_cores.hpp), not one a hardware thread. Read from the environment at each call, as a dispatch does.
unsigned default_workers();

}  // namespace vgpu::amd
