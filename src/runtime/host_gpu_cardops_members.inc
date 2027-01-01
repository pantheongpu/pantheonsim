// Round 17 (docs/ergo-cardops.md), members of Runtime::Impl (host_gpu.cpp includes this inside the struct): attention, product sums and the MXFP4 decode kernel
// on the card. The functions are in host_gpu_cardops.inc.
CUmodule ops_mod = nullptr;
CUfunction ops_fn[7] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};   // sdpa f16, bf16; sums t f16, t bf16, n f16, n bf16; fp4 gemv
bool ops_on = false, ops_broken = false;
bool ops_kind_on[3] = {true, true, true};   // attention, sums, MXFP4 (VGPU_HOST_GPU_SDPA, _SUMS, _FP4)
OpCosts ops_costs[3] = {sdpa_costs(), sums_costs(), fp4_costs()};
CUdeviceptr ops_scratch = 0;
uint64_t ops_scratch_bytes = 0, ops_scratch_total = 0;
struct OpsStats {
  uint64_t card[3] = {0, 0, 0}, cost[3] = {0, 0, 0}, refused[3] = {0, 0, 0}, failed = 0;
  uint64_t pushed = 0, first = 0, nonfinite = 0;
  uint64_t fp4_candidates = 0, fp4_learn_runs = 0, fp4_trusted = 0, fp4_rejected = 0;
  double card_s[3] = {0, 0, 0}, kernel_s[3] = {0, 0, 0}, decide_s = 0;
} os;
// One piece of work for the card: the device memory it reads (settled and pushed like a product's operands), what goes into and comes out of the scratch
// buffer, and the launch. Nothing of the simulator's memory is written here.
struct CardJob {
  int kind = 0;            // 0 attention, 1 sums, 2 MXFP4
  const char* what = "";
  CardSpan in[3];
  int nin = 0;
  double work = 0;
  double host_per_s = 0;   // not 0: the host rate of this job, instead of the kind's
  int64_t rows = 1;        // round 18: the rows of the work, for the measured rule's cell (vgpu/host_gpu_rates.hpp)
  uint64_t scratch_bytes = 0;
  std::vector<std::pair<uint64_t, std::pair<const void*, uint64_t>>> up;   // (offset in the scratch buffer, host bytes)
  uint64_t down_off = 0, down_bytes = 0;
  void* down = nullptr;
  int fn = 0;
  unsigned grid[2] = {1, 1}, block = 1;
  std::function<void(CUdeviceptr scratch, std::vector<void*>* params)> params;
};
bool ops_usable();
bool ops_scratch_ensure(uint64_t bytes);
bool ops_run(MemoryManager& mem, CardJob& job);
bool card_op(MemoryManager& mem, const CardOp& op);
struct Fp4Kernel {
  bool candidate = false;
  bool native = false;   // round 18: the card ran the program's own image of it (an sm_100+ card): the table form is not learnt
  Fp4Learn learn;
};
Fp4Kernel& fp4_kernel(const ptx::EntryFn& fn);
bool fp4_kernel_is_candidate(const ptx::EntryFn& fn) { return fp4_kernel(fn).candidate; }
void fp4_native(const ptx::EntryFn& fn);
double fp4_note_work = 0;   // round 18: an MXFP4 launch the card did not take, for note_simulated to time
uint64_t fp4_native_count = 0;
std::map<std::pair<const void*, std::string>, Fp4Kernel> fp4_kernels;
struct Fp4Pending {
  Fp4Kernel* k = nullptr;
  uint64_t y = 0;
  std::vector<uint8_t> card;
} fp4_pending;
std::vector<uint8_t> fp4_buf;
bool fp4_before(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem);
void fp4_after(const MemoryManager* mem);
void ops_configure(bool policy_on);
void ops_summary() const;
