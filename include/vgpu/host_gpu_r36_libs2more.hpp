// Round 36 part J5 (docs/libaudit-r36.md, patch 0174): VGPU_HOST_GPU_LIBS2_MORE, more library calls on the card's own libraries.
//
// LIBS2 (round 28 part Q, patch 0073) gave the card the calls that cost the models of that round most. The audit of every exported entry point found the others
// that PyTorch and CuPy programs reach: cuDNN's recurrent networks (an LSTM's training step took 1,700 times the card's time) and routines of cuBLAS, cuSOLVER
// and cuSPARSE. With the switch on they are offered through the same path (R28Try, Runtime::lib2_call): two more families, each with a sub-switch.
// On when not set (docs/round36.md, "defaults proved together"); VGPU_HOST_GPU_LIBS2_MORE=0 or VGPU_HOST_GPU_DEFAULTS=0 turns it off.
//
// Here: the switch, the operations' numbers, a recurrent network's shape and regions, and the "flat" call (a routine whose arguments are numbers and pointers,
// called by name), without a driver (unit test tests/unit/test_turbo_libs2more_r36.cpp).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36lm {

struct Switches {
  bool on = false, dnn = false, flat = false;
};
inline Switches switches_with(const char* (*get)(const char*)) {
  const auto is = [&](const char* n, char c) {
    const char* v = r28_env_with(n, get);
    return v && v[0] == c && !v[1];
  };
  Switches s;
  if (!is("VGPU_HOST_GPU_LIBS2_MORE", '1')) return s;
  s.on = true;
  s.dnn = !is("VGPU_HOST_GPU_LIBS2_MORE_DNN", '0');     // cuDNN's recurrent passes, CTC loss and spatial transformer
  s.flat = !is("VGPU_HOST_GPU_LIBS2_MORE_FLAT", '0');   // the routines called by name (cuBLAS, cuSOLVER)
  return s;
}
inline const Switches& process() {
  static const Switches s = switches_with([](const char* n) -> const char* { return std::getenv(n); });
  return s;
}

// ---- recurrent networks ----
// The integers of a call (Lib2Call::i), in this order; then the sequence lengths [B] and the weights' offsets as the shim laid them out (elements, -1: none):
// for every pseudo-layer and every linear layer ID, the matrix's and the bias's. The runtime asks the card's library for its own and refuses a shape they
// differ on.
enum RnnI : int {
  kAlgo, kMode, kBias, kDirs, kInput, kType, kMath, kMathType, kIn, kHid, kProj, kLayers, kAux,   // cudnnSetRNNDescriptor_v8's
  kPass,        // forward: cudnnForwardMode_t; backward weights: cudnnWgradMode_t
  kXLayout, kYLayout, kT, kB, kXV, kYV, kXFill, kYFill,   // the data descriptors (kXFill: whether there is a padding value; it is in Lib2Call::d)
  kWeights, kReserve,   // the weight space in elements, the reserve space in bytes
  kRnnInts
};
// d = {x's padding value, y's, the dropout probability}
//
// The tensors. Forward: {x, y, hx, hy, cx, cy, w, reserve, dropout states}. Backward data: {y, dy, dx, hx, dhy, dhx, cx, dcy, dcx, w, reserve, states}.
// Backward weights: {x, hx, y, dw, reserve, states}. The masks: bit k is tensor k. The reserve space is what the forward pass leaves for the backward passes, in
// the card library's own layout: a backward pass runs where its forward pass ran.
inline constexpr uint32_t kFwdReads = 0x001u | 0x004u | 0x010u | 0x040u | 0x100u;
inline uint32_t fwd_writes(bool training) { return 0x002u | 0x008u | 0x020u | (training ? 0x080u | 0x100u : 0u); }
inline constexpr uint32_t kDataReads = 0x001u | 0x002u | 0x008u | 0x010u | 0x040u | 0x080u | 0x200u | 0x400u;
inline constexpr uint32_t kDataWrites = 0x004u | 0x020u | 0x100u | 0x400u;
inline uint32_t weight_reads(bool add) { return 0x01u | 0x02u | 0x04u | 0x10u | (add ? 0x08u : 0u); }
inline constexpr uint32_t kWeightWrites = 0x08u;

inline int rnn_gates(int mode) { return mode == 2 ? 4 : mode == 3 ? 3 : 1; }   // (cudnnRNNMode_t: 2 LSTM, 3 GRU)
// Multiply-adds of one pass: every step of every sequence through every pseudo-layer's two matrices.
inline double rnn_work(int mode, int in, int hid, int out, int layers, int dirs, double steps) {
  double w = 0;
  for (int l = 0; l < layers; ++l) w += static_cast<double>((l ? out * dirs : in) + out);
  return w * rnn_gates(mode) * hid * dirs * steps;
}

// ---- cuDNN's CTC loss and spatial transformer ----
// kL2Ctc: {activations, costs, gradients}, i = {algorithm, type, normalization, gradient mode, longest label}; Lib2Call::flat.args: the host addresses of the
// labels, their lengths and the inputs'. kL2StSample: {x, y, grid}, d = {alpha, beta}. kL2StSampleBack: {x, dx, dy, grid, dgrid}, d = {alpha, beta, alpha of the
// grid, beta of the grid}. kL2StGrid: {theta, grid}; kL2StGridBack: {dgrid, dtheta}. The last four: i = {sampler, type, N, C, H, W}.

// ---- cuSPARSE's sparse product ----
// kL2SpGemm: C = alpha A B, both CSR of one value and one index type. {A offsets, columns, values, B offsets, columns, values}, i = {A rows, cols, nnz, base,
// offsets' type, columns' type, the same six of B, algorithm}, d = {alpha} (complex: two). C, zero-based, comes back in host memory: flat.args[0] is the address
// of a SpGemmOut, which the shim's cusparseSpGEMM_copy writes into the arrays the program allocates once it knows their size.
struct SpGemmOut {
  std::vector<uint8_t> offsets, columns, values;
  int64_t nnz = 0;
};

// ---- routines called by name ----
// An argument of a flat call. Whole numbers and pointers go in the integer registers and stack slots, floating ones in the vector registers, each class in its
// own order (the System V x86-64 and the AArch64 conventions), so one function type calls them all: `ints` 8-byte slots, `reals` 8-byte registers (a float
// in the low half).
enum FlatKind : uint8_t {
  kInt,        // v
  kTensor,     // the address of tensor v (0: absent)
  kF32, kF64,  // d
  kWork,       // the workspace on the card
  kWorkCount,  // its size as the size call gave it
  kHostWork, kHostBytes,   // the workspace on the host and its size (64-bit entry points)
  kParams,     // cuSOLVER's parameter object
  kOutCount,   // (size calls) where the size is written: an int
  kOutBytes, kOutHostBytes,   // (size calls) size_t
  kJacobi,     // a gesvdjInfo made for the call from Flat::jacobi
  kHostOut,    // an int the library writes on the host
  kMatDescr,   // (round 36 part W7) a cusparseMatDescr_t of the card's: v is type | fill << 4 | diagonal << 8 | base << 12
};
struct FlatArg {
  FlatKind k = kInt;
  int64_t v = 0;
  double d = 0;
};
inline FlatArg fi(int64_t v) { return {kInt, v, 0}; }
inline FlatArg ft(int64_t tensor) { return {kTensor, tensor, 0}; }
inline FlatArg fk(FlatKind k) { return {k, 0, 0}; }
struct Flat {
  int64_t blas_ws = -1;   // kL2Blas: the program's handle's workspace (round 36, patch 0189, LibCall::ws)
  std::string name, size_name;           // size_name "": no workspace
  std::vector<FlatArg> args, size_args;  // after the handle
  int64_t elem = 1;                      // bytes of a unit of an int size
  double jacobi_tol = 0;                 // kJacobi: the tolerance (0: the library's own), sweeps (0) and whether the values are sorted
  int jacobi_sweeps = 0, jacobi_sort = 1;
  bool device_results = false;           // cuBLAS: scalars and results are in the card's memory (CUBLAS_POINTER_MODE_DEVICE)
};
inline constexpr int kFlatInts = 22, kFlatReals = 4;
struct FlatSlots {
  int64_t ints[kFlatInts] = {};
  double reals[kFlatReals] = {};
};
// The slots of a call: `value(arg)` gives the integer of the kinds that need the runtime. False: too many arguments.
template <class Value>
inline bool flat_slots(const std::vector<FlatArg>& a, void* handle, Value&& value, FlatSlots* s) {
  int n = 0, r = 0;
  s->ints[n++] = static_cast<int64_t>(reinterpret_cast<intptr_t>(handle));
  for (const FlatArg& x : a) {
    if (x.k == kF32 || x.k == kF64) {
      if (r == kFlatReals) return false;
      if (x.k == kF64) {
        s->reals[r++] = x.d;
      } else {
        const float f = static_cast<float>(x.d);
        s->reals[r] = 0;
        std::memcpy(&s->reals[r++], &f, 4);
      }
      continue;
    }
    if (n == kFlatInts) return false;
    s->ints[n++] = x.k == kInt ? x.v : value(x);
  }
  return true;
}
inline int flat_call(void* fn, const FlatSlots& s) {
  using I = int64_t;
  const auto f = reinterpret_cast<int (*)(I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, double, double, double, double)>(fn);
  const int64_t* i = s.ints;
  return f(i[0], i[1], i[2], i[3], i[4], i[5], i[6], i[7], i[8], i[9], i[10], i[11], i[12], i[13], i[14], i[15], i[16], i[17], i[18], i[19], i[20], i[21], s.reals[0], s.reals[1],
           s.reals[2], s.reals[3]);
}

}  // namespace vgpu::hostgpu::r36lm
