// Round 39 part f (patch 0246, docs/frameworks-r39.md): VGPU_HOST_GPU_LTROW=1 (off when not set): a cublasLtMatmul whose A or B is in row order (CUBLASLT_ORDER_ROW)
// goes to the card's cuBLASLt like one in column order. XLA describes the transposed operand of a gradient's product so; without the switch the host computes it.
// C and D stay in column order: a bias goes by D's rows.
// No driver and no runtime in this header (tests/unit/test_turbo_ltrow_r39.cpp).
#pragma once

#include <cstdint>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r39lr {

inline bool on_value(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool on() {
  static const bool v = on_value(r28_env("VGPU_HOST_GPU_LTROW"));
  return v;
}

// A matrix as its memory has it: `lines` runs of `run` elements, each ld elements after the one before. In column order a run is a column, in row order a row.
struct Lines {
  uint64_t run = 0, lines = 0;
};
constexpr Lines lines_of(bool row_order, uint64_t rows, uint64_t cols) { return row_order ? Lines{cols, rows} : Lines{rows, cols}; }

// Whether an operand's order may go to the card: column order always, row order (1) for A and B with the switch.
constexpr bool order_goes(int order, bool input, bool sw) { return order == 0 || (order == 1 && input && sw); }

}  // namespace vgpu::hostgpu::r39lr
