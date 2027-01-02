// Round 39 part f (patch 0246): VGPU_HOST_GPU_LTROW's rules (vgpu/host_gpu_r39_ltrow.hpp).
#include "vgpu/host_gpu_r39_ltrow.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r39lr;

VTEST(ltrow_off_unless_one) {
  VCHECK(!on_value(nullptr));
  VCHECK(!on_value(""));
  VCHECK(!on_value("0"));
  VCHECK(!on_value("11"));
  VCHECK(on_value("1"));
}

VTEST(ltrow_lines_cover_every_element) {
  const uint64_t rows = 5, cols = 3, ld = 7;
  for (bool row : {false, true}) {
    const Lines l = lines_of(row, rows, cols);
    VCHECK_EQ(l.run, row ? cols : rows);
    VCHECK_EQ(l.lines, row ? rows : cols);
    for (uint64_t r = 0; r < rows; ++r)
      for (uint64_t c = 0; c < cols; ++c) {
        const uint64_t at = row ? r * ld + c : c * ld + r;   // (cublaslt_api.cpp's element rule)
        VCHECK(at / ld < l.lines);
        VCHECK(at % ld < l.run);
      }
  }
}

VTEST(ltrow_inputs_only) {
  for (bool sw : {false, true})
    for (bool input : {false, true}) {
      VCHECK(order_goes(0, input, sw));
      VCHECK_EQ(order_goes(1, input, sw), input && sw);
      VCHECK(!order_goes(2, input, sw));
    }
}

VTEST_MAIN
