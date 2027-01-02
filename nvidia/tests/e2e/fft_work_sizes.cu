// The work area a cuFFT plan reports. Programs size their memory by it: CuPy allocates it from its pool.
// The expected figures are what cuFFT 11 reported on an RTX 3080 Ti, with automatic allocation off.
//
// Prints PASS on the last line.
#include <cufft.h>
#include <cstdio>

struct Case { cufftType type; int rank, n0, n1, batch; size_t work; };

int main() {
  const Case cases[] = {
      // Short transforms report no work area.
      {CUFFT_R2C, 1, 16, 0, 1, 0},            {CUFFT_R2C, 1, 1024, 0, 16, 0},
      {CUFFT_C2R, 1, 2048, 0, 128, 0},        {CUFFT_R2C, 2, 1024, 1024, 1, 0},
      {CUFFT_C2C, 1, 16, 0, 1, 0},            {CUFFT_C2C, 1, 243, 0, 942, 0},
      {CUFFT_C2C, 1, 1000, 0, 16, 0},         {CUFFT_C2C, 1, 4096, 0, 128, 0},
      {CUFFT_C2C, 1, 8192, 0, 4, 0},          {CUFFT_C2C, 1, 4093, 0, 2, 0},
      {CUFFT_Z2Z, 1, 2048, 0, 16, 0},         {CUFFT_Z2Z, 1, 8192, 0, 4, 0},
      {CUFFT_C2C, 2, 1024, 1024, 1, 0},       {CUFFT_Z2Z, 2, 64, 4096, 1, 0},
      // Long ones report the size of the data.
      {CUFFT_C2C, 1, 13500, 0, 16, 1728000},  {CUFFT_C2C, 1, 16384, 0, 1, 131072},
      {CUFFT_C2C, 1, 1048576, 0, 1, 8388608}, {CUFFT_Z2Z, 1, 16384, 0, 1, 262144},
      {CUFFT_C2C, 2, 13500, 64, 1, 6912000},  {CUFFT_Z2Z, 2, 4096, 64, 1, 4194304},
  };
  int failed = 0;
  for (const Case& c : cases) {
    int n[2] = {c.n0, c.n1};
    cufftHandle plan;
    size_t made = 1, asked = 1;
    if (cufftCreate(&plan) || cufftSetAutoAllocation(plan, 0) ||
        cufftMakePlanMany(plan, c.rank, n, nullptr, 1, 0, nullptr, 1, 0, c.type, c.batch, &made) ||
        cufftGetSize(plan, &asked) || made != c.work || asked != c.work) {
      printf("FAIL type=0x%x n=%d,%d batch=%d: made %zu, asked %zu, want %zu\n", (int)c.type, c.n0, c.n1,
             c.batch, made, asked, c.work);
      failed = 1;
    }
    cufftDestroy(plan);
  }
  if (!failed) puts("PASS");
  return failed;
}
