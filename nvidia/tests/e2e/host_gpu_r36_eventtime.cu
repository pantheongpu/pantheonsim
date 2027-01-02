// Round 36 part U (patch 0157), for run_host_gpu_r36_eventtime_stub.sh: launches between two events, timed the way triton.testing.do_bench times them
// (record, launches, record, synchronize, elapsed), with timing events of the runtime API, of the driver API, and with events that cannot be timed.
// argv[1] = rt | drv | notime. stdout: what holds whichever side ran the launches; stderr: the time.
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

__global__ void et_touch(unsigned* p, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = (p[i] << 16) | (p[i] >> 16);
}
static bool touch(unsigned* p, int n) {
  for (int k = 0; k < 4; ++k) et_touch<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n);
  return cudaGetLastError() == cudaSuccess;
}

int main(int argc, char** argv) {
  const char* how = argc > 1 ? argv[1] : "rt";
  const int n = 1 << 18;
  unsigned* p = nullptr;
  if (cudaMalloc(&p, size_t{n} * 4) || cudaMemset(p, 1, size_t{n} * 4)) return 1;
  // (the driver starts beside the program: a few launches and a wait first)
  for (int k = 0; k < 8; ++k)
    if (!touch(p, n) || cudaDeviceSynchronize()) return 1;
  float ms = -1;
  if (!std::strcmp(how, "drv")) {
    CUevent a, b;
    if (cuEventCreate(&a, CU_EVENT_DEFAULT) || cuEventCreate(&b, CU_EVENT_DEFAULT)) return 1;
    if (cuEventRecord(a, nullptr) || !touch(p, n) || cuEventRecord(b, nullptr) || cuCtxSynchronize() || cuEventElapsedTime(&ms, a, b)) return 1;
  } else {
    const bool timed = std::strcmp(how, "notime") != 0;
    const unsigned flags = timed ? cudaEventDefault : cudaEventDisableTiming;
    cudaEvent_t a, b;
    if (cudaEventCreateWithFlags(&a, flags) || cudaEventCreateWithFlags(&b, flags)) return 1;
    if (cudaEventRecord(a) || !touch(p, n) || cudaEventRecord(b) || cudaDeviceSynchronize()) return 1;
    const cudaError_t e = cudaEventElapsedTime(&ms, a, b);
    if (timed ? e != cudaSuccess : e != cudaErrorInvalidResourceHandle) { std::printf("elapsed: %s\n", cudaGetErrorName(e)); return 1; }
  }
  unsigned got = 0;
  if (cudaMemcpy(&got, p + n - 1, 4, cudaMemcpyDeviceToHost)) return 1;
  std::printf("eventtime %s value=0x%08x\n", how, got);
  std::fprintf(stderr, "elapsed_ms %.3f\n", ms);
  return 0;
}
