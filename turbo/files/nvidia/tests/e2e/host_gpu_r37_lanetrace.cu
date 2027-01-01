// Round 37 part J (patch 0204, docs/qwen4bypass-r37.md): what is read of a program while the launch lane sends its launches: CUPTI callbacks and kernel records switched on and off between
// launches, one launch at a time and in the middle of a batch the books have not got.   host_gpu_r37_lanetrace [launches before the end, then abort()], or: wait <launches>
#include <cuda_runtime.h>
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
__global__ void add(unsigned* p, unsigned a) { p[blockIdx.x * blockDim.x + threadIdx.x] += a; }
static int g_enter, g_exit, g_records;
static void CUPTIAPI on_call(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void* d) {
  const auto* c = static_cast<const CUpti_CallbackData*>(d);
  ++(c->callbackSite == CUPTI_API_ENTER ? g_enter : g_exit);
}
static void CUPTIAPI want(uint8_t** b, size_t* n, size_t* most) {
  *n = 1 << 20, *most = 0;
  *b = static_cast<uint8_t*>(std::aligned_alloc(8, *n));
}
static void CUPTIAPI got(CUcontext, uint32_t, uint8_t* b, size_t, size_t valid) {
  for (CUpti_Activity* r = nullptr; cuptiActivityGetNextRecord(b, valid, &r) == CUPTI_SUCCESS;)
    g_records += r->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || r->kind == CUPTI_ACTIVITY_KIND_KERNEL;
  std::free(b);
}
int main(int argc, char** argv) {
  unsigned* d;
  cudaMalloc(&d, 4096);
  cudaMemset(d, 0, 4096);
  const auto send = [&](int n) {
    for (int i = 0; i < n; ++i) add<<<4, 256>>>(d, 1);
  };
  if (argc > 2 && argv[1][0] == 'w') {   // what another process reads (vgpu smi): after launches nobody waited for, then after a wait
    send(std::atoi(argv[2]));
    std::puts("sent"), std::fflush(stdout), std::getchar();
    cudaDeviceSynchronize();
    std::puts("waited"), std::fflush(stdout), std::getchar();
    return 0;
  }
  send(100);
  for (const int n : {1, 7, 64, 65, 200}) {   // (a subscriber comes in the middle of a batch, and goes)
    CUpti_SubscriberHandle s;
    g_enter = g_exit = 0;
    const int a = cuptiSubscribe(&s, on_call, nullptr), b = cuptiEnableDomain(1, s, CUPTI_CB_DOMAIN_RUNTIME_API);
    send(n);
    const int c = cuptiUnsubscribe(s);
    std::printf("%d launches: %d %d %d, %d calls entered, %d left\n", n, a, b, c, g_enter, g_exit);
    send(n + 3);
  }
  std::printf("activities: %d", cuptiActivityRegisterCallbacks(want, got));
  for (const int n : {1, 30, 100}) {
    const int a = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    send(n);
    cudaDeviceSynchronize();
    cuptiActivityFlushAll(1);
    const int b = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    send(n + 9);
    std::printf(", %d launches: %d %d, %d records so far", n, a, b, g_records);
  }
  std::printf("\n");
  std::fflush(stdout);
  cudaDeviceSynchronize();
  if (argc > 1) {
    send(std::atoi(argv[1]));
    if (argc > 2) std::abort();
    _exit(0);
  }
  std::printf("done\n");
}
