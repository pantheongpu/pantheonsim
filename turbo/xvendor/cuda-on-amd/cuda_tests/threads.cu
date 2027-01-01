// Two host threads use the static runtime concurrently (the current context is per thread): each allocates, copies and
// checks, on its own stream. Memory only.
#include <cstdio>
#include <cstring>
#include <pthread.h>
#include <cuda_runtime.h>
static int ok[4];
static void* work(void* arg) {
  long id = (long)arg;
  unsigned char h[1024], r[1024];
  for (int i = 0; i < 1024; i++) h[i] = (unsigned char)(i + 31 * id);
  void* d = nullptr;
  cudaStream_t s;
  if (cudaStreamCreate(&s) != cudaSuccess || cudaMalloc(&d, 1024) != cudaSuccess) return nullptr;
  for (int it = 0; it < 50; it++) {
    cudaMemcpyAsync(d, h, 1024, cudaMemcpyHostToDevice, s);
    memset(r, 0, 1024);
    cudaMemcpyAsync(r, d, 1024, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    if (memcmp(h, r, 1024)) return nullptr;
  }
  cudaFree(d); cudaStreamDestroy(s);
  ok[id] = 1;
  return nullptr;
}
int main() {
  pthread_t t[4];
  for (long i = 0; i < 4; i++) pthread_create(&t[i], nullptr, work, (void*)i);
  for (int i = 0; i < 4; i++) pthread_join(t[i], nullptr);
  for (int i = 0; i < 4; i++) printf("thread %d: %s\n", i, ok[i] ? "ok" : "FAILED");
  printf(ok[0] && ok[1] && ok[2] && ok[3] ? "Test PASSED\n" : "Test FAILED\n");
  return 0;
}
