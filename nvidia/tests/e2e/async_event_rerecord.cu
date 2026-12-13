// An event that is recorded again while a stream is still waiting on its earlier record (the pattern of a multi-slab time
// stepper that records the same events every step).
//
// cudaStreamWaitEvent captures the event's most recent record at the time of the call. A record made afterwards is not
// something the wait has to see complete. Waiting on the event's whole state instead (every record still queued) lets a
// stream wait on work that sits behind other waits, and a ring of streams that do this deadlock: cudaStreamSynchronize
// never returns. Every check here is also what a card does, so each is a fact about CUDA, not about this simulator.
#include <cuda_runtime.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;
static int failures = 0;
static void check(bool ok, const char* what) {
  std::printf("%-4s %s\n", ok ? "ok" : "FAIL", what);
  std::fflush(stdout);
  if (!ok) ++failures;
}
static void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

struct Gate { std::atomic<bool> release{false}; };
static void CUDART_CB wait_gate(void* p) {   // a host function that holds its stream until released (20 s safety net)
  Gate* g = static_cast<Gate*>(p);
  const auto t0 = clk::now();
  while (!g->release && clk::now() - t0 < std::chrono::seconds(20)) sleep_ms(1);
}
static void CUDART_CB mark(void* p) { *static_cast<std::atomic<bool>*>(p) = true; }

__global__ void fill(float* p, int n, float v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v + i;
}

// A wait follows the record that was the newest when it was issued, not the later records of the same event.
static void snapshot() {
  cudaStream_t a, b;
  cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking);
  cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking);
  cudaEvent_t e;
  cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
  Gate g1, g2;
  std::atomic<bool> marked{false};
  cudaLaunchHostFunc(a, wait_gate, &g1);
  cudaEventRecord(e, a);                     // record 1: behind gate 1
  cudaStreamWaitEvent(b, e, 0);              // waits for record 1
  cudaLaunchHostFunc(b, mark, &marked);
  cudaLaunchHostFunc(a, wait_gate, &g2);
  cudaEventRecord(e, a);                     // record 2: behind gate 2, which stays closed
  g1.release = true;
  const auto t0 = clk::now();
  while (!marked && clk::now() - t0 < std::chrono::seconds(5)) sleep_ms(1);
  check(marked, "a wait finishes with the record it was issued against while a later re-record is still pending");
  g2.release = true;
  cudaDeviceSynchronize();
  cudaStreamDestroy(a);
  cudaStreamDestroy(b);
  cudaEventDestroy(e);
}

// The step loop of a multi-slab stepper on busy streams: kernels and a record, then waits and neighbour copies and a
// record, then waits and kernels, step after step on the same events.
static void ring(int K, int steps) {
  const int n = 4096;
  std::vector<cudaStream_t> st(K);
  std::vector<cudaEvent_t> upd(K), cpy(K);
  std::vector<float*> P(K);
  std::vector<Gate> gate(K);
  for (int k = 0; k < K; ++k) {
    cudaStreamCreateWithFlags(&st[k], cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&upd[k], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&cpy[k], cudaEventDisableTiming);
    cudaMalloc(&P[k], n * sizeof(float));
    cudaLaunchHostFunc(st[k], wait_gate, &gate[k]);   // keeps every stream busy while the host issues all the steps
  }
  for (int it = 0; it < steps; ++it) {
    for (int k = 0; k < K; ++k) {
      fill<<<n / 256, 256, 0, st[k]>>>(P[k], n, 1.f);
      cudaEventRecord(upd[k], st[k]);
    }
    for (int k = 0; k < K; ++k) {
      if (k > 0) {
        cudaStreamWaitEvent(st[k], upd[k - 1], 0);
        cudaMemcpyPeerAsync(P[k - 1], 0, P[k], 0, 64 * sizeof(float), st[k]);
      }
      if (k + 1 < K) {
        cudaStreamWaitEvent(st[k], upd[k + 1], 0);
        cudaMemcpyPeerAsync(P[k + 1], 0, P[k], 0, 64 * sizeof(float), st[k]);
      }
      cudaEventRecord(cpy[k], st[k]);
    }
    for (int k = 0; k < K; ++k) {
      if (k > 0) cudaStreamWaitEvent(st[k], cpy[k - 1], 0);
      if (k + 1 < K) cudaStreamWaitEvent(st[k], cpy[k + 1], 0);
      fill<<<n / 256, 256, 0, st[k]>>>(P[k], n, 2.f);
    }
  }
  for (int k = 0; k < K; ++k) gate[k].release = true;
  std::atomic<bool> done{false};
  std::thread sync([&] {
    for (int k = 0; k < K; ++k) cudaStreamSynchronize(st[k]);
    done = true;
  });
  const auto t0 = clk::now();
  while (!done && clk::now() - t0 < std::chrono::seconds(30)) sleep_ms(5);
  char what[96];
  std::snprintf(what, sizeof what, "%d streams, %d steps of re-recorded events synchronize", K, steps);
  check(done, what);
  if (!done) { std::fflush(stdout); _exit(1); }   // the synchronizing thread would never join
  sync.join();
  for (int k = 0; k < K; ++k) { cudaStreamDestroy(st[k]); cudaEventDestroy(upd[k]); cudaEventDestroy(cpy[k]); cudaFree(P[k]); }
}

int main() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { std::printf("SKIP: no device\n"); return 0; }
  cudaSetDevice(0);
  snapshot();
  ring(2, 4);
  ring(3, 6);
  std::printf(failures ? "FAILED\n" : "ALL OK\n");
  return failures ? 1 : 0;
}
