// The program run_host_gpu_multi_stub.sh runs (docs/perf-design/12-host-gpu-turbo.md section 17): kernels on several simulated devices, for turbo mode on a machine
// with several cards (the stand-in driver reports as many as the script says). `bump` adds 1 to four ints; the stand-in card does the same to the first four ints
// of a launch's first pointer, so a launch that went to a card and one the simulator ran leave the same bytes, and any mix-up of memory between devices, cards or
// the simulator shows in what the program prints (which must not depend on the mode).
//   dp        every device in turn: 4 ints set from the host, 3 launches of `bump`, read back and printed.
//   copy      device 0: set, one bump; cudaMemcpyPeer to device 1 (no peer access enabled: the runtime copies through memory the simulator holds); two bumps on
//             device 1; read back. The card's bump on device 0 must reach the copy: the simulator pulls it from card 0 first.
//   peerptr   device 1 launches `bump` on device 0's pointer with no peer access: the simulator's invalid-pointer error, and the launch never reaches a card
//             (the card has only its own window; an access outside it is a fault, which kills every context of the process).
//   peeron    peer access enabled between devices 0 and 1 (the simulated machine's profile allows it), then the bumps of `dp` on both: launches on devices
//             linked by peer access stay in the simulator (MemoryManager::card_blocker).
//   solo      one device (run with one simulated device): three launches and a read-back. Round 26: queued, waited for at the read-back (VGPU_HOST_GPU_QUEUE=0: each).
//   home      one device (round 26, patch 0064): three launches, a read-back, the host's own write, two more launches, a read-back: the queue is waited for at
//             each read-back and the host's write reaches the card's next launch.
//   mixed     `dp`, then a program-level cudaMemcpyPeer from the LAST device to device 0 and one more bump on device 0: the last device may be the one with no card.
//   copy2     (round 28 part Z, patch 0082) devices 0 and 1: a copy from a buffer only the host wrote (before any launch: the simulator's copy), a copy
//             from a buffer card 0 computed into one device 1 never launched on (in part: its chunk is pushed first), a copy back from card 1 to card 0
//             (cudaMemcpy device to device), bumps after each; read back.
//   p2p       (patch 0082) peer access enabled between devices 0 and 1, then what Pantheon's p2p_thrasher does: a buffer on each, a bump on device 0, then
//             three rounds of copy 0 -> 1, bump on 1, copy 1 -> 0, bump on 0 (cudaMemcpyPeerAsync and cudaMemcpy across devices); read back.
//   p2pptr    (patch 0082) peer access enabled, device 1 launches `bump` on device 0's pointer (valid with peer access): the launch must stay in the
//             simulator under VGPU_HOST_GPU_MULTI2_PEER=trust too (the argument names another device's memory).
//   p2pload   (round 34 part E, patch 0131) peer access enabled, device 0 launches `bump_via` on a pointer it reads from its own memory: under
//             VGPU_HOST_GPU_MULTIPOLICY the kernel's address check refuses it (an address read from memory could be the peer's), so it stays in the simulator.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

__global__ void bump(int* p, int n) {
  const int i = threadIdx.x;
  if (i < n) p[i] += 1;
}

// (round 28 part O) `bump` with a trap the card can report: a kernel that can trap is sent to the card, and its failure there is the launch's.
__global__ void bump_trap(int* p, int n, int fire) {
  const int i = threadIdx.x;
  if (fire && i == 3) __trap();
  if (i < n) p[i] += 1;
}
// (round 34 part E, patch 0131) `bump` through a pointer read from memory: the address check of VGPU_HOST_GPU_MULTIPOLICY refuses it behind a peer link.
__global__ void bump_via(int* const* pp, int n) {
  const int i = threadIdx.x;
  if (i < n) (*pp)[i] += 1;
}
static int g_n = 0;
static void show(const char* tag, int d, const int* v) { std::printf("%s dev %d: %d %d %d %d\n", tag, d, v[0], v[1], v[2], v[3]); }
static int* make(int d, int base) {
  int* p = nullptr;
  cudaSetDevice(d);
  cudaMalloc(&p, 64 * sizeof(int));
  int h[4] = {base, base + 10, base + 20, base + 30};
  cudaMemcpy(p, h, sizeof h, cudaMemcpyHostToDevice);
  return p;
}
static void read_back(const char* tag, int d, int* p) {
  int h[4] = {};
  cudaSetDevice(d);
  cudaDeviceSynchronize();
  cudaMemcpy(h, p, sizeof h, cudaMemcpyDeviceToHost);
  show(tag, d, h);
}

int main(int argc, char** argv) {
  int* buf[8] = {};
  const char* mode = argc > 1 ? argv[1] : "dp";
  cudaGetDeviceCount(&g_n);
  std::printf("devices %d\n", g_n);
  if (!std::strcmp(mode, "solo")) {   // one device, the usual program: three launches, read back
    buf[0] = make(0, 5);
    for (int i = 0; i < 3; ++i) bump<<<1, 32>>>(buf[0], 4);
    read_back("solo", 0, buf[0]);
    return 0;
  }
  if (!std::strcmp(mode, "home")) {   // round 26: queued launches, the host's reads and writes between them
    buf[0] = make(0, 5);
    for (int i = 0; i < 3; ++i) bump<<<1, 32>>>(buf[0], 4);
    read_back("home", 0, buf[0]);
    const int h[4] = {100, 200, 300, 400};
    cudaMemcpy(buf[0], h, sizeof h, cudaMemcpyHostToDevice);
    for (int i = 0; i < 2; ++i) bump<<<1, 32>>>(buf[0], 4);
    read_back("home", 0, buf[0]);
    return 0;
  }
  if (!std::strcmp(mode, "many")) {
    // Round 28 part O (patch 0071): one device, several allocations, launches on some of them with the host's reads, writes, a free and a new allocation in
    // between: every read-back must see each card launch made before it (an allocation whose marks were missed would give the simulator's stale bytes).
    int* b[8] = {};
    for (int i = 0; i < 8; ++i) b[i] = make(0, 1000 * i);
    for (int round = 0; round < 6; ++round) {
      for (int i = 0; i < 8; ++i)
        if ((i + round) % 3 != 0) bump<<<1, 32>>>(b[i], 4);
      read_back("many", 0, b[round % 8]);
      read_back("many", 0, b[(round + 5) % 8]);
      const int h[4] = {7 * round, 7 * round + 1, 7 * round + 2, 7 * round + 3};
      cudaMemcpy(b[(round + 2) % 8], h, sizeof h, cudaMemcpyHostToDevice);
      bump<<<1, 32>>>(b[(round + 2) % 8], 4);
      bump<<<1, 32>>>(b[(round + 2) % 8], 4);
      if (round == 2) {
        cudaFree(b[6]);
        b[6] = make(0, 6500);
      }
      if (round == 4) cudaMemset(b[1], 0, 16);
    }
    for (int i = 0; i < 8; ++i) read_back("many end", 0, b[i]);
    return 0;
  }
  if (!std::strcmp(mode, "qfail") || !std::strcmp(mode, "qfire")) {
    // Round 28 part O: a queued launch that fails. `qfire`: the second launch traps (the simulator, mode off). `qfail`: no launch traps, and the stand-in card
    // is told to fail the wait after them (STUB_SYNC_FAIL=719). The program must see the same errors at the same calls either way.
    buf[0] = make(0, 5);
    const int fire = !std::strcmp(mode, "qfire");
    bump_trap<<<1, 32>>>(buf[0], 4, 0);
    bump_trap<<<1, 32>>>(buf[0], 4, fire);
    const cudaError_t s1 = cudaDeviceSynchronize();
    const cudaError_t last = cudaGetLastError();
    const cudaError_t s2 = cudaDeviceSynchronize();
    int h[4] = {};
    const cudaError_t copy = cudaMemcpy(h, buf[0], sizeof h, cudaMemcpyDeviceToHost);
    int* more = nullptr;
    const cudaError_t later = cudaMalloc(&more, 64);
    std::printf("queued failure: sync=%s last=%s sync_again=%s copy=%s later=%s\n", cudaGetErrorName(s1), cudaGetErrorName(last), cudaGetErrorName(s2),
                cudaGetErrorName(copy), cudaGetErrorName(later));
    return 0;
  }
  if (g_n < 2) return 0;
  if (!std::strcmp(mode, "dp") || !std::strcmp(mode, "mixed") || !std::strcmp(mode, "peeron")) {
    if (!std::strcmp(mode, "peeron")) {
      cudaSetDevice(0);
      std::printf("enable 0->1: %s\n", cudaGetErrorName(cudaDeviceEnablePeerAccess(1, 0)));
      cudaSetDevice(1);
      std::printf("enable 1->0: %s\n", cudaGetErrorName(cudaDeviceEnablePeerAccess(0, 0)));
    }
    const int n = g_n < 8 ? g_n : 8;
    for (int d = 0; d < n; ++d) buf[d] = make(d, d * 100);
    for (int round = 0; round < 3; ++round)
      for (int d = 0; d < n; ++d) {
        cudaSetDevice(d);
        bump<<<1, 32>>>(buf[d], 4);
      }
    for (int d = 0; d < n; ++d) read_back("dp", d, buf[d]);
    if (!std::strcmp(mode, "mixed")) {
      cudaMemcpyPeer(buf[0], 0, buf[n - 1], n - 1, 4 * sizeof(int));
      cudaSetDevice(0);
      bump<<<1, 32>>>(buf[0], 4);
      read_back("mixed", 0, buf[0]);
    }
  } else if (!std::strcmp(mode, "copy")) {
    buf[0] = make(0, 10);
    buf[1] = make(1, 500);
    cudaSetDevice(0);
    bump<<<1, 32>>>(buf[0], 4);
    cudaDeviceSynchronize();
    std::printf("peer copy: %s\n", cudaGetErrorName(cudaMemcpyPeer(buf[1], 1, buf[0], 0, 4 * sizeof(int))));
    cudaSetDevice(1);
    bump<<<1, 32>>>(buf[1], 4);
    bump<<<1, 32>>>(buf[1], 4);
    read_back("copy", 1, buf[1]);
    read_back("copy", 0, buf[0]);
  } else if (!std::strcmp(mode, "copy2")) {
    buf[0] = make(0, 10);    // card 0 computes it
    buf[1] = make(1, 500);   // device 1: only the host wrote it, nothing of it on card 1 when the first copy comes
    buf[2] = make(0, 70);    // device 0: only the host wrote it (its copy is the simulator's)
    buf[3] = make(1, 900);
    // (before any launch on device 0: buf[2] is the simulator's alone, so this copy is the simulator's)
    std::printf("copy 0->1 host only: %s\n", cudaGetErrorName(cudaMemcpyPeer(buf[3], 1, buf[2], 0, 4 * sizeof(int))));
    cudaSetDevice(0);
    bump<<<1, 32>>>(buf[0], 4);
    cudaDeviceSynchronize();
    std::printf("copy 0->1: %s\n", cudaGetErrorName(cudaMemcpyPeer(buf[1], 1, buf[0], 0, 4 * sizeof(int))));
    cudaSetDevice(1);
    bump<<<1, 32>>>(buf[1], 4);
    bump<<<1, 32>>>(buf[1], 4);
    bump<<<1, 32>>>(buf[3], 4);
    cudaDeviceSynchronize();
    std::printf("copy 1->0: %s\n", cudaGetErrorName(cudaMemcpy(buf[0], buf[1], 4 * sizeof(int), cudaMemcpyDeviceToDevice)));
    cudaSetDevice(0);
    bump<<<1, 32>>>(buf[0], 4);
    read_back("copy2", 0, buf[0]);
    read_back("copy2", 1, buf[1]);
    read_back("copy2", 0, buf[2]);
    read_back("copy2", 1, buf[3]);
  } else if (!std::strcmp(mode, "p2pload")) {
    cudaSetDevice(0);
    std::printf("enable 0->1: %s\n", cudaGetErrorName(cudaDeviceEnablePeerAccess(1, 0)));
    cudaSetDevice(1);
    std::printf("enable 1->0: %s\n", cudaGetErrorName(cudaDeviceEnablePeerAccess(0, 0)));
    buf[0] = make(0, 20);
    buf[1] = make(1, 800);
    int** pp = nullptr;
    cudaSetDevice(0);
    cudaMalloc(&pp, sizeof(int*));
    cudaMemcpy(pp, &buf[0], sizeof(int*), cudaMemcpyHostToDevice);
    bump<<<1, 32>>>(buf[0], 4);
    bump_via<<<1, 32>>>(pp, 4);
    bump<<<1, 32>>>(buf[0], 4);
    read_back("p2pload", 0, buf[0]);
    cudaSetDevice(1);
    bump<<<1, 32>>>(buf[1], 4);
    read_back("p2pload", 1, buf[1]);
  } else if (!std::strcmp(mode, "p2p") || !std::strcmp(mode, "p2pptr")) {
    cudaSetDevice(0);
    std::printf("enable 0->1: %s\n", cudaGetErrorName(cudaDeviceEnablePeerAccess(1, 0)));
    cudaSetDevice(1);
    std::printf("enable 1->0: %s\n", cudaGetErrorName(cudaDeviceEnablePeerAccess(0, 0)));
    buf[0] = make(0, 20);
    buf[1] = make(1, 800);
    if (!std::strcmp(mode, "p2pptr")) {
      cudaSetDevice(1);
      bump<<<1, 32>>>(buf[0], 4);   // device 0's memory, through peer access
      std::printf("peer launch: %s / %s\n", cudaGetErrorName(cudaGetLastError()), cudaGetErrorName(cudaDeviceSynchronize()));
      read_back("p2pptr", 0, buf[0]);
      return 0;
    }
    cudaStream_t st = nullptr;
    cudaSetDevice(0);
    cudaStreamCreate(&st);
    bump<<<1, 32>>>(buf[0], 4);
    cudaDeviceSynchronize();
    for (int round = 0; round < 3; ++round) {
      cudaSetDevice(0);
      cudaMemcpyPeerAsync(buf[1], 1, buf[0], 0, 4 * sizeof(int), st);
      cudaStreamSynchronize(st);
      cudaSetDevice(1);
      bump<<<1, 32>>>(buf[1], 4);
      cudaDeviceSynchronize();
      cudaSetDevice(0);
      cudaMemcpy(buf[0], buf[1], 4 * sizeof(int), cudaMemcpyDefault);
      bump<<<1, 32>>>(buf[0], 4);
      cudaDeviceSynchronize();
    }
    cudaSetDevice(0);
    cudaStreamDestroy(st);
    read_back("p2p", 0, buf[0]);
    read_back("p2p", 1, buf[1]);
  } else if (!std::strcmp(mode, "peerptr")) {
    buf[0] = make(0, 7);
    buf[1] = make(1, 9);   // (device 1 holds live memory of its own, so a launch on it has a window to be sent in)
    cudaSetDevice(1);
    bump<<<1, 32>>>(buf[0], 4);
    std::printf("peer pointer launch: %s / %s\n", cudaGetErrorName(cudaGetLastError()), cudaGetErrorName(cudaDeviceSynchronize()));
  }
  return 0;
}
