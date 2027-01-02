// Turbo mode with memory mapped by the program through the virtual memory API (docs/perf-design/12-host-gpu-turbo.md section 25,
// nvidia/tests/e2e/run_host_gpu_vmm_stub.sh): reserve address space, create two 2 MiB handles, map them back to back, grant access, and launch `bump` on the
// mapped memory and on an ordinary allocation (which the simulator places above the reservation). `bump` adds 1 to four ints; the stand-in card does the same to the
// first four ints of the first pointer argument (STUB_CARD_BUMP=1), so the program prints the same lines whether a launch ran on the card or in the simulator, and
// memory the mode did not send, or did not bring back, changes them.
//   map      two bumps on the first mapping, one on the ordinary allocation; both read back.
//   release  the handles are released after mapping (the mappings keep the memory); the same bumps.
//   unmap    a bump, the first mapping is unmapped and its handle mapped again at the end of the reservation, a bump there, read back: the card's bytes
//            reach the handle's memory before the mapping goes.
//   alias    the first handle is mapped at a second address too: the card cannot hold two addresses of one memory, the launches stay in the simulator.
//   export   the first handle is made exportable and exported (IPC): the launches stay.
//   ro       the second mapping is granted read access only: the launches stay.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { std::printf("FAIL %s -> %d\n", #x, static_cast<int>(r_)); return 1; } } while (0)

__global__ void bump(int* p, int n) {
  const int i = threadIdx.x;
  if (i < n) p[i] += 1;
}

static void put(void* d, int base) {
  const int h[4] = {base, base + 10, base + 20, base + 30};
  cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
}
static void show(const char* tag, const void* d) {
  int h[4] = {};
  cudaDeviceSynchronize();
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  std::printf("%s: %d %d %d %d\n", tag, h[0], h[1], h[2], h[3]);
}

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "map";
  const size_t G = 2u << 20;
  cudaFree(0);
  if (!std::strcmp(mode, "churn")) {   // (round 36 part B7, patch 0194: no reservation) allocations that come and go, far more in all than the card holds; three alive
    int* p[3] = {};
    int* const stays = [] { int* s = nullptr; cudaMalloc(&s, 1 << 20); return s; }();
    put(stays, 7);
    for (int i = 0; i < 90; ++i) {
      int*& q = p[i % 3];
      if (q) { show("before the free", q); cudaFree(q); }
      cudaMalloc(&q, (static_cast<size_t>(30 + i % 7) << 20) + 4096 * (i % 5));
      if (i % 4 == 1) {   // (round 37 part F, patch 0200) freed before any launch sees it
        void* g = nullptr;
        cudaMalloc(&g, 9 << 20);
        cudaFree(g);
      }
      put(q, i);
      bump<<<1, 32>>>(q, 4);
      bump<<<1, 32>>>(stays, 4);
    }
    for (int* q : p) show("last", q);
    show("stays", stays);
    return 0;
  }
  CUdeviceptr va = 0;
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  // (a reservation well above what the card is told it holds, for the mode that backs the window range by range)
  const size_t reserve = std::strcmp(mode, "big") ? 8 * G : 2048u << 20;
  CK(cuMemAddressReserve(&va, reserve, 0, 0, 0));
  CUmemGenericAllocationHandle h0 = 0, h1 = 0;
  if (!std::strcmp(mode, "export")) prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  CK(cuMemCreate(&h0, G, &prop, 0));
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
  CK(cuMemCreate(&h1, G, &prop, 0));
  CK(cuMemMap(va, G, 0, h0, 0));
  CK(cuMemMap(va + G, G, 0, h1, 0));
  CUmemAccessDesc rw = {}, ro = {};
  rw.location = prop.location;
  rw.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  ro.location = prop.location;
  ro.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
  CK(cuMemSetAccess(va, G, &rw, 1));
  CK(cuMemSetAccess(va + G, G, std::strcmp(mode, "ro") ? &rw : &ro, 1));
  if (!std::strcmp(mode, "alias")) {
    CK(cuMemMap(va + 4 * G, G, 0, h0, 0));
    CK(cuMemSetAccess(va + 4 * G, G, &rw, 1));
  }
  if (!std::strcmp(mode, "export")) {
    int fd = -1;
    CK(cuMemExportToShareableHandle(&fd, h0, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
  }
  if (!std::strcmp(mode, "release")) {
    CK(cuMemRelease(h0));
    CK(cuMemRelease(h1));
  }
  int* d = nullptr;
  cudaMalloc(&d, 1 << 20);
  int* m = reinterpret_cast<int*>(va);
  put(m, 10);
  put(d, 100);
  bump<<<1, 32>>>(m, 4);
  bump<<<1, 32>>>(m, 4);
  bump<<<1, 32>>>(d, 4);
  show("mapped", m);
  show("plain", d);
  if (!std::strcmp(mode, "unmap")) {
    bump<<<1, 32>>>(m, 4);
    CK(cuMemUnmap(va, G));
    CK(cuMemMap(va + 6 * G, G, 0, h0, 0));
    CK(cuMemSetAccess(va + 6 * G, G, &rw, 1));
    int* n = reinterpret_cast<int*>(va + 6 * G);
    show("remapped", n);
    bump<<<1, 32>>>(n, 4);
    show("remapped", n);
  }
  return 0;
}
