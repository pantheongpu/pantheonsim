// a CUDA program that runs a kernel, then fork/execs (system) another command and prints the child env
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <sys/wait.h>
__global__ void k(int *p) { p[threadIdx.x] = threadIdx.x * 3; }
int main(int argc, char** argv) {
  int *d; cudaMalloc(&d, 4096); k<<<1, 32>>>(d); cudaDeviceSynchronize();
  int h[32]; cudaMemcpy(h, d, 128, cudaMemcpyDeviceToHost);
  printf("parent sum=%d err=%s MAXCONN=%s\n", h[31], cudaGetErrorString(cudaGetLastError()), getenv("CUDA_DEVICE_MAX_CONNECTIONS") ? getenv("CUDA_DEVICE_MAX_CONNECTIONS") : "(unset)");
  fflush(stdout);
  if (argc > 2) usleep(atoi(argv[2]) * 1000);
  if (argc > 1) { int r = system(argv[1]); printf("system rc=%d\n", r); }
  pid_t p = fork(); if (p == 0) { execlp("sh", "sh", "-c", "echo child MAXCONN=${CUDA_DEVICE_MAX_CONNECTIONS:-unset}", (char*)0); _exit(1); }
  int st; waitpid(p, &st, 0);
  return 0;
}
