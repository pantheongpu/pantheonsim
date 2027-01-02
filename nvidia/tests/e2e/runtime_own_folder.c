/* The driver library finds the runtime beside itself, whatever version either is, before one of another version elsewhere on the loader's path: run_runtime_own_folder.sh sets the folders up.
 * A program that links the driver library only. */
#include <stdio.h>
int cuInit(unsigned); int cuDevicePrimaryCtxRetain(void**, int); int cuCtxSetCurrent(void*); int cuGraphCreate(void**, unsigned); int cuStreamCreate(void**, unsigned); int cuStreamBeginCapture_v2(void*, int);
int cuStreamEndCapture(void*, void**);
int main(int argc, char** argv) {
  void *ctx, *g = 0, *st;
  if (cuInit(0) || cuDevicePrimaryCtxRetain(&ctx, 0) || cuCtxSetCurrent(ctx) || cuStreamCreate(&st, 0)) return 2;
  if (argc > 1) printf("graph: %d\n", cuGraphCreate(&g, 0));
  else { const int b = cuStreamBeginCapture_v2(st, 0); printf("capture: %d %d\n", b, cuStreamEndCapture(st, &g)); }
  return 0;
}
