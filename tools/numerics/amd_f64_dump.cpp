// Dumps v_rcp_f64, v_rsq_f64, v_sqrt_f64 of the card (one device) for operands base | (i << shift), i = 0..n-1, as little-endian uint64 triples to a file.
// hipcc -O2 amd_f64_dump.cpp -o amd_f64_dump; ROCR_VISIBLE_DEVICES=0 amd_f64_dump <base hex> <shift> <log2 n> <out file>. Our own code.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define OK(x) do{hipError_t e=(x); if(e){fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(e));exit(3);}}while(0)
__global__ void k(uint64_t base, uint32_t shift, uint64_t off, uint32_t n, uint64_t* out){
  uint32_t t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=n) return;
  uint64_t i=off+t; uint64_t op=base|(i<<shift);
  double x=__longlong_as_double((long long)op), a, b, c;
  asm volatile("v_rcp_f64 %0, %1":"=v"(a):"v"(x));
  asm volatile("v_rsq_f64 %0, %1":"=v"(b):"v"(x));
  asm volatile("v_sqrt_f64 %0, %1":"=v"(c):"v"(x));
  out[3*t]=(uint64_t)__double_as_longlong(a); out[3*t+1]=(uint64_t)__double_as_longlong(b); out[3*t+2]=(uint64_t)__double_as_longlong(c);
}
int main(int argc,char**argv){
  if(argc<5){fprintf(stderr,"usage\n");return 2;}
  uint64_t base=strtoull(argv[1],0,16); uint32_t shift=atoi(argv[2]); uint64_t n=1ull<<atoi(argv[3]);
  FILE*f=fopen(argv[4],"wb"); const uint32_t chunk=1u<<22; uint64_t* d; OK(hipMalloc(&d,(size_t)chunk*24)); std::vector<uint64_t> h((size_t)chunk*3);
  for(uint64_t off=0;off<n;off+=chunk){ uint32_t m=(uint32_t)std::min<uint64_t>(chunk,n-off);
    k<<<(m+255)/256,256>>>(base,shift,off,m,d); OK(hipGetLastError()); OK(hipMemcpy(h.data(),d,(size_t)m*24,hipMemcpyDeviceToHost)); fwrite(h.data(),8,(size_t)m*3,f);}
  fclose(f); return 0;}
