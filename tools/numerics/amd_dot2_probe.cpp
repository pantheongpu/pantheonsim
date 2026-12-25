// v_dot2_f32_f16 (the VOP3P form: d = a.lo*b.lo + a.hi*b.hi + c) and v_dot2c_f32_f16 (the VOP2 form, d += a.lo*b.lo + a.hi*b.hi, written by the compiler as the
// builtin) of the card in this machine on operands read as hex from stdin ("a b c" per line: two packed half pairs and a float's bits): prints "a b c dot2 dot2c".
// hipcc -O2 amd_dot2_probe.cpp -o amd_dot2_probe; ROCR_VISIBLE_DEVICES=<one device> amd_dot2_probe < operands.txt. Our own code.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define OK(x) do{hipError_t e=(x); if(e){fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(e));exit(3);}}while(0)
__global__ void k(const uint32_t* in, uint32_t* out, uint32_t n){
  uint32_t t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=n) return;
  uint32_t a=in[3*t], b=in[3*t+1], c=in[3*t+2], r, r2=c;
  asm volatile("v_dot2_f32_f16 %0, %1, %2, %3":"=v"(r):"v"(a),"v"(b),"v"(c));
  asm volatile("v_dot2c_f32_f16 %0, %1, %2":"+v"(r2):"v"(a),"v"(b));
  out[2*t]=r; out[2*t+1]=r2;
}
int main(){
  std::vector<uint32_t> in; unsigned v; while(scanf("%x",&v)==1) in.push_back(v);
  uint32_t n=in.size()/3; std::vector<uint32_t> out(2*n);
  uint32_t *di,*dout; OK(hipMalloc(&di,n*12)); OK(hipMalloc(&dout,n*8)); OK(hipMemcpy(di,in.data(),n*12,hipMemcpyHostToDevice));
  k<<<(n+63)/64,64>>>(di,dout,n); OK(hipGetLastError()); OK(hipDeviceSynchronize()); OK(hipMemcpy(out.data(),dout,n*8,hipMemcpyDeviceToHost));
  hipDeviceProp_t p; OK(hipGetDeviceProperties(&p,0)); printf("# %s %s\n",p.name,p.gcnArchName);
  for(uint32_t i=0;i<n;i++) printf("%08x %08x %08x %08x %08x\n",in[3*i],in[3*i+1],in[3*i+2],out[2*i],out[2*i+1]);
}
