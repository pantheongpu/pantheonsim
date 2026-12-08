// Our own probe: v_rcp/rsq/sqrt/exp/log/sin/cos_f32 on hex operands from stdin, printed as the card file gfx1030.vectors.txt columns.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
__global__ void k(const uint32_t* in, uint32_t* out, uint32_t n){
  uint32_t t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=n) return; uint32_t a=in[t],r[7];
  asm volatile("v_rcp_f32 %0, %1":"=v"(r[0]):"v"(a));
  asm volatile("v_rsq_f32 %0, %1":"=v"(r[1]):"v"(a));
  asm volatile("v_sqrt_f32 %0, %1":"=v"(r[2]):"v"(a));
  asm volatile("v_exp_f32 %0, %1":"=v"(r[3]):"v"(a));
  asm volatile("v_log_f32 %0, %1":"=v"(r[4]):"v"(a));
  asm volatile("v_sin_f32 %0, %1":"=v"(r[5]):"v"(a));
  asm volatile("v_cos_f32 %0, %1":"=v"(r[6]):"v"(a));
  for(int i=0;i<7;i++) out[7*t+i]=r[i];
}
int main(){
  std::vector<uint32_t> in; unsigned v; char buf[256];
  while(fgets(buf,256,stdin)){ if(buf[0]=='#') continue; if(sscanf(buf,"%x",&v)==1) in.push_back(v);}
  uint32_t n=in.size(); std::vector<uint32_t> out(7*n); uint32_t *di,*dout;
  hipMalloc(&di,n*4); hipMalloc(&dout,n*28); hipMemcpy(di,in.data(),n*4,hipMemcpyHostToDevice);
  k<<<(n+63)/64,64>>>(di,dout,n); hipDeviceSynchronize(); hipMemcpy(out.data(),dout,n*28,hipMemcpyDeviceToHost);
  for(uint32_t i=0;i<n;i++){ printf("%08x",in[i]); for(int j=0;j<7;j++) printf(" %08x",out[7*i+j]); printf("\n"); }
}
