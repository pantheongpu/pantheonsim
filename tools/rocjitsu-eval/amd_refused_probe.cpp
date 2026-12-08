// Our own probe: instructions pantheonsim refuses (amd/README.md, "What the CDNA parts still refuse"), one kernel each, run on the target in this process.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#pragma clang diagnostic ignored "-Winline-asm"
#define K2(NAME, INSTR) __global__ void NAME(const uint32_t*a,const uint32_t*b,uint32_t*o){int i=threadIdx.x; uint32_t r=0xdeadbeef; asm volatile(INSTR : "+v"(r) : "v"(a[i]),"v"(b[i])); o[i]=r;}
#define K1(NAME, INSTR) __global__ void NAME(const uint32_t*a,const uint32_t*b,uint32_t*o){int i=threadIdx.x; uint32_t r=0xdeadbeef; asm volatile(INSTR : "+v"(r) : "v"(a[i])); o[i]=r;}
K1(k_exp_legacy, "v_exp_legacy_f32 %0, %1")
K1(k_log_legacy, "v_log_legacy_f32 %0, %1")
K1(k_screen, "v_screen_partition_4se_b32 %0, %1")
K1(k_clrexcp_dummy, "v_mov_b32 %0, %1\n s_nop 0")
#ifdef GFX950
K2(k_sr_f16, "v_cvt_sr_f16_f32 %0, %1, %2")
K2(k_sr_bf16, "v_cvt_sr_bf16_f32 %0, %1, %2")
K2(k_sr_fp8, "v_cvt_scalef32_sr_fp8_f32 %0, %1, %2, 1.0")
K2(k_minimum3, "v_minimum3_f32 %0, %1, %2, %2")
__global__ void k_ds_tr_b6(const uint32_t*a,const uint32_t*b,uint32_t*o){ __shared__ uint32_t l[256]; int i=threadIdx.x; for(int j=i;j<256;j+=64) l[j]=j*0x01010101u; __syncthreads(); uint32_t r0=0xdeadbeef,r1=0xdeadbeef,r2=0xdeadbeef; asm volatile("ds_read_b96_tr_b6 v[0:2], %3 offset:0\n s_waitcnt lgkmcnt(0)\n v_mov_b32 %0, v0\n v_mov_b32 %1, v1\n v_mov_b32 %2, v2" : "+v"(r0),"+v"(r1),"+v"(r2) : "v"(i*4) : "v0","v1","v2"); o[i]=r0^r1^r2; }
#endif
int main(int c,char**v){ const char*n=c>1?v[1]:""; uint32_t ha[64],hb[64]; float in[8]={0,1,2.5f,-1,1e30f,3e-39f,0.f/0.f,-0.f}; for(int i=0;i<64;i++){ float f=in[i%8]; memcpy(&ha[i],&f,4); hb[i]=0x12345678u*(i+1);} uint32_t*da,*db,*dop; hipMalloc(&da,256); hipMalloc(&db,256); hipMalloc(&dop,256); hipMemcpy(da,ha,256,hipMemcpyHostToDevice); hipMemcpy(db,hb,256,hipMemcpyHostToDevice);
 hipMemset(dop,0xaa,256);
#define RUN(K) if(!strcmp(n,#K)){ hipLaunchKernelGGL(K,dim3(1),dim3(64),0,0,da,db,dop);} else
 RUN(k_exp_legacy) RUN(k_log_legacy) RUN(k_screen)
#ifdef GFX950
 RUN(k_sr_f16) RUN(k_sr_bf16) RUN(k_sr_fp8) RUN(k_minimum3) RUN(k_ds_tr_b6)
#endif
 { printf("unknown\n"); return 2; }
 hipError_t e=hipDeviceSynchronize(); if(e){ printf("%s: sync error %s\n",n,hipGetErrorString(e)); return 1; } uint32_t ho[64]; hipMemcpy(ho,dop,256,hipMemcpyDeviceToHost); printf("%s:",n); for(int i=0;i<16;i++) printf(" %08x",ho[i]); printf("\n"); return 0; }
