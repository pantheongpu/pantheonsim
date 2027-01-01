// Loads a code object with hipModuleLoad and runs the kernels natively on the AMD GPU.
// Writes the inputs and the raw outputs of every case to files so the lifted PTX run on an
// NVIDIA GPU can be compared byte for byte (same inputs, same launch geometry).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#define CK(x) do{hipError_t e=(x); if(e!=hipSuccess){fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(e)); exit(2);}}while(0)
static std::string od;
static void dump(const char* name, const void* p, size_t n){
  std::string path = od + "/" + name; FILE* f = fopen(path.c_str(), "wb"); fwrite(p, 1, n, f); fclose(f);
}
int main(int argc,char**argv){
  const char* co=argv[1]; od=argv[2];
  hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr,0)); printf("device: %s %s warp=%d\n",pr.name,pr.gcnArchName,pr.warpSize);
  hipModule_t m; CK(hipModuleLoad(&m,co));
  const int N=100003;               // deliberately not a multiple of 32 or 256
  std::vector<float> a(N),b(N);
  for(int i=0;i<N;i++){ a[i]=(float)(i%977)*0.37f-11.f; b[i]=(float)(i%131)*1.13f+0.5f; }
  dump("in_a.bin",a.data(),N*4); dump("in_b.bin",b.data(),N*4);
  float *da,*db,*dc; CK(hipMalloc(&da,N*4));CK(hipMalloc(&db,N*4));CK(hipMalloc(&dc,N*4));
  CK(hipMemcpy(da,a.data(),N*4,hipMemcpyHostToDevice));CK(hipMemcpy(db,b.data(),N*4,hipMemcpyHostToDevice));
  hipFunction_t f; CK(hipModuleGetFunction(&f,m,"vector_add"));
  struct VA { int n, grid, block; const char* name; } cases[] = {
    {N, (N+255)/256, 256, "vector_add_n100003_b256"},
    {N, (N+99)/100, 100, "vector_add_n100003_b100"},      // partial last wave in every block
    {40, 4, 256, "vector_add_n40_g4_b256"},                // whole waves/blocks skipped by s_cbranch_execz
    {1, 1, 1, "vector_add_n1_b1"},                         // one live lane
  };
  for (auto& c : cases) {
    std::vector<float> o(N, -1.f);                         // sentinel: untouched elements stay -1
    CK(hipMemcpy(dc,o.data(),N*4,hipMemcpyHostToDevice));
    int n=c.n; void* args[]={&da,&db,&dc,&n};
    CK(hipModuleLaunchKernel(f,c.grid,1,1,c.block,1,1,0,0,args,nullptr));
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(o.data(),dc,N*4,hipMemcpyDeviceToHost));
    dump((std::string(c.name)+".bin").c_str(),o.data(),N*4);
    printf("%s: c[0]=%g c[n-1]=%g\n",c.name,o[0],o[c.n-1]);
  }
  hipFunction_t g; CK(hipModuleGetFunction(&g,m,"block_sum"));
  struct BS { int n, grid; const char* name; } bcases[] = {
    {N, 37, "block_sum_n100003_g37"}, {N, 400, "block_sum_n100003_g400"}, {1000, 3, "block_sum_n1000_g3"} };
  for (auto& c : bcases) {
    std::vector<float> o(c.grid, -1.f); float* dout; CK(hipMalloc(&dout,c.grid*4));
    CK(hipMemcpy(dout,o.data(),c.grid*4,hipMemcpyHostToDevice));
    int n=c.n; void* a2[]={&da,&dout,&n};
    CK(hipModuleLaunchKernel(g,c.grid,1,1,256,1,1,0,0,a2,nullptr));
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(o.data(),dout,c.grid*4,hipMemcpyDeviceToHost));
    dump((std::string(c.name)+".bin").c_str(),o.data(),c.grid*4);
    printf("%s: o[0]=%g o[last]=%g\n",c.name,o[0],o[c.grid-1]);
    CK(hipFree(dout));
  }
  // mix: per-lane divergent loop trip counts
  hipFunction_t h; CK(hipModuleGetFunction(&h,m,"mix"));
  std::vector<int> xin(N); for(int i=0;i<N;i++) xin[i]=(int)(((unsigned)i*2654435761u)>>16)%4000-500;
  dump("in_x.bin",xin.data(),N*4);
  int* dx; float* df; int* di; CK(hipMalloc(&dx,N*4));CK(hipMalloc(&df,N*4));CK(hipMalloc(&di,N*4));
  CK(hipMemcpy(dx,xin.data(),N*4,hipMemcpyHostToDevice));
  struct MX { int n, grid, block; const char* name; } mcases[] = {
    {N,(N+255)/256,256,"mix_n100003_b256"}, {N,(N+99)/100,100,"mix_n100003_b100"}, {77,3,32,"mix_n77_g3_b32"} };
  for (auto& c : mcases) {
    std::vector<float> of(N,-7.f); std::vector<int> oi(N,-7);
    CK(hipMemcpy(df,of.data(),N*4,hipMemcpyHostToDevice));CK(hipMemcpy(di,oi.data(),N*4,hipMemcpyHostToDevice));
    int n=c.n; float alpha=0.75f; void* a3[]={&dx,&df,&di,&n,&alpha};
    CK(hipModuleLaunchKernel(h,c.grid,1,1,c.block,1,1,0,0,a3,nullptr));
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(of.data(),df,N*4,hipMemcpyDeviceToHost));CK(hipMemcpy(oi.data(),di,N*4,hipMemcpyDeviceToHost));
    dump((std::string(c.name)+".f.bin").c_str(),of.data(),N*4); dump((std::string(c.name)+".i.bin").c_str(),oi.data(),N*4);
    printf("%s: f[1]=%g i[1]=%d\n",c.name,of[1],oi[1]);
  }
  printf("native ok\n");
  return 0;
}
