// Our own small rocBLAS driver: sgemm, dgemm, hgemm-ex (f16), gemv, dot, axpy, trsm; prints hashes of results.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cstring>
static uint64_t H(const void*p,size_t n){ uint64_t h=1469598103934665603ull; const uint8_t*b=(const uint8_t*)p; for(size_t i=0;i<n;i++){h^=b[i];h*=1099511628211ull;} return h; }
int main(){ rocblas_handle h; rocblas_create_handle(&h); const int n=64; srand(1);
 std::vector<float> A(n*n),B(n*n),C(n*n); for(auto&x:A)x=(rand()%2001-1000)/512.f; for(auto&x:B)x=(rand()%2001-1000)/512.f;
 float *dA,*dB,*dC; hipMalloc(&dA,n*n*4); hipMalloc(&dB,n*n*4); hipMalloc(&dC,n*n*4); hipMemcpy(dA,A.data(),n*n*4,hipMemcpyHostToDevice); hipMemcpy(dB,B.data(),n*n*4,hipMemcpyHostToDevice);
 float al=1,be=0; rocblas_status s=rocblas_sgemm(h,rocblas_operation_none,rocblas_operation_none,n,n,n,&al,dA,n,dB,n,&be,dC,n); hipMemcpy(C.data(),dC,n*n*4,hipMemcpyDeviceToHost);
 printf("sgemm st=%d hash=%016lx c0=%a c1=%a\n",(int)s,H(C.data(),n*n*4),C[0],C[n*n-1]);
 std::vector<double> dA_(n*n),dB_(n*n),dC_(n*n); for(int i=0;i<n*n;i++){dA_[i]=A[i];dB_[i]=B[i];} double *a2,*b2,*c2; hipMalloc(&a2,n*n*8); hipMalloc(&b2,n*n*8); hipMalloc(&c2,n*n*8); hipMemcpy(a2,dA_.data(),n*n*8,hipMemcpyHostToDevice); hipMemcpy(b2,dB_.data(),n*n*8,hipMemcpyHostToDevice);
 double ad=1,bd=0; s=rocblas_dgemm(h,rocblas_operation_none,rocblas_operation_none,n,n,n,&ad,a2,n,b2,n,&bd,c2,n); hipMemcpy(dC_.data(),c2,n*n*8,hipMemcpyDeviceToHost);
 printf("dgemm st=%d hash=%016lx c0=%a\n",(int)s,H(dC_.data(),n*n*8),dC_[0]);
 std::vector<_Float16> hA(n*n),hB(n*n),hC(n*n); for(int i=0;i<n*n;i++){hA[i]=(_Float16)A[i];hB[i]=(_Float16)B[i];} _Float16 *a3,*b3,*c3; hipMalloc(&a3,n*n*2); hipMalloc(&b3,n*n*2); hipMalloc(&c3,n*n*2); hipMemcpy(a3,hA.data(),n*n*2,hipMemcpyHostToDevice); hipMemcpy(b3,hB.data(),n*n*2,hipMemcpyHostToDevice);
 float a1=1,b1=0; s=rocblas_gemm_ex(h,rocblas_operation_none,rocblas_operation_none,n,n,n,&a1,a3,rocblas_datatype_f16_r,n,b3,rocblas_datatype_f16_r,n,&b1,c3,rocblas_datatype_f16_r,n,c3,rocblas_datatype_f16_r,n,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0); hipMemcpy(hC.data(),c3,n*n*2,hipMemcpyDeviceToHost);
 printf("hgemm_ex(f32 acc) st=%d hash=%016lx\n",(int)s,H(hC.data(),n*n*2));
 float *dx,*dy; hipMalloc(&dx,4096*4); hipMalloc(&dy,4096*4); std::vector<float> x(4096),y(4096); for(int i=0;i<4096;i++){x[i]=(i%17)*0.25f-2;y[i]=(i%13)*0.5f-3;} hipMemcpy(dx,x.data(),16384,hipMemcpyHostToDevice); hipMemcpy(dy,y.data(),16384,hipMemcpyHostToDevice);
 float r; rocblas_sdot(h,4096,dx,1,dy,1,&r); printf("sdot %a\n",r); rocblas_saxpy(h,4096,&al,dx,1,dy,1); hipMemcpy(y.data(),dy,16384,hipMemcpyDeviceToHost); printf("saxpy hash=%016lx\n",H(y.data(),16384));
 rocblas_snrm2(h,4096,dx,1,&r); printf("snrm2 %a\n",r); rocblas_sasum(h,4096,dx,1,&r); printf("sasum %a\n",r);
 s=rocblas_sgemv(h,rocblas_operation_none,n,n,&al,dA,n,dx,1,&be,dy,1); hipMemcpy(y.data(),dy,256,hipMemcpyDeviceToHost); printf("sgemv st=%d hash=%016lx\n",(int)s,H(y.data(),256));
 printf("done\n"); }
