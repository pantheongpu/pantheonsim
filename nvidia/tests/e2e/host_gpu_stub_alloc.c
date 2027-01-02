/* cuMemAlloc / cuMemFree for the stand-in driver (host_gpu_stub_driver.c), built into it by run_host_gpu_warm_exit_stub.sh only: the card library's
 * workspace and a warm's scratch (patch 0061). Addresses of a range of their own, not backed. */
typedef unsigned long long u64;
typedef __SIZE_TYPE__ size_t;
static u64 g_alloc_next = 0x7f0000000000ull;
int cuMemAlloc_v2(u64* p, size_t n) { *p = g_alloc_next; g_alloc_next += (n + 0xffffu) & ~(u64)0xffffu; return 0; }
int cuMemFree_v2(u64 p) { (void)p; return 0; }
