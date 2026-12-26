// What the driver says about a pointer into memory mapped with cuMemCreate + cuMemMap. XLA (jax) allocates its
// whole device pool this way and asks CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL before a device-to-device copy; the
// simulator answered INVALID_VALUE, and jax 0.12 aborted on its first copy. Every expectation below is what an
// RTX 3080 Ti's driver answered.
#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <initializer_list>

static int failures = 0;
static void check(bool ok, const char* what) {
  std::printf("%-4s %s\n", ok ? "ok" : "FAIL", what);
  if (!ok) ++failures;
}
#define IS(call, want) check((int)(call) == (int)(want), #call " -> " #want)

static CUresult attr(CUdeviceptr p, int which, uint64_t* out) {
  *out = 0;
  return cuPointerGetAttribute(out, static_cast<CUpointer_attribute>(which), p);
}

// Reserved space with nothing mapped is no pointer.
static void unknown(CUdeviceptr p) {
  uint64_t v = 0;
  CUdeviceptr b = 0;
  size_t n = 0;
  for (int a : {1, 2, 3, 7, 9, 11, 12, 13}) IS(attr(p, a, &v), CUDA_ERROR_INVALID_VALUE);
  IS(cuMemGetAddressRange(&b, &n, p), CUDA_ERROR_NOT_FOUND);
}

static void mapped(CUdeviceptr p, CUdeviceptr reservation, size_t reserved) {
  uint64_t v = 0;
  IS(attr(p, 1, &v), CUDA_SUCCESS);   // CONTEXT: none
  check(v == 0, "context is null");
  IS(attr(p, 2, &v), CUDA_SUCCESS);
  check(v == CU_MEMORYTYPE_DEVICE, "memory type is device");
  IS(attr(p, 4, &v), CUDA_ERROR_INVALID_VALUE);   // HOST_POINTER
  IS(attr(p, 6, &v), CUDA_SUCCESS);
  check(v == 0, "sync_memops is 0");
  IS(attr(p, 8, &v), CUDA_SUCCESS);
  check(v == 0, "not managed");
  IS(attr(p, 9, &v), CUDA_SUCCESS);
  check(v == 0, "device ordinal is 0");
  IS(attr(p, 11, &v), CUDA_SUCCESS);
  check(v == reservation, "range start is the reservation");
  IS(attr(p, 12, &v), CUDA_SUCCESS);
  check(v == reserved, "range size is the reservation's");
  IS(attr(p, 13, &v), CUDA_SUCCESS);
  check(v == 1, "mapped");
  IS(attr(p, 14, &v), CUDA_SUCCESS);   // ALLOWED_HANDLE_TYPES
  check(v == 0, "no handle types");
  IS(attr(p, 17, &v), CUDA_SUCCESS);
  check(v == 0, "no memory pool");
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  CUdevice dev;
  CUcontext ctx;
  if (cuInit(0) || cuDeviceGet(&dev, 0) || cuDevicePrimaryCtxRetain(&ctx, dev) || cuCtxSetCurrent(ctx)) {
    std::printf("FAIL: no device\n");
    return 1;
  }
  const size_t g = 2u << 20;
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  CUdeviceptr va = 0, b = 0;
  size_t n = 0;
  uint64_t v = 0, first_id = 0;
  CUmemGenericAllocationHandle h1, h2;
  IS(cuMemAddressReserve(&va, 4 * g, 0, 0, 0), CUDA_SUCCESS);
  IS(cuMemCreate(&h1, g, &prop, 0), CUDA_SUCCESS);
  IS(cuMemCreate(&h2, g, &prop, 0), CUDA_SUCCESS);
  unknown(va + 4096);

  // Mapped but not yet accessible: described, with no device address and no range.
  IS(cuMemMap(va, g, 0, h1, 0), CUDA_SUCCESS);
  mapped(va + 4096, va, 4 * g);
  IS(attr(va + 4096, 3, &v), CUDA_ERROR_INVALID_VALUE);
  IS(cuMemGetAddressRange(&b, &n, va + 4096), CUDA_ERROR_NOT_FOUND);

  CUmemAccessDesc access = {};
  access.location = prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  IS(cuMemSetAccess(va, g, &access, 1), CUDA_SUCCESS);
  mapped(va + 4096, va, 4 * g);
  IS(attr(va + 4096, 3, &v), CUDA_SUCCESS);
  check(v == va + 4096, "device pointer is the address itself");
  IS(cuMemGetAddressRange(&b, &n, va + 4096), CUDA_SUCCESS);
  check(b == va && n == g, "address range is the mapping");
  IS(attr(va + 4096, 7, &first_id), CUDA_SUCCESS);

  // A second mapping beside it: the same reservation, its own range and buffer id.
  IS(cuMemMap(va + g, g, 0, h2, 0), CUDA_SUCCESS);
  IS(cuMemSetAccess(va + g, g, &access, 1), CUDA_SUCCESS);
  mapped(va + g + 4096, va, 4 * g);
  IS(cuMemGetAddressRange(&b, &n, va + g + 4096), CUDA_SUCCESS);
  check(b == va + g && n == g, "address range is the second mapping");
  IS(attr(va + g + 4096, 7, &v), CUDA_SUCCESS);
  check(v != first_id, "buffer ids differ");

  // ALLOWED_HANDLE_TYPES is a 64-bit mask for ordinary memory too.
  CUdeviceptr plain = 0;
  IS(cuMemAlloc(&plain, 4096), CUDA_SUCCESS);
  v = ~0ull;
  IS(cuPointerGetAttribute(&v, static_cast<CUpointer_attribute>(14), plain), CUDA_SUCCESS);
  check(v == 0, "device memory has no handle types");
  IS(cuMemFree(plain), CUDA_SUCCESS);

  unknown(va + 2 * g + 4096);
  IS(cuMemUnmap(va, g), CUDA_SUCCESS);
  unknown(va + 4096);

  std::printf("%s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
