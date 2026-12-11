// What the new ROCm streams' HSA runtime (45 functions) and AMD SMI (68) export that the shim lacked, called through the
// library by name (no ROCm headers: the prototypes are written here). Run by run_hsa_smi_new.sh.
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { uint64_t handle; } agent_t;
typedef struct { uint64_t handle; } signal_t;
typedef struct { uint32_t type, features; void* base; signal_t doorbell; uint32_t size, reserved1; uint64_t id; } queue_t;
typedef struct {
  uint16_t version, flags;
  uint8_t engine_type, reserved_header[3];
  uint32_t queue_size_bytes;
  int32_t priority;
  void (*callback)(uint32_t, queue_t*, void*);
  void* callback_data;
  queue_t* queue;
  struct { const uint32_t* cu_mask; uint32_t type, private_segment_size, cu_mask_count, reserved[3]; } compute;
  uint32_t traffic_class;
  uint8_t reserved[20];
} queue_desc_t;

static int failures = 0;
#define CHECK(cond, what) do { if (!(cond)) { printf("FAIL  %s\n", what); failures++; } else printf("ok    %s\n", what); } while (0)

static void* lib(const char* dir, const char* name) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  void* h = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
  if (!h) printf("FAIL  cannot open %s: %s\n", path, dlerror()), failures++;
  return h;
}
static void each_name(void* h, const char* file, const char* label) {
  FILE* f = fopen(file, "r");
  char name[256];
  int n = 0, missing = 0;
  if (!f) { printf("FAIL  no %s\n", file); failures++; return; }
  while (fscanf(f, "%255s", name) == 1) {
    ++n;
    if (!dlsym(h, name)) { printf("FAIL  %s: %s is not defined\n", label, name); ++missing; }
  }
  fclose(f);
  failures += missing > 0;
  if (!missing) printf("ok    all %d %s are defined\n", n, label);
}
static uint32_t gpu_type;
static agent_t gpu, cpu;
static uint32_t (*agent_get_info)(agent_t, int, void*);
static uint32_t first_gpu(agent_t a, void* d) {
  uint32_t t = 9;
  agent_get_info(a, 17 /* HSA_AGENT_INFO_DEVICE */, &t);
  if (t == 1) { if (!gpu.handle) gpu = a; } else if (!cpu.handle) cpu = a;
  (void)d;
  return 0;
}

int main(int argc, char** argv) {
  const char* shim = argv[1];
  const char* data = argv[2];
  char path[4096];
  void* hip = lib(shim, "libamdhip64.so.7");
  void* smi = lib(shim, "libamd_smi.so.27");
  void* smi26 = lib(shim, "libamd_smi.so.26");
  void* rsmi7 = lib(shim, "librocm_smi64.so.7");
  void* rsmi1 = lib(shim, "librocm_smi64.so.1");
  if (!hip || !smi || !smi26 || !rsmi7 || !rsmi1) return 1;
  (void)gpu_type;
  snprintf(path, sizeof path, "%s/hsa-newer-symbols.txt", data);
  each_name(hip, path, "HSA functions of ROCm 10.2");
  snprintf(path, sizeof path, "%s/amdsmi-newer-symbols.txt", data);
  each_name(smi, path, "AMD SMI functions of ROCm 10.2 (libamd_smi.so.27)");
  each_name(smi26, path, "AMD SMI functions of ROCm 10.2 (libamd_smi.so.26)");
  CHECK(dlsym(rsmi1, "rsmi_init") == dlsym(rsmi7, "rsmi_init") && dlsym(rsmi1, "rsmi_init"),
        "librocm_smi64.so.1 (ROCm 10) and .so.7 (ROCm 7) are the same library with rsmi_init");
  CHECK(dlsym(rsmi1, "rsmi_is_P2P_accessible") != NULL, "rsmi_is_P2P_accessible is in librocm_smi64.so.1");

  // HSA
  uint32_t (*hsa_init)(void) = dlsym(hip, "hsa_init");
  uint32_t (*iterate)(uint32_t (*)(agent_t, void*), void*) = dlsym(hip, "hsa_iterate_agents");
  agent_get_info = dlsym(hip, "hsa_agent_get_info");
  CHECK(hsa_init() == 0, "hsa_init");
  iterate(first_gpu, NULL);
  CHECK(gpu.handle && cpu.handle, "a GPU and a CPU agent");
  uint32_t (*exc)(agent_t, int, uint16_t*) = dlsym(hip, "hsa_agent_get_exception_policies");
  uint16_t mask = 77;
  CHECK(exc(gpu, 0, &mask) == 0 && mask == 0, "hsa_agent_get_exception_policies: no policy supported");
  CHECK(exc(gpu, 5, &mask) == 0x1001, "hsa_agent_get_exception_policies: an unknown profile is an invalid argument");
  CHECK(exc((agent_t){12345}, 0, &mask) == 0x1004, "hsa_agent_get_exception_policies: a bad agent is HSA_STATUS_ERROR_INVALID_AGENT");
  const char* name = NULL;
  uint32_t (*ext)(uint16_t, const char**) = dlsym(hip, "hsa_extension_get_name");
  CHECK(ext(1, &name) == 0 && !strcmp(name, "HSA_EXTENSION_IMAGES"), "hsa_extension_get_name(images)");
  CHECK(ext(0x201, &name) == 0 && !strcmp(name, "HSA_EXTENSION_AMD_LOADER"), "hsa_extension_get_name(AMD loader)");
  CHECK(ext(99, &name) == 0x1001, "hsa_extension_get_name: an unknown extension is an invalid argument");
  // The executable keeps what it was created with.
  uint32_t (*exec_create)(int, int, const char*, uint64_t*) = dlsym(hip, "hsa_executable_create_alt");
  uint32_t (*exec_info)(uint64_t, int, void*) = dlsym(hip, "hsa_executable_get_info");
  uint32_t (*exec_freeze)(uint64_t, const char*) = dlsym(hip, "hsa_executable_freeze");
  uint32_t (*exec_validate)(uint64_t, const char*, uint32_t*) = dlsym(hip, "hsa_executable_validate_alt");
  uint64_t exe = 0;
  int32_t v = -1;
  uint32_t res = 9;
  CHECK(exec_create(1, 2, NULL, &exe) == 0, "hsa_executable_create_alt(FULL, near)");
  CHECK(exec_info(exe, 1, &v) == 0 && v == 1, "hsa_executable_get_info: profile FULL");
  CHECK(exec_info(exe, 3, &v) == 0 && v == 2, "hsa_executable_get_info: default rounding near");
  CHECK(exec_info(exe, 2, &v) == 0 && v == 0, "hsa_executable_get_info: unfrozen");
  CHECK(exec_freeze(exe, NULL) == 0 && exec_info(exe, 2, &v) == 0 && v == 1, "hsa_executable_get_info: frozen after freeze");
  CHECK(exec_info(exe, 99, &v) == 0x1001, "hsa_executable_get_info: a bad attribute is an invalid argument");
  CHECK(exec_validate(exe, NULL, &res) == 0 && res == 0, "hsa_executable_validate_alt: valid");
  CHECK(exec_validate(0, NULL, &res) == 0x1011, "hsa_executable_validate_alt: no executable is HSA_STATUS_ERROR_INVALID_EXECUTABLE");
  // Queues
  uint32_t (*qcreate)(agent_t, void*, uint32_t) = dlsym(hip, "hsa_amd_queue_create");
  uint32_t (*qinfo)(queue_t*, int, void*) = dlsym(hip, "hsa_amd_queue_get_info");
  uint32_t (*qdestroy)(queue_t*) = dlsym(hip, "hsa_queue_destroy");
  uint32_t (*qinactive)(queue_t*) = dlsym(hip, "hsa_queue_inactivate");
  queue_desc_t d;
  memset(&d, 0, sizeof d);
  d.version = 1;
  d.queue_size_bytes = 256 * 64;
  d.priority = 1;
  CHECK(qcreate(gpu, &d, 1) == 0 && d.queue && d.queue->size == 256, "hsa_amd_queue_create: a compute queue of 256 packets");
  uint64_t ptr = 99;
  int32_t eng = -1;
  CHECK(qinfo(d.queue, 16, &ptr) == 0 && ptr == 0, "hsa_amd_queue_get_info: write pointer 0");
  CHECK(qinfo(d.queue, 15, &ptr) == 0 && ptr == 0, "hsa_amd_queue_get_info: read pointer 0");
  CHECK(qinfo(d.queue, 13, &eng) == 0 && eng == 0, "hsa_amd_queue_get_info: compute engine");
  CHECK(qinfo(d.queue, 3, &ptr) == 47, "hsa_amd_queue_get_info: the hardware id is HSA_STATUS_ERROR_NOT_SUPPORTED");
  CHECK(qinactive(d.queue) == 0, "hsa_queue_inactivate");
  CHECK(qdestroy(d.queue) == 0, "hsa_queue_destroy of the inactive queue");
  d.version = 2;
  CHECK(qcreate(gpu, &d, 1) == 0x1001, "hsa_amd_queue_create: an unknown descriptor version is an invalid argument");
  d.version = 1;
  d.engine_type = 1;
  CHECK(qcreate(gpu, &d, 1) == 0x1002, "hsa_amd_queue_create: an SDMA queue is HSA_STATUS_ERROR_INVALID_QUEUE_CREATION");
  uint32_t (*acquire)(agent_t, uint32_t, int, void*, void*, uint64_t, queue_t**) = dlsym(hip, "hsa_amd_counted_queue_acquire");
  uint32_t (*release)(queue_t*) = dlsym(hip, "hsa_amd_counted_queue_release");
  queue_t* cq = NULL;
  CHECK(acquire(gpu, 0, 1, NULL, NULL, 0, &cq) == 0 && cq && cq->size >= 64, "hsa_amd_counted_queue_acquire");
  CHECK(release(cq) == 0, "hsa_amd_counted_queue_release");
  // Signals
  uint32_t (*sig_create)(int64_t, uint32_t, const agent_t*, signal_t*) = dlsym(hip, "hsa_signal_create");
  void (*sig_store)(signal_t, int64_t) = dlsym(hip, "hsa_signal_store_screlease");
  uint32_t (*wait_all)(uint32_t, signal_t*, int*, int64_t*, uint64_t, int, int64_t*) = dlsym(hip, "hsa_amd_signal_wait_all");
  signal_t sg[2];
  int conds[2] = {0 /* EQ */, 0};
  int64_t want[2] = {0, 0}, got[2] = {-1, -1};
  sig_create(1, 0, NULL, &sg[0]);
  sig_create(0, 0, NULL, &sg[1]);
  CHECK(wait_all(2, sg, conds, want, 1000000, 0, got) == 0xFFFFFFFFu, "hsa_amd_signal_wait_all: -1 when one signal never meets its condition");
  sig_store(sg[0], 0);
  CHECK(wait_all(2, sg, conds, want, 1000000, 0, got) == 0 && got[0] == 0 && got[1] == 0, "hsa_amd_signal_wait_all: 0 when all do");
  // Memory
  uint32_t (*assign)(void*, agent_t, int) = dlsym(hip, "hsa_memory_assign_agent");
  char buf[256];
  CHECK(assign(buf, gpu, 1) == 0 && assign(buf, gpu, 9) == 0x1001, "hsa_memory_assign_agent");
  uint32_t (*discard)(void**, size_t*, uint32_t, uint32_t, const signal_t*, signal_t) = dlsym(hip, "hsa_amd_svm_discard_batch_async");
  void* ptrs[1] = {buf};
  size_t sizes[1] = {sizeof buf};
  signal_t done;
  int64_t (*sig_load)(signal_t) = dlsym(hip, "hsa_signal_load_scacquire");
  sig_create(1, 0, NULL, &done);
  CHECK(discard(ptrs, sizes, 1, 0, NULL, done) == 0 && sig_load(done) == 0, "hsa_amd_svm_discard_batch_async signals its completion");
  uint32_t (*batch)(const void*, uint32_t, uint32_t, const signal_t*) = dlsym(hip, "hsa_amd_memory_async_batch_copy");
  uint16_t op[64];
  memset(op, 0, sizeof op);
  CHECK(batch(op, 0, 0, NULL) == 0x1001, "hsa_amd_memory_async_batch_copy: no operations is an invalid argument");
  op[1] = 1;   // LINEAR_BROADCAST
  CHECK(batch(op, 1, 0, NULL) == 47, "hsa_amd_memory_async_batch_copy: a broadcast is HSA_STATUS_ERROR_NOT_SUPPORTED");
  // Files into memory
  char file[] = "/tmp/hsa_smi_new_XXXXXX";
  int fd = mkstemp(file);
  CHECK(fd >= 0 && write(fd, "0123456789abcdef", 16) == 16, "a 16-byte file");
  uint32_t (*ais_read)(uint64_t, void*, uint64_t, int64_t, uint64_t*, int32_t*) = dlsym(hip, "hsa_amd_ais_file_read");
  uint32_t (*ais_write)(uint64_t, void*, uint64_t, int64_t, uint64_t*, int32_t*) = dlsym(hip, "hsa_amd_ais_file_write");
  char mem[32] = {0};
  uint64_t copied = 0;
  int32_t st = 5;
  CHECK(ais_read((uint64_t)fd, mem, 8, 4, &copied, &st) == 0 && copied == 8 && st == 0 && !memcmp(mem, "456789ab", 8), "hsa_amd_ais_file_read reads 8 bytes at offset 4");
  CHECK(ais_read((uint64_t)fd, mem, 16, 8, &copied, &st) == 0 && copied == 8 && st == 0, "hsa_amd_ais_file_read stops at the end of the file");
  memcpy(mem, "WXYZ", 4);
  CHECK(ais_write((uint64_t)fd, mem, 4, 0, &copied, &st) == 0 && copied == 4 && st == 0, "hsa_amd_ais_file_write");
  char back[8] = {0};
  CHECK(pread(fd, back, 6, 0) == 6 && !memcmp(back, "WXYZ45", 6), "the file holds what was written");
  close(fd);
  unlink(file);
  // What is refused
  uint32_t (*sem_open)(agent_t, const void*, void*) = dlsym(hip, "hsa_amd_external_semaphore_handle_open");
  uint32_t (*pcs)(agent_t, int, int, size_t, size_t, size_t, void*, void*, void*) = dlsym(hip, "hsa_ven_amd_pcs_create");
  uint32_t (*soft)(void) = dlsym(hip, "hsa_soft_queue_create");
  CHECK(sem_open(gpu, NULL, NULL) == 47, "hsa_amd_external_semaphore_handle_open: HSA_STATUS_ERROR_NOT_SUPPORTED");
  CHECK(pcs(gpu, 0, 0, 0, 0, 0, NULL, NULL, NULL) == 47, "hsa_ven_amd_pcs_create: HSA_STATUS_ERROR_NOT_SUPPORTED");
  CHECK(soft() == 47, "hsa_soft_queue_create: HSA_STATUS_ERROR_NOT_SUPPORTED");

  // AMD SMI
  int (*sinit)(uint64_t) = dlsym(smi, "amdsmi_init");
  int (*sockets)(uint32_t*, void**) = dlsym(smi, "amdsmi_get_socket_handles");
  int (*procs)(void*, uint32_t*, void**) = dlsym(smi, "amdsmi_get_processor_handles");
  int (*topo)(void*, void*, void*) = dlsym(smi, "amdsmi_get_link_topology");
  int (*nic)(void*, uint32_t*, void**) = dlsym(smi, "amdsmi_get_nic_processor_handles");
  int (*ampp)(void*, char*, uint32_t*, void*) = dlsym(smi, "amdsmi_get_ampp_profiles");
  int (*cc6)(void*, uint8_t*) = dlsym(smi, "amdsmi_get_cpu_cc6_enable");
  CHECK(sinit(2) == 0, "amdsmi_init");
  uint32_t ns = 8;
  void* sock[8];
  CHECK(sockets(&ns, sock) == 0 && ns == 2, "two sockets");
  void* gp[2];
  for (int i = 0; i < 2; ++i) { uint32_t one = 1; procs(sock[i], &one, &gp[i]); }
  struct { uint64_t weight; int32_t status, type; uint8_t hops, fb; uint32_t reserved[10]; } link;
  memset(&link, 0xAB, sizeof link);
  CHECK(topo(gp[0], gp[1], &link) == 0 && link.weight == 15 && link.status == 0 && link.type == 2 && link.hops == 1 && link.fb == 1 &&
            link.reserved[0] == 0,
        "amdsmi_get_link_topology: two MI300X are one XGMI hop apart, weight 15, enabled, memory shared");
  CHECK(topo(gp[0], gp[0], &link) == 0 && link.hops == 0 && link.weight == 0, "amdsmi_get_link_topology: a GPU to itself is no hop");
  CHECK(topo(gp[0], gp[1], NULL) == 1, "amdsmi_get_link_topology: no output is AMDSMI_STATUS_INVAL");
  uint32_t nn = 7;
  CHECK(nic(sock[0], &nn, NULL) == 0 && nn == 0, "amdsmi_get_nic_processor_handles: no NIC is simulated");
  uint32_t np = 0;
  char ver[256];
  CHECK(ampp(gp[0], ver, &np, NULL) == 2, "amdsmi_get_ampp_profiles: AMDSMI_STATUS_NOT_SUPPORTED");
  uint8_t on = 0;
  CHECK(cc6(gp[0], &on) == 2, "amdsmi_get_cpu_cc6_enable: AMDSMI_STATUS_NOT_SUPPORTED");
  printf("%s\n", failures ? "FAILED" : "PASS");
  return failures ? 1 : 0;
}
