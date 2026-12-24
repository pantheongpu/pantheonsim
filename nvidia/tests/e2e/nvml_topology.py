"""NVML's topology and peer queries under VGPU_TOPOLOGY (pantheonsim #787 step 2), through ctypes against the shim.

usage: nvml_topology.py <shim dir> <gpu profile> [nolinks]

With `nolinks` (a profile without NVLinks, no topology file) only the NVLink traffic fields are checked: NOT_SUPPORTED.

The environment (VGPU_GPU, VGPU_DEVICE_COUNT=4, VGPU_TELEMETRY_PATH, VGPU_TOPOLOGY) is the runner's. The file lists
0-1 as NV12 (pcie=PIX), 0-2 as SYS with p2p=0, 0-3 as NODE and 1-2 as PXB, and `fabric nvswitch`; the pairs it leaves
out (1-3, 2-3) keep the default.
"""
import ctypes, os, subprocess, sys

SUCCESS, INVALID_ARGUMENT, NOT_SUPPORTED = 0, 2, 3
shim, gpu = sys.argv[1], sys.argv[2]
lib = ctypes.CDLL(os.path.join(shim, "libnvidia-ml.so.1"))
fails = 0


def check(name, ok, got=""):
    global fails
    print(("ok    " if ok else "FAIL  ") + f"[{gpu}] " + name + ("" if ok else f"  -> {got}"))
    fails += 0 if ok else 1


assert lib.nvmlInit_v2() == SUCCESS
NOLINKS = len(sys.argv) > 3 and sys.argv[3] == "nolinks"
h = []
for i in range(2 if NOLINKS else 4):
    x = ctypes.c_void_p()
    assert lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(i), ctypes.byref(x)) == SUCCESS
    h.append(x)


# NVLink traffic counters (#787 step 3): NVML fields 138-141 (data and raw, TX and RX), in KiB, the scopeId naming the link
# or UINT_MAX for all of them. They count the bytes of peer copies and of a kernel's loads and stores through a peer
# pointer (an atomic sends its operand and gets the old value back); RAW is DATA unless the calibration of docs/design/nvlink-traffic.md says otherwise; a
# pair's bytes are spread evenly over the pair's links (modelled). A card without NVLinks has no such field.
class FieldValue(ctypes.Structure):
    _fields_ = [("fieldId", ctypes.c_uint), ("scopeId", ctypes.c_uint), ("timestamp", ctypes.c_longlong),
                ("latencyUsec", ctypes.c_longlong), ("valueType", ctypes.c_int), ("nvmlReturn", ctypes.c_int),
                ("value", ctypes.c_ulonglong)]


ALL = 0xFFFFFFFF
DATA_TX, DATA_RX, RAW_TX, RAW_RX = 138, 139, 140, 141


def field(dev, fid, scope):
    fv = FieldValue(fieldId=fid, scopeId=scope)
    rc = lib.nvmlDeviceGetFieldValues(h[dev], 1, ctypes.byref(fv))
    return (rc, fv.nvmlReturn, fv.value if fv.nvmlReturn == SUCCESS else None)


if NOLINKS:
    for fid in (DATA_TX, DATA_RX, RAW_TX, RAW_RX):
        check(f"a card without NVLinks: field {fid} is NOT_SUPPORTED", field(0, fid, ALL)[:2] == (SUCCESS, NOT_SUPPORTED),
              field(0, fid, ALL))
    sys.exit(1 if fails else 0)



def level(a, b):
    v = ctypes.c_int(-1)
    return lib.nvmlDeviceGetTopologyCommonAncestor(h[a], h[b], ctypes.byref(v)), v.value


def p2p(a, b, cap):
    v = ctypes.c_int(-1)
    return lib.nvmlDeviceGetP2PStatus(h[a], h[b], ctypes.c_int(cap), ctypes.byref(v)), v.value


# nvmlGpuTopologyLevel_t: SINGLE 10, MULTIPLE 20, HOSTBRIDGE 30, NODE 40, SYSTEM 50.
check("an NVLink pair answers its pcie= path (PIX: single switch)", level(0, 1) == (SUCCESS, 10), level(0, 1))
check("the pair is symmetric", level(1, 0) == (SUCCESS, 10), level(1, 0))
check("SYS is the system level", level(0, 2) == (SUCCESS, 50), level(0, 2))
check("NODE is the node level", level(0, 3) == (SUCCESS, 40), level(0, 3))
check("PXB is the multiple-switch level", level(1, 2) == (SUCCESS, 20), level(1, 2))
check("a pair the file leaves out keeps the host bridge", level(1, 3) == (SUCCESS, 30), level(1, 3))
check("a GPU against itself is still refused", level(0, 0)[0] == INVALID_ARGUMENT, level(0, 0))

# nvmlGpuP2PCapsIndex_t: READ 0, WRITE 1, NVLINK 2, ATOMICS 3, PCI 4. OK is 0, NOT_SUPPORTED 5 (CHIPSET_NOT_SUPPORTED 1).
check("an NVLink pair: NVLink index OK", p2p(0, 1, 2) == (SUCCESS, 0), p2p(0, 1, 2))
check("an NVLink pair: reads OK", p2p(0, 1, 0) == (SUCCESS, 0), p2p(0, 1, 0))
check("a PXB pair has a peer path but no NVLink", (p2p(1, 2, 0), p2p(1, 2, 2)) == ((SUCCESS, 0), (SUCCESS, 5)),
      (p2p(1, 2, 0), p2p(1, 2, 2)))
check("p2p=0: reads are CHIPSET_NOT_SUPPORTED", p2p(0, 2, 0) == (SUCCESS, 1), p2p(0, 2, 0))
check("p2p=0: atomics and NVLink are NOT_SUPPORTED", (p2p(0, 2, 3), p2p(0, 2, 2)) == ((SUCCESS, 5), (SUCCESS, 5)),
      (p2p(0, 2, 3), p2p(0, 2, 2)))
check("a NODE pair is not NVLink", p2p(0, 3, 2) == (SUCCESS, 5), p2p(0, 3, 2))
# 1-3 is unlisted: two A100s of one profile are joined by NVLink as before.
check("an unlisted pair keeps the profile default (NVLink)", p2p(1, 3, 2) == (SUCCESS, 0), p2p(1, 3, 2))

# `fabric nvswitch`: the far end of a link is a switch (NVML_NVLINK_DEVICE_TYPE_SWITCH is 2); its PCI address is unknown.
t = ctypes.c_int(-1)
rc = lib.nvmlDeviceGetNvLinkRemoteDeviceType(h[0], ctypes.c_uint(0), ctypes.byref(t))
check("fabric nvswitch: a link's remote end is a switch", (rc, t.value) == (SUCCESS, 2), (rc, t.value))
pci = ctypes.create_string_buffer(256)
rc = lib.nvmlDeviceGetNvLinkRemotePciInfo_v2(h[0], ctypes.c_uint(0), pci)
check("fabric nvswitch: the switch's PCI address is not modelled", rc == NOT_SUPPORTED, rc)


# Nothing has been copied: a card with links counts zero (a real count, not NOT_SUPPORTED).
for fid in (DATA_TX, DATA_RX, RAW_TX, RAW_RX):
    check(f"before any copy field {fid} is zero over all links", field(0, fid, ALL) == (SUCCESS, SUCCESS, 0), field(0, fid, ALL))
check("a link the card does not have is INVALID_ARGUMENT (the A100 has 12)", field(0, DATA_TX, 12)[:2] == (SUCCESS, INVALID_ARGUMENT),
      field(0, DATA_TX, 12))

# A peer copy of 12 MiB from device 0 to device 1, through the runtime shim in this process: the pair is NV12, so
# each of its 12 links carries 1 MiB.
import glob
cudart = ctypes.CDLL(sorted(glob.glob(os.path.join(shim, "libcudart.so.[0-9]*")))[0])
cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cudart.cudaMemcpyPeer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
size = 12 * 1024 * 1024
ptr = [ctypes.c_void_p(), ctypes.c_void_p()]
for dev in (0, 1):
    assert cudart.cudaSetDevice(dev) == 0
    assert cudart.cudaMalloc(ctypes.byref(ptr[dev]), size) == 0
assert cudart.cudaSetDevice(0) == 0
rc = cudart.cudaDeviceEnablePeerAccess(1, 0)
check("peer access from device 0 to device 1 is enabled", rc == 0, rc)
rc = cudart.cudaMemcpyPeer(ptr[1], 1, ptr[0], 0, size)
check("the 12 MiB peer copy succeeds", rc == 0, rc)

for fid, dev, want in ((DATA_TX, 0, 12288), (RAW_TX, 0, 12288), (DATA_RX, 1, 12288), (RAW_RX, 1, 12288),
                       (DATA_RX, 0, 0), (DATA_TX, 1, 0), (DATA_TX, 2, 0), (DATA_RX, 3, 0)):
    check(f"device {dev} field {fid} over all links is {want} KiB", field(dev, fid, ALL) == (SUCCESS, SUCCESS, want),
          field(dev, fid, ALL))
for link in (0, 5, 11):
    check(f"device 0 sent 1024 KiB over link {link}", field(0, DATA_TX, link) == (SUCCESS, SUCCESS, 1024), field(0, DATA_TX, link))
    check(f"device 1 received 1024 KiB over link {link}", field(1, DATA_RX, link) == (SUCCESS, SUCCESS, 1024), field(1, DATA_RX, link))
check("link 12 is still INVALID_ARGUMENT", field(0, DATA_TX, 12)[:2] == (SUCCESS, INVALID_ARGUMENT), field(0, DATA_TX, 12))

# Kernel accesses through a peer pointer (the owner's decision of 2026-12-14): a kernel on device 0 loads 192 KiB of device 1's
# buffer and stores 192 KiB back into it, and a kernel on device 3 (a pair the file leaves out: the profile's 12 links) loads
# 192 KiB of device 1's. 192 KiB over 12 links is 16 KiB on each. Written in PTX through the driver API, so it needs no nvcc.
PTX = b"""
.version 8.0
.target sm_80
.address_size 64
.visible .entry copy_k(.param .u64 src, .param .u64 dst)
{
  .reg .b32 %r<6>;
  .reg .b64 %rd<8>;
  ld.param.u64 %rd1, [src];
  ld.param.u64 %rd2, [dst];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %ntid.x;
  mov.u32 %r3, %tid.x;
  mad.lo.u32 %r4, %r1, %r2, %r3;
  mul.wide.u32 %rd3, %r4, 4;
  add.u64 %rd4, %rd1, %rd3;
  add.u64 %rd5, %rd2, %rd3;
  ld.global.u32 %r5, [%rd4];
  st.global.u32 [%rd5], %r5;
  ret;
}
"""
cuda = ctypes.CDLL(sorted(glob.glob(os.path.join(shim, "libcuda.so.[0-9]*")))[0])
assert cuda.cuInit(0) == 0
KIB192 = 192 * 1024
NTHREADS = KIB192 // 4   # one 4-byte word per thread


def run_copy(dev, src, dst):
    """cuLaunchKernel of copy_k on `dev`, reading `src` and writing `dst` (device pointers, either device's)."""
    cu_dev, ctx, mod, fn = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    assert cuda.cuDeviceGet(ctypes.byref(cu_dev), dev) == 0
    assert cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), cu_dev) == 0
    assert cuda.cuCtxSetCurrent(ctx) == 0
    assert cuda.cuModuleLoadData(ctypes.byref(mod), PTX) == 0
    assert cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"copy_k") == 0
    a, b = ctypes.c_uint64(src), ctypes.c_uint64(dst)
    params = (ctypes.c_void_p * 2)(ctypes.addressof(a), ctypes.addressof(b))
    rc = cuda.cuLaunchKernel(fn, NTHREADS // 1024, 1, 1, 1024, 1, 1, 0, None, params, None)
    rc2 = cuda.cuCtxSynchronize()
    return rc, rc2


assert cudart.cudaSetDevice(3) == 0
rc = cudart.cudaDeviceEnablePeerAccess(1, 0)
check("peer access from device 3 to device 1 is enabled", rc == 0, rc)
assert cudart.cudaSetDevice(0) == 0
check("a kernel on device 0 loads 192 KiB from device 1 and stores 192 KiB there",
      run_copy(0, ptr[1].value, ptr[1].value + KIB192) == (0, 0), "launch failed")

# Totals in KiB: device 0 sent the 12 MiB copy and the 192 KiB store, and received the 192 KiB load; device 1 the other way round.
for fid_tx, fid_rx in ((DATA_TX, DATA_RX), (RAW_TX, RAW_RX)):
    check(f"device 0 sent 12480 KiB (field {fid_tx})", field(0, fid_tx, ALL) == (SUCCESS, SUCCESS, 12288 + 192), field(0, fid_tx, ALL))
    check(f"device 0 received 192 KiB (field {fid_rx})", field(0, fid_rx, ALL) == (SUCCESS, SUCCESS, 192), field(0, fid_rx, ALL))
    check(f"device 1 sent 192 KiB (field {fid_tx})", field(1, fid_tx, ALL) == (SUCCESS, SUCCESS, 192), field(1, fid_tx, ALL))
    check(f"device 1 received 12480 KiB (field {fid_rx})", field(1, fid_rx, ALL) == (SUCCESS, SUCCESS, 12288 + 192), field(1, fid_rx, ALL))
for link in (0, 7, 11):
    check(f"device 0 sent 1040 KiB over link {link} (1024 of the copy, 16 of the store)", field(0, DATA_TX, link) == (SUCCESS, SUCCESS, 1040),
          field(0, DATA_TX, link))
    check(f"device 0 received 16 KiB over link {link}", field(0, DATA_RX, link) == (SUCCESS, SUCCESS, 16), field(0, DATA_RX, link))
check("a pair that is not NVLink (device 0 and 2) carries nothing", field(2, DATA_RX, ALL) == (SUCCESS, SUCCESS, 0), field(2, DATA_RX, ALL))

# Device 3 loads 192 KiB of device 1's buffer into a buffer of its own: the pair 1-3 is not in the file, so the profile's 12 links.
assert cudart.cudaSetDevice(3) == 0
own3 = ctypes.c_void_p()
assert cudart.cudaMalloc(ctypes.byref(own3), 1024 * 1024) == 0
check("a kernel on device 3 loads 192 KiB from device 1", run_copy(3, ptr[1].value, own3.value) == (0, 0), "launch failed")
check("device 3 received 192 KiB", field(3, DATA_RX, ALL) == (SUCCESS, SUCCESS, 192), field(3, DATA_RX, ALL))
check("device 3 received 16 KiB over link 4", field(3, DATA_RX, 4) == (SUCCESS, SUCCESS, 16), field(3, DATA_RX, 4))
check("device 3 sent nothing (its own store is local)", field(3, DATA_TX, ALL) == (SUCCESS, SUCCESS, 0), field(3, DATA_TX, ALL))
# Device 1 sent 192 KiB to device 0 and 192 KiB to device 3: 32 KiB on each of its links in all.
check("device 1 sent 384 KiB in all", field(1, DATA_TX, ALL) == (SUCCESS, SUCCESS, 384), field(1, DATA_TX, ALL))
check("device 1 sent 32 KiB over link 3", field(1, DATA_TX, 3) == (SUCCESS, SUCCESS, 32), field(1, DATA_TX, 3))
# A kernel that touches only its own memory adds nothing.
assert cudart.cudaSetDevice(3) == 0
check("a kernel on device 3 over its own memory", run_copy(3, own3.value, own3.value + KIB192) == (0, 0), "launch failed")
check("...adds no traffic", field(3, DATA_RX, ALL) == (SUCCESS, SUCCESS, 192), field(3, DATA_RX, ALL))

# `nvidia-smi nvlink -gt` prints the same counters.
for kind, word in (("d", "Data"), ("r", "Raw")):
    out = subprocess.run([os.path.join(shim, "..", "vgpu"), "smi", "nvlink", "-gt", kind, "-i", "0", "-l", "7"],
                         capture_output=True, text=True).stdout.splitlines()[1:]
    check(f"nvidia-smi nvlink -gt {kind}: device 0's link 7", out == [f"\t Link 7: {word} Tx: 1040 KiB", f"\t Link 7: {word} Rx: 16 KiB"], out)
sys.exit(1 if fails else 0)
