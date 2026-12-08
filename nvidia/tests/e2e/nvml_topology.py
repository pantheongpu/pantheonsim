"""NVML's topology and peer queries under VGPU_TOPOLOGY (pantheonsim #787 step 2), through ctypes against the shim.

usage: nvml_topology.py <shim dir> <gpu profile>

The environment (VGPU_GPU, VGPU_DEVICE_COUNT=4, VGPU_TELEMETRY_PATH, VGPU_TOPOLOGY) is the runner's. The file lists
0-1 as NV12 (pcie=PIX), 0-2 as SYS with p2p=0, 0-3 as NODE and 1-2 as PXB, and `fabric nvswitch`; the pairs it leaves
out (1-3, 2-3) keep the default.
"""
import ctypes, os, sys

SUCCESS, INVALID_ARGUMENT, NOT_SUPPORTED = 0, 2, 3
shim, gpu = sys.argv[1], sys.argv[2]
lib = ctypes.CDLL(os.path.join(shim, "libnvidia-ml.so.1"))
fails = 0


def check(name, ok, got=""):
    global fails
    print(("ok    " if ok else "FAIL  ") + f"[{gpu}] " + name + ("" if ok else f"  -> {got}"))
    fails += 0 if ok else 1


assert lib.nvmlInit_v2() == SUCCESS
h = []
for i in range(4):
    x = ctypes.c_void_p()
    assert lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(i), ctypes.byref(x)) == SUCCESS
    h.append(x)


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


# NVLink traffic counters are not modelled (nothing counts the bytes of a simulated peer copy per link, and the
# protocol overhead of a real link is unmeasured): the throughput fields 138-141 (data and raw, TX and RX) answer
# NOT_SUPPORTED per field, as does any field the card does not have, and the call itself succeeds.
class FieldValue(ctypes.Structure):
    _fields_ = [("fieldId", ctypes.c_uint), ("scopeId", ctypes.c_uint), ("timestamp", ctypes.c_longlong),
                ("latencyUsec", ctypes.c_longlong), ("valueType", ctypes.c_int), ("nvmlReturn", ctypes.c_int),
                ("value", ctypes.c_ulonglong)]


for fid in (138, 139, 140, 141):
    fv = FieldValue(fieldId=fid, scopeId=0)
    rc = lib.nvmlDeviceGetFieldValues(h[0], 1, ctypes.byref(fv))
    check(f"NVLink throughput field {fid} is NOT_SUPPORTED, not a made-up zero", (rc, fv.nvmlReturn) == (SUCCESS, NOT_SUPPORTED),
          (rc, fv.nvmlReturn))
sys.exit(1 if fails else 0)
