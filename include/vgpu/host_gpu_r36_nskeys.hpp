// Host-GPU turbo mode, round 36 part E4 (patch 0168, docs/convlib-r36.md): the pthread keys set apart for the link namespace that holds the card's driver and libraries.
//
// The program's C library and the namespace's hand out keys from tables of their own while the values live in the thread, which both share
// (src/runtime/host_gpu_r26_libs_ns.inc says why). So the program's copy reserves keys at load and never uses them, and the namespace's copy takes every key
// under the same limit except those. Rounds 26 and 28 set 12 keys under 32 and the keys 32 to 63 apart, 44 in all. Measured on driver 620 with cuDNN 9: the
// driver makes 4, libcudnn_graph 39, the driver's PTX compiler 1 when a PTX is not in its compute cache, and libcudnn_engines_tensor_ir 3 at its first use. A
// process that compiled a PTX before the check had none left and did without the card's cuDNN; one that did not passed it and then went 2 keys outside. Now the keys
// 64 to 127 are set apart too (with VGPU_HOST_GPU_LIBS2, as 32 to 63 are).
//
// No driver here: the functions take pthread_key_create / _delete of the C library they work on (tests/unit/test_turbo_nskeys_r36.cpp gives them tables of its own).
#pragma once

#include <cstdint>

namespace vgpu::hostgpu {

// Round 37 part N (patch 0208, docs/libresolve-r37.md): the keys 128 to 255 too. NVIDIA's libnvrtc and libnvJitLink make 38 to 41 keys each when they are loaded, and one
// program can have both beside cuDNN and the driver: about 130, where 108 were set apart.
inline constexpr unsigned kNsKeyBlocks = 8;   // of 32 keys: the first (part of it) and, with LIBS2, the others whole
struct NsKeys {
  uint32_t m[kNsKeyBlocks] = {};
  bool has(unsigned k) const { return k < 32 * kNsKeyBlocks && (m[k / 32] >> (k % 32) & 1); }
  void add(unsigned k) { m[k / 32] |= 1u << (k % 32); }
  bool upper() const {
    for (unsigned b = 1; b < kNsKeyBlocks; ++b)
      if (m[b]) return true;
    return false;
  }
  unsigned below(unsigned k) const {   // how many of them are under k
    unsigned n = 0;
    for (unsigned i = 0; i < k && i < 32 * kNsKeyBlocks; ++i) n += has(i);
    return n;
  }
  unsigned count() const { return below(32 * kNsKeyBlocks); }
  unsigned top() const { return upper() ? 32 * kNsKeyBlocks : 32; }   // one past the last that can be in the set
};

// The program's copy, at load: the highest `low` free keys under 32 and, with `upper`, every free key of the other blocks. With fewer than `low` free under 32
// none of those is kept (the driver then loads as without a namespace).
template <class Create, class Delete>
NsKeys ns_keys_reserve(Create create, Delete del, unsigned low, bool upper) {
  NsKeys r;
  unsigned got[32], n = 0, k = 0;
  while (create(&k) == 0) {
    if (k >= 32) {
      if (upper && k < 32 * kNsKeyBlocks) {
        r.add(k);
        continue;
      }
      del(k);
      break;
    }
    if (n < 32) got[n++] = k;
  }
  for (unsigned i = 0; i < n; ++i) {
    if (n >= low && i >= n - low) r.add(got[i]);
    else del(got[i]);
  }
  return r;
}

// The namespace's copy, before anything else in it makes a key: every key except the reserved is taken for good. With LIBS2 that is the whole table (1024 keys), so
// that no number can ever be held on both sides: a library that asks for a key when all are used gets EAGAIN, as from a C library that is out of keys, and not
// a number the program may hold. Without LIBS2 only the keys under 32 are taken, as in round 26.
template <class Create, class Delete>
void ns_keys_confine(Create create, Delete del, const NsKeys& r) {
  unsigned k = 0;
  while (create(&k) == 0)
    if (!r.upper() && k >= 32) {
      del(k);
      break;
    }
  for (unsigned i = 0; i < r.top(); ++i)
    if (r.has(i)) del(i);
}

// The namespace's next key (a C library hands out the lowest free one), or -1: one of the reserved while the namespace has any left.
template <class Create, class Delete>
int ns_keys_next(Create create, Delete del) {
  unsigned k = 0;
  if (create(&k)) return -1;
  del(k);
  return static_cast<int>(k);
}

// The program's copy, on each of its threads before the namespace runs anything there: the thread's values of the reserved keys over 31 become null, stored by the
// program's C library, so the thread's blocks of values for them are the program's to free at the thread's end.
template <class Set>
void ns_keys_own_blocks(Set set, const NsKeys& r) {
  for (unsigned k = 32; k < r.top(); ++k)
    if (r.has(k)) {
      set(k, &set);
      set(k, nullptr);
    }
}

}  // namespace vgpu::hostgpu
