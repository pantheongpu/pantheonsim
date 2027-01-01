// Shared pieces of the CUDA-on-HIP forwarder: diagnostics, the fatbin reader, and the PTX -> AMDGCN
// translation cache. Header-only so libcudart.so.13 and libcuda.so.1 can each carry a copy.
#pragma once
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#define XV_EXPORT __attribute__((visibility("default")))

namespace xv {

// ------------------------------------------------------------------ diagnostics
inline bool trace_on() {
  static const bool on = getenv("XV_TRACE") != nullptr;
  return on;
}
inline void logf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
inline void logf(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fputs("xvendor: ", stderr);
  vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
  va_end(ap);
}

// First use of a call the forwarder does not implement: say so on stderr, once per name.
inline void note_unsupported(const char* name) {
  static std::mutex m;
  static std::set<std::string> seen;
  std::lock_guard<std::mutex> g(m);
  if (seen.insert(name).second) logf("unsupported CUDA call %s: returning cudaErrorNotSupported (801)", name);
}

// ------------------------------------------------------------------ sha256 (cache key of a PTX text)
struct Sha256 {
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  static uint32_t rr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void block(const uint8_t* p) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | p[4 * i + 1] << 16 | p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
      uint32_t s0 = rr(w[i - 15], 7) ^ rr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rr(w[i - 2], 17) ^ rr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
      uint32_t t1 = hh + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
      uint32_t t2 = (rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  static std::string hex(const std::string& s) {
    Sha256 x;
    size_t i = 0;
    for (; i + 64 <= s.size(); i += 64) x.block((const uint8_t*)s.data() + i);
    uint8_t tail[128] = {0};
    size_t rem = s.size() - i;
    memcpy(tail, s.data() + i, rem);
    tail[rem] = 0x80;
    size_t n = rem + 9 <= 64 ? 64 : 128;
    uint64_t bits = (uint64_t)s.size() * 8;
    for (int k = 0; k < 8; k++) tail[n - 1 - k] = (uint8_t)(bits >> (8 * k));
    for (size_t o = 0; o < n; o += 64) x.block(tail + o);
    char out[65];
    for (int k = 0; k < 8; k++) snprintf(out + 8 * k, 9, "%08x", x.h[k]);
    return std::string(out, 64);
  }
};

// ------------------------------------------------------------------ fatbin reader
// Format (as written by nvcc, documented well enough by the pantheonsim fatbin reader): an optional 16-byte
// wrapper {0x466243B1, version, ptr to image, ...}, a container {0xBA55ED50, version, header_size, size}, then
// entries with a 48-byte header {kind (1 PTX, 2 ELF), version, header_size, padded size, payload size, ...,
// arch, name, flags}. flags 0x2000 = LZ4, 0x8000 = zstd (CUDA 13 compresses by default).
struct FatEntry {
  uint16_t kind;
  uint32_t arch;
  std::string data;
};

inline std::string lz4_block(const uint8_t* src, size_t n, size_t expected) {
  std::string out;
  out.reserve(expected);
  size_t ip = 0;
  auto len = [&](size_t base) {
    size_t l = base;
    if (base == 15)
      for (;;) {
        if (ip >= n) throw 1;
        uint8_t b = src[ip++];
        l += b;
        if (b != 255) break;
      }
    return l;
  };
  while (ip < n) {
    uint8_t tok = src[ip++];
    size_t lit = len(tok >> 4);
    if (n - ip < lit) throw 1;
    out.append((const char*)src + ip, lit);
    ip += lit;
    if (ip >= n) break;
    if (n - ip < 2) throw 1;
    size_t off = src[ip] | (size_t)src[ip + 1] << 8;
    ip += 2;
    if (off == 0 || off > out.size()) throw 1;
    size_t m = len(tok & 15) + 4, st = out.size() - off;
    for (size_t i = 0; i < m; i++) out.push_back(out[st + i]);
  }
  if (out.size() != expected) throw 1;
  return out;
}

inline std::string zstd_block(const uint8_t* src, size_t n) {
  static void* h = dlopen("libzstd.so.1", RTLD_NOW);
  if (!h) throw std::string("PTX is zstd-compressed and libzstd.so.1 is not loadable (or rebuild with -Xfatbin=-compress=false)");
  auto csize = (unsigned long long (*)(const void*, size_t))dlsym(h, "ZSTD_getFrameContentSize");
  auto dec = (size_t (*)(void*, size_t, const void*, size_t))dlsym(h, "ZSTD_decompress");
  auto iserr = (unsigned (*)(size_t))dlsym(h, "ZSTD_isError");
  unsigned long long sz = csize(src, n);
  if (sz == 0 || sz >= (1ull << 31)) throw std::string("zstd frame without a content size");
  std::string out(sz, '\0');
  size_t got = dec(out.data(), out.size(), src, n);
  if (iserr(got) || got != sz) throw std::string("zstd decompression failed");
  return out;
}

// Returns the PTX entries (kind 1) of the fatbin that `wrapper` (the __fatDeviceText object, or a bare fatbin) points to.
inline std::vector<FatEntry> fatbin_ptx(const void* wrapper, std::string* err, int* n_elf = nullptr) {
  std::vector<FatEntry> out;
  try {
    const uint8_t* p = (const uint8_t*)wrapper;
    uint32_t magic;
    memcpy(&magic, p, 4);
    if (magic == 0x466243B1) {
      const uint8_t* inner;
      memcpy(&inner, p + 8, 8);
      p = inner;
      memcpy(&magic, p, 4);
    }
    if (magic != 0xBA55ED50) throw std::string("not a fatbin (bad magic)");
    uint16_t hsize;
    uint64_t size;
    memcpy(&hsize, p + 6, 2);
    memcpy(&size, p + 8, 8);
    const uint8_t* e = p + hsize;
    const uint8_t* end = e + size;
    while ((size_t)(end - e) >= 48) {
      uint16_t kind;
      uint32_t eh_size, payload, arch;
      uint64_t padded, flags;
      memcpy(&kind, e, 2);
      memcpy(&eh_size, e + 4, 4);
      memcpy(&padded, e + 8, 8);
      memcpy(&payload, e + 16, 4);
      memcpy(&arch, e + 28, 4);
      memcpy(&flags, e + 40, 8);
      if (eh_size < 48 || padded > (uint64_t)(end - e) - eh_size) throw std::string("fatbin entry runs past the image");
      const uint8_t* body = e + eh_size;
      uint64_t sz = payload ? payload : padded;
      if (kind == 2 && n_elf) ++*n_elf;
      if (kind == 1) {
        FatEntry fe{kind, arch, {}};
        if (flags & 0x8000)
          fe.data = zstd_block(body, sz);
        else if (flags & 0x2000) {
          uint64_t un;
          if (eh_size < 64) throw std::string("LZ4 entry without an uncompressed size");
          memcpy(&un, e + 56, 8);
          fe.data = lz4_block(body, sz, un);
        } else
          fe.data.assign((const char*)body, sz);
        while (!fe.data.empty() && fe.data.back() == '\0') fe.data.pop_back();
        out.push_back(std::move(fe));
      }
      e = body + padded;
    }
  } catch (const std::string& s) {
    if (err) *err = s;
  } catch (int) {
    if (err) *err = "corrupt LZ4 block in fatbin";
  }
  return out;
}

// ------------------------------------------------------------------ PTX -> gfx code object
// The translator is the spike-a Python program plus opt/llc/ld.lld (scripts/xv_translate.sh does the three
// steps). It runs as a subprocess the first time a PTX text is seen; results (and failures) are cached on disk
// under the sha256 of the PTX. Nothing here parses PTX, so a translator change needs no shim change.
inline std::string cache_dir() {
  static std::string d;
  if (d.empty()) {
    const char* e = getenv("XV_CACHE_DIR");
    d = e ? e : "/tmp/xvendor-cache-" + std::to_string((long)getuid());
    mkdir(d.c_str(), 0755);
  }
  return d;
}

inline bool read_file(const std::string& path, std::string* out) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  char buf[65536];
  size_t n;
  out->clear();
  while ((n = fread(buf, 1, sizeof buf, f)) > 0) out->append(buf, n);
  fclose(f);
  return true;
}

inline bool write_file(const std::string& path, const std::string& data) {
  std::string tmp = path + ".tmp" + std::to_string((long)getpid());
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) return false;
  bool ok = fwrite(data.data(), 1, data.size(), f) == data.size();
  ok = fclose(f) == 0 && ok;
  return ok && rename(tmp.c_str(), path.c_str()) == 0;
}

// Returns the code object bytes for `ptx`, or "" with *err set. `what` names the kernel/module for messages.
// kernel != nullptr/empty: translate only that .entry (ptx2gcn --kernel), so one kernel the translator rejects never takes
// the others of its module down. Empty kernel = the whole module (driver API cuModuleLoadData has no kernel name yet).
// kernel == "*": translate every kernel that can be translated into ONE code object (ptx2gcn --keep-going); *report then gets one
// line per entry, "ok NAME" or "fail NAME reason" (modules with __device__/__constant__ variables need one module so the
// variable exists once).
inline std::string translate_ptx(const std::string& ptx, const std::string& kernel, std::string* err, std::string* report = nullptr) {
  static std::mutex m;
  std::lock_guard<std::mutex> g(m);
  std::string key = Sha256::hex(kernel.empty() ? ptx : ptx + std::string(1, '\0') + "kernel=" + kernel + std::string(1, '\0')), base = cache_dir() + "/" + key, co;
  if (read_file(base + ".co", &co) && !co.empty()) {
    if (trace_on()) logf("translation cache hit %s", key.substr(0, 12).c_str());
    if (report) read_file(base + ".kernels", report);
    return co;
  }
  if (read_file(base + ".err", err)) return "";
  const char* script = getenv("XV_TRANSLATE");
  std::string sh = script ? script : "/tmp/xvendor-int/m1/scripts/xv_translate.sh";
  for (char c : kernel)
    if (!(isalnum((unsigned char)c) || c == '_' || c == '$' || c == '*')) { *err = "kernel name has unexpected characters"; return ""; }
  write_file(base + ".ptx", ptx);
  std::string cmd = "'" + sh + "' '" + base + ".ptx' '" + base + ".co' '" + kernel + "' > '" + base + ".log' 2>&1";
  if (trace_on()) logf("translating %s (%zu bytes of PTX)", key.substr(0, 12).c_str(), ptx.size());
  int rc = system(cmd.c_str());
  if (rc == 0 && read_file(base + ".co", &co) && !co.empty()) {
    if (report) read_file(base + ".kernels", report);
    return co;
  }
  std::string log;
  read_file(base + ".log", &log);
  // the translator's message is its last non-empty line ("ptx2gcn: unsupported: ...")
  while (!log.empty() && (log.back() == '\n' || log.back() == ' ')) log.pop_back();
  size_t nl = log.rfind('\n');
  std::string msg = nl == std::string::npos ? log : log.substr(nl + 1);
  if (msg.empty()) msg = "translator exited with status " + std::to_string(rc);
  write_file(base + ".err", msg);
  *err = msg;
  return "";
}

}  // namespace xv
