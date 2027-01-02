// Round 30 part B (patch 0101, docs/ollbig-r30.md): Ollama on the big card. VGPU_HOST_GPU_LOADALL (the first request) and VGPU_HOST_GPU_LIBSPAN
// (long prompts, below), each off unless set; read through r28_env, so 0090 may turn them on by name.
//
// What was measured (docs/ollbig-r30.md section 2): a server's first request is 2.2 s on qwen3.5:4b against 0.36 s natively whenever patch 0074
// (VGPU_HOST_GPU_LOAD) has no record of the program: the first run on a machine, any change of the runner's command line (another context length,
// another model: the record's key is the command line), and every run with VGPU_HOST_GPU_ROUTE_DIR=off. With a record the same request is 0.89 s. The
// difference is the card's PTX text work of 0074 (the fatbin's images decompressed, ptx_card_scan, scan_ptx_for_card, ptx_card_rewrite) done on
// the launching thread, one module at a time, while the other cores idle.
//
// With the switch on and no record of the program, every fatbin the program registers is offered to 0074's workers, with the arguments the
// launching thread will pass as the runtime knows them at its start (the card's architecture as the simulated profile gives it, the mode's
// switches, the write map's window). The launching thread takes a prepared result only under 0074's own rules (the same text byte for byte, every
// argument the same), so a wrong guess costs worker time and nothing else; what the card is given is the same text either way. A fatbin
// registered before the runtime starts waits in a list and is offered at the start. With a record, 0074 runs as before (its modules only).
//
// The cost is worker time and memory for modules the run never uses: libggml-cuda registers 153 fatbins with PTX for sm_120, a run uses 17-26.
// Text, threads and the environment only: no driver, no device (tests/unit/test_turbo_loadall_r30.cpp).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vgpu/host_gpu_r26_libs.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r28_load.hpp"

namespace vgpu::hostgpu::r30ollbig {

// VGPU_HOST_GPU_LOADALL, through r28_env: off unless set to something other than "", "0" or "off".
inline bool loadall_value_on(const char* v) { return r28load::env_on(v); }
inline bool loadall_on() { return loadall_value_on(r28_env("VGPU_HOST_GPU_LOADALL")); }

// The workers when every module is offered: VGPU_HOST_GPU_LOAD_THREADS when set (1 to 16, as 0074 reads it), else half the cores, at most 8
// (0074's own default, at most 4, was chosen for the 17-26 modules a record names).
inline unsigned loadall_threads(const char* v, unsigned cores) {
  if (v && *v) return r28load::env_threads(v, cores);
  const unsigned h = cores / 2;
  return h < 1 ? 1 : h > 8 ? 8 : h;
}

// (round 30 fold, docs/fold-r30.md) Whether a registered fatbin has a PTX image (kind 1, or 64 relocatable PTX), read on the container and entry headers
// only: nothing is decompressed. LOADALL offers only such fatbins: torch registers 476 fatbins with SASS alone, and the workers spent 2.4 s of CPU
// finding no PTX in them (resnet50 on the L4: +0.24 s per process). The wrapper and its one container as r28load::fatbin_digest and the worker's
// extract_ptx read them (a registered wrapper is read as one container). A wrapper or container header that does not parse answers true (the worker
// then finds what it finds, as before); an entry header that does not parse ends the walk.
inline bool fatbin_container_has_ptx(const unsigned char* c, uint64_t avail, uint64_t* used) {
  uint32_t magic = 0;
  uint16_t hs = 0;
  uint64_t body = 0;
  if (avail < 16) return false;
  std::memcpy(&magic, c, 4);
  std::memcpy(&hs, c + 6, 2);
  std::memcpy(&body, c + 8, 8);
  if (magic != 0xBA55ED50u || hs < 16 || body > avail || uint64_t{hs} + body > avail) return false;
  *used = uint64_t{hs} + body;
  const unsigned char* e = c + hs;
  const unsigned char* const end = e + body;
  while (end - e >= 48) {
    uint16_t kind = 0;
    uint32_t ehs = 0;
    uint64_t padded = 0;
    std::memcpy(&kind, e, 2);
    std::memcpy(&ehs, e + 4, 4);
    std::memcpy(&padded, e + 8, 8);
    if (kind == 1 || kind == 64) return true;
    if (ehs < 48 || uint64_t(end - e) < ehs || padded > uint64_t(end - e) - ehs) return false;
    e += ehs + padded;
  }
  return false;
}
inline bool fatbin_has_ptx(const void* wrapper) {
  if (!wrapper) return true;
  uint32_t magic = 0;
  std::memcpy(&magic, wrapper, 4);
  const unsigned char* inner = nullptr;
  std::memcpy(&inner, static_cast<const unsigned char*>(wrapper) + 8, sizeof inner);
  if (magic != 0x466243B1u || !inner) return true;
  uint16_t hs = 0;
  uint64_t body = 0;
  std::memcpy(&magic, inner, 4);
  std::memcpy(&hs, inner + 6, 2);
  std::memcpy(&body, inner + 8, 8);
  if (magic != 0xBA55ED50u || hs < 16 || uint64_t{hs} + body > (uint64_t{1} << 30)) return true;
  uint64_t used = 0;
  return fatbin_container_has_ptx(inner, uint64_t{hs} + body, &used);
}

// The arguments module_card and function_for pass (host_gpu.cpp), as the runtime knows them when it starts: `sm` the architecture images are
// chosen for (image_sm()), `ptxcard` VGPU_HOST_GPU_PTX_CARD (then ptx_card_scan runs, and the rewrite once the scan reads), the scan's three switches,
// `record` whether the card's stores are recorded (ptx_record and resident; the write map is made at the first rewrite), `base` the device's window
// (va_base) and `cells` the write map's size. The rewrite's own condition (the scan read the text) is the worker's to check, as 0074's prepare does.
inline r28load::Params loadall_params(int sm, bool ptxcard, bool printf_off, bool unref_ok, bool assert_off, bool record, uint64_t base, uint64_t cells) {
  r28load::Params p;
  p.sm = sm;
  p.scan = true;
  p.ptxcard = ptxcard;
  p.printf_off = printf_off;
  p.unref_ok = unref_ok;
  p.assert_off = assert_off;
  p.rewrite = ptxcard;
  p.record = ptxcard && record;   // (function_for passes its window and the map's size whether it records or not)
  p.base = ptxcard ? base : 0;
  p.cells = ptxcard ? cells : 0;
  return p;
}

// ---- VGPU_HOST_GPU_LIBSPAN (off unless set; read through r28_env) ----
// What was measured (docs/ollbig-r30.md section 4): gpt-oss:20b's 1766-token prompt took 4.7 s against 0.1 s natively, and 6.4 GB came back from the
// card. Its 288 cuBLAS products (bf16, 512 x 512 x 2880 and the like) all stayed on the host with "an operand is not inside one device allocation":
// ggml's memory pool maps its buffer in 2 MiB pieces (cuMemCreate + cuMemMap, each piece an allocation of the simulator's) and an activation of
// 2.8-4 MiB lies across two of them. lib_call looks each operand up as one allocation; the host computed the product, after the card's results
// came back for it, and the next launch pushed them again.
//
// With the switch on, an operand that lies across allocations is handed to lib_call as pieces, each inside one allocation: a contiguous operand
// (one column, or columns with no gap) is cut at the allocations' ends; a matrix with gaps is cut into runs of whole columns that share an
// allocation, and a column that crosses an end into two pieces. Every byte of a piece is a byte of the operand and every byte of the operand is in
// one piece: the pieces are pushed, kept, pulled and written back as the one region was (lib_deliver writes the same bytes). The library is called
// on the program's own addresses as before: the card maps each allocation at the simulator's address, so the operand is as contiguous on the card
// as it is in the simulator. An operand with a byte outside every allocation stays as it was (lib_call then refuses the call as before).

inline bool libspan_value_on(const char* v) { return r28load::env_on(v); }
inline bool libspan_on() { return libspan_value_on(r28_env("VGPU_HOST_GPU_LIBSPAN")); }

// `find(addr, &base, &size)`: the allocation holding byte `addr` (false: none). Fills `out` with the regions cut into pieces and answers whether any
// region was cut; false (out unspecified) when no region crosses an end or one cannot be cut (a byte outside every allocation, more than
// `max_pieces` pieces).
template <class Find>
bool libspan_split(const std::vector<LibRegion>& in, Find find, std::vector<LibRegion>& out, size_t max_pieces = 4096) {
  out.clear();
  bool cut = false;
  const auto piece = [](const LibRegion& r, uint64_t addr, uint64_t col_bytes, uint64_t cols, uint64_t ld) {
    LibRegion p = r;
    p.addr = addr;
    p.col_bytes = col_bytes;
    p.cols = cols;
    p.ld_bytes = cols > 1 ? ld : col_bytes;
    return p;
  };
  // A contiguous byte range [a, e) cut at the allocations' ends.
  const auto bytes = [&](const LibRegion& r, uint64_t a, uint64_t e) {
    while (a < e) {
      uint64_t base = 0, size = 0;
      if (!find(a, &base, &size) || a < base || a - base >= size) return false;
      const uint64_t end = base + size < e ? base + size : e;
      out.push_back(piece(r, a, end - a, 1, 0));
      if (out.size() > max_pieces) return false;
      a = end;
    }
    return true;
  };
  for (const LibRegion& r : in) {
    const uint64_t span = r.span();
    uint64_t base = 0, size = 0;
    if (!span || (find(r.addr, &base, &size) && r.addr >= base && r.addr - base < size && span <= size - (r.addr - base))) {
      out.push_back(r);   // (inside one allocation, or empty: as it was)
      continue;
    }
    cut = true;
    if (r.cols <= 1 || r.ld_bytes == r.col_bytes) {
      if (!bytes(r, r.addr, r.addr + span)) return false;
      continue;
    }
    // Columns with gaps: runs of whole columns inside one allocation; a column across an end in pieces of its own.
    uint64_t run_addr = 0, run_cols = 0, run_base = 0;
    const auto flush = [&] {
      if (run_cols) out.push_back(piece(r, run_addr, r.col_bytes, run_cols, r.ld_bytes));
      run_cols = 0;
      return out.size() <= max_pieces;
    };
    for (uint64_t c = 0; c < r.cols; ++c) {
      const uint64_t a = r.addr + c * r.ld_bytes;
      uint64_t b = 0, z = 0;
      if (!find(a, &b, &z) || a < b || a - b >= z) return false;
      if (r.col_bytes <= z - (a - b)) {
        if (run_cols && run_base == b) {
          ++run_cols;
          continue;
        }
        if (!flush()) return false;
        run_addr = a, run_cols = 1, run_base = b;
        continue;
      }
      if (!flush() || !bytes(r, a, a + r.col_bytes)) return false;
    }
    if (!flush()) return false;
  }
  return cut;
}

}  // namespace vgpu::hostgpu::r30ollbig
