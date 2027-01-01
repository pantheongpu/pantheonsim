// Loading a cubin: decoding its code, and giving its constant banks and
// variables device memory with relocations resolved. See vgpu/sass/exec.hpp.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "vgpu/error.hpp"
#include "vgpu/exec/devrt.hpp"
#include "ok_cache.hpp"
#include "vgpu/sass/exec.hpp"
#include "vgpu/sass/block_order.hpp"
#include "vgpu/sass/reloc_patch.hpp"

namespace vgpu::sass {

void annotate_instr(Instr& ins);   // exec.cpp: the facts Instr::cls, ::tensor and ::straight hold

bool runs_on(int cubin_sm, bool arch_specific, int device_sm) {
  if (arch_specific) return cubin_sm == device_sm;
  return cubin_sm / 10 == device_sm / 10 && cubin_sm <= device_sm;
}

const Code* Module::code_at_linear(uint64_t addr) const {
  for (const Code& c : code)
    if (addr >= c.base && addr < c.base + 16 * c.count) return &c;
  return nullptr;
}

void Module::index_code() {
  code_bases.clear();
  code_pages.clear();
  code_page_base = 0;
  for (size_t i = 0; i < code.size(); ++i) {
    // Each section must end at or before the next one starts (an empty one ends where it starts). Then at most one
    // section holds an address, and it is the last whose base is at or below it: the scan's first match.
    if (i + 1 < code.size() && (code[i].base + 16 * code[i].count < code[i].base ||
                                code[i].base + 16 * code[i].count > code[i + 1].base)) {
      code_bases.clear();
      return;
    }
    code_bases.push_back(code[i].base);
  }
  if (code.empty()) return;
  // The page table: every section starts on a 256-byte boundary (load() pads each to one), so a page belongs to at most
  // one section, and an empty section owns none.
  constexpr uint64_t kMaxPages = (uint64_t{64} << 20) / 256;
  const uint64_t first = code.front().base, end = code.back().base + 16 * code.back().count;
  if (end < first || (end - first + 255) / 256 > kMaxPages) return;
  for (const Code& c : code)
    if ((c.base - first) % 256 != 0) return;
  code_pages.assign(static_cast<size_t>((end - first + 255) / 256), 0);
  for (size_t i = 0; i < code.size(); ++i) {
    const uint64_t pages = (16 * code[i].count + 255) / 256;
    const size_t at = static_cast<size_t>((code[i].base - first) / 256);
    for (uint64_t k = 0; k < pages; ++k) code_pages[at + static_cast<size_t>(k)] = static_cast<uint32_t>(i + 1);
  }
  code_page_base = first;
}

const Code* Module::code_at(uint64_t addr) const {
  if (!code_pages.empty()) {
    const uint64_t page = (addr - code_page_base) >> 8;
    if (addr < code_page_base || page >= code_pages.size()) return nullptr;
    const uint32_t idx = code_pages[static_cast<size_t>(page)];
    if (!idx) return nullptr;
    const Code& c = code[idx - 1];
    return addr >= c.base && addr < c.base + 16 * c.count ? &c : nullptr;
  }
  if (code_bases.size() != code.size() || code.empty()) return code_at_linear(addr);
  const auto it = std::upper_bound(code_bases.begin(), code_bases.end(), addr);
  if (it == code_bases.begin()) return nullptr;
  const Code& c = code[static_cast<size_t>(it - code_bases.begin()) - 1];
  return addr >= c.base && addr < c.base + 16 * c.count ? &c : nullptr;
}

// An instruction the decoder does not know is kept as an unknown one and
// reported if it is ever reached -- a kernel may carry code no launch executes.
const Instr& Code::instr(size_t i) const {
  // Every fetch comes through here; once decoded, an acquire load is all it
  // costs (std::call_once's own fast path showed in profiles).
  if (decoded_->ready.load(std::memory_order_acquire)) [[likely]] return decoded_->instrs[i];
  std::call_once(decoded_->once, [&] {
    std::vector<Instr>& out = decoded_->instrs;
    out.reserve(count);
    for (size_t k = 0; k < count; ++k) {
      Word w;
      std::memcpy(&w.lo, &(*bytes)[16 * k], 8);
      std::memcpy(&w.hi, &(*bytes)[16 * k + 8], 8);
      try {
        Instr ins = decode(w, 16 * k, sm);
        annotate_instr(ins);
        out.push_back(std::move(ins));
      } catch (const Error& e) {
        Instr bad;
        bad.w = w;
        bad.pc = 16 * k;
        bad.sm = sm;
        bad.op = Op::Unknown;
        bad.mnemonic = e.what();
        annotate_instr(bad);
        out.push_back(std::move(bad));
      }
    }
    decoded_->ready.store(true, std::memory_order_release);
  });
  return decoded_->instrs[i];
}

namespace {

// The functions a module may call that VirtualGPU provides itself. New ones
// go at the end: each one's address is its place in the list.
//
// The device runtime (dynamic parallelism) comes as a library linked into the
// cubin (libcudadevrt), whose functions reach the driver through calls it
// leaves undefined (__cuda_syscall_cnpv2*). What runs here instead are its
// public entry points, as cuda_device_runtime_api.h declares them (the
// __cudaCDP2 names CUDA 12's CDP2 compiles cudaGetLastError and the rest
// to, and the documented cudaGetParameterBufferV2 / cudaLaunchDeviceV2 a
// <<<>>> in device code becomes): a call to one is a call to the builtin, and
// the library's own code for it never runs. These are the ones the PTX
// engine implements (src/exec/interpreter.cpp).
const char* const kBuiltins[] = {
    "vprintf", "malloc", "free", "__assertfail", "cudaGraphSetConditional",
    "__cudaCDP2GetParameterBufferV2", "cudaGetParameterBufferV2",
    "__cudaCDP2LaunchDeviceV2", "__cudaCDP2LaunchDeviceV2_ptsz", "cudaLaunchDeviceV2", "cudaLaunchDeviceV2_ptsz",
    "__cudaCDP2GetLastError", "__cudaCDP2PeekAtLastError", "__cudaCDP2GetDevice", "__cudaCDP2GetDeviceCount",
    "__cudaCDP2StreamCreateWithFlags", "__cudaCDP2EventCreateWithFlags", "__cudaCDP2StreamDestroy",
    "__cudaCDP2EventDestroy", "__cudaCDP2EventRecord", "__cudaCDP2EventRecord_ptsz",
    "__cudaCDP2EventRecordWithFlags", "__cudaCDP2EventRecordWithFlags_ptsz", "__cudaCDP2StreamWaitEvent",
    "__cudaCDP2StreamWaitEvent_ptsz",
    // Graph launch from the device, and the two driver entry points the
    // device runtime library's own last-error code is built on (its
    // GetLastError reads the per-thread error, SetLastError writes it).
    "cudaGraphLaunch", "__cuda_syscall_cnpv2GetLastError", "__cuda_syscall_cnpv2SetLastError"};

// kBuiltins, then the rest of the device runtime's entry points (devrt.hpp)
// under both the CDP2 and the CDP1 names, in that order: a builtin's address
// is its place in the list, so a name already above keeps it and the new ones
// follow.
const std::vector<std::string>& builtin_names() {
  static const std::vector<std::string> v = [] {
    std::vector<std::string> out(std::begin(kBuiltins), std::end(kBuiltins));
    for (const std::string& n : exec::devrt::names())
      if (std::find(out.begin(), out.end(), n) == out.end()) out.push_back(n);
    return out;
  }();
  return v;
}

bool is_bank(const std::string& name, unsigned* bank) {
  // ".nv.constant<N>" or ".nv.constant<N>.<kernel>"
  if (name.rfind(".nv.constant", 0) != 0) return false;
  size_t i = 12;
  unsigned n = 0;
  bool digits = false;
  while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
    n = n * 10 + static_cast<unsigned>(name[i++] - '0');
    digits = true;
  }
  if (!digits || (i < name.size() && name[i] != '.')) return false;
  *bank = n;
  return true;
}

}  // namespace

// Writes `value` into the instruction a code relocation names (vgpu/sass/reloc_patch.hpp).
static void patch_code(CubinSection& s, const CubinReloc& r, uint64_t value) { patch_code_word(&s.bytes[r.offset], r.type, value); }

// `mem` null: an analysis-only load (analyze()): the code is placed, decoded when asked for and its relocations that name code or a function the
// simulator provides are applied, but nothing is checked against a device and no device memory is taken (the variables and banks get addresses
// that exist nowhere, and their bytes are not written).
static thread_local bool t_borrow_image = false;
void borrow_next_image(bool on) { t_borrow_image = on; }

static std::shared_ptr<Module> load_impl(const uint8_t* image, size_t size, MemoryManager* mem, const DeviceProfile* profile) {
  auto m = std::make_shared<Module>();
  m->cubin = parse_cubin(image, size);
  // (round 18, patch 0036: VGPU_HOST_GPU=off or 0 is no host-GPU mode, and no copy of the image is kept for it; a borrowed image is not copied)
  const bool borrow = t_borrow_image;
  t_borrow_image = false;
  if (const char* hg = std::getenv("VGPU_HOST_GPU"); mem && hg && *hg && std::strcmp(hg, "off") != 0 && std::strcmp(hg, "0") != 0) {
    if (borrow) m->image.borrow(image, size);
    else m->image.assign(image, image + size);
  }
  const Cubin& c = m->cubin;
  m->sm = c.sm;
  if (profile) {
    const int device_sm = profile->cc_major * 10 + profile->cc_minor;
    if (!runs_on(c.sm, c.arch_specific, device_sm))
      throw Error(Err::UnsupportedPtx, "cubin built for sm_" + std::to_string(c.sm) + " does not run on " + profile->id +
                                           " (sm_" + std::to_string(device_sm) + ")");
  }
  uint64_t fake_va = 0x100000000000ull;   // (analysis only)

  // Code: every .text section, placed in the code window; each is decoded
  // when it first runs (Code::instr). The cubin's sections outlive them.
  // A device function the device link cloned (one copy per kernel that calls it, each with the constants
  // of its own kernel) has the same section name in every copy, so a symbol is placed by its section's
  // index, never by the name.
  constexpr size_t kNone = static_cast<size_t>(-1);
  std::vector<size_t> code_of(c.sections.size(), kNone);
  uint64_t code_va = kCodeBase;
  for (size_t si = 0; si < c.sections.size(); ++si) {
    const CubinSection& s = c.sections[si];
    if (s.name.rfind(".text.", 0) != 0) continue;
    if (s.bytes.empty()) continue;   // (round 30 part H, patch 0107: another kernel's code, cut out of the image; a real one is never empty)
    Code code;
    code.section = s.name;
    code.base = code_va;
    code.count = s.bytes.size() / 16;
    code.sm = c.sm;
    code.bytes = &s.bytes;
    const size_t n = code.count;
    code_va += (16 * n + 0xff) & ~uint64_t{0xff};
    if (!m->code_index.count(s.name)) m->code_index[s.name] = m->code.size();   // the first copy, for the name
    code_of[si] = m->code.size();
    m->code.push_back(std::move(code));
  }
  m->index_code();
  for (size_t i = 0; i < c.kernels.size(); ++i) {
    if (!m->code_index.count(c.kernels[i].text_section))
      throw Error(Err::InvalidValue, "cubin: kernel " + c.kernels[i].name + " has no code");
    m->kernel_index[c.kernels[i].name] = i;
  }
  m->statics_slots = std::make_unique<std::atomic<const Module::KernelStatics*>[]>(c.kernels.size());

  // Device memory for everything a kernel addresses: constant banks (except
  // bank 0, which each launch builds) and the module's variables.
  std::map<std::string, uint64_t> section_va;
  try {
    for (const CubinSection& s : c.sections) {
      unsigned bank = 0;
      const bool is_const = is_bank(s.name, &bank) && bank != 0;
      const bool is_var = s.name == ".nv.global" || s.name == ".nv.global.init";
      if (!is_const && !is_var) continue;
      if (s.size == 0) continue;
      uint64_t va;
      if (mem) {
        va = mem->alloc(s.size);
        m->allocations.push_back(va);
        if (!s.bytes.empty()) mem->write(va, s.bytes.data(), s.bytes.size());
      } else {
        va = fake_va;
        fake_va += (s.size + 0xffff) & ~uint64_t{0xffff};
      }
      section_va[s.name] = va;
      if (is_const) m->bank_va[s.name] = va;
    }
    for (const CubinSymbol& sym : c.symbols) {
      if (sym.function || sym.name.empty() || sym.section.empty()) continue;
      const auto it = section_va.find(sym.section);
      if (it == section_va.end() || sym.name[0] == '.') continue;
      m->symbol_va[sym.name] = it->second + sym.value;
      m->symbol_size[sym.name] = sym.size;
      if (sym.managed) m->managed.push_back(sym.name);
    }
    const std::vector<std::string>& names = builtin_names();
    size_t nb = names.size();
    for (size_t i = 0; i < nb; ++i) m->builtins[kBuiltinBase + 16 * i] = names[i];
    // A function the cubin calls but does not define, and that is not one
    // of the above: the device runtime library's driver entry points, which
    // only the library's own code calls (and the builtins run in its place).
    // Each gets an address of its own, so the module loads; calling it
    // fails, naming it (Runner::builtin_call).
    for (const CubinSymbol& sym : c.symbols) {
      if (!sym.function || !sym.section.empty() || sym.name.empty()) continue;
      bool known = false;
      for (const auto& [addr, b] : m->builtins) known = known || b == sym.name;
      if (!known) m->builtins[kBuiltinBase + 16 * nb++] = sym.name;
    }
    for (const CubinSymbol& sym : c.symbols)
      if (exec::devrt::lookup(sym.name) != exec::devrt::Fn::None) m->device_launches = true;

    // A relocation's symbol: a variable, a function VirtualGPU provides, a
    // function's code, or a section. *in_code is set for code, whose offset
    // in its section is *code_off.
    const auto resolve = [&](const CubinReloc& r, bool* in_code, uint64_t* code_off) -> uint64_t {
      const std::string& name = r.symbol;
      *in_code = false;
      // The symbol the relocation names, by its index: names of local
      // symbols repeat once units are linked (each has its "$str" strings;
      // a program using dynamic parallelism has the device runtime
      // library's too, and its printf printed "cudaSuccess"). A function
      // VirtualGPU provides is still the builtin, even where the cubin
      // carries code for it (the device runtime's).
      if (r.symbol_index < c.symbols.size()) {
        const CubinSymbol& sym = c.symbols[r.symbol_index];
        bool builtin = false;
        for (const auto& [addr, b] : m->builtins) builtin = builtin || (sym.function && b == name);
        if (!builtin && !sym.section.empty()) {
          if (sym.section_idx != kNone && code_of[sym.section_idx] != kNone) {
            *in_code = true;
            *code_off = sym.value;
            return m->code[code_of[sym.section_idx]].base + sym.value;
          }
          if (const auto sec = section_va.find(sym.section); sec != section_va.end()) return sec->second + sym.value;
        }
      }
      if (const auto v = m->symbol_va.find(name); v != m->symbol_va.end()) return v->second;
      for (const auto& [addr, b] : m->builtins)
        if (b == name) return addr;
      for (const CubinSymbol& sym : c.symbols) {
        if (sym.name != name || sym.section.empty()) continue;
        if (sym.section_idx != kNone && code_of[sym.section_idx] != kNone) {
          *in_code = true;
          *code_off = sym.value;
          return m->code[code_of[sym.section_idx]].base + sym.value;
        }
        if (const auto sec = section_va.find(sym.section); sec != section_va.end()) return sec->second + sym.value;
      }
      throw Error(Err::NotFound, "cubin: relocation against unknown symbol " + name);
    };

    // Relocations. In data, an address: R_CUDA_64 (2), R_CUDA_G64 (4, a
    // global's, which the device runtime library's tables use), or a
    // kernel's function descriptor, R_CUDA_FUNC_DESC_64 (35), which here is
    // the kernel's code address (what a device-side launch names the kernel
    // by). In code, which CUDA 12.0's ptxas writes for addresses CUDA 13's
    // loads from bank 4: the low (56) or high (57) half of one in a MOV's
    // 32-bit immediate -- or a function descriptor's halves (62, 63: a
    // <<<>>> in device code puts the child's in a UMOV pair) -- and a
    // CALL.ABS.NOINC's target, 49 bits at 32 (58), or from sm_90 in 4-byte
    // units at 16-23 and 34-80 (75). Names as cuobjdump -elf prints them.
    // Code addresses are absolute (see RET).
    // Any other kind is refused by name rather than left
    // unpatched. The debug sections a -G build carries (.debug_line,
    // .debug_frame, ...) are never loaded, so their relocations do not matter.
    for (CubinSection& s : m->cubin.sections) {
      if (s.relocs.empty() || s.name.rfind(".debug_", 0) == 0 || s.name.rfind(".nv_debug", 0) == 0) continue;
      const bool code = m->code_index.count(s.name) != 0;
      const auto dst = section_va.find(s.name);
      if (!code && dst == section_va.end())
        throw Error(Err::UnsupportedPtx, "cubin: relocations in " + s.name + " are not supported yet");
      for (const CubinReloc& r : s.relocs) {
        // In data, R_CUDA_G64 (4) is an address too: NVIDIA's device link
        // writes it for a __device__ pointer initialised to a variable's
        // address (&array[2]), which nvJitLink's output keeps for the loader;
        // and so is R_CUDA_FUNC_DESC_64 (35), a function pointer in a table
        // (the device runtime -rdc builds link in has one), since a
        // function's descriptor here is its code address.
        const bool known = code ? code_reloc_type(r.type) : (r.type == 2 || r.type == 4 || r.type == 35);
        if (!known)
          throw Error(Err::UnsupportedPtx,
                      "cubin: relocation type " + std::to_string(r.type) + " in " + s.name + " is not supported yet");
        bool in_code = false;
        uint64_t code_off = 0;
        const uint64_t target = resolve(r, &in_code, &code_off);
        if (!code) {
          const uint64_t value = target + static_cast<uint64_t>(r.addend);
          if (mem) mem->write(dst->second + r.offset, &value, 8);
          continue;
        }
        if (r.offset + 16 > s.bytes.size())
          throw Error(Err::InvalidValue, "cubin: a relocation past the end of " + s.name);
        // A code address is written absolute: a -G build returns across
        // sections (each function in its own) through MOV'd addresses of
        // the caller plus an offset, which RET then takes as they are.
        (void)code_off;
        patch_code(s, r, target + static_cast<uint64_t>(r.addend));
      }
    }
  } catch (...) {
    if (mem) unload(*m, *mem);
    throw;
  }
  m->section_va = std::move(section_va);
  return m;
}

std::shared_ptr<Module> load(const uint8_t* image, size_t size, MemoryManager& mem, const DeviceProfile& profile) { return load_impl(image, size, &mem, &profile); }

std::shared_ptr<Module> analyze(const uint8_t* image, size_t size) { return load_impl(image, size, nullptr, nullptr); }

void rebind(Module& m, MemoryManager& mem, const std::string& name, uint64_t va) {
  const auto it = m.symbol_va.find(name);
  if (it == m.symbol_va.end()) throw Error(Err::NotFound, "cubin: no variable " + name + " to move");
  it->second = va;
  for (CubinSection& s : m.cubin.sections) {
    if (s.name.rfind(".debug_", 0) == 0 || s.name.rfind(".nv_debug", 0) == 0) continue;
    const bool code = m.code_index.count(s.name) != 0;
    const auto dst = m.section_va.find(s.name);
    for (const CubinReloc& r : s.relocs) {
      if (r.symbol != name) continue;
      const uint64_t value = va + static_cast<uint64_t>(r.addend);
      if (code) patch_code(s, r, value);
      else if (dst != m.section_va.end()) mem.write(dst->second + r.offset, &value, 8);
    }
  }
}

bool runs_instr(const Instr& ins);   // exec.cpp

namespace {

// The instruction words unsupported() has already seen decode and run, per thread: the cubins of one process
// (the kernels of a PyTorch build, one fatbin per source file) repeat the same words many times over, and
// deciding a word again costs a full decode. Exact: a slot holds the whole 128 bits and the architecture, so a
// hit is the very word that passed before, and decode/runs_instr depend on nothing else (a branch's pc only
// shapes its label operand). Only words that passed are kept; the first one that does not is found by the
// ordinary path, so the answer and its text are the same as without the table.
class OkWords {
 public:
  bool contains(int sm, const Word& w) const {
    const Table* t = find(sm);
    if (!t) return false;
    if (!w.lo && !w.hi) return t->zero;   // an empty slot is all zero, so that word is kept apart
    if (t->slots.empty()) return false;
    for (size_t i = hash(w) & t->mask;; i = (i + 1) & t->mask) {
      const Slot& s = t->slots[i];
      if (!s.lo && !s.hi) return false;
      if (s.lo == w.lo && s.hi == w.hi) return true;
    }
  }
  // Starts the memory read contains() will need, a few words before it does.
  void prefetch(int sm, const Word& w) const {
    const Table* t = find(sm);
    if (t && !t->slots.empty()) __builtin_prefetch(&t->slots[hash(w) & t->mask]);
  }
  void insert(int sm, const Word& w) {
    Table& t = table(sm);
    if (!w.lo && !w.hi) {
      t.zero = true;
      return;
    }
    if (t.slots.empty()) grow(t, size_t{1} << 14);
    if ((t.count + 1) * 2 > t.slots.size()) {
      if (t.slots.size() >= kMaxSlots) return;   // full: later words are decided afresh, as before the table
      grow(t, t.slots.size() * 2);
    }
    size_t i = hash(w) & t.mask;
    while (t.slots[i].lo || t.slots[i].hi) {
      if (t.slots[i].lo == w.lo && t.slots[i].hi == w.hi) return;
      i = (i + 1) & t.mask;
    }
    t.slots[i] = {w.lo, w.hi};
    ++t.count;
  }

 private:
  struct Slot {
    uint64_t lo = 0, hi = 0;
  };
  struct Table {
    int sm = 0;
    bool zero = false;
    std::vector<Slot> slots;
    size_t mask = 0, count = 0;
  };
  static constexpr size_t kMaxSlots = size_t{1} << 21;   // 32 MB at most per architecture
  static size_t hash(const Word& w) {
    uint64_t h = w.lo * 0x9e3779b97f4a7c15ull ^ w.hi * 0xc2b2ae3d27d4eb4full;
    h ^= h >> 29;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 32;
    return static_cast<size_t>(h);
  }
  const Table* find(int sm) const {
    for (const Table& t : tables_)
      if (t.sm == sm) return &t;
    return nullptr;
  }
  Table& table(int sm) {
    for (Table& t : tables_)
      if (t.sm == sm) return t;
    tables_.emplace_back();
    tables_.back().sm = sm;
    return tables_.back();
  }
  static void grow(Table& t, size_t n) {
    std::vector<Slot> old = std::move(t.slots);
    t.slots.assign(n, Slot{});
    t.mask = n - 1;
    for (const Slot& s : old) {
      if (!s.lo && !s.hi) continue;
      size_t i = hash(Word{s.lo, s.hi}) & t.mask;
      while (t.slots[i].lo || t.slots[i].hi) i = (i + 1) & t.mask;
      t.slots[i] = s;
    }
  }
  std::vector<Table> tables_;
};

}  // namespace

uint64_t unsupported_cache_hits() { return okcache::hits(); }

std::string unsupported(const uint8_t* image, size_t size) {
  // VGPU_SASS_REFUSE changes the answer, so neither the file of images found to run in full nor the table of words
  // is used while it is set.
  const char* refuse = std::getenv("VGPU_SASS_REFUSE");
  const bool memo = !(refuse && *refuse);
  okcache::Key ok_key;
  if (memo) {
    ok_key = okcache::key_of(image, size);
    if (okcache::known(ok_key)) return {};
  }
  const Cubin c = parse_cubin(image, size);
  // Relocations the loader applies (see load), against symbols it can
  // resolve: the module's own, or a function VirtualGPU provides (the device
  // runtime's entry points included). Anything else leaves the module to its
  // PTX rather than failing to load.
  for (const CubinSection& s : c.sections) {
    if (s.relocs.empty() || s.name.rfind(".debug_", 0) == 0 || s.name.rfind(".nv_debug", 0) == 0) continue;
    const bool code = s.name.rfind(".text.", 0) == 0;
    for (const CubinReloc& r : s.relocs) {
      const bool known = code ? (r.type == 56 || r.type == 57 || r.type == 58 || r.type == 62 || r.type == 63 ||
                                 r.type == 75)
                              : (r.type == 2 || r.type == 4 || r.type == 35);
      if (!known) return "relocation type " + std::to_string(r.type) + " in " + s.name;
      // The device runtime library's driver entry points (__cuda_syscall_*)
      // are left undefined by every -rdc build that uses dynamic parallelism;
      // only the library's own code calls them, and the builtins run in its
      // place, so the loader gives them stub addresses (load) and the module
      // stays on SASS.
      const std::vector<std::string>& names = builtin_names();
      // Other driver routines (__cuda_syscall_tex_grad_3d_v4_f32_f32, which sm_90 and later call for tex3DGrad) are no library's own code: a
      // call to one that the executor does not provide ran a stub that returned nothing, and the kernel stored the register it left (#753:
      // every 3D tex.grad case of an sm_90 build came out as the same garbage). Such a module is left to its PTX, whose tex.grad is the
      // RTX 3060's, rather than run on a stub. The two bulk-copy syscalls of sm_120 are the executor's (#751).
      bool resolved = std::find(names.begin(), names.end(), r.symbol) != names.end() ||
                      r.symbol.rfind("__cuda_syscall_cnp", 0) == 0 || r.symbol == "__cuda_syscall_cp_async_bulk_unicast" ||
                      r.symbol == "__cuda_syscall_cp_async_bulk_multicast";
      for (const CubinSymbol& sym : c.symbols) resolved = resolved || (sym.name == r.symbol && !sym.section.empty());
      if (!resolved) return "a call to " + r.symbol + ", which VirtualGPU's SASS path does not provide";
    }
  }
  // VGPU_SASS_REFUSE=<op>: treat that op as unsupported, for testing the
  // fallback to PTX.
  static thread_local OkWords seen;
  for (const CubinSection& s : c.sections) {
    if (s.name.rfind(".text.", 0) != 0) continue;
    for (size_t i = 0; i + 16 <= s.bytes.size(); i += 16) {
      Word w;
      std::memcpy(&w.lo, &s.bytes[i], 8);
      std::memcpy(&w.hi, &s.bytes[i + 8], 8);
      if (memo) {
        // Fetch the table's memory for the word kAhead on: the table is megabytes, and each look-up would wait for it.
        constexpr size_t kAhead = 16;
        if (i + 16 * kAhead + 16 <= s.bytes.size()) {
          Word ahead;
          std::memcpy(&ahead.lo, &s.bytes[i + 16 * kAhead], 8);
          std::memcpy(&ahead.hi, &s.bytes[i + 16 * kAhead + 8], 8);
          seen.prefetch(c.sm, ahead);
        }
        if (seen.contains(c.sm, w)) continue;
      }
      const auto at = [&] {
        char b[96];
        std::snprintf(b, sizeof b, "sm_%d %s+0x%zx: ", c.sm, s.name.c_str() + 6, i);
        return std::string(b);
      };
      try {
        const Instr ins = decode(w, i, c.sm);
        if (!runs_instr(ins) || (refuse && *refuse && ins.mnemonic == refuse)) return at() + to_text(ins);
      } catch (const Error& e) {
        return at() + e.message();
      }
      if (memo) seen.insert(c.sm, w);
    }
  }
  if (memo) okcache::remember(ok_key);
  return {};
}

std::vector<std::string> reachable(const Module& m, const std::string& kernel) {
  std::vector<std::string> out, todo{kernel};
  const auto add = [&](const std::string& callee) {
    if (callee == kernel || std::find(out.begin(), out.end(), callee) != out.end()) return;
    out.push_back(callee);
    todo.push_back(callee);
  };
  while (!todo.empty()) {
    const std::string f = todo.back();
    todo.pop_back();
    for (const auto& [caller, callee] : m.cubin.calls)
      if (caller == f) add(callee);
    // CUDA 12.0's cubins name a call to malloc, free or vprintf only in the
    // relocation of its CALL.ABS.NOINC, not in the call graph.
    const std::string text = ".text." + f;
    for (const CubinSection& s : m.cubin.sections)
      if (s.name == text)
        for (const CubinReloc& r : s.relocs)
          if (r.type == 58 || r.type == 75) add(r.symbol);
  }
  return out;
}

bool kernel_sees_block_order(const Module& m, const CubinKernel& k) {
  {
    std::lock_guard<std::mutex> g(m.polling_mu);
    if (const auto it = m.block_order.find(k.name); it != m.block_order.end()) return it->second;
  }
  const std::vector<std::string> callees = reachable(m, k.name);
  // (a kernel that can print, by itself or in a function it calls: the lines of two blocks come out in the order the blocks ran)
  bool sees = std::find(callees.begin(), callees.end(), "vprintf") != callees.end();
  for (const CubinSection& s : m.cubin.sections) {
    if (sees) break;
    if (s.name.rfind(".text.", 0) != 0) continue;
    if (s.name != k.text_section && std::find(callees.begin(), callees.end(), s.name.substr(6)) == callees.end()) continue;
    for (size_t i = 0; i + 16 <= s.bytes.size() && !sees; i += 16) {
      Word w;
      std::memcpy(&w.lo, &s.bytes[i], 8);
      std::memcpy(&w.hi, &s.bytes[i + 8], 8);
      try {
        sees = sees_block_order(decode(w, i, m.cubin.sm));
      } catch (const Error&) {
        // (a word the decoder refuses: the kernel cannot run it either)
      }
    }
  }
  std::lock_guard<std::mutex> g(m.polling_mu);
  m.block_order[k.name] = sees;
  return sees;
}

void unload(Module& m, MemoryManager& mem) {
  for (uint64_t va : m.allocations) {
    try {
      mem.free(va);
    } catch (const Error&) {
      // already gone (a device reset)
    }
  }
  m.allocations.clear();
}

}  // namespace vgpu::sass
