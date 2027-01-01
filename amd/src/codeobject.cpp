#include "vgpu/amd_codeobject.hpp"

#include <cstring>
#include <algorithm>
#include <map>
#include <string_view>
#include <unordered_map>

#include "load_pages.hpp"
#include "vgpu/error.hpp"

namespace vgpu::amd {
namespace {

// ---- The bytes ------------------------------------------------------------------

// Reads little-endian fields, refusing anything that runs past the end rather
// than reading whatever follows: a code object is a file, and files are
// truncated.
struct Reader {
  std::string_view b;
  const std::string& origin;

  void need(uint64_t at, uint64_t n) const {
    if (at + n > b.size() || at + n < at)
      throw Error::make(Err::ProfileParse, origin, ": truncated at byte ", at);
  }
  uint8_t u8(uint64_t at) const {
    need(at, 1);
    return static_cast<uint8_t>(b[at]);
  }
  // A field of n bytes: in range, one read (the file is little-endian, as is every host this runs on); out of range, the
  // byte-by-byte reads, which refuse at the first byte that is not there.
  template <typename T>
  T field(uint64_t at) const {
    if (at + sizeof(T) <= b.size() && at + sizeof(T) >= at) {
      T v;
      std::memcpy(&v, b.data() + at, sizeof(T));
      return v;
    }
    T v = 0;
    for (size_t i = 0; i < sizeof(T); ++i) v |= static_cast<T>(u8(at + i)) << (8 * i);
    return v;
  }
  uint16_t u16(uint64_t at) const { return field<uint16_t>(at); }
  uint32_t u32(uint64_t at) const { return field<uint32_t>(at); }
  uint64_t u64(uint64_t at) const { return field<uint64_t>(at); }
  std::string str(uint64_t at, uint64_t n) const {
    need(at, n);
    return std::string(b.substr(at, n));
  }
  // A NUL-terminated string in a table, as a view of the file's own bytes.
  std::string_view cview(uint64_t at) const {
    if (at < b.size()) {
      const char* p = b.data() + at;
      if (const void* z = std::memchr(p, 0, b.size() - at)) return {p, static_cast<size_t>(static_cast<const char*>(z) - p)};
    }
    for (uint64_t i = at; u8(i); ++i) {}   // (no terminator before the end of the file: refuses, as it always did)
    return {};
  }
  std::string cstr(uint64_t at) const { return std::string(cview(at)); }
};

// ---- MessagePack ----------------------------------------------------------------
//
// MessagePack numbers are big-endian, unlike every field of the ELF around
// them, so they are read here rather than through Reader.
//
// The metadata note is a MessagePack document (msgpack.org's format): maps of
// strings to values. Only what the metadata uses is read -- maps, arrays,
// strings, integers and booleans -- and anything else is an error rather than
// a value quietly misread.
struct Msgpack {
  enum class Kind { Int, Str, Array, Map, Bool, Nil };
  Kind kind = Kind::Nil;
  int64_t i = 0;
  bool b = false;
  std::string s;
  std::vector<Msgpack> list;
  // A map's keys and values side by side (a vector of pairs of Msgpack is a vector of an incomplete type here, which clang's libstdc++ refuses).
  std::vector<Msgpack> map_keys, map_values;

  const Msgpack* at(std::string_view key) const {
    for (size_t n = 0; n < map_keys.size(); ++n)
      if (map_keys[n].kind == Kind::Str && map_keys[n].s == key) return &map_values[n];
    return nullptr;
  }
  int64_t number(std::string_view key, int64_t fallback = 0) const {
    const Msgpack* v = at(key);
    return v && v->kind == Kind::Int ? v->i : fallback;
  }
  std::string text(std::string_view key) const {
    const Msgpack* v = at(key);
    return v && v->kind == Kind::Str ? v->s : "";
  }
};

// A big-endian field of `n` bytes.
uint64_t be(const Reader& r, uint64_t at, uint32_t n) {
  uint64_t v = 0;
  for (uint32_t i = 0; i < n; ++i) v = v << 8 | r.u8(at + i);
  return v;
}

Msgpack parse_msgpack(const Reader& r, uint64_t& at, uint64_t end, int depth = 0) {
  if (depth > 32) throw Error::make(Err::ProfileParse, r.origin, ": metadata nested past 32 deep");
  if (at >= end) throw Error::make(Err::ProfileParse, r.origin, ": metadata ends early");
  Msgpack v;
  const uint8_t tag = r.u8(at++);
  const auto bytes = [&](uint64_t n) {
    std::string s = r.str(at, n);
    at += n;
    return s;
  };
  // (A count is the document's claim, not a size to allocate for: room for no more than the bytes left could hold, at
  // least a byte an element.)
  const auto room = [&](uint64_t n) { return static_cast<size_t>(std::min<uint64_t>(n, end > at ? end - at : 0)); };
  const auto fill_array = [&](uint64_t n) {
    v.kind = Msgpack::Kind::Array;
    v.list.reserve(room(n));
    for (uint64_t i = 0; i < n; ++i) v.list.push_back(parse_msgpack(r, at, end, depth + 1));
  };
  const auto fill_map = [&](uint64_t n) {
    v.kind = Msgpack::Kind::Map;
    v.map_keys.reserve(room(n));
    v.map_values.reserve(room(n));
    for (uint64_t i = 0; i < n; ++i) {
      Msgpack key = parse_msgpack(r, at, end, depth + 1);
      v.map_keys.push_back(std::move(key));
      v.map_values.push_back(parse_msgpack(r, at, end, depth + 1));
    }
  };
  if (tag <= 0x7F) {   // positive fixint
    v.kind = Msgpack::Kind::Int;
    v.i = tag;
  } else if (tag >= 0xE0) {   // negative fixint
    v.kind = Msgpack::Kind::Int;
    v.i = static_cast<int8_t>(tag);
  } else if ((tag & 0xF0) == 0x80) {
    fill_map(tag & 0x0F);
  } else if ((tag & 0xF0) == 0x90) {
    fill_array(tag & 0x0F);
  } else if ((tag & 0xE0) == 0xA0) {
    v.kind = Msgpack::Kind::Str;
    v.s = bytes(tag & 0x1F);
  } else {
    switch (tag) {
      case 0xC0: v.kind = Msgpack::Kind::Nil; break;
      case 0xC2:
      case 0xC3:
        v.kind = Msgpack::Kind::Bool;
        v.b = tag == 0xC3;
        break;
      case 0xCC: v.kind = Msgpack::Kind::Int; v.i = static_cast<int64_t>(be(r, at, 1)); at += 1; break;
      case 0xCD: v.kind = Msgpack::Kind::Int; v.i = static_cast<int64_t>(be(r, at, 2)); at += 2; break;
      case 0xCE: v.kind = Msgpack::Kind::Int; v.i = static_cast<int64_t>(be(r, at, 4)); at += 4; break;
      case 0xCF: v.kind = Msgpack::Kind::Int; v.i = static_cast<int64_t>(be(r, at, 8)); at += 8; break;
      case 0xD0: v.kind = Msgpack::Kind::Int; v.i = static_cast<int8_t>(be(r, at, 1)); at += 1; break;
      case 0xD1: v.kind = Msgpack::Kind::Int; v.i = static_cast<int16_t>(be(r, at, 2)); at += 2; break;
      case 0xD2: v.kind = Msgpack::Kind::Int; v.i = static_cast<int32_t>(be(r, at, 4)); at += 4; break;
      case 0xD3: v.kind = Msgpack::Kind::Int; v.i = static_cast<int64_t>(be(r, at, 8)); at += 8; break;
      case 0xD9: { const uint32_t n = static_cast<uint32_t>(be(r, at, 1)); at += 1; v.kind = Msgpack::Kind::Str; v.s = bytes(n); break; }
      case 0xDA: { const uint32_t n = static_cast<uint32_t>(be(r, at, 2)); at += 2; v.kind = Msgpack::Kind::Str; v.s = bytes(n); break; }
      case 0xDB: { const uint32_t n = static_cast<uint32_t>(be(r, at, 4)); at += 4; v.kind = Msgpack::Kind::Str; v.s = bytes(n); break; }
      case 0xDC: { const uint32_t n = static_cast<uint32_t>(be(r, at, 2)); at += 2; fill_array(n); break; }
      case 0xDD: { const uint32_t n = static_cast<uint32_t>(be(r, at, 4)); at += 4; fill_array(n); break; }
      case 0xDE: { const uint32_t n = static_cast<uint32_t>(be(r, at, 2)); at += 2; fill_map(n); break; }
      case 0xDF: { const uint32_t n = static_cast<uint32_t>(be(r, at, 4)); at += 4; fill_map(n); break; }
      default:
        throw Error::make(Err::ProfileParse, r.origin, ": metadata has a MessagePack type this does not read (0x",
                          std::to_string(tag), ")");
    }
  }
  return v;
}

// ---- ELF ------------------------------------------------------------------------

constexpr uint16_t kEmAmdgpu = 224;
constexpr uint32_t kNtAmdgpuMetadata = 32;

struct Section {
  std::string name;
  uint32_t type = 0;
  uint64_t flags = 0, addr = 0, offset = 0, size = 0, entsize = 0;
  uint32_t link = 0;
};

// The kernel descriptor, 64 bytes, as the ABI lays it out.
struct Descriptor {
  uint32_t group_segment = 0, private_segment = 0, kernarg_size = 0;
  int64_t entry_offset = 0;
  uint32_t rsrc1 = 0, rsrc2 = 0;
  uint16_t properties = 0, preload = 0;   // preload: kernarg_preload, bytes 58-59 of the descriptor
  uint64_t at = 0;   // the .kd symbol's value: its address, in a linked object
};

}  // namespace

CodeObject load_code_object(std::string_view bytes, const std::string& origin) {
  const Reader r{bytes, origin};
  if (bytes.size() < 64 || bytes.compare(0, 4, "\x7F" "ELF") != 0)
    throw Error::make(Err::ProfileParse, origin, ": not an ELF file");
  if (r.u8(4) != 2 || r.u8(5) != 1)
    throw Error::make(Err::ProfileParse, origin, ": not a 64-bit little-endian ELF");
  if (r.u16(18) != kEmAmdgpu)
    throw Error::make(Err::ProfileParse, origin, ": not an AMDGPU code object (e_machine ", r.u16(18), ")");

  // The section headers, and their names.
  const uint64_t shoff = r.u64(0x28);
  const uint16_t shentsize = r.u16(0x3A), shnum = r.u16(0x3C), shstrndx = r.u16(0x3E);
  const auto header = [&](uint16_t i) {
    const uint64_t at = shoff + uint64_t{shentsize} * i;
    Section s;
    s.type = r.u32(at + 4);
    s.flags = r.u64(at + 8);
    s.addr = r.u64(at + 16);
    s.offset = r.u64(at + 24);
    s.size = r.u64(at + 32);
    s.link = r.u32(at + 40);
    s.entsize = r.u64(at + 56);
    return std::pair{s, r.u32(at)};   // the section and its name's offset
  };
  if (shstrndx >= shnum) throw Error::make(Err::ProfileParse, origin, ": no section names");
  const uint64_t shstr = header(shstrndx).first.offset;
  std::vector<Section> sections;
  for (uint16_t i = 0; i < shnum; ++i) {
    auto [s, name_off] = header(i);
    s.name = r.cstr(shstr + name_off);
    sections.push_back(std::move(s));
  }
  const auto section = [&](const std::string& name) -> const Section* {
    for (const auto& s : sections)
      if (s.name == name) return &s;
    return nullptr;
  };

  CodeObject out;
  if (const Section* text = section(".text")) {
    r.need(text->offset, text->size);
    const auto* from = reinterpret_cast<const uint8_t*>(bytes.data()) + text->offset;
    out.text.reserve(text->size);
    prefer_huge_pages(out.text.data(), text->size);
    out.text.assign(from, from + text->size);   // (one pass: no zeroes written first)
    out.text_addr = text->addr;
  } else {
    throw Error::make(Err::ProfileParse, origin, ": no .text section");
  }

  // A linked code object -- what hipcc embeds in a program -- is laid out
  // already: every section it loads has its address, and the code reaches its
  // constants and variables relative to where it is itself (s_getpc_b64 and a
  // fixed distance). So the whole of it goes on the device as one image, each
  // section at its own address from wherever the image starts.
  out.linked = r.u16(16) != 1 /* ET_REL */;
  out.mach = r.u32(48) & 0xFF;   // e_flags: EF_AMDGPU_MACH
  if (out.linked) {
    uint64_t end = 0;
    for (const Section& sec : sections)
      if (sec.flags & 2 /* SHF_ALLOC */) end = std::max(end, sec.addr + sec.size);
    std::vector<const Section*> filled;   // the sections with bytes in the file, in the file's order
    for (const Section& sec : sections) {
      if (!(sec.flags & 2) || sec.type == 8 /* SHT_NOBITS */ || !sec.size) continue;
      r.need(sec.offset, sec.size);
      filled.push_back(&sec);
    }
    std::vector<const Section*> by_address = filled;
    std::stable_sort(by_address.begin(), by_address.end(), [](const Section* a, const Section* b) { return a->addr < b->addr; });
    bool apart = !plain_load();
    for (size_t i = 1; i < by_address.size(); ++i)
      if (by_address[i]->addr < by_address[i - 1]->addr + by_address[i - 1]->size) apart = false;
    out.image.reserve(end);
    prefer_huge_pages(out.image.data(), end);
    if (apart) {
      // Each section's bytes once, and zeroes only between them (a library's image is tens of megabytes: writing it
      // all with zeroes first was one more pass over it, pantheonsim #565).
      for (const Section* sec : by_address) {
        out.image.resize(sec->addr);
        const auto* from = reinterpret_cast<const uint8_t*>(bytes.data()) + sec->offset;
        out.image.insert(out.image.end(), from, from + sec->size);
      }
      out.image.resize(end);
    } else {
      // Sections that overlap (or VGPU_LOAD_PLAIN=1): each written over the zeroed image in the file's order, the later
      // one winning.
      out.image.assign(end, 0);
      for (const Section* sec : filled) std::memcpy(out.image.data() + sec->addr, bytes.data() + sec->offset, sec->size);
    }
  }

  // An object not yet linked has no addresses: its initialised variables and
  // zeroed ones are laid out one after the other, and a loader places this on
  // the device and tells the code where (place_globals).
  std::map<uint16_t, uint64_t> data_at;   // section index -> where it starts in the image
  for (uint16_t i = 0; i < shnum && !out.linked; ++i) {
    const Section& sec = sections[i];
    const bool bss = sec.type == 8 /* SHT_NOBITS */;
    if (sec.name != ".data" && sec.name != ".bss" && !(bss && sec.name.rfind(".bss", 0) == 0)) continue;
    const uint64_t align = 16;
    uint64_t at = (out.data.size() + align - 1) & ~(align - 1);
    out.data.resize(at + sec.size, 0);
    if (!bss) {
      r.need(sec.offset, sec.size);
      std::memcpy(out.data.data() + at, bytes.data() + sec.offset, sec.size);
    }
    data_at[i] = at;
  }

  // Every kernel's descriptor, by the symbol that names it ("<kernel>.kd"),
  // and where each kernel's code is, from the function symbol of its name.
  // The descriptor's entry offset is a relocation in an object that has not
  // been linked, so the symbol is what says where the code starts.
  // (Names are views of the file's own bytes, which outlive this function's tables; lookups are by name only.)
  std::unordered_map<std::string_view, Descriptor> descriptors;
  std::unordered_map<std::string_view, std::pair<uint64_t, uint64_t>> code;   // name -> address, size
  std::unordered_map<std::string_view, uint64_t> symbol_at;                   // a global's offset in the data image
  std::vector<std::string_view> symbol_name;                                  // by index, for the relocations
  std::vector<uint8_t> symbol_named;                                          // (which indices have been set)
  for (const auto& s : sections) {
    if (s.type != 2 /* SHT_SYMTAB */ || !s.entsize) continue;
    if (s.link >= sections.size()) continue;
    const uint64_t strtab = sections[s.link].offset;
    for (uint64_t at = s.offset; at + s.entsize <= s.offset + s.size; at += s.entsize) {
      const std::string_view name = r.cview(strtab + r.u32(at));
      const size_t index = static_cast<size_t>((at - s.offset) / s.entsize);
      if (index >= symbol_name.size()) symbol_name.resize(index + 1), symbol_named.resize(index + 1, 0);
      symbol_name[index] = name;
      symbol_named[index] = 1;
      const uint8_t type = r.u8(at + 4) & 0xF;
      const uint16_t shndx = r.u16(at + 6);
      const uint64_t value = r.u64(at + 8), size = r.u64(at + 16);
      if (type == 2 /* STT_FUNC */ && !name.empty()) code[name] = {value, size};
      // A variable in the module's memory, and where it lands in the image.
      const bool loaded = out.linked && shndx < sections.size() && (sections[shndx].flags & 2);
      if (type == 1 /* STT_OBJECT */ && !name.empty() && (data_at.count(shndx) || loaded)) {
        GlobalVar g;
        g.name = std::string(name);
        g.offset = out.linked ? value : data_at[shndx] + value;   // linked: its address in the image
        g.size = size;
        out.globals.push_back(std::move(g));
        symbol_at[name] = out.globals.back().offset;
      }
      if (name.size() < 4 || name.compare(name.size() - 3, 3, ".kd") != 0) continue;
      if (shndx >= sections.size() || size < 64) continue;
      const uint64_t kd = sections[shndx].offset + (value - sections[shndx].addr);
      Descriptor d;
      d.group_segment = r.u32(kd + 0);
      d.private_segment = r.u32(kd + 4);
      d.kernarg_size = r.u32(kd + 8);
      d.entry_offset = static_cast<int64_t>(r.u64(kd + 16));
      d.rsrc1 = r.u32(kd + 48);
      d.rsrc2 = r.u32(kd + 52);
      d.properties = r.u16(kd + 56);
      d.preload = r.u16(kd + 58);
      d.at = value;
      descriptors[name.substr(0, name.size() - 3)] = d;
    }
  }

  // What the code has to be told once the module is placed: where each global
  // ended up. The compiler leaves room for the address and a relocation
  // saying which global it meant.
  for (const Section& sec : sections) {
    if (sec.type != 4 /* SHT_RELA */ || sec.name != ".rela.text" || !sec.entsize) continue;
    for (uint64_t at = sec.offset; at + sec.entsize <= sec.offset + sec.size; at += sec.entsize) {
      const uint64_t where = r.u64(at);
      const uint64_t info = r.u64(at + 8);
      const int64_t addend = static_cast<int64_t>(r.u64(at + 16));
      const uint32_t kind = static_cast<uint32_t>(info), sym = static_cast<uint32_t>(info >> 32);
      // R_AMDGPU_REL32_LO and _HI: the halves of an address relative to the
      // instruction that reads it.
      // R_AMDGPU_REL64 (5): all of it, in the 64-bit literal gfx1250 adds to the program counter.
      if (kind != 10 && kind != 11 && kind != 5) continue;
      if (sym >= symbol_name.size() || !symbol_named[sym]) continue;
      const std::string_view named = symbol_name[sym];
      if (const auto found = symbol_at.find(named); found != symbol_at.end()) {
        out.relocations.push_back({where, found->second, addend, kind == 11, false, kind == 5});
        continue;
      }
      // A call: the symbol is a function in this module's own code.
      const auto called = code.find(named);
      if (called == code.end())
        throw Error::make(Err::ProfileParse, origin, ": the code refers to ", named,
                          ", which is not a variable or a function this module defines");
      out.relocations.push_back({where, called->second.first, addend, kind == 11, true, kind == 5});
    }
  }

  // A linked object's dynamic relocations, against the symbol table they
  // name: absolute addresses (R_AMDGPU_ABS64, and _ABS32 and its halves) and
  // ones relative to where the image lands (R_AMDGPU_RELATIVE64).
  for (const Section& sec : sections) {
    if (!out.linked || sec.type != 4 /* SHT_RELA */ || !(sec.flags & 2) || !sec.entsize) continue;
    const Section* symtab = sec.link < sections.size() ? &sections[sec.link] : nullptr;
    for (uint64_t at = sec.offset; at + sec.entsize <= sec.offset + sec.size; at += sec.entsize) {
      const uint64_t where = r.u64(at);
      const uint64_t info = r.u64(at + 8);
      const uint64_t addend = r.u64(at + 16);
      const uint32_t kind = static_cast<uint32_t>(info), sym = static_cast<uint32_t>(info >> 32);
      uint64_t value = 0;
      if (sym && symtab && symtab->entsize) value = r.u64(symtab->offset + uint64_t{sym} * symtab->entsize + 8);
      CodeObject::DynRelocation d;
      d.at = where;
      switch (kind) {
        case 3: d.value = value + addend; break;                        // R_AMDGPU_ABS64
        case 13: d.value = addend; break;                               // R_AMDGPU_RELATIVE64
        case 1: case 2: case 6:                                         // R_AMDGPU_ABS32_LO, _HI, ABS32
          d.value = value + addend;
          d.bytes = 4;
          d.high = kind == 2;
          break;
        default: continue;
      }
      if (where + d.bytes > out.image.size())
        throw Error::make(Err::ProfileParse, origin, ": a dynamic relocation points past the end of the image");
      out.dyn_relocations.push_back(d);
    }
  }

  // The metadata note: a MessagePack map, with the kernels under
  // "amdhsa.kernels" and the target under "amdhsa.target". An object linked
  // from several -- Tensile's libraries are hundreds of kernels linked into
  // one -- keeps each one's note, so every note's kernels are the object's.
  std::vector<Msgpack> notes;
  for (const auto& s : sections) {
    if (s.type != 7 /* SHT_NOTE */) continue;
    for (uint64_t at = s.offset; at + 12 <= s.offset + s.size;) {
      const uint32_t namesz = r.u32(at), descsz = r.u32(at + 4), type = r.u32(at + 8);
      const uint64_t name_at = at + 12, desc_at = name_at + ((namesz + 3) & ~3u);
      const std::string name = r.str(name_at, namesz ? namesz - 1 : 0);
      if (type == kNtAmdgpuMetadata && name == "AMDGPU") {
        uint64_t p = desc_at;
        Msgpack note = parse_msgpack(r, p, desc_at + descsz);
        if (const Msgpack* k = note.at("amdhsa.kernels"); k && k->kind == Msgpack::Kind::Array)
          notes.push_back(std::move(note));
      }
      at = desc_at + ((descsz + 3) & ~3u);
    }
  }
  if (notes.empty()) throw Error::make(Err::ProfileParse, origin, ": no AMDGPU metadata note naming its kernels");
  const Msgpack& metadata = notes.front();
  if (const Msgpack* t = metadata.at("amdhsa.target"); t && t->kind == Msgpack::Kind::Str) {
    out.target = t->s;
    out.isa = out.target.substr(out.target.rfind('-') + 1);
  }
  if (const Msgpack* v = metadata.at("amdhsa.version");
      v && v->kind == Msgpack::Kind::Array && v->list.size() >= 2) {
    out.abi_major = static_cast<uint32_t>(v->list[0].i);
    out.abi_minor = static_cast<uint32_t>(v->list[1].i);
  }

  {
    // (A Kernel is copied, not moved, when the vector grows, so room for them all up front.)
    size_t total = 0;
    for (const Msgpack& note : notes) total += note.at("amdhsa.kernels")->list.size();
    out.kernels.reserve(total);
  }
  for (const Msgpack& note : notes)
  for (const Msgpack& k : note.at("amdhsa.kernels")->list) {
    if (k.kind != Msgpack::Kind::Map) continue;
    Kernel kern;
    kern.name = k.text(".name");
    if (kern.name.empty()) throw Error::make(Err::ProfileParse, origin, ": a kernel in the metadata has no name");
    kern.kernarg_size = static_cast<uint32_t>(k.number(".kernarg_segment_size"));
    kern.kernarg_align = static_cast<uint32_t>(k.number(".kernarg_segment_align", 8));
    kern.group_segment = static_cast<uint32_t>(k.number(".group_segment_fixed_size"));
    kern.private_segment = static_cast<uint32_t>(k.number(".private_segment_fixed_size"));
    kern.sgpr_count = static_cast<uint32_t>(k.number(".sgpr_count"));
    kern.vgpr_count = static_cast<uint32_t>(k.number(".vgpr_count"));
    kern.agpr_count = static_cast<uint32_t>(k.number(".agpr_count"));
    kern.max_flat_workgroup_size = static_cast<uint32_t>(k.number(".max_flat_workgroup_size", 1024));
    kern.wavefront_size = static_cast<uint32_t>(k.number(".wavefront_size", 64));
    kern.uniform_work_group_size = k.number(".uniform_work_group_size") != 0;
    if (const Msgpack* cd = k.at(".cluster_dims"); cd && cd->kind == Msgpack::Kind::Array && cd->list.size() == 3)
      for (size_t i = 0; i < 3; ++i)
        if (cd->list[i].kind == Msgpack::Kind::Int && cd->list[i].i > 0) kern.cluster_dims[i] = static_cast<uint32_t>(cd->list[i].i);
    if (const Msgpack* args = k.at(".args"); args && args->kind == Msgpack::Kind::Array)
      for (const Msgpack& a : args->list) {
        KernelArg arg;
        arg.offset = static_cast<uint32_t>(a.number(".offset"));
        arg.size = static_cast<uint32_t>(a.number(".size"));
        arg.kind = a.text(".value_kind");
        arg.address_space = a.text(".address_space");
        arg.name = a.text(".name");
        kern.args.push_back(std::move(arg));
      }
    // The descriptor: where the code starts, and which user SGPRs the
    // hardware loads before it (kernel_code_properties).
    std::string symbol = k.text(".symbol");   // "<kernel>.kd", where the metadata gives it
    if (symbol.size() > 3 && symbol.compare(symbol.size() - 3, 3, ".kd") == 0) symbol.resize(symbol.size() - 3);
    const auto it = descriptors.find(symbol.empty() ? kern.name : symbol);
    if (it == descriptors.end())
      throw Error::make(Err::ProfileParse, origin, ": kernel ", kern.name, " has no descriptor symbol");
    const Descriptor& d = it->second;
    if (const auto at_code = code.find(kern.name); at_code != code.end()) {
      kern.entry = at_code->second.first;
      kern.size = at_code->second.second;
    } else {
      kern.entry = static_cast<uint64_t>(static_cast<int64_t>(out.text_addr) + d.entry_offset);
    }
    if (kern.entry < out.text_addr || kern.entry - out.text_addr > out.text.size())
      throw Error::make(Err::ProfileParse, origin, ": kernel ", kern.name, " starts outside .text");
    kern.descriptor = d.at;
    if (!kern.kernarg_size) kern.kernarg_size = d.kernarg_size;
    if (!kern.group_segment) kern.group_segment = d.group_segment;
    if (!kern.private_segment) kern.private_segment = d.private_segment;
    kern.private_segment_buffer = d.properties & (1u << 0);
    kern.dispatch_ptr = d.properties & (1u << 1);
    kern.queue_ptr = d.properties & (1u << 2);
    kern.kernarg_segment_ptr = d.properties & (1u << 3);
    kern.dispatch_id = d.properties & (1u << 4);
    kern.flat_scratch_init = d.properties & (1u << 5);
    kern.wave32 = d.properties & (1u << 10);
    kern.uses_dynamic_stack = d.properties & (1u << 11);   // (KERNEL_CODE_PROPERTY_USES_DYNAMIC_STACK, LLVM's AMDHSAKernelDescriptor.h)
    kern.group_id_x = (d.rsrc2 >> 7) & 1;
    kern.group_id_y = (d.rsrc2 >> 8) & 1;
    kern.group_id_z = (d.rsrc2 >> 9) & 1;
    kern.group_info = (d.rsrc2 >> 10) & 1;
    kern.private_wave_offset = d.rsrc2 & 1;
    kern.mode = ((d.rsrc1 >> 12) & 0xFF) | ((d.rsrc1 >> 21) & 1) << 8 | ((d.rsrc1 >> 23) & 1) << 9;
    // The user SGPRs the features above take, or the count the descriptor
    // gives (RSRC2's USER_SGPR field) where that is more: a kernel that asks
    // for its first arguments preloaded into SGPRs (gfx942's kernarg
    // preload, which hipBLASLt's kernels use) has them counted there, and
    // the work-group ids come after them.
    kern.user_sgpr_count = 2 * kern.private_segment_buffer + 2 * kern.dispatch_ptr + 2 * kern.queue_ptr +
                           2 * kern.kernarg_segment_ptr + 2 * kern.dispatch_id + 2 * kern.flat_scratch_init;
    kern.user_sgpr_count = std::max(kern.user_sgpr_count, (d.rsrc2 >> 1) & 0x1F);
    // The kernarg preload: the first `length` dwords of arguments from dword `offset` of the segment, which the hardware
    // puts in the last user SGPRs. (Where the compiler adds the compatibility prologue -- gfx942 -- the kernel also
    // loads them itself; gfx1250's does not.)
    kern.kernarg_preload_length = d.preload & 0x7F;
    kern.kernarg_preload_offset = (d.preload >> 7) & 0x1FF;
    out.kernels.push_back(std::move(kern));
  }
  // An object may have no kernels at all: a translation unit of a hipcc
  // program that defines only __device__ variables is one, and its
  // variables are still what hipMemcpyToSymbol reaches.
  return out;
}

const Kernel* find_kernel(const CodeObject& o, const std::string& name) {
  for (const Kernel& k : o.kernels)
    if (k.name == name) return &k;
  return nullptr;
}

}  // namespace vgpu::amd

namespace vgpu::amd {

void relocate_image(CodeObject& o, uint64_t base) {
  for (const CodeObject::DynRelocation& d : o.dyn_relocations) {
    const uint64_t address = base + d.value;
    if (d.bytes == 8) {
      std::memcpy(o.image.data() + d.at, &address, 8);
    } else {
      const uint32_t half = static_cast<uint32_t>(d.high ? address >> 32 : address);
      std::memcpy(o.image.data() + d.at, &half, 4);
    }
  }
}

void place_globals(CodeObject& o, uint64_t base) {
  if (o.placed && o.data_base != base)
    throw Error::make(Err::InvalidValue, "this module's globals are already at another address");
  for (const Relocation& rel : o.relocations) {
    // The address the code needs, relative to the instruction that reads it,
    // which is how a kernel reaches a global: the program counter plus a
    // constant. Where the code reaches another part of itself -- a call --
    // the distance is the same wherever the module was placed, and the base
    // does not come into it.
    const uint64_t symbol = rel.in_text ? o.text_addr + rel.symbol : base + rel.symbol;
    const uint64_t place = o.text_addr + rel.at;
    const uint64_t value = symbol + static_cast<uint64_t>(rel.addend) - place;
    const uint32_t half = static_cast<uint32_t>(rel.high ? value >> 32 : value);
    if (rel.at + (rel.wide ? 8 : 4) > o.text.size())
      throw Error::make(Err::ProfileParse, "a relocation points past the end of the code");
    if (rel.wide) {
      for (uint32_t b = 0; b < 8; ++b) o.text[rel.at + b] = static_cast<uint8_t>(value >> (8 * b));
      continue;
    }
    for (uint32_t b = 0; b < 4; ++b) o.text[rel.at + b] = static_cast<uint8_t>(half >> (8 * b));
  }
  o.placed = true;
  o.data_base = base;
}

const GlobalVar* find_global(const CodeObject& o, const std::string& name) {
  for (const GlobalVar& g : o.globals)
    if (g.name == name) return &g;
  return nullptr;
}

}  // namespace vgpu::amd
