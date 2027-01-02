// NVIDIA fatbin container parsing (clean-room).
//
// Layout derived empirically from binaries produced by the locally installed
// CUDA toolkit plus the public fatbinary_section.h wrapper struct. A fatbin is
// a sequence of containers:
//   container: { u32 magic=0xBA55ED50; u16 version; u16 header_size; u64 size; }
//   entries:   { u16 kind (1=PTX, 2=ELF/SASS); u16 version; u32 header_size;
//                u64 padded_payload_size; u32 payload_size; u32 unknown;
//                u16 minor; u16 major; u32 arch; ...; u64 flags; ... }
// flags bit 0x2000 = LZ4-compressed payload, bit 0x8000 = zstd-compressed.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <cstddef>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_source.hpp"

namespace vgpu::cuda {

struct FatbinPtx {
  uint32_t arch = 0;  // e.g. 86 for compute_86
  std::string text;   // decompressed PTX source
};

// Entry kinds, as nvcc and NVIDIA's libnvfatbin write them (measured on CUDA
// 13.0's output): PTX, an ELF cubin, NVVM bitcode for link-time optimisation,
// and the relocatable PTX nvFatbinAddReloc copies out of a host object -- which
// the RTX 3060's driver JITs exactly as it does kind 1, so it is PTX here too.
inline constexpr uint16_t kFatbinPtx = 1;
inline constexpr uint16_t kFatbinElf = 2;
inline constexpr uint16_t kFatbinLtoIr = 8;
inline constexpr uint16_t kFatbinRelocPtx = 64;
inline bool is_ptx_kind(uint16_t kind) { return kind == kFatbinPtx || kind == kFatbinRelocPtx; }

// One entry of a fatbin, decompressed.
struct FatbinImage {
  uint16_t kind = 0;
  uint32_t arch = 0;              // the XX of sm_XX / compute_XX
  uint16_t major = 0, minor = 0;  // PTX ISA version for PTX; ELF ABI for a cubin
  std::string name;               // the entry's identifier, where it has one
  std::string data;               // the payload (PTX text keeps any trailing NULs)
  std::string options;            // compile options recorded with a PTX entry
  bool stored = false;            // a non-PTX payload that would not decompress, as stored
  // How the entry is written (write_fatbin). `flags` is the header's flag word: bit 0 the 64-bit
  // image, 1 debug, 2 CUDA, 3 OpenCL, 4/5/6 a Linux/macOS/Windows host (nvcc and libnvfatbin write
  // 0x11), plus kFatbinLz4 or kFatbinZstd when `data` is already the compressed payload (then
  // `uncompressed_size` is the size it expands to, and any other flag bits ride along).
  uint64_t flags = 0x11;
  uint64_t uncompressed_size = 0;
  // What a PTX entry read from a fatbin held, as it was stored (extract_images): the payload
  // before decompression and the header's flag word, for copying the entry on unchanged.
  std::string uncompressed_head;   // the first bytes of an LTO-IR entry's bitcode, kept for write_fatbin
  std::string stored_payload;
  uint64_t stored_flags = 0, stored_uncompressed = 0;
  bool is_ptx() const { return is_ptx_kind(kind); }
};

inline constexpr uint64_t kFatbinLz4 = 0x2000;
inline constexpr uint64_t kFatbinZstd = 0x8000;
inline constexpr uint64_t kFatbinLtoFlag = 0x10000;   // set on a compressed LTO-IR entry (measured)

// Compresses `data` as a fatbin entry's payload: the LZ4 block format, or a zstd frame (libzstd is
// opened when first needed). `high` asks zstd for its slow, small setting. Empty when it cannot be
// done (no libzstd), in which case the caller stores the entry uncompressed.
std::string compress_lz4(const std::string& data);
std::string compress_zstd(const std::string& data, bool high);

// PTX with its comments taken out, as nvFatbin stores it (measured against libnvfatbin 13.0): a
// // comment goes to the end of its line (the newline stays), a /* */ comment goes whole -- also
// when it never ends, and the closing */ is looked for from the opener's own *, so "/*/" is a
// complete comment -- and text in double quotes is left alone.
std::string strip_ptx_comments(const std::string& ptx);

// Largest fatbin we will walk. The loader APIs hand us a bare pointer with no
// length, so a corrupt or truncated image cannot be bounds-checked against the
// real allocation; instead every offset must be internally consistent and stay
// under this cap. 512 MiB is far above any real fatbin.
inline constexpr uint64_t kMaxFatbinBytes = 512ull * 1024 * 1024;

// Extracts every PTX image from a fatbin blob. `data` may point at the
// __fatBinC_Wrapper_t (magic 0x466243B1) or directly at a container.
//
// Robustness matters here: this parses a binary structure whose offsets and
// sizes come from the file, and a malformed one must fail cleanly rather than
// read out of bounds or spin. Throws vgpu::Error with a precise reason on
// malformed or unsupported input.
// `bytes` is the real size of the buffer at `data`. Pass it whenever it is
// known: it is the only thing that can catch a truncated image, because every
// other bound in the format is a number read out of the image itself. A
// container whose declared size is larger than the buffer is then rejected
// instead of walked off the end.
std::vector<FatbinPtx> extract_ptx(const void* data, size_t bytes);

// Unbounded form, for the CUDA entry points that have no length to give:
// __cudaRegisterFatBinary and cuModuleLoadFatBinary both take a bare pointer.
// Offsets are still checked for internal consistency and against
// kMaxFatbinBytes, but a truncated image cannot be detected here -- prefer the
// two-argument form anywhere a size exists.
std::vector<FatbinPtx> extract_ptx(const void* data);

// The fatbin's cubins (ELF images of SASS), by the same walk: `arch` is the
// SASS architecture (86 for sm_86), `text` the ELF bytes.
std::vector<FatbinPtx> extract_elf(const void* data, size_t bytes);
std::vector<FatbinPtx> extract_elf(const void* data);
// The same, keeping only the cubins a device of compute capability `cc` could run (the same major, an
// architecture no newer than cc): the others are skipped without being decompressed. What pick_cubin
// needs, since a fatbin of a PyTorch build holds a cubin per architecture and the pick uses one.
std::vector<FatbinPtx> extract_elf_for(const void* data, uint32_t cc);
// Round 29 part E (patch 0095, VGPU_HOST_GPU_START): the newest architecture extract_elf_for would return a cubin of, from the entry headers
// alone (0: none, or a header it does not trust), and the cubins of exactly that architecture (the arch-specific one too, when there is one),
// decompressing nothing else. A PyTorch fatbin holds sm_80 and sm_86 cubins of every module; an sm_86 device runs only the sm_86 one.
uint32_t best_elf_arch(const void* data, uint32_t cc);
std::vector<FatbinPtx> extract_elf_best_for(const void* data, uint32_t arch);

// The cubin a device of compute capability `cc` runs from a fatbin, as the
// driver picks it: SASS built for exactly this architecture, or else the
// newest the device can run (the same major, an older minor). Only linked
// cubins (ET_EXEC): relocatable ones (-rdc) need a device link first, and
// the PTX path links those. Empty when there is none, when VGPU_SASS=0
// asks for PTX only, or when the cubin holds an instruction the SASS
// executor does not run yet and the fatbin has PTX (VGPU_SASS=1: the cubin
// regardless). In fatbin_sass.cpp, apart from the rest: it needs the SASS
// executor, which nvJitLink and nvFatbin, built from this file, do not carry.
std::string pick_cubin(const void* fatbin, uint32_t cc);
// Round 28 part AE (patch 0084, VGPU_HOST_GPU_PARSE1=1 in turbo mode): pick_cubin and extract_registered_ptx keep what they decompressed for the card's
// fill (CardSource::list), which takes it instead of decompressing the same images again (vgpu/host_gpu_r28_parse1.hpp). In fatbin_sass.cpp.
bool parse1_keeping();
void parse1_keep_ptx(const void* fatbin, const std::vector<FatbinPtx>& ptxs);
// The card's fill came first (VGPU_HOST_GPU_LOAD's worker): the PTX images it kept that run on `cc`, for extract_registered_ptx (true), or false.
bool parse1_take_ptx_for_sim(const void* fatbin, uint32_t cc, std::vector<FatbinPtx>* out);

// Host-GPU turbo mode (src/runtime/host_gpu.cpp): every image of a fatbin the card could be given, linked cubins and PTX, for the card to choose from
// once it knows its own architecture (vgpu/host_gpu_source.hpp pick_card_image). Null when VGPU_HOST_GPU is not turbo (the exact mode and the
// plain simulator pay nothing), when the fatbin cannot be read, and when it holds nothing. In fatbin_sass.cpp, with pick_cubin.
std::shared_ptr<const vgpu::hostgpu::CardSource> card_source_from_fatbin(const void* fatbin);
// Round 34 (patch 0144, docs/pickkeep-r34.md): the card's fill of a registered fatbin for a card of `host_sm` (CardSource::fill's work). With `pick`
// (VGPU_HOST_GPU_PARSEAHEAD's _PICK in turbo mode) and no list kept by PARSE1, only the PTX image pick_card_image takes from the whole list is
// decompressed, and the list holds the cubins and that image (or the cubins alone when a cubin wins): pick_card_image gives the same image as on the
// whole list. When nothing in the whole list runs on the card (the retarget and wide fallbacks read every image), or the fatbin is not one
// extract_ptx_picked_by reads, every image, as before. In fatbin_sass.cpp; the unit test calls it with `pick` both ways.
void card_fill_from_fatbin(const void* fatbin, int host_sm, bool pick, std::vector<vgpu::hostgpu::CardCandidate>* out);
// Round 18: the same for a fatbin the program registered, read lazily (vgpu/host_gpu_source.hpp CardSource::fill).
std::shared_ptr<const vgpu::hostgpu::CardSource> card_source_from_registered_fatbin(const void* fatbin);
// Round 30 part H (patch 0107, vgpu/host_gpu_r30_firstfwd.hpp): the card's images for one kernel's cut of a registered module. The cut itself
// when the card is of the simulated device's compute capability and the fatbin's best cubin for it is of the cut's architecture (the card's pick
// is then the simulator's); else the fatbin's images, as card_source_from_registered_fatbin. `ctx` must live as long as the process.
struct CutCardCtx {
  const void* fatbin = nullptr;        // nvcc's wrapper, as registered
  const std::string* image = nullptr;  // the cut the simulator loaded
  uint32_t sim_cc = 0;                 // the simulated device's compute capability
};
std::shared_ptr<const vgpu::hostgpu::CardSource> card_source_for_cut(const CutCardCtx* ctx);
// The same for a cubin or PTX text loaded on its own (cuModuleLoadData of a bare image, a library).
std::shared_ptr<const vgpu::hostgpu::CardSource> card_source_from_cubin(const void* cubin, size_t bytes);
std::shared_ptr<const vgpu::hostgpu::CardSource> card_source_from_ptx(const std::string& ptx);

// Every entry of one fatbin container, not only the PTX: what nvJitLink and
// nvFatbin need to tell a SASS-only or LTO-IR-only input from one they can
// use. `consumed`, when given, receives the container's size in bytes, so a
// caller can walk the several containers a host object's section holds back
// to back. `kinds` -- kind values or'd together, which are powers of two --
// selects entries; the rest are skipped without being decompressed, so a SASS
// image the PTX path never reads cannot fail it.
std::vector<FatbinImage> extract_images(const void* data, size_t bytes, size_t* consumed = nullptr,
                                        uint16_t kinds = 0xffff, uint32_t elf_for_cc = 0);

// A fatbin container holding `images`, laid out as NVIDIA's libnvfatbin lays it
// out: the 16-byte container header, then per entry a 64-byte header, the
// identifier, for PTX an options record, and the payload padded to 8 bytes --
// the payload as `data` is, compressed where the entry's flags say it is.
// extract_images reads it back, and so does NVIDIA's driver.
std::string write_fatbin(const std::vector<FatbinImage>& images);

// The sections of a 64-bit ELF file, as name and contents (empty for a
// section that occupies no file bytes); empty when the buffer is not ELF.
// Throws vgpu::Error on a section table or section that does not fit.
std::vector<std::pair<std::string, std::string>> elf_sections(const void* data, size_t bytes);

// The fatbin containers a host object carries: the contents of its
// .nv_fatbin section (whole-program device code) and its __nv_relfatbin
// section (relocatable device code, -rdc / -dc), each container separately --
// only the second with `relocatable_only`. Empty for an object with no device
// code.
std::vector<std::string> host_object_fatbins(const void* data, size_t bytes,
                                             bool relocatable_only = false);

// The members of an ar archive (a static library), as name and bytes.
// Throws vgpu::Error on a malformed archive.
std::vector<std::pair<std::string, std::string>> archive_members(const void* data, size_t bytes);

// What a buffer holds, judged by its first bytes the way nvJitLink's
// NVJITLINK_INPUT_ANY judges it.
enum class BlobKind { Unknown, Ptx, Fatbin, Cubin, HostObject, Archive, LtoIr };
BlobKind classify_blob(const void* data, size_t bytes);

// The architecture a cubin was built for (86 for sm_86), read from its ELF
// header; 0 when the buffer is not a CUDA ELF image.
uint32_t cubin_arch(const void* data, size_t bytes);

// Whether a cubin is linked (ELF type ET_EXEC: what nvcc -cubin writes) rather
// than relocatable (ET_REL: -rdc / -dc, which needs a device link).
bool cubin_linked(const void* data, size_t bytes);

// Which of a fatbin's PTX images the driver would JIT for a device of compute
// capability `cc` (e.g. 90), as an index into `ptxs`; ptxs.size() if empty.
//
// The newest image the device can run wins. What "can run" means depends on
// the target suffix, which only the PTX's own .target line carries -- the
// entry header reports sm_90 and sm_90a alike as 90:
//   sm_XY   runs on XY and everything newer;
//   sm_XYf  runs within the family: the same major, minor XY or newer;
//   sm_XYa  runs on XY only.
// Between images of the same XY the more specific target wins, since it is
// the one a build aimed at this exact device (-arch=sm_90a embeds both an
// sm_90 and an sm_90a image, and only the second has wgmma in it). When no
// image qualifies, the newest of all, which the load then refuses with the
// reason.
size_t pick_ptx(const std::vector<FatbinPtx>& ptxs, uint32_t cc);
// Round 33 part B (patch 0122, VGPU_HOST_GPU_PARSEAHEAD): the image pick_ptx(extract_ptx(data), cc) gives, with only that image decompressed in
// full (the others' first 16 KiB are read for their .target line). False when the fatbin is not one this reads simply (an LZ4 image, a .target
// past the first bytes, no PTX, anything odd): the caller then takes extract_ptx's way.
bool extract_ptx_picked(const void* data, uint32_t cc, FatbinPtx* out);
// Round 34 (patch 0144, docs/pickkeep-r34.md): the same walk with the choice made by `pick`, which is given every PTX image's header architecture and
// first bytes (as extract_ptx returns them, in order, the .target line included) and returns the index to decompress, or a negative number for none.
// True: `*index` is pick's answer and, when it is an index, `*out` is that image in full (extract_ptx's bytes for it). False as extract_ptx_picked.
bool extract_ptx_picked_by(const void* data, const std::function<long(const std::vector<FatbinPtx>& heads)>& pick, FatbinPtx* out, long* index);

// Whether one PTX image can be JIT-compiled for a device of compute capability `cc` (pick_ptx's rule:
// a PTX image runs on its own architecture and newer ones, never on an older one).
bool ptx_runs_on(const FatbinPtx& ptx, uint32_t cc);

}  // namespace vgpu::cuda
