// Round 36 part J5 (patch 0174, docs/libaudit-r36.md): a library routine offered to the card's own library by its name (turbo with a host GPU,
// VGPU_HOST_GPU_LIBS2_MORE=1). Included by a shim after r28_libs2_try.inc. The routine's operands are named one by one (what it reads, what it writes);
// the runtime moves them, asks for the workspace and calls the entry point of that name (r36lm_run_flat). Host pointers the routine writes (an int info,
// a double norm) are passed as they are: the call has returned when the library has written them, and a call the card's library refuses is made again on
// the host, which writes them again.
#include <string>
#include <vector>

#include "vgpu/host_gpu_r36_libs2more.hpp"

namespace {

// A numeric type of the BLAS families: its letter, its LibType and components.
template <class T> struct R36Num { static constexpr char letter = sizeof(T) == 8 ? 'C' : 'Z'; static constexpr int type = sizeof(T) == 8 ? vgpu::hostgpu::kLibF32 : vgpu::hostgpu::kLibF64, comps = 2; };
template <> struct R36Num<float> { static constexpr char letter = 'S'; static constexpr int type = vgpu::hostgpu::kLibF32, comps = 1; };
template <> struct R36Num<double> { static constexpr char letter = 'D'; static constexpr int type = vgpu::hostgpu::kLibF64, comps = 1; };

using R36Args = std::vector<vgpu::hostgpu::r36lm::FlatArg>;

struct R36Flat {
  vgpu::hostgpu::Lib2Call c;
  uint32_t rd = 0, wr = 0;
  std::vector<vgpu::hostgpu::LibRegion> many;   // the matrices behind pointer arrays
  bool ok = true;

  static bool wanted(int family) { return vgpu::hostgpu::r36lm::process().flat && r28_wanted(family); }
  R36Flat(int family, std::string name, double work) {
    c.family = family;
    c.op = vgpu::hostgpu::kL2Flat;
    c.flat.name = std::move(name);
    c.work = work;
  }
  // An operand: `elems` elements of T from p on. A null one is passed as null.
  template <class T> vgpu::hostgpu::r36lm::FlatArg mem(const T* p, int64_t elems, bool read, bool write) {
    using N = R36Num<T>;
    return add(vgpu::hostgpu::lib2_span(reinterpret_cast<uint64_t>(p), N::type, p && elems > 0 ? static_cast<uint64_t>(elems) : 0, N::comps), read, write);
  }
  vgpu::hostgpu::r36lm::FlatArg mem(const int* p, int64_t elems, bool read, bool write) {
    return add(vgpu::hostgpu::lib2_span(reinterpret_cast<uint64_t>(p), vgpu::hostgpu::kLibI32, p && elems > 0 ? static_cast<uint64_t>(elems) : 0), read, write);
  }
  // A column-major matrix of `cols` columns `ld` apart, `rows` long: its span (the gaps come back as they were: lib2_regions reads a written one with gaps).
  template <class T> vgpu::hostgpu::r36lm::FlatArg mat(const T* p, int64_t rows, int64_t cols, int64_t ld, bool read, bool write) {
    using N = R36Num<T>;
    if (!p || rows < 1 || cols < 1) return vgpu::hostgpu::r36lm::fi(reinterpret_cast<int64_t>(p));
    return add(vgpu::hostgpu::lib2_matrix(reinterpret_cast<uint64_t>(p), N::type, rows, cols, ld, N::comps), read, write);
  }
  // A device array of `batch` device pointers, each to a rows x cols matrix. The array itself is read by the card; the matrices one behind another are one region.
  template <class T> vgpu::hostgpu::r36lm::FlatArg list(const T* const* array, const std::vector<T*>& p, int64_t rows, int64_t cols, int64_t ld, bool read, bool write) {
    using namespace vgpu::hostgpu;
    using N = R36Num<T>;
    if (p.empty() || rows < 1 || cols < 1 || ld < rows) ok = false;
    if (!ok) return r36lm::fi(0);
    const uint64_t step = static_cast<uint64_t>(ld * cols) * sizeof(T);
    const bool gaps = ld != rows;
    for (size_t k = 0; k < p.size();) {
      size_t e = k + 1;
      while (e < p.size() && reinterpret_cast<uint64_t>(p[e]) == reinterpret_cast<uint64_t>(p[e - 1]) + step) ++e;
      if (!p[k]) ok = false;
      const Lib2Tensor t = lib2_matrix(reinterpret_cast<uint64_t>(p[k]), N::type, rows, cols * static_cast<int64_t>(e - k), ld, N::comps);
      many.push_back(lib2_region(t, read || (write && gaps), write));
      k = e;
    }
    if (many.size() > 256) ok = false;   // (scattered matrices: the bookkeeping would cost more than the host path)
    return add(lib2_span(reinterpret_cast<uint64_t>(array), kLibI32, 2 * p.size()), true, false);
  }
  // Offers the call. size_name, size_args: the routine's workspace query; elem: bytes of a unit of an int size.
  bool go(R28Try& t, R36Args args, std::string size_name = {}, R36Args size_args = {}, int64_t elem = 1) {
    using namespace vgpu::hostgpu;
    if (!ok) return false;
    c.flat.args = std::move(args);
    c.flat.size_name = std::move(size_name);
    c.flat.size_args = std::move(size_args);
    c.flat.elem = elem;
    lib2_regions(c, rd, wr);
    c.regions.insert(c.regions.end(), many.begin(), many.end());
    return t.offer(c);
  }

 private:
  vgpu::hostgpu::r36lm::FlatArg add(const vgpu::hostgpu::Lib2Tensor& t, bool read, bool write) {
    if (!t.addr || !t.bytes()) return vgpu::hostgpu::r36lm::fi(static_cast<int64_t>(t.addr));
    const size_t k = c.t.size();
    if (k >= 32) ok = false;
    if (!ok) return vgpu::hostgpu::r36lm::fi(0);
    c.t.push_back(t);
    if (read) rd |= 1u << k;
    if (write) wr |= 1u << k;
    return vgpu::hostgpu::r36lm::ft(static_cast<int64_t>(k));
  }
};

}  // namespace
