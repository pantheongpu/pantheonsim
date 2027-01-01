// Round 37 part M (patch 0207, docs/setenv-r37.md): reading the environment while the program changes it.
//
// glibc's getenv takes no lock and there is none a library could take: it walks `environ` as it finds it, and setenv of a new name on another thread frees that
// array under it. A program that sets variables on one thread while another is in a CUDA call then dies in getenv, or in a walk over `environ`. The environment
// cannot be read once and kept either: a program may set CUDA_VISIBLE_DEVICES, or a test VGPU_THREADS, after the library was loaded, and that must keep working.
//
// So nothing here follows a pointer it has not checked. Each thread keeps the entries of the environment it last checked. A call compares the array with them,
// which reads the array but follows nothing in it; when it is the same (nearly always), the checked entries are scanned. When it changed, the array and the
// entries not seen before are read through the kernel (process_vm_readv), which answers a bad address with an error instead of a fault, until a reading holds together.
// Entries themselves stay: glibc never frees what setenv made, and what a program gave putenv it must keep while it is in the environment.
//
// Every getenv of the engine and of turbo comes here by the linker (--wrap=getenv on the static library `vgpu`, CMakeLists.txt), so a new call needs no thought.
// A walk over `environ` must use entries() instead.
//
// Not covered: getenv in the program, its libraries and the C library itself, and CUDA's own.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__SANITIZE_THREAD__)
extern "C" void AnnotateIgnoreReadsBegin(const char* file, int line);
extern "C" void AnnotateIgnoreReadsEnd(const char* file, int line);
#endif

namespace vgpu::r37env {

// Around a walk over entries() that reads the strings: setenv wrote them on another thread, and the C library has no lock or release for a reader to pair with. That is
// so for every reader of the environment; ThreadSanitizer sees it only where the reader is compiled with it. Nothing in any other build.
struct Walk {
#if defined(__SANITIZE_THREAD__)
  Walk() { AnnotateIgnoreReadsBegin(__FILE__, __LINE__); }
  ~Walk() { AnnotateIgnoreReadsEnd(__FILE__, __LINE__); }
#else
  Walk() {}
  ~Walk() {}
#endif
  Walk(const Walk&) = delete;
  Walk& operator=(const Walk&) = delete;
};

// The environment as an array that ends in a null, as `environ` is. The calling thread's: valid until its next call of anything here or of getenv.
char** entries();
// Another number whenever entries() of this thread differ from the last time (never 0): what was worked out from them can be kept until then.
uint64_t generation();
// getenv's answer: a pointer into the program's own entry, or null.
char* get(const char* name);

// For the test: how the calls went.
struct Counts {
  uint64_t kept = 0, read = 0, again = 0, gave_up = 0;   // the array was as before; read anew; a reading that did not hold together; the last good one was given
};
Counts counts();   // the calling thread's

}  // namespace vgpu::r37env
