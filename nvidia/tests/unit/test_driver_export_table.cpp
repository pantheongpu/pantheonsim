// What the driver says when a CUDA runtime that is not VirtualGPU's asks it for an export table, NVIDIA's undocumented
// interface. The usual reason is a program that links the runtime statically; but a program that asks for the
// libcudart.so.N of another CUDA major version than VirtualGPU was built with gets NVIDIA's shared one, and telling
// that one to rebuild with -cudart shared is wrong. The stand-in here is an empty library of that name.
#include <cuda.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "vtest.hpp"

VTEST(a_shared_runtime_of_another_version_is_named) {
  setenv("VGPU_QUIET", "0", 1);
  void* runtime = dlopen(FAKE_CUDART, RTLD_NOW);
  VCHECK(runtime != nullptr);
  std::FILE* file = std::tmpfile();
  VCHECK(file != nullptr);
  const int saved = dup(2);
  dup2(fileno(file), 2);
  const unsigned char uuid[16] = {1, 2, 3};   // no table has this name
  const void* table = &uuid;
  (void)cuGetExportTable(&table, reinterpret_cast<const CUuuid*>(uuid));
  std::fflush(stderr);
  dup2(saved, 2);
  close(saved);
  std::rewind(file);
  std::string said(4096, '\0');
  said.resize(std::fread(said.data(), 1, said.size(), file));
  std::fclose(file);
  VCHECK_CONTAINS(said, FAKE_CUDART);
  VCHECK_CONTAINS(said, "major version");
  VCHECK(said.find("-cudart shared") == std::string::npos);
  dlclose(runtime);
}

VTEST_MAIN
