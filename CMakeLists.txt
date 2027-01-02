cmake_minimum_required(VERSION 3.20)
project(pantheonsim VERSION 0.2.4 LANGUAGES C CXX)

# The simulator's AMD code uses the compiler's _Float16 (binary16) type. GCC has it on x86-64 from version 12 (GCC 11 stops with
# "'_Float16' was not declared in this scope"), clang from version 15 on x86 (clang 14: "_Float16 is not supported on this target").
# scripts/deps.sh and docs/install.md name g++ 12 and clang++ 17 as the minimum; stop here with that said, not in a source file.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 12)
  message(FATAL_ERROR "pantheonsim needs g++ 12 or newer (found ${CMAKE_CXX_COMPILER} ${CMAKE_CXX_COMPILER_VERSION}). "
                      "On Ubuntu 22.04: sudo apt-get install g++-12, then configure with CXX=g++-12 (see docs/install.md).")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17)
  message(FATAL_ERROR "pantheonsim needs clang++ 17 or newer (found ${CMAKE_CXX_COMPILER} ${CMAKE_CXX_COMPILER_VERSION}). "
                      "See docs/install.md.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)
# The engines' arithmetic is written for one rounding per operation and a signed char, which is what baseline x86-64 gives. On
# other hosts (AArch64) the compiler may fuse a*b+c by itself and plain char is unsigned: both change results, so say it there.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
  add_compile_options(-ffp-contract=off -fsigned-char)
endif()
# CI builds with every warning an error (the build is warning-free under GCC 13: a new warning is a
# failed build, not a line nobody reads in a log). Off by default: a compiler the sources were not
# checked with may warn about code that is fine.
option(VGPU_WERROR "Treat compiler warnings as errors" OFF)
if(VGPU_WERROR)
  add_compile_options(-Werror)
endif()

# Threads: the core library, the shims and most tests start host threads (std::thread, pthread_create). Before glibc 2.34 those
# symbols are in a separate libpthread, so without this the link fails there with "undefined reference to pthread_create"
# (seen on Rocky 8, glibc 2.28). For every target, because nearly every one either starts threads or links a library that does;
# on glibc 2.34 and later, where libc has them, Threads::Threads is empty and the link lines do not change.
find_package(Threads REQUIRED)
link_libraries(Threads::Threads)

# The interpreter is the hot path and benefits measurably from cross-TU
# inlining. Enabled only for Release builds, and only if the toolchain
# supports it, so debug builds and odd toolchains are unaffected.
# -DVGPU_LTO=OFF builds without it: an order of magnitude less link time for
# a development loop that does not measure speed.
option(VGPU_LTO "Link-time optimization in Release builds" ON)
include(CheckIPOSupported)
check_ipo_supported(RESULT VGPU_HAVE_LTO OUTPUT _lto_msg)
if(VGPU_LTO AND VGPU_HAVE_LTO AND CMAKE_BUILD_TYPE STREQUAL "Release")
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
  message(STATUS "Link-time optimization enabled for Release")
endif()

# Profile-guided optimization with GCC, opt in and never the default. The
# profile belongs to one compiler version and one revision of the sources, so
# nothing is committed: train and build in the same build directory.
#   cmake -B build-pgo -DVGPU_PGO=generate && cmake --build build-pgo
#   scripts/pgo-train.sh build-pgo         (runs the training programs)
#   cmake -B build-pgo -DVGPU_PGO=use && cmake --build build-pgo
# The "use" step must keep the build directory's path, which names the profile
# files. It changes code generation only; a test result must not differ.
# Code the training run does not reach is compiled for size, which can be slower
# than without a profile (the PTX engine's fma lane loops lost their FMA
# inlining when only SASS programs trained): train on what you will run.
set(VGPU_PGO "" CACHE STRING "Profile-guided optimization: generate, use, or empty for off")
set_property(CACHE VGPU_PGO PROPERTY STRINGS "" generate use)
set(VGPU_PGO_DIR "${CMAKE_BINARY_DIR}/pgo" CACHE PATH "Where the PGO profile (.gcda files) is written and read")
option(VGPU_PGO_STRICT "With VGPU_PGO=use: a source that does not match its profile is a compile error" ON)
if(VGPU_PGO)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "VGPU_PGO is written for GCC (-fprofile-generate=DIR); this is ${CMAKE_CXX_COMPILER_ID}")
  endif()
  if(VGPU_PGO STREQUAL "generate")
    # prefer-atomic: a training run may use several host threads.
    set(_pgo_flags -fprofile-generate=${VGPU_PGO_DIR} -fprofile-update=prefer-atomic)
  elseif(VGPU_PGO STREQUAL "use")
    # VGPU_PGO_STRICT (default): a function whose source changed since the profile was taken is a
    # compile error (-Werror=coverage-mismatch), so a stale profile can never be used silently.
    # OFF: such a function is compiled without its profile and nothing is said (the old behaviour).
    # A translation unit with no profile file at all stays silent either way (-Wno-missing-profile):
    # tests and tools that training does not run have none; scripts/pgo-build.sh counts them.
    set(_pgo_flags -fprofile-use=${VGPU_PGO_DIR} -fprofile-correction -Wno-missing-profile)
    if(VGPU_PGO_STRICT)
      list(APPEND _pgo_flags -Werror=coverage-mismatch)
    else()
      list(APPEND _pgo_flags -Wno-coverage-mismatch)
    endif()
  else()
    message(FATAL_ERROR "VGPU_PGO must be generate, use or empty, not '${VGPU_PGO}'")
  endif()
  add_compile_options(${_pgo_flags})
  add_link_options(${_pgo_flags})
  message(STATUS "Profile-guided optimization: ${VGPU_PGO} (${VGPU_PGO_DIR})")
endif()

# ---------------------------------------------------------------------------
# Embed device profiles (<vendor>/profiles/*.yaml) into a generated header so binaries
# are self-contained. Re-runs automatically when a profile file changes.
# ---------------------------------------------------------------------------
set(VGPU_PROFILES
  nvidia/a10
  nvidia/a100
  nvidia/h100
  nvidia/h200
  nvidia/b200
  nvidia/b300
  nvidia/rtx5090
  nvidia/rtx3060
  nvidia/rtx3080ti
  nvidia/a100-sxm4-40gb
  nvidia/gh200-480gb
  nvidia/h100-pcie
  nvidia/t4
  nvidia/a10g
  nvidia/l4
  nvidia/l40s
  nvidia/rtx2080ti
  nvidia/rtx3090
  nvidia/a40
  nvidia/a30
  nvidia/rtx4090
  nvidia/l40
  nvidia/rtx-pro-6000
  nvidia/gb10
  nvidia/gb200
  nvidia/vr200
  nvidia/thor
  nvidia/rtx-pro-6000-server
  nvidia/rtx-pro-6000-max-q
  nvidia/rtx-pro-4500
  nvidia/v100
  nvidia/rtx6000-ada
  nvidia/rtx-a6000
  nvidia/rtx-a5000
  nvidia/a100-80gb-pcie
  nvidia/h100-nvl
  nvidia/h200-nvl
  nvidia/rtx4080
  nvidia/rtx3070
  amd/mi250x
  amd/mi300x
  amd/mi325x
  amd/mi350x
  amd/mi455x
  amd/rx7900xtx
  amd/rx9070xt
  amd/rx6900xt
  amd/rx6800
  amd/rx6700xt
)
set(_gen_dir "${CMAKE_BINARY_DIR}/generated")
set(_gen "${_gen_dir}/vgpu/embedded_profiles.hpp")
set(_content "// Generated by CMake from <vendor>/profiles/ — do not edit.\n#pragma once\n\nnamespace vgpu::embedded {\n\nstruct EmbeddedProfile {\n  const char* id;\n  const char* yaml;\n};\n\ninline constexpr EmbeddedProfile kProfiles[] = {\n")
foreach(_p IN LISTS VGPU_PROFILES)
  # A profile id is <vendor>/<name>; its file is <vendor>/profiles/<name>.yaml.
  string(REGEX REPLACE "^([^/]+)/" "\\1/profiles/" _file "${_p}")
  file(READ "${CMAKE_SOURCE_DIR}/${_file}.yaml" _yaml)
  string(APPEND _content "  {\"${_p}\", R\"VGPUPROFILE(${_yaml})VGPUPROFILE\"},\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_file}.yaml")
endforeach()
string(APPEND _content "};\n\n")
# Profiles of parts the engine runs and the rest of the tool (the register database, telemetry, the monitors, the
# CLI listing) knows nothing about yet: load_gpu() finds them, available_gpus() does not list them. Intel's, for
# PantheonZE's SPIR-V execution backend (docs/spirv-lowering.md, E1).
set(VGPU_ENGINE_PROFILES
  intel/crescent-island
  intel/arc-b580
  intel/arc-pro-b60
)
string(APPEND _content "inline constexpr EmbeddedProfile kEngineProfiles[] = {\n")
foreach(_p IN LISTS VGPU_ENGINE_PROFILES)
  string(REGEX REPLACE "^([^/]+)/" "\\1/profiles/" _file "${_p}")
  file(READ "${CMAKE_SOURCE_DIR}/${_file}.yaml" _yaml)
  string(APPEND _content "  {\"${_p}\", R\"VGPUPROFILE(${_yaml})VGPUPROFILE\"},\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_file}.yaml")
endforeach()
string(APPEND _content "};\n\n}  // namespace vgpu::embedded\n")
file(WRITE "${_gen}" "${_content}")

# The register databases, embedded the same way: PCI configuration space, the
# same on every vendor's card (registers/), and each vendor's MMIO space
# (<vendor>/registers/mmio.yaml). Each is <name>=<path>.
set(VGPU_REGISTER_SPACES
  pci-config=registers/pci-config.yaml
  amd-mmio=amd/registers/mmio.yaml
  nvidia-mmio=nvidia/registers/mmio.yaml)
set(_regs_gen "${_gen_dir}/vgpu/embedded_registers.hpp")
set(_content "// Generated by CMake from registers/ — do not edit.\n#pragma once\n\nnamespace vgpu::embedded {\n\nstruct EmbeddedRegisters {\n  const char* space;\n  const char* yaml;\n};\n\ninline constexpr EmbeddedRegisters kRegisterSpaces[] = {\n")
foreach(_entry IN LISTS VGPU_REGISTER_SPACES)
  string(REPLACE "=" ";" _pair "${_entry}")
  list(GET _pair 0 _r)
  list(GET _pair 1 _path)
  file(READ "${CMAKE_SOURCE_DIR}/${_path}" _yaml)
  string(APPEND _content "  {\"${_r}\", R\"VGPUREGS(${_yaml})VGPUREGS\"},\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
endforeach()
string(APPEND _content "};\n\n}  // namespace vgpu::embedded\n")
file(WRITE "${_regs_gen}" "${_content}")

# Each GPU model's registers and their power-on values
# (<vendor>/registers/gpus/<model>.yaml),
# which every simulated GPU of the model starts from. A profile without one yet
# derives them (`vgpu regs export` writes it; a unit test fails until it exists).
set(_gpuregs_gen "${_gen_dir}/vgpu/embedded_gpu_registers.hpp")
set(_content "// Generated by CMake from <vendor>/registers/gpus/ — do not edit.\n#pragma once\n\nnamespace vgpu::embedded {\n\nstruct EmbeddedGpuRegisters {\n  const char* profile;\n  const char* yaml;\n};\n\ninline constexpr EmbeddedGpuRegisters kGpuRegisters[] = {\n")
foreach(_p IN LISTS VGPU_PROFILES)
  string(REGEX REPLACE "^([^/]+)/" "\\1/registers/gpus/" _file "${_p}.yaml")
  if(EXISTS "${CMAKE_SOURCE_DIR}/${_file}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_file}")
    file(READ "${CMAKE_SOURCE_DIR}/${_file}" _yaml)
    string(APPEND _content "  {\"${_p}\", R\"VGPUREGS(${_yaml})VGPUREGS\"},\n")
  else()
    message(STATUS "No ${_file}: ${_p} derives its registers")
  endif()
endforeach()
string(APPEND _content "  {nullptr, nullptr}};\n\n}  // namespace vgpu::embedded\n")
file(WRITE "${_gpuregs_gen}" "${_content}")

# Configuration spaces captured from real cards
# (<vendor>/registers/measurements/<card>/config.bin), which the register model
# replays for the cards of the same family. Each is <vendor>-<card>.
set(VGPU_CONFIG_IMAGES nvidia-rtx3080ti amd-rx6800 amd-rx6700xt)
set(_img_gen "${_gen_dir}/vgpu/embedded_config_images.hpp")
set(_content "// Generated by CMake from <vendor>/registers/measurements/ — do not edit.\n#pragma once\n\nnamespace vgpu::embedded {\n\nstruct ConfigImage {\n  const char* name;\n  unsigned char bytes[4096];\n};\n\ninline constexpr ConfigImage kConfigImages[] = {\n")
foreach(_i IN LISTS VGPU_CONFIG_IMAGES)
  string(REGEX REPLACE "^([^-]+)-" "\\1/registers/measurements/" _dir "${_i}")
  file(READ "${CMAKE_SOURCE_DIR}/${_dir}/config.bin" _hex HEX)
  string(REGEX REPLACE "(..)" "0x\\1," _bytes "${_hex}")
  string(APPEND _content "  {\"${_i}\", {${_bytes}}},\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_dir}/config.bin")
endforeach()
string(APPEND _content "};\n\n}  // namespace vgpu::embedded\n")
file(WRITE "${_img_gen}" "${_content}")

# ---------------------------------------------------------------------------
# Core static library: profiles, memory, PTX, execution engine, runtime.
# ---------------------------------------------------------------------------
option(VGPU_JIT_MUTANTS "Build the JIT's code generator with its mutation hooks (VGPU_JIT_MUTANT=<form>), for the mutation checks of the differential tests" OFF)
if(VGPU_JIT_MUTANTS)
  set_source_files_properties(${CMAKE_SOURCE_DIR}/src/sass/jit_gen.cpp ${CMAKE_SOURCE_DIR}/src/sass/jit.cpp PROPERTIES COMPILE_DEFINITIONS VGPU_JIT_MUTANTS=1)
endif()
# The text the JIT's generated code includes (src/sass/jit.hpp), embedded in the binary.
file(READ "${CMAKE_SOURCE_DIR}/src/simd/kernels.inc" VGPU_JIT_KERNELS)
file(READ "${CMAKE_SOURCE_DIR}/src/sass/jit_rt.h" VGPU_JIT_RT)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/simd/kernels.inc" "${CMAKE_SOURCE_DIR}/src/sass/jit_rt.h")
configure_file("${CMAKE_SOURCE_DIR}/src/sass/jit_embed.cpp.in" "${CMAKE_BINARY_DIR}/jit_embed.cpp" @ONLY)
add_library(vgpu STATIC
  ${CMAKE_BINARY_DIR}/jit_embed.cpp
  src/core/error.cpp
  src/core/yamlish.cpp
  src/core/shared_state.cpp
  src/core/regs.cpp
  amd/src/bundle.cpp
  amd/src/codeobject.cpp
  amd/src/gcn_decode.cpp
  src/sass/decode.cpp
  src/sass/cubin.cpp
  src/sass/module.cpp
  src/sass/ok_cache.cpp
  src/sass/exec.cpp
  src/sass/tier.cpp
  src/sass/jit.cpp
  src/sass/jit_gen.cpp
  amd/src/rdna_decode.cpp
  amd/src/debugger.cpp
  amd/src/gcn_exec.cpp
  amd/src/gcn_tier.cpp
  amd/src/rdna2_trans.cpp
  amd/src/rdna2_exp.cpp
  amd/src/rdna2_log.cpp
  amd/src/rdna2_sincos.cpp
  amd/src/gcn_tier_ds.cpp
  amd/src/gcn_blocks.cpp
  amd/src/gcn_matrix_kernels.cpp
  amd/src/image.cpp
  amd/src/hostcall.cpp
  src/core/machine.cpp
  # Each vendor's part of the register model and its driver files.
  amd/src/regs.cpp
  amd/src/metrics.cpp
  amd/src/cper.cpp
  amd/src/kfd.cpp
  nvidia/src/regs.cpp
  src/core/profile.cpp
  src/core/registry.cpp
  src/core/memory.cpp
  src/core/memory_spec.cpp
  src/core/memo_hash.cpp
  src/core/memory_backing.cpp
  src/core/telemetry.cpp
  src/core/profiling.cpp
  src/core/faults.cpp
  src/core/env_r37.cpp
  src/core/ras.cpp
  src/core/mig.cpp
  src/ptx/ast.cpp
  src/ptx/lexer.cpp
  src/ptx/parser.cpp
  src/ptx/regalloc.cpp
  src/ptx/contract.cpp
  src/ptx/sync_masks.cpp
  src/ptx/builder.cpp
  src/simd/simd.cpp
  src/simd/lanes.cpp
  src/exec/scheduler.cpp
  src/exec/launch_env.cpp
  src/exec/interpreter.cpp
  src/exec/libm.cpp
  src/exec/tile_mma.cpp
  src/exec/devrt.cpp
  src/exec/worker_pool.cpp
  src/runtime/runtime.cpp
  src/runtime/memo.cpp
  src/runtime/host_stats.cpp
  src/runtime/leak_check.cpp
  src/runtime/host_gpu.cpp
  src/runtime/shared_runtime.cpp
  src/runtime/visible_devices.cpp
  nvidia/src/device_attributes.cpp
)
# The PTX interpreter's AVX2 tile (wmma_tile_avx2) is a target("avx2") function beside a baseline copy, and a 32-byte vector passed
# between a function of one target and a function of the other goes in a register on one side and in memory on the other, so the
# callee reads what happens to be on the stack. Optimised builds inline the helpers and do not notice; an -O0 (sanitizer) build does,
# and it passed on one CPU and failed on another (round 8's canonical NaN). GCC says so with -Wpsabi: make it an error here.
# The hot translation units (the SASS engine, the PTX interpreter, the memory manager, the SIMD kernels) are built outside link-time optimization,
# with functions on 64-byte and loops on 32-byte boundaries: inside the LTO library any unrelated edit re-ordered the code and re-rolled the
# inlining of their hot paths, which moved rows that run unchanged code by 3 to 14 % on a Zen 5 host at equal instruction counts, and outside it
# a unit's layout depends on its own source only (docs/perf-design/rounds/08-rounds-sp11-sp15.md, Round sp14; tests/lint/check_hot_unit_layout.py holds the flags).
set(VGPU_HOT_UNIT_FLAGS "-fno-lto;-falign-functions=64;-falign-loops=32")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(src/exec/interpreter.cpp PROPERTIES COMPILE_OPTIONS "-Werror=psabi;${VGPU_HOT_UNIT_FLAGS}")
  # The AMD interpreter's floor, ceil, trunc and rint are libm's: GCC expands them in line (and so leaves a signaling NaN
  # as it is, where roundss and libm quiet it) in the places its heuristics call hot, which moved when the instruction
  # ladders became switches (s_trunc_f32 of a signaling NaN, amd/tests/unit/test_gcn_same_bits.cpp).
  # -falign-loops=32: the matrix tile kernels' loops (mfma_math.hpp) were 4 to 11 % slower on a Zen 5 host (bf16 and f16 mfma) in the layout
  # that came with unrelated code ahead of them in the library, at equal instruction counts; with their loops on a fixed alignment the layout stops
  # mattering (docs/perf-design/rounds/08-rounds-sp11-sp15.md, Round sp12 AMD).
  set_source_files_properties(amd/src/gcn_exec.cpp PROPERTIES COMPILE_OPTIONS "-fno-fp-int-builtin-inexact;-falign-loops=32")
endif()
target_include_directories(vgpu PUBLIC include nvidia/include amd/include "${_gen_dir}")
# CPU turbo (turbo/, docs/turbo-cpu.md): every src/simd/lanes_turbo*.cpp is in the library, so a new file needs no edit here. lanes_turbo.cpp
# defines a no-op for each of the four hooks that has no lanes_turbo_<name>.cpp yet (a weak default would keep the real one out of this archive).
# The bf16 file is written under AVX512-BF16 target pragmas: a compiler that rejects them builds the library without it (the no-op hook, null
# conversion entry points), and its test and error cases are left out.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
#pragma GCC target(\"avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512bf16\")
#include <immintrin.h>
__m256bh f(__m512 x, __m512 y, __m512bh a, __m512bh b) { (void)y; (void)_mm512_dpbf16_ps(y, a, b); return _mm512_cvtneps_pbh(x); }
int main() { return 0; }" VGPU_TURBO_CC_AVX512BF16)
file(GLOB _turbo_cpu_srcs CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/lanes_turbo*.cpp")
if(NOT VGPU_TURBO_CC_AVX512BF16)
  list(FILTER _turbo_cpu_srcs EXCLUDE REGEX "lanes_turbo_bf16\\.cpp$")
endif()
target_sources(vgpu PRIVATE ${_turbo_cpu_srcs})
foreach(_hook tensor half bf16 sfu)
  if("${_hook}" STREQUAL "bf16" AND NOT VGPU_TURBO_CC_AVX512BF16)
    continue()
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/lanes_turbo_${_hook}.cpp")
    string(TOUPPER ${_hook} _hook_u)
    set_property(SOURCE src/simd/lanes_turbo.cpp APPEND PROPERTY COMPILE_DEFINITIONS VGPU_TURBO_HAVE_${_hook_u})
  endif()
endforeach()
target_link_libraries(vgpu PUBLIC ${CMAKE_DL_LIBS})
# Round 37 part M (patch 0207, docs/setenv-r37.md): every getenv of what links this library is vgpu/env_r37.hpp's, which a setenv on another of the program's threads cannot crash.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(vgpu INTERFACE "LINKER:--wrap=getenv")
  # (Machine code, never LTO bytecode: link-time optimization sees no caller of __wrap_getenv, the linker makes them, and drops it.)
  set_source_files_properties(src/core/env_r37.cpp PROPERTIES COMPILE_OPTIONS "-fno-lto")
endif()

# With LTO on, every executable that links this archive re-optimises all of it
# at link time. The ~90 unit tests did that on CI: 11 of the 16 minutes of a
# build were their links. So the archive keeps machine code next to the LTO
# bytecode (-ffat-lto-objects): the shims still link it with LTO and get the
# same code as before, while a test (marked at the end of this file) links the
# machine code and takes seconds.
option(VGPU_TEST_FAST_LINK "Link unit tests without LTO (the vgpu archive carries machine code for them)" ON)
# The wide LDS accesses of the AMD tier (see the header) are compiled outside link-time optimization: inside the tier's unit they moved the
# inlining and the layout of the unrelated memory handlers.
set_source_files_properties(amd/src/gcn_tier_ds.cpp PROPERTIES COMPILE_OPTIONS "-fno-lto")
set_source_files_properties(amd/src/gcn_tier.cpp PROPERTIES COMPILE_OPTIONS "${VGPU_HOT_UNIT_FLAGS}")
# The AMD matrix tile kernels and wide decoders, outside link-time optimization, with functions on 64-byte and loops on 32-byte boundaries: their speed
# depended on where their few-instruction loops landed in a code line, which every unrelated edit of the library changed (docs/perf-design/rounds/08-rounds-sp11-sp15.md, Round sp13).
set_source_files_properties(amd/src/gcn_matrix_kernels.cpp PROPERTIES COMPILE_OPTIONS "-fno-lto;-falign-functions=64;-falign-loops=32")
# The memory manager's hot paths: outside link-time optimization too, so the executors' code is laid out as it was without them.
# The SASS engine and the SIMD kernels with it (the PTX interpreter's options are set with its -Werror=psabi above, for GNU).
set_source_files_properties(src/core/memory.cpp src/sass/exec.cpp src/simd/simd.cpp src/simd/lanes.cpp PROPERTIES COMPILE_OPTIONS "${VGPU_HOT_UNIT_FLAGS}")
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(src/exec/interpreter.cpp PROPERTIES COMPILE_OPTIONS "${VGPU_HOT_UNIT_FLAGS}")
endif()
if(CMAKE_INTERPROCEDURAL_OPTIMIZATION AND VGPU_TEST_FAST_LINK AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_target_properties(vgpu PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
  target_compile_options(vgpu PRIVATE -flto=auto -ffat-lto-objects)
endif()

# The std::variant dispatch tables the PTX parser's and the SASS decoder's visits instantiate (weak, with names thousands of
# characters long): left exported, each is a relocation the loader looks up by name at every process start (hashing the name
# alone was a quarter of a small program's user cycles), and nothing outside the library refers to them. Local, they cost none.
set(VGPU_LOCAL_STD_TABLES "_ZNSt8__detail9__variant*")

# libvgpucuda: the CUDA Driver API shim external programs link against.
add_library(vgpucuda SHARED nvidia/src/driver_api.cpp nvidia/src/driver_graph.cpp nvidia/src/fatbin.cpp nvidia/src/fatbin_sass.cpp)
target_link_libraries(vgpucuda PRIVATE vgpu ${CMAKE_DL_LIBS})
# Unversioned, as before; only the std::variant tables (VGPU_LOCAL_STD_TABLES) are made local.
file(WRITE "${CMAKE_BINARY_DIR}/maps/libcuda.so.1.map" "{\n  global: *;\n  local: ${VGPU_LOCAL_STD_TABLES};\n};\n")
target_link_options(vgpucuda PRIVATE "-Wl,--version-script=${CMAKE_BINARY_DIR}/maps/libcuda.so.1.map")
# Present the real driver's identity: apps linked with -lcuda record SONAME
# "libcuda.so.1" and resolve to this library through LD_LIBRARY_PATH at run time.
set_target_properties(vgpucuda PROPERTIES OUTPUT_NAME cuda SOVERSION 1 VERSION 1.1)
# The shim directory: prepend to LD_LIBRARY_PATH and unmodified CUDA binaries
# (static cudart included) dlopen VirtualGPU as the driver.
add_custom_command(TARGET vgpucuda POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcuda.so.1.1" "${CMAKE_BINARY_DIR}/shim/libcuda.so.1"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcuda.so.1.1" "${CMAKE_BINARY_DIR}/shim/libcuda.so"
  COMMENT "Creating driver shim symlinks (build/shim/libcuda.so.1)")

# ---------------------------------------------------------------------------
# libamdhip64: the HIP runtime API shim. A HIP program links against it the
# way it links against AMD's, and its kernels run on a simulated AMD GPU.
# ---------------------------------------------------------------------------
add_library(vgpuhip SHARED amd/src/hip_api.cpp amd/src/hip_cxx.cpp amd/src/hsa_api.cpp)
target_link_libraries(vgpuhip PRIVATE vgpu ${CMAKE_DL_LIBS})
target_include_directories(vgpuhip PRIVATE amd/include)
# A HIP program may pass any integer where the API names an enumeration (the tests pass values HIP does not
# define, and the answer is an error code): the library reads those values without taking them as the enum,
# so the sanitizer's enum check, which cannot tell, is off for it.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(vgpuhip PRIVATE -fno-sanitize=enum)
endif()
# The real runtime's identity: a HIP program records SONAME "libamdhip64.so.6"
# and resolves to this library through LD_LIBRARY_PATH at run time.
set_target_properties(vgpuhip PROPERTIES OUTPUT_NAME amdhip64 SOVERSION 6 VERSION 6.4)
# Each HIP function under the version the real library defines it with: a
# program built by hipcc asks for hipMalloc@hip_4.2, not just hipMalloc.
target_link_options(vgpuhip PRIVATE "-Wl,--version-script=${CMAKE_SOURCE_DIR}/amd/src/libamdhip64.map")
set_target_properties(vgpuhip PROPERTIES LINK_DEPENDS "${CMAKE_SOURCE_DIR}/amd/src/libamdhip64.map")
# ROCm 7 renamed the library libamdhip64.so.7; a program built with it asks for
# that name, and the loader goes by the file name, so both point here.
# A target of their own that runs on every build of vgpuhip, not a POST_BUILD step,
# which runs only when the library is relinked: build/shim removed under an
# up-to-date library stayed empty (#647).
add_custom_target(vgpuhip_shim
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libamdhip64.so.6.4" "${CMAKE_BINARY_DIR}/shim/libamdhip64.so.6"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libamdhip64.so.6.4" "${CMAKE_BINARY_DIR}/shim/libamdhip64.so.7"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libamdhip64.so.6.4" "${CMAKE_BINARY_DIR}/shim/libamdhip64.so"
  # The HSA runtime is in the same library, so a program that loads both
  # (as ROCm's libraries do) gets one copy of it, and one set of devices.
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libamdhip64.so.6.4" "${CMAKE_BINARY_DIR}/shim/libhsa-runtime64.so.1"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libamdhip64.so.6.4" "${CMAKE_BINARY_DIR}/shim/libhsa-runtime64.so"
  COMMENT "Creating HIP shim symlinks (build/shim/libamdhip64.so.6 and .so.7, libhsa-runtime64.so.1)"
  VERBATIM)
add_dependencies(vgpuhip vgpuhip_shim)
# rocminfo for a machine without ROCm (amd/src/rocminfo.cpp): the HSA system
# and its agents, from the HSA runtime above. A session runs it as rocminfo
# where the host has no ROCm rocminfo of its own.
add_executable(vgpu_rocminfo amd/src/rocminfo.cpp)
target_link_libraries(vgpu_rocminfo PRIVATE vgpuhip)
target_include_directories(vgpu_rocminfo PRIVATE amd/include)
set_target_properties(vgpu_rocminfo PROPERTIES OUTPUT_NAME vgpu-rocminfo)
# The code objects a library carries for one target (amd/tools/fatbin-extract.cpp).
add_executable(amd_fatbin_extract amd/tools/fatbin-extract.cpp)
target_link_libraries(amd_fatbin_extract PRIVATE vgpu ${CMAKE_DL_LIBS})
target_include_directories(amd_fatbin_extract PRIVATE amd/include)
# How fast the CDNA interpreter runs a kernel (amd/tools/exec-bench.cpp).
add_executable(amd_exec_bench amd/tools/exec-bench.cpp)
target_link_libraries(amd_exec_bench PRIVATE vgpu)
target_include_directories(amd_exec_bench PRIVATE amd/include)
# What one matrix instruction costs the interpreter (amd/tools/matrix-bench.cpp).
add_executable(amd_matrix_bench amd/tools/matrix-bench.cpp)
target_link_libraries(amd_matrix_bench PRIVATE vgpu)
target_include_directories(amd_matrix_bench PRIVATE amd/include)
# What the tier saves on the LDS instructions with two offsets (amd/tools/lds-bench.cpp).
add_executable(amd_lds_bench amd/tools/lds-bench.cpp)
target_link_libraries(amd_lds_bench PRIVATE vgpu)
target_include_directories(amd_lds_bench PRIVATE amd/include)
# What one tensor-core instruction costs the simulator, PTX and SASS (nvidia/tools/tensor-bench.cpp).
add_executable(nvidia_tensor_bench nvidia/tools/tensor-bench.cpp)
target_link_libraries(nvidia_tensor_bench PRIVATE vgpu)
# librocprofiler-sdk: rocprofiler-sdk's interface over the HIP shim, so AMD's
# profiler (rocprofv3) runs unmodified on a simulated GPU. It sits beside
# libamdhip64 in build/shim, where a tool linked to librocprofiler-sdk.so.1
# finds it first.
add_library(vgpurocprof SHARED amd/src/rocprofiler_sdk.cpp)
target_link_libraries(vgpurocprof PRIVATE vgpuhip ${CMAKE_DL_LIBS})
target_include_directories(vgpurocprof PRIVATE include amd/include)
set_target_properties(vgpurocprof PROPERTIES OUTPUT_NAME rocprofiler-sdk SOVERSION 1 VERSION 1.0.0)
add_custom_command(TARGET vgpurocprof POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../librocprofiler-sdk.so.1.0.0" "${CMAKE_BINARY_DIR}/shim/librocprofiler-sdk.so.1"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../librocprofiler-sdk.so.1.0.0" "${CMAKE_BINARY_DIR}/shim/librocprofiler-sdk.so"
  COMMENT "Creating rocprofiler-sdk shim symlinks (build/shim/librocprofiler-sdk.so.1)")

# libhiprtc: ROCm's run-time compiler front, forwarded to the real library behind a cache of its compile results
# (amd/src/hiprtc_cache.cpp, Round sp71). A program that compiles kernels at run time (VkFFT, CuPy) finds it first on
# the library path under the name ROCm 6 or ROCm 7 gives the library; it loads the real one, which run-time
# compilation still needs. Standalone: none of the simulator is linked in.
add_library(vgpuhiprtc SHARED amd/src/hiprtc_cache.cpp)
target_link_libraries(vgpuhiprtc PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(vgpuhiprtc PROPERTIES OUTPUT_NAME hiprtc SOVERSION 6 VERSION 6.4 CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
add_custom_command(TARGET vgpuhiprtc POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libhiprtc.so.6.4" "${CMAKE_BINARY_DIR}/shim/libhiprtc.so.6"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libhiprtc.so.6.4" "${CMAKE_BINARY_DIR}/shim/libhiprtc.so.7"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libhiprtc.so.6.4" "${CMAKE_BINARY_DIR}/shim/libhiprtc.so"
  COMMENT "Creating hiprtc shim symlinks (build/shim/libhiprtc.so.6 and .so.7)")

# librocm_smi64: what RCCL asks ROCm SMI about the GPUs it connects (their
# count, PCI addresses and links), answered from the HIP shim, so RCCL starts
# on simulated GPUs on a machine with no AMD kernel driver.
add_library(vgpursmi SHARED amd/src/rocm_smi.cpp)
# The machine's telemetry, RAS counters and registers (vgpu), and the devices
# as the HIP runtime has them (vgpuhip).
target_link_libraries(vgpursmi PRIVATE vgpuhip vgpu)
target_include_directories(vgpursmi PRIVATE amd/include)
set_target_properties(vgpursmi PROPERTIES OUTPUT_NAME rocm_smi64 SOVERSION 7 VERSION 7.8.0
  CXX_VISIBILITY_PRESET hidden)
add_custom_command(TARGET vgpursmi POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../librocm_smi64.so.7.8.0" "${CMAKE_BINARY_DIR}/shim/librocm_smi64.so.7"
  # ROCm 7.1's name for it, which its rocm-smi and AMD's test clients load.
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../librocm_smi64.so.7.8.0" "${CMAKE_BINARY_DIR}/shim/librocm_smi64.so.1"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../librocm_smi64.so.7.8.0" "${CMAKE_BINARY_DIR}/shim/librocm_smi64.so"
  COMMENT "Creating ROCm SMI shim symlinks (build/shim/librocm_smi64.so.7)")
# libamd_smi: AMD SMI's library, which AMD's Python package (amdsmi) loads,
# and through it vLLM and PyTorch: the GPUs, their identity, memory and links,
# from the machine's state. Every other function of the library answers
# NOT_SUPPORTED (amd_smi_stubs.cpp), since the package binds them all.
add_library(vgpuamdsmi SHARED amd/src/amd_smi.cpp amd/src/amd_smi_stubs.cpp)
target_link_libraries(vgpuamdsmi PRIVATE vgpu)
target_include_directories(vgpuamdsmi PRIVATE amd/include)
set_target_properties(vgpuamdsmi PROPERTIES OUTPUT_NAME amd_smi SOVERSION 26 VERSION 26.2.2
  CXX_VISIBILITY_PRESET hidden)
add_custom_command(TARGET vgpuamdsmi POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libamd_smi.so.26.2.2" "${CMAKE_BINARY_DIR}/shim/libamd_smi.so.26"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libamd_smi.so.26.2.2" "${CMAKE_BINARY_DIR}/shim/libamd_smi.so"
  # ROCm 10 (and 7.14's successors) ship the library as libamd_smi.so.27; a program built there asks for that
  # name, and the loader goes by the file name. The functions it binds that this does not define fail at the
  # call (docs/rocm-newer-releases.md lists them), not at load.
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../libamd_smi.so.26.2.2" "${CMAKE_BINARY_DIR}/shim/libamd_smi.so.27"
  COMMENT "Creating AMD SMI shim symlinks (build/shim/libamd_smi.so)")
# ---------------------------------------------------------------------------
# libvgpucudart: the CUDA *runtime* API shim. Lets unmodified nvcc-compiled
# applications (built against shared cudart) run on VirtualGPU. Requires the
# CUDA toolkit's ABI headers at build time (driver_types.h) for exact struct
# layout; built only when they are found, so the core stays dependency-free.
# find_path keeps a path it has cached even after that directory is gone, and
# never searches again. Every build directory configured before the vendored
# headers moved from third_party/ to nvidia/third_party/ kept the old path, and
# the build then failed with "nccl.h: No such file or directory". A cached path
# whose header no longer exists is forgotten, so the search runs again.
function(vgpu_forget_stale_path var header)
  if(${var} AND NOT EXISTS "${${var}}/${header}")
    message(STATUS "${var}: ${${var}}/${header} is gone; searching again")
    unset(${var} CACHE)
  endif()
endfunction()

# ---------------------------------------------------------------------------
# Derive the ABI include from the nvcc that will compile the workloads, so the
# shim's cudaDeviceProp layout matches the application's exactly. A mismatched
# system copy (e.g. an older /usr/include/driver_types.h) would corrupt caller
# structs, so nvcc's own toolkit include is the only trustworthy source.
find_program(VGPU_NVCC nvcc)
if(VGPU_NVCC)
  # Resolve symlinks first: distributions put an nvcc symlink in /usr/bin, and
  # deriving the toolkit root from that gives /usr, where no CUDA library lives.
  get_filename_component(_nvcc_real "${VGPU_NVCC}" REALPATH)
  get_filename_component(_nvcc_bin "${_nvcc_real}" DIRECTORY)
  get_filename_component(_cuda_root "${_nvcc_bin}" DIRECTORY)
  find_path(CUDA_ABI_INCLUDE driver_types.h
    PATHS "${_cuda_root}/include" "${_cuda_root}/targets/x86_64-linux/include"
    NO_DEFAULT_PATH)
endif()
if(NOT CUDA_ABI_INCLUDE)
  find_path(CUDA_ABI_INCLUDE driver_types.h
    PATHS /usr/local/cuda/include /opt/cuda/include ENV CUDA_HOME ENV CUDA_PATH
    PATH_SUFFIXES include NO_DEFAULT_PATH)
endif()
# The soname is what the loader matches on, and each CUDA library carries its
# own major version that moves between toolkits (cuBLAS is .so.12 under CUDA 12
# and .so.13 under CUDA 13). Building under the wrong one means programs
# silently load NVIDIA's real library instead of this one -- which is exactly
# what happened when cuRAND was built as .so.13. So rather than hard-code a
# table that goes stale, read the major off the toolkit that is actually
# installed, and fall back to the documented value if the library is absent.
function(vgpu_toolkit_soversion _name _default _out)
  set(_found "")
  # The include directory that was actually accepted is the most reliable
  # anchor: its sibling lib directories belong to the same toolkit.
  get_filename_component(_inc_root "${CUDA_ABI_INCLUDE}" DIRECTORY)
  # Distro-packaged toolkits (Ubuntu's cuda-* debs) put the headers in
  # /usr/include and the libraries in the multiarch dir, which none of the
  # toolkit-shaped paths above cover: the search fell through to the default
  # and built a .so.13 shim on a CUDA 12 host, where it is never loaded
  # because the program asks the loader for libcudart.so.12.
  foreach(_dir "${_cuda_root}/lib64" "${_cuda_root}/targets/x86_64-linux/lib" "${_cuda_root}/lib"
               "${_cuda_root}/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
               "${_inc_root}/lib64" "${_inc_root}/lib"
               "${_inc_root}/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
               "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}" "/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
    file(GLOB _cands "${_dir}/lib${_name}.so.[0-9]*")
    foreach(_c IN LISTS _cands)
      if("${_c}" MATCHES "\\.so\\.([0-9]+)$")
        set(_found "${CMAKE_MATCH_1}")
        break()
      endif()
    endforeach()
    if(_found)
      break()
    endif()
  endforeach()
  if(NOT _found)
    set(_found "${_default}")
  endif()
  set(${_out} "${_found}" PARENT_SCOPE)
endfunction()

# A version script naming the soname's own version node, which is how NVIDIA
# tags these symbols. Getting it wrong makes the loader warn about missing
# version information on every call.
#
# Except the profiling engine's functions (vgpu::profiling, src/core/profiling.cpp), which go in a version node every
# shim shares (VGPU_PROFILING_MAP_NODE). Each shim carries its own copy of the engine, and the process must use one: a
# library's Silence has to be the runtime's, or the runtime records the copies cuBLAS makes on the program's behalf as
# the program's cudaMemcpy. The dynamic linker binds each library's references to the first definition in the global
# scope whose version matches. Under the soname's own node no two shims' versions match, and only the unversioned
# libcuda.so.1, when it was in the global scope, made them agree: `vgpu run --preload` now loads it privately (#597),
# and PyTorch's profiler listed cuBLAS's copies. In one shared node they all agree on the first shim loaded, and an
# unversioned libcuda still matches them all.
set(VGPU_PROFILING_MAP_NODE "VGPU_PROFILING_1 {\n  global: extern \"C++\" { vgpu::profiling::*; };\n};\n")
function(vgpu_version_script _libname _soversion _out)
  set(_path "${CMAKE_BINARY_DIR}/maps/lib${_libname}.so.${_soversion}.map")
  file(WRITE "${_path}" "lib${_libname}.so.${_soversion} {\n  global: *;\n  local: ${VGPU_LOCAL_STD_TABLES};\n};\n${VGPU_PROFILING_MAP_NODE}")
  set(${_out} "${_path}" PARENT_SCOPE)
endfunction()

if(CUDA_ABI_INCLUDE)
  message(STATUS "CUDA ABI headers at ${CUDA_ABI_INCLUDE}: building libvgpucudart")
  vgpu_toolkit_soversion(cudart 13 SO_CUDART)
  message(STATUS "toolkit runtime soname: libcudart.so.${SO_CUDART}")
  # The runtime shim reports this toolkit's CUDART_VERSION, and a driver older
  # than the runtime is one every framework refuses to start on. Hand the
  # number to the core, so the default driver version -- what nvidia-smi prints
  # outside a session and what `vgpu shell` offers -- is never below it.
  file(STRINGS "${CUDA_ABI_INCLUDE}/cuda_runtime_api.h" _cudart_define
       REGEX "^#define[ \t]+CUDART_VERSION[ \t]+[0-9]+")
  set(VGPU_TOOLKIT_VERSION "${SO_CUDART}000")
  if(_cudart_define MATCHES "([0-9]+)[ \t]*$")
    target_compile_definitions(vgpu PUBLIC VGPU_TOOLKIT_CUDART_VERSION=${CMAKE_MATCH_1})
    set(VGPU_TOOLKIT_VERSION "${CMAKE_MATCH_1}")
    message(STATUS "toolkit runtime version: CUDART_VERSION ${CMAKE_MATCH_1}")
  endif()
  add_library(vgpucudart SHARED nvidia/src/runtime_api.cpp nvidia/src/fatbin.cpp
              nvidia/src/fatbin_sass.cpp nvidia/src/ptx_link.cpp)
  target_link_libraries(vgpucudart PRIVATE vgpu ${CMAKE_DL_LIBS})
  target_include_directories(vgpucudart PRIVATE ${CUDA_ABI_INCLUDE} nvidia/src)
  # Present as the toolkit's own libcudart soname so unmodified binaries find
  # us via LD_LIBRARY_PATH. Same identity trick as libcuda.
  vgpu_version_script(cudart ${SO_CUDART} _cudart_map)
  set_target_properties(vgpucudart PROPERTIES
    OUTPUT_NAME cudart SOVERSION ${SO_CUDART} VERSION ${SO_CUDART}.0)
  target_link_options(vgpucudart PRIVATE "-Wl,--version-script=${_cudart_map}")
  add_custom_command(TARGET vgpucudart POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcudart.so.${SO_CUDART}.0"
            "${CMAKE_BINARY_DIR}/shim/libcudart.so.${SO_CUDART}"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcudart.so.${SO_CUDART}.0"
            "${CMAKE_BINARY_DIR}/shim/libcudart.so"
    COMMENT "Creating runtime shim symlinks (build/shim/libcudart.so.${SO_CUDART})")
  # ---------------------------------------------------------------------------
  # libvgpunvml: NVML, presented as libnvidia-ml.so.1. nvidia-smi dlopens that
  # soname and resolves entries by name, so the real nvidia-smi binary reports
  # VirtualGPU's devices when the shim directory is on LD_LIBRARY_PATH.
  # ---------------------------------------------------------------------------
  add_library(vgpunvml SHARED nvidia/src/nvml_api.cpp nvidia/src/newer_cuda/nvml.cpp)
  target_link_libraries(vgpunvml PRIVATE vgpu)
  target_include_directories(vgpunvml PRIVATE ${CUDA_ABI_INCLUDE})
  set_target_properties(vgpunvml PROPERTIES OUTPUT_NAME nvidia-ml SOVERSION 1)
  add_custom_command(TARGET vgpunvml POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnvidia-ml.so.1"
            "${CMAKE_BINARY_DIR}/shim/libnvidia-ml.so.1"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnvidia-ml.so.1"
            "${CMAKE_BINARY_DIR}/shim/libnvidia-ml.so"
    COMMENT "Creating NVML shim symlinks (build/shim/libnvidia-ml.so.1)")

  # ---------------------------------------------------------------------------
  # libvgpucupti: CUPTI, which is how every profiler reads a CUDA program --
  # Nsight, nvprof, PyTorch's profiler, DCGM. Without it the counters and the
  # timeline this engine already has are reachable only through VGPU_COUNTERS,
  # which no existing tool knows how to read. See nvidia/docs/cupti.md for what the
  # timestamps do and do not mean.
  # ---------------------------------------------------------------------------
  vgpu_toolkit_soversion(cupti 13 SO_CUPTI)
  vgpu_version_script(cupti ${SO_CUPTI} _cupti_map)
  # The runtime-API callback IDs are the toolkit's, so the table of them is
  # read from its header here rather than kept by hand: {function, versioned
  # name, ID} for every one the header names. Without cupti.h beside it there is
  # no CUPTI to build, and the guard on the target below says so.
  set(_cbid_header "${CUDA_ABI_INCLUDE}/cupti_runtime_cbid.h")
  set(_cbid_inc "${CMAKE_BINARY_DIR}/gen/cupti_runtime_cbids.inc")
  set(_cbid_text "")
  if(EXISTS "${_cbid_header}")
    file(STRINGS "${_cbid_header}" _cbid_lines REGEX "CUPTI_RUNTIME_TRACE_CBID_[A-Za-z0-9_]+_v[0-9]+ *=")
    foreach(_line IN LISTS _cbid_lines)
      if(_line MATCHES "CUPTI_RUNTIME_TRACE_CBID_([A-Za-z0-9_]+)_v([0-9]+) *=")
        set(_fn "${CMAKE_MATCH_1}")
        set(_ver "${CMAKE_MATCH_2}")
        string(APPEND _cbid_text
               "VGPU_CBID_ROW(\"${_fn}\", \"${_fn}_v${_ver}\", CUPTI_RUNTIME_TRACE_CBID_${_fn}_v${_ver})\n")
      endif()
    endforeach()
  endif()
  file(WRITE "${_cbid_inc}.tmp" "${_cbid_text}")
  execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_cbid_inc}.tmp" "${_cbid_inc}")
  # The driver-API ones, from cupti_driver_cbid.h. The names are not versioned
  # the runtime's way (cudaMalloc_v3020): they are the driver function's own
  # spelling, cuMemAlloc_v2 and cuMemAlloc being two functions with an ID each,
  # and the name a subscriber is told is exactly that. A second file says which
  # exist, because the toolkits differ (cuCtxCreate_v4 is newer than 12.0).
  set(_dcbid_header "${CUDA_ABI_INCLUDE}/cupti_driver_cbid.h")
  set(_dcbid_inc "${CMAKE_BINARY_DIR}/gen/cupti_driver_cbids.inc")
  set(_dcbid_have "${CMAKE_BINARY_DIR}/gen/cupti_driver_have.h")
  set(_dcbid_text "")
  set(_dcbid_have_text "")
  if(EXISTS "${_dcbid_header}")
    file(STRINGS "${_dcbid_header}" _dcbid_lines REGEX "CUPTI_DRIVER_TRACE_CBID_cu[A-Za-z0-9_]+ *=")
    foreach(_line IN LISTS _dcbid_lines)
      if(_line MATCHES "CUPTI_DRIVER_TRACE_CBID_(cu[A-Za-z0-9_]+) *=")
        set(_fn "${CMAKE_MATCH_1}")
        string(APPEND _dcbid_text "VGPU_DRIVER_CBID_ROW(\"${_fn}\", CUPTI_DRIVER_TRACE_CBID_${_fn})\n")
        string(APPEND _dcbid_have_text "#define VGPU_HAVE_DRIVER_CBID_${_fn} 1\n")
      endif()
    endforeach()
  endif()
  file(WRITE "${_dcbid_inc}.tmp" "${_dcbid_text}")
  execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dcbid_inc}.tmp" "${_dcbid_inc}")
  file(WRITE "${_dcbid_have}.tmp" "${_dcbid_have_text}")
  execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dcbid_have}.tmp" "${_dcbid_have}")
  # The runtime calls' parameter structures for the callback API, from the
  # toolkit's own generated_cuda_runtime_api_meta.h (scripts/gen_cupti_runtime_conv.py).
  # Without Python the table is empty and only the calls converted by hand are
  # delivered to callbacks; the activity records are not affected.
  set(_conv_inc "${CMAKE_BINARY_DIR}/gen/cupti_runtime_conv.inc")
  find_program(VGPU_PYTHON NAMES python3 python)
  file(WRITE "${_conv_inc}.empty" "")
  if(VGPU_PYTHON AND EXISTS "${CUDA_ABI_INCLUDE}/generated_cuda_runtime_api_meta.h" AND EXISTS "${_cbid_header}")
    execute_process(
      COMMAND "${VGPU_PYTHON}" "${CMAKE_SOURCE_DIR}/scripts/gen_cupti_runtime_conv.py"
              "${CUDA_ABI_INCLUDE}/generated_cuda_runtime_api_meta.h" "${_cbid_header}" "${_conv_inc}.tmp"
      RESULT_VARIABLE _conv_rc)
    if(NOT _conv_rc EQUAL 0)
      file(WRITE "${_conv_inc}.tmp" "")
    endif()
  else()
    file(WRITE "${_conv_inc}.tmp" "")
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_conv_inc}.tmp" "${_conv_inc}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               "${CMAKE_SOURCE_DIR}/scripts/gen_cupti_runtime_conv.py")
  # The driver calls' parameter structures, from generated_cuda_meta.h the same
  # way (scripts/gen_cupti_driver_conv.py).
  set(_dconv_inc "${CMAKE_BINARY_DIR}/gen/cupti_driver_conv.inc")
  if(VGPU_PYTHON AND EXISTS "${CUDA_ABI_INCLUDE}/generated_cuda_meta.h" AND EXISTS "${_dcbid_header}")
    execute_process(
      COMMAND "${VGPU_PYTHON}" "${CMAKE_SOURCE_DIR}/scripts/gen_cupti_driver_conv.py"
              "${CUDA_ABI_INCLUDE}/generated_cuda_meta.h" "${_dcbid_header}" "${_dconv_inc}.tmp"
      RESULT_VARIABLE _dconv_rc)
    if(NOT _dconv_rc EQUAL 0)
      file(WRITE "${_dconv_inc}.tmp" "")
    endif()
  else()
    file(WRITE "${_dconv_inc}.tmp" "")
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dconv_inc}.tmp" "${_dconv_inc}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               "${CMAKE_SOURCE_DIR}/scripts/gen_cupti_driver_conv.py")
  add_library(vgpucupti SHARED nvidia/src/cupti_api.cpp nvidia/src/newer_cuda/cupti.cpp)
  # Against the runtime shim rather than the static core, deliberately. The
  # profiling switch and its event queue are process-global state: linking the
  # static library here would give this library its own copy, so CUPTI would
  # turn recording on in one and the runtime would keep reading the other, and
  # a profiler would attach successfully and receive nothing.
  target_link_libraries(vgpucupti PRIVATE vgpucudart)
  target_include_directories(vgpucupti PRIVATE ${CUDA_ABI_INCLUDE} include "${CMAKE_BINARY_DIR}/gen")
  set_target_properties(vgpucupti PROPERTIES
    OUTPUT_NAME cupti SOVERSION ${SO_CUPTI} VERSION ${SO_CUPTI}.0)
  target_link_options(vgpucupti PRIVATE "-Wl,--version-script=${_cupti_map}")
  add_custom_command(TARGET vgpucupti POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcupti.so.${SO_CUPTI}.0"
            "${CMAKE_BINARY_DIR}/shim/libcupti.so.${SO_CUPTI}"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcupti.so.${SO_CUPTI}.0"
            "${CMAKE_BINARY_DIR}/shim/libcupti.so"
    COMMENT "Creating CUPTI shim symlinks (build/shim/libcupti.so.${SO_CUPTI})")

  # ---------------------------------------------------------------------------
  # libvgpucublas: cuBLAS, presented as libcublas.so.13. cuBLAS is a library,
  # not user code, so its arithmetic runs on the host at native speed rather
  # than through the SIMT interpreter -- see nvidia/docs/cublas.md.
  # ---------------------------------------------------------------------------
  vgpu_toolkit_soversion(cublas 13 SO_CUBLAS)
  vgpu_version_script(cublas ${SO_CUBLAS} _cublas_map)
  add_library(vgpucublas SHARED nvidia/src/cublas_api.cpp nvidia/src/generated/cublas_stubs.cpp
              nvidia/src/cublas_xt.cpp nvidia/src/cublas_legacy_core.cpp
              nvidia/src/generated/cublas_64.cpp nvidia/src/generated/cublas_legacy.cpp)
  # The runtime ahead of the static core: the profiling state the routines
  # silence while they stage operands (their copies are not the program's) must
  # be the runtime's, not a private copy of it.
  target_link_libraries(vgpucublas PRIVATE vgpucudart vgpu)
  target_include_directories(vgpucublas PRIVATE ${CUDA_ABI_INCLUDE} nvidia/src)
  set_target_properties(vgpucublas PROPERTIES
    OUTPUT_NAME cublas SOVERSION ${SO_CUBLAS} VERSION ${SO_CUBLAS}.0)
  target_link_options(vgpucublas PRIVATE "-Wl,--version-script=${_cublas_map}")
  add_custom_command(TARGET vgpucublas POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcublas.so.${SO_CUBLAS}.0"
            "${CMAKE_BINARY_DIR}/shim/libcublas.so.${SO_CUBLAS}"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcublas.so.${SO_CUBLAS}.0"
            "${CMAKE_BINARY_DIR}/shim/libcublas.so"
    COMMENT "Creating cuBLAS shim symlinks (build/shim/libcublas.so.${SO_CUBLAS})")

  # ---------------------------------------------------------------------------
  # Additional vendor libraries. Same boundary as cuBLAS: library math runs on
  # the host, application kernels are simulated. Each is presented under the
  # real soname so unmodified programs link against it.
  # ---------------------------------------------------------------------------
  # The second field is only the fallback: the real major is read off the
  # installed toolkit, because it moves between CUDA releases (cuFFT is .so.11
  # under CUDA 12 and .so.12 under CUDA 13).
  set(_vgpu_libs
    "curand:10:curand_api"
    "cublasLt:13:cublaslt_api"
    "cufft:12:cufft_api"
    "cusparse:12:cusparse_api"
    "cusolver:12:cusolver_api"
    "cusolverMg:12:cusolvermg_api"
    "nvrtc:13:nvrtc_api"
    "nvjpeg:13:nvjpeg_api"
  )
  foreach(_entry IN LISTS _vgpu_libs)
    string(REPLACE ":" ";" _parts "${_entry}")
    list(GET _parts 0 _lib)
    list(GET _parts 1 _fallback)
    list(GET _parts 2 _src)
    vgpu_toolkit_soversion(${_lib} ${_fallback} _ver)
    vgpu_version_script(${_lib} ${_ver} _map)
    string(TOLOWER "${_lib}" _lower)
    # Some of these libraries also carry generated stubs for the entry points
    # they export but VirtualGPU does not implement: a framework resolves every
    # symbol at load time, so one missing name blocks the import outright.
    set(_extra_src "")
    if(EXISTS "${CMAKE_SOURCE_DIR}/nvidia/src/generated/${_lower}_stubs.cpp")
      set(_extra_src "nvidia/src/generated/${_lower}_stubs.cpp")
    endif()
    # Entry points new in CUDA 13.3 to 13.5 that refuse (nvidia/docs/newer-cuda.md).
    if(EXISTS "${CMAKE_SOURCE_DIR}/nvidia/src/newer_cuda/${_lower}.cpp")
      list(APPEND _extra_src "nvidia/src/newer_cuda/${_lower}.cpp")
    endif()
    add_library(vgpu${_lower} SHARED nvidia/src/${_src}.cpp ${_extra_src})
    if(_lower STREQUAL "nvrtc")
      # A compiler, and nothing else: it touches no device, so it carries no
      # simulator and no runtime, as NVIDIA's has none. Linking libcudart here
      # put a second simulator into every driver-API program that uses NVRTC.
      target_link_libraries(vgpu${_lower} PRIVATE ${CMAKE_DL_LIBS})
    elseif(_lower STREQUAL "cublaslt")
      # The runtime ahead of the static core, so the profiling state the
      # routines silence while they stage operands is the runtime's, not a
      # private copy of it (as for cuBLAS above).
      target_link_libraries(vgpu${_lower} PRIVATE vgpucudart vgpu)
    else()
      target_link_libraries(vgpu${_lower} PRIVATE vgpu vgpucudart)
    endif()
    target_include_directories(vgpu${_lower} PRIVATE ${CUDA_ABI_INCLUDE})
    set_target_properties(vgpu${_lower} PROPERTIES
      OUTPUT_NAME ${_lib} SOVERSION ${_ver} VERSION ${_ver}.0)
    target_link_options(vgpu${_lower} PRIVATE "-Wl,--version-script=${_map}")
    add_custom_command(TARGET vgpu${_lower} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../lib${_lib}.so.${_ver}.0"
              "${CMAKE_BINARY_DIR}/shim/lib${_lib}.so.${_ver}"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../lib${_lib}.so.${_ver}.0"
              "${CMAKE_BINARY_DIR}/shim/lib${_lib}.so"
      COMMENT "Creating ${_lib} shim symlinks (soname lib${_lib}.so.${_ver})")
  endforeach()
  # cusolverSp is part of libcusolver and reads cuSPARSE's matrix descriptors
  # through cuSPARSE's getters, so like NVIDIA's libcusolver it links
  # libcusparse.
  target_sources(vgpucusolver PRIVATE nvidia/src/cusolver_sp.cpp nvidia/src/cusolver_rf.cpp nvidia/src/cusolver_metis.cpp)
  target_link_libraries(vgpucusolver PRIVATE vgpucusparse)
  # cusolverSpXcsrmetisndHost is NVIDIA's wrapper of METIS_NodeND, and so is
  # ours: METIS 5.1.0 (Apache-2.0), vendored with only what NodeND reaches and
  # built with hidden visibility into libcusolver -- see
  # nvidia/third_party/metis/README.md.
  set(_metis_dir "${CMAKE_SOURCE_DIR}/nvidia/third_party/metis")
  file(GLOB _metis_srcs "${_metis_dir}/libmetis/*.c" "${_metis_dir}/GKlib/*.c")
  add_library(vgpumetis OBJECT ${_metis_srcs})
  target_include_directories(vgpumetis PRIVATE "${_metis_dir}/include" "${_metis_dir}/GKlib" "${_metis_dir}/libmetis")
  target_compile_definitions(vgpumetis PRIVATE LINUX _FILE_OFFSET_BITS=64 _GNU_SOURCE NDEBUG NDEBUG2)
  target_compile_options(vgpumetis PRIVATE -std=gnu99 -O2 -fno-strict-aliasing -fvisibility=hidden -w)
  # Never link-time optimized. The project-wide IPO setting makes every C
  # object carry GIMPLE for the C compiler's LTO version, but the link is
  # driven by the C++ compiler; when the two are different GCCs (CC=cc is
  # gcc 11 beside CXX=g++-12 on Ubuntu 22.04) the link dies with "bytecode
  # stream ... generated with LTO version 11.3 instead of the expected 12.0".
  # METIS is plain C with nothing to inline across the C/C++ boundary, so
  # plain machine-code objects lose nothing and link with any compiler.
  set_target_properties(vgpumetis PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden
                        INTERPROCEDURAL_OPTIMIZATION OFF)
  target_compile_options(vgpumetis PRIVATE -fno-lto)
  target_sources(vgpucusolver PRIVATE $<TARGET_OBJECTS:vgpumetis>)
  target_include_directories(vgpucusolver PRIVATE "${_metis_dir}/include")
  target_link_libraries(vgpucusolver PRIVATE m)
  # cusolverMg gathers a distributed matrix and runs cusolverDn on it.
  target_link_libraries(vgpucusolvermg PRIVATE vgpucusolver)
  # cuFFT's LTO callbacks: the callback image's PTX is read (fatbin.cpp) and
  # linked with the kernels that call it (ptx_link.cpp). Hidden, so these
  # copies stay this library's own rather than meeting libcudart's.
  target_sources(vgpucufft PRIVATE nvidia/src/fatbin.cpp nvidia/src/ptx_link.cpp)
  target_include_directories(vgpucufft PRIVATE include nvidia/src)
  target_link_libraries(vgpucufft PRIVATE ${CMAKE_DL_LIBS})
  set_target_properties(vgpucufft PROPERTIES CXX_VISIBILITY_PRESET hidden)

  # ---------------------------------------------------------------------------
  # NPP. NVIDIA splits it across eleven shared objects that share one API
  # surface, so one set of objects is linked into each under its own soname
  # (compiled once). The symbols are identical in every copy and ELF resolves a
  # name to a single definition process-wide, so the duplication costs disk and
  # nothing else.
  # ---------------------------------------------------------------------------
  add_library(vgpunpp_objs OBJECT nvidia/src/npp_api.cpp nvidia/src/npp_imgproc.cpp)
  set_target_properties(vgpunpp_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(vgpunpp_objs PRIVATE vgpu)
  target_include_directories(vgpunpp_objs PRIVATE ${CUDA_ABI_INCLUDE})
  set(_vgpu_npp_libs nppc nppial nppicc nppidei nppif nppig nppim nppist nppisu nppitc npps)
  foreach(_npp IN LISTS _vgpu_npp_libs)
    vgpu_toolkit_soversion(${_npp} 13 _nppver)
    vgpu_version_script(${_npp} ${_nppver} _nppmap)
    add_library(vgpu${_npp} SHARED $<TARGET_OBJECTS:vgpunpp_objs>)
    target_link_libraries(vgpu${_npp} PRIVATE vgpu vgpucudart)
    target_include_directories(vgpu${_npp} PRIVATE ${CUDA_ABI_INCLUDE})
    set_target_properties(vgpu${_npp} PROPERTIES
      OUTPUT_NAME ${_npp} SOVERSION ${_nppver} VERSION ${_nppver}.0)
    target_link_options(vgpu${_npp} PRIVATE "-Wl,--version-script=${_nppmap}")
    add_custom_command(TARGET vgpu${_npp} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../lib${_npp}.so.${_nppver}.0"
              "${CMAKE_BINARY_DIR}/shim/lib${_npp}.so.${_nppver}"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../lib${_npp}.so.${_nppver}.0"
              "${CMAKE_BINARY_DIR}/shim/lib${_npp}.so"
      COMMENT "Creating ${_npp} shim symlinks (soname lib${_npp}.so.${_nppver})")
  endforeach()

  # ---------------------------------------------------------------------------
  # libvgpunccl: NCCL, presented as libnccl.so.2. There is no NVLink to move
  # bytes over, so the transport is a directory of memory-mapped files -- which
  # is what lets one-rank-per-process launchers (torchrun) work unmodified.
  # ---------------------------------------------------------------------------
  vgpu_forget_stale_path(NCCL_INCLUDE nccl.h)
  find_path(NCCL_INCLUDE nccl.h
    PATHS "${CMAKE_SOURCE_DIR}/nvidia/third_party/nccl_include" ENV NCCL_HEADER_DIR
    NO_DEFAULT_PATH)
  if(NCCL_INCLUDE)
    message(STATUS "NCCL headers at ${NCCL_INCLUDE}: building libvgpunccl")
    add_library(vgpunccl SHARED nvidia/src/nccl_api.cpp)
    target_link_libraries(vgpunccl PRIVATE vgpu vgpucudart)
    # NCCL's headers are NVIDIA's and unmodified: SYSTEM, so their warnings are not ours.
    target_include_directories(vgpunccl SYSTEM PRIVATE ${NCCL_INCLUDE})
    target_include_directories(vgpunccl PRIVATE ${CUDA_ABI_INCLUDE})
    set_target_properties(vgpunccl PROPERTIES OUTPUT_NAME nccl SOVERSION 2 VERSION 2.0)
    add_custom_command(TARGET vgpunccl POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnccl.so.2.0"
              "${CMAKE_BINARY_DIR}/shim/libnccl.so.2"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnccl.so.2.0"
              "${CMAKE_BINARY_DIR}/shim/libnccl.so"
      COMMENT "Creating NCCL shim symlinks (build/shim/libnccl.so.2)")
  else()
    message(STATUS "NCCL headers not found: skipping libvgpunccl")
  endif()

  # ---------------------------------------------------------------------------
  # libvgpucustatevec: cuStateVec (cuQuantum), presented as libcustatevec.so.1.
  # NVIDIA's carries a statically linked CUDA runtime, which cannot reach a
  # simulated driver, so the simulator answers the documented API itself, from
  # its own declarations (nvidia/include/vgpu_custatevec.h). NVIDIA's tags its
  # symbols libcustatevec.so.0, so programs linked against it ask for that.
  # ---------------------------------------------------------------------------
  vgpu_version_script(custatevec 0 _custatevec_map)
  add_library(vgpucustatevec SHARED nvidia/src/custatevec_api.cpp)
  target_link_libraries(vgpucustatevec PRIVATE vgpucudart)
  target_include_directories(vgpucustatevec PRIVATE ${CUDA_ABI_INCLUDE})
  set_target_properties(vgpucustatevec PROPERTIES OUTPUT_NAME custatevec SOVERSION 1 VERSION 1.0)
  target_link_options(vgpucustatevec PRIVATE "-Wl,--version-script=${_custatevec_map}")
  add_custom_command(TARGET vgpucustatevec POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcustatevec.so.1.0"
            "${CMAKE_BINARY_DIR}/shim/libcustatevec.so.1"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcustatevec.so.1.0"
            "${CMAKE_BINARY_DIR}/shim/libcustatevec.so"
    COMMENT "Creating cuStateVec shim symlinks (build/shim/libcustatevec.so.1)")

  # ---------------------------------------------------------------------------
  # libvgpunvjitlink and libvgpunvfatbin: nvJitLink and nvFatbin, presented as
  # libnvJitLink.so.13 and libnvfatbin.so.13 (.12 under CUDA 12). Both are host
  # libraries -- a linker and a container writer -- so, like NVRTC, they carry
  # no simulator and no runtime: only the fatbin reader and writer
  # (fatbin.cpp) and the PTX linker the runtime also links -rdc builds with
  # (ptx_link.cpp), and nvJitLink's machine-code linker (sass_link.cpp). Each is written from the documented API with the
  # simulator's own declarations (nvidia/include/vgpu_nvjitlink.h,
  # vgpu_nvfatbin.h), since CUDA 12.0 has no nvFatbin.h. NVIDIA tags both
  # libraries' symbols with their soname, and the stubs programs link against
  # ask for it. Both majors are the CUDA major (.so.12 throughout CUDA 12, .so.13
  # in 13), so that is what is used rather than a copy found on the host: the
  # pantheonsim.com runner's CUDA 13 toolkit has none, and the search found
  # Ubuntu's CUDA 12 libnvJitLink.so.12 instead.
  # ---------------------------------------------------------------------------
  foreach(_entry IN ITEMS "nvJitLink:nvjitlink_api:NVJITLINK" "nvfatbin:nvfatbin_api:NVFATBIN")
    string(REPLACE ":" ";" _parts "${_entry}")
    list(GET _parts 0 _lib)
    list(GET _parts 1 _src)
    list(GET _parts 2 _macro)
    string(TOLOWER "${_lib}" _lower)
    set(_ver ${SO_CUDART})
    vgpu_version_script(${_lib} ${_ver} _map)
    add_library(vgpu${_lower} SHARED nvidia/src/${_src}.cpp nvidia/src/fatbin.cpp
                nvidia/src/ptx_link.cpp nvidia/src/sass_link.cpp src/core/error.cpp)
    target_include_directories(vgpu${_lower} PRIVATE include nvidia/src)
    target_link_libraries(vgpu${_lower} PRIVATE ${CMAKE_DL_LIBS})   # libzstd, dlopened
    target_compile_definitions(vgpu${_lower} PRIVATE VGPU_${_macro}_VERSION=${VGPU_TOOLKIT_VERSION})
    set_target_properties(vgpu${_lower} PROPERTIES
      OUTPUT_NAME ${_lib} SOVERSION ${_ver} VERSION ${_ver}.0 CXX_VISIBILITY_PRESET hidden)
    target_link_options(vgpu${_lower} PRIVATE "-Wl,--version-script=${_map}")
    add_custom_command(TARGET vgpu${_lower} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../lib${_lib}.so.${_ver}.0"
              "${CMAKE_BINARY_DIR}/shim/lib${_lib}.so.${_ver}"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../lib${_lib}.so.${_ver}.0"
              "${CMAKE_BINARY_DIR}/shim/lib${_lib}.so"
      COMMENT "Creating ${_lib} shim symlinks (soname lib${_lib}.so.${_ver})")
  endforeach()

  # ---------------------------------------------------------------------------
  # libvgpucudss: cuDSS, the sparse direct solver, presented as libcudss.so.1
  # (cuDSS 1.0) and, beside it, libcudss.so.0 (0.8): a program is built
  # against one major or the other, and NVIDIA's apt repository carries both
  # side by side. Like cuStateVec, NVIDIA's carries a statically linked CUDA
  # runtime that cannot reach a simulated driver, so the simulator answers the
  # documented API itself, from its own declarations (nvidia/include/vgpu_cudss.h),
  # and factors on the host (nvidia/src/cudss_solver.cpp).
  #
  # The two are one source built twice: libvgpucudss with VGPU_CUDSS_API_0_8
  # (the 0.8 declarations and defaults, exactly as before 1.0 existed) and
  # libvgpucudss1 without. NVIDIA's 0.8 exports its symbols with no version
  # tag, so the 0.8 build carries none; NVIDIA's 1.0 tags every one
  # "libcudss.so.1", so a program linked against it asks for
  # cudssCreate@libcudss.so.1, and this build defines exactly that. In both
  # the map keeps the solver's internals out of the dynamic symbol table.
  # ---------------------------------------------------------------------------
  set(_cudss_map "${CMAKE_BINARY_DIR}/maps/libcudss.so.0.map")
  file(WRITE "${_cudss_map}" "{\n  global: cudss*;\n  local: *;\n};\n")
  add_library(vgpucudss SHARED nvidia/src/cudss_api.cpp nvidia/src/cudss_solver.cpp)
  target_compile_definitions(vgpucudss PRIVATE VGPU_CUDSS_API_0_8)
  target_link_libraries(vgpucudss PRIVATE vgpucudart)
  target_include_directories(vgpucudss PRIVATE ${CUDA_ABI_INCLUDE} include)
  set_target_properties(vgpucudss PROPERTIES OUTPUT_NAME cudss SOVERSION 0 VERSION 0.8)
  target_link_options(vgpucudss PRIVATE "-Wl,--version-script=${_cudss_map}")
  add_custom_command(TARGET vgpucudss POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcudss.so.0.8"
            "${CMAKE_BINARY_DIR}/shim/libcudss.so.0"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcudss.so.0.8"
            "${CMAKE_BINARY_DIR}/shim/libcudss.so"
    COMMENT "Creating cuDSS shim symlinks (build/shim/libcudss.so.0)")

  set(_cudss1_map "${CMAKE_BINARY_DIR}/maps/libcudss.so.1.map")
  file(WRITE "${_cudss1_map}" "libcudss.so.1 {\n  global: cudss*;\n  local: *;\n};\n")
  add_library(vgpucudss1 SHARED nvidia/src/cudss_api.cpp nvidia/src/cudss_solver.cpp)
  target_link_libraries(vgpucudss1 PRIVATE vgpucudart)
  target_include_directories(vgpucudss1 PRIVATE ${CUDA_ABI_INCLUDE} include)
  # Its own directory: both are OUTPUT_NAME cudss, and each makes a libcudss.so.
  set_target_properties(vgpucudss1 PROPERTIES OUTPUT_NAME cudss SOVERSION 1 VERSION 1.0.0
                        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/cudss1")
  target_link_options(vgpucudss1 PRIVATE "-Wl,--version-script=${_cudss1_map}")
  # build/shim/libcudss.so stays the 0.8 library: a program built against the
  # shim with -lcudss and no header choice gets what it always did.
  add_custom_command(TARGET vgpucudss1 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../cudss1/libcudss.so.1.0.0"
            "${CMAKE_BINARY_DIR}/shim/libcudss.so.1"
    COMMENT "Creating cuDSS shim symlink (build/shim/libcudss.so.1)")

  # ---------------------------------------------------------------------------
  # libvgpucufile: cuFile (GPUDirect Storage), presented as libcufile.so.0. A
  # simulated GPU has no nvidia-fs, so this is cuFile's compatibility mode:
  # POSIX I/O staged through host memory into simulated device memory, with
  # NVIDIA's statuses (nvidia/src/cufile_api.cpp, declarations in
  # nvidia/include/vgpu_cufile.h, since CUDA 12.0's toolkit has no cufile.h).
  # NVIDIA's exports its symbols with no version tag, so these carry none.
  # ---------------------------------------------------------------------------
  set(_cufile_map "${CMAKE_BINARY_DIR}/maps/libcufile.so.0.map")
  file(WRITE "${_cufile_map}" "{\n  global: cuFile*;\n  local: *;\n};\n")
  add_library(vgpucufile SHARED nvidia/src/cufile_api.cpp)
  target_link_libraries(vgpucufile PRIVATE vgpucudart)
  target_include_directories(vgpucufile PRIVATE ${CUDA_ABI_INCLUDE} include)
  set_target_properties(vgpucufile PROPERTIES OUTPUT_NAME cufile SOVERSION 0 VERSION 0.15)
  target_link_options(vgpucufile PRIVATE "-Wl,--version-script=${_cufile_map}")
  add_custom_command(TARGET vgpucufile POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcufile.so.0.15"
            "${CMAKE_BINARY_DIR}/shim/libcufile.so.0"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcufile.so.0.15"
            "${CMAKE_BINARY_DIR}/shim/libcufile.so"
    COMMENT "Creating cuFile shim symlinks (build/shim/libcufile.so.0)")

  # ---------------------------------------------------------------------------
  # libvgpunvcomp: nvCOMP's low-level batched API, presented as libnvcomp.so.5.
  # Its standard formats are standard bitstreams (LZ4, Snappy, DEFLATE, gzip,
  # Zstandard) and GDeflate is published as an Internet-Draft, so each chunk
  # is coded on the host by the simulator's own codecs
  # (nvidia/src/nvcomp_codecs.cpp, nvcomp_gdeflate.cpp) between reads and
  # writes of simulated device memory. Cascaded, Bitcomp and ANS have no
  # public bitstream and are refused. NVIDIA's library exports its symbols
  # with no version tag, so these carry none.
  # ---------------------------------------------------------------------------
  set(_nvcomp_map "${CMAKE_BINARY_DIR}/maps/libnvcomp.so.5.map")
  file(WRITE "${_nvcomp_map}"
       "{\n  global: nvcomp*; _ZTVN6nvcomp*; _ZTIN6nvcomp*; _ZTSN6nvcomp*;\n  extern \"C++\" { nvcomp::*; nvcompGzipStreaming*; };\n  local: *;\n};\n")
  add_library(vgpunvcomp SHARED nvidia/src/nvcomp_api.cpp nvidia/src/nvcomp_codecs.cpp
              nvidia/src/nvcomp_gdeflate.cpp nvidia/src/nvcomp_manager.cpp)
  target_link_libraries(vgpunvcomp PRIVATE vgpucudart)
  target_include_directories(vgpunvcomp PRIVATE ${CUDA_ABI_INCLUDE} include)
  set_target_properties(vgpunvcomp PROPERTIES OUTPUT_NAME nvcomp SOVERSION 5 VERSION 5.3)
  target_link_options(vgpunvcomp PRIVATE "-Wl,--version-script=${_nvcomp_map}")
  add_custom_command(TARGET vgpunvcomp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnvcomp.so.5.3"
            "${CMAKE_BINARY_DIR}/shim/libnvcomp.so.5"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnvcomp.so.5.3"
            "${CMAKE_BINARY_DIR}/shim/libnvcomp.so"
    COMMENT "Creating nvCOMP shim symlinks (build/shim/libnvcomp.so.5)")

  # ---------------------------------------------------------------------------
  # libvgpunvshmem: NVSHMEM's host library, presented as libnvshmem_host.so.3.
  # Each PE is a process with a simulated GPU; the symmetric heaps are shared
  # through the simulator's CUDA IPC, so every PE reaches every other by load
  # and store, and kernels built with NVIDIA's NVSHMEM headers and device
  # library run their inline device API against the state this library fills
  # in (nvidia/src/nvshmem_api.cpp, nvshmem_abi.hpp). The host API's
  # declarations are the simulator's own (nvidia/include/vgpu_nvshmem.h).
  # NVIDIA tags its symbols NVSHMEM; so does this, including the C++
  # nvshmemi_init_thread NVSHMEM's inline nvshmem_init() calls.
  # ---------------------------------------------------------------------------
  set(_nvshmem_map "${CMAKE_BINARY_DIR}/maps/libnvshmem_host.so.3.map")
  file(WRITE "${_nvshmem_map}"
       "NVSHMEM {\n  global: nvshmem*;\n  extern \"C++\" { nvshmemi_init_thread*; };\n  local: *;\n};\n")
  add_library(vgpunvshmem SHARED nvidia/src/nvshmem_api.cpp)
  target_link_libraries(vgpunvshmem PRIVATE vgpucudart ${CMAKE_DL_LIBS})
  target_include_directories(vgpunvshmem PRIVATE ${CUDA_ABI_INCLUDE} include)
  # The PMIx bootstrap (NVSHMEM_BOOTSTRAP=PMI with NVSHMEM_BOOTSTRAP_PMI=PMIX) is built where pmix.h is installed
  # (libpmix-dev puts it under pmix2/); it loads libpmix.so.2 when used.
  find_path(VGPU_PMIX_INCLUDE_DIR pmix.h HINTS ENV PMIX_HOME
            PATHS /usr/lib/x86_64-linux-gnu/pmix2/include /usr/include /usr/local/include)
  if(VGPU_PMIX_INCLUDE_DIR)
    target_include_directories(vgpunvshmem PRIVATE ${VGPU_PMIX_INCLUDE_DIR})
  endif()
  set_target_properties(vgpunvshmem PROPERTIES OUTPUT_NAME nvshmem_host SOVERSION 3 VERSION 3.8)
  target_link_options(vgpunvshmem PRIVATE "-Wl,--version-script=${_nvshmem_map}")
  add_custom_command(TARGET vgpunvshmem POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnvshmem_host.so.3.8"
            "${CMAKE_BINARY_DIR}/shim/libnvshmem_host.so.3"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnvshmem_host.so.3.8"
            "${CMAKE_BINARY_DIR}/shim/libnvshmem_host.so"
    COMMENT "Creating NVSHMEM shim symlinks (build/shim/libnvshmem_host.so.3)")

  # ---------------------------------------------------------------------------
  # libvgpucusparselt: cuSPARSELt, matrix products with a 2:4 structured sparse
  # operand, presented as libcusparseLt.so.0. Like cuDSS, NVIDIA's carries a
  # statically linked CUDA runtime that cannot reach a simulated driver, so the
  # simulator answers the documented API itself, from its own declarations
  # (nvidia/include/vgpu_cusparselt.h), and multiplies on the host. NVIDIA's
  # exports its symbols with no version tag, so these carry none.
  # ---------------------------------------------------------------------------
  set(_cusparselt_map "${CMAKE_BINARY_DIR}/maps/libcusparseLt.so.0.map")
  file(WRITE "${_cusparselt_map}" "{\n  global: cusparseLt*;\n  local: *;\n};\n")
  add_library(vgpucusparselt SHARED nvidia/src/cusparselt_api.cpp)
  target_link_libraries(vgpucusparselt PRIVATE vgpucudart)
  target_include_directories(vgpucusparselt PRIVATE ${CUDA_ABI_INCLUDE} include)
  set_target_properties(vgpucusparselt PROPERTIES OUTPUT_NAME cusparseLt SOVERSION 0 VERSION 0.10)
  target_link_options(vgpucusparselt PRIVATE "-Wl,--version-script=${_cusparselt_map}")
  add_custom_command(TARGET vgpucusparselt POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcusparseLt.so.0.10"
            "${CMAKE_BINARY_DIR}/shim/libcusparseLt.so.0"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcusparseLt.so.0.10"
            "${CMAKE_BINARY_DIR}/shim/libcusparseLt.so"
    COMMENT "Creating cuSPARSELt shim symlinks (build/shim/libcusparseLt.so.0)")
  # libvgpucutensor: cuTENSOR 2, presented as libcutensor.so.2. Like cuDSS,
  # NVIDIA's carries a statically linked CUDA runtime that cannot reach a
  # simulated driver, so the simulator answers the documented API itself, from
  # its own declarations (nvidia/include/vgpu_cutensor.h), computing on the
  # host. NVIDIA's tags each symbol with the release that introduced it
  # (libcutensor.1.0.0 ... libcutensor.2.5.0, a chain of versions); the map
  # reproduces the chain so a program linked against either library binds to
  # the other.
  # ---------------------------------------------------------------------------
  set(_cutensor_map "${CMAKE_BINARY_DIR}/maps/libcutensor.so.2.map")
  file(WRITE "${_cutensor_map}" [=[
libcutensor.1.0.0 {
  global: cutensorGetCudartVersion; cutensorGetErrorString; cutensorGetVersion;
  local: *;
};
libcutensor.1.1.0 { } libcutensor.1.0.0;
libcutensor.1.2.0 { } libcutensor.1.1.0;
libcutensor.1.3.0 {
  global: cutensorLoggerForceDisable; cutensorLoggerOpenFile; cutensorLoggerSetCallback;
          cutensorLoggerSetFile; cutensorLoggerSetLevel; cutensorLoggerSetMask;
} libcutensor.1.2.0;
libcutensor.1.6.0 { } libcutensor.1.3.0;
libcutensor.1.7.0 { global: cutensorCreate; cutensorDestroy; } libcutensor.1.6.0;
libcutensor.2.0.0 {
  global: CUTENSOR_COMPUTE_DESC_16F; CUTENSOR_COMPUTE_DESC_16BF; CUTENSOR_COMPUTE_DESC_TF32;
          CUTENSOR_COMPUTE_DESC_3XTF32; CUTENSOR_COMPUTE_DESC_32F; CUTENSOR_COMPUTE_DESC_64F;
          cutensorComputeDescriptorGetAttribute; cutensorComputeDescriptorSetAttribute; cutensorContract;
          cutensorCreateComputeDescriptor; cutensorCreateContraction; cutensorCreateElementwiseBinary;
          cutensorCreateElementwiseTrinary; cutensorCreatePermutation; cutensorCreatePlan;
          cutensorCreatePlanPreference; cutensorCreateReduction; cutensorCreateTensorDescriptor;
          cutensorDestroyComputeDescriptor; cutensorDestroyOperationDescriptor; cutensorDestroyPlan;
          cutensorDestroyPlanPreference; cutensorDestroyTensorDescriptor; cutensorElementwiseBinaryExecute;
          cutensorElementwiseTrinaryExecute; cutensorEstimateWorkspaceSize; cutensorHandleReadPlanCacheFromFile;
          cutensorHandleResizePlanCache; cutensorHandleWritePlanCacheToFile;
          cutensorOperationDescriptorGetAttribute; cutensorOperationDescriptorSetAttribute;
          cutensorOperationEstimateRuntime; cutensorOperationNumAlgos; cutensorPermute; cutensorPlanGetAttribute;
          cutensorPlanPreferenceSetAttribute; cutensorReadKernelCacheFromFile; cutensorReduce;
          cutensorTensorDescriptorSetAttribute; cutensorWriteKernelCacheToFile;
} libcutensor.1.7.0;
libcutensor.2.1.1 { global: cutensorContractTrinary; cutensorCreateContractionTrinary; } libcutensor.2.0.0;
libcutensor.2.2.1 { global: CUTENSOR_COMPUTE_DESC_9X16BF; };
libcutensor.2.3.0 {
  global: cutensorBlockSparseContract; cutensorCreateBlockSparseContraction;
          cutensorCreateBlockSparseTensorDescriptor; cutensorDestroyBlockSparseTensorDescriptor;
} libcutensor.2.2.1;
libcutensor.2.4.0 { global: CUTENSOR_COMPUTE_DESC_8XINT8; cutensorPlanPreferenceGetAttribute; } libcutensor.2.3.0;
libcutensor.2.5.0 { global: CUTENSOR_COMPUTE_DESC_4X16F; } libcutensor.2.4.0;
libcutensor.2.7.0 {
  global: cutensorCreateExtraction; cutensorCreateInsertion; cutensorExtract; cutensorInsert;
} libcutensor.2.5.0;
]=])
  add_library(vgpucutensor SHARED nvidia/src/cutensor_api.cpp)
  target_link_libraries(vgpucutensor PRIVATE vgpucudart)
  target_include_directories(vgpucutensor PRIVATE ${CUDA_ABI_INCLUDE} include)
  set_target_properties(vgpucutensor PROPERTIES OUTPUT_NAME cutensor SOVERSION 2 VERSION 2.8)
  target_link_options(vgpucutensor PRIVATE "-Wl,--version-script=${_cutensor_map}")
  add_custom_command(TARGET vgpucutensor POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcutensor.so.2.8"
            "${CMAKE_BINARY_DIR}/shim/libcutensor.so.2"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcutensor.so.2.8"
            "${CMAKE_BINARY_DIR}/shim/libcutensor.so"
    COMMENT "Creating cuTENSOR shim symlinks (build/shim/libcutensor.so.2)")

  # ---------------------------------------------------------------------------
  # libvgpucutensornet: cuTensorNet (cuQuantum), presented as
  # libcutensornet.so.2, on the simulator's cuTENSOR and cuSOLVER as NVIDIA's
  # is on theirs. NVIDIA's tags its symbols libcutensornet.so.0.
  # ---------------------------------------------------------------------------
  vgpu_version_script(cutensornet 0 _cutensornet_map)
  add_library(vgpucutensornet SHARED nvidia/src/cutensornet_api.cpp)
  target_link_libraries(vgpucutensornet PRIVATE vgpucutensor vgpucusolver vgpucudart ${CMAKE_DL_LIBS})
  target_include_directories(vgpucutensornet PRIVATE ${CUDA_ABI_INCLUDE} include)
  set_target_properties(vgpucutensornet PROPERTIES OUTPUT_NAME cutensornet SOVERSION 2 VERSION 2.14)
  target_link_options(vgpucutensornet PRIVATE "-Wl,--version-script=${_cutensornet_map}")
  add_custom_command(TARGET vgpucutensornet POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcutensornet.so.2.14"
            "${CMAKE_BINARY_DIR}/shim/libcutensornet.so.2"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcutensornet.so.2.14"
            "${CMAKE_BINARY_DIR}/shim/libcutensornet.so"
    COMMENT "Creating cuTensorNet shim symlinks (build/shim/libcutensornet.so.2)")

  # ---------------------------------------------------------------------------
  # libvgpucudnn: cuDNN, presented as libcudnn.so.9. Built against the real
  # cuDNN API headers -- hand-writing a vendor struct layout has silently
  # produced garbage twice, so we never do it. The headers are NVIDIA's and are
  # not kept in this tree: CUDNN_HEADER_DIR (environment) names a directory that
  # has them, and otherwise they are fetched into the build directory from the
  # nvidia-cudnn-cu12 wheel on PyPI (scripts/fetch-cudnn-headers.py: about 1 MB,
  # each file checked against scripts/cudnn-headers.sha256). Without network
  # access, or with VGPU_FETCH_CUDNN_HEADERS=OFF, libvgpucudnn is skipped.
  # Real cuDNN exports versioned symbols tagged "libcudnn.so.9"; the version
  # script gives ours the same tag so the loader binds without the
  # "no version information available" warning.
  # ---------------------------------------------------------------------------
  option(VGPU_FETCH_CUDNN_HEADERS "Fetch cuDNN's API headers from PyPI when none are given" ON)
  vgpu_forget_stale_path(CUDNN_INCLUDE cudnn.h)
  find_path(CUDNN_INCLUDE cudnn.h
    PATHS ENV CUDNN_HEADER_DIR "${CMAKE_BINARY_DIR}/cudnn_include"
    NO_DEFAULT_PATH)
  if(NOT CUDNN_INCLUDE AND VGPU_FETCH_CUDNN_HEADERS)
    find_program(VGPU_PYTHON NAMES python3 python)
    if(VGPU_PYTHON)
      execute_process(
        COMMAND "${VGPU_PYTHON}" "${CMAKE_SOURCE_DIR}/scripts/fetch-cudnn-headers.py" "${CMAKE_BINARY_DIR}/cudnn_include"
        RESULT_VARIABLE _cudnn_fetch_rc OUTPUT_VARIABLE _cudnn_fetch_out ERROR_VARIABLE _cudnn_fetch_err)
      if(_cudnn_fetch_rc EQUAL 0)
        message(STATUS "${_cudnn_fetch_out}")
        unset(CUDNN_INCLUDE CACHE)
        find_path(CUDNN_INCLUDE cudnn.h PATHS "${CMAKE_BINARY_DIR}/cudnn_include" NO_DEFAULT_PATH)
      else()
        message(STATUS "cuDNN headers could not be fetched: ${_cudnn_fetch_err}")
      endif()
    endif()
  endif()
  if(CUDNN_INCLUDE)
    message(STATUS "cuDNN headers at ${CUDNN_INCLUDE}: building libvgpucudnn")
    # Every entry point PyTorch binds is implemented, so cuDNN has no
    # generated stubs (nvidia/src/generated/) any more.
    add_library(vgpucudnn SHARED nvidia/src/cudnn_api.cpp nvidia/src/cudnn_backend.cpp nvidia/src/cudnn_rnn.cpp
      nvidia/src/cudnn_common.cpp)
    target_link_libraries(vgpucudnn PRIVATE vgpu vgpucudart)
    target_include_directories(vgpucudnn PRIVATE ${CUDNN_INCLUDE} ${CUDA_ABI_INCLUDE})
    set_target_properties(vgpucudnn PROPERTIES OUTPUT_NAME cudnn SOVERSION 9 VERSION 9.0)
    target_link_options(vgpucudnn PRIVATE
      "-Wl,--version-script=${CMAKE_SOURCE_DIR}/nvidia/src/cudnn.map")
    add_custom_command(TARGET vgpucudnn POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcudnn.so.9.0"
              "${CMAKE_BINARY_DIR}/shim/libcudnn.so.9"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../libcudnn.so.9.0"
              "${CMAKE_BINARY_DIR}/shim/libcudnn.so"
      COMMENT "Creating cuDNN shim symlinks (build/shim/libcudnn.so.9)")
  else()
    message(STATUS "cuDNN headers not found (set CUDNN_HEADER_DIR, or allow VGPU_FETCH_CUDNN_HEADERS): skipping libvgpucudnn")
  endif()

  # ---------------------------------------------------------------------------
  # libvgpunvenc: VirtualGPU's NVENC implementation, presented as
  # libnvidia-encode.so.1. Applications dlopen that bare soname, which searches
  # LD_LIBRARY_PATH first, so the shim directory wins over the real driver
  # library. Needs the Video Codec SDK header, vendored in
  # nvidia/third_party/nvenc_include so the shim builds from this tree alone
  # (a container build sees nothing beside it).
  # ---------------------------------------------------------------------------
  vgpu_forget_stale_path(NVENC_INCLUDE nvEncodeAPI.h)
  find_path(NVENC_INCLUDE nvEncodeAPI.h
    PATHS "${CMAKE_SOURCE_DIR}/nvidia/third_party/nvenc_include"
          "${CMAKE_SOURCE_DIR}/../pantheongpu/kernels/common/nvenc"
          ENV NVENC_HEADER_DIR)
  if(NVENC_INCLUDE)
    message(STATUS "NVENC header at ${NVENC_INCLUDE}: building libvgpunvenc")
    # The H.264 encoder reconstructs its reference picture with the tree's own decoder (h264_decode.cpp);
    # only NvEnc* is exported.
    set(_nvenc_map "${CMAKE_BINARY_DIR}/maps/libnvidia-encode.so.1.map")
    file(WRITE "${_nvenc_map}" "{\n  global: NvEnc*;\n  local: *;\n};\n")
    add_library(vgpunvenc SHARED nvidia/src/nvenc_api.cpp nvidia/src/nvenc_h264_enc.cpp nvidia/src/nvenc_hevc_enc.cpp nvidia/src/h264_decode.cpp)
    target_link_libraries(vgpunvenc PRIVATE vgpu vgpucudart)
    # nvenc_api.cpp includes cuda_runtime.h: with the toolkit outside the
    # compiler's default include path (NVIDIA's repository installs under
    # /usr/local/cuda-X.Y) it is only found through CUDA_ABI_INCLUDE.
    target_include_directories(vgpunvenc PRIVATE ${NVENC_INCLUDE} ${CUDA_ABI_INCLUDE} nvidia/src)
    set_target_properties(vgpunvenc PROPERTIES OUTPUT_NAME nvidia-encode SOVERSION 1)
    target_link_options(vgpunvenc PRIVATE "-Wl,--version-script=${_nvenc_map}")
    add_custom_command(TARGET vgpunvenc POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnvidia-encode.so.1"
              "${CMAKE_BINARY_DIR}/shim/libnvidia-encode.so.1"
      COMMENT "Creating NVENC shim symlink (build/shim/libnvidia-encode.so.1)")
  else()
    message(STATUS "nvEncodeAPI.h not found: skipping libvgpunvenc")
  endif()

  # ---------------------------------------------------------------------------
  # libvgpunvcuvid: NVDEC's API (cuvid*), presented as libnvcuvid.so.1. Motion
  # JPEG is decoded on the host by the nvJPEG library's codec and H.264 by the
  # decoder and video parser in nvidia/src/h264_*.cpp, compiled in here
  # (hidden: only cuvid* is exported); every other codec reports itself
  # unsupported. The Video Codec SDK headers are vendored in
  # nvidia/third_party/nvdec_include.
  # ---------------------------------------------------------------------------
  if(EXISTS "${CMAKE_SOURCE_DIR}/nvidia/third_party/nvdec_include/nvcuvid.h")
    set(_nvcuvid_map "${CMAKE_BINARY_DIR}/maps/libnvcuvid.so.1.map")
    file(WRITE "${_nvcuvid_map}" "{\n  global: cuvid*;\n  local: *;\n};\n")
    add_library(vgpunvcuvid SHARED nvidia/src/nvcuvid_api.cpp nvidia/src/nvjpeg_api.cpp
                nvidia/src/h264_decode.cpp nvidia/src/h264_parser.cpp
                nvidia/src/hevc_decode.cpp nvidia/src/hevc_parser.cpp nvidia/src/hevc_syntax.cpp
                nvidia/src/mpeg2_decode.cpp nvidia/src/mpeg2_parser.cpp nvidia/src/mpeg2_syntax.cpp)
    target_link_libraries(vgpunvcuvid PRIVATE vgpu vgpucudart)
    target_include_directories(vgpunvcuvid PRIVATE ${CUDA_ABI_INCLUDE} nvidia/third_party/nvdec_include)
    set_target_properties(vgpunvcuvid PROPERTIES OUTPUT_NAME nvcuvid SOVERSION 1 VERSION 1.0)
    target_link_options(vgpunvcuvid PRIVATE "-Wl,--version-script=${_nvcuvid_map}")
    add_custom_command(TARGET vgpunvcuvid POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
      COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnvcuvid.so.1.0"
              "${CMAKE_BINARY_DIR}/shim/libnvcuvid.so.1"
      COMMENT "Creating NVDEC shim symlink (build/shim/libnvcuvid.so.1)")
  endif()

  # libvgpunvcomp_cpu: nvCOMP's CPU library (libnvcomp_cpu.so.5), the GDeflate
  # compressor and decompressor that run on the host. It carries its own copy of
  # the GDeflate codec and exports only gdeflate::*.
  set(_nvcomp_cpu_map "${CMAKE_BINARY_DIR}/maps/libnvcomp_cpu.so.5.map")
  file(WRITE "${_nvcomp_cpu_map}"
       "{\n  global:\n    extern \"C++\" { gdeflate::*; };\n  local: *;\n};\n")
  add_library(vgpunvcomp_cpu SHARED nvidia/src/nvcomp_cpu_api.cpp nvidia/src/nvcomp_codecs.cpp nvidia/src/nvcomp_gdeflate.cpp)
  target_include_directories(vgpunvcomp_cpu PRIVATE ${CUDA_ABI_INCLUDE} include nvidia/src)
  set_target_properties(vgpunvcomp_cpu PROPERTIES OUTPUT_NAME nvcomp_cpu SOVERSION 5 VERSION 5.3)
  target_link_options(vgpunvcomp_cpu PRIVATE "-Wl,--version-script=${_nvcomp_cpu_map}")
  add_custom_command(TARGET vgpunvcomp_cpu POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shim"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnvcomp_cpu.so.5.3"
            "${CMAKE_BINARY_DIR}/shim/libnvcomp_cpu.so.5"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "../libnvcomp_cpu.so.5.3"
            "${CMAKE_BINARY_DIR}/shim/libnvcomp_cpu.so"
    COMMENT "Creating nvCOMP CPU shim symlinks (build/shim/libnvcomp_cpu.so.5)")
else()
  message(STATUS "CUDA ABI headers not found: skipping libvgpucudart (core unaffected)")
endif()

# Round 37 part M (patch 0207): the shim libraries that carry no simulator (not linked to `vgpu`) get the environment's reader on its own.
# nvidia/tests/e2e/run_host_gpu_r37_setenv_stub.sh fails on a library in shim/ that still takes getenv from the C library.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  foreach(_t vgpucustatevec vgpucutensor vgpucutensornet vgpucupti vgpunvjitlink vgpunvfatbin vgpunvrtc vgpunvcomp vgpunvcomp_cpu vgpunvshmem vgpucudss vgpucudss1 vgpucufile vgpucusparselt vgpurocprof vgpuhiprtc)
    if(TARGET ${_t})
      target_sources(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core/env_r37.cpp)
      target_include_directories(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_link_options(${_t} PRIVATE "LINKER:--wrap=getenv")
    endif()
  endforeach()
endif()

# CLI
add_executable(vgpu_cli src/cli/main.cpp src/cli/demo.cpp src/cli/smi.cpp src/cli/serve.cpp src/cli/shell.cpp src/cli/shell_rootfs.cpp src/cli/run.cpp src/cli/debug.cpp src/cli/test.cpp src/cli/check.cpp src/cli/ncu.cpp
               src/cli/fault.cpp src/cli/amdsmi.cpp src/cli/regs.cpp src/cli/lspci.cpp
               src/cli/config.cpp src/cli/config_cmd.cpp src/cli/mode.cpp)
target_link_libraries(vgpu_cli PRIVATE vgpu)
# The one place the version is written is project() above; `vgpu --version` and `rocm-smi --version` print it.
target_compile_definitions(vgpu_cli PRIVATE VGPU_VERSION="${PROJECT_VERSION}")
set_target_properties(vgpu_cli PROPERTIES OUTPUT_NAME vgpu)
# Drop-in monitoring commands. On a CPU-only machine nvidia-smi / rocm-smi /
# rocm_agent_enumerator do not exist at all, so VirtualGPU supplies them; they
# render the same telemetry the NVML shim serves.
add_custom_command(TARGET vgpu_cli POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "../vgpu" "${CMAKE_BINARY_DIR}/bin/vgpu"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/nvidia/tools/nvidia-smi" "${CMAKE_BINARY_DIR}/bin/nvidia-smi"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/nvidia/tools/nvcc" "${CMAKE_BINARY_DIR}/bin/nvcc"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/nvidia/tools/vgpu-ptxas" "${CMAKE_BINARY_DIR}/bin/vgpu-ptxas"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/amd/tools/rocm-smi" "${CMAKE_BINARY_DIR}/bin/rocm-smi"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/amd/tools/amd-smi" "${CMAKE_BINARY_DIR}/bin/amd-smi"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/amd/tools/rocm_agent_enumerator" "${CMAKE_BINARY_DIR}/bin/rocm_agent_enumerator"
  COMMENT "Installing drop-in monitoring tools into build/bin")
# `vgpu run --gpu amd/...` is how a HIP program is run, so building the HIP shim
# alone (cmake --build build --target vgpuhip) builds the launcher too (#647).
add_dependencies(vgpuhip vgpu_cli)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
enable_testing()
# VGPU_BUILD_TESTS=OFF leaves every target defined from here on (the tests, their probes and fakes) out of the default target: `cmake --build` then builds
# the libraries, the shims and `vgpu` only (the GitHub action's `build-tests: false`, #774). They are still there to build by name.
option(VGPU_BUILD_TESTS "Build the repository's own tests and test programs with the default target" ON)
get_directory_property(_vgpu_targets_before_tests BUILDSYSTEM_TARGETS)
# vgpu_unit_test(NAME [SOURCE]): tests/unit/<name>.cpp, or a source of its own
# for a vendor's tests (amd/tests/unit, nvidia/tests/unit).
function(vgpu_unit_test name)
  set(_src tests/unit/${name}.cpp)
  if(ARGC GREATER 1)
    set(_src ${ARGV1})
  endif()
  add_executable(${name} ${_src})
  target_link_libraries(${name} PRIVATE vgpu)
  target_include_directories(${name} PRIVATE tests/framework)
  if(NOT VGPU_UNIT_TEST_NO_ADD_TEST)   # (a sharded test registers its shards itself: vgpu_shard_tests)
    add_test(NAME ${name} COMMAND ${name})
  endif()
endfunction()

# Long tests are split so that ctest -j can run the parts side by side (docs/ci/ci.md, "Shards and the compile cache"). The test picks its part from the
# environment variable ENV_VAR, whose value is one of SPECS; the part named by no value is the whole test.
#   vgpu_shard_tests(<base> ENV_VAR <var> LIST_ENV <var> SPECS <spec>... COMMAND <cmd>... [ENVIRONMENT <v=x>...] [PROPERTIES <p v>...])
# registers <base>_shard_<spec> for each spec ("/" in a spec reads "of": test_x_shard_3of8; the properties and the environment of the whole test, plus ENV_VAR=<spec>), and
# <base>_shards_partition, which lists what each shard would run (LIST_ENV=1 makes the command list its items and run nothing) and fails unless
# the lists together are the whole test's list, every item once (tests/lint/check_shard_partition.sh). With -DVGPU_TEST_SHARDS=OFF the whole test is
# registered under its old name <base> instead, as before the split.
option(VGPU_TEST_SHARDS "Register the long tests as parallel shards (OFF: each as one test under its old name)" ON)
function(vgpu_shard_tests base)
  cmake_parse_arguments(S "" "ENV_VAR;LIST_ENV" "SPECS;COMMAND;ENVIRONMENT;PROPERTIES" ${ARGN})
  if(NOT VGPU_TEST_SHARDS)
    add_test(NAME ${base} COMMAND ${S_COMMAND})
    if(S_PROPERTIES)
      set_tests_properties(${base} PROPERTIES ${S_PROPERTIES})
    endif()
    if(S_ENVIRONMENT)
      set_property(TEST ${base} APPEND PROPERTY ENVIRONMENT ${S_ENVIRONMENT})
    endif()
    return()
  endif()
  foreach(_spec ${S_SPECS})
    string(REPLACE "/" "of" _suffix "${_spec}")
    set(_name ${base}_shard_${_suffix})
    add_test(NAME ${_name} COMMAND ${S_COMMAND})
    if(S_PROPERTIES)
      set_tests_properties(${_name} PROPERTIES ${S_PROPERTIES})
    endif()
    set_property(TEST ${_name} APPEND PROPERTY ENVIRONMENT ${S_ENVIRONMENT} "${S_ENV_VAR}=${_spec}")
  endforeach()
  set(_list_env ${S_ENVIRONMENT} "${S_LIST_ENV}=1")
  # CMake swaps a target name for its file only when it is the command itself; here it is an argument of the script, so spell the path out.
  set(_partition_command ${S_COMMAND})
  list(GET _partition_command 0 _partition_exe)
  if(TARGET ${_partition_exe})
    list(REMOVE_AT _partition_command 0)
    list(PREPEND _partition_command "$<TARGET_FILE:${_partition_exe}>")
  endif()
  add_test(NAME ${base}_shards_partition
           COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_shard_partition.sh ${S_ENV_VAR} ${S_SPECS} -- ${_partition_command})
  set_tests_properties(${base}_shards_partition PROPERTIES ENVIRONMENT "${_list_env}" TIMEOUT 600)
endfunction()

vgpu_unit_test(test_yamlish)
vgpu_unit_test(test_check_compare)
vgpu_unit_test(test_host_gpu_logic)
# The turbo refusal census (tools/turbo-census, docs/perf-design/data/turbo-census/README.md): which image turbo gives the card and why a kernel stays in the simulator, over built
# binaries, CPU only. The unit test holds its walk to turbo's own classifier on hand-made modules.
vgpu_unit_test(test_turbo_census)
target_include_directories(test_turbo_census PRIVATE tools/turbo-census)
add_executable(turbo_census tools/turbo-census/turbo_census.cpp nvidia/src/fatbin.cpp nvidia/src/fatbin_sass.cpp)
target_link_libraries(turbo_census PRIVATE vgpu ${CMAKE_DL_LIBS})
target_include_directories(turbo_census PRIVATE tools/turbo-census nvidia/src)
vgpu_unit_test(test_host_gpu_ref)
# The square root idiom of host-GPU exact mode (include/vgpu/host_gpu_idiom.hpp), on real nvcc SASS (tests/unit/host_gpu_idiom_sass.inc): no card.
vgpu_unit_test(test_host_gpu_idiom)
# Turbo host-GPU mode's compare by tolerance (include/vgpu/host_gpu_tol.hpp): header-only, no card.
vgpu_unit_test(test_host_gpu_tol)
# PantheonSim Enterprise hook (enterprise turbo/): host-GPU offload only under `vgpu-enterprise --mode turbo`.
vgpu_unit_test(test_enterprise_turbo_gate)
# Turbo host-GPU mode on a machine with several cards (include/vgpu/host_gpu_cards.hpp): which card a simulated device uses, no card needed.
vgpu_unit_test(test_host_gpu_cards)
vgpu_unit_test(test_card_gate)
vgpu_unit_test(test_host_gpu_track)
# Turbo host-GPU mode's program history (include/vgpu/host_gpu_history.hpp): header-only, no card.
vgpu_unit_test(test_host_gpu_history)
target_include_directories(test_check_compare PRIVATE src/cli)
vgpu_unit_test(test_profile)
# What every shim call does around its body: ApiCall's reports, depth and argument hand-over, the inline flags.
vgpu_unit_test(test_profiling_api)
# The settings file: its parser and key table (src/cli/config.cpp) need nothing from the simulator.
vgpu_unit_test(test_config)
target_sources(test_config PRIVATE src/cli/config.cpp)
target_include_directories(test_config PRIVATE src/cli)
vgpu_unit_test(test_driver_version)
vgpu_unit_test(test_memory)
vgpu_unit_test(test_ptx)
target_compile_definitions(test_ptx PRIVATE VGPU_KERNEL_DIR="${CMAKE_SOURCE_DIR}/tests/kernels")
vgpu_unit_test(test_exec)
target_compile_definitions(test_exec PRIVATE VGPU_KERNEL_DIR="${CMAKE_SOURCE_DIR}/tests/kernels")
vgpu_unit_test(test_runtime)
vgpu_unit_test(test_exec2)
vgpu_unit_test(test_exec3)
vgpu_unit_test(test_ptx_bitwise_not)
vgpu_unit_test(test_ptx_issue_batch_2026_11_06)
# PTX forms JIT compilers emit: negated predicate sources, .reg .func parameters, var[imm] addresses, ldu.
vgpu_unit_test(test_ptx_forms)
# A kernel that calls through a function pointer is charged for the functions whose address is taken, not for every module .shared (#791).
vgpu_unit_test(test_ptx_indirect_shared)
# 16-bit signed integer forms on registers with zero upper bits (abs.s16 and its siblings).
vgpu_unit_test(test_ptx_int16)
# Mixed-precision add/sub/fma.f32.{f16,bf16} (PTX ISA 8.6, sm_100+; Triton's fma.rn.f32.bf16): every form against a correctly rounded reference.
vgpu_unit_test(test_ptx_mixed_f32)
# The approximate math instructions as ptxas expands them (sin/cos scaling, ex2 and lg2 without .ftz, the double-precision
# rcp/rsqrt forms): a kernel's PTX gives the bits its SASS gives.
vgpu_unit_test(test_ptx_approx_forms)
# The approximate-math instructions (MUFU) as an RTX 3060 computes them: the model on the card's vectors and hashes, the SASS
# executor on the card probe's own kernel, the PTX interpreter on every approximate form, and VGPU_MUFU_EXACT=0.
vgpu_unit_test(test_mufu_model)
target_compile_definitions(test_mufu_model PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_unit_test(test_mufu_sfu_sim)   # no framework: the A100 rows of SFU-Sim (arXiv:2611.13879) and the paper's special-value rules
target_compile_definitions(test_mufu_sfu_sim PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# Hopper (sm_90a): the warpgroup MMA, against the ISA's own layout examples.
vgpu_unit_test(test_hopper)
# PTX ISA 9.5: sin/cos .2pi refusals, trace.mark, .metadata_section, fabric waits, the allocation class, locality registers.
vgpu_unit_test(test_ptx_isa95)
# Blackwell (sm_100a): Tensor Memory and tcgen05, against the ISA's figures.
vgpu_unit_test(test_blackwell)
# Rubin (sm_107a): the forms of PTX ISA 9.4, from the documentation alone.
vgpu_unit_test(test_rubin)
# The interpreter's fast paths, bit for bit against its general path.
vgpu_unit_test(test_fastpath)
# cvt among f16, bf16, tf32 and the narrow floats, held to the formats' definitions (spec-checked, not card-verified: docs/accuracy/accuracy-coverage.md).
vgpu_unit_test(test_cvt_spec)
# Loads and stores of a run of lanes (load_run / store_run, consecutive shared words), bit for bit against the lane loop.
vgpu_unit_test(test_ptx_mem_runs)
# The batches of a diverged warp's instructions (one path at a time, while it is the one select_path would pick), against one at a time.
vgpu_unit_test(test_ptx_paths)
# Loops with two entries: each lane's values, and a whole warp again after them.
vgpu_unit_test(test_ptx_irreducible)
# The PTX interpreter's pool of block states and the launch's one pass over the environment: a block starts from nothing after any other.
vgpu_unit_test(test_ptx_block_reuse)
# The host threads that run a grid's blocks, kept between launches: reuse,
# nesting, several callers, fork; and the same kernels at 1, 2 and N threads.
vgpu_unit_test(test_worker_pool)
# VGPU_HOST_STATS: the host-kernel counters line for a run that is slower on one kernel than another (#551).
vgpu_unit_test(test_host_stats)
# VGPU_LEAK_CHECK: the exit line is clean when everything came back and names each resource that did not (device bytes and allocations, pinned blocks, descriptors, threads).
vgpu_unit_test(test_leak_check)
# Device memory is madvised for huge pages, and making a device fixes glibc's heap thresholds (#551).
vgpu_unit_test(test_host_heap)
vgpu_unit_test(test_sched)
vgpu_unit_test(test_weak_memory)
# The SASS executor's atomics (vgpu/exec/sass_atomics.hpp), and its lane-state helpers and shuffle shapes (vgpu/exec/sass_lanes.hpp,
# src/sass/tier.hpp), against the lane-by-lane code they replaced.
vgpu_unit_test(test_sass_atomics)
# A warp's atomics on device memory without a lock (sassatom::global_lockfree over MemoryManager::rmw_batch): against the lane-by-lane rule,
# declines, and from several threads (every old value handed out once; commutative operations leave the serial result).
vgpu_unit_test(test_sass_lockfree)
vgpu_unit_test(test_sass_lanes)
target_include_directories(test_sass_lanes PRIVATE src)
# The address-row questions of the tier's global and shared memory handlers (vgpu/exec/sass_mem_rows.hpp), against the address array they replaced.
vgpu_unit_test(test_sass_mem_rows)
add_test(NAME test_sass_mem_rows_simd_base COMMAND test_sass_mem_rows)
set_tests_properties(test_sass_mem_rows_simd_base PROPERTIES ENVIRONMENT "VGPU_SIMD=base")
# The SASS executor's memory-access counting, against the straightforward version it replaced
# (vgpu/exec/mem_counters.hpp, which both engines count with).
vgpu_unit_test(test_sass_access_count)
# The memory manager's per-thread lookup cache, against its general path.
vgpu_unit_test(test_memfast)
# Fixed-size copies on the memory paths (memory manager runs, SASS tier stores, PTX stores, the AMD tier's v_cndmask) are not calls to glibc's fortified __memcpy_chk.
# The test defines __memcpy_chk to count them, which a sanitizer runtime would meet with its own interceptors: not built under one.
if(NOT CMAKE_CXX_FLAGS MATCHES "fsanitize")
  vgpu_unit_test(test_memcpy_chk)
  target_compile_definitions(test_memcpy_chk PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
endif()
# The allocation table's bookkeeping (alloc, free, quarantine, recycled chunks, the lock and its epoch) against a model
# and against the digest of the implementation before the speed work.
vgpu_unit_test(test_memalloc)
# The one-lookup read-modify-write and multi-field read, against the load_scalar / store_scalar calls they replace.
vgpu_unit_test(test_memrmw)
# The sp8 hot paths (load_fields in one chunk, the batch address scan, the host-map span test) at their boundaries.
vgpu_unit_test(test_memhot_sp8)
# A warp's gather load (load_batch's fused tests and two-pass loads) against load_scalar, over every kind of chunk and every way to decline.
vgpu_unit_test(test_gather_sp10)
# A warp's 16-byte loads (load_batch16, the LDG.E.128 path of the SASS tier) against the two 8-byte loads per lane they replace, over every kind of chunk and every decline.
vgpu_unit_test(test_load_batch16)
# A warp's load of one address (load_broadcast) and store on a stride (store_strided) against load_scalar / store_scalar, over every kind of chunk, the edges of chunks and of the allocation, and every decline.
vgpu_unit_test(test_warp_stride_access)
# A warp's load on a stride (MemoryManager::load_strided) against load_scalar and load_batch, and a SASS and a PTX kernel that load on one against
# the same kernels lane by lane (VGPU_FASTPATH=0): bytes, counters, and the error of a warp that runs off its allocation.
vgpu_unit_test(test_warp_stride_load)
# A device-to-device copy made chunk to chunk (MemoryManager::copy_to) against the read-into-a-buffer-then-write pair it replaces: bytes, chunk state, declines.
vgpu_unit_test(test_memcopy_direct)
# The warp's local memory, interleaved by words, against the per-lane layout it replaced.
vgpu_unit_test(test_locallayout)
# The lock-free read-modify-write (atomic_rmw) against load_scalar / the operation / store_scalar, and from threads.
vgpu_unit_test(test_memrmw_lockfree)
# The closed forms of the sector and bank-pass counters, against the definition of what they count.
vgpu_unit_test(test_memcount_forms)
# (the same on the baseline SIMD level: the AVX2 sector window is then absent and the scalar forms count alone)
add_test(NAME test_memcount_forms_simd_base COMMAND test_memcount_forms)
set_tests_properties(test_memcount_forms_simd_base PROPERTIES ENVIRONMENT "VGPU_SIMD=base" TIMEOUT 1500)
# The table of bank passes by warp shape (sass_bank_passes_memo), against the definition of the passes.
vgpu_unit_test(test_bank_memo)
# The bitmap counting of the passes of 1 to 4 byte accesses (detail::bank_passes_bitmap), against the definition of the passes.
vgpu_unit_test(test_bank_bitmap)
# The kernels that count a warp's bank passes when the closed forms and the table of shapes do not (the AVX2 window of 128 words, the four-word rows of a bank, and
# sass_bank_passes_widened / sass_bank_passes_offsets over them), against the definition of the passes; and the same without the AVX2 kernel.
vgpu_unit_test(test_bank_kernels)
add_test(NAME test_bank_kernels_simd_base COMMAND test_bank_kernels)
set_tests_properties(test_bank_kernels_simd_base PROPERTIES ENVIRONMENT "VGPU_SIMD=base" TIMEOUT 1500)
set_tests_properties(test_bank_kernels PROPERTIES TIMEOUT 1500)
# The AVX2 count of a warp's sectors when its lanes' sectors rise (simd::sector_up_kernel), against the definition of the sectors, and the same without AVX2.
vgpu_unit_test(test_sector_kernels)
add_test(NAME test_sector_kernels_simd_base COMMAND test_sector_kernels)
set_tests_properties(test_sector_kernels_simd_base PROPERTIES ENVIRONMENT "VGPU_SIMD=base" TIMEOUT 1500)
set_tests_properties(test_sector_kernels PROPERTIES TIMEOUT 1500)
# The single-lookup atomic read-modify-write and the one-lookup texel read, against the per-access code they replace.
vgpu_unit_test(test_atom_rmw)
# Module::code_at (a binary search over the code sections) against the scan it replaced.
vgpu_unit_test(test_sass_code_at)
# The SASS executor's block, kept between blocks and launches and set up again each time (Runner::init_block).
vgpu_unit_test(test_sass_block_reuse)
# BAR with its barrier or thread count in a register (opcodes 0x31d, 0x51d, 0x91d; #758).
vgpu_unit_test(test_sass_bar_regs)
# VGPU_EXACT_THREADS: a launch in order (VGPU_THREADS=1) on several host threads, kept only when a shadow of device memory proves it the
# same (docs/exact-threads.md): same bits and counters as the run in order for independent, conflicting, faulting and SM-reading kernels; every
# MemoryManager method noted by the shadow; a stopped trial undone to the byte.
vgpu_unit_test(test_exact_threads)
vgpu_unit_test(test_ptx_exact)   # VGPU_PTX_EXACT: racing PTX blocks give the one-thread bits at any thread count
add_test(NAME test_ptx_exact_pages0 COMMAND test_ptx_exact)
set_tests_properties(test_ptx_exact_pages0 PROPERTIES ENVIRONMENT "VGPU_EXACT_PAGES=0")
# The same with the interpreter's fast path alone (VGPU_TIER=0) and with every fast path off: the accesses then go by other methods of the memory manager.
add_test(NAME test_exact_threads_tier0 COMMAND test_exact_threads)
set_tests_properties(test_exact_threads_tier0 PROPERTIES ENVIRONMENT "VGPU_TIER=0")
add_test(NAME test_exact_threads_fastpath0 COMMAND test_exact_threads)
set_tests_properties(test_exact_threads_fastpath0 PROPERTIES ENVIRONMENT "VGPU_FASTPATH=0")
# ... and with every page noted by word from its first touch (VGPU_EXACT_PAGES=0: the note of round sp47, which the note by page must agree with).
add_test(NAME test_exact_threads_pages0 COMMAND test_exact_threads)
set_tests_properties(test_exact_threads_pages0 PROPERTIES ENVIRONMENT "VGPU_EXACT_PAGES=0")
vgpu_unit_test(test_sass_alu_runs)
# The same kernels with the interpreter's fast path alone (no tier) and with the baseline SIMD kernels.
add_test(NAME test_sass_alu_runs_tier0 COMMAND test_sass_alu_runs)
set_tests_properties(test_sass_alu_runs_tier0 PROPERTIES ENVIRONMENT "VGPU_TIER=0")
add_test(NAME test_sass_alu_runs_simd_base COMMAND test_sass_alu_runs)
set_tests_properties(test_sass_alu_runs_simd_base PROPERTIES ENVIRONMENT "VGPU_SIMD=base")
# The store gate: every warp of a block loads before the first store lands, in the tier's run loop and in the interpreter's.
vgpu_unit_test(test_sass_store_gate)
add_test(NAME test_sass_store_gate_tier0 COMMAND test_sass_store_gate)
set_tests_properties(test_sass_store_gate_tier0 PROPERTIES ENVIRONMENT "VGPU_TIER=0")
# ELECT in the two spellings of ptxas (the predicate form of nvcc 12.8 and 13.0, the register-mask form of nvcc 12.4): one leader a warp, whichever toolchain built the kernel.
vgpu_unit_test(test_sass_elect_forms)
add_test(NAME test_sass_elect_forms_tier0 COMMAND test_sass_elect_forms)
set_tests_properties(test_sass_elect_forms_tier0 PROPERTIES ENVIRONMENT "VGPU_TIER=0")
# The run loop going on past S2R, ULDC, UMOV, USEL, PLOP3 and SEL where the chain would have started the next call there: same words, counters and clocks as the interpreter.
vgpu_unit_test(test_sass_chain_cont)
target_include_directories(test_sass_chain_cont PRIVATE src)   # (src/sass/jit.hpp: the statistics the linking check reads)
# What the run loop counts and when it stops, op by op, against the interpreter's: the lanes a guard leaves and their count, the group's count between
# calls of the chain, a lane's exit or an op's fault in the middle of a run, and the step budget ended at every offset.
vgpu_unit_test(test_sass_dispatch_counts)
add_test(NAME test_sass_dispatch_counts_tier0 COMMAND test_sass_dispatch_counts)
set_tests_properties(test_sass_dispatch_counts_tier0 PROPERTIES ENVIRONMENT "VGPU_TIER=0")
add_test(NAME test_sass_dispatch_counts_simd_base COMMAND test_sass_dispatch_counts)
set_tests_properties(test_sass_dispatch_counts_simd_base PROPERTIES ENVIRONMENT "VGPU_SIMD=base")
# The same three tests with tier 2 (the JIT) forced on at once (every region compiled, synchronously; a private cache): what the generated code does where the run loop goes on past
# a branch or a cont op, the store gate and the clocks must be what the tier does. (No compiler on PATH: the JIT stays off and they are the tier's own run again.)
foreach(_t test_sass_chain_cont test_sass_store_gate test_sass_alu_runs test_sass_dispatch_counts)
  add_test(NAME ${_t}_jit COMMAND ${_t})
  set_tests_properties(${_t}_jit PROPERTIES ENVIRONMENT
    "VGPU_JIT=1;VGPU_JIT_THRESHOLD=1;VGPU_JIT_SYNC=1;VGPU_JIT_HOT_PERMILLE=0;VGPU_JIT_MIN_REGION=2;VGPU_JIT_MAX_OPS=100000000;VGPU_QUIET=1;VGPU_JIT_CACHE=${CMAKE_BINARY_DIR}/jit-cache-${_t}")
endforeach()
# The wait on the plain loop (round sp57): a threshold that is far and a short profile, so that the sections of these kernels are hooked, wait on the plain
# loop, are hooked again and compiled, all inside one kernel; test_sass_chain_cont checks that sections did wait and came back (VGPU_JIT_EXPECT_WAIT).
add_test(NAME test_sass_chain_cont_jit_wait COMMAND test_sass_chain_cont)
set_tests_properties(test_sass_chain_cont_jit_wait PROPERTIES ENVIRONMENT
  "VGPU_JIT=1;VGPU_JIT_EXPECT_WAIT=1;VGPU_JIT_THRESHOLD=20000;VGPU_JIT_LOOKUP_AFTER=256;VGPU_JIT_PROFILE=2000;VGPU_JIT_SYNC=1;VGPU_JIT_HOT_PERMILLE=0;VGPU_JIT_MIN_REGION=2;VGPU_JIT_MAX_OPS=100000000;VGPU_QUIET=1;VGPU_JIT_CACHE=${CMAKE_BINARY_DIR}/jit-cache-wait-test_sass_chain_cont")
# The wait before the lookup (round sp63): the share rule on (a sample of 1,000 instructions, a bar of 1 %; one call of the hook loop runs up to 14,000 of
# these kernels' instructions, so the lookup is far enough past the sample to leave a wait), so that a kept section waits on the plain loop for its lookup and
# then for its threshold, and is compiled after both; test_sass_chain_cont checks the words, the counters and that both waits happened
# (VGPU_JIT_EXPECT_PREWAIT).
add_test(NAME test_sass_chain_cont_jit_prewait COMMAND test_sass_chain_cont)
set_tests_properties(test_sass_chain_cont_jit_prewait PROPERTIES ENVIRONMENT
  "VGPU_JIT=1;VGPU_JIT_EXPECT_PREWAIT=1;VGPU_JIT_THRESHOLD=100000;VGPU_JIT_LOOKUP_AFTER=40000;VGPU_JIT_SAMPLE=1000;VGPU_JIT_MIN_SHARE=1;VGPU_JIT_PROFILE=5000;VGPU_JIT_SYNC=1;VGPU_JIT_MIN_REGION=2;VGPU_JIT_MAX_OPS=100000000;VGPU_QUIET=1;VGPU_JIT_CACHE=${CMAKE_BINARY_DIR}/jit-cache-prewait-test_sass_chain_cont")
# And with linking (VGPU_JIT_LINK=1, round sp52: the generated code goes on past a branch or cont op in a diverged warp while the chain would pick its group again):
# test_sass_chain_cont's kernels diverge, loop apart and meet; the same words, counters and clocks as the interpreter, and the linking must have happened.
# (VGPU_JIT_LINK_RULE=0: every section linked. The loop rule of round sp53 leaves a section with a loop and no BSSY, BSYNC, CALL or RET unlinked, and several of
# these hand-written kernels are such sections; test_sass_chain_cont_jit_link_rule below runs with the rule and checks what it declines and what it leaves linked.)
foreach(_t test_sass_chain_cont test_sass_store_gate test_sass_alu_runs test_sass_dispatch_counts)
  add_test(NAME ${_t}_jit_link COMMAND ${_t})
  set_tests_properties(${_t}_jit_link PROPERTIES ENVIRONMENT
    "VGPU_JIT=1;VGPU_JIT_LINK=1;VGPU_JIT_LINK_RULE=0;VGPU_JIT_STATS=1;VGPU_JIT_STATS_FILE=/dev/null;VGPU_JIT_THRESHOLD=1;VGPU_JIT_SYNC=1;VGPU_JIT_HOT_PERMILLE=0;VGPU_JIT_MIN_REGION=2;VGPU_JIT_MAX_OPS=100000000;VGPU_QUIET=1;VGPU_JIT_CACHE=${CMAKE_BINARY_DIR}/jit-cache-link-${_t}")
endforeach()
add_test(NAME test_sass_chain_cont_jit_link_rule COMMAND test_sass_chain_cont)
set_tests_properties(test_sass_chain_cont_jit_link_rule PROPERTIES ENVIRONMENT
  "VGPU_JIT=1;VGPU_JIT_LINK=1;VGPU_JIT_STATS=1;VGPU_JIT_STATS_FILE=/dev/null;VGPU_JIT_THRESHOLD=1;VGPU_JIT_SYNC=1;VGPU_JIT_HOT_PERMILLE=0;VGPU_JIT_MIN_REGION=2;VGPU_JIT_MAX_OPS=100000000;VGPU_QUIET=1;VGPU_JIT_CACHE=${CMAKE_BINARY_DIR}/jit-cache-link-rule-test_sass_chain_cont")
vgpu_unit_test(test_sass_s2r_fill)
# LDGSTS (cp.async): the tier's own handler against the rule and the interpreter, registers, shared memory and counters.
vgpu_unit_test(test_sass_ldgsts)
# LD and ST of generic addresses: the tier's window rule against the interpreter and the rule written out.
vgpu_unit_test(test_sass_generic_mem)
add_test(NAME test_sass_generic_mem_simd_base COMMAND test_sass_generic_mem)
set_tests_properties(test_sass_generic_mem_simd_base PROPERTIES ENVIRONMENT "VGPU_SIMD=base")
# CALL.REL, RET, WARPSYNC and FCHK run by the tier's own code, and a whole warp's shared-memory offsets, against the interpreter's: registers and counters.
vgpu_unit_test(test_sass_dispatch)
target_include_directories(test_sass_dispatch PRIVATE src)
vgpu_unit_test(test_launch_env)
# Blocks that wait on one another, on fewer host cores than threads: a waiting thread gives its turn up (the CI flake of lockstep.gfx942).
vgpu_unit_test(test_lockstep_yield)
# How many host threads a lockstep grid takes: a small one of waits on loads spreads, one that takes locks stays on one thread.
vgpu_unit_test(test_lockstep_shape)
# The same on the PTX engine: a small grid of load polls uses the host threads, one that takes a lock (or has a lock loop among its loops) keeps one.
vgpu_unit_test(test_ptx_lockstep_threads)
# The fingerprint of a block's registers (eight chains for long inputs): any one-byte change changes it, at every length.
vgpu_unit_test(test_lockstep_fold)
# When a lockstep launch first looks at its blocks (after what the last look cost, per resident block), and that a block standing still is found out.
vgpu_unit_test(test_lockstep_look)
vgpu_unit_test(test_sass_lea)
# ULDC c[bank][URa + offset]: the offset is signed and the address wraps in the 64 KiB bank (pantheonsim #499).
vgpu_unit_test(test_sass_uldc_indexed)
# A lane group switched away from on a backward branch keeps its uniform registers; the PTX of the same kernel agrees (pantheonsim #642).
vgpu_unit_test(test_sass_uniform_switch)
# Kernels launched while the host has floating-point traps enabled (#605): no SIGFPE, the host environment as it was.
vgpu_unit_test(test_launch_fp_traps)
# Kernels launched while the host has flush-to-zero on (nvc -fast, -ffast-math): subnormal doubles are numbers (#672).
vgpu_unit_test(test_launch_fp_flush)
# The SIMD lane kernels, bit for bit against scalar code at every level the CPU has.
vgpu_unit_test(test_simd)
# An RTX 3060's tensor-core sum (include/vgpu/exec/tc_ampere.hpp): card-measured vectors, an independent form, special values.
vgpu_unit_test(test_tc_ampere)
# Mikaitis's monotonicity result for the block adder (arXiv 2304.01407): a decrease exists for every block width and grid, and none at a fixed alignment.
vgpu_unit_test(test_tc_monotonicity)
# Hawkeye's published tensor-core test vectors (arXiv 2603.20421, MLSys 2026): Ampere's two-stage and Hopper's single-stage sum, truncation, floors, overflow.
vgpu_unit_test(test_tc_hawkeye)
# The vector kernels of that sum against its scalar form, bit for bit, over random and adversarial operands (on the tiles the dispatcher gives them).
vgpu_unit_test(test_tc_ampere_fast)
# The Hopper rule's vector kernels (chunks of 16, cut at 2^(top - 26)) and the tiles of the host product for cuBLAS's FP16/BF16 GemmEx (gemm_tensor_sum.hpp)
# against the scalar form of the rule, bit for bit: the kernels that made cc 9.0 and 12.0 GemmEx fast again (nvidia/docs/cublas.md).
vgpu_unit_test(test_tc_hopper_fast)
target_include_directories(test_tc_hopper_fast PRIVATE nvidia/src)
# The e4m3 / e5m2 tensor-core sums (include/vgpu/exec/tc_fp8.hpp): recorded Ada vectors, an independent form, special values, what each profile names.
vgpu_unit_test(test_tc_fp8)
# The plain e4m3 / e5m2 mma.sync sum of sm_120 (tc_fp8.hpp, Fp8Sum::Sm120): the 20,000 vectors recorded on an RTX PRO 6000 Blackwell Server Edition (read with gzip -dc),
# the neighbouring rules that miss them, and which profiles carry the rule.
vgpu_unit_test(test_tc_fp8_sm120)
target_compile_definitions(test_tc_fp8_sm120 PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The e4m3 / e5m2 sum of wgmma on a Hopper device (kHopperWgmmaFp8Rule): the 10,000 vectors recorded on our own H100 80GB HBM3 on 2026-12-15 (read with gzip -dc)
# and the neighbouring rules that miss them.
vgpu_unit_test(test_tc_fp8_h100_card)
target_compile_definitions(test_tc_fp8_h100_card PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# IMMA.16816 / 16832 (8-bit operands) straight from the registers (include/vgpu/exec/imma_frag.hpp) against the definition, every sign combination.
vgpu_unit_test(test_imma_frag)
# LDSM's data movement (include/vgpu/exec/ldsm.hpp) against the element-at-a-time form it replaced, rows anywhere in the array and at a page's end.
vgpu_unit_test(test_ldsm_move)
# The PTX engine's SIMD route for mma.sync against its general path (VGPU_FASTPATH=0), bit for bit.
vgpu_unit_test(test_mma_fast)
# The tile-product kernels and the wgmma/mma operand code against the scalar loops they replace, bit for bit.
vgpu_unit_test(test_tile_mma)
# The PTX engine's SIMD wgmma route against its general form (VGPU_FASTPATH=0), bit for bit.
vgpu_unit_test(test_wgmma_fast)
# The e4m3 / e5m2 sum of wgmma on a Hopper device (tc_fp8.hpp, kHopperWgmmaFp8Rule): recorded H100 and H200 vectors through the rule and through a
# real wgmma (both PTX routes), the sequential sum for VGPU_TC_EXACT=0, and what each profile names.
vgpu_unit_test(test_wgmma_fp8)
# The sums of mma.m8n8k4 (Volta's rule, recorded V100 vectors), wgmma (f16, bf16, tf32: recorded H100 vectors, MMA-Sim's claim) and tcgen05.mma, what each profile names.
vgpu_unit_test(test_tc_forms)
target_compile_definitions(test_tc_forms PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# cuBLAS's split-K table, the slices' sums and the epilogue forms (nvidia/src/cublas_splitk.hpp, gemm_tensor_sum.hpp), and which profile carries which table.
vgpu_unit_test(test_cublas_splitk)
target_include_directories(test_cublas_splitk PRIVATE nvidia/src)
# The calls recorded on cards (nvidia/src/cublas_recorded.hpp): the tables and trees are well formed, each order's arithmetic, and which profile carries which table.
vgpu_unit_test(test_cublas_recorded)
target_compile_definitions(test_cublas_recorded PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_include_directories(test_cublas_recorded PRIVATE nvidia/src)
# The L4 and L40S split-K tables product by product against the 5,604-product surveys of the two cards, the profiles that name them, and tex.grad's recorded hashes.
vgpu_unit_test(test_sm89_card_data)
target_include_directories(test_sm89_card_data PRIVATE nvidia/src)
target_compile_definitions(test_sm89_card_data PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# tcgen05.mma reading its operands whole from shared memory against the element reads, bit for bit.
vgpu_unit_test(test_tcgen05_fast)
# tcgen05.mma through the tile kernels for the forms the whole-operand route leaves to the row loop (f16 D, layouts F, B, G, A in Tensor Memory, sparse A,
# block scaling), against the row loop (VGPU_FASTPATH=0), bit for bit.
vgpu_unit_test(test_tcgen05_tiles)
# wmma.mma on the shapes and types the 16x16x16 f16/bf16 tile does not take, through the tile kernels, against the general form (VGPU_FASTPATH=0), bit for bit.
vgpu_unit_test(test_wmma_generic_fast)
# The routes that run the tile kernels, again with the AVX-512 table selected (VGPU_SIMD=avx512; a host without it runs them at AVX2): the engines'
# results against their general forms must not move a bit with the level.
# The AVX-512 table is the default on a host that has it, so the 256-bit tile kernels are pinned with VGPU_SIMD=avx2 in a third run (a host without
# AVX-512 runs the default as AVX2 and these as the same code).
foreach(_t test_mma_fast test_mma_tiles test_wgmma_fast test_tcgen05_tiles test_wmma_generic_fast test_tile_mma test_tc_ampere_fast test_tc_hopper_fast)
  add_test(NAME ${_t}_simd_avx512 COMMAND ${_t})
  set_tests_properties(${_t}_simd_avx512 PROPERTIES ENVIRONMENT "VGPU_SIMD=avx512")
  add_test(NAME ${_t}_simd_avx2 COMMAND ${_t})
  set_tests_properties(${_t}_simd_avx2 PROPERTIES ENVIRONMENT "VGPU_SIMD=avx2")
endforeach()
# Which table each setting of VGPU_SIMD gives on this host (the default is the AVX-512 one where the CPU has it).
vgpu_unit_test(test_simd_dispatch)
foreach(_lvl avx2 avx512 base off)
  add_test(NAME test_simd_dispatch_simd_${_lvl} COMMAND test_simd_dispatch)
  set_tests_properties(test_simd_dispatch_simd_${_lvl} PROPERTIES ENVIRONMENT "VGPU_SIMD=${_lvl}")
endforeach()
# An empty VGPU_SIMD is no setting at all: the default table.
add_test(NAME test_simd_dispatch_simd_empty COMMAND test_simd_dispatch)
set_tests_properties(test_simd_dispatch_simd_empty PROPERTIES ENVIRONMENT "VGPU_SIMD=")
# CPU turbo (turbo/, docs/turbo-cpu.md): one executable per tests/unit/test_turbo_*.cpp (the census test above is not one of them), each building its own
# make_turbo table, and tools/turbo-error, which runs every case of tools/turbo-error/cases_*.cpp at every level this CPU has.
file(GLOB _turbo_cpu_tests CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit/test_turbo_*.cpp")
list(FILTER _turbo_cpu_tests EXCLUDE REGEX "test_turbo_census\\.cpp$")
if(NOT VGPU_TURBO_CC_AVX512BF16)
  list(FILTER _turbo_cpu_tests EXCLUDE REGEX "test_turbo_bf16\\.cpp$")
endif()
foreach(_f ${_turbo_cpu_tests})
  get_filename_component(_n ${_f} NAME_WE)
  vgpu_unit_test(${_n})
  # These tests came from the pantheonsim-turbo repository, which did not build with VGPU_WERROR. Their warnings (most of them GCC's
  # -O3 array-bounds and dangling-pointer reports inside the standard library) are still printed; they stop being errors here until each
  # test is cleaned (issue 849). The simulator's own sources and every other test keep -Werror.
  if(VGPU_WERROR)
    target_compile_options(${_n} PRIVATE -Wno-error)
  endif()
endforeach()
if(TARGET test_turbo_firstfwd_r30)   # patch 0107 (docs/firstfwd-r30.md): VGPU_HOST_GPU_FIRSTFWD unset (the glob's test; on by default from the round 30 fold), =1, and VGPU_HOST_GPU_DEFAULTS=0 (_off)
  add_test(NAME test_turbo_firstfwd_r30_on COMMAND test_turbo_firstfwd_r30)
  set_tests_properties(test_turbo_firstfwd_r30_on PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_FIRSTFWD=1")
  add_test(NAME test_turbo_firstfwd_r30_off COMMAND test_turbo_firstfwd_r30)
  set_tests_properties(test_turbo_firstfwd_r30_off PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_DEFAULTS=0")
  add_test(NAME test_turbo_firstfwd_r30_merc COMMAND test_turbo_firstfwd_r30)   # patch 0163 (docs/cut120-r36.md): Mercury cubins cut too
  set_tests_properties(test_turbo_firstfwd_r30_merc PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_FIRSTFWD_MERC=1")
endif()
if(TARGET test_turbo_frameworks_r36)   # patch 0192 (docs/frameworks-r36.md)
  add_test(NAME test_turbo_frameworks_r36_on COMMAND test_turbo_frameworks_r36)
  set_tests_properties(test_turbo_frameworks_r36_on PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_FRAMEWORKS=1")
endif()
if(TARGET test_turbo_cutver_r36)   # patch 0182 (docs/cutver-r36.md): what the loader and the router are told, by driver version (CUTVER_WANT: the answer for sm_120)
  add_test(NAME test_turbo_cutver_r36_at COMMAND test_turbo_cutver_r36)
  set_tests_properties(test_turbo_cutver_r36_at PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_CUTVER=1;VGPU_HOST_GPU_CUTVER_DRIVER=620.85.02;CUTVER_WANT=1")
  add_test(NAME test_turbo_cutver_r36_above COMMAND test_turbo_cutver_r36)
  set_tests_properties(test_turbo_cutver_r36_above PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_CUTVER=1;VGPU_HOST_GPU_CUTVER_DRIVER=620.85.03;CUTVER_WANT=0")
  add_test(NAME test_turbo_cutver_r36_unknown COMMAND test_turbo_cutver_r36)
  set_tests_properties(test_turbo_cutver_r36_unknown PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_CUTVER=1;VGPU_HOST_GPU_LIBCUDA=/nonexistent/libcuda.so.1;CUTVER_WANT=0" ENVIRONMENT_MODIFICATION "VGPU_HOST_GPU_CUTVER_DRIVER=unset:")
  add_test(NAME test_turbo_cutver_r36_defaults0 COMMAND test_turbo_cutver_r36)
  set_tests_properties(test_turbo_cutver_r36_defaults0 PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_DEFAULTS=0;VGPU_HOST_GPU_CUTVER_DRIVER=620.70.10;CUTVER_WANT=0" ENVIRONMENT_MODIFICATION "VGPU_HOST_GPU_CUTVER=unset:")
endif()
if(TARGET test_turbo_pick_r33)   # patch 0122 (docs/parseahead-r33.md): extract_ptx_picked against pick_ptx(extract_ptx); the fatbin walk is the shim's
  target_include_directories(test_turbo_pick_r33 PRIVATE nvidia/src)
  target_sources(test_turbo_pick_r33 PRIVATE nvidia/src/fatbin.cpp nvidia/src/fatbin_sass.cpp)
  target_link_libraries(test_turbo_pick_r33 PRIVATE ${CMAKE_DL_LIBS})
endif()
if(TARGET test_turbo_start_r29)   # patch 0095 (docs/start-r29.md): VGPU_HOST_GPU_START unset (the glob's test; on by default from the round 29 fold) and =0; the fatbin walk and pick_cubin are the shim's
  target_include_directories(test_turbo_start_r29 PRIVATE nvidia/src)
  target_sources(test_turbo_start_r29 PRIVATE nvidia/src/fatbin.cpp nvidia/src/fatbin_sass.cpp)
  target_link_libraries(test_turbo_start_r29 PRIVATE ${CMAKE_DL_LIBS})
  add_test(NAME test_turbo_start_r29_off COMMAND test_turbo_start_r29)
  set_tests_properties(test_turbo_start_r29_off PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_START=0")
endif()
if(TARGET test_turbo_fusion_r28)   # patch 0076 (docs/fusion-r28.md): the switch off (nothing copied), and a verify run's order (the copy before the card)
  add_test(NAME test_turbo_fusion_r28_off COMMAND test_turbo_fusion_r28)
  set_tests_properties(test_turbo_fusion_r28_off PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_FUSION=0")
  add_test(NAME test_turbo_fusion_r28_verify COMMAND test_turbo_fusion_r28)
  set_tests_properties(test_turbo_fusion_r28_verify PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_FUSION=1;VGPU_HOST_GPU_VERIFY=1")
endif()
if(TARGET test_turbo_fusion_host_r28)   # patch 0076: ggml-cuda's fused F16 product as host code; simple (the interpreter twice) and turbo
  add_test(NAME test_turbo_fusion_host_r28_on COMMAND test_turbo_fusion_host_r28)
  set_tests_properties(test_turbo_fusion_host_r28_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_core)   # the infrastructure test: simple mode, turbo mode, and turbo with the level lowered to AVX2
  add_test(NAME test_turbo_core_simple COMMAND test_turbo_core)
  set_tests_properties(test_turbo_core_simple PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=simple")
  add_test(NAME test_turbo_core_on COMMAND test_turbo_core)
  set_tests_properties(test_turbo_core_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
  add_test(NAME test_turbo_core_on_avx2 COMMAND test_turbo_core)
  set_tests_properties(test_turbo_core_on_avx2 PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_CPU_LEVEL=avx2")
endif()
if(TARGET test_turbo_amd)   # the AMD tier's hook (docs/turbo-amd.md): the test's own registration is simple mode; turbo, and turbo lowered to AVX2
  add_test(NAME test_turbo_amd_on COMMAND test_turbo_amd)
  set_tests_properties(test_turbo_amd_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
  add_test(NAME test_turbo_amd_on_avx2 COMMAND test_turbo_amd)
  set_tests_properties(test_turbo_amd_on_avx2 PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_CPU_LEVEL=avx2")
endif()
if(TARGET test_turbo_counters)   # patch 0066 (docs/turbo-jit-r27.md): memory counters skipped in turbo without a reader, kept in simple and with each reader
  set_tests_properties(test_turbo_counters PROPERTIES ENVIRONMENT "TEST_COUNTERS=kept")
  add_test(NAME test_turbo_counters_simple COMMAND test_turbo_counters)
  set_tests_properties(test_turbo_counters_simple PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=simple;TEST_COUNTERS=kept")
  add_test(NAME test_turbo_counters_turbo COMMAND test_turbo_counters)
  set_tests_properties(test_turbo_counters_turbo PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;TEST_COUNTERS=skipped")
  add_test(NAME test_turbo_counters_turbo_tier0 COMMAND test_turbo_counters)
  set_tests_properties(test_turbo_counters_turbo_tier0 PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TIER=0;TEST_COUNTERS=skipped")
  add_test(NAME test_turbo_counters_turbo_jit COMMAND test_turbo_counters)
  set_tests_properties(test_turbo_counters_turbo_jit PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_JIT=1;VGPU_JIT_THRESHOLD=1;VGPU_JIT_HOT_PERMILLE=0;VGPU_JIT_SYNC=1;TEST_COUNTERS=skipped")
  add_test(NAME test_turbo_counters_turbo_counters COMMAND test_turbo_counters)
  set_tests_properties(test_turbo_counters_turbo_counters PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_COUNTERS=1;TEST_COUNTERS=kept")
  add_test(NAME test_turbo_counters_turbo_counters_file COMMAND test_turbo_counters)
  set_tests_properties(test_turbo_counters_turbo_counters_file PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_COUNTERS_FILE=${CMAKE_CURRENT_BINARY_DIR}/test_turbo_counters.jsonl;TEST_COUNTERS=kept")
  add_test(NAME test_turbo_counters_turbo_keep COMMAND test_turbo_counters)
  set_tests_properties(test_turbo_counters_turbo_keep PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_COUNTERS=1;TEST_COUNTERS=kept")
endif()
if(TARGET test_turbo_launch_setup)   # round 15 (docs/ergo-launch.md): the same checks with the interpreter's LDC, and with the launch set-up worked out by every launch
  add_test(NAME test_turbo_launch_setup_tier0 COMMAND test_turbo_launch_setup)
  set_tests_properties(test_turbo_launch_setup_tier0 PROPERTIES ENVIRONMENT "VGPU_TIER=0")
  add_test(NAME test_turbo_launch_setup_off COMMAND test_turbo_launch_setup)
  set_tests_properties(test_turbo_launch_setup_off PROPERTIES ENVIRONMENT "VGPU_LAUNCH_SETUP=0")
endif()
if(TARGET test_turbo_mapped_lookup)   # patch 0028 (docs/ergo-ptx.md): the test's own registration is simple mode (the default is off there); turbo (on)
  add_test(NAME test_turbo_mapped_lookup_on COMMAND test_turbo_mapped_lookup)
  set_tests_properties(test_turbo_mapped_lookup_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_ptx_mixed_f32)   # patch 0043 (docs/triton-mixed.md): the mixed-precision forms under turbo give simple mode's bits
  add_test(NAME test_ptx_mixed_f32_turbo COMMAND test_ptx_mixed_f32)
  set_tests_properties(test_ptx_mixed_f32_turbo PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_ptx_ops)   # patch 0028: the pre-decoded PTX instructions (in simple mode they are not decoded and the test checks the general path)
  add_test(NAME test_turbo_ptx_ops_on COMMAND test_turbo_ptx_ops)
  set_tests_properties(test_turbo_ptx_ops_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_ptx_kernels)   # patch 0031 (docs/ergo-ptxjit.md): the PTX kernels run as host code. The test's own registration is simple mode (the
  # interpreter both times); turbo with the AVX2 path and with the scalar one.
  add_test(NAME test_turbo_ptx_kernels_on COMMAND test_turbo_ptx_kernels)
  set_tests_properties(test_turbo_ptx_kernels_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
  add_test(NAME test_turbo_ptx_kernels_on_scalar COMMAND test_turbo_ptx_kernels)
  set_tests_properties(test_turbo_ptx_kernels_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_PTX_KERNELS_SCALAR=1")
endif()
if(TARGET test_turbo_ptx_dec)   # patch 0039 (docs/ergo-llamadec.md): more decode kernels as host code; simple (its own registration), turbo, turbo scalar
  add_test(NAME test_turbo_ptx_dec_on COMMAND test_turbo_ptx_dec)
  set_tests_properties(test_turbo_ptx_dec_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
  add_test(NAME test_turbo_ptx_dec_on_scalar COMMAND test_turbo_ptx_dec)
  set_tests_properties(test_turbo_ptx_dec_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_PTX_KERNELS_SCALAR=1")
endif()
if(TARGET test_turbo_ptx_prefill)   # patch 0040 (docs/ergo-ptxpre.md): llama.cpp's prefill kernels as host code; simple, turbo (AVX-512 where there), turbo scalar
  add_test(NAME test_turbo_ptx_prefill_on COMMAND test_turbo_ptx_prefill)
  set_tests_properties(test_turbo_ptx_prefill_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
  add_test(NAME test_turbo_ptx_prefill_on_scalar COMMAND test_turbo_ptx_prefill)
  set_tests_properties(test_turbo_ptx_prefill_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_PTX_KERNELS_SCALAR=1")
endif()
if(TARGET test_turbo_ptx_elem)   # patch 0040: the element-wise prefill kernels as host code; simple, turbo
  add_test(NAME test_turbo_ptx_elem_on COMMAND test_turbo_ptx_elem)
  set_tests_properties(test_turbo_ptx_elem_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_fp8_grouped)   # patch 0046 (docs/qwen4-fp8.md): the Triton FP8 grouped expert matmul as host code; simple (its own
  # registration: the simulator both times), turbo (AVX-512 where there), turbo scalar
  add_test(NAME test_turbo_fp8_grouped_on COMMAND test_turbo_fp8_grouped)
  set_tests_properties(test_turbo_fp8_grouped_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
  add_test(NAME test_turbo_fp8_grouped_on_scalar COMMAND test_turbo_fp8_grouped)
  set_tests_properties(test_turbo_fp8_grouped_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_FP8_GROUPED_SCALAR=1")
endif()
if(TARGET test_turbo_fp8_batched)   # patch 0047 (docs/qwen4-fp8b.md): the Triton FP8 batched expert matmul (generate()'s decode) as host
  # code; simple (its own registration: the simulator both times), turbo (AVX-512 where there), turbo scalar
  add_test(NAME test_turbo_fp8_batched_on COMMAND test_turbo_fp8_batched)
  set_tests_properties(test_turbo_fp8_batched_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
  add_test(NAME test_turbo_fp8_batched_on_scalar COMMAND test_turbo_fp8_batched)
  set_tests_properties(test_turbo_fp8_batched_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_FP8_BATCHED_SCALAR=1")
endif()
# patch 0233 (docs/cpubig-r38.md): the same two kernels as Triton builds them for sm_120, on the RTX PRO 6000's profile (VGPU_TC_EXACT=0 as
# vgpu-enterprise sets it for turbo)
if(TARGET test_turbo_fp8_grouped_sm120)
  add_test(NAME test_turbo_fp8_grouped_sm120_on COMMAND test_turbo_fp8_grouped_sm120)
  set_tests_properties(test_turbo_fp8_grouped_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TC_EXACT=0")
  add_test(NAME test_turbo_fp8_grouped_sm120_on_scalar COMMAND test_turbo_fp8_grouped_sm120)
  set_tests_properties(test_turbo_fp8_grouped_sm120_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TC_EXACT=0;VGPU_TURBO_FP8_GROUPED_SCALAR=1")
endif()
if(TARGET test_turbo_fp8_batched_sm120)
  add_test(NAME test_turbo_fp8_batched_sm120_on COMMAND test_turbo_fp8_batched_sm120)
  set_tests_properties(test_turbo_fp8_batched_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TC_EXACT=0")
  add_test(NAME test_turbo_fp8_batched_sm120_on_scalar COMMAND test_turbo_fp8_batched_sm120)
  set_tests_properties(test_turbo_fp8_batched_sm120_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TC_EXACT=0;VGPU_TURBO_FP8_BATCHED_SCALAR=1")
endif()
if(TARGET test_turbo_flash)   # patch 0049 (docs/ergo-flash.md): llama.cpp's one-column flash attention as host code; simple, turbo
  add_test(NAME test_turbo_flash_on COMMAND test_turbo_flash)
  set_tests_properties(test_turbo_flash_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_oll)   # patch 0057 (docs/ollama-dec.md): more of Ollama's decode kernels as host code; simple, turbo
  add_test(NAME test_turbo_oll_on COMMAND test_turbo_oll)
  set_tests_properties(test_turbo_oll_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_oll40)   # patch 0228 (docs/cpuollama-r38.md): the K-quant kernels of Ollama as host code; simple, turbo, turbo without AVX-512, turbo scalar
  add_test(NAME test_turbo_oll40_on COMMAND test_turbo_oll40)
  set_tests_properties(test_turbo_oll40_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
  add_test(NAME test_turbo_oll40_on_avx2 COMMAND test_turbo_oll40)
  set_tests_properties(test_turbo_oll40_on_avx2 PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_OLL40_ISA=avx2")
  add_test(NAME test_turbo_oll40_on_scalar COMMAND test_turbo_oll40)
  set_tests_properties(test_turbo_oll40_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_OLL40_ISA=scalar")
endif()
# patch 0228: the host kernels on the libraries' sm_120 PTX, under turbo too
if(TARGET test_turbo_ptx_kernels_sm120)
  add_test(NAME test_turbo_ptx_kernels_sm120_on COMMAND test_turbo_ptx_kernels_sm120)
  set_tests_properties(test_turbo_ptx_kernels_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_ptx_prefill_sm120)
  add_test(NAME test_turbo_ptx_prefill_sm120_on COMMAND test_turbo_ptx_prefill_sm120)
  set_tests_properties(test_turbo_ptx_prefill_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_ptx_dec_sm120)
  add_test(NAME test_turbo_ptx_dec_sm120_on COMMAND test_turbo_ptx_dec_sm120)
  set_tests_properties(test_turbo_ptx_dec_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_ptx_elem_sm120)
  add_test(NAME test_turbo_ptx_elem_sm120_on COMMAND test_turbo_ptx_elem_sm120)
  set_tests_properties(test_turbo_ptx_elem_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_flash_sm120)
  add_test(NAME test_turbo_flash_sm120_on COMMAND test_turbo_flash_sm120)
  set_tests_properties(test_turbo_flash_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_oll_sm120)
  add_test(NAME test_turbo_oll_sm120_on COMMAND test_turbo_oll_sm120)
  set_tests_properties(test_turbo_oll_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_oll40_sm120)
  add_test(NAME test_turbo_oll40_sm120_on COMMAND test_turbo_oll40_sm120)
  set_tests_properties(test_turbo_oll40_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
# patch 0248 (docs/cpuollama-r39.md): Ollama v0.40.21's one-column attention, its joining kernels, rope and small elementwise ones, and sm_75's 64-thread products as host code
if(TARGET test_turbo_vec40)
  add_test(NAME test_turbo_vec40_on COMMAND test_turbo_vec40)
  set_tests_properties(test_turbo_vec40_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_vec40_sm120)
  add_test(NAME test_turbo_vec40_sm120_on COMMAND test_turbo_vec40_sm120)
  set_tests_properties(test_turbo_vec40_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_join40)
  add_test(NAME test_turbo_join40_on COMMAND test_turbo_join40)
  set_tests_properties(test_turbo_join40_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_join40_sm120)
  add_test(NAME test_turbo_join40_sm120_on COMMAND test_turbo_join40_sm120)
  set_tests_properties(test_turbo_join40_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_elem40)
  add_test(NAME test_turbo_elem40_on COMMAND test_turbo_elem40)
  set_tests_properties(test_turbo_elem40_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_elem40_sm120)
  add_test(NAME test_turbo_elem40_sm120_on COMMAND test_turbo_elem40_sm120)
  set_tests_properties(test_turbo_elem40_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_oll40_sm75)
  add_test(NAME test_turbo_oll40_sm75_on COMMAND test_turbo_oll40_sm75)
  set_tests_properties(test_turbo_oll40_sm75_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_vec40)
  add_test(NAME test_turbo_vec40_on_scalar COMMAND test_turbo_vec40)
  set_tests_properties(test_turbo_vec40_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_OLL40_ISA=scalar")
endif()
if(TARGET test_turbo_join40)
  add_test(NAME test_turbo_join40_on_scalar COMMAND test_turbo_join40)
  set_tests_properties(test_turbo_join40_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_OLL40_ISA=scalar")
endif()
if(TARGET test_turbo_elem40)
  add_test(NAME test_turbo_elem40_on_scalar COMMAND test_turbo_elem40)
  set_tests_properties(test_turbo_elem40_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_OLL40_ISA=scalar")
endif()
if(TARGET test_turbo_oll40_sm75)
  add_test(NAME test_turbo_oll40_sm75_on_scalar COMMAND test_turbo_oll40_sm75)
  set_tests_properties(test_turbo_oll40_sm75_on_scalar PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_OLL40_ISA=scalar")
endif()
if(TARGET test_turbo_oll40)
  add_test(NAME test_turbo_oll40_pool COMMAND test_turbo_oll40)
  set_tests_properties(test_turbo_oll40_pool PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_CREW=0")
endif()
if(TARGET test_turbo_vec40)
  add_test(NAME test_turbo_vec40_pool COMMAND test_turbo_vec40)
  set_tests_properties(test_turbo_vec40_pool PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_CREW=0")
endif()
if(TARGET test_turbo_join40)
  add_test(NAME test_turbo_join40_pool COMMAND test_turbo_join40)
  set_tests_properties(test_turbo_join40_pool PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_CREW=0")
endif()
if(TARGET test_turbo_elem40)
  add_test(NAME test_turbo_elem40_pool COMMAND test_turbo_elem40)
  set_tests_properties(test_turbo_elem40_pool PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_CREW=0")
endif()
if(TARGET test_turbo_fusion_host_r28_sm120)
  add_test(NAME test_turbo_fusion_host_r28_sm120_on COMMAND test_turbo_fusion_host_r28_sm120)
  set_tests_properties(test_turbo_fusion_host_r28_sm120_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo")
endif()
if(TARGET test_turbo_ptx_hybrid AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")   # patch 0051 (docs/ptx-hybrid.md): the PTX hybrid against
  # the interpreter; simple (vgpu_unit_test's), turbo with a pack of the test's kernels built here (no compiler at run time), turbo with the JIT
  # (not under ThreadSanitizer: the pack is written by running the test at build time, which TSan refuses without `setarch -R`)
  if(NOT CMAKE_CXX_FLAGS MATCHES "fsanitize=thread")
  set(_hyb_src ${CMAKE_CURRENT_BINARY_DIR}/ptxhyb_test_pack.cpp)
  add_custom_command(OUTPUT ${_hyb_src} COMMAND ${CMAKE_COMMAND} -E env VGPU_ENTERPRISE_MODE=turbo $<TARGET_FILE:test_turbo_ptx_hybrid> pack ${_hyb_src}
                     DEPENDS test_turbo_ptx_hybrid VERBATIM)
  add_library(ptxhyb_test_pack MODULE ${_hyb_src})
  set_target_properties(ptxhyb_test_pack PROPERTIES PREFIX "" CXX_STANDARD 20)
  target_compile_options(ptxhyb_test_pack PRIVATE -O2 -march=x86-64-v3 -ffp-contract=off -fno-math-errno -fno-tree-loop-distribute-patterns -w)
  add_test(NAME test_turbo_ptx_hybrid_on COMMAND test_turbo_ptx_hybrid)
  set_tests_properties(test_turbo_ptx_hybrid_on PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_PTXHYB_PACK=$<TARGET_FILE:ptxhyb_test_pack>")
  endif()
  add_test(NAME test_turbo_ptx_hybrid_jit COMMAND test_turbo_ptx_hybrid)
  set_tests_properties(test_turbo_ptx_hybrid_jit PROPERTIES ENVIRONMENT "VGPU_ENTERPRISE_MODE=turbo;VGPU_TURBO_PTXHYB_JIT=sync;VGPU_TURBO_PTXHYB_PACK=/nonexistent")
endif()
file(GLOB _turbo_error_cases CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/turbo-error/cases_*.cpp")
if(NOT VGPU_TURBO_CC_AVX512BF16)
  list(FILTER _turbo_error_cases EXCLUDE REGEX "cases_bf16\\.cpp$")
endif()
add_executable(turbo_error tools/turbo-error/main.cpp tools/turbo-error/metrics.cpp tools/turbo-error/gen.cpp ${_turbo_error_cases})
target_link_libraries(turbo_error PRIVATE vgpu)
add_test(NAME turbo_error_selftest COMMAND turbo_error --self-test)
add_test(NAME turbo_error COMMAND turbo_error --force-level all)
# The binary64 lane kernel of the AVX-512 table (dop_m, src/simd/lanes512.inc) against the AVX2 table's, bit for bit, on a host that runs both; on
# any other host the executable prints "SKIP: ..." and the test is reported as skipped, not as passed.
vgpu_unit_test(test_lanes512)
set_tests_properties(test_lanes512 PROPERTIES SKIP_REGULAR_EXPRESSION "^SKIP:")
# The tests of the SASS tier's ALU forms again with the 256-bit dop_m pinned (VGPU_SIMD=avx2): on a host with AVX-512 the default run of each is the
# 512-bit kernel, and the AVX2 one is what every other host runs (a host without AVX-512 runs the same code twice).
foreach(_t test_simd test_tier test_sass_alu_runs)
  add_test(NAME ${_t}_lanes_avx2 COMMAND ${_t})
  set_tests_properties(${_t}_lanes_avx2 PROPERTIES ENVIRONMENT "VGPU_SIMD=avx2")
endforeach()
# The PTX engine's tile route for the other mma.sync forms against the general form, bit for bit.
vgpu_unit_test(test_mma_tiles)
# The SASS executor's tile route for the MMA forms its SIMD HMMA kernel does not take, against its general form (the kernels off in a second run).
vgpu_unit_test(test_sass_mma_tiles)
target_compile_definitions(test_sass_mma_tiles PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The mma fragment decode against the element-at-a-time form it replaced (frozen in the test), bit for bit; and again on the baseline kernels.
vgpu_unit_test(test_frag_decode)
add_test(NAME test_frag_decode_simd_base COMMAND test_frag_decode)
set_tests_properties(test_frag_decode_simd_base PROPERTIES ENVIRONMENT "VGPU_SIMD=base")
# Distributed shared memory: blocks of a cluster reaching each other's.
vgpu_unit_test(test_dsmem)
# The CTA's sixteen barriers: counts, bar.arrive, and a barrier that cannot complete.
vgpu_unit_test(test_barriers)
# Dynamic parallelism at the PTX level.
vgpu_unit_test(test_dynpar)
# What a device remembers between launches gives the answers a device that remembers nothing gives.
vgpu_unit_test(test_launch_cache)
# Launch-level result caching (VGPU_MEMO): the history chain, the poisoning table, exact replay, the disk store, the mutants.
vgpu_unit_test(test_memo)
# The AST builder: a kernel made with no PTX text, loaded and launched through the runtime facade (E9, E10); what it
# lays out against what the parser lays out; no mul/add contraction.
vgpu_unit_test(test_ast_builder)
# A launch's warp width (8, 16, 32, 64) and the warp-level operations at the narrow ones, against host references; the
# 128-warp bit sets (E2, E3).
vgpu_unit_test(test_warp_width)
# OpLibm: the OpenCL.std host-library math functions at f16/f32/f64 against the host libm, bit for bit (E6).
vgpu_unit_test(test_libm)
# OpRedux extended: float and integer-mul reductions, scans and clustered reductions in lane order (E7).
vgpu_unit_test(test_redux_ext)
# OpWgCollective: work-group reduce/scan/broadcast on the barrier rendezvous, in linear thread order (E8).
vgpu_unit_test(test_wg_collective)
# OpCoopMma: the cooperative-matrix multiply-add over one warp, in the lanes' registers, against a host fold in increasing k (PantheonZE's joint_matrix fast path).
vgpu_unit_test(test_coop_mma)
# %warpsize, the global offset and work dim registers, work-group memory arguments and the sub-group count (E4, E5).
vgpu_unit_test(test_launch_inputs)
# E1: Intel in the profile layer: the profiles, the limits derived from them, and a launch checked against them.
vgpu_unit_test(test_intel_profile)
# The per-thread cache of host-mapped buffers (MemoryManager::lookup_host): never serves a mapping that is gone or changed.
vgpu_unit_test(test_hostmap_cache)
vgpu_unit_test(test_devrt)
vgpu_unit_test(test_telemetry)
# The VGPU_TOPOLOGY file format (include/vgpu/topology.hpp): parse, refuse, validate against the profiles, NVML levels.
vgpu_unit_test(test_topology)
# NVLink traffic (include/vgpu/nvlink_traffic.hpp, #787 step 3): the per-pair peer-copy counts, their spread over a pair's
# links by the VGPU_TOPOLOGY table or the profile, and the telemetry segment's version.
vgpu_unit_test(test_nvlink_traffic)
vgpu_unit_test(test_ras)
vgpu_unit_test(test_regs)
target_compile_definitions(test_regs PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_unit_test(test_regalloc)
# Behaviour the nvcc-built e2e programs check, mirrored in hand-written PTX so a
# regression shows without a CUDA toolkit: device printf, heap, atomics,
# grid sync, symbols, managed variables, the device runtime, reset.
vgpu_unit_test(test_e2e_parity)
# cuDSS's sparse direct solver on its own, host arithmetic only: orderings,
# LU, LDL^T and Cholesky with their pivoting, inertia, on random matrices.
vgpu_unit_test(test_cudss_solver nvidia/tests/unit/test_cudss_solver.cpp)
vgpu_unit_test(test_cuda_attributes nvidia/tests/unit/test_cuda_attributes.cpp)
# The two cuDSS ABIs the shim presents (libcudss.so.0 = 0.8, libcudss.so.1 = 1.0): one source built against each.
if(TARGET vgpucudss AND TARGET vgpucudss1 AND TARGET vgpucudart)
  foreach(_v IN ITEMS 0 1)
    add_executable(test_cudss_abi_v${_v} nvidia/tests/unit/test_cudss_abi.cpp)
    target_include_directories(test_cudss_abi_v${_v} PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
    target_link_libraries(test_cudss_abi_v${_v} PRIVATE vgpucudart ${CMAKE_DL_LIBS})
    add_test(NAME test_cudss_abi_v${_v} COMMAND test_cudss_abi_v${_v})
    set_tests_properties(test_cudss_abi_v${_v} PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1")
  endforeach()
  target_compile_definitions(test_cudss_abi_v0 PRIVATE VGPU_CUDSS_API_0_8)
  target_link_libraries(test_cudss_abi_v0 PRIVATE vgpucudss)
  target_link_libraries(test_cudss_abi_v1 PRIVATE vgpucudss1)
  add_executable(test_cudss_both nvidia/tests/unit/test_cudss_both.cpp)
  target_include_directories(test_cudss_both PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  target_link_libraries(test_cudss_both PRIVATE vgpucudart ${CMAKE_DL_LIBS})
  add_dependencies(test_cudss_both vgpucudss vgpucudss1)
  add_test(NAME test_cudss_both COMMAND test_cudss_both)
  set_tests_properties(test_cudss_both PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1")
  # `vgpu run` on a program that needs libcudss.so.1 (SCS built against cuDSS 1.0), and on one that needs .so.0.
  # The probes carry no RUNPATH to the build tree, so the shim directory is what finds the library.
  foreach(_v IN ITEMS 0 1)
    add_executable(cudss_soname_probe_v${_v} nvidia/tests/e2e/cudss_soname_probe.cpp)
    target_include_directories(cudss_soname_probe_v${_v} PRIVATE ${CUDA_ABI_INCLUDE})
    set_target_properties(cudss_soname_probe_v${_v} PROPERTIES SKIP_BUILD_RPATH ON)
  endforeach()
  target_compile_definitions(cudss_soname_probe_v0 PRIVATE VGPU_CUDSS_API_0_8)
  target_link_libraries(cudss_soname_probe_v0 PRIVATE vgpucudss)
  target_link_libraries(cudss_soname_probe_v1 PRIVATE vgpucudss1)
  add_test(NAME cudss_run_sonames COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cudss_sonames.sh
           $<TARGET_FILE:cudss_soname_probe_v0> $<TARGET_FILE:cudss_soname_probe_v1>)
  set_tests_properties(cudss_run_sonames PROPERTIES DEPENDS "vgpu_cli;cudss_soname_probe_v0;cudss_soname_probe_v1"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 300)
endif()
target_sources(test_cudss_solver PRIVATE nvidia/src/cudss_solver.cpp)
target_include_directories(test_cudss_solver PRIVATE nvidia/src)
# nvCOMP's host codecs on their own: round trips at every size and effort,
# known streams from reference encoders and from NVIDIA's nvCOMP, and
# corrupted input, which must be refused without reading out of bounds.
vgpu_unit_test(test_nvcomp_codecs nvidia/tests/unit/test_nvcomp_codecs.cpp)
target_sources(test_nvcomp_codecs PRIVATE nvidia/src/nvcomp_codecs.cpp nvidia/src/nvcomp_gdeflate.cpp)
target_include_directories(test_nvcomp_codecs PRIVATE nvidia/src)
# How many host threads a grid is spread over: the CPUs the process may use,
# its cgroup's CPU quota included, not the host's count.
add_executable(print_host_cpus tests/host_cpus/print_host_cpus.cpp)
target_include_directories(print_host_cpus PRIVATE include)
add_test(NAME host_cpus COMMAND ${CMAKE_SOURCE_DIR}/tests/host_cpus/run_host_cpus.sh $<TARGET_FILE:print_host_cpus>)
# `vgpu --mode simple|turbo` (src/cli/mode.cpp).
add_test(NAME cli_mode COMMAND ${CMAKE_SOURCE_DIR}/tests/cli/run_mode.sh $<TARGET_FILE:vgpu_cli>)
# ... and the physical cores among them, which is what the AMD engine spreads a dispatch over (vgpu/host_cores.hpp): topology trees
# made by the test, so it says the same on any host.
# The hiprtc compile cache against a stand-in for ROCm's libhiprtc (tests/hiprtc): what a program gets back is what the real
# library returns, a compile is done once for the same inputs and again when anything it depends on changes, damaged entries
# and racing processes. No ROCm needed. The stand-ins go to a directory of their own (the test copies them into an
# installation it makes), built with a build id as ROCm's libraries are.
foreach(_fake comgr_a comgr_b builtins_a builtins_b)
  string(REGEX REPLACE "_[ab]$" "" _fake_src "${_fake}")
  add_library(fake_${_fake} SHARED tests/hiprtc/fake_${_fake_src}.c)
  set_target_properties(fake_${_fake} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/hiprtc-fakes" C_VISIBILITY_PRESET hidden)
  target_link_options(fake_${_fake} PRIVATE "LINKER:--build-id")
endforeach()
target_compile_definitions(fake_comgr_b PRIVATE "FAKE_COMGR_VERSION=\"fake comgr 3.0.2\"")
target_compile_definitions(fake_builtins_b PRIVATE FAKE_BUILTINS_PLAIN)
add_library(fake_hiprtc_real SHARED tests/hiprtc/fake_hiprtc.cpp)
target_link_libraries(fake_hiprtc_real PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(fake_hiprtc_real PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/hiprtc-fakes" CXX_VISIBILITY_PRESET hidden
  BUILD_RPATH "\$ORIGIN")
target_link_options(fake_hiprtc_real PRIVATE "LINKER:--build-id")
add_executable(test_hiprtc_cache tests/hiprtc/test_hiprtc_cache.cpp)
target_link_libraries(test_hiprtc_cache PRIVATE vgpuhiprtc ${CMAKE_DL_LIBS})
set_target_properties(test_hiprtc_cache PROPERTIES ENABLE_EXPORTS ON)   # (hipGetDevice and its properties, for the cache and the stand-in to find)
add_dependencies(test_hiprtc_cache fake_hiprtc_real fake_comgr_a fake_comgr_b fake_builtins_a fake_builtins_b)
add_test(NAME hiprtc_cache COMMAND test_hiprtc_cache "${CMAKE_BINARY_DIR}/hiprtc-fakes")
# ... and against ROCm's own libhiprtc, where there is one (amd/tests/e2e/run_hiprtc_cache.sh; skips elsewhere).
add_executable(hiprtc_probe tests/hiprtc/hiprtc_probe.cpp)
target_link_libraries(hiprtc_probe PRIVATE vgpuhiprtc)
add_test(NAME amd_hiprtc_cache COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hiprtc_cache.sh $<TARGET_FILE:hiprtc_probe>)
set_tests_properties(amd_hiprtc_cache PROPERTIES DEPENDS vgpuhip ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 900
  SKIP_REGULAR_EXPRESSION "^SKIP")
set_tests_properties(hiprtc_cache PROPERTIES TIMEOUT 600)
add_executable(test_host_cores tests/host_cores/test_host_cores.cpp)
target_include_directories(test_host_cores PRIVATE include)
add_test(NAME host_cores COMMAND test_host_cores)
# AMD code objects: what a HIP program hands the driver to run.
vgpu_unit_test(test_amd_codeobject amd/tests/unit/test_codeobject.cpp)
target_compile_definitions(test_amd_codeobject PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# CDNA machine code, decoded and checked against what the assembler wrote.
# The H.264 and HEVC writers behind NVENC, read back by decoders of their own.
vgpu_unit_test(test_nvenc_h264 nvidia/tests/unit/test_nvenc_h264.cpp)
vgpu_unit_test(test_nvenc_hevc nvidia/tests/unit/test_nvenc_hevc.cpp)
# The compressing H.264 encoder behind NVENC, against the tree's own decoder.
vgpu_unit_test(test_nvenc_h264_enc nvidia/tests/unit/test_nvenc_h264_enc.cpp)
target_sources(test_nvenc_h264_enc PRIVATE nvidia/src/nvenc_h264_enc.cpp nvidia/src/h264_decode.cpp nvidia/src/h264_parser.cpp nvidia/src/h264_stream.cpp)
target_compile_definitions(test_nvenc_h264_enc PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The bytes both compressing encoders write, as digests taken before their inner loops were reworked for speed.
vgpu_unit_test(test_nvenc_golden nvidia/tests/unit/test_nvenc_golden.cpp)
target_sources(test_nvenc_golden PRIVATE nvidia/src/nvenc_h264_enc.cpp nvidia/src/nvenc_hevc_enc.cpp nvidia/src/h264_decode.cpp nvidia/src/h264_parser.cpp nvidia/src/h264_stream.cpp)
# The compressing HEVC encoder behind NVENC, against ffmpeg's decoder where it is installed.
vgpu_unit_test(test_nvenc_hevc_enc nvidia/tests/unit/test_nvenc_hevc_enc.cpp)
target_sources(test_nvenc_hevc_enc PRIVATE nvidia/src/nvenc_hevc_enc.cpp)
# The H.264 decoder and parser behind NVDEC, against the CRC-32 of every frame an RTX 3060 displayed.
vgpu_unit_test(test_h264_decode nvidia/tests/unit/test_h264_decode.cpp)
target_sources(test_h264_decode PRIVATE nvidia/src/h264_decode.cpp nvidia/src/h264_parser.cpp nvidia/src/h264_stream.cpp)
target_compile_definitions(test_h264_decode PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The host matrix product behind cuBLAS and cuBLASLt, bit for bit against the plain loops it replaced.
vgpu_unit_test(test_host_gemm nvidia/tests/unit/test_host_gemm.cpp)
vgpu_unit_test(test_host_trsm nvidia/tests/unit/test_host_trsm.cpp)
# The rank-one and rank-two updates of cuBLAS (ger, syr, her, syr2, her2) on the device's elements, likewise.
vgpu_unit_test(test_host_blas2 nvidia/tests/unit/test_host_blas2.cpp)
# The Jacobi sweeps behind cuSOLVER's real eigen- and singular value solvers, likewise.
vgpu_unit_test(test_host_jacobi nvidia/tests/unit/test_host_jacobi.cpp)
# The host convolution behind cuDNN and the host FFT behind cuFFT, likewise.
vgpu_unit_test(test_host_conv nvidia/tests/unit/test_host_conv.cpp)
vgpu_unit_test(test_host_fft nvidia/tests/unit/test_host_fft.cpp)
# The dense factorizations behind cuSOLVER and the JPEG transform and colour conversion behind nvJPEG, likewise.
vgpu_unit_test(test_host_dense nvidia/tests/unit/test_host_dense.cpp)
vgpu_unit_test(test_host_jpeg nvidia/tests/unit/test_host_jpeg.cpp)
# The vector samplers behind NPP's warps, remapping and resizing, and its morphology, against the scalar code they stand in for.
vgpu_unit_test(test_npp_simd nvidia/tests/unit/test_npp_simd.cpp)
# The AVX2 kernels of the video codecs, against the scalar loops they stand in for.
vgpu_unit_test(test_video_simd nvidia/tests/unit/test_video_simd.cpp)
# The HEVC decoder and parser behind NVDEC, against the CRC-32 of every frame an RTX 3060 displayed.
vgpu_unit_test(test_hevc_decode nvidia/tests/unit/test_hevc_decode.cpp)
target_sources(test_hevc_decode PRIVATE nvidia/src/hevc_decode.cpp nvidia/src/hevc_parser.cpp nvidia/src/hevc_syntax.cpp nvidia/src/hevc_stream.cpp)
target_compile_definitions(test_hevc_decode PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The MPEG-2 decoder and parser behind NVDEC, against the frames an RTX 3060 displayed (within the inverse DCT's tolerance).
vgpu_unit_test(test_mpeg2_decode nvidia/tests/unit/test_mpeg2_decode.cpp)
target_sources(test_mpeg2_decode PRIVATE nvidia/src/mpeg2_decode.cpp nvidia/src/mpeg2_parser.cpp nvidia/src/mpeg2_syntax.cpp nvidia/src/mpeg2_stream.cpp)
target_compile_definitions(test_mpeg2_decode PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_unit_test(test_sass_decode nvidia/tests/unit/test_sass_decode.cpp)
target_compile_definitions(test_sass_decode PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The decoder's output, bit for bit, over the same corpora and mutations of them (round 10: the decoder is made faster).
vgpu_unit_test(test_decode_same_bits nvidia/tests/unit/test_decode_same_bits.cpp)
target_include_directories(test_decode_same_bits PRIVATE src)
target_compile_definitions(test_decode_same_bits PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# sass::unsupported's table of words it has seen: the answer and the text of a refusal are the same with or without it.
vgpu_unit_test(test_unsupported_memo tests/unit/test_unsupported_memo.cpp)
target_compile_definitions(test_unsupported_memo PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The file of cubins sass::unsupported found to run in full, kept between processes (src/sass/ok_cache.cpp), and the places it must
# not work or not be trusted: no home, read-only or foreign directories, symlinks and FIFOs, a full disk, cut files, forked first runs, the key cap.
vgpu_unit_test(test_sass_ok_cache tests/unit/test_sass_ok_cache.cpp)
target_compile_definitions(test_sass_ok_cache PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_sass_ok_cache PROPERTIES ENVIRONMENT "VGPU_HOST_GPU_START=0")   # (round 29 fold, patch 0095: START is on by default; this test is of the old place)
# FFMA2/FMUL2/FADD2 (sm_100's packed fp32): the corpora's lines decode and are run, a cubin of them is supported, the forms of unknown
# meaning are refused, and the arithmetic the PTX and SASS engines share.
vgpu_unit_test(test_f32x2_sass tests/unit/test_f32x2_sass.cpp)
target_compile_definitions(test_f32x2_sass PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The tier's analysis (src/sass/tier.cpp) over the same corpora.
vgpu_unit_test(test_tier)
target_include_directories(test_tier PRIVATE src)
# Tier 2 (src/sass/jit.hpp), milestone 1: the generator, the cache and its verification, the failure modes, discovery, promotion.
vgpu_unit_test(test_jit)
target_include_directories(test_jit PRIVATE src)
# Tier 2, round 14: the share rule (a section whose regions are a small part of its work is declined and runs on the plain loop).
vgpu_unit_test(test_jit_share)
target_include_directories(test_jit_share PRIVATE src)
# Tier 2, round sp57: a section far from its compile threshold waits for it on the plain loop (State::Waiting) and counts again just before it.
vgpu_unit_test(test_jit_wait)
target_include_directories(test_jit_wait PRIVATE src)
# (Patch 0212) These two check the counting and the waits that VGPU_TURBO_JITEXIT changes (docs/jitexit-r37.md), so they run without it.
set_property(TEST test_jit_share test_jit_wait APPEND PROPERTY ENVIRONMENT "VGPU_TURBO_JITEXIT=0")
# Tier 2, round sp63: the wait before the lookup, a compile that did not finish compiled at the next run's lookup, the cache's directory, size cap and
# age rule, and the notices (once a day; none with VGPU_JIT=auto, none for a compile cancelled at exit: child processes of the test itself).
vgpu_unit_test(test_jit_cold)
target_include_directories(test_jit_cold PRIVATE src)
# Tier 2, round sp64: a section whose compile is running is on the plain loop, and the compile log of VGPU_JIT_STATS (child processes of the test).
vgpu_unit_test(test_jit_threads)
target_include_directories(test_jit_threads PRIVATE src)
# Register residence of the generated code against the register-file code, on random regions (VGPU_JIT_RANDOM_UNITS=<n> for more).
vgpu_unit_test(test_jit_resid)
target_include_directories(test_jit_resid PRIVATE src)
target_compile_definitions(test_tier PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_unit_test(test_amd_gcn amd/tests/unit/test_gcn.cpp)
target_compile_definitions(test_amd_gcn PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# And run: a wavefront over that machine code, against device memory.
vgpu_unit_test(test_amd_gcn_exec amd/tests/unit/test_gcn_exec.cpp)
target_compile_definitions(test_amd_gcn_exec PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The instructions a real kernel uses, run and checked against what the C means.
vgpu_unit_test(test_amd_gcn_ops amd/tests/unit/test_gcn_ops.cpp)
target_compile_definitions(test_amd_gcn_ops PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# Doubles, packed halves, the modifiers, the transcendentals and the atomics.
vgpu_unit_test(test_amd_gcn_math amd/tests/unit/test_gcn_math.cpp)
# v_rcp_f32, v_rsq_f32 and v_sqrt_f32 of gfx1030 against an RX 6800's hashes of all 2^32 operands (amd/src/rdna2_trans.cpp).
vgpu_unit_test(test_amd_rdna2_trans amd/tests/unit/test_rdna2_trans.cpp)
target_compile_definitions(test_amd_rdna2_trans PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# v_rcp_f32, v_rsq_f32, v_sqrt_f32, v_exp_f32, v_log_f32, v_sin_f32 and v_cos_f32 of gfx950 against an MI350X's hashes of all 2^32 operands (tools/numerics/amd/gfx950.hashes.txt).
vgpu_unit_test(test_amd_gfx950_trans amd/tests/unit/test_gfx950_trans.cpp)
target_compile_definitions(test_amd_gfx950_trans PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# v_log_f32, v_sin_f32 and v_cos_f32 of gfx1030 against an RX 6800's hash of every binade of both signs (amd/tests/data/gfx1030.trans-binade-hashes.txt).
vgpu_unit_test(test_amd_rdna2_trans_binades amd/tests/unit/test_rdna2_trans_binades.cpp)
target_compile_definitions(test_amd_rdna2_trans_binades PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The same one-instruction kernels on every AMD target and the same edge-case operands: where the targets differ, which side is the
# hardware's (amd/tests/data/xarch.c, docs/accuracy/amd-cross-arch.md).
vgpu_unit_test(test_amd_gcn_cross_arch amd/tests/unit/test_gcn_cross_arch.cpp)
target_compile_definitions(test_amd_gcn_cross_arch PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_compile_definitions(test_amd_gcn_math PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# Every instruction of the ISA corpora run once on pseudo-random state, bit for bit against the recorded
# digests of the baseline build (amd/tests/unit/test_gcn_same_bits.cpp).
vgpu_unit_test(test_amd_gcn_same_bits amd/tests/unit/test_gcn_same_bits.cpp)
target_compile_definitions(test_amd_gcn_same_bits PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# What a memory instruction's name says (width, sign, atomic operation, how scalar memory takes it) is worked out when
# it is decoded: held against the old per-execution text tests, and every memory instruction of the corpora run on
# registers aimed at memory against the recorded digests of the base build.
vgpu_unit_test(test_amd_gcn_mem_facts amd/tests/unit/test_gcn_mem_facts.cpp)
target_compile_definitions(test_amd_gcn_mem_facts PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# One process took 1866 s under ASan (the ASan job's second longest test), so it is registered as eight shards of the corpora's lines
# (VGPU_MEM_SAME_BITS_SHARD=k/n, the test's own comment; docs/ci/ci.md, "Shards and the compile cache").
set(VGPU_SHARD8_SPECS 0/8 1/8 2/8 3/8 4/8 5/8 6/8 7/8)
set(VGPU_UNIT_TEST_NO_ADD_TEST ON)
vgpu_unit_test(test_amd_gcn_memory_same_bits amd/tests/unit/test_gcn_memory_same_bits.cpp)
set(VGPU_UNIT_TEST_NO_ADD_TEST OFF)
target_compile_definitions(test_amd_gcn_memory_same_bits PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_shard_tests(test_amd_gcn_memory_same_bits ENV_VAR VGPU_MEM_SAME_BITS_SHARD LIST_ENV VGPU_MEM_SAME_BITS_LIST SPECS ${VGPU_SHARD8_SPECS}
                 COMMAND test_amd_gcn_memory_same_bits)
# Gathers, and runs followed by a gather, against the lane-by-lane definition (tier and whole-wave memory calls on and off).
# How many lanes of a wave make a run of consecutive addresses, four to a vector, against the lane-by-lane loop.
vgpu_unit_test(test_amd_run_scan)
# One process took 2461 s under ASan, the longest test of the ASan job: eight shards of the flat shapes (VGPU_GATHER_SHARD=k/n).
set(VGPU_UNIT_TEST_NO_ADD_TEST ON)
vgpu_unit_test(test_amd_gcn_gather_same_bits amd/tests/unit/test_gcn_gather_same_bits.cpp)
set(VGPU_UNIT_TEST_NO_ADD_TEST OFF)
target_compile_definitions(test_amd_gcn_gather_same_bits PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_shard_tests(test_amd_gcn_gather_same_bits ENV_VAR VGPU_GATHER_SHARD LIST_ENV VGPU_GATHER_LIST SPECS ${VGPU_SHARD8_SPECS}
                 COMMAND test_amd_gcn_gather_same_bits)
# The pre-decoded tier against the interpreter over the same corpora (amd/tests/unit/test_gcn_tier_same_bits.cpp).
# One process took 680 s in the plain build and about 3400 s under ASan, a third of the unit job's CPU between this and its twin below, so it
# is registered as eight shards of the shapes (VGPU_TIER_SHARD=k/n, the test's own comment); shard k of 8 takes every eighth shape.
set(VGPU_TIER_SHARD_SPECS 0/8 1/8 2/8 3/8 4/8 5/8 6/8 7/8)
set(VGPU_UNIT_TEST_NO_ADD_TEST ON)
vgpu_unit_test(test_amd_gcn_tier_same_bits amd/tests/unit/test_gcn_tier_same_bits.cpp)
set(VGPU_UNIT_TEST_NO_ADD_TEST OFF)
target_compile_definitions(test_amd_gcn_tier_same_bits PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_shard_tests(test_amd_gcn_tier_same_bits ENV_VAR VGPU_TIER_SHARD LIST_ENV VGPU_TIER_LIST SPECS ${VGPU_TIER_SHARD_SPECS}
                 COMMAND test_amd_gcn_tier_same_bits)
# Blocks (VGPU_AMD_BLOCKS: runs of tier instructions called back to back, amd/src/gcn_exec.cpp Machine::run_block) against the tier's
# one-instruction-at-a-time loop: programs of the corpora's shapes run both ways by the executor's loop over rounds, everything they leave compared.
vgpu_unit_test(test_amd_gcn_blocks_same_bits amd/tests/unit/test_gcn_blocks_same_bits.cpp)
target_compile_definitions(test_amd_gcn_blocks_same_bits PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The forms the AMD probe workloads found missing (RDNA2's VOP3 16-bit integer spellings), against the interpreter.
vgpu_unit_test(test_amd_gcn_probe_forms amd/tests/unit/test_gcn_probe_forms.cpp)
target_compile_definitions(test_amd_gcn_probe_forms PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# Scratch, LDS atomics, a cross-lane read, and flat pointers.
vgpu_unit_test(test_amd_gcn_memory amd/tests/unit/test_gcn_memory.cpp)
target_compile_definitions(test_amd_gcn_memory PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# A module's own variables, and the relocations that find them.
vgpu_unit_test(test_amd_gcn_bytes amd/tests/unit/test_gcn_bytes.cpp)
target_compile_definitions(test_amd_gcn_bytes PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

vgpu_unit_test(test_amd_gcn_int64 amd/tests/unit/test_gcn_int64.cpp)
target_compile_definitions(test_amd_gcn_int64 PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

vgpu_unit_test(test_amd_gcn_atomics amd/tests/unit/test_gcn_atomics.cpp)
target_compile_definitions(test_amd_gcn_atomics PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

# How many host threads a small lockstep grid takes on the AMD engine: work-groups that wait on loads only use them, ones that take a lock keep one (gfx942, and gfx1100 for wave32).
vgpu_unit_test(test_amd_lockstep_threads amd/tests/unit/test_amd_lockstep_threads.cpp)
target_compile_definitions(test_amd_lockstep_threads PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME test_amd_lockstep_threads_gfx1100 COMMAND test_amd_lockstep_threads)
set_tests_properties(test_amd_lockstep_threads_gfx1100 PROPERTIES ENVIRONMENT "VGPU_TEST_TARGET=gfx1100")

vgpu_unit_test(test_amd_gcn_mixed amd/tests/unit/test_gcn_mixed.cpp)
target_compile_definitions(test_amd_gcn_mixed PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

vgpu_unit_test(test_amd_gcn_half amd/tests/unit/test_gcn_half.cpp)
target_compile_definitions(test_amd_gcn_half PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

vgpu_unit_test(test_amd_gcn_calls amd/tests/unit/test_gcn_calls.cpp)
target_compile_definitions(test_amd_gcn_calls PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

vgpu_unit_test(test_amd_gcn_builtins amd/tests/unit/test_gcn_builtins.cpp)
target_compile_definitions(test_amd_gcn_builtins PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

vgpu_unit_test(test_amd_gcn_packed amd/tests/unit/test_gcn_packed.cpp)
target_compile_definitions(test_amd_gcn_packed PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

vgpu_unit_test(test_amd_gcn_register_pool amd/tests/unit/test_gcn_register_pool.cpp)
vgpu_unit_test(test_amd_gcn_spill amd/tests/unit/test_gcn_spill.cpp)
target_compile_definitions(test_amd_gcn_spill PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

vgpu_unit_test(test_amd_gcn_crosslane amd/tests/unit/test_gcn_crosslane.cpp)
target_compile_definitions(test_amd_gcn_crosslane PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

vgpu_unit_test(test_amd_gcn_doubles amd/tests/unit/test_gcn_doubles.cpp)
target_compile_definitions(test_amd_gcn_doubles PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# Division: the compiler's v_div_scale / v_div_fmas / v_div_fixup sequence against the host's IEEE quotient.
vgpu_unit_test(test_amd_gcn_divide amd/tests/unit/test_gcn_divide.cpp)

vgpu_unit_test(test_amd_gcn_narrow amd/tests/unit/test_gcn_narrow.cpp)
target_compile_definitions(test_amd_gcn_narrow PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

vgpu_unit_test(test_amd_gcn_lds amd/tests/unit/test_gcn_lds.cpp)
# A dispatch whose host threads the host refuses to start still finishes (it used to die in std::terminate).
vgpu_unit_test(test_amd_gcn_thread_refused amd/tests/unit/test_gcn_thread_refused.cpp)
target_compile_definitions(test_amd_gcn_thread_refused PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# A pool worker about to sleep does not miss the task it is handed (the launch used to wait for ever).
vgpu_unit_test(test_amd_gcn_pool_wakeup amd/tests/unit/test_gcn_pool_wakeup.cpp)
set_tests_properties(test_amd_gcn_pool_wakeup PROPERTIES TIMEOUT 120)
# A scratch access at a negative offset from a zero register is refused, not wrapped past 2^64 (amd/tests/unit/test_gcn_scratch_negative.cpp).
vgpu_unit_test(test_amd_gcn_scratch_negative amd/tests/unit/test_gcn_scratch_negative.cpp)
target_compile_definitions(test_amd_gcn_scratch_negative PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

# Each AMD profile's chip facts are its own (amd/include/vgpu/amd_chip.hpp).
vgpu_unit_test(test_amd_chip amd/tests/unit/test_amd_chip.cpp)
vgpu_unit_test(test_amd_kfd amd/tests/unit/test_amd_kfd.cpp)
target_compile_definitions(test_amd_gcn_lds PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

# The same kernels built for gfx1100 (RDNA3, wave32), through the same
# checks: the RDNA decoder and the executor's wave32, 16-bit-half and
# RDNA-only paths against the same answers.
foreach(_t ops math memory globals grid bytes int64 atomics mixed half calls packed spill doubles narrow lds exec)
  add_test(NAME test_amd_gcn_${_t}_gfx1100 COMMAND test_amd_gcn_${_t})
  set_tests_properties(test_amd_gcn_${_t}_gfx1100 PROPERTIES ENVIRONMENT "VGPU_TEST_TARGET=gfx1100")
  # And for gfx1201 (RDNA4): its memory encodings, split waits and barriers,
  # work-group ids in trap registers, scalar floats.
  add_test(NAME test_amd_gcn_${_t}_gfx1201 COMMAND test_amd_gcn_${_t})
  set_tests_properties(test_amd_gcn_${_t}_gfx1201 PROPERTIES ENVIRONMENT "VGPU_TEST_TARGET=gfx1201")
  # And for gfx1030 (RDNA2): gfx10's encodings, SDWA, M0 and null the other
  # way round, and a register per work-item id.
  add_test(NAME test_amd_gcn_${_t}_gfx1030 COMMAND test_amd_gcn_${_t})
  set_tests_properties(test_amd_gcn_${_t}_gfx1030 PROPERTIES ENVIRONMENT "VGPU_TEST_TARGET=gfx1030")
  # And for gfx1250 (CDNA 5, MI455X): gfx12's encodings with its additions, built by ROCm's clang.
  add_test(NAME test_amd_gcn_${_t}_gfx1250 COMMAND test_amd_gcn_${_t})
  set_tests_properties(test_amd_gcn_${_t}_gfx1250 PROPERTIES ENVIRONMENT "VGPU_TEST_TARGET=gfx1250")
endforeach()

# The matrix instructions' arithmetic (half widening, dot products) against what it replaced.
vgpu_unit_test(test_amd_mfma_math amd/tests/unit/test_mfma_math.cpp)
# The matrix path's tile, placed in the page and resized like a vector (amd/src/tile_buf.hpp).
vgpu_unit_test(test_amd_tile_buf amd/tests/unit/test_tile_buf.cpp)
# The matrix instructions on the tile path against the reference path, bit for bit, over the ISA corpora.
# One process took 1553 s under ASan: eight shards of the matrix instructions (VGPU_MATRIX_FAST_SHARD=k/n). Its simd_base twin below is the whole test.
set(VGPU_UNIT_TEST_NO_ADD_TEST ON)
vgpu_unit_test(test_amd_matrix_fast amd/tests/unit/test_matrix_fast.cpp)
set(VGPU_UNIT_TEST_NO_ADD_TEST OFF)
target_compile_definitions(test_amd_matrix_fast PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_shard_tests(test_amd_matrix_fast ENV_VAR VGPU_MATRIX_FAST_SHARD LIST_ENV VGPU_MATRIX_FAST_LIST SPECS ${VGPU_SHARD8_SPECS}
                 COMMAND test_amd_matrix_fast)

# The packed 16-bit float arithmetic (packed_math.hpp) against the per-lane code it replaced, and the half conversions against the compiler's.
vgpu_unit_test(test_amd_packed_math amd/tests/unit/test_packed_math.cpp)
# The NaN-order helpers (amd/src/nan_order.hpp) that make the float instructions give the same bits at every optimization level.
vgpu_unit_test(test_amd_nan_order amd/tests/unit/test_nan_order.cpp)
# The AMD matrix tile kernels and wide decoders are functions of their own that start on a 64-byte boundary (amd/src/gcn_matrix_kernels.cpp).
vgpu_unit_test(test_amd_matrix_kernels_layout amd/tests/unit/test_matrix_kernels_layout.cpp)

# The packed half, dot product, conversion, comparison, sine/cosine and integer instructions against digests recorded before they were made faster.
vgpu_unit_test(test_amd_gcn_packed_same_bits amd/tests/unit/test_gcn_packed_same_bits.cpp)
target_compile_definitions(test_amd_gcn_packed_same_bits PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

# The code object reader (codeobject.cpp) against digests of what it read before it was made faster.
vgpu_unit_test(test_amd_codeobject_same_bits amd/tests/unit/test_codeobject_same_bits.cpp)
target_compile_definitions(test_amd_codeobject_same_bits PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# And with VGPU_LOAD_PLAIN=1, the reading from before pantheonsim #565 (bundles inflated through a buffer, images zeroed first, no
# huge-page advice): the same digests both ways.
add_test(NAME test_amd_codeobject_same_bits_plain COMMAND test_amd_codeobject_same_bits)
set_tests_properties(test_amd_codeobject_same_bits_plain PROPERTIES ENVIRONMENT "VGPU_LOAD_PLAIN=1")
# The digest tests again on the baseline x86-64 code of the AMD engine's SIMD paths (VGPU_SIMD=base keeps mfma_math.hpp and packed_math.hpp off
# AVX2, FMA and F16C): the recorded bits are the same on every CPU the engine runs on, not only on one with those units.
# (Not under ThreadSanitizer, where it would only repeat the same checks twenty times slower.)
# The tier's twin (test_amd_gcn_tier_same_bits_simd_base) picks the baseline x86-64 build of the tier's lane kernels and handlers
# (gcn_tier.cpp reads VGPU_SIMD through simd::level(), as amd_simd_cap.hpp does): the same bits as the AVX2 build, on the CPUs without it.
# Under AddressSanitizer the heaviest twins (test_amd_matrix_fast and test_amd_gcn_same_bits, about 1200 s there, and the tier's, whose
# digests take about 3000 s at -O0 and ran past the 1500 s limit in CI) are left out as well: the SIMD headers' baseline code is still run
# instrumented by the direct twins (mfma_math, packed_math, packed_same_bits), and the full-executor twins run in the plain build on
# every pull request.
if(NOT CMAKE_CXX_FLAGS MATCHES "fsanitize=thread")
  set(_simd_base_tests test_amd_gcn_packed_same_bits test_amd_mfma_math test_amd_packed_math)
  if(NOT CMAKE_CXX_FLAGS MATCHES "fsanitize=[a-z,]*address")
    list(APPEND _simd_base_tests test_amd_gcn_same_bits test_amd_matrix_fast test_amd_gcn_tier_same_bits)
  endif()
  foreach(_t ${_simd_base_tests})
    if(_t STREQUAL "test_amd_gcn_tier_same_bits")   # (688 s in one process: the same eight shards as the test itself)
      vgpu_shard_tests(${_t}_simd_base ENV_VAR VGPU_TIER_SHARD LIST_ENV VGPU_TIER_LIST SPECS ${VGPU_TIER_SHARD_SPECS}
                       COMMAND ${_t} ENVIRONMENT "VGPU_SIMD=base" PROPERTIES TIMEOUT 1500)
    else()
      add_test(NAME ${_t}_simd_base COMMAND ${_t})
      set_tests_properties(${_t}_simd_base PROPERTIES ENVIRONMENT "VGPU_SIMD=base" TIMEOUT 1500)
    endif()
  endforeach()
endif()
target_include_directories(test_amd_codeobject_same_bits PRIVATE amd/include)

# Lanes over consecutive addresses as one call to the memory manager, against lane by lane (memruns.c).
vgpu_unit_test(test_amd_gcn_memruns amd/tests/unit/test_gcn_memruns.cpp)
target_compile_definitions(test_amd_gcn_memruns PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
foreach(_t gfx1100 gfx1201 gfx1030 gfx1250)
  add_test(NAME test_amd_gcn_memruns_${_t} COMMAND test_amd_gcn_memruns)
  set_tests_properties(test_amd_gcn_memruns_${_t} PROPERTIES ENVIRONMENT "VGPU_TEST_TARGET=${_t}")
endforeach()

# A byte or a short a lane over consecutive addresses as one call to the memory manager, against lane by lane (narrowruns.c).
vgpu_unit_test(test_amd_gcn_narrowruns amd/tests/unit/test_gcn_narrowruns.cpp)
target_compile_definitions(test_amd_gcn_narrowruns PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
foreach(_t gfx1100 gfx1201 gfx1030 gfx1250)
  add_test(NAME test_amd_gcn_narrowruns_${_t} COMMAND test_amd_gcn_narrowruns)
  set_tests_properties(test_amd_gcn_narrowruns_${_t} PROPERTIES ENVIRONMENT "VGPU_TEST_TARGET=${_t}")
endforeach()
# (The interpreter's own path, with the pre-decoded tier off.)
add_test(NAME test_amd_gcn_narrowruns_notier COMMAND test_amd_gcn_narrowruns)
set_tests_properties(test_amd_gcn_narrowruns_notier PROPERTIES ENVIRONMENT "VGPU_AMD_TIER=0")

# A dispatch spread over host threads (amd/src/gcn_pool.hpp): the pool's tasks once each and all at once, forks, the caller's
# floating-point environment; memory and counts the same on any thread count, over many dispatches and from several callers,
# and a failing dispatch.
vgpu_unit_test(test_amd_gcn_threads amd/tests/unit/test_gcn_threads.cpp)
target_compile_definitions(test_amd_gcn_threads PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
foreach(_t gfx1100 gfx1030)
  add_test(NAME test_amd_gcn_threads_${_t} COMMAND test_amd_gcn_threads)
  set_tests_properties(test_amd_gcn_threads_${_t} PROPERTIES ENVIRONMENT "VGPU_TEST_TARGET=${_t}")
endforeach()
# A dispatch while the host has floating-point traps enabled (#605): no SIGFPE, the host environment as it was.
vgpu_unit_test(test_amd_gcn_fp_traps amd/tests/unit/test_gcn_fp_traps.cpp)
target_compile_definitions(test_amd_gcn_fp_traps PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
foreach(_t gfx1100 gfx1030)
  add_test(NAME test_amd_gcn_fp_traps_${_t} COMMAND test_amd_gcn_fp_traps)
  set_tests_properties(test_amd_gcn_fp_traps_${_t} PROPERTIES ENVIRONMENT "VGPU_TEST_TARGET=${_t}")
endforeach()
# A stream's queue (amd/src/hip_queue.hpp): order, the numbering of items, and a waited-for item run on the calling thread
# when the stream is idle.
vgpu_unit_test(test_amd_hip_queue amd/tests/unit/test_hip_queue.cpp)
vgpu_unit_test(test_amd_gcn_idioms amd/tests/unit/test_gcn_idioms.cpp)
target_compile_definitions(test_amd_gcn_idioms PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_unit_test(test_amd_gcn_asm amd/tests/unit/test_gcn_asm.cpp)
target_compile_definitions(test_amd_gcn_asm PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_unit_test(test_amd_gcn_cdna_gaps amd/tests/unit/test_gcn_cdna_gaps.cpp)
target_compile_definitions(test_amd_gcn_cdna_gaps PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# Three bugs other programs ran into (issues #578, #579, #580): a negative scratch offset, a scalar load into VCC, a packed constant zero.
vgpu_unit_test(test_amd_gcn_issues_nov11 amd/tests/unit/test_gcn_issues_nov11.cpp)
target_compile_definitions(test_amd_gcn_issues_nov11 PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# Issue #621: a whole-wave load into accumulation registers the wave had not used yet lost all but the last of them.
vgpu_unit_test(test_amd_gcn_issue621 amd/tests/unit/test_gcn_issue621.cpp)
target_compile_definitions(test_amd_gcn_issue621 PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# A kernel with a dynamic stack gets the device's stack size of scratch (issue #585): the code object and execute, then a HIP launch.
vgpu_unit_test(test_amd_gcn_dyn_stack amd/tests/unit/test_gcn_dyn_stack.cpp)
target_compile_definitions(test_amd_gcn_dyn_stack PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_executable(test_amd_hip_dyn_stack amd/tests/unit/test_hip_dyn_stack.cpp)
target_link_libraries(test_amd_hip_dyn_stack PRIVATE vgpuhip)
target_include_directories(test_amd_hip_dyn_stack PRIVATE tests/framework amd/include)
target_compile_definitions(test_amd_hip_dyn_stack PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME test_amd_hip_dyn_stack COMMAND test_amd_hip_dyn_stack)
set_tests_properties(test_amd_hip_dyn_stack PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1" FAIL_REGULAR_EXPRESSION "FAIL")
# Tensile's module-by-module kernel lookup misses quietly; a kernel in no module is still said (issue #636).
add_executable(test_amd_hip_module_probe amd/tests/unit/test_hip_module_probe.cpp)
target_link_libraries(test_amd_hip_module_probe PRIVATE vgpuhip)
target_include_directories(test_amd_hip_module_probe PRIVATE amd/include)
target_compile_definitions(test_amd_hip_module_probe PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME test_amd_hip_module_probe COMMAND test_amd_hip_module_probe)
set_tests_properties(test_amd_hip_module_probe PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x" FAIL_REGULAR_EXPRESSION "FAIL")
# HIPK (kpack) device code without ROCm: a stub librocm_kpack.so.0 with the five functions hip_api.cpp resolves, on LD_LIBRARY_PATH for one
# run; and the run with no such library, which gets the documented error.
add_library(kpack_stub SHARED amd/tests/unit/kpack_stub.cpp)
set_target_properties(kpack_stub PROPERTIES OUTPUT_NAME rocm_kpack SUFFIX ".so.0" LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/kpack_stub")
add_executable(test_amd_hip_kpack_stub amd/tests/unit/test_hip_kpack_stub.cpp)
target_link_libraries(test_amd_hip_kpack_stub PRIVATE vgpuhip)
target_include_directories(test_amd_hip_kpack_stub PRIVATE amd/include)
add_dependencies(test_amd_hip_kpack_stub kpack_stub)
add_test(NAME test_amd_hip_kpack_stub COMMAND test_amd_hip_kpack_stub with-stub)
set_tests_properties(test_amd_hip_kpack_stub PROPERTIES
  ENVIRONMENT "VGPU_GPU=amd/mi300x;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/kpack_stub;KPACK_STUB_DATA=${CMAKE_SOURCE_DIR}/amd/tests/data"
  FAIL_REGULAR_EXPRESSION "FAIL")
add_test(NAME test_amd_hip_kpack_missing COMMAND test_amd_hip_kpack_stub missing)
set_tests_properties(test_amd_hip_kpack_missing PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x" FAIL_REGULAR_EXPRESSION "FAIL")
# v_div_fmas / v_div_fixup with the clamp bit or an output modifier (issue #613).
vgpu_unit_test(test_amd_gcn_div_clamp amd/tests/unit/test_gcn_div_clamp.cpp)
target_compile_definitions(test_amd_gcn_div_clamp PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The clamp bit of the integer instructions: VOP3b adds and subtracts with a carry out, the 64-bit multiply-adds, and the rest.
vgpu_unit_test(test_amd_gcn_int_clamp amd/tests/unit/test_gcn_int_clamp.cpp)
target_compile_definitions(test_amd_gcn_int_clamp PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# SDWA, DPP and VOP3P modifiers (clamp, output modifier, selects, op_sel, neg) and v_div_scale's clamp, against an RX 6800's results.
vgpu_unit_test(test_amd_gcn_mods amd/tests/unit/test_gcn_mods.cpp)
target_compile_definitions(test_amd_gcn_mods PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# What a 16-bit vector result leaves in the destination's high half (gfx9: zeroed, but the VOP3 multiply-adds; gfx10: kept), against an RX 6800.
vgpu_unit_test(test_amd_gcn_hi16 amd/tests/unit/test_gcn_hi16.cpp)
target_compile_definitions(test_amd_gcn_hi16 PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# Which NaN a gfx1030 float instruction gives (sign, payload, quieting, the invalid-operation NaN), against an RX 6800.
vgpu_unit_test(test_amd_gcn_nan amd/tests/unit/test_gcn_nan.cpp)
target_compile_definitions(test_amd_gcn_nan PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# gfx1030 NaNs in the SDWA, DPP, fmamk/fmaak, packed, double and dot-product forms, against an RX 6800 and an RX 6700 XT.
vgpu_unit_test(test_amd_gcn_nan2 amd/tests/unit/test_gcn_nan2.cpp)
target_compile_definitions(test_amd_gcn_nan2 PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# v_dot2_f32_f16 and v_dot2c_f32_f16 of gfx1030: the exact sum of the two products and the addend rounded once, against an RX 6800 and an RX 6700 XT (#730).
vgpu_unit_test(test_amd_gcn_dot2 amd/tests/unit/test_gcn_dot2.cpp)
target_compile_definitions(test_amd_gcn_dot2 PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_unit_test(test_amd_gcn_abandon amd/tests/unit/test_gcn_abandon.cpp)
target_compile_definitions(test_amd_gcn_abandon PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_unit_test(test_amd_hostcall amd/tests/unit/test_hostcall.cpp)
vgpu_unit_test(test_amd_bundle amd/tests/unit/test_bundle.cpp)
target_compile_definitions(test_amd_bundle PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_unit_test(test_amd_gcn_counters amd/tests/unit/test_gcn_counters.cpp)
target_compile_definitions(test_amd_gcn_counters PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The bytes a lane of an LDS instruction moves, by name, and that every ds_ name the decoder knows is decided.
vgpu_unit_test(test_amd_gcn_memtraffic amd/tests/unit/test_gcn_memtraffic.cpp)
target_compile_definitions(test_amd_gcn_memtraffic PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# LDS bank conflicts against what an RX 6800 and an RX 6700 XT counted, in the model and in the executor.
vgpu_unit_test(test_amd_gcn_lds_banks amd/tests/unit/test_gcn_lds_banks.cpp)
target_compile_definitions(test_amd_gcn_lds_banks PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_unit_test(test_amd_gcn_cache_lines amd/tests/unit/test_gcn_cache_lines.cpp)
target_compile_definitions(test_amd_gcn_cache_lines PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# rocprofiler-sdk's interface from a tool's side: the test is the tool, and
# runs a HIP program through libamdhip64.
add_executable(test_amd_rocprofiler amd/tests/unit/test_rocprofiler.cpp)
target_link_libraries(test_amd_rocprofiler PRIVATE vgpurocprof vgpuhip)
target_include_directories(test_amd_rocprofiler PRIVATE tests/framework amd/include)
target_compile_definitions(test_amd_rocprofiler PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME test_amd_rocprofiler COMMAND test_amd_rocprofiler)
# The arguments of HIP calls in rocprofiler-sdk's records and callbacks, and the table behind them.
add_executable(test_amd_rocprofiler_args amd/tests/unit/test_rocprofiler_args.cpp)
target_link_libraries(test_amd_rocprofiler_args PRIVATE vgpurocprof vgpuhip)
target_include_directories(test_amd_rocprofiler_args PRIVATE tests/framework include amd/include amd/src)
add_test(NAME test_amd_rocprofiler_args COMMAND test_amd_rocprofiler_args)
set_tests_properties(test_amd_rocprofiler_args PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1")
# HIP from a static destructor after exit() has destroyed thread_local
# objects, with the profiler's hooks on, as hipBLASLt does under PyTorch.
add_executable(test_amd_hip_at_exit amd/tests/unit/test_hip_at_exit.cpp)
target_link_libraries(test_amd_hip_at_exit PRIVATE vgpurocprof vgpuhip)
target_include_directories(test_amd_hip_at_exit PRIVATE tests/framework amd/include)
add_test(NAME test_amd_hip_at_exit COMMAND test_amd_hip_at_exit)
# Unregistering a binary takes away its own functions and no other binary's, by the keys the binary kept.
add_executable(test_amd_hip_unregister_binary amd/tests/unit/test_hip_unregister_binary.cpp)
target_link_libraries(test_amd_hip_unregister_binary PRIVATE vgpuhip)
target_include_directories(test_amd_hip_unregister_binary PRIVATE tests/framework amd/include)
add_test(NAME test_amd_hip_unregister_binary COMMAND test_amd_hip_unregister_binary)
set_tests_properties(test_amd_hip_unregister_binary PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1"
  PASS_REGULAR_EXPRESSION "^ok" FAIL_REGULAR_EXPRESSION "FAIL")
# A module the host has no memory for is hipErrorOutOfMemory, not an invalid image.
add_executable(test_amd_hip_module_oom amd/tests/unit/test_hip_module_oom.cpp)
target_link_libraries(test_amd_hip_module_oom PRIVATE vgpuhip)
target_include_directories(test_amd_hip_module_oom PRIVATE tests/framework amd/include)
target_compile_definitions(test_amd_hip_module_oom PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME test_amd_hip_module_oom COMMAND test_amd_hip_module_oom)
set_tests_properties(test_amd_hip_module_oom PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1;VGPU_MEMORY_HOST_RESERVE_MB=1000000000"
  PASS_REGULAR_EXPRESSION "^ok" FAIL_REGULAR_EXPRESSION "FAIL")
# The host refusing to start a stream's thread is an error code, not a terminate.
add_executable(test_amd_hip_thread_refused amd/tests/unit/test_hip_thread_refused.cpp)
target_link_libraries(test_amd_hip_thread_refused PRIVATE vgpuhip)
target_include_directories(test_amd_hip_thread_refused PRIVATE tests/framework amd/include)
add_test(NAME test_amd_hip_thread_refused COMMAND test_amd_hip_thread_refused)
set_tests_properties(test_amd_hip_thread_refused PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1"
  PASS_REGULAR_EXPRESSION "^(ok|SKIP)" FAIL_REGULAR_EXPRESSION "FAIL|terminate")
# An event recorded on a stream with nothing in it is taken on the calling thread.
add_executable(test_amd_hip_event_inline amd/tests/unit/test_hip_event_inline.cpp)
target_link_libraries(test_amd_hip_event_inline PRIVATE vgpuhip)
target_include_directories(test_amd_hip_event_inline PRIVATE tests/framework amd/include)
add_test(NAME test_amd_hip_event_inline COMMAND test_amd_hip_event_inline)
set_tests_properties(test_amd_hip_event_inline PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1"
  PASS_REGULAR_EXPRESSION "^ok" FAIL_REGULAR_EXPRESSION "FAIL|terminate")
# A large hipMemcpy between device buffers goes chunk to chunk, with no buffer for the row; every byte arrives, overlaps stay memmoves.
add_executable(test_amd_hip_d2d_direct amd/tests/unit/test_hip_d2d_direct.cpp)
target_link_libraries(test_amd_hip_d2d_direct PRIVATE vgpuhip)
target_include_directories(test_amd_hip_d2d_direct PRIVATE tests/framework amd/include)
add_test(NAME test_amd_hip_d2d_direct COMMAND test_amd_hip_d2d_direct)
set_tests_properties(test_amd_hip_d2d_direct PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1"
  PASS_REGULAR_EXPRESSION "^ok" FAIL_REGULAR_EXPRESSION "FAIL|terminate")
# A small asynchronous copy or fill on a stream with nothing in it is done on the calling thread.
add_executable(test_amd_hip_async_inline amd/tests/unit/test_hip_async_inline.cpp)
target_link_libraries(test_amd_hip_async_inline PRIVATE vgpuhip)
target_include_directories(test_amd_hip_async_inline PRIVATE tests/framework amd/include)
add_test(NAME test_amd_hip_async_inline COMMAND test_amd_hip_async_inline)
set_tests_properties(test_amd_hip_async_inline PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1"
  PASS_REGULAR_EXPRESSION "^ok" FAIL_REGULAR_EXPRESSION "FAIL|terminate")
# A call a profiler may time reads the clock for its start only when one is attached (counted through a clock_gettime of the test's own).
add_executable(test_amd_hip_profile_clock amd/tests/unit/test_hip_profile_clock.cpp)
target_link_libraries(test_amd_hip_profile_clock PRIVATE vgpuhip vgpu)
target_include_directories(test_amd_hip_profile_clock PRIVATE amd/include)
set_target_properties(test_amd_hip_profile_clock PROPERTIES ENABLE_EXPORTS ON)
add_test(NAME test_amd_hip_profile_clock COMMAND test_amd_hip_profile_clock)
set_tests_properties(test_amd_hip_profile_clock PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1"
  PASS_REGULAR_EXPRESSION "^ok" FAIL_REGULAR_EXPRESSION "FAIL|terminate")
# A device's properties are made at the first question and kept: each ordinal answers for itself, as the full structure says.
add_executable(test_amd_hip_props_cache amd/tests/unit/test_hip_props_cache.cpp)
target_link_libraries(test_amd_hip_props_cache PRIVATE vgpuhip)
add_test(NAME test_amd_hip_props_cache COMMAND test_amd_hip_props_cache)
set_tests_properties(test_amd_hip_props_cache PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1"
  PASS_REGULAR_EXPRESSION "^ok" FAIL_REGULAR_EXPRESSION "FAIL|terminate")
# A synchronization gives back what the stream-ordered pools keep beyond their release thresholds.
add_executable(test_amd_hip_pool_sync amd/tests/unit/test_hip_pool_sync.cpp)
target_link_libraries(test_amd_hip_pool_sync PRIVATE vgpuhip)
target_include_directories(test_amd_hip_pool_sync PRIVATE tests/framework amd/include)
add_test(NAME test_amd_hip_pool_sync COMMAND test_amd_hip_pool_sync)
set_tests_properties(test_amd_hip_pool_sync PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1"
  PASS_REGULAR_EXPRESSION "^ok" FAIL_REGULAR_EXPRESSION "FAIL|terminate")
set_tests_properties(test_amd_hip_at_exit PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1"
  PASS_REGULAR_EXPRESSION "ok HIP from a static destructor" FAIL_REGULAR_EXPRESSION "FAIL|ERROR: AddressSanitizer|malloc|double free|corrupted")
set_tests_properties(test_amd_rocprofiler PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1")
# PC sampling (host-trap method, interval in instructions): the test is the
# tool; run with every instruction sampled and with every fifth.
add_executable(test_amd_rocprofiler_pcsampling amd/tests/unit/test_rocprofiler_pcsampling.cpp)
target_link_libraries(test_amd_rocprofiler_pcsampling PRIVATE vgpurocprof vgpuhip)
target_include_directories(test_amd_rocprofiler_pcsampling PRIVATE tests/framework amd/include)
target_compile_definitions(test_amd_rocprofiler_pcsampling PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
foreach(interval 1 5)
  add_test(NAME test_amd_rocprofiler_pcsampling_${interval} COMMAND test_amd_rocprofiler_pcsampling)
  set_tests_properties(test_amd_rocprofiler_pcsampling_${interval} PROPERTIES
    ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1;VGPU_TEST_PCS_INTERVAL=${interval}")
endforeach()
# ROCm SMI and AMD SMI each carry the simulator's core, by design; a test that loads both is an ODR violation
# to a sanitizer build (as in nvidia/tests/e2e/run_lib_check.sh). Leak detection stays on.
set(VGPU_SAN_ODR_OFF "ASAN_OPTIONS=detect_leaks=1:detect_odr_violation=0")
# ROCm SMI's answers to RCCL, from RCCL's side, on Instinct and Radeon GPUs.
add_executable(test_amd_rocm_smi amd/tests/unit/test_rocm_smi.cpp)
target_link_libraries(test_amd_rocm_smi PRIVATE vgpursmi vgpuamdsmi vgpuhip)
target_include_directories(test_amd_rocm_smi PRIVATE tests/framework)
add_test(NAME test_amd_rocm_smi COMMAND test_amd_rocm_smi)
# Each with a machine of its own: the library reads the machine's telemetry,
# which another process's simulated GPUs would join.
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/telemetry-rocm-smi" "${CMAKE_BINARY_DIR}/telemetry-rocm-smi-radeon")
set_tests_properties(test_amd_rocm_smi PROPERTIES ENVIRONMENT
  "VGPU_GPU=amd/mi300x;VGPU_DEVICE_COUNT=2;VGPU_QUIET=1;VGPU_TELEMETRY_PATH=${CMAKE_BINARY_DIR}/telemetry-rocm-smi;${VGPU_SAN_ODR_OFF}")
add_test(NAME test_amd_rocm_smi_radeon COMMAND test_amd_rocm_smi)
set_tests_properties(test_amd_rocm_smi_radeon PROPERTIES ENVIRONMENT
  "VGPU_GPU=amd/rx7900xtx;VGPU_DEVICE_COUNT=2;VGPU_QUIET=1;VGPU_TELEMETRY_PATH=${CMAKE_BINARY_DIR}/telemetry-rocm-smi-radeon;${VGPU_SAN_ODR_OFF}")
add_executable(test_amd_amd_smi amd/tests/unit/test_amd_smi.cpp)
target_link_libraries(test_amd_amd_smi PRIVATE vgpuamdsmi vgpu)
target_include_directories(test_amd_amd_smi PRIVATE tests/framework amd/include)
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/telemetry-amd-smi" "${CMAKE_BINARY_DIR}/telemetry-amd-smi-radeon")
add_test(NAME test_amd_amd_smi COMMAND test_amd_amd_smi)
set_tests_properties(test_amd_amd_smi PROPERTIES ENVIRONMENT
  "VGPU_GPU=amd/mi300x;VGPU_DEVICE_COUNT=2;VGPU_QUIET=1;VGPU_TELEMETRY_PATH=${CMAKE_BINARY_DIR}/telemetry-amd-smi")
add_test(NAME test_amd_amd_smi_radeon COMMAND test_amd_amd_smi)
set_tests_properties(test_amd_amd_smi_radeon PROPERTIES ENVIRONMENT
  "VGPU_GPU=amd/rx7900xtx;VGPU_DEVICE_COUNT=2;VGPU_QUIET=1;VGPU_TELEMETRY_PATH=${CMAKE_BINARY_DIR}/telemetry-amd-smi-radeon")
# What ROCm Validation Suite asks AMD SMI (clock levels, temperature, power, energy,
# ECC) on every other profile: the sensors and counters follow each one's class.
foreach(_g mi250x mi325x mi350x mi455x rx6900xt rx6800 rx6700xt rx9070xt)
  file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/telemetry-amd-smi-rvs-${_g}")
  add_test(NAME test_amd_amd_smi_rvs_${_g} COMMAND test_amd_amd_smi rvs)
  set_tests_properties(test_amd_amd_smi_rvs_${_g} PROPERTIES ENVIRONMENT
    "VGPU_GPU=amd/${_g};VGPU_DEVICE_COUNT=2;VGPU_QUIET=1;VGPU_TELEMETRY_PATH=${CMAKE_BINARY_DIR}/telemetry-amd-smi-rvs-${_g}")
endforeach()
# vLLM, unmodified, generating on a simulated MI300X what the CPU generates
# (VGPU_VLLM_PYTHON: a Python with vLLM for ROCm; skips without one).
add_test(NAME amd_vllm COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_vllm_amd.sh amd/mi300x)
set_tests_properties(amd_vllm PROPERTIES DEPENDS "vgpuhip;vgpuamdsmi;vgpursmi" RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 5400)
# And as vLLM runs by default: torch.compile and CUDA graphs (piecewise and full,
# batch sizes 1 and 2), two prompts generated together.
add_test(NAME amd_vllm_graphs COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_vllm_amd.sh amd/mi300x)
set_tests_properties(amd_vllm_graphs PROPERTIES DEPENDS "vgpuhip;vgpuamdsmi;vgpursmi" RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_VLLM_MODE=graphs" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 5400)
# And sharded over two simulated GPUs (tensor parallelism), the all-reduces
# inside the captured graphs.
add_test(NAME amd_vllm_graphs_tp2 COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_vllm_amd.sh amd/mi300x)
set_tests_properties(amd_vllm_graphs_tp2 PROPERTIES DEPENDS "vgpuhip;vgpuamdsmi;vgpursmi" RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_VLLM_MODE=graphs;VGPU_VLLM_TP=2" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 5400)
add_test(NAME amd_amdsmi_python COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_amdsmi_python.sh)
set_tests_properties(amd_amdsmi_python PROPERTIES DEPENDS vgpuamdsmi
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 300)
add_test(NAME amd_rocprofiler_abi COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rocprofiler_abi.sh)
add_test(NAME amd_rocprofiler_pcsampling COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rocprofiler_pcsampling.sh)
set_tests_properties(amd_rocprofiler_pcsampling PROPERTIES DEPENDS "vgpuhip;vgpurocprof"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
# AMD's ROCm Validation Suite, unmodified (skips without an rvs binary or an isolated session).
add_test(NAME amd_rvs COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rvs.sh)
set_tests_properties(amd_rvs PROPERTIES DEPENDS "vgpu_cli;vgpuhip;vgpuamdsmi;vgpursmi"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 900)
add_test(NAME amd_rocprofv3 COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rocprofv3.sh)
set_tests_properties(amd_rocprofv3 PROPERTIES DEPENDS "vgpu_cli;vgpurocprof"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 600)
# The AMD benchmark workloads' instruction counters (tools/bench-amd): counts, never times, on the simulated
# MI300X and RX 6800, against tools/bench-amd/expected. An interpreter change that alters a counter fails here.
add_test(NAME bench_amd_counters COMMAND ${CMAKE_SOURCE_DIR}/tools/bench-amd/run_bench_check.sh)
set_tests_properties(bench_amd_counters PROPERTIES DEPENDS "vgpu_cli;vgpurocprof"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "SKIP:" TIMEOUT 600)
# The same with runs of tier instructions run as blocks (VGPU_AMD_BLOCKS=1): every workload still checks its own results, and the counts
# are the ones of the expected file.
add_test(NAME bench_amd_counters_blocks COMMAND ${CMAKE_SOURCE_DIR}/tools/bench-amd/run_bench_check.sh)
set_tests_properties(bench_amd_counters_blocks PROPERTIES DEPENDS "vgpu_cli;vgpurocprof"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_BENCH_AMD_ENV=VGPU_AMD_BLOCKS=1" SKIP_REGULAR_EXPRESSION "SKIP:" TIMEOUT 600)

vgpu_unit_test(test_amd_hip_abi amd/tests/unit/test_hip_abi.cpp)
# HIP's grid sizes for every AMD profile, one process each (the runtime takes
# its GPU from VGPU_GPU once).
add_executable(test_amd_hip_grid amd/tests/unit/test_hip_grid.cpp)
target_link_libraries(test_amd_hip_grid PRIVATE vgpuhip vgpu)
target_include_directories(test_amd_hip_grid PRIVATE tests/framework amd/include)
foreach(_p IN LISTS VGPU_PROFILES)
  if(_p MATCHES "^amd/")
    string(REPLACE "amd/" "" _n "${_p}")
    add_test(NAME test_amd_hip_grid_${_n} COMMAND test_amd_hip_grid)
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/telemetry-hip-grid-${_n}")
    set_tests_properties(test_amd_hip_grid_${_n} PROPERTIES ENVIRONMENT
      "VGPU_GPU=${_p};VGPU_QUIET=1;VGPU_TELEMETRY_PATH=${CMAKE_BINARY_DIR}/telemetry-hip-grid-${_n}")
  endif()
endforeach()

# The AMD runtime calls the gap register listed as refused (HSA waits, shared signals, migration,
# release notices, the deprecated code object calls; hipLink*, device malloc, capture refusals,
# sRGB over linear memory), each on a runtime of its own: the process holds one GPU.
add_executable(test_amd_runtime_gaps amd/tests/unit/test_amd_runtime_gaps.cpp)
target_link_libraries(test_amd_runtime_gaps PRIVATE vgpuhip vgpu)
target_include_directories(test_amd_runtime_gaps PRIVATE tests/framework amd/include)
target_compile_definitions(test_amd_runtime_gaps PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME test_amd_runtime_gaps COMMAND test_amd_runtime_gaps)
set_tests_properties(test_amd_runtime_gaps PROPERTIES ENVIRONMENT "VGPU_GPU=amd/mi300x;VGPU_QUIET=1")
add_test(NAME test_amd_runtime_gaps_radeon COMMAND test_amd_runtime_gaps)
set_tests_properties(test_amd_runtime_gaps_radeon PROPERTIES ENVIRONMENT "VGPU_GPU=amd/rx7900xtx;VGPU_QUIET=1")

# rocprofiler-sdk on the Radeon cards rocprofv3 was run on (amd/docs/rocprofiler.md): the agent as KFD counts it,
# the kernels' register counts, which copies are DMA copies, and the ids of allocation records. One process each
# (the runtime takes its GPU from VGPU_GPU once); the RX 6700 XT runs gfx1030 code under HSA_OVERRIDE_GFX_VERSION,
# as on the card.
add_executable(test_amd_rocprofiler_rdna amd/tests/unit/test_rocprofiler_rdna.cpp)
target_link_libraries(test_amd_rocprofiler_rdna PRIVATE vgpurocprof vgpuhip)
target_include_directories(test_amd_rocprofiler_rdna PRIVATE tests/framework amd/include)
target_compile_definitions(test_amd_rocprofiler_rdna PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME test_amd_rocprofiler_rx6800 COMMAND test_amd_rocprofiler_rdna)
set_tests_properties(test_amd_rocprofiler_rx6800 PROPERTIES ENVIRONMENT "VGPU_GPU=amd/rx6800;VGPU_QUIET=1")
add_test(NAME test_amd_rocprofiler_rx6700xt COMMAND test_amd_rocprofiler_rdna)
set_tests_properties(test_amd_rocprofiler_rx6700xt PROPERTIES
  ENVIRONMENT "VGPU_GPU=amd/rx6700xt;HSA_OVERRIDE_GFX_VERSION=10.3.0;VGPU_QUIET=1")
# What rocprofv3 recorded for small HIP programs on a real RX 6800 and an RX 6700 XT, compared with
# what it records on the simulated card. Skips where there is no ROCm with rocprofv3 and hipcc.
foreach(_case vecadd memset_d2d copies streams_events graph async_alloc markers markers_control geometry args
        runtime_kernels scratch first_calls graph_sizes async_sizes)
  add_test(NAME amd_rocprof_${_case} COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rocprof_case.sh ${_case})
  set_tests_properties(amd_rocprof_${_case} PROPERTIES DEPENDS "vgpu_cli;vgpurocprof"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
  add_test(NAME amd_rocprof_${_case}_rx6700xt
    COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rocprof_case.sh ${_case} --gpu rx6700xt)
  set_tests_properties(amd_rocprof_${_case}_rx6700xt PROPERTIES DEPENDS "vgpu_cli;vgpurocprof"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
endforeach()

# The agent in every field, the files rocprofv3 writes besides results.json, and the counters a Radeon card offers
# (amd/docs/rocprofiler.md), each compared with what the real cards printed.
foreach(_gpu rx6800 rx6700xt)
  foreach(_script agents outputs counters)
    if(_script STREQUAL "agents")
      set(_cmd ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rocprof_case.sh agents --gpu ${_gpu})
    else()
      set(_cmd ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rocprof_${_script}.sh --gpu ${_gpu})
    endif()
    add_test(NAME amd_rocprof_${_script}_${_gpu} COMMAND ${_cmd})
    set_tests_properties(amd_rocprof_${_script}_${_gpu} PROPERTIES DEPENDS "vgpu_cli;vgpurocprof"
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
  endforeach()
endforeach()

# The host-memory guard seen from a HIP program: a reserve no host can meet makes every real chunk
# of device memory an out-of-memory error (hipErrorOutOfMemory), not a crash.
add_executable(test_amd_hip_host_guard amd/tests/unit/test_hip_host_guard.cpp)
target_link_libraries(test_amd_hip_host_guard PRIVATE vgpuhip)
target_include_directories(test_amd_hip_host_guard PRIVATE tests/framework amd/include)
add_test(NAME test_amd_hip_host_guard COMMAND test_amd_hip_host_guard)
set_tests_properties(test_amd_hip_host_guard PROPERTIES ENVIRONMENT
  "VGPU_GPU=amd/mi300x;VGPU_QUIET=1;VGPU_MEMORY_HOST_RESERVE_MB=1000000000")

vgpu_unit_test(test_amd_hipcc_ops amd/tests/unit/test_hipcc_ops.cpp)
target_compile_definitions(test_amd_hipcc_ops PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

vgpu_unit_test(test_amd_hipcc_mfma amd/tests/unit/test_hipcc_mfma.cpp)
target_compile_definitions(test_amd_hipcc_mfma PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# A stack slot an unoptimized wave32 kernel stores through the private segment buffer and loads through a flat pointer
# (amd/tests/hipcc/scratch_flat.cpp, -O0, gfx1030): the buffer's index stride is the wave's size.
vgpu_unit_test(test_amd_hipcc_scratch_flat amd/tests/unit/test_hipcc_scratch_flat.cpp)
target_compile_definitions(test_amd_hipcc_scratch_flat PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# The opt-in rule for gfx90a's binary16 and bfloat16 matrix instructions, what the FTTN paper's summary of an MI250X reads as
# (subnormals as zero, a binary32 rounding after every product): the paper's ten tests as fixed vectors and its motivating GEMM, on
# and off; gfx942 unchanged; and once more with VGPU_MFMA_CDNA2=fttn in the environment, the switch a user has (docs/matrix-numerics.md).
vgpu_unit_test(test_amd_cdna2_matrix amd/tests/unit/test_cdna2_matrix.cpp)
target_compile_definitions(test_amd_cdna2_matrix PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME test_amd_cdna2_matrix_switched_on COMMAND test_amd_cdna2_matrix)
set_tests_properties(test_amd_cdna2_matrix_switched_on PROPERTIES ENVIRONMENT "VGPU_MFMA_CDNA2=fttn")
# The opt-in models of AMD's matrix cores by Khattak, Mikaitis and Graziani (arXiv 2609.14845; amd/src/mfma_models.hpp): the port against a
# second writing of the MATLAB models (tools/mfma-models/model_ref.py) on pinned vectors, a few worked by hand, the 16x16x16 binary16 and
# bfloat16 instructions of gfx90a and gfx942 on both paths with the switch on and off; the paper's own directed vectors
# (amd/tests/data/mfma_models/paper_directed.txt) through the functions and the instructions; and once more with VGPU_MFMA_MODEL=khattak set.
vgpu_unit_test(test_amd_mfma_models amd/tests/unit/test_mfma_models.cpp)
target_compile_definitions(test_amd_mfma_models PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_include_directories(test_amd_mfma_models PRIVATE amd/src)
add_test(NAME test_amd_mfma_models_switched_on COMMAND test_amd_mfma_models)
set_tests_properties(test_amd_mfma_models_switched_on PROPERTIES ENVIRONMENT "VGPU_MFMA_MODEL=khattak")
# An MI350X's v_mfma_f32_16x16x16_f16 as recorded on a card (#730; amd/tests/data/card/mi350x/matrix): the CDNA3 model gives the card's word on every vector,
# which is why gfx950's binary16 K = 16 form sums as that model by default (VGPU_MFMA_MODEL=double turns it off).
vgpu_unit_test(test_amd_cdna3_card_matrix amd/tests/unit/test_cdna3_card_matrix.cpp)
target_compile_definitions(test_amd_cdna3_card_matrix PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_include_directories(test_amd_cdna3_card_matrix PRIVATE amd/src)

vgpu_unit_test(test_amd_gcn_globals amd/tests/unit/test_gcn_globals.cpp)
target_compile_definitions(test_amd_gcn_globals PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# How a kernel learns the shape of the grid it is part of.
vgpu_unit_test(test_amd_gcn_grid amd/tests/unit/test_gcn_grid.cpp)
target_compile_definitions(test_amd_gcn_grid PRIVATE VGPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
vgpu_unit_test(test_robustness)
target_include_directories(test_robustness PRIVATE nvidia/src)
target_sources(test_robustness PRIVATE nvidia/src/fatbin.cpp nvidia/src/fatbin_sass.cpp)
target_link_libraries(test_robustness PRIVATE ${CMAKE_DL_LIBS})
# Which cubin the driver picks from a fatbin: sm_XYa SASS runs on XY alone, so
# a B300 (10.3) or Vera Rubin (10.7) falls back to the fatbin's PTX.
vgpu_unit_test(test_pick_cubin)
target_include_directories(test_pick_cubin PRIVATE nvidia/src)
target_sources(test_pick_cubin PRIVATE nvidia/src/fatbin.cpp nvidia/src/fatbin_sass.cpp)
target_link_libraries(test_pick_cubin PRIVATE ${CMAKE_DL_LIBS})
# The PTX linker (-rdc builds, nvJitLink) and the fatbin writer and container
# readers (nvFatbin, nvJitLink's object and library inputs), with no toolkit.
vgpu_unit_test(test_ptx_link)
target_include_directories(test_ptx_link PRIVATE nvidia/src)
target_sources(test_ptx_link PRIVATE nvidia/src/fatbin.cpp nvidia/src/ptx_link.cpp)
target_link_libraries(test_ptx_link PRIVATE ${CMAKE_DL_LIBS})
vgpu_unit_test(test_fatbin_zstd_threads)
target_include_directories(test_fatbin_zstd_threads PRIVATE nvidia/src)
target_sources(test_fatbin_zstd_threads PRIVATE nvidia/src/fatbin.cpp)
target_link_libraries(test_fatbin_zstd_threads PRIVATE ${CMAKE_DL_LIBS})

# The C harness: an "external application" built with a plain C compiler
# against the documented ABI only (vgpu_cuda.h + libvgpucuda.so).
add_executable(vector_add_driver nvidia/tests/c_harness/vector_add_driver.c)
target_include_directories(vector_add_driver PRIVATE nvidia/include)
target_link_libraries(vector_add_driver PRIVATE vgpucuda)
target_include_directories(vector_add_driver PRIVATE include)
add_test(NAME c_harness_vector_add COMMAND vector_add_driver)
set_tests_properties(c_harness_vector_add PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/h100")
# The JIT linker taking libcudadevrt.a (CU_JIT_INPUT_LIBRARY), as LuisaCompute's CUDA backend links it,
# and a kernel that launches a kernel running after the link.
add_executable(link_devrt nvidia/tests/c_harness/link_devrt.c)
target_include_directories(link_devrt PRIVATE nvidia/include)
target_link_libraries(link_devrt PRIVATE vgpucuda)
add_test(NAME c_harness_link_devrt COMMAND link_devrt)
set_tests_properties(c_harness_link_devrt PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/h100")
# An .extern .global variable nothing in the module defines is zeroed storage the host can write, as the real driver
# makes it (PoCL's CUDA backend declares its work offset that way), and one the module does define stays one variable.
add_executable(extern_global nvidia/tests/c_harness/extern_global.c)
target_include_directories(extern_global PRIVATE nvidia/include)
target_link_libraries(extern_global PRIVATE vgpucuda)
add_test(NAME c_harness_extern_global COMMAND extern_global)
set_tests_properties(c_harness_extern_global PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/h100")

# PTX the driver takes or refuses -- ld.weak, 70,000 declared registers, the JIT error log, a .version too
# new, malformed input to cuLinkAddData -- and the NVRTC floating-point options, each as an RTX 3060 does.
add_executable(ptx_driver_jit nvidia/tests/c_harness/ptx_driver_jit.c)
target_include_directories(ptx_driver_jit PRIVATE nvidia/include include)
target_link_libraries(ptx_driver_jit PRIVATE vgpucuda ${CMAKE_DL_LIBS})
if(TARGET vgpunvrtc)
  add_test(NAME c_harness_ptx_driver_jit COMMAND ptx_driver_jit $<TARGET_FILE:vgpunvrtc>)
  set_tests_properties(c_harness_ptx_driver_jit PROPERTIES DEPENDS vgpunvrtc)
else()
  add_test(NAME c_harness_ptx_driver_jit COMMAND ptx_driver_jit)
endif()
set_tests_properties(c_harness_ptx_driver_jit PROPERTIES
  ENVIRONMENT "VGPU_GPU=nvidia/h100;VGPU_NVRTC=nvcc;VGPU_QUIET=1")

# The register C API for bring-up software (vgpu_regs.h), and a plain C
# program against it.
add_library(vgpuregs SHARED src/capi/regs_capi.cpp)
target_link_libraries(vgpuregs PRIVATE vgpu)
# Only the C API is exported: the engine inside stays the library's own.
target_link_options(vgpuregs PRIVATE -Wl,--exclude-libs,ALL)
set_target_properties(vgpuregs PROPERTIES SOVERSION 1 VERSION 1.0)
add_executable(regs_capi tests/c_harness/regs_capi.c)
target_include_directories(regs_capi PRIVATE include)
target_link_libraries(regs_capi PRIVATE vgpuregs)
add_test(NAME c_harness_regs COMMAND regs_capi)
set_tests_properties(c_harness_regs PROPERTIES ENVIRONMENT
  "VGPU_GPU=amd/mi300x;VGPU_TELEMETRY_PATH=${CMAKE_BINARY_DIR}/test-state/regs-capi;VGPU_STATE_DIR=${CMAKE_BINARY_DIR}/test-state/regs-capi")

# nvidia-smi's table is scraped positionally by real tooling, so its geometry
# is pinned against a physical driver's output rather than left to drift.
add_test(NAME smi_format COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_smi_format.sh)
set_tests_properties(smi_format PROPERTIES ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}")
add_test(NAME smi_queries COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_smi_queries.sh)
set_tests_properties(smi_queries PROPERTIES ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}")
# NVRTC through the toolkit's real libnvrtc from a pip wheel (PyTorch's jiterator): its builtins library
# lives beside it, on no search path. Needs no nvcc and no GPU; skips without the wheel.
add_test(NAME nvrtc_builtins COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvrtc_builtins.sh)
set_tests_properties(nvrtc_builtins PROPERTIES DEPENDS vgpunvrtc SKIP_REGULAR_EXPRESSION "^SKIP:"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 60)
# The rest of the command-line surface scripts drive: nvidia-smi's -d, -x, -h,
# loops and field checks, the drop-in scripts, rocm-smi's own flags; vgpu
# shell's defaults, identity, flag checks and exit status; and the exit codes
# of test --matrix. Each check is a bug that shipped.
# Reliability faults injected with `vgpu fault`, read back through every surface
# a health tool uses: nvidia-smi fields, the table, rocm-smi, and nvidia-smi -p.
add_test(NAME fault_cli COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_fault_cli.sh)
set_tests_properties(fault_cli PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 120)
# A HIP program, linked against the shim, running a kernel on a simulated AMD GPU.
add_test(NAME amd_hip COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hip.sh)
set_tests_properties(amd_hip PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 300)
# A program built by hipcc -- device code inside the executable, chevron
# launches, the real headers' structures -- run unmodified on the shim.
# The decoder against every instruction rocBLAS carries for gfx942, where
# ROCm with rocBLAS is installed. Minutes, not seconds.
add_test(NAME amd_rocblas_disasm COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rocblas_disasm.sh)
set_tests_properties(amd_rocblas_disasm PROPERTIES DEPENDS test_amd_gcn
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# Programs built by each current ROCm release (6.4, 7.0, 7.1, 7.2, 7.2.4, 7.14.0, 7.14.1, 10.0 to 10.2), run on the shim.
add_test(NAME amd_rocm_versions COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rocm_versions.sh)
set_tests_properties(amd_rocm_versions PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
# The calls ROCm 7.14, TheRock and 10.x added, under their version nodes (no ROCm needed).
add_test(NAME amd_hip_new_symbols COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hip_new_symbols.sh)
set_tests_properties(amd_hip_new_symbols PROPERTIES DEPENDS "vgpuhip;vgpuamdsmi"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 120)
# The HSA and AMD SMI functions those releases added, and librocm_smi64 under both names (no ROCm needed).
add_test(NAME amd_hsa_smi_new COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hsa_smi_new.sh)
set_tests_properties(amd_hsa_smi_new PROPERTIES DEPENDS "vgpuhip;vgpuamdsmi;vgpursmi"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 120)
# hipBLAS and MIOpen of the ROCm release installed (any of 7.2.x to 10.2), the smallest program of each.
add_test(NAME amd_rocm_libraries_new COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rocm_libraries_new.sh)
set_tests_properties(amd_rocm_libraries_new PROPERTIES DEPENDS "vgpuhip;vgpu_cli"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# The AMD matrix-core probe a rented card runs (#730), built by a ROCm hipcc and run on five simulated cards: its verdict must be the simulator's rule.
add_test(NAME amd_matrix_probe COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_amd_matrix_probe.sh)
set_tests_properties(amd_matrix_probe PROPERTIES DEPENDS "vgpuhip;vgpu_cli"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 900)
# AMD's rocBLAS, unmodified, where ROCm with rocBLAS is installed.
add_test(NAME amd_rocblas COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_rocblas.sh)
set_tests_properties(amd_rocblas PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
# OpenMP target offloading (LLVM's libomptarget, whose AMD plugin drives the HSA
# runtime directly), built by ROCm's amdclang++ for every simulated GPU's ISA.
add_test(NAME amd_openmp COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_openmp.sh)
set_tests_properties(amd_openmp PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# OpenCL (ROCm's runtime and compiler library over the simulator's HSA runtime)
# on every simulated GPU.
add_test(NAME amd_opencl COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_opencl.sh)
set_tests_properties(amd_opencl PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# AMD's hipFFT, hipRAND, hipSOLVER and hipSPARSE, unmodified, where ROCm with
# them is installed or PyTorch's ROCm wheel is.
add_test(NAME amd_libraries COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_libraries.sh)
set_tests_properties(amd_libraries PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1500)
# PyTorch's ROCm build, unmodified, where a Python with it is installed
# (VGPU_TORCH_PYTHON, or a venv under ~/.local/share/torch-rocm*).
add_test(NAME amd_pytorch COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh)
# Alone: it is the heaviest test there is, and the machines are shared.
set_tests_properties(amd_pytorch PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# And on gfx90a (MI250X, one of its two dies), which numbers its matrix
# instructions otherwise and keeps a few gfx940 dropped.
add_test(NAME amd_pytorch_mi250x COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh check.py 20 1 amd/mi250x)
set_tests_properties(amd_pytorch_mi250x PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# And on gfx950 (MI350X), whose kernels are PyTorch's and the libraries' own
# builds for it.
add_test(NAME amd_pytorch_mi350x COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh check.py 20 1 amd/mi350x)
set_tests_properties(amd_pytorch_mi350x PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# And on an MI325X: the MI300X's die with more memory, and its own profile.
add_test(NAME amd_pytorch_mi325x COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh check.py 20 1 amd/mi325x)
set_tests_properties(amd_pytorch_mi325x PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# hipSPARSELt's 2:4 sparse GEMMs, from the same wheel: its kernels prune,
# compress and multiply with the sparse matrix instructions, gfx942's and
# gfx950's (whose B layout differs), checked against the host's product.
add_test(NAME amd_hipsparselt COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hipsparselt.sh amd/mi300x)
set_tests_properties(amd_hipsparselt PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
add_test(NAME amd_hipsparselt_mi350x COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hipsparselt.sh amd/mi350x)
set_tests_properties(amd_hipsparselt_mi350x PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
# The kernel debugger (vgpu debug), driven by a file of commands.
add_test(NAME amd_debugger COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_debugger.sh)
set_tests_properties(amd_debugger PROPERTIES DEPENDS "vgpu_cli;vgpuhip"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 300)
# And on an RDNA3 consumer card (gfx1100, wave32 and wave64 kernels, WMMA).
add_test(NAME amd_pytorch_rx7900xtx COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh check.py 20 1 amd/rx7900xtx)
set_tests_properties(amd_pytorch_rx7900xtx PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# And on an RDNA4 consumer card (gfx1201: its own memory encodings, WMMA
# layout, OCP fp8).
add_test(NAME amd_pytorch_rx9070xt COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh check.py 20 1 amd/rx9070xt)
set_tests_properties(amd_pytorch_rx9070xt PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# And on an RDNA2 consumer card (gfx1030: gfx10's encodings, no matrix
# instructions, fp8 refused).
add_test(NAME amd_pytorch_rx6900xt COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh check.py 20 1 amd/rx6900xt)
set_tests_properties(amd_pytorch_rx6900xt PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# And on a gfx1031 card (Navi 22, the RX 6700 XT): the same instruction set as gfx1030 under a target
# name of its own. PyTorch's wheels carry no gfx1031 kernels, so, as on the card, it runs with
# HSA_OVERRIDE_GFX_VERSION=10.3.0 and loads the gfx1030 ones.
add_test(NAME amd_pytorch_rx6700xt COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh check.py 20 1 amd/rx6700xt)
set_tests_properties(amd_pytorch_rx6700xt PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};HSA_OVERRIDE_GFX_VERSION=10.3.0" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# torch.compile's Triton kernels, and one written by hand, compiled and loaded
# at run time.
add_test(NAME amd_pytorch_compile COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh compile.py 9 1)
set_tests_properties(amd_pytorch_compile PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 3600)
# And on gfx950, whose Triton kernels use instructions the others' do not
# (v_maximum3_f32 for a relu, buffer loads into LDS).
add_test(NAME amd_pytorch_compile_mi350x COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh compile.py 9 1 amd/mi350x)
set_tests_properties(amd_pytorch_compile_mi350x PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 3600)
# CUDA graphs (HIP graphs): a model's launches, copies and events recorded by
# stream capture and replayed, as vLLM's decode step and torch.compile's
# "reduce-overhead" mode do; on every generation the simulator has.
foreach(_g mi300x mi350x mi250x rx7900xtx rx9070xt)
  set(_name amd_pytorch_graphs)
  if(NOT _g STREQUAL "mi300x")
    set(_name amd_pytorch_graphs_${_g})
  endif()
  add_test(NAME ${_name} COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh graphs.py 17 1 amd/${_g})
  set_tests_properties(${_name} PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
endforeach()
# Triton's AMD backend on hand-written kernels (amd/tests/pytorch/triton_kernels.py):
# MFMA or WMMA in each input type, attention, reductions, atomics. The number
# of checks depends on the device: fp8 products on gfx942 (two more) and gfx950
# (two more, the MX-scaled product, and 18 MX-scaled ones of several blocks of K).
foreach(_g mi300x:20 mi350x:42 mi250x:18 rx7900xtx:18 rx9070xt:18)
  string(REPLACE ":" ";" _p ${_g})
  list(GET _p 0 _gpu)
  list(GET _p 1 _count)
  add_test(NAME amd_pytorch_triton_${_gpu} COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh triton_kernels.py ${_count} 1 amd/${_gpu})
  set_tests_properties(amd_pytorch_triton_${_gpu} PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
endforeach()
# Triton's asynchronous copies on gfx950 (global memory to LDS without
# registers: buffer_load_* with the LDS bit), which it uses when asked to.
add_test(NAME amd_pytorch_triton_async_copy_mi350x COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh triton_kernels.py 42 1 amd/mi350x)
set_tests_properties(amd_pytorch_triton_async_copy_mi350x PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};TRITON_HIP_USE_ASYNC_COPY=1" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# Whole models (amd/tests/pytorch/models.py): a GPT trained with a schedule and
# generating with a KV cache, a ResNet, an LSTM, a U-Net, a vision transformer,
# mixture of experts, a recommender, mixed precision, activation checkpointing
# and a checkpoint read back on the host; on gfx942 and on gfx950.
add_test(NAME amd_pytorch_models COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh models.py 12 1)
set_tests_properties(amd_pytorch_models PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 3600)
add_test(NAME amd_pytorch_models_mi350x COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh models.py 12 1 amd/mi350x)
set_tests_properties(amd_pytorch_models_mi350x PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 3600)
# And on the other simulated AMD GPUs: gfx90a (CDNA2), and the Radeon cards,
# whose RDNA3 and RDNA4 run wave32 and their own matrix instructions (WMMA).
add_test(NAME amd_pytorch_models_mi250x COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh models.py 12 1 amd/mi250x)
set_tests_properties(amd_pytorch_models_mi250x PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 3600)
add_test(NAME amd_pytorch_models_rx7900xtx COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh models.py 12 1 amd/rx7900xtx)
set_tests_properties(amd_pytorch_models_rx7900xtx PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 3600)
add_test(NAME amd_pytorch_models_rx9070xt COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh models.py 12 1 amd/rx9070xt)
set_tests_properties(amd_pytorch_models_rx9070xt PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 3600)
# Composable Kernel's GEMMs, which PyTorch runs when told to prefer CK.
add_test(NAME amd_pytorch_ck COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh ck.py 3 1)
set_tests_properties(amd_pytorch_ck PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# hipBLASLt's xf32 GEMM (reduced-precision floats, v_mfma_f32_16x16x8_xf32), which PyTorch
# runs on an MI300X when told a float32 matmul may use it.
add_test(NAME amd_pytorch_xf32 COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh xf32.py 1 1)
set_tests_properties(amd_pytorch_xf32 PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# Two processes, as torchrun runs them: RCCL across processes, and
# DistributedDataParallel.
add_test(NAME amd_pytorch_distributed COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch_distributed.sh)
set_tests_properties(amd_pytorch_distributed PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# RCCL's collectives recorded into HIP graphs across two processes: the all-reduces
# of a tensor-parallel decode step, which vLLM captures and replays.
add_test(NAME amd_pytorch_graphs_distributed COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch_distributed.sh distributed_graphs.py 6)
set_tests_properties(amd_pytorch_graphs_distributed PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# And on two devices: RCCL's collectives and DataParallel between them.
add_test(NAME amd_pytorch_multi_gpu COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_pytorch.sh multi_gpu.py 9 2)
set_tests_properties(amd_pytorch_multi_gpu PROPERTIES DEPENDS vgpuhip RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# lspci and rocminfo on a simulated AMD machine, against the real tools where
# the host has them.
add_test(NAME amd_tools COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_amd_tools.sh)
set_tests_properties(amd_tools PROPERTIES DEPENDS "vgpu_cli;vgpu_rocminfo;vgpuhip"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
# An HSA program: agents, pools, executables and AQL queues (amd/tests/hsa).
add_test(NAME amd_hsa COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hsa.sh)
set_tests_properties(amd_hsa PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
# ROCm's own HIP runtime (CLR), unmodified, on the HSA runtime alone.
add_test(NAME amd_hip_on_hsa COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hip_on_hsa.sh)
set_tests_properties(amd_hip_on_hsa PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
add_test(NAME amd_hipcc COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hipcc.sh)
# hipCUB's and rocThrust's twenty checks run on two GPUs, each allowed ten
# minutes by the script; a sanitizer build needs several of them.
set_tests_properties(amd_hipcc PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 1800)
# Memory-test patterns (walking bits, address in address, checkerboard, moving
# inversions, seeded random, block copies, strides) run by checked-in hipcc
# programs on four AMD GPUs (wave 64 and wave 32), with a stuck cell, bit flips
# on stores, an uncorrectable HBM error and a wild pointer they must report.
add_test(NAME amd_memtest_patterns COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_memtest_patterns.sh)
set_tests_properties(amd_memtest_patterns PROPERTIES DEPENDS "vgpuhip;vgpu_cli"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 900)
# Work-groups of several dimensions and waves (ids, LDS between waves), run by
# checked-in hipcc programs whose code objects are version 4, on four GPUs.
add_test(NAME amd_workgroup COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_workgroup.sh)
set_tests_properties(amd_workgroup PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
# The decoder against ROCm's assembler on code ROCm's compiler built: the
# checked-in object everywhere, and a fresh build wherever ROCm is installed.
add_test(NAME test_amd_hipcc_ops_decode COMMAND test_amd_gcn)
set_tests_properties(test_amd_hipcc_ops_decode PROPERTIES ENVIRONMENT
  "VGPU_GCN_OBJECT=${CMAKE_SOURCE_DIR}/amd/tests/hipcc/ops.gfx942.o;VGPU_GCN_LISTING=${CMAKE_SOURCE_DIR}/amd/tests/hipcc/ops.gfx942.dis")
# ROCm's device library's printf: the thousands of instructions a hostcall takes.
add_test(NAME test_amd_hipcc_printf_decode COMMAND test_amd_gcn)
set_tests_properties(test_amd_hipcc_printf_decode PROPERTIES ENVIRONMENT
  "VGPU_GCN_OBJECT=${CMAKE_SOURCE_DIR}/amd/tests/hipcc/printf.gfx942.o;VGPU_GCN_LISTING=${CMAKE_SOURCE_DIR}/amd/tests/hipcc/printf.gfx942.dis")
# cooperative_groups' grid barrier, and the sub-dword compares around it.
add_test(NAME test_amd_hipcc_cooperative_decode COMMAND test_amd_gcn)
set_tests_properties(test_amd_hipcc_cooperative_decode PROPERTIES ENVIRONMENT
  "VGPU_GCN_OBJECT=${CMAKE_SOURCE_DIR}/amd/tests/hipcc/cooperative.gfx942.o;VGPU_GCN_LISTING=${CMAKE_SOURCE_DIR}/amd/tests/hipcc/cooperative.gfx942.dis")
# The same program unoptimized: device library calls, lane spills and the long
# form of nearly every vector instruction.
add_test(NAME test_amd_hipcc_O0_decode COMMAND test_amd_gcn)
set_tests_properties(test_amd_hipcc_O0_decode PROPERTIES ENVIRONMENT
  "VGPU_GCN_OBJECT=${CMAKE_SOURCE_DIR}/amd/tests/hipcc/chevron.O0.gfx942.o;VGPU_GCN_LISTING=${CMAKE_SOURCE_DIR}/amd/tests/hipcc/chevron.O0.gfx942.dis")
add_test(NAME test_amd_hipcc_mfma_decode COMMAND test_amd_gcn)
set_tests_properties(test_amd_hipcc_mfma_decode PROPERTIES ENVIRONMENT
  "VGPU_GCN_OBJECT=${CMAKE_SOURCE_DIR}/amd/tests/hipcc/wmma.gfx942.o;VGPU_GCN_LISTING=${CMAKE_SOURCE_DIR}/amd/tests/hipcc/wmma.gfx942.dis")
add_test(NAME amd_hipcc_disasm COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hipcc_disasm.sh)
set_tests_properties(amd_hipcc_disasm PROPERTIES DEPENDS test_amd_gcn
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 600)
# The HIP structures against the HIP headers, field by field, where ROCm is installed.
add_test(NAME amd_hip_abi COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hip_abi.sh)
set_tests_properties(amd_hip_abi PROPERTIES SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 300)
# The HIP version the runtime reports, by the library name a program was built to ask for.
add_test(NAME amd_hip_version COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_hip_version.sh)
set_tests_properties(amd_hip_version PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 120)
# `vgpu run --gpu amd/...` from a build with the HIP shim and no CUDA shim, and an NVIDIA run that still needs libcuda.so.1 (#647).
add_test(NAME amd_vgpu_run COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_vgpu_run_amd.sh)
set_tests_properties(amd_vgpu_run PROPERTIES DEPENDS "vgpu_cli;vgpuhip"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 120)
# When a captured copy takes its host source: at launch for heap and live locals, at capture for a gone frame's.
add_test(NAME amd_graph_host_source COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_graph_host_source.sh)
set_tests_properties(amd_graph_host_source PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 120)
# hipGraphInstantiateWithParams with Upload and an uploadStream, and the other flags ROCm takes there (#628).
add_test(NAME amd_graph_instantiate_params COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_graph_instantiate_params.sh)
set_tests_properties(amd_graph_instantiate_params PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 120)
# A failing module or function call is the thread's last error, as in ROCm's HIP (#635).
add_test(NAME amd_module_last_error COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_module_last_error.sh)
set_tests_properties(amd_module_last_error PROPERTIES DEPENDS vgpuhip
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 120)
# The GCN decoder against the real assembler, on a code object built here and now.
add_test(NAME amd_gcn_disasm COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_gcn_disasm.sh)
set_tests_properties(amd_gcn_disasm PROPERTIES DEPENDS test_amd_gcn
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 300)
# An AMD GPU lost as amdgpu loses one: the kernel log, rocm-smi and amd-smi, its registers.
add_test(NAME amd_lost_gpu COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_lost_gpu.sh)
set_tests_properties(amd_lost_gpu PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 120)
# An AMD GPU's NBIO registers and the partition files amdgpu writes from them.
add_test(NAME amd_nbio COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_nbio.sh)
set_tests_properties(amd_nbio PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 120)
# CPER records for AMD ECC errors: amd-smi's --folder dump, byte by byte.
add_test(NAME amd_cper COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_cper.sh)
set_tests_properties(amd_cper PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 120)
# `vgpu regs` and configuration space, rendered by the real lspci where installed.
add_test(NAME regs_cli COMMAND ${CMAKE_SOURCE_DIR}/tests/e2e/run_regs_cli.sh)
set_tests_properties(regs_cli PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 120)
# The settings file end to end (`vgpu config`, and the file's values reaching a command),
# and the Makefile's targets, checked with `make -n` so nothing runs.
add_test(NAME config_cli COMMAND ${CMAKE_SOURCE_DIR}/tests/e2e/run_config_cli.sh)
set_tests_properties(config_cli PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 120)
# `vgpu info`: a profile's numerics, the class of evidence of each value, and the evidence (nvidia/docs/profiles.md).
add_test(NAME info_cli COMMAND ${CMAKE_SOURCE_DIR}/tests/e2e/run_info_cli.sh)
set_tests_properties(info_cli PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 120)
add_test(NAME lint_makefile COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_makefile.sh)
add_test(NAME lint_tracked_junk COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_tracked_junk.sh)
set_tests_properties(lint_tracked_junk PROPERTIES TIMEOUT 60)
add_test(NAME lint_repo_lean COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_repo_lean.py)
set_tests_properties(lint_repo_lean PROPERTIES TIMEOUT 60)
# No shim but the driver looks a driver function up in the global scope only: under `vgpu run --preload` the driver is private.
add_test(NAME lint_driver_lookups COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_driver_lookups.sh)
set_tests_properties(lint_driver_lookups PROPERTIES TIMEOUT 60)
set_tests_properties(lint_makefile PROPERTIES TIMEOUT 120)
add_test(NAME lint_readme_commands COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_readme_commands.sh)
set_tests_properties(lint_readme_commands PROPERTIES TIMEOUT 120)
# ./run against a fake simulator, unshare and package tools.
add_test(NAME lint_run_launcher COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_run.sh)
# ci/slowest_tests.sh, the report and the budget on how long one test may take (docs/ci/ci.md).
add_test(NAME lint_slowest_tests COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_slowest_tests.sh)
add_test(NAME lint_fetch_frontend COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_fetch_frontend.sh)
add_test(NAME lint_package_build COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_package_build.sh)
set_tests_properties(lint_fetch_frontend PROPERTIES TIMEOUT 300)
add_test(NAME lint_example_yaml COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_example_yaml.sh)
# The card-run script for the Hopper and Blackwell issues parses and names only files that exist.
add_test(NAME lint_card_xarch_run COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_card_xarch_run.sh)
set_tests_properties(lint_card_xarch_run PROPERTIES TIMEOUT 60)
set_tests_properties(lint_run_launcher PROPERTIES TIMEOUT 120)
add_test(NAME run_launcher COMMAND ${CMAKE_SOURCE_DIR}/tests/e2e/run_launcher.sh)
set_tests_properties(run_launcher PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 600)
add_test(NAME smi_cli COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_smi_cli.sh)
set_tests_properties(smi_cli PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 300)
add_test(NAME shell_cli COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_shell_cli.sh)
set_tests_properties(shell_cli PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 300)
# vgpu shell --rootfs: the session's own root, -v mounts, --home, and the refusal where
# namespaces are not allowed. The checks that need namespaces are left out on a host without them.
add_test(NAME shell_rootfs COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_shell_rootfs.sh)
set_tests_properties(shell_rootfs PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 600)
add_test(NAME amd_session COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_amd_session.sh)
set_tests_properties(amd_session PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 300)
add_test(NAME test_matrix_exit COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_test_matrix.sh)
set_tests_properties(test_matrix_exit PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 300)
add_test(NAME check_exit COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_check.sh)
set_tests_properties(check_exit PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 300)
# MIG: the nvidia-smi and NVML forms, and CUDA on a MIG device.
add_test(NAME mig COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_mig.sh)
set_tests_properties(mig PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 300)
add_test(NAME nvml_api COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvml_api.sh)
set_tests_properties(nvml_api PROPERTIES ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 120)
# The rest of NVML (nvml.h in full): one test per category, each run once per
# profile named, all through run_nvml_category.sh. Coverage and the card-derived
# return-code matrix are their own scripts. See nvidia/docs/nvml.md.
add_test(NAME nvml_coverage COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvml_coverage.sh)
set_tests_properties(nvml_coverage PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_NVML_INCLUDE=${CUDA_ABI_INCLUDE}" TIMEOUT 120)
add_test(NAME nvml_matrix COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvml_matrix.sh)
set_tests_properties(nvml_matrix PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_NVML_INCLUDE=${CUDA_ABI_INCLUDE}" TIMEOUT 300)
foreach(_nvml_cat "device;nvidia/rtx3060;nvidia/t4;nvidia/h100"
                  "ras;nvidia/t4;nvidia/h100;nvidia/rtx3060"
                  "link;nvidia/h100;nvidia/gh200-480gb;nvidia/rtx3060"
                  "setters;nvidia/t4;nvidia/rtx3060;nvidia/a100"
                  "mig;nvidia/a100;nvidia/rtx3060"
                  "vgpu;nvidia/t4;nvidia/rtx3060")
  list(GET _nvml_cat 0 _name)
  list(REMOVE_AT _nvml_cat 0)
  add_test(NAME nvml_${_name}
    COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvml_category.sh ${_name} ${_nvml_cat})
  set_tests_properties(nvml_${_name} PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 300)
endforeach()
# NVML and nvidia-smi as health and diagnostic tools use them: ECC counts,
# retired pages, remapped rows, clock-event reasons, PCIe replays, NVLink and
# accounting, per card, with errors injected by `vgpu fault`.
add_test(NAME nvml_health COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvml_health.sh)
set_tests_properties(nvml_health PROPERTIES DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 300)
add_test(NAME nvml_dcgm COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvml_dcgm.sh)
set_tests_properties(nvml_dcgm PROPERTIES ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 120)
# NVML's topology and peer queries under a VGPU_TOPOLOGY file (pantheonsim #787 step 2).
add_test(NAME nvml_topology COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvml_topology.sh)
set_tests_properties(nvml_topology PROPERTIES ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 120)

# With no `unshare`, vgpu shell must not touch the host's mounts.
add_test(NAME isolation_fallback COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_isolation_fallback.sh)
set_tests_properties(isolation_fallback PROPERTIES ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}")

# VGPU_QUIET=1 silences and nothing else does. Skips itself without the cuFFT shim.
add_test(NAME quiet_semantics COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_quiet.sh)
set_tests_properties(quiet_semantics PROPERTIES ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}")

# The simulator's reports agree with each other and with real cards: one CUDA
# version across the driver API, the runtime API and nvidia-smi; and two memory
# totals, framebuffer and totalGlobalMem, that differ by the card's reserve.
if(TARGET vgpucudart)
  add_test(NAME driver_version COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_driver_version.sh)
  set_tests_properties(driver_version PROPERTIES DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}")
  add_test(NAME memory_totals COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_memory_totals.sh)
  set_tests_properties(memory_totals PROPERTIES DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}")
endif()

# End-to-end: an nvcc-compiled CUDA app run through libvgpucudart. Depends on
# the runtime shim; only meaningful when it was built (CUDA headers present).
if(TARGET vgpucudart)
  add_test(NAME e2e_vector_add COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_e2e.sh)
  set_tests_properties(e2e_vector_add PROPERTIES DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}")
endif()

# One rank per process over the file-backed NCCL transport. This is the shape
# real launchers use, and the only test where the ranks share no address space.
if(TARGET vgpunccl)
  add_test(NAME e2e_nccl_multiproc
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nccl_multiproc.sh 4)
  set_tests_properties(e2e_nccl_multiproc PROPERTIES DEPENDS vgpunccl TIMEOUT 300
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}")
  add_test(NAME e2e_nccl_group COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nccl_group.sh 4)
  set_tests_properties(e2e_nccl_group PROPERTIES DEPENDS vgpunccl TIMEOUT 300
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}")
  # The NCCL 2.29+ names PyTorch for CUDA 13 binds at load time: exported, and
  # unsupported when called.
  add_executable(test_nccl_symbols nvidia/tests/unit/test_nccl_symbols.cpp)
  target_link_libraries(test_nccl_symbols PRIVATE vgpunccl)
  target_include_directories(test_nccl_symbols SYSTEM PRIVATE ${NCCL_INCLUDE})
  target_include_directories(test_nccl_symbols PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_nccl_symbols COMMAND test_nccl_symbols)
  set_tests_properties(test_nccl_symbols PROPERTIES ENVIRONMENT "VGPU_QUIET=1")
  # Two ranks across two processes, the shape the RTX 3060 reference run has.
  add_test(NAME e2e_nccl_multiproc_2
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nccl_multiproc.sh 2)
  set_tests_properties(e2e_nccl_multiproc_2 PROPERTIES DEPENDS vgpunccl TIMEOUT 300
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}")
  # Split, shrink, non-blocking communicators, pre-multiplied sums, all-to-all:
  # at four ranks and at three, where splitting by parity leaves unequal halves.
  foreach(_n 4 3)
    add_test(NAME e2e_nccl_comm_ops_${_n}
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nccl_comm_ops.sh ${_n})
    set_tests_properties(e2e_nccl_comm_ops_${_n} PROPERTIES DEPENDS vgpunccl TIMEOUT 300
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:")
  endforeach()
  # The same program on four H100s that a VGPU_TOPOLOGY file joins by NVLink behind NVSwitch: the library's answers (no multimem,
  # no device API, one LSA team, no NVLS) are the file transport's, and do not change with the machine the file describes.
  add_test(NAME e2e_nccl_comm_ops_nvswitch_4
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nccl_comm_ops.sh 4 nvswitch)
  set_tests_properties(e2e_nccl_comm_ops_nvswitch_4 PROPERTIES DEPENDS vgpunccl TIMEOUT 300
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:")
  # A network trained across processes, one simulated GPU each, split four ways --
  # data, tensor, pipeline (two ranks) and sharded parallel -- with cuBLAS for the
  # products and NCCL between the processes, against one process on the whole
  # batch. At two, three and four ranks, so the splits come out even and odd.
  if(TARGET vgpucublas)
    foreach(_n 2 3 4)
      add_test(NAME e2e_parallel_training_${_n}
               COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_parallel_training.sh ${_n})
      set_tests_properties(e2e_parallel_training_${_n} PROPERTIES DEPENDS "vgpunccl;vgpucublas" TIMEOUT 600
        ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:")
    endforeach()
  endif()
endif()

# The host-memory guard seen from a CUDA program: a reserve no host can meet makes every real chunk
# of device memory an out-of-memory error (cudaErrorMemoryAllocation), not a crash.
if(TARGET vgpucudart)
  add_executable(test_cuda_host_guard nvidia/tests/unit/test_cuda_host_guard.cpp)
  target_link_libraries(test_cuda_host_guard PRIVATE vgpucudart)
  target_include_directories(test_cuda_host_guard PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_cuda_host_guard COMMAND test_cuda_host_guard)
  set_tests_properties(test_cuda_host_guard PROPERTIES ENVIRONMENT
    "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1;VGPU_MEMORY_HOST_RESERVE_MB=1000000000")
endif()

# What PyTorch 2.14 binds at load time and the runtime lacked: user objects (and
# the graphs that hold them), the library API, cuBLASLt's algorithm configuration.
if(TARGET vgpucudart)
  add_executable(test_runtime_user_objects nvidia/tests/unit/test_runtime_user_objects.cpp)
  target_link_libraries(test_runtime_user_objects PRIVATE vgpucudart vgpucuda)
  # The driver is loaded, as it is in a framework, though the test names none of its symbols.
  target_link_options(test_runtime_user_objects PRIVATE -Wl,--no-as-needed)
  target_include_directories(test_runtime_user_objects PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_runtime_user_objects COMMAND test_runtime_user_objects)
  # The runtime and the driver shim each carry the simulator's core, by design; one process that loads both
  # is an ODR violation to a sanitizer build (as in nvidia/tests/e2e/run_lib_check.sh). Leak detection stays on.
  set_tests_properties(test_runtime_user_objects PROPERTIES
    ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1;ASAN_OPTIONS=detect_leaks=1:detect_odr_violation=0")
endif()
# The gate every allocation, copy and launch passes: refused during a capture, free of cost otherwise.
if(TARGET vgpucudart)
  add_executable(test_runtime_capture_gate nvidia/tests/unit/test_runtime_capture_gate.cpp)
  target_link_libraries(test_runtime_capture_gate PRIVATE vgpucudart)
  target_include_directories(test_runtime_capture_gate PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_runtime_capture_gate COMMAND test_runtime_capture_gate)
  set_tests_properties(test_runtime_capture_gate PROPERTIES
    ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1;ASAN_OPTIONS=detect_leaks=1:detect_odr_violation=0")
endif()
# A device-to-device copy through a buffer that is not zero-filled, and the context fault read without the API lock.
if(TARGET vgpucudart)
  add_executable(test_runtime_d2d_scratch nvidia/tests/unit/test_runtime_d2d_scratch.cpp)
  target_link_libraries(test_runtime_d2d_scratch PRIVATE vgpucudart)
  target_include_directories(test_runtime_d2d_scratch PRIVATE tests/framework include ${CUDA_ABI_INCLUDE})
  add_test(NAME test_runtime_d2d_scratch COMMAND test_runtime_d2d_scratch)
  set_tests_properties(test_runtime_d2d_scratch PROPERTIES
    ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1;ASAN_OPTIONS=detect_leaks=1:detect_odr_violation=0")
endif()
# Enum parameters that carry values the enum does not declare: answered with an error code, never loaded as the enum.
if(TARGET vgpucudart AND TARGET vgpucuda)
  add_executable(test_api_enum_args nvidia/tests/unit/test_api_enum_args.cpp)
  target_link_libraries(test_api_enum_args PRIVATE vgpucuda vgpucudart)
  target_link_options(test_api_enum_args PRIVATE -Wl,--no-as-needed)
  target_include_directories(test_api_enum_args PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_api_enum_args COMMAND test_api_enum_args)
  set_tests_properties(test_api_enum_args PROPERTIES
    ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1;ASAN_OPTIONS=detect_leaks=1:detect_odr_violation=0;UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
endif()
# Activity records with no callback asked for, from the runtime, the driver and the CUPTI shim, loaded together.
if(TARGET vgpucudart AND TARGET vgpucuda AND TARGET vgpucupti)
  add_executable(test_cupti_activity_flags nvidia/tests/unit/test_cupti_activity_flags.cpp)
  target_link_libraries(test_cupti_activity_flags PRIVATE vgpucupti vgpucuda vgpucudart)
  target_link_options(test_cupti_activity_flags PRIVATE -Wl,--no-as-needed)
  target_include_directories(test_cupti_activity_flags PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_cupti_activity_flags COMMAND test_cupti_activity_flags)
  set_tests_properties(test_cupti_activity_flags PROPERTIES
    ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1;ASAN_OPTIONS=detect_leaks=1:detect_odr_violation=0")
endif()
# The driver's stream-ordered memory pools (cuMemPool*, cuMemAllocFromPoolAsync).
if(TARGET vgpucuda AND CUDA_ABI_INCLUDE)
  add_executable(test_driver_mempool nvidia/tests/unit/test_driver_mempool.cpp)
  target_link_libraries(test_driver_mempool PRIVATE vgpucuda)
  target_include_directories(test_driver_mempool PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_driver_mempool COMMAND test_driver_mempool)
  set_tests_properties(test_driver_mempool PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_DEVICE_COUNT=2;VGPU_QUIET=1")
endif()
# cuLaunchKernelEx's attribute list: the cluster shape and a cooperative launch.
if(TARGET vgpucuda AND CUDA_ABI_INCLUDE)
  add_executable(test_driver_launch_ex nvidia/tests/unit/test_driver_launch_ex.cpp)
  target_link_libraries(test_driver_launch_ex PRIVATE vgpucuda)
  target_include_directories(test_driver_launch_ex PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_driver_launch_ex COMMAND test_driver_launch_ex)
  set_tests_properties(test_driver_launch_ex PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/h100;VGPU_QUIET=1")
endif()
# cuLaunchKernel's `extra` argument form (pantheonsim #471).
if(TARGET vgpucuda AND CUDA_ABI_INCLUDE)
  add_executable(test_driver_launch_extra nvidia/tests/unit/test_driver_launch_extra.cpp)
  # The driver's graph calls go to the runtime in the process (driver_graph.cpp), so it is linked in for the node case.
  target_link_libraries(test_driver_launch_extra PRIVATE vgpucuda)
  if(TARGET vgpucudart)
    target_link_libraries(test_driver_launch_extra PRIVATE -Wl,--no-as-needed vgpucudart)
  endif()
  target_include_directories(test_driver_launch_extra PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_driver_launch_extra COMMAND test_driver_launch_extra)
  set_tests_properties(test_driver_launch_extra PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/a100;VGPU_QUIET=1")
endif()
# A kernel reaching another device's memory through the driver API from PTX text, no nvcc (pantheonsim #787): peer access by
# cuCtxEnablePeerAccess, the fault without it, and a VMM mapping granted to one device. One process per group (a fault ends the context).
if(TARGET vgpucuda AND CUDA_ABI_INCLUDE)
  add_executable(test_driver_peer_kernel nvidia/tests/unit/test_driver_peer_kernel.cpp)
  target_link_libraries(test_driver_peer_kernel PRIVATE vgpucuda)
  target_include_directories(test_driver_peer_kernel PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  set(_peer_groups ok without disabled vmm_enabled vmm_noenable vmm_ungranted_enabled vmm_ungranted_noenable vmm_readonly_read vmm_readonly_store vmm_all vmm_getaccess)
  foreach(_group ${_peer_groups})
    add_test(NAME test_driver_peer_kernel_${_group} COMMAND test_driver_peer_kernel group_${_group}_)
    set_tests_properties(test_driver_peer_kernel_${_group} PROPERTIES
      ENVIRONMENT "VGPU_GPU=nvidia/h100;VGPU_DEVICE_COUNT=2;VGPU_QUIET=1")
  endforeach()
endif()
# The OpenGL, EGL and VDPAU interop names of libcuda, exported and refused (pantheonsim #470).
if(TARGET vgpucuda AND CUDA_ABI_INCLUDE)
  add_executable(test_driver_gl_stubs nvidia/tests/unit/test_driver_gl_stubs.cpp)
  target_link_libraries(test_driver_gl_stubs PRIVATE vgpucuda ${CMAKE_DL_LIBS})
  target_include_directories(test_driver_gl_stubs PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  target_compile_definitions(test_driver_gl_stubs PRIVATE VGPU_CUDA_INCLUDE="${CUDA_ABI_INCLUDE}")
  add_test(NAME test_driver_gl_stubs COMMAND test_driver_gl_stubs)
  set_tests_properties(test_driver_gl_stubs PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/a100;VGPU_QUIET=1")
endif()
# What the driver says when a runtime other than ours asks for its export tables.
if(TARGET vgpucuda AND CUDA_ABI_INCLUDE)
  add_library(fake_cudart SHARED nvidia/tests/unit/fake_cudart.c)
  set_target_properties(fake_cudart PROPERTIES OUTPUT_NAME cudart SUFFIX ".so.99" LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/fake-cudart")
  add_executable(test_driver_export_table nvidia/tests/unit/test_driver_export_table.cpp)
  add_dependencies(test_driver_export_table fake_cudart)
  target_link_libraries(test_driver_export_table PRIVATE vgpucuda ${CMAKE_DL_LIBS})
  target_include_directories(test_driver_export_table PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  target_compile_definitions(test_driver_export_table PRIVATE FAKE_CUDART="$<TARGET_FILE:fake_cudart>")
  add_test(NAME test_driver_export_table COMMAND test_driver_export_table)
  set_tests_properties(test_driver_export_table PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/a100")
endif()
# cuGetProcAddress by name and CUDA version, against what an RTX 3060 answered for every name (pantheonsim #626),
# and cuProfilerInitialize (pantheonsim #627). No toolkit header needed.
if(TARGET vgpucuda)
  add_executable(test_driver_proc_address nvidia/tests/unit/test_driver_proc_address.cpp)
  target_link_libraries(test_driver_proc_address PRIVATE vgpucuda ${CMAKE_DL_LIBS})
  target_include_directories(test_driver_proc_address PRIVATE tests/framework)
  target_compile_definitions(test_driver_proc_address PRIVATE
    DRIVER_PROC_ADDRESS_TABLE="${CMAKE_SOURCE_DIR}/nvidia/tests/data/driver_proc_address.rtx3060.txt")
  add_test(NAME test_driver_proc_address COMMAND test_driver_proc_address)
  set_tests_properties(test_driver_proc_address PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/a100;VGPU_QUIET=1")
endif()
# A primary context released from a library's destructor at exit, after the driver's teardown, as NVHPC's OpenACC
# runtime releases it: CUDA_ERROR_DEINITIALIZED, as on an RTX 3060 (pantheonsim #646). No toolkit header needed.
if(TARGET vgpucuda)
  add_executable(test_driver_release_at_exit nvidia/tests/unit/test_driver_release_at_exit.cpp)
  target_link_libraries(test_driver_release_at_exit PRIVATE ${CMAKE_DL_LIBS})
  add_dependencies(test_driver_release_at_exit vgpucuda)
  target_compile_definitions(test_driver_release_at_exit PRIVATE VGPU_LIBCUDA_PATH="$<TARGET_FILE:vgpucuda>")
  add_test(NAME test_driver_release_at_exit COMMAND test_driver_release_at_exit)
  set_tests_properties(test_driver_release_at_exit PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/h100;VGPU_QUIET=1"
    PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL")
endif()
# cuProfilerStart/Stop and cudaProfilerStart/Stop answer as an RTX 3060 does: not initialised, no context, a dead context, no
# device (they used to succeed always). One process per group: see the test's header. No toolkit header needed.
if(TARGET vgpucuda AND TARGET vgpucudart)
  add_executable(test_profiler_control nvidia/tests/unit/test_profiler_control.cpp)
  target_link_libraries(test_profiler_control PRIVATE vgpucuda -Wl,--no-as-needed vgpucudart)
  target_include_directories(test_profiler_control PRIVATE tests/framework)
  foreach(_group driver runtime sticky no_device)
    add_test(NAME test_profiler_control_${_group} COMMAND test_profiler_control ${_group}_)
  endforeach()
  set_tests_properties(test_profiler_control_driver test_profiler_control_runtime test_profiler_control_sticky PROPERTIES
    ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1")
  set_tests_properties(test_profiler_control_no_device PROPERTIES
    ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1;CUDA_VISIBLE_DEVICES=")
endif()
# Runtime entry points the toolkit exports and this one lacked (cudaMemset3D,
# cudaChooseDevice, cudaDeviceGetByPCIBusId, the 2D array copies, the texture
# descriptor getters, cudaFuncGetName and cudaFuncGetParamInfo, ...).
if(TARGET vgpucudart)
  add_executable(test_runtime_exports nvidia/tests/unit/test_runtime_exports.cpp nvidia/src/fatbin.cpp)
  target_link_libraries(test_runtime_exports PRIVATE vgpucudart ${CMAKE_DL_LIBS})
  target_include_directories(test_runtime_exports PRIVATE tests/framework nvidia/src include ${CUDA_ABI_INCLUDE})
  add_test(NAME test_runtime_exports COMMAND test_runtime_exports)
  # The test carries its own copy of the fatbin writer the runtime also carries.
  set_tests_properties(test_runtime_exports PROPERTIES
    ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_DEVICE_COUNT=2;VGPU_QUIET=1;ASAN_OPTIONS=detect_leaks=1:detect_odr_violation=0")
endif()
# The cudaGL* interop functions of libcudart: exported, and refused with no GL context (pantheonsim #528). The EGL and VDPAU ones too.
if(TARGET vgpucudart)
  add_executable(test_runtime_gl_exports nvidia/tests/unit/test_runtime_gl_exports.cpp)
  target_link_libraries(test_runtime_gl_exports PRIVATE vgpucudart ${CMAKE_DL_LIBS})
  target_include_directories(test_runtime_gl_exports PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  target_compile_definitions(test_runtime_gl_exports PRIVATE VGPU_CUDA_INCLUDE="${CUDA_ABI_INCLUDE}")
  add_test(NAME test_runtime_gl_exports COMMAND test_runtime_gl_exports)
  set_tests_properties(test_runtime_gl_exports PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_DEVICE_COUNT=2;VGPU_QUIET=1")
endif()
# The entry points CUDA 13.1 to 13.5 added or renamed (nvidia/docs/newer-cuda.md): no toolkit header is needed, the test spells
# its own prototypes. The cublasLt names are checked when that shim is built.
if(TARGET vgpucuda AND TARGET vgpucudart AND TARGET vgpunvjitlink AND TARGET vgpunvrtc)
  add_executable(test_newer_cuda_exports nvidia/tests/unit/test_newer_cuda_exports.cpp)
  target_link_libraries(test_newer_cuda_exports PRIVATE -Wl,--no-as-needed vgpucuda vgpucudart vgpunvjitlink vgpunvrtc ${CMAKE_DL_LIBS})
  if(TARGET vgpucublaslt)
    target_link_libraries(test_newer_cuda_exports PRIVATE -Wl,--no-as-needed vgpucublaslt)
  endif()
  foreach(_lib cusolver cusparse cupti nvml)
    if(TARGET vgpu${_lib})
      string(TOUPPER ${_lib} _upper)
      target_link_libraries(test_newer_cuda_exports PRIVATE -Wl,--no-as-needed vgpu${_lib})
      target_compile_definitions(test_newer_cuda_exports PRIVATE VGPU_TEST_${_upper})
    endif()
  endforeach()
  add_test(NAME test_newer_cuda_exports COMMAND test_newer_cuda_exports)
  # Its own telemetry file: NVML reads a running program's snapshot before VGPU_GPU, and another test's AMD-only one reads as
  # "driver not loaded".
  set_tests_properties(test_newer_cuda_exports PROPERTIES
    ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1;VGPU_TELEMETRY_PATH=${CMAKE_BINARY_DIR}/telemetry-newer-cuda;ASAN_OPTIONS=detect_leaks=1:detect_odr_violation=0")
endif()
# The structures the driver shim declares for itself are cuda.h's (compile-time checks only).
if(TARGET vgpucuda AND CUDA_ABI_INCLUDE)
  add_executable(test_driver_abi_sweep nvidia/tests/unit/test_driver_abi_sweep.cpp)
  target_include_directories(test_driver_abi_sweep PRIVATE nvidia/src ${CUDA_ABI_INCLUDE})
  add_test(NAME test_driver_abi_sweep COMMAND test_driver_abi_sweep)
endif()
# cuPointerGetAttribute / cuPointerGetAttributes / cuPointerSetAttribute.
if(TARGET vgpucuda AND TARGET vgpucudart AND CUDA_ABI_INCLUDE)
  add_executable(test_driver_pointer_attrs nvidia/tests/unit/test_driver_pointer_attrs.cpp)
  target_link_libraries(test_driver_pointer_attrs PRIVATE vgpucuda vgpucudart)
  target_include_directories(test_driver_pointer_attrs PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_driver_pointer_attrs COMMAND test_driver_pointer_attrs)
  set_tests_properties(test_driver_pointer_attrs PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_DEVICE_COUNT=2;VGPU_QUIET=1")
endif()
if(TARGET vgpucublaslt)
  add_executable(test_cublaslt_algo nvidia/tests/unit/test_cublaslt_algo.cpp)
  target_link_libraries(test_cublaslt_algo PRIVATE vgpucublaslt vgpucudart)
  target_include_directories(test_cublaslt_algo PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_cublaslt_algo COMMAND test_cublaslt_algo)
  set_tests_properties(test_cublaslt_algo PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1")
  # cublasLtMatmul's host product against the plain loops, bit for bit (bf16, fp16, fp32, FP8, scales, layouts), and the
  # heap it holds at its peak. An H100 profile: the FP8 cases need a device that has FP8.
  add_executable(test_cublaslt_matmul nvidia/tests/unit/test_cublaslt_matmul.cpp)
  target_link_libraries(test_cublaslt_matmul PRIVATE vgpucublaslt vgpucudart)
  target_include_directories(test_cublaslt_matmul PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_cublaslt_matmul COMMAND test_cublaslt_matmul)
  set_tests_properties(test_cublaslt_matmul PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/h100;VGPU_QUIET=1;VGPU_THREADS=2" TIMEOUT 600)
endif()
# The complex and symmetric cuBLAS routines on the blocked kernels: the heap they hold (no planar copies of the operands).
if(TARGET vgpucublas)
  add_executable(test_cublas_complex_heap nvidia/tests/unit/test_cublas_complex_heap.cpp)
  target_link_libraries(test_cublas_complex_heap PRIVATE vgpucublas vgpucudart)
  target_include_directories(test_cublas_complex_heap PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_cublas_complex_heap COMMAND test_cublas_complex_heap)
  set_tests_properties(test_cublas_complex_heap PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1;VGPU_THREADS=2" TIMEOUT 600)
  # The band and packed matrix-vector routines hold the band, not a full n x n copy, and give the full loops' bits (#551).
  add_executable(test_cublas_band_heap nvidia/tests/unit/test_cublas_band_heap.cpp)
  target_link_libraries(test_cublas_band_heap PRIVATE vgpucublas vgpucudart)
  target_include_directories(test_cublas_band_heap PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_cublas_band_heap COMMAND test_cublas_band_heap)
  set_tests_properties(test_cublas_band_heap PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1" TIMEOUT 600)
  # The reductions in host pointer mode with a device result: the dot products store through it, the rest are refused (#638).
  add_executable(test_cublas_host_mode_device_result nvidia/tests/unit/test_cublas_host_mode_device_result.cpp)
  target_link_libraries(test_cublas_host_mode_device_result PRIVATE vgpucublas vgpucudart)
  target_include_directories(test_cublas_host_mode_device_result PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_cublas_host_mode_device_result COMMAND test_cublas_host_mode_device_result)
  set_tests_properties(test_cublas_host_mode_device_result PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/rtx3060;VGPU_QUIET=1" TIMEOUT 300)
endif()
# cublasGemmEx with half, bfloat16 and int8 operands, likewise.
if(TARGET vgpucublas)
  add_executable(test_cublas_gemmex_mixed nvidia/tests/unit/test_cublas_gemmex_mixed.cpp)
  target_link_libraries(test_cublas_gemmex_mixed PRIVATE vgpucublas vgpucudart)
  target_include_directories(test_cublas_gemmex_mixed PRIVATE tests/framework ${CUDA_ABI_INCLUDE})
  add_test(NAME test_cublas_gemmex_mixed COMMAND test_cublas_gemmex_mixed)
  # On the b200 profile (compute capability 10.0): the host's sequential FP32 sum is what a GemmEx of FP16 or BF16 computes there (gemm_tensor_sum.hpp
  # has no rule for it: tcgen05 is not measured), the loops this test holds it to. The h100 profile (the Hopper rule since the H100 PCIe card session)
  # and an Ampere-rule profile (rtx3060) sum by a tensor core's chunks instead, which e2e_cublas_tc_gemm holds to the cards.
  set_tests_properties(test_cublas_gemmex_mixed PROPERTIES ENVIRONMENT "VGPU_GPU=nvidia/b200;VGPU_QUIET=1;VGPU_THREADS=2" TIMEOUT 600)
endif()

# A cuBLAS call captured into a CUDA graph. The library computes on the host,
# which is invisible to a program until it captures a graph: the call has to be
# recorded and run at launch, over what the graph's own kernels produced, not
# computed eagerly over operands that do not exist yet.
if(TARGET vgpucublas)
  add_test(NAME e2e_graph_cublas
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_cublas.sh)
  set_tests_properties(e2e_graph_cublas PROPERTIES
    DEPENDS vgpucublas
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # cuSPARSE calls in a captured graph run at each launch, over what the
  # graph's kernels produced (HiGHS's HiPDLP captures its SpMV iterations).
  add_test(NAME e2e_graph_cusparse
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_cusparse.sh)
  set_tests_properties(e2e_graph_cusparse PROPERTIES
    DEPENDS vgpucusparse
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # A leading dimension pads between columns, not after the last one. Operands
  # allocated to exactly their extent make an over-read fault instead of
  # quietly picking up whatever followed them.
  add_test(NAME e2e_cublas_tight
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cublas_tight.sh)
  set_tests_properties(e2e_cublas_tight PROPERTIES
    DEPENDS vgpucublas
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # Where each lane's mma.sync fragment element sits. A permuted mapping
  # cancels out wherever a fragment is written back the way it was read, so
  # this pins it against the ISA rather than against a matmul's answer.
  add_test(NAME e2e_mma_layout
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_mma_layout.sh)
  set_tests_properties(e2e_mma_layout PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # Every mma.sync / mma.sp form an RTX 3060 runs, against its hashes.
  add_test(NAME e2e_mma_forms
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_mma_forms.sh)
  set_tests_properties(e2e_mma_forms PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)

  # The plain ALU and tensor-core forms the SIMD kernels run (include/vgpu/simd), pinned to the bits the
  # simulator gave before the kernels, on both engines at every SIMD level.
  add_test(NAME e2e_simd_lane_forms
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_simd_lane_forms.sh)
  set_tests_properties(e2e_simd_lane_forms PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)

  # The math functions a program calls (tools/numerics: every libdevice function over published worst cases, edges and random
  # arguments; the worked examples of NVIDIA's floating-point paper; the Varity paper's two cases): the simulator's lines pinned,
  # its two engines held to each other, two profiles and two cubin architectures to each other (docs/numerics/math-functions.md).
  add_test(NAME e2e_numerics_mathfn
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_numerics_mathfn.sh)
  set_tests_properties(e2e_numerics_mathfn PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 900)

  # The tensor-core numerics papers (tools/tcpapers): FPRev's summation trees, the features of Fasi et al. and of Khattak and Mikaitis,
  # and recorded A100, H100 and B200 test vectors, against an RTX 3060's lines and the published data (docs/matrix-numerics.md).
  add_test(NAME e2e_tcpapers
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_tcpapers.sh)
  set_tests_properties(e2e_tcpapers PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 900)

  # BMMA (1-bit tensor MMA, XOR+popc and AND+popc, #661) on random bit matrices: nvidia/tests/e2e/bmma_gemm.cu against the RTX 3060's
  # pinned output, from sm_86 SASS, the PTX engine and a compute_80 build.
  add_test(NAME e2e_bmma_gemm
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_bmma_gemm.sh)
  set_tests_properties(e2e_bmma_gemm PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)

  # cuBLAS tensor-core GEMMs (FP16, BF16, TF32 inputs) against what a Tesla T4 and an A10G printed: the sum of a half-precision
  # product is the architecture's tensor-core chain, not the host's sequential FP32 sum; a Turing card has no TF32 (nvidia/tests/e2e/
  # cublas_tc_gemm.cu, nvidia/tests/data/cublas_tc_gemm.<card>.txt).
  add_test(NAME e2e_cublas_tc_gemm
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cublas_tc_gemm.sh)
  set_tests_properties(e2e_cublas_tc_gemm PROPERTIES
    DEPENDS "vgpucudart;vgpucublas"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)

  # The L4 and L40S profiles (sm_89) against what the two cards printed: cuBLAS tensor-core GEMMs with each card's own split-K table, and tex.grad
  # (nvidia/tests/e2e/run_sm89_card_data.sh, nvidia/tests/data/card/sm89-{l4,l40s}/).
  add_test(NAME e2e_sm89_card_data
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sm89_card_data.sh)
  set_tests_properties(e2e_sm89_card_data PROPERTIES
    DEPENDS "vgpucudart;vgpucublas"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 900)

  # PyTorch's default FP32 convolution on an Ampere or newer card is TF32 (cuDNN's engines that note TENSOR_CORE come first, torch.backends.cudnn.allow_tf32);
  # a Turing card has none: the error class of cudnnConvolutionForward and of every backend-API engine, against a Tesla T4 and an A10G
  # (nvidia/tests/e2e/dnn_conv_tf32.cu, nvidia/tests/data/dnn_conv_tf32.<card>.txt).
  add_test(NAME e2e_dnn_conv_tf32
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_dnn_conv_tf32.sh)
  set_tests_properties(e2e_dnn_conv_tf32 PROPERTIES
    DEPENDS "vgpucudart;vgpucudnn"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)

  # The error each refused launch configuration reports, runtime and driver, against an RTX 3060's CUDA 13.0.
  add_test(NAME e2e_launch_refusals
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_launch_refusals.sh)
  set_tests_properties(e2e_launch_refusals PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # What round 9 changed on purpose (tensor-core sums, NaN selection for floats and doubles, conversions, 64-bit saturation, __sad, launch
  # error codes), both engines at every SIMD level against an RTX 3060's lines; VGPU_TC_EXACT=0 moves only the wmma lines.
  add_test(NAME e2e_round9_probe
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_round9_probe.sh)
  set_tests_properties(e2e_round9_probe PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # The f32/f16/f64 forms with a flush, a saturation, a NaN rule or a byte permute: SASS == PTX == an RTX 3060, per form.
  add_test(NAME e2e_float_half_forms
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_float_half_forms.sh)
  set_tests_properties(e2e_float_half_forms PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)

  # bf16 arithmetic, half2 atomics and labeled_partition, through nvcc. The
  # unit tests feed hand-written PTX; a compiler emits forms a hand-written
  # test never thinks to write, and this is what catches the difference. It
  # already has: nvcc lowers labeled_partition through bfind.shiftamt, which
  # nothing else here would have asked for.
  # A full 16x16x16 matmul through the public WMMA API: load both operands and
  # the accumulator, mma, store. The fragment layout is opaque by design -- the
  # only observable contract is the product -- so this checks it against a host
  # reference rather than against a register assignment.
  add_test(NAME e2e_wmma_gemm
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_wmma_gemm.sh)
  set_tests_properties(e2e_wmma_gemm PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # Intrinsics and builtins the PTX probe turned up: atomicInc/Dec's wrapping,
  # the per-byte SIMD video ops, device malloc/free, the half2 math family
  # (whose inline asm declares ".reg.b16" with no space), and a device assert
  # reporting cudaErrorAssert with its message through cudaDeviceSynchronize.
  # Non-inlined device functions -- a real call frame, with divergence inside
  # the callee and recursion, which cannot be inlined at all.
  # __constant__ and __device__ variables written and read from the host. The
  # kernel side needs ld.const; the host side needs the symbol API, which
  # __cudaRegisterVar has to feed.
  # The same programs built with -rdc=true. A separately compiled build takes a
  # different loading path entirely -- an empty primary fatbin plus a list of
  # relocatable ones the runtime has to link -- so any of these failing here
  # and passing normally means the linking is wrong, not the program.
  # Thrust and CUB device-level algorithms, unmodified. Neither is a thin
  # wrapper -- a radix sort is a tuned multi-kernel pipeline with its own
  # temporary storage, decoupled look-back scan and warp primitives throughout
  # -- so running them end to end exercises far more than a hand-written kernel
  # does, and the answer is checked rather than the launch's return code.
  # cuBLAS, cuSPARSE, cuDNN and NPP conformance programs against output an RTX
  # 3060 printed, so a routine that stops agreeing with the hardware fails
  # without a GPU.
  add_test(NAME e2e_library_goldens
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_library_goldens.sh)
  set_tests_properties(e2e_library_goldens PROPERTIES
    DEPENDS "vgpucudart;vgpucublas;vgpucusparse;vgpucudnn;vgpunppc;vgpunppig"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)
  add_test(NAME e2e_libraries
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_libraries.sh)
  set_tests_properties(e2e_libraries PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)

  # The library paths PyTorch takes, called directly and checked against a
  # host reference, so hosted CI covers them without PyTorch: cuFFT's cufftXt
  # API and strided multi-dimensional layouts (torch.fft), and cuSOLVER's and
  # cuBLAS's factorizations and batched solves (torch.linalg).
  foreach(_check IN ITEMS "fft_layouts:cufft" "fft_callbacks:cufft" "solver_paths:cusolver:cublas"
                          "solver_sytrf_paths:cusolver" "solver_sparse_paths:cusolver:cusparse"
                          "sparse_paths:cusparse" "sparse_host_products:cusparse" "graph_cg_capture:cublas:cusparse" "sparse_complex_paths:cusparse" "sparse_bsr_paths:cusparse"
                          "lt_paths:cublasLt" "lt_h100_rules:cublasLt" "lt_epilogue_paths:cublasLt" "lt_blockscaled_paths:cublasLt"
                          "blas_lt_together:cublas:cublasLt" "blas_ex_paths:cublas" "blas_rot_paths:cublas"
                          "blas_level23_paths:cublas" "blas_host_sums:cublas" "blas_grouped:cublas" "blas_packed_paths:cublas"
                          "blas_batched_paths:cublas" "blas_64_paths:cublas" "blas_legacy_paths:cublas"
                          "rand_paths:curand" "rand_host_fill:curand" "rand_poisson:curand" "driver_entry_late:cudart" "npp_stream_context:nppc:nppidei:nppial" "npp_host_ops:nppc:nppial:nppif:nppig:nppim:nppitc" "managed_paths:cuda" "array_paths:cuda" "complex_paths:cublas:cusolver"
                          "nvrtc_paths:nvrtc:cuda" "statevec_paths:custatevec" "cudss_kkt:cudss" "cudss1_kkt:cudss1" "cudss_paths:cudss"
                          "cufile_paths:cufile" "nvcomp_paths:nvcomp" "nvcomp_manager:nvcomp" "nvcomp_streaming:nvcomp" "nvcomp_cpu:nvcomp_cpu:nvcomp"
                          "nvshmem_host:nvshmem_host" "solver_dense_paths:cusolver" "solver_rf_paths:cusolver"
                          "solver_sparse_ll_paths:cusolver:cusparse" "nvjpeg_paths:nvjpeg" "nvjpeg_damaged:nvjpeg"
                          "sparse_tridiag_paths:cusparse" "sparse_vector_paths:cusparse"
                          "sparse_helper_paths:cusparse" "sparselt_paths:cusparseLt" "dnn_backward:cudnn"
                          "dnn_graph:cudnn" "dnn_int8x32:cudnn" "dnn_fp8_attention:cudnn" "dnn_fp8_attention_probe:cudnn" "dnn_fp8_attention_h100_card:cudnn" "dnn_fp8_attention_frontend:cudnn"
                          "dnn_attention:cudnn" "dnn_frontend_ops:cudnn" "dnn_rope_alone:cudnn" "dnn_dropout:cudnn" "dnn_host_ops:cudnn" "dnn_rnn_dropout:cudnn"
                          "dnn_attn_dropout:cudnn" "dnn_sdpa_mask:cudnn" "cutensor_paths:cutensor"
                          "cutensornet_paths:cutensornet" "cutensornet_state_paths:cutensornet" "cutensornet_state_gradient:cutensornet" "cutensornet_decomp_paths:cutensornet"
                          "solver_metis_paths:cusolver:cusparse"
                          "blas_u8gemm_paths:cublas" "blas_emulation_paths:cublas" "sparse_color_paths:cusparse"
                          "lt_emulation_paths:cublasLt:cublas" "fft_inplace_real:cufft" "fft_work_sizes:cufft" "blas_tf32_rounding:cublas:cublasLt")
    string(REPLACE ":" ";" _parts "${_check}")
    list(POP_FRONT _parts _name)
    add_test(NAME e2e_${_name}
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lib_check.sh ${_name} ${_parts})
    # The FP8 and block-scaled matmuls need a GPU that has them (an A100 has no FP8 kernel).
    set(_env "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}")
    if(_name STREQUAL "lt_paths")
      list(APPEND _env "VGPU_E2E_GPU=nvidia/h100")
    elseif(_name STREQUAL "lt_blockscaled_paths")
      list(APPEND _env "VGPU_E2E_GPU=nvidia/b200")
    elseif(_name STREQUAL "lt_h100_rules")
      list(APPEND _env "VGPU_E2E_GPU=nvidia/h100")   # the H100's cuBLASLt statuses (numerics.cublaslt_outer_vector_align, cublaslt_hopper_scale_n_any)
    elseif(_name STREQUAL "dnn_rope_alone")
      list(APPEND _env "VGPU_E2E_GPU=nvidia/h100")   # an H100's cuDNN plans a rotary embedding alone (numerics.cudnn_rope_alone)
    elseif(_name STREQUAL "dnn_fp8_attention" OR _name STREQUAL "dnn_fp8_attention_probe" OR _name STREQUAL "dnn_fp8_attention_h100_card" OR _name STREQUAL "dnn_fp8_attention_frontend")
      list(APPEND _env "VGPU_E2E_GPU=nvidia/h100")   # cuDNN's FP8 attention is Hopper's and Blackwell's
    endif()
    set_tests_properties(e2e_${_name} PROPERTIES
      ENVIRONMENT "${_env}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 300)
  endforeach()

  # The same program on a profile that does not name the two H100 cuBLASLt rules: every outer-vector row accepted, n = 3 INVALID_VALUE.
  add_test(NAME e2e_lt_h100_rules_other
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lib_check.sh lt_h100_rules cublasLt)
  set_tests_properties(e2e_lt_h100_rules_other PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_E2E_GPU=nvidia/b200;VGPU_E2E_ARGS=other"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # The same program on a profile that does not name the wgmma sum rule: the exact sum and the normalised P, not the H100's bytes.
  add_test(NAME e2e_dnn_fp8_attention_h100_card_other
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lib_check.sh dnn_fp8_attention_h100_card cudnn)
  set_tests_properties(e2e_dnn_fp8_attention_h100_card_other PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_E2E_GPU=nvidia/b200;VGPU_E2E_ARGS=other"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # A sanitizer build runs the cuDNN-frontend FP8 attention test's nvcc compile and its shim calls on instrumented code with a
  # whole shard's tests beside it. It took 21.8 s in a ThreadSanitizer run on main (49156489523) and hit the 300 s default in
  # the ThreadSanitizer job of run 49117337130 (how long it needed is not known: ctest killed it at 300.1 s), so the
  # sanitizer builds get three times the default. A plain build keeps 300 s.
  # e2e_dnn_attention and e2e_dnn_frontend_ops, 25 and 22 s there, hit the default the same way in run 51511797000, on a
  # host short of memory.
  if(CMAKE_CXX_FLAGS MATCHES "fsanitize")
    foreach(_name dnn_fp8_attention_frontend dnn_attention dnn_frontend_ops)
      if(TEST e2e_${_name})
        set_tests_properties(e2e_${_name} PROPERTIES TIMEOUT 900)
      endif()
    endforeach()
  endif()

  # The same NVRTC program on the shim's nvcc path (no toolkit libnvrtc): NVRTC's include search, no host
  # headers, so programs with their own <cstdint> (ThrustRTC) or int64_t (the jiterator) compile (#619).
  add_test(NAME e2e_nvrtc_paths_nvcc
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lib_check.sh nvrtc_paths nvrtc cuda)
  set_tests_properties(e2e_nvrtc_paths_nvcc PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_NVRTC=nvcc"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # The same TF32 program with NVIDIA_TF32_OVERRIDE=0: TF32 is off everywhere, explicit FAST_TF32 included.
  add_test(NAME e2e_blas_tf32_override
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lib_check.sh blas_tf32_rounding cublas cublasLt)
  set_tests_properties(e2e_blas_tf32_override PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};NVIDIA_TF32_OVERRIDE=0"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # ... and on a compute capability 12.0 card, which rounds a TF32 tie to even (numerics.cublas_tf32_ties, issue #860).
  add_test(NAME e2e_blas_tf32_ties_even
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lib_check.sh blas_tf32_rounding cublas cublasLt)
  set_tests_properties(e2e_blas_tf32_ties_even PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_E2E_GPU=nvidia/rtx-pro-6000-server"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # cuSOLVER's Jacobi solvers (syevd, syevj, gesvd, gesvdj), each result checked by its defining property and, on the
  # simulator, bit for bit against what the plain loops gave before their sweeps were put on vector lanes.
  add_test(NAME e2e_solver_jacobi_paths
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lib_check.sh solver_jacobi_paths cusolver)
  set_tests_properties(e2e_solver_jacobi_paths PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # mma.sync after a lane-divergent branch (issue #699), from the PTX PoCL's CUDA driver wrote: six passes, the second on with a split warp before them.
  add_test(NAME e2e_driver_mma_divergence
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lib_check.sh driver_mma_divergence cuda)
  set_tests_properties(e2e_driver_mma_divergence PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # Two PEs on two devices that have no peer path (the rtx3060 profile, as the card's pair): NVSHMEM refuses the
  # job, as NVIDIA's does ("Peer GPU 1 is not accessible").
  if(TARGET vgpunvshmem)
    add_test(NAME e2e_nvshmem_peerless
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lib_check.sh nvshmem_host nvshmem_host)
    set_tests_properties(e2e_nvshmem_peerless PROPERTIES
      DEPENDS vgpunvshmem
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_E2E_GPU=nvidia/rtx3060;VGPU_E2E_ARGS=peerless;VGPU_DEVICE_COUNT=2"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 300)
  endif()

  # Driver and runtime entry points CUDA's samples reach for, checked against
  # what an RTX 3060 answers (driver_gaps.cpp, runtime_gaps.cu), and
  # __managed__ variables (managed_vars.cu). On two devices, so that peer
  # access and peer copies have a peer, and a managed variable two devices;
  # and cusolverMg (solver_mg_paths.cu), which spreads a matrix over both, as
  # cuBLASXt (blas_xt_paths.cu) spreads its GEMM tiles, and cuFFT's multi-GPU
  # descriptors (fft_multigpu.cu).
  foreach(_check IN ITEMS "driver_gaps:cuda" "driver_extern_global:cuda" "driver_vmm_chunks:cuda" "driver_dlopen_late:cudart" "driver_context_gaps:cuda" "driver_texture_gaps:cuda" "runtime_gaps:cudart" "runtime_capture_modes:cudart"
                          "runtime_memory_gaps:cudart" "malloc_alignment:cudart" "runtime_graph_gaps:cudart" "runtime_texture_gaps:cudart" "managed_vars:cudart" "solver_mg_paths:cusolverMg:cusolver" "blas_xt_paths:cublas" "fft_multigpu:cufft" "dnn_multigpu_norm:cudnn")
    string(REPLACE ":" ";" _parts "${_check}")
    list(POP_FRONT _parts _name)
    add_test(NAME e2e_${_name}
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lib_check.sh ${_name} ${_parts})
    set_tests_properties(e2e_${_name} PROPERTIES
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_DEVICE_COUNT=2"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 300)
  endforeach()

  # nvJitLink and nvFatbin as JIT frameworks call them: PTX, fatbins, a host
  # object's and a static library's device code linked and loaded, the device
  # linker's resolution rules, LTO-IR refused by name, and fatbins written at
  # run time that the driver loads. Both programs pass against NVIDIA's
  # libraries on an RTX 3060.
  foreach(_prog IN ITEMS nvjitlink_paths nvfatbin_paths)
    add_test(NAME e2e_${_prog}
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_jit_link.sh ${_prog})
    set_tests_properties(e2e_${_prog} PROPERTIES
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 300)
  endforeach()

  # NVSHMEM's device API: kernels built with NVIDIA's NVSHMEM headers and
  # device library, on the simulator's host library, across a job of PEs.
  # NVSHMEM is not in the CUDA toolkit, so this skips unless NVSHMEM_HOME or
  # the nvidia-nvshmem pip package provides it.
  add_test(NAME e2e_nvshmem_device COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvshmem_device.sh)
  set_tests_properties(e2e_nvshmem_device PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)
  # cuTensorNet distributed over MPI (Open MPI): jobs of two and three ranks, each with its
  # own simulated GPU, and communication libraries that cannot be used. The checks pass on
  # NVIDIA's library on two RTX 3060s (run_cutensornet_mpi.sh --card). Skips without Open MPI.
  # NVSHMEM bootstrapped by MPI (a communicator, NVSHMEM_BOOTSTRAP=MPI or the MPI plugin), PMIx, OpenSHMEM, PMI without
  # its library, and the settings it refuses: two PEs on one GPU, as the card runs them (run_nvshmem_bootstrap.sh --card).
  add_test(NAME e2e_nvshmem_bootstrap COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvshmem_bootstrap.sh)
  set_tests_properties(e2e_nvshmem_bootstrap PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 900)
  add_test(NAME e2e_cutensornet_mpi COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cutensornet_mpi.sh)
  set_tests_properties(e2e_cutensornet_mpi PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # nvJitLink linking relocatable SASS (-rdc cubins, a host object, a static
  # library) for each generation, and running what it links. The program
  # passes on an RTX 3060 with NVIDIA's nvJitLink and with this one.
  add_test(NAME e2e_nvjitlink_sass COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_jit_link_sass.sh)
  set_tests_properties(e2e_nvjitlink_sass PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 900)

  # __managed__ variables in a module cuModuleLoadData loads from a cubin, a
  # fatbin and PTX, as an RTX 3060 answers for all three.
  add_test(NAME e2e_managed_module
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_managed_module.sh)
  set_tests_properties(e2e_managed_module PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # An sm_XYa cubin on the GPUs that do and do not run it: a B300 and a Vera Rubin fall back to the
  # fatbin's PTX, a Hopper has nothing to run.
  add_test(NAME e2e_arch_specific_cubins
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_arch_specific.sh)
  set_tests_properties(e2e_arch_specific_cubins PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  add_test(NAME e2e_rdc_link
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_rdc_link.sh)
  set_tests_properties(e2e_rdc_link PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # NVENC through the bare soname applications dlopen. The shim is not a codec,
  # so what is checked is what encoder stress and corruption tests rely on: the
  # same frame encodes to the same bytes, and a changed pixel, luma or chroma,
  # changes them. The 4:2:0 case also fills the whole frame the buffer holds.
  # Faults armed with `vgpu fault arm`, taken by a real nvcc-built kernel's
  # loads: silent bit flips, corrected errors, and cudaErrorECCUncorrectable.
  add_test(NAME e2e_fault_datapath
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_fault_datapath.sh)
  set_tests_properties(e2e_fault_datapath PROPERTIES
    DEPENDS "vgpucudart;vgpu_cli"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # Memory-test patterns (walking bits, address in address, checkerboard, moving
  # inversions, seeded random, block copy, strides) over device memory, with a
  # stuck cell and armed bit flips they must find.
  add_test(NAME e2e_memtest_patterns
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_memtest_patterns.sh)
  set_tests_properties(e2e_memtest_patterns PROPERTIES
    DEPENDS "vgpucudart;vgpu_cli"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)

  if(TARGET vgpunvenc)
    add_test(NAME e2e_nvenc
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvenc.sh)
    set_tests_properties(e2e_nvenc PROPERTIES
      DEPENDS vgpunvenc
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};NVENC_INCLUDE=${NVENC_INCLUDE}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 600)
  endif()

  # NVDEC's cuvid API (Motion JPEG), against what an RTX 3060's libnvcuvid printed
  # and the NV12 pixels it wrote (nvidia/tests/data/nvdec).
  if(TARGET vgpunvcuvid)
    add_test(NAME e2e_nvcuvid
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvcuvid.sh)
    set_tests_properties(e2e_nvcuvid PROPERTIES
      DEPENDS vgpunvcuvid
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 300)
    # The H.264 decoder and video parser: every callback and the CRC-32 of every displayed
    # frame of the streams in nvidia/tests/data/h264, against the RTX 3060's.
    add_test(NAME e2e_nvcuvid_h264
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvcuvid_h264.sh)
    set_tests_properties(e2e_nvcuvid_h264 PROPERTIES
      DEPENDS vgpunvcuvid
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 900)
    # The HEVC decoder and video parser, likewise against nvidia/tests/data/hevc.
    add_test(NAME e2e_nvcuvid_hevc
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvcuvid_hevc.sh)
    set_tests_properties(e2e_nvcuvid_hevc PROPERTIES
      DEPENDS vgpunvcuvid
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 900)
    # The MPEG-2 decoder and video parser, likewise against nvidia/tests/data/mpeg2 (frames within the inverse DCT's tolerance).
    add_test(NAME e2e_nvcuvid_mpeg2
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvcuvid_mpeg2.sh)
    set_tests_properties(e2e_nvcuvid_mpeg2 PROPERTIES
      DEPENDS vgpunvcuvid
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 900)
  endif()

  add_test(NAME e2e_symbols
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_symbols.sh)
  set_tests_properties(e2e_symbols PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # Device functions the device link cloned under one section name: a PDF called through a table of
  # pointers must run the copy of pow its own call names, not the last one the cubin holds (GooFit's
  # GenArgusTest returned NaN).
  add_test(NAME e2e_rdc_clones
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_rdc_clones.sh)
  set_tests_properties(e2e_rdc_clones PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # pantheonsim #785 (a kernel in a -rdc shared library is never registered) and #791 (an indirect caller charged for
  # every other kernel's static shared memory), built as reported.
  add_test(NAME e2e_rdc_issues
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_rdc_issues.sh)
  set_tests_properties(e2e_rdc_issues PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)

  add_test(NAME e2e_bsync_across_calls
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_bsync_across_calls.sh)
  set_tests_properties(e2e_bsync_across_calls PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # VGPU_LEAK_CHECK: clean for a program that gives everything back (runtime, driver, cuBLAS), and the resource named for one that
  # keeps device memory, pinned memory, a descriptor or a thread; strict mode's exit status.
  add_test(NAME e2e_leak_probe COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_leak_probe.sh)
  set_tests_properties(e2e_leak_probe PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)

  # What compute-sanitizer reports for kernels with a known defect (memcheck: invalid and misaligned global and shared accesses;
  # racecheck: hazards between warps), against what the simulator reports, on the SASS and the PTX engine, sm_86 and sm_75; the
  # kernels that must run clean included. A misaligned access in the SASS engine used to run.
  add_test(NAME e2e_sanitizer_kernels COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sanitizer_kernels.sh)
  set_tests_properties(e2e_sanitizer_kernels PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 900)

  # Growth over 400 repeats of a workload through the runtime, the driver and cuBLAS (device memory, descriptors, threads,
  # resident memory, mappings), and each deliberate leak named.
  add_test(NAME e2e_leak_soak COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_leak_soak.sh)
  set_tests_properties(e2e_leak_soak PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 900)

  add_test(NAME e2e_ret_condition_predicate
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_ret_condition_predicate.sh)
  set_tests_properties(e2e_ret_condition_predicate PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_bsync_recursive_abi
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_bsync_recursive_abi.sh)
  set_tests_properties(e2e_bsync_recursive_abi PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # The virtual memory API's granularity (2 MiB, as an RTX 3060 answers) and what each call does with a size, offset
  # or alignment that is not a multiple of it; peer access and managed memory on a pair of devices (a GeForce
  # pair has no peer path and no concurrent managed access). Both against what the card printed.
  if(TARGET vgpucuda)
    add_test(NAME e2e_vmm_granularity
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_vmm_granularity.sh)
    set_tests_properties(e2e_vmm_granularity PROPERTIES
      DEPENDS vgpucuda
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 300)
    # The functions the toolkit declares that the shims once lacked, called with the cases an RTX 3060 was
    # measured on (nvidia/tests/data/exports_sweep_*.rtx3060.expected).
    foreach(which runtime driver)
      add_test(NAME e2e_exports_sweep_${which}
               COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_exports_sweep.sh ${which})
      set_tests_properties(e2e_exports_sweep_${which} PROPERTIES
        DEPENDS "vgpucudart;vgpucuda"
        ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
        SKIP_REGULAR_EXPRESSION "^SKIP:"
        TIMEOUT 600)
    endforeach()
    # The runtime functions only the 13.2 header declares: checked against their driver twins (SKIP unless the runtime shim
    # was built with 13.2 headers).
    add_test(NAME e2e_runtime_132
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_runtime_132.sh)
    set_tests_properties(e2e_runtime_132 PROPERTIES
      DEPENDS "vgpucudart;vgpucuda"
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 300)
    add_test(NAME e2e_p2p_managed
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_p2p_managed.sh)
    set_tests_properties(e2e_p2p_managed PROPERTIES
      DEPENDS "vgpucudart;vgpucuda"
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 300)
    # A kernel reaches a peer device's allocations once peer access is enabled, and faults without it (#598).
    add_test(NAME e2e_peer_kernel
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_peer_kernel.sh)
    set_tests_properties(e2e_peer_kernel PROPERTIES
      DEPENDS "vgpucudart;vgpucuda"
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 300)
  endif()

  add_test(NAME e2e_device_functions
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_device_functions.sh)
  set_tests_properties(e2e_device_functions PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_inplace_scalar_update
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_inplace_scalar_update.sh)
  set_tests_properties(e2e_inplace_scalar_update PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_atomic_cas
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_atomic_cas.sh)
  set_tests_properties(e2e_atomic_cas PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # atomicAdd with subnormal operands: flushed for float in global memory only (an RTX 3060's lines), both engines, with and without -ftz.
  add_test(NAME e2e_atomic_subnormal
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_atomic_subnormal.sh)
  set_tests_properties(e2e_atomic_subnormal PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # Device atomics from many blocks on the lock road (fewer than four host threads) and the lock-free one, SASS and PTX.
  add_test(NAME e2e_atomics_threads
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_atomics_threads.sh)
  set_tests_properties(e2e_atomics_threads PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)

  # Shared and local memory moved 1 to 16 bytes at a time, on the SASS interpreter, the SASS tier and the PTX interpreter.
  add_test(NAME e2e_sass_vector_memory
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_vector_memory.sh)
  set_tests_properties(e2e_sass_vector_memory PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # The benchmark workloads' instruction counters (tools/bench): counts, never times, on SASS and PTX,
  # against tools/bench/expected. A simulator change that alters a counter fails here.
  add_test(NAME bench_counters
           COMMAND ${CMAKE_SOURCE_DIR}/tools/bench/run_bench_check.sh)
  set_tests_properties(bench_counters PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "SKIP:"
    TIMEOUT 300)
  # The pre-decoded execution tier (src/sass/tier.hpp) is on by default, so the test above runs with it. The same
  # counters with it named (VGPU_TIER=1) and with it off (VGPU_TIER=0): both must count exactly the same.
  add_test(NAME bench_counters_tier
           COMMAND ${CMAKE_SOURCE_DIR}/tools/bench/run_bench_check.sh)
  set_tests_properties(bench_counters_tier PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_TIER=1"
    SKIP_REGULAR_EXPRESSION "SKIP:"
    TIMEOUT 300)
  add_test(NAME bench_counters_interp
           COMMAND ${CMAKE_SOURCE_DIR}/tools/bench/run_bench_check.sh)
  set_tests_properties(bench_counters_interp PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_TIER=0"
    SKIP_REGULAR_EXPRESSION "SKIP:"
    TIMEOUT 300)

  # Thousands of launches on the pool of host threads, on several streams and from
  # several host threads, at VGPU_THREADS=1, 2, 7 and the default, on SASS and PTX:
  # every run prints the same lines.
  add_test(NAME e2e_sched_pool
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sched_pool.sh)
  set_tests_properties(e2e_sched_pool PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 900)

  add_test(NAME e2e_lop3_pred_chain
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lop3_pred_chain.sh)
  set_tests_properties(e2e_lop3_pred_chain PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_warpsync_bsync_standoff
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_warpsync_bsync_standoff.sh)
  set_tests_properties(e2e_warpsync_bsync_standoff PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # Sub-warp groups at different copies of a group-masked ballot, then a full-mask shuffle and __syncthreads (#574):
  # a cell-list neighbour build, PTX and SASS, checked against the host.
  add_test(NAME e2e_group_ballot_barrier
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_group_ballot_barrier.sh)
  set_tests_properties(e2e_group_ballot_barrier PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)

  add_test(NAME e2e_host_atomics
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_host_atomics.sh)
  # Under ThreadSanitizer the SASS run alone takes 200 to 370 s on 4 cores (the PTX run 5 s): 262144 device atomics on
  # host-mapped words, each through the host-atomic path while one thread spins on a flag. Measured on origin/main and on the
  # speed branch, same host, same image: 202 s and 208 s on main, 230 s, 223 s and 370 s on the branch, so the time is the
  # sanitizer's and not a hang, and 300 s left no room when the job also runs other tests beside it.
  set_tests_properties(e2e_host_atomics PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)

  add_test(NAME e2e_uldc_narrow
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_uldc_narrow.sh)
  set_tests_properties(e2e_uldc_narrow PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_spin_lock_bsync
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_spin_lock_bsync.sh)
  set_tests_properties(e2e_spin_lock_bsync PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_spin_claim_nanosleep
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_spin_claim_nanosleep.sh)
  set_tests_properties(e2e_spin_claim_nanosleep PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_spin_lock_cross_warp
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_spin_lock_cross_warp.sh)
  set_tests_properties(e2e_spin_lock_cross_warp PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_spin_lock_groups
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_spin_lock_groups.sh)
  set_tests_properties(e2e_spin_lock_groups PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_lockstep_blocks
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lockstep_blocks.sh)
  set_tests_properties(e2e_lockstep_blocks PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)

  add_test(NAME e2e_warp_spin_lock
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_warp_spin_lock.sh)
  set_tests_properties(e2e_warp_spin_lock PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_ordered_vectors
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_ordered_vectors.sh)
  set_tests_properties(e2e_ordered_vectors PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_device_intrinsics
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_device_intrinsics.sh)
  set_tests_properties(e2e_device_intrinsics PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_video_forms
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_video_forms.sh)
  set_tests_properties(e2e_video_forms PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_bar_red_named
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_bar_red_named.sh)
  set_tests_properties(e2e_bar_red_named PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_cg_multi_warp_tiles
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cg_multi_warp_tiles.sh)
  set_tests_properties(e2e_cg_multi_warp_tiles PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_border_colour
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_border_colour.sh)
  set_tests_properties(e2e_border_colour PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_texture_mip_layers
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_texture_mip_layers.sh)
  set_tests_properties(e2e_texture_mip_layers PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # maxAnisotropy and explicit-level fetches (295 cases, both engines), against an RTX 3060.
  add_test(NAME e2e_texture_anisotropy
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_texture_anisotropy.sh)
  set_tests_properties(e2e_texture_anisotropy PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # Cluster occupancy (nvidia/docs/clusters.md): an RTX 3060's own answers, and the GPC layouts of the parts with clusters.
  add_test(NAME e2e_cluster_occupancy
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cluster_occupancy.sh)
  set_tests_properties(e2e_cluster_occupancy PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  add_test(NAME e2e_texture_srgb
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_texture_srgb.sh)
  set_tests_properties(e2e_texture_srgb PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_texture_int_coords
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_texture_int_coords.sh)
  set_tests_properties(e2e_texture_int_coords PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_ptx_forms
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_ptx_forms.sh)
  set_tests_properties(e2e_ptx_forms PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_ptx_sweep
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_ptx_sweep.sh)
  set_tests_properties(e2e_ptx_sweep PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_ptx_warp_mem
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_ptx_warp_mem.sh)
  set_tests_properties(e2e_ptx_warp_mem PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_ptx_memory_forms
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_ptx_memory_forms.sh)
  set_tests_properties(e2e_ptx_memory_forms PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  # Launch-level result caching through the runtime API: off, cold, warm and verified runs of one program must agree.
  add_test(NAME e2e_memo_api_matrix
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_memo_api_matrix.sh)
  set_tests_properties(e2e_memo_api_matrix PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)

  add_test(NAME e2e_occupancy_rules
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_occupancy_rules.sh)
  set_tests_properties(e2e_occupancy_rules PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_ptx_half_forms
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_ptx_half_forms.sh)
  set_tests_properties(e2e_ptx_half_forms PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_mul_add_contraction
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_mul_add_contraction.sh)
  set_tests_properties(e2e_mul_add_contraction PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_div_approx
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_div_approx.sh)
  set_tests_properties(e2e_div_approx PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_printf_formats
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_printf_formats.sh)
  set_tests_properties(e2e_printf_formats PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_device_last_error
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_device_last_error.sh)
  set_tests_properties(e2e_device_last_error PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)

  add_test(NAME e2e_device_function_barriers
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_device_function_barriers.sh)
  set_tests_properties(e2e_device_function_barriers PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)

  add_test(NAME e2e_divergent_indirect_calls
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_divergent_indirect_calls.sh)
  set_tests_properties(e2e_divergent_indirect_calls PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)

  add_test(NAME e2e_modern_dtypes
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_modern_dtypes.sh)
  set_tests_properties(e2e_modern_dtypes PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)
endif()

# cuFFT's legacy callbacks: NOT_IMPLEMENTED from libcufft.so's replacement, as from NVIDIA's (the
# static route, which works on a card, cannot run on the simulator: see the script).
if(TARGET vgpucufft)
  add_test(NAME e2e_fft_legacy_callbacks
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_fft_legacy_callbacks.sh)
  set_tests_properties(e2e_fft_legacy_callbacks PROPERTIES
    DEPENDS vgpucufft
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 900)
endif()

# cuFFT's LTO callbacks as LTO-IR (nvcc -dlto), which the simulator turns into machine
# code with the host toolkit's libnvJitLink.
if(TARGET vgpucufft)
  add_test(NAME e2e_fft_lto_callbacks
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_fft_lto_callbacks.sh)
  set_tests_properties(e2e_fft_lto_callbacks PROPERTIES
    DEPENDS vgpucufft
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)
endif()

# A program profiling itself through CUPTI, which is how every profiler reads a
# CUDA program. Checks the records describe the work that was actually issued.
if(TARGET vgpucupti)
  add_test(NAME e2e_cupti_activity
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cupti_activity.sh)
  set_tests_properties(e2e_cupti_activity PROPERTIES
    DEPENDS vgpucupti
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # The trace a program gets of itself -- callbacks and activity records --
  # against the one NVIDIA's CUPTI printed for the same program on an RTX 3060.
  add_test(NAME e2e_cupti_trace
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cupti_case.sh trace)
  set_tests_properties(e2e_cupti_trace PROPERTIES
    DEPENDS vgpucupti
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # NVTX markers and ranges through CUPTI, against what NVIDIA's printed.
  add_test(NAME e2e_cupti_nvtx
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cupti_case.sh nvtx)
  set_tests_properties(e2e_cupti_nvtx PROPERTIES
    DEPENDS vgpucupti
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # The narrow-precision library probes (FP8, MXFP8, NVFP4; nvidia/docs/lowprec.md): each prints
  # one line per descriptor, and the lines are compared with what NVIDIA's own library printed on a
  # real GPU for the same program (an L4, an RTX 3060: nvidia/tests/data/lowprec/<probe>.<profile>.txt).
  foreach(_probe IN ITEMS lt sparselt cvt ptx120)
    add_test(NAME e2e_lowprec_${_probe}
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lowprec.sh ${_probe})
    set_tests_properties(e2e_lowprec_${_probe} PROPERTIES
      DEPENDS "vgpucudart;vgpucublaslt;vgpucusparselt"
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 900)
  endforeach()

  # External correlation ids, which a framework's profiler uses to tie a kernel
  # to the operator that launched it.
  add_test(NAME e2e_cupti_extcorr
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cupti_case.sh extcorr)
  set_tests_properties(e2e_cupti_extcorr PROPERTIES
    DEPENDS vgpucupti
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # The rest of what a profiler reads: the parameter structures of runtime calls,
  # allocation and pool records, graphs, modules and streams, and the switches
  # (kinds, functions, callbacks, a clock). Each against what NVIDIA's printed on
  # an RTX 3060 (nvidia/docs/cupti.md).
  foreach(_case params memory graph resource misc overhead filter filter_driver buffers um nsys compat12 driver_params)
    add_test(NAME e2e_cupti_${_case}
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cupti_case.sh ${_case})
    set_tests_properties(e2e_cupti_${_case} PROPERTIES
      DEPENDS vgpucupti
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 600)
  endforeach()

  # The cases a native Linux driver answers differently from WSL (nvidia/src/platform.hpp),
  # against what an RTX 4090 and an RTX 5090 printed on Vast.ai with CUDA 13.0.
  foreach(_case params driver_params resource)
    add_test(NAME e2e_cupti_${_case}_linux
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cupti_case.sh ${_case})
    set_tests_properties(e2e_cupti_${_case}_linux PROPERTIES
      DEPENDS vgpucupti
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_PLATFORM=linux"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 600)
  endforeach()

  # The same for a program that uses only the driver API: the driver calls, the
  # kernels, copies, fills and waits they issue, and the context and streams.
  add_test(NAME e2e_cupti_trace_driver
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cupti_trace_driver.sh)
  set_tests_properties(e2e_cupti_trace_driver PROPERTIES
    DEPENDS vgpucupti
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)

  # And the same thing through a tool nobody here wrote.
  add_test(NAME e2e_nvprof COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_nvprof.sh)
  set_tests_properties(e2e_nvprof PROPERTIES
    DEPENDS vgpucupti
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
endif()

# Texture and surface objects: tex1Dfetch over linear memory, tex2D over a
# cudaArray, a surface read-modify-write, and linear filtering at texel centres.
add_test(NAME e2e_textures COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_textures.sh)
set_tests_properties(e2e_textures PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# Linear filtering in 1D, 2D and 3D, every address mode and the filtered
# formats, compared bit for bit with results recorded on an RTX 3060.
add_test(NAME e2e_texture_filtering COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_texture_filtering.sh)
set_tests_properties(e2e_texture_filtering PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# Layered (1D, 2D) and cubemap (plain and layered) textures, and layered
# surfaces, compared bit for bit with results recorded on an RTX 3060.
add_test(NAME e2e_alloca_stack COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_alloca_stack.sh)
set_tests_properties(e2e_alloca_stack PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)
add_test(NAME e2e_surface_oob COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_surface_oob.sh)
set_tests_properties(e2e_surface_oob PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)
add_test(NAME e2e_stack_limit COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_stack_limit.sh)
set_tests_properties(e2e_stack_limit PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)
add_test(NAME e2e_texture_layers COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_texture_layers.sh)
set_tests_properties(e2e_texture_layers PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# Global loads of __constant__ data, through the window bank 0 advertises for it.
add_test(NAME e2e_constant_global_load
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_constant_global_load.sh)
set_tests_properties(e2e_constant_global_load PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 300)

# CUDA Samples' quasirandomGenerator kernel, a table in __constant__ memory XORed by position bits, on both engines.
add_test(NAME e2e_constant_table_xor
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_constant_table_xor.sh)
set_tests_properties(e2e_constant_table_xor PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 300)

# Mipmapped textures: explicit level of detail and plain fetches, every
# filter combination, biases and clamps, bit for bit with an RTX 3060.
add_test(NAME e2e_texture_mipmaps COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_texture_mipmaps.sh)
set_tests_properties(e2e_texture_mipmaps PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# Texture gather (tld4): the bilinear footprint's four texels, every
# component, bit for bit with an RTX 3060.
add_test(NAME e2e_texture_gather COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_texture_gather.sh)
set_tests_properties(e2e_texture_gather PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# Texture operands beyond a plain fetch -- offsets, a depth reference, the destination
# predicate, half-precision results, tld4 on layered, cube and cube-array textures, and
# signed 8-bit normalized filtering -- bit for bit with an RTX 3060.
add_test(NAME e2e_texture_forms COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_texture_forms.sh)
set_tests_properties(e2e_texture_forms PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# tex.grad (TXD in SASS, tex.grad in PTX; 1D and 2D, layered or not, power-of-two sizes): the level of detail the
# card derives from explicit gradients, bit for bit, on both engines.
add_test(NAME e2e_texture_grad COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_texture_grad.sh)
set_tests_properties(e2e_texture_grad PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# Formatted surface stores (sust.p): the values converted to every surface format, bit for bit
# with an RTX 3060.
add_test(NAME e2e_surface_formatted COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_surface_formatted.sh)
set_tests_properties(e2e_surface_formatted PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# PTX ISA 9.2's packed integer instructions on a simulated RTX 5090, SASS and PTX, against a host loop.
add_test(NAME e2e_packed_int_forms COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_packed_int_forms.sh)
set_tests_properties(e2e_packed_int_forms PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# SASS by default, PTX the fallback: which code a binary runs, by what it
# carries, what the SASS executor runs, and VGPU_SASS's overrides.
add_test(NAME e2e_sass_path
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_path.sh)
set_tests_properties(e2e_sass_path PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# A template kernel registered by two translation units built for different architectures (StringZilla's
# CUDA libraries are laid out so): the module the GPU has code for runs it, cudaGetFuncBySymbol agrees, and a
# kernel only the newer unit holds is cudaErrorNoKernelImageForDevice on an older GPU.
add_test(NAME e2e_multiarch_modules
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_multiarch_modules.sh)
set_tests_properties(e2e_multiarch_modules PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)

# The driver API called after the thread's thread_local destructors have run (a static destructor at exit(), as
# StringZilla's device scope does): the context stack must outlive them. It was a destroyed std::vector, whose freed
# storage the next calls wrote -- a glibc "malloc_consolidate(): unaligned fastbin chunk detected" at exit.
add_test(NAME e2e_exit_teardown
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_exit_teardown.sh)
set_tests_properties(e2e_exit_teardown PROPERTIES
  DEPENDS "vgpucuda;vgpucudart"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)

# Hopper's DPX intrinsics (__vimax3, __viaddmax, __vibmin ... in s32/u32/s16x2/u16x2 and _relu), and the PTX
# min/max .relu forms, on sm_80, sm_89 and sm_90 (SASS and PTX) and sm_120 against NVIDIA's host implementations.
# e2e_sass_archs runs the same program on every architecture.
if(TARGET vgpucudart)
  add_test(NAME e2e_dpx_intrinsics COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_archs.sh)
  set_tests_properties(e2e_dpx_intrinsics PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_SASS_PROGRAMS=dpx_intrinsics:75;VGPU_SASS_ARCHS=sm_80 sm_89 sm_90 sm_120"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 1800)
endif()

# min and max in every PTX form (f32, f16, f16x2, bf16, bf16x2 with .ftz, .NaN and .xorsign.abs; the sm_100 three-input f32 forms), against a
# model of the ISA, on sm_80 and up, SASS (interpreter and tier) and PTX (pantheonsim #547 and its siblings).
if(TARGET vgpucudart)
  add_test(NAME e2e_minmax_forms COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_archs.sh)
  set_tests_properties(e2e_minmax_forms PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_SASS_PROGRAMS=minmax_forms:80;VGPU_SASS_ARCHS=sm_80 sm_86 sm_89 sm_90 sm_100 sm_120"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 1800)
  # Two packed-half min or max operations in a row (VHMNMX from sm_90, two HMNMX2 before), against an L4's bytes.
  add_test(NAME e2e_minmax3_half COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_archs.sh)
  set_tests_properties(e2e_minmax3_half PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_SASS_PROGRAMS=minmax3_half:80;VGPU_SASS_ARCHS=sm_80 sm_89 sm_90 sm_100 sm_120"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 1800)
endif()

# The SASS executor's fast paths against its general path (VGPU_FASTPATH=0): answers and counters.
add_test(NAME e2e_sass_fastpath
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_fastpath.sh)
set_tests_properties(e2e_sass_fastpath PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)

# The pre-decoded execution tier (src/sass/tier.hpp) against the interpreter: a program of random arithmetic-breaking
# inputs through every form the tier handles, and the other SASS test programs, run with VGPU_TIER=0 and 1; the answers
# and every counter must be the same.
# Eight shards (VGPU_SASS_TIER_SHARD=k/n, run_sass_tier.sh): the program-and-architecture runs of the script, every eighth one each, built and run by the
# shard that has it. One process took 1830 s under ASan and 1580 s under TSan. e2e_sass_tier_shards_partition proves the shards are the whole run.
vgpu_shard_tests(e2e_sass_tier ENV_VAR VGPU_SASS_TIER_SHARD LIST_ENV VGPU_SASS_TIER_LIST SPECS ${VGPU_SHARD8_SPECS}
  COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_tier.sh
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  PROPERTIES DEPENDS vgpucudart SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 3600)
# (The sanitizer jobs narrow the shards' runs with VGPU_TIER_ARCHS and VGPU_TIER_PROGRAMS, which leaves three runs for eight shards: the partition is checked on
# the script's whole list.)
set_property(TEST e2e_sass_tier_shards_partition APPEND PROPERTY ENVIRONMENT "VGPU_TIER_ARCHS=" "VGPU_TIER_PROGRAMS=")

# Host-GPU mode (include/vgpu/host_gpu.hpp, docs/perf-design/09-host-gpu-spike.md): VGPU_HOST_GPU=exact runs eligible launches on the machine's
# real GPU. Registered only where nvidia-smi is installed: a machine without an NVIDIA driver (every hosted runner) has nothing for it to run
# on, and a test that can only skip there would be one more entry in ci/skip-budget.txt. It still skips when the card is of a model the
# simulator does not know. card-host-gpu.yml runs it on a card.
# (These suites are Turbo mode's: they run with VGPU_ENTERPRISE_MODE=turbo, which `vgpu --mode turbo` sets, as the Turbo repository's CI ran them.)
find_program(VGPU_NVIDIA_SMI nvidia-smi)
if(VGPU_NVIDIA_SMI)
  add_test(NAME e2e_host_gpu
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_host_gpu.sh)
  set_tests_properties(e2e_host_gpu PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_ENTERPRISE_MODE=turbo"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 900)
endif()

# The same mode's start-up on any machine, with a stand-in driver (nvidia/tests/e2e/host_gpu_stub_driver.c): lazy, off the launch path, failing cleanly.
add_test(NAME e2e_host_gpu_stub
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_host_gpu_stub.sh)
set_tests_properties(e2e_host_gpu_stub PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_ENTERPRISE_MODE=turbo"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 1500)

# Turbo mode with memory the program maps itself (cuMemMap; docs/perf-design/12-host-gpu-turbo.md section 25), with the stand-in driver: any machine.
add_test(NAME e2e_host_gpu_vmm_stub
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_host_gpu_vmm_stub.sh)
set_tests_properties(e2e_host_gpu_vmm_stub PROPERTIES
  DEPENDS "vgpucudart;vgpucuda"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_ENTERPRISE_MODE=turbo"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)

# Turbo mode with launches that alternate between the card and the simulator while much memory is live (section 29), with the stand-in driver: any machine.
add_test(NAME e2e_host_gpu_alt_stub
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_host_gpu_alt_stub.sh)
set_tests_properties(e2e_host_gpu_alt_stub PROPERTIES
  DEPENDS "vgpucudart;vgpucuda"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_ENTERPRISE_MODE=turbo"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)

# Turbo mode on a machine with several cards (docs/perf-design/12-host-gpu-turbo.md section 17), with the stand-in driver told to show several: any machine.
add_test(NAME e2e_host_gpu_multi_stub
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_host_gpu_multi_stub.sh)
set_tests_properties(e2e_host_gpu_multi_stub PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_ENTERPRISE_MODE=turbo"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)

# Round 26 (patch 0062, docs/card-graph-r26.md): CUDA graphs and queued launches on the card in turbo mode; with the stand-in driver (any machine) and on a card.
add_test(NAME e2e_host_gpu_fusion_stub
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_host_gpu_fusion_stub.sh)
set_tests_properties(e2e_host_gpu_fusion_stub PROPERTIES
  DEPENDS "vgpucudart;vgpucuda"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_ENTERPRISE_MODE=turbo"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)
add_test(NAME e2e_host_gpu_graph_stub
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_host_gpu_graph_stub.sh)
set_tests_properties(e2e_host_gpu_graph_stub PROPERTIES
  DEPENDS "vgpucudart;vgpucuda"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_ENTERPRISE_MODE=turbo"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)
# These three need a real NVIDIA card too, and are registered as e2e_host_gpu is: only where nvidia-smi is installed.
if(VGPU_NVIDIA_SMI)
  add_test(NAME e2e_host_gpu_r36_setenv_card
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_host_gpu_r36_setenv_card.sh)
  set_tests_properties(e2e_host_gpu_r36_setenv_card PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_ENTERPRISE_MODE=turbo"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 3600)
  add_test(NAME e2e_host_gpu_r36_train_card
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_host_gpu_r36_train_card.sh)
  set_tests_properties(e2e_host_gpu_r36_train_card PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_ENTERPRISE_MODE=turbo"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 7200)
  add_test(NAME e2e_host_gpu_graph
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_host_gpu_graph.sh)
  set_tests_properties(e2e_host_gpu_graph PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_ENTERPRISE_MODE=turbo"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 900)
endif()

# The host-GPU benchmark harness (tools/bench/hostgpu/run.py, docs/perf-design/12-host-gpu-turbo.md): its self-test parses canned summary lines, classes
# canned outputs, builds the table and kills a child that hangs. No card, no simulator, no nvcc.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME hostgpu_bench_selftest
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/bench/hostgpu/run.py --dry-run)
  set_tests_properties(hostgpu_bench_selftest PROPERTIES TIMEOUT 120)
endif()

# Section 26 (numerics) of docs/perf-design/12-host-gpu-turbo.md: the comparison scripts of data/numerics, on synthetic inputs, and the same test
# against six damaged copies of the scripts (each must fail). No card, no simulator, no nvcc.
if(Python3_Interpreter_FOUND)
  add_test(NAME numerics_selftest
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/docs/perf-design/data/numerics/selftest.py)
  add_test(NAME numerics_mutations
           COMMAND bash ${CMAKE_SOURCE_DIR}/docs/perf-design/data/numerics/mutations.sh)
  set_tests_properties(numerics_selftest numerics_mutations PROPERTIES TIMEOUT 120)
endif()

# Tier 2 (src/sass/jit.hpp, VGPU_JIT=1) against the tier, on the same programs: results and every counter, with the JIT forced on at once, one
# and four host threads, a warm cache, the faults of sass_tier_steps, and every way the JIT can fail (the output must not change).
# Seven shards (VGPU_JIT_SHARD, run_sass_jit.sh): sass_tier's variants, jit_loops' (loops and branches in generated code), sass_tier_steps' faults and region caps, its two step-limit
# bisections (gather, shared), the random kernels, and the failure modes. One process it took 1611 s in the unit job
# (the steps stage alone 1089 s, most of it synchronous host-compiler runs); the shards are independent (each has its own cache
# directories) and together are the stages of the whole run, once each (e2e_sass_jit_shards_partition proves it).
vgpu_shard_tests(e2e_sass_jit ENV_VAR VGPU_JIT_SHARD LIST_ENV VGPU_JIT_LIST SPECS tier loops steps steps_gather steps_shared random modes
  COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_jit.sh
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  PROPERTIES DEPENDS vgpucudart SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 3600)
# The whole matrix (every program on every architecture, three random seeds): about an hour on an idle 16-CPU machine, so it runs only
# where VGPU_NIGHTLY=1 (the schedule-only `jit` job of .github/workflows/sass-ptx.yml) and SKIPs elsewhere. e2e_sass_jit above is the PR gate.
add_test(NAME e2e_sass_jit_full
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_jit.sh --full)
set_tests_properties(e2e_sass_jit_full PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 14400)

# SASS on every architecture: programs built for each generation's SASS, sm_75
# to sm_120, run by default and on their PTX, which must agree. sm_100 and
# sm_120 need CUDA 12.8's nvcc; older ones skip those. nvidia/docs/sass.md.
if(TARGET vgpucudart)
  add_test(NAME e2e_sass_archs COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_archs.sh)
  set_tests_properties(e2e_sass_archs PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 3600)
endif()

# One program on every NVIDIA profile (nvidia/tests/e2e/run_xarch.sh): built once as PTX and run on t4, a100, a10g, l4, h100, h200, b200 and rtx5090
# (ptx), or built for each generation and run on the SASS engine (native). Profiles must agree except where nvidia/tests/e2e/xarch_expect.sh says
# why not. A short list on pull requests; VGPU_NIGHTLY=1 (differential.yml) runs every standalone program of nvidia/tests/e2e.
# ptx is five shards (VGPU_XARCH_SHARD=k/n): the script's items are one program at one virtual architecture (132 of them), every fifth each, built and
# run by the shard that has it. One process took 1411 s under ASan + UBSan on a quiet 16-vCPU host (59 s in Release), about 900 s of it the 24 runs of
# group_ballot_barrier (about 37 s each), and hit the 1800 s limit twice on busy shared runners (PR #792). The passes of one program go to different shards, so
# its runs are spread too; about 10 min is the longest estimated for a shard. e2e_xarch_ptx_shards_partition proves the shards are the whole run, once each.
# native takes 3 min under ASan and stays one test.
if(TARGET vgpucudart)
  vgpu_shard_tests(e2e_xarch_ptx ENV_VAR VGPU_XARCH_SHARD LIST_ENV VGPU_XARCH_LIST SPECS 0/5 1/5 2/5 3/5 4/5
    COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_xarch.sh
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" "VGPU_XARCH_MODE=ptx"
    PROPERTIES DEPENDS vgpucudart SKIP_REGULAR_EXPRESSION "^SKIP:" RESOURCE_LOCK nvcc_memory
               TIMEOUT 1800)   # a hang fails in 30 min, not 6 h
  add_test(NAME e2e_xarch_native COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_xarch.sh)
  set_tests_properties(e2e_xarch_native PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_XARCH_MODE=native"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    RESOURCE_LOCK nvcc_memory
    TIMEOUT 1800)   # 3 min under ASan on a quiet host; a hang fails in 30 min, not 6 h
endif()

# Differential execution and determinism in exact mode (nvidia/tests/e2e/run_differential.sh). diff: the SASS engine against the PTX interpreter, one
# host thread each: output, memory after every launch, the launches and the counters both engines define alike. determinism: one program, several
# runs (CPU affinity, niceness, environment size, VGPU_EXACT_THREADS, replayable warp schedulers) that must leave the same output, counters and memory.
# A short list on pull requests; VGPU_NIGHTLY=1 (the `differential` job of .github/workflows/sass-ptx.yml) runs every program on every architecture.
if(TARGET vgpucudart)
  foreach(_m diff determinism)
    add_test(NAME e2e_differential_${_m} COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_differential.sh ${_m})
    set_tests_properties(e2e_differential_${_m} PROPERTIES
      DEPENDS vgpucudart
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      RESOURCE_LOCK nvcc_memory
      TIMEOUT 3600)
  endforeach()
endif()

# The device runtime (cudadevrt): cdp_device_api and cdp1_device_sync alone, on four generations,
# as e2e_sass_archs runs them among the rest (nvidia/docs/sass.md, "Device runtime").
if(TARGET vgpucudart)
  add_test(NAME e2e_device_runtime COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_archs.sh)
  set_tests_properties(e2e_device_runtime PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_SASS_PROGRAMS=cdp_device_api:75 cdp1_device_sync:75:89;VGPU_SASS_ARCHS=sm_75 sm_86 sm_90 sm_120"
    TIMEOUT 1800)
  # Blackwell's packed fp32 (FFMA2, FMUL2, FADD2) through nvcc and ptxas for sm_100: the SASS engine, the PTX engine and the tier print
  # the same, and the host's arithmetic agrees (e2e_sass_archs runs it with the rest).
  add_test(NAME e2e_packed_f32x2 COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_archs.sh)
  set_tests_properties(e2e_packed_f32x2 PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_SASS_PROGRAMS=packed_f32x2:100:100 packed_f32x2:100a;VGPU_SASS_ARCHS=sm_100 sm_100a"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 1800)
  # The *.sync warp instructions' member masks, as an RTX 3060 (sm_86) ran them, on both engines
  # (e2e_sass_archs runs it with the rest).
  add_test(NAME e2e_sync_masks COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_sass_archs.sh)
  set_tests_properties(e2e_sync_masks PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_SASS_PROGRAMS=sync_masks:86:86;VGPU_SASS_ARCHS=sm_86"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
endif()

# A grid-wide barrier through cooperative_groups, unmodified. Checks the
# barrier holds, that a grid too large to be resident is refused rather than
# hung, and that the same kernel launched ordinarily fails loudly.
add_test(NAME e2e_cooperative_grid
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cooperative_grid.sh)
set_tests_properties(e2e_cooperative_grid PROPERTIES
  DEPENDS vgpucudart
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# The shim compiled against NVIDIA's own cuda.h. This is the only test that can
# see a signature or an enum value that has drifted from the toolkit -- the shim
# is written against a clean-room header, so nothing else in the build compares
# the two. It existed unregistered for a while, which is how ten device
# attributes came to be filed under the wrong numbers.
add_test(NAME e2e_reserved_smem_attr COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_reserved_smem_attr.sh)
set_tests_properties(e2e_reserved_smem_attr PROPERTIES
  DEPENDS "vgpucuda;vgpucudart"
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 300)
add_test(NAME e2e_driver_abi COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_driver_abi.sh)
set_tests_properties(e2e_driver_abi PROPERTIES
  DEPENDS vgpucuda
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# The virtual memory management API through a real program: reserve, create,
# map, grant access, run a kernel, grow the buffer in place, unmap. Also
# compiled against the vendor header, since it passes the vendor's structs.
add_test(NAME e2e_vmm COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_vmm.sh)
set_tests_properties(e2e_vmm PROPERTIES
  DEPENDS vgpucuda
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)

# Stream-ordered memory pools and managed-memory hints: a pool caches what is
# freed to it, hands it back and reports what it holds, which is what an async
# allocator reads; and advice set on managed memory reads back.
if(TARGET vgpucudart)
  add_test(NAME e2e_mempool COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_mempool.sh)
  set_tests_properties(e2e_mempool PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# Device memory shared between two processes (CUDA IPC). Two processes on
# purpose: a handle that only worked inside one process would pass a
# single-process test and be useless for what the API is for.
if(TARGET vgpucudart)
  add_test(NAME e2e_ipc COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_ipc.sh)
  set_tests_properties(e2e_ipc PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 1200)
endif()

# A graph built node by node rather than captured: a diamond of dependencies,
# launched, then given new parameters without being rebuilt.
if(TARGET vgpucudart)
  add_test(NAME e2e_graph_build COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_build.sh)
  set_tests_properties(e2e_graph_build PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# The graph node types that are not device work -- a host function, an event
# recorded and one waited on -- and a node switched off in an instantiated graph.
if(TARGET vgpucudart)
  add_test(NAME e2e_graph_nodes COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_nodes.sh)
  set_tests_properties(e2e_graph_nodes PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# Conditional graph nodes -- IF, IF/ELSE, WHILE and SWITCH, decided by a
# kernel's cudaGraphSetConditional -- and capture into an existing graph.
if(TARGET vgpucudart)
  add_test(NAME e2e_graph_conditional COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_conditional.sh)
  set_tests_properties(e2e_graph_conditional PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "SKIP:"
    TIMEOUT 600)
endif()

# Checks on the code rather than on behaviour, each guarding a class of bug that
# shipped once: an entry point that puts work on a stream without knowing about
# capture (the work goes missing from every replay), and a shim library with a
# reference nothing can resolve (it cannot be loaded by anything that binds at
# load time).
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME lint_capture_coverage
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_capture_coverage.py)
  # The pip wheel's backend and launcher on a fake stage, the conda recipe's facts, and that only a manual workflow can publish
  # (docs/packaging.md; seconds, no build).
  add_test(NAME lint_packaging
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_packaging.py)
  set_tests_properties(lint_packaging PROPERTIES TIMEOUT 120)
  # A curl that downloads a file retries on any error (a dropped HTTP/2 stream is not retried by --retry alone).
  add_test(NAME lint_curl_retries
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_curl_retries.py)
  # The pieces of scripts/pgo-build.sh (training runner, profile fingerprint, gcc's merge and the strict use step) on a tiny
  # manifest and a tiny C program: seconds, no simulator build. Skipped (77) where gcc or gcov-tool is missing.
  add_test(NAME lint_pgo_pipeline COMMAND bash ${CMAKE_SOURCE_DIR}/tests/lint/check_pgo_pipeline.sh)
  set_tests_properties(lint_pgo_pipeline PROPERTIES SKIP_RETURN_CODE 77)
  # Relative links, anchors and docs/*.md references in the Markdown files resolve (seconds, no build).
  add_test(NAME lint_doc_links
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tests/lint/check_doc_links.py ${CMAKE_SOURCE_DIR})
  # Every VGPU_*/PSIM_* variable and --flag the user documentation names exists in the source, and the source's user-facing ones are
  # documented (or listed with a reason in tests/lint/doc_drift_internal.txt); the checker's rules run on a synthetic tree.
  add_test(NAME lint_doc_drift
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tests/lint/check_doc_drift.py ${CMAKE_SOURCE_DIR})
  add_test(NAME lint_doc_drift_selftest
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tests/lint/check_doc_drift.py selftest)
  # The skipped-test budget (ci/skip-budget.txt): every entry has a reason, the total adds up, ci.yml allows exactly the
  # budgeted skips; the checker's own rules run on synthetic input (seconds, no build).
  add_test(NAME lint_skip_budget
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/ci/skip_budget.py lint ${CMAKE_SOURCE_DIR})
  add_test(NAME lint_skip_budget_selftest
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/ci/skip_budget.py selftest)
  # The profile counts in docs/status.md (and the digits restated in README, CONTRIBUTING, ARCHITECTURE) match the profile files.
  add_test(NAME lint_profile_counts
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tests/lint/check_profile_counts.py ${CMAKE_SOURCE_DIR})
  # Architecture facts of five microbenchmark papers (arXiv 2507.10789, 2501.12084, 2605.04178, 2508.12743, 2610.20354) against the profiles
  # (docs/numerics/architecture-microbenchmark-papers.md; seconds, no build, no GPU).
  add_test(NAME lint_paper_arch_facts
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tests/lint/check_paper_arch_facts.py ${CMAKE_SOURCE_DIR})
  # The pinned vectors of the opt-in AMD matrix-core models (vectors.txt, paper_directed.txt) are what their generators write.
  add_test(NAME lint_mfma_vectors
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_mfma_vectors.py ${CMAKE_SOURCE_DIR})
  # The accuracy-coverage matrix (docs/accuracy/accuracy-coverage.md) and the replay set (tests/ci/card-replay.tsv) are what tools/accuracy/coverage_matrix.py writes,
  # and every recorded card dump is listed in tools/accuracy/evidence.tsv with a test that reads it (seconds, no build, no GPU).
  add_test(NAME lint_accuracy_coverage
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/accuracy/coverage_matrix.py check)
  # The block-FMA and Xscope-style tools (#664, #730): their selftests, the family against the cards' recorded vectors, the AMD card-run analysis.
  add_test(NAME numerics_tools
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tests/numerics/check_numerics_tools.py ${CMAKE_SOURCE_DIR})
  set_tests_properties(numerics_tools PROPERTIES TIMEOUT 300)
  # A profile's `measured` provenance needs a vectors file that backs it (selftest, then the tree).
  add_test(NAME lint_provenance_vectors_selftest
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tests/lint/check_provenance_vectors.py --selftest)
  add_test(NAME lint_provenance_vectors
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tests/lint/check_provenance_vectors.py ${CMAKE_SOURCE_DIR})
  # The card-oracle diff: manifest, driver verdicts (on stubs) and workflow (seconds, no build, no GPU).
  add_test(NAME lint_oracle_diff COMMAND bash ${CMAKE_SOURCE_DIR}/tests/lint/check_oracle_diff.sh)
  # tools/bench/real/short.py puts every perf sample of a short program in a start-up phase by its call chain; the
  # rules are checked against chains of the shapes perf gives (seconds, no build, no perf).
  add_test(NAME lint_short_split_selftest
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/bench/real/short.py selftest)
  # A key repeated in a workflow file makes GitHub refuse the whole file (it then runs on every push as a
  # failure with no jobs, and its schedule stops): the check reads every workflow for one.
  add_test(NAME lint_workflow_yaml
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_workflow_yaml.py)
  # Every heavy job of a workflow that runs on pull requests starts with the
  # merge-conflict guard, so a new one cannot spend runner time on a PR that conflicts.
  add_test(NAME lint_pr_guard_coverage
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_pr_guard_coverage.py)
  # A `! cmd` line of a workflow step that is not the step's last command never fails the step (bash ignores
  # errexit for a negated command); the lint finds those in the workflows, actions and docs examples, and its
  # self-test checks that it finds what it is for.
  add_test(NAME lint_negated_commands
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_negated_commands.py)
  add_test(NAME lint_negated_commands_selftest
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_negated_commands.py --self-test)
  # Every job that can land on the shared burst pool carries the pool owner's resource cap
  # (BURST_CONTAINER_OPTIONS, or BURST_MEM_LIMIT_GIB and BURST_JOBS_MAX for a job outside a container).
  add_test(NAME lint_burst_cap
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_burst_cap.py)
  # The ASan job runs the suite in thirds (ctest -I N,,3, one matrix job each): the matrix, the stride and the job's own
  # time limit must agree, or part of the suite silently stops running under the sanitizer.
  add_test(NAME lint_sanitizer_shards
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_sanitizer_shards.py)
  # The AMD interpreter's instruction ladders are switches on the name's hash (amd/tools/ladder-to-switch.py): a merge that
  # brings an if-ladder back (or a `break` that makes the converter skip a chain) costs a hash comparison per rung per instruction.
  add_test(NAME lint_amd_ladders
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_ladders.py)
  # The hot translation units are plain machine code on 64-byte function boundaries (VGPU_HOT_UNIT_FLAGS): read from their object files.
  # (Not under a sanitizer or in a Debug build: GCC applies -falign-functions only when optimizing, so an -O0 object has template instances on 1-byte boundaries.)
  if(NOT CMAKE_CXX_FLAGS MATCHES "fsanitize" AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_test(NAME lint_hot_unit_layout
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_hot_unit_layout.py ${CMAKE_BINARY_DIR}/CMakeFiles/vgpu.dir)
  endif()
  # Every exported runtime and driver function is a call a profiler is told of,
  # and the driver shim takes the argument sizes the toolkit declares (CUPTI
  # reads them by those sizes).
  add_test(NAME lint_cupti_coverage
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_cupti_coverage.py)
  add_test(NAME lint_driver_arg_sizes
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_driver_arg_sizes.py
                   ${CUDA_ABI_INCLUDE})
  set_tests_properties(lint_driver_arg_sizes PROPERTIES SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 300)
  # Every ABI the toolkit's typedef headers name is in the table cuGetProcAddress resolves by (pantheonsim #626).
  add_test(NAME lint_driver_proc_versions
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/gen_driver_proc_versions.py --check "${CUDA_ABI_INCLUDE}")
  set_tests_properties(lint_driver_proc_versions PROPERTIES SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 60)
  # Every function cuda_runtime_api.h and cuda.h declare is a name the built shims export.
  add_test(NAME lint_header_exports
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_header_exports.py ${CUDA_ABI_INCLUDE})
  set_tests_properties(lint_header_exports PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 300)
  # libcuda and libcudart both contain libvgpu.a, so a data symbol defined with external linkage in
  # shared code is defined twice in a process that loads both, and AddressSanitizer's ODR check
  # aborts it (kSysfsFiles, kHwmonFiles, simd's g_kernels all failed CI that way, hours after the
  # push). This finds one in the plain build; the self-test checks that it does.
  add_test(NAME lint_odr_globals
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_odr_globals.py)
  set_tests_properties(lint_odr_globals PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 300)
  add_test(NAME lint_odr_globals_selftest
           COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_odr_globals_selftest.sh)
  set_tests_properties(lint_odr_globals_selftest PROPERTIES
    ENVIRONMENT "CXX=${CMAKE_CXX_COMPILER}"
    SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 300)
endif()
# The leak sweep (below, and the CI step "Leak sweep") reads the logs of the e2e tests; this checks that it finds a leak, a second
# resource beside a listed one, and a listed entry that is stale.
add_test(NAME lint_leak_sweep_selftest COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_leak_sweep_selftest.sh)
set_tests_properties(lint_leak_sweep_selftest PROPERTIES SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 120)
add_test(NAME lint_shim_symbols COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_shim_symbols.sh)
set_tests_properties(lint_shim_symbols PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 300)
# The std::variant dispatch tables must stay local to each shim (VGPU_LOCAL_STD_TABLES): exported, their long names were a quarter of a
# small program's user cycles at every process start.
add_test(NAME lint_shim_dynsyms COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_shim_dynsyms.sh)
set_tests_properties(lint_shim_dynsyms PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 300)
# No shim library takes static TLS (glibc leaves ~1.6 KB for every library loaded late).
# (Not under a sanitizer: its runtime keeps initial-exec thread-locals in every library it is linked into, so the check would report the
# runtime, not the simulator.)
if(NOT CMAKE_CXX_FLAGS MATCHES "fsanitize")
  add_test(NAME lint_static_tls COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_static_tls.sh)
  set_tests_properties(lint_static_tls PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)
endif()

# The PTX interpreter's gather_words / scatter_words start on a 64-byte boundary (a page-crossing placement cost the mma_ptx workload 2 to 6%).
add_test(NAME lint_ptx_word_moves_aligned COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_ptx_word_moves_aligned.sh)
set_tests_properties(lint_ptx_word_moves_aligned PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 120)

# No file under NVIDIA's proprietary terms in the tree, and the fetch that
# stands in for the cuDNN headers that used to be vendored.
add_test(NAME lint_no_proprietary_nvidia COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_no_proprietary_nvidia.sh)
add_test(NAME lint_cudnn_header_fetch COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_cudnn_header_fetch.sh)
set_tests_properties(lint_cudnn_header_fetch PROPERTIES TIMEOUT 300)

# ci/jobs.sh sizes CI's parallelism to the memory a machine has and refuses a heavy
# job that cannot fit; synthetic meminfo and cgroup files stand in for the machine.
add_test(NAME lint_ci_jobs COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_ci_jobs.sh)
set_tests_properties(lint_ci_jobs PROPERTIES TIMEOUT 120)
# ci/external/suites.sh's verdicts, on stand-in programs: gpu-burn's "errors: 0", and a benchmark too large for the machine.
add_test(NAME lint_external_suites COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_external_suites.sh)
set_tests_properties(lint_external_suites PROPERTIES TIMEOUT 120)
# The CI profile (tests/ci/test-profile.tsv, docs/ci/ci-test-audit.md): every test has a row, and the sanitizer and lint jobs pick tests by the labels
# set from it at the end of this file. These three check the profile, which paths a pull request needs the heavy jobs for, and the per-test
# memory sampler. They are pure checks of files, so the sanitizer jobs of a pull request leave them to the plain builds.
add_test(NAME lint_changed_paths COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_changed_paths.sh)
set_tests_properties(lint_changed_paths PROPERTIES TIMEOUT 120)
add_test(NAME lint_peak_sampler COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_peak_sampler.sh)
set_tests_properties(lint_peak_sampler PROPERTIES TIMEOUT 120)
if(Python3_Interpreter_FOUND)
  add_test(NAME lint_ci_shards COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tests/lint/check_ci_profile.py)
  # Every ctest test has a row; in a sanitizer build, which registers a few tests fewer, a row may have no test.
  if(CMAKE_CXX_FLAGS MATCHES "fsanitize")
    set(_vgpu_profile_subset --subset)
  else()
    set(_vgpu_profile_subset "")
  endif()
  add_test(NAME lint_ci_profile
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tests/ci/ci_profile.py check-ctest ${CMAKE_BINARY_DIR} ${_vgpu_profile_subset})
  set_tests_properties(lint_ci_profile PROPERTIES TIMEOUT 300)
endif()
# The memory reservation is released by every job that takes it (and its ledger mounted into the
# pool's containers), and the setup action saves its build cache right after the build.
add_test(NAME lint_ci_reservation
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_ci_reservation.py)

# scripts/apt-mirror-fallback.sh points apt at archive.ubuntu.com when the runner image's mirror host does not resolve, and scripts/apt-retry.sh
# moves it to the next mirror when apt-get fails or stalls (a 503, a hang); the hosted-runner steps use them, and
# every hosted-runner apt-get goes through the second.
add_test(NAME lint_apt_mirror_fallback COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_apt_mirror_fallback.sh)
set_tests_properties(lint_apt_mirror_fallback PROPERTIES TIMEOUT 60)

# The nightly version matrix (CUDA 12.4 to 13.5, ROCm 6.4 to 7.2) covers its whole range and is not per-PR, and docs/install.md,
# which the clean-install workflow runs step by step, extracts and is complete.
add_test(NAME lint_version_matrix COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/lint/check_version_matrix.py)
add_test(NAME lint_install_steps COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_install_steps.sh)
set_tests_properties(lint_install_steps PROPERTIES TIMEOUT 60)

# scripts/thp-always.sh sets transparent huge pages to always on a GitHub-hosted runner shipped with madvise, when it can,
# and never fails the action's step (#551).
add_test(NAME lint_thp_always COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_thp_always.sh)
set_tests_properties(lint_thp_always PROPERTIES TIMEOUT 60)

# The merge-conflict guards (ci/pr-guard.sh at the start of a heavy job,
# ci/cancel-conflicting-prs.sh after main moves) against a fake gh and curl.
add_test(NAME lint_pr_guard COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_pr_guard.sh)
set_tests_properties(lint_pr_guard PROPERTIES TIMEOUT 120)

# ci/cancel-stale-runs.sh (the runs of merged, closed and superseded pull requests) against a fake gh.
add_test(NAME lint_cancel_stale_runs COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_cancel_stale_runs.sh)
set_tests_properties(lint_cancel_stale_runs PROPERTIES TIMEOUT 60)

# ci/external/hip-tests.sh's per-case limits against a fake Catch2 suite: a case of a slow suite
# (HT_SLOW_SUITES) that does not finish is SLOW, not a failure; other suites still fail on a timeout.
add_test(NAME lint_hip_tests_runner COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_hip_tests_runner.sh)
set_tests_properties(lint_hip_tests_runner PROPERTIES TIMEOUT 120)

# The "workloads failing on main" issue (ci/track-workloads-issue.sh) against a fake
# gh: a failure opens or updates it, a pass closes it, a cancelled run touches nothing.
add_test(NAME lint_workloads_issue COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_workloads_issue.sh)
# The version is written once, in CMakeLists.txt's project(), and no source file writes a version of its own.
add_test(NAME lint_version COMMAND ${CMAKE_SOURCE_DIR}/tests/lint/check_version.sh)
set_tests_properties(lint_workloads_issue PROPERTIES TIMEOUT 120)

# Copies and fills with a shape in graphs, and the async copies a capture has to
# record rather than run; two simulated devices, for the peer copy.
if(TARGET vgpucudart)
  add_test(NAME e2e_graph_shapes COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_shapes.sh)
  set_tests_properties(e2e_graph_shapes PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# Stream capture across streams -- fork, join, and the documented refusals --
# and host functions, events, allocation, cooperative launches and graph
# launches on a capturing stream.
if(TARGET vgpucudart)
  add_test(NAME e2e_capture_streams COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_capture_streams.sh)
  set_tests_properties(e2e_capture_streams PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# Edge cases of the runtime and the math libraries against an RTX 3060 (CUDA 13.0): the last error of every failed
# call, copy kinds, 2D pitches, allocation flags, invalidated captures, and the cuBLAS, cuSOLVER and cuSPARSE
# argument checks and status texts (nvidia/tests/e2e/card_edges_*.cu).
if(TARGET vgpucudart)
  foreach(_edge last_error copy_kind pitch alloc_flags capture)
    add_test(NAME e2e_card_edges_${_edge} COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_card_edges.sh ${_edge})
    set_tests_properties(e2e_card_edges_${_edge} PROPERTIES
      DEPENDS vgpucudart
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      TIMEOUT 300)
  endforeach()
endif()
foreach(_edge cublas cusolver cusparse)
  if(TARGET vgpucudart AND TARGET vgpu${_edge})
    add_test(NAME e2e_card_edges_${_edge} COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_card_edges.sh ${_edge} -l${_edge})
    set_tests_properties(e2e_card_edges_${_edge} PROPERTIES
      DEPENDS "vgpucudart;vgpu${_edge}"
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      TIMEOUT 300)
  endif()
endforeach()
# cusparseSpMV's workspace sizes and the lines it prints for its refusals (card_edges_spmv.cu).
if(TARGET vgpucudart AND TARGET vgpucusparse)
  add_test(NAME e2e_card_edges_spmv COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_card_edges.sh spmv -lcusparse)
  set_tests_properties(e2e_card_edges_spmv PROPERTIES
    DEPENDS "vgpucudart;vgpucusparse"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 300)
endif()
# cuBLAS's level-2 and GEMM argument checks and the lines it prints for them (card_edges_blas2.cu), and the driver's
# current context against the runtime's calls (card_edges_context.cu).
if(TARGET vgpucudart AND TARGET vgpucublas)
  # (card_edges_blas3.cu: the level-3 routines' and the extensions' lines.)
  foreach(_blas blas2 blas3)
    add_test(NAME e2e_card_edges_${_blas} COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_card_edges.sh ${_blas} -lcublas)
    set_tests_properties(e2e_card_edges_${_blas} PROPERTIES
      DEPENDS "vgpucudart;vgpucublas"
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      TIMEOUT 300)
  endforeach()
endif()
if(TARGET vgpucudart AND TARGET vgpucuda)
  # (card_edges_module_arch.cu: the module loaders handed code for another GPU.)
  foreach(_drv context module_arch)
    add_test(NAME e2e_card_edges_${_drv} COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_card_edges.sh ${_drv} -lcuda)
    set_tests_properties(e2e_card_edges_${_drv} PROPERTIES
      DEPENDS "vgpucudart;vgpucuda"
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      TIMEOUT 300)
  endforeach()
endif()

# The session's ncu: Nsight Compute's command line answered from the simulator's
# counters, checked against kernels whose metrics follow from their addresses.
if(TARGET vgpucudart)
  add_test(NAME e2e_ncu COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_ncu.sh)
  set_tests_properties(e2e_ncu PROPERTIES
    DEPENDS "vgpucudart;vgpu_cli"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# Streams are distinct -- a capture on one does not take another's work -- and
# answer for their own flags, priority, device, id and attributes.
if(TARGET vgpucudart)
  add_test(NAME e2e_stream_identity COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_stream_identity.sh)
  set_tests_properties(e2e_stream_identity PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# What a program is told about its device: the runtime, the driver and
# cudaDeviceProp agree, a device has one identity for CUDA and NVML, and the
# simulated RTX 3060 answers what the card does.
if(TARGET vgpucudart AND TARGET vgpucuda)
  add_test(NAME e2e_device_attributes COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_device_attributes.sh)
  set_tests_properties(e2e_device_attributes PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER, as the driver reads them.
if(TARGET vgpucudart AND TARGET vgpucuda)
  add_test(NAME e2e_cuda_visible_devices COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cuda_visible_devices.sh)
  set_tests_properties(e2e_cuda_visible_devices PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# cudaDeviceSetLimit and cudaDeviceGetLimit, with the heap limit governing
# malloc() in a kernel.
if(TARGET vgpucudart)
  add_test(NAME e2e_device_limits COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_device_limits.sh)
  set_tests_properties(e2e_device_limits PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
  # The limits as a Tesla T4 and an A10G answered them (printf FIFO default, refused values, persisting L2, access policy window).
  add_test(NAME e2e_limits_card COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_limits_card.sh)
  set_tests_properties(e2e_limits_card PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # The device heap is one per device, for both engines, and a reset empties it.
  add_test(NAME e2e_device_heap COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_device_heap.sh)
  set_tests_properties(e2e_device_heap PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# A cooperative launch through cudaLaunchKernelEx, and a library splicing nodes
# into a stream capture through the capture queries.
if(TARGET vgpucudart)
  add_test(NAME e2e_capture_splice COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_capture_splice.sh)
  set_tests_properties(e2e_capture_splice PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# wgmma: Hopper's warpgroup MMA, checked against CuTe's layouts and descriptors
# across every swizzle mode and element type. Fetches a pinned CUTLASS release
# (headers only) into the build directory unless CUTLASS_DIR names one.
if(TARGET vgpucudart)
  add_test(NAME e2e_wgmma_cute COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_wgmma_cute.sh)
  set_tests_properties(e2e_wgmma_cute PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 900)
  # The e4m3 / e5m2 sum of wgmma on an H100 profile, recorded H100 and H200 vectors through a real wgmma, SASS and PTX engines (tc_fp8.hpp).
  add_test(NAME e2e_wgmma_fp8_vectors COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_wgmma_fp8_vectors.sh)
  set_tests_properties(e2e_wgmma_fp8_vectors PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
  # The plain e4m3 / e5m2 mma.sync of an H100 profile against 20,000 vectors recorded on our own H100 (f32 accumulator enforced, f16 reported), SASS and PTX engines.
  add_test(NAME e2e_fp8_h100_card COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_fp8_h100_card.sh)
  set_tests_properties(e2e_fp8_h100_card PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 900)
  # The same for a B200 profile against 20,000 vectors recorded on our own B200 (2026-12-17), SASS and PTX engines.
  add_test(NAME e2e_fp8_b200_card COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_fp8_b200_card.sh)
  set_tests_properties(e2e_fp8_b200_card PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 900)
  # The f16, bf16 and tf32 sum of wgmma on an H100 profile: recorded H100 mma.sync vectors through a real wgmma with a non-zero accumulator, SASS and PTX engines (tc_forms.hpp).
  add_test(NAME e2e_wgmma_vectors COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_wgmma_vectors.sh)
  set_tests_properties(e2e_wgmma_vectors PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# TMA: a CUTLASS-style Hopper GEMM (clusters, a TMA pipeline, wgmma) checked
# exactly, CuTe's TMA reduce-add and device-side descriptor retargeting, and
# CUTLASS's own TMA and bulk-copy unit tests run unmodified.
if(TARGET vgpucudart)
  add_test(NAME e2e_tma_gemm_cute COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_tma_gemm_cute.sh)
  set_tests_properties(e2e_tma_gemm_cute PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 900)
  add_test(NAME e2e_tma_reduce_cute COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_tma_reduce_cute.sh)
  set_tests_properties(e2e_tma_reduce_cute PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 900)
  add_test(NAME e2e_tma_im2col COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_tma_im2col.sh)
  set_tests_properties(e2e_tma_im2col PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
  add_test(NAME e2e_tensormap_replace_cute COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_tensormap_replace_cute.sh)
  set_tests_properties(e2e_tensormap_replace_cute PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 900)
  add_test(NAME e2e_cutlass_hopper COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cutlass_hopper.sh)
  # Long enough for the six compiles to run one after another on a small runner.
  set_tests_properties(e2e_cutlass_hopper PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 3600)
endif()

# CUTLASS's own GEMM tests, the cases that found interpreter bugs (see the
# script), and a split-K style semaphore between blocks on several host threads.
if(TARGET vgpucudart)
  add_test(NAME e2e_cutlass_gemm COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cutlass_gemm.sh)
  set_tests_properties(e2e_cutlass_gemm PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 3600)
  # CUTLASS's SM100 GEMM tests on a simulated B200: Tensor Memory, tcgen05,
  # CTA pairs and cluster launch control.
  add_test(NAME e2e_cutlass_sm100 COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cutlass_sm100.sh)
  set_tests_properties(e2e_cutlass_sm100 PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 5400)
  # CUTLASS's SM120 GEMM tests on a simulated RTX 5090: mma.sync's fp4/fp6,
  # block-scaled and sparse kinds, and ldmatrix's .b8x16 expansion.
  add_test(NAME e2e_cutlass_sm120 COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cutlass_sm120.sh)
  set_tests_properties(e2e_cutlass_sm120 PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 5400)
  add_test(NAME e2e_cutlass_sm100_conv COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cutlass_sm100_conv.sh)
  set_tests_properties(e2e_cutlass_sm100_conv PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 7200)
  add_test(NAME e2e_cutlass_fmha COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cutlass_fmha.sh)
  set_tests_properties(e2e_cutlass_fmha PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 5400)

  add_test(NAME e2e_cutlass_sm103 COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_cutlass_sm103.sh)
  set_tests_properties(e2e_cutlass_sm103 PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 5400)
  add_test(NAME e2e_block_semaphore COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_block_semaphore.sh)
  set_tests_properties(e2e_block_semaphore PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# Every WMMA shape and element type through mma.h.
if(TARGET vgpucudart)
  add_test(NAME e2e_wmma_types COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_wmma_types.sh)
  set_tests_properties(e2e_wmma_types PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# Which matrix element each WMMA fragment element is, for every shape and type (the card's layout), and the accumulator-masked-by-an-A-
# fragment pattern of tiny-cuda-nn's fused backward pass; on the SASS engine and on the PTX engine.
if(TARGET vgpucudart)
  add_test(NAME e2e_wmma_fragment_layout COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_wmma_fragment_layout.sh)
  set_tests_properties(e2e_wmma_fragment_layout PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
endif()

# Dynamic parallelism: device-side launches, nesting, order, named streams.
if(TARGET vgpucudart)
  add_test(NAME e2e_dynamic_parallelism COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_dynamic_parallelism.sh)
  set_tests_properties(e2e_dynamic_parallelism PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# Device-side graph launch and %current_graph_exec, on both engines.
if(TARGET vgpucudart)
  add_test(NAME e2e_device_graph_launch COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_device_graph_launch.sh)
  set_tests_properties(e2e_device_graph_launch PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# Distributed shared memory through cooperative_groups' cluster API.
if(TARGET vgpucudart)
  add_test(NAME e2e_dsmem_cluster COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_dsmem_cluster.sh)
  set_tests_properties(e2e_dsmem_cluster PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# stmatrix: where the warp's registers land in shared memory, and that it is the
# inverse of ldmatrix. Needs a toolkit that assembles sm_90; skips otherwise.
if(TARGET vgpucudart)
  add_test(NAME e2e_stmatrix COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_stmatrix.sh)
  set_tests_properties(e2e_stmatrix PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# Memory a graph owns: an allocation node, a free node, what the graph-memory
# attributes report, and a trim that keeps the address it documents as fixed.
if(TARGET vgpucudart)
  # PyTorch's CUDA build, unmodified: the whole-model checks the AMD GPUs run
  # (amd/tests/pytorch/models.py), through `vgpu run --preload`, where a Python
  # with PyTorch for CUDA 13 is installed (VGPU_TORCH_CUDA_PYTHON); they skip
  # elsewhere. One GPU per SASS image the wheel carries (sm_75, 80, 86, 90,
  # 100, 120): its kernels run as that machine code. nvidia/docs/pytorch.md.
  foreach(_gpu t4 a100 rtx3060 h100 b200 rtx5090)
    add_test(NAME e2e_pytorch_models_${_gpu} COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_pytorch.sh
             ${CMAKE_SOURCE_DIR}/amd/tests/pytorch/models.py 12 nvidia/${_gpu})
    set_tests_properties(e2e_pytorch_models_${_gpu} PROPERTIES
      DEPENDS "vgpu_cli;vgpucudart;vgpucuda;vgpucudnn;vgpucublas"
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      RUN_SERIAL TRUE
      TIMEOUT 1800)
  endforeach()
  # One operator at a time against the CPU (nvidia/tests/pytorch/ops.py): the
  # libraries PyTorch ships -- cuBLAS/cuBLASLt (fp8 included), cuDNN, cuFFT,
  # cuRAND, cuSOLVER, cuSPARSE -- each SDPA backend, autocast, and the
  # jiterator's NVRTC kernels.
  add_test(NAME e2e_pytorch_ops_rtx5090 COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_pytorch.sh
           ${CMAKE_SOURCE_DIR}/nvidia/tests/pytorch/ops.py 71 nvidia/rtx5090)
  set_tests_properties(e2e_pytorch_ops_rtx5090 PROPERTIES
    DEPENDS "vgpu_cli;vgpucudart;vgpucuda;vgpucudnn;vgpucublas"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    RUN_SERIAL TRUE
    TIMEOUT 1800)
  # torch.distributed across two processes (nvidia/tests/pytorch/distributed.py): the
  # collectives, then a network trained with DistributedDataParallel, tensor
  # parallelism, pipeline parallelism and FullyShardedDataParallel, each against one
  # process on the whole batch. PyTorch's NCCL backend on the simulator's libnccl.
  add_test(NAME e2e_pytorch_distributed COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_pytorch_distributed.sh)
  set_tests_properties(e2e_pytorch_distributed PROPERTIES
    DEPENDS "vgpu_cli;vgpucudart;vgpucuda;vgpucudnn;vgpucublas;vgpunccl"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    RUN_SERIAL TRUE
    TIMEOUT 1800)
  # PyTorch's own SASS on a Turing card (sm_75, a T4): the executor runs every kernel, none falls back to PTX.
  add_test(NAME e2e_pytorch_sass_sm75 COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_pytorch.sh
           ${CMAKE_SOURCE_DIR}/nvidia/tests/pytorch/sass_sm75.py 4 nvidia/t4)
  set_tests_properties(e2e_pytorch_sass_sm75 PROPERTIES
    DEPENDS "vgpu_cli;vgpucudart;vgpucuda;vgpucudnn;vgpucublas"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    RUN_SERIAL TRUE
    TIMEOUT 1800)
  # torch.profiler (Kineto) over the simulator's CUPTI (nvidia/tests/pytorch/profiler_check.py):
  # the kernel, copy, fill, runtime-call and range names it collects for a small program equal
  # NVIDIA's libcupti's on an RTX 3060 (nvidia/tests/data/pytorch_profiler.card.txt), bar the
  # cuBLAS kernel, which the script lists as an allowed difference. 8 checks.
  add_test(NAME e2e_pytorch_profiler COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_pytorch.sh
           ${CMAKE_SOURCE_DIR}/nvidia/tests/pytorch/profiler_check.py 8 nvidia/rtx5090)
  set_tests_properties(e2e_pytorch_profiler PROPERTIES
    DEPENDS "vgpu_cli;vgpucudart;vgpucuda;vgpucudnn;vgpucublas;vgpucupti"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_E2E_DATA=${CMAKE_SOURCE_DIR}/nvidia/tests/data"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    RUN_SERIAL TRUE
    TIMEOUT 1800)
  # The PyTorch sweep (nvidia/tests/pytorch/sweep.py): nn layers and losses forward
  # and backward, optimizers, torch.linalg / fft / sparse, AMP, CUDA graphs,
  # torch.compile, every SDPA backend forced in turn, two devices in one process,
  # and (where installed) torchvision, torchaudio and tiny Hugging Face models,
  # each against the CPU. The quick tier is the time-bounded subset every ml job
  # runs; the full tier (nightly workflow pytorch-sweep-nightly.yml, or
  # ml_tests='e2e_pytorch_sweep_full' by hand) adds the rest.
  add_test(NAME e2e_pytorch_sweep COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_pytorch_sweep.sh quick nvidia/rtx5090)
  set_tests_properties(e2e_pytorch_sweep PROPERTIES
    DEPENDS "vgpu_cli;vgpucudart;vgpucuda;vgpucudnn;vgpucublas"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    RUN_SERIAL TRUE
    TIMEOUT 3600)
  # How sweep.py ends the process (os._exit after a flush, not interpreter finalisation, which PyTorch's
  # autograd thread can abort): exit statuses, flushed output, no atexit; needs neither torch nor a GPU.
  find_program(VGPU_PYTHON NAMES python3 python)
  if(VGPU_PYTHON)
    add_test(NAME sweep_exit COMMAND "${VGPU_PYTHON}" ${CMAKE_SOURCE_DIR}/nvidia/tests/pytorch/test_sweep_exit.py)
  endif()
  # Application smoke checks (nvidia/tests/pytorch/app_smoke.py): gemm in four precisions, convolutions
  # forward and backward, a cuDNN LSTM, an MLP, a CNN and a decoder trained a few steps, their tensors
  # compared with those a real RTX 3060 produced (nvidia/tests/data/pytorch_app_smoke.rtx3060.ref), bit for
  # bit or within the bound app_smoke_ref.py states. 18 checks. The simulated GPU is the RTX 3060 (sm_86
  # SASS, whose tensor-core sums are measured); the nightly adds the other profiles.
  add_test(NAME e2e_pytorch_app_smoke COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_pytorch.sh
           ${CMAKE_SOURCE_DIR}/nvidia/tests/pytorch/app_smoke.py 18 nvidia/rtx3060)
  set_tests_properties(e2e_pytorch_app_smoke PROPERTIES
    DEPENDS "vgpu_cli;vgpucudart;vgpucuda;vgpucudnn;vgpucublas"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_E2E_DATA=${CMAKE_SOURCE_DIR}/nvidia/tests/data"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    RUN_SERIAL TRUE
    TIMEOUT 1800)
  # The comparison itself: a changed bit, a shape, a NaN or an error past the tolerance must fail; needs
  # neither torch nor a GPU.
  if(VGPU_PYTHON)
    add_test(NAME app_smoke_ref COMMAND "${VGPU_PYTHON}" ${CMAKE_SOURCE_DIR}/nvidia/tests/pytorch/test_app_smoke_ref.py)
  endif()
  add_test(NAME e2e_pytorch_sweep_full COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_pytorch_sweep.sh full nvidia/rtx5090)
  set_tests_properties(e2e_pytorch_sweep_full PROPERTIES
    DEPENDS "vgpu_cli;vgpucudart;vgpucuda;vgpucudnn;vgpucublas"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_SWEEP_PIP=1"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    RUN_SERIAL TRUE
    TIMEOUT 14400)
  # torch.distributed's NCCL backend across two processes, each its own simulated
  # GPU: collectives in several dtypes, point to point, DDP training.
  add_test(NAME e2e_pytorch_dist COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_pytorch_dist.sh 17 nvidia/rtx5090)
  set_tests_properties(e2e_pytorch_dist PROPERTIES
    DEPENDS "vgpu_cli;vgpucudart;vgpucuda;vgpucudnn;vgpucublas;vgpunccl"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    RUN_SERIAL TRUE
    TIMEOUT 1800)
  add_test(NAME e2e_pytorch_dist_full COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_pytorch_dist.sh 29 nvidia/rtx5090)
  set_tests_properties(e2e_pytorch_dist_full PROPERTIES
    DEPENDS "vgpu_cli;vgpucudart;vgpucuda;vgpucudnn;vgpucublas;vgpunccl"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR};VGPU_SWEEP_TIER=full"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    RUN_SERIAL TRUE
    TIMEOUT 3600)
  # cuDNN's graph API, BatchNorm training and RNNs, and cuBLASLt with a cuBLAS
  # handle -- the paths PyTorch's CUDA build takes -- against host references.
  add_test(NAME e2e_dnn_paths COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_dnn_paths.sh)
  set_tests_properties(e2e_dnn_paths PROPERTIES
    DEPENDS "vgpucudart;vgpucudnn;vgpucublas"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # cuBLASLt's matmul and cuDNN's graph-API convolution inside a captured CUDA
  # graph, as PyTorch's CUDA graphs call them: recorded, run at each launch over
  # what the graph's own kernels wrote (run_graph_capture_libs.sh --card runs
  # the same program against NVIDIA's libraries).
  add_test(NAME e2e_graph_capture_libs COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_capture_libs.sh)
  set_tests_properties(e2e_graph_capture_libs PROPERTIES
    DEPENDS "vgpucudart;vgpucudnn;vgpucublaslt"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # cuDNN's classic API (convolution, activation, pooling, softmax, normalization, tensor
  # arithmetic, the spatial transformer, CTC, dropout, RNNs, attention) inside a captured
  # CUDA graph: each call is recorded, its descriptors destroyed, and the graph launched with
  # new inputs (run_graph_capture.sh dnn cudnn --card runs the same program against NVIDIA's).
  add_test(NAME e2e_graph_capture_dnn COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_capture.sh dnn cudnn)
  set_tests_properties(e2e_graph_capture_dnn PROPERTIES
    DEPENDS "vgpucudart;vgpucudnn"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # The host-computed vendor libraries inside a captured graph: each call recorded, run at each launch
  # of the graph over new inputs, its plan or parameter objects destroyed in between (the program
  # also runs against NVIDIA's library with run_graph_capture.sh <name> <libs> --card).
  foreach(_cap "fft:cufft" "solver:cusolver,cublas" "solver_sp:cusolver,cusparse" "rand:curand" "jpeg:nvjpeg" "sparse:cusparse"
               "npp:nppc,nppial,nppicc,nppig,nppif,nppidei,npps,nppist")
    string(REPLACE ":" ";" _cap_parts "${_cap}")
    list(GET _cap_parts 0 _cap_name)
    list(GET _cap_parts 1 _cap_libs)
    add_test(NAME e2e_graph_capture_${_cap_name}
             COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_capture.sh ${_cap_name} ${_cap_libs})
    set_tests_properties(e2e_graph_capture_${_cap_name} PROPERTIES
      DEPENDS "vgpucudart"
      ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
      SKIP_REGULAR_EXPRESSION "^SKIP:"
      TIMEOUT 600)
  endforeach()
  # The driver API's stream calls inside a captured graph, captured and launched through the driver
  # API's own cuStreamBeginCapture and cuGraph* (run_graph_capture.sh driver "" --card runs the same
  # program against NVIDIA's driver).
  add_test(NAME e2e_graph_capture_driver COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_capture.sh driver "")
  set_tests_properties(e2e_graph_capture_driver PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # The driver API's explicit graphs: every kind of node built with cuGraphAdd*Node, its parameters
  # read and changed on the graph and on the executable graph, clones, updates, user objects and capture
  # into an existing graph (run_graph_capture.sh graph_driver "" --card: NVIDIA's driver).
  add_test(NAME e2e_graph_driver COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_capture.sh graph_driver "")
  set_tests_properties(e2e_graph_driver PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # Edges from a kernel's programmatic and launch-order ports by cuGraphAddNode_v2 (CARD=1: NVIDIA's driver).
  add_test(NAME e2e_graph_port_edges COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_port_edges.sh)
  set_tests_properties(e2e_graph_port_edges PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # The driver library opens the runtime in its own folder before another version elsewhere.
  add_test(NAME e2e_runtime_own_folder COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_runtime_own_folder.sh)
  set_tests_properties(e2e_runtime_own_folder PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # NCCL's collectives and point-to-point operations recorded into captured graphs, a rank per thread on
  # two devices, launched together (run_graph_capture_nccl.sh --card: NVIDIA's NCCL on two GPUs).
  add_test(NAME e2e_graph_capture_nccl COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_capture_nccl.sh)
  set_tests_properties(e2e_graph_capture_nccl PROPERTIES
    DEPENDS "vgpucudart"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # The rest of cuDNN's classic API -- vectorized INT8x4/INT8x32 layouts and
  # convolution, INT8 pooling and activation, divisive normalization, tensor
  # transform descriptors, LSTM projections and the RNN getters -- against
  # host references; it also passes against NVIDIA's library on an RTX 3060.
  add_test(NAME e2e_dnn_classic_paths
           COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_lib_check.sh dnn_classic_paths cudnn)
  set_tests_properties(e2e_dnn_classic_paths PROPERTIES
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)
  # The runtime and driver APIs sharing one simulated machine.
  add_test(NAME e2e_mixed_apis COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_mixed_apis.sh)
  set_tests_properties(e2e_mixed_apis PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # What the runtime and driver remember between launches never shows: the same
  # results and errors with and without it, across loads, unloads and resets.
  add_test(NAME e2e_launch_cache COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_launch_cache.sh)
  set_tests_properties(e2e_launch_cache PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # A small launch is kept to few host threads; no result or counter shows how
  # many (pool_cap.cu at several VGPU_THREADS, the cap on and off, both engines).
  add_test(NAME e2e_pool_cap COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_pool_cap.sh)
  set_tests_properties(e2e_pool_cap PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # A kernel's fault reported by the calls after its launch, not by the
  # launch, from the runtime and the driver, as an RTX 3060 reports it.
  add_test(NAME e2e_deferred_errors COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_deferred_errors.sh)
  set_tests_properties(e2e_deferred_errors PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 600)
  # The two libraries loaded privately (RTLD_LOCAL), as Rust's libloading
  # does, still share one machine. Needs only a C++ compiler.
  add_test(NAME e2e_private_loads COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_private_loads.sh)
  set_tests_properties(e2e_private_loads PROPERTIES
    DEPENDS "vgpucudart;vgpucuda"
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    TIMEOUT 300)
  add_test(NAME e2e_graph_memory COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_graph_memory.sh)
  set_tests_properties(e2e_graph_memory PROPERTIES
    DEPENDS vgpucudart
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    TIMEOUT 600)
endif()

# The `vgpu run` wrapper, and the two pre-flight checks that are the reason it
# exists: a CUDA soname the shim does not carry, and a DT_RPATH that outranks
# LD_LIBRARY_PATH. Both are silent failures without it.
add_test(NAME e2e_vgpu_run COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_vgpu_run.sh)
set_tests_properties(e2e_vgpu_run PROPERTIES
  DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 600)
# vgpu run --preload and a library that keeps the driver's and NVRTC's functions in exported pointers named like them (ThrustRTC, #597).
add_test(NAME e2e_preload_fnptr COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_preload_fnptr.sh)
set_tests_properties(e2e_preload_fnptr PROPERTIES
  DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 300)
# vgpu run --preload and programs that use the shim as PyTorch does, without PyTorch: the driver reached through the runtime
# with no cuInit of the program's own, and the profiling engine around a cuBLAS call (one engine for every shim).
add_test(NAME e2e_preload_torch_like COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_preload_torch_like.sh)
set_tests_properties(e2e_preload_torch_like PROPERTIES
  DEPENDS vgpu_cli
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 300)
# The per-thread default stream's names (cudaMemcpy_ptds, ...), which a
# program built with nvcc --default-stream per-thread calls; COLMAP does.
add_test(NAME e2e_per_thread_stream COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_per_thread_stream.sh)
set_tests_properties(e2e_per_thread_stream PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 300)
# cudaLaunchHostFunc enqueues and returns; events and streams behind it are not ready until it finishes (#487).
add_test(NAME e2e_async_host_events COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_async_host_events.sh)
set_tests_properties(e2e_async_host_events PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 300)
# An event recorded again while a stream still waits on its earlier record: the wait follows the record it was issued against,
# and a ring of streams that re-record every step does not deadlock.
add_test(NAME e2e_async_event_rerecord COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_async_event_rerecord.sh)
set_tests_properties(e2e_async_event_rerecord PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 300)
# cuLaunchHostFunc, the driver API's half of the same (#487): queued behind the stream, returns at once, driver events, streams and the
# work issued after it follow it.
add_test(NAME e2e_async_host_events_driver COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_async_host_events_driver.sh)
set_tests_properties(e2e_async_host_events_driver PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)
# Copies, fills, symbol copies, cudaFreeAsync and kernel launches behind a host function that waits for the host return at once and
# run after it, in stream order; the synchronous calls wait for them (#634).
add_test(NAME e2e_async_host_copies COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_async_host_copies.sh)
set_tests_properties(e2e_async_host_copies PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 300)
# A kernel launch returns before the kernel finishes; events and streams behind it are not ready until it has run (#523).
add_test(NAME e2e_async_launch_events COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_async_launch_events.sh)
set_tests_properties(e2e_async_launch_events PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)
# VGPU_ASYNC_LAUNCH=late holds a kernel until something needs it, so a missing synchronize shows.
add_test(NAME e2e_async_launch_late COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_async_launch_late.sh)
set_tests_properties(e2e_async_launch_late PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)
# cudaEventDestroy right after cudaStreamWaitEvent must not release the waiting stream early (Ta-Cuda/tacuda#5).
add_test(NAME e2e_async_wait_destroyed_event COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_async_wait_destroyed_event.sh)
set_tests_properties(e2e_async_wait_destroyed_event PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  SKIP_REGULAR_EXPRESSION "^SKIP:"
  TIMEOUT 600)
add_test(NAME e2e_runtime_conformance COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_runtime_conformance.sh)
set_tests_properties(e2e_runtime_conformance PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 300)
add_test(NAME e2e_shell_nvcc_native COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_shell_nvcc_native.sh)
set_tests_properties(e2e_shell_nvcc_native PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 300)

# Numba and Triton compiling Python straight to kernels that run here. Neither
# framework uses cudart, so neither is reached by any other test: Numba goes
# through the driver's JIT link API and Triton through PTX handed over before
# ptxas sees it. Skips when the frameworks are not installed; set VGPU_PY to an
# interpreter that has them.
add_test(NAME e2e_jit_frameworks
         COMMAND ${CMAKE_SOURCE_DIR}/nvidia/tests/e2e/run_jit_frameworks.sh)
set_tests_properties(e2e_jit_frameworks PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 1800)

# Real pantheon workloads, built by their own Makefile and run end to end. The
# unit tests cover instructions one at a time; this covers an unmodified GPU
# diagnostic actually working, which is where every serious bug here showed up
# first. Skips cleanly when no pantheon checkout is present, so a contributor
# without one still gets a green run.
# How the runner below judges a finished workload (pass, skip, fail); needs no GPU and no pantheon.
add_test(NAME pantheon_workload_verdicts
         COMMAND ${CMAKE_SOURCE_DIR}/tests/workloads/verdict_test.sh)
# And the PATH it starts vgpu shell with, which must not hold the Action's drop-in nvcc.
add_test(NAME pantheon_workload_path
         COMMAND ${CMAKE_SOURCE_DIR}/tests/workloads/path_test.sh)
# And the summary table, which names the machine whose job left no report.
add_test(NAME pantheon_workload_matrix
         COMMAND python3 ${CMAKE_SOURCE_DIR}/tests/workloads/workload_matrix_test.py)
# The e4m3 / e5m2 FP8 sums against the 24-vector samples, by an independent exact Python port (tools/tcpapers/khattak_fp8_model.py); needs no GPU.
add_test(NAME tcpapers_khattak_fp8_model
         COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tools/tcpapers/khattak_fp8_model.py --check ${CMAKE_SOURCE_DIR})
# The H100 session of 2026-12-15 held to rules by a Python port, no GPU (tools/tcpapers/h100_card_replicas.py): the int8 m16n8k32 .satfinite hashes of the RTX 3060 and of the
# RTX PRO 6000 (clamp every 16 products against one clamp), and the first vectors of the H100 mma.sync and wgmma FP8 files against via_f16 and the Hopper wgmma rule.
add_test(NAME tcpapers_h100_card_replicas
         COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tools/tcpapers/h100_card_replicas.py ${CMAKE_SOURCE_DIR})
# cuDNN's FP8 attention on an H100 (raw O8 dumps of 13 fixed and the sweep configurations, nvidia/tests/data/card/h100): the formula that reproduces every byte
# (tools/tcpapers/fp8_attention_fit.py --check; P is not normalized before its E4M3 rounding); needs no GPU.
# (it needs numpy: where the image has none (the root, no-sudo container job) the check is a no-op that says so; the jobs with numpy run it)
add_test(NAME tcpapers_fp8_attention_fit
         COMMAND sh -c "python3 -I -c 'import numpy' 2>/dev/null || { echo 'numpy is not installed here: fp8_attention_fit not run'; exit 0; }; exec python3 -I \"$0\" \"$1\" --check"
                 ${CMAKE_SOURCE_DIR}/tools/tcpapers/fp8_attention_fit.py ${CMAKE_SOURCE_DIR})
# The B200's cuBLAS split-K scans of 2026-12-19 (raw `split_probe shape` rows, nvidia/tests/data/card/b200/probes/splitk-scan) held to the slice model's per-file disagreement counts
# (tools/cublas_splitk/scan_check.py --check); standard library only, no GPU.
add_test(NAME cublas_splitk_scan_check
         COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tools/cublas_splitk/scan_check.py ${CMAKE_SOURCE_DIR} --check)
# The B200 cuDNN FP8 attention tie probe of 2026-12-19 (450 dumps, nvidia/tests/data/card/b200/probes/fp8tie): the scale_S 100 tie rows and the card's denominator, held to the pinned findings
# (tools/tcpapers/fp8_tie_check.py --check); standard library only, no GPU.
add_test(NAME tcpapers_fp8_tie_check
         COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tools/tcpapers/fp8_tie_check.py ${CMAKE_SOURCE_DIR} --check)
add_test(NAME pantheon_workloads
         COMMAND ${CMAKE_SOURCE_DIR}/tests/workloads/run_pantheon_workloads.sh)
set_tests_properties(pantheon_workloads PROPERTIES
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
  TIMEOUT 1800)

# Ollama, unmodified, running a model on every simulated NVIDIA GPU it fits:
# found, fully offloaded, and generating what its CPU backend does. Skips when
# ollama or the model is not installed; CI runs it in its own job.
if(TARGET vgpucublas)
  add_test(NAME e2e_ollama COMMAND ${CMAKE_SOURCE_DIR}/tests/e2e/run_ollama.sh)
  set_tests_properties(e2e_ollama PROPERTIES
    DEPENDS vgpucublas
    ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}"
    SKIP_REGULAR_EXPRESSION "^SKIP:"
    # Every NVIDIA card in turn: on GitHub's hosted runner an hour ran out with a few cards left (PR 868's run).
    TIMEOUT 5400)
  # The drift detection of the comparison with the card's reply (run_ollama.sh's card_check), against a fake
  # server: no Ollama or GPU needed, so it runs in every job.
  find_program(VGPU_PYTHON NAMES python3 python)
  if(VGPU_PYTHON)
    add_test(NAME ollama_card_ref COMMAND "${VGPU_PYTHON}" ${CMAKE_SOURCE_DIR}/tests/e2e/test_ollama_card_ref.py)
  endif()
endif()
# And on every simulated AMD GPU, through Ollama's ROCm backend (llama.cpp's
# HIP kernels, rocBLAS, hipBLAS). Skips without ollama and its ROCm backend.
# VGPU_OLLAMA_PROFILES picks GPUs; CI runs one job for each.
add_test(NAME amd_ollama COMMAND ${CMAKE_SOURCE_DIR}/amd/tests/e2e/run_ollama_amd.sh)
set_tests_properties(amd_ollama PROPERTIES DEPENDS "vgpuhip;vgpu_cli" RUN_SERIAL TRUE
  ENVIRONMENT "VGPU_BUILD_DIR=${CMAKE_BINARY_DIR}" SKIP_REGULAR_EXPRESSION "^SKIP:" TIMEOUT 10800)

# A test that prints a line starting "SKIP:" did not run, or not all of it:
# ctest reports it as skipped rather than passed, so a job that is meant to
# run everything -- the pantheonsim.com runner's -- can tell. (Scripts print
# SKIP and exit 0 so they pass where the toolkit is absent; counted as passes,
# two CUTLASS tests once "passed" on the runner in five seconds each without
# compiling anything.)
get_property(_vgpu_all_tests DIRECTORY PROPERTY TESTS)
if(_vgpu_all_tests)
  set_tests_properties(${_vgpu_all_tests} PROPERTIES SKIP_REGULAR_EXPRESSION "(^|\n)SKIP:")
endif()

# The label sass_path: tests whose subject is the SASS path itself. Each requires that a kernel ran as SASS (or
# compares SASS with PTX, or a SASS-only cubin's behaviour with the card's), so under VGPU_SASS=0 it fails by design:
# "its SASS did not run". The PTX leg of .github/workflows/sass-ptx.yml (the suite again with VGPU_SASS=0) leaves
# them out with `ctest -LE sass_path`; every other job runs them. The list is the 32 such failures of that leg on
# 2026-12-12 (docs/ci/ci-review.md); a new test of the same kind goes here.
set(_vgpu_sass_path_tests
  e2e_launch_refusals e2e_sanitizer_kernels e2e_warpsync_bsync_standoff e2e_host_atomics e2e_lockstep_blocks
  e2e_ptx_half_forms e2e_multiarch_modules e2e_dpx_intrinsics e2e_minmax_forms e2e_minmax3_half e2e_differential_diff
  e2e_device_runtime e2e_card_edges_module_arch e2e_device_heap e2e_device_graph_launch)
foreach(_t IN LISTS _vgpu_all_tests)
  if(_t MATCHES "^e2e_sass_(archs|path|fastpath|tier|jit)" OR _t IN_LIST _vgpu_sass_path_tests)
    set_property(TEST ${_t} APPEND PROPERTY LABELS sass_path)
  endif()
endforeach()

# Unit tests link the archive's machine code, not LTO (see the comment on the
# vgpu library). Only the tests: the shims and the vgpu tool keep LTO.
if(CMAKE_INTERPROCEDURAL_OPTIMIZATION AND VGPU_TEST_FAST_LINK AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  get_property(_vgpu_all_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(_t IN LISTS _vgpu_all_targets)
    get_target_property(_type ${_t} TYPE)
    if(_type STREQUAL "EXECUTABLE" AND _t MATCHES "^test_")
      set_target_properties(${_t} PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
      # The archive's objects carry LTO bytecode too, and the compiler driver
      # runs LTO on them at link time unless told not to: 70 s of CPU, against
      # 0.1 s for the plain link, for a test that gains nothing from it.
      target_link_options(${_t} PRIVATE -fno-lto)
    endif()
  endforeach()
endif()

# The CUTLASS and CuTe tests each size their nvcc compiles from the memory
# free when they start (cutlass_compile_jobs in nvidia/tests/e2e/cutlass_fetch.sh),
# ten gigabytes a compile. Two of them at once under `ctest -j` would each count
# the same free memory, so they take a lock and run one at a time; everything
# else may overlap them. A serial ctest ignores the lock.
foreach(_t e2e_cutlass_gemm e2e_cutlass_sm120 e2e_cutlass_sm100 e2e_cutlass_hopper e2e_cutlass_sm103
           e2e_cutlass_sm100_conv e2e_cutlass_fmha e2e_tma_gemm_cute e2e_wgmma_cute
           e2e_tma_reduce_cute e2e_tensormap_replace_cute e2e_sass_archs e2e_device_runtime
           e2e_sync_masks e2e_dpx_intrinsics e2e_minmax_forms e2e_minmax3_half e2e_packed_f32x2)
  if(TEST ${_t})
    set_property(TEST ${_t} APPEND PROPERTY RESOURCE_LOCK nvcc_memory)
  endif()
endforeach()
# Under `ctest -j` the tests holding that lock form a chain, and the two CUTLASS
# tests are most of it (about 1200 s and 1000 s in the build job when they compile
# every binary; the build job's cache of those binaries, VGPU_CUTLASS_BIN_CACHE
# in cutlass_fetch.sh, leaves them the run time; every other test is under
# 120 s). ctest starts tests in cost order (by number when it has
# no history, which a fresh CI checkout has not), so with these two last in the
# order they would start only after everything else had finished and the
# chain could overlap nothing. A cost starts them first: the lock chain then
# runs beside the other tests from the first second, and the wall time is the
# chain's rather than the sum.
foreach(_t e2e_cutlass_hopper e2e_cutlass_gemm)
  if(TEST ${_t})
    set_property(TEST ${_t} PROPERTY COST 1000)
  endif()
endforeach()

# The longest tests start first. ctest runs tests in cost order (by number when it has no history, which a fresh CI checkout has not),
# so the ASan job (-j2 on a hosted runner) started its 1590 s, 1180 s, 930 s and 900 s tests wherever they fell in the number order and
# could end with one of them running alone. Costs are the seconds of the ASan job in run 42978065497; only the order changes, not what runs.
# (The gather, memory, matrix_fast and sass_tier tests are shards now: each shard's cost is its eighth of the whole's.)
foreach(_t test_amd_gcn_gather_same_bits:200 test_amd_gcn_memory_same_bits:150 test_amd_matrix_fast:120 e2e_sass_tier:115)
  string(REPLACE ":" ";" _parts "${_t}")
  list(GET _parts 0 _base)
  list(GET _parts 1 _cost)
  foreach(_k RANGE 0 7)
    if(TEST ${_base}_shard_${_k}of8)
      set_property(TEST ${_base}_shard_${_k}of8 PROPERTY COST ${_cost})
    endif()
  endforeach()
endforeach()
foreach(_pair test_amd_gcn_same_bits:500 e2e_sass_archs:210 test_host_gemm:180 e2e_lowprec_lt:160 test_fastpath:140 test_ptx_mem_runs:140)
  string(REPLACE ":" ";" _pair_parts "${_pair}")
  list(GET _pair_parts 0 _t)
  list(GET _pair_parts 1 _cost)
  if(TEST ${_t})
    set_property(TEST ${_t} PROPERTY COST ${_cost})
  endif()
endforeach()

# ---------------------------------------------------------------------------
# Fuzz targets (tests/fuzz): the PTX parser, the SASS decoder and cubin reader, and the CUDA driver API.
# Untrusted input must come back as an error, never a crash, a sanitizer report or a hang.
#
# Each target is a libFuzzer entry point (LLVMFuzzerTestOneInput). Built as they are by default, with tests/fuzz/standalone_main.cpp
# for a main(), they run as ctest tests over the seed corpus (made from files the repository already has by tests/fuzz/make_seeds.py)
# and over tests/fuzz/regress/<target>/, the input of every crash a fuzzer found; the ASan job runs them under the sanitizers.
# With -DVGPU_FUZZ=ON (clang, -fsanitize=fuzzer-no-link,address,undefined in CMAKE_CXX_FLAGS: .github/workflows/fuzz.yml) they link libFuzzer
# and are run by tests/fuzz/run_fuzz.sh.
# ---------------------------------------------------------------------------
option(VGPU_FUZZ "Link the fuzz targets with libFuzzer (clang) instead of the replay main" OFF)
set(VGPU_FUZZ_SEEDS "${CMAKE_BINARY_DIR}/fuzz-seeds")
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tests/fuzz/make_seeds.py ${CMAKE_SOURCE_DIR} ${VGPU_FUZZ_SEEDS}
                  RESULT_VARIABLE _seed_rc OUTPUT_VARIABLE _seed_out ERROR_VARIABLE _seed_err)
  if(NOT _seed_rc EQUAL 0)
    message(FATAL_ERROR "tests/fuzz/make_seeds.py failed: ${_seed_err}")
  endif()
  string(STRIP "${_seed_out}" _seed_out)
  message(STATUS "fuzz ${_seed_out}")
endif()
foreach(_f ptx sass driver)
  add_executable(fuzz_${_f} tests/fuzz/fuzz_${_f}.cpp)
  target_link_libraries(fuzz_${_f} PRIVATE vgpu)
  if(_f STREQUAL "driver")
    target_include_directories(fuzz_driver PRIVATE nvidia/include)
    target_link_libraries(fuzz_driver PRIVATE vgpucuda)
  endif()
  if(VGPU_FUZZ)
    target_link_options(fuzz_${_f} PRIVATE -fsanitize=fuzzer)
  else()
    target_sources(fuzz_${_f} PRIVATE tests/fuzz/standalone_main.cpp)
    set(_inputs "${VGPU_FUZZ_SEEDS}/${_f}")
    if(IS_DIRECTORY "${CMAKE_SOURCE_DIR}/tests/fuzz/regress/${_f}")
      list(APPEND _inputs "${CMAKE_SOURCE_DIR}/tests/fuzz/regress/${_f}")
    endif()
    add_test(NAME fuzz_replay_${_f} COMMAND fuzz_${_f} ${_inputs})
    set_tests_properties(fuzz_replay_${_f} PROPERTIES TIMEOUT 900
      ENVIRONMENT "VGPU_QUIET=1;ASAN_OPTIONS=detect_leaks=1:detect_odr_violation=0")
  endif()
endforeach()
# The leak sweep. Every end-to-end test runs its programs with VGPU_LEAK_CHECK=1 and a log of its own, build/leak-check/<test>.log
# (include/vgpu/leak_check.hpp: what the process still holds when its machine goes away); `tests/lint/check_leak_sweep.py
# build/leak-check tests/lint/leak_known.txt` reads the logs after the tests (the CI step "Leak sweep") and fails on a leak the known
# list does not name. Not in a sanitizer build: a sanitizer's own threads and quarantine are not the program's. Logs append, so a build
# directory that has run the tests before needs `rm -rf build/leak-check` first.
if(NOT CMAKE_CXX_FLAGS MATCHES "fsanitize")
  file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/leak-check")
  get_property(_leak_tests DIRECTORY PROPERTY TESTS)
  foreach(_t ${_leak_tests})
    if(_t MATCHES "^e2e_" AND NOT _t MATCHES "^e2e_leak_")
      set_property(TEST ${_t} APPEND PROPERTY ENVIRONMENT
        "VGPU_LEAK_CHECK=1" "VGPU_LEAK_CHECK_FILE=${CMAKE_BINARY_DIR}/leak-check/${_t}.log")
    endif()
  endforeach()
endif()

# ---------------------------------------------------------------------------
# The CI profile: tests/ci/test-profile.tsv, one row per test (docs/ci/ci-test-audit.md). The first columns are read here, by position:
#   test, asan_pr, tsan_pr, asan_full, tsan_full, asan_pr_shard, asan_full_shard, pure, threads, lock, mem_mib
# and become ctest labels, so a CI job picks tests with `ctest -L`, not with a list of names in the workflow:
#   asan_pr asan_pr_<k>      the tests a pull request runs under ASan + UBSan, and the shard k of 3 each is in (balanced by measured time)
#   asan_full asan_full_<k>  the tests main, the nightly run and a manual run run under ASan + UBSan
#   tsan_pr, tsan_full       the same for ThreadSanitizer (one job)
#   pure, threads            digests, tables and lint (no sanitizer on a pull request); the test's programs start threads or processes
#   lint                     the lint tests that need no built library (the lint-only CI job runs these)
# lock names a RESOURCE_LOCK the test takes, so two tests that each need most of the machine's memory never run side by side; mem_mib, with
# -DVGPU_CTEST_MEMORY=ON and `ctest --resource-spec-file` (tests/ci/ci_profile.py ctest-resources), makes the test ask for that much memory in
# gibibyte slots, so ctest -j packs the small tests around the big ones. mem_mib is empty until a run of the memory sampler has measured it.
# A test with no row has no label and runs in no sanitizer job: the profile lint (lint_ci_profile) and the sanitizer jobs' first step fail instead.
# ---------------------------------------------------------------------------
option(VGPU_CI_TEST_ENV "Put VGPU_CI_TEST_NAME=<test> in every test's environment (ci/peak_rss_sampler.py tells tests apart by it)" OFF)
option(VGPU_CTEST_MEMORY "Tests with mem_mib in the CI profile ask ctest for that much memory (needs ctest --resource-spec-file)" OFF)
set(_vgpu_profile "${CMAKE_SOURCE_DIR}/tests/ci/test-profile.tsv")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_vgpu_profile}")
if(EXISTS "${_vgpu_profile}")
  file(STRINGS "${_vgpu_profile}" _vgpu_profile_rows)
  list(REMOVE_AT _vgpu_profile_rows 0)
  # (patch 0210) The turbo layer's tests have their rows in a file of their own (scripts/ci/turbo-test-profile.py writes it).
  set(_vgpu_profile_turbo "${CMAKE_SOURCE_DIR}/tests/ci/test-profile-turbo.tsv")
  if(EXISTS "${_vgpu_profile_turbo}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_vgpu_profile_turbo}")
    file(STRINGS "${_vgpu_profile_turbo}" _vgpu_profile_turbo_rows)
    list(REMOVE_AT _vgpu_profile_turbo_rows 0)
    list(APPEND _vgpu_profile_rows ${_vgpu_profile_turbo_rows})
  endif()
  foreach(_row IN LISTS _vgpu_profile_rows)
    # The fields are tab separated and none of them holds a ; or a bracket (tests/ci/ci_profile.py writes them so), so the row is a list; empty fields stay.
    string(REPLACE "\t" ";" _f "${_row}")
    list(LENGTH _f _n)
    if(_n GREATER 11)
      list(GET _f 0 _t)
      if(TEST ${_t})
        list(GET _f 1 _asan_pr)
        list(GET _f 2 _tsan_pr)
        list(GET _f 3 _asan_full)
        list(GET _f 4 _tsan_full)
        list(GET _f 5 _asan_pr_shard)
        list(GET _f 6 _asan_full_shard)
        list(GET _f 7 _pure)
        list(GET _f 8 _threads)
        list(GET _f 9 _lock)
        list(GET _f 10 _mem_mib)
        list(GET _f 11 _kind)
        set(_labels "")
        if(_asan_pr STREQUAL "yes")
          list(APPEND _labels asan_pr)
        endif()
        if(_tsan_pr STREQUAL "yes")
          list(APPEND _labels tsan_pr)
        endif()
        if(_asan_full STREQUAL "yes")
          list(APPEND _labels asan_full)
        endif()
        if(_tsan_full STREQUAL "yes")
          list(APPEND _labels tsan_full)
        endif()
        if(NOT _asan_pr_shard STREQUAL "")
          list(APPEND _labels asan_pr_${_asan_pr_shard})
        endif()
        if(NOT _asan_full_shard STREQUAL "")
          list(APPEND _labels asan_full_${_asan_full_shard})
        endif()
        if(_pure STREQUAL "yes")
          list(APPEND _labels pure)
        endif()
        if(_threads STREQUAL "yes")
          list(APPEND _labels threads)
        endif()
        if(_kind STREQUAL "lint")
          list(APPEND _labels lint)
        endif()
        if(_labels)
          set_property(TEST ${_t} APPEND PROPERTY LABELS ${_labels})
        endif()
        if(NOT _lock STREQUAL "")
          set_property(TEST ${_t} APPEND PROPERTY RESOURCE_LOCK ${_lock})
        endif()
        if(VGPU_CTEST_MEMORY AND NOT _mem_mib STREQUAL "")
          math(EXPR _gib "(${_mem_mib} + 1023) / 1024")
          set_property(TEST ${_t} PROPERTY RESOURCE_GROUPS "mem:${_gib}")
        endif()
      endif()
    endif()
  endforeach()
endif()
if(VGPU_CI_TEST_ENV)
  get_property(_vgpu_all_tests DIRECTORY PROPERTY TESTS)
  foreach(_t ${_vgpu_all_tests})
    set_property(TEST ${_t} APPEND PROPERTY ENVIRONMENT "VGPU_CI_TEST_NAME=${_t}")
  endforeach()
endif()

if(NOT VGPU_BUILD_TESTS)
  get_directory_property(_vgpu_all_targets BUILDSYSTEM_TARGETS)
  foreach(_t ${_vgpu_all_targets})
    if(NOT _t IN_LIST _vgpu_targets_before_tests AND NOT _t STREQUAL "vgpuregs")   # (libvgpuregs.so is a product: docs/registers.md)
      set_target_properties(${_t} PROPERTIES EXCLUDE_FROM_ALL ON)
    endif()
  endforeach()
endif()

# What a host other than x86-64 does not have, so ctest shows these as disabled there instead of failing them:
#   - the SIMD tiers and kernels written for x86 (the interpreter runs everything, and its own tests stay on);
#   - the hipcc-built programs in amd/tests/hipcc, which are x86-64 executables;
#   - amd_graph_host_source, which reads a local of a returned frame and expects what x86-64's stack layout leaves there.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
  get_property(_vgpu_tests DIRECTORY PROPERTY TESTS)
  foreach(_t IN LISTS _vgpu_tests)
    if(_t MATCHES "^(test_amd_gcn_tier_same_bits.*|test_amd_gcn_blocks_same_bits.*|test_bank_kernels.*|amd_hipcc|amd_debugger|amd_memtest_patterns|amd_workgroup|amd_rocm_versions|amd_graph_host_source)$")
      set_tests_properties(${_t} PROPERTIES DISABLED TRUE)
    endif()
  endforeach()
  if(TEST e2e_cutlass_sm100)   # (without the x86 kernels it does not end in 5400 s)
    set_tests_properties(e2e_cutlass_sm100 PROPERTIES TIMEOUT 10800)
  endif()
endif()
