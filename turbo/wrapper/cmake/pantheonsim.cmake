# Build the engine in engine/ (the public PantheonSim, imported as a git subtree; see docs/upstream-sync.md)
# in its own tree: its CMake assumes it is the top-level project, so it is not add_subdirectory'd.
#
# Turbo (docs/turbo.md): the public engine no longer has the turbo host-GPU mode, so it is put back from the
# enterprise-owned layer in turbo/ onto a COPY of engine/ in the build tree (engine/ itself is never edited).
# -DVGPU_TURBO=OFF builds the public engine as it is, with no turbo in it at all.
option(VGPU_TURBO "Build the engine with the enterprise turbo layer (turbo/)" ON)

set(PANTHEONSIM_SOURCE_DIR "${CMAKE_SOURCE_DIR}/engine")
if(VGPU_TURBO)
  set(PANTHEONSIM_SOURCE_DIR "${CMAKE_BINARY_DIR}/engine-src")
  # Redo the copy only when what it is made of changed: the tracked content of engine/ and turbo/ (and local edits to them).
  execute_process(COMMAND git -C "${CMAKE_SOURCE_DIR}" ls-files -s engine turbo OUTPUT_VARIABLE _turbo_ls RESULT_VARIABLE _turbo_ls_rc ERROR_QUIET)
  execute_process(COMMAND git -C "${CMAKE_SOURCE_DIR}" diff HEAD -- engine turbo OUTPUT_VARIABLE _turbo_dirty ERROR_QUIET)
  string(SHA256 _turbo_stamp "${_turbo_ls}${_turbo_dirty}")
  set(_turbo_stamp_file "${CMAKE_BINARY_DIR}/engine-src.stamp")
  set(_turbo_old "")
  if(EXISTS "${_turbo_stamp_file}")
    file(READ "${_turbo_stamp_file}" _turbo_old)
  endif()
  if(NOT _turbo_ls_rc EQUAL 0 OR NOT _turbo_old STREQUAL _turbo_stamp OR NOT EXISTS "${PANTHEONSIM_SOURCE_DIR}/CMakeLists.txt")
    message(STATUS "Turbo: applying turbo/ to a copy of engine/ in ${PANTHEONSIM_SOURCE_DIR}")
    execute_process(COMMAND bash "${CMAKE_SOURCE_DIR}/turbo/tools/apply.sh" "${CMAKE_SOURCE_DIR}/engine" "${PANTHEONSIM_SOURCE_DIR}"
                    RESULT_VARIABLE _turbo_rc)
    if(NOT _turbo_rc EQUAL 0)
      message(FATAL_ERROR "turbo/ does not apply to engine/ (see turbo/README.md, 'When a pull breaks the layer')")
    endif()
    file(WRITE "${_turbo_stamp_file}" "${_turbo_stamp}")
  endif()
endif()

# Profile-guided optimisation of the engine build (docs/pgo-r34.md, scripts/turbo-pgo.sh does every step): VGPU_PGO=generate builds the
# instrumented libraries, a training run writes the profile to VGPU_PGO_DIR, VGPU_PGO=use rebuilds from it in the SAME build directory (GCC names
# a profile file after the object path). Empty (the default): a plain build, nothing changes. VGPU_PGO_PARTIAL (on): functions the training never
# ran keep the normal -O3 code (-fprofile-partial-training) instead of being optimised for size. VGPU_BOLT_RELOCS: link the libraries with
# --emit-relocs so llvm-bolt can re-lay them out afterwards (bigger files; off by default).
set(VGPU_PGO "" CACHE STRING "Profile-guided optimisation of the engine: generate, use, or empty for off")
set_property(CACHE VGPU_PGO PROPERTY STRINGS "" generate use)
set(VGPU_PGO_DIR "${CMAKE_BINARY_DIR}/engine-build/pgo" CACHE PATH "Where the engine's PGO profile (.gcda files) is written and read")
option(VGPU_PGO_STRICT "With VGPU_PGO=use: a source that does not match its profile is a compile error" ON)
option(VGPU_PGO_PARTIAL "With VGPU_PGO=use: functions the training did not run are optimised as without a profile" ON)
option(VGPU_BOLT_RELOCS "Link the engine's libraries with --emit-relocs (for llvm-bolt)" OFF)
set(_engine_extra_args "")
set(_engine_link_flags "-pthread")
if(VGPU_BOLT_RELOCS)
  set(_engine_link_flags "-pthread -Wl,--emit-relocs")
endif()
if(VGPU_PGO)
  list(APPEND _engine_extra_args -DVGPU_PGO=${VGPU_PGO} -DVGPU_PGO_DIR=${VGPU_PGO_DIR} -DVGPU_PGO_STRICT=${VGPU_PGO_STRICT})
  if(VGPU_PGO STREQUAL "use" AND VGPU_PGO_PARTIAL)
    list(APPEND _engine_extra_args -DCMAKE_CXX_FLAGS=-fprofile-partial-training -DCMAKE_C_FLAGS=-fprofile-partial-training)
  endif()
else()
  # Off: also turns a build directory configured for PGO earlier back into a plain one (the engine's own default is "").
  list(APPEND _engine_extra_args -DVGPU_PGO=)
endif()

include(ExternalProject)
ExternalProject_Add(pantheonsim_open
  SOURCE_DIR     ${PANTHEONSIM_SOURCE_DIR}
  BINARY_DIR     ${CMAKE_BINARY_DIR}/engine-build
  DOWNLOAD_COMMAND ""
  # -pthread at link time: the engine calls pthread_create and friends without asking for libpthread. Before glibc 2.34 those live in a separate
  # libpthread.so, so on glibc 2.28 (Rocky/RHEL 8, the build baseline of the prebuilt product: docs/testing-and-ci.md, "Portability") the link fails
  # with "undefined reference to pthread_create". glibc 2.34 and later merged it into libc and never noticed. A no-op there. Found by the
  # `portability` workflow; the real fix (find_package(Threads) in the engine's CMakeLists.txt) belongs in the public repository.
  CMAKE_ARGS     -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} -DVGPU_LTO=${VGPU_LTO}
                 -DCMAKE_EXE_LINKER_FLAGS=${_engine_link_flags} -DCMAKE_SHARED_LINKER_FLAGS=${_engine_link_flags}
                 -DCMAKE_MODULE_LINKER_FLAGS=${_engine_link_flags} ${_engine_extra_args}
  BUILD_COMMAND  ${CMAKE_COMMAND} --build <BINARY_DIR> --target vgpu_cli
  INSTALL_COMMAND "")
ExternalProject_Get_Property(pantheonsim_open BINARY_DIR)
set(PANTHEONSIM_BINARY_DIR "${BINARY_DIR}")
