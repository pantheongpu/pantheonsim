cmake_minimum_required(VERSION 3.20)
project(pantheonsim_turbo VERSION 0.0.1 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(VGPU_LTO "Link-time optimization of the open engine" ON)
# The Ed25519 public key (64 hex digits) that licenses are checked against. Empty means the
# TEST key, whose private half is in this repository: fine for CI, never for a build you ship.
set(VGPU_LICENSE_PUBLIC_KEY "" CACHE STRING "Ed25519 public key for the license check (hex); empty = test key")

include(cmake/pantheonsim.cmake)

if(VGPU_LICENSE_PUBLIC_KEY STREQUAL "")
  file(STRINGS "${CMAKE_SOURCE_DIR}/tests/keys/test-public-key.hex" VGPU_LICENSE_PUBLIC_KEY LIMIT_COUNT 1)
  set(TEST_KEY TRUE)
  message(WARNING "License check uses the TEST public key: licenses are forgeable. Set -DVGPU_LICENSE_PUBLIC_KEY for a release build.")
endif()

# Monocypher (vendored, see docs/license.md): Ed25519 signature checking only.
add_library(monocypher STATIC third_party/monocypher/monocypher.c third_party/monocypher/monocypher-ed25519.c)
target_include_directories(monocypher PUBLIC third_party/monocypher)

add_library(license STATIC src/license.cpp src/mode.cpp)
target_include_directories(license PUBLIC src)
target_compile_definitions(license PUBLIC VGPU_LICENSE_PUBKEY_HEX="${VGPU_LICENSE_PUBLIC_KEY}")
target_link_libraries(license PUBLIC monocypher)

add_executable(vgpu-enterprise src/main.cpp)
target_link_libraries(vgpu-enterprise PRIVATE license)
# The one place the product version is written is project() above; `vgpu-enterprise --version` prints it and the
# `release` workflow checks the tag against it (docs/release.md).
target_compile_definitions(vgpu-enterprise PRIVATE VGPU_ENTERPRISE_VERSION="${PROJECT_VERSION}")
add_dependencies(vgpu-enterprise pantheonsim_open)
# Place the open vgpu binary next to the wrapper: the wrapper execs ./vgpu. The open
# `vgpu run` finds its libraries in ./shim, so that is linked in too.
add_custom_command(TARGET vgpu-enterprise POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy "${PANTHEONSIM_BINARY_DIR}/vgpu" "$<TARGET_FILE_DIR:vgpu-enterprise>/vgpu"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "${PANTHEONSIM_BINARY_DIR}/shim" "$<TARGET_FILE_DIR:vgpu-enterprise>/shim"
  # ./bin too: `vgpu run` points Triton (and torch.compile) at bin/vgpu-ptxas beside the vgpu it runs from (and puts bin/nvidia-smi and
  # friends first on PATH). Without it, Triton under the wrapper assembles real cubins and the PTX host paths never see its kernels.
  COMMAND ${CMAKE_COMMAND} -E create_symlink "${PANTHEONSIM_BINARY_DIR}/bin" "$<TARGET_FILE_DIR:vgpu-enterprise>/bin")

# Makes and signs license files (docs/license.md). Not shipped to customers.
add_executable(sign-license tools/sign_license.cpp)
target_link_libraries(sign-license PRIVATE license)

enable_testing()
# The turbo layer rebuilds public turbo from engine/ exactly (docs/turbo.md): text and git only.
add_test(NAME turbo_layer COMMAND ${CMAKE_SOURCE_DIR}/turbo/tools/check.sh ${CMAKE_SOURCE_DIR}/engine)
# The customer guide names only messages, flags, variables and paths the code has (text only, no binary).
add_test(NAME user_guide COMMAND ${CMAKE_SOURCE_DIR}/tests/user_guide_test.sh ${CMAKE_SOURCE_DIR})
add_test(NAME vendored_monocypher COMMAND sha256sum -c SHA256SUMS WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/third_party/monocypher)
add_executable(license_test tests/license_test.cpp)
target_link_libraries(license_test PRIVATE license)
add_test(NAME license_unit COMMAND license_test)
# These sign with the test private key, so they only make sense for a build with the test public key.
if(TEST_KEY)
  add_test(NAME wrapper COMMAND ${CMAKE_SOURCE_DIR}/tests/run_tests.sh $<TARGET_FILE_DIR:vgpu-enterprise>)
  add_test(NAME license_wrapper COMMAND ${CMAKE_SOURCE_DIR}/tests/license_tests.sh $<TARGET_FILE_DIR:vgpu-enterprise>)
endif()
