// CPU turbo (patch 0024, docs/ergo-mt.md): how a host-computed library shim reads an operand in place. Defined in the runtime shim
// (nvidia/src/runtime_api.cpp), which says what it promises; used by the cuBLAS shim's turbo matrix-vector product.
#pragma once

#include <cstddef>

#include "vgpu/memory.hpp"

bool vgpu_turbo_with_device_view_v1(const void* src, size_t len, void (*use)(void* ctx, const vgpu::MemoryManager::ViewPiece* pieces, size_t count), void* ctx);
