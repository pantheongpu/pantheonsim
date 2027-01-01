// The PTX a ggml test includes (patch 0228): VGPU_GGML_PTX(ggml_rope) is "ggml_rope.ptx.inc", the sm_86 entries, or, in a test that defines
// VGPU_PTX_SM as sm120 before it includes this, "ggml_rope.sm120.ptx.inc": the same entries of the same library as nvcc compiled them for
// sm_120, whose bodies differ (docs/cpuollama-r38.md). ptx_other() is true in such a test: cases that edit the sm_86 text by hand leave.
#pragma once
#define VGPU_GGML_PTX_S(x) #x
#define VGPU_GGML_PTX_X(x) VGPU_GGML_PTX_S(x)
#ifdef VGPU_PTX_SM
#define VGPU_GGML_PTX(n) VGPU_GGML_PTX_X(n.VGPU_PTX_SM.ptx.inc)
constexpr bool ptx_other() { return true; }
#else
#define VGPU_GGML_PTX(n) VGPU_GGML_PTX_X(n.ptx.inc)
constexpr bool ptx_other() { return false; }
#endif
