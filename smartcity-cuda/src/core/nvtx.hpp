#pragma once
// NVTX ranges: named, coloured bars in the Nsight Systems timeline, so the
// profile shows "read frame", "wait GPU", "draw" ... instead of anonymous CPU time.
// Header-only (nvtx3 ships with the CUDA toolkit). Costs ~nothing when no
// profiler is attached. If the header is missing, the macros do nothing.
//
//   { SC_RANGE("draw", 0xFF00AA00); draw_scene(...); }   // range ends at scope exit
//   SC_PUSH("read", 0xFF0088FF); ...; SC_POP();          // explicit start / end

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#include <cstdint>

namespace sc {
struct NvtxRange {
    NvtxRange(const char* name, uint32_t argb) { start(name, argb); }
    ~NvtxRange() { nvtxRangePop(); }
    static void push(const char* name, uint32_t argb) { NvtxRange::start(name, argb); }
    static void start(const char* name, uint32_t argb) {
        nvtxEventAttributes_t a{};
        a.version = NVTX_VERSION;
        a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
        a.colorType = NVTX_COLOR_ARGB;
        a.color = argb;
        a.messageType = NVTX_MESSAGE_TYPE_ASCII;
        a.message.ascii = name;
        nvtxRangePushEx(&a);
    }
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};
}  // namespace sc
#define SC_NVTX_CAT2(a, b) a##b
#define SC_NVTX_CAT(a, b) SC_NVTX_CAT2(a, b)
#define SC_RANGE(name, argb) ::sc::NvtxRange SC_NVTX_CAT(sc_nvtx_, __LINE__)(name, argb)
#define SC_PUSH(name, argb) ::sc::NvtxRange::push(name, argb)
#define SC_POP() nvtxRangePop()
#else
#define SC_RANGE(name, argb) ((void)0)
#define SC_PUSH(name, argb) ((void)0)
#define SC_POP() ((void)0)
#endif
