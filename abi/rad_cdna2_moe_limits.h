/* Shared host-side row limits for the CDNA2 kernels and their architecture callers. */
#ifndef RAD_CDNA2_MOE_LIMITS_H
#define RAD_CDNA2_MOE_LIMITS_H

#include <charconv>
#include <cstdlib>
#include <cstring>

namespace rad::cdna2 {

inline constexpr int kMoeDefaultGemvRows = 4;
// The HIP grid has one Y workgroup per routed slot. ROCm reports 65536 for grid Y.
inline constexpr int kMoeMaxGridY = 65536;
inline constexpr int kMoeSiluMaxRows = kMoeMaxGridY / 8;

inline int moe_gemv_rows_override(const char* name, int limit)
{
    const char* value = std::getenv(name);
    if (!value) return 0;
    const char* end = value + std::strlen(value);
    int rows = 0;
    const auto parsed = std::from_chars(value, end, rows);
    return parsed.ec == std::errc{} && parsed.ptr == end &&
           rows >= kMoeDefaultGemvRows && rows <= limit ? rows : 0;
}

[[gnu::visibility("hidden")]] inline int moe_silu_rows_override()
{
    static const int rows = moe_gemv_rows_override("RADIANCE_CDNA2_MOE_SILU_MAX_ROWS", kMoeSiluMaxRows);
    return rows;
}

} // namespace rad::cdna2

#endif
