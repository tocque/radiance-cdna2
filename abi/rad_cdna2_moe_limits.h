/* Shared host-side row limits for the CDNA2 kernels and their architecture callers. */
#ifndef RAD_CDNA2_MOE_LIMITS_H
#define RAD_CDNA2_MOE_LIMITS_H

#include <charconv>
#include <cstdlib>
#include <cstring>

namespace rad::cdna2 {

inline constexpr int kMoeMinGemvRows = 4;
inline constexpr int kMoeDefaultGemvRows = 16;
// Same-module TP2: fused gate/up still won at 57 rows, but lost at 63 and 64.
inline constexpr int kMoeDefaultSiluRows = 57;
// The HIP grid has one Y workgroup per routed slot. ROCm reports 65536 for grid Y.
inline constexpr int kMoeMaxGridY = 65536;
inline constexpr int kMoeSiluMaxRows = kMoeMaxGridY / 8;

inline int moe_row_limit(const char* name, int fallback, int limit, bool allow_zero = false)
{
    const char* value = std::getenv(name);
    if (!value) return fallback;
    const char* end = value + std::strlen(value);
    int rows = 0;
    const auto parsed = std::from_chars(value, end, rows);
    return parsed.ec == std::errc{} && parsed.ptr == end &&
           ((allow_zero && rows == 0) || (rows >= kMoeMinGemvRows && rows <= limit))
               ? rows : fallback;
}

inline int moe_gemv_rows(bool half_wave)
{
    return moe_row_limit("RADIANCE_CDNA2_MOE_GEMV_MAX_ROWS",
                         half_wave ? kMoeDefaultGemvRows : kMoeMinGemvRows, kMoeMaxGridY);
}

// Registration supplies the variant flag. The architecture checks op availability
// and uses the same limit. A positive override still opts in with the moe variant.
inline int moe_silu_rows(bool selected = true)
{
    return moe_row_limit("RADIANCE_CDNA2_MOE_SILU_MAX_ROWS",
                         selected ? kMoeDefaultSiluRows : 0, kMoeSiluMaxRows, true);
}

} // namespace rad::cdna2

#endif
