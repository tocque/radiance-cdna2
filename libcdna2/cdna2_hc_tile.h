/* Shared BF16 panels for the four-wave HC projections. */
#ifndef CDNA2_HC_TILE_H
#define CDNA2_HC_TILE_H

#include <cstdlib>
#include <cstring>

#include "cdna2_mfma.h"

namespace {

enum class HcTiles { Off, Split, Fused };

inline HcTiles cdna2_hc_tiles()
{
    static const HcTiles mode = [] {
        const char* value = std::getenv("RADIANCE_CDNA2_HC_TILES");
        if (value && !std::strcmp(value, "0")) return HcTiles::Off;
        if (value && !std::strcmp(value, "split")) return HcTiles::Split;
        return HcTiles::Fused;
    }();
    return mode;
}

// A full panel holds 2048 elements. Adjacent threads read adjacent packs
// along K. Add one pack of LDS padding to stagger the banks across rows.
struct alignas(16) HcPack {
    cdna2_bf16x4 half[2];
};

template <int K, int Rows = 2048 / K>
struct HcPanel {
    static constexpr int threads = 4 * kWave;
    static constexpr int packs = K / 8;
    static constexpr int rows = Rows;
    static_assert(rows <= threads / packs);
    HcPack data[rows][packs + 1];

    __device__ static __forceinline__ int row() { return threadIdx.x / packs; }

    __device__ static __forceinline__ HcPack load(const uint16_t* ptr)
    {
        HcPack value;
        __builtin_memcpy(&value, ptr + 8 * (threadIdx.x % packs), sizeof(value));
        return value;
    }

    __device__ __forceinline__ void store(HcPack value)
    {
        data[row()][threadIdx.x % packs] = value;
    }

    __device__ __forceinline__ cdna2_bf16x4 operand(int r, int step) const
    {
        const int group = (threadIdx.x % kWave) / 16;
        return data[r][2 * step + group / 2].half[group % 2];
    }
};

}  // namespace
#endif
