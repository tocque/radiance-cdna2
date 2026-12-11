/* Plain BF16 vocabulary projection for a single activation row on CDNA2. */
#ifndef CDNA2_LM_HEAD_H
#define CDNA2_LM_HEAD_H

#include "cdna_common.h"
#include "cdna_launch.h"

namespace {

constexpr int kLmHeadB1K = 2048;
constexpr int kLmHeadB1Lanes = 32;
constexpr int kLmHeadB1Threads = 128;
constexpr int kLmHeadB1Columns = kLmHeadB1Threads / kLmHeadB1Lanes;

template <bool NT>
__device__ __forceinline__ uint4 cdna2_lm_head_load_weight(const uint16_t* weight)
{
    if constexpr (NT) {
        using U32x4 = uint32_t [[clang::ext_vector_type(4)]];
        return __builtin_bit_cast(uint4, __builtin_nontemporal_load((const U32x4*)weight));
    } else {
        return *(const uint4*)weight;
    }
}

template <bool NT, bool Tiled = false>
__global__ void cdna2_lm_head_reuse_a_kernel(const uint16_t* __restrict__ a,
                                             const uint16_t* __restrict__ w, float* __restrict__ y,
                                             int n, int groups, int tiles, int64_t lda, int64_t ldy)
{
    if constexpr (Tiled) {
        a += int64_t(blockIdx.y) * lda;
        y += int64_t(blockIdx.y) * ldy;
    }
    constexpr int lanes = 32;
    constexpr int k = 2048;
    constexpr int stride = lanes * 8;
    const int columns = blockDim.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int subgroup = threadIdx.x / lanes;
    const int tile_width = columns * groups;
    const int first_k = lane * 8;
    // Keep the lane's original eight BF16 chunks live across its output columns.
    uint4 activation[k / stride];
#pragma unroll
    for (int chunk = 0; chunk < k / stride; ++chunk)
        activation[chunk] = *(const uint4*)(a + first_k + chunk * stride);

    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int first = tile * tile_width + subgroup;
        for (int group = 0; group < groups; ++group) {
            const int col = first + group * columns;
            if (col >= n) break;
            float acc[4]{};
            const auto* weight = w + (int64_t)col * k + first_k;
#pragma unroll
            for (int chunk = 0; chunk < k / stride; ++chunk) {
                const uint4 x = activation[chunk];
                const uint4 v = cdna2_lm_head_load_weight<NT>(weight + chunk * stride);
                const uint32_t ax[] = {x.x, x.y, x.z, x.w};
                const uint32_t bw[] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i] = __fmaf_rn(__uint_as_float(ax[i] << 16), __uint_as_float(bw[i] << 16), acc[i]);
                    acc[i] = __fmaf_rn(__uint_as_float(ax[i] & 0xffff0000u),
                                       __uint_as_float(bw[i] & 0xffff0000u), acc[i]);
                }
            }
            const float sum = cdna_xor_sum<lanes>((acc[0] + acc[1]) + (acc[2] + acc[3]));
            if (lane == 0) y[col] = sum;
        }
    }
}

inline void cdna2_launch_lm_head_b1(const uint16_t* a, const uint16_t* w, float* y,
                                  int m, int n, int64_t lda, int64_t ldy, hipStream_t stream)
{
    const int grid = (n + kLmHeadB1Columns - 1) / kLmHeadB1Columns;
    // The measured kernel uses runtime loop bounds with one tile per CTA.
    if (m == 1)
        CDNA_KLAUNCH(cdna2_lm_head_reuse_a_kernel<true>, dim3(grid), dim3(kLmHeadB1Threads), stream,
                     a, w, y, n, 1, grid, lda, ldy);
    else
        CDNA_KLAUNCH(CDNA_KNAME((cdna2_lm_head_reuse_a_kernel<true, true>)),
                     dim3(grid, m), dim3(kLmHeadB1Threads), stream, a, w, y, n, 1, grid, lda, ldy);
}

}  // namespace

#endif
