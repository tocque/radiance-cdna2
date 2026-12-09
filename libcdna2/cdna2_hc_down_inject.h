#ifndef CDNA2_HC_DOWN_INJECT_H
#define CDNA2_HC_DOWN_INJECT_H

#include "cdna2_hc_down.h"
#include "cdna2_hc_norm.h"

namespace {

__device__ __forceinline__ void cdna2_hc_inject_wave(
    const uint16_t* __restrict__ norm, const uint16_t* __restrict__ weights,
    uint16_t* __restrict__ inj, int lane)
{
    // Keep each original wave's accumulator and combine the four sums in order.
    float partial[kHcNormStreams]{};
#pragma unroll 4
    for (int k = lane; k < kHcNormHidden; k += kHcNormThreads) {
#pragma unroll
        for (int wave = 0; wave < kHcNormStreams; ++wave) {
            const int j = k + wave * kWave;
            partial[wave] = fmaf(bf16_to_f32(norm[j]), bf16_to_f32(weights[j]), partial[wave]);
        }
    }
    const float dot = cdna2_hc_norm_sum(partial);
    if (lane == 0) {
        const float value = 1.0f / (1.0f + expf(-dot / (float)kHcNormStreams));
        *inj = cdna2_hc_norm_to_bf16(2.0f * value);
    }
}

/* The down columns and injection gates consume the same BF16 norms. Give
 * each its own Wave64 CTA, without an inter-CTA dependency. */
__global__ void __launch_bounds__(kWave)
cdna2_hc_down_inject_m1_kernel(const uint16_t* __restrict__ norm,
                              const uint16_t* __restrict__ down, int64_t down_ld,
                              uint16_t* __restrict__ d,
                              const uint16_t* __restrict__ injw, int64_t injw_ld,
                              uint16_t* __restrict__ inj)
{
    const int lane = threadIdx.x, block = blockIdx.x;
    if (block >= kHcDownOutput) {
        const int gate = block - kHcDownOutput;
        cdna2_hc_inject_wave(norm, injw + gate * injw_ld, inj + gate, lane);
        return;
    }

    const float sum = cdna2_hc_down_m1_sum(norm, down + block * down_ld, lane);
    if (lane == 0) d[block] = cdna2_hc_down_epilogue(sum);
}

template <int Rows>
__global__ void __launch_bounds__(kWave)
cdna2_hc_down_inject_kernel(const uint16_t* __restrict__ norm,
                           const uint16_t* __restrict__ down, int64_t down_ld,
                           uint16_t* __restrict__ d,
                           const uint16_t* __restrict__ injw, int64_t injw_ld,
                           uint16_t* __restrict__ inj, int64_t inj_ld)
{
    const int block = blockIdx.x;
    if (block >= kHcDownOutput) {
        const int index = block - kHcDownOutput;
        const int row = index / kHcNormStreams, gate = index % kHcNormStreams;
        cdna2_hc_inject_wave(norm + row * kHcNormHidden, injw + gate * injw_ld,
                             inj + row * inj_ld + gate, threadIdx.x);
        return;
    }

    const auto* weight = down + block * down_ld;
    if constexpr (Rows == 3)
        cdna2_hc_down_scalar<Rows>(norm, weight, d, block);
    else
        cdna2_hc_down_packed<Rows>(norm, weight, d, block);
}

inline void cdna2_hc_down_inject(const uint16_t* norm, const uint16_t* down, int64_t down_ld,
                                 uint16_t* d, const uint16_t* injw, int64_t injw_ld,
                                 uint16_t* inj, int64_t inj_ld, int rows, hipStream_t stream)
{
    const dim3 grid(kHcDownOutput + rows * kHcNormStreams), block(kWave);
    switch (rows) {
    case 1:
        CDNA_KLAUNCH(cdna2_hc_down_inject_m1_kernel, grid, block, stream,
                     norm, down, down_ld, d, injw, injw_ld, inj);
        break;
    case 2:
        CDNA_KLAUNCH(cdna2_hc_down_inject_kernel<2>, grid, block, stream,
                     norm, down, down_ld, d, injw, injw_ld, inj, inj_ld);
        break;
    case 3:
        CDNA_KLAUNCH(cdna2_hc_down_inject_kernel<3>, grid, block, stream,
                     norm, down, down_ld, d, injw, injw_ld, inj, inj_ld);
        break;
    case 4:
        CDNA_KLAUNCH(cdna2_hc_down_inject_kernel<4>, grid, block, stream,
                     norm, down, down_ld, d, injw, injw_ld, inj, inj_ld);
        break;
    }
}

}  // namespace

#endif
