/* Qwen4 BF16 HC up projection and mix for one to four decode or verify rows. */
#ifndef CDNA2_HC_UP_H
#define CDNA2_HC_UP_H

#include "cdna_common.h"
#include "cdna_launch.h"

namespace {

constexpr int kHcUpChannels = 2048;
constexpr int kHcUpStreams = 4;
constexpr int kHcUpRank = 256;
constexpr int kHcUpThreads = 256;
constexpr int kHcUpWaves = kHcUpThreads / kWave;
using HcUpPair = float [[clang::ext_vector_type(2)]];

__device__ __forceinline__ HcUpPair cdna2_hc_up_unpack(uint32_t bits)
{
    return {__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u)};
}

/* One wave per output channel, with one 16-lane group per stream. Each lane
 * tracks the four original FP32 FMA chains of one gate independently. */
template <int Rows>
__global__ void __launch_bounds__(kHcUpThreads)
cdna2_hc_up_packed_kernel(const uint16_t* __restrict__ d,
                          const uint16_t* __restrict__ up,
                          const uint16_t* __restrict__ norms,
                          uint16_t* __restrict__ x, int64_t weight_ld, int64_t xrow)
{
    constexpr int lanes = kWave / kHcUpStreams;
    const int lane = threadIdx.x % kWave;
    const int stream = lane / lanes;
    const int channel = blockIdx.x * kHcUpWaves + threadIdx.x / kWave;
    const uint16_t* weight = up + (stream * kHcUpChannels + channel) * weight_ld;
    HcUpPair acc01[Rows]{}, acc23[Rows]{};
#pragma unroll
    for (int j = 0; j < kHcUpRank / kWave; ++j) {
        const int k = 4 * (lane % lanes) + j * kWave;
        const uint2 w = *reinterpret_cast<const uint2*>(weight + k);
        const HcUpPair w01 = cdna2_hc_up_unpack(w.x), w23 = cdna2_hc_up_unpack(w.y);
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const uint2 a = *reinterpret_cast<const uint2*>(d + row * kHcUpRank + k);
            acc01[row] = __builtin_elementwise_fma(cdna2_hc_up_unpack(a.x), w01, acc01[row]);
            acc23[row] = __builtin_elementwise_fma(cdna2_hc_up_unpack(a.y), w23, acc23[row]);
        }
    }
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        // Old xor32..4 reduce each residue modulo four, then xor2 and xor1
        // give the same grouping as (s0 + s2) + (s1 + s3) in gate lane zero.
        const float s0 = cdna_xor_sum<lanes>(acc01[row][0]);
        const float s1 = cdna_xor_sum<lanes>(acc01[row][1]);
        const float s2 = cdna_xor_sum<lanes>(acc23[row][0]);
        const float s3 = cdna_xor_sum<lanes>(acc23[row][1]);
        float gate = 0.0f;
        if (lane % lanes == 0) {
            const float sum = (s0 + s2) + (s1 + s3);
            gate = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-sum))));
        }
        float gates[kHcUpStreams];
#pragma unroll
        for (int s = 0; s < kHcUpStreams; ++s) gates[s] = __shfl(gate, s * lanes, kWave);
        if (lane == 0) {
            const uint16_t* norm = norms + row * kHcUpChannels * kHcUpStreams + channel;
            float v = 0.0f;
#pragma unroll
            for (int s = 0; s < kHcUpStreams; ++s)
                v = fmaf(gates[s], bf16_to_f32(norm[s * kHcUpChannels]), v);
            x[row * xrow + channel] = f32_to_bf16(v * 0.25f);
        }
    }
}

/* d is contiguous [rows, 256], up is [8192, 256] with weight_ld, and both
 * are 8-byte aligned with weight_ld a multiple of four. */
inline void cdna2_hc_up(const uint16_t* d, const uint16_t* up, const uint16_t* norms,
                        uint16_t* x, int rows, int64_t weight_ld, int64_t xrow, hipStream_t stream)
{
    const dim3 grid(kHcUpChannels / kHcUpWaves), block(kHcUpThreads);
    switch (rows) {
    case 1: CDNA_KLAUNCH(cdna2_hc_up_packed_kernel<1>, grid, block, stream, d, up, norms, x, weight_ld, xrow); break;
    case 2: CDNA_KLAUNCH(cdna2_hc_up_packed_kernel<2>, grid, block, stream, d, up, norms, x, weight_ld, xrow); break;
    case 3: CDNA_KLAUNCH(cdna2_hc_up_packed_kernel<3>, grid, block, stream, d, up, norms, x, weight_ld, xrow); break;
    case 4: CDNA_KLAUNCH(cdna2_hc_up_packed_kernel<4>, grid, block, stream, d, up, norms, x, weight_ld, xrow); break;
    }
}

}  // namespace

#endif
