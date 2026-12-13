/* Qwen4 BF16 HC up projection and mix for decode, verification and prefill. */
#ifndef CDNA2_HC_UP_H
#define CDNA2_HC_UP_H

#include "cdna_common.h"
#include "cdna_launch.h"
#include "cdna2_mfma.h"
#include "cdna2_hc_norm.h"
#include "cdna2_hc_tile.h"

namespace {

constexpr int kHcUpChannels = 2048;
constexpr int kHcUpStreams = 4;
constexpr int kHcUpRank = 256;
constexpr int kHcUpThreads = 256;
constexpr int kHcUpWaves = kHcUpThreads / kWave;

/* Unsplit HC products keep a single FP32 accumulator in the original K
 * order. Both pointers already include the lane's four-element K offset.
 * The caller selects Fetch so the K dimension is a multiple of Fetch * 16. */
template <int Fetch>
__device__ __forceinline__ v4float cdna2_hc_project(const uint16_t* act, const uint16_t* weight,
                                                     int length)
{
    constexpr int tile = 16;
    v4float acc{};
#pragma nounroll
    for (int k = 0; k < length; k += Fetch * tile) {
        cdna2_bf16x4 a[Fetch], b[Fetch];
#pragma unroll
        for (int i = 0; i < Fetch; ++i) {
            __builtin_memcpy(&a[i], act + k + tile * i, sizeof(a[i]));
            __builtin_memcpy(&b[i], weight + k + tile * i, sizeof(b[i]));
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for (int i = 0; i < Fetch; ++i)
            acc = cdna2_mfma_bf16(a[i], b[i], acc);
    }
    return acc;
}

// One wave per stream. Round the four gates to BF16 before the ordered mix.
__device__ __forceinline__ void cdna2_hc_mix_streams(v4float acc, const uint16_t* norms,
                                                      uint16_t* x, int rows, int channels,
                                                      int64_t xrow)
{
    const int lane = threadIdx.x % kWave, stream = threadIdx.x / kWave;
    const int col = blockIdx.x * 16 + lane % 16;
    const int base = blockIdx.y * 16, group = lane / 16;
    const int hidden = kHcUpStreams * channels;
    __shared__ float gates[kHcUpStreams][4][kWave];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gate = 1.0f / (1.0f + expf(-acc[i]));
        gates[stream][i][lane] = bf16_to_f32(cdna2_hc_norm_to_bf16(gate));
    }
    __syncthreads();
    const int row = base + 4 * group + stream;
    if (row >= rows || col >= channels) return;
    const auto* norm = norms + int64_t(row) * hidden + col;
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < kHcUpStreams; ++s)
        v = fmaf(gates[s][stream][lane], bf16_to_f32(norm[s * channels]), v);
    x[row * xrow + col] = cdna2_hc_norm_to_bf16(v * 0.25f);
}

template <int Fetch>
__global__ void __launch_bounds__(kHcUpThreads)
cdna2_hc_up_mix_kernel(const uint16_t* __restrict__ d, const uint16_t* __restrict__ up,
                       const uint16_t* __restrict__ norms, uint16_t* __restrict__ x,
                       int rows, int channels, int rank, int64_t weight_ld, int64_t xrow)
{
    constexpr int tile = 16;
    static_assert(kHcUpWaves == kHcUpStreams);
    const int lane = threadIdx.x % kWave, stream = threadIdx.x / kWave;
    const int col = blockIdx.x * tile + lane % tile;
    const int base = blockIdx.y * tile, group = lane / tile;
    // Tail lanes still participate in MFMA and the barrier. Duplicate a
    // valid input row and column and mask only the final stores.
    const int src = base + lane % tile < rows ? base + lane % tile : base;
    const auto* act = d + int64_t(src) * rank + 4 * group;
    const auto* weight = up + (stream * channels + (col < channels ? col : 0)) * weight_ld + 4 * group;
    const v4float acc = cdna2_hc_project<Fetch>(act, weight, rank);
    cdna2_hc_mix_streams(acc, norms, x, rows, channels, xrow);
}

// Short tiles split the four streams across waves. On long tiles, each
// wave owns 16 rows of all streams and mixes its gates in registers.
template <int Rows>
__global__ void __launch_bounds__(kHcUpThreads)
cdna2_hc_up_tiled_kernel(const uint16_t* __restrict__ d, const uint16_t* __restrict__ up,
                         const uint16_t* __restrict__ norms, uint16_t* __restrict__ x,
                         int rows, int channels, int rank, int64_t weight_ld, int64_t xrow)
{
    constexpr int kPanel = 32;
    using Panel = HcPanel<kPanel>;
    static_assert(Panel::rows == 64 && kHcUpWaves == kHcUpStreams);
    static_assert(Rows == 16 || Rows == Panel::rows);
    constexpr bool wide = Rows == Panel::rows;
    __shared__ HcPanel<kPanel, Rows> inputs;
    __shared__ Panel weights;
    const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
    const int row = blockIdx.y * Rows, col = blockIdx.x * 16;
    const int src = row + Panel::row(), channel = col + Panel::row() % 16;
    const auto* ar = d + int64_t(src < rows ? src : row) * rank;
    const int wrow = (Panel::row() / 16) * channels + (channel < channels ? channel : 0);
    const auto* wr = up + wrow * weight_ld;
    HcPack av = Panel::load(ar), wv = Panel::load(wr);
    v4float acc[kHcUpStreams]{};
#pragma nounroll
    for (int k = 0; k < rank; k += kPanel) {
        __syncthreads();
        if (Panel::row() < Rows) inputs.store(av);
        weights.store(wv);
        if (k + kPanel < rank) {
            av = Panel::load(ar + k + kPanel);
            wv = Panel::load(wr + k + kPanel);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kPanel / 16; ++i) {
            const auto a = inputs.operand((wide ? wave * 16 : 0) + lane % 16, i);
            if constexpr (wide) {
#pragma unroll
                for (int s = 0; s < kHcUpStreams; ++s)
                    acc[s] = cdna2_mfma_bf16(a, weights.operand(s * 16 + lane % 16, i), acc[s]);
            } else {
                acc[0] = cdna2_mfma_bf16(a, weights.operand(wave * 16 + lane % 16, i), acc[0]);
            }
        }
    }
    if constexpr (!wide) {
        cdna2_hc_mix_streams(acc[0], norms, x, rows, channels, xrow);
        return;
    }
    const int c = col + lane % 16;
    if (c >= channels) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = row + 16 * wave + 4 * (lane / 16) + i;
        if (r < rows) {
            const auto* norm = norms + int64_t(r) * kHcUpStreams * channels + c;
            float v = 0.0f;
#pragma unroll
            for (int s = 0; s < kHcUpStreams; ++s) {
                const float gate = 1.0f / (1.0f + expf(-acc[s][i]));
                const float rounded = bf16_to_f32(cdna2_hc_norm_to_bf16(gate));
                v = fmaf(rounded, bf16_to_f32(norm[s * channels]), v);
            }
            x[r * xrow + c] = cdna2_hc_norm_to_bf16(v * 0.25f);
        }
    }
}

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
