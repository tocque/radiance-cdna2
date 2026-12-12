/* Grouped normalization and injection for Qwen4's four 2048-wide streams. */
#ifndef CDNA2_HC_NORM_H
#define CDNA2_HC_NORM_H

#include <math.h>

#include "cdna_common.h"
#include "cdna_launch.h"

namespace {

constexpr int kHcNormWidth = 2048;
constexpr int kHcNormStreams = 4;
constexpr int kHcNormHidden = kHcNormWidth * kHcNormStreams;
constexpr int kHcNormThreads = kWave * kHcNormStreams;

/* Match hc_read's BF16 rounding, including its handling of nonfinite values. */
__device__ __forceinline__ uint16_t cdna2_hc_norm_to_bf16(float f)
{
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u)
        return (uint16_t)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float cdna2_hc_norm_sum(const float (&part)[4])
{
    return ((wave_sum(part[0]) + wave_sum(part[1])) + wave_sum(part[2])) + wave_sum(part[3]);
}

__global__ void __launch_bounds__(256)
cdna2_hc_norm_qwen4_kernel(const uint16_t* __restrict__ h, long long hrow,
                         const void* __restrict__ w, int wf32,
                         const uint16_t* __restrict__ injw, long long injw_ld,
                         uint16_t* __restrict__ N, uint16_t* __restrict__ inj, long long inj_ld,
                         int, int, float eps, float wadd)
{
    constexpr int width = 2048;
    constexpr int streams = 4;
    constexpr int hidden = width * streams;
    constexpr int threads = kWave * streams;
    __shared__ uint16_t normal[hidden];
    const int row = blockIdx.x;
    const int lane = threadIdx.x % kWave;
    const int stream = threadIdx.x / kWave;
    const uint16_t* hr = h + (long long)row * hrow + stream * width;

    /* Each wave owns a stream. Keep the four original wave accumulators in each lane so both
     * reductions use the same grouping and the same per-lane FMA order as hc_norm_kernel. */
    float squares[streams]{};
    for (int base = 0; base < width; base += threads) {
#pragma unroll
        for (int wave = 0; wave < streams; ++wave) {
            const float v = bf16_to_f32(hr[base + wave * kWave + lane]);
            squares[wave] = fmaf(v, v, squares[wave]);
        }
    }
    const float ss = __shfl(cdna2_hc_norm_sum(squares), 0, kWave);
    const float scale = 1.0f / sqrtf(ss / (float)width + eps);

    uint16_t* Nr = N + (long long)row * hidden;
    for (int i = lane; i < width; i += kWave) {
        const int j = stream * width + i;
        const float gain = wf32 ? static_cast<const float*>(w)[j]
                                : bf16_to_f32(static_cast<const uint16_t*>(w)[j]);
        const uint16_t nv = cdna2_hc_norm_to_bf16(bf16_to_f32(hr[i]) * scale * (gain + wadd));
        Nr[j] = nv;
        if (injw) normal[j] = nv;
    }

    if (!injw) return;
    __syncthreads();

    /* After normalization each wave reduces one gate, using the stored BF16 norms. */
    const uint16_t* iw = injw + (long long)stream * injw_ld;
    float part[streams]{};
    for (int base = 0; base < hidden; base += threads) {
#pragma unroll
        for (int wave = 0; wave < streams; ++wave) {
            const int j = base + wave * kWave + lane;
            part[wave] = fmaf(bf16_to_f32(normal[j]), bf16_to_f32(iw[j]), part[wave]);
        }
    }
    const float dot = cdna2_hc_norm_sum(part);
    if (lane == 0) {
        const float v = dot / (float)streams;
        const float gate = 1.0f / (1.0f + expf(-v));
        inj[(long long)row * inj_ld + stream] = cdna2_hc_norm_to_bf16(2.0f * gate);
    }
}

/* Preserve the four Wave64 sums and their left-to-right addition order. */
__device__ __forceinline__ float cdna2_hc_norm_block_sum(float value, float* part)
{
    const float sum = wave_sum(value);
    if (threadIdx.x % kWave == 0) part[threadIdx.x / kWave] = sum;
    __syncthreads();
    return ((part[0] + part[1]) + part[2]) + part[3];
}

/* One block per stream lets all four streams of even a single row run on separate CUs. */
template <bool F32>
__global__ void __launch_bounds__(kHcNormThreads)
cdna2_hc_norm_stream_kernel(const uint16_t* __restrict__ h, int64_t hrow,
                            const void* __restrict__ w, uint16_t* __restrict__ N,
                            float eps, float wadd)
{
    __shared__ float part[kHcNormStreams];
    constexpr int visits = kHcNormWidth / kHcNormThreads;
    const int row = blockIdx.x, stream = blockIdx.y;
    const int lane = threadIdx.x;
    const auto* hr = h + row * hrow + stream * kHcNormWidth;
    float values[visits], squares = 0.0f;
#pragma unroll
    for (int i = 0; i < visits; ++i) {
        values[i] = bf16_to_f32(hr[lane + i * kHcNormThreads]);
        squares = fmaf(values[i], values[i], squares);
    }
    const float sum = cdna2_hc_norm_block_sum(squares, part);
    const float scale = 1.0f / sqrtf(sum / (float)kHcNormWidth + eps);
    auto* Nr = N + row * kHcNormHidden + stream * kHcNormWidth;
#pragma unroll
    for (int i = 0; i < visits; ++i) {
        const int j = lane + i * kHcNormThreads;
        const int gain_index = stream * kHcNormWidth + j;
        const float gain = F32 ? static_cast<const float*>(w)[gain_index]
                               : bf16_to_f32(static_cast<const uint16_t*>(w)[gain_index]);
        Nr[j] = cdna2_hc_norm_to_bf16(values[i] * scale * (gain + wadd));
    }
}

/* Each gate independently reduces the BF16-rounded norms in the original lane order. */
__device__ __forceinline__ void cdna2_hc_inject_gate(
    const uint16_t* __restrict__ N, const uint16_t* __restrict__ injw, int64_t injw_ld,
    uint16_t* __restrict__ inj, int64_t inj_ld, int row, int gate)
{
    __shared__ float part[kHcNormStreams];
    const auto* Nr = N + row * kHcNormHidden;
    const auto* iw = injw + gate * injw_ld;
    float acc = 0.0f;
#pragma unroll 8
    for (int i = threadIdx.x; i < kHcNormHidden; i += kHcNormThreads)
        acc = fmaf(bf16_to_f32(Nr[i]), bf16_to_f32(iw[i]), acc);
    const float dot = cdna2_hc_norm_block_sum(acc, part);
    if (threadIdx.x == 0) {
        const float gate_value = 1.0f / (1.0f + expf(-dot / (float)kHcNormStreams));
        inj[row * inj_ld + gate] = cdna2_hc_norm_to_bf16(2.0f * gate_value);
    }
}

__global__ void __launch_bounds__(kHcNormThreads)
cdna2_hc_inject_gate_kernel(const uint16_t* __restrict__ N, const uint16_t* __restrict__ injw,
                            int64_t injw_ld, uint16_t* __restrict__ inj, int64_t inj_ld)
{
    cdna2_hc_inject_gate(N, injw, injw_ld, inj, inj_ld, blockIdx.x, blockIdx.y);
}

inline void cdna2_hc_norm_split(const uint16_t* h, int64_t hrow, const void* w, bool f32,
                                const uint16_t* injw, int64_t injw_ld, uint16_t* N,
                                uint16_t* inj, int64_t inj_ld, int rows,
                                float eps, float wadd, hipStream_t stream)
{
    const dim3 grid(rows, kHcNormStreams), block(kHcNormThreads);
    if (f32)
        CDNA_KLAUNCH(cdna2_hc_norm_stream_kernel<true>, grid, block, stream, h, hrow, w, N, eps, wadd);
    else
        CDNA_KLAUNCH(cdna2_hc_norm_stream_kernel<false>, grid, block, stream, h, hrow, w, N, eps, wadd);
    if (injw)
        CDNA_KLAUNCH(cdna2_hc_inject_gate_kernel, grid, block, stream, N, injw, injw_ld, inj, inj_ld);
}

} // namespace

#endif
