/* Qwen4 BF16 HC down projection for one to four decode or verify rows. */
#ifndef CDNA2_HC_DOWN_H
#define CDNA2_HC_DOWN_H

#include "cdna_common.h"
#include "cdna_launch.h"

namespace {

constexpr int kHcDownInput = 2048 * 4;
constexpr int kHcDownOutput = 256;

__device__ __forceinline__ uint16_t cdna2_hc_down_epilogue(float sum)
{
    const float v = sum * 0.25f;
    return f32_to_bf16(v * (1.0f / (1.0f + expf(-v))));
}

/* One Wave64 per output channel. Load a group of terms before starting its
 * dependent FMAs, keeping each lane's K sequence and the final reduction. */
__device__ __forceinline__ float cdna2_hc_down_m1_sum(
    const uint16_t* __restrict__ norms, const uint16_t* __restrict__ weights, int lane)
{
    constexpr int kTerms = 32;
    const auto* activation = norms + lane;
    weights += lane;
    float acc = 0.0f;
#pragma nounroll
    for (int k = 0; k < kHcDownInput; k += kTerms * kWave) {
        float a[kTerms], w[kTerms];
#pragma unroll
        for (int j = 0; j < kTerms; ++j) {
            a[j] = bf16_to_f32(activation[k + j * kWave]);
            w[j] = bf16_to_f32(weights[k + j * kWave]);
        }
#pragma unroll
        for (int j = 0; j < kTerms; ++j)
            acc = __fmaf_rn(a[j], w[j], acc);
    }
    return wave_sum(acc);
}

__global__ void __launch_bounds__(kWave)
cdna2_hc_down_m1_kernel(const uint16_t* __restrict__ norms,
                       const uint16_t* __restrict__ down,
                       uint16_t* __restrict__ output, int64_t weight_ld)
{
    const int lane = threadIdx.x, out = blockIdx.x;
    const float sum = cdna2_hc_down_m1_sum(norms, down + out * weight_ld, lane);
    if (lane == 0) output[out] = cdna2_hc_down_epilogue(sum);
}

/* One workgroup per output channel, reusing each weight across input rows. */
template <int Rows>
__device__ __forceinline__ void cdna2_hc_down_scalar(
    const uint16_t* __restrict__ norms, const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ output, int out)
{
    const int lane = threadIdx.x;
    float acc[Rows]{};
#pragma unroll 4
    for (int k = lane; k < kHcDownInput; k += kWave) {
        const float w = bf16_to_f32(weight[k]);
#pragma unroll
        for (int row = 0; row < Rows; ++row)
            acc[row] = __fmaf_rn(bf16_to_f32(norms[row * kHcDownInput + k]), w, acc[row]);
    }
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        const float sum = wave_sum(acc[row]);
        if (lane == 0) output[row * kHcDownOutput + out] = cdna2_hc_down_epilogue(sum);
    }
}

template <int Rows>
__global__ void __launch_bounds__(kWave)
cdna2_hc_down_scalar_kernel(const uint16_t* __restrict__ norms,
                            const uint16_t* __restrict__ down,
                            uint16_t* __restrict__ output, int64_t weight_ld)
{
    const int out = blockIdx.x;
    cdna2_hc_down_scalar<Rows>(norms, down + out * weight_ld, output, out);
}

using HcDownPair = float [[clang::ext_vector_type(2)]];

__device__ __forceinline__ HcDownPair cdna2_hc_down_unpack_pair(const uint16_t* p)
{
    const uint32_t bits = *reinterpret_cast<const uint32_t*>(p);
    return {__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u)};
}

/* Each half wave handles one or two rows of the same output. Its lane p
 * computes the original lanes 2*p and 2*p+1 separately with packed FP32 FMA.
 * The original xor32..2 reduces each parity independently. Half-wave xor16..1
 * performs those same additions, then the even+odd sum reproduces xor1. */
template <int Rows>
__device__ __forceinline__ void cdna2_hc_down_packed(
    const uint16_t* __restrict__ norms, const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ output, int out)
{
    static_assert(Rows == 2 || Rows == 4, "each half wave needs the same number of rows");
    constexpr int half = kWave / 2;
    constexpr int dots = Rows / 2;
    const int lane = threadIdx.x % half, first_row = threadIdx.x / half;
    HcDownPair acc[dots]{};
#pragma unroll 4
    for (int k = 2 * lane; k < kHcDownInput; k += kWave) {
        const HcDownPair w = cdna2_hc_down_unpack_pair(weight + k);
#pragma unroll
        for (int i = 0; i < dots; ++i) {
            const int row = first_row + 2 * i;
            const HcDownPair a = cdna2_hc_down_unpack_pair(norms + row * kHcDownInput + k);
            acc[i] = __builtin_elementwise_fma(a, w, acc[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < dots; ++i) {
        const int row = first_row + 2 * i;
        const float even = cdna_xor_sum<half>(acc[i][0]);
        const float odd = cdna_xor_sum<half>(acc[i][1]);
        if (lane == 0)
            output[row * kHcDownOutput + out] = cdna2_hc_down_epilogue(even + odd);
    }
}

template <int Rows>
__global__ void __launch_bounds__(kWave)
cdna2_hc_down_packed_kernel(const uint16_t* __restrict__ norms,
                            const uint16_t* __restrict__ down,
                            uint16_t* __restrict__ output, int64_t weight_ld)
{
    const int out = blockIdx.x;
    cdna2_hc_down_packed<Rows>(norms, down + out * weight_ld, output, out);
}

/* Rows 1–4, BF16 norms [rows, 8192] and weights [256, 8192]. Both inputs
 * must have 4-byte-aligned row starts. Output is contiguous [rows, 256]. */
inline void cdna2_hc_down(const uint16_t* norms, const uint16_t* down, uint16_t* d,
                          int rows, int64_t weight_ld, hipStream_t stream)
{
    const dim3 grid(kHcDownOutput), block(kWave);
    switch (rows) {
    case 1: CDNA_KLAUNCH(cdna2_hc_down_m1_kernel, grid, block, stream, norms, down, d, weight_ld); break;
    case 2: CDNA_KLAUNCH(cdna2_hc_down_packed_kernel<2>, grid, block, stream, norms, down, d, weight_ld); break;
    case 3: CDNA_KLAUNCH(cdna2_hc_down_scalar_kernel<3>, grid, block, stream, norms, down, d, weight_ld); break;
    case 4: CDNA_KLAUNCH(cdna2_hc_down_packed_kernel<4>, grid, block, stream, norms, down, d, weight_ld); break;
    }
}

}  // namespace

#endif
