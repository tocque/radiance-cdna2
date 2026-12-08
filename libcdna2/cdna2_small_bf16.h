/* Native BF16 dense projections at decode and verify heights. */
#ifndef CDNA2_SMALL_BF16_H
#define CDNA2_SMALL_BF16_H

#include "cdna2_mfma.h"
#include "cdna_launch.h"
#include <type_traits>

namespace {

template <bool YF32>
using Cdna2Output = std::conditional_t<YF32, float, uint16_t>;

template <bool YF32>
__device__ __forceinline__ Cdna2Output<YF32> cdna2_bf16_output(float v)
{
    if constexpr (YF32) return v;
    else return f32_to_bf16(v);
}

/* Each half wave loads one contiguous weight row in 16-byte vectors and shares
 * the load across up to four activations. No LDS or workgroup barriers. */
template <int MT, bool YF32, bool NT>
__global__ void cdna2_gemv_bf16_kernel(const uint16_t* __restrict__ a,
                                     const uint16_t* __restrict__ w,
                                     Cdna2Output<YF32>* __restrict__ y,
                                     int m, int n, int k, int64_t lda, int64_t ldy)
{
    constexpr int lanes = 32;
    const int col = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
    if (col >= n) return;
    const int lane = threadIdx.x % lanes;
    const uint16_t* weight = w + (int64_t)col * k;
    float acc[MT][4]{};
    for (int j = lane * 8; j < k; j += lanes * 8) {
        uint4 ww;
        if constexpr (NT) {
            using U32x4 = uint32_t [[clang::ext_vector_type(4)]];
            ww = __builtin_bit_cast(uint4, __builtin_nontemporal_load((const U32x4*)(weight + j)));
        } else {
            ww = *(const uint4*)(weight + j);
        }
        const uint32_t wb[4] = {ww.x, ww.y, ww.z, ww.w};
        float low[4], high[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            low[i] = __uint_as_float(wb[i] << 16);
            high[i] = __uint_as_float(wb[i] & 0xffff0000u);
        }
#pragma unroll
        for (int row = 0; row < MT; ++row) {
            if (row >= m) break;
            const uint4 aa = *(const uint4*)(a + row * lda + j);
            const uint32_t ab[4] = {aa.x, aa.y, aa.z, aa.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[row][i] = __fmaf_rn(__uint_as_float(ab[i] << 16), low[i], acc[row][i]);
                acc[row][i] = __fmaf_rn(__uint_as_float(ab[i] & 0xffff0000u), high[i], acc[row][i]);
            }
        }
    }
#pragma unroll
    for (int row = 0; row < MT; ++row) {
        if (row >= m) break;
        const float sum = cdna_xor_sum<lanes>((acc[row][0] + acc[row][1]) +
                                             (acc[row][2] + acc[row][3]));
        if (lane == 0) y[row * ldy + col] = cdna2_bf16_output<YF32>(sum);
    }
}

template <bool YF32>
__global__ void cdna2_skinny_mfma_kernel(const uint16_t* __restrict__ a,
                                       const uint16_t* __restrict__ w,
                                       Cdna2Output<YF32>* __restrict__ y,
                                       int m, int n, int k, int64_t lda, int64_t ldy)
{
    const int lane = threadIdx.x % kWave;
    const int row = lane % 16;
    const int group = lane / 16;
    const int col = blockIdx.x * 64 + threadIdx.x / kWave * 16 + row;
    v4float acc{};
    for (int base = 0; base < k; base += 16) {
        const int j = base + group * 4;
        cdna2_bf16x4 af{}, wf{};
        // K is a multiple of eight on both launch paths.
        if (j < k) {
            if (row < m) __builtin_memcpy(&af, a + row * lda + j, sizeof(af));
            if (col < n) __builtin_memcpy(&wf, w + (int64_t)col * k + j, sizeof(wf));
        }
        acc = cdna2_mfma_bf16(af, wf, acc);
    }
    if (col < n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int output_row = group * 4 + i;
            if (output_row < m)
                y[output_row * ldy + col] = cdna2_bf16_output<YF32>(acc[i]);
        }
    }
}

template <bool YF32>
void cdna2_small_bf16(const uint16_t* a, const uint16_t* w, void* y,
                     int m, int n, int k, int64_t lda, int64_t ldy, bool nt, hipStream_t stream)
{
    auto* out = static_cast<Cdna2Output<YF32>*>(y);
    if (m > 4) {
        CDNA_KLAUNCH(cdna2_skinny_mfma_kernel<YF32>, dim3((n + 63) / 64), dim3(256),
                     stream, a, w, out, m, n, k, lda, ldy);
        return;
    }
    const auto run = [&](auto rows, auto non_temporal) {
        CDNA_KLAUNCH(CDNA_KNAME((cdna2_gemv_bf16_kernel<decltype(rows)::value, YF32, decltype(non_temporal)::value>)),
                     dim3((n + 3) / 4), dim3(128), stream, a, w, out, m, n, k, lda, ldy);
    };
    const auto dispatch = [&](auto non_temporal) {
        if (m == 1) run(std::integral_constant<int, 1>{}, non_temporal);
        else if (m == 2) run(std::integral_constant<int, 2>{}, non_temporal);
        else run(std::integral_constant<int, 4>{}, non_temporal);
    };
    if (nt) dispatch(std::true_type{});
    else dispatch(std::false_type{});
}

}  // namespace

#endif
