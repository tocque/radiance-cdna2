/* Native BF16 dense projections at decode and verify heights. */
#ifndef CDNA2_SMALL_BF16_H
#define CDNA2_SMALL_BF16_H

#include "cdna2_mfma.h"
#include "cdna2_variants.h"
#include "cdna_launch.h"
#include "cdna2_row_limit.h"
#include <type_traits>

namespace {

inline bool cdna2_wide_rowsplit(int64_t m, int64_t n, int64_t k)
{
    static const int limit = cdna2_row_limit("RADIANCE_CDNA2_ROWSPLIT_MAX_ROWS", 0, 16 * 65535);
    return m > 0 && m <= limit && (n < 512 || (k == 2048 && (n == 512 || n == 640)));
}

// The local Qwen4 GDN a/b projection uses 32 output columns. Keep its
// scheduling independent of the wider attention K/V projections.
inline bool cdna2_gdn_ab(int64_t m, int64_t n, int64_t k)
{
    static const int limit = cdna2_row_limit("RADIANCE_CDNA2_GDN_AB_MAX_ROWS", 6656, 16 * 65535);
    return n == 32 && k == 2048 && m <= limit;
}

template <bool YF32>
using Cdna2Output = std::conditional_t<YF32, float, uint16_t>;

template <bool YF32>
__device__ __forceinline__ Cdna2Output<YF32> cdna2_bf16_output(float v)
{
    if constexpr (YF32) return v;
    else return f32_to_bf16(v);
}

/* Each lane group loads one contiguous weight row in 16-byte vectors and shares
 * the load across up to four activations. No LDS or workgroup barriers. */
template <int LANES, int MT, bool YF32, bool NT>
__device__ __forceinline__ void cdna2_gemv_bf16_body(const uint16_t* __restrict__ a,
                                                   const uint16_t* __restrict__ w,
                                                   Cdna2Output<YF32>* __restrict__ y,
                                                   int m, int n, int k, int64_t lda, int64_t ldy,
                                                   int tile)
{
    const int col = tile * (blockDim.x / LANES) + threadIdx.x / LANES;
    if (col >= n) return;
    const int lane = threadIdx.x % LANES;
    const uint16_t* weight = w + (int64_t)col * k;
    float acc[MT][4]{};
    for (int j = lane * 8; j < k; j += LANES * 8) {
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
        const float sum = cdna_xor_sum<LANES>((acc[row][0] + acc[row][1]) +
                                             (acc[row][2] + acc[row][3]));
        if (lane == 0) y[row * ldy + col] = cdna2_bf16_output<YF32>(sum);
    }
}

template <int LANES, int MT, bool YF32, bool NT>
__global__ void cdna2_gemv_bf16_kernel(const uint16_t* __restrict__ a,
                                     const uint16_t* __restrict__ w,
                                     Cdna2Output<YF32>* __restrict__ y,
                                     int m, int n, int k, int64_t lda, int64_t ldy)
{
    cdna2_gemv_bf16_body<LANES, MT, YF32, NT>(a, w, y, m, n, k, lda, ldy, blockIdx.x);
}

template <bool YF32, int Waves>
__device__ __forceinline__ void cdna2_skinny_mfma_body(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w,
    Cdna2Output<YF32>* __restrict__ y, int m, int n, int k, int64_t lda, int64_t ldy, int tile)
{
    const int lane = threadIdx.x % kWave;
    const int row = lane % 16;
    const int group = lane / 16;
    const int col = tile * (Waves * 16) + threadIdx.x / kWave * 16 + row;
    // Invalid output rows and columns only affect discarded accumulators.
    // Point them at valid inputs once so full K strips can load unconditionally.
    const uint16_t* ar = a + (row < m ? row : 0) * lda;
    const uint16_t* wc = w + (int64_t)(col < n ? col : 0) * k;
    v4float acc{};
#pragma unroll 4
    for (int strip = 0; strip < k / 16; ++strip) {
        const int j = strip * 16 + group * 4;
        cdna2_bf16x4 af, wf;
        __builtin_memcpy(&af, ar + j, sizeof(af));
        __builtin_memcpy(&wf, wc + j, sizeof(wf));
        acc = cdna2_mfma_bf16(af, wf, acc);
    }
    // K is a multiple of eight. Zero-fill the second half of a partial strip.
    if (k % 16) {
        cdna2_bf16x4 af{}, wf{};
        if (group < 2) {
            const int j = k - 8 + group * 4;
            __builtin_memcpy(&af, ar + j, sizeof(af));
            __builtin_memcpy(&wf, wc + j, sizeof(wf));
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

template <bool YF32, bool Tiled = false>
__global__ void cdna2_skinny_mfma_kernel(const uint16_t* __restrict__ a,
                                       const uint16_t* __restrict__ w,
                                       Cdna2Output<YF32>* __restrict__ y,
                                       int m, int n, int k, int64_t lda, int64_t ldy)
{
    if constexpr (Tiled) {
        const int first_row = blockIdx.y * 16;
        a += int64_t(first_row) * lda;
        y += int64_t(first_row) * ldy;
        m = min(m - first_row, 16);
    }
    cdna2_skinny_mfma_body<YF32, 4>(a, w, y, m, n, k, lda, ldy, blockIdx.x);
}

template <bool YF32>
void cdna2_small_bf16(const uint16_t* a, const uint16_t* w, void* y,
                     int m, int n, int k, int64_t lda, int64_t ldy, bool nt, hipStream_t stream)
{
    auto* out = static_cast<Cdna2Output<YF32>*>(y);
    if (m > 16) {
        CDNA_KLAUNCH(CDNA_KNAME((cdna2_skinny_mfma_kernel<YF32, true>)),
                     dim3((n + 63) / 64, (m + 15) / 16), dim3(256), stream,
                     a, w, out, m, n, k, lda, ldy);
        return;
    }
    if (m > 4) {
        CDNA_KLAUNCH(cdna2_skinny_mfma_kernel<YF32>, dim3((n + 63) / 64), dim3(256),
                     stream, a, w, out, m, n, k, lda, ldy);
        return;
    }
    const auto run = [&](auto lanes, auto rows, auto non_temporal) {
        constexpr int cols_per_block = 128 / decltype(lanes)::value;
        CDNA_KLAUNCH(CDNA_KNAME((cdna2_gemv_bf16_kernel<decltype(lanes)::value, decltype(rows)::value,
                                                     YF32, decltype(non_temporal)::value>)),
                     dim3((n + cols_per_block - 1) / cols_per_block), dim3(128),
                     stream, a, w, out, m, n, k, lda, ldy);
    };
    const auto dispatch = [&](auto lanes, auto rows) {
        if (nt) run(lanes, rows, std::true_type{});
        else run(lanes, rows, std::false_type{});
    };
    const auto launch_rows = [&](auto lanes) {
        if (m == 1) dispatch(lanes, std::integral_constant<int, 1>{});
        else if (m == 2) dispatch(lanes, std::integral_constant<int, 2>{});
        else dispatch(lanes, std::integral_constant<int, 4>{});
    };
    if (cdna2_variant_enabled(Cdna2Variant::Gemm)) launch_rows(std::integral_constant<int, 16>{});
    else launch_rows(std::integral_constant<int, 32>{});
}

}  // namespace

#endif
