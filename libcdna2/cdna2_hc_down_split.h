/* CDNA2 BF16 HC down with independent workgroups over the K slices. */
#ifndef CDNA2_HC_DOWN_SPLIT_H
#define CDNA2_HC_DOWN_SPLIT_H

#include "cdna2_hc_down.h"
#include "cdna2_mfma.h"
#include "cdna_args.h"

namespace {

template <int Slices>
__global__ void __launch_bounds__(kWave)
cdna2_hc_down_partial_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ w,
                             float* __restrict__ partial, int rows, int64_t weight_ld)
{
    constexpr int tile = 16;
    constexpr int chunk = kHcDownInput / Slices;
    static_assert(chunk % (4 * tile) == 0);
    const int lane_in_group = threadIdx.x % tile, group = threadIdx.x / tile;
    const int row = blockIdx.y * tile, col = blockIdx.x * tile + lane_in_group;
    const int first_k = blockIdx.z * chunk + 4 * group;
    const int in_row = row + lane_in_group < rows ? row + lane_in_group : row;
    const uint16_t* input = a + int64_t(in_row) * kHcDownInput + first_k;
    const uint16_t* weight = w + int64_t(col) * weight_ld + first_k;

    v4float even{}, odd{};
#pragma nounroll
    for (int k = 0; k < chunk; k += 4 * tile) {
        cdna2_bf16x4 x[4], y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            __builtin_memcpy(&x[i], input + k + i * tile, sizeof(x[i]));
            __builtin_memcpy(&y[i], weight + k + i * tile, sizeof(y[i]));
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        even = cdna2_mfma_bf16(x[0], y[0], even);
        odd = cdna2_mfma_bf16(x[1], y[1], odd);
        even = cdna2_mfma_bf16(x[2], y[2], even);
        odd = cdna2_mfma_bf16(x[3], y[3], odd);
    }
    const v4float sum = even + odd;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int out_row = row + 4 * group + i;
        if (out_row < rows)
            partial[(int64_t(blockIdx.z) * rows + out_row) * kHcDownOutput + col] = sum[i];
    }
}

template <int Slices>
__global__ void __launch_bounds__(256)
cdna2_hc_down_reduce_silu_kernel(const float* __restrict__ partial, uint16_t* __restrict__ out,
                                 int elements, float inv_hc)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    float sum = partial[i];
#pragma unroll
    for (int slice = 1; slice < Slices; ++slice) sum += partial[slice * elements + i];
    const float v = sum * inv_hc;
    out[i] = f32_to_bf16(v * (1.0f / (1.0f + expf(-v))));
}

template <int Slices>
int cdna2_hc_down_split_launch(const uint16_t* a, const uint16_t* w, float* partial,
                              uint16_t* out, int rows, int64_t weight_ld, float inv_hc,
                              hipStream_t stream)
{
    static_assert(Slices * kHcDownOutput <= kHcDownInput);
    const dim3 grid(kHcDownOutput / 16, (rows + 15) / 16, Slices);
    CDNA_KLAUNCH(cdna2_hc_down_partial_kernel<Slices>, grid, dim3(kWave), stream,
                 a, w, partial, rows, weight_ld);
    if (hipGetLastError() != hipSuccess) return CDNA_NO(RAD_E_DEVICE);
    const int elements = rows * kHcDownOutput;
    CDNA_KLAUNCH(cdna2_hc_down_reduce_silu_kernel<Slices>, dim3((elements + 255) / 256), dim3(256),
                 stream, partial, out, elements, inv_hc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

// Use fewer K slices as the row tiles supply more workgroups.
inline int cdna2_hc_down_split(const uint16_t* a, const uint16_t* w, float* partial,
                              uint16_t* out, int rows, int64_t weight_ld, float inv_hc,
                              hipStream_t stream)
{
    if (rows <= 16) return cdna2_hc_down_split_launch<32>(a, w, partial, out, rows, weight_ld, inv_hc, stream);
    if (rows <= 32) return cdna2_hc_down_split_launch<16>(a, w, partial, out, rows, weight_ld, inv_hc, stream);
    return cdna2_hc_down_split_launch<8>(a, w, partial, out, rows, weight_ld, inv_hc, stream);
}

}  // namespace

#endif
