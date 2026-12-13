/* CDNA2 BF16 HC down with independent workgroups over the K slices. */
#ifndef CDNA2_HC_DOWN_SPLIT_H
#define CDNA2_HC_DOWN_SPLIT_H

#include "cdna2_hc_down.h"
#include "cdna2_hc_norm.h"
#include "cdna2_hc_tile.h"
#include "cdna2_mfma.h"
#include "cdna_args.h"

namespace {

struct HcInjection {
    const uint16_t* weights;
    int64_t weight_ld;
    uint16_t* out;
    int64_t out_ld;
};

template <int Slices>
__global__ void __launch_bounds__(kWave)
cdna2_hc_down_partial_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ w,
                             float* __restrict__ partial, int rows, int64_t weight_ld)
{
    constexpr int tile = 16;
    constexpr int chunk = kHcDownInput / Slices;
    constexpr int fetch = 16;
    static_assert(chunk % (fetch * tile) == 0);
    const int lane_in_group = threadIdx.x % tile, group = threadIdx.x / tile;
    const int row = blockIdx.y * tile, col = blockIdx.x * tile + lane_in_group;
    const int first_k = blockIdx.z * chunk + 4 * group;
    const int in_row = row + lane_in_group < rows ? row + lane_in_group : row;
    const uint16_t* input = a + int64_t(in_row) * kHcDownInput + first_k;
    const uint16_t* weight = w + int64_t(col) * weight_ld + first_k;

    // Issue a full 256-element K panel before the dependent MFMA chains.
    v4float even{}, odd{};
#pragma nounroll
    for (int k = 0; k < chunk; k += fetch * tile) {
        cdna2_bf16x4 x[fetch], y[fetch];
#pragma unroll
        for (int i = 0; i < fetch; ++i) {
            __builtin_memcpy(&x[i], input + k + i * tile, sizeof(x[i]));
            __builtin_memcpy(&y[i], weight + k + i * tile, sizeof(y[i]));
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for (int i = 0; i < fetch; i += 2) {
            even = cdna2_mfma_bf16(x[i], y[i], even);
            odd = cdna2_mfma_bf16(x[i + 1], y[i + 1], odd);
        }
    }
    const v4float sum = even + odd;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int out_row = row + 4 * group + i;
        if (out_row < rows)
            partial[(int64_t(blockIdx.z) * rows + out_row) * kHcDownOutput + col] = sum[i];
    }
}

// Four waves cover a 32x32 tile of one K slice. Each 32x64 panel is
// consumed twice. When the rows supply enough workgroups, keep all
// slices in registers and reduce in the same left-to-right FP32 order.
template <int Slices, bool Fuse = false>
__global__ void __launch_bounds__(256)
cdna2_hc_down_tiled_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ w,
                           float* __restrict__ partial, int rows, int64_t weight_ld,
                           uint16_t* __restrict__ out, float inv_hc)
{
    constexpr int kPanel = 64, chunk = kHcDownInput / Slices;
    using Panel = HcPanel<kPanel>;
    static_assert(chunk % kPanel == 0 && Panel::rows == 32);
    __shared__ Panel inputs, weights;
    const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
    const int row = blockIdx.y * Panel::rows, col = blockIdx.x * Panel::rows;
    const int src = row + Panel::row();
    const auto* input = a + (src < rows ? src : 0) * kHcDownInput;
    const auto* weight = w + (col + Panel::row()) * weight_ld;
    const int mr = (wave / 2) * 16, nr = (wave % 2) * 16;
    v4float sum{};
#pragma nounroll
    for (int slice = 0; slice < (Fuse ? Slices : 1); ++slice) {
        const int base = (Fuse ? slice : blockIdx.z) * chunk;
        const auto* ar = input + base;
        const auto* wr = weight + base;
        HcPack av = Panel::load(ar), wv = Panel::load(wr);
        v4float even{}, odd{};
#pragma nounroll
        for (int k = 0; k < chunk; k += kPanel) {
            __syncthreads();
            inputs.store(av);
            weights.store(wv);
            if (k + kPanel < chunk) {
                av = Panel::load(ar + k + kPanel);
                wv = Panel::load(wr + k + kPanel);
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < kPanel / 16; ++i) {
                const auto x = inputs.operand(mr + lane % 16, i);
                const auto y = weights.operand(nr + lane % 16, i);
                if (i % 2 == 0) even = cdna2_mfma_bf16(x, y, even);
                else odd = cdna2_mfma_bf16(x, y, odd);
            }
        }
        const v4float part = even + odd;
        sum = slice == 0 ? part : sum + part;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = row + mr + 4 * (lane / 16) + i;
        if (r >= rows) continue;
        const int index = r * kHcDownOutput + col + nr + lane % 16;
        if constexpr (Fuse) {
            const float v = sum[i] * inv_hc;
            out[index] = f32_to_bf16(v * (1.0f / (1.0f + expf(-v))));
        } else {
            partial[blockIdx.z * rows * kHcDownOutput + index] = sum[i];
        }
    }
}

template <int Slices>
__global__ void __launch_bounds__(256)
cdna2_hc_down_reduce_silu_kernel(const float* __restrict__ partial, uint16_t* __restrict__ out,
                                 int rows, float inv_hc, const uint16_t* norm, HcInjection inj)
{
    static_assert(kHcDownOutput == kHcNormThreads);
    // The gate CTAs consume the same rounded norms as the partials. They do
    // not depend on the SiLU result and can run alongside its reduction.
    if (blockIdx.y != 0) {
        cdna2_hc_inject_gate(norm, inj.weights, inj.weight_ld, inj.out, inj.out_ld,
                             blockIdx.x, blockIdx.y - 1);
        return;
    }
    const int elements = rows * kHcDownOutput;
    const int i = blockIdx.x * kHcDownOutput + threadIdx.x;
    float sum = partial[i];
#pragma unroll
    for (int slice = 1; slice < Slices; ++slice) sum += partial[slice * elements + i];
    const float v = sum * inv_hc;
    out[i] = f32_to_bf16(v * (1.0f / (1.0f + expf(-v))));
}

template <int Slices>
int cdna2_hc_down_split_launch(const uint16_t* a, const uint16_t* w, float* partial,
                              uint16_t* out, int rows, int64_t weight_ld, float inv_hc,
                              hipStream_t stream, HcInjection inj)
{
    static_assert(Slices * kHcDownOutput <= kHcDownInput);
    if (rows > 16 && cdna2_hc_tiles() != HcTiles::Off) {
        const dim3 grid(kHcDownOutput / 32, (rows + 31) / 32, Slices);
        CDNA_KLAUNCH(cdna2_hc_down_tiled_kernel<Slices>, grid, dim3(256), stream,
                     a, w, partial, rows, weight_ld, nullptr, inv_hc);
    } else {
        const dim3 grid(kHcDownOutput / 16, (rows + 15) / 16, Slices);
        CDNA_KLAUNCH(cdna2_hc_down_partial_kernel<Slices>, grid, dim3(kWave), stream,
                     a, w, partial, rows, weight_ld);
    }
    if (hipGetLastError() != hipSuccess) return CDNA_NO(RAD_E_DEVICE);
    const dim3 blocks(rows, inj.weights ? 1 + kHcNormStreams : 1);
    CDNA_KLAUNCH(cdna2_hc_down_reduce_silu_kernel<Slices>, blocks, dim3(kHcDownOutput),
                 stream, partial, out, rows, inv_hc, a, inj);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

// Use fewer K slices as the row tiles supply more workgroups.
inline int cdna2_hc_down_split(const uint16_t* a, const uint16_t* w, float* partial,
                              uint16_t* out, int rows, int64_t weight_ld, float inv_hc,
                              hipStream_t stream, HcInjection inj, int slices)
{
    if (slices != 8 && slices != 16 && slices != 32)
        slices = rows <= 16 ? 32 : rows <= 32 ? 16 : 8;
    if (slices == 32)
        return cdna2_hc_down_split_launch<32>(a, w, partial, out, rows, weight_ld, inv_hc, stream, inj);
    if (slices == 16)
        return cdna2_hc_down_split_launch<16>(a, w, partial, out, rows, weight_ld, inv_hc, stream, inj);
    return cdna2_hc_down_split_launch<8>(a, w, partial, out, rows, weight_ld, inv_hc, stream, inj);
}

}  // namespace

#endif
