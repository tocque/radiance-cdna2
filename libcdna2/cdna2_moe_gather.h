/* Shared arithmetic for the standalone and collective CDNA2 MoE gathers. */
#ifndef CDNA2_MOE_GATHER_H
#define CDNA2_MOE_GATHER_H

#include "cdna_common.h"

namespace {

__device__ __forceinline__ uint16_t cdna2_moe_f32_to_bf16_rne(float value)
{
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7f800000u) == 0x7f800000u)
        return (uint16_t)((bits >> 16) | ((bits & 0xffffu) ? 0x40u : 0u));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

__device__ __forceinline__ float cdna2_moe_shared_gate(uint16_t gate, bool sigmoid)
{
    const float value = bf16_to_f32(gate);
    return sigmoid ? 1.0f / (1.0f + expf(-value)) : value;
}

/* A thread per flattened routed slot is enough for the tiny decode band. Every thread in
 * the block must call this before any output bounds check. Dropped slots keep -1. */
__device__ __forceinline__ void cdna2_moe_build_inv(const int32_t* sorted, int slots,
                                                    int token, int top_k, int32_t* inv)
{
    const int lo = token * top_k;
    const int hi = lo + top_k;
    const int tid = (int)threadIdx.x;
    for (int j = tid; j < top_k; j += (int)blockDim.x) inv[j] = -1;
    __syncthreads();
    for (int i = tid; i < slots; i += (int)blockDim.x) {
        const int slot = sorted[i];
        if (slot >= lo && slot < hi) inv[slot - lo] = i;
    }
    __syncthreads();
}

template <bool EW_F32>
__device__ __forceinline__ uint16_t cdna2_moe_gather_column(const uint16_t* ye, int64_t ye_ld,
    const void* ew_row, const int32_t* inv_row, int top_k, const uint16_t* shared_row,
    float shared_gate, int col)
{
    float acc = 0.0f;
    for (int j = 0; j < top_k; ++j) {
        const int i = inv_row[j];
        if (i < 0) continue;
        const float weight = EW_F32 ? static_cast<const float*>(ew_row)[j]
                                    : bf16_to_f32(static_cast<const uint16_t*>(ew_row)[j]);
        acc = fmaf(weight, bf16_to_f32(ye[(int64_t)i * ye_ld + col]), acc);
    }
    const uint16_t routed = cdna2_moe_f32_to_bf16_rne(acc);
    if (!shared_row) return routed;
    const uint16_t shared = cdna2_moe_f32_to_bf16_rne(bf16_to_f32(shared_row[col]) * shared_gate);
    return cdna2_moe_f32_to_bf16_rne(bf16_to_f32(shared) + bf16_to_f32(routed));
}

}  // namespace

#endif
