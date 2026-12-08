/* Native CDNA2 Wave64 BF16 matrix-core primitives. */
#ifndef CDNA2_MFMA_H
#define CDNA2_MFMA_H

#include "cdna_common.h"

namespace {

using cdna2_bf16x4 = short [[clang::ext_vector_type(4)]];

/* For r = lane & 15 and g = lane >> 4, each operand supplies K = 4*g .. 4*g+3
 * at A's row r or B's column r. The accumulator holds C[4*g .. 4*g+3, r]. */
__device__ __forceinline__ v4float cdna2_mfma_bf16(cdna2_bf16x4 a, cdna2_bf16x4 b, v4float c)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

/* Scalar BF16 dot with FP32 accumulation, one result replicated across the wave. */
__device__ __forceinline__ float cdna2_wave_dot_bf16(const uint16_t* a, const uint16_t* b,
                                                     int k, int lane)
{
    float sum = 0.0f;
    for (int i = lane; i < k; i += kWave)
        sum = __fmaf_rn(bf16_to_f32(a[i]), bf16_to_f32(b[i]), sum);
    return wave_sum(sum);
}

}  // namespace

#endif
