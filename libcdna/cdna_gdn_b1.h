/* Included by cdna_gdn_recurrent.hip. */
#pragma once

#include <cstddef>

namespace {

constexpr int kGdnB1ModelHeads = 32;
constexpr int kGdnB1Group = 2;
constexpr int kGdnB1HeadThreads = kTHR / kGdnB1Group;

struct GdnB1Conv {
    const uint16_t* x;
    const uint16_t* w;
    uint16_t* state;
    const int* idx;
    long slot_stride;
    unsigned slots;
    unsigned recurrence_slots;
};
// Recorded dispatches compare the complete argument bytes.
static_assert(sizeof(GdnB1Conv) == offsetof(GdnB1Conv, recurrence_slots) + sizeof(unsigned));

__device__ __forceinline__ float gdn_b1_conv_channel(const GdnB1Conv& p, uint16_t* state,
                                                     int channel)
{
    uint16_t* dst = state + 3 * channel;
    const uint16_t h0 = dst[0], h1 = dst[1], h2 = dst[2];
    const uint16_t x = p.x[channel];
    const uint16_t* w = p.w + channel * 4;
    float y = 0.0f;
    y += bf16_to_f32(h0) * bf16_to_f32(w[0]);
    y += bf16_to_f32(h1) * bf16_to_f32(w[1]);
    y += bf16_to_f32(h2) * bf16_to_f32(w[2]);
    y += bf16_to_f32(x) * bf16_to_f32(w[3]);

    dst[0] = h1;
    dst[1] = h2;
    dst[2] = x;
    // Match the depthwise SiLU and the BF16 store/load boundary of gdn_conv_update.
    return bf16_to_f32(f32_to_bf16(y * __builtin_amdgcn_rcpf(1.0f + __expf(-y))));
}

/* Both V heads of one Q/K group share a workgroup. This gives their convolution history
 * one owner. Each half block works on a V head's two sets of eight virtual waves and
 * retains the standalone recurrence's reduction order. */
template <int Heads>
__global__ __launch_bounds__(kTHR)
void gdn_conv_recurrent_b1_kernel(const GdnRuArgs p, const GdnB1Conv c)
{
    constexpr int key_heads = Heads / kGdnB1Group;

    __shared__ __attribute__((aligned(16))) float qk[2][kGK];
    __shared__ float v[kGdnB1Group][kGV], z[kGdnB1Group][kGV];
    __shared__ float sums[2][3], scales[2], kq;
    __shared__ float decay[kGdnB1Group], beta[kGdnB1Group];
    __shared__ float norms[kGdnB1Group][kNWV];

    const int bos = p.cu[0], eos = p.cu[1];
    const unsigned cv_slot = c.idx ? (unsigned)c.idx[0] : 0u;
    if (bos != 0 || eos != 1 || cv_slot >= c.slots) return;
    const unsigned state_slot = (unsigned)p.sidx[0];

    const int group = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int part = tid / kGdnB1HeadThreads, t = tid % kGdnB1HeadThreads;
    const int h = group * kGdnB1Group + part;
    const int lane = t % kWave, wave = t / kWave;
    const int hl = lane & 31, b0 = hl & 1, b1 = (hl >> 1) & 1, b2 = (hl >> 2) & 1;
    const int k0 = 4 * hl, jf = 2 * b1 + b2;
    const bool lead = (hl & 0x19) == 0;

    // The first eight waves own Q, K and the two contiguous V convolution rows.
    if (tid < 4 * kGK) {
        const int unit = tid / kGK, el = tid % kGK;
        const int head = unit < 2 ? unit * key_heads + group
                                  : 2 * key_heads + 2 * group + unit - 2;
        const float value = gdn_b1_conv_channel(
            c, c.state + (long)cv_slot * c.slot_stride, head * kGK + el);
        if (unit < 2) qk[unit][el] = value;
        else v[unit - 2][el] = value;
    }
    // A skipped recurrence still leaves the valid convolution history advanced.
    if (state_slot >= c.recurrence_slots) return;

    constexpr int rows_per_access = kTHR / 32;
    constexpr int half_rows = kGdnB1HeadThreads / 32;
    const int r0 = t >> 5;
    float* const state = (float*)p.state + (size_t)state_slot * p.st_slot + (size_t)h * p.st_head;
    float hs[2][kNJ][4];
#pragma unroll
    for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int j = 0; j < kNJ; ++j)
            st_ld4<0>(hs[half][j], state + 4 * (j * kTHR + half * kGdnB1HeadThreads + t));

    if (tid < 2 * kGV) {
        const int zh = tid / kGV, el = tid % kGV;
        const float raw = bf16_to_f32(p.z[(group * kGdnB1Group + zh) * kGV + el]);
        z[zh][el] = p.act ? gdn_sigmoid(raw) : raw * gdn_sigmoid(raw);
    }
    if (tid < kGdnB1Group) {
        const int gh = group * kGdnB1Group + tid;
        const float a = bf16_to_f32(((const uint16_t*)p.a)[gh]);
        const float b = bf16_to_f32(((const uint16_t*)p.b)[gh]);
        const float g = -expf(p.alog[gh]) * gdn_softplus(a + p.dtb[gh], p.spthr);
        decay[tid] = expf(g);
        beta[tid] = gdn_sigmoid(b);
    }
    lds_barrier();

    if (tid < kGK) {
        const float q = qk[0][tid], k = qk[1][tid];
        const float ssq = wave_sum(q * q), ssk = wave_sum(k * k), sqk = wave_sum(q * k);
        if (lane == 0) {
            sums[wave][0] = ssq;
            sums[wave][1] = ssk;
            sums[wave][2] = sqk;
        }
    }
    lds_barrier();
    if (tid == 0) {
        scales[0] = 1.0f / sqrtf(sums[0][0] + sums[1][0] + p.l2eps) * p.scale;
        scales[1] = 1.0f / sqrtf(sums[0][1] + sums[1][1] + p.l2eps);
        kq = (sums[0][2] + sums[1][2]) * scales[0] * scales[1];
    }
    lds_barrier();

    const v4float qq = *(const v4float*)(qk[0] + k0) * scales[0];
    const v4float kk = *(const v4float*)(qk[1] + k0) * scales[1];
    const float eg = decay[part], bt = beta[part];
    float out[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int rowf = jf * rows_per_access + r0 + half * half_rows;
        float dots[2 * kNJ];
#pragma unroll
        for (int j = 0; j < kNJ; ++j) {
            float dk = 0.0f, dq = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                dk += hs[half][j][e] * kk[e];
                dq += hs[half][j][e] * qq[e];
            }
            dots[j] = dk;
            dots[kNJ + j] = dq;
        }
        const float w = bfly8(dots, b0, b1, b2);
        const float wo = cdna_xor_lane<1>(w);
        const float dk = b0 ? wo : w, dq = b0 ? w : wo;
        const float u = bt * (v[part][rowf] - eg * dk);
        out[half] = eg * dq + u * kq;
        const float ss = wave_sum(lead ? out[half] * out[half] : 0.0f);
        if (lane == 0) norms[part][half * (kNWV / 2) + wave] = ss;

        const float uj[kNJ] = {
            swz<kBc8[0]>(u), swz<kBc8[1]>(u), swz<kBc8[2]>(u), swz<kBc8[3]>(u),
        };
#pragma unroll
        for (int j = 0; j < kNJ; ++j) {
            float next[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) next[e] = hs[half][j][e] * eg + uj[j] * kk[e];
            st_st4<0>(state + 4 * (j * kTHR + half * kGdnB1HeadThreads + t), next);
        }
    }
    lds_barrier();
    if (lead) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < kNWV; ++i) tot += norms[part][i];
        const float sc = 1.0f / sqrtf(tot / (float)kGV + p.neps);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = jf * rows_per_access + r0 + half * half_rows;
            const float nw = ((const float*)p.nw)[row];
            p.o[h * kGV + row] = f32_to_bf16(out[half] * sc * nw * z[part][row]);
        }
    }
}

}  // namespace
