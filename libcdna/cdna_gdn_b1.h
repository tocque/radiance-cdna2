/* Included by cdna_gdn_recurrent.hip. */
#pragma once

#include <cstddef>

namespace {

constexpr int kGdnB1ModelHeads = 32;
constexpr int kGdnB1Group = 2;
constexpr unsigned kGdnB1PrefetchLineBytes = 64;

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

struct GdnB1History {
    uint16_t previous, latest, input;
};

__device__ __forceinline__ void gdn_b1_advance(uint16_t* dst, const GdnB1History& next)
{
    dst[0] = next.previous;
    dst[1] = next.latest;
    dst[2] = next.input;
}

template <bool Advance = true>
__device__ __forceinline__ float gdn_b1_conv_channel(const GdnB1Conv& p, uint16_t* state,
                                                     int channel, GdnB1History* history = nullptr)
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

    const GdnB1History next{h1, h2, x};
    if constexpr (Advance) gdn_b1_advance(dst, next);
    else *history = next;
    // Match the depthwise SiLU and the BF16 store/load boundary of gdn_conv_update.
    return bf16_to_f32(f32_to_bf16(y * __builtin_amdgcn_rcpf(1.0f + __expf(-y))));
}

/* Per head, the virtual waves retain the standalone recurrence's reduction order. */
template <int Heads, bool PerHead>
__device__ __forceinline__ void gdn_conv_recurrent_direct_body(
    const GdnRuArgs& p, const GdnB1Conv& c, unsigned* arrivals, int row,
    unsigned cv_slot, unsigned state_slot)
{
    constexpr int key_heads = Heads / kGdnB1Group;
    constexpr int heads_per_block = PerHead ? 1 : kGdnB1Group;
    constexpr int head_threads = kTHR / heads_per_block;

    __shared__ __attribute__((aligned(16))) float qk[2][kGK];
    __shared__ float v[heads_per_block][kGV], z[heads_per_block][kGV];
    __shared__ float sums[2][3], scales[2], kq;
    __shared__ float decay[heads_per_block], beta[heads_per_block];
    __shared__ float norms[heads_per_block][kNWV];
    __shared__ bool advance_qk;

    const int block = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int group = PerHead ? block / kGdnB1Group : block;
    const int first_head = PerHead ? block : group * kGdnB1Group;
    const int part = tid / head_threads, t = tid % head_threads;
    const int h = first_head + part;
    const int lane = t % kWave, wave = t / kWave;
    const int hl = lane & 31, b0 = hl & 1, b1 = (hl >> 1) & 1, b2 = (hl >> 2) & 1;
    const int k0 = 4 * hl, jf = 2 * b1 + b2;
    const bool lead = (hl & 0x19) == 0;

    uint16_t* const conv_state = c.state + (long)cv_slot * c.slot_stride;
    GdnB1History qk_history{};
    int channel = 0;
    if (tid < (2 + heads_per_block) * kGK) {
        const int unit = tid / kGK, el = tid % kGK;
        const int head = unit < 2 ? unit * key_heads + group
                                  : 2 * key_heads + first_head + unit - 2;
        channel = head * kGK + el;
        if (unit < 2)
            qk[unit][el] = gdn_b1_conv_channel<!PerHead>(c, conv_state, channel, &qk_history);
        else
            v[unit - 2][el] = gdn_b1_conv_channel(c, conv_state, channel);
    }
    if constexpr (PerHead) {
        // Both CTAs consume the old Q/K taps before the XOR. The second arrives with old == 1,
        // restores the zero counter and takes ownership of the shared history. Neither CTA waits
        // for its sibling, and the next launch starts only after both CTAs finish.
        __syncthreads();
        if (tid == 0)
            advance_qk = __hip_atomic_fetch_xor(arrivals + group, 1u, __ATOMIC_ACQ_REL,
                                                __HIP_MEMORY_SCOPE_AGENT) == 1u;
    }
    const auto finish_qk = [&] {
        if constexpr (PerHead) {
            // Carry the leader's acquire across the workgroup before the history writes.
            __syncthreads();
            if (tid < 2 * kGK && advance_qk)
                gdn_b1_advance(conv_state + 3 * channel, qk_history);
        }
    };
    // A skipped recurrence still leaves the valid convolution history advanced.
    if (state_slot >= c.recurrence_slots) {
        finish_qk();
        return;
    }

    constexpr int rows_per_access = kTHR / 32;
    constexpr int rows_per_pass = head_threads / 32;
    const int r0 = t >> 5;
    float* const state = (float*)p.state + (size_t)state_slot * p.st_slot + (size_t)h * p.st_head;
    float hs[heads_per_block][kNJ][4];
#pragma unroll
    for (int pass = 0; pass < heads_per_block; ++pass)
#pragma unroll
        for (int j = 0; j < kNJ; ++j)
            st_ld4<0>(hs[pass][j], state + 4 * (j * kTHR + pass * head_threads + t));

    if (tid < heads_per_block * kGV) {
        const int zh = tid / kGV, el = tid % kGV;
        const float raw = bf16_to_f32(p.z[row * p.z_ld + (first_head + zh) * kGV + el]);
        z[zh][el] = p.act ? gdn_sigmoid(raw) : raw * gdn_sigmoid(raw);
    }
    if (tid < heads_per_block) {
        const int gh = first_head + tid;
        const float a = bf16_to_f32(((const uint16_t*)p.a)[row * p.a_ld + gh]);
        const float b = bf16_to_f32(((const uint16_t*)p.b)[row * p.b_ld + gh]);
        const float g = -expf(p.alog[gh]) * gdn_softplus(a + p.dtb[gh], p.spthr);
        decay[tid] = expf(g);
        beta[tid] = gdn_sigmoid(b);
    }
    if constexpr (PerHead) finish_qk();
    else lds_barrier();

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
    float out[heads_per_block];
#pragma unroll
    for (int pass = 0; pass < heads_per_block; ++pass) {
        const int rowf = jf * rows_per_access + r0 + pass * rows_per_pass;
        float dots[2 * kNJ];
#pragma unroll
        for (int j = 0; j < kNJ; ++j) {
            float dk = 0.0f, dq = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                dk += hs[pass][j][e] * kk[e];
                dq += hs[pass][j][e] * qq[e];
            }
            dots[j] = dk;
            dots[kNJ + j] = dq;
        }
        const float w = bfly8(dots, b0, b1, b2);
        const float wo = cdna_xor_lane<1>(w);
        const float dk = b0 ? wo : w, dq = b0 ? w : wo;
        const float u = bt * (v[part][rowf] - eg * dk);
        out[pass] = eg * dq + u * kq;
        const float ss = wave_sum(lead ? out[pass] * out[pass] : 0.0f);
        if (lane == 0) norms[part][pass * (kNWV / heads_per_block) + wave] = ss;

        const float uj[kNJ] = {
            swz<kBc8[0]>(u), swz<kBc8[1]>(u), swz<kBc8[2]>(u), swz<kBc8[3]>(u),
        };
#pragma unroll
        for (int j = 0; j < kNJ; ++j) {
            float next[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) next[e] = hs[pass][j][e] * eg + uj[j] * kk[e];
            st_st4<0>(state + 4 * (j * kTHR + pass * head_threads + t), next);
        }
    }
    lds_barrier();
    if (lead) {
        const long output_base = row * p.o_ld;
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < kNWV; ++i) tot += norms[part][i];
        const float sc = 1.0f / sqrtf(tot / (float)kGV + p.neps);
#pragma unroll
        for (int pass = 0; pass < heads_per_block; ++pass) {
            const int row = jf * rows_per_access + r0 + pass * rows_per_pass;
            const float nw = ((const float*)p.nw)[row];
            p.o[output_base + h * kGV + row] = f32_to_bf16(out[pass] * sc * nw * z[part][row]);
        }
    }
}

template <int Heads, bool PerHead>
__device__ __forceinline__ void gdn_conv_recurrent_b1_body(const GdnRuArgs& p,
                                                          const GdnB1Conv& c, unsigned* arrivals)
{
    const int bos = p.cu[0], eos = p.cu[1];
    const unsigned cv_slot = c.idx ? (unsigned)c.idx[0] : 0u;
    if (bos != 0 || eos != 1 || cv_slot >= c.slots) return;
    gdn_conv_recurrent_direct_body<Heads, PerHead>(p, c, arrivals, 0, cv_slot, p.sidx[0]);
}

template <int Heads, bool PerHead>
__global__ __launch_bounds__(kTHR)
void gdn_conv_recurrent_direct_batch_kernel(const GdnRuArgs p, GdnB1Conv c,
                                            long x_pitch, long idx_pitch, int rows, unsigned* arrivals)
{
    const int seq = blockIdx.y;
    const int bos = p.cu[seq], eos = p.cu[seq + 1];
    const unsigned cv_slot = c.idx ? (unsigned)c.idx[seq * idx_pitch] : (unsigned)seq;
    if (bos < 0 || bos >= rows || eos != bos + 1 || cv_slot >= c.slots) return;
    const unsigned state_slot = p.sidx[seq * p.sidx_ld];
    c.x += bos * x_pitch;
    // Both blocks of a Q/K group see the same row guard above and use
    // one counter private to that sequence, independent of the cache slot.
    if constexpr (PerHead) arrivals += seq * (Heads / kGdnB1Group);
    gdn_conv_recurrent_direct_body<Heads, PerHead>(p, c, arrivals, bos, cv_slot, state_slot);
}

// Both V heads of one Q/K group share a workgroup and own their convolution history.
template <int Heads>
__global__ __launch_bounds__(kTHR)
void gdn_conv_recurrent_b1_kernel(const GdnRuArgs p, const GdnB1Conv c)
{
    gdn_conv_recurrent_b1_body<Heads, false>(p, c, nullptr);
}

template <int Heads>
__global__ __launch_bounds__(kTHR)
void gdn_conv_recurrent_b1_per_head_kernel(const GdnRuArgs p, const GdnB1Conv c, unsigned* arrivals)
{
    gdn_conv_recurrent_b1_body<Heads, true>(p, c, arrivals);
}

template <int Heads>
__global__ __launch_bounds__(kTHR)
void gdn_conv_recurrent_b1_per_head_prefetch_kernel(const GdnRuArgs p, const GdnB1Conv c,
                                                    unsigned* arrivals,
                                                    const uint8_t* out_w, size_t lines)
{
    // Keep the extra workgroups out of the per-head state and arrival protocol.
    if (blockIdx.x >= Heads) {
        const size_t begin = (blockIdx.x - Heads) * kTHR + threadIdx.x;
        const size_t step = (gridDim.x - Heads) * kTHR;
        unsigned value = 0;
        for (size_t line = begin; line < lines; line += step)
            value ^= out_w[line * kGdnB1PrefetchLineBytes];
        asm volatile("" : : "v"(value));
        return;
    }
    gdn_conv_recurrent_b1_body<Heads, true>(p, c, arrivals);
}

}  // namespace
