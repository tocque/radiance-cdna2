/* cdna_hc_moe.hip -- Qwen4's wide residual stream and MoE routing glue, and the QSA block scores,
 * for AMD CDNA Wave64. CDNA2 additionally projects plain BF16 experts.
 *
 *   hc_enter     h[r, s, :] = x[r, :] for each of the hc streams
 *   hc_write     h[r, s, :] += inj[r, s] * y[r, :]                   (in place)
 *   moe_scatter  stable counting sort of the (token, slot) pairs by expert
 *   moe_gather   y[t] = sum over slots j ascending of w[t, j] * y_expert[inv(t, j)], plus the
 *                shared expert's sigmoid-gated row when given
 *   qsa_score    score[m, b] = sum over heads of relu(q[m, h] . bk[bt[seq(m), b]]) / sqrt(n)
 *
 * The arithmetic follows libref (ref_hc.cpp, ref_moe.cpp, ref_qsa.cpp): f32 accumulation, every
 * store rounded where the reference rounds it.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>
#include <string.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#if defined(RAD_CDNA2)
#include "cdna2_mfma.h"
#include "cdna2_moe_gather.h"
#include "cdna2_variants.h"
#include "rad_cdna2_moe_limits.h"
#endif

namespace {

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f)
{
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }

/* ------------------------------------------------------------------ hc_enter / hc_write */

__global__ void __launch_bounds__(256)
hc_enter_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ h, int n, int hc,
                long long xrow, long long hrow)
{
    const int r = (int)blockIdx.y;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const uint16_t v = x[(long long)r * xrow + i];
    for (int c = 0; c < hc; ++c) h[(long long)r * hrow + (long long)c * n + i] = v;
}

__global__ void __launch_bounds__(256)
hc_write_kernel(const uint16_t* __restrict__ y, const uint16_t* __restrict__ inj,
                uint16_t* __restrict__ h, int n, int hc, long long yrow, long long irow,
                long long hrow)
{
    const int r = (int)blockIdx.y;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float yv = bf(y[(long long)r * yrow + i]);
    for (int c = 0; c < hc; ++c) {
        uint16_t* p = h + (long long)r * hrow + (long long)c * n + i;
        const float g = bf(inj[(long long)r * irow + c]);
        *p = f32_to_bf16_rne(bf(*p) + g * yv);
    }
}

/* The common shape checks: rows of h are hc * n wide. */
int hc_shape(const RadArgs* a, const RadTensor* h, const RadTensor* lead, long long* rows,
             long long* n, long long* hc, long long* hrow, long long* lrow)
{
    *n  = cdna_geti_or(a, "n", 0);
    *hc = cdna_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < 2 || *n > (1 << 20)) return CDNA_NO(RAD_E_SHAPE);
    *lrow = cdna_rows_pitch(lead, *n, rows);
    if (*lrow < *n || *rows <= 0) return CDNA_NO(RAD_E_STRIDE);
    long long hrows = 0;
    *hrow = cdna_rows_pitch(h, *hc * *n, &hrows);
    if (*hrow < *hc * *n || hrows < *rows) return CDNA_NO(RAD_E_STRIDE);
    if (*rows > 65535) return CDNA_NO(RAD_E_SHAPE);
    return RAD_OK;
}

/* ------------------------------------------------------------------ moe_scatter
 *
 * One block of 1024 threads (16 waves). A histogram pass gives the offsets; then the slots go
 * out in tiles of 1024, ascending: a slot's place is its expert's offset, plus the slots of that
 * expert in earlier tiles, earlier waves of this tile and earlier lanes of its wave. That keeps
 * the reference's stable order without a serial walk. */
constexpr int kScatThreads = 1024;
constexpr int kScatWaves   = kScatThreads / 64;
constexpr int kScatMaxE    = 512;

__device__ __forceinline__ void scatter_body(const int32_t* __restrict__ ids, int32_t* __restrict__ sorted,
                                             int32_t* __restrict__ off, int32_t* __restrict__ cnt,
                                             int T, int ne, int base)
{
    __shared__ int s_cnt[kScatMaxE];
    __shared__ int s_cur[kScatMaxE];
    __shared__ int s_w[kScatWaves][kScatMaxE];
    const int tid = (int)threadIdx.x, lane = tid & 63, wv = tid >> 6;
    for (int e = tid; e < ne; e += kScatThreads) s_cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < T; i += kScatThreads) {
        const int e = ids[i] - base;
        if (e >= 0 && e < ne) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    /* The exclusive scan, wave 0: a lane sums its kScatMaxE / 64 consecutive experts, the wave
     * scans the sums, and each lane writes its experts' offsets. */
    __shared__ int s_tot;
    if (wv == 0) {
        constexpr int PER = kScatMaxE / 64;
        int c[PER], sum = 0;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane * PER + j;
            c[j] = e < ne ? s_cnt[e] : 0;
            sum += c[j];
        }
        int inc = sum;
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) {
            const int t = __shfl_up(inc, o);
            if (lane >= o) inc += t;
        }
        int run = inc - sum;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane * PER + j;
            if (e < ne) { off[e] = run; cnt[e] = c[j]; s_cur[e] = run; }
            run += c[j];
        }
        if (lane == 63) { off[ne] = inc; s_tot = inc; }
    }
    __syncthreads();
    const int run = s_tot;
    for (int i = run + tid; i < T; i += kScatThreads) sorted[i] = -1;

    for (int t0 = 0; t0 < T; t0 += kScatThreads) {
        for (int j = tid; j < kScatWaves * ne; j += kScatThreads) s_w[j / ne][j % ne] = 0;
        __syncthreads();
        const int i = t0 + tid;
        int e = -1;
        if (i < T) {
            e = ids[i] - base;
            if (e < 0 || e >= ne) e = -1;
        }
        /* Earlier lanes of this wave with the same expert: the lanes agreeing on every bit of e. */
        unsigned long long same = ~0ull;
#pragma unroll
        for (int b = 0; b < 10; ++b) {   /* e in -1 .. kScatMaxE - 1 */
            const unsigned long long m = __ballot((e >> b) & 1);
            same &= ((e >> b) & 1) ? m : ~m;
        }
        const int before = __popcll(same & ((1ull << lane) - 1ull));
        if (e >= 0) atomicAdd(&s_w[wv][e], 1);
        __syncthreads();
        /* Per expert, the waves' counts become exclusive prefixes, and the cursor advances. */
        for (int x = tid; x < ne; x += kScatThreads) {
            int acc = s_cur[x];
            for (int w = 0; w < kScatWaves; ++w) {
                const int c = s_w[w][x];
                s_w[w][x] = acc;
                acc += c;
            }
            s_cur[x] = acc;
        }
        __syncthreads();
        if (e >= 0) sorted[s_w[wv][e] + before] = i;
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kScatThreads)
moe_scatter_kernel(const int32_t* __restrict__ ids, int32_t* __restrict__ sorted,
                   int32_t* __restrict__ off, int32_t* __restrict__ cnt, int T, int ne, int base)
{
    scatter_body(ids, sorted, off, cnt, T, ne, base);
}

/* ------------------------------------------------------------------ moe_gather */

__global__ void moe_inv_kernel(const int32_t* __restrict__ sorted, int32_t* __restrict__ inv, int T)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= T) return;
    const int f = sorted[i];
    if (f >= 0 && f < T) inv[f] = i;
}

template <bool EW_F32>
__global__ void __launch_bounds__(256)
moe_gather_kernel(const uint16_t* __restrict__ ye, long long ye_ld, const void* __restrict__ ew,
                  const int32_t* __restrict__ inv, const uint16_t* __restrict__ sh,
                  long long sh_ld, const uint16_t* __restrict__ sg, long long sg_ld, int sig,
                  uint16_t* __restrict__ Y, long long y_ld, int n, int top_k)
{
    const int t = (int)blockIdx.y;
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n) return;
    float acc = 0.0f;
    for (int j = 0; j < top_k; ++j) {
        const int i = inv[(long long)t * top_k + j];
        if (i < 0) continue;
        const float w = EW_F32 ? ((const float*)ew)[(long long)t * top_k + j]
                               : bf(((const uint16_t*)ew)[(long long)t * top_k + j]);
        acc = fmaf(w, bf(ye[(long long)i * ye_ld + c]), acc);
    }
    uint16_t out = f32_to_bf16_rne(acc);
    if (sh) {
        const float v0 = bf(sg[(long long)t * sg_ld]);
        const float gate = sig ? 1.0f / (1.0f + expf(-v0)) : v0;
        const float s = bf(f32_to_bf16_rne(bf(sh[(long long)t * sh_ld + c]) * gate));
        out = f32_to_bf16_rne(s + bf(out));
    }
    Y[(long long)t * y_ld + c] = out;
}

#if defined(RAD_CDNA2)
constexpr int kTinyGatherTopK = 8;
// Each block scans sorted for one token. Bound both the number of scans
// and the work per block (at most three passes with 256 threads).
constexpr int kTinyGatherRows = 128;
constexpr int kTinyGatherSlots = 3 * 256;

template <bool EW_F32>
__global__ void __launch_bounds__(256)
cdna2_tiny_gather_kernel(const uint16_t* ye, int64_t ye_ld, const void* ew,
                         const int32_t* sorted, int slots, const uint16_t* sh,
                         int64_t sh_ld, const uint16_t* sg, int64_t sg_ld, bool sigmoid,
                         uint16_t* y, int64_t y_ld, int n, int top_k)
{
    __shared__ int32_t inv[kTinyGatherTopK];
    const int token = blockIdx.y;
    cdna2_moe_build_inv(sorted, slots, token, top_k, inv);
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) return;

    const void* ew_row = EW_F32 ? static_cast<const void*>(static_cast<const float*>(ew) + token * top_k)
                               : static_cast<const void*>(static_cast<const uint16_t*>(ew) + token * top_k);
    const auto* shared_row = sh ? sh + token * sh_ld : nullptr;
    const float gate = sh ? cdna2_moe_shared_gate(sg[token * sg_ld], sigmoid) : 0.0f;
    y[token * y_ld + col] = cdna2_moe_gather_column<EW_F32>(ye, ye_ld, ew_row, inv, top_k,
                                                            shared_row, gate, col);
}

__device__ __forceinline__ int moe_expert_at(int slot, const int32_t* offsets, int experts)
{
    int expert = 0, end = experts;
    while (end - expert > 1) {
        const int mid = (expert + end) / 2;
        if (offsets[mid] <= slot) expert = mid;
        else end = mid;
    }
    return expert;
}

__device__ __forceinline__ const uint16_t* moe_weight_at(const void* weights,
                                                          int64_t stride, int expert)
{
    return stride ? static_cast<const uint16_t*>(weights) + expert * stride
                  : static_cast<const uint16_t* const*>(weights)[expert];
}

/* Give each half wave one weight row in 16-byte vectors. Pointer table entries are on the
 * device, so the same kernel still handles a legacy unaligned entry safely. */
template <int Unroll = 1>
__device__ __forceinline__ float moe_halfwave_dot_bf16(const uint16_t* a, const uint16_t* w,
                                                        int k, int lane)
{
    const bool aligned = ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(w)) & 15) == 0;
    float acc[4]{};
#pragma unroll Unroll
    for (int j = lane * 8; j < k; j += 32 * 8) {
        uint4 av, wv;
        if (aligned) {
            av = *reinterpret_cast<const uint4*>(a + j);
            wv = *reinterpret_cast<const uint4*>(w + j);
        } else {
            __builtin_memcpy(&av, a + j, sizeof(av));
            __builtin_memcpy(&wv, w + j, sizeof(wv));
        }
        const uint32_t ab[4] = { av.x, av.y, av.z, av.w };
        const uint32_t wb[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = __fmaf_rn(__uint_as_float(ab[i] << 16), __uint_as_float(wb[i] << 16), acc[i]);
            acc[i] = __fmaf_rn(__uint_as_float(ab[i] & 0xffff0000u),
                               __uint_as_float(wb[i] & 0xffff0000u), acc[i]);
        }
    }
    return cdna_xor_sum<32>((acc[0] + acc[1]) + (acc[2] + acc[3]));
}

/* A lane group handles one output channel of one routed token. Decode usually sends only
 * one token to each expert, so columns expose the parallelism. */
template <int LANES>
__global__ void moe_gemv_bf16_kernel(const uint16_t* a, const void* weights,
                                     const int32_t* sorted, const int32_t* offsets,
                                     uint16_t* y, int n, int k, int experts,
                                     int top_k, bool sorted_input, int64_t a_rows,
                                     int64_t a_ld, int64_t w_step, int64_t w_ld, int64_t y_ld)
{
    const int slot = blockIdx.y;
    const int lane = threadIdx.x & (LANES - 1);
    const int col = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES;
    if (col >= n) return;

    float value = 0.0f;
    if (slot < offsets[experts]) {
        const int token = sorted[slot];
        const int64_t row = sorted_input ? slot : (token < 0 ? -1 : token / top_k);
        const auto* w = moe_weight_at(weights, w_step, moe_expert_at(slot, offsets, experts));
        if (w && row >= 0 && row < a_rows) {
            if constexpr (LANES == kWave)
                value = cdna2_wave_dot_bf16(a + row * a_ld, w + col * w_ld, k, lane);
            else
                value = moe_halfwave_dot_bf16(a + row * a_ld, w + col * w_ld, k, lane);
        }
    }
    if (lane == 0) y[(int64_t)slot * y_ld + col] = f32_to_bf16(value);
}

/* Each half wave reuses its 512-wide input and weight lookup across C adjacent
 * columns. The host checks for complete blocks and the sorted input already
 * has a row for every slot. Inactive slots must still overwrite stale output. */
template <int C>
__global__ void moe_gemv_down_bf16_kernel(const uint16_t* a, const void* weights,
                                         const int32_t* offsets, uint16_t* y, int experts,
                                         int64_t a_ld, int64_t w_step, int64_t w_ld, int64_t y_ld)
{
    const int slot = blockIdx.y;
    const int lane = threadIdx.x % 32;
    const int col = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * C;
    const uint16_t* w = nullptr;
    if (slot < offsets[experts])
        w = moe_weight_at(weights, w_step, moe_expert_at(slot, offsets, experts));
    uint16_t values[C]{};
    if (w) {
#pragma unroll
        for (int i = 0; i < C; ++i) {
            const float v = moe_halfwave_dot_bf16<2>(a + slot * a_ld, w + (col + i) * w_ld, 512, lane);
            values[i] = f32_to_bf16(v);
        }
    }
    if (lane == 0) __builtin_memcpy(y + slot * y_ld + col, values, sizeof(values));
}

/* One Wave64 produces a gate/up pair. Each half wave uses the unchanged
 * expert GEMV reduction, and the gate leader applies SwiGLU after both BF16
 * rounding points. The host checks K=2048 and top_k=8 before launch. */
__global__ void moe_gemv_silu_bf16_kernel(const uint16_t* a, const void* weights,
                                         const int32_t* sorted, const int32_t* offsets,
                                         uint16_t* y, int n, int experts, int64_t a_rows,
                                         int64_t a_ld, int64_t w_step, int64_t w_ld, int64_t y_ld)
{
    const int slot = blockIdx.y;
    const int lane = threadIdx.x % kWave;
    const int col = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave;
    if (col >= n) return;

    uint16_t value = 0;
    if (slot < offsets[experts]) {
        const int token = sorted[slot];
        const int64_t row = token < 0 ? -1 : token / 8;
        const auto* w = moe_weight_at(weights, w_step, moe_expert_at(slot, offsets, experts));
        if (w && row >= 0 && row < a_rows) {
            const int weight_col = col + (lane / 32) * n;
            const float dot = moe_halfwave_dot_bf16<4>(a + row * a_ld, w + weight_col * w_ld, 2048, lane % 32);
            const float partner = cdna_xor_lane<32>(dot);
            if (lane == 0) {
                const float gate = bf16_to_f32(f32_to_bf16(dot));
                const float up = bf16_to_f32(f32_to_bf16(partner));
                value = f32_to_bf16((gate / (1.0f + expf(-gate))) * up);
            }
        }
    }
    if (lane == 0) y[(int64_t)slot * y_ld + col] = value;
}

constexpr int kMoeTileCols = 64;

/* For each row, lane groups 0..3 load eight contiguous BF16s starting at
 * K offsets 0, 16, 8, 24. Exchange the inner four values with lane ^ 16
 * to reconstruct two native K=16 panels without permuting the dot product.
 * All lanes participate, including the zero inputs of a partial row tile. */
__device__ __forceinline__ void moe_load_pair(const uint16_t* src, int lane,
                                              cdna2_bf16x4& a, cdna2_bf16x4& b)
{
    const bool upper = (lane & 16) != 0;
    const int start = (upper ? 16 : 0) + ((lane & 32) ? 8 : 0);
    uint4 v{};
    if (src) __builtin_memcpy(&v, src + start, sizeof(v));
    const unsigned x = __shfl_xor(upper ? v.x : v.z, 16);
    const unsigned y = __shfl_xor(upper ? v.y : v.w, 16);
    a = __builtin_bit_cast(cdna2_bf16x4, make_uint2(upper ? x : v.x, upper ? y : v.y));
    b = __builtin_bit_cast(cdna2_bf16x4, make_uint2(upper ? v.z : x, upper ? v.w : y));
}

/* One Wave64 scans a batch of local experts. Their inclusive tile counts
 * locate this wave's work in the concatenated runs, skipping empty experts
 * even when several share the same offset. No host readback or scratch. */
template <int Rows>
__device__ __forceinline__ int moe_find_tile(const int32_t* offsets, unsigned experts, int slots,
                                             int index, int& tile, int& limit)
{
    const int lane = threadIdx.x & (kWave - 1);
    for (unsigned first = 0; first < experts; first += kWave) {
        const unsigned e = min(first + lane, experts);
        const int begin = min(max(offsets[e], 0), slots);
        const int end = min(max(offsets[min(e + 1, experts)], 0), slots);
        const int count = (unsigned(end - begin) + Rows - 1) / Rows;
        int scan = count;
#pragma unroll
        for (int delta = 1; delta < kWave; delta *= 2) {
            const int prev = __shfl_up(scan, delta);
            if (lane >= delta) scan += prev;
        }
        const auto mask = __ballot(scan > index);
        if (mask) {
            const int owner = __ffsll(mask) - 1;
            const int start = __shfl(begin, owner);
            const int prefix = __shfl(scan - count, owner);
            tile = start + (index - prefix) * Rows;
            limit = __shfl(end, owner);
            return first + owner;
        }
        index -= __shfl(scan, kWave - 1);
    }
    return -1;
}

/* A wave reuses every weight fragment across R row tiles and every input
 * fragment across C column tiles. Accumulate each output in increasing K
 * order, as in a single native 16x16 MFMA tile. */
template <int R, int F>
__device__ __forceinline__ void moe_project(const uint16_t* a, const uint16_t* w,
                                            const int32_t* sorted, uint16_t* y,
                                            unsigned tile, unsigned limit, unsigned col,
                                            int n, int k, int top_k, bool sorted_input,
                                            int64_t a_rows, int64_t a_ld, int64_t w_ld, int64_t y_ld)
{
    const int lane = threadIdx.x & (kWave - 1);
    constexpr int C = kMoeTileCols / 16;
    static_assert(F % 2 == 0);
    const int k0 = 4 * (lane >> 4);
    const uint16_t* ar[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const unsigned slot = tile + r * 16 + (lane & 15);
        const int token = slot < limit ? sorted[slot] : -1;
        const int64_t row = sorted_input ? int64_t(slot) : token / top_k;
        ar[r] = token >= 0 && row < a_rows ? a + row * a_ld : nullptr;
    }
    v4float acc[R][C]{};
    unsigned base = 0;
    // This test is uniform across all lanes participating in the shuffle.
    if (w && (col & ~15u) + kMoeTileCols <= unsigned(n)) {
        const auto* wr = w + col * w_ld;
        for (; base + 16 * F <= unsigned(k); base += 16 * F) {
            cdna2_bf16x4 af[R][F], wf[C][F];
#pragma unroll
            for (int c = 0; c < C; ++c) {
#pragma unroll
                for (int t = 0; t < F; t += 2)
                    moe_load_pair(wr + c * 16 * w_ld + base + 16 * t, lane, wf[c][t], wf[c][t + 1]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int t = 0; t < F; t += 2)
                    moe_load_pair(ar[r] ? ar[r] + base + 16 * t : nullptr, lane, af[r][t], af[r][t + 1]);
            }
#pragma unroll
            for (int t = 0; t < F; ++t) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int c = 0; c < C; ++c)
                        acc[r][c] = cdna2_mfma_bf16(af[r][t], wf[c][t], acc[r][c]);
                }
            }
        }
    }
    // Also cover partial N tiles and the K tail (a multiple of eight).
    for (; base < unsigned(k); base += 16) {
        const unsigned j = base + k0;
        cdna2_bf16x4 af[R]{}, wf[C]{};
        if (j < unsigned(k)) {
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (ar[r]) __builtin_memcpy(&af[r], ar[r] + j, sizeof(cdna2_bf16x4));
#pragma unroll
            for (int c = 0; c < C; ++c)
                if (w && col + 16 * c < unsigned(n))
                    __builtin_memcpy(&wf[c], w + (col + 16 * c) * w_ld + j, sizeof(cdna2_bf16x4));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int c = 0; c < C; ++c)
                acc[r][c] = cdna2_mfma_bf16(af[r], wf[c], acc[r][c]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned row = tile + r * 16 + k0 + i;
            if (row < limit) {
#pragma unroll
                for (int c = 0; c < C; ++c)
                    if (col + 16 * c < unsigned(n))
                        y[row * y_ld + col + 16 * c] = f32_to_bf16(acc[r][c][i]);
            }
        }
    }
}

template <int R, int F>
__global__ void moe_gemm_bf16_kernel(const uint16_t* a, const void* weights,
                                     const int32_t* sorted, const int32_t* offsets,
                                     uint16_t* y, int slots, int n, int k, int experts,
                                     int top_k, bool sorted_input, int64_t a_rows,
                                     int64_t a_ld, int64_t w_step, int64_t w_ld, int64_t y_ld)
{
    constexpr int rows = 16 * R, cols = kMoeTileCols;
    // The invalid suffix occupies the first tasks, disjoint from all live runs.
    const int live = min(max(offsets[experts], 0), slots);
    const int zeros = (unsigned(slots - live) + rows - 1) / rows;
    const int index = int(blockIdx.y) - zeros;
    if (index < 0) {
        const unsigned first = live + blockIdx.y * rows;
        for (int i = threadIdx.x; i < rows * cols; i += kWave) {
            const unsigned row = first + i / cols;
            const unsigned col = blockIdx.x * cols + i % cols;
            if (row < unsigned(slots) && col < unsigned(n)) y[row * y_ld + col] = 0;
        }
        return;
    }
    int tile, limit;
    const int expert = moe_find_tile<rows>(offsets, experts, slots, index, tile, limit);
    if (expert < 0) return;
    const auto* w = moe_weight_at(weights, w_step, expert);
    const unsigned col = blockIdx.x * cols + (threadIdx.x & 15);
    moe_project<R, F>(a, w, sorted, y, tile, limit, col, n, k, top_k, sorted_input,
                      a_rows, a_ld, w_ld, y_ld);
}
#endif

/* ------------------------------------------------------------------ qsa_score
 *
 * A tile is 32 query rows by 64 blocks, 256 threads: a thread takes 2 rows and 4 blocks (16
 * apart, so the K rows it reads sit in different LDS banks), all heads. Q's rows and the tile's
 * 64 block keys sit in LDS as bf16 pairs, rows padded by one word. When every live row of the tile
 * belongs to one sequence the block keys are staged once; otherwise each row reads its own
 * sequence's keys from memory (only tiles straddling a sequence boundary). */
constexpr int kQsRows = 32, kQsBlocks = 64, kQsMaxHN = 512;

__device__ __forceinline__ int seq_of(const int32_t* cu, int nseq, int m)
{
    int lo = 0, hi = nseq;                      /* cu[s] <= m < cu[s + 1] */
    if (m < cu[0] || m >= cu[nseq]) return -1;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (cu[mid] <= m) lo = mid; else hi = mid;
    }
    return lo;
}

#if defined(RAD_CDNA2)
/* Give a wave sixteen pages. Four adjacent lanes own the heads of one page.
 * Keep the serial FMA order within a head and the original head order for
 * stable top-k. Consecutive queries can reuse the key if they share a table. */
template<int Rows>
__device__ __forceinline__ void qsa_score_strip(
    const uint16_t* q, long long q_ld, const uint16_t* bk, long long bk_ld,
    const int32_t* bt, long long bt_ld, const int32_t* nc, float* out, long long out_ld,
    int nb, int m, float rn, int row, int s)
{
    const int b = blockIdx.x * 16 + threadIdx.x / 4;
    if (b >= min(nc[s], nb)) return;
    const int pg = bt[s * bt_ld + b];
    const int h = threadIdx.x % 4;
    float dot[Rows]{};
    if (pg >= 0) {
        const auto* key = bk + pg * bk_ld;
#pragma unroll
        for (int j = 0; j < 128; j += 8) {
            uint4 bv;
            __builtin_memcpy(&bv, key + j, sizeof(bv));
            const uint32_t k[] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                uint4 av;
                const auto* query = q + min(row + r, m - 1) * q_ld + h * 128;
                __builtin_memcpy(&av, query + j, sizeof(av));
                const uint32_t a[] = {av.x, av.y, av.z, av.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dot[r] = fmaf(__uint_as_float(a[i] << 16), __uint_as_float(k[i] << 16), dot[r]);
                    dot[r] = fmaf(__uint_as_float(a[i] & 0xffff0000u),
                                  __uint_as_float(k[i] & 0xffff0000u), dot[r]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float v = fmaxf(dot[r], 0.0f);
        const float score = (v + __shfl(v, 1, 4) + __shfl(v, 2, 4) + __shfl(v, 3, 4)) / rn;
        if (h == 0 && row + r < m)
            out[(row + r) * out_ld + b] = pg < 0 ? -INFINITY : score;
    }
}

template<int Rows>
__global__ void __launch_bounds__(64)
qsa_score_wave_kernel(const uint16_t* __restrict__ q, long long q_ld,
                      const uint16_t* __restrict__ bk, long long bk_ld,
                      const int32_t* __restrict__ bt, long long bt_ld,
                      const int32_t* __restrict__ cu, const int32_t* __restrict__ nc,
                      float* __restrict__ out, long long out_ld, int nb, int nseq, int m, float rn)
{
    const int row = blockIdx.y * Rows;
    if constexpr (Rows > 1) {
        const int s = seq_of(cu, nseq, row);
        if (s >= 0 && min(row + Rows, m) <= cu[s + 1]) {
            qsa_score_strip<Rows>(q, q_ld, bk, bk_ld, bt, bt_ld, nc, out, out_ld, nb, m, rn, row, s);
            return;
        }
    }
    // A tile can straddle sequences or include inactive rows.
#pragma unroll 1
    for (int r = row; r < min(row + Rows, m); ++r) {
        const int s = seq_of(cu, nseq, r);
        if (s >= 0) qsa_score_strip<1>(q, q_ld, bk, bk_ld, bt, bt_ld, nc, out, out_ld, nb, m, rn, r, s);
    }
}
#endif

__global__ void __launch_bounds__(256)
qsa_score_kernel(const uint16_t* __restrict__ q, long long q_ld, const uint16_t* __restrict__ bk,
                 long long bk_ld, const int32_t* __restrict__ bt, long long bt_ld,
                 const int32_t* __restrict__ cu, const int32_t* __restrict__ nc,
                 float* __restrict__ o, long long o_ld, int M, int nb, int nseq, int n, int heads,
                 float rn)
{
    __shared__ uint32_t sQ[kQsRows * (kQsMaxHN / 2 + 1)];
    __shared__ uint32_t sK[kQsBlocks * (64 + 1)];
    __shared__ int s_seq[kQsRows];
    __shared__ int s_uni;
    const int tid = (int)threadIdx.x;
    const int m0 = (int)blockIdx.y * kQsRows, b0 = (int)blockIdx.x * kQsBlocks;
    const int qw = heads * n / 2 + 1;           /* sQ row pitch, words */
    const int kw = n / 2 + 1;                   /* sK row pitch, words (n <= 128) */

    if (tid < kQsRows) s_seq[tid] = (m0 + tid < M) ? seq_of(cu, nseq, m0 + tid) : -1;
    __syncthreads();
    if (tid == 0) {
        int s = -1, uni = 1;
        for (int r = 0; r < kQsRows; ++r) {
            const int sr = s_seq[r];
            if (sr < 0) continue;
            if (s < 0) s = sr;
            else if (sr != s) uni = 0;
        }
        s_uni = uni ? s : -2;                   /* -1: no live row; -2: several sequences */
    }
    /* Q rows. */
    for (int j = tid; j < kQsRows * (heads * n / 2); j += 256) {
        const int r = j / (heads * n / 2), w = j % (heads * n / 2);
        uint32_t v = 0;
        if (m0 + r < M) v = *(const uint32_t*)(q + (long long)(m0 + r) * q_ld + 2 * w);
        sQ[r * qw + w] = v;
    }
    __syncthreads();
    const int uni = s_uni;
    if (uni == -1) return;
    if (uni >= 0) {
        const int nbs = min(nc[uni], nb);
        if (b0 >= nbs) return;
        for (int j = tid; j < kQsBlocks * (n / 2); j += 256) {
            const int bb = j / (n / 2), w = j % (n / 2);
            uint32_t v = 0;
            if (b0 + bb < nbs) {
                const int pg = bt[(long long)uni * bt_ld + b0 + bb];
                if (pg >= 0) v = *(const uint32_t*)(bk + (long long)pg * bk_ld + 2 * w);
            }
            sK[bb * kw + w] = v;
        }
        __syncthreads();
    }

    const int rg = tid >> 4, bg = tid & 15;
    float sum[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) sum[a][b] = 0.0f;
    if (uni >= 0) {
        for (int hh = 0; hh < heads; ++hh) {
            float d[2][4];
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) d[a][b] = 0.0f;
            for (int w = 0; w < n / 2; ++w) {
                float qa[2][2], ka[4][2];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const uint32_t v = sQ[(2 * rg + a) * qw + hh * (n / 2) + w];
                    qa[a][0] = __uint_as_float(v << 16);
                    qa[a][1] = __uint_as_float(v & 0xffff0000u);
                }
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t v = sK[(bg + 16 * b) * kw + w];
                    ka[b][0] = __uint_as_float(v << 16);
                    ka[b][1] = __uint_as_float(v & 0xffff0000u);
                }
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                    for (int b = 0; b < 4; ++b)
                        d[a][b] = fmaf(qa[a][1], ka[b][1], fmaf(qa[a][0], ka[b][0], d[a][b]));
            }
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) sum[a][b] += fmaxf(d[a][b], 0.0f);
        }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int r = 2 * rg + a, m = m0 + r;
        const int s = s_seq[r];
        if (s < 0) continue;
        const int nbs = min(nc[s], nb);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int blk = b0 + bg + 16 * b;
            if (blk >= nbs) continue;
            const int pg = bt[(long long)s * bt_ld + blk];
            float v;
            if (pg < 0) {
                v = -INFINITY;
            } else if (uni >= 0) {
                v = sum[a][b] / rn;
            } else {
                float acc = 0.0f;
                const uint16_t* kr = bk + (long long)pg * bk_ld;
                for (int hh = 0; hh < heads; ++hh) {
                    float dd = 0.0f;
                    for (int w = 0; w < n / 2; ++w) {
                        const uint32_t qv = sQ[r * qw + hh * (n / 2) + w];
                        const uint32_t kv = *(const uint32_t*)(kr + 2 * w);
                        dd = fmaf(__uint_as_float(qv << 16), __uint_as_float(kv << 16), dd);
                        dd = fmaf(__uint_as_float(qv & 0xffff0000u), __uint_as_float(kv & 0xffff0000u), dd);
                    }
                    acc += fmaxf(dd, 0.0f);
                }
                v = acc / rn;
            }
            o[(long long)m * o_ld + blk] = v;
        }
    }
}


/* ------------------------------------------------------------------ small-N bf16 GEMV
 *
 * y[m, n] = bf16(x[m, :] . w[n, :]) for the router (N = n_expert) and the shared expert's gate
 * (N = 1). A wave owns one n, lanes taking 8 columns at a time. */
constexpr int kGvRows = 64;

__device__ __forceinline__ void gemv_bf16_column(const uint16_t* x, long long ldx,
    const uint16_t* wr, uint16_t* y, long long ldy, int m0, int m1, int step, int K)
{
    const int lane = (int)threadIdx.x & 63;
    for (int m = m0; m < m1; m += step) {
        const uint16_t* xr = x + (long long)m * ldx;
        float acc = 0.0f;
        for (int k = lane * 8; k < K; k += 512) {
            const uint4 a = *(const uint4*)(xr + k), b = *(const uint4*)(wr + k);
            const uint32_t aw[4] = { a.x, a.y, a.z, a.w }, bw[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(__uint_as_float(aw[j] << 16), __uint_as_float(bw[j] << 16), acc);
                acc = fmaf(__uint_as_float(aw[j] & 0xffff0000u), __uint_as_float(bw[j] & 0xffff0000u), acc);
            }
        }
        acc = wave_sum(acc);
        if (lane == 0) y[(long long)m * ldy] = f32_to_bf16_rne(acc);
    }
}

__global__ void __launch_bounds__(256)
gemv_bf16_kernel(const uint16_t* __restrict__ x, long long ldx, const uint16_t* __restrict__ w,
                 long long ldw, uint16_t* __restrict__ y, long long ldy, int M, int N, int K)
{
    const int n = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 6);
    const int m0 = (int)blockIdx.y * kGvRows;
    if (n < N) gemv_bf16_column(x, ldx, w + (long long)n * ldw, y + n, ldy,
                               m0, min(M, m0 + kGvRows), 1, K);
}

#if defined(RAD_CDNA2)
/* Distribute rows over grid.y independently of the top-k/scatter tile. The optional
 * shared gate occupies column N and uses the same wave reduction as the router. */
__global__ void __launch_bounds__(256)
cdna2_router_shared_kernel(const uint16_t* x, int64_t ldx, const uint16_t* w, int64_t ldw,
                            uint16_t* y, int64_t ldy, const uint16_t* gate_w, uint16_t* gate,
                            int64_t gate_ld, int M, int N, int K)
{
    const int n = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 6);
    if (n < N)
        gemv_bf16_column(x, ldx, w + (int64_t)n * ldw, y + n, ldy, blockIdx.y, M, gridDim.y, K);
    else if (n == N && gate_w)
        gemv_bf16_column(x, ldx, gate_w, gate, gate_ld, blockIdx.y, M, gridDim.y, K);
}
#endif

int launch_gemv_bf16(const uint16_t* x, long long ldx, const uint16_t* w, long long ldw,
                     uint16_t* y, long long ldy, long long M, long long N, long long K,
                     hipStream_t s, const uint16_t* gate_w = nullptr, uint16_t* gate = nullptr,
                     long long gate_ld = 0)
{
    if (M <= 0 || N <= 0 || K <= 0 || K % 8 || ldx % 8 || ldw % 8 ||
        !cdna_aligned(x, 16) || !cdna_aligned(w, 16))
        return RAD_E_SHAPE;
#if defined(RAD_CDNA2)
    if (cdna2_variant_enabled(Cdna2Variant::Moe)) {
        const dim3 grid((unsigned)((N + (gate_w != nullptr) + 3) / 4),
                        (unsigned)(M < 65535 ? M : 65535));
        CDNA_KLAUNCH(cdna2_router_shared_kernel, grid, dim3(256), s, x, ldx, w, ldw, y, ldy,
                     gate_w, gate, gate_ld, (int)M, (int)N, (int)K);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
#endif
    const dim3 g((unsigned)((N + 3) / 4), (unsigned)((M + kGvRows - 1) / kGvRows));
    CDNA_KLAUNCH(gemv_bf16_kernel, g, dim3(256), s, x, ldx, w, ldw, y, ldy, (int)M, (int)N, (int)K);
    if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
    if (gate_w) {
        CDNA_KLAUNCH(gemv_bf16_kernel, dim3(1, g.y), dim3(256), s, x, ldx, gate_w, 0LL, gate,
                     gate_ld, (int)M, 1, (int)K);
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ router_topk
 *
 * One wave a row: softmax over the n_expert logits, the top_k in (value desc, id asc) order --
 * libref's topk_next -- their probabilities stored as bf16, then (norm) each stored weight times
 * 1 / (the sum of the unrounded probabilities), stored again. */
constexpr int kRtMaxE = 512;

/* The selection on u32 keys: the logits are bf16, so (order-preserving map of the bf16 bits, -0 as
 * +0) << 16 | (0xffff - id) orders exactly as (value desc, id asc); 0 marks a taken lane, a NaN or
 * a pad. A round is then a u32 max (in-row DPP and swizzle, four readlanes, a scalar max) and the
 * winner known to every lane as a scalar: ~25 instructions, where the (float, id) butterfly with
 * its branches was ~300 and 1.5 us a round on the single wave a decode row has. */
__device__ __forceinline__ uint32_t rt_key(uint16_t b, int e)
{
    if ((b & 0x7fffu) > 0x7f80u) return 0u;                 /* NaN */
    if (b == 0x8000u) b = 0;                                /* -0 ties +0 */
    const uint32_t o = (b & 0x8000u) ? (uint32_t)(~b & 0xffffu) : (uint32_t)(b | 0x8000u);
    return (o << 16) | (uint32_t)(0xffff - e);
}

template <int PER>
__device__ __forceinline__ int rt_row(const uint16_t* __restrict__ lg, long long ldl,
                                       int32_t* __restrict__ ids, uint16_t* __restrict__ w, int m,
                                       int ne, int k, int norm, int lane)
{
    float v[PER];
    uint32_t key[PER];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = j * 64 + lane;
        const uint16_t b = lg[(long long)m * ldl + (e < ne ? e : ne - 1)];
        v[j] = e < ne ? bf(b) : -INFINITY;
        key[j] = e < ne ? rt_key(b, e) : 0u;
        mx = fmaxf(mx, v[j]);
    }
    mx = wave_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j)
        if (j * 64 + lane < ne) sum += expf(v[j] - mx);
    sum = wave_sum(sum);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    float wsum = 0.0f;
    int kept = 0, my_id = 0;
    float my_p = 0.0f;
    for (int r = 0; r < k && r < 32; ++r) {
        uint32_t b = key[0];
#pragma unroll
        for (int j = 1; j < PER; ++j) b = max(b, key[j]);
        b = max(b, cdna_xor_lane_u32<1>(b));
        b = max(b, cdna_xor_lane_u32<2>(b));
        b = max(b, cdna_xor_lane_u32<4>(b));
        b = max(b, cdna_xor_lane_u32<8>(b));
        const uint32_t best = max(max((uint32_t)__builtin_amdgcn_readlane((int)b, 0),
                                      (uint32_t)__builtin_amdgcn_readlane((int)b, 16)),
                                  max((uint32_t)__builtin_amdgcn_readlane((int)b, 32),
                                      (uint32_t)__builtin_amdgcn_readlane((int)b, 48)));
        if (best == 0u) break;
        const int bi = 0xffff - (int)(best & 0xffffu);
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (key[j] == best) key[j] = 0u;
        const uint16_t o = (uint16_t)(best >> 16);
        const uint16_t bb = (o & 0x8000u) ? (uint16_t)(o & 0x7fffu) : (uint16_t)(~o & 0xffffu);
        const float p = expf(bf(bb) - mx) * inv;
        wsum += p;
        if (lane == r) { my_id = bi; my_p = p; }
        ++kept;
    }
    if (lane < kept) {
        ids[(long long)m * k + lane] = my_id;
        w[(long long)m * k + lane] = f32_to_bf16_rne(my_p);
        if (norm && wsum > 0.0f)
            w[(long long)m * k + lane] = f32_to_bf16_rne(bf(f32_to_bf16_rne(my_p)) * (1.0f / wsum));
    }
#if defined(RAD_CDNA2)
    // NaN logits can leave too few winners. Split scatter must not read a
    // previous replay's id as a second occurrence of an expert in this token.
    if (lane >= kept && lane < k) {
        ids[(long long)m * k + lane] = -1;
        w[(long long)m * k + lane] = 0;
    }
#endif
    return lane < kept ? my_id : -1;
}

template <int PER>
__global__ void __launch_bounds__(256)
router_topk_kernel(const uint16_t* __restrict__ lg, long long ldl, int32_t* __restrict__ ids,
                   uint16_t* __restrict__ w, int M, int ne, int k, int norm)
{
    const int m = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 6);
    if (m < M) rt_row<PER>(lg, ldl, ids, w, m, ne, k, norm, (int)threadIdx.x & 63);
}

/* Decode and verify (M <= 16 rows): the selection, a wave a row, and the sort in one block, the
 * sort reading the ids the selection stored (as moe_scatter_kernel would, one launch later). */
template <int PER>
__global__ void __launch_bounds__(kScatThreads)
router_topk_scatter_kernel(const uint16_t* __restrict__ lg, long long ldl, int32_t* __restrict__ ids,
                           uint16_t* __restrict__ w, int M, int ne, int k, int norm,
                           int32_t* __restrict__ sorted, int32_t* __restrict__ off,
                           int32_t* __restrict__ cnt, int nl, int base)
{
    const int m = (int)threadIdx.x >> 6;
    if (m < M) rt_row<PER>(lg, ldl, ids, w, m, ne, k, norm, (int)threadIdx.x & 63);
    __syncthreads();
    scatter_body(ids, sorted, off, cnt, M * k, nl, base);
}

#if defined(RAD_CDNA2)
constexpr int kRouterDecodeTopK = 8;
constexpr int kRouterDecodeLocal = 2 * kWave;

/* rt_row selects an expert at most once per token. Its earlier token bits
 * therefore count exactly the earlier slots for that expert. The fused
 * case has one wave per token, with the winning lanes carrying the ids.
 * Split scatter has one thread per slot and packs 32 tokens per word. */
template <bool Fused>
__global__ void __launch_bounds__(kScatThreads)
router_scatter128_kernel(const uint16_t* lg, long long ldl, int32_t* ids, uint16_t* w,
                         int M, int ne, int norm, int32_t* sorted, int32_t* off, int32_t* cnt, int base)
{
    constexpr int words = Fused ? 1 : 4;
    __shared__ unsigned mask[words][128];
    __shared__ int first[129];
    const int i = threadIdx.x, lane = i & 63, token = Fused ? i / 64 : i / 8;
    for (int j = i; j < words * 128; j += blockDim.x) mask[j / 128][j % 128] = 0;
    const int id = Fused ? rt_row<4>(lg, ldl, ids, w, token, ne, 8, norm, lane)
                         : (i < M * 8 ? ids[i] : -1);
    const unsigned e = (unsigned)id - (unsigned)base, bit = 1u << (token & 31);
    const int word = Fused ? 0 : token / 32;
    __syncthreads();
    if (e < 128) atomicOr(&mask[word][e], bit);
    __syncthreads();
    if (i < 64) {
        int lo = 0, hi = 0;
#pragma unroll
        for (int j = 0; j < words; ++j) {
            lo += __popc(mask[j][2 * i]);
            hi += __popc(mask[j][2 * i + 1]);
        }
        int end = lo + hi;
#pragma unroll
        for (int d = 1; d < 64; d *= 2) {
            const int prev = __shfl_up(end, d);
            if (i >= d) end += prev;
        }
        cnt[2 * i] = lo;
        cnt[2 * i + 1] = hi;
        off[2 * i] = first[2 * i] = end - hi - lo;
        off[2 * i + 1] = first[2 * i + 1] = end - hi;
        if (i == 63) off[128] = first[128] = end;
    }
    __syncthreads();
    if (i >= first[128] && i < M * 8) sorted[i] = -1;
    if (e < 128) {
        int pos = first[e] + __popc(mask[word][e] & (bit - 1));
#pragma unroll
        for (int j = 0; j < words - 1; ++j)
            if (j < word) pos += __popc(mask[j][e]);
        sorted[pos] = Fused ? token * 8 + lane : i;
    }
}

/* One wave selects the token's routes, then builds its stable local scatter by counting at
 * most eight ids. The original slot order breaks ties between slots of the same expert. */
__global__ void __launch_bounds__(kWave)
router_topk_scatter_m1_kernel(const uint16_t* lg, long long ldl, int32_t* ids,
                              uint16_t* w, int ne, int k, int norm,
                              int32_t* sorted, int32_t* off, int32_t* cnt, int nl, int base)
{
    const int lane = (int)threadIdx.x;
    rt_row<4>(lg, ldl, ids, w, 0, ne, k, norm, lane);
    __syncthreads();

    const uint32_t id = lane < k ? (uint32_t)ids[lane] - (uint32_t)base : UINT32_MAX;
    const int local = id < (uint32_t)nl ? (int)id : -1;
    const int live = __popcll(__ballot(local >= 0));
    int off_lo = 0, off_hi = 0, cnt_lo = 0, cnt_hi = 0, pos = 0;
#pragma unroll
    for (int j = 0; j < kRouterDecodeTopK; ++j) {
        const int other = __builtin_amdgcn_readlane(local, j);
        if (other >= 0) {
            off_lo += other < lane;
            off_hi += other < lane + kWave;
            cnt_lo += other == lane;
            cnt_hi += other == lane + kWave;
            pos += other < local || (other == local && j < lane);
        }
    }

    if (lane < nl) { off[lane] = off_lo; cnt[lane] = cnt_lo; }
    if (lane + kWave < nl) { off[lane + kWave] = off_hi; cnt[lane + kWave] = cnt_hi; }
    if (lane == 0) off[nl] = live;
    if (local >= 0) sorted[pos] = lane;
    if (lane >= live && lane < k) sorted[lane] = -1;
}
#endif

}  // namespace

/* ================================================================== launchers */

extern "C" int cdna_rad_hc_enter(const RadArgs* a, RadStream s)
{
    const RadTensor* x = cdna_opt(a, 0);
    const RadTensor* h = cdna_opt(a, 1);
    if (!x || !h || !x->data || !h->data) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || h->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    long long rows, n, hc, hrow, xrow;
    const int rc = hc_shape(a, h, x, &rows, &n, &hc, &hrow, &xrow);
    if (rc != RAD_OK) return rc;
    CDNA_KLAUNCH(hc_enter_kernel, dim3((unsigned)((n + 255) / 256), (unsigned)rows), dim3(256),
                 (hipStream_t)s, (const uint16_t*)x->data, (uint16_t*)h->data, (int)n, (int)hc,
                 xrow, hrow);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_hc_write(const RadArgs* a, RadStream s)
{
    const RadTensor* y   = cdna_opt(a, 0);
    const RadTensor* inj = cdna_opt(a, 1);
    const RadTensor* h   = cdna_opt(a, 2);
    if (!y || !inj || !h || !y->data || !inj->data || !h->data) return CDNA_NO(RAD_E_INVAL);
    if (y->dtype != RAD_BF16 || inj->dtype != RAD_BF16 || h->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    long long rows, n, hc, hrow, yrow;
    const int rc = hc_shape(a, h, y, &rows, &n, &hc, &hrow, &yrow);
    if (rc != RAD_OK) return rc;
    long long irows = 0;
    const long long irow = cdna_rows_pitch(inj, hc, &irows);
    if (irow < hc || irows < rows) return CDNA_NO(RAD_E_STRIDE);
    CDNA_KLAUNCH(hc_write_kernel, dim3((unsigned)((n + 255) / 256), (unsigned)rows), dim3(256),
                 (hipStream_t)s, (const uint16_t*)y->data, (const uint16_t*)inj->data,
                 (uint16_t*)h->data, (int)n, (int)hc, yrow, irow, hrow);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_moe_scatter(const RadArgs* a, RadStream s)
{
    const RadTensor* ids    = cdna_opt(a, 0);
    const RadTensor* sorted = cdna_opt(a, 1);
    const RadTensor* off    = cdna_opt(a, 2);
    const RadTensor* cnt    = cdna_opt(a, 3);
    if (!ids || !sorted || !off || !cnt) return CDNA_NO(RAD_E_INVAL);
    if (ids->dtype != RAD_I32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_contig(ids) || !cdna_contig(sorted) || !cdna_contig(off) || !cdna_contig(cnt))
        return CDNA_NO(RAD_E_STRIDE);
    const char* prot = cdna_gets(a, "protect");
    if (prot && prot[0]) return CDNA_NO(RAD_E_UNSUPPORTED);
    const long long ne = cdna_geti_or(a, "n_expert", 0);
    const long long k  = cdna_geti_or(a, "top_k", 1);
    const long long base = cdna_geti_or(a, "expert_base", 0);
    if (ne <= 0 || ne > kScatMaxE || k <= 0 || base < 0) return CDNA_NO(RAD_E_SHAPE);
    const long long T = cdna_numel(ids) / k * k;
    if (T <= 0 || T > (1LL << 30) || cdna_numel(sorted) < T || cdna_numel(off) < ne + 1 ||
        cdna_numel(cnt) < ne)
        return CDNA_NO(RAD_E_SHAPE);
    CDNA_KLAUNCH(moe_scatter_kernel, dim3(1), dim3(kScatThreads), (hipStream_t)s,
                 (const int32_t*)ids->data, (int32_t*)sorted->data, (int32_t*)off->data,
                 (int32_t*)cnt->data, (int)T, (int)ne, (int)base);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int64_t cdna_rad_moe_gather_scratch(const RadArgs* a)
{
    const long long M = cdna_geti_or(a, "M", 0);
    const long long k = cdna_geti_or(a, "top_k", 1);
    return (M > 0 && k > 0) ? (int64_t)(M * k * 4 + 256) : 0;
}

extern "C" int cdna_rad_moe_gather(const RadArgs* a, RadStream s)
{
    const RadTensor* ye     = cdna_opt(a, 0);
    const RadTensor* ew     = cdna_opt(a, 1);
    const RadTensor* sorted = cdna_opt(a, 2);
    const RadTensor* sh     = cdna_opt(a, 3);
    const RadTensor* sg     = cdna_opt(a, 4);
    const RadTensor* Y      = cdna_opt(a, 5);
    if (sh && !sh->data) sh = nullptr;
    if (sg && !sg->data) sg = nullptr;
    if (!ye || !ew || !sorted || !Y || !ye->data || !ew->data || !sorted->data || !Y->data)
        return CDNA_NO(RAD_E_INVAL);
    if ((sh != nullptr) != (sg != nullptr)) return CDNA_NO(RAD_E_INVAL);
    if (ye->dtype != RAD_BF16 || Y->dtype != RAD_BF16 || sorted->dtype != RAD_I32 ||
        (ew->dtype != RAD_BF16 && ew->dtype != RAD_F32))
        return CDNA_NO(RAD_E_DTYPE);
    if (sh && (sh->dtype != RAD_BF16 || sg->dtype != RAD_BF16)) return CDNA_NO(RAD_E_DTYPE);
    const char* act = cdna_gets(a, "act");
    const bool sig = act && std::strcmp(act, "sigmoid") == 0;
    if (sh && act && !sig && std::strcmp(act, "none") != 0) return CDNA_NO(RAD_E_INVAL);
    const long long n = cdna_geti_or(a, "n", 0);
    const long long k = cdna_geti_or(a, "top_k", 1);
    if (n <= 0 || k <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, yer = 0;
    const long long y_ld = cdna_rows_pitch(Y, n, &M);
    const long long ye_ld = cdna_rows_pitch(ye, n, &yer);
    if (y_ld < n || ye_ld < n || M <= 0 || M > 65535) return CDNA_NO(RAD_E_STRIDE);
    const long long T = M * k;
    if (cdna_numel(sorted) < T || cdna_numel(ew) < T || yer < T || !cdna_contig(sorted) ||
        !cdna_contig(ew))
        return CDNA_NO(RAD_E_SHAPE);
    long long sh_ld = 0, sg_ld = 0;
    if (sh) {
        long long r1 = 0, r2 = 0;
        sh_ld = cdna_rows_pitch(sh, n, &r1);
        sg_ld = cdna_rows_pitch(sg, 1, &r2);
        if (sh_ld < n || sg_ld < 1 || r1 < M || r2 < M) return CDNA_NO(RAD_E_STRIDE);
    }
    hipStream_t st = (hipStream_t)s;
    const dim3 g((unsigned)((n + 255) / 256), (unsigned)M);
#if defined(RAD_CDNA2)
    if (M <= kTinyGatherRows && T <= kTinyGatherSlots && k <= kTinyGatherTopK &&
        cdna2_variant_enabled(Cdna2Variant::Moe)) {
        const auto launch = ew->dtype == RAD_F32 ? cdna2_tiny_gather_kernel<true>
                                                 : cdna2_tiny_gather_kernel<false>;
        CDNA_KLAUNCH(launch, g, dim3(256), st, static_cast<const uint16_t*>(ye->data), ye_ld,
                     ew->data, static_cast<const int32_t*>(sorted->data), (int)T,
                     sh ? static_cast<const uint16_t*>(sh->data) : nullptr, sh_ld,
                     sg ? static_cast<const uint16_t*>(sg->data) : nullptr, sg_ld, sig,
                     static_cast<uint16_t*>(Y->data), y_ld, (int)n, (int)k);
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
#endif
    if (!a->scratch || a->scratch_bytes < T * 4) return CDNA_NO(RAD_E_SCRATCH);
    int32_t* inv = (int32_t*)a->scratch;
    if (hipMemsetAsync(inv, 0xff, (size_t)T * 4, st) != hipSuccess) return CDNA_NO(RAD_E_DEVICE);
    CDNA_KLAUNCH(moe_inv_kernel, dim3((unsigned)((T + 255) / 256)), dim3(256), st,
                 (const int32_t*)sorted->data, inv, (int)T);
    if (ew->dtype == RAD_F32)
        CDNA_KLAUNCH(moe_gather_kernel<true>, g, dim3(256), st, (const uint16_t*)ye->data, ye_ld,
                     ew->data, inv, sh ? (const uint16_t*)sh->data : nullptr, sh_ld,
                     sg ? (const uint16_t*)sg->data : nullptr, sg_ld, sig ? 1 : 0,
                     (uint16_t*)Y->data, y_ld, (int)n, (int)k);
    else
        CDNA_KLAUNCH(moe_gather_kernel<false>, g, dim3(256), st, (const uint16_t*)ye->data, ye_ld,
                     ew->data, inv, sh ? (const uint16_t*)sh->data : nullptr, sh_ld,
                     sg ? (const uint16_t*)sg->data : nullptr, sg_ld, sig ? 1 : 0,
                     (uint16_t*)Y->data, y_ld, (int)n, (int)k);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

#if defined(RAD_CDNA2)
template <bool Silu>
static int cdna_moe_gemm_bf16(const RadArgs* a, RadStream s)
{
    const RadTensor* x = cdna_opt(a, 0);
    const RadTensor* w = cdna_opt(a, 1);
    const RadTensor* sorted = cdna_opt(a, 2);
    const RadTensor* offsets = cdna_opt(a, 3);
    const RadTensor* y = cdna_opt(a, 4);
    if (!x || !w || !sorted || !offsets || !y) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || offsets->dtype != RAD_I32) return CDNA_NO(RAD_E_DTYPE);

    const auto n = cdna_geti_or(a, "N", 0);
    const auto k = cdna_geti_or(a, "K", 0);
    const auto experts = cdna_geti_or(a, "n_expert", 0);
    const auto top_k = cdna_geti_or(a, "top_k", 0);
    const char* order = cdna_gets(a, "a_order");
    const bool sorted_input = order && std::strcmp(order, "sorted") == 0;
    if (order && !sorted_input && std::strcmp(order, "token") != 0)
        return CDNA_NO(RAD_E_UNSUPPORTED);
    if constexpr (Silu) {
        if (!order || sorted_input || n != 1024 || k != 2048 || top_k != 8 ||
            (experts != 64 && experts != 128))
            return CDNA_NO(RAD_E_UNSUPPORTED);
    }
    if (n <= 0 || k <= 0 || k % 8 || experts <= 0 || top_k <= 0 ||
        w->rank != 3 || w->shape[0] < experts || w->shape[1] < n || w->shape[2] < k)
        return CDNA_NO(RAD_E_SHAPE);
    if (w->stride[2] != 1 || w->stride[1] < k || w->stride[0] < 0 ||
        !cdna_contig(sorted) || !cdna_contig(offsets)) return CDNA_NO(RAD_E_STRIDE);

    long long rows = 0, slots = 0;
    const auto a_ld = cdna_rows_pitch(x, k, &rows);
    const auto y_width = Silu ? n / 2 : n;
    const auto y_ld = cdna_rows_pitch(y, y_width, &slots);
    if (a_ld < k || y_ld < y_width) return CDNA_NO(RAD_E_STRIDE);
    if (slots <= 0 || slots > INT32_MAX || n > INT32_MAX || k > INT32_MAX ||
        experts > INT32_MAX || top_k > INT32_MAX ||
        rows < (sorted_input ? slots : (slots + top_k - 1) / top_k) ||
        cdna_numel(sorted) < slots || cdna_numel(offsets) < experts + 1)
        return CDNA_NO(RAD_E_SHAPE);

    auto* src = static_cast<const uint16_t*>(x->data);
    auto* dst = static_cast<uint16_t*>(y->data);
    auto* indices = static_cast<const int32_t*>(sorted->data);
    auto* ranges = static_cast<const int32_t*>(offsets->data);
    if constexpr (Silu) {
        if (slots % top_k != 0 || slots > rad::cdna2::kMoeMaxGridY) return CDNA_NO(RAD_E_SHAPE);
        CDNA_KLAUNCH(moe_gemv_silu_bf16_kernel, dim3((y_width + 3) / 4, slots), dim3(4 * kWave),
                     (hipStream_t)s, src, w->data, indices, ranges, dst, (int)y_width, (int)experts,
                     rows, a_ld, w->stride[0], w->stride[1], y_ld);
    } else {
        const bool half_wave = cdna2_variant_enabled(Cdna2Variant::Moe);
        static const int max_rows = rad::cdna2::moe_gemv_rows(half_wave);
        const int cols_per_block = half_wave ? 8 : 4;
        const unsigned gemv_blocks = (n + cols_per_block - 1) / cols_per_block;
        if (slots <= top_k * max_rows && slots <= rad::cdna2::kMoeMaxGridY &&
            (uint64_t)gemv_blocks * slots <= UINT32_MAX / (4 * kWave)) {
            const dim3 grid(gemv_blocks, (unsigned)slots);
            constexpr int columns = 4;
            // Packing four columns costs parallelism on narrow down projections.
            // On MI250, 384 packed blocks were near parity, 448 were faster.
            if (half_wave && sorted_input && k == 512 && n % (columns * cols_per_block) == 0 &&
                (gemv_blocks / columns) * slots >= 448) {
                CDNA_KLAUNCH(moe_gemv_down_bf16_kernel<columns>, dim3(gemv_blocks / columns, slots),
                             dim3(4 * kWave), (hipStream_t)s, src, w->data, ranges, dst, (int)experts,
                             a_ld, w->stride[0], w->stride[1], y_ld);
            } else if (half_wave)
                CDNA_KLAUNCH(moe_gemv_bf16_kernel<32>, grid, dim3(4 * kWave), (hipStream_t)s,
                             src, w->data, indices, ranges, dst, (int)n, (int)k, (int)experts, (int)top_k,
                             sorted_input, rows, a_ld, w->stride[0], w->stride[1], y_ld);
            else
                CDNA_KLAUNCH(moe_gemv_bf16_kernel<kWave>, grid, dim3(4 * kWave), (hipStream_t)s,
                             src, w->data, indices, ranges, dst, (int)n, (int)k, (int)experts, (int)top_k,
                             sorted_input, rows, a_ld, w->stride[0], w->stride[1], y_ld);
        } else {
            // The slot budget is known when capturing the graph. For sparse
            // routes, favor the native row tile and prefetch more K panels.
            // Larger runs benefit from sharing each weight across three tiles.
            const auto launch = [&](auto tiles) {
                constexpr int R = decltype(tiles)::value;
                constexpr int F = R == 1 ? 4 : 2;
                constexpr int tile_rows = R * 16;
                // Rounding each expert and the invalid suffix separately adds at most
                // one tile per expert over rounding the full slot array once.
                const int64_t bound = (slots + tile_rows - 1) / tile_rows + experts;
                const dim3 grid((n + kMoeTileCols - 1) / kMoeTileCols, slots < bound ? slots : bound);
                CDNA_KLAUNCH(CDNA_KNAME(moe_gemm_bf16_kernel<R, F>), grid, dim3(kWave), (hipStream_t)s,
                             src, w->data, indices, ranges, dst, (int)slots, (int)n, (int)k, (int)experts,
                             (int)top_k, sorted_input, rows, a_ld, w->stride[0], w->stride[1], y_ld);
            };
            if (slots <= 16 * experts) launch(std::integral_constant<int, 1>{});
            else launch(std::integral_constant<int, 3>{});
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_moe_gemm_bf16(const RadArgs* a, RadStream s)
{
    return cdna_moe_gemm_bf16<false>(a, s);
}

extern "C" int cdna_rad_moe_gemm_silu_bf16(const RadArgs* a, RadStream s)
{
    return cdna_moe_gemm_bf16<true>(a, s);
}
#endif

extern "C" int cdna_rad_qsa_score(const RadArgs* a, RadStream s)
{
    const RadTensor* q  = cdna_opt(a, 0);
    const RadTensor* bk = cdna_opt(a, 1);
    const RadTensor* bt = cdna_opt(a, 2);
    const RadTensor* cu = cdna_opt(a, 3);
    const RadTensor* nc = cdna_opt(a, 4);
    const RadTensor* o  = cdna_opt(a, 5);
    if (!q || !bk || !bt || !cu || !nc || !o) return CDNA_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || bk->dtype != RAD_BF16 || bt->dtype != RAD_I32 ||
        cu->dtype != RAD_I32 || nc->dtype != RAD_I32 || o->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (bk->rank < 2 || bt->rank != 2 || o->rank != 2 || cu->rank != 1 || cu->shape[0] < 2)
        return CDNA_NO(RAD_E_SHAPE);
    const long long n = cdna_geti_or(a, "n", 0), heads = cdna_geti_or(a, "heads", 0);
    if (n <= 0 || heads <= 0 || n % 2 || n > 128 || heads * n > kQsMaxHN) return CDNA_NO(RAD_E_SHAPE);
    const long long M = o->shape[0];
    const long long nb = bt->shape[1] < o->shape[1] ? bt->shape[1] : o->shape[1];
    const long long nseq = cu->shape[0] - 1;
    if (M < 1 || nb < 1 || M > 65535 * (long long)kQsRows) return CDNA_NO(RAD_E_SHAPE);
    if (bt->shape[0] < nseq || cdna_numel(nc) < nseq) return CDNA_NO(RAD_E_SHAPE);
    if (bk->shape[0] < 1 || cdna_numel(bk) / bk->shape[0] != n) return CDNA_NO(RAD_E_SHAPE);
    if (bt->stride[1] != 1 || o->stride[1] != 1 || bk->stride[bk->rank - 1] != 1)
        return CDNA_NO(RAD_E_STRIDE);
    long long qrows = 0;
    const long long q_ld = cdna_rows_pitch(q, heads * n, &qrows);
    if (q_ld < heads * n || qrows < M || q_ld % 2 || bk->stride[0] % 2) return CDNA_NO(RAD_E_STRIDE);
    if (!cdna_aligned(q->data, 4) || !cdna_aligned(bk->data, 4)) return CDNA_NO(RAD_E_ALIGN);
#if defined(RAD_CDNA2)
    // With at least a full 32-row tile per sequence, the staged path can
    // reuse all 64 keys across many rows. Up to two tiles it underfills gfx90a.
    const bool use_staged = M > 2 * kQsRows && M >= kQsRows * nseq;
    if (heads == 4 && n == 128 && M <= 65535 && !use_staged) {
        const auto issue = [&](auto rows) {
            constexpr int height = decltype(rows)::value;
            const dim3 grid((unsigned)((nb + 15) / 16), (unsigned)((M + height - 1) / height));
            CDNA_KLAUNCH(qsa_score_wave_kernel<height>, grid, dim3(64), (hipStream_t)s,
                         (const uint16_t*)q->data, q_ld, (const uint16_t*)bk->data,
                         (long long)bk->stride[0], (const int32_t*)bt->data, (long long)bt->stride[0],
                         (const int32_t*)cu->data, (const int32_t*)nc->data, (float*)o->data,
                         (long long)o->stride[0], (int)nb, (int)nseq, (int)M, sqrtf((float)n));
        };
        if (M >= 4 * nseq) issue(std::integral_constant<int, 4>{});
        else issue(std::integral_constant<int, 1>{});
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
#endif
    const dim3 g((unsigned)((nb + kQsBlocks - 1) / kQsBlocks), (unsigned)((M + kQsRows - 1) / kQsRows));
    CDNA_KLAUNCH(qsa_score_kernel, g, dim3(256), (hipStream_t)s, (const uint16_t*)q->data, q_ld,
                 (const uint16_t*)bk->data, (long long)bk->stride[0], (const int32_t*)bt->data,
                 (long long)bt->stride[0], (const int32_t*)cu->data, (const int32_t*)nc->data,
                 (float*)o->data, (long long)o->stride[0], (int)M, (int)nb, (int)nseq, (int)n,
                 (int)heads, sqrtf((float)n));
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* gemm_nt at small N over bf16: the shared expert's one-column gate at prefill sizes. */
extern "C" int cdna_rad_gemm_nt_bf16_smalln(const RadArgs* a, RadStream s)
{
    const RadTensor* x = cdna_opt(a, 0);
    const RadTensor* w = cdna_opt(a, 1);
    const RadTensor* y = cdna_opt(a, 2);
    if (!x || !w || !y || !x->data || !w->data || !y->data) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    const long long N = cdna_geti_or(a, "N", 0), K = cdna_geti_or(a, "K", 0);
    if (N <= 0 || K <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, xr = 0, wr = 0;
    const long long ldy = cdna_rows_pitch(y, N, &M);
    const long long ldx = cdna_rows_pitch(x, K, &xr);
    const long long ldw = cdna_rows_pitch(w, K, &wr);
    if (ldy < N || ldx < K || ldw < K || xr < M || wr < N || M <= 0) return CDNA_NO(RAD_E_STRIDE);
    const int rc = launch_gemv_bf16((const uint16_t*)x->data, ldx, (const uint16_t*)w->data, ldw,
                                    (uint16_t*)y->data, ldy, M, N, K, (hipStream_t)s);
    return rc == RAD_OK ? RAD_OK : CDNA_NO(rc);
}

/* The router GEMM, the shared gate beside it, the selection and the sort: the launches libref's
 * reference is, in order. */
extern "C" int cdna_rad_router_gemm_topk_scatter(const RadArgs* a, RadStream s)
{
    if (!a || !a->t || a->n_t < 9) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* x      = cdna_opt(a, 0);
    const RadTensor* b      = cdna_opt(a, 1);
    const RadTensor* gb     = cdna_opt(a, 2);
    const RadTensor* lg     = cdna_opt(a, 3);
    const RadTensor* ids    = cdna_opt(a, 4);
    const RadTensor* ew     = cdna_opt(a, 5);
    const RadTensor* sorted = cdna_opt(a, 6);
    const RadTensor* off    = cdna_opt(a, 7);
    const RadTensor* cnt    = cdna_opt(a, 8);
    const RadTensor* gate   = a->n_t > 9 ? cdna_opt(a, 9) : nullptr;
    if (gb && !gb->data) gb = nullptr;
    if (gate && !gate->data) gate = nullptr;
    if (!x || !b || !lg || !ids || !ew || !sorted || !off || !cnt) return CDNA_NO(RAD_E_INVAL);
    if ((gb != nullptr) != (gate != nullptr)) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || b->dtype != RAD_BF16 || lg->dtype != RAD_BF16 ||
        ew->dtype != RAD_BF16 || ids->dtype != RAD_I32 || sorted->dtype != RAD_I32 ||
        off->dtype != RAD_I32 || cnt->dtype != RAD_I32 ||
        (gb && (gb->dtype != RAD_BF16 || gate->dtype != RAD_BF16)))
        return CDNA_NO(RAD_E_DTYPE);
    const char* prot = cdna_gets(a, "protect");
    if (prot && prot[0]) return CDNA_NO(RAD_E_UNSUPPORTED);
    const long long ne = cdna_geti_or(a, "n_expert", 0);
    const long long nl = cdna_geti_or(a, "n_local", ne);
    const long long k  = cdna_geti_or(a, "top_k", 1);
    const long long K  = cdna_geti_or(a, "K", 0);
    const long long base = cdna_geti_or(a, "expert_base", 0);
    const int norm = (int)cdna_geti_or(a, "norm", 0);
    if (ne <= 0 || ne > kRtMaxE || k <= 0 || k > ne || k > 32 || nl <= 0 || nl > ne ||
        nl > kScatMaxE || K <= 0 || base < 0)
        return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, xr = 0, br = 0;
    const long long ldl = cdna_rows_pitch(lg, ne, &M);
    const long long ldx = cdna_rows_pitch(x, K, &xr);
    const long long ldb = cdna_rows_pitch(b, K, &br);
    if (ldl < ne || ldx < K || ldb < K || xr < M || br < ne || M <= 0) return CDNA_NO(RAD_E_STRIDE);
    if (!cdna_contig(ids) || !cdna_contig(ew) || !cdna_contig(sorted) || !cdna_contig(off) ||
        !cdna_contig(cnt) || cdna_numel(ids) < M * k || cdna_numel(ew) < M * k ||
        cdna_numel(sorted) < M * k || cdna_numel(off) < nl + 1 || cdna_numel(cnt) < nl)
        return CDNA_NO(RAD_E_SHAPE);
    hipStream_t st = (hipStream_t)s;
    long long ldg = 0, ldo = 0;
    if (gb) {
        long long gr = 0, mg = 0;
        ldg = cdna_rows_pitch(gb, K, &gr);
        ldo = cdna_rows_pitch(gate, 1, &mg);
        if (ldg < K || gr < 1 || ldo < 1 || mg < M) return CDNA_NO(RAD_E_STRIDE);
    }
    if (gb && (ldg % 8 || !cdna_aligned(gb->data, 16))) return CDNA_NO(RAD_E_SHAPE);
    const int rc = launch_gemv_bf16((const uint16_t*)x->data, ldx, (const uint16_t*)b->data, ldb,
                                    (uint16_t*)lg->data, ldl, M, ne, K, st,
                                    gb ? (const uint16_t*)gb->data : nullptr,
                                    gate ? (uint16_t*)gate->data : nullptr, ldo);
    if (rc != RAD_OK) return CDNA_NO(rc);
#if defined(RAD_CDNA2)
    if (M == 1 && ne <= 256 && base <= ne && k <= kRouterDecodeTopK && nl <= kRouterDecodeLocal &&
        cdna2_variant_enabled(Cdna2Variant::Router)) {
        CDNA_KLAUNCH(router_topk_scatter_m1_kernel, dim3(1), dim3(kWave), st,
                     (const uint16_t*)lg->data, ldl, (int32_t*)ids->data, (uint16_t*)ew->data,
                     (int)ne, (int)k, norm, (int32_t*)sorted->data, (int32_t*)off->data,
                     (int32_t*)cnt->data, (int)nl, (int)base);
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
    const bool compact = base <= ne && nl == kRouterDecodeLocal && k == kRouterDecodeTopK &&
                         M <= kScatThreads / kRouterDecodeTopK &&
                         cdna2_variant_enabled(Cdna2Variant::Router);
    if (compact && M <= kScatWaves && ne <= 256) {
        CDNA_KLAUNCH(router_scatter128_kernel<true>, dim3(1), dim3((unsigned)M * kWave), st,
                     (const uint16_t*)lg->data, ldl, (int32_t*)ids->data, (uint16_t*)ew->data,
                     (int)M, (int)ne, norm, (int32_t*)sorted->data, (int32_t*)off->data,
                     (int32_t*)cnt->data, (int)base);
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
#endif
    if (M <= kScatWaves) {
        if (ne <= 256)
            CDNA_KLAUNCH(router_topk_scatter_kernel<4>, dim3(1), dim3(kScatThreads), st,
                         (const uint16_t*)lg->data, ldl, (int32_t*)ids->data, (uint16_t*)ew->data,
                         (int)M, (int)ne, (int)k, norm, (int32_t*)sorted->data, (int32_t*)off->data,
                         (int32_t*)cnt->data, (int)nl, (int)base);
        else
            CDNA_KLAUNCH(router_topk_scatter_kernel<kRtMaxE / 64>, dim3(1), dim3(kScatThreads), st,
                         (const uint16_t*)lg->data, ldl, (int32_t*)ids->data, (uint16_t*)ew->data,
                         (int)M, (int)ne, (int)k, norm, (int32_t*)sorted->data, (int32_t*)off->data,
                         (int32_t*)cnt->data, (int)nl, (int)base);
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
    if (ne <= 256)
        CDNA_KLAUNCH(router_topk_kernel<4>, dim3((unsigned)((M + 3) / 4)), dim3(256), st,
                     (const uint16_t*)lg->data, ldl, (int32_t*)ids->data, (uint16_t*)ew->data,
                     (int)M, (int)ne, (int)k, norm);
    else
        CDNA_KLAUNCH(router_topk_kernel<kRtMaxE / 64>, dim3((unsigned)((M + 3) / 4)), dim3(256), st,
                     (const uint16_t*)lg->data, ldl, (int32_t*)ids->data, (uint16_t*)ew->data,
                     (int)M, (int)ne, (int)k, norm);
#if defined(RAD_CDNA2)
    if (compact) {
        CDNA_KLAUNCH(router_scatter128_kernel<false>, dim3(1), dim3((unsigned)((M + 7) / 8) * kWave), st,
                     nullptr, 0LL, (int32_t*)ids->data, nullptr, (int)M, (int)ne, norm,
                     (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data, (int)base);
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
#endif
    CDNA_KLAUNCH(moe_scatter_kernel, dim3(1), dim3(kScatThreads), st, (const int32_t*)ids->data,
                 (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data, (int)(M * k),
                 (int)nl, (int)base);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
