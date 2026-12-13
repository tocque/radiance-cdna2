/* cdna_hc_read.hip -- Qwen4's gated residual read (`hc_read`) and MTP head entry (`mtp_enter`) for
 * AMD CDNA Wave64. CDNA2 additionally reads plain BF16 mixing matrices.
 *
 * hc_read, per row of the hc * n wide stream h (libref/ref_hc.cpp):
 *   N      = bf16(h * rsqrt(mean_stream(h^2) + eps) * (w + wadd))      one rsqrt per stream
 *   d      = bf16(silu(N @ mix_down^T / hc))                            [lowrank]
 *   g      = bf16(sigmoid(d @ mix_up^T))                                [hc * n]
 *   x      = bf16(sum_s g[s] * N[s] / hc)                               [n]
 *   inj[s] = bf16(2 * sigmoid(inject_w[s] . N / hc))
 * and, where the outputs are bound, the int8 (or E4M3) group quantisation of the stored x, plain
 * and 128-wide Hadamard rotated, by libcdna's own quantisers.
 *
 * mtp_enter: x[r, s] = bf16(fc_h @ grouped_norm(h)[r, s] + fc_e @ norm(e)[r]) for each stream s.
 *
 * The mixing matrices may be BF16 or scaled E4M3. The scaled matrices use the lm-head's joined
 * layout and GEMM. Both paths keep the products in f32 until the gating operations round them.
 * Rows are processed in chunks. CDNA2 can join full 256-row chunks for the
 * BF16 projections when the slice reduction fits in registers.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "rad_planes.h"
#if defined(RAD_CDNA2)
#include <charconv>

#include "cdna2_chain.h"
#include "cdna2_hc_down.h"
#include "cdna2_hc_down_inject.h"
#include "cdna2_hc_down_split.h"
#include "cdna2_hc_norm.h"
#include "cdna2_hc_up.h"
#include "cdna2_mfma.h"
#endif

namespace {

constexpr int kChunkRows = 256;
constexpr int kMaxHc     = 8;

#if defined(RAD_CDNA2)
constexpr int kHcBf16SmallRows = 4;

// Combining only complete chunks preserves the original split count and
// small-row dispatch of the tail. The fused projection needs just N and d.
int hc_fused_rows(long long rows)
{
    constexpr int limit = 2048;
    const int full = rows >= limit ? limit : int(rows / kChunkRows) * kChunkRows;
    return full >= 3 * kChunkRows ? full : 0;
}

int64_t hc_fused_bytes(int rows)
{
    return int64_t(rows) * (kHcDownInput + kHcDownOutput) * sizeof(uint16_t);
}

int hc_int_option(const char* name, int fallback)
{
    const char* value = getenv(name);
    if (!value) return fallback;
    const char* end = value + strlen(value);
    int option = 0;
    const auto parsed = std::from_chars(value, end, option);
    return parsed.ec == std::errc{} && parsed.ptr == end && option >= 0 ? option : fallback;
}

template <int Fetch>
__global__ void __launch_bounds__(kWave)
hc_gemm_bf16_kernel(const uint16_t* a, const uint16_t* w, float* y,
                    int m, int n, int k, int64_t w_ld)
{
    // Both HC projections have output widths divisible by 32. Give each
    // 16-column tile its own CTA, including the narrow unsplit down product.
    const int lane = threadIdx.x;
    const int row = blockIdx.y * 16;
    const int ar = row + (lane & 15);
    const int col = blockIdx.x * 16 + (lane & 15);
    const int part = lane >> 4;
    const auto* act = a + int64_t(ar < m ? ar : row) * k + 4 * part;
    const auto* weight = w + col * w_ld + 4 * part;
    const v4float acc = cdna2_hc_project<Fetch>(act, weight, k);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int dst = row + 4 * part + i;
        if (dst < m) y[int64_t(dst) * n + col] = acc[i];
    }
}
#endif

int hc_gemm(const uint16_t* a, const RadTensor& w, float* y, int m, int n, int k, RadStream s)
{
#if defined(RAD_CDNA2)
    if (w.dtype == RAD_BF16) {
        const dim3 grid(n / 16, (m + 15) / 16);
        const auto* weights = static_cast<const uint16_t*>(w.data);
        if (k % 256 == 0)
            CDNA_KLAUNCH(hc_gemm_bf16_kernel<16>, grid, dim3(kWave), (hipStream_t)s,
                         a, weights, y, m, n, k, w.stride[0]);
        else
            CDNA_KLAUNCH(hc_gemm_bf16_kernel<2>, grid, dim3(kWave), (hipStream_t)s,
                         a, weights, y, m, n, k, w.stride[0]);
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
#endif
    return cdna_joined_gemm(a, k, w.data, y, n, m, n, k, 1, s);
}

__device__ __forceinline__ uint16_t to_bf16(float f)
{
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float bfv(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

#if defined(RAD_CDNA2)
/* Decode uses one wave per output rather than a 16-token matrix tile. Each wave reads BF16
 * directly and fuses its epilogue, keeping the same rounding at SiLU, sigmoid, and the mix. */
template <typename Chain>
__global__ void hc_down_bf16_small_kernel(const uint16_t* N, const uint16_t* down, uint16_t* d,
                                          int hn, int lr, int64_t weight_ld, float inv_hc)
{
    if constexpr (Chain::on) gen_chain_wait();
    const int lane = threadIdx.x & (kWave - 1);
    const int row = blockIdx.y;
    const int out = blockIdx.x * 2 + threadIdx.x / kWave;
    const float sum = cdna2_wave_dot_bf16(N + (int64_t)row * hn, down + out * weight_ld, hn, lane);
    if (lane == 0) {
        const float v = sum * inv_hc;
        d[(int64_t)row * lr + out] = to_bf16(v * sigm(v));
    }
    if constexpr (Chain::on) gen_chain_done();
}

template <typename Chain>
__global__ void hc_up_mix_bf16_small_kernel(const uint16_t* d, const uint16_t* up,
                                            const uint16_t* N, uint16_t* x, int n, int hc,
                                            int lr, int64_t weight_ld, int64_t xrow)
{
    if constexpr (Chain::on) gen_chain_wait();
    const int lane = threadIdx.x & (kWave - 1);
    const int row = blockIdx.y;
    const int channel = blockIdx.x * 4 + threadIdx.x / kWave;
    const uint16_t* activation = d + (int64_t)row * lr;
    const uint16_t* norms = N + (int64_t)row * hc * n;
    float acc = 0.0f;
    for (int stream = 0; stream < hc; ++stream) {
        const int i = stream * n + channel;
        const float gate = cdna2_wave_dot_bf16(activation, up + i * weight_ld, lr, lane);
        if (lane == 0) acc = fmaf(bfv(to_bf16(sigm(gate))), bfv(norms[i]), acc);
    }
    if (lane == 0) x[row * xrow + channel] = to_bf16(acc / (float)hc);
    if constexpr (Chain::on) gen_chain_done();
}
#endif

/* A norm weight: bf16 or f32 (the loader may widen a small checkpoint vector). */
__device__ __forceinline__ float wv(const void* w, int f32, long long i)
{
    return f32 ? ((const float*)w)[i] : bfv(((const uint16_t*)w)[i]);
}

/* Block-wide sum of `v` across 256 threads; every thread gets it. `red` is 4 floats of LDS. */
__device__ __forceinline__ float block_sum(float v, float* red)
{
    v = wave_sum(v);
    const int lane = (int)threadIdx.x & 63, wv = (int)threadIdx.x >> 6;
    __syncthreads();
    if (lane == 0) red[wv] = v;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
}

/* Per row: the grouped norm into N (bf16, scratch), and the inject gates. */
#if defined(RAD_CDNA2)
template <typename Chain>
#endif
__global__ void __launch_bounds__(256)
hc_norm_kernel(const uint16_t* __restrict__ h, long long hrow, const void* __restrict__ w, int wf32,
               const uint16_t* __restrict__ injw, long long injw_ld, uint16_t* __restrict__ N,
               uint16_t* __restrict__ inj, long long inj_ld, int n, int hc, float eps, float wadd)
{
#if defined(RAD_CDNA2)
    if constexpr (Chain::on) gen_chain_wait();
#endif
    __shared__ float red[4];
    __shared__ float s_sc[kMaxHc];
    const int r = (int)blockIdx.x, tid = (int)threadIdx.x;
    const uint16_t* hr = h + (long long)r * hrow;
    const int hn = hc * n;
    for (int c = 0; c < hc; ++c) {
        float ss = 0.0f;
        for (int i = tid; i < n; i += 256) {
            const float v = bfv(hr[c * n + i]);
            ss = fmaf(v, v, ss);
        }
        ss = block_sum(ss, red);
        if (tid == 0) s_sc[c] = 1.0f / sqrtf(ss / (float)n + eps);
    }
    __syncthreads();
    float part[kMaxHc];
#pragma unroll
    for (int c = 0; c < kMaxHc; ++c) part[c] = 0.0f;
    uint16_t* Nr = N + (long long)r * hn;
    for (int j = tid; j < hn; j += 256) {
        const int c = j / n;
        const uint16_t nv = to_bf16(bfv(hr[j]) * s_sc[c] * (wv(w, wf32, j) + wadd));
        Nr[j] = nv;
        if (injw) {
            const float f = bfv(nv);
#pragma unroll
            for (int s = 0; s < kMaxHc; ++s)
                if (s < hc) part[s] = fmaf(f, bfv(injw[(long long)s * injw_ld + j]), part[s]);
        }
    }
    if (injw) {
        for (int s = 0; s < hc; ++s) {
            const float t = block_sum(part[s], red);
            if (tid == 0) inj[(long long)r * inj_ld + s] = to_bf16(2.0f * sigm(t / (float)hc));
        }
    }
#if defined(RAD_CDNA2)
    if constexpr (Chain::on) gen_chain_done();
#endif
}


/* The decode path's norm: a block per (row, stream), 8 columns a thread a step. Writes N and each
 * stream's partial inject dots part[row][c][s]; hc_down_small_kernel's block 0 finishes them. */
__global__ void __launch_bounds__(256)
hc_norm_small_kernel(const uint16_t* __restrict__ h, long long hrow, const void* __restrict__ w,
                     int wf32, const uint16_t* __restrict__ injw, long long injw_ld,
                     uint16_t* __restrict__ N, float* __restrict__ part, int n, int hc, float eps,
                     float wadd)
{
    __shared__ float red[4];
    __shared__ float pred[kMaxHc][4];
    const int r = (int)blockIdx.x, c = (int)blockIdx.y, tid = (int)threadIdx.x;
    const int lane = tid & 63, wid = tid >> 6;
    const uint16_t* hr = h + (long long)r * hrow + (long long)c * n;
    float ss = 0.0f;
    for (int i = tid * 8; i < n; i += 2048) {
        const uint4 v = *(const uint4*)(hr + i);
        const uint32_t vw[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float lo = __uint_as_float(vw[b] << 16), hi = __uint_as_float(vw[b] & 0xffff0000u);
            ss = fmaf(lo, lo, ss);
            ss = fmaf(hi, hi, ss);
        }
    }
    ss = block_sum(ss, red);
    const float sc = 1.0f / sqrtf(ss / (float)n + eps);
    float pt[kMaxHc];
#pragma unroll
    for (int s2 = 0; s2 < kMaxHc; ++s2) pt[s2] = 0.0f;
    const long long hn = (long long)hc * n, j0 = (long long)c * n;
    uint16_t* Nr = N + (long long)r * hn + j0;
    for (int i = tid * 8; i < n; i += 2048) {
        const uint4 v = *(const uint4*)(hr + i);
        const uint32_t vw[4] = { v.x, v.y, v.z, v.w };
        uint32_t ow[4];
        float nv[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float hv = (b & 1) ? __uint_as_float(vw[b >> 1] & 0xffff0000u) : __uint_as_float(vw[b >> 1] << 16);
            const uint16_t q = to_bf16(hv * sc * (wv(w, wf32, j0 + i + b) + wadd));
            nv[b] = bfv(q);
            if (b & 1) ow[b >> 1] |= (uint32_t)q << 16; else ow[b >> 1] = q;
        }
        *(uint4*)(Nr + i) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        if (injw) {
#pragma unroll
            for (int s2 = 0; s2 < kMaxHc; ++s2) {
                if (s2 >= hc) break;
                const uint4 g = *(const uint4*)(injw + (long long)s2 * injw_ld + j0 + i);
                const uint32_t gw[4] = { g.x, g.y, g.z, g.w };
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    pt[s2] = fmaf(nv[2 * b], __uint_as_float(gw[b] << 16), pt[s2]);
                    pt[s2] = fmaf(nv[2 * b + 1], __uint_as_float(gw[b] & 0xffff0000u), pt[s2]);
                }
            }
        }
    }
    if (injw) {
        for (int s2 = 0; s2 < hc; ++s2) {
            const float v = wave_sum(pt[s2]);
            if (lane == 0) pred[s2][wid] = v;
        }
        __syncthreads();
        if (tid < hc)
            part[((long long)r * hc + c) * hc + tid] = pred[tid][0] + pred[tid][1] + pred[tid][2] + pred[tid][3];
    }
}

__global__ void hc_silu_kernel(const float* __restrict__ D, uint16_t* __restrict__ d, int total,
                               float inv_hc)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= total) return;
    const float v = D[i] * inv_hc;
    d[i] = to_bf16(v * sigm(v));
}

__global__ void __launch_bounds__(256)
hc_mix_kernel(const float* __restrict__ G, const uint16_t* __restrict__ N, uint16_t* __restrict__ x,
              long long xrow, int n, int hc)
{
    const int r = (int)blockIdx.y;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const long long base = (long long)r * hc * n;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const long long j = base + (long long)c * n + i;
        acc = fmaf(bfv(to_bf16(sigm(G[j]))), bfv(N[j]), acc);
    }
    x[(long long)r * xrow + i] = to_bf16(acc / (float)hc);
}

/* mtp_enter's norms: e's into NE [R, n], h's (one rsqrt a stream, or one over the row) into NH
 * [R, hc * n]. */
__global__ void __launch_bounds__(256)
mtp_norm_kernel(const uint16_t* __restrict__ h, long long hrow, const uint16_t* __restrict__ e,
                long long erow, const void* __restrict__ wh, const void* __restrict__ we, int wf32,
                uint16_t* __restrict__ NH, uint16_t* __restrict__ NE, int n, int hc, int ngroup,
                float eps, float wadd)
{
    __shared__ float red[4];
    __shared__ float s_sc[kMaxHc];
    const int r = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int hn = hc * n;
    const uint16_t* er = e + (long long)r * erow;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) { const float v = bfv(er[i]); ss = fmaf(v, v, ss); }
    ss = block_sum(ss, red);
    const float rse = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = tid; i < n; i += 256)
        NE[(long long)r * n + i] = to_bf16(bfv(er[i]) * rse * (wv(we, wf32, i) + wadd));
    const uint16_t* hr = h + (long long)r * hrow;
    if (ngroup == 1) {
        float s2 = 0.0f;
        for (int j = tid; j < hn; j += 256) { const float v = bfv(hr[j]); s2 = fmaf(v, v, s2); }
        s2 = block_sum(s2, red);
        if (tid == 0)
            for (int c = 0; c < hc; ++c) s_sc[c] = 1.0f / sqrtf(s2 / (float)hn + eps);
    } else {
        for (int c = 0; c < hc; ++c) {
            float sk = 0.0f;
            for (int i = tid; i < n; i += 256) { const float v = bfv(hr[c * n + i]); sk = fmaf(v, v, sk); }
            sk = block_sum(sk, red);
            if (tid == 0) s_sc[c] = 1.0f / sqrtf(sk / (float)n + eps);
        }
    }
    __syncthreads();
    for (int j = tid; j < hn; j += 256)
        NH[(long long)r * hn + j] = to_bf16(bfv(hr[j]) * s_sc[j / n] * (wv(wh, wf32, j) + wadd));
}

__global__ void mtp_add_kernel(const float* __restrict__ XH, const float* __restrict__ FE,
                               uint16_t* __restrict__ x, long long xrow, int n, int hc)
{
    const int r = (int)blockIdx.y;
    const int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= hc * n) return;
    x[(long long)r * xrow + j] = to_bf16(XH[(long long)r * hc * n + j] + FE[(long long)r * n + j % n]);
}


/* The rotated E4M3 form of x: per 128-wide group, the unnormalised Walsh-Hadamard transform, then
 * scale = amax / 448 and codes clamp(v / scale, +-448). One wave a (row, group). */
__global__ void __launch_bounds__(256)
had_quant_e4m3_kernel(const uint16_t* __restrict__ x, long long xrow, uint8_t* __restrict__ q,
                      long long qrow, float* __restrict__ sc, long long srow, int n)
{
    const int lane = (int)threadIdx.x & 63;
    const int g = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 6);
    const int r = (int)blockIdx.y;
    if (g * 128 >= n) return;
    const uint16_t* xr = x + (long long)r * xrow + g * 128;
    float v0 = bfv(xr[2 * lane]), v1 = bfv(xr[2 * lane + 1]);
    { const float a = v0, b = v1; v0 = a + b; v1 = a - b; }
#pragma unroll
    for (int m = 1; m < 64; m <<= 1) {
        const float p0 = __shfl_xor(v0, m), p1 = __shfl_xor(v1, m);
        const bool hi = (lane & m) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
    }
    const float amax = wave_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float s = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
    const float inv = 1.0f / s;
    if (lane == 0) sc[(long long)r * srow + g] = s;
    const float c0 = fminf(fmaxf(v0 * inv, -448.0f), 448.0f), c1 = fminf(fmaxf(v1 * inv, -448.0f), 448.0f);
    uint8_t* qr = q + (long long)r * qrow + g * 128;
    *(uint16_t*)(qr + 2 * lane) = (uint16_t)f32_to_e4m3(c0) | ((uint16_t)f32_to_e4m3(c1) << 8);
}


/* ------------------------------------------------------------------ the decode path (M <= 8)
 *
 * The general path's two head GEMMs give the low-rank product 16 blocks at decode (N = 256), so
 * small M has its own pair: down + silu with a block per low-rank output over all rows, then up +
 * sigmoid + stream mix with a wave per output column. Joined planes are read in place. */
constexpr int kHcSmallM = 8;

struct JRows {
    const uint8_t* codes; long long crow;
    const uint8_t* scale; long long srow; int sf32; int gshift;
};

/* A role's first 8 bytes as one word: "codes" and "scale" with their NUL fit in it. */
__device__ __forceinline__ bool jr_role(const char* r, uint64_t name, int len_with_nul)
{
    uint64_t w;
    __builtin_memcpy(&w, r, 8);
    return (w & ((1ull << (8 * len_with_nul)) - 1ull)) == name;
}

/* Parses a header read from hb (the joined base itself, or a block's LDS copy of it); the
 * pointers it returns are base's. */
__device__ bool jr_resolve(const uint8_t* base, const uint8_t* hb, JRows& j)
{
    const RadPlanesHeader* h = (const RadPlanesHeader*)hb;
    if (h->magic != RAD_PLANES_MAGIC) return false;
    const RadPlanesEntry* e = (const RadPlanesEntry*)(hb + sizeof(RadPlanesHeader));
    constexpr uint64_t kCodes = 0x7365646f63ull, kScale = 0x656c616373ull;
    int got = 0;
    for (int i = 0; i < h->n_planes && i < 4; ++i) {
        if (jr_role(e[i].role, kCodes, 6)) { j.codes = base + e[i].offset; j.crow = e[i].row_bytes; got |= 1; }
        else if (jr_role(e[i].role, kScale, 6)) {
            j.scale = base + e[i].offset; j.srow = e[i].row_bytes; j.sf32 = e[i].dtype == RAD_F32;
            j.gshift = e[i].block[1] == 64 ? 6 : e[i].block[1] == 128 ? 7 : -1;
            got |= 2;
        }
    }
    return got == 3 && j.gshift > 0;
}

/* The header and its first four entries, copied into LDS by the block in one trip: thread 0
 * walking them in global memory was a chain of dependent loads, ~10 us ahead of every block. */
constexpr int kJrWords = (int)((sizeof(RadPlanesHeader) + 4 * sizeof(RadPlanesEntry) + 7) / 8 * 2);
__device__ __forceinline__ void jr_fetch(const uint8_t* base, uint32_t* hw, int tid)
{
    if (tid < kJrWords) hw[tid] = ((const uint32_t*)base)[tid];
}

/* Both widths are loaded and one is kept: a branch on the plane's dtype put a wait for every load
 * in flight inside it, which serialised the small kernels' passes (two trips a pass). */
__device__ __forceinline__ float jr_scale(const JRows& j, long long r, int k)
{
    const uint8_t* p = j.scale + r * j.srow;
    const int idx = k >> j.gshift;
    const float f = *(const float*)(p + (j.sf32 ? idx * 4 : 0));
    const uint16_t b = *(const uint16_t*)(p + (j.sf32 ? 0 : idx * 2));
    return j.sf32 ? f : bfv(b);
}

/* d[r, o] = bf16(silu((N[r] . down[o]) / hc)), a block per o. K = hc * n, a multiple of 2048. */
template <int MT, int KP = 0>
__global__ void __launch_bounds__(256)
hc_down_small_kernel(const uint16_t* __restrict__ N, const uint8_t* __restrict__ down,
                     uint16_t* __restrict__ d, int M, int K, int lr, float inv_hc,
                     const float* __restrict__ part, uint16_t* __restrict__ inj, long long inj_ld,
                     int hc)
{
    if (inj && blockIdx.x == 0 && (int)threadIdx.x < M * hc) {
        const int r = (int)threadIdx.x / hc, s2 = (int)threadIdx.x % hc;
        float t = 0.0f;
        for (int c = 0; c < hc; ++c) t += part[((long long)r * hc + c) * hc + s2];
        inj[(long long)r * inj_ld + s2] = to_bf16(2.0f * sigm(t * inv_hc));
    }
    __shared__ float red[MT][4];
    const int tid = (int)threadIdx.x, lane = tid & 63, wv = tid >> 6;
    const int o = (int)blockIdx.x;
    __shared__ __attribute__((aligned(8))) uint32_t s_hw[kJrWords];
    jr_fetch(down, s_hw, tid);
    __syncthreads();
    JRows j{};
    if (!jr_resolve(down, (const uint8_t*)s_hw, j)) return;
    const uint8_t* cr = j.codes + (long long)o * j.crow;
    float acc[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) acc[r] = 0.0f;
    /* KP > 0: K == KP * 2048, and every pass's codes, scale and activations are loaded before the
     * first is used (one trip, not KP); the passes are then summed from the block's rotation on
     * (below), the same products in another order. */
    uint2 cpre[KP > 0 ? KP : 1];
    float spre[KP > 0 ? KP : 1];
    uint4 xpre[KP > 0 ? KP : 1][KP > 0 ? MT : 1];
    /* Block o takes the passes from o mod KP on: the rows are 8 KiB apart, and with every load
     * issued at once, blocks that all began at pass 0 asked the same channels first. */
    const int rot = KP > 0 ? o % KP : 0;
    if constexpr (KP > 0) {
#pragma unroll
        for (int q = 0; q < KP; ++q) {
            const int qq = (q + rot) % KP;
            cpre[q] = *(const uint2*)(cr + tid * 8 + qq * 2048);
            spre[q] = jr_scale(j, o, tid * 8 + qq * 2048);
#pragma unroll
            for (int r = 0; r < MT; ++r)
                if (r < M) xpre[q][r] = *(const uint4*)(N + (long long)r * K + tid * 8 + qq * 2048);
        }
    }
#pragma unroll
    for (int q = 0; KP > 0 ? q < KP : tid * 8 + q * 2048 < K; ++q) {
        const int k = tid * 8 + (KP > 0 ? (q + rot) % KP : q) * 2048;
        uint2 c;
        float sc;
        if constexpr (KP > 0) { c = cpre[q]; sc = spre[q]; }
        else { c = *(const uint2*)(cr + k); sc = jr_scale(j, o, k); }
        float w[8];
        const uint32_t cw[2] = { c.x, c.y };
#pragma unroll
        for (int b = 0; b < 8; ++b) w[b] = e4m3_to_f32((uint8_t)(cw[b >> 2] >> (8 * (b & 3))));
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (r >= M) break;
            uint4 x;
            if constexpr (KP > 0) x = xpre[q][r];
            else x = *(const uint4*)(N + (long long)r * K + k);
            const uint32_t xw[4] = { x.x, x.y, x.z, x.w };
            float p = 0.0f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                p = fmaf(w[2 * b], __uint_as_float(xw[b] << 16), p);
                p = fmaf(w[2 * b + 1], __uint_as_float(xw[b] & 0xffff0000u), p);
            }
            acc[r] = fmaf(p, sc, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        const float v = wave_sum(acc[r]);
        if (lane == 0) red[r][wv] = v;
    }
    __syncthreads();
    if (tid < M) {
        const float v = (red[tid][0] + red[tid][1] + red[tid][2] + red[tid][3]) * inv_hc;
        d[(long long)tid * lr + o] = to_bf16(v * sigm(v));
    }
}

/* x[r, i] = bf16(sum_c bf16(sigmoid(d[r] . up[c n + i])) * N[r, c n + i] / hc), a wave per i;
 * lowrank 256 (a lane's 4 of K). */
template <int MT>
__global__ void __launch_bounds__(256)
hc_up_mix_small_kernel(const uint16_t* __restrict__ d, const uint8_t* __restrict__ up,
                       const uint16_t* __restrict__ N, uint16_t* __restrict__ x, long long xrow,
                       int M, int n, int hc)
{
    __shared__ float s_d[MT][256];
    const int tid = (int)threadIdx.x, lane = tid & 63, wv = tid >> 6;
    __shared__ __attribute__((aligned(8))) uint32_t s_hw[kJrWords];
    jr_fetch(up, s_hw, tid);
    for (int t = tid; t < M * 256; t += 256) s_d[t >> 8][t & 255] = bfv(d[t]);
    __syncthreads();
    JRows j{};
    if (!jr_resolve(up, (const uint8_t*)s_hw, j)) return;
    const int i = (int)blockIdx.x * 4 + wv;
    if (i >= n) return;
    const int k = lane * 4;
    float acc[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) acc[r] = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const long long row = (long long)c * n + i;
        const uint32_t cw = *(const uint32_t*)(j.codes + row * j.crow + k);
        const float sc = jr_scale(j, row, k);
        float w[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) w[b] = e4m3_to_f32((uint8_t)(cw >> (8 * b)));
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (r >= M) break;
            float p = 0.0f;
#pragma unroll
            for (int b = 0; b < 4; ++b) p = fmaf(w[b], s_d[r][k + b], p);
            const float g = wave_sum(p * sc);
            const float nv = bfv(N[(long long)r * hc * n + row]);
            acc[r] = fmaf(bfv(to_bf16(sigm(g))), nv, acc[r]);
        }
    }
    if (lane < M) {
        float v = 0.0f;
#pragma unroll
        for (int r = 0; r < MT; ++r) if (r == lane) v = acc[r];
        x[(long long)lane * xrow + i] = to_bf16(v / (float)hc);
    }
}

inline size_t align256(size_t b) { return (b + 255) & ~(size_t)255; }

/* A quantiser of libcdna's over `x`'s rows: q/s = quant(x) at `group`. */
int run_quant(int (*fn)(const RadArgs*, RadStream), const RadTensor* x, const RadTensor* q,
              const RadTensor* s, long long n, long long group, RadStream st)
{
    const RadTensor t[3] = { *x, *q, *s };
    const RadParam p[2] = { RAD_INT("n", n), RAD_INT("group", group) };
    RadArgs a;
    std::memset(&a, 0, sizeof a);
    a.t = t; a.n_t = 3; a.p = p; a.n_p = 2;
    return fn(&a, st);
}

}  // namespace

/* ================================================================== hc_read */

extern "C" int64_t cdna_rad_hc_read_scratch(const RadArgs* a)
{
    const long long M  = cdna_geti_or(a, "M", 0);
    const long long n  = cdna_geti_or(a, "n", 0);
    const long long hc = cdna_geti_or(a, "hc", 0);
    const long long lr = cdna_geti_or(a, "lowrank", 0);
    if (M <= 0 || n <= 0 || hc <= 0 || lr <= 0) return 0;
    const long long R = M < kChunkRows ? M : kChunkRows;
    const int64_t bytes = (int64_t)(align256((size_t)R * hc * n * 2) + align256((size_t)R * lr * 4) +
                                    align256((size_t)R * lr * 2) + align256((size_t)R * hc * n * 4));
#if defined(RAD_CDNA2)
    const char* mix = cdna_gets(a, "mix");
    if (n == kHcNormWidth && hc == kHcNormStreams && lr == kHcDownOutput &&
        mix && !strcmp(mix, "bf16") && cdna2_hc_tiles() == HcTiles::Fused) {
        const int64_t compact = hc_fused_bytes(hc_fused_rows(M));
        if (compact > bytes) return compact;
    }
#endif
    return bytes;
}

extern "C" int cdna_rad_hc_read(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 6) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* h    = cdna_opt(a, 0);
    const RadTensor* w    = cdna_opt(a, 1);
    const RadTensor* down = cdna_opt(a, 2);
    const RadTensor* up   = cdna_opt(a, 3);
    const RadTensor* injw = cdna_opt(a, 4);
    const RadTensor* x    = cdna_opt(a, 5);
    const RadTensor* inj  = a->n_t > 6 ? cdna_opt(a, 6) : nullptr;
    const RadTensor* q    = a->n_t > 7 ? cdna_opt(a, 7) : nullptr;
    const RadTensor* sc   = a->n_t > 8 ? cdna_opt(a, 8) : nullptr;
    const RadTensor* rq   = a->n_t > 9 ? cdna_opt(a, 9) : nullptr;
    const RadTensor* rs   = a->n_t > 10 ? cdna_opt(a, 10) : nullptr;
    auto live = [](const RadTensor*& t) { if (t && !t->data) t = nullptr; };
    live(injw); live(inj); live(q); live(sc); live(rq); live(rs);
    if (!h || !w || !down || !up || !x || !h->data || !w->data || !down->data || !up->data || !x->data)
        return CDNA_NO(RAD_E_INVAL);
    const auto mix_dtype = [](uint32_t dt) {
#if defined(RAD_CDNA2)
        if (dt == RAD_BF16) return true;
#endif
        return dt == RAD_F8E4M3 || dt == RAD_I8;
    };
    if (h->dtype != RAD_BF16 || (w->dtype != RAD_BF16 && w->dtype != RAD_F32) || x->dtype != RAD_BF16 ||
        !mix_dtype(down->dtype) || !mix_dtype(up->dtype) ||
        (injw && injw->dtype != RAD_BF16) || (inj && inj->dtype != RAD_BF16))
        return CDNA_NO(RAD_E_DTYPE);
    if (injw && !inj) return CDNA_NO(RAD_E_SHAPE);
    if ((q != nullptr) != (sc != nullptr) || (rq != nullptr) != (rs != nullptr))
        return CDNA_NO(RAD_E_INVAL);
    const long long n  = cdna_geti_or(a, "n", 0);
    const long long hc = cdna_geti_or(a, "hc", 0);
    const long long lr = cdna_geti_or(a, "lowrank", 0);
    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    if (n <= 0 || hc < 2 || hc > kMaxHc || lr <= 0 || lr % 32 || (hc * n) % 32)
        return CDNA_NO(RAD_E_SHAPE);
    const long long hn = hc * n;
#if defined(RAD_CDNA2)
    const auto matrix_fits = [](const RadTensor& t, int64_t n, int64_t k) {
        return t.dtype != RAD_BF16 || (t.rank == 2 && t.shape[0] >= n && t.shape[1] >= k &&
                                      t.stride[0] >= k && t.stride[1] == 1);
    };
    if (!matrix_fits(*down, lr, hn) || !matrix_fits(*up, hn, lr)) return CDNA_NO(RAD_E_SHAPE);
#endif
    long long rows = 0, xr = 0;
    const long long hrow = cdna_rows_pitch(h, hn, &rows);
    const long long xrow = cdna_rows_pitch(x, n, &xr);
    if (hrow < hn || xrow < n || rows <= 0 || xr < rows) return CDNA_NO(RAD_E_STRIDE);
    if (cdna_numel(w) < hn) return CDNA_NO(RAD_E_SHAPE);
    long long injw_ld = 0, inj_ld = 0;
    if (injw) {
        long long ir = 0, jr = 0;
        injw_ld = cdna_rows_pitch(injw, hn, &ir);
        inj_ld = cdna_rows_pitch(inj, hc, &jr);
        if (injw_ld < hn || ir < hc || inj_ld < hc || jr < rows) return CDNA_NO(RAD_E_STRIDE);
    }
    const long long R = rows < kChunkRows ? rows : kChunkRows;
    const size_t bN = align256((size_t)R * hn * 2), bD = align256((size_t)R * lr * 4),
                 bd = align256((size_t)R * lr * 2), bG = align256((size_t)R * hn * 4);
    if (!a->scratch || a->scratch_bytes < (int64_t)(bN + bD + bd + bG)) return CDNA_NO(RAD_E_SCRATCH);
    uint8_t* sp = (uint8_t*)a->scratch;
    uint16_t* Nb = (uint16_t*)sp;
    float*    Db = (float*)(sp + bN);
    uint16_t* db = (uint16_t*)(sp + bN + bD);
    float*    Gb = (float*)(sp + bN + bD + bd);
    hipStream_t st = (hipStream_t)s;

#if defined(RAD_CDNA2)
    enum class BatchNorm { Generic, Split, Fused };
    static const BatchNorm batch_norm = [] {
        const char* value = getenv("RADIANCE_CDNA2_HC_NORM_SPLIT_BATCH");
        if (!value || strcmp(value, "1") == 0) return BatchNorm::Split;
        if (strcmp(value, "fused") == 0) return BatchNorm::Fused;
        return BatchNorm::Generic;
    }();
    const bool bf16_mix = down->dtype == RAD_BF16 && up->dtype == RAD_BF16;
    const bool batch_norm_geometry = bf16_mix && n == kHcNormWidth && hc == kHcNormStreams;
    static const int down_wave_max_rows = hc_int_option("RADIANCE_CDNA2_HC_DOWN_WAVE_MAX_ROWS", kHcBf16SmallRows);
    static const int up_wave_max_rows = hc_int_option("RADIANCE_CDNA2_HC_UP_WAVE_MAX_ROWS", kHcBf16SmallRows);
    enum class SplitDown { Off, Batch, All };
    static const SplitDown split_down = [] {
        const char* value = getenv("RADIANCE_CDNA2_HC_DOWN_SPLIT_K");
        if (!value || strcmp(value, "1") == 0) return SplitDown::Batch;
        if (strcmp(value, "all") == 0) return SplitDown::All;
        return SplitDown::Off;
    }();
    const bool split_geometry = split_down != SplitDown::Off &&
        lr == kHcDownOutput && hn == kHcDownInput && down->dtype == RAD_BF16 &&
        down->stride[0] % 4 == 0 && cdna_aligned(down->data, 8);
    static const int down_split_slices = hc_int_option("RADIANCE_CDNA2_HC_DOWN_SPLIT_SLICES", 0);
    const bool fuse_slices = batch_norm_geometry && split_geometry &&
        cdna2_hc_tiles() == HcTiles::Fused && down_split_slices == 0 &&
        down_wave_max_rows < kChunkRows && up_wave_max_rows < kChunkRows &&
        a->scratch_bytes >= hc_fused_bytes(hc_fused_rows(rows));
    auto* const split_db = db;
    // The split-K partials fit in the scratch reserved for the up projection.
    const auto launch_split_down = [&](int rc, HcInjection gates = {}) {
        return cdna2_hc_down_split(Nb, static_cast<const uint16_t*>(down->data), Gb, db, rc,
                                   down->stride[0], 1.0f / (float)hc, st, gates, down_split_slices);
    };
#endif

    const bool small = rows <= kHcSmallM && lr == 256 && hn % 2048 == 0 && n % 8 == 0 &&
                       hrow % 8 == 0 && (!injw || injw_ld % 8 == 0) &&
                       down->dtype == RAD_F8E4M3 && up->dtype == RAD_F8E4M3;
    if (small) {
        CDNA_KLAUNCH(hc_norm_small_kernel, dim3((unsigned)rows, (unsigned)hc), dim3(256), st,
                     (const uint16_t*)h->data, hrow, w->data, w->dtype == RAD_F32 ? 1 : 0,
                     injw ? (const uint16_t*)injw->data : nullptr, injw_ld, Nb, Db, (int)n,
                     (int)hc, eps, wadd);
        /* Qwen4's shape (hc 4, n 2048) at decode and verify: the latency forms. */
        const bool q4 = hc == 4 && hn == 4 * 2048 && rows <= 4;
#define HC_SMALL(MT)                                                                              \
        do {                                                                                      \
            if (q4)                                                                               \
                CDNA_KLAUNCH(CDNA_KNAME((hc_down_small_kernel<MT, 4>)), dim3((unsigned)lr),       \
                             dim3(256), st, Nb, (const uint8_t*)down->data, db, (int)rows,        \
                             (int)hn, (int)lr, 1.0f / (float)hc, Db,                              \
                             injw ? (uint16_t*)inj->data : nullptr, inj_ld, (int)hc);             \
            else                                                                                  \
                CDNA_KLAUNCH(hc_down_small_kernel<MT>, dim3((unsigned)lr), dim3(256), st, Nb,    \
                             (const uint8_t*)down->data, db, (int)rows, (int)hn, (int)lr,        \
                             1.0f / (float)hc, Db, injw ? (uint16_t*)inj->data : nullptr, inj_ld,\
                             (int)hc);                                                            \
            CDNA_KLAUNCH(hc_up_mix_small_kernel<MT>, dim3((unsigned)((n + 3) / 4)), dim3(256),    \
                         st, db, (const uint8_t*)up->data, Nb, (uint16_t*)x->data, xrow,         \
                         (int)rows, (int)n, (int)hc);                                             \
        } while (0)
        if (rows <= 1) HC_SMALL(1);
        else if (rows <= 2) HC_SMALL(2);
        else if (rows <= 4) HC_SMALL(4);
        else HC_SMALL(8);
#undef HC_SMALL
    }
    int rc;
    for (long long r0 = 0; !small && r0 < rows; r0 += rc) {
        rc = (int)(rows - r0 < R ? rows - r0 : R);
#if defined(RAD_CDNA2)
        const int fused = fuse_slices ? hc_fused_rows(rows - r0) : 0;
        if (fused) rc = fused;
        db = fused ? Nb + rc * kHcDownInput : split_db;
        const bool batch_rows = rc > kHcBf16SmallRows;
        const bool use_split_down = split_geometry && (batch_rows || split_down == SplitDown::All);
#endif
#define HC_NORM(kernel) \
        CDNA_KLAUNCH(kernel, dim3((unsigned)rc), dim3(256), st, \
                     (const uint16_t*)h->data + r0 * hrow, hrow, w->data, w->dtype == RAD_F32 ? 1 : 0, \
                     injw ? (const uint16_t*)injw->data : nullptr, injw_ld, Nb, \
                     inj ? (uint16_t*)inj->data + r0 * inj_ld : nullptr, inj_ld, (int)n, (int)hc, \
                     eps, wadd)
#if defined(RAD_CDNA2)
        const auto* inj_weights = injw ? static_cast<const uint16_t*>(injw->data) : nullptr;
        auto* inj_out = inj ? static_cast<uint16_t*>(inj->data) + r0 * inj_ld : nullptr;
        const auto launch_split_norm = [&](const uint16_t* gate_weights) {
            cdna2_hc_norm_split(static_cast<const uint16_t*>(h->data) + r0 * hrow,
                                hrow, w->data, w->dtype == RAD_F32, gate_weights, injw_ld,
                                Nb, inj_out, inj_ld, rc, eps, wadd, st);
        };
        const auto* up_weights = static_cast<const uint16_t*>(up->data);
        auto* out = static_cast<uint16_t*>(x->data) + r0 * xrow;
        const auto launch_wave_up = [&](auto tag) {
            using Chain = decltype(tag);
            CDNA_KLAUNCH(hc_up_mix_bf16_small_kernel<Chain>, dim3((unsigned)(n / 4), (unsigned)rc),
                         dim3(4 * kWave), st, db, up_weights, Nb, out, (int)n, (int)hc, (int)lr,
                         up->stride[0], xrow);
        };
        if (!batch_rows && n % 4 == 0 && bf16_mix) {
            // The same small projections also serve the last 1-4 rows of a longer read.
            const bool qwen4_chunk = n == kHcNormWidth && hc == kHcNormStreams &&
                                     lr == kHcDownOutput && !q && !rq;
            auto launch_read = [&](auto tag) -> int {
                using Chain = decltype(tag);
                const bool use_hc_variants = !Chain::on && qwen4_chunk;
                const auto* weights = static_cast<const uint16_t*>(down->data);
                const bool split_norm = use_hc_variants && cdna2_variant_enabled(Cdna2Variant::HcNormSplit);
                const bool small_down = use_hc_variants && cdna2_variant_enabled(Cdna2Variant::HcDown) &&
                    cdna_aligned(Nb, 4) && cdna_aligned(weights, 4) && down->stride[0] % 2 == 0;
                const bool down_inject = !use_split_down && split_norm && small_down && inj_weights &&
                    cdna2_variant_enabled(Cdna2Variant::HcDownInject);
                if (split_norm) {
                    launch_split_norm(down_inject ? nullptr : inj_weights);
                } else if (use_hc_variants && cdna2_variant_enabled(Cdna2Variant::HcNorm)) {
                    HC_NORM(cdna2_hc_norm_qwen4_kernel);
                } else {
                    HC_NORM(hc_norm_kernel<Chain>);
                }
                if (use_split_down) {
                    const int e = launch_split_down(rc);
                    if (e != RAD_OK) return e;
                } else if (down_inject) {
                    cdna2_hc_down_inject(Nb, weights, down->stride[0], db, inj_weights, injw_ld,
                                        inj_out, inj_ld, rc, st);
                } else if (small_down) {
                    cdna2_hc_down(Nb, weights, db, rc, down->stride[0], st);
                } else {
                    CDNA_KLAUNCH(hc_down_bf16_small_kernel<Chain>, dim3((unsigned)(lr / 2), (unsigned)rc),
                                 dim3(2 * kWave), st, Nb, weights, db,
                                 (int)hn, (int)lr, down->stride[0], 1.0f / (float)hc);
                }
                if (use_hc_variants && cdna2_variant_enabled(Cdna2Variant::HcUp) &&
                    cdna_aligned(db, 8) && cdna_aligned(up_weights, 8) && up->stride[0] % 4 == 0) {
                    cdna2_hc_up(db, up_weights, Nb, out, rc, up->stride[0], xrow, st);
                } else {
                    launch_wave_up(tag);
                }
                return RAD_OK;
            };
            const int e = rows <= kHcBf16SmallRows && !q && !rq && cdna2_chain_requested(a)
                ? launch_read(r4dchain{}) : launch_read(GenUnchained{});
            if (e != RAD_OK) return e;
            continue;
        }
        const BatchNorm norm = batch_rows && batch_norm_geometry ? batch_norm : BatchNorm::Generic;
        const bool wave_down = batch_rows && rc <= down_wave_max_rows && down->dtype == RAD_BF16;
        const bool inject_on_reduce = norm == BatchNorm::Split && use_split_down && !wave_down && !fused;
        if (norm == BatchNorm::Split) {
            launch_split_norm(inject_on_reduce ? nullptr : inj_weights);
        } else if (norm == BatchNorm::Fused) {
            HC_NORM(cdna2_hc_norm_qwen4_kernel);
        } else {
            HC_NORM(hc_norm_kernel<GenUnchained>);
        }
#else
        HC_NORM(hc_norm_kernel);
#endif
#undef HC_NORM
#if defined(RAD_CDNA2)
        if (fused) {
            CDNA_KLAUNCH(CDNA_KNAME(cdna2_hc_down_tiled_kernel<8, true>),
                         dim3(kHcDownOutput / 32, rc / 32), dim3(256), st, Nb,
                         static_cast<const uint16_t*>(down->data), nullptr, rc,
                         down->stride[0], db, 1.0f / (float)hc);
            if (hipGetLastError() != hipSuccess) return CDNA_NO(RAD_E_DEVICE);
        } else if (wave_down) {
            CDNA_KLAUNCH(hc_down_bf16_small_kernel<GenUnchained>, dim3((unsigned)(lr / 2), (unsigned)rc),
                         dim3(2 * kWave), st, Nb, static_cast<const uint16_t*>(down->data), db,
                         (int)hn, (int)lr, down->stride[0], 1.0f / (float)hc);
        } else if (use_split_down) {
            const HcInjection gates{inject_on_reduce ? inj_weights : nullptr, injw_ld, inj_out, inj_ld};
            const int e = launch_split_down(rc, gates);
            if (e != RAD_OK) return e;
        } else
#endif
        {
            const int e = hc_gemm(Nb, *down, Db, rc, (int)lr, (int)hn, s);
            if (e != RAD_OK) return CDNA_NO(e);
            const int tot = rc * (int)lr;
            CDNA_KLAUNCH(hc_silu_kernel, dim3((unsigned)((tot + 255) / 256)), dim3(256), st, Db, db, tot,
                         1.0f / (float)hc);
        }
#if defined(RAD_CDNA2)
        if (batch_rows && rc <= up_wave_max_rows && up->dtype == RAD_BF16 && n % 4 == 0) {
            launch_wave_up(GenUnchained{});
            continue;
        }
        if (hc == kHcUpStreams && up->dtype == RAD_BF16) {
            const dim3 grid((n + 15) / 16, (rc + 15) / 16);
            // Short ranks amortize a four-stream tile later than long ranks.
            const bool tiled = batch_rows && cdna2_hc_tiles() != HcTiles::Off;
            if (tiled && rc <= (lr < 96 ? 192 : 64))
                CDNA_KLAUNCH(cdna2_hc_up_tiled_kernel<16>, grid, dim3(kHcUpThreads), st,
                             db, up_weights, Nb, out, rc, (int)n, (int)lr, up->stride[0], xrow);
            else if (tiled)
                CDNA_KLAUNCH(cdna2_hc_up_tiled_kernel<64>, dim3((n + 15) / 16, (rc + 63) / 64),
                             dim3(kHcUpThreads), st, db, up_weights, Nb, out, rc, (int)n, (int)lr,
                             up->stride[0], xrow);
            else if (lr % 256 == 0)
                CDNA_KLAUNCH(cdna2_hc_up_mix_kernel<16>, grid, dim3(kHcUpThreads), st,
                             db, up_weights, Nb, out, rc, (int)n, (int)lr, up->stride[0], xrow);
            else
                CDNA_KLAUNCH(cdna2_hc_up_mix_kernel<2>, grid, dim3(kHcUpThreads), st,
                             db, up_weights, Nb, out, rc, (int)n, (int)lr, up->stride[0], xrow);
            continue;
        }
#endif
        const int e = hc_gemm(db, *up, Gb, rc, (int)hn, (int)lr, s);
        if (e != RAD_OK) return CDNA_NO(e);
        CDNA_KLAUNCH(hc_mix_kernel, dim3((unsigned)((n + 255) / 256), (unsigned)rc), dim3(256), st,
                     Gb, Nb, (uint16_t*)x->data + r0 * xrow, xrow, (int)n, (int)hc);
    }
    if (hipGetLastError() != hipSuccess) return CDNA_NO(RAD_E_DEVICE);

    const long long group = cdna_geti_or(a, "group", 0);
    if (q) {
        const long long g = (group <= 0 || group > n) ? n : group;
        int (*fn)(const RadArgs*, RadStream) =
            q->dtype == RAD_I8 ? cdna_rad_quant_act_i8g : q->dtype == RAD_F8E4M3 ? cdna_rad_quant_act_fp8
                                                                                 : nullptr;
        if (!fn) return CDNA_NO(RAD_E_DTYPE);
        const int e = run_quant(fn, x, q, sc, n, g, s);
        if (e != RAD_OK) return e;
    }
    if (rq) {
        if (rs->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
        if (rq->dtype == RAD_I8) {
            const int e = run_quant(cdna_rad_had_quant_act_i8g, x, rq, rs, n, group, s);
            if (e != RAD_OK) return e;
        } else if (rq->dtype == RAD_F8E4M3) {
            if (group != 128 || n % 128) return CDNA_NO(RAD_E_SHAPE);
            long long qr_ = 0, sr_ = 0;
            const long long qrow = cdna_rows_pitch(rq, n, &qr_);
            const long long srow = cdna_rows_pitch(rs, n / 128, &sr_);
            if (qrow < n || srow < n / 128 || qr_ < rows || sr_ < rows || qrow % 2)
                return CDNA_NO(RAD_E_STRIDE);
            CDNA_KLAUNCH(had_quant_e4m3_kernel, dim3((unsigned)((n / 128 + 3) / 4), (unsigned)rows),
                         dim3(256), (hipStream_t)s, (const uint16_t*)x->data, xrow,
                         (uint8_t*)rq->data, qrow, (float*)rs->data, srow, (int)n);
            if (hipGetLastError() != hipSuccess) return CDNA_NO(RAD_E_DEVICE);
        } else {
            return CDNA_NO(RAD_E_DTYPE);
        }
    }
    return RAD_OK;
}

/* ================================================================== mtp_enter */

extern "C" int64_t cdna_rad_mtp_enter_scratch(const RadArgs* a)
{
    const long long M  = cdna_geti_or(a, "M", 0);
    const long long n  = cdna_geti_or(a, "n", 0);
    const long long hc = cdna_geti_or(a, "hc", 0);
    if (M <= 0 || n <= 0 || hc <= 0) return 0;
    const long long R = M < kChunkRows ? M : kChunkRows;
    return (int64_t)(align256((size_t)R * n * 2) + align256((size_t)R * n * 4) +
                     align256((size_t)R * hc * n * 2) + align256((size_t)R * hc * n * 4));
}

extern "C" int cdna_rad_mtp_enter(const RadArgs* a, RadStream s)
{
    const RadTensor* h  = cdna_opt(a, 0);
    const RadTensor* e  = cdna_opt(a, 1);
    const RadTensor* wh = cdna_opt(a, 2);
    const RadTensor* we = cdna_opt(a, 3);
    const RadTensor* fh = cdna_opt(a, 4);
    const RadTensor* fe = cdna_opt(a, 5);
    const RadTensor* x  = cdna_opt(a, 6);
    if (!h || !e || !wh || !we || !fh || !fe || !x || !h->data || !e->data || !wh->data ||
        !we->data || !fh->data || !fe->data || !x->data)
        return CDNA_NO(RAD_E_INVAL);
    if (h->dtype != RAD_BF16 || e->dtype != RAD_BF16 || wh->dtype != we->dtype ||
        (wh->dtype != RAD_BF16 && wh->dtype != RAD_F32) || x->dtype != RAD_BF16 ||
        (fh->dtype != RAD_F8E4M3 && fh->dtype != RAD_I8) || (fe->dtype != RAD_F8E4M3 && fe->dtype != RAD_I8))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n  = cdna_geti_or(a, "n", 0);
    const long long hc = cdna_geti_or(a, "hc", 0);
    const long long ng = cdna_geti_or(a, "ngroup", hc);
    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    if (n <= 0 || n % 32 || hc < 2 || hc > kMaxHc || (ng != 1 && ng != hc)) return CDNA_NO(RAD_E_SHAPE);
    const long long hn = hc * n;
    long long rows = 0, er = 0, xr = 0;
    const long long hrow = cdna_rows_pitch(h, hn, &rows);
    const long long erow = cdna_rows_pitch(e, n, &er);
    const long long xrow = cdna_rows_pitch(x, hn, &xr);
    if (hrow < hn || erow < n || xrow < hn || rows <= 0 || er < rows || xr < rows)
        return CDNA_NO(RAD_E_STRIDE);
    if (cdna_numel(wh) < hn || cdna_numel(we) < n) return CDNA_NO(RAD_E_SHAPE);
    const long long R = rows < kChunkRows ? rows : kChunkRows;
    const size_t bNE = align256((size_t)R * n * 2), bFE = align256((size_t)R * n * 4),
                 bNH = align256((size_t)R * hn * 2), bXH = align256((size_t)R * hn * 4);
    if (!a->scratch || a->scratch_bytes < (int64_t)(bNE + bFE + bNH + bXH)) return CDNA_NO(RAD_E_SCRATCH);
    uint8_t* sp = (uint8_t*)a->scratch;
    uint16_t* NE = (uint16_t*)sp;
    float*    FE = (float*)(sp + bNE);
    uint16_t* NH = (uint16_t*)(sp + bNE + bFE);
    float*    XH = (float*)(sp + bNE + bFE + bNH);
    hipStream_t st = (hipStream_t)s;
    for (long long r0 = 0; r0 < rows; r0 += R) {
        const int rc = (int)(rows - r0 < R ? rows - r0 : R);
        CDNA_KLAUNCH(mtp_norm_kernel, dim3((unsigned)rc), dim3(256), st,
                     (const uint16_t*)h->data + r0 * hrow, hrow, (const uint16_t*)e->data + r0 * erow,
                     erow, wh->data, we->data, wh->dtype == RAD_F32 ? 1 : 0, NH, NE, (int)n,
                     (int)hc, (int)ng, eps, wadd);
        int rc2 = cdna_joined_gemm(NE, n, fe->data, FE, n, rc, (int)n, (int)n, 1, s);
        if (rc2 != RAD_OK) return CDNA_NO(rc2);
        rc2 = cdna_joined_gemm(NH, n, fh->data, XH, n, rc * (int)hc, (int)n, (int)n, 1, s);
        if (rc2 != RAD_OK) return CDNA_NO(rc2);
        CDNA_KLAUNCH(mtp_add_kernel, dim3((unsigned)((hn + 255) / 256), (unsigned)rc), dim3(256), st,
                     XH, FE, (uint16_t*)x->data + r0 * xrow, xrow, (int)n, (int)hc);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* ================================================================== layout hooks */

extern "C" int cdna_layout_hc_mix(const RadParam*, int, int operand, const RadEncoding* enc,
                                  const int* sel, const RadTensor* planes, int n, RadLayout* out)
{
    return cdna_layout_scaled_rows(operand, 2, 3, enc, sel, planes, n, out);
}

extern "C" int cdna_relayout_hc_mix(const RadParam*, int, int operand, const RadEncoding* enc,
                                    const int* sel, const RadTensor* planes, int n_planes, void* dst,
                                    int64_t dst_bytes)
{
    return cdna_relayout_scaled_rows(operand, 2, 3, enc, sel, planes, n_planes, dst, dst_bytes);
}

extern "C" int cdna_layout_mtp_fc(const RadParam*, int, int operand, const RadEncoding* enc,
                                  const int* sel, const RadTensor* planes, int n, RadLayout* out)
{
    return cdna_layout_scaled_rows(operand, 4, 5, enc, sel, planes, n, out);
}

extern "C" int cdna_relayout_mtp_fc(const RadParam*, int, int operand, const RadEncoding* enc,
                                    const int* sel, const RadTensor* planes, int n_planes, void* dst,
                                    int64_t dst_bytes)
{
    return cdna_relayout_scaled_rows(operand, 4, 5, enc, sel, planes, n_planes, dst, dst_bytes);
}

extern "C" int cdna_unrelayout_hc_mix(const RadParam*, int, int operand, const RadEncoding* enc,
                                      const int* sel, const void* src, int64_t src_bytes,
                                      const RadTensor* planes, int n_planes)
{
    if (operand != 2 && operand != 3) return RAD_E_UNSUPPORTED;
    return rad_planes_unrelayout(enc, sel, src, src_bytes, planes, n_planes);
}

extern "C" int cdna_unrelayout_mtp_fc(const RadParam*, int, int operand, const RadEncoding* enc,
                                      const int* sel, const void* src, int64_t src_bytes,
                                      const RadTensor* planes, int n_planes)
{
    if (operand != 4 && operand != 5) return RAD_E_UNSUPPORTED;
    return rad_planes_unrelayout(enc, sel, src, src_bytes, planes, n_planes);
}

/* hc_write_read: the previous connection's write, then this connection's read of the updated h.
 * Operands are hc_read's (h and x in and out) plus inj_prev at 11; `x` on entry is the previous
 * block's output. Two launches on the stream, hc_write's kernel and then hc_read's: the op's
 * definition, the same bits as the unfused pair. */
extern "C" int cdna_rad_hc_write_read(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 12) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* h    = cdna_opt(a, 0);
    const RadTensor* x    = cdna_opt(a, 5);
    const RadTensor* injp = cdna_opt(a, 11);
    if (!h || !x || !injp || !h->data || !x->data || !injp->data) return CDNA_NO(RAD_E_INVAL);
    const RadTensor wt[3] = { *x, *injp, *h };
    RadArgs w = *a;
    w.t = wt;
    w.n_t = 3;
    const int rc = cdna_rad_hc_write(&w, s);
    if (rc != RAD_OK) return rc;
    RadArgs r = *a;
    r.n_t = 11;
    return cdna_rad_hc_read(&r, s);
}
