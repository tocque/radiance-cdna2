/* cdna_gemm_bf16.hip -- skinny bf16/f16 GEMM, fused BF16 GEMM and f32 GEMM
 * for Wave64 CDNA and CDNA2 GPUs.
 */

#include <hip/hip_runtime.h>
#include <cstdlib>
#include <type_traits>
#include <stdint.h>
#include <cstring>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_tiling.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#if defined(RAD_CDNA2)
#include "cdna2_small_bf16.h"
#include "cdna2_attn_kv.h"
#endif

namespace {

constexpr int kBlockThreads = 256;
constexpr int kChunkK       = 128;

#if defined(__has_builtin)
#  if __has_builtin(__builtin_nontemporal_load)
#    define CDNA_HAS_NT 1
#  endif
#endif
#ifndef CDNA_HAS_NT
#  define CDNA_HAS_NT 0
#endif

__device__ __forceinline__ uint4 widen8_bf16(uint4 w)
{
    return make_uint4(bf16x2_to_f16x2(w.x), bf16x2_to_f16x2(w.y),
                      bf16x2_to_f16x2(w.z), bf16x2_to_f16x2(w.w));
}

template <int NT>
__device__ __forceinline__ uint4 loadw8(const uint16_t* p)
{
#if CDNA_HAS_NT
    if (NT) {
        typedef unsigned int v4u __attribute__((ext_vector_type(4)));
        const v4u t = __builtin_nontemporal_load((const v4u*)p);
        uint4 r;
        __builtin_memcpy(&r, &t, 16);
        return r;
    }
#else
    (void)NT;
#endif
    return *(const uint4*)p;
}

template <int MT, int F16, int NT>
__global__ void __launch_bounds__(kBlockThreads) CDNA_WAVES(4)
gemm_skinny_bf16_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                        uint16_t* __restrict__ y, int M, int N, int K,
                        long long a_ld, long long y_ld)
{
    constexpr int STEPS = MT * (kChunkK / 8);

    __shared__ __align__(16) uint16_t sA[MT * kChunkK];

    const int lane   = (int)threadIdx.x & (kWave - 1);
    const int warp   = (int)threadIdx.x / kWave;
    const int subrow = lane >> 4;
    const int klane  = lane & 15;
    const int n      = (int)blockIdx.x * 16 + warp * 4 + subrow;
    const bool live  = n < N;

    const uint16_t* brow = b + (long long)(live ? n : N - 1) * K;
    const int nsteps = M < MT ? M : MT;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int kc = klane * 8;
    for (int k0 = 0; k0 < K; k0 += kChunkK) {
        for (int j = (int)threadIdx.x; j < STEPS; j += kBlockThreads) {
            const int r = j / (kChunkK / 8), c8 = j % (kChunkK / 8);
            const int k = k0 + c8 * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < nsteps && k < K) v = *(const uint4*)(a + (long long)r * a_ld + k);
            *(uint4*)&sA[srow(r, c8, kChunkK)] = F16 ? v : widen8_bf16(v);
        }
        __syncthreads();

        if (live && k0 + kc < K) {
            const uint4 wv = loadw8<NT>(brow + k0 + kc);
            const uint32_t w0 = F16 ? wv.x : bf16x2_to_f16x2(wv.x);
            const uint32_t w1 = F16 ? wv.y : bf16x2_to_f16x2(wv.y);
            const uint32_t w2 = F16 ? wv.z : bf16x2_to_f16x2(wv.z);
            const uint32_t w3 = F16 ? wv.w : bf16x2_to_f16x2(wv.w);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < nsteps) {
                    const int s = srow_pair(m, kc, kChunkK);
                    acc[m] = dot2_f16x2(*(const uint32_t*)&sA[s],     w0, acc[m]);
                    acc[m] = dot2_f16x2(*(const uint32_t*)&sA[s + 2], w1, acc[m]);
                    acc[m] = dot2_f16x2(*(const uint32_t*)&sA[s + 4], w2, acc[m]);
                    acc[m] = dot2_f16x2(*(const uint32_t*)&sA[s + 6], w3, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (live) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < nsteps) {
                const float v = cdna_xor_sum<16>(acc[m]);
                if (klane == 0)
                    y[(long long)m * y_ld + n] = F16 ? f32_to_f16(v) : f32_to_bf16(v);
            }
        }
    }
}

/* ---- narrow N (a delta net's a|b projection: N = 96): the 16-row skinny kernel would launch N/16
 * blocks that each walk all of K. Here a block takes one output row, its 256 threads split K by 8
 * columns, and the block reduces each token's partial sum. f32 arithmetic on the 16-bit operands. */
__device__ __forceinline__ float h2f_lo(uint32_t w, int f16)
{
    return f16 ? (float)__builtin_bit_cast(_Float16, (uint16_t)(w & 0xffffu)) : __uint_as_float(w << 16);
}
__device__ __forceinline__ float h2f_hi(uint32_t w, int f16)
{
    return f16 ? (float)__builtin_bit_cast(_Float16, (uint16_t)(w >> 16)) : __uint_as_float(w & 0xffff0000u);
}

template <int MT, int F16, int Threads>
__device__ __forceinline__ void gemm_rowsplit_body(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
    uint16_t* __restrict__ y, int M, int n, int K, long long a_ld, long long y_ld,
    float (&red)[4][MT])
{
    const int tid = (int)threadIdx.x;
    const uint16_t* brow = b + (long long)n * K;
    // The 128-thread form computes both original wave groups with the same stride and sums.
#pragma unroll
    for (int wave_group = 0; wave_group < 256; wave_group += Threads) {
        const int logical_tid = wave_group + tid;
        float acc[MT]{};
        for (int k = logical_tid * 8; k < K; k += 256 * 8) {
            const uint4 wv = *(const uint4*)(brow + k);
            const uint32_t w[4] = { wv.x, wv.y, wv.z, wv.w };
            float wf[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wf[2 * i] = h2f_lo(w[i], F16);
                wf[2 * i + 1] = h2f_hi(w[i], F16);
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint4 av = *(const uint4*)(a + (long long)m * a_ld + k);
                    const uint32_t x[4] = { av.x, av.y, av.z, av.w };
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc[m] = fmaf(h2f_lo(x[i], F16), wf[2 * i], acc[m]);
                        acc[m] = fmaf(h2f_hi(x[i], F16), wf[2 * i + 1], acc[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = cdna_xor_sum<64>(acc[m]);
        if (tid % kWave == 0) {
#pragma unroll
            for (int m = 0; m < MT; ++m) red[logical_tid / kWave][m] = acc[m];
        }
    }
    __syncthreads();
    if (tid < MT && tid < M) {
        const float v = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
        y[(long long)tid * y_ld + n] = F16 ? f32_to_f16(v) : f32_to_bf16(v);
    }
}

template <int MT, int F16>
__global__ void __launch_bounds__(256)
gemm_rowsplit_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                     uint16_t* __restrict__ y, int M, int N, int K, long long a_ld, long long y_ld)
{
    __shared__ float red[4][MT];
    if constexpr (MT == 16 && F16 == 0) {
        const int row = blockIdx.y * MT;
        a += int64_t(row) * a_ld;
        y += int64_t(row) * y_ld;
        M = min(M - row, MT);
    }
    gemm_rowsplit_body<MT, F16, 256>(a, b, y, M, blockIdx.x, K, a_ld, y_ld, red);
}

#if defined(RAD_CDNA2)
// Spread narrow a/b projections over several blocks per output column.
// The K partition, reduction and BF16 rounding stay unchanged.
__global__ void __launch_bounds__(256)
gdn_ab_rowsplit(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                uint16_t* __restrict__ y, int m, int k, long long lda, long long ldy)
{
    constexpr int rows = 2;
    __shared__ float red[4][rows];
    const int first = blockIdx.y * rows;
    gemm_rowsplit_body<rows, 0, 256>(a + first * lda, b, y + first * ldy, min(m - first, rows),
                                    blockIdx.x, k, lda, ldy, red);
}

constexpr int kGdnInputAbThreads = 128;
constexpr int kGdnInputTileRows = 16;
constexpr int kGdnAbTileRows = kGdnInputTileRows / 2;
constexpr int kGdnInputTileCols = kGdnInputAbThreads / kWave * 16;

template <int Lanes, int MT, bool NT>
__global__ void __launch_bounds__(kGdnInputAbThreads)
gdn_input_ab_kernel(const uint16_t* __restrict__ a,
                    const uint16_t* __restrict__ w, const uint16_t* __restrict__ w_ab,
                    uint16_t* __restrict__ y, uint16_t* __restrict__ y_ab,
                    int m, int n, int ab_n, int k, int64_t lda, int64_t ldy, int64_t ldy_ab)
{
    const int block = blockIdx.x;
    // Submit the few a/b tiles first so they can run alongside the larger input projection.
    if (block < ab_n) {
        __shared__ float red[4][MT];
        gemm_rowsplit_body<MT, 0, kGdnInputAbThreads>(a, w_ab, y_ab, m, block, k, lda, ldy_ab, red);
    } else {
        cdna2_gemv_bf16_body<Lanes, MT, false, NT>(a, w, y, m, n, k, lda, ldy, block - ab_n);
    }
}

__global__ void __launch_bounds__(kGdnInputAbThreads)
gdn_input_ab_mfma_kernel(const uint16_t* __restrict__ a,
                         const uint16_t* __restrict__ w, const uint16_t* __restrict__ w_ab,
                         uint16_t* __restrict__ y, uint16_t* __restrict__ y_ab,
                         int m, int n, int ab_n, int ab_blocks, int k,
                         int64_t lda, int64_t ldy, int64_t ldy_ab)
{
    const int tile = blockIdx.x;
    const int first = blockIdx.y * kGdnInputTileRows;
    if (tile < ab_blocks) {
        const bool upper = tile >= ab_n;
        const int r = first + (upper ? kGdnAbTileRows : 0);
        if (r >= m) return;
        const int col = upper ? tile - ab_n : tile;
        __shared__ float red[4][kGdnAbTileRows];
        gemm_rowsplit_body<kGdnAbTileRows, 0, kGdnInputAbThreads>(
            a + r * lda, w_ab, y_ab + r * ldy_ab, m - r, col, k, lda, ldy_ab, red);
    } else {
        cdna2_skinny_mfma_body<false, kGdnInputAbThreads / kWave>(
            a + first * lda, w, y + first * ldy, m - first, n, k, lda, ldy, tile - ab_blocks);
    }
}

void launch_gdn_input_ab(const uint16_t* a, const uint16_t* w, const uint16_t* w_ab,
                         uint16_t* y, uint16_t* y_ab, int m, int n, int ab_n, int k,
                         int64_t lda, int64_t ldy, int64_t ldy_ab, bool nt, hipStream_t stream)
{
    if (m > 4) {
        const int ab_blocks = m <= kGdnAbTileRows ? ab_n : 2 * ab_n;
        const dim3 grid(ab_blocks + 1 + (n - 1) / kGdnInputTileCols,
                        1 + (m - 1) / kGdnInputTileRows);
        CDNA_KLAUNCH(gdn_input_ab_mfma_kernel, grid, dim3(kGdnInputAbThreads), stream,
                     a, w, w_ab, y, y_ab, m, n, ab_n, ab_blocks, k, lda, ldy, ldy_ab);
        return;
    }
    const auto launch = [&](auto lanes, auto rows, auto non_temporal) {
        constexpr int Lanes = decltype(lanes)::value;
        constexpr int MT = decltype(rows)::value;
        constexpr bool NT = decltype(non_temporal)::value;
        constexpr int cols_per_block = kGdnInputAbThreads / Lanes;
        CDNA_KLAUNCH(CDNA_KNAME((gdn_input_ab_kernel<Lanes, MT, NT>)),
                     dim3(ab_n + (n + cols_per_block - 1) / cols_per_block), dim3(kGdnInputAbThreads),
                     stream, a, w, w_ab, y, y_ab, m, n, ab_n, k, lda, ldy, ldy_ab);
    };
    const auto dispatch = [&](auto lanes, auto rows) {
        if (nt) launch(lanes, rows, std::true_type{});
        else launch(lanes, rows, std::false_type{});
    };
    const auto launch_rows = [&](auto lanes) {
        if (m == 1) dispatch(lanes, std::integral_constant<int, 1>{});
        else if (m == 2) dispatch(lanes, std::integral_constant<int, 2>{});
        else dispatch(lanes, std::integral_constant<int, 4>{});
    };
    if (cdna2_variant_enabled(Cdna2Variant::Gemm)) launch_rows(std::integral_constant<int, 16>{});
    else launch_rows(std::integral_constant<int, 32>{});
}
#endif

/* ---- gemm_nt_bias: 64x64 tiled BF16 GEMM with bias + act + res epilogue --- */
__device__ __forceinline__ float nb_act_eval(int act, float t)
{
    if (act == 3) return t < 0.0f ? __fmul_rn(0.2f, t) : t;   /* lrelu (ESRGAN's 0.2) */
    if (act == 4) return t * tanhf(t > 20.0f ? t : log1pf(expf(t)));   /* mish */
    if (act == 5) return 1.0f / (1.0f + expf(-t));                       /* sigmoid */
    if (act == 6) return t < 0.0f ? __fmul_rn(0.01f, t) : t;  /* lrelu001 (torch's default) */
    if (act == 1) return 0.5f * t * (1.0f + erff(t * 0.70710678118654752f));
    if (act == 2) {
        const float u = 0.7978845608028654f * (t + 0.044715f * t * t * t);
        return 0.5f * t * (1.0f + tanhf(u));
    }
    return t;
}

/* Run f with the activation as a compile-time constant. The epilogues are unrolled over every
 * element a lane holds (64 in the 128x128 tile): with `act` a runtime value each element carried
 * its own copy of nb_act_eval's switch, ~29K instructions that thrashed the instruction cache and
 * cost the 128x128 tile ~1.3 ms a launch at M 8192, N 5120 (more than the MFMAs at K 640). */
__device__ __forceinline__ float nb_bround(float f) { return bf16_to_f32(f32_to_bf16_nb(f)); }

/* One output of gemm_nt_bias: rd(rd(rd(acc + bias) act) + res), each step rounded to bf16. */
template <int ACT, bool RES>
__device__ __forceinline__ void nb_epi_one(float a, float bv, const uint16_t* res, uint16_t* c)
{
    float t = nb_bround(a + bv);
    if (ACT) t = nb_bround(nb_act_eval(ACT, t));
    if (RES) t = nb_bround(bf16_to_f32(*res) + t);
    *c = f32_to_bf16_nb(t);
}

template <typename F>
__device__ __forceinline__ void nb_with_act(int act, F&& f)
{
    switch (act) {
    case 1:  f(std::integral_constant<int, 1>{}); break;
    case 2:  f(std::integral_constant<int, 2>{}); break;
    case 3:  f(std::integral_constant<int, 3>{}); break;
    case 4:  f(std::integral_constant<int, 4>{}); break;
    case 5:  f(std::integral_constant<int, 5>{}); break;
    case 6:  f(std::integral_constant<int, 6>{}); break;
    default: f(std::integral_constant<int, 0>{}); break;
    }
}

__global__ void __launch_bounds__(kBlockThreads)
gemm_nt_bias_mfma_kernel(const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
                         const void* __restrict__ Bias, const uint16_t* __restrict__ Res,
                         uint16_t* __restrict__ C, int M, int N, int K,
                         long long lda, long long ldw, long long ldc, long long ldr,
                         int act, int bias_f32, int has_res)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int wm   = wid >> 1;    /* 0..1 */
    const int wn   = wid & 1;     /* 0..1 */
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0 = (int)blockIdx.y * 64 + wm * 32;
    const int n0 = (int)blockIdx.x * 64 + wn * 32;

    v4float acc[2][2];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn)
            acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

#if defined(RAD_CDNA2)
    using Fragment = cdna2_bf16x4;
    constexpr int kPerLane = 4;
#else
    using Fragment = v2short;
    constexpr int kPerLane = 2;
#endif
    for (int k0 = 0; k0 < K; k0 += 4 * kPerLane) {
        const int k = k0 + kPerLane * g;
        Fragment af[2], bf[2];
#pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int m_a = m0 + tm * 16 + r;
            uint16_t tmp[kPerLane]{};
            if (m_a < M) {
#pragma unroll
                for (int j = 0; j < kPerLane; ++j)
                    if (k + j < K) tmp[j] = A[(long long)m_a * lda + k + j];
            }
            __builtin_memcpy(&af[tm], tmp, sizeof(Fragment));
        }
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            uint16_t tmp[kPerLane]{};
            if (n_b < N) {
#pragma unroll
                for (int j = 0; j < kPerLane; ++j)
                    if (k + j < K) tmp[j] = W[(long long)n_b * ldw + k + j];
            }
            __builtin_memcpy(&bf[tn], tmp, sizeof(Fragment));
        }
#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn)
#if defined(RAD_CDNA2)
                acc[tm][tn] = cdna2_mfma_bf16(af[tm], bf[tn], acc[tm][tn]);
#else
                acc[tm][tn] = mfma_bf16(af[tm], bf[tn], acc[tm][tn]);
#endif
    }

    nb_with_act(act, [&](auto actc) {
        constexpr int ACT = decltype(actc)::value;
        auto epi = [&](auto resc) {
            constexpr bool RES = decltype(resc)::value;
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int n = n0 + tn * 16 + r;
                if (n >= N) continue;
                const float bv = bias_f32 ? ((const float*)Bias)[n]
                                          : bf16_to_f32(((const uint16_t*)Bias)[n]);
                uint16_t* cp = C + (long long)(m0 + 4 * g) * ldc + n;
                const uint16_t* rp = RES ? Res + (long long)(m0 + 4 * g) * ldr + n : nullptr;
#pragma unroll
                for (int tm = 0; tm < 2; ++tm)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int mo = tm * 16 + e;
                        if (m0 + 4 * g + mo < M)
                            nb_epi_one<ACT, RES>(acc[tm][tn][e], bv, RES ? rp + (long long)mo * ldr : nullptr,
                                                 cp + (long long)mo * ldc);
                    }
            }
        };
        if (has_res) epi(std::true_type{}); else epi(std::false_type{});
    });
}


/* ---- gemm_nt_bias at prefill heights: 128x128 a block, four waves each a 64x64 quadrant (4x4
 * 16x16 MFMA tiles; the f16 MFMA with a bf16 fallback, see emax8 in cdna_common.h), K staged 32
 * at a time through LDS with the next stage's global loads issued
 * into registers before the current stage's MFMAs. Each lane reads 8 consecutive K (16 bytes) of
 * its row for 4 MFMA steps: a permutation of K within the stage that A and W share. 20 KiB of LDS
 * and 77 VGPRs leave three blocks a CU; a 64-wide stage (36 KiB) allowed one and was 25% slower
 * end to end. The tile wants M of a few thousand: at M = 1024, N = 1280 its 80 blocks leave a third
 * of the 120 CUs idle, slower than cdna_vocab_bf16's 128-row tile for gemm_nt. The epilogue
 * is gemm_nt_bias_mfma_kernel's (bias, act and residual each rounded to bf16). Needs K, lda and
 * ldw multiples of 8 and 16-byte aligned A and W; rows and columns past M and N are zero-filled. */
constexpr int kT128K  = 32;
/* LDS rows of kT128K bf16 (64 bytes) unpadded, the four 16-byte chunks XOR-swizzled by row & 3:
 * the old 80-byte pitch left the fragment reads 2-way bank conflicted (64 B/clk a CU, not 128). */
constexpr int kT128LP = kT128K;

template <int BM>
__global__ void __launch_bounds__(256)
gemm_nt_bias_t128_kernel(const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
                         const void* __restrict__ Bias, const uint16_t* __restrict__ Res,
                         uint16_t* __restrict__ C, int M, int N, int K,
                         long long lda, long long ldw, long long ldc, long long ldr,
                         int act, int bias_f32, int has_res)
{
    __shared__ __align__(16) uint16_t sA[BM * kT128LP];
    __shared__ __align__(16) uint16_t sB[128 * kT128LP];
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;
    /* A wave owns a BM x 32 column strip (BM/16 x 2 tiles), as cdna_vocab_bf16's tile (64 x 64
     * quadrants ran the same speed). BM 64 for grids that leave the CUs short of blocks. */
    constexpr int TM = BM / 16, TN = 2;
    const int wr0  = 0, wc0 = wid * 32;
    const int r    = lane & 15, g = lane >> 4;
    const int m0   = (int)blockIdx.y * BM;
    const int n0   = (int)blockIdx.x * 128;

    /* BM (A) and 128 (W) rows x kT128K / 8 chunks of 8: 16-byte loads a stage. */
    constexpr int CH = kT128K / 8, NA = BM * CH / 256, NB = 128 * CH / 256;
    uint4 ra[NA], rb[NB];
    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int idx = i * 256 + tid;
            const int row = idx / CH, c8 = idx % CH;
            const int k = k0 + c8 * 8;
            const int m = m0 + row, n = n0 + row;
            if (i < NA)
                ra[i] = (m < M && k < K) ? *(const uint4*)(A + (long long)m * lda + k) : make_uint4(0u, 0u, 0u, 0u);
            rb[i] = (n < N && k < K) ? *(const uint4*)(W + (long long)n * ldw + k) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
#if !defined(RAD_CDNA2)
    uint32_t ea[NA], eb[NB];                           /* row exponent maxima (erange_bad) */
#pragma unroll
    for (int i = 0; i < NA; ++i) ea[i] = 0u;
#pragma unroll
    for (int i = 0; i < NB; ++i) eb[i] = 0u;
#endif
    auto sstore = [&](auto f16c) {
        constexpr bool F16 = decltype(f16c)::value;
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int idx = i * 256 + tid;
            const int o = (idx / CH) * kT128LP + (((idx % CH) ^ ((idx / CH) & 3)) * 8);
            if (i < NA) {
#if !defined(RAD_CDNA2)
                if (F16) ea[i] = emax8(ea[i], ra[i]);
#endif
                *(uint4*)&sA[o] = F16 ? bf16x8_to_f16x8(ra[i]) : ra[i];
            }
#if !defined(RAD_CDNA2)
            if (F16) eb[i] = emax8(eb[i], rb[i]);
#endif
            *(uint4*)&sB[o] = F16 ? bf16x8_to_f16x8(rb[i]) : rb[i];
        }
    };

    v4float acc[TM][TN];
    auto run = [&](auto f16c) {
        constexpr bool F16 = decltype(f16c)::value;
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};
        gload(0);
        for (int k0 = 0; k0 < K; k0 += kT128K) {
            __syncthreads();
            sstore(f16c);
            __syncthreads();
            if (k0 + kT128K < K) gload(k0 + kT128K);
            __builtin_amdgcn_s_setprio(0);             /* staging raised, MFMAs base (cdna_vocab_bf16) */
#pragma unroll
            for (int kc = 0; kc < kT128K; kc += 32) {
                uint4 bf[TN];
#pragma unroll
                for (int tn = 0; tn < TN; ++tn)
                    bf[tn] = *(const uint4*)&sB[(wc0 + tn * 16 + r) * kT128LP + kc + 8 * (g ^ (r & 3))];
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    const uint4 af = *(const uint4*)&sA[(wr0 + tm * 16 + r) * kT128LP + kc + 8 * (g ^ (r & 3))];
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        if (F16) {
                            acc[tm][tn] = mfma_f16(__builtin_bit_cast(v4half, make_uint2(af.x, af.y)),
                                                   __builtin_bit_cast(v4half, make_uint2(bf[tn].x, bf[tn].y)), acc[tm][tn]);
                            acc[tm][tn] = mfma_f16(__builtin_bit_cast(v4half, make_uint2(af.z, af.w)),
                                                   __builtin_bit_cast(v4half, make_uint2(bf[tn].z, bf[tn].w)), acc[tm][tn]);
                        } else {
#if defined(RAD_CDNA2)
                            acc[tm][tn] = cdna2_mfma_bf16(__builtin_bit_cast(cdna2_bf16x4, make_uint2(af.x, af.y)),
                                                           __builtin_bit_cast(cdna2_bf16x4, make_uint2(bf[tn].x, bf[tn].y)), acc[tm][tn]);
                            acc[tm][tn] = cdna2_mfma_bf16(__builtin_bit_cast(cdna2_bf16x4, make_uint2(af.z, af.w)),
                                                           __builtin_bit_cast(cdna2_bf16x4, make_uint2(bf[tn].z, bf[tn].w)), acc[tm][tn]);
#else
                            const uint32_t av[4] = { af.x, af.y, af.z, af.w };
                            const uint32_t bv[4] = { bf[tn].x, bf[tn].y, bf[tn].z, bf[tn].w };
#pragma unroll
                            for (int s4 = 0; s4 < 4; ++s4)
                                acc[tm][tn] = mfma_bf16(__builtin_bit_cast(v2short, av[s4]),
                                                        __builtin_bit_cast(v2short, bv[s4]), acc[tm][tn]);
#endif
                        }
                    }
                }
            }
            /* the loop-carried copies of the next stage's loads stay out of the MFMA run */
            __builtin_amdgcn_sched_barrier(0);
            __builtin_amdgcn_s_setprio(2);
        }
        __builtin_amdgcn_s_setprio(0);
    };
#if defined(RAD_CDNA2)
    run(std::false_type{});
#else
    /* f16 MFMA on exactly converted operands, the bf16 MFMA again for a block with a row out of
     * f16's exact range (cdna_common.h). The four lanes of a row (tid & 3) hold its K slices. */
    run(std::true_type{});
    bool bad = false;
#pragma unroll
    for (int i = 0; i < NA + NB; ++i) {
        uint32_t m = i < NA ? ea[i] : eb[i - NA];
        m = emax_pk(m, (uint32_t)__shfl_xor((int)m, 1));
        m = emax_pk(m, (uint32_t)__shfl_xor((int)m, 2));
        bad |= erange_bad(m);
    }
    if (__syncthreads_or(bad)) run(std::false_type{});
#endif

    nb_with_act(act, [&](auto actc) {
        constexpr int ACT = decltype(actc)::value;
        auto epi = [&](auto resc) {
            constexpr bool RES = decltype(resc)::value;
            const int mr = m0 + wr0 + 4 * g;           /* this lane's first row; + tm 16 + e */
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                const int n = n0 + wc0 + tn * 16 + r;
                if (n >= N) continue;
                const float bv = bias_f32 ? ((const float*)Bias)[n] : bf16_to_f32(((const uint16_t*)Bias)[n]);
                uint16_t* cp = C + (long long)mr * ldc + n;
                const uint16_t* rp = RES ? Res + (long long)mr * ldr + n : nullptr;
#pragma unroll
                for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int mo = tm * 16 + e;
                        if (mr + mo < M)
                            nb_epi_one<ACT, RES>(acc[tm][tn][e], bv, RES ? rp + (long long)mo * ldr : nullptr,
                                                 cp + (long long)mo * ldc);
                    }
            }
        };
        if (has_res) epi(std::true_type{}); else epi(std::false_type{});
    });
}

}  // namespace

#if defined(RAD_CDNA2)
namespace {

struct KvProjection {
    const uint16_t* w;
    uint16_t* y;
    int64_t ld;
};

/* Keep the original 256-way K split at decode heights. Sharing each load across
 * four rows leaves enough workgroups for both matrices without a long chain of
 * reductions or any change to the order in which a row is rounded. */
template<int Rows>
__global__ void __launch_bounds__(256)
attn_kv_rowsplit(const uint16_t* __restrict__ x, KvProjection k, KvProjection v, int m, int64_t ld)
{
    const auto p = blockIdx.z ? v : k;
    const int r = blockIdx.y * Rows;
    __shared__ float red[4][Rows];
    gemm_rowsplit_body<Rows, 0, 256>(x + r * ld, p.w, p.y + r * p.ld,
                                     min(m - r, Rows), blockIdx.x, 2048, ld, p.ld, red);
}

/* The tiled GEMM assigns as few as two workgroups to each narrow matrix.
 * Instead, a wave reads the two K=16 fragments of a 16x16 output tile directly.
 * Preserve the K permutation inside each 32-element panel of gemm_mfma_kernel:
 * lane group g loads [8*g,8*g+8), low halves first, then high halves. */
__global__ void __launch_bounds__(64)
attn_kv_mfma(const uint16_t* __restrict__ x, KvProjection k, KvProjection v, int m, int64_t ld)
{
    const auto p = blockIdx.z ? v : k;
    const int r = threadIdx.x % 16, g = threadIdx.x / 16;
    const int row = blockIdx.y * 16, col = blockIdx.x * 16 + r;
    const auto* a = x + min(row + r, m - 1) * ld + g * 8;
    const auto* b = p.w + int64_t(col) * 2048 + g * 8;
    v4float acc{};
#pragma unroll 32
    for (int i = 0; i < 2048; i += 32) {
        const uint4 av = *reinterpret_cast<const uint4*>(a + i);
        const uint4 bv = *reinterpret_cast<const uint4*>(b + i);
        acc = cdna2_mfma_bf16(__builtin_bit_cast(cdna2_bf16x4, make_uint2(av.x, av.y)),
                               __builtin_bit_cast(cdna2_bf16x4, make_uint2(bv.x, bv.y)), acc);
        acc = cdna2_mfma_bf16(__builtin_bit_cast(cdna2_bf16x4, make_uint2(av.z, av.w)),
                               __builtin_bit_cast(cdna2_bf16x4, make_uint2(bv.z, bv.w)), acc);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int dst = row + 4 * g + i;
        if (dst < m) p.y[dst * p.ld + col] = f32_to_bf16_nb(acc[i]);
    }
}
}  // namespace

extern "C" int cdna2_rad_attn_kv(const RadArgs* args, RadStream stream)
{
    const int64_t n = cdna_geti_or(args, "N", 0);
    if (n < 16 || n > 8192 || n % 16 || cdna_geti_or(args, "K", 0) != 2048)
        return CDNA_NO(RAD_E_SHAPE);
    const RadTensor* x = cdna_opt(args, 0);
    if (!cdna_p(x)) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    long long m = 0;
    const int64_t ld = cdna_rows_pitch(x, 2048, &m);
    if (ld < 2048 || ld % 8) return CDNA_NO(RAD_E_STRIDE);
    if (!cdna_aligned(x->data, 16)) return CDNA_NO(RAD_E_ALIGN);
    if (m < 1 || m > 16 * 65535 || (m <= 16 && n >= 512)) return CDNA_NO(RAD_E_SHAPE);
    KvProjection kv[2];
    for (int i = 0; i < 2; ++i) {
        const auto* w = cdna_opt(args, 1 + i);
        const auto* y = cdna_opt(args, 3 + i);
        if (!cdna_p(w) || !cdna_p(y)) return CDNA_NO(RAD_E_INVAL);
        if (w->dtype != RAD_BF16 || y->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
        if (cdna_numel(w) < n * 2048 || !cdna_contig(w)) return CDNA_NO(RAD_E_STRIDE);
        if (!cdna_aligned(w->data, 16)) return CDNA_NO(RAD_E_ALIGN);
        long long rows = 0;
        const int64_t pitch = cdna_rows_pitch(y, n, &rows);
        if (pitch < n || rows != m) return CDNA_NO(RAD_E_STRIDE);
        kv[i] = {static_cast<const uint16_t*>(w->data), static_cast<uint16_t*>(y->data), pitch};
    }
    const auto* a = static_cast<const uint16_t*>(x->data);
    const hipStream_t s = (hipStream_t)stream;
    const auto k = kv[0], v = kv[1];
    if (m > 16) {
        CDNA_KLAUNCH(attn_kv_mfma, dim3(n / 16, (m + 15) / 16, 2), dim3(64), s,
                     a, k, v, (int)m, ld);
    } else if (m == 1) {
        CDNA_KLAUNCH(attn_kv_rowsplit<1>, dim3(n, 1, 2), dim3(256), s, a, k, v, (int)m, ld);
    } else if (m == 2) {
        CDNA_KLAUNCH(attn_kv_rowsplit<2>, dim3(n, 1, 2), dim3(256), s, a, k, v, (int)m, ld);
    } else {
        CDNA_KLAUNCH(attn_kv_rowsplit<4>, dim3(n, (m + 3) / 4, 2), dim3(256), s,
                     a, k, v, (int)m, ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
#endif

extern "C" int64_t cdna_rad_gemm_nt_bf16_m16_scratch(const RadArgs* a)
{
    (void)a;
    return 0;
}

extern "C" int cdna_rad_gemm_nt_bf16_m16(const RadArgs* a, RadStream stream)
{
    const RadTensor* A = cdna_opt(a, 0);
    const RadTensor* B = cdna_opt(a, 1);
    const RadTensor* Y = cdna_opt(a, 2);
    if (!A || !B || !Y) return CDNA_NO(RAD_E_INVAL);
    if (A->dtype != B->dtype || A->dtype != Y->dtype ||
        (A->dtype != RAD_BF16 && A->dtype != RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);

    long long N = cdna_geti_or(a, "N", cdna_dim(B, 0));
    long long K = cdna_geti_or(a, "K", cdna_dim(B, 1));
    if (N <= 0 || K <= 0 || (K % 8) != 0) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(B) < N * K || !cdna_contig(B)) return CDNA_NO(RAD_E_STRIDE);

    long long M = 0, ma = 0;
    const long long y_ld = cdna_rows_pitch(Y, N, &M);
    const long long a_ld = cdna_rows_pitch(A, K, &ma);
    if (y_ld < 0 || a_ld < 0 || (a_ld % 8) != 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || ma < M) return CDNA_NO(RAD_E_SHAPE);
#if defined(RAD_CDNA2)
    const bool wide_rowsplit = A->dtype == RAD_BF16 && cdna2_wide_rowsplit(M, N, K);
    if (M > 16 && !wide_rowsplit) return CDNA_NO(RAD_E_SHAPE);
#else
    if (M > 16) return CDNA_NO(RAD_E_SHAPE);
#endif
    if (!cdna_aligned(cdna_p(A), 16) || !cdna_aligned(cdna_p(B), 16)) return CDNA_NO(RAD_E_ALIGN);

    CdnaGemmCfg cfg;
    cdna_cfg_gemm(a, &cfg);
    const int f16 = (A->dtype == RAD_F16);
    const int nt  = cfg.nt ? 1 : 0;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

#if defined(RAD_CDNA2)
    // A workgroup per output also wins for B1 at the measured shared gate/up
    // and QSA indexer widths with K=2048.
    static const bool wide_b1_rowsplit = [] {
        const char* value = std::getenv("RADIANCE_CDNA2_B1_ROWSPLIT");
        return value && std::strcmp(value, "1") == 0;
    }();
    const bool rowsplit = N < 512 || wide_rowsplit ||
        (wide_b1_rowsplit && !f16 && M == 1 && K == 2048 && (N == 512 || N == 640));
    // Narrow decode and verify keep one workgroup per output channel to expose
    // enough parallelism. The BF16 row-split kernel widens directly to FP32 for FMA.
    if (!f16 && !rowsplit) {
        cdna2_small_bf16<false>(static_cast<const uint16_t*>(cdna_p(A)),
                               static_cast<const uint16_t*>(cdna_p(B)), cdna_p(Y),
                               (int)M, (int)N, (int)K, a_ld, y_ld, nt != 0, s);
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
#else
    const bool rowsplit = N < 512;
#endif
    if (rowsplit) {
#if defined(RAD_CDNA2)
        if (!f16 && M > 2 && M <= 16 && cdna2_gdn_ab(M, N, K)) {
            CDNA_KLAUNCH(gdn_ab_rowsplit, dim3(N, (M + 1) / 2), dim3(256), s,
                         (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B),
                         (uint16_t*)cdna_p(Y), (int)M, (int)K, a_ld, y_ld);
            return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
        }
#endif
#define LAUNCH_RS(MTV)                                                                       \
    do {                                                                                     \
        if (!f16) CDNA_KLAUNCH(CDNA_KNAME((gemm_rowsplit_kernel<MTV, 0>)), dim3((unsigned)N, (M + MTV - 1) / MTV), dim3(256), s, \
                               (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B),       \
                               (uint16_t*)cdna_p(Y), (int)M, (int)N, (int)K, a_ld, y_ld);    \
        else      CDNA_KLAUNCH(CDNA_KNAME((gemm_rowsplit_kernel<MTV, 1>)), dim3((unsigned)N), dim3(256), s, \
                               (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B),       \
                               (uint16_t*)cdna_p(Y), (int)M, (int)N, (int)K, a_ld, y_ld);    \
    } while (0)
        if      (M == 1) LAUNCH_RS(1);
        else if (M <= 2) LAUNCH_RS(2);
        else if (M <= 4) LAUNCH_RS(4);
        else if (M <= 8) LAUNCH_RS(8);
        else             LAUNCH_RS(16);
#undef LAUNCH_RS
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }

#define LAUNCH_M16(MTV, F16V, NTV)                                                           \
    do {                                                                                     \
        const dim3 grid((unsigned)((N + 15) / 16)), block(kBlockThreads);                    \
        CDNA_KLAUNCH(CDNA_KNAME((gemm_skinny_bf16_kernel<MTV, F16V, NTV>)), grid, block, s,  \
                     (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B),                 \
                     (uint16_t*)cdna_p(Y), (int)M, (int)N, (int)K, a_ld, y_ld);              \
    } while (0)
#define LAUNCH_M16_MT(MTV)                                                                   \
    do {                                                                                     \
        if (!f16) { if (nt) LAUNCH_M16(MTV, 0, 1); else LAUNCH_M16(MTV, 0, 0); }             \
        else      { if (nt) LAUNCH_M16(MTV, 1, 1); else LAUNCH_M16(MTV, 1, 0); }             \
    } while (0)
    if      (M == 1) LAUNCH_M16_MT(1);
    else if (M <= 2) LAUNCH_M16_MT(2);
    else if (M <= 4) LAUNCH_M16_MT(4);
    else if (M <= 8) LAUNCH_M16_MT(8);
    else             LAUNCH_M16_MT(16);
#undef LAUNCH_M16_MT
#undef LAUNCH_M16
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

#if defined(RAD_CDNA2)
extern "C" int cdna_rad_gdn_input_ab_bf16(const RadArgs* a, RadStream stream)
{
    const RadTensor* A = cdna_opt(a, 0);
    const RadTensor* W = cdna_opt(a, 1);
    const RadTensor* Wab = cdna_opt(a, 2);
    const RadTensor* Y = cdna_opt(a, 3);
    const RadTensor* Yab = cdna_opt(a, 4);
    if (!cdna_p(A) || !cdna_p(W) || !cdna_p(Wab) || !cdna_p(Y) || !cdna_p(Yab))
        return CDNA_NO(RAD_E_INVAL);
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Wab->dtype != RAD_BF16 ||
        Y->dtype != RAD_BF16 || Yab->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "N", 0);
    const long long ab_n = cdna_geti_or(a, "ab_n", 0);
    const long long k = cdna_geti_or(a, "K", 0);
    if (n < 512 || n > INT32_MAX - 16 || ab_n < 5 || ab_n >= 512 ||
        k <= 0 || k > INT32_MAX - 2048 || k % 8 != 0 ||
        cdna_numel(W) < n * k || cdna_numel(Wab) < ab_n * k)
        return CDNA_NO(RAD_E_SHAPE);
    long long m = 0, ma = 0, mab = 0;
    const long long lda = cdna_rows_pitch(A, k, &ma);
    const long long ldy = cdna_rows_pitch(Y, n, &m);
    const long long ldy_ab = cdna_rows_pitch(Yab, ab_n, &mab);
    if (lda < k || lda % 8 != 0 || ldy < n || ldy_ab < ab_n ||
        !cdna_contig(W) || !cdna_contig(Wab))
        return CDNA_NO(RAD_E_STRIDE);
    if (m < 1 || m > INT32_MAX || ma < m || mab != m) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(A), 16) || !cdna_aligned(cdna_p(W), 16) ||
        !cdna_aligned(cdna_p(Wab), 16) || !cdna_aligned(cdna_p(Y), 2) ||
        !cdna_aligned(cdna_p(Yab), 2))
        return CDNA_NO(RAD_E_ALIGN);

    const auto* input = static_cast<const uint16_t*>(cdna_p(A));
    const auto* weight = static_cast<const uint16_t*>(cdna_p(W));
    const auto* weight_ab = static_cast<const uint16_t*>(cdna_p(Wab));
    auto* y = static_cast<uint16_t*>(cdna_p(Y));
    auto* y_ab = static_cast<uint16_t*>(cdna_p(Yab));
    CdnaGemmCfg cfg;
    cdna_cfg_gemm(a, &cfg);
    const auto s = (hipStream_t)(uintptr_t)stream;
    launch_gdn_input_ab(input, weight, weight_ab, y, y_ab, m, n, ab_n, k,
                        lda, ldy, ldy_ab, cfg.nt != 0, s);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
#endif

extern "C" int cdna_rad_gemm_nt_bias(const RadArgs* a, RadStream stream)
{
    const RadTensor* A = cdna_opt(a, 0);
    const RadTensor* W = cdna_opt(a, 1);
    const RadTensor* B = cdna_opt(a, 2);
    const RadTensor* R = cdna_opt(a, 3);
    const RadTensor* Y = cdna_opt(a, 4);
    if (!A || !W || !B || !Y) return CDNA_NO(RAD_E_INVAL);
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    if (B->dtype != RAD_F32 && B->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    const bool has_res = (R && R->data != nullptr);
    if (has_res && R->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_contig(W) || !cdna_contig(B)) return CDNA_NO(RAD_E_STRIDE);

    const char* act_s = cdna_gets(a, "act");
    int act = 0;
    if (act_s && *act_s) {
        if      (!std::strcmp(act_s, "gelu"))      act = 1;
        else if (!std::strcmp(act_s, "gelu_tanh")) act = 2;
        else if (!std::strcmp(act_s, "lrelu"))     act = 3;
        else if (!std::strcmp(act_s, "mish"))      act = 4;
        else if (!std::strcmp(act_s, "sigmoid"))   act = 5;
        else if (!std::strcmp(act_s, "lrelu001"))  act = 6;
        else if (std::strcmp(act_s, "none") != 0)  return CDNA_NO(RAD_E_SCHEMA);
    }
    const char* dt = cdna_gets(a, "dtype");
    if (dt && *dt && std::strcmp(dt, "bf16") != 0) return CDNA_NO(RAD_E_DTYPE);

    const long long K = cdna_geti_or(a, "K", cdna_dim(W, (int)W->rank - 1));
    const long long N = cdna_geti_or(a, "N", K > 0 ? cdna_numel(W) / K : 0);
    if (K <= 0 || N <= 0 || cdna_numel(W) < N * K || cdna_numel(B) < N)
        return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, ma = 0, mw = 0, mr = 0;
    const long long ldc = cdna_rows_pitch(Y, N, &M);
    const long long lda = cdna_rows_pitch(A, K, &ma);
    const long long ldw = cdna_rows_pitch(W, K, &mw);
    const long long ldr = has_res ? cdna_rows_pitch(R, N, &mr) : 0;
    if (ldc < 0 || lda < 0 || ldw < 0 || ldr < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || ma < M || mw < N || (has_res && mr < M)) return CDNA_NO(RAD_E_SHAPE);

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const bool t128 = M >= 64 && K % 8 == 0 && lda % 8 == 0 && ldw % 8 == 0 &&
                      !((uintptr_t)cdna_p(A) & 15) && !((uintptr_t)cdna_p(W) & 15);
    if (t128) {
        /* 64-row tiles when 128-row ones leave the 120 CUs under two blocks each (SDXL's M 2048,
         * N 1280), as cdna_vocab_bf16's gemm_launch. */
        const long long nb128 = ((N + 127) / 128) * ((M + 127) / 128);
#define CDNA_T128(BMV)                                                                              \
        CDNA_KLAUNCH(gemm_nt_bias_t128_kernel<BMV>,                                                 \
                     dim3((unsigned)((N + 127) / 128), (unsigned)((M + (BMV) - 1) / (BMV))), dim3(256), s, \
                     (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(W), cdna_p(B),            \
                     has_res ? (const uint16_t*)cdna_p(R) : nullptr, (uint16_t*)cdna_p(Y),         \
                     (int)M, (int)N, (int)K, lda, ldw, ldc, ldr,                                   \
                     act, (B->dtype == RAD_F32) ? 1 : 0, has_res ? 1 : 0)
        if (nb128 < 240) CDNA_T128(64);
        else             CDNA_T128(128);
#undef CDNA_T128
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64)), block(kBlockThreads);
    CDNA_KLAUNCH(gemm_nt_bias_mfma_kernel, grid, block, s,
                 (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(W), cdna_p(B),
                 has_res ? (const uint16_t*)cdna_p(R) : nullptr, (uint16_t*)cdna_p(Y),
                 (int)M, (int)N, (int)K, lda, ldw, ldc, ldr,
                 act, (B->dtype == RAD_F32) ? 1 : 0, has_res ? 1 : 0);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
