/* QSA's key-side pass. One block per slot of the compact work list, with the same
 * list order and BF16 rounding points as the three libgeneric kernels. */
#include "cdna2_qsa.h"
#include "cdna_args.h"
#include "cdna2_chain.h"
#include "cdna_launch.h"
#include "../libgeneric/gen_common.h"
#include "rad_yarn.h"

#include <hip/hip_bf16.h>

namespace {

constexpr int kRatio = 4;

struct KeyPass {
    const __hip_bfloat16* k;
    const int32_t *pos, *cu;
    __hip_bfloat16* tail;
    const int32_t *sidx, *bt;
    const float* weight;
    const int32_t* rope;
    int32_t *page, *bpos, *nc;
    __hip_bfloat16* cache;
    int64_t k_ld, slot_ld, tail_ld, sidx_ld, bt_ld, bpos_ld, rope_ld, cache_ld;
    int64_t slots, pages, blocks;
    int rows, seqs, ring, rot, mode, sec[3];
    float eps, wadd, theta, scale;
    RadYarn yarn;
};

struct Item {
    int seq, t0, p0, first;
};

/* A completed block is gathered by offset from the first row. Check that
 * both endpoints name the contiguous span the scheduler supplied. */
__device__ __forceinline__ int block_end(const KeyPass& a, int t0, int t1)
{
    if (t0 < 0 || t1 <= t0 || t1 > a.rows) return 0;
    const int first = a.pos[t0], last = a.pos[t1 - 1];
    if (first < 0 || last < first || last - first != t1 - t0 - 1) return 0;
    return (int)(((unsigned)last + 1) / kRatio);
}

/* Each wave finds the same owner without an intermediate prefix buffer. Sequence s
 * contributes the blocks [pos[t0]/4, (pos[t1-1]+1)/4). Empty rows contribute none. */
__device__ __forceinline__ Item find_item(const KeyPass& a, int w)
{
    const int lane = threadIdx.x & 63;
    for (int base = 0; base < a.seqs; base += 64) {
        const int s = base + lane;
        const int t0 = s < a.seqs ? a.cu[s] : 0;
        const int t1 = s < a.seqs ? a.cu[s + 1] : 0;
        const int hi = block_end(a, t0, t1);
        const int p0 = hi ? a.pos[t0] : 0;
        const int count = max(0, hi - p0 / kRatio);
        int end = count;
#pragma unroll
        for (int offset = 1; offset < 64; offset *= 2) {
            const int prev = __shfl_up(end, offset, 64);
            if (lane >= offset) end += prev;
        }
        const auto owners = __ballot(end > w);
        if (owners) {
            const int src = __ffsll((long long)owners) - 1;
            const int b = p0 / kRatio + w - (end - count);
            return {base + src, __shfl(t0, src, 64), __shfl(p0, src, 64),
                    __shfl(b, src, 64) * kRatio};
        }
        w -= __shfl(end, 63, 64);
    }
    return {-1, 0, 0, 0};
}

__device__ __forceinline__ int rope_component(const KeyPass& a, int i)
{
    if (!a.rope || !a.mode) return 0;
    if (a.mode == 3) {
        if (i % 3 == 1 && i < 3 * a.sec[1]) return 1;
        if (i % 3 == 2 && i < 3 * a.sec[2]) return 2;
        return 0;
    }
    return i < a.sec[0] ? 0 : (i < a.sec[0] + a.sec[1] ? 1 : 2);
}

template<int N>
__device__ __forceinline__ void key_pass(const KeyPass& a)
{
    const int w = blockIdx.x;
    const int d = threadIdx.x;

    /* In parallel with each work item, the first 'seqs' workgroups service one
     * sequence each. An old key read here is at most ratio-1 positions behind
     * p0. Writing through p0 + ring - ratio cannot overwrite that slot. Wider
     * chunks use the separate tail store that QsaIndexer issues afterwards. */
    if (w < a.seqs) {
        const int t0 = a.cu[w], t1 = a.cu[w + 1];
        if (!d) a.nc[w] = block_end(a, t0, t1);
        if (t0 >= 0 && t1 > t0 && t1 <= a.rows && t1 - t0 <= a.ring - kRatio + 1) {
            const int slot = a.sidx[w * a.sidx_ld];
            if (slot >= 0 && slot < a.slots) {
                auto* tail = a.tail + slot * a.slot_ld;
                for (int t = t0; t < t1; ++t) {
                    const int p = a.pos[t];
                    if (p >= 0) tail[(p % a.ring) * a.tail_ld + d] = a.k[t * a.k_ld + d];
                }
            }
        }
    }

    const Item it = find_item(a, w);
    int page = -1, slot = -1;
    int bp[3]{};
    if (it.seq >= 0) {
        slot = a.sidx[it.seq * a.sidx_ld];
        const int block = it.first / kRatio;
        if (slot >= 0 && slot < a.slots && block < a.blocks)
            page = a.bt[it.seq * a.bt_ld + block];
        bp[0] = it.first;
        if (a.rope) {
#pragma unroll
            for (int c = 0; c < 3; ++c)
                bp[c] = it.first < it.p0 ? it.first + (a.rope[it.t0] - it.p0) :
                        a.rope[c * a.rope_ld + it.t0 + (it.first - it.p0)];
        }
    }
    if (!d) {
        a.page[w] = page;
        a.bpos[w * a.bpos_ld] = bp[0];
        if (a.rope) {
            a.bpos[w * a.bpos_ld + 1] = bp[1];
            a.bpos[w * a.bpos_ld + 2] = bp[2];
        }
    }
    if (page < 0 || page >= a.pages) return;

    /* Keep gen_qsa_block_key_bf16's four-token FP32 accumulation, BF16
     * mean, width-32 subwave reduction, sequential subwave sum and FP32 RoPE. */
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kRatio; ++j) {
        const int p = it.first + j;
        const auto* src = p < it.p0
            ? a.tail + slot * a.slot_ld + (p % a.ring) * a.tail_ld
            : a.k + (it.t0 + (p - it.p0)) * a.k_ld;
        sum += __bfloat162float(src[d]);
    }
    const float mean = __bfloat162float(__float2bfloat16(sum / (float)kRatio));
    __shared__ float red[N / 32], norm[N];
    const float ss = gen_wave_sum32(mean * mean);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < N / 32; ++i) total += red[i];
    const float inv = rsqrtf(total / (float)N + a.eps);
    norm[d] = mean * inv * (a.wadd + a.weight[d]);
    __syncthreads();

    float res = norm[d];
    if (d < a.rot) {
        const int half = a.rot / 2;
        const bool first = d < half;
        const int i = first ? d : d - half;
        const int component = rope_component(a, i);
        const int pos = component == 0 ? bp[0] : component == 1 ? bp[1] : bp[2];
        const float p = (float)pos / a.scale;
        const float freq = a.yarn.frequency(1.0f / powf(a.theta, (float)(2 * i) / (float)a.rot), i);
        float s, c;
        sincosf(p * freq, &s, &c);
        if (a.yarn.factor != 0.0f) { c *= a.yarn.magnitude; s *= a.yarn.magnitude; }
        const float pair = norm[first ? d + half : d - half];
        res = first ? (res * c - pair * s) : (pair * s + res * c);
    }
    a.cache[page * a.cache_ld + d] = __float2bfloat16(res);
}

template<int N, class Chain>
__global__ void __launch_bounds__(N) qsa_work_bkey_tail_kernel(KeyPass a)
{
    if constexpr (Chain::on) gen_chain_wait();
    key_pass<N>(a);
    if constexpr (Chain::on) gen_chain_done();
}

}  // namespace

extern "C" int cdna2_rad_qsa_work_bkey_tail(const RadArgs* args, RadStream stream)
{
    const auto* k = cdna_opt(args, 0);
    const auto* pos = cdna_opt(args, 1);
    const auto* cu = cdna_opt(args, 2);
    const auto* tail = cdna_opt(args, 3);
    const auto* sidx = cdna_opt(args, 4);
    const auto* bt = cdna_opt(args, 5);
    const auto* weight = cdna_opt(args, 6);
    const auto* rope = cdna_opt(args, 7);
    const auto* page = cdna_opt(args, 8);
    const auto* bpos = cdna_opt(args, 9);
    const auto* nc = cdna_opt(args, 10);
    const auto* cache = cdna_opt(args, 11);
    if (!k || !pos || !cu || !tail || !sidx || !bt || !weight || !page || !bpos || !nc || !cache)
        return CDNA_NO(RAD_E_INVAL);
    for (const auto* t : {pos, cu, sidx, bt, page, bpos, nc, rope})
        if (t && t->dtype != RAD_I32) return CDNA_NO(RAD_E_DTYPE);
    if (k->dtype != RAD_BF16 || tail->dtype != RAD_BF16 || cache->dtype != RAD_BF16 ||
        weight->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);

    const auto n = cdna_geti_or(args, "n", 0);
    const auto ring = cdna_geti_or(args, "ring", 0);
    const auto rot = cdna_geti_or(args, "rotary_dim", 0);
    const auto T = cdna_dim(k, 0), S = cdna_numel(cu) - 1, W = cdna_numel(page);
    if ((n != 128 && n != 256) || cdna_geti_or(args, "ratio", 0) != kRatio ||
        ring < kRatio || ring > INT32_MAX || rot < 0 || rot > n || rot % 2 ||
        T < 1 || T > INT32_MAX || S < 1 || W < S || W > INT32_MAX ||
        k->rank != 2 || k->shape[1] != n || cdna_numel(pos) < T ||
        tail->rank != 4 || tail->shape[1] != 1 || tail->shape[2] < ring || tail->shape[3] != n ||
        sidx->rank < 1 || sidx->shape[0] < S || bt->rank != 2 || bt->shape[0] < S ||
        cdna_numel(weight) < n || cdna_numel(nc) < S || cache->rank < 2 ||
        cache->shape[0] < 1 || cdna_numel(cache) / cache->shape[0] != n ||
        (rope && (rope->rank != 2 || rope->shape[0] < 3 || rope->shape[1] < T)) ||
        (bpos->rank != 1 && bpos->rank != 2) || bpos->shape[0] < W ||
        cdna_dim(bpos, 1) < (rope ? 3 : 1)) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_contig(pos) || !cdna_contig(cu) || !cdna_contig(weight) ||
        !cdna_contig(page) || !cdna_contig(nc) || tail->stride[3] != 1 ||
        tail->stride[2] < n || tail->stride[0] < (ring - 1) * tail->stride[2] + n ||
        cdna_row_pitch(k) < n || cdna_row_pitch(sidx) < 1 || cdna_row_pitch(bt) < bt->shape[1] ||
        cdna_row_pitch(cache) < n || cdna_row_pitch(bpos) < cdna_dim(bpos, 1) ||
        (rope && cdna_row_pitch(rope) < T)) return CDNA_NO(RAD_E_STRIDE);

    KeyPass a{};
    a.k = (const __hip_bfloat16*)k->data;
    a.pos = (const int32_t*)pos->data;
    a.cu = (const int32_t*)cu->data;
    a.tail = (__hip_bfloat16*)tail->data;
    a.sidx = (const int32_t*)sidx->data;
    a.bt = (const int32_t*)bt->data;
    a.weight = (const float*)weight->data;
    a.rope = (const int32_t*)cdna_p(rope);
    a.page = (int32_t*)page->data;
    a.bpos = (int32_t*)bpos->data;
    a.nc = (int32_t*)nc->data;
    a.cache = (__hip_bfloat16*)cache->data;
    a.k_ld = cdna_row_pitch(k);
    a.slot_ld = tail->stride[0];
    a.tail_ld = tail->stride[2];
    a.sidx_ld = cdna_row_pitch(sidx);
    a.bt_ld = cdna_row_pitch(bt);
    a.bpos_ld = cdna_row_pitch(bpos);
    a.rope_ld = rope ? cdna_row_pitch(rope) : 0;
    a.cache_ld = cdna_row_pitch(cache);
    a.slots = tail->shape[0];
    a.pages = cache->shape[0];
    a.blocks = bt->shape[1];
    a.rows = (int)T;
    a.seqs = (int)S;
    a.ring = (int)ring;
    a.rot = (int)rot;
    a.eps = (float)cdna_getf_or(args, "eps", 1e-6);
    a.wadd = (float)cdna_getf_or(args, "wadd", 1.0);
    a.theta = (float)cdna_getf_or(args, "theta", 10000.0);
    const double scale = cdna_getf_or(args, "scale", 1.0);
    a.scale = (float)scale != 0.0f ? (float)scale : 1.0f;
    a.yarn = rad_yarn_args(args);
    if (!rad_yarn_valid(a.yarn) || (a.yarn.factor != 0.0f && (!rot || scale != 1.0)))
        return CDNA_NO(RAD_E_INVAL);
    const char* mode = cdna_gets(args, "mode");
    if (mode && !std::strcmp(mode, "mrope")) a.mode = 2;
    else if (mode && !std::strcmp(mode, "imrope")) a.mode = 3;
    else if (mode && std::strcmp(mode, "neox")) return CDNA_NO(RAD_E_SCHEMA);
    int nsec = 0;
    for (const char* v = cdna_gets(args, "sections"); v && *v;) {
        char* end;
        const long x = std::strtol(v, &end, 10);
        if (end == v) break;
        if (x <= 0 || x > INT32_MAX || nsec >= 3) return CDNA_NO(RAD_E_SHAPE);
        a.sec[nsec++] = (int)x;
        v = end;
    }
    if (!nsec) a.mode = 0;

    auto launch = [&](auto tag) {
        using Chain = decltype(tag);
        if (n == 128)
            CDNA_KLAUNCH(CDNA_KNAME((qsa_work_bkey_tail_kernel<128, Chain>)),
                         dim3((unsigned)W), dim3(128), (hipStream_t)stream, a);
        else
            CDNA_KLAUNCH(CDNA_KNAME((qsa_work_bkey_tail_kernel<256, Chain>)),
                         dim3((unsigned)W), dim3(256), (hipStream_t)stream, a);
    };
    if (cdna2_chain_requested(args)) launch(r4dchain{});
    else launch(GenUnchained{});
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
