/* gdn_conv_recurrent_update for AMD CDNA. The regular path stages BF16 q, k and v in scratch
 * between the convolution and recurrence. CDNA2 uses a single launch for the Qwen4 TP2/TP4
 * decode shape with one token per sequence, where the rounded operands stay in LDS. */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include <algorithm>

#include "cdna_plugin.h"
#include "cdna_args.h"

#if defined(RAD_CDNA2)
#include "cdna2_variants.h"

int cdna_try_gdn_conv_recurrent_direct(const RadArgs*, const RadArgs*, RadStream, const RadArgs*);
#endif

namespace {
/* Staging columns a row: 2 Hg head_k + Hv head_v, Hg <= Hv. */
long long stage_cols(const RadParam* p, int n_p)
{
    const long long K  = rad_param_getdim(p, n_p, "head_k", 128);
    const long long V  = rad_param_getdim(p, n_p, "head_v", 128);
    const long long Hv = rad_param_getdim(p, n_p, "n_head_v", 64);
    return 2 * (Hv > 0 ? Hv : 64) * (K > 0 ? K : 128) + (Hv > 0 ? Hv : 64) * (V > 0 ? V : 128);
}
}  // namespace

extern "C" int64_t cdna_rad_gdn_conv_recurrent_update_scratch(const RadArgs* a)
{
    const RadParam* p = a ? a->p : nullptr;
    const int n_p = a ? a->n_p : 0;
    const int64_t q_len = rad_param_getdim(p, n_p, "q_len", 1024);
    const int64_t max_tokens = rad_param_geti(p, n_p, "max_batch_tokens", 0);
    const int64_t rows = std::max(q_len > 0 ? q_len : int64_t(1024), max_tokens);
    const int64_t cols = stage_cols(p, n_p);
    constexpr int64_t elt_bytes = sizeof(uint16_t);
    if (cols <= 0 || rows > (INT64_MAX - 256) / elt_bytes / cols) return RAD_E_SHAPE;
    return rows * cols * elt_bytes + 256;
}

static int gdn_conv_recurrent_update(const RadArgs* a, RadStream stream, [[maybe_unused]] bool prefetch)
{
    if (!a || a->n_t < 16) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* x = cdna_opt(a, 0);
    const RadTensor* o = cdna_opt(a, 15);
    if (!x || !o || o->rank != 3 || x->rank < 2) return CDNA_NO(RAD_E_SHAPE);
    if (x->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    const long long K = cdna_geti_or(a, "head_k", 0), V = cdna_geti_or(a, "head_v", 0);
    const long long T = o->shape[0], Hv = o->shape[1];
    if (K <= 0 || V <= 0 || T <= 0 || Hv <= 0 || o->shape[2] != V) return CDNA_NO(RAD_E_SHAPE);
    const long long conv_dim = x->shape[x->rank - 1];
    if (conv_dim <= Hv * V || (conv_dim - Hv * V) % (2 * K)) return CDNA_NO(RAD_E_SHAPE);
    const long long Hg = (conv_dim - Hv * V) / (2 * K);

    const long long nq = T * Hg * K, nv = T * Hv * V;
    const int64_t need = (2 * nq + nv) * 2;
    if (!a->scratch || a->scratch_bytes < need) return CDNA_NO(RAD_E_SHAPE);
    uint16_t* qb = (uint16_t*)a->scratch;
    uint16_t* kb = qb + nq;
    uint16_t* vb = kb + nq;
    auto stage = [&](uint16_t* d, long long h, long long w) {
        RadTensor t{};
        t.data = d; t.dtype = RAD_BF16; t.rank = 3;
        t.shape[0] = T; t.shape[1] = h; t.shape[2] = w;
        t.stride[0] = h * w; t.stride[1] = w; t.stride[2] = 1;
        return t;
    };
    const RadTensor tq = stage(qb, Hg, K), tk = stage(kb, Hg, K), tv = stage(vb, Hv, V);

    RadParam cp[4] = {};
    const char* ck[4] = { "q_len", "head_k", "head_v", "conv_width" };
    for (int i = 0; i < 4; ++i) {
        const RadParam* f = rad_param_find(a->p, a->n_p, ck[i]);
        if (!f) return CDNA_NO(RAD_E_INVAL);
        cp[i] = *f;
    }
    /* x, w, b, conv_state, state_idx (conv_idx), num_accepted, cu, q, k, v */
    RadTensor ct[10] = { a->t[0], a->t[1], a->t[2], a->t[3], a->t[4], a->t[11], a->t[12], tq, tk, tv };
    RadArgs ca = *a;
    ca.t = ct; ca.n_t = 10; ca.p = cp; ca.n_p = 4; ca.scratch = nullptr; ca.scratch_bytes = 0;
    /* q, k, v, a, b, A_log, dt_bias, state, state_idx, num_accepted, cu, z, norm_w, o, o_q, o_scale */
    RadTensor rt[16] = { tq, tk, tv, a->t[5], a->t[6], a->t[7], a->t[8], a->t[9], a->t[10],
                         a->t[11], a->t[12], a->t[13], a->t[14], a->t[15],
                         a->n_t > 16 ? a->t[16] : RadTensor{}, a->n_t > 17 ? a->t[17] : RadTensor{} };
    RadArgs ra = *a;
    ra.t = rt; ra.n_t = 16; ra.scratch = nullptr; ra.scratch_bytes = 0;
#if defined(RAD_CDNA2)
    // For several sequences the caller declares an exact q_len of one.
    const bool direct = T == 1 || (!prefetch && cdna_geti_or(a, "q_len", 0) == 1);
    if (direct && cdna2_variant_enabled(Cdna2Variant::GdnFusedB1)) {
        const int rc = cdna_try_gdn_conv_recurrent_direct(&ca, &ra, stream, prefetch ? a : nullptr);
        if (rc != RAD_E_UNSUPPORTED) return rc;
    }
#endif
    const int rc = cdna_rad_gdn_conv_update(&ca, stream);
    if (rc != RAD_OK) return rc;
    return cdna_rad_gdn_recurrent_update(&ra, stream);
}

extern "C" int cdna_rad_gdn_conv_recurrent_update(const RadArgs* a, RadStream stream)
{
    return gdn_conv_recurrent_update(a, stream, false);
}

#if defined(RAD_CDNA2)
extern "C" int cdna_rad_gdn_conv_recurrent_prefetch(const RadArgs* a, RadStream stream)
{
    return gdn_conv_recurrent_update(a, stream, true);
}
#endif
