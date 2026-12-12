/* cdna_shapes.cpp -- libcdna RadShapeFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_shapes.h; only the CDNA-specific
 * shape hooks (dense/cross attention, i8g/dequant, and fp8a8f32/i8a8 GEMMs) live below.
 */

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "cdna_plugin.h"
#include "rad_sample.h"
#ifdef RAD_CDNA2
#include "rad_cdna2_moe_limits.h"
#include "cdna2_attn_kv.h"
#include "cdna2_qsa.h"
#endif

static inline const char* cdna_pgets(const RadParam* p, int n_p, const char* k)
{
    return rad_param_gets(p, n_p, k, nullptr);
}

#define RAD_SHAPES_PFX    cdna
#define RAD_SHAPES_UPFX   CDNA
#define RAD_SHAPES_IS_R4D 0

#include "rad_gpu_shapes.h"

namespace {

inline int64_t cdna_scale_groups(int64_t n, int64_t group)
{
    if (n <= 0) return 0;
    if (group <= 0) return 1;
    return (n + group - 1) / group;
}

}  // namespace

extern "C" {

#ifdef RAD_CDNA2
int cdna2_shape_qsa_work_bkey_tail(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t m = pi(p, n_p, "M", 0), n = pi(p, n_p, "n", 0);
    const int64_t ring = pi(p, n_p, "ring", 0), seqs = pi(p, n_p, "seqs", 1);
    const int64_t work = pi(p, n_p, "work", 0);
    if (m <= 0 || (n != 128 && n != 256) || pi(p, n_p, "ratio", 0) != 4 ||
        ring < 4 || seqs <= 0 || work < seqs) return RAD_E_UNSUPPORTED;
    // Synthetic sequences have independent writable pages and tail slots.
    const int64_t span = 1 + (m - 1) / seqs;
    const int64_t blocks = 1 + (span - 1) / 4;
    auto pos = opd_idx(m, 0, span, -1, RAD_OPD_F_IDX_SEQ_POS);
    pos.fill_chunk = seqs;
    const char* mode = cdna_pgets(p, n_p, "mode");
    const bool mc = mode && (!std::strcmp(mode, "mrope") || !std::strcmp(mode, "imrope"));
    const RadOpdDesc list[] = {
        opd(RAD_BF16, m, n),
        pos,
        opd_idx(seqs + 1, 0, m + 1, -1, RAD_OPD_F_IDX_CU),
        opd(RAD_BF16, seqs, 1, ring, n),
        opd_idx(seqs, 1, seqs, -1, RAD_OPD_F_IDX_UNIQUE),
        opd_idx(seqs, blocks, blocks * seqs, -1, RAD_OPD_F_IDX_UNIQUE),
        opd(RAD_F32, n),
        mc ? opd_idx(3, m, span) : opd_none(),
        opd(RAD_I32, work),
        mc ? opd(RAD_I32, work, 3) : opd(RAD_I32, work),
        opd(RAD_I32, seqs),
        opd(RAD_BF16, blocks * seqs, n),
    };
    RAD_SHAPE_PICK(list);
}

int cdna2_shape_gemm_packed_silu(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t m = pi(p, n_p, "M", 0), n = pi(p, n_p, "N", 0), k = pi(p, n_p, "K", 0);
    if (m <= 0 || m > 16 * 65535 || n <= 0 || n > INT32_MAX || n % 32 || k != 2048 ||
        dt_par(p, n_p, "dtype") != RAD_BF16)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(RAD_BF16, m, k), opd(RAD_BF16, n, k), opd(RAD_BF16, m, n / 2) };
    RAD_SHAPE_PICK(list);
}

int cdna2_shape_logits_packed(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int rc = cdna_shape_gemm_nt(p, n_p, operand, out);
    if (rc == RAD_OK && operand == 2) out->dtype = RAD_F32;
    return rc;
}

int cdna2_shape_attn_kv(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t m = pi(p, n_p, "M", 0), n = pi(p, n_p, "N", 0), k = pi(p, n_p, "K", 0);
    if (m < 1 || m > 16 * 65535 || k != 2048 || n < 16 || n > 8192 || n % 16 ||
        (m <= 16 && n >= 512) || dt_act(p, n_p, "dtype") != RAD_BF16)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {opd(RAD_BF16, m, k), opd(RAD_BF16, n, k), opd(RAD_BF16, n, k),
                               opd(RAD_BF16, m, n), opd(RAD_BF16, m, n)};
    RAD_SHAPE_PICK(list);
}

int cdna_shape_gdn_input_ab(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t m = pi(p, n_p, "M", 0), n = pi(p, n_p, "N", 0), k = pi(p, n_p, "K", 0);
    const int64_t ab_n = pi(p, n_p, "ab_n", 0);
    if (m < 1 || m > INT32_MAX || n < 512 || ab_n < 5 || ab_n >= 512 || k <= 0 || k % 8 != 0 ||
        dt_act(p, n_p, "dtype") != RAD_BF16)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd(RAD_BF16, m, k),
        opd(RAD_BF16, n, k),
        opd(RAD_BF16, ab_n, k),
        opd(RAD_BF16, m, n),
        opd(RAD_BF16, m, ab_n),
    };
    RAD_SHAPE_PICK(list);
}

int cdna_shape_moe_gemm_silu(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = pi(p, n_p, "M", 0), N = pi(p, n_p, "N", 0), K = pi(p, n_p, "K", 0);
    const int64_t ne = pi(p, n_p, "n_expert", 0), top_k = pi(p, n_p, "top_k", 0);
    const char* order = cdna_pgets(p, n_p, "a_order");
    if (M < 1 || M > rad::cdna2::kMoeSiluMaxRows ||
        N != 1024 || K != 2048 || top_k != 8 || (ne != 64 && ne != 128) ||
        !order || std::strcmp(order, "token") != 0 || dt_act(p, n_p, "dtype") != RAD_BF16)
        return RAD_E_UNSUPPORTED;
    const int64_t slots = M * top_k;
    const RadOpdDesc list[] = {
        opd(RAD_BF16, M, K),
        opd(RAD_BF16, ne, N, K),
        opd_idx(slots, 0, slots, -1, RAD_OPD_F_IDX_UNIQUE),
        opd_idx(ne + 1, 0, slots + 1, -1, RAD_OPD_F_IDX_PREFIX),
        opd(RAD_BF16, slots, N / 2),
    };
    RAD_SHAPE_PICK(list);
}
#endif

int cdna_shape_attn_dense(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M   = pi(p, n_p, "M", 0);
    const int64_t hd  = pi(p, n_p, "head_dim", 0);
    const int64_t gqa = pi(p, n_p, "gqa", 1);
    if (M <= 0 || hd <= 0 || gqa <= 0) return RAD_E_UNSUPPORTED;
    if (pi(p, n_p, "cu_div", 1) != 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t S = 1;
    const RadOpdDesc list[] = {
        opd(D, M, gqa, hd),
        opd(D, M, 1, hd),
        opd(D, M, 1, hd),
        opd_idx(S + 1, 0, 0, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd(D, M, gqa, hd)
    };
    RAD_SHAPE_PICK(list);
}

int cdna_shape_attn_cross(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M   = pi(p, n_p, "M", 0);
    const int64_t hd  = pi(p, n_p, "head_dim", 0);
    const int64_t gqa = pi(p, n_p, "gqa", 1);
    if (M <= 0 || hd <= 0 || gqa <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t S = 1;
    const RadOpdDesc list[] = {
        opd(D, M, gqa, hd),
        opd(D, M, 1, hd),
        opd(D, M, 1, hd),
        opd_idx(S + 1, 0, 0, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd_idx(S + 1, 0, 0, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd(D, M, gqa, hd)
    };
    RAD_SHAPE_PICK(list);
}

int cdna_shape_quant_act_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t M = pi(p, n_p, "M", 0), n = pi(p, n_p, "n", 0);
    const int64_t ng = cdna_scale_groups(n, pi(p, n_p, "group", 0));
    const RadOpdDesc list[] = {
        opd(D, M, n), opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng)
    };
    RAD_SHAPE_PICK(list);
}

int cdna_shape_dequant(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = pi(p, n_p, "M", 0), n = pi(p, n_p, "n", 0);
    const int64_t g = pi(p, n_p, "group", 0);
    const uint32_t qd = rad_dtype_parse(cdna_pgets(p, n_p, "dtype"));
    const uint32_t Q  = qd == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_I8 : qd;
    const RadOpdDesc list[] = {
        opd(Q, M, n),
        in_unit(opd((uint32_t)RAD_F32, M, cdna_scale_groups(n, g))),
        opd((uint32_t)RAD_BF16, M, n)
    };
    RAD_SHAPE_PICK(list);
}

int cdna_shape_gemm_nt_q_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = pi(p, n_p, "M", 0), N = pi(p, n_p, "N", 0), K = pi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    int64_t group = pi(p, n_p, "group", 0);
    if (group <= 0) group = CDNA_FP8_BLOCK;
    const int64_t kb = (K + group - 1) / group, nb = (N + group - 1) / group;
    const char* q = cdna_pgets(p, n_p, "dtype");
    const bool i8a8 = q && !std::strcmp(q, "i8a8");
    const bool a8   = q && (!std::strcmp(q, "fp8a8") || !std::strcmp(q, "fp8a8f32") || i8a8);
    const RadOpdDesc list[] = {
        opd(i8a8 ? (uint32_t)RAD_I8 : (a8 ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16), M, K),
        a8 ? in_unit(opd((uint32_t)RAD_F32, M, kb)) : opd_none(),
        opd(i8a8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3, N, K),
        in_unit(opd((uint32_t)RAD_F32, i8a8 ? N : nb, kb)),
        opd((uint32_t)RAD_BF16, M, N),
        opd_none(),
        opd_none(),
    };
    RAD_SHAPE_PICK(list);
}

int cdna_shape_gemm_nt_q_i8a8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = pi(p, n_p, "M", 0), N = pi(p, n_p, "N", 0), K = pi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    int64_t group = pi(p, n_p, "group", 0);
    if (group <= 0) group = CDNA_I8_GROUP;
    if (K % group) return RAD_E_UNSUPPORTED;
    const int64_t kb = K / group;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_I8, M, K),
        in_unit(opd((uint32_t)RAD_F32, M, kb)),
        opd((uint32_t)RAD_I8, N, K),
        in_unit(opd((uint32_t)RAD_BF16, N, kb)),
        opd((uint32_t)RAD_BF16, M, N),
        opd_none(),
        opd_none(),
    };
    RAD_SHAPE_PICK(list);
}

}  // extern "C"
