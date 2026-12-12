/* Native BF16 GEMM for small batches. The loader packs each 16-column tile,
 * then each pair of K=16 panels, so a lane loads both weight fragments in 16 bytes. */
#include "cdna2_mfma.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "cdna_plugin.h"

#include <climits>
#include <type_traits>

namespace {

constexpr int kTileN = 16;
constexpr int kPanelK = 16;
constexpr int kPairK = 2 * kPanelK;
constexpr int kLaneValues = 8;
constexpr int kPairValues = kWave * kLaneValues;
constexpr int kSmallRows = 4;
constexpr int kTileM = 16;
constexpr int kMaxGridRows = kTileM * 65535;
constexpr char kPackedLayout[] = "cdna2.bf16.pair16";

using WeightPair = uint32_t [[clang::ext_vector_type(4)]];

template <int Panel>
__device__ __forceinline__ cdna2_bf16x4 weight_panel(WeightPair pair)
{
    using Words = uint32_t [[clang::ext_vector_type(2)]];
    return __builtin_bit_cast(cdna2_bf16x4, Words{pair[2 * Panel], pair[2 * Panel + 1]});
}

template <bool NT>
__device__ __forceinline__ WeightPair load_weight_pair(const uint16_t* w)
{
    const auto* packed = reinterpret_cast<const WeightPair*>(w);
    if constexpr (NT) return __builtin_nontemporal_load(packed);
    else return *packed;
}

template <int Chains>
struct ActivationGroup {
    cdna2_bf16x4 first[Chains], second[Chains];
};

template <int Chains>
struct WeightGroup {
    WeightPair pairs[Chains];
};

template <int Chains>
struct OperandGroup {
    ActivationGroup<Chains> a;
    WeightGroup<Chains> w;
};

template <int Chains>
__device__ __forceinline__ ActivationGroup<Chains> load_activation(const uint16_t* x)
{
    ActivationGroup<Chains> group;
#pragma unroll
    for (int i = 0; i < Chains; ++i) {
        __builtin_memcpy(&group.first[i], x + i * kPairK, sizeof(group.first[i]));
        __builtin_memcpy(&group.second[i], x + i * kPairK + kPanelK, sizeof(group.second[i]));
    }
    return group;
}

template <int Chains, bool NT>
__device__ __forceinline__ WeightGroup<Chains> load_weights(const uint16_t* w)
{
    WeightGroup<Chains> group;
#pragma unroll
    for (int i = 0; i < Chains; ++i)
        group.pairs[i] = load_weight_pair<NT>(w + i * kPairValues);
    return group;
}

template <int Chains, bool NT>
__device__ __forceinline__ OperandGroup<Chains> load_operands(const uint16_t* x, const uint16_t* w)
{
    OperandGroup<Chains> group;
#pragma unroll
    for (int i = 0; i < Chains; ++i) {
        group.w.pairs[i] = load_weight_pair<NT>(w + i * kPairValues);
        __builtin_memcpy(&group.a.first[i], x + i * kPairK, sizeof(group.a.first[i]));
        __builtin_memcpy(&group.a.second[i], x + i * kPairK + kPanelK, sizeof(group.a.second[i]));
    }
    return group;
}

template <int Chains>
__device__ __forceinline__ void accumulate(const ActivationGroup<Chains>& a,
                                            const WeightGroup<Chains>& w,
                                            v4float (&sum)[Chains])
{
#pragma unroll
    for (int i = 0; i < Chains; ++i)
        sum[i] = cdna2_mfma_bf16(a.first[i], weight_panel<0>(w.pairs[i]), sum[i]);
#pragma unroll
    for (int i = 0; i < Chains; ++i)
        sum[i] = cdna2_mfma_bf16(a.second[i], weight_panel<1>(w.pairs[i]), sum[i]);
}

template <int Chains>
__device__ __forceinline__ v4float sum_chains(const v4float* values)
{
    if constexpr (Chains == 1) return values[0];
    else return sum_chains<Chains / 2>(values) + sum_chains<Chains / 2>(values + Chains / 2);
}

__device__ __forceinline__ void schedule_boundary()
{
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

template <typename Output, int Split, int Chains, bool NT, bool Banked, int MaxRows, int FixedK = 0>
__global__ void __launch_bounds__(Split * kWave)
packed_gemm(const uint16_t* __restrict__ a, const uint16_t* __restrict__ packed_w,
            Output* __restrict__ y, int m, int runtime_k, int64_t lda, int64_t ldy)
{
    const int k = FixedK ? FixedK : runtime_k;
    if constexpr (MaxRows == kTileM) {
        const int row_base = blockIdx.y * kTileM;
        a += int64_t(row_base) * lda;
        y += int64_t(row_base) * ldy;
        m = min(m - row_base, kTileM);
    }
    const int tid = threadIdx.x, lane = tid % kWave;
    const int rows4 = lane / kTileN, row_in = lane % kTileN;
    const int wave = tid / kWave;
    const int pairs = k / kPairK, chunk = (pairs + Split - 1) / Split;
    int pair = wave * chunk;
    const int end = min(pair + chunk, pairs);
    const auto* w = packed_w + int64_t(blockIdx.x) * pairs * kPairValues + lane * kLaneValues;
    const auto* x = a + (row_in < m ? row_in : 0) * lda + rows4 * 4;

    v4float chains[Chains]{};
    if (pair + Chains <= end) {
        if constexpr (Banked) {
            auto even = load_operands<Chains, NT>(x + pair * kPairK, w + int64_t(pair) * kPairValues);
            pair += Chains;
            // Two copies of the loop body alternate register banks instead of moving fragments.
#pragma nounroll
            for (; pair + 2 * Chains <= end; pair += 2 * Chains) {
                const auto odd = load_operands<Chains, NT>(x + pair * kPairK, w + int64_t(pair) * kPairValues);
                schedule_boundary();
                accumulate(even.a, even.w, chains);
                schedule_boundary();
                even = load_operands<Chains, NT>(x + (pair + Chains) * kPairK,
                                                  w + int64_t(pair + Chains) * kPairValues);
                schedule_boundary();
                accumulate(odd.a, odd.w, chains);
                schedule_boundary();
            }
            if (pair + Chains <= end) {
                const auto odd = load_operands<Chains, NT>(x + pair * kPairK, w + int64_t(pair) * kPairValues);
                schedule_boundary();
                accumulate(even.a, even.w, chains);
                schedule_boundary();
                even = odd;
                pair += Chains;
            }
            accumulate(even.a, even.w, chains);
        } else {
            auto weights = load_weights<Chains, NT>(w + int64_t(pair) * kPairValues);
            schedule_boundary();
            for (; pair + 2 * Chains <= end; pair += Chains) {
                const auto act = load_activation<Chains>(x + pair * kPairK);
                schedule_boundary();
                const auto next = load_weights<Chains, NT>(w + int64_t(pair + Chains) * kPairValues);
                schedule_boundary();
                accumulate(act, weights, chains);
                schedule_boundary();
                weights = next;
            }
            const auto act = load_activation<Chains>(x + pair * kPairK);
            accumulate(act, weights, chains);
            pair += Chains;
        }
    }
    v4float sum = sum_chains<Chains>(chains);
    for (; pair < end; ++pair) {
        const auto tail = load_operands<1, NT>(x + pair * kPairK, w + int64_t(pair) * kPairValues);
        sum = cdna2_mfma_bf16(tail.a.first[0], weight_panel<0>(tail.w.pairs[0]), sum);
        sum = cdna2_mfma_bf16(tail.a.second[0], weight_panel<1>(tail.w.pairs[0]), sum);
    }

    // Split waves own disjoint K ranges. Preserve their ordering when rounding to BF16.
    __shared__ float partial[Split][MaxRows * kTileN];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = rows4 * 4 + i;
        if (row < m) partial[wave][row * kTileN + row_in] = sum[i];
    }
    __syncthreads();
    if constexpr (MaxRows * kTileN <= Split * kWave) {
        const int row = tid / kTileN;
        if (row < m) {
            float v = partial[0][tid];
#pragma unroll
            for (int i = 1; i < Split; ++i) v += partial[i][tid];
            const int64_t offset = row * ldy + blockIdx.x * kTileN + tid % kTileN;
            if constexpr (std::is_same_v<Output, float>) y[offset] = v;
            else y[offset] = f32_to_bf16(v);
        }
    } else {
        // Two waves can have fewer threads than output elements at M>8.
        for (int index = tid; index < m * kTileN; index += Split * kWave) {
            float v = partial[0][index];
#pragma unroll
            for (int i = 1; i < Split; ++i) v += partial[i][index];
            const int64_t offset = index / kTileN * ldy + blockIdx.x * kTileN + index % kTileN;
            if constexpr (std::is_same_v<Output, float>) y[offset] = v;
            else y[offset] = f32_to_bf16(v);
        }
    }
}

// Keep both 16-row products in the same wave. They share the packed weight
// loads, but retain the two independent accumulation chains of each product.
// The split-K partials and the final sum are in the original order.
template <int Split, bool NT>
__global__ void __launch_bounds__(Split * kWave)
packed_gemm_two_tiles(const uint16_t* __restrict__ a, const uint16_t* __restrict__ packed_w,
                      uint16_t* __restrict__ y, int m, int64_t lda, int64_t ldy)
{
    static_assert(Split == 4 || Split == 8);
    constexpr int pairs = 2048 / kPairK / Split;
    constexpr int tile = kTileM * kTileN;
    const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
    const int first = blockIdx.y * (2 * kTileM);
    const int row_in = lane % kTileN, rows4 = lane / kTileN;
    const auto* w = packed_w + int64_t(blockIdx.x) * (2048 * kTileN) +
                    wave * pairs * kPairValues + lane * kLaneValues;

    v4float chains[2][2]{};
#pragma unroll
    for (int i = 0; i < pairs; i += 2) {
        const auto weights = load_weights<2, NT>(w + i * kPairValues);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int row = first + t * kTileM + row_in;
            const auto* x = a + (row < m ? row : first) * lda + rows4 * 4;
            const auto act = load_activation<2>(x + (wave * pairs + i) * kPairK);
            accumulate(act, weights, chains[t]);
        }
    }

    __shared__ float partial[2][Split][tile];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const auto sum = sum_chains<2>(chains[t]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            partial[t][wave][(4 * rows4 + i) * kTileN + row_in] = sum[i];
    }
    __syncthreads();
#pragma unroll
    for (int offset = 0; offset < 2 * tile; offset += Split * kWave) {
        const int index = offset + tid, row = first + index / kTileN;
        if (row < m) {
            const int t = index / tile, elem = index % tile;
            float v = partial[t][0][elem];
#pragma unroll
            for (int s = 1; s < Split; ++s) v += partial[t][s][elem];
            y[row * ldy + blockIdx.x * kTileN + row_in] = f32_to_bf16(v);
        }
    }
}

// Two lanes 16 apart need adjacent 4-element fragments in both halves of a
// K=32 pair. Each reads eight elements in one aligned load and trades the
// middle two fragments with its partner, preserving the MFMA operand order.
template <int Count>
__device__ __forceinline__ ActivationGroup<Count> paired_activation(const uint16_t* x, int g)
{
    using Half = uint32_t [[clang::ext_vector_type(2)]];
    ActivationGroup<Count> act;
    const int pos = (g & 2) * 4 + (g & 1) * 16;
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        const WeightPair v = *reinterpret_cast<const WeightPair*>(x + i * kPairK + pos);
        Half a{v[0], v[1]}, b{v[2], v[3]};
        Half remote = g & 1 ? a : b;
        remote[0] = __shfl_xor(remote[0], 16);
        remote[1] = __shfl_xor(remote[1], 16);
        act.first[i] = __builtin_bit_cast(cdna2_bf16x4, (g & 1) ? remote : a);
        act.second[i] = __builtin_bit_cast(cdna2_bf16x4, (g & 1) ? b : remote);
    }
    return act;
}

// Independent K panels can be issued together when each wave has a fixed,
// complete stripe. Even/odd chains and the split-wave sum retain their order.
template <int Split, int Chains, int Blocks, bool Fused>
__global__ void __launch_bounds__(Split * kWave)
packed_stripe(const uint16_t* __restrict__ a, const uint16_t* __restrict__ packed_w,
              uint16_t* __restrict__ y, int m, int n, int64_t lda, int64_t ldy)
{
    const int row_base = blockIdx.y * kTileM;
    const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
    const int rows4 = lane / kTileN, col = lane % kTileN;
    const int rows = min(m - row_base, kTileM);
    constexpr int pairs = Split * Blocks;
    constexpr int outputs = Fused ? 2 : 1;
    const auto* x = a + (row_base + (col < rows ? col : 0)) * lda +
                    wave * Blocks * kPairK;
    const auto* w = packed_w + (int64_t(blockIdx.x) * pairs + wave * Blocks) * kPairValues +
                    lane * kLaneValues;

    const auto act = paired_activation<Blocks>(x, rows4);
    WeightGroup<Blocks> wg[outputs];
#pragma unroll
    for (int h = 0; h < outputs; ++h)
        wg[h] = load_weights<Blocks, false>(w + int64_t(h * (n / (2 * kTileN))) * pairs * kPairValues);
    __shared__ float partial[outputs][Split][kTileM * kTileN];
#pragma unroll
    for (int h = 0; h < outputs; ++h) {
        v4float chains[Chains]{};
#pragma unroll
        for (int i = 0; i < Blocks; ++i) {
            auto& s = chains[i % Chains];
            s = cdna2_mfma_bf16(act.first[i], weight_panel<0>(wg[h].pairs[i]), s);
            s = cdna2_mfma_bf16(act.second[i], weight_panel<1>(wg[h].pairs[i]), s);
        }
        const auto sum = sum_chains<Chains>(chains);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            partial[h][wave][(rows4 * 4 + i) * kTileN + col] = sum[i];
    }
    __syncthreads();
#pragma unroll
    for (int index = tid; index < kTileM * kTileN; index += Split * kWave) {
        if (index < rows * kTileN) {
            uint16_t v[outputs];
#pragma unroll
            for (int h = 0; h < outputs; ++h) {
                float value = partial[h][0][index];
#pragma unroll
                for (int z = 1; z < Split; ++z) value += partial[h][z][index];
                v[h] = f32_to_bf16(value);
            }
            if constexpr (Fused) {
                const float gate = bf16_to_f32(v[0]);
                v[0] = f32_to_bf16((gate / (1.0f + expf(-gate))) * bf16_to_f32(v[1]));
            }
            y[(row_base + index / kTileN) * ldy + blockIdx.x * kTileN + col] = v[0];
        }
    }
}

template <int Split, int Chains, int MaxRows, typename Output>
void launch_geometry(bool nt, bool banked, const uint16_t* a, const uint16_t* w, Output* y,
                     int m, int n, int k, int64_t lda, int64_t ldy, hipStream_t stream)
{
    const dim3 grid(n / kTileN, (m + MaxRows - 1) / MaxRows), block(Split * kWave);
    const auto run = [&](auto streaming, auto banking) {
        CDNA_KLAUNCH(CDNA_KNAME((packed_gemm<Output, Split, Chains, decltype(streaming)::value,
                                            decltype(banking)::value, MaxRows>)),
                     grid, block, stream, a, w, y, m, k, lda, ldy);
    };
    const auto run_banking = [&](auto streaming) {
        if (banked) run(streaming, std::true_type{});
        else run(streaming, std::false_type{});
    };
    if (nt) run_banking(std::true_type{});
    else run_banking(std::false_type{});
}

bool valid_dims(int64_t n, int64_t k)
{
    return n > 0 && n <= INT_MAX && n % kTileN == 0 && k > 0 && k <= INT_MAX && k % kPairK == 0;
}

enum class Geometry { unsupported, split2_chains1, split2_chains2, split4_chains1,
                      split4_chains2, split4_chains4, split8_chains2 };

Geometry geometry(int64_t split, int64_t chains)
{
    if (split == 2 && chains == 1) return Geometry::split2_chains1;
    if (split == 2 && chains == 2) return Geometry::split2_chains2;
    if (split == 4 && chains == 1) return Geometry::split4_chains1;
    if (split == 4 && chains == 2) return Geometry::split4_chains2;
    if (split == 4 && chains == 4) return Geometry::split4_chains4;
    if (split == 8 && chains == 2) return Geometry::split8_chains2;
    return Geometry::unsupported;
}

int64_t config_value(const RadParam* p, int n_p, const RadParam* tuning, int n_tuning,
                     const char* key, const char* tuned_key, int64_t missing, int64_t fallback)
{
    const int64_t tuned = rad_param_geti(tuning, n_tuning, tuned_key, missing);
    return tuned != missing ? tuned : rad_param_geti(p, n_p, key, fallback);
}

Geometry geometry_for(const RadParam* p, int n_p, const RadParam* tuning, int n_tuning)
{
    const auto split = config_value(p, n_p, tuning, n_tuning, "mfma_split", "tune_split", 0, 4);
    const auto chains = config_value(p, n_p, tuning, n_tuning, "mfma_chains", "tune_chains", 0, 2);
    return geometry(split, chains);
}

int check_plane(int operand, const RadEncoding* enc, const int* sel,
                const RadTensor* planes, int n_planes)
{
    if (operand != 1) return RAD_E_UNSUPPORTED;
    if (!rad_enc_is(enc, "plain") || !rad_enc_valid(enc) || enc->plane[0].dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (!planes || !sel || n_planes != 1 || sel[0] != 0 || planes[0].rank != 2 ||
        !valid_dims(planes[0].shape[0], planes[0].shape[1]))
        return RAD_E_SHAPE;
    if (planes[0].dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!cdna_contig(planes)) return RAD_E_STRIDE;
    return RAD_OK;
}

int64_t weight_bytes(const RadTensor& plane)
{
    return plane.shape[0] * plane.shape[1] * int64_t(sizeof(uint16_t));
}

template <bool Inverse>
void permute(uint16_t* dst, const uint16_t* src, int64_t n, int64_t k)
{
    // Packed coordinates: [N tile][K panel pair][Wave64 lane][16-byte lane vector].
    const int64_t pairs = k / kPairK;
    for (int64_t col = 0; col < n; col += kTileN) {
        for (int64_t p = 0; p < pairs; ++p) {
            const int64_t tile = (col / kTileN * pairs + p) * kPairValues;
            for (int lane = 0; lane < kWave; ++lane) {
                const int64_t row = (col + lane % kTileN) * k;
                const int64_t k0 = p * kPairK + lane / kTileN * 4;
                for (int panel = 0; panel < 2; ++panel) {
                    const int64_t dense = row + k0 + panel * kPanelK;
                    const int64_t packed = tile + lane * kLaneValues + panel * 4;
                    if constexpr (Inverse) std::memcpy(dst + dense, src + packed, 4 * sizeof(uint16_t));
                    else std::memcpy(dst + packed, src + dense, 4 * sizeof(uint16_t));
                }
            }
        }
    }
}

}  // namespace

extern "C" int cdna2_layout_gemm_packed(const RadParam*, int, int operand, const RadEncoding* enc,
                                       const int* sel, const RadTensor* planes, int n_planes,
                                       RadLayout* out)
{
    const int st = check_plane(operand, enc, sel, planes, n_planes);
    if (st != RAD_OK) return st;
    if (!out) return RAD_E_INVAL;
    *out = {};
    out->tag = kPackedLayout;
    out->dtype = RAD_BF16;
    out->rank = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align = 16;
    out->bytes = weight_bytes(planes[0]);
    return RAD_OK;
}

extern "C" int cdna2_relayout_gemm_packed(const RadParam*, int, int operand, const RadEncoding* enc,
                                         const int* sel, const RadTensor* planes, int n_planes,
                                         void* dst, int64_t bytes)
{
    const int st = check_plane(operand, enc, sel, planes, n_planes);
    if (st != RAD_OK) return st;
    if (!dst || !planes[0].data || bytes < weight_bytes(planes[0])) return RAD_E_SHAPE;
    permute<false>(static_cast<uint16_t*>(dst), static_cast<const uint16_t*>(planes[0].data),
                   planes[0].shape[0], planes[0].shape[1]);
    return RAD_OK;
}

extern "C" int cdna2_unrelayout_gemm_packed(const RadParam*, int, int operand, const RadEncoding* enc,
                                           const int* sel, const void* src, int64_t bytes,
                                           const RadTensor* planes, int n_planes)
{
    const int st = check_plane(operand, enc, sel, planes, n_planes);
    if (st != RAD_OK) return st;
    if (!src || !planes[0].data || bytes < weight_bytes(planes[0])) return RAD_E_SHAPE;
    permute<true>(static_cast<uint16_t*>(planes[0].data), static_cast<const uint16_t*>(src),
                  planes[0].shape[0], planes[0].shape[1]);
    return RAD_OK;
}

extern "C" int cdna2_tune_gemm_packed(const RadParam* p, int n_p, const RadParam* tuning, int n_tuning)
{
    return geometry_for(p, n_p, tuning, n_tuning) != Geometry::unsupported;
}

namespace {

template <typename Output, bool Fused = false>
int launch_packed_gemm(const RadArgs* a, RadStream stream)
{
    const RadTensor* A = cdna_opt(a, 0);
    const RadTensor* W = cdna_opt(a, 1);
    const RadTensor* Y = cdna_opt(a, 2);
    if (!A || !W || !Y) return CDNA_NO(RAD_E_INVAL);
    constexpr auto out_dtype = std::is_same_v<Output, float> ? RAD_F32 : RAD_BF16;
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != out_dtype)
        return CDNA_NO(RAD_E_DTYPE);

    const int64_t n = cdna_geti_or(a, "N", cdna_dim(W, 0));
    const int64_t k = cdna_geti_or(a, "K", cdna_dim(W, 1));
    if (!valid_dims(n, k) || W->rank != 2 || W->shape[0] != n || W->shape[1] != k)
        return CDNA_NO(RAD_E_SHAPE);

    long long m = 0, ma = 0;
    if constexpr (Fused) {
        if (n % (2 * kTileN) || k != 2048 || A->rank != 2 || Y->rank != 2 ||
            A->shape[1] != k || Y->shape[1] != n / 2)
            return CDNA_NO(RAD_E_SHAPE);
    }
    const int64_t lda = cdna_rows_pitch(A, k, &ma);
    const int64_t width = Fused ? n / 2 : n;
    const int64_t ldy = cdna_rows_pitch(Y, width, &m);
    if (lda < k || lda % 8 != 0 || ldy < width || !cdna_contig(W)) return CDNA_NO(RAD_E_STRIDE);
    if (m < 1 || m > kMaxGridRows || ma < m) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(A->data, 16) || !cdna_aligned(W->data, 16) || !cdna_aligned(Y->data, alignof(Output)))
        return CDNA_NO(RAD_E_ALIGN);

    const int64_t nt = config_value(a->p, a->n_p, a->p, a->n_p, "nt", "tune_nt", -1, 1);
    const int64_t banked = config_value(a->p, a->n_p, a->p, a->n_p, "mfma_banked", "tune_banked", -1, 1);
    if ((nt != 0 && nt != 1) || (banked != 0 && banked != 1)) return CDNA_NO(RAD_E_INVAL);
    const auto* x = static_cast<const uint16_t*>(A->data);
    const auto* w = static_cast<const uint16_t*>(W->data);
    auto* y = static_cast<Output*>(Y->data);
    const auto hip_stream = static_cast<hipStream_t>(stream);
    const auto geometry = geometry_for(a->p, a->n_p, a->p, a->n_p);
    if constexpr (std::is_same_v<Output, uint16_t>) {
        const dim3 grid(width / kTileN, (m + kTileM - 1) / kTileM);
        if (Fused || (geometry == Geometry::split8_chains2 && !nt && !banked && k == 2048)) {
            CDNA_KLAUNCH(CDNA_KNAME((packed_stripe<8, 2, 8, Fused>)), grid, dim3(8 * kWave),
                         hip_stream, x, w, y, int(m), int(n), lda, ldy);
            return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
        }
        if (geometry == Geometry::split2_chains1 && !nt && banked && k == 256) {
            CDNA_KLAUNCH(CDNA_KNAME((packed_stripe<2, 1, 4, false>)), grid, dim3(2 * kWave),
                         hip_stream, x, w, y, int(m), int(n), lda, ldy);
            return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
        }
        // GDN QKVZ and output use different split counts and cache hints.
        // The canonical/packed choice and any explicit tuning still take precedence.
        if (k == 2048 && n == 6144 && m > kTileM && !nt && banked &&
            geometry == Geometry::split8_chains2) {
            CDNA_KLAUNCH(CDNA_KNAME((packed_gemm_two_tiles<8, false>)),
                         dim3(n / kTileN, (m + 31) / 32), dim3(8 * kWave), hip_stream,
                         x, w, y, int(m), lda, ldy);
            return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
        }
        if (k == 2048 && n == 2048 && m > kSmallRows && nt && !banked &&
            geometry == Geometry::split4_chains2) {
            if (m > 64) {
                CDNA_KLAUNCH(CDNA_KNAME((packed_gemm_two_tiles<4, true>)),
                             dim3(n / kTileN, (m + 31) / 32), dim3(4 * kWave), hip_stream,
                             x, w, y, int(m), lda, ldy);
            } else {
                CDNA_KLAUNCH(CDNA_KNAME((packed_gemm<uint16_t, 4, 2, true, false, kTileM, 2048>)),
                             dim3(n / kTileN, (m + 15) / 16), dim3(4 * kWave), hip_stream,
                             x, w, y, int(m), int(k), lda, ldy);
            }
            return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
        }
    }
    const auto run = [&](auto split, auto chains) {
        const auto run_rows = [&](auto rows) {
            launch_geometry<decltype(split)::value, decltype(chains)::value, decltype(rows)::value>(
                nt, banked, x, w, y, int(m), int(n), int(k), lda, ldy, hip_stream);
        };
        if (m <= kSmallRows) run_rows(std::integral_constant<int, kSmallRows>{});
        else run_rows(std::integral_constant<int, kTileM>{});
    };
    using Two = std::integral_constant<int, 2>;
    using Four = std::integral_constant<int, 4>;
    using Eight = std::integral_constant<int, 8>;
    using One = std::integral_constant<int, 1>;
    switch (geometry) {
        case Geometry::split2_chains1: run(Two{}, One{}); break;
        case Geometry::split2_chains2: run(Two{}, Two{}); break;
        case Geometry::split4_chains1: run(Four{}, One{}); break;
        case Geometry::split4_chains2: run(Four{}, Two{}); break;
        case Geometry::split4_chains4: run(Four{}, Four{}); break;
        case Geometry::split8_chains2: run(Eight{}, Two{}); break;
        case Geometry::unsupported: return CDNA_NO(RAD_E_INVAL);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" int cdna2_rad_gemm_packed(const RadArgs* a, RadStream stream)
{
    return launch_packed_gemm<uint16_t>(a, stream);
}

extern "C" int cdna2_rad_gemm_packed_silu(const RadArgs* a, RadStream stream)
{
    return launch_packed_gemm<uint16_t, true>(a, stream);
}

extern "C" int cdna2_rad_logits_packed(const RadArgs* a, RadStream stream)
{
    return launch_packed_gemm<float>(a, stream);
}
