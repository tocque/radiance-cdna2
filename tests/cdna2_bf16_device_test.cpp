/* BF16 projection, expert, router, gather and PLE history checks on gfx90a. */
#include "device_test_util.h"
#include "rad_plugin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <numeric>
#include <type_traits>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::tens;

#define CHECK(expr) do { \
    if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } \
} while (0)

constexpr uint16_t kBf16Sentinel = 0x7f7f;
constexpr float kF32Sentinel = -12345.0f;

std::vector<uint16_t> input(size_t count, uint32_t state, float scale = 1.0f)
{
    std::vector<uint16_t> v(count);
    for (auto& x : v) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const float value = (static_cast<int>(state >> 24) - 127) * (scale / 128.0f);
        x = rad_f32_to_bf16(value);
    }
    return v;
}

double dot(const uint16_t* a, const uint16_t* b, int k, double* norm = nullptr)
{
    double sum = 0.0, abs_sum = 0.0;
    for (int i = 0; i < k; ++i) {
        const double product = (double)rad_bf16_to_f32(a[i]) * rad_bf16_to_f32(b[i]);
        sum += product;
        abs_sum += std::fabs(product);
    }
    if (norm) *norm = abs_sum;
    return sum;
}

void close_bf16(uint16_t got, double want)
{
    CHECK(std::fabs(rad_bf16_to_f32(got) - want) <= 0.004 * std::fabs(want) + 0.002);
}

template <class T>
void write_exact(std::ofstream* file, const std::vector<T>& v)
{
    if (!file) return;
    file->write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
    CHECK(file->good());
}

void enqueue(const KernelPlugin& plugin, const char* name, std::initializer_list<RadTensor> tensors,
             std::initializer_list<RadParam> parameters, hipStream_t stream,
             const Device<int32_t>* scratch = nullptr)
{
    const auto* row = plugin.row(name);
    CHECK(row && row->launch);
    RadArgs args{};
    args.t = tensors.begin();
    args.n_t = tensors.size();
    args.p = parameters.begin();
    args.n_p = parameters.size();
    if (scratch) {
        args.scratch = scratch->p;
        args.scratch_bytes = scratch->n * sizeof(int32_t);
    }
    CHECK(row->launch(&args, stream) == RAD_OK);
}

void run(const KernelPlugin& plugin, const char* name, std::initializer_list<RadTensor> tensors,
         std::initializer_list<RadParam> parameters, hipStream_t stream, bool replay,
         const Device<int32_t>* scratch = nullptr)
{
    if (!replay) {
        enqueue(plugin, name, tensors, parameters, stream, scratch);
    } else {
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        hipcheck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture");
        enqueue(plugin, name, tensors, parameters, stream, scratch);
        hipcheck(hipStreamEndCapture(stream, &graph), "end capture");
        hipcheck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
        for (int rep = 0; rep < 3; ++rep) hipcheck(hipGraphLaunch(exec, stream), "replay");
        hipcheck(hipStreamSynchronize(stream), "finish replay");
        hipcheck(hipGraphExecDestroy(exec), "destroy replay");
        hipcheck(hipGraphDestroy(graph), "destroy graph");
    }
    hipcheck(hipStreamSynchronize(stream), "finish launch");
}

// Exercise both row-major scale groups and both sides of the GEMV and tiled cutovers.
// Small codes and dyadic scales make the scalar result independent of reduction order.
void draft_i8(const KernelPlugin& plugin, hipStream_t stream)
{
    for (int group : { 128, 256 }) {
        for (int m : { 1, 2, 4, 5, 8, 15, 16, 17, 31, 32, 48, 63, 64, 65, 96, 128,
                       129, 160, 192, 256, 512, 513 }) {
            const int groups = (m & 1) ? 5 : 8, k = group * groups, n = (m & 1) ? 137 : 256;
            const int lda = k + (m == 31 ? 3 : 16), ldy = n + 9;
            std::vector<int8_t> a(m * lda), b(n * k);
            std::vector<float> sa(m * groups);
            std::vector<uint16_t> sb(n * groups);
            uint32_t rng = 0x469bc7e1;
            auto code = [&] {
                rng = 1664525u * rng + 1013904223u;
                return (int8_t)((int)(rng >> 27) - 16);
            };
            std::generate(a.begin(), a.end(), code);
            std::generate(b.begin(), b.end(), code);
            for (size_t i = 0; i < sa.size(); ++i) sa[i] = (1 + i % 4) * 0.125f;
            for (size_t i = 0; i < sb.size(); ++i) sb[i] = rad_f32_to_bf16((1 + i % 7) * 0.0625f);
            const Device<int8_t> da(a), db(b);
            const Device<float> dsa(sa);
            const Device<uint16_t> dsb(sb), dy(std::vector<uint16_t>(m * ldy + 32, kBf16Sentinel));
            const char* name = group == 128
                ? (m <= 64 ? "gemm_nt_q_i8a8_m16" : "gemm_nt_q_i8a8_tiled")
                : (m <= 64 ? "gemm_nt_q_iq8r_m16" : "gemm_nt_q_iq8r_tiled");
            run(plugin, name, { tens(da.p, RAD_I8, { m, k }, { lda, 1 }),
                                tens(dsa.p, RAD_F32, { m, groups }), tens(db.p, RAD_I8, { n, k }),
                                tens(dsb.p, RAD_BF16, { n, groups }),
                                tens(dy.p, RAD_BF16, { m, n }, { ldy, 1 }) },
                { RAD_INT("M", m), RAD_INT("N", n), RAD_INT("K", k),
                  RAD_STR("dtype", "i8a8h"), RAD_INT("group", group) }, stream, false);
            const auto got = dy.get();
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    float ref = 0;
                    for (int g = 0; g < groups; ++g) {
                        int dot = 0;
                        for (int t = g * group; t < (g + 1) * group; ++t)
                            dot += a[i * lda + t] * b[j * k + t];
                        ref += dot * (sa[i * groups + g] * rad_bf16_to_f32(sb[j * groups + g]));
                    }
                    CHECK(got[i * ldy + j] == rad_f32_to_bf16(ref));
                }
                for (int j = n; j < ldy; ++j) CHECK(got[i * ldy + j] == kBf16Sentinel);
            }
            for (size_t i = m * ldy; i < got.size(); ++i) CHECK(got[i] == kBf16Sentinel);
        }
    }
}

// Hash against the committed token stream, independently of the device's rolling offsets.
void ple_history(const KernelPlugin& plugin, hipStream_t stream, int heads)
{
    using Tokens = std::vector<int32_t>;
    constexpr int eos = 248044, slots = 16, width = 2 + 3;
    const int ld = heads + 3;
    const std::vector<int64_t> mult{ 23703573157769LL, 20109073645365LL, 8052911324071LL };
    std::vector<int64_t> sizes{ 10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
        10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339 };
    sizes.resize(heads, 10000339);
    std::vector<int64_t> offsets(heads);
    std::exclusive_scan(sizes.begin(), sizes.end(), offsets.begin(), int64_t{0});
    const Device<int64_t> dm(mult), dv(sizes), dorigin(offsets);
    Tokens window(slots * width + 8, -17), accepted(slots, 1);
    const Device<int32_t> state(window);
    std::array<Tokens, slots> history;
    struct Row { int slot; bool cold; int keep; Tokens tok; }; // keep = 0 for prefill
    auto step = [&](const std::vector<Row>& batch, const Tokens& ahead = {}, int prefix = 0) {
        const bool verify = batch.front().keep != 0;
        const int n = (int)batch.size(), a = (int)ahead.size();
        Tokens tok(prefix, 7), cu{prefix}, idx, warm, acc;
        for (const Row& r : batch) {
            tok.insert(tok.end(), r.tok.begin(), r.tok.end());
            cu.push_back((int)tok.size());
            idx.push_back(r.slot);
            warm.push_back(!r.cold);
            acc.push_back(r.cold ? 1 : accepted[r.slot]);
        }
        const int m = cu.back();
        tok.insert(tok.end(), ahead.begin(), ahead.end());
        const Device<int32_t> dt(tok), dc(cu), di(idx), dh(warm), da(acc);
        Tokens ids(m * ld + 8, -1), hints(a * heads + 8, -1);
        const Device<int32_t> out(ids), next(hints);
        run(plugin, "ngram_ids_i32", {
                tens(dt.p, RAD_I32, { m + a }), tens(state.p, RAD_I32, { slots, width }),
                tens(dc.p, RAD_I32, { n + 1 }), tens(dm.p, RAD_I64, { 3 }),
                tens(dv.p, RAD_I64, { heads }), tens(dorigin.p, RAD_I64, { heads }),
                tens(di.p, RAD_I32, { n }), tens(dh.p, RAD_I32, { n }),
                verify ? tens(da.p, RAD_I32, { n }) : RadTensor{},
                tens(out.p, RAD_I32, { m, heads }, { ld, 1 }),
                a ? tens(next.p, RAD_I32, { a, heads }) : RadTensor{} },
            { RAD_INT("M", 1024), RAD_INT("heads", heads), RAD_INT("ngram", 3), RAD_INT("eos", eos) },
            stream, false);
        for (int i = 0; i < n; ++i) {
            const Row& r = batch[i];
            auto& hist = history[r.slot];
            if (r.cold) hist = { eos, eos };
            const size_t start = hist.size();
            for (int j = cu[i]; j < cu[i + 1] + (i == n - 1 ? a : 0); ++j) {
                const int x = tok[j], y = x == eos ? eos : hist.back();
                const int z = y == eos ? eos : hist[hist.size() - 2];
                const int64_t pair = x * mult[0] ^ y * mult[1], triple = pair ^ z * mult[2];
                int32_t* row = j < m ? &ids[j * ld] : &hints[(j - m) * heads];
                for (int h = 0; h < heads; ++h)
                    row[h] = (int32_t)(offsets[h] + (h < heads / 2 ? pair : triple) % sizes[h]);
                hist.push_back(x);
            }
            // Ahead rows never commit. Decode stores all candidate tails, even on first rejection.
            const auto end = hist.begin() + start + r.tok.size();
            std::copy(verify ? hist.begin() + start - 1 : end - 2, end, window.begin() + r.slot * width);
            hist.resize(start + (verify ? r.keep : r.tok.size()));
            accepted[r.slot] = verify ? r.keep : 1;
        }
        CHECK(out.get() == ids);
        CHECK(next.get() == hints);
        CHECK(state.get() == window);
    };
    Tokens prompt(513), tail(259);
    std::iota(prompt.begin(), prompt.end(), 100);
    std::iota(tail.begin(), tail.end(), 700);
    prompt[255] = tail[1] = eos;
    step({ { 15, true, 0, prompt } }, tail);
    // Prefill half of a mixed batch: cu starts past the decode rows, which must be untouched.
    step({ { 0, true, 0, { 0, 13 } }, { 15, false, 0, tail } }, {}, 4);
    int round = 0;
    for (int t : { 4, 4, 2, 1 }) {
        ++round;
        std::vector<Row> batch;
        for (int i = 0; i < slots; ++i) {
            const int s = (round + i) % slots;
            Tokens tokens(t);
            std::iota(tokens.begin(), tokens.end(), 1000 * round + 10 * s);
            if (round == 1 && s == 1) tokens[1] = eos;
            batch.push_back({ s, history[s].empty(), 1 + s % t, tokens });
        }
        step(batch);
    }
    step({ { 15, true, 0, { 42 } } }); // Recycle a warm slot for a new single-token prompt.
    step({ { 15, false, 1, { 0 } } });
}

void ple_ids(const KernelPlugin& plugin, hipStream_t stream)
{
    for (int heads : { 2, 4, 8, 14, 16, 18, 32, 34 }) ple_history(plugin, stream, heads);
}

template <typename T>
void dense(const KernelPlugin& plugin, hipStream_t stream, int m, int n, int k,
           bool out_of_f16 = false)
{
    constexpr bool logits = std::is_same_v<T, float>;
    constexpr T sentinel = logits ? static_cast<T>(kF32Sentinel) : static_cast<T>(kBf16Sentinel);
    const char* name = logits ? "logits_gemm_bf16" : m > 16 ? "gemm_nt_bf16_tiled" : "gemm_nt_bf16_m16";
    const int lda = k + 8, ldy = ((n + 7) & ~7) + 8;
    const auto a = input((size_t)m * lda, 6652, out_of_f16 ? 0x1p20f : 1.0f);
    const auto w = input((size_t)n * k, 5271, out_of_f16 ? 0x1p-20f : 1.0f);
    const Device<uint16_t> da(a), dw(w);
    const Device<T> dy(std::vector<T>((size_t)m * ldy + 16, sentinel));
    const auto launch = [&](bool replay) {
        run(plugin, name, { tens(da.p, RAD_BF16, { m, k }, { lda, 1 }),
                            tens(dw.p, RAD_BF16, { n, k }),
                            tens(dy.p, logits ? RAD_F32 : RAD_BF16, { m, n }, { ldy, 1 }) },
            { RAD_INT("M", m), RAD_INT(logits ? "n_vocab" : "N", n),
              RAD_INT(logits ? "n_embd" : "K", k), RAD_STR("dtype", "bf16") }, stream, replay);
    };
    launch(false);
    const auto got = dy.get();
    if (n < 4096) {
        launch(true);
        CHECK(dy.get() == got);
    }
    for (int i = 0; i < m; ++i) {
        // Sample large vocabulary rows while still checking the first/last column and row guards.
        const int stride = n > 4096 ? n / 63 : 1;
        for (int j = 0; ; j = std::min(n - 1, j + stride)) {
            double norm = 0.0;
            const double want = dot(a.data() + (size_t)i * lda, w.data() + (size_t)j * k, k, &norm);
            const auto value = got[(size_t)i * ldy + j];
            if constexpr (logits) CHECK(std::fabs(value - want) <= 5e-6 * norm + 1e-6);
            else close_bf16(value, want);
            if (j == n - 1) break;
        }
        for (int j = n; j < ldy; ++j) CHECK(got[(size_t)i * ldy + j] == sentinel);
    }
    for (size_t i = (size_t)m * ldy; i < got.size(); ++i) CHECK(got[i] == sentinel);
}

void skinny_projections(const KernelPlugin& plugin, hipStream_t stream)
{
    // Partial N tiles, pitched A and Y, a lone half-strip and longer K tails.
    for (int m : { 5, 8 }) {
        for (int k : { 8, 72, 128, 2048 }) {
            dense<float>(plugin, stream, m, 517, k, true);
            dense<uint16_t>(plugin, stream, m, 517, k, true);
        }
    }
}

template <typename T = uint16_t>
void packed_dense(const KernelPlugin& plugin, hipStream_t stream, int n, int k, int split,
                  int chains, bool nt, bool banked, int column_step = 1)
{
    constexpr bool logits = std::is_same_v<T, float>;
    constexpr T sentinel = logits ? static_cast<T>(kF32Sentinel) : static_cast<T>(kBf16Sentinel);
    const char* name = logits ? "logits_gemm_bf16_packed" : "gemm_nt_bf16_packed";
    const auto* row = plugin.row(name);
    CHECK(row && row->layout && row->relayout && row->unrelayout);

    auto weight = input((size_t)n * k, 8877, 0x1p-17f);
    const RadEncoding enc = rad_enc_plain(RAD_BF16);
    const RadTensor plane = tens(weight.data(), RAD_BF16, { n, k });
    const int sel = 0;
    const RadParam shape[] = { RAD_INT("N", n), RAD_INT("K", k) };
    RadLayout layout{};
    CHECK(row->layout(shape, 2, 1, &enc, &sel, &plane, 1, &layout) == RAD_OK);
    CHECK(layout.dtype == RAD_BF16 && layout.rank == 2);
    CHECK(layout.shape[0] == n && layout.shape[1] == k);
    CHECK(layout.bytes == (int64_t)(weight.size() * sizeof(uint16_t)));
    std::vector<uint16_t> packed(weight.size()), roundtrip(weight.size(), kBf16Sentinel);
    CHECK(row->relayout(shape, 2, 1, &enc, &sel, &plane, 1, packed.data(), layout.bytes) == RAD_OK);
    const RadTensor canonical = tens(roundtrip.data(), RAD_BF16, { n, k });
    CHECK(row->unrelayout(shape, 2, 1, &enc, &sel, packed.data(), layout.bytes,
                         &canonical, 1) == RAD_OK);
    CHECK(roundtrip == weight);

    const int lda = k + 8, ldy = n + 5;
    const Device<uint16_t> dw(packed);
    for (int m : { 1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 96, 97, 128, 129 }) {
        const auto a = input((size_t)m * lda, 8411, 0x1p17f);
        const Device<uint16_t> da(a);
        const Device<T> dy(std::vector<T>((size_t)m * ldy + 16, sentinel));
        run(plugin, name, { tens(da.p, RAD_BF16, { m, k }, { lda, 1 }),
                            tens(dw.p, RAD_BF16, { n, k }),
                            tens(dy.p, logits ? RAD_F32 : RAD_BF16, { m, n }, { ldy, 1 }) },
            { RAD_INT("M", m), RAD_INT("N", n), RAD_INT("K", k), RAD_INT("mfma_split", split),
              RAD_INT("mfma_chains", chains), RAD_INT("nt", nt), RAD_INT("mfma_banked", banked) },
            stream, true);
        const auto got = dy.get();
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                const auto value = got[(size_t)i * ldy + j];
                CHECK(value != sentinel);
                // Sample FP64 dots on large projections, including both ends of every row.
                if (j != 0 && j != n - 1 && (j + i) % column_step != 0) continue;
                double norm = 0.0;
                const double want = dot(a.data() + (size_t)i * lda, weight.data() + (size_t)j * k, k, &norm);
                if constexpr (logits) CHECK(std::fabs(value - want) <= 5e-6 * norm + 1e-6);
                else close_bf16(value, want);
            }
            for (int j = n; j < ldy; ++j) CHECK(got[(size_t)i * ldy + j] == sentinel);
        }
        for (size_t i = (size_t)m * ldy; i < got.size(); ++i) CHECK(got[i] == sentinel);
    }
}

// Shared gate/up and SwiGLU must reproduce both BF16 projection rounding points.
// Use the ordinary packed weight and a separately materialized gate/up as the oracle.
void packed_silu(const KernelPlugin& plugin, hipStream_t stream, int n)
{
    constexpr int k = 2048, max_rows = 129;
    const int mid = n / 2;
    const auto* row = plugin.row("gemm_nt_bf16_packed");
    CHECK(row && row->relayout);
    auto weight = input((size_t)n * k, 8719, 0x1p-21f);
    const RadEncoding enc = rad_enc_plain(RAD_BF16);
    const RadTensor plane = tens(weight.data(), RAD_BF16, { n, k });
    const RadParam shape[] = { RAD_INT("N", n), RAD_INT("K", k) };
    const int sel = 0;
    std::vector<uint16_t> packed(weight.size());
    CHECK(row->relayout(shape, 2, 1, &enc, &sel, &plane, 1, packed.data(),
                        packed.size() * sizeof(uint16_t)) == RAD_OK);
    const Device<uint16_t> dw(packed), dx(input((size_t)max_rows * (k + 8), 8951, 0x1p17f));
    const RadTensor w = tens(dw.p, RAD_BF16, { n, k });
    const auto* op = plugin.row("gemm_nt_bf16_packed_silu");
    CHECK(op && op->launch && op->opd_shape);
    RadParam desc[] = { RAD_INT("M", 2), RAD_INT("N", n), RAD_INT("K", k), RAD_STR("dtype", "bf16") };
    RadOpdDesc y{};
    CHECK(op->opd_shape(desc, 4, 2, &y) == RAD_OK);
    CHECK(y.dtype == RAD_BF16 && y.rank == 2 && y.shape[0] == 2 && y.shape[1] == mid);
    desc[1] = RAD_INT("N", n + 16);
    CHECK(op->opd_shape(desc, 4, 2, &y) == RAD_E_UNSUPPORTED);
    desc[1] = RAD_INT("N", n);
    desc[3] = RAD_STR("dtype", "fp8a8");
    CHECK(op->opd_shape(desc, 4, 2, &y) == RAD_E_UNSUPPORTED);
    desc[3] = RAD_STR("dtype", "bf16");
    const Device<uint16_t> pad(std::vector<uint16_t>(2 * mid));
    // A size-one axis may carry an arbitrary stride. It is not a row pitch.
    const RadTensor bad[] = { tens(dx.p, RAD_BF16, { 2, k }), w,
                              tens(pad.p, RAD_BF16, { 2, 1, mid }, { mid, 8192, 1 }) };
    RadArgs args{};
    args.p = desc;
    args.n_p = 4;
    args.t = bad;
    args.n_t = 3;
    CHECK(op->launch(&args, stream) == RAD_E_SHAPE);
    for (int m = 1; m <= max_rows; ++m) {
        const int ldx = k + (m % 2 ? 8 : 0), ldy = mid + (m % 2 ? 5 : 0);
        const Device<uint16_t> gu(std::vector<uint16_t>((size_t)m * n, kBf16Sentinel));
        const Device<uint16_t> ref(std::vector<uint16_t>((size_t)m * mid, kBf16Sentinel));
        // Leave a full spare tile to catch stores beyond the last partial tile.
        const Device<uint16_t> out(std::vector<uint16_t>((size_t)(m + 16) * ldy, kBf16Sentinel));
        const auto x = tens(dx.p, RAD_BF16, { m, k }, { ldx, 1 });
        const auto gate_up = tens(gu.p, RAD_BF16, { m, n });
        const auto params = { RAD_INT("M", m), RAD_INT("N", n), RAD_INT("K", k),
                              RAD_INT("mfma_split", 8), RAD_INT("mfma_chains", 2),
                              RAD_INT("nt", 0), RAD_INT("mfma_banked", 0), RAD_STR("dtype", "bf16") };
        enqueue(plugin, "gemm_nt_bf16_packed", { x, w, gate_up }, params, stream);
        run(plugin, "silu_mul_bf16", { gate_up, tens(ref.p, RAD_BF16, { m, mid }) },
            { RAD_INT("M", m), RAD_INT("n", mid), RAD_STR("dtype", "bf16") }, stream, false);
        run(plugin, "gemm_nt_bf16_packed_silu",
            { x, w, tens(out.p, RAD_BF16, { m, mid }, { ldy, 1 }) },
            { RAD_INT("M", m), RAD_INT("N", n), RAD_INT("K", k), RAD_STR("dtype", "bf16") },
            stream, true);
        const auto want = ref.get(), got = out.get();
        CHECK(std::find(want.begin(), want.end(), kBf16Sentinel) == want.end());
        for (int i = 0; i < m; ++i) {
            const auto line = got.begin() + (size_t)i * ldy;
            CHECK(std::equal(line, line + mid, want.begin() + (size_t)i * mid));
            CHECK(std::all_of(line + mid, line + ldy, [](uint16_t x) { return x == kBf16Sentinel; }));
        }
        CHECK(std::all_of(got.begin() + (size_t)m * ldy, got.end(),
                          [](uint16_t x) { return x == kBf16Sentinel; }));
    }
}

struct Routing {
    std::vector<int32_t> sorted, offsets;
    explicit Routing(const std::vector<int32_t>& ids, int experts)
        : sorted(ids.size(), -1), offsets(experts + 1) {
        for (int id : ids) if (id >= 0 && id < experts) ++offsets[id + 1];
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto next = offsets;
        for (size_t slot = 0; slot < ids.size(); ++slot) {
            const int id = ids[slot];
            if (id >= 0 && id < experts) sorted[next[id]++] = slot;
        }
    }
};

void experts(const KernelPlugin& plugin, hipStream_t stream, int m, int n, int k,
             int ne, bool pointers, bool sorted_input, int live_per_token, int top_k = 8,
             bool invalid_tokens = false)
{
    const int slots = m * top_k, a_rows = sorted_input ? slots : m;
    const int lda = k + (pointers ? 8 : 3), ldw = k + (pointers ? 8 : 1), ldy = n + 5;
    const int stored = pointers ? 4 : ne;
    const int64_t expert_stride = (int64_t)n * ldw;
    std::vector<int32_t> ids(slots, -1);
    CHECK(live_per_token <= top_k);
    for (int t = 0; t < m; ++t)
        for (int j = 0; j < live_per_token; ++j)
            ids[t * top_k + j] = (j * 17 + ne - 1) % ne;
    Routing route(ids, ne);
    if (invalid_tokens) {
        // A split call leaves the prefix untouched. Dropped slots inside a
        // live run must still be zero even when the input is already sorted.
        CHECK(m > 17 && route.offsets.back() >= m);
        if (sorted_input) {
            CHECK(route.offsets[1] == m);
            route.offsets[0] = 3;
        }
        route.sorted[16] = -1;
        route.sorted[m - 1] = sorted_input ? -1 : a_rows * top_k;
    }
    const auto a = input((size_t)a_rows * lda, 6048);
    const auto w = input((size_t)stored * expert_stride, 5136);
    const Device<uint16_t> da(a), dw(w), dy(std::vector<uint16_t>((size_t)slots * ldy + 16, kBf16Sentinel));
    const Device<int32_t> sorted(route.sorted), offsets(route.offsets);
    std::vector<const uint16_t*> refs;
    if (pointers) {
        for (int e = 0; e < ne; ++e) refs.push_back(dw.p + (e % stored) * expert_stride);
    }
    const Device<const uint16_t*> table(refs);
    void* w_data = pointers ? static_cast<void*>(table.p) : static_cast<void*>(dw.p);
    const auto launch = [&](bool replay) {
        run(plugin, "moe_gemm_bf16", { tens(da.p, RAD_BF16, { a_rows, k }, { lda, 1 }),
             tens(w_data, RAD_BF16, { ne, n, k }, { pointers ? 0 : expert_stride, ldw, 1 }),
             tens(sorted.p, RAD_I32, { slots }), tens(offsets.p, RAD_I32, { ne + 1 }),
             tens(dy.p, RAD_BF16, { slots, n }, { ldy, 1 }) },
            { RAD_INT("M", m), RAD_INT("N", n), RAD_INT("K", k), RAD_INT("n_expert", ne),
              RAD_INT("top_k", top_k), RAD_STR("a_order", sorted_input ? "sorted" : "token"),
              RAD_STR("dtype", "bf16") }, stream, replay);
    };
    launch(false);
    const auto got = dy.get();
    launch(true);
    CHECK(dy.get() == got);
    for (int i = 0; i < slots; ++i) {
        const int slot = route.sorted[i];
        const auto first = got.begin() + (size_t)i * ldy;
        if (i < route.offsets[0])
            CHECK(std::all_of(first, first + n, [](uint16_t x) { return x == kBf16Sentinel; }));
        else if (slot < 0 || slot >= slots)
            CHECK(std::all_of(first, first + n, [](uint16_t x) { return x == 0; }));
        else {
            const size_t row = sorted_input ? i : slot / top_k;
            const size_t expert = pointers ? ids[slot] % stored : ids[slot];
            for (int j = 0; j < n; j += n < 256 ? 1 : 17)
                close_bf16(first[j], dot(a.data() + row * lda, w.data() + expert * expert_stride + j * ldw, k));
        }
        CHECK(std::all_of(first + n, first + ldy, [](uint16_t x) { return x == kBf16Sentinel; }));
    }
    CHECK(std::all_of(got.end() - 16, got.end(), [](uint16_t x) { return x == kBf16Sentinel; }));
}

void routed_silu(const KernelPlugin& plugin, hipStream_t stream, int m, int ne,
                 int live, bool unaligned, bool benchmark)
{
    constexpr int top_k = 8, n = 1024, k = 2048, mid = n / 2;
    const int slots = m * top_k;
    const int lda = k + (unaligned ? 3 : 0), ldw = k + (unaligned ? 1 : 0);
    const int ldy = mid + (unaligned ? 7 : 0), pad = unaligned ? 1 : 0;
    const int64_t expert_stride = (int64_t)n * ldw;
    std::vector<int32_t> ids(slots, -1);
    for (int token = 0; token < m; ++token)
        for (int j = 0; j < live; ++j)
            ids[token * top_k + j] = (j * 17 + token * 11 + 1) % ne;
    const Routing route(ids, ne);
    const Device<uint16_t> a(input((size_t)m * lda + pad, 7939));
    const Device<uint16_t> w(input((size_t)top_k * expert_stride + pad, 8731));
    const Device<int32_t> sorted(route.sorted), offsets(route.offsets);
    std::vector<const uint16_t*> refs(ne);
    for (int e = 0; e < ne; ++e) refs[e] = w.p + (e % top_k) * expert_stride + pad;
    const Device<const uint16_t*> table(refs);
    const Device<uint16_t> gu(std::vector<uint16_t>((size_t)slots * n, kBf16Sentinel));
    const std::vector<uint16_t> y_init((size_t)slots * ldy + 16, kBf16Sentinel);
    const Device<uint16_t> reference(y_init), candidate(y_init);

    const std::array<RadParam, 7> gemm_params = {
        RAD_INT("M", m), RAD_INT("N", n), RAD_INT("K", k), RAD_INT("n_expert", ne),
        RAD_INT("top_k", top_k), RAD_STR("a_order", "token"), RAD_STR("dtype", "bf16")
    };
    const std::array<RadParam, 3> act_params = {
        RAD_INT("M", slots), RAD_INT("n", mid), RAD_STR("dtype", "bf16")
    };
    const std::array<RadTensor, 5> gemm_tensors = {
        tens(a.p + pad, RAD_BF16, { m, k }, { lda, 1 }),
        tens(table.p, RAD_BF16, { ne, n, k }, { 0, ldw, 1 }),
        tens(sorted.p, RAD_I32, { slots }), tens(offsets.p, RAD_I32, { ne + 1 }),
        tens(gu.p, RAD_BF16, { slots, n })
    };
    const std::array<RadTensor, 2> act_tensors = {
        gemm_tensors.back(), tens(reference.p, RAD_BF16, { slots, mid }, { ldy, 1 })
    };
    auto fused_tensors = gemm_tensors;
    fused_tensors.back() = tens(candidate.p, RAD_BF16, { slots, mid }, { ldy, 1 });
    RadArgs projection{};
    projection.p = gemm_params.data(); projection.n_p = gemm_params.size();
    projection.t = gemm_tensors.data(); projection.n_t = gemm_tensors.size();
    RadArgs activation{};
    activation.p = act_params.data(); activation.n_p = act_params.size();
    activation.t = act_tensors.data(); activation.n_t = act_tensors.size();
    RadArgs fused = projection;
    fused.t = fused_tensors.data();
    const auto* project = plugin.row_or_throw("moe_gemm_bf16", "moe_gemm", true);
    const auto* act = plugin.row_or_throw("silu_mul_bf16", "silu_mul", true);
    const auto* op = plugin.row_or_throw("moe_gemm_silu_bf16", "moe_gemm_silu", true);
    RadOpdDesc shape{};
    CHECK(op->opd_shape && op->opd_shape(fused.p, fused.n_p, 4, &shape) == RAD_OK);
    CHECK(shape.dtype == RAD_BF16 && shape.rank == 2 && shape.shape[0] == slots && shape.shape[1] == mid);

    const auto launch = [&](bool use_fused) {
        if (use_fused) CHECK(op->launch(&fused, stream) == RAD_OK);
        else {
            CHECK(project->launch(&projection, stream) == RAD_OK);
            CHECK(act->launch(&activation, stream) == RAD_OK);
        }
    };
    launch(false);
    launch(true);
    hipcheck(hipStreamSynchronize(stream), "finish SwiGLU comparison");
    const auto want = reference.get();
    CHECK(candidate.get() == want);
    for (size_t row = 0; row < (size_t)slots; ++row) {
        const auto line = want.begin() + row * ldy;
        if (route.sorted[row] < 0)
            CHECK(std::all_of(line, line + mid, [](uint16_t x) { return x == 0; }));
        CHECK(std::all_of(line + mid, line + ldy, [](uint16_t x) { return x == kBf16Sentinel; }));
    }
    CHECK(std::all_of(want.end() - 16, want.end(), [](uint16_t x) { return x == kBf16Sentinel; }));

    hipGraph_t graph = nullptr;
    hipGraphExec_t replay = nullptr;
    hipcheck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture SwiGLU");
    launch(true);
    hipcheck(hipStreamEndCapture(stream, &graph), "end SwiGLU capture");
    hipcheck(hipGraphInstantiate(&replay, graph, nullptr, nullptr, 0), "instantiate SwiGLU graph");
    for (int i = 0; i < 3; ++i) {
        hipcheck(hipMemcpyAsync(candidate.p, y_init.data(), y_init.size() * sizeof(uint16_t),
                                hipMemcpyHostToDevice, stream), "reset SwiGLU output");
        hipcheck(hipGraphLaunch(replay, stream), "replay SwiGLU");
    }
    hipcheck(hipStreamSynchronize(stream), "finish SwiGLU replay");
    CHECK(candidate.get() == want);
    hipcheck(hipGraphExecDestroy(replay), "destroy SwiGLU replay");
    hipcheck(hipGraphDestroy(graph), "destroy SwiGLU graph");
    if (!benchmark) return;

    constexpr int samples = 9, repeats = 64;
    hipEvent_t start = nullptr, stop = nullptr;
    hipcheck(hipEventCreate(&start), "create SwiGLU start event");
    hipcheck(hipEventCreate(&stop), "create SwiGLU stop event");
    std::array<float, samples> timings[2]{};
    for (int sample = 0; sample < samples; ++sample) {
        for (int i = 0; i < 2; ++i) {
            const bool use_fused = (sample + i) % 2 != 0;
            for (int warmup = 0; warmup < 3; ++warmup) launch(use_fused);
            hipcheck(hipEventRecord(start, stream), "start SwiGLU timing");
            for (int repeat = 0; repeat < repeats; ++repeat) launch(use_fused);
            hipcheck(hipEventRecord(stop, stream), "stop SwiGLU timing");
            hipcheck(hipEventSynchronize(stop), "finish SwiGLU timing");
            float ms = 0;
            hipcheck(hipEventElapsedTime(&ms, start, stop), "read SwiGLU timing");
            timings[use_fused][sample] = ms * 1000 / repeats;
        }
    }
    hipcheck(hipEventDestroy(start), "destroy SwiGLU start event");
    hipcheck(hipEventDestroy(stop), "destroy SwiGLU stop event");
    for (int arm = 0; arm < 2; ++arm) {
        std::printf("routed_silu M=%d ne=%d live=%d %s us", m, ne, live, arm ? "fused" : "split");
        for (float value : timings[arm]) std::printf(" %.3f", value);
        std::putchar('\n');
    }
}

// Replay the complete local route with changing occupancy. Nine equal maxima straddle
// the top-8 cutoff. Expert 255 loses the tie, leaving exactly "live" slots on rank 0.
// Prefill also cycles through disjoint groups of eight to visit every expert.
void routed_graph(const KernelPlugin& plugin, hipStream_t stream, int m, bool unaligned,
                  bool prefill = false, int base = 0)
{
    constexpr int k = 2048, mid = 512, ne = 256, local = 128, top = 8;
    constexpr int active[top] = { 0, 1, 31, 63, 64, 95, 126, 127 };
    const int slots = m * top;
    std::vector<uint16_t> router_w(ne * k);
    const auto id = [&](int live, int j) {
        if (live > top) return (live - top - 1) * top + j;
        return j < live ? active[j] : local + j;
    };
    for (int live = 0; live <= top + (prefill ? ne / top : 0); ++live) {
        for (int j = 0; j < top; ++j)
            router_w[id(live, j) * k + live + 1] = rad_f32_to_bf16(16);
        if (live <= top) router_w[(ne - 1) * k + live + 1] = rad_f32_to_bf16(16);
    }

    // Only active experts have weights. Some runs mix aligned and unaligned entries
    // in the same device pointer table. A gate of 32 makes 1 + exp(-gate) exactly 1 in FP32.
    constexpr int gu_size = 2 * mid * k + 8, down_size = k * mid + 8;
    std::vector<uint16_t> gu(top * gu_size), down(top * down_size);
    const auto pad = [&](int j) { return unaligned && (j & 1); };
    for (int j = 0; j < top; ++j) {
        const int start = j * gu_size + pad(j);
        for (int c = 0; c < mid; ++c) {
            gu[start + c * k] = rad_f32_to_bf16(32);
            gu[start + (mid + c) * k + k - 1] = rad_f32_to_bf16(1 + (c + 7 * j) % 251);
        }
        for (int c = 0; c < k; ++c)
            down[j * down_size + pad(j) + c * mid + c % mid] = rad_f32_to_bf16(j + 1 + c / mid);
    }
    const Device<uint16_t> rw(router_w), gw(gu), dw(down);
    std::vector<const uint16_t*> gu_ptr(local), down_ptr(local);
    // Rotate the eight backing matrices between groups and ranks to catch stale
    // expert indices without materializing two full banks of 128 matrices.
    std::array<int, local> matrix;
    matrix.fill(-1);
    for (int j = 0; j < top; ++j) matrix[active[j]] = j;
    for (int e = 0; e < local; ++e) {
        if (prefill) matrix[e] = (e + e / top + base / local) % top;
        const int j = matrix[e];
        if (j < 0) continue;
        gu_ptr[e] = gw.p + j * gu_size + pad(j);
        down_ptr[e] = dw.p + j * down_size + pad(j);
    }
    const Device<const uint16_t*> gt(gu_ptr), dt(down_ptr);
    const int gu_ld = 2 * mid + (unaligned ? 5 : 0), y_ld = k + (unaligned ? 3 : 0);
    const Device<uint16_t> raw(std::vector<uint16_t>(prefill ? slots * gu_ld + 16 : 0, kBf16Sentinel));
    const Device<uint16_t> x(std::vector<uint16_t>(m * k, 0)), lg(std::vector<uint16_t>(m * ne, 0));
    const Device<uint16_t> ew(std::vector<uint16_t>(slots, 0)), h(std::vector<uint16_t>(slots * mid, kBf16Sentinel));
    const Device<uint16_t> y(std::vector<uint16_t>(slots * y_ld + 16, kBf16Sentinel));
    const Device<uint16_t> out(std::vector<uint16_t>(m * k, kBf16Sentinel));
    const Device<int32_t> ids(std::vector<int32_t>(slots, -2)), sorted(std::vector<int32_t>(slots, -2));
    const Device<int32_t> off(std::vector<int32_t>(local + 1, -2)), cnt(std::vector<int32_t>(local, -2));
    const Device<int32_t> scratch(std::vector<int32_t>(slots, -2));
    const auto order = tens(sorted.p, RAD_I32, { slots }), offsets = tens(off.p, RAD_I32, { local + 1 });
    const auto src = tens(x.p, RAD_BF16, { m, k }), weights = tens(ew.p, RAD_BF16, { m, top });
    const auto gate_up = tens(raw.p, RAD_BF16, { slots, 2 * mid }, { gu_ld, 1 });
    const auto hidden = tens(h.p, RAD_BF16, { slots, mid });
    const auto rows = tens(y.p, RAD_BF16, { slots, k }, { y_ld, 1 });

    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    hipcheck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture local MoE");
    enqueue(plugin, "router_gemm_topk_scatter_bf16", {
        src, tens(rw.p, RAD_BF16, { ne, k }), {}, tens(lg.p, RAD_BF16, { m, ne }),
        tens(ids.p, RAD_I32, { m, top }), weights, order, offsets, tens(cnt.p, RAD_I32, { local }), {} },
        { RAD_INT("K", k), RAD_INT("n_expert", ne), RAD_INT("n_local", local),
          RAD_INT("top_k", top), RAD_INT("expert_base", base), RAD_INT("norm", 1),
          RAD_STR("dtype", "bf16") }, stream);
    enqueue(plugin, prefill ? "moe_gemm_bf16" : "moe_gemm_silu_bf16", {
        src, tens(gt.p, RAD_BF16, { local, 2 * mid, k }, { 0, k, 1 }), order, offsets,
        prefill ? gate_up : hidden },
        { RAD_INT("M", m), RAD_INT("N", 2 * mid), RAD_INT("K", k), RAD_INT("n_expert", local),
          RAD_INT("top_k", top), RAD_STR("a_order", "token"), RAD_STR("dtype", "bf16") }, stream);
    if (prefill)
        enqueue(plugin, "silu_mul_bf16", { gate_up, hidden },
                { RAD_INT("M", slots), RAD_INT("n", mid), RAD_STR("dtype", "bf16") }, stream);
    enqueue(plugin, "moe_gemm_bf16", {
        hidden, tens(dt.p, RAD_BF16, { local, k, mid }, { 0, mid, 1 }), order, offsets, rows },
        { RAD_INT("M", m), RAD_INT("N", k), RAD_INT("K", mid), RAD_INT("n_expert", local),
          RAD_INT("top_k", top), RAD_STR("a_order", "sorted"), RAD_STR("dtype", "bf16") }, stream);
    enqueue(plugin, "moe_gather_bf16", {
        rows, weights, order, {}, {}, tens(out.p, RAD_BF16, { m, k }) },
        { RAD_INT("M", m), RAD_INT("n", k), RAD_INT("top_k", top), RAD_STR("act", "none") },
        stream, &scratch);
    hipcheck(hipStreamEndCapture(stream, &graph), "end local MoE capture");
    hipcheck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate local MoE graph");

    // The same graph alternates a saturated shard, a skewed split, an empty
    // shard and one hot expert on rank 0. The full sweep also visits rank 1.
    constexpr int skew = -1, sweep = -2;
    std::vector<int> loads = { base ? 0 : top, skew, base ? top : 0, 1 };
    if (prefill) loads.push_back(sweep);
    for (int load : loads) {
        std::vector<uint16_t> input_rows(m * k);
        std::vector<int32_t> expected(slots), local_ids(slots);
        for (int t = 0; t < m; ++t) {
            const int live = load == sweep ? top + 1 + t % (ne / top)
                           : load == skew ? t % (top + 1) : load;
            input_rows[t * k] = rad_f32_to_bf16(1);
            input_rows[t * k + live + 1] = rad_f32_to_bf16(1);
            input_rows[t * k + k - 1] = rad_f32_to_bf16(t % 251 + 1);
            for (int j = 0; j < top; ++j) {
                expected[t * top + j] = id(live, j);
                local_ids[t * top + j] = expected[t * top + j] - base;
            }
        }
        const Routing route(local_ids, local);
        hipcheck(hipMemcpyAsync(x.p, input_rows.data(), x.n * sizeof(uint16_t),
                                hipMemcpyHostToDevice, stream), "change local MoE routes");
        hipcheck(hipGraphLaunch(exec, stream), "replay local MoE");
        hipcheck(hipStreamSynchronize(stream), "finish local MoE");
        CHECK(ids.get() == expected && sorted.get() == route.sorted && off.get() == route.offsets);
        CHECK(ew.get() == std::vector<uint16_t>(slots, rad_f32_to_bf16(0.125f)));
        const auto counts = cnt.get();
        for (int e = 0; e < local; ++e) CHECK(counts[e] == route.offsets[e + 1] - route.offsets[e]);

        const auto gu_rows = raw.get(), act = h.get(), projected = y.get(), combined = out.get();
        std::vector<float> sums(m * k);
        const auto untouched = [](uint16_t v) { return v == kBf16Sentinel; };
        for (int r = 0; r < slots; ++r) {
            const int slot = route.sorted[r], t = slot / top;
            const int j = slot < 0 ? 0 : matrix[local_ids[slot]];
            CHECK(j >= 0);
            // Each reference dot has exactly one nonzero term. Round at the BF16
            // boundaries, including the split projection, independently of the GPU.
            const int gate = slot < 0 ? 0 : 32;
            for (int c = 0; c < mid; ++c) {
                const auto up = rad_f32_to_bf16(slot < 0 ? 0 : (t % 251 + 1) * (1 + (c + 7 * j) % 251));
                if (prefill) {
                    CHECK(gu_rows[r * gu_ld + c] == rad_f32_to_bf16(gate));
                    CHECK(gu_rows[r * gu_ld + mid + c] == up);
                }
                const auto a = rad_f32_to_bf16(gate * rad_bf16_to_f32(up));
                CHECK(act[r * mid + c] == a);
                for (int col = c; col < k; col += mid) {
                    const auto value = rad_f32_to_bf16(rad_bf16_to_f32(a) * (j + 1 + col / mid));
                    CHECK(projected[r * y_ld + col] == value);
                    if (slot >= 0) sums[t * k + col] += 0.125f * rad_bf16_to_f32(value);
                }
            }
            if (prefill) CHECK(std::all_of(gu_rows.begin() + r * gu_ld + 2 * mid,
                                           gu_rows.begin() + (r + 1) * gu_ld, untouched));
            CHECK(std::all_of(projected.begin() + r * y_ld + k, projected.begin() + (r + 1) * y_ld, untouched));
        }
        if (prefill) CHECK(std::all_of(gu_rows.end() - 16, gu_rows.end(), untouched));
        CHECK(std::all_of(projected.end() - 16, projected.end(), untouched));
        for (size_t i = 0; i < sums.size(); ++i) CHECK(combined[i] == rad_f32_to_bf16(sums[i]));
    }
    // No finite winners. Reusing stale ids would violate the per-token bitmap invariant.
    if (m == 1 || m == 4 || m == 17) {
        std::vector<uint16_t> invalid(m * k, 0x7fc0);
        hipcheck(hipMemcpyAsync(x.p, invalid.data(), x.n * sizeof(uint16_t),
                                hipMemcpyHostToDevice, stream), "replace input with NaNs");
        hipcheck(hipGraphLaunch(exec, stream), "replay empty routes");
        hipcheck(hipStreamSynchronize(stream), "finish empty routes");
        CHECK(ids.get() == std::vector<int32_t>(slots, -1));
        CHECK(ew.get() == std::vector<uint16_t>(slots, 0));
        CHECK(sorted.get() == std::vector<int32_t>(slots, -1));
        CHECK(off.get() == std::vector<int32_t>(local + 1, 0));
        CHECK(cnt.get() == std::vector<int32_t>(local, 0));
        CHECK(out.get() == std::vector<uint16_t>(m * k, 0));
    }
    hipcheck(hipGraphExecDestroy(exec), "destroy local MoE replay");
    hipcheck(hipGraphDestroy(graph), "destroy local MoE graph");
}

void moe_prefill(const KernelPlugin& plugin, hipStream_t stream, bool full)
{
    // Independent FP64 dots on odd pitches, narrow K tails and partial N tiles.
    // Both flat and pointer weights must handle empty experts and a non-eight top-k.
    for (bool sorted : { false, true }) {
        experts(plugin, stream, 33, 65, 8, 11, false, sorted, 0, 3);
        experts(plugin, stream, 127, 127, 72, 67, false, sorted, 3, 5);
        experts(plugin, stream, 129, 193, 136, 257, true, sorted, 5, 5);
    }
    experts(plugin, stream, 129, 128, 128, 128, true, false, 4, 8, true);
    // One more slot than a one-block-per-slot Y grid permits. The split
    // offset and negative index exercise MFMA even with a GEMV override.
    experts(plugin, stream, 65537, 64, 32, 1, false, true, 1, 1, true);
    if (full) {
        // Exercise dense, nonzero contributions across every K fragment as well
        // as the sparse, analytically checkable graph below.
        experts(plugin, stream, 129, 1024, 2048, 128, true, false, 4);
        experts(plugin, stream, 129, 2048, 512, 128, true, true, 4);
    }
    // Each local rank runs separately on this test's device. PP513 gives 16
    // or 17 rows per expert on the full sweep. Keep PP2048 transfers opt-in.
    for (int base : { 0, 128 }) {
        routed_graph(plugin, stream, 513, base != 0, true, base);
        if (full) routed_graph(plugin, stream, 2048, false, true, base);
    }
}

template <int n = 256, int k = 2048>
void router(const KernelPlugin& plugin, hipStream_t stream, std::ofstream* exact,
            int m, int local, bool shared, bool ties, int base = -1, int top_k = 8)
{
    constexpr int lda = k + 8, ldw = k + 8, ldl = n + 4, ldg = 3;
    if (base < 0) base = n - local;
    const auto x = input((size_t)m * lda, 1887);
    const auto w = ties ? std::vector<uint16_t>((size_t)n * ldw) : input((size_t)n * ldw, 1789);
    const auto wg = input(ldw, 9025);
    const Device<uint16_t> dx(x), dw(w), dgw(wg);
    const Device<uint16_t> lg(std::vector<uint16_t>((size_t)m * ldl, kBf16Sentinel));
    const Device<uint16_t> ew(std::vector<uint16_t>(m * top_k, kBf16Sentinel));
    const Device<uint16_t> gate(std::vector<uint16_t>(m * ldg, kBf16Sentinel));
    const Device<int32_t> ids(std::vector<int32_t>(m * top_k, -2));
    const Device<int32_t> sorted(std::vector<int32_t>(m * top_k, -2));
    const Device<int32_t> off(std::vector<int32_t>(local + 1, -2));
    const Device<int32_t> cnt(std::vector<int32_t>(local, -2));
    const auto launch = [&](bool replay) {
        run(plugin, "router_gemm_topk_scatter_bf16", {
                tens(dx.p, RAD_BF16, { m, k }, { lda, 1 }),
                tens(dw.p, RAD_BF16, { n, k }, { ldw, 1 }),
                shared ? tens(dgw.p, RAD_BF16, { 1, k }, { ldw, 1 }) : RadTensor{},
                tens(lg.p, RAD_BF16, { m, n }, { ldl, 1 }),
                tens(ids.p, RAD_I32, { m, top_k }), tens(ew.p, RAD_BF16, { m, top_k }),
                tens(sorted.p, RAD_I32, { m * top_k }), tens(off.p, RAD_I32, { local + 1 }),
                tens(cnt.p, RAD_I32, { local }),
                shared ? tens(gate.p, RAD_BF16, { m, 1 }, { ldg, 1 }) : RadTensor{} },
            { RAD_INT("K", k), RAD_INT("n_expert", n), RAD_INT("n_local", local),
              RAD_INT("top_k", top_k), RAD_INT("expert_base", base), RAD_INT("norm", 1),
              RAD_STR("dtype", "bf16") }, stream, replay);
    };
    launch(false);
    const auto logits = lg.get(), weights = ew.get(), gates = gate.get();
    const auto routed = ids.get(), order = sorted.get(), offsets = off.get(), counts = cnt.get();
    launch(true);
    CHECK(lg.get() == logits && ew.get() == weights && gate.get() == gates);
    CHECK(ids.get() == routed && sorted.get() == order && off.get() == offsets && cnt.get() == counts);

    if (shared) {
        // Larger prefill chunks project the same gate separately.
        const Device<uint16_t> solo(std::vector<uint16_t>(m * ldg, kBf16Sentinel));
        run(plugin, "gemm_nt_bf16_smalln", {
                tens(dx.p, RAD_BF16, { m, k }, { lda, 1 }),
                tens(dgw.p, RAD_BF16, { 1, k }, { ldw, 1 }),
                tens(solo.p, RAD_BF16, { m, 1 }, { ldg, 1 }) },
            { RAD_INT("M", m), RAD_INT("N", 1), RAD_INT("K", k), RAD_STR("dtype", "bf16") },
            stream, true);
        CHECK(solo.get() == gates);
    }

    std::vector<int32_t> local_ids(routed.size());
    for (int i = 0; i < m; ++i) {
        std::array<int, n> wanted{};
        std::iota(wanted.begin(), wanted.end(), 0);
        const auto* row_logits = logits.data() + i * ldl;
        std::stable_sort(wanted.begin(), wanted.end(), [&](int a, int b) {
            return rad_bf16_to_f32(row_logits[a]) > rad_bf16_to_f32(row_logits[b]);
        });
        const double peak = rad_bf16_to_f32(row_logits[wanted[0]]);
        const auto mass = [&](int j) { return std::exp(rad_bf16_to_f32(row_logits[wanted[j]]) - peak); };
        double sum = 0;
        for (int j = 0; j < top_k; ++j) sum += mass(j);
        for (int j = 0; j < top_k; ++j) {
            CHECK(routed[i * top_k + j] == wanted[j]);
            const double got = rad_bf16_to_f32(weights[i * top_k + j]);
            const double want = mass(j) / sum;
            // The router rounds the probability to BF16 both before and after normalization.
            CHECK(got > 0.0 && std::fabs(got - want) <= 0.008 * want + 1e-8);
            local_ids[i * top_k + j] = wanted[j] - base;
        }
        for (int j = 0; j < n; ++j)
            close_bf16(row_logits[j], dot(x.data() + i * lda, w.data() + j * ldw, k));
        for (int j = n; j < ldl; ++j) CHECK(row_logits[j] == kBf16Sentinel);
        if (shared) close_bf16(gates[i * ldg], dot(x.data() + i * lda, wg.data(), k));
        else CHECK(gates[i * ldg] == kBf16Sentinel);
        for (int j = 1; j < ldg; ++j) CHECK(gates[i * ldg + j] == kBf16Sentinel);
    }
    const Routing route(local_ids, local);
    CHECK(order == route.sorted && offsets == route.offsets);
    for (int e = 0; e < local; ++e) CHECK(counts[e] == offsets[e + 1] - offsets[e]);
    write_exact(exact, logits);
    write_exact(exact, gates);
    write_exact(exact, routed);
    write_exact(exact, weights);
    write_exact(exact, order);
    write_exact(exact, offsets);
    write_exact(exact, counts);
}

template <class W>
void gather(const KernelPlugin& plugin, hipStream_t stream, std::ofstream* exact,
            int m, int n, int top_k, bool shared, bool sigmoid)
{
    constexpr bool f32 = std::is_same_v<W, float>;
    const int slots = m * top_k, ye_ld = n + 3, sh_ld = n + 5, yd = n + 7, gd = 3;
    std::vector<int32_t> ids(slots, -1);
    for (int i = 0; i < slots; ++i)
        if (i % 4) ids[i] = (i * 7) % 11;
    const Routing route(ids, 11);
    const auto eig = input((size_t)slots * ye_ld, 3851);
    const auto sh = input((size_t)m * sh_ld, 1796);
    std::vector<uint16_t> gate(m * gd, kBf16Sentinel);
    for (int i = 0; i < m; ++i) gate[i * gd] = rad_f32_to_bf16(i % 2 ? 0.75f : -0.25f);
    std::vector<W> weights(slots);
    for (int i = 0; i < slots; ++i) {
        const float w = (i % 7 - 3) / 16.0f;
        if constexpr (f32) weights[i] = w + 1e-5f;
        else weights[i] = rad_f32_to_bf16(w);
    }
    const Device<uint16_t> de(eig), ds(sh), dg(gate);
    const Device<uint16_t> y(std::vector<uint16_t>((size_t)m * yd + 16, kBf16Sentinel));
    const Device<W> ew(weights);
    const Device<int32_t> sorted(route.sorted), scratch(std::vector<int32_t>(slots, -2));
    const auto launch = [&](bool replay) {
        run(plugin, "moe_gather_bf16", {
                tens(de.p, RAD_BF16, { slots, n }, { ye_ld, 1 }),
                tens(ew.p, f32 ? RAD_F32 : RAD_BF16, { m, top_k }), tens(sorted.p, RAD_I32, { slots }),
                shared ? tens(ds.p, RAD_BF16, { m, n }, { sh_ld, 1 }) : RadTensor{},
                shared ? tens(dg.p, RAD_BF16, { m, 1 }, { gd, 1 }) : RadTensor{},
                tens(y.p, RAD_BF16, { m, n }, { yd, 1 }) },
            { RAD_INT("n", n), RAD_INT("top_k", top_k), RAD_STR("act", sigmoid ? "sigmoid" : "none") },
            stream, replay, &scratch);
    };
    launch(false);
    const auto got = y.get();
    launch(true);
    CHECK(y.get() == got);
    std::vector<int32_t> inv(slots, -1);
    for (int i = 0; i < slots; ++i) if (route.sorted[i] >= 0) inv[route.sorted[i]] = i;
    for (int i = 0; i < m; ++i) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int j = 0; j < top_k; ++j) {
                const int slot = i * top_k + j, row = inv[slot];
                if (row < 0) continue;
                float weight;
                if constexpr (f32) weight = weights[slot];
                else weight = rad_bf16_to_f32(weights[slot]);
                sum = std::fma(weight, rad_bf16_to_f32(eig[(size_t)row * ye_ld + col]), sum);
            }
            uint16_t want = rad_f32_to_bf16(sum);
            if (shared) {
                const float g0 = rad_bf16_to_f32(gate[i * gd]);
                const float g = sigmoid ? 1.0f / (1.0f + std::exp(-g0)) : g0;
                const float s = rad_bf16_to_f32(rad_f32_to_bf16(rad_bf16_to_f32(sh[(size_t)i * sh_ld + col]) * g));
                want = rad_f32_to_bf16(s + rad_bf16_to_f32(want));
            }
            if (sigmoid) close_bf16(got[(size_t)i * yd + col], rad_bf16_to_f32(want));
            else CHECK(got[(size_t)i * yd + col] == want);
        }
        for (int col = n; col < yd; ++col) CHECK(got[(size_t)i * yd + col] == kBf16Sentinel);
    }
    CHECK(std::all_of(got.end() - 16, got.end(), [](uint16_t x) { return x == kBf16Sentinel; }));
    write_exact(exact, got);
}

}  // namespace

int main(int argc, char** argv)
{
    CHECK(argc == 2 || argc == 3);
    const bool silu_bench = argc == 3 && std::strcmp(argv[2], "--silu-bench") == 0;
    const bool silu_check = argc == 3 && std::strcmp(argv[2], "--silu-check") == 0;
    const bool prefill_check = argc == 3 && std::strcmp(argv[2], "--moe-prefill-check") == 0;
    const bool draft_check = argc == 3 && std::strcmp(argv[2], "--draft-check") == 0;
    const bool ple_check = argc == 3 && std::strcmp(argv[2], "--ple-check") == 0;
    int count = 0, device = -1;
    if (hipGetDeviceCount(&count) == hipSuccess) {
        for (int i = 0; i < count; ++i) {
            hipDeviceProp_t prop{};
            hipcheck(hipGetDeviceProperties(&prop, i), "device props");
            if (std::strncmp(prop.gcnArchName, "gfx90a", 6) == 0) { device = i; break; }
        }
    }
    if (device < 0) return 77;
    hipcheck(hipSetDevice(device), "select gfx90a");
    KernelPlugin plugin;
    plugin.open_or_throw(argv[1]);
    if (ple_check || draft_check) {
        for (int i = device; i < count; ++i) {
            hipDeviceProp_t prop{};
            hipcheck(hipGetDeviceProperties(&prop, i), "device props");
            if (std::strncmp(prop.gcnArchName, "gfx90a", 6) != 0) continue;
            hipcheck(hipSetDevice(i), "select device");
            if (draft_check) {
                hipStream_t stream = nullptr;
                hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");
                draft_i8(plugin, stream);
                skinny_projections(plugin, stream);
                hipcheck(hipStreamDestroy(stream), "destroy stream");
                std::printf("gfx90a device %d INT8 and BF16 projections passed\n", i);
                continue;
            }
            ple_ids(plugin, nullptr);
            std::printf("gfx90a device %d PLE hashes and rolling state match committed history\n", i);
        }
        return 0;
    }
    hipStream_t stream = nullptr;
    hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");
    if (prefill_check) {
        moe_prefill(plugin, stream, true);
        hipcheck(hipStreamDestroy(stream), "destroy stream");
        std::puts("CDNA2 BF16 MoE prefill projections and both local rank graphs passed");
        return 0;
    }
    if (silu_bench || silu_check) {
        if (silu_bench) {
            for (int live : { 0, 1, 2, 4, 8 }) routed_silu(plugin, stream, 1, 64, live, false, true);
            routed_silu(plugin, stream, 1, 128, 4, false, true);
            for (int m : { 5, 8, 16, 32, 64, 128 })
                routed_silu(plugin, stream, m, 128, 4, false, true);
        } else {
            routed_silu(plugin, stream, 1, 64, 0, false, false);
            routed_silu(plugin, stream, 1, 64, 1, false, false);
            routed_silu(plugin, stream, 2, 128, 4, true, false);
            routed_silu(plugin, stream, 3, 64, 2, false, false);
            routed_silu(plugin, stream, 4, 128, 8, false, false);
            for (int m : { 5, 8, 16, 17, 32, 33, 48, 49, 57, 58, 64, 128, 257 })
                routed_silu(plugin, stream, m, 128, 4, m == 5 || m == 257, false);
            for (int m : { 1, 4, 15, 16, 17, 32, 57, 58, 64, 65 })
                routed_graph(plugin, stream, m, m == 15 || m == 58);
            for (int n : { 256, 512, 640, 1024 }) packed_silu(plugin, stream, n);
            std::puts("CDNA2 packed BF16 shared SwiGLU matches the split path byte for byte");
        }
        hipcheck(hipStreamDestroy(stream), "destroy stream");
        std::puts("CDNA2 routed BF16 SwiGLU matches split projection and activation byte for byte");
        return 0;
    }
    ple_ids(plugin, stream);
    draft_i8(plugin, stream);
    skinny_projections(plugin, stream);
    std::ofstream file;
    std::ofstream* exact = nullptr;
    if (argc == 3) {
        file.open(argv[2], std::ios::binary);
        CHECK(file.good());
        exact = &file;
    }

    for (int m : { 1, 2, 4, 5, 8, 15, 16, 17 }) dense<uint16_t>(plugin, stream, m, 513, 72, true);
    dense<uint16_t>(plugin, stream, 1, 32, 2048);
    dense<uint16_t>(plugin, stream, 4, 16, 2048);
    dense<uint16_t>(plugin, stream, 1, 512, 2048);
    dense<uint16_t>(plugin, stream, 1, 640, 2048);
    dense<uint16_t>(plugin, stream, 2, 512, 2048);
    dense<uint16_t>(plugin, stream, 33, 640, 2048);
    dense<uint16_t>(plugin, stream, 4, 256, 2048);
    dense<uint16_t>(plugin, stream, 1, 2048, 256);
    dense<uint16_t>(plugin, stream, 4, 2048, 128);
    dense<float>(plugin, stream, 1, 124160, 2048);
    dense<float>(plugin, stream, 1, 62080, 2048);
    dense<float>(plugin, stream, 4, 513, 96, true);
    dense<float>(plugin, stream, 17, 513, 2048);
    packed_dense(plugin, stream, 640, 2048, 4, 2, true, true);
    packed_dense(plugin, stream, 2048, 1024, 4, 2, true, false);
    packed_dense(plugin, stream, 2048, 128, 4, 1, false, false);
    // Shared gate/up and down. Check every column against canonical FP64 dots
    // independently of the stripe loads shared by both SwiGLU paths.
    packed_dense(plugin, stream, 512, 2048, 8, 2, false, false);
    packed_dense(plugin, stream, 2048, 256, 2, 1, false, true);
    packed_dense<float>(plugin, stream, 640, 2048, 4, 2, true, true);
    // Qwen4 TP2 local QKVZ, Q/gate and attention output. Step 17 visits all 16 tile lanes.
    packed_dense(plugin, stream, 6144, 2048, 8, 2, false, true, 17);
    packed_dense(plugin, stream, 2048, 2048, 4, 2, true, false, 17);
    packed_dense(plugin, stream, 4096, 2048, 2, 2, true, true, 17);
    packed_dense(plugin, stream, 2048, 2048, 2, 2, true, true, 17);

    moe_prefill(plugin, stream, false);
    experts(plugin, stream, 1, 1024, 2048, 128, true, false, 3);
    experts(plugin, stream, 4, 2048, 512, 64, true, true, 8);
    for (int m : { 5, 16, 17 }) {
        experts(plugin, stream, m, 1024, 2048, 128, true, false, 5);
        experts(plugin, stream, m, 2048, 512, 128, true, true, 5);
    }
    experts(plugin, stream, 64, 2048, 512, 128, true, true, 4);
    experts(plugin, stream, 1, 73, 24, 11, false, false, 0);
    experts(plugin, stream, 2, 73, 24, 11, false, true, 8);
    experts(plugin, stream, 17, 73, 24, 11, false, false, 8);
    // Complete and partial MFMA waves sharing a block, and odd weight pitches.
    for (bool sorted : { false, true })
        experts(plugin, stream, 17, 73, 64, 11, false, sorted, 8);
    for (int n : { 32, 64, 96, 97, 864, 896, 928, 2016, 2080 })
        experts(plugin, stream, 2, n, 512, 11, false, true, 8);

    router(plugin, stream, exact, 1, 64, true, true);
    router(plugin, stream, exact, 1, 128, true, true, 0);
    router(plugin, stream, exact, 1, 64, false, true, 4);
    // Include both sides of the fused top-k and 64-row boundaries, plus multi-tile scatter.
    for (int m : { 1, 2, 3, 4, 5, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 512 })
        router(plugin, stream, exact, m, 128, true, false);
    router(plugin, stream, exact, 1, 129, true, false);
    router(plugin, stream, exact, 1, 64, true, false, 257);
    router(plugin, stream, exact, 1, 64, true, false, -1, 9);
    router(plugin, stream, exact, 16, 64, true, false);
    router(plugin, stream, exact, 64, 128, true, true, 0);
    router<255, 2040>(plugin, stream, exact, 33, 128, true, false, 0);
    router<257>(plugin, stream, exact, 65, 128, true, false);
    router(plugin, stream, exact, 2, 64, false, false);
    router(plugin, stream, exact, 65, 128, false, false);
    gather<uint16_t>(plugin, stream, exact, 1, 2048, 8, true, true);
    gather<float>(plugin, stream, exact, 4, 521, 8, true, false);
    gather<uint16_t>(plugin, stream, exact, 5, 73, 8, false, false);
    gather<float>(plugin, stream, exact, 1, 73, 9, false, false);
    for (int m : { 95, 96, 97 })
        gather<float>(plugin, stream, exact, m, 521, 8, true, true);
    for (int m : { 127, 128, 129 })
        gather<uint16_t>(plugin, stream, exact, m, 73, 1, false, false);

    hipcheck(hipStreamDestroy(stream), "destroy stream");
    std::puts("CDNA2 BF16 projection, MoE, router and gather checks passed");
}
