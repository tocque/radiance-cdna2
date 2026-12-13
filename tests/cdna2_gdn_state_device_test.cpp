/* Qwen4 TP2 GDN. Replay the decode prefix and chunked suffix together, then compare
 * with independent sequences whose cu_seqlens start at zero and whose rejected
 * speculative history is removed on the host. All arithmetic stays on the same rank. */
#include "device_test_util.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <random>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::tens;

constexpr int dim = 128, groups = 8, heads = 16;
constexpr int key = groups * dim, value = heads * dim, channels = 2 * key + value;
constexpr int x_pitch = channels + value, ab_pitch = 2 * heads + 4;
constexpr int head_pitch = dim * dim + 4, state_pitch = heads * head_pitch + 8;

void check(bool ok, const char* what)
{
    if (!ok) {
        std::fprintf(stderr, "GDN: %s\n", what);
        std::exit(1);
    }
}

template<class T>
void upload(const Device<T>& dst, const std::vector<T>& src)
{
    check(dst.n == src.size(), "upload size");
    hipcheck(hipMemcpy(dst.p, src.data(), dst.n * sizeof(T), hipMemcpyHostToDevice), "reset history");
}

template<class T>
void compare(const Device<T>& actual, const Device<T>& expected, const char* what, size_t first = 0)
{
    const auto x = actual.get(), y = expected.get();
    check(x.size() == y.size() && first <= x.size(), "comparison size");
    if (std::memcmp(x.data() + first, y.data() + first, (x.size() - first) * sizeof(T)) == 0)
        return;
    for (size_t i = first; i < x.size(); ++i) {
        if (std::memcmp(&x[i], &y[i], sizeof(T))) {
            std::fprintf(stderr, "GDN %s differs at %zu\n", what, i);
            std::exit(1);
        }
    }
}

struct Buffers {
    Device<uint16_t> history, out, q, k, v, inverse;
    Device<float> state, g, beta;

    Buffers(const std::vector<uint16_t>& cv, const std::vector<float>& st, int rows)
        : history(cv), out(std::vector<uint16_t>(rows * value, 0x7fc0)),
          q(std::vector<uint16_t>(rows * key)), k(std::vector<uint16_t>(rows * key)),
          v(std::vector<uint16_t>(rows * value)), inverse(std::vector<uint16_t>(rows * heads * 64)),
          state(st), g(std::vector<float>(rows * heads)), beta(std::vector<float>(rows * heads)) {}
};

enum class Mode { Prefetch, Direct, Staged, Anchor };

void run(const KernelPlugin& plugin, int rank, int decode, int window, Mode mode)
{
    const bool prefetch = mode == Mode::Prefetch, anchor = mode == Mode::Anchor;
    const int prompts = prefetch ? 0 : 3, sequences = decode + prompts;
    const int depth = 2 + window, cv_pitch = channels * depth + 8;
    const int decode_rows = decode * window, slots = sequences * window;
    const int idx_pitch = window + 1;
    std::vector<int32_t> offsets{0}, local, cv_idx(sequences * 2, -1), st_idx(sequences * idx_pitch, -1);
    std::vector<int32_t> anchor_idx(sequences * 7, -1);
    for (int i = 0; i < sequences; ++i) {
        const int count = i < decode ? window : 63 + i - decode;
        cv_idx[2 * i] = sequences - 1 - i;
        for (int t = 0; t < (i < decode ? window : 1); ++t)
            st_idx[i * idx_pitch + t] = i + t * sequences;
        // The fixed-slot KV manager repeats each copy three times. Give the row an extra guard.
        for (int t = 0; t < 6; ++t) anchor_idx[i * 7 + t] = i + (t / 3) * sequences;
        offsets.push_back(offsets.back() + count);
        local.insert(local.end(), {0, count});
    }
    const int rows = offsets.back();
    const char* path = prefetch ? "prefetch" : anchor ? "anchor" : mode == Mode::Direct ? "direct" : "staged";
    std::printf("TP2 GDN rank %d %s, %d x %d decode, %d prefill rows\n",
                rank, path, decode, window, rows - decode_rows);
    const Device<int32_t> cu(offsets), single(local), ci(cv_idx), si(st_idx), anchors(anchor_idx);
    const Device<int32_t> accepted(std::vector<int32_t>(decode, 1)), context({0, 7, 128});
    std::mt19937 rng(19237 + rank);
    auto sample = [&] { return float(int(rng() % 511) - 255) / 256.0f; };
    auto bf16 = [&](int n) {
        std::vector<uint16_t> data(n);
        for (auto& x : data) x = rad_f32_to_bf16(sample());
        return data;
    };
    auto f32 = [&](int n) {
        std::vector<float> data(n);
        for (auto& x : data) x = sample();
        return data;
    };
    const Device<uint16_t> x(bf16(rows * x_pitch)), ab(bf16(rows * ab_pitch));
    const auto taps = bf16(channels * 4);
    const Device<uint16_t> weights(taps);
    // FP32 holds each BF16 tap exactly. Keep the isolated prefill on the
    // original 64-token convolution even when the batch uses shorter tiles.
    std::vector<float> widened(taps.size());
    std::transform(taps.begin(), taps.end(), widened.begin(),
                   [](uint16_t x) { return rad_bf16_to_f32(x); });
    const Device<float> ref_weights(widened);
    const Device<uint16_t> out_w(std::vector<uint16_t>(prefetch ? value * value : 1, 0x3f80));
    const Device<float> alog(f32(heads)), bias(f32(heads)), gain(f32(dim));
    // Keep a guard slot beyond both descriptors, along with padding between heads and slots.
    const auto cv = bf16((sequences + 1) * cv_pitch);
    auto st = f32((slots + 1) * state_pitch);
    if (prompts) std::fill_n(st.data() + decode * state_pitch, state_pitch, 0.0f);
    if (anchor) std::fill_n(st.data() + sequences * state_pitch, sequences * state_pitch, 0.0f);
    Buffers batch(cv, st, rows), ref(cv, st, rows);
    const auto* fused = plugin.row_or_throw(prefetch ? "gdn_conv_recurrent_prefetch_bf16"
                                                     : "gdn_conv_recurrent_update_k128_v128_bf16");
    const auto conv = plugin.sym<RadLaunchFn>("cdna_rad_gdn_conv_update");
    check(conv && fused->scratch, "GDN entry points");
    const auto recur = plugin.row_or_throw("gdn_recurrent_update_k128_v128_bf16")->launch;
    const auto prep = plugin.row_or_throw("gdn_conv_prep_w4_h128_bf16")->launch;
    const auto solve = plugin.row_or_throw("gdn_kkt_solve_k128_c64")->launch;
    const auto scan = plugin.row_or_throw("gdn_chunk_scan_k128_v128_c64")->launch;
    const auto gate = plugin.row_or_throw("gdn_gated_rmsnorm_h128_bf16")->launch;
    const RadParam params[] = {
        RAD_INT("head_k", dim), RAD_INT("head_v", dim), RAD_INT("n_head_v", heads),
        RAD_INT("conv_width", 4), RAD_INT("chunk", 64),
        mode == Mode::Staged || anchor ? RAD_RANGE("q_len", 1, 8) : RAD_INT("q_len", 1),
        RAD_INT("max_batch_tokens", rows), RAD_INT("channels", dim),
        RAD_STR("act", "sigmoid"),
        rad_devtest::pf64("scale", 1.0 / std::sqrt(double(dim))), rad_devtest::pf64("eps", 1e-6),
        RAD_INT("bytes", 1024 * 1024), RAD_INT("blocks", 16),
        RAD_STR("state_form", anchor ? "anchor" : "per_candidate"),
    };
    std::vector<RadParam> oracle_params(std::begin(params), std::end(params));
    oracle_params.back() = RAD_STR("state_form", "per_candidate");
    RadArgs args{};
    args.p = params; args.n_p = std::size(params);
    args.rank = rank; args.world_size = 2;
    if (fused->init)
        check(fused->init(params, args.n_p, rank, 2, &args.instance) == RAD_OK, "init recurrence");
    if (prefetch || mode == Mode::Direct)
        check(args.instance, "per-head GDN test needs allocated arrival counters");
    args.scratch_bytes = fused->scratch(&args);
    check(args.scratch_bytes > 0, "recurrence scratch size");
    const Device<uint8_t> work(std::vector<uint8_t>(args.scratch_bytes, 0xa5));
    args.scratch = work.p;
    hipStream_t stream = nullptr;
    hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create GDN stream");
    auto launch = [&](RadLaunchFn fn, std::initializer_list<RadTensor> tensors, const char* what) {
        RadArgs a = args;
        if (fn != fused->launch) {
            a.instance = nullptr;
            a.p = oracle_params.data();
        }
        a.t = tensors.begin(); a.n_t = int(tensors.size());
        check(fn(&a, stream) == RAD_OK, what);
    };
    auto issue = [&](int seq, bool isolated) {
        const bool prompt = seq >= decode;
        const int n = isolated ? 1 : prompt ? prompts : decode;
        const int base = isolated ? offsets[seq] : 0;
        const int tokens = offsets[seq + n] - base;
        const int first = offsets[seq], count = offsets[seq + n] - first;
        auto& buf = isolated ? ref : batch;
        const auto lengths = tens(isolated ? single.p + 2 * seq : cu.p + seq, RAD_I32, {n + 1});
        const auto ci_view = tens(ci.p + 2 * seq, RAD_I32, {n}, {2});
        const auto si_view = anchor && !isolated ? tens(anchors.p + 7 * seq, RAD_I32, {n, 6}, {7, 1})
                                                 : tens(si.p + idx_pitch * seq, RAD_I32, {n, window}, {idx_pitch, 1});
        const auto history = tens(buf.history.p, RAD_BF16, {sequences, channels, depth},
                                  {cv_pitch, depth, 1});
        const auto state = tens(buf.state.p, RAD_F32, {slots, heads, dim, dim},
                                {state_pitch, head_pitch, dim, 1});
        const auto input = tens(x.p + base * x_pitch, RAD_BF16, {tokens, channels}, {x_pitch, 1});
        const auto z = tens(x.p + first * x_pitch + channels, RAD_BF16, {count, value}, {x_pitch, 1});
        const auto a = tens(ab.p + base * ab_pitch, RAD_BF16, {tokens, heads}, {ab_pitch, 1});
        const auto b = tens(ab.p + base * ab_pitch + heads, RAD_BF16, {tokens, heads}, {ab_pitch, 1});
        const auto w = tens(weights.p, RAD_BF16, {channels, 4});
        const auto log = tens(alog.p, RAD_F32, {heads}), dt = tens(bias.p, RAD_F32, {heads});
        const auto norm = tens(gain.p, RAD_F32, {dim});
        const auto out = tens(buf.out.p + base * value, RAD_BF16, {tokens, heads, dim});
        const auto q = tens(buf.q.p + base * key, RAD_BF16, {tokens, groups, dim});
        const auto k = tens(buf.k.p + base * key, RAD_BF16, {tokens, groups, dim});
        const auto v = tens(buf.v.p + base * value, RAD_BF16, {tokens, heads, dim});
        if (prompt) {
            const auto g = tens(buf.g.p + base * heads, RAD_F32, {tokens, heads});
            const auto beta = tens(buf.beta.p + base * heads, RAD_F32, {tokens, heads});
            const auto inv = tens(buf.inverse.p + base * heads * 64, RAD_BF16, {tokens, heads, 64});
            const auto ctx = tens(context.p + (seq - decode), RAD_I32, {n});
            const auto taps_view = isolated ? tens(ref_weights.p, RAD_F32, {channels, 4}) : w;
            launch(prep, {input, taps_view, {}, log, dt, history, lengths, a, b, ci_view, ctx,
                          q, k, v, g, beta}, "prep");
            launch(solve, {k, beta, g, lengths, inv}, "KKT");
            launch(scan, {q, k, v, inv, g, beta, state, lengths, out, state, si_view}, "scan");
            const auto tail = tens(buf.out.p + first * value, RAD_BF16, {count, heads, dim});
            launch(gate, {tail, z, norm, tail}, "gated RMS norm");
        } else if (isolated) {
            launch(conv, {input, w, {}, history, ci_view, {}, lengths, q, k, v}, "standalone convolution");
            launch(recur, {q, k, v, a, b, log, dt, state, si_view, {}, lengths, z, norm, out}, "standalone recurrence");
        } else {
            const auto acc = window > 1 ? tens(accepted.p, RAD_I32, {n}) : RadTensor{};
            const auto pf = prefetch ? tens(out_w.p, RAD_BF16, {value, value}) : RadTensor{};
            launch(fused->launch, {input, w, {}, history, ci_view, a, b, log, dt, state, si_view,
                                  acc, lengths, z, norm, out, {}, {}, pf}, "batched recurrence");
        }
    };

    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    hipcheck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture mixed GDN");
    issue(0, false);
    if (prompts) issue(decode, false);
    hipcheck(hipStreamEndCapture(stream, &graph), "finish capture");
    hipcheck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate mixed GDN");
    hipcheck(hipGraphDestroy(graph), "destroy graph");
    const int steps = mode == Mode::Direct ? 4 : 2;
    for (int step = 0; step < steps; ++step) {
        if (step && prompts) upload(context, {63, 71, 193});
        if (step && window > 1) {
            // Read the accepted prefix without using the device's num_accepted indexing.
            // Each launch rewrites all candidates, so only the initial state needs moving.
            auto rc = ref.state.get();
            auto hist = ref.history.get();
            std::vector<int32_t> keep(decode);
            for (int i = 0; i < decode; ++i) {
                const int offset = i % window;
                keep[i] = offset + 1;
                if (!offset) continue;
                const int slot = st_idx[i * idx_pitch];
                for (int h = 0; h < heads; ++h) {
                    float* dst = rc.data() + slot * state_pitch + h * head_pitch;
                    std::copy_n(dst + offset * sequences * state_pitch, dim * dim, dst);
                }
                for (int c = 0; c < channels; ++c) {
                    auto* dst = hist.data() + cv_idx[i * 2] * cv_pitch + c * depth;
                    std::memmove(dst, dst + offset, 3 * sizeof(uint16_t));
                }
            }
            upload(accepted, keep);
            upload(ref.state, rc);
            upload(ref.history, hist);
        }
        // Anchor replay publishes the previous accepted state, then records this step's
        // candidates as factors. The oracle keeps all candidate states in separate slots.
        const auto committed = anchor ? ref.state.get() : std::vector<float>{};
        if (mode == Mode::Direct && step == 2) {
            // The per-head counters belong to the captured stream. A second
            // stream uses grouped heads and leaves the next replay intact.
            const auto owner = stream;
            hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "alternate stream");
            issue(0, false);
            issue(decode, false);
            hipcheck(hipStreamSynchronize(stream), "alternate GDN");
            hipcheck(hipStreamDestroy(stream), "destroy alternate stream");
            stream = owner;
        } else {
            hipcheck(hipGraphLaunch(exec, stream), "replay mixed GDN");
        }
        for (int i = 0; i < sequences; ++i) issue(i, true);
        hipcheck(hipStreamSynchronize(stream), "finish GDN");
        compare(batch.history, ref.history, "convolution history");
        if (anchor) {
            const auto actual = batch.state.get(), expected = ref.state.get();
            const int prefix = decode * state_pitch;
            for (int j = 0; j < prefix; ++j) {
                if (actual[j] != committed[j]) {
                    std::fprintf(stderr, "replayed anchor step %d at %d: %a vs %a\n",
                                 step, j, actual[j], committed[j]);
                    std::exit(1);
                }
            }
            check(!std::memcmp(actual.data() + prefix, expected.data() + prefix,
                               prompts * state_pitch * sizeof(float)), "prefill state beside anchor");
            check(!std::memcmp(actual.data() + slots * state_pitch, st.data() + slots * state_pitch,
                               state_pitch * sizeof(float)), "anchor guard");
        } else {
            compare(batch.state, ref.state, "FP32 recurrence state");
        }
        compare(batch.out, ref.out, "gated BF16 output");
        for (auto x : batch.out.get()) check(std::isfinite(rad_bf16_to_f32(x)), "unwritten or non-finite output");
        const auto staging = work.get();
        if (mode == Mode::Staged || anchor) {
            // The standalone convolution is the BF16 rounding boundary of the staged path.
            const size_t q_bytes = decode_rows * key * sizeof(uint16_t);
            const size_t v_bytes = decode_rows * value * sizeof(uint16_t);
            check(staging.size() >= 2 * q_bytes + v_bytes, "QKV staging capacity");
            check(!std::memcmp(staging.data(), ref.q.get().data(), q_bytes), "staged Q");
            check(!std::memcmp(staging.data() + q_bytes, ref.k.get().data(), q_bytes), "staged K");
            check(!std::memcmp(staging.data() + 2 * q_bytes, ref.v.get().data(), v_bytes), "staged V");
        } else {
            check(std::all_of(staging.begin(), staging.end(), [](uint8_t x) { return x == 0xa5; }),
                  "unexpected QKV staging on direct path");
        }
        if (prompts) {
            compare(batch.q, ref.q, "prefill Q", decode_rows * key);
            compare(batch.k, ref.k, "prefill K", decode_rows * key);
            compare(batch.v, ref.v, "prefill V", decode_rows * value);
            compare(batch.g, ref.g, "prefill decay");
            compare(batch.beta, ref.beta, "prefill beta");
            compare(batch.inverse, ref.inverse, "prefill inverse");
        }
    }
    hipcheck(hipGraphExecDestroy(exec), "destroy GDN instance");
    hipcheck(hipStreamDestroy(stream), "destroy GDN stream");
    if (fused->fini) fused->fini(args.instance);
}

// Feed identical, already projected rows to a single sequence in one call and
// across calls. Splits on a 64-token boundary preserve both the decay cumsum
// and the KKT systems. No BF16 rounding is allowed at the FP32 state handoff.
void prefill_pieces(const KernelPlugin& plugin, int rank)
{
    constexpr int capacity = 2048, depth = 3;
    std::mt19937 rng(61193 + rank);
    auto bf16 = [&](size_t n) {
        std::vector<uint16_t> data(n);
        for (auto& x : data) x = rad_f32_to_bf16(float(int(rng() % 511) - 255) / 256.0f);
        return data;
    };
    const auto projected = bf16(capacity * x_pitch);
    const Device<uint16_t> x(projected), ab(bf16(capacity * ab_pitch)), taps(bf16(channels * 4));
    // Slow decay keeps the incoming state visible well beyond each boundary.
    const Device<float> alog(std::vector<float>(heads, -4.0f)), dt(std::vector<float>(heads, -1.0f));
    const Device<float> gain(std::vector<float>(dim, 1.0f));
    const auto prep = plugin.row_or_throw("gdn_conv_prep_w4_h128_bf16")->launch;
    const auto solve = plugin.row_or_throw("gdn_kkt_solve_k128_c64")->launch;
    const auto scan = plugin.row_or_throw("gdn_chunk_scan_k128_v128_c64")->launch;
    const auto gate = plugin.row_or_throw("gdn_gated_rmsnorm_h128_bf16")->launch;
    const RadParam params[] = {
        RAD_INT("head_k", dim), RAD_INT("head_v", dim), RAD_INT("n_head_v", heads),
        RAD_INT("conv_width", 4), RAD_INT("chunk", 64), RAD_INT("channels", dim),
        RAD_STR("act", "sigmoid"), RAD_F64("eps", 1e-6), RAD_F64("scale", 1.0 / std::sqrt(double(dim))),
    };
    hipStream_t stream{};
    hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create prefill stream");
    auto launch = [&](RadLaunchFn fn, std::initializer_list<RadTensor> tensors, const char* what) {
        RadArgs a{};
        a.rank = rank; a.world_size = 2;
        a.p = params; a.n_p = std::size(params);
        a.t = tensors.begin(); a.n_t = int(tensors.size());
        check(fn(&a, stream) == RAD_OK, what);
    };
    auto test = [&](int rows, int limit) {
        std::printf("TP2 GDN rank %d, single sequence %d rows vs calls of up to %d rows\n",
                    rank, rows, limit);
        const auto cv = bf16(channels * depth);
        const std::vector<float> st(heads * dim * dim, 0.0f);
        Buffers whole(cv, st, rows), pieces(cv, st, rows);
        const std::vector<uint16_t> sentinel(rows * value, 0x7fc0);
        const Device<uint16_t> whole_gate(sentinel), pieces_gate(sentinel);
        // Each call has a fresh [0, count] cu_seqlens and a continuing context.
        std::vector<int32_t> meta{0, rows, 0};
        for (int start = 0; start < rows; start += limit)
            meta.insert(meta.end(), {0, std::min(limit, rows - start), start});
        const Device<int32_t> positions(meta);
        auto issue = [&](Buffers& buf, const Device<uint16_t>& gated, size_t i) {
            const int n = meta[i + 1], start = meta[i + 2];
            const auto cu = tens(positions.p + i, RAD_I32, {2});
            const auto ctx = tens(positions.p + i + 2, RAD_I32, {1});
            const auto slot = tens(positions.p, RAD_I32, {1});
            const auto history = tens(buf.history.p, RAD_BF16, {1, channels, depth});
            const auto state = tens(buf.state.p, RAD_F32, {1, heads, dim, dim});
            const auto input = tens(x.p + start * x_pitch, RAD_BF16, {n, channels}, {x_pitch, 1});
            const auto z = tens(x.p + start * x_pitch + channels, RAD_BF16, {n, value}, {x_pitch, 1});
            const auto a = tens(ab.p + start * ab_pitch, RAD_BF16, {n, heads}, {ab_pitch, 1});
            const auto b = tens(ab.p + start * ab_pitch + heads, RAD_BF16, {n, heads}, {ab_pitch, 1});
            const auto q = tens(buf.q.p + start * key, RAD_BF16, {n, groups, dim});
            const auto k = tens(buf.k.p + start * key, RAD_BF16, {n, groups, dim});
            const auto v = tens(buf.v.p + start * value, RAD_BF16, {n, heads, dim});
            const auto g = tens(buf.g.p + start * heads, RAD_F32, {n, heads});
            const auto beta = tens(buf.beta.p + start * heads, RAD_F32, {n, heads});
            const auto inv = tens(buf.inverse.p + start * heads * 64, RAD_BF16, {n, heads, 64});
            const auto raw = tens(buf.out.p + start * value, RAD_BF16, {n, heads, dim});
            const auto out = tens(gated.p + start * value, RAD_BF16, {n, heads, dim});
            launch(prep, {input, tens(taps.p, RAD_BF16, {channels, 4}), {},
                          tens(alog.p, RAD_F32, {heads}), tens(dt.p, RAD_F32, {heads}),
                          history, cu, a, b, slot, ctx, q, k, v, g, beta}, "prefill convolution");
            launch(solve, {k, beta, g, cu, inv}, "prefill KKT");
            launch(scan, {q, k, v, inv, g, beta, state, cu, raw, state, slot}, "prefill scan");
            launch(gate, {raw, z, tens(gain.p, RAD_F32, {dim}), out}, "prefill gated RMS norm");
        };
        issue(whole, whole_gate, 0);
        for (size_t i = 3; i < meta.size(); i += 3) issue(pieces, pieces_gate, i);
        hipcheck(hipStreamSynchronize(stream), "finish split prefill");
        compare(pieces.history, whole.history, "split convolution history");
        const auto history = pieces.history.get();
        for (int c = 0; c < channels; ++c)
            for (int t = 0; t < depth; ++t)
                check(history[c * depth + t] == projected[(rows - depth + t) * x_pitch + c],
                      "final convolution window");
        compare(pieces.q, whole.q, "split Q");
        compare(pieces.k, whole.k, "split K");
        compare(pieces.v, whole.v, "split V");
        compare(pieces.g, whole.g, "split decay");
        compare(pieces.beta, whole.beta, "split beta");
        compare(pieces.inverse, whole.inverse, "split KKT");
        compare(pieces.out, whole.out, "split scan output");
        compare(pieces.state, whole.state, "split FP32 state");
        compare(pieces_gate, whole_gate, "split gated output");
        for (auto y : pieces_gate.get())
            check(std::isfinite(rad_bf16_to_f32(y)), "unwritten or non-finite split output");
    };
    test(2048, 512);
    test(2048, 128);
    for (int tail : {63, 64, 65}) test(512 + tail, 512);
    hipcheck(hipStreamDestroy(stream), "destroy prefill stream");
}

// Embed a/b and QKVZ into wider GEMMs so the reference takes the original reduction
// (row split up to 16, then the LDS-tiled 128-column MFMA). Both keep their pitches.
void input_projections(const KernelPlugin& plugin, int rank)
{
    constexpr int k = 2048, lda = k + 8, qkvz = channels + value;
    constexpr uint16_t guard = 0x7fc0;
    std::mt19937 rng(89142 + rank);
    auto bf16 = [&](size_t count) {
        std::vector<uint16_t> v(count);
        for (auto& x : v) x = rad_f32_to_bf16(float(int(rng() % 65535) - 32767) / 32768.0f);
        return v;
    };
    const Device<uint16_t> w(bf16((qkvz + 128) * k));
    hipStream_t stream{};
    hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "projection stream");
    auto test = [&](int m, int n, int width) {
        const int ldy = n + 8;
        const auto project = plugin.row_or_throw(m <= 16 ? "gemm_nt_bf16_m16" : "gemm_nt_bf16_tiled")->launch;
        const Device<uint16_t> a(bf16(m * lda));
        const Device<uint16_t> out(std::vector<uint16_t>(m * ldy + 16, guard));
        const Device<uint16_t> ref(std::vector<uint16_t>(m * width));
        auto issue = [&](int cols, uint16_t* y, int pitch) {
            const RadTensor t[] = {
                tens(a.p, RAD_BF16, {m, k}, {lda, 1}), tens(w.p, RAD_BF16, {cols, k}),
                tens(y, RAD_BF16, {m, cols}, {pitch, 1}),
            };
            const RadParam p[] = { RAD_INT("M", m), RAD_INT("N", cols), RAD_INT("K", k),
                                   RAD_STR("dtype", "bf16") };
            RadArgs args{};
            args.rank = rank; args.world_size = 2;
            args.t = t; args.n_t = std::size(t);
            args.p = p; args.n_p = std::size(p);
            check(project(&args, stream) == RAD_OK, "input projection");
        };
        issue(width, ref.p, width);
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        hipcheck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture projection");
        issue(n, out.p, ldy);
        hipcheck(hipStreamEndCapture(stream, &graph), "end capture projection");
        hipcheck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate projection");
        hipcheck(hipGraphLaunch(exec, stream), "replay projection");
        hipcheck(hipStreamSynchronize(stream), "finish projection");
        hipcheck(hipGraphExecDestroy(exec), "destroy projection instance");
        hipcheck(hipGraphDestroy(graph), "destroy projection graph");
        const auto actual = out.get(), expected = ref.get();
        for (int i = 0; i < m; ++i) {
            check(std::equal(actual.begin() + i * ldy, actual.begin() + i * ldy + n,
                             expected.begin() + i * width), "projection reduction order");
            for (int j = n; j < ldy; ++j) check(actual[i * ldy + j] == guard, "projection pitch guard");
        }
        for (size_t i = m * ldy; i < actual.size(); ++i) check(actual[i] == guard, "projection tail guard");
    };
    for (int m : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 18, 31, 32, 33, 63, 64, 65, 127, 128, 129,
                  512, 4095, 4096, 4097, 6655, 6656, 6657, 8192})
        test(m, 2 * heads, m <= 16 ? 112 : 1024);
    // The adjacent row counts cover the tile change, full bands and tail bands.
    for (int m : {384, 385, 512, 513, 1024, 1025, 2048, 2049})
        test(m, qkvz, qkvz + 128);
    hipcheck(hipStreamDestroy(stream), "destroy projection stream");
}

} // namespace

int main(int argc, char** argv)
{
    check(argc == 2, "usage: cdna2_gdn_state_device_test path/to/libcdna2");
    if (const int rc = rad_devtest::require_hip_device()) return rc;
    int count = 0;
    hipcheck(hipGetDeviceCount(&count), "count devices");
    if (count < 2) return 77;
    for (int rank = 0; rank < 2; ++rank) {
        hipDeviceProp_t props{};
        hipcheck(hipGetDeviceProperties(&props, rank), "device properties");
        if (std::strncmp(props.gcnArchName, "gfx90a", 6)) return 77;
    }
    KernelPlugin plugin;
    plugin.open_or_throw(argv[1]);
    for (int rank = 0; rank < 2; ++rank) {
        hipcheck(hipSetDevice(rank), "select GDN device");
        prefill_pieces(plugin, rank);
        input_projections(plugin, rank);
        run(plugin, rank, 1, 1, Mode::Prefetch);
        for (int rows : {16, 17}) {
            run(plugin, rank, rows, 1, Mode::Direct);
            run(plugin, rank, rows, 1, Mode::Staged);
        }
        run(plugin, rank, 4, 4, Mode::Staged);
        run(plugin, rank, 4, 4, Mode::Anchor);
    }
    std::printf("TP2 GDN batched output, convolution and recurrence matched isolated sequences\n");
}
