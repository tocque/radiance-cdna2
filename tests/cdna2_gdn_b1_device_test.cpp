/* Compare the fused TP2/TP4 decode shapes with the CDNA2 standalone pair. */
#include "device_test_util.h"
#include "rad_plugin.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <random>
#include <thread>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::tens;

constexpr int kDim = 128, kConvWidth = 4;
constexpr int kSlots = 2, kSteps = 24;
constexpr int kBenchLayers = 30;

void check(bool pass, const char* what, int step = -1)
{
    if (!pass) {
        std::fprintf(stderr, "%s (step %d)\n", what, step);
        std::exit(1);
    }
}

template <class Launch>
hipGraphExec_t capture(hipStream_t stream, int layers, int nodes, Launch issue)
{
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    hipcheck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture GDN graph");
    for (int layer = 0; layer < layers; ++layer) issue(layer);
    hipcheck(hipStreamEndCapture(stream, &graph), "end GDN capture");
    size_t node_count = 0;
    hipcheck(hipGraphGetNodes(graph, nullptr, &node_count), "count GDN graph nodes");
    check(node_count == size_t(nodes), "GDN graph launch count");
    hipcheck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate GDN graph");
    hipcheck(hipGraphDestroy(graph), "destroy GDN graph");
    return exec;
}

void bench_graph(hipGraphExec_t graph, hipStream_t stream, int world, bool per_head)
{
    constexpr int replays = 8;
    hipEvent_t begin = nullptr, end = nullptr;
    hipcheck(hipEventCreate(&begin), "create GDN start event");
    hipcheck(hipEventCreate(&end), "create GDN end event");
    for (int i = 0; i < replays; ++i) hipcheck(hipGraphLaunch(graph, stream), "warm GDN graph");
    hipcheck(hipStreamSynchronize(stream), "synchronize GDN warmup");
    std::array<float, 16> samples{};
    for (float& us : samples) {
        hipcheck(hipEventRecord(begin, stream), "record GDN start");
        for (int i = 0; i < replays; ++i) hipcheck(hipGraphLaunch(graph, stream), "time GDN graph");
        hipcheck(hipEventRecord(end, stream), "record GDN end");
        hipcheck(hipEventSynchronize(end), "finish GDN graph timing");
        float ms = 0.0f;
        hipcheck(hipEventElapsedTime(&ms, begin, end), "GDN elapsed time");
        us = 1000.0f * ms / (replays * kBenchLayers);
    }
    std::sort(samples.begin(), samples.end());
    std::printf("TP%d GDN %s, %d layer states, graph us/layer median %.3f, min %.3f, max %.3f\n",
                world, per_head ? "per-head" : "grouped", kBenchLayers,
                (samples[7] + samples[8]) * 0.5, samples.front(), samples.back());
    hipcheck(hipEventDestroy(begin), "destroy GDN start event");
    hipcheck(hipEventDestroy(end), "destroy GDN end event");
}

template <typename T>
void compare(const Device<T>& a, const Device<T>& b, const char* what, int step)
{
    const auto x = a.get(), y = b.get();
    for (size_t i = 0; i < x.size(); ++i) {
        if (std::memcmp(&x[i], &y[i], sizeof(T)) != 0) {
            std::fprintf(stderr, "%s differs at index %zu on step %d\n", what, i, step);
            std::exit(1);
        }
    }
}

void check_input_ab(const RadKernelInfo& fused, const RadKernelInfo& small_gemm, int rows)
{
    constexpr int n = 529;
    const int ab_n = rows % 2 ? 16 : 32;
    const int k = rows % 2 ? 520 : 2048;
    const int lda = k + 8, ldy = n + 5, ldy_ab = ab_n + 3;
    constexpr uint16_t sentinel = 0xA5A5;
    std::mt19937 gen(19237);
    std::uniform_real_distribution<float> sample(-0.5f, 0.5f);
    auto bf16 = [&](size_t size) {
        std::vector<uint16_t> values(size);
        for (auto& value : values) value = rad_f32_to_bf16(sample(gen));
        return values;
    };
    const auto a = bf16(rows * lda), w = bf16(n * k);
    const Device<uint16_t> da(a), dw(w), dw_ab(bf16(ab_n * k));
    const Device<uint16_t> y(std::vector<uint16_t>(rows * ldy, sentinel));
    const std::vector<uint16_t> ab_init(rows * ldy_ab, sentinel);
    const Device<uint16_t> y_ab(ab_init), ab_ref(ab_init);
    const RadParam params[] = { RAD_INT("M", rows), RAD_INT("N", n), RAD_INT("K", k),
                                RAD_INT("ab_n", ab_n), RAD_STR("dtype", "bf16") };
    const RadTensor tensors[] = {
        tens(da.p, RAD_BF16, {rows, k}, {lda, 1}), tens(dw.p, RAD_BF16, {n, k}),
        tens(dw_ab.p, RAD_BF16, {ab_n, k}), tens(y.p, RAD_BF16, {rows, n}, {ldy, 1}),
        tens(y_ab.p, RAD_BF16, {rows, ab_n}, {ldy_ab, 1}),
    };
    RadOpdDesc shape{};
    check(fused.opd_shape && fused.opd_shape(params, std::size(params), 4, &shape) == RAD_OK &&
          shape.dtype == RAD_BF16 && shape.rank == 2 && shape.shape[0] == rows && shape.shape[1] == ab_n,
          "GDN input+a/b registered shape", rows);
    RadArgs args{};
    args.p = params; args.n_p = std::size(params);
    args.t = tensors; args.n_t = std::size(tensors);
    hipStream_t stream = nullptr;
    hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create GDN projection stream");
    check(fused.launch(&args, stream) == RAD_OK, "fused GDN input+a/b launch", rows);

    for (int row = 0; row < rows; row += 16) {
        const int take = std::min(16, rows - row);
        const RadParam p[] = { RAD_INT("M", take), RAD_INT("N", ab_n), RAD_INT("K", k),
                               RAD_STR("dtype", "bf16") };
        const RadTensor t[] = {
            tens(da.p + row * lda, RAD_BF16, {take, k}, {lda, 1}), tensors[2],
            tens(ab_ref.p + row * ldy_ab, RAD_BF16, {take, ab_n}, {ldy_ab, 1}),
        };
        args.p = p; args.n_p = std::size(p);
        args.t = t; args.n_t = std::size(t);
        check(small_gemm.launch(&args, stream) == RAD_OK, "standalone GDN a/b launch", rows);
    }
    hipcheck(hipStreamSynchronize(stream), "finish GDN projection comparison");
    compare(y_ab, ab_ref, "GDN a/b exact output and padding", rows);
    const auto got = y.get();
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < n; ++col) {
            double ref = 0.0;
            for (int j = 0; j < k; ++j) {
                const double x = rad_bf16_to_f32(a[row * lda + j]);
                const double weight = rad_bf16_to_f32(w[col * k + j]);
                ref += x * weight;
            }
            const double actual = rad_bf16_to_f32(got[row * ldy + col]);
            check(std::fabs(actual - ref) <= 0.005 * std::max(1.0, std::fabs(ref)),
                  "GDN main projection BF16 output", rows);
        }
        for (int col = n; col < ldy; ++col)
            check(got[row * ldy + col] == sentinel, "GDN main projection output padding", rows);
    }
    hipcheck(hipStreamDestroy(stream), "destroy GDN projection stream");
}

void run(RadLaunchFn conv, const RadKernelInfo& recur, const RadKernelInfo& fused,
         int world, int heads, int rows, bool accepted_offsets, bool expect_fused,
         bool per_head, bool benchmark = false, std::barrier<>* peers = nullptr, unsigned seed = 19237)
{
    const bool direct_batch = rows > 1 && expect_fused;
    const bool graph = benchmark || peers || direct_batch;
    const int key_heads = heads / 2;
    const int key_width = key_heads * kDim, value_width = heads * kDim;
    const int width = 2 * key_width + value_width;
    std::mt19937 gen(seed);
    auto sample = [&] { return float(int(gen() % 511) - 255) / 256.0f; };
    auto bf16 = [&](size_t size) {
        std::vector<uint16_t> values(size);
        for (auto& value : values) value = rad_f32_to_bf16(sample());
        return values;
    };
    auto f32 = [&](size_t size) {
        std::vector<float> values(size);
        for (auto& value : values) value = sample();
        return values;
    };
    const int state_len = kConvWidth - 1 + (accepted_offsets ? 2 : 0);
    const int state_cols = accepted_offsets ? 3 : direct_batch ? 2 : 1;
    const int slots = std::max(kSlots, rows);
    const int cv_idx_pitch = direct_batch ? 2 : 1;
    const int x_pitch = width + (direct_batch ? 8 : 0);
    const int ab_pitch = 2 * heads + (direct_batch ? 4 : 0);
    const int z_pitch = value_width + (direct_batch ? 4 : 0);
    const int o_pitch = value_width + (direct_batch ? 4 : 0);
    const int steps = benchmark ? kBenchLayers : (graph ? 6 : kSteps + (expect_fused ? 2 : 0));
    const int layers = graph ? steps : 1;
    const Device<uint16_t> x(bf16(steps * rows * x_pitch)), w(bf16(width * kConvWidth));
    const Device<uint16_t> ab(bf16(steps * rows * ab_pitch)), z(bf16(steps * rows * z_pitch));
    const Device<float> alog(f32(heads)), dtb(f32(heads)), norm(f32(kDim));
    // Reverse convolution slots so they are different from the recurrence slots.
    std::vector<int32_t> cv_indices(rows * cv_idx_pitch, -1), st_indices(rows * state_cols, -1);
    std::vector<int32_t> offsets(rows + 1, rows);
    for (int i = 0; i < rows; ++i) {
        offsets[i] = i;
        cv_indices[i * cv_idx_pitch] = slots - 1 - i;
        st_indices[i * state_cols] = i;
    }
    if (accepted_offsets) {
        st_indices[1] = 1;
        st_indices[2] = 0;
    }
    const Device<int32_t> ci(cv_indices), si(st_indices), cu(offsets), accepted({1, 2, 3});
    cv_indices[(rows - 1) * cv_idx_pitch] = -1;
    st_indices[(rows - 1) * state_cols] = -1;
    const Device<int32_t> ci_masked(cv_indices), si_masked(st_indices), outside({slots});
    // Allocate a guard slot beyond each tensor descriptor and compare it along with the cache.
    const size_t conv_pitch = (slots + 1) * width * state_len;
    const size_t recur_pitch = (slots + 1) * heads * kDim * kDim;
    const size_t output_pitch = rows * o_pitch;
    const auto initial_conv = bf16(layers * conv_pitch);
    const auto initial_recur = f32(layers * recur_pitch);
    const Device<uint16_t> cv0(initial_conv), cv1(initial_conv);
    const Device<float> rc0(initial_recur), rc1(initial_recur);
    const Device<uint16_t> q{std::vector<uint16_t>(rows * key_width)}, k{std::vector<uint16_t>(rows * key_width)};
    const Device<uint16_t> v{std::vector<uint16_t>(rows * value_width)};
    const Device<uint16_t> out0{std::vector<uint16_t>(layers * output_pitch)};
    const Device<uint16_t> out1{std::vector<uint16_t>(layers * output_pitch)};
    const RadParam params[] = {
        RAD_INT("q_len", direct_batch ? 1 : 8), RAD_INT("max_batch_tokens", rows),
        RAD_INT("head_k", kDim), RAD_INT("head_v", kDim),
        RAD_INT("conv_width", kConvWidth), RAD_INT("n_head_v", heads),
        RAD_STR("state_form", "per_candidate"), RAD_STR("act", "sigmoid"),
        rad_devtest::pf64("scale", 0.08838834764831845), rad_devtest::pf64("eps", 1.0e-6),
    };
    RadArgs f{};
    f.world_size = world;
    f.rank = 0;
    f.p = params;
    f.n_p = std::size(params);
    if (fused.init)
        check(fused.init(f.p, f.n_p, f.rank, f.world_size, &f.instance) == RAD_OK, "GDN fused init");
    if (per_head && expect_fused)
        check(f.instance != nullptr, "GDN per-head counter instance");
    const int64_t scratch = fused.scratch(&f);
    check(scratch > 0, "fused GDN scratch size");
    const std::vector<uint8_t> pristine((size_t)scratch, uint8_t{0xA5});
    const Device<uint8_t> work(pristine);
    f.scratch = work.p;
    f.scratch_bytes = scratch;
    const RadTensor weights = tens(w.p, RAD_BF16, {width, kConvWidth});
    const RadTensor log = tens(alog.p, RAD_F32, {heads});
    const RadTensor bias = tens(dtb.p, RAD_F32, {heads});
    const RadTensor norm_w = tens(norm.p, RAD_F32, {kDim});
    const RadTensor len = tens(cu.p, RAD_I32, {rows + 1});
    const RadTensor tq = tens(q.p, RAD_BF16, {rows, key_heads, kDim});
    const RadTensor tk = tens(k.p, RAD_BF16, {rows, key_heads, kDim});
    const RadTensor tv = tens(v.p, RAD_BF16, {rows, heads, kDim});
    hipStream_t stream = nullptr;
    hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");

    auto issue = [&](int step, bool reference) {
        const int layer = graph ? step : 0;
        const auto& cv = reference ? cv0 : cv1;
        const auto& rc = reference ? rc0 : rc1;
        const auto& out = reference ? out0 : out1;
        const RadTensor cv_cache = tens(cv.p + layer * conv_pitch, RAD_BF16, {slots, width, state_len});
        const RadTensor state = tens(rc.p + layer * recur_pitch, RAD_F32, {slots, heads, kDim, kDim});
        const RadTensor o = tens(out.p + layer * output_pitch, RAD_BF16, {rows, heads, kDim},
                                 {o_pitch, kDim, 1});
        const RadTensor input = tens(x.p + step * rows * x_pitch, RAD_BF16, {rows, width}, {x_pitch, 1});
        auto* const ab_rows = ab.p + step * rows * ab_pitch;
        const RadTensor a = tens(ab_rows, RAD_BF16, {rows, heads}, {ab_pitch, 1});
        const RadTensor b = tens(ab_rows + heads, RAD_BF16, {rows, heads}, {ab_pitch, 1});
        const RadTensor zg = tens(z.p + step * rows * z_pitch, RAD_BF16, {rows, value_width}, {z_pitch, 1});
        const RadTensor acc = accepted_offsets ? tens(accepted.p + step % 3, RAD_I32, {1}) : RadTensor{};
        const bool check_padding = !benchmark && !accepted_offsets && expect_fused;
        const int recur_pad = graph ? 2 : kSteps - 2;
        const int conv_pad = graph ? 4 : kSteps - 1;
        const RadTensor cv_idx = tens(check_padding && step == conv_pad ? ci_masked.p : ci.p,
                                      RAD_I32, {rows}, {cv_idx_pitch});
        const RadTensor rc_idx = tens(check_padding && (step == recur_pad || step == conv_pad)
                                          ? si_masked.p : si.p,
                                      RAD_I32, {rows, state_cols});
        const bool conv_outside = !graph && step == kSteps;
        const bool recur_outside = !graph && step == kSteps + 1;
        RadArgs args = f;
        if (reference) {
            const RadTensor tc[] = {input, weights, {}, cv_cache, cv_idx, acc, len, tq, tk, tv};
            const RadTensor tr[] = {tq, tk, tv, a, b, log, bias, state, rc_idx, acc, len, zg, norm_w, o};
            args.instance = nullptr;
            args.t = tc;
            args.n_t = std::size(tc);
            if (!conv_outside)
                check(conv(&args, stream) == RAD_OK, "standalone convolution launch", step);
            args.t = tr;
            args.n_t = std::size(tr);
            if (!conv_outside && !recur_outside)
                check(recur.launch(&args, stream) == RAD_OK, "standalone recurrence launch", step);
        } else {
            const RadTensor tf[] = {
                input, weights, {}, cv_cache, conv_outside ? tens(outside.p, RAD_I32, {1}) : cv_idx,
                a, b, log, bias, state, recur_outside ? tens(outside.p, RAD_I32, {1, 1}) : rc_idx,
                acc, len, zg, norm_w, o,
            };
            args.t = tf;
            args.n_t = std::size(tf);
            check(fused.launch(&args, stream) == RAD_OK, "fused launch", step);
        }
    };
    auto compare_step = [&](int step) {
        compare(cv0, cv1, "convolution state", step);
        compare(rc0, rc1, "recurrence state", step);
        compare(out0, out1, "output", step);
    };
    if (graph) {
        if (peers) peers->arrive_and_wait();
        const auto candidate = capture(stream, steps, steps, [&](int layer) { issue(layer, false); });
        if (benchmark) {
            bench_graph(candidate, stream, world, per_head);
        } else {
            const auto reference = capture(stream, steps, 2 * steps, [&](int layer) { issue(layer, true); });
            if (peers) peers->arrive_and_wait();
            constexpr int replays = 12;
            for (int i = 0; i < replays; ++i) {
                hipcheck(hipGraphLaunch(candidate, stream), "replay fused GDN");
                hipcheck(hipGraphLaunch(reference, stream), "replay split GDN");
            }
            hipcheck(hipStreamSynchronize(stream), "GDN replay sync");
            compare_step(replays);
            hipcheck(hipGraphExecDestroy(reference), "destroy split graph instance");
            if (peers) peers->arrive_and_wait();
        }
        hipcheck(hipGraphExecDestroy(candidate), "destroy fused graph instance");
    } else {
        for (int step = 0; step < steps; ++step) {
            issue(step, true);
            issue(step, false);
            hipcheck(hipStreamSynchronize(stream), "GDN sync");
            compare_step(step);
        }
    }
    check((work.get() == pristine) == expect_fused,
          expect_fused ? "B1 path staged Q/K/V" : "split path did not stage Q/K/V");
    hipcheck(hipStreamDestroy(stream), "destroy stream");
    if (fused.fini) fused.fini(f.instance);
}

}  // namespace

int main(int argc, char** argv)
{
    const char* usage = "usage: cdna2_gdn_b1_device_test path/to/libcdna2 [--split | --grouped | --per-head] [--bench]";
    check(argc >= 2, usage);
    bool split = false, grouped = false, benchmark = false, explicit_per_head = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--split") == 0) split = true;
        else if (std::strcmp(argv[i], "--grouped") == 0) grouped = true;
        else if (std::strcmp(argv[i], "--bench") == 0) benchmark = true;
        else if (std::strcmp(argv[i], "--per-head") == 0) explicit_per_head = true;
        else check(false, usage);
    }
    check((int)split + (int)grouped + (int)explicit_per_head <= 1 && !(split && benchmark), usage);
    const bool per_head = !split && !grouped;
    if (const int rc = rad_devtest::require_hip_device()) return rc;
    hipDeviceProp_t props{};
    hipcheck(hipGetDeviceProperties(&props, 0), "device properties");
    if (std::strncmp(props.gcnArchName, "gfx90a", 6) != 0) return 77;
    hipcheck(hipSetDevice(0), "select GDN device");
    if (split) {
        check(setenv("RADIANCE_CDNA2_VARIANTS", "baseline", 1) == 0, "force split");
    } else if (grouped) {
        check(setenv("RADIANCE_CDNA2_VARIANTS", "gdn-fused-b1,gdn-input-ab", 1) == 0, "force grouped GDN");
    } else {
        check(unsetenv("RADIANCE_CDNA2_VARIANTS") == 0, "use default variants");
    }
    KernelPlugin plugin;
    check(plugin.open(argv[1], false), "open CDNA2 plugin");
    const auto conv = reinterpret_cast<RadLaunchFn>(dlsym(plugin.handle, "cdna_rad_gdn_conv_update"));
    const auto* recur = plugin.row("gdn_recurrent_update_k128_v128_bf16");
    const auto* fused = plugin.row("gdn_conv_recurrent_update_k128_v128_bf16");
    check(conv && recur && fused && fused->scratch, "lookup GDN rows");
    if (benchmark) {
        for (const int world : {4, 2})
            run(conv, *recur, *fused, world, 32 / world, 1, false, true, per_head, true);
        return 0;
    }
    run(conv, *recur, *fused, 4, 8, 1, false, !split, per_head);
    run(conv, *recur, *fused, 2, 16, 1, false, !split, per_head);
    if (!split) {
        const auto* input_ab = plugin.row("gdn_input_ab_bf16");
        const auto* small_gemm = plugin.row("gemm_nt_bf16_m16");
        check(input_ab && small_gemm, "lookup GDN fused input and standalone GEMM rows");
        for (const int rows : {5, 16, 17, 64}) check_input_ab(*input_ab, *small_gemm, rows);
        run(conv, *recur, *fused, 4, 8, 1, true, false, per_head);
        run(conv, *recur, *fused, 4, 8, 2, false, false, per_head);
        run(conv, *recur, *fused, 2, 8, 1, false, false, per_head);
        for (const int world : {2, 4})
            for (const int rows : {2, 4, 8, 16})
                run(conv, *recur, *fused, world, 32 / world, rows, false, true, per_head);
    }
    if (per_head) {
        for (const int world : {4, 2}) {
            std::barrier peers(2);
            auto replay = [&](unsigned seed) {
                hipcheck(hipSetDevice(0), "select GDN replay device");
                run(conv, *recur, *fused, world, 32 / world, 1, false, true,
                    per_head, false, &peers, seed);
            };
            std::thread other(replay, 19847);
            replay(19237);
            other.join();
        }
    }
    std::printf("CDNA2 GDN output and both state caches matched in every case\n");
}
