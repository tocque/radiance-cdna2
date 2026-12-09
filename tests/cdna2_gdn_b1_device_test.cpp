/* Compare the fused TP2/TP4 decode shapes with the CDNA2 standalone pair. */
#include "device_test_util.h"
#include "rad_plugin.h"

#include <cstdint>
#include <iterator>
#include <random>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::tens;

constexpr int kDim = 128, kConvWidth = 4;
constexpr int kSlots = 2, kSteps = 24;

void check(bool pass, const char* what, int step = -1)
{
    if (!pass) {
        std::fprintf(stderr, "%s (step %d)\n", what, step);
        std::exit(1);
    }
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

void run(RadLaunchFn conv, const RadKernelInfo& recur, const RadKernelInfo& fused,
         int world, int heads, int rows, bool accepted_offsets, bool expect_fused)
{
    const int key_heads = heads / 2;
    const int key_width = key_heads * kDim, value_width = heads * kDim;
    const int width = 2 * key_width + value_width;
    std::mt19937 gen(19237);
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
    const int state_cols = accepted_offsets ? 3 : 1;
    const int steps = kSteps + (expect_fused ? 2 : 0);
    const Device<uint16_t> x(bf16(steps * rows * width)), w(bf16(width * kConvWidth));
    const Device<uint16_t> ab(bf16(steps * rows * 2 * heads)), z(bf16(steps * rows * value_width));
    const Device<float> alog(f32(heads)), dtb(f32(heads)), norm(f32(kDim));
    // Reverse convolution slots so they are different from the recurrence slots.
    const Device<int32_t> ci({1, 0}), si({0, 1, 0}), cu({0, 1, 2}), accepted({1, 2, 3}), masked({-1});
    const Device<int32_t> outside({kSlots});
    // Allocate a guard slot beyond each tensor descriptor and compare it along with the cache.
    const auto initial_conv = bf16((kSlots + 1) * width * state_len);
    const auto initial_recur = f32((kSlots + 1) * heads * kDim * kDim);
    const Device<uint16_t> cv0(initial_conv), cv1(initial_conv);
    const Device<float> rc0(initial_recur), rc1(initial_recur);
    const Device<uint16_t> q{std::vector<uint16_t>(rows * key_width)}, k{std::vector<uint16_t>(rows * key_width)};
    const Device<uint16_t> v{std::vector<uint16_t>(rows * value_width)};
    const Device<uint16_t> out0{std::vector<uint16_t>(rows * value_width)}, out1{std::vector<uint16_t>(rows * value_width)};
    const RadParam params[] = {
        RAD_INT("q_len", 8), RAD_INT("head_k", kDim), RAD_INT("head_v", kDim),
        RAD_INT("conv_width", kConvWidth), RAD_INT("n_head_v", heads),
        RAD_STR("state_form", "per_candidate"), RAD_STR("act", "sigmoid"),
        rad_devtest::pf64("scale", 0.08838834764831845), rad_devtest::pf64("eps", 1.0e-6),
    };
    RadArgs f{};
    f.world_size = world;
    f.p = params;
    f.n_p = std::size(params);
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
    const RadTensor conv0 = tens(cv0.p, RAD_BF16, {kSlots, width, state_len});
    const RadTensor conv1 = tens(cv1.p, RAD_BF16, {kSlots, width, state_len});
    const RadTensor state0 = tens(rc0.p, RAD_F32, {kSlots, heads, kDim, kDim});
    const RadTensor state1 = tens(rc1.p, RAD_F32, {kSlots, heads, kDim, kDim});
    const RadTensor o0 = tens(out0.p, RAD_BF16, {rows, heads, kDim});
    const RadTensor o1 = tens(out1.p, RAD_BF16, {rows, heads, kDim});
    hipStream_t stream = nullptr;
    hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");

    for (int step = 0; step < steps; ++step) {
        const RadTensor input = tens(x.p + step * rows * width, RAD_BF16, {rows, width});
        auto* const ab_rows = ab.p + step * rows * 2 * heads;
        const RadTensor a = tens(ab_rows, RAD_BF16, {rows, heads}, {2 * heads, 1});
        const RadTensor b = tens(ab_rows + heads, RAD_BF16, {rows, heads}, {2 * heads, 1});
        const RadTensor zg = tens(z.p + step * rows * value_width, RAD_BF16, {rows, value_width});
        const RadTensor acc = accepted_offsets ? tens(accepted.p + step % 3, RAD_I32, {1}) : RadTensor{};
        const bool check_padding = rows == 1 && !accepted_offsets;
        const RadTensor cv_idx = tens(check_padding && step == kSteps - 1 ? masked.p : ci.p,
                                      RAD_I32, {rows});
        const RadTensor rc_idx = tens(check_padding && (step == kSteps - 2 || step == kSteps - 1)
                                          ? masked.p : si.p,
                                      RAD_I32, {rows, state_cols});
        const RadTensor tc[] = {input, weights, {}, conv0, cv_idx, acc, len, tq, tk, tv};
        const RadTensor tr[] = {tq, tk, tv, a, b, log, bias, state0, rc_idx, acc, len, zg, norm_w, o0};
        const bool conv_outside = step == kSteps, recur_outside = step == kSteps + 1;
        const RadTensor tf[] = {
            input, weights, {}, conv1, conv_outside ? tens(outside.p, RAD_I32, {1}) : cv_idx,
            a, b, log, bias, state1, recur_outside ? tens(outside.p, RAD_I32, {1, 1}) : rc_idx,
            acc, len, zg, norm_w, o1,
        };
        RadArgs c = f, r = f;
        c.t = tc;
        c.n_t = std::size(tc);
        r.t = tr;
        r.n_t = std::size(tr);
        f.t = tf;
        f.n_t = std::size(tf);
        if (!conv_outside)
            check(conv(&c, stream) == RAD_OK, "standalone convolution launch", step);
        if (!conv_outside && !recur_outside)
            check(recur.launch(&r, stream) == RAD_OK, "standalone recurrence launch", step);
        check(fused.launch(&f, stream) == RAD_OK, "fused launch", step);
        hipcheck(hipStreamSynchronize(stream), "GDN sync");
        compare(cv0, cv1, "convolution state", step);
        compare(rc0, rc1, "recurrence state", step);
        compare(out0, out1, "output", step);
    }
    check((work.get() == pristine) == expect_fused,
          expect_fused ? "B1 path staged Q/K/V" : "split path did not stage Q/K/V");
    hipcheck(hipStreamDestroy(stream), "destroy stream");
}

}  // namespace

int main(int argc, char** argv)
{
    const bool split = argc == 3 && std::strcmp(argv[2], "--split") == 0;
    check(argc == 2 || split, "usage: cdna2_gdn_b1_device_test path/to/libcdna2 [--split]");
    if (const int rc = rad_devtest::require_hip_device()) return rc;
    hipDeviceProp_t props{};
    hipcheck(hipGetDeviceProperties(&props, 0), "device properties");
    if (std::strncmp(props.gcnArchName, "gfx90a", 6) != 0) return 77;
    if (split) {
        check(setenv("RADIANCE_CDNA2_VARIANTS", "baseline", 1) == 0, "force split");
    } else {
        check(unsetenv("RADIANCE_CDNA2_VARIANTS") == 0, "use default variants");
    }
    KernelPlugin plugin;
    check(plugin.open(argv[1], false), "open CDNA2 plugin");
    const auto conv = reinterpret_cast<RadLaunchFn>(dlsym(plugin.handle, "cdna_rad_gdn_conv_update"));
    const auto* recur = plugin.row("gdn_recurrent_update_k128_v128_bf16");
    const auto* fused = plugin.row("gdn_conv_recurrent_update_k128_v128_bf16");
    check(conv && recur && fused && fused->scratch, "lookup GDN rows");
    run(conv, *recur, *fused, 4, 8, 1, false, !split);
    run(conv, *recur, *fused, 2, 16, 1, false, !split);
    if (!split) {
        run(conv, *recur, *fused, 4, 8, 1, true, false);
        run(conv, *recur, *fused, 4, 8, 2, false, false);
        run(conv, *recur, *fused, 2, 8, 1, false, false);
    }
    std::printf("CDNA2 GDN output and both state caches matched in every case\n");
}
