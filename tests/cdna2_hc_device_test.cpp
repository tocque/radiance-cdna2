/* Qwen4 BF16 HC read against libref on one gfx90a GCD. */
#include "device_test_util.h"
#include "rad_plugin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::tens;

constexpr int kWidth = 2048;
constexpr int kStreams = 4;
constexpr int kLowRank = 256;
constexpr int kGuard = 16;
constexpr uint16_t kSentinel = 0x7fc1;

void require(bool condition, const char* message)
{
    if (condition) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

void check(int status, const char* operation)
{
    if (status == RAD_OK) return;
    std::fprintf(stderr, "%s returned %d\n", operation, status);
    std::exit(1);
}

float sample(uint32_t& state, float scale)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (static_cast<int>(state >> 24) - 128) * (scale / 128.0f);
}

std::vector<uint16_t> guarded(int rows, int pitch)
{
    return std::vector<uint16_t>(2 * kGuard + rows * pitch, kSentinel);
}

std::vector<uint16_t> matrix(int rows, int width, int pitch, uint32_t seed, float scale)
{
    auto data = guarded(rows, pitch);
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < width; ++j)
            data[kGuard + r * pitch + j] = rad_f32_to_bf16(sample(seed, scale));
    return data;
}

void compare(const char* operand, const std::vector<uint16_t>& got,
             const std::vector<uint16_t>& want, int rows, int width, int pitch,
             std::ofstream* output)
{
    double err_sq = 0.0, want_sq = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const bool value = i >= kGuard && i < size_t(kGuard + rows * pitch) &&
                           (i - kGuard) % pitch < size_t(width);
        if (!value) {
            if (got[i] == kSentinel && want[i] == kSentinel) continue;
            std::fprintf(stderr, "%s guard changed at element %zu\n", operand, i);
            std::exit(1);
        }
        const double actual = rad_bf16_to_f32(got[i]);
        const double expected = rad_bf16_to_f32(want[i]);
        const double error = std::abs(actual - expected);
        if (!(error <= 0.003 + 0.01 * std::abs(expected))) {
            std::fprintf(stderr, "%s row %zu column %zu got %.9g expected %.9g\n", operand,
                         (i - kGuard) / pitch, (i - kGuard) % pitch, actual, expected);
            std::exit(1);
        }
        err_sq += error * error;
        want_sq += expected * expected;
    }
    if (!(err_sq <= 0.004 * 0.004 * want_sq)) {
        std::fprintf(stderr, "%s relative L2 error %.6g exceeds 0.004\n", operand,
                     std::sqrt(err_sq / want_sq));
        std::exit(1);
    }
    if (output) {
        for (int r = 0; r < rows; ++r)
            output->write(reinterpret_cast<const char*>(got.data() + kGuard + r * pitch),
                          width * sizeof(uint16_t));
        require(output->good(), "write HC output dump");
    }
}

void verify(const RadKernelInfo& gpu, const RadKernelInfo& ref, hipStream_t stream, int rows,
            bool inject, bool f32_gain, bool odd_pitch, std::ofstream* output,
            bool stress_exponents = true, int lowrank = kLowRank, int width = kWidth,
            bool write_first = false)
{
    const int hidden = width * kStreams;
    const int x_pitch = width + 11;
    constexpr int inject_pitch = kStreams + 3;
    const int up_pitch = lowrank + (odd_pitch ? 5 : 8);
    const int h_pitch = hidden + (odd_pitch ? 3 : 16);
    const int down_pitch = hidden + (odd_pitch ? 5 : 8);
    const int injw_pitch = hidden + (odd_pitch ? 7 : 24);
    auto h = matrix(rows, hidden, h_pitch, 13643, 1.0f);
    auto down = matrix(lowrank, hidden, down_pitch, 384, 0.03125f);
    auto up = matrix(hidden, lowrank, up_pitch, 7177, 0.25f);
    auto injw = matrix(kStreams, hidden, injw_pitch, 5001, 0.0625f);
    auto x = write_first ? matrix(rows, width, x_pitch, 987, 0.5f) : guarded(rows, x_pitch);
    auto prev = matrix(rows, kStreams, inject_pitch, 294, 1.5f);
    auto inj = guarded(rows, inject_pitch);
    std::vector<float> gain(hidden);
    uint32_t gain_seed = 48709;
    for (float& v : gain) v = sample(gain_seed, 0.375f) + 0.00093f;

    // The first stream mixes ordinary activations with two values below the FP16 range.
    // BF16-only products there either cancel or change the down gate by a finite amount.
    if (stress_exponents) {
        gain[1] = gain[0];
        for (int r = 0; r < rows; ++r) {
            auto* row = h.data() + kGuard + r * h_pitch;
            row[0] = rad_f32_to_bf16((r + 1) * 0x1p-27f);
            row[1] = rad_f32_to_bf16(-(r + 1) * 0x1p-27f);
            for (int j = 0; j < width; ++j) {
                row[width + j] = rad_f32_to_bf16(rad_bf16_to_f32(row[width + j]) * 0x1p20f);
                row[2 * width + j] = rad_f32_to_bf16(rad_bf16_to_f32(row[2 * width + j]) * 0x1p-11f);
            }
        }
        for (int j = 0; j < lowrank; ++j) {
            auto* weight = down.data() + kGuard + j * down_pitch;
            weight[0] = rad_f32_to_bf16(0x1p28f);
            weight[1] = (j % 2 == 0) ? weight[0] : 0;
        }
    }

    std::vector<uint16_t> gain_bf16(hidden);
    std::transform(gain.begin(), gain.end(), gain_bf16.begin(), [](float v) { return rad_f32_to_bf16(v); });
    const Device<uint16_t> dh(h), dd(down), du(up), diw(injw), dx(x), dinj(inj), dwb(gain_bf16);
    const Device<float> dwf(gain);
    const Device<uint16_t> dprev(prev);
    const auto tensors = [&](uint16_t* hv, float* wf, uint16_t* wb, uint16_t* dv, uint16_t* uv,
                             uint16_t* iwv, uint16_t* xv, uint16_t* iv, uint16_t* pv) {
        return std::array{
            tens(hv + kGuard, RAD_BF16, {rows, hidden}, {h_pitch, 1}),
            f32_gain ? tens(wf, RAD_F32, {hidden}) : tens(wb, RAD_BF16, {hidden}),
            tens(dv + kGuard, RAD_BF16, {lowrank, hidden}, {down_pitch, 1}),
            tens(uv + kGuard, RAD_BF16, {hidden, lowrank}, {up_pitch, 1}),
            inject ? tens(iwv + kGuard, RAD_BF16, {kStreams, hidden}, {injw_pitch, 1}) : RadTensor{},
            tens(xv + kGuard, RAD_BF16, {rows, width}, {x_pitch, 1}),
            inject ? tens(iv + kGuard, RAD_BF16, {rows, kStreams}, {inject_pitch, 1}) : RadTensor{},
            RadTensor{}, RadTensor{}, RadTensor{}, RadTensor{},
            tens(pv + kGuard, RAD_BF16, {rows, kStreams}, {inject_pitch, 1}),
        };
    };
    const auto host = tensors(h.data(), gain.data(), gain_bf16.data(), down.data(), up.data(),
                              injw.data(), x.data(), inj.data(), prev.data());
    const auto device = tensors(dh.p, dwf.p, dwb.p, dd.p, du.p, diw.p, dx.p, dinj.p, dprev.p);
    const auto params = { RAD_INT("M", rows), RAD_INT("n", width), RAD_INT("hc", kStreams),
                          RAD_INT("lowrank", lowrank), RAD_STR("dtype", "bf16"), RAD_STR("mix", "bf16"),
                          RAD_F64("eps", 1e-6), RAD_F64("wadd", 1.0) };
    RadArgs args{};
    args.t = host.data();
    args.n_t = write_first ? host.size() : 7;
    args.p = params.begin();
    args.n_p = params.size();
    check(ref.launch(&args, nullptr), ref.name);

    args.t = device.data();
    args.scratch_bytes = gpu.scratch(&args);
    require(args.scratch_bytes > 0, "HC read scratch size");
    constexpr size_t scratch_guard = 256;
    constexpr uint8_t scratch_sentinel = 0xff;
    const Device<uint8_t> scratch(std::vector<uint8_t>(args.scratch_bytes + 2 * scratch_guard,
                                                       scratch_sentinel));
    args.scratch = scratch.p + scratch_guard;
    if (write_first) {
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        hipcheck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture HC write/read");
        check(gpu.launch(&args, stream), gpu.name);
        hipcheck(hipStreamEndCapture(stream, &graph), "finish HC capture");
        hipcheck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate HC graph");
        hipcheck(hipGraphLaunch(exec, stream), "replay HC write/read");
        hipcheck(hipStreamSynchronize(stream), "finish HC replay");
        hipcheck(hipGraphExecDestroy(exec), "destroy HC replay");
        hipcheck(hipGraphDestroy(graph), "destroy HC graph");
        require(dprev.get() == prev, "HC modified previous injection");
    } else {
        check(gpu.launch(&args, stream), gpu.name);
        hipcheck(hipStreamSynchronize(stream), "finish HC read");
    }
    require(dh.get() == h, "HC residual differs from reference");
    const auto scratch_data = scratch.get();
    const auto untouched = [](uint8_t v) { return v == scratch_sentinel; };
    require(std::all_of(scratch_data.begin(), scratch_data.begin() + scratch_guard, untouched) &&
            std::all_of(scratch_data.end() - scratch_guard, scratch_data.end(), untouched),
            "HC read modified scratch guards");
    compare("mixed output", dx.get(), x, rows, width, x_pitch, output);
    compare("injection gates", dinj.get(), inj, inject ? rows : 0, kStreams, inject_pitch, output);
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "usage: %s libcdna2.so libref.so [raw-output-file]\n", argv[0]);
        return 2;
    }
    int count = 0, device = -1;
    if (hipGetDeviceCount(&count) == hipSuccess) {
        for (int i = 0; i < count; ++i) {
            hipDeviceProp_t props{};
            hipcheck(hipGetDeviceProperties(&props, i), "HC device properties");
            if (std::strncmp(props.gcnArchName, "gfx90a", 6) == 0) {
                device = i;
                break;
            }
        }
    }
    if (device < 0) {
        std::puts("requires a gfx90a GCD");
        return 77;
    }
    hipcheck(hipSetDevice(device), "select gfx90a");
    KernelPlugin cdna2, libref;
    cdna2.open_or_throw(argv[1], false);
    libref.open_or_throw(argv[2], false);
    const auto* gpu = cdna2.row("hc_read_bf16");
    const auto* ref = libref.row("ref_hc_read");
    require(gpu && gpu->launch && gpu->scratch && ref && ref->launch, "missing HC read rows");

    std::ofstream output_file;
    if (argc == 4) {
        output_file.open(argv[3], std::ios::binary);
        require(output_file.good(), "open HC output dump");
    }
    std::ofstream* output = argc == 4 ? &output_file : nullptr;
    hipStream_t stream = nullptr;
    hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create HC stream");
    for (int rows : {1, 2, 3, 4, 5}) {
        for (bool inject : {false, true}) {
            for (bool f32_gain : {false, true}) {
                std::fprintf(stderr, "HC read M=%d inject=%d gain=%s\n", rows, inject,
                             f32_gain ? "f32" : "bf16");
                verify(*gpu, *ref, stream, rows, inject, f32_gain, false, output);
            }
        }
    }
    std::fprintf(stderr, "HC read M=4 inject=1 gain=f32 with odd pitches\n");
    verify(*gpu, *ref, stream, 4, true, true, true, output);
    for (int rows : {8, 15, 16, 17, 18}) {
        std::fprintf(stderr, "HC read M=%d inject=1 gain=f32\n", rows);
        verify(*gpu, *ref, stream, rows, true, true, false, output);
    }
    for (int rows : {31, 32, 33, 63, 64, 65}) {
        std::fprintf(stderr, "HC read M=%d inject=1 gain=f32\n", rows);
        verify(*gpu, *ref, stream, rows, true, true, false, output, false);
    }
    std::fprintf(stderr, "HC read M=8 inject=1 gain=f32 with odd pitches\n");
    verify(*gpu, *ref, stream, 8, true, true, true, output);
    // The second HC chunk has five rows and also runs the batch norm when enabled.
    // A smaller projection keeps the reference check focused on chunk indexing.
    std::fprintf(stderr, "HC read M=261 lowrank=32 inject=1 gain=bf16 with odd pitches\n");
    verify(*gpu, *ref, stream, 261, true, false, true, output, false, 32);
    // Both the small and split-K tails must use the second chunk's injection offset.
    for (int rows : {259, 261})
        verify(*gpu, *ref, stream, rows, true, false, false, output, false);
    // Last output read has no injection. Check a partial channel tile separately.
    verify(*gpu, *ref, stream, 16, false, false, false, output);
    verify(*gpu, *ref, stream, 17, true, true, true, output, false, 128, kWidth + 8);
    // The last wave owns a partial row tile. Exercise both the shared
    // input panel and the masked last column of the up projection.
    verify(*gpu, *ref, stream, 97, true, true, true, output, false, 128, kWidth + 8);
    verify(*gpu, *ref, stream, 129, false, false, false, output, false);
    const auto* wr = cdna2.row("hc_write_read_bf16");
    const auto* wr_ref = libref.row("ref_hc_write_read");
    require(wr && wr->launch && wr->scratch && wr_ref && wr_ref->launch, "missing HC write/read rows");
    for (int rows : {16, 17, 257})
        verify(*wr, *wr_ref, stream, rows, true, false, false, output, false, kLowRank, kWidth, true);
    // Four complete chunks can share N and d, followed by a 17-row
    // split-K tail. Check the scratch transition and injection offset.
    verify(*wr, *wr_ref, stream, 1024 + 17, true, false, false, output, false, kLowRank, kWidth, true);
    hipcheck(hipStreamDestroy(stream), "destroy HC stream");
    if (output) {
        output_file.close();
        require(output_file.good(), "close HC output dump");
    }
    std::puts("CDNA2 Qwen4 BF16 HC read checks passed");
}
