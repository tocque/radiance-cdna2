/* Exact CDNA2 collectives on two or four visible gfx90a GCDs. */
#include "device_test_util.h"
#include "rad_plugin.h"
#include "../libcdna2/cdna2_variants.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <functional>
#include <thread>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::tens;

#define CHECK(expr) do { \
    if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } \
} while (0)

constexpr int kCols = 73, kRows = 228;
constexpr int kGatherCapacity = kRows * kCols, kReduceCapacity = kGatherCapacity * 2;
// An aligned slot with short and partial stripes interspersed between vector reductions.
static_assert(kReduceCapacity % 8 == 0);
constexpr std::array<int, 11> kElems{
    kReduceCapacity, 267, 1, 16384, 17907, 2047, 2048, 2049, 32768, 32776, 16384,
};
constexpr std::array<int, kElems.size()> kRowsUsed{ 1, kRows, 23, 76, 3, 12, 6, 2, 4, 8, 1 };

uint16_t bf16_input(int rank, int pass, int step, int i) {
    // The cancellation on odd elements distinguishes ascending order from pairwise summation.
    constexpr float adversarial[] = { 1.0e10f, 1.0f, -1.0e10f, 2.0f };
    const float v = i & 1 ? adversarial[rank] : float((rank * 11 + pass * 7 + step + i) % 101 - 50);
    return rad_f32_to_bf16(v);
}

uint32_t gather_input(int rank, int pass, int step, int i) {
    return (i & 1 ? 0xffc00000u : 0x7fc00000u) | (unsigned(rank) << 19) |
           (unsigned(pass) << 16) | (unsigned(step) << 13) | unsigned(i % 8192);
}

void run_rank(int rank, int device, int world, const RadKernelInfo& reduce,
              const RadKernelInfo& gather, std::barrier<>& ranks) {
    hipcheck(hipSetDevice(device), "set device");
    hipStream_t queue = nullptr;
    hipcheck(hipStreamCreateWithFlags(&queue, hipStreamNonBlocking), "create stream");

    const RadParam rp[] = { RAD_INT("world_size", world), RAD_INT("numel", kReduceCapacity),
                           RAD_STR("dtype", "bf16"), RAD_INT("tp_group", 1), RAD_INT("exact", 1) };
    const RadParam gp[] = { RAD_INT("world_size", world), RAD_INT("numel", kGatherCapacity),
                           RAD_STR("dtype", "f32"), RAD_INT("tp_group", 1), RAD_INT("row", kCols) };
    RadArgs ar{}, ag{};
    for (RadArgs* a : { &ar, &ag }) {
        a->rank = rank;
        a->world_size = world;
        a->n_t = 2;
    }
    ar.p = rp;
    ar.n_p = std::size(rp);
    ag.p = gp;
    ag.n_p = std::size(gp);
    CHECK(reduce.init(rp, ar.n_p, rank, world, &ar.instance) == RAD_OK);
    CHECK(gather.init(gp, ag.n_p, rank, world, &ag.instance) == RAD_OK);

    const int x_pitch = kCols + 3, y_pitch = kCols * world + 5;
    const size_t rx_step = kReduceCapacity, gx_step = kRows * x_pitch, gy_step = kRows * y_pitch;
    std::vector<uint16_t> hr(kElems.size() * rx_step);
    std::vector<uint32_t> hg(kElems.size() * gx_step);
    // The last reduction is vector-aligned on just one rank. Both ranks must
    // publish each 256-element stripe under the same ticket regardless of alignment.
    const auto input_start = [&](size_t step) {
        return step * rx_step + (rank == 0 && step + 1 == kElems.size() ? 1 : 0);
    };
    const Device<uint16_t> xr(hr), yr(hr);
    const Device<uint32_t> xg(hg), yg(std::vector<uint32_t>(kElems.size() * gy_step));

    // Equal byte capacities must still distinguish per-block ranges at different element widths.
    const RadTensor wrong[] = { tens(xr.p, RAD_BF16, { 1 }), tens(yr.p, RAD_BF16, { 1 }) };
    RadArgs wrong_args = ar;
    wrong_args.t = wrong;
    wrong_args.instance = ag.instance;
    CHECK(reduce.launch(&wrong_args, queue) == RAD_E_SHAPE);

    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    // Device construction and readback use the legacy stream. Keep them outside every capture.
    ranks.arrive_and_wait();
    hipcheck(hipStreamBeginCapture(queue, hipStreamCaptureModeThreadLocal), "begin capture");
    for (size_t step = 0; step < kElems.size(); ++step) {
        const RadTensor rt[] = { tens(xr.p + input_start(step), RAD_BF16, { kElems[step] }),
                                 tens(yr.p + step * rx_step, RAD_BF16, { kElems[step] }) };
        const RadTensor gt[] = {
            tens(xg.p + step * gx_step, RAD_U32, { kRowsUsed[step], kCols }, { x_pitch, 1 }),
            tens(yg.p + step * gy_step, RAD_U32, { kRowsUsed[step], kCols * world }, { y_pitch, 1 }),
        };
        ar.t = rt;
        ag.t = gt;
        CHECK(reduce.launch(&ar, queue) == RAD_OK);
        CHECK(gather.launch(&ag, queue) == RAD_OK);
    }
    hipcheck(hipStreamEndCapture(queue, &graph), "end capture");
    ranks.arrive_and_wait();
    hipcheck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

    for (int pass = 0; pass < 6; ++pass) {
        for (size_t step = 0; step < kElems.size(); ++step) {
            for (int i = 0; i < kElems[step]; ++i)
                hr[input_start(step) + i] = bf16_input(rank, pass, step, i);
            for (int row = 0; row < kRowsUsed[step]; ++row)
                for (int col = 0; col < kCols; ++col)
                    hg[step * gx_step + row * x_pitch + col] =
                        gather_input(rank, pass, step, row * kCols + col);
        }
        hipcheck(hipMemcpyAsync(xr.p, hr.data(), hr.size() * sizeof(hr[0]),
                               hipMemcpyHostToDevice, queue), "copy reduce input");
        hipcheck(hipMemcpyAsync(xg.p, hg.data(), hg.size() * sizeof(hg[0]),
                               hipMemcpyHostToDevice, queue), "copy gather input");
        hipcheck(hipGraphLaunch(exec, queue), "replay");
        hipcheck(hipStreamSynchronize(queue), "finish replay");
        const auto reduced = yr.get();
        const auto gathered = yg.get();
        for (size_t step = 0; step < kElems.size(); ++step) {
            for (int i = 0; i < kElems[step]; ++i) {
                float sum = 0.0f;
                for (int r = 0; r < world; ++r) sum += rad_bf16_to_f32(bf16_input(r, pass, step, i));
                CHECK(reduced[step * rx_step + i] == rad_f32_to_bf16(sum));
            }
            for (int row = 0; row < kRowsUsed[step]; ++row)
                for (int col = 0; col < kCols * world; ++col)
                    CHECK(gathered[step * gy_step + row * y_pitch + col] ==
                          gather_input(col / kCols, pass, step, row * kCols + col % kCols));
        }
    }
    hipcheck(hipGraphExecDestroy(exec), "destroy replay");
    hipcheck(hipGraphDestroy(graph), "destroy graph");
    hipcheck(hipStreamDestroy(queue), "destroy stream");
    reduce.fini(ar.instance);
    gather.fini(ag.instance);
}

void check(const KernelPlugin& plugin, const std::vector<int>& devices, bool peer) {
    const auto* reduce = plugin.row(peer ? "cdna_all_reduce_bf16" : "cdna_all_reduce_bf16_host");
    const auto* gather = plugin.row(peer ? "cdna_all_gather_u32" : "cdna_all_gather_u32_host");
    CHECK(reduce && reduce->init && reduce->fini && reduce->launch);
    CHECK(gather && gather->init && gather->fini && gather->launch);
    std::vector<std::thread> ranks;
    const int world = devices.size();
    std::barrier capture_gate(world);
    for (int rank = 0; rank < world; ++rank)
        ranks.emplace_back(run_rank, rank, devices[rank], world,
                           std::cref(*reduce), std::cref(*gather), std::ref(capture_gate));
    for (auto& r : ranks) r.join();
    std::printf("TP%d %s graph replay passed\n", world, peer ? "peer" : "pinned host");
}

struct HcKernels {
    const RadKernelInfo& reduce;
    const RadKernelInfo& write;
    const RadKernelInfo& gather;
    const RadKernelInfo& reduce_write;
    const RadKernelInfo& gather_reduce_write;
};

enum class HcInput { Partial, GatherBf16, GatherF32 };

struct HcCase {
    int rows;
    HcInput input;
    bool pitched_y;
    bool shared = false;
    int offset = 0;
    bool mixed_top_k = false;
    bool mixed_pitch = false;
};

// Compare aligned and mixed-width TP2 reductions with an all-scalar
// peer reference. Use the same device arithmetic for NaNs and signed zeros.
template <size_t N>
void check_ar_stripes(int rank, hipStream_t queue, const RadKernelInfo& reduce,
                      std::barrier<>& ranks, const std::array<int, N>& lengths) {
    constexpr uint16_t terms[][2] = {
        {0x8000, 0x8000}, {0x0000, 0x8000}, {0x7f80, 0xff80}, {0x7f80, 0x3f80},
        {0x7fc3, 0x3f80}, {0x3f80, 0xffa1}, {0x3f80, 0x3b80}, {0x3f81, 0x3b80},
        {0x7f83, 0xffa1}, {0xffc0, 0x7fc1},
    };
    // Leave room for a one-element offset without misaligning the next input.
    std::array<size_t, N + 1> offsets{};
    for (size_t i = 0; i < lengths.size(); ++i) offsets[i + 1] = offsets[i] + ((lengths[i] + 8) & ~7);
    const int capacity = *std::max_element(lengths.begin(), lengths.end()) + 8;
    const RadParam params[] = {RAD_INT("world_size", 2), RAD_INT("numel", capacity),
                               RAD_STR("dtype", "bf16"), RAD_INT("exact", 1), RAD_INT("tp_group", 3)};
    RadArgs ar{};
    ar.rank = rank;
    ar.world_size = 2;
    ar.p = params;
    ar.n_p = std::size(params);
    ar.n_t = 1;
    CHECK(reduce.init(ar.p, ar.n_p, rank, 2, &ar.instance) == RAD_OK);
    const auto start = [&](size_t step) {
        // Alternate which peer is misaligned on the last two steps.
        return offsets[step] + (step + 2 >= lengths.size() && int(step % 2) == rank);
    };
    std::vector<uint16_t> x(offsets.back(), 0x449a);
    const Device<uint16_t> inout(x), scalar(x);
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    ranks.arrive_and_wait();
    hipcheck(hipStreamBeginCapture(queue, hipStreamCaptureModeThreadLocal), "capture TP2 stripes");
    for (size_t step = 0; step < lengths.size(); ++step) {
        for (bool reference : {false, true}) {
            // A non-vector length forces the reference to use scalar transfers
            // even when the group permits unaligned vector inputs.
            const int n = lengths[step] + (reference && lengths[step] % 8 == 0);
            uint16_t* p = reference ? scalar.p + offsets[step] + 1 : inout.p + start(step);
            const RadTensor t = tens(p, RAD_BF16, {n});
            ar.t = &t;
            CHECK(reduce.launch(&ar, queue) == RAD_OK);
        }
    }
    hipcheck(hipStreamEndCapture(queue, &graph), "end TP2 stripes");
    ranks.arrive_and_wait();
    hipcheck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate TP2 stripes");
    for (int pass = 0; pass < 3; ++pass) {
        auto ref = x;
        for (size_t step = 0; step < lengths.size(); ++step) {
            for (int i = 0; i < lengths[step]; ++i) {
                const auto value = i < (int)std::size(terms) ? terms[i][rank] :
                    bf16_input(rank, pass, (int)step, i);
                x[start(step) + i] = ref[offsets[step] + 1 + i] = value;
            }
        }
        const size_t bytes = x.size() * sizeof(x[0]);
        hipcheck(hipMemcpyAsync(inout.p, x.data(), bytes, hipMemcpyHostToDevice, queue));
        hipcheck(hipMemcpyAsync(scalar.p, ref.data(), bytes, hipMemcpyHostToDevice, queue));
        hipcheck(hipStreamSynchronize(queue), "finish TP2 inputs");
        ranks.arrive_and_wait();
        if (rank == pass % 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        hipcheck(hipGraphLaunch(exec, queue), "replay TP2 stripes");
        hipcheck(hipStreamSynchronize(queue), "finish TP2 stripes");
        const auto got = inout.get();
        const auto expected = scalar.get();
        for (size_t step = 0; step < lengths.size(); ++step) {
            std::copy_n(expected.data() + offsets[step] + 1, lengths[step], x.data() + start(step));
        }
        CHECK(got == x);
    }
    hipcheck(hipGraphExecDestroy(exec), "destroy TP2 stripes executable");
    hipcheck(hipGraphDestroy(graph), "destroy TP2 stripes graph");
    reduce.fini(ar.instance);
}

void check_hc_rank(int rank, int device, int world, HcKernels k, std::barrier<>& ranks,
                   int capacity_rows) {
    constexpr int n = 2048, hc = 4, top_k = 8, max_rows = 64;
    constexpr int max_slots = max_rows * top_k;
    constexpr std::array cases{
        HcCase{1, HcInput::GatherBf16, true, true},
        HcCase{2, HcInput::GatherF32, false},
        HcCase{3, HcInput::GatherBf16, false, true},
        HcCase{3, HcInput::GatherBf16, true},
        HcCase{4, HcInput::GatherBf16, false, true},
        HcCase{5, HcInput::GatherF32, false, true},
        HcCase{8, HcInput::GatherBf16, false, true},
        HcCase{16, HcInput::GatherF32, false, true},
        HcCase{32, HcInput::GatherBf16, false, true},  // 256 slots fit the CTA's LDS inverse.
        HcCase{33, HcInput::GatherBf16, false, true},
        HcCase{4, HcInput::GatherF32, true},
        HcCase{33, HcInput::GatherBf16, true, true},
        HcCase{2, HcInput::Partial, false},
        HcCase{3, HcInput::Partial, false},
        HcCase{4, HcInput::Partial, false},
        HcCase{5, HcInput::Partial, false},
        HcCase{6, HcInput::Partial, false},
        HcCase{7, HcInput::Partial, false},
        HcCase{8, HcInput::Partial, false},
        HcCase{16, HcInput::Partial, false},
        HcCase{16, HcInput::Partial, true},
        HcCase{33, HcInput::Partial, false},
        HcCase{64, HcInput::Partial, false},
        HcCase{1, HcInput::Partial, true},
        HcCase{64, HcInput::Partial, true},
        HcCase{33, HcInput::Partial, false, false, 0, false, true},
        HcCase{1, HcInput::Partial, false},
        HcCase{1, HcInput::GatherF32, true, false, 1},
        HcCase{1, HcInput::GatherBf16, false, true, 0, true},
    };
    constexpr int xld = n + 3, hld = hc * n + 5, ild = hc + 1, eld = n + 7;
    const auto x_pitch = [&](size_t step) {
        // Have rank 1 fuse a pitched write while rank 0 reduces a flat vector.
        return cases[step].pitched_y || (cases[step].mixed_pitch && world == 2 && rank == 1) ? xld : n;
    };
    const bool allow_mixed_top_k = world == 2 || !cdna2_variant_enabled(Cdna2Variant::TwoShot);
    const auto gather_top_k = [&](const HcCase& test) {
        // The extra slot sends one rank through standalone gather and ordinary all-reduce.
        return top_k + (test.mixed_top_k && allow_mixed_top_k && rank == world - 1);
    };
    constexpr size_t xstep = max_rows * xld, ystep = max_rows * n;
    constexpr size_t hstep = max_rows * hld, istep = max_rows * ild;
    constexpr size_t estep = max_slots * eld;
    constexpr uint16_t padding = 0x449a;
    hipcheck(hipSetDevice(device), "set HC device");
    hipStream_t queue = nullptr;
    hipcheck(hipStreamCreateWithFlags(&queue, hipStreamNonBlocking), "create HC stream");

    const RadParam reduce_p[] = {RAD_INT("world_size", world), RAD_INT("numel", capacity_rows * n),
                                 RAD_STR("dtype", "bf16"), RAD_INT("exact", 1), RAD_INT("tp_group", 2)};
    const RadParam hc_p[] = {RAD_INT("M", capacity_rows), RAD_INT("n", n), RAD_INT("hc", hc),
                             RAD_INT("world_size", world), RAD_STR("dtype", "bf16"), RAD_INT("wire", 0),
                             RAD_INT("tp_group", 2)};
    const RadParam gather_p[] = {RAD_INT("top_k", top_k), RAD_INT("M", capacity_rows), RAD_INT("n", n),
                                 RAD_INT("hc", hc), RAD_INT("world_size", world),
                                 RAD_STR("dtype", "bf16"), RAD_INT("wire", 0), RAD_INT("tp_group", 2),
                                 RAD_STR("act", "sigmoid")};
    RadArgs ar{}, a{}, ag{};
    for (RadArgs* args : {&ar, &a, &ag}) {
        args->rank = rank;
        args->world_size = world;
    }
    ar.p = reduce_p;
    ar.n_p = std::size(reduce_p);
    a.p = hc_p;
    a.n_p = std::size(hc_p);
    ag.p = gather_p;
    ag.n_p = std::size(gather_p);
    CHECK(k.reduce.init(ar.p, ar.n_p, rank, world, &ar.instance) == RAD_OK);
    CHECK(k.reduce_write.init(a.p, a.n_p, rank, world, &a.instance) == RAD_OK);
    CHECK(k.gather_reduce_write.init(ag.p, ag.n_p, rank, world, &ag.instance) == RAD_OK);

    if (world == 2 && capacity_rows == max_rows) {
        constexpr std::array buffered{
            8, 264, 16376, 16384, 16392, 32768, 65528, 65536, 65544, 98296, 98304, 98312,
            131064, 131072, 131080, 196600, 196608, 196616, 245752, 245760, 245768, 262144,
            294904, 294912, 294920, 393216, 786424, 786432, 786440, 2056, 32768,
        };
        // Vary the grid and the late rank while reusing one 8 MiB slot.
        constexpr std::array prefill{
            4194296, 8, 2048, 8192, 32760, 32768, 32776, 262136, 262144, 262152,
            1048568, 1048576, 1048584, 4194295, 2056, 4194296,
        };
        check_ar_stripes(rank, queue, k.reduce, ranks, buffered);
        check_ar_stripes(rank, queue, k.reduce, ranks, prefill);
    }

    std::vector<uint16_t> x(cases.size() * xstep, padding), y(cases.size() * ystep);
    std::vector<uint16_t> h(cases.size() * hstep), inj(cases.size() * istep);
    std::vector<uint16_t> experts(cases.size() * estep), shared(x.size());
    std::vector<uint16_t> bweights(cases.size() * max_slots), gates(cases.size() * max_rows);
    std::vector<float> fweights(bweights.size());
    std::vector<int32_t> order(bweights.size());
    for (size_t step = 0; step < cases.size(); ++step) {
        const int slots = cases[step].rows * gather_top_k(cases[step]);
        const bool empty = cases[step].offset && rank == world - 1;
        for (int i = 0; i < slots; ++i) {
            order[step * max_slots + i] = empty || i % 7 == 0 ? -1 : slots - 1 - i;
            fweights[step * max_slots + i] = float(i % 29 - 14) / 29.f;
            bweights[step * max_slots + i] = rad_f32_to_bf16(fweights[step * max_slots + i]);
        }
    }
    const Device<uint16_t> dx(x), dy(y), dh(h), ref_h(h), di(inj), de(experts), ds(shared), dg(gates),
                           dbw(bweights);
    const Device<float> dfw(fweights);
    const int scratch_slots = capacity_rows * top_k;
    const Device<int32_t> dout(order), scratch(std::vector<int32_t>(2 * scratch_slots));
    ag.scratch = scratch.p;
    ag.scratch_bytes = scratch_slots * sizeof(int32_t);
    CHECK(k.gather_reduce_write.scratch(&ag) == ag.scratch_bytes);

    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    ranks.arrive_and_wait();
    hipcheck(hipStreamBeginCapture(queue, hipStreamCaptureModeThreadLocal), "begin HC capture");
    for (size_t step = 0; step < cases.size(); ++step) {
        const HcCase& test = cases[step];
        const int M = test.rows;
        const int off = test.offset;
        const RadTensor xr = tens(dx.p + step * xstep + off, RAD_BF16, {M, n}, {x_pitch(step), 1});
        const RadTensor yr = tens(dy.p + step * ystep, RAD_BF16, {M, n});
        const RadTensor gain = tens(di.p + step * istep, RAD_BF16, {M, hc}, {ild, 1});
        const RadTensor hx = tens(dh.p + step * hstep + off, RAD_BF16, {M, hc * n}, {hld, 1});
        const RadTensor hy = tens(ref_h.p + step * hstep + off, RAD_BF16, {M, hc * n}, {hld, 1});
        const RadTensor xh[] = {xr, gain, hx};
        const RadTensor yh[] = {yr, gain, hy};
        if (test.input == HcInput::Partial) {
            a.t = xh;
            a.n_t = std::size(xh);
            CHECK(k.reduce_write.launch(&a, queue) == RAD_OK);
        } else {
            const int case_top_k = gather_top_k(test);
            const int slots = M * case_top_k;
            std::array<RadTensor, 8> gt{};
            gt[0] = tens(de.p + step * estep + off, RAD_BF16, {slots, n}, {eld, 1});
            gt[1] = test.input == HcInput::GatherF32 ? tens(dfw.p + step * max_slots, RAD_F32, {M, case_top_k})
                                                    : tens(dbw.p + step * max_slots, RAD_BF16, {M, case_top_k});
            gt[2] = tens(dout.p + step * max_slots, RAD_I32, {slots});
            if (test.shared) {
                gt[3] = tens(ds.p + step * xstep, RAD_BF16, {M, n}, {xld, 1});
                gt[4] = tens(dg.p + step * max_rows, RAD_BF16, {M, 1});
            }
            gt[5] = xr;
            gt[6] = gain;
            gt[7] = hx;
            auto params = std::to_array(gather_p);
            params.front() = RAD_INT("top_k", case_top_k);
            params[1] = RAD_INT("M", M);
            RadArgs fused = ag;
            fused.p = params.data();
            fused.t = gt.data();
            fused.n_t = gt.size();
            // Small gathers must also work when the graph allocated no inverse.
            fused.scratch_bytes = k.gather_reduce_write.scratch(&fused);
            CHECK(fused.scratch_bytes <= ag.scratch_bytes);
            if (slots <= 32 && case_top_k <= 8) CHECK(fused.scratch_bytes == 0);
            if (!fused.scratch_bytes) fused.scratch = nullptr;
            CHECK(k.gather_reduce_write.launch(&fused, queue) == RAD_OK);

            gt[5] = yr;
            RadArgs base = fused;
            base.n_t = 6;
            base.scratch = scratch.p + scratch_slots;
            base.scratch_bytes = ag.scratch_bytes;
            CHECK(k.gather.launch(&base, queue) == RAD_OK);
        }
        ar.t = &yr;
        ar.n_t = 1;
        CHECK(k.reduce.launch(&ar, queue) == RAD_OK);
        RadArgs w = a;
        w.t = yh;
        w.n_t = std::size(yh);
        CHECK(k.write.launch(&w, queue) == RAD_OK);
    }
    hipcheck(hipStreamEndCapture(queue, &graph), "end HC capture");
    ranks.arrive_and_wait();
    hipcheck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate HC graph");

    for (int pass = 0; pass < 4; ++pass) {
        for (size_t i = 0; i < h.size(); ++i) h[i] = rad_f32_to_bf16(float((i + pass) % 21) / 21.f);
        for (size_t i = 0; i < inj.size(); ++i) inj[i] = rad_f32_to_bf16(float((i + pass) % 19) / 19.f);
        for (size_t i = 0; i < experts.size(); ++i)
            experts[i] = rad_f32_to_bf16(float((i + rank + pass) % 41) / 41.f - 0.5f);
        for (size_t i = 0; i < shared.size(); ++i) shared[i] = rad_f32_to_bf16(float((i + rank) % 7) / 7.f);
        for (size_t i = 0; i < gates.size(); ++i) gates[i] = rad_f32_to_bf16(float((i + pass) % 7) - 3.f);
        for (size_t step = 0; step < cases.size(); ++step)
            for (int row = 0; row < cases[step].rows; ++row)
                for (int col = 0; col < n; ++col) {
                    const auto v = bf16_input(rank, pass, step, row * n + col);
                    x[step * xstep + cases[step].offset + row * x_pitch(step) + col] = v;
                    y[step * ystep + row * n + col] = v;
                }
        const auto copy = [&](const Device<uint16_t>& dst, const std::vector<uint16_t>& src) {
            hipcheck(hipMemcpyAsync(dst.p, src.data(), src.size() * sizeof(src[0]),
                                   hipMemcpyHostToDevice, queue), "copy HC input");
        };
        copy(dx, x);
        copy(dy, y);
        copy(dh, h);
        copy(ref_h, h);
        copy(di, inj);
        copy(de, experts);
        copy(ds, shared);
        copy(dg, gates);
        hipcheck(hipStreamSynchronize(queue), "finish HC inputs");
        ranks.arrive_and_wait();
        // The first graph node is fused B1 HC. Rotate the late rank across replays.
        if (rank == pass % world) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        hipcheck(hipGraphLaunch(exec, queue), "replay fused HC");
        hipcheck(hipStreamSynchronize(queue), "finish fused HC replay");
        CHECK(dh.get() == ref_h.get());  /* Includes residual padding. */
        const auto xf = dx.get();
        const auto yf = dy.get();
        for (size_t step = 0; step < cases.size(); ++step)
            for (int row = 0; row < cases[step].rows; ++row)
                std::copy_n(yf.begin() + step * ystep + row * n, n,
                            x.begin() + step * xstep + cases[step].offset + row * x_pitch(step));
        CHECK(xf == x);  /* Includes row padding and the offset prefix. */
    }
    hipcheck(hipGraphExecDestroy(exec), "destroy HC graph executable");
    hipcheck(hipGraphDestroy(graph), "destroy HC graph");
    hipcheck(hipStreamDestroy(queue), "destroy HC stream");
    k.gather_reduce_write.fini(ag.instance);
    k.reduce_write.fini(a.instance);
    k.reduce.fini(ar.instance);
}

void check_hc(const KernelPlugin& plugin, const std::vector<int>& devices, bool required) {
    const auto* reduce_write = plugin.row("cdna2_ar_hc_write");
    const auto* gather_reduce_write = plugin.row("cdna2_ar_gather_hc_write");
    if (!required && (!reduce_write || !gather_reduce_write)) return;
    const auto* reduce = plugin.row("cdna_all_reduce_bf16");
    const auto* write = plugin.row("hc_write_bf16");
    const auto* gather = plugin.row("moe_gather_bf16");
    CHECK(reduce_write && gather_reduce_write && reduce && write && gather);
    HcKernels k{*reduce, *write, *gather, *reduce_write, *gather_reduce_write};
    const int world = devices.size();
    std::barrier gate(world);
    std::vector<std::thread> threads;
    for (int rank = 0; rank < world; ++rank) {
        threads.emplace_back([&, rank] {
            check_hc_rank(rank, devices[rank], world, k, gate, 64);
            // The same small steps use single buffering with a prefill-sized group.
            if (world == 2) check_hc_rank(rank, devices[rank], world, k, gate, 2048);
        });
    }
    for (auto& t : threads) t.join();
    std::printf("TP%d fused HC writes matched the unfused HIP Graph replay bit for bit\n", world);
}

} // namespace

int main(int argc, char** argv) {
    const bool require_tp4 = argc == 3 && std::strcmp(argv[2], "--require-tp4") == 0;
    const bool require_hc = require_tp4 || (argc == 3 && std::strcmp(argv[2], "--require-hc") == 0);
    CHECK(argc == 2 || require_hc);
    std::vector<int> devices;
    int count = 0;
    if (hipGetDeviceCount(&count) == hipSuccess) {
        for (int id = 0; id < count; ++id) {
            hipDeviceProp_t prop{};
            hipcheck(hipGetDeviceProperties(&prop, id), "device properties");
            if (std::strncmp(prop.gcnArchName, "gfx90a", 6) == 0) devices.push_back(id);
        }
    }
    if (devices.size() != 4 && (require_tp4 || devices.size() != 2)) {
        std::printf("requires %s visible gfx90a GCDs, got %zu\n",
                    require_tp4 ? "four" : "two or four", devices.size());
        return 77;
    }

    KernelPlugin plugin;
    plugin.open_or_throw(argv[1], false);
    bool peer = true;
    for (int a : devices) for (int b : devices) {
        if (a == b) continue;
        int can_access = 0;
        hipcheck(hipDeviceCanAccessPeer(&can_access, a, b), "peer access");
        peer &= can_access != 0;
    }
    if (peer) {
        // Exercise a rank permutation in addition to the natural device discovery order.
        if (devices.size() == 4) std::rotate(devices.begin(), devices.end() - 1, devices.end());
        check(plugin, devices, true);
        check_hc(plugin, devices, require_hc);
    }
    check(plugin, devices, false);
    if (require_hc && !peer) {
        std::puts("fused HC test requires peer access");
        return 77;
    }
}
