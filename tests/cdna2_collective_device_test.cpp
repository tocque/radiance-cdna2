/* Exact CDNA2 collectives on two or four visible gfx90a GCDs. */
#include "device_test_util.h"
#include "rad_plugin.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <functional>
#include <thread>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::tens;

#define CHECK(expr) do { \
    if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } \
} while (0)

constexpr int kCols = 73, kRows = 137;
constexpr int kGatherCapacity = kRows * kCols, kReduceCapacity = kGatherCapacity * 2;
constexpr std::array<int, 5> kElems{ kReduceCapacity, 267, 1, 16384, 17907 };
constexpr std::array<int, kElems.size()> kRowsUsed{ 1, kRows, 23, 76, 3 };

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
        const RadTensor rt[] = { tens(xr.p + step * rx_step, RAD_BF16, { kElems[step] }),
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
                hr[step * rx_step + i] = bf16_input(rank, pass, step, i);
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

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    std::vector<int> devices;
    int count = 0;
    if (hipGetDeviceCount(&count) == hipSuccess) {
        for (int id = 0; id < count; ++id) {
            hipDeviceProp_t prop{};
            hipcheck(hipGetDeviceProperties(&prop, id), "device properties");
            if (std::strncmp(prop.gcnArchName, "gfx90a", 6) == 0) devices.push_back(id);
        }
    }
    if (devices.size() != 2 && devices.size() != 4) {
        std::printf("requires two or four visible gfx90a GCDs, got %zu\n", devices.size());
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
    }
    check(plugin, devices, false);
}
