/* Exact TP collectives for CDNA. A GPU publishes its input in an uncached peer-visible
 * allocation (or a coherent host allocation when P2P is disabled), then reads the ranks
 * in order. Each block owns the same elements across launches, including shorter batches.
 * A second handshake protects the staging buffer from reuse before every rank has read it.
 * Tickets live on the device, so replaying a captured step advances them as usual. */
#include "cdna_args.h"
#include "cdna_common.h"
#include "cdna_launch.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace {

constexpr int kMaxRanks = 4;
constexpr int kBlocks = 64;
constexpr int kThreads = 256;

struct Mailbox {
    unsigned ready[kBlocks];
    unsigned done[kBlocks];
};

struct Peer {
    Mailbox* mailbox;
    void* staging;
};

struct Peers {
    Peer rank[kMaxRanks];
};

__device__ void await(unsigned* flag, unsigned ticket)
{
    for (unsigned retry = 0;
         (int32_t)(__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - ticket) < 0;
         ++retry) {
        if (retry == 100000000U) __builtin_trap();
        __builtin_amdgcn_s_sleep(1);
    }
}

__device__ void exchange(const Peers& peers, int rank, int world, bool done)
{
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        Mailbox* local = peers.rank[rank].mailbox;
        unsigned* flag = (done ? local->done : local->ready) + blockIdx.x;
        const unsigned ticket = __hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
        __hip_atomic_store(flag, ticket, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        for (int r = 0; r < world; ++r) {
            if (r == rank) continue;
            Mailbox* remote = peers.rank[r].mailbox;
            await((done ? remote->done : remote->ready) + blockIdx.x, ticket);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

template <typename T, bool Reduce>
__global__ void collective(Peers peers, int rank, int world, const T* x, T* y,
                           int64_t n, int64_t row, int64_t x_pitch, int64_t y_pitch)
{
    T* stage = static_cast<T*>(peers.rank[rank].staging);
    const int64_t first = blockIdx.x * kThreads + threadIdx.x;
    constexpr int stride = kBlocks * kThreads;
    for (int64_t i = first; i < n; i += stride)
        stage[i] = x[Reduce ? i : (i / row) * x_pitch + i % row];
    exchange(peers, rank, world, false);

    for (int64_t i = first; i < n; i += stride) {
        if constexpr (Reduce) {
            float sum = 0.0f;
            for (int r = 0; r < world; ++r)
                sum += bf16_to_f32(static_cast<const T*>(peers.rank[r].staging)[i]);
            y[i] = f32_to_bf16(sum);
        } else {
            const int64_t dst = (i / row) * y_pitch + i % row;
            for (int r = 0; r < world; ++r)
                y[dst + r * row] = static_cast<const T*>(peers.rank[r].staging)[i];
        }
    }
    exchange(peers, rank, world, true);
}

struct Group {
    Group(int world, bool host, size_t bytes) : world(world), host(host), bytes(bytes) {}
    ~Group()
    {
        int current = -1;
        (void)hipGetDevice(&current);
        for (int r = 0; r < world; ++r) {
            Mailbox* p = peers.rank[r].mailbox;
            if (!p) continue;
            if (host) {
                (void)hipHostFree(p);
            } else if (hipSetDevice(devices[r]) == hipSuccess) {
                (void)hipFree(p);
            }
        }
        if (current >= 0) (void)hipSetDevice(current);
    }

    int join(int rank, int device)
    {
        std::unique_lock<std::mutex> lock(mu);
        if (status != RAD_OK) return status;
        if (devices[rank] == device) return RAD_OK;
        if (devices[rank] != -1) return RAD_E_INVAL;
        devices[rank] = device;

        void* base = nullptr;
        const size_t total = sizeof(Mailbox) + bytes;
        if (host) {
            if (hipHostMalloc(&base, total, hipHostMallocCoherent | hipHostMallocMapped |
                             hipHostMallocPortable) == hipSuccess) {
                void* gpu = nullptr;
                if (hipHostGetDevicePointer(&gpu, base, 0) != hipSuccess || gpu != base) {
                    (void)hipHostFree(base);
                    base = nullptr;
                } else {
                    std::memset(base, 0, sizeof(Mailbox));
                }
            }
        } else if (hipExtMallocWithFlags(&base, total, hipDeviceMallocUncached) == hipSuccess) {
            if (hipMemset(base, 0, sizeof(Mailbox)) != hipSuccess ||
                hipStreamSynchronize(nullptr) != hipSuccess) {
                (void)hipFree(base);
                base = nullptr;
            }
        }
        if (!base) {
            status = RAD_E_DEVICE;
            cv.notify_all();
            return status;
        }
        peers.rank[rank] = { static_cast<Mailbox*>(base), static_cast<Mailbox*>(base) + 1 };
        ++joined;
        cv.notify_all();
        if (!cv.wait_for(lock, std::chrono::seconds(30),
                         [&] { return joined == world || status != RAD_OK; })) {
            status = RAD_E_DEVICE;
            cv.notify_all();
        }
        if (status != RAD_OK || host) return status;

        for (int r = 0; r < world; ++r) {
            if (devices[r] == device) continue;
            const hipError_t rc = hipDeviceEnablePeerAccess(devices[r], 0);
            if (rc == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
            else if (rc != hipSuccess) {
                status = RAD_E_DEVICE;
                return status;
            }
        }
        return RAD_OK;
    }

    const int world;
    const bool host;
    const size_t bytes;
    Peers peers{};
    std::array<int, kMaxRanks> devices{-1, -1, -1, -1};
    std::mutex mu;
    std::condition_variable cv;
    int joined = 0;
    int status = RAD_OK;
};

using GroupKey = std::tuple<long long, int, bool, size_t>;
std::mutex groups_mu;
std::map<GroupKey, std::weak_ptr<Group>> groups;

int init(const RadParam* p, int n_p, int rank, int world, void** out, bool host)
{
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    if ((world != 2 && world != 4) || rank < 0 || rank >= world) return RAD_E_INVAL;
    if (rad_param_geti(p, n_p, "world_size", world) != world) return RAD_E_SHAPE;
    const auto n = rad_param_getdim(p, n_p, "numel", 0);
    const auto size = rad_dtype_bytes(rad_param_getdt(p, n_p, "dtype"), 1);
    if (n <= 0 || n > INT_MAX || (size != 2 && size != 4)) return RAD_E_SHAPE;

    int device = -1;
    if (hipGetDevice(&device) != hipSuccess) return RAD_E_DEVICE;
    const size_t bytes = (size_t)n * size;
    const GroupKey key{rad_param_geti(p, n_p, "tp_group", 0), world, host, bytes};
    try {
        std::shared_ptr<Group> group;
        {
            std::lock_guard<std::mutex> lock(groups_mu);
            for (auto it = groups.begin(); it != groups.end();) {
                if (it->second.expired()) it = groups.erase(it);
                else ++it;
            }
            auto& cached = groups[key];
            group = cached.lock();
            if (!group) {
                group = std::make_shared<Group>(world, host, bytes);
                cached = group;
            }
        }
        const int status = group->join(rank, device);
        if (status != RAD_OK) return status;
        *out = new std::shared_ptr<Group>(std::move(group));
        return RAD_OK;
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
}

template <typename T, bool Reduce>
int launch(const RadArgs* a, RadStream stream, const RadTensor& x, const RadTensor& y,
           int64_t row, int64_t x_pitch, int64_t y_pitch)
{
    if (!a->instance) return CDNA_NO(RAD_E_STATE);
    const Group& group = **static_cast<const std::shared_ptr<Group>*>(a->instance);
    const int64_t n = cdna_numel(&x);
    if (n <= 0 || (uint64_t)n > group.bytes / sizeof(T) || n % row)
        return CDNA_NO(RAD_E_SHAPE);
    if (a->rank < 0 || a->rank >= group.world || a->world_size != group.world)
        return CDNA_NO(RAD_E_INVAL);
    if (!cdna_aligned(x.data, sizeof(T)) || !cdna_aligned(y.data, sizeof(T)))
        return CDNA_NO(RAD_E_ALIGN);
    const dim3 grid((unsigned)std::min<int64_t>(kBlocks, (n + kThreads - 1) / kThreads));
    CDNA_KLAUNCH(CDNA_KNAME(collective<T, Reduce>), grid, dim3(kThreads), (hipStream_t)stream,
                 group.peers, a->rank, group.world, static_cast<const T*>(x.data),
                 static_cast<T*>(y.data), n, row, x_pitch, y_pitch);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

} // namespace

extern "C" int cdna_collective_init(const RadParam* p, int n_p, int rank, int world, void** out)
{
    return init(p, n_p, rank, world, out, false);
}

extern "C" int cdna_collective_host_init(const RadParam* p, int n_p, int rank, int world, void** out)
{
    return init(p, n_p, rank, world, out, true);
}

extern "C" void cdna_collective_fini(void* instance)
{
    delete static_cast<std::shared_ptr<Group>*>(instance);
}

extern "C" int cdna_rad_all_reduce(const RadArgs* a, RadStream stream)
{
    const RadTensor* x = cdna_opt(a, 0);
    const RadTensor* y = cdna_opt(a, 1);
    if (!x) return CDNA_NO(RAD_E_INVAL);
    if (!y) y = x;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_contig(x) || !cdna_contig(y)) return CDNA_NO(RAD_E_STRIDE);
    if (cdna_numel(y) < cdna_numel(x)) return CDNA_NO(RAD_E_SHAPE);
    return launch<uint16_t, true>(a, stream, *x, *y, 1, 1, 1);
}

extern "C" int cdna_rad_all_gather(const RadArgs* a, RadStream stream)
{
    const RadTensor* x = cdna_opt(a, 0);
    const RadTensor* y = cdna_opt(a, 1);
    if (!x || !y || x->data == y->data) return CDNA_NO(RAD_E_INVAL);
    if ((x->dtype != RAD_F32 && x->dtype != RAD_U32 && x->dtype != RAD_I32) || y->dtype != x->dtype)
        return CDNA_NO(RAD_E_DTYPE);
    const int world = a->world_size;
    const int64_t n = cdna_numel(x);
    const int64_t row = cdna_geti_or(a, "row", 0);
    if (n <= 0 || row < 0 || row > n || (row && n % row)) return CDNA_NO(RAD_E_SHAPE);
    if (world != 2 && world != 4) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(y) < n * world) return CDNA_NO(RAD_E_SHAPE);
    const int64_t cols = row ? row : n;
    const int64_t x_pitch = cdna_rows_pitch(x, cols, nullptr);
    const int64_t y_pitch = cdna_rows_pitch(y, cols * world, nullptr);
    if (x_pitch < cols || y_pitch < cols * world) return CDNA_NO(RAD_E_STRIDE);
    return launch<uint32_t, false>(a, stream, *x, *y, cols, x_pitch, y_pitch);
}
