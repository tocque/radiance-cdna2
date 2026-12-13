/* Exact TP collectives for CDNA2. Ranks publish to uncached peer-visible VRAM or coherent
 * host buffers and read the inputs in rank order. Qualified MI250 TP2 and TP4 groups alternate
 * two VRAM buffers and only wait once per launch.
 * Buffered blocks keep the same elements across launches, including shorter batches.
 * Single-buffer groups wait for all peer reads before reusing the staging area. Tickets
 * live on the device, so replaying a captured step advances them as usual. */
#include "cdna_args.h"
#include "cdna_common.h"
#include "cdna_launch.h"
#include "cdna_plugin.h"
#include "cdna2_moe_gather.h"
#include "cdna2_variants.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>

namespace {

constexpr int kMaxRanks = 4;
constexpr int kBlocks = 64;
// Each additional wave pays the cost of the system fence. Use the same smaller
// set of ticket owners for every BF16 reduction sharing a buffered TP2 group.
constexpr int kTp2ReduceBlocks = 8;
constexpr int kTp2SmallVectors = 8;
constexpr int kTp2Vectors = 12;
constexpr int kTp2MaxWaves = 1024 / kWave;  // gfx90a workgroup limit
constexpr int kTp2VecElems = 8;
constexpr int kTp2SmallElems = kTp2ReduceBlocks * kWave * kTp2VecElems * kTp2SmallVectors;
constexpr int kTp2WaveElems = kTp2ReduceBlocks * kWave * kTp2VecElems * kTp2Vectors;
constexpr int kThreads = 256;
constexpr int kLocalGatherSlots = 256;
constexpr int kDecodeWriteRows = 16;
constexpr int kDecodeGatherSlots = 32;
constexpr int kDecodeGatherTopK = 8;
constexpr int kLocalHcCols = 2048;
constexpr int kLocalHcStreams = 4;
constexpr size_t kMinTwoShotBytes = 4 * 1024;
constexpr size_t kMaxTwoShotBytes = 512 * 1024;
constexpr size_t kMaxDoubleBufferedBytes = 2 * 1024 * 1024;
constexpr char kKfdNodes[] = "/sys/class/kfd/kfd/topology/nodes";
constexpr unsigned kPrefetchThreads = 128;
constexpr size_t kPrefetchStride = 64;

int hc_limit(const char* name, int fallback, int minimum)
{
    const char* value = std::getenv(name);
    if (!value) return fallback;
    const char* end = value + std::strlen(value);
    int limit = 0;
    const auto parsed = std::from_chars(value, end, limit);
    return parsed.ec == std::errc{} && parsed.ptr == end && limit >= minimum ? limit : fallback;
}

int hc_gather_max_slots(bool split)
{
    static const int max_slots = hc_limit("RADIANCE_CDNA2_HC_GATHER_MAX_SLOTS",
                                         -1, kDecodeGatherSlots);
    return max_slots >= 0 ? max_slots : (split ? 0 : kDecodeGatherSlots);
}

int hc_local_flags_max_rows()
{
    static const int max_rows = hc_limit("RADIANCE_CDNA2_HC_LOCAL_FLAGS_MAX_ROWS", 1, 0);
    return max_rows;
}

__device__ __forceinline__ void prefetch_weight(const uint8_t* weight, size_t lines)
{
    const size_t thread = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t threads = (size_t)gridDim.x * blockDim.x;
    unsigned keep = 0;
#pragma unroll 4
    for (size_t line = thread; line < lines; line += threads)
        keep ^= weight[line * kPrefetchStride];
    asm volatile("" :: "v"(keep));
}

// Distinct entry points identify the three read-ahead sites in an AQL trace.
__global__ void __launch_bounds__(kPrefetchThreads)
cdna2_prefetch_gdn_kernel(const uint8_t* weight, size_t lines)
{
    prefetch_weight(weight, lines);
}

__global__ void __launch_bounds__(kPrefetchThreads)
cdna2_prefetch_attn_kernel(const uint8_t* weight, size_t lines)
{
    prefetch_weight(weight, lines);
}

__global__ void __launch_bounds__(kPrefetchThreads)
cdna2_prefetch_router_kernel(const uint8_t* weight, size_t lines)
{
    prefetch_weight(weight, lines);
}

int kfd_node(int device)
{
    char address[32];
    unsigned domain, bus, slot, function;
    if (hipDeviceGetPCIBusId(address, sizeof(address), device) != hipSuccess ||
        std::sscanf(address, "%x:%x:%x.%x", &domain, &bus, &slot, &function) != 4)
        return -1;
    const auto location = (bus << 8) | (slot << 3) | function;

    std::unique_ptr<DIR, int (*)(DIR*)> nodes(opendir(kKfdNodes), closedir);
    if (!nodes) return -1;
    while (const dirent* d = readdir(nodes.get())) {
        if (d->d_name[0] < '0' || d->d_name[0] > '9') continue;
        const auto path = std::string(kKfdNodes) + '/' + d->d_name + "/properties";
        std::ifstream props(path);
        int64_t node_domain = -1, node_location = -1, target = -1, value;
        for (std::string key; props >> key >> value;) {
            if (key == "domain") node_domain = value;
            else if (key == "location_id") node_location = value;
            else if (key == "gfx_target_version") target = value;
        }
        if (target == 90010 && node_domain == domain && node_location == location)
            return std::atoi(d->d_name);
    }
    return -1;
}

int mi250_oam_peer(int from, const std::array<int, kMaxRanks>& nodes,
                   std::array<bool, kMaxRanks>& direct)
{
    constexpr int kXgmi = 11;                     // KFD_IO_LINK_TYPE_XGMI
    constexpr int kOamBandwidthMBps = 200000;     // MI250 direct link between sibling GCDs
    const auto path = std::string(kKfdNodes) + '/' + std::to_string(from) + "/io_links";
    std::unique_ptr<DIR, int (*)(DIR*)> links(opendir(path.c_str()), closedir);
    if (!links) return -1;
    int peer = -1;
    while (const dirent* d = readdir(links.get())) {
        if (d->d_name[0] < '0' || d->d_name[0] > '9') continue;
        std::ifstream props(path + '/' + d->d_name + "/properties");
        int kind = -1, source = -1, to = -1, bandwidth = -1, value;
        for (std::string key; props >> key >> value;) {
            if (key == "type") kind = value;
            else if (key == "node_from") source = value;
            else if (key == "node_to") to = value;
            else if (key == "max_bandwidth") bandwidth = value;
        }
        if (kind != kXgmi || source != from || to < 0 || bandwidth <= 0) continue;
        for (int rank = 0; rank < kMaxRanks; ++rank)
            if (nodes[rank] == to) direct[rank] = true;
        if (bandwidth < kOamBandwidthMBps) continue;
        if (bandwidth != kOamBandwidthMBps || peer >= 0) return -1;
        peer = to;
    }
    return peer;
}

bool mi250_double_buffered(const std::array<int, kMaxRanks>& devices, int world)
{
    std::array<int, kMaxRanks> nodes{-1, -1, -1, -1};
    for (int rank = 0; rank < world; ++rank) {
        nodes[rank] = kfd_node(devices[rank]);
        if (nodes[rank] < 0 || std::find(nodes.begin(), nodes.begin() + rank, nodes[rank]) !=
                                  nodes.begin() + rank)
            return false;
    }

    std::array<std::array<bool, kMaxRanks>, kMaxRanks> direct{};
    std::array<int, kMaxRanks> sibling{};
    for (int rank = 0; rank < world; ++rank) {
        const int peer_node = mi250_oam_peer(nodes[rank], nodes, direct[rank]);
        const auto peer = std::find(nodes.begin(), nodes.begin() + world, peer_node);
        if (peer == nodes.begin() + world || peer_node == nodes[rank]) return false;
        sibling[rank] = static_cast<int>(peer - nodes.begin());
    }
    for (int rank = 0; rank < world; ++rank)
        if (sibling[sibling[rank]] != rank) return false;
    if (world == 2) return true;

    // Require two sibling pairs and a direct reciprocal cross-OAM link for each GCD.
    const int a = sibling[0];
    const int b = a == 1 ? 2 : 1;
    const int c = sibling[b];
    const auto linked = [&](int x, int y) { return direct[x][y] && direct[y][x]; };
    return (linked(0, b) && linked(a, c)) || (linked(0, c) && linked(a, b));
}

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

struct HcLocalMailbox {
    unsigned received[kMaxRanks][kBlocks];
};

struct HcLocalPeers {
    HcLocalMailbox* rank[kMaxRanks];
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

__device__ unsigned next_ticket(const Peers& peers, int rank, unsigned& shared)
{
    if (threadIdx.x == 0)
        shared = __hip_atomic_load(peers.rank[rank].mailbox->ready + blockIdx.x, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM) + 1;
    __syncthreads();
    return shared;
}

template <int World, bool ParallelWait = false>
__device__ void exchange_ticket(const Peers& peers, int rank, unsigned ticket, bool second = false)
{
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        Mailbox* local = peers.rank[rank].mailbox;
        unsigned* flag = (second ? local->done : local->ready) + blockIdx.x;
        __hip_atomic_store(flag, ticket, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if constexpr (ParallelWait) {
        // The first wave publishes the local ticket before polling remote tickets.
        // Give each peer a lane so their acquire loads can be issued together.
        const int lane = threadIdx.x;
        if (lane < World - 1) {
            const int r = lane + (lane >= rank);
            Mailbox* remote = peers.rank[r].mailbox;
            await((second ? remote->done : remote->ready) + blockIdx.x, ticket);
        }
    } else if (threadIdx.x == 0) {
        for (int r = 0; r < World; ++r) {
            if (r == rank) continue;
            Mailbox* remote = peers.rank[r].mailbox;
            await((second ? remote->done : remote->ready) + blockIdx.x, ticket);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

__device__ void await_hc_local(unsigned* received, unsigned* ready, unsigned ticket)
{
    for (unsigned retry = 0;; ++retry) {
        const unsigned observed = __hip_atomic_load(received, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        // A peer can get at most one ticket ahead while this CTA waits.
        if (observed != 0 && observed - ticket <= 1u) return;
        // An ordinary peer publishes only its common ready word.
        if ((retry & 31u) == 31u &&
            (int32_t)(__hip_atomic_load(ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - ticket) >= 0)
            return;
        if (retry == 100000000U) __builtin_trap();
        __builtin_amdgcn_s_sleep(1);
    }
}

template <int World>
__device__ void hc_scalar_exchange_ticket(const Peers& peers, const HcLocalPeers& local_peers,
                                          int rank, unsigned ticket)
{
    __threadfence_system();
    __syncthreads();
    const int lane = threadIdx.x;
    if (lane == 0) {
        // Keep the shared staging sequence visible to ordinary collectives.
        unsigned* ready = peers.rank[rank].mailbox->ready + blockIdx.x;
        __hip_atomic_store(ready, ticket, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (lane < World - 1) {
        // Each lane publishes to one peer and polls that peer's notification in local VRAM.
        const int peer = lane + (lane >= rank);
        unsigned* published = local_peers.rank[peer]->received[rank] + blockIdx.x;
        __hip_atomic_store(published, ticket, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        await_hc_local(local_peers.rank[rank]->received[peer] + blockIdx.x,
                       peers.rank[peer].mailbox->ready + blockIdx.x, ticket);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

template <int BufferedRanks>
__device__ uint16_t reduce_element(const Peers& peers, int world, size_t at)
{
    float sum = 0.0f;
    for (int r = 0; r < (BufferedRanks ? BufferedRanks : world); ++r)
        sum += bf16_to_f32(static_cast<const uint16_t*>(peers.rank[r].staging)[at]);
    return f32_to_bf16(sum);
}

// A scalar CTA owns stripes of kThreads elements, repeated every kTp2ReduceBlocks
// stripes. Each group of 32 lanes now transfers one such stripe in 128-bit vectors.
// The owner of every element stays the same even if a peer uses the scalar HC
// path, or the next replay changes shape, alignment or the number of active CTAs.
__device__ __forceinline__ void tp2_reduce_vec(const Peers& peers, int rank, unsigned ticket,
                                               const uint16_t* x, uint16_t* y, int n,
                                               size_t stage_off)
{
    using Vec = uint16_t __attribute__((ext_vector_type(8)));
    constexpr int lanes = kThreads / 8;
    constexpr int stride = kTp2ReduceBlocks * kThreads * 8;
    const int stripe = blockIdx.x + (threadIdx.x / lanes) * kTp2ReduceBlocks;
    const int first = stripe * kThreads + (threadIdx.x % lanes) * 8;
    auto* stage = static_cast<uint16_t*>(peers.rank[rank].staging) + stage_off;
    for (int i = first; i < n; i += stride)
        *reinterpret_cast<Vec*>(stage + i) = *reinterpret_cast<const Vec*>(x + i);
    exchange_ticket<2>(peers, rank, ticket);

    const auto* p0 = static_cast<const uint16_t*>(peers.rank[0].staging) + stage_off;
    const auto* p1 = static_cast<const uint16_t*>(peers.rank[1].staging) + stage_off;
    for (int i = first; i < n; i += stride) {
        const Vec a = *reinterpret_cast<const Vec*>(p0 + i);
        const Vec b = *reinterpret_cast<const Vec*>(p1 + i);
        Vec result;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            result[j] = f32_to_bf16((0.0f + bf16_to_f32(a[j])) + bf16_to_f32(b[j]));
        *reinterpret_cast<Vec*>(y + i) = result;
    }
}

// Keep the local vectors across the exchange and issue the peer reads before
// writing any outputs. Each half-wave handles one 256-element stripe from the
// same ticket owner, even when the other rank runs the scalar implementation.
template <int MaxThreads>
__global__ void __launch_bounds__(MaxThreads)
tp2_reduce_registers(Peers peers, int rank, const uint16_t* x, uint16_t* y, int n, size_t slot_stride)
{
    constexpr int vectors = MaxThreads == kWave ? kTp2SmallVectors : kTp2Vectors;
    using Vec = uint16_t __attribute__((ext_vector_type(kTp2VecElems)));
    __shared__ unsigned shared_ticket;
    const unsigned ticket = next_ticket(peers, rank, shared_ticket);
    const size_t off = (ticket & 1u) * slot_stride;
    auto* local = static_cast<uint16_t*>(peers.rank[rank].staging) + off;
    const auto* peer = static_cast<const uint16_t*>(peers.rank[1 - rank].staging) + off;
    constexpr int lanes = kThreads / kTp2VecElems;
    const int stride = kTp2ReduceBlocks * blockDim.x * kTp2VecElems;
    const int stripe = blockIdx.x + (threadIdx.x / lanes) * kTp2ReduceBlocks;
    const int first = stripe * kThreads + (threadIdx.x % lanes) * kTp2VecElems;
    Vec mine[vectors], remote[vectors];
#pragma unroll
    for (int t = 0; t < vectors; ++t) {
        const int i = first + t * stride;
        if (i < n) {
            mine[t] = *reinterpret_cast<const Vec*>(x + i);
            *reinterpret_cast<Vec*>(local + i) = mine[t];
        }
    }
    exchange_ticket<2>(peers, rank, ticket);
#pragma unroll
    for (int t = 0; t < vectors; ++t) {
        const int i = first + t * stride;
        if (i < n) remote[t] = *reinterpret_cast<const Vec*>(peer + i);
    }
#pragma unroll
    for (int t = 0; t < vectors; ++t) {
        const int i = first + t * stride;
        if (i < n) {
            const Vec a = rank == 0 ? mine[t] : remote[t];
            const Vec b = rank == 0 ? remote[t] : mine[t];
            Vec result;
#pragma unroll
            for (int j = 0; j < kTp2VecElems; ++j)
                result[j] = f32_to_bf16_nb((0.0f + bf16_to_f32(a[j])) + bf16_to_f32(b[j]));
            *reinterpret_cast<Vec*>(y + i) = result;
        }
    }
}

// A single-buffer group exchanges both ready and done. Each half-wave
// owns one 256-element stripe, matching the scalar and fused HC kernels.
// Only the staging array requires 16-byte alignment. Either peer can pass
// a BF16-offset source or destination.
__global__ void __launch_bounds__(kWave)
tp2_reduce_single(Peers peers, int rank, const uint16_t* x, uint16_t* y, unsigned vectors)
{
    using Vec = uint16_t __attribute__((ext_vector_type(kTp2VecElems)));
    constexpr unsigned lanes = kThreads / kTp2VecElems;
    const unsigned stride = gridDim.x * kWave;
    const unsigned stripe = blockIdx.x + (threadIdx.x / lanes) * gridDim.x;
    const unsigned first = stripe * lanes + threadIdx.x % lanes;
    auto* local = static_cast<Vec*>(peers.rank[rank].staging);
    const auto* peer = static_cast<const Vec*>(peers.rank[1 - rank].staging);

#pragma unroll 4
    for (unsigned i = first; i < vectors; i += stride) {
        Vec v;
        __builtin_memcpy(&v, x + i * kTp2VecElems, sizeof(v));
        local[i] = v;
    }
    exchange(peers, rank, 2, false);

    // Batch the peer reads before writing any of their results.
    for (unsigned base = first; base < vectors; base += stride * kTp2Vectors) {
        Vec mine[kTp2Vectors], remote[kTp2Vectors];
#pragma unroll
        for (int t = 0; t < kTp2Vectors; ++t) {
            const unsigned i = base + t * stride;
            if (i < vectors) {
                remote[t] = peer[i];
                __builtin_memcpy(&mine[t], x + i * kTp2VecElems, sizeof(Vec));
            }
        }
#pragma unroll
        for (int t = 0; t < kTp2Vectors; ++t) {
            const unsigned i = base + t * stride;
            if (i < vectors) {
                const Vec a = rank == 0 ? mine[t] : remote[t];
                const Vec b = rank == 0 ? remote[t] : mine[t];
                Vec result;
#pragma unroll
                for (int j = 0; j < kTp2VecElems; ++j)
                    result[j] = f32_to_bf16_nb((0.0f + bf16_to_f32(a[j])) + bf16_to_f32(b[j]));
                __builtin_memcpy(y + i * kTp2VecElems, &result, sizeof(Vec));
            }
        }
    }
    exchange(peers, rank, 2, true);
}

template <typename T, bool Reduce, int BufferedRanks = 0>
__global__ void collective(Peers peers, int rank, int world, const T* x, T* y,
                           int64_t n, int64_t row, int64_t x_pitch, int64_t y_pitch,
                           size_t slot_stride)
{
    __shared__ unsigned shared_ticket;
    unsigned ticket = 0;
    size_t stage_off = 0;
    if constexpr (BufferedRanks) {
        ticket = next_ticket(peers, rank, shared_ticket);
        stage_off = (ticket & 1u) * slot_stride;
    }
    if constexpr (Reduce && BufferedRanks == 2) {
        // Buffered groups have at most 2 MiB per slot, so the vector loop fits in int.
        if (n % 8 == 0 && slot_stride % 8 == 0 &&
            ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 15) == 0) {
            tp2_reduce_vec(peers, rank, ticket, x, y, (int)n, stage_off);
            return;
        }
    }
    T* stage = static_cast<T*>(peers.rank[rank].staging) + stage_off;
    const int64_t first = blockIdx.x * kThreads + threadIdx.x;
    const int stride = !BufferedRanks ? gridDim.x * kThreads :
                       (Reduce && BufferedRanks == 2 ? kTp2ReduceBlocks : kBlocks) * kThreads;
    for (int64_t i = first; i < n; i += stride)
        stage[i] = x[Reduce ? i : (i / row) * x_pitch + i % row];
    if constexpr (BufferedRanks) {
        // Before overwriting a slot, this rank has observed the previous ticket from all peers.
        // A peer must finish reading that slot before posting its next ticket on the same stream.
        exchange_ticket<BufferedRanks>(peers, rank, ticket);
    } else {
        exchange(peers, rank, world, false);
    }

    for (int64_t i = first; i < n; i += stride) {
        if constexpr (Reduce) {
            y[i] = reduce_element<BufferedRanks>(peers, world, stage_off + i);
        } else {
            const int64_t dst = (i / row) * y_pitch + i % row;
            for (int r = 0; r < (BufferedRanks ? BufferedRanks : world); ++r)
                y[dst + r * row] = static_cast<const T*>(peers.rank[r].staging)[stage_off + i];
        }
    }
    if constexpr (!BufferedRanks) exchange(peers, rank, world, true);
}

/* The four waves of a block each own a contiguous 64-element stripe. Their owners
 * reduce those stripes in rank order, and all ranks copy the once-rounded results.
 * All waits concern the same CTA on the peers. Posting the next raw tile proves
 * that the posting rank has finished reading the previous result tiles. */
__global__ void two_shot(Peers peers, int rank, const uint16_t* x, uint16_t* y,
                         int64_t n, size_t raw_stride, size_t shard_stride)
{
    constexpr int kStripe = kThreads / kMaxRanks;
    constexpr int stride = kBlocks * kThreads;
    constexpr int shard_step = kBlocks * kStripe;
    __shared__ unsigned shared_ticket;
    const unsigned ticket = next_ticket(peers, rank, shared_ticket);
    const size_t parity = ticket & 1u;
    const size_t raw_off = parity * raw_stride;
    const size_t shard_off = 2 * raw_stride + parity * shard_stride;
    const int64_t first = blockIdx.x * kThreads + threadIdx.x;
    const int64_t shard_first = blockIdx.x * kStripe + threadIdx.x % kStripe;
    const int owner = threadIdx.x / kStripe;
    auto* local = static_cast<uint16_t*>(peers.rank[rank].staging);
    for (int64_t i = first; i < n; i += stride)
        local[raw_off + i] = x[i];
    exchange_ticket<kMaxRanks>(peers, rank, ticket);
    if (rank == owner) {
        int64_t shard = shard_first;
        for (int64_t i = first; i < n; i += stride, shard += shard_step)
            local[shard_off + shard] = reduce_element<kMaxRanks>(peers, kMaxRanks, raw_off + i);
    }
    exchange_ticket<kMaxRanks>(peers, rank, ticket, true);
    const auto* reduced = static_cast<const uint16_t*>(peers.rank[owner].staging) + shard_off;
    int64_t shard = shard_first;
    for (int64_t i = first; i < n; i += stride, shard += shard_step)
        y[i] = reduced[shard];
}

struct HcTile {
    uint16_t* y;
    const uint16_t* inj;
    uint16_t* h;
    int64_t y_ld;
    int64_t inj_ld;
    int64_t h_ld;
    int rows;
    int cols;
    int hc;
};

struct GatherInputs {
    const uint16_t* experts;
    const void* weights;
    const int32_t* sorted;
    const int32_t* inverse;
    const uint16_t* shared;
    const uint16_t* gates;
    int64_t experts_ld;
    int64_t shared_ld;
    int64_t gates_ld;
    int top_k;
    bool sigmoid;
};

__global__ void build_inverse(const int32_t* sorted, int32_t* inverse, int slots)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= slots) return;
    const int id = sorted[i];
    if (id >= 0 && id < slots) inverse[id] = i;
}

template <int BufferedRanks, bool Gather, bool FloatWeights, bool ParallelWait, bool LocalFlags = false>
__device__ __forceinline__ void hc_collective_body(const Peers& peers, int rank, int world,
                                                  const HcTile& h, const GatherInputs& g,
                                                  size_t slot_stride, unsigned& shared_ticket,
                                                  const HcLocalPeers* local_peers = nullptr)
{
    unsigned ticket = 0;
    size_t stage_off = 0;
    if constexpr (BufferedRanks) {
        ticket = next_ticket(peers, rank, shared_ticket);
        stage_off = (ticket & 1u) * slot_stride;
    }

    const int32_t* inverse = g.inverse;
    if constexpr (Gather) {
        __shared__ int32_t local_inverse[kLocalGatherSlots];
        if (!inverse) {
            const int slots = h.rows * g.top_k;
            const int i = threadIdx.x;
            if (i < slots) local_inverse[i] = -1;
            __syncthreads();
            if (i < slots) {
                const int id = g.sorted[i];
                if (id >= 0 && id < slots) local_inverse[id] = i;
            }
            __syncthreads();
            inverse = local_inverse;
        }
    }

    auto* stage = static_cast<uint16_t*>(peers.rank[rank].staging) + stage_off;
    const int64_t count = (int64_t)h.rows * h.cols;
    const int64_t first = blockIdx.x * kThreads + threadIdx.x;
    const int stride = !BufferedRanks ? gridDim.x * kThreads :
                       (BufferedRanks == 2 ? kTp2ReduceBlocks : kBlocks) * kThreads;
    for (int64_t i = first; i < count; i += stride) {
        const int row = i / h.cols;
        const int col = i % h.cols;
        if constexpr (Gather) {
            const int64_t at = (int64_t)row * g.top_k;
            const void* weights;
            if constexpr (FloatWeights)
                weights = static_cast<const float*>(g.weights) + at;
            else
                weights = static_cast<const uint16_t*>(g.weights) + at;
            const auto* shared = g.shared ? g.shared + row * g.shared_ld : nullptr;
            const float gate = shared ? cdna2_moe_shared_gate(g.gates[row * g.gates_ld], g.sigmoid) : 0.0f;
            stage[i] = cdna2_moe_gather_column<FloatWeights>(g.experts, g.experts_ld, weights,
                                                            inverse + at, g.top_k, shared, gate, col);
        } else {
            stage[i] = h.y[row * h.y_ld + col];
        }
    }
    if constexpr (LocalFlags)
        hc_scalar_exchange_ticket<BufferedRanks>(peers, *local_peers, rank, ticket);
    else if constexpr (BufferedRanks)
        exchange_ticket<BufferedRanks, ParallelWait>(peers, rank, ticket);
    else
        exchange(peers, rank, world, false);

    for (int64_t i = first; i < count; i += stride) {
        const int row = i / h.cols;
        const int col = i % h.cols;
        const uint16_t reduced = reduce_element<BufferedRanks>(peers, world, stage_off + i);
        h.y[row * h.y_ld + col] = reduced;
        const float y = bf16_to_f32(reduced);
        for (int c = 0; c < h.hc; ++c) {
            uint16_t* dst = h.h + row * h.h_ld + (int64_t)c * h.cols + col;
            const float gain = bf16_to_f32(h.inj[row * h.inj_ld + c]);
            *dst = cdna2_moe_f32_to_bf16_rne(bf16_to_f32(*dst) + gain * y);
        }
    }
    if constexpr (!BufferedRanks) exchange(peers, rank, world, true);
}

template <int BufferedRanks, bool Gather, bool FloatWeights, bool ParallelWait = false>
__global__ void hc_collective(Peers peers, int rank, int world, HcTile h, GatherInputs g,
                              size_t slot_stride)
{
    __shared__ unsigned shared_ticket;
    hc_collective_body<BufferedRanks, Gather, FloatWeights, ParallelWait>(
        peers, rank, world, h, g, slot_stride, shared_ticket);
}

template <int World, bool Gather, bool FloatWeights>
__global__ void hc_collective_scalar_local_flags(Peers peers, HcLocalPeers local_peers, int rank,
                                                HcTile h, GatherInputs g, size_t slot_stride)
{
    __shared__ unsigned shared_ticket;
    hc_collective_body<World, Gather, FloatWeights, true, true>(
        peers, rank, World, h, g, slot_stride, shared_ticket, &local_peers);
}

struct Group {
    Group(int world, bool host, size_t bytes, size_t element_bytes)
        : world(world), host(host), bytes(bytes), element_bytes(element_bytes) {}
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
                if (two_shot_peers.rank[r].mailbox)
                    (void)hipFree(two_shot_peers.rank[r].mailbox);
                if (local_hc_peers.rank[r])
                    (void)hipFree(local_hc_peers.rank[r]);
            }
        }
        if (current >= 0) (void)hipSetDevice(current);
    }

    int join(int rank, int device)
    {
        std::unique_lock<std::mutex> lock(mu);
        if (status != RAD_OK) return status;
        if (devices[rank] == device) return wait_for(lock, ready);
        if (devices[rank] != -1) return RAD_E_INVAL;
        devices[rank] = device;
        if (++joined == world && !host && bytes <= kMaxDoubleBufferedBytes) {
            double_buffered = mi250_double_buffered(devices, world);
            two_shot_available = double_buffered && world == kMaxRanks && element_bytes == 2 &&
                                 bytes >= kMinTwoShotBytes && cdna2_variant_enabled(Cdna2Variant::TwoShot);
            scalar_local_flags_available = double_buffered && element_bytes == 2 &&
                bytes >= kLocalHcCols * sizeof(uint16_t) && cdna2_variant_enabled(Cdna2Variant::HcScalarLocalFlag);
        } else if (joined == world && !host && world == 2 && element_bytes == sizeof(uint16_t)) {
            static const int enabled = hc_limit("RADIANCE_CDNA2_TP2_SINGLE_AR", 1, 0);
            tp2_single = enabled && mi250_double_buffered(devices, world);
        }
        cv.notify_all();
        if (wait_for(lock, joined) != RAD_OK) return status;

        void* base = nullptr;
        const size_t total = sizeof(Mailbox) + (double_buffered ? 2 : 1) * bytes;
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

        if (scalar_local_flags_available) {
            void* extra = nullptr;
            if (hipExtMallocWithFlags(&extra, sizeof(HcLocalMailbox), hipDeviceMallocUncached) == hipSuccess) {
                if (hipMemset(extra, 0, sizeof(HcLocalMailbox)) != hipSuccess ||
                    hipStreamSynchronize(nullptr) != hipSuccess) {
                    (void)hipFree(extra);
                    extra = nullptr;
                }
            }
            if (extra) {
                local_hc_peers.rank[rank] = static_cast<HcLocalMailbox*>(extra);
            } else {
                // Every rank sees this fallback before any launch, including captured replays.
                scalar_local_flags_available = false;
                (void)hipGetLastError();
            }
        }

        if (two_shot_available) {
            const size_t total_two_shot = sizeof(Mailbox) +
                                          2 * (two_shot_raw_stride() + two_shot_shard_stride()) * element_bytes;
            void* extra = nullptr;
            if (hipExtMallocWithFlags(&extra, total_two_shot, hipDeviceMallocUncached) == hipSuccess) {
                if (hipMemset(extra, 0, sizeof(Mailbox)) != hipSuccess ||
                    hipStreamSynchronize(nullptr) != hipSuccess) {
                    (void)hipFree(extra);
                    extra = nullptr;
                }
            }
            if (extra) {
                auto* mb = static_cast<Mailbox*>(extra);
                two_shot_peers.rank[rank] = {mb, mb + 1};
            } else {
                // This allocation is optional. All ranks finish join before any launch.
                two_shot_available = false;
                (void)hipGetLastError();
            }
        }

        for (int r = 0; !host && r < world; ++r) {
            if (devices[r] == device) continue;
            const hipError_t rc = hipDeviceEnablePeerAccess(devices[r], 0);
            if (rc == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
            else if (rc != hipSuccess) {
                status = RAD_E_DEVICE;
                cv.notify_all();
                return status;
            }
        }
        ++ready;
        cv.notify_all();
        return wait_for(lock, ready);
    }

    bool buffered_tp2_bf16() const
    {
        return double_buffered && world == 2 && element_bytes == sizeof(uint16_t);
    }

    bool register_ar(int64_t n, const void* x, const void* y) const
    {
        static const int configured = hc_limit("RADIANCE_CDNA2_TP2_REGISTER_AR", -1, 0);
        // Beyond half a one-wave tile, faster isolated HIP replays did
        // not translate into consistent gains on the full AQL decode graph.
        const bool use_registers = configured >= 0 ? configured != 0 : n <= kTp2SmallElems / 2;
        return use_registers && buffered_tp2_bf16() && n <= kTp2MaxWaves * kTp2WaveElems &&
               n % kTp2VecElems == 0 && (bytes / sizeof(uint16_t)) % kTp2VecElems == 0 &&
               ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 15) == 0;
    }

    dim3 grid(int64_t n) const
    {
        int blocks = buffered_tp2_bf16() ? kTp2ReduceBlocks : kBlocks;
        if (tp2_single && n % kTp2VecElems == 0) {
            // Bound fence traffic on short messages. Both ranks use the same
            // grid even if only one fuses HC. Every block waits for its peer's
            // done ticket, so all reads have retired before changing the grid.
            constexpr int tile = kWave * kTp2VecElems * kTp2SmallVectors;
            blocks = std::clamp<int64_t>((n + tile - 1) / tile, kTp2ReduceBlocks, kBlocks);
        }
        return dim3((unsigned)std::min<int64_t>(blocks, (n + kThreads - 1) / kThreads));
    }

    size_t two_shot_raw_stride() const
    {
        return std::min(bytes, kMaxTwoShotBytes) / element_bytes;
    }

    size_t two_shot_shard_stride() const
    {
        return ((two_shot_raw_stride() + kThreads - 1) / kThreads) * (kThreads / kMaxRanks);
    }

    const int world;
    const bool host;
    const size_t bytes;
    Peers peers{};
    Peers two_shot_peers{};
    HcLocalPeers local_hc_peers{};
    const size_t element_bytes;
    bool tp2_single = false;
    bool double_buffered = false;
    bool two_shot_available = false;
    bool scalar_local_flags_available = false;

private:
    int wait_for(std::unique_lock<std::mutex>& lock, const int& count)
    {
        if (!cv.wait_for(lock, std::chrono::seconds(30),
                         [&] { return count == world || status != RAD_OK; })) {
            status = RAD_E_DEVICE;
            cv.notify_all();
        }
        return status;
    }

    std::array<int, kMaxRanks> devices{-1, -1, -1, -1};
    std::mutex mu;
    std::condition_variable cv;
    int joined = 0;
    int ready = 0;
    int status = RAD_OK;
};

using GroupKey = std::tuple<long long, int, bool, size_t, size_t>;
std::mutex groups_mu;
std::map<GroupKey, std::weak_ptr<Group>> groups;

int init(const RadParam* p, int n_p, int rank, int world, void** out, bool host, bool hc = false)
{
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    if ((world != 2 && world != 4) || rank < 0 || rank >= world) return RAD_E_INVAL;
    if (rad_param_geti(p, n_p, "world_size", world) != world) return RAD_E_SHAPE;
    auto n = rad_param_getdim(p, n_p, "numel", 0);
    if (hc) {
        const auto rows = rad_param_getdim(p, n_p, "M", 0);
        const auto cols = rad_param_getdim(p, n_p, "n", 0);
        if (rows <= 0 || cols <= 0 || rows > INT_MAX / cols) return RAD_E_SHAPE;
        if (rad_param_geti(p, n_p, "wire", 0) != 0) return RAD_E_UNSUPPORTED;
        n = rows * cols;
    }
    const auto size = rad_dtype_bytes(rad_param_getdt(p, n_p, "dtype"), 1);
    if (n <= 0 || n > INT_MAX || (size != 2 && size != 4)) return RAD_E_SHAPE;

    int device = -1;
    if (hipGetDevice(&device) != hipSuccess) return RAD_E_DEVICE;
    const size_t bytes = (size_t)n * size;
    // Both ranks must derive identical stripe assignments from the shared group and length.
    const GroupKey key{rad_param_geti(p, n_p, "tp_group", 0), world, host, bytes, size};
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
                group = std::make_shared<Group>(world, host, bytes, size);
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
    if (n <= 0 || group.element_bytes != sizeof(T) || (uint64_t)n > group.bytes / sizeof(T) || n % row)
        return CDNA_NO(RAD_E_SHAPE);
    if (a->rank < 0 || a->rank >= group.world || a->world_size != group.world)
        return CDNA_NO(RAD_E_INVAL);
    if (!cdna_aligned(x.data, sizeof(T)) || !cdna_aligned(y.data, sizeof(T)))
        return CDNA_NO(RAD_E_ALIGN);
    const dim3 grid = group.grid(n);
    if constexpr (Reduce) {
        if (group.tp2_single && n % kTp2VecElems == 0) {
            CDNA_KLAUNCH(tp2_reduce_single, grid, dim3(kWave), (hipStream_t)stream, group.peers,
                         a->rank, static_cast<const uint16_t*>(x.data), static_cast<uint16_t*>(y.data),
                         (unsigned)(n / kTp2VecElems));
            return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
        }
        if (group.register_ar(n, x.data, y.data)) {
            // Size the register tile for one wave, then add waves to overlap
            // more peer loads. Separate launch bounds keep the common small
            // reductions from inheriting the 1024-thread register budget.
            const auto* src = static_cast<const uint16_t*>(x.data);
            auto* dst = static_cast<uint16_t*>(y.data);
            const size_t stride = group.bytes / sizeof(T);
            if (n <= kTp2SmallElems) {
                CDNA_KLAUNCH(tp2_reduce_registers<kWave>, grid, dim3(kWave), (hipStream_t)stream,
                             group.peers, a->rank, src, dst, (int)n, stride);
            } else if (n <= 4 * kTp2WaveElems) {
                const int threads = n <= 2 * kTp2WaveElems ? 2 * kWave : 4 * kWave;
                CDNA_KLAUNCH(tp2_reduce_registers<4 * kWave>, grid, dim3(threads), (hipStream_t)stream,
                             group.peers, a->rank, src, dst, (int)n, stride);
            } else {
                const int waves = (int)((n + kTp2WaveElems - 1) / kTp2WaveElems);
                CDNA_KLAUNCH(tp2_reduce_registers<kTp2MaxWaves * kWave>, grid, dim3(waves * kWave),
                             (hipStream_t)stream, group.peers, a->rank, src, dst, (int)n, stride);
            }
            return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
        }
        if (group.two_shot_available && n >= (int64_t)(kMinTwoShotBytes / sizeof(T)) &&
            (uint64_t)n <= group.two_shot_raw_stride()) {
            CDNA_KLAUNCH(two_shot, grid, dim3(kThreads), (hipStream_t)stream, group.two_shot_peers,
                         a->rank, static_cast<const uint16_t*>(x.data), static_cast<uint16_t*>(y.data),
                         n, group.two_shot_raw_stride(), group.two_shot_shard_stride());
            return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
        }
    }
    if (group.double_buffered && group.world == 4)
        CDNA_KLAUNCH(CDNA_KNAME(collective<T, Reduce, 4>), grid, dim3(kThreads), (hipStream_t)stream,
                     group.peers, a->rank, group.world, static_cast<const T*>(x.data),
                     static_cast<T*>(y.data), n, row, x_pitch, y_pitch, group.bytes / sizeof(T));
    else if (group.double_buffered)
        CDNA_KLAUNCH(CDNA_KNAME(collective<T, Reduce, 2>), grid, dim3(kThreads), (hipStream_t)stream,
                     group.peers, a->rank, group.world, static_cast<const T*>(x.data),
                     static_cast<T*>(y.data), n, row, x_pitch, y_pitch, group.bytes / sizeof(T));
    else
        CDNA_KLAUNCH(CDNA_KNAME(collective<T, Reduce, 0>), grid, dim3(kThreads), (hipStream_t)stream,
                     group.peers, a->rank, group.world, static_cast<const T*>(x.data),
                     static_cast<T*>(y.data), n, row, x_pitch, y_pitch, 0);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

int hc_tile(const RadArgs* a, int operand, HcTile& h)
{
    const RadTensor* y = cdna_opt(a, operand);
    const RadTensor* inj = cdna_opt(a, operand + 1);
    const RadTensor* stream = cdna_opt(a, operand + 2);
    if (!y || !inj || !stream || !y->data || !inj->data || !stream->data)
        return CDNA_NO(RAD_E_INVAL);
    if (y->dtype != RAD_BF16 || inj->dtype != RAD_BF16 || stream->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_aligned(y->data, 2) || !cdna_aligned(inj->data, 2) || !cdna_aligned(stream->data, 2))
        return CDNA_NO(RAD_E_ALIGN);
    if (cdna_geti_or(a, "wire", 0) != 0) return CDNA_NO(RAD_E_UNSUPPORTED);
    const int64_t cols = cdna_geti_or(a, "n", 0);
    const int64_t hc = cdna_geti_or(a, "hc", 0);
    if (cols <= 0 || cols > INT_MAX || hc < 2 || hc > 8) return CDNA_NO(RAD_E_SHAPE);
    long long rows = 0, i_rows = 0, h_rows = 0;
    const int64_t y_ld = cdna_rows_pitch(y, cols, &rows);
    const int64_t inj_ld = cdna_rows_pitch(inj, hc, &i_rows);
    const int64_t h_ld = cdna_rows_pitch(stream, hc * cols, &h_rows);
    if (y_ld < cols || inj_ld < hc || h_ld < hc * cols || i_rows < rows || h_rows < rows)
        return CDNA_NO(RAD_E_STRIDE);
    if (rows <= 0 || rows > INT_MAX / cols) return CDNA_NO(RAD_E_SHAPE);
    h = {static_cast<uint16_t*>(y->data), static_cast<const uint16_t*>(inj->data),
         static_cast<uint16_t*>(stream->data), y_ld, inj_ld, h_ld, (int)rows, (int)cols, (int)hc};
    return RAD_OK;
}

template <bool Gather, bool FloatWeights = false>
int launch_hc(const RadArgs* a, RadStream stream, const HcTile& h, const GatherInputs& g)
{
    if (!a->instance) return CDNA_NO(RAD_E_STATE);
    const Group& group = **static_cast<const std::shared_ptr<Group>*>(a->instance);
    const int64_t n = (int64_t)h.rows * h.cols;
    if (group.element_bytes != 2 || (uint64_t)n > group.bytes / 2)
        return CDNA_NO(RAD_E_SHAPE);
    if (a->rank < 0 || a->rank >= group.world || a->world_size != group.world)
        return CDNA_NO(RAD_E_INVAL);
    const dim3 grid = group.grid(n);
    const bool local_flags = group.scalar_local_flags_available && h.rows <= hc_local_flags_max_rows() &&
                             h.cols == kLocalHcCols && h.hc == kLocalHcStreams &&
                             (!Gather || g.top_k <= kDecodeGatherTopK);
    if (group.double_buffered && group.world == 4) {
        if (local_flags)
            CDNA_KLAUNCH(CDNA_KNAME(hc_collective_scalar_local_flags<4, Gather, FloatWeights>),
                         grid, dim3(kThreads), (hipStream_t)stream, group.peers, group.local_hc_peers,
                         a->rank, h, g, group.bytes / 2);
        else if (cdna2_variant_enabled(Cdna2Variant::HcPeerWait))
            CDNA_KLAUNCH(CDNA_KNAME(hc_collective<4, Gather, FloatWeights, true>), grid, dim3(kThreads),
                         (hipStream_t)stream, group.peers, a->rank, group.world, h, g, group.bytes / 2);
        else
            CDNA_KLAUNCH(CDNA_KNAME(hc_collective<4, Gather, FloatWeights>), grid, dim3(kThreads),
                         (hipStream_t)stream, group.peers, a->rank, group.world, h, g, group.bytes / 2);
    } else if (local_flags)
        CDNA_KLAUNCH(CDNA_KNAME(hc_collective_scalar_local_flags<2, Gather, FloatWeights>),
                     grid, dim3(kThreads), (hipStream_t)stream, group.peers, group.local_hc_peers,
                     a->rank, h, g, group.bytes / 2);
    else if (group.double_buffered)
        CDNA_KLAUNCH(CDNA_KNAME(hc_collective<2, Gather, FloatWeights>), grid, dim3(kThreads),
                     (hipStream_t)stream, group.peers, a->rank, group.world, h, g, group.bytes / 2);
    else
        CDNA_KLAUNCH(CDNA_KNAME(hc_collective<0, Gather, FloatWeights>), grid, dim3(kThreads),
                     (hipStream_t)stream, group.peers, a->rank, group.world, h, g, 0);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

} // namespace

extern "C" int cdna2_rad_weight_prefetch(const RadArgs* a, RadStream stream)
{
    const RadTensor* weight = cdna_opt(a, 0);
    if (!weight || !weight->data) return CDNA_NO(RAD_E_INVAL);
    if (!weight->rank || weight->rank > RAD_MAX_RANK) return CDNA_NO(RAD_E_SHAPE);
    const int bits = rad_dtype_bits(weight->dtype);
    if (bits <= 0) return CDNA_NO(RAD_E_DTYPE);
    int64_t elements = 1;
    const int64_t max_elements = (INT64_MAX - 7) / bits;
    for (int i = (int)weight->rank - 1; i >= 0; --i) {
        const int64_t dim = weight->shape[i];
        if (dim <= 0 || dim > max_elements / elements) return CDNA_NO(RAD_E_SHAPE);
        if (dim != 1 && weight->stride[i] != elements) return CDNA_NO(RAD_E_STRIDE);
        elements *= dim;
    }
    const int64_t bytes = std::min<int64_t>(cdna_geti_or(a, "bytes", 0),
                                            rad_dtype_bytes(weight->dtype, elements));
    const long long blocks = cdna_geti_or(a, "blocks", 16);
    const char* site = cdna_gets(a, "site");
    if (bytes <= 0 || blocks < 1 || blocks > 1024 || !site) return CDNA_NO(RAD_E_INVAL);

    const auto* data = static_cast<const uint8_t*>(weight->data);
    // A byte read lets a partial final line stay inside the declared weight.
    const size_t lines = (size_t(bytes) + kPrefetchStride - 1) / kPrefetchStride;
    const dim3 grid((unsigned)std::min<size_t>(blocks, (lines + kPrefetchThreads - 1) / kPrefetchThreads));
    const dim3 block(kPrefetchThreads);
    const auto s = (hipStream_t)(uintptr_t)stream;
    if (std::strcmp(site, "gdn") == 0) {
        CDNA_KLAUNCH(cdna2_prefetch_gdn_kernel, grid, block, s, data, lines);
    } else if (std::strcmp(site, "attn") == 0) {
        CDNA_KLAUNCH(cdna2_prefetch_attn_kernel, grid, block, s, data, lines);
    } else if (std::strcmp(site, "router") == 0) {
        CDNA_KLAUNCH(cdna2_prefetch_router_kernel, grid, block, s, data, lines);
    } else {
        return CDNA_NO(RAD_E_INVAL);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_collective_init(const RadParam* p, int n_p, int rank, int world, void** out)
{
    return init(p, n_p, rank, world, out, false);
}

extern "C" int cdna2_hc_collective_init(const RadParam* p, int n_p, int rank, int world, void** out)
{
    return init(p, n_p, rank, world, out, false, true);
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

static int reduce_then_write(const RadArgs* a, RadStream stream, int operand)
{
    RadArgs part = *a;
    part.t = a->t + operand;
    part.n_t = 1;
    const int rc = cdna_rad_all_reduce(&part, stream);
    if (rc != RAD_OK) return rc;
    part.n_t = 3;
    return cdna_rad_hc_write(&part, stream);
}

extern "C" int cdna2_rad_ar_hc_write(const RadArgs* a, RadStream stream)
{
    HcTile h{};
    const int rc = hc_tile(a, 0, h);
    if (rc != RAD_OK) return rc;
    if (!a->instance) return CDNA_NO(RAD_E_STATE);
    // A register reduction amortizes a separate write even on one row.
    const Group& group = **static_cast<const std::shared_ptr<Group>*>(a->instance);
    static const int configured = hc_limit("RADIANCE_CDNA2_HC_WRITE_MAX_ROWS", -1, 0);
    const int fallback = group.register_ar((int64_t)h.rows * h.cols, h.y, h.y) ? 0 :
                         group.buffered_tp2_bf16() ? 1 : kDecodeWriteRows;
    const int max_rows = configured >= 0 ? configured : fallback;
    if (h.rows > max_rows && cdna_contig(cdna_opt(a, 0)))
        return reduce_then_write(a, stream, 0);
    return launch_hc<false>(a, stream, h, {});
}

extern "C" int64_t cdna2_ar_gather_hc_write_scratch(const RadArgs* a)
{
    const int64_t rows = rad_param_getdim(a->p, a->n_p, "M", 0);
    const int64_t top_k = cdna_geti_or(a, "top_k", 0);
    if (rows <= 0 || top_k <= 0 || rows > INT_MAX / top_k) return 0;
    const int64_t slots = rows * top_k;
    return slots > kDecodeGatherSlots || top_k > kDecodeGatherTopK ? slots * sizeof(int32_t) : 0;
}

extern "C" int cdna2_rad_ar_gather_hc_write(const RadArgs* a, RadStream stream)
{
    HcTile h{};
    const int rc = hc_tile(a, 5, h);
    if (rc != RAD_OK) return rc;

    const RadTensor* experts = cdna_opt(a, 0);
    const RadTensor* weights = cdna_opt(a, 1);
    const RadTensor* sorted = cdna_opt(a, 2);
    const RadTensor* shared = cdna_opt(a, 3);
    const RadTensor* gates = cdna_opt(a, 4);
    if (shared && !shared->data) shared = nullptr;
    if (gates && !gates->data) gates = nullptr;
    if (!experts || !weights || !sorted || !experts->data || !weights->data || !sorted->data ||
        ((shared != nullptr) != (gates != nullptr)))
        return CDNA_NO(RAD_E_INVAL);
    if (experts->dtype != RAD_BF16 || sorted->dtype != RAD_I32 ||
        (weights->dtype != RAD_BF16 && weights->dtype != RAD_F32) ||
        (shared && (shared->dtype != RAD_BF16 || gates->dtype != RAD_BF16)))
        return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_aligned(experts->data, 2) || !cdna_aligned(sorted->data, 4) ||
        !cdna_aligned(weights->data, weights->dtype == RAD_F32 ? 4 : 2) ||
        (shared && (!cdna_aligned(shared->data, 2) || !cdna_aligned(gates->data, 2))))
        return CDNA_NO(RAD_E_ALIGN);

    const int64_t top_k = cdna_geti_or(a, "top_k", 0);
    if (top_k <= 0 || top_k > 64 || h.rows > INT_MAX / top_k)
        return CDNA_NO(RAD_E_SHAPE);
    const int slots = h.rows * (int)top_k;
    if (!a->instance) return CDNA_NO(RAD_E_STATE);
    const Group& group = **static_cast<const std::shared_ptr<Group>*>(a->instance);
    // Small gathers need the scratch-free standalone variant to split safely.
    // A single row keeps fusion, as do pitched outputs that cannot use flat AR.
    const bool split = h.rows > 1 && cdna2_variant_enabled(Cdna2Variant::Moe) &&
                       group.register_ar((int64_t)h.rows * h.cols, h.y, h.y);
    if ((slots > hc_gather_max_slots(split) || top_k > kDecodeGatherTopK) &&
        cdna_contig(cdna_opt(a, 5))) {
        RadArgs gather = *a;
        gather.n_t = 6;
        const int gather_rc = cdna_rad_moe_gather(&gather, stream);
        if (gather_rc != RAD_OK) return gather_rc;
        return reduce_then_write(a, stream, 5);
    }
    long long expert_rows = 0;
    const int64_t expert_ld = cdna_rows_pitch(experts, h.cols, &expert_rows);
    if (expert_ld < h.cols || expert_rows < slots ||
        !cdna_contig(weights) || !cdna_contig(sorted) ||
        cdna_numel(weights) < slots || cdna_numel(sorted) < slots)
        return CDNA_NO(RAD_E_SHAPE);

    const char* act = cdna_gets(a, "act");
    const bool sigmoid = act && std::strcmp(act, "sigmoid") == 0;
    int64_t shared_ld = 0, gates_ld = 0;
    if (shared) {
        if (act && !sigmoid && std::strcmp(act, "none") != 0) return CDNA_NO(RAD_E_INVAL);
        long long shared_rows = 0, gates_rows = 0;
        shared_ld = cdna_rows_pitch(shared, h.cols, &shared_rows);
        gates_ld = cdna_rows_pitch(gates, 1, &gates_rows);
        if (shared_ld < h.cols || gates_ld < 1 || shared_rows < h.rows || gates_rows < h.rows)
            return CDNA_NO(RAD_E_STRIDE);
    }

    // Pitched residuals cannot use the flat all_reduce entry. Their collective stages
    // by logical element and reads/writes using the caller's pitches.
    int32_t* inverse = nullptr;
    if (slots > kLocalGatherSlots) {
        const int64_t bytes = (int64_t)slots * sizeof(int32_t);
        if (!a->scratch || a->scratch_bytes < bytes) return CDNA_NO(RAD_E_SCRATCH);
        inverse = static_cast<int32_t*>(a->scratch);
        hipStream_t st = (hipStream_t)stream;
        if (hipMemsetAsync(inverse, 0xff, bytes, st) != hipSuccess)
            return CDNA_NO(RAD_E_DEVICE);
        CDNA_KLAUNCH(build_inverse, dim3((unsigned)(((int64_t)slots + kThreads - 1) / kThreads)),
                     dim3(kThreads), st, static_cast<const int32_t*>(sorted->data), inverse, slots);
        if (hipGetLastError() != hipSuccess) return CDNA_NO(RAD_E_DEVICE);
    }

    const GatherInputs g{static_cast<const uint16_t*>(experts->data), weights->data,
                         static_cast<const int32_t*>(sorted->data), inverse,
                         shared ? static_cast<const uint16_t*>(shared->data) : nullptr,
                         gates ? static_cast<const uint16_t*>(gates->data) : nullptr,
                         expert_ld, shared_ld, gates_ld, (int)top_k, sigmoid};
    return weights->dtype == RAD_F32 ? launch_hc<true, true>(a, stream, h, g)
                                     : launch_hc<true>(a, stream, h, g);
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
