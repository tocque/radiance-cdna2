/* CDNA2-only dependent launches, through the engine's actual AQL tape backend. */
#include "device_test_util.h"
#include "device/aql.h"
#include "device/device.h"
#include "rad_device.h"
#include "rad_plugin.h"

#include <array>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>

namespace {

using rad_devtest::tens;

void require(bool ok, const char* what)
{
    if (ok) return;
    std::fprintf(stderr, "%s\n", what);
    std::exit(1);
}

void check(int rc, const char* what)
{
    if (rc == RAD_OK) return;
    std::fprintf(stderr, "%s: %d\n", what, rc);
    std::exit(1);
}

struct Stream {
    RadStream stream = nullptr;
    Stream() { check(rad_stream_create(&stream, 0), "create AQL stream"); }
    ~Stream() { rad_stream_destroy(stream); }
};

template <typename T>
struct Buffer {
    T* data;
    const std::size_t size;

    explicit Buffer(std::size_t count)
        : data(static_cast<T*>(rad_dev_alloc(count * sizeof(T), RAD_MEM_DEVICE))), size(count)
    {
        require(data, "allocate AQL buffer");
    }
    ~Buffer() { rad_dev_free(data, RAD_MEM_DEVICE); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void put(const std::vector<T>& input, RadStream s) const
    {
        require(input.size() == size, "fixture input size");
        check(rad_memcpy_async(data, input.data(), size * sizeof(T), s), "put AQL input");
        check(rad_stream_sync(s), "sync AQL input");
    }
    std::vector<T> get(RadStream s) const
    {
        std::vector<T> out(size);
        check(rad_memcpy_async(out.data(), data, size * sizeof(T), s), "get AQL output");
        check(rad_stream_sync(s), "sync AQL output");
        return out;
    }
};

std::vector<uint16_t> bf16_data(std::size_t count, uint32_t seed, float scale)
{
    std::vector<uint16_t> result(count);
    for (auto& v : result) {
        seed = seed * 1664525u + 1013904223u;
        v = rad_f32_to_bf16((float(int(seed >> 16) - 32768) / 32768.0f) * scale);
    }
    return result;
}

const RadKernelInfo& find_row(const KernelPlugin& plugin, const char* name)
{
    auto chainable = plugin.sym<RadKernelChainFn>("rad_kernel_chain");
    require(chainable, "missing CDNA2 chain catalogue");
    for (int i = 0; i < plugin.count(); ++i) {
        const auto* row = plugin.at(i);
        if (row && std::strcmp(row->name, name) == 0) {
            require(chainable(i) == 2, name);
            return *row;
        }
    }
    std::fprintf(stderr, "missing kernel row %s\n", name);
    std::exit(1);
}

struct Tape {
    rad::RadTape tape = nullptr;
    Tape(const RadKernelInfo& row, RadArgs args, std::vector<RadParam> params, bool chain,
         RadStream stream)
    {
        params.push_back(RAD_INT("chain", chain));
        args.p = params.data();
        args.n_p = params.size();
        check(rad::tape_begin(), "begin AQL capture");
        check(row.launch(&args, stream), row.name);
        tape = rad::tape_end(true);
        require(tape, "end AQL capture");
        check(rad_stream_sync(stream), "sync AQL capture");
    }
    ~Tape() { rad::tape_destroy(tape); }
    Tape(const Tape&) = delete;
    Tape& operator=(const Tape&) = delete;

    void play() const { check(rad::tape_play(tape, 0, rad::tape_len(tape)), "play AQL tape"); }
};

template <typename ResetOutput, typename ReadOutput>
void check_replay(const RadKernelInfo& row, RadArgs args, const std::vector<RadParam>& params,
                  const Buffer<uint16_t>& input, RadStream stream, ResetOutput reset, ReadOutput read)
{
    input.put(bf16_data(input.size, 13, 0.75f), stream);
    Tape plain(row, args, params, false, stream);
    Tape chained(row, args, params, true, stream);
    std::vector<uint16_t> previous;
    for (int seed = 1; seed <= 3; ++seed) {
        input.put(bf16_data(input.size, seed, 0.75f), stream);
        reset();
        plain.play();
        check(rad_stream_sync(stream), "sync plain AQL replay");
        const auto expected = read();
        require(expected != previous, "fixture output did not change");
        previous = expected;
        // Exercise contiguous replay through both modes with the same scratch, operands and row.
        reset();
        chained.play();
        chained.play();
        check(rad_stream_sync(stream), "sync chained AQL replay");
        require(read() == expected, row.name);
    }
}

void check_hc(const KernelPlugin& plugin, int rows, RadStream stream)
{
    constexpr int n = 256, hc = 4, lr = 32, hn = hc * n;
    constexpr int h_pitch = hn + 16, x_pitch = n + 16;
    Buffer<uint16_t> h(rows * h_pitch), w(hn), down(lr * hn), up(hn * lr),
                     injw(hc * hn), out(rows * x_pitch), inj(rows * hc);
    w.put(std::vector<uint16_t>(hn, rad_f32_to_bf16(1.0f)), stream);
    down.put(bf16_data(down.size, 27, 0.03125f), stream);
    up.put(bf16_data(up.size, 49, 0.125f), stream);
    injw.put(bf16_data(injw.size, 51, 0.0625f), stream);
    const RadTensor tensors[] = {
        tens(h.data, RAD_BF16, { rows, hn }, { h_pitch, 1 }),
        tens(w.data, RAD_BF16, { hn }), tens(down.data, RAD_BF16, { lr, hn }),
        tens(up.data, RAD_BF16, { hn, lr }), tens(injw.data, RAD_BF16, { hc, hn }),
        tens(out.data, RAD_BF16, { rows, n }, { x_pitch, 1 }), tens(inj.data, RAD_BF16, { rows, hc }),
    };
    const auto& row = find_row(plugin, "hc_read_bf16");
    const std::vector<RadParam> params = {
        RAD_INT("M", rows), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
    };
    RadArgs args{};
    args.t = tensors;
    args.n_t = std::size(tensors);
    args.p = params.data();
    args.n_p = params.size();
    const int64_t scratch_bytes = row.scratch(&args);
    require(scratch_bytes > 0, "HC scratch");
    Buffer<uint8_t> scratch(scratch_bytes);
    args.scratch = scratch.data;
    args.scratch_bytes = scratch_bytes;
    const auto reset = [&] {
        out.put(std::vector<uint16_t>(out.size, 0x7f81), stream);
        inj.put(std::vector<uint16_t>(inj.size, 0x7f81), stream);
    };
    reset();
    check_replay(row, args, params, h, stream, reset, [&] {
        auto output = out.get(stream);
        for (int r = 0; r < rows; ++r)
            for (int d = 0; d < x_pitch; ++d)
                require((output[r * x_pitch + d] == 0x7f81) == (d >= n), "HC output write or row guard");
        auto gates = inj.get(stream);
        for (const auto gate : gates) require(gate != 0x7f81, "HC injection gate write");
        output.insert(output.end(), gates.begin(), gates.end());
        return output;
    });
}

void check_attention(const KernelPlugin& plugin, int gqa, int rows, int page, bool split,
                     RadStream stream)
{
    constexpr int hd = 256, blocks = 16, kv_heads = 1;
    const int width = gqa * hd, pitch = width + 16;
    Buffer<uint16_t> q(rows * pitch), kv(blocks * page * 2 * hd), out(rows * pitch);
    Buffer<int32_t> table(2 * blocks), used(2), cu(3);
    kv.put(bf16_data(kv.size, 92, 0.625f), stream);
    std::vector<int32_t> block_ids(table.size, -1);
    for (int b = 0; b < blocks; ++b) block_ids[b] = blocks - 1 - b;
    table.put(block_ids, stream);
    used.put({ split ? 47 : 23, 0 }, stream);
    cu.put({ 0, rows, rows }, stream);
    const RadTensor tensors[] = {
        tens(q.data, RAD_BF16, { rows, gqa, hd }, { pitch, hd, 1 }),
        tens(kv.data, RAD_BF16, { blocks, kv_heads, page, 2 * hd }),
        tens(table.data, RAD_I32, { 2, blocks }), tens(used.data, RAD_I32, { 2 }), {}, {},
        tens(cu.data, RAD_I32, { 3 }),
        tens(out.data, RAD_BF16, { rows, gqa, hd }, { pitch, hd, 1 }),
    };
    const auto& row = find_row(plugin, gqa == 4 ? "attn_paged_qrow_bf16_h256_gqa4"
                                               : "attn_paged_qrow_bf16_h256_gqa8");
    const std::vector<RadParam> params = {
        RAD_INT("q_len", rows), RAD_INT("n_head", gqa), RAD_INT("max_seqs", 2),
        RAD_INT("max_ctx", split ? blocks * page : 32), RAD_INT("splits", split ? 8 : 1),
    };
    RadArgs args{};
    args.t = tensors;
    args.n_t = std::size(tensors);
    args.p = params.data();
    args.n_p = params.size();
    const int64_t scratch_bytes = row.scratch(&args);
    require(scratch_bytes > 0, "attention scratch");
    Buffer<uint8_t> scratch(scratch_bytes);
    args.scratch = scratch.data;
    args.scratch_bytes = scratch_bytes;
    const auto reset = [&] { out.put(std::vector<uint16_t>(out.size, 0x7f81), stream); };
    reset();
    check_replay(row, args, params, q, stream, reset, [&] {
        auto output = out.get(stream);
        for (int r = 0; r < rows; ++r)
            for (int d = 0; d < pitch; ++d)
                require((output[r * pitch + d] == 0x7f81) == (d >= width),
                        "attention output write or row guard");
        return output;
    });
}

void check_stamps(const char* path)
{
    struct Expected {
        const char* kernel;
        bool unordered;
        bool found = false;
    };
    std::array expected{
        Expected{ "hc_norm_kernel", false }, Expected{ "hc_down_bf16_small_kernel", true },
        Expected{ "hc_up_mix_bf16_small_kernel", true }, Expected{ "attn_paged_kernel", false },
        Expected{ "attn_merge_kernel", true },
    };
    std::ifstream file(path);
    for (std::string line; std::getline(file, line);) {
        for (auto& check : expected) {
            const auto kernel = line.find(check.kernel);
            if (kernel == std::string::npos) continue;
            const auto comma = line.find(',', kernel);
            if (comma == std::string::npos || line.find("r4dchain", kernel) >= comma) continue;
            if (line.compare(comma, 5, ",0,1,") == 0 ||
                (!check.unordered && line.compare(comma, 5, ",1,1,") == 0))
                check.found = true;
        }
    }
    for (const auto& want : expected) require(want.found, want.kernel);
}

} // namespace

int main(int argc, char** argv)
{
    require(argc == 2, "expected libcdna2.so");
    // AQL stamps cover device 0. The test lease exposes a gfx90a GCD at that ordinal.
    RadDeviceProps props{};
    if (rad_dev_count() < 1 || rad_dev_props(0, &props) != RAD_OK ||
        std::strcmp(props.arch, "gfx90a") != 0 ||
        std::strcmp(rad::device_backend_name(), "aql") != 0) {
        std::puts("requires a gfx90a GCD as AQL device 0");
        return 77;
    }
    check(rad_dev_set(0), "select gfx90a");
    rad_dev_chain_infer(2);
    const char* tmp = std::getenv("RAD_TEST_TMPDIR");
    std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/rad-cdna2-chain-XXXXXX";
    const int fd = mkstemp(path.data());
    require(fd >= 0, "create AQL trace file");
    close(fd);
    require(setenv("RADIANCE_AQL_STAMP", "1", 1) == 0 &&
            setenv("RADIANCE_AQL_STAMP_OUT", path.c_str(), 1) == 0, "enable AQL stamps");
    const Stream stream;
    if (!rad::aql::chains(stream.stream)) {
        std::puts("requires AQL chaining and a VRAM argument ring");
        unlink(path.c_str());
        return 77;
    }
    KernelPlugin plugin;
    plugin.open_or_throw(argv[1], false);
    for (int m : { 1, 4, 5 }) check_hc(plugin, m, stream.stream);
    check_attention(plugin, 4, 1, 16, false, stream.stream);
    check_attention(plugin, 8, 4, 4, true, stream.stream);
    // Another pass drains the earlier, already synchronized, stamps to the file.
    check_attention(plugin, 4, 2, 4, true, stream.stream);
    check_stamps(path.c_str());
    unlink(path.c_str());
    rad_dev_chain_infer(0);
    return 0;
}
