/* Qwen4 BF16 QSA, each TP2 rank's local chain against libref. The indexer is replicated.
 * Keep the block-key, attention and tail slot maps independent. A graph sees new positions,
 * query lengths and keys on replay, including a corrected draft across a page boundary. */
#include "device_test_util.h"
#include "kfixture.h"
#include "opshapes.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <type_traits>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::tens;

constexpr int ratio = 4, topk = 512, heads = 4;
constexpr int hd = 256, gqa = 8;
constexpr uint16_t poison = 0x7fc1;

void require(bool ok, const char* what, int index = -1)
{
    if (ok) return;
    std::fprintf(stderr, "QSA %s failed (%d)\n", what, index);
    std::exit(1);
}

template<class T>
struct Mirror {
    std::vector<T> h;
    Device<T> d;
    explicit Mirror(size_t count, T value = {}) : h(count, value), d(h) {}
    void upload() {
        hipcheck(hipMemcpy(d.p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    RadTensor view(bool gpu, std::initializer_list<int64_t> shape,
                   std::initializer_list<int64_t> stride = {}, int offset = 0) {
        const auto type = std::is_same_v<T, int32_t> ? RAD_I32 :
                          std::is_same_v<T, float> ? RAD_F32 : RAD_BF16;
        return tens((gpu ? d.p : h.data()) + offset, type, shape, stride);
    }
    void exact(const char* name) const {
        const auto got = d.get();
        const auto it = std::mismatch(h.begin(), h.end(), got.begin());
        if (it.first != h.end()) {
            std::fprintf(stderr, "QSA %s[%zu] got %g expected %g\n", name,
                         size_t(it.first - h.begin()), double(*it.second), double(*it.first));
            std::exit(1);
        }
    }
};

// Compare the joint projection with two ordinary GEMMs, using independent rank-local
// weights and the same activations on both ranks. The baseline writes contiguous output.
void projections(const KernelPlugin& dev, hipStream_t stream, int rank)
{
    constexpr int k = 2048, guard = 8;
    std::mt19937 weights(5301 + rank), activations(887);
    auto sample = [](std::mt19937& rng) {
        // Vary exponents as well as mantissas so the order of reductions is observable.
        const auto bits = rng();
        return uint16_t((bits & 0x807f) | ((120 + ((bits >> 16) & 7)) << 7));
    };
    Mirror<uint16_t> wk(512 * k), wv(512 * k);
    for (auto& x : wk.h) x = sample(weights);
    for (auto& x : wv.h) x = sample(weights);
    wk.upload(); wv.upload();

    auto check = [&](int m, int n, bool padded) {
        auto joint = dev.row_or_throw(n < 512 ? "attn_kv_proj_bf16" : "attn_kv_proj_bf16_wide",
                                      "attn_kv_proj", true)->launch;
        const int ldx = k + (padded ? 8 : 0), ldk = n + (padded ? 3 : 0), ldv = n + (padded ? 13 : 0);
        Mirror<uint16_t> x(m * ldx), key(m * ldk + 2 * guard, poison), value(m * ldv + 2 * guard, poison);
        Device<uint16_t> separate_k(std::vector<uint16_t>(m * n, poison));
        Device<uint16_t> separate_v(std::vector<uint16_t>(m * n, poison));
        const auto input = x.view(true, {m, k}, {ldx, 1});
        const auto kw = wk.view(true, {n, k}), vw = wv.view(true, {n, k});
        const auto ko = key.view(true, {m, n}, {ldk, 1}, guard);
        const auto vo = value.view(true, {m, n}, {ldv, 1}, guard);
        const auto params = {RAD_INT("M", m), RAD_INT("N", n), RAD_INT("K", k), RAD_STR("dtype", "bf16")};
        const auto gemm = dev.row_or_throw(m <= 16 ? "gemm_nt_bf16_m16" : "gemm_nt_bf16_tiled",
                                           "gemm_nt", true)->launch;
        using rad_devtest::launch;
        if (m == 16 && n == hd && !padded) {
            auto bad = vo;
            bad.dtype = RAD_F32;
            require(launch(joint, {input, kw, vw, ko, bad}, params, stream) == RAD_E_DTYPE, "KV dtype");
            bad = ko;
            bad.stride[0] = n - 1;
            require(launch(joint, {input, kw, vw, bad, vo}, params, stream) == RAD_E_STRIDE, "KV pitch");
            bad = vw;
            bad.data = wv.d.p + 1;
            require(launch(joint, {input, kw, bad, ko, vo}, params, stream) == RAD_E_ALIGN, "KV alignment");
            require(launch(joint, {input, kw, vw, ko}, params, stream) == RAD_E_INVAL, "missing V");
            hipcheck(hipStreamSynchronize(stream), "rejected projections");
            key.exact("K after rejection"); value.exact("V after rejection");
        }

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        hipcheck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture KV");
        require(launch(joint, {input, kw, vw, ko, vo}, params, stream) == RAD_OK, "capture KV", m);
        hipcheck(hipStreamEndCapture(stream, &graph), "end KV capture");
        hipcheck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate KV");
        hipcheck(hipGraphDestroy(graph), "free KV graph");
        for (int rep = 0; rep < 3; ++rep) {
            for (auto& e : x.h) e = sample(activations);
            x.upload();
            if (rep == 0)
                require(launch(joint, {input, kw, vw, ko, vo}, params, stream) == RAD_OK, "joint KV", m);
            else hipcheck(hipGraphLaunch(exec, stream), "replay KV");
            auto compare = [&](const RadTensor& w, const Device<uint16_t>& base,
                               Mirror<uint16_t>& out, int pitch, const char* name) {
                require(launch(gemm, {input, w, tens(base.p, RAD_BF16, {m, n})}, params, stream) == RAD_OK,
                        name, m);
                hipcheck(hipStreamSynchronize(stream), "finish KV");
                const auto want = base.get();
                require(std::find(want.begin(), want.end(), poison) == want.end(), "unwritten GEMM", m);
                for (int row = 0; row < m; ++row)
                    std::copy_n(want.data() + row * n, n, out.h.data() + guard + row * pitch);
                out.exact(name);  // includes all inter-row, leading and trailing guards
            };
            compare(kw, separate_k, key, ldk, "K projection");
            compare(vw, separate_v, value, ldv, "V projection");
        }
        hipcheck(hipGraphExecDestroy(exec), "destroy KV executable");
    };
    for (int m : {1, 2, 3, 4, 5, 8, 15, 16, 17, 18, 32, 64, 128, 256, 512})
        for (bool padded : {false, true}) check(m, hd, padded);
    for (int n : {128, 384, 496, 512}) {
        if (n < 512) check(16, n, true);
        check(17, n, true);
    }
    std::fprintf(stderr, "K/V rank %d eager and replay bytes match both GEMMs\n", rank);
}

// For synthetic prefills also require byte equality with the inputs rad-kbench draws
// from the plugin's own shape hook. The device work-list check below then counts the
// blocks those inputs actually produced, independently of the reference kernel.
void check_prefill_draw(const KernelPlugin& dev, int n, int ring, int work,
                        const std::vector<int32_t>& pos, const std::vector<int32_t>& cu)
{
    rad::Geometry g;
    g.set_i("M", pos.size());
    g.set_i("n", n);
    g.set_i("ratio", ratio);
    g.set_i("ring", ring);
    g.set_i("seqs", cu.size() - 1);
    g.set_i("work", work);
    std::vector<rad::OpdShape> shapes;
    const auto* row = dev.row_or_throw("qsa_work_bkey_tail_bf16", nullptr, true);
    require(rad::rad_operand_shapes_hook(row, g, 12, &shapes) == RAD_OK, "fixture shapes");
    std::vector<rad::KfOperand> inputs(3);
    for (int k : {1, 2}) {
        const auto& sh = shapes[k];
        auto& d = inputs[k];
        d.role = RAD_OPD_IN;
        d.dtype = sh.dtype;
        d.shape = sh.shape;
        d.fill = sh.fill;
        d.is_index = sh.is_index;
        d.idx_cu = sh.idx_cu;
        d.idx_max = sh.idx_max;
        d.idx_const = sh.idx_const;
        d.fill_chunk = sh.fill_chunk;
        std::vector<uint8_t> bytes;
        rad::kf_draw(inputs, k, pos.size(), 0, 884 + k, &bytes);
        const auto& expected = k == 1 ? pos : cu;
        require(bytes.size() == expected.size() * sizeof(int32_t) &&
                !std::memcmp(bytes.data(), expected.data(), bytes.size()), "fixture positions/cu", k);
    }
}

struct Step {
    std::vector<int> lengths;
    std::vector<int> accepted;  // including the root, empty to keep all
    bool hide_first_page = false;  // omit it from attention, still store its K/V
};

void run(const KernelPlugin& dev, const KernelPlugin& ref, hipStream_t stream, int rank,
         std::vector<int> start, const std::vector<Step>& steps, int n = 128,
         const char* rope_mode = nullptr, int attn_chunk = 0)
{
    const bool fused = dev.row("qsa_work_bkey_tail_bf16") != nullptr;
    const int pitch = (heads + 1) * n;
    const int seqs = int(start.size());
    const int rows = std::accumulate(steps[0].lengths.begin(), steps[0].lengths.end(), 0);
    const int work = (rows + ratio - 1) / ratio + seqs;
    const int ring = rows == seqs ? ratio : ratio + 3;
    const bool wide = *std::max_element(steps[0].lengths.begin(), steps[0].lengths.end()) > ring - ratio + 1;
    // Upper bound the live score width, retaining the larger declared score and table pitches.
    std::vector<int> page_base(seqs + 1);
    int blocks = 0;
    for (int s = 0; s < seqs; ++s) {
        int end = start[s];
        for (const auto& step : steps) end += step.lengths[s];
        const int count = end / ratio + 1;
        page_base[s + 1] = page_base[s] + count;
        blocks = std::max(blocks, count);
    }
    const int pages = page_base.back(), width = blocks + 7;
    Mirror<int32_t> bt(seqs * width, -1), kt(seqs * width, -1), state(seqs * 2, -1);
    Mirror<int32_t> cu(seqs + 1), pos(rows), slot(rows), nc(seqs), page(work), bp(work * 3, -1);
    Mirror<int32_t> sel(rows * (topk + 1), -2), count(rows), used(rows), rope(3 * rows);
    Mirror<uint16_t> idx(rows * pitch), stage(work * ratio * n), tail((seqs + 1) * ring * n, poison);
    Mirror<uint16_t> bk(pages * n, poison), kv(pages * ratio * 2 * hd, poison);
    Mirror<uint16_t> q(rows * gqa * hd), k(rows * hd), v(rows * hd), out((rows + 1) * gqa * hd, poison);
    Mirror<uint16_t> general((rows + 1) * gqa * hd, poison);
    Mirror<int32_t> identity(rows + 1);
    std::iota(identity.h.begin(), identity.h.end(), 0);
    identity.upload();
    Mirror<float> gain(n), score(rows * width, -11.0f);
    Device<uint8_t> scratch(std::vector<uint8_t>(16 << 20, 0xff));

    std::mt19937 index_rng(5687), kv_rng(1121 + rank);
    auto sample = [](std::mt19937& rng) { return rad_f32_to_bf16((int(rng() % 33) - 16) / 16.0f); };
    std::vector<int> attn_map(pages), key_map(pages);
    std::iota(attn_map.begin(), attn_map.end(), 0);
    std::iota(key_map.begin(), key_map.end(), 0);
    std::shuffle(attn_map.begin(), attn_map.end(), index_rng);
    std::shuffle(key_map.begin(), key_map.end(), index_rng);
    std::vector<int> logical(pages);
    for (int i = 0; i < pages; ++i) logical[attn_map[i]] = i;
    // Repeat block keys to force ties at the cutoff. Unwritten cache rows are NaNs.
    std::vector<uint16_t> prototypes(13 * n);
    for (auto& e : prototypes) e = sample(index_rng);
    for (int s = 0; s < seqs; ++s) {
        state.h[2 * s] = seqs - s;
        for (int b = 0; b < page_base[s + 1] - page_base[s]; ++b) {
            const int pg = bt.h[s * width + b] = attn_map[page_base[s] + b];
            const int pk = kt.h[s * width + b] = key_map[page_base[s] + b];
            if ((b + 1) * ratio <= start[s])
                std::copy_n(prototypes.data() + b % 13 * n, n, bk.h.data() + pk * n);
            for (int j = 0; j < ratio && b * ratio + j < start[s]; ++j)
                for (int d = 0; d < 2 * hd; ++d) kv.h[(pg * ratio + j) * 2 * hd + d] = sample(kv_rng);
        }
        for (int p = std::max(0, start[s] - ring); p < start[s]; ++p)
            for (int d = 0; d < n; ++d)
                tail.h[(state.h[2 * s] * ring + p % ring) * n + d] = sample(index_rng);
    }
    bt.upload(); kt.upload(); state.upload(); kv.upload(); bk.upload(); tail.upload();

    // Capture the fused path on separate state so we can compare its bytes to the three
    // actual device kernels, even where host and device rotary functions round differently.
    Device<uint16_t> fused_tail(tail.h), fused_bk(bk.h);
    Device<int32_t> fused_page(page.h), fused_bp(bp.h), fused_nc(nc.h);
    const auto issue = [&](bool gpu) {
        const auto call = [&](const char* name, const char* cpu,
                              std::initializer_list<RadTensor> ts, const std::vector<RadParam>& ps) {
            const auto* row = gpu ? dev.row_or_throw(name, nullptr, true) : ref.row_or_throw(cpu);
            RadArgs a{};
            a.t = ts.begin(); a.n_t = int(ts.size());
            a.p = ps.data(); a.n_p = int(ps.size());
            if (gpu && row->scratch) {
                a.scratch_bytes = row->scratch(&a);
                require(a.scratch_bytes >= 0 && size_t(a.scratch_bytes) <= scratch.n, "scratch");
                a.scratch = scratch.p;
            }
            const int rc = row->launch(&a, gpu ? stream : nullptr);
            require(rc == RAD_OK, row->name, rc);
        };
        const auto raw = idx.view(gpu, {rows, n}, {pitch, 1}, heads * n);
        const auto pp = pos.view(gpu, {rows}), cc = cu.view(gpu, {seqs + 1});
        const auto tt = tail.view(gpu, {seqs + 1, 1, ring, n}), ss = state.view(gpu, {seqs, 2});
        const auto keys = kt.view(gpu, {seqs, width});
        auto hist = bk.view(gpu, {pages, 1, ratio, n / ratio});
        const auto st = stage.view(gpu, {work * ratio, n}), pg = page.view(gpu, {work});
        const auto first = bp.view(gpu, {work, rope_mode ? 3 : 1}, {3, 1});
        const auto components = rope_mode ? rope.view(gpu, {3, rows}) : RadTensor{};
        auto complete = nc.view(gpu, {seqs});
        const auto scores = score.view(gpu, {rows, blocks}, {width, 1});
        const auto selected = sel.view(gpu, {rows, topk + 1}), length = used.view(gpu, {rows});
        const auto cache = kv.view(gpu, {pages, 1, ratio, 2 * hd});
        const std::vector<RadParam> params{
            RAD_INT("M", rows), RAD_INT("n", n), RAD_INT("ratio", ratio),
            RAD_INT("ring", ring), RAD_INT("seqs", seqs), RAD_INT("work", work),
            RAD_STR("dtype", "bf16")};
        auto rotary = params;
        rotary.insert(rotary.end(), {RAD_INT("rotary_dim", 64), RAD_F64("theta", 1e7), RAD_F64("eps", 1e-6)});
        if (rope_mode)
            rotary.insert(rotary.end(), {RAD_STR("mode", rope_mode), RAD_STR("sections", "11 11 10"),
                                        RAD_F64("yarn_factor", 2), RAD_F64("yarn_low", 8),
                                        RAD_F64("yarn_high", 24), RAD_F64("yarn_magnitude", 1.125)});
        rotary[0] = RAD_INT("M", work);
        call("qsa_work_bf16", "ref_qsa_work",
             {raw, pp, cc, tt, ss, keys, components, st, pg, first, complete}, params);
        call("qsa_block_key_bf16", "ref_qsa_block_key", {st, gain.view(gpu, {n}), pg, first, hist}, rotary);
        call("qsa_tail_store_bf16", "ref_qsa_tail_store", {raw, pp, cc, tt, ss}, params);
        if (gpu && fused) {
            auto state_fused = tt, pg_fused = pg, bp_fused = first;
            state_fused.data = fused_tail.p;
            pg_fused.data = fused_page.p;
            bp_fused.data = fused_bp.p;
            complete.data = fused_nc.p;
            hist.data = fused_bk.p;
            rotary[0] = RAD_INT("M", rows);
            call("qsa_work_bkey_tail_bf16", nullptr,
                 {raw, pp, cc, state_fused, ss, keys, gain.view(gpu, {n}), components,
                  pg_fused, bp_fused, complete, hist}, rotary);
            if (wide) call("qsa_tail_store_bf16", nullptr, {raw, pp, cc, state_fused, ss}, params);
        }
        if (n != 128) return;  // extra key-path geometry, outside qsa_score's n <= 128 contract
        call("qsa_score_bf16", "ref_qsa_score",
             {idx.view(gpu, {rows, heads * n}, {pitch, 1}), hist, keys, cc, complete, scores},
             {RAD_INT("M", rows), RAD_INT("n", n), RAD_INT("heads", heads), RAD_INT("blocks", blocks)});
        call("qsa_select_i32", "ref_qsa_select",
             {scores, bt.view(gpu, {seqs, width}), complete, pp, cc, selected, count.view(gpu, {rows}), length},
             {RAD_INT("M", rows), RAD_INT("topk", topk), RAD_INT("ratio", ratio)});
        call("kv_store_bf16", "ref_kv_store",
             {k.view(gpu, {rows, hd}), v.view(gpu, {rows, hd}), slot.view(gpu, {rows}), cache},
             {RAD_INT("head_dim", hd), RAD_INT("n_head_kv", 1), RAD_INT("block_size", ratio)});
        // AttnGatedQ slices the flattened Q and O buffers and the selection together.
        // Keep a single, unsliced reference call even when a slice splits a sequence.
        const bool sliced = gpu && attn_chunk > 0;
        const int chunk = sliced ? attn_chunk : rows;
        for (int off = 0; off < rows; off += chunk) {
            const int m = std::min(chunk, rows - off);
            auto view = [&](Mirror<uint16_t>& x) {
                return sliced ? x.view(gpu, {m, gqa * hd}, {}, off * gqa * hd)
                              : x.view(gpu, {rows, gqa, hd});
            };
            auto attend = [&](Mirror<uint16_t>& dst, RadTensor offsets) {
                call("attn_paged_bf16_h256_gqa8", "ref_attn_paged",
                     {view(q), cache, sel.view(gpu, {m, topk + 1}, {}, off * (topk + 1)),
                      used.view(gpu, {m}, {}, off), {}, {}, offsets, view(dst)},
                     {RAD_INT("q_len", 1), RAD_INT("max_seqs", chunk), RAD_INT("n_head", gqa),
                      RAD_INT("head_dim", hd), RAD_INT("gqa", gqa), RAD_INT("block_size", ratio),
                      RAD_INT("causal", 1), RAD_INT("window", 0), RAD_INT("max_ctx", 32768)});
            };
            attend(out, {});
            // Identity offsets keep the very same queries, pages and splits but
            // select the general device kernel for a bitwise comparison.
            if (gpu) attend(general, identity.view(true, {m + 1}));
        }
    };

    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    hipcheck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture");
    issue(true);
    hipcheck(hipStreamEndCapture(stream, &graph), "end capture");
    hipcheck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
    hipcheck(hipGraphDestroy(graph), "free graph");

    for (const auto& step : steps) {
        require(wide == (*std::max_element(step.lengths.begin(), step.lengths.end()) > ring - ratio + 1),
                "same graph tail path");
        if (attn_chunk) {
            std::fprintf(stderr, "QSA rank %d sparse slices", rank);
            for (int off = 0; off < rows; off += attn_chunk)
                std::fprintf(stderr, " %d", std::min(attn_chunk, rows - off));
            std::fprintf(stderr, " hide_first_page=%d\n", int(step.hide_first_page));
        }
        bt.h[0] = step.hide_first_page ? -1 : attn_map[0];
        bt.upload();
        std::fprintf(stderr, "QSA rank %d M%d n%d fused=%d visible", rank, rows, n, int(fused));
        for (int s = 0; s < seqs; ++s) {
            cu.h[s + 1] = cu.h[s] + step.lengths[s];
            std::fprintf(stderr, " %d..%d", start[s] + 1, start[s] + step.lengths[s]);
            for (int t = cu.h[s]; t < cu.h[s + 1]; ++t) {
                const int p = pos.h[t] = start[s] + t - cu.h[s];
                slot.h[t] = attn_map[page_base[s] + p / ratio] * ratio + p % ratio;
                for (int c = 0; c < 3; ++c) rope.h[c * rows + t] = p + 9 + 13 * c;
            }
        }
        std::fprintf(stderr, "\n");
        require(cu.h.back() == rows, "row count");
        if (fused && std::all_of(start.begin(), start.end(), [](int p) { return p == 0; }))
            check_prefill_draw(dev, n, ring, work, pos.h, cu.h);
        for (auto& e : idx.h) e = sample(index_rng);
        for (auto& e : q.h) e = sample(kv_rng);
        for (auto& e : k.h) e = sample(kv_rng);
        for (auto& e : v.h) e = sample(kv_rng);
        if (rows > 1) std::fill_n(idx.h.end() - pitch, heads * n, 0);  // all ties
        std::fill(out.h.begin(), out.h.end(), poison);
        out.upload(); general.upload();
        cu.upload(); pos.upload(); slot.upload(); idx.upload(); q.upload(); k.upload(); v.upload();
        if (rope_mode) rope.upload();

        const auto previous_tail = tail.h;
        hipcheck(hipGraphLaunch(exec, stream), "replay");
        issue(false);
        hipcheck(hipStreamSynchronize(stream), "finish replay");
        nc.exact("complete blocks"); page.exact("block pages"); bp.exact("block positions");
        stage.exact("gathered keys"); tail.exact("tail");
        const auto keys = bk.d.get();
        if (fused) {
            require(fused_tail.get() == tail.h, "fused tail");
            const auto pages_written = fused_page.get();
            require(pages_written == page.h, "fused block pages");
            int expected = 0;
            for (int s = 0; s < seqs; ++s)
                expected += (start[s] + step.lengths[s]) / ratio - start[s] / ratio;
            const int live = (int)std::count_if(pages_written.begin(), pages_written.end(),
                                                [](int p) { return p >= 0; });
            require(live == expected, "completed work list", live);
            std::fprintf(stderr, "QSA rank %d M%d S%d completed %d/%d blocks\n",
                         rank, rows, seqs, live, expected);
            require(fused_bp.get() == bp.h, "fused block positions");
            require(fused_nc.get() == nc.h, "fused complete blocks");
            require(fused_bk.get() == keys, "fused block key bytes");
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == bk.h[i]) continue;
            const float expected = rad_bf16_to_f32(bk.h[i]);
            require(std::abs(rad_bf16_to_f32(keys[i]) - expected) <= 0.002f + 0.008f * std::abs(expected),
                    "normalized and rotated block key", int(i));
        }
        if (n != 128) continue;
        kv.exact("KV cache");
        sel.exact("selection"); count.exact("page count"); used.exact("selected length");
        const auto sc = score.d.get();
        std::vector<int> seen(pages, -1);
        for (int s = 0; s < seqs; ++s) {
            const bool hidden = s == 0 && step.hide_first_page;
            bool varied = false;
            for (int t = cu.h[s]; t < cu.h[s + 1]; ++t) {
                const int visible = pos.h[t] + 1;
                const int live = hidden ? std::max(0, visible - ratio) : visible;
                const int full = std::min(topk, live / ratio);
                require(used.h[t] == full * ratio + live % ratio, "number of visible keys", t);
                require(count.h[t] == full + int(live % ratio != 0), "valid entries", t);
                const auto* ids = sel.h.data() + t * (topk + 1);
                for (int i = 0; i < full; ++i) {
                    const int pg = ids[i];
                    require(pg >= 0 && pg < pages && seen[pg] != t, "valid unique page", t);
                    const int b = logical[pg] - page_base[s];
                    require(b >= int(hidden) && b < visible / ratio, "causal complete page", t);
                    if (t > cu.h[s] && full == topk && seen[pg] != t - 1) varied = true;
                    seen[pg] = t;
                }
                if (live % ratio)
                    require(ids[full] == attn_map[page_base[s] + pos.h[t] / ratio], "current tail", t);
            }
            // At least one selected page changes membership between queries.
            if (attn_chunk && start[s] >= 4096 && step.lengths[s] > 1)
                require(varied, "per-query selection changed", s);
        }
        for (size_t i = 0; i < sc.size(); ++i)
            require(std::abs(sc[i] - score.h[i]) <= 0.005f + 0.002f * std::abs(score.h[i]), "score", int(i));
        const auto result = out.d.get();
        require(result == general.d.get(), "single-query/general attention bits");
        require(std::all_of(result.end() - gqa * hd, result.end(), [](uint16_t v) { return v == poison; }),
                "attention output guard");
        for (int t = 0; t < rows; ++t) {
            double err = 0, norm = 0;
            for (int d = 0; d < gqa * hd; ++d) {
                const int i = t * gqa * hd + d;
                const double want = rad_bf16_to_f32(out.h[i]);
                const double diff = rad_bf16_to_f32(result[i]) - want;
                err += diff * diff;
                norm += want * want;
            }
            require(err <= 0.005 * 0.005 * norm, "attention relative L2", t);
        }

        // Roll back only the oracle's tail, rebuilding from the accepted prefix. The GPU
        // keeps every draft write. The correction must overwrite all rejected KV and block
        // keys and rebuild the completing block from the original committed tail.
        if (!step.accepted.empty()) tail.h = previous_tail;
        for (int s = 0; s < seqs; ++s) {
            const int kept = step.accepted.empty() ? step.lengths[s] : step.accepted[s];
            if (!step.accepted.empty()) {
                for (int t = cu.h[s]; t < cu.h[s] + kept; ++t) {
                    const int dst = state.h[2 * s] * ring + pos.h[t] % ring;
                    std::copy_n(idx.h.data() + t * pitch + heads * n, n, tail.h.data() + dst * n);
                }
            }
            start[s] += kept;
        }
    }
    hipcheck(hipGraphExecDestroy(exec), "free executable");
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 3 && !(argc == 4 && !std::strcmp(argv[3], "--wpt"))) return 2;
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices < 2) return 77;
    for (int rank = 0; rank < 2; ++rank) {
        hipDeviceProp_t props{};
        hipcheck(hipGetDeviceProperties(&props, rank), "device properties");
        if (std::strncmp(props.gcnArchName, "gfx90a", 6) != 0) return 77;
    }
    KernelPlugin dev, ref;
    dev.open_or_throw(argv[1]);
    ref.open_or_throw(argv[2], false);
    if (argc == 4) require(dev.row("qsa_work_bkey_tail_bf16"), "missing fused key path");
    for (int rank = 0; rank < 2; ++rank) {
        hipcheck(hipSetDevice(rank), "set device");
        hipStream_t stream = nullptr;
        hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
        projections(dev, stream, rank);
        run(dev, ref, stream, rank, {2050}, {{{1}, {}}, {{1}, {}}, {{1}, {}}});
        run(dev, ref, stream, rank, {2050, 4092, 8188, 5},
            {{{4, 4, 4, 4}, {1, 2, 3, 4}}, {{4, 4, 4, 4}, {}}});
        run(dev, ref, stream, rank, {8, 2050, 4093, 8186}, {{{1, 3, 4, 8}, {}}, {{1, 5, 7, 3}, {}}});
        const Step decode{std::vector<int>(16, 1), {}};
        run(dev, ref, stream, rank, {0, 1, 2, 3, 14, 127, 1023, 2047, 2048, 2049,
                                     2050, 2051, 2052, 4095, 4096, 8191}, {decode, decode});
        run(dev, ref, stream, rank, {2046}, {{{65}, {}}});
        // One long sequence straddles the 256-row boundary. The first rows have
        // 2047..2052 visible keys, crossing the first actual drop at 2052.
        run(dev, ref, stream, rank, {2046}, {{{511}, {}}}, 128, nullptr, 256);
        // Change both the sequence boundaries and the selected pages on replay.
        // The first four rows are empty only on the first pass. The second pass
        // must see their stored values. All three partial-tail lengths occur.
        run(dev, ref, stream, rank, {0, 2046, 4080, 8100},
            {{{5, 151, 8, 92}, {}, true}, {{3, 1, 7, 245}, {}}}, 128, nullptr, 256);
        run(dev, ref, stream, rank, {4096}, {{{257}, {}}}, 128, nullptr, 257);
        run(dev, ref, stream, rank, {4096}, {{{513}, {}}}, 128, nullptr, 512);
        run(dev, ref, stream, rank, {2047, 2050, 4095, 8191},
            {{{1, 1, 1, 1}, {}}, {{1, 1, 1, 1}, {}}}, 128, nullptr, 256);
        if (dev.row("qsa_work_bkey_tail_bf16")) {
            // The same evenly partitioned, zero-based sequence spans used by rad-kbench.
            run(dev, ref, stream, rank, {0}, {{{512}, {}}});
            run(dev, ref, stream, rank, std::vector<int>(16, 0), {{std::vector<int>(16, 32), {}}});
            run(dev, ref, stream, rank, {0, 0, 0}, {{{170, 170, 171}, {}}});
            run(dev, ref, stream, rank, {3}, {{{256}, {}}});
            run(dev, ref, stream, rank, {1, 2, 3, 4}, {{{4, 4, 4, 4}, {}}}, 256);
            run(dev, ref, stream, rank, {3}, {{{256}, {}}}, 256, "imrope");
            // All 67 sequences complete a block, with owners on both sides of lane 63.
            run(dev, ref, stream, rank, std::vector<int>(67, 3),
                {{std::vector<int>(67, 1), {}}}, 256, "mrope");
        }
        hipcheck(hipStreamDestroy(stream), "destroy stream");
    }
    std::puts("CDNA2 TP2 QSA local chains passed");
}
