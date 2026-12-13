# Qwen4-35B-A3B conversion

The BF16 [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb) declares `qwen4_moe`. Its 40-layer graph uses the `qwen4exp` plugin with 256 routed experts, top-8 routing, a hidden width of 2048 and an expert width of 512. The converter reads the BPE vocabulary and chat template from the release’s `tokenizer-compat/` directory.

Qwen’s Python encoder distinguishes literal user text from protocol markers. For example, asking it to quote `<|im_start|>` yields different input IDs from tokenizing the rendered Jinja string. The official compatibility tokenizer and Python encoder produced identical IDs on 143 ordinary raw strings and 64 sampled chat documents in a CPU check. See [Qwen’s tokenizer compatibility notes](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/README-tokenizer.md#compatibility).

## BF16 text serving on CDNA2

Build `libcdna2` for `gfx90a` and export the BF16 checkpoint to a `.rad` container. The export joins
the checkpoint's n-gram shards into the contiguous table Radiance can keep in host memory.

```sh
cmake -S . -B build-cdna2 -G Ninja -DRAD_GPU_TARGETS=gfx90a -DCMAKE_BUILD_TYPE=Release
cmake --build build-cdna2 --target radiance rad-convert libcdna2 libgeneric libavx libref libquant qwen4exp_fp8
export RADIANCE_HOME="$PWD/build-cdna2/radiance_home"
build-cdna2/bin/rad-convert "$CHECKPOINT" --cpu --max-spec 0 \
    --max-ctx 2048 --max-tok 128 --kernels libcdna2:libavx:libref \
    -o "$PWD/qwen4-35b-a3b-bf16.rad"
```

On MI250, expose the two GCDs of one module for TP2 so that the ranks use the
on-package xGMI links. Scale out with one independent TP2 replica per module.
Load the architecture and kernel plugins from the same build. The kernel plugins
must agree on the role of the GDN scratch capacity `max_batch_tokens`.
Use this configuration for a text smoke test. `libcdna2` uses a double-buffered collective
when KFD reports those xGMI links, HIP peer access is available, and each rank reserves at most
2 MiB of staging per slot. Both the double-buffered and fallback reductions sum in rank order.
With `ngram-placement: auto`, Radiance tries VRAM, pinned host RAM, and a host gather from the
file in that order. Set `server.kernels` to `libcdna2:libavx:libref` when migrating a config from the
combined CDNA backend.

```yaml
server:
  kernels: libcdna2:libavx:libref
models:
  qwen4:
    model: ./qwen4-35b-a3b-bf16.rad
    tp: 2
    tp-wire: exact
    kv-cache-dtype: bf16
    max-model-len: 2048
    max-num-seqs: 1
    max-num-batched-tokens: 128
    num-speculative-tokens: 0
```

Start the server with `build-cdna2/bin/radiance --config radiance.yaml`.

`RADIANCE_CDNA2_VARIANTS` selects CDNA2 variants at process startup. The MI250 defaults enable
`gather-ar`, `moe`, `moe-silu`, `hc-norm-split`, `hc-down`, `hc-up`, `router`, `hc-peer-wait`,
`hc-scalar-local-flags`, `gdn-fused-b1`, `hc-down-inject`, `gdn-input-ab`,
`gdn-per-head` and `lm-head-b1`, including the underlying `hc-ar` fusion.
Use `baseline` to disable these variants, or a comma-separated list to select them explicitly.
`two-shot`, `gemm` and `chain` are opt-in. A list replaces the defaults.
Leave the variable unset to enable the tuned defaults.

| Variant | Eligible paths |
|---|---|
| `two-shot` | Exact BF16 all-reduce on two directly connected MI250 modules at TP4 |
| `hc-ar` | Exact P2P reduction with the gated residual write for short TP2/TP4 steps |
| `gather-ar` | Short-step MoE gather with the reduction and residual write. Also enables `hc-ar` |
| `gemm` | 16-lane vectorized BF16 GEMV for wide projections with up to four token rows |
| `moe` | Vectorized small expert GEMV, row-parallel router and shared-gate projections, and single-kernel gather for small routed batches |
| `chain` | Native BF16 hyper-connection read and h256 paged decode dispatches on AQL |
| `hc-norm` | Unchained Qwen4 BF16 HC read with up to four rows. Assigns one wave to each RMS norm and injection gate |
| `hc-norm-split` | Unchained Qwen4 BF16 HC read with up to four rows. Runs the four stream norms and the optional injection gates in separate dispatches. Takes precedence over `hc-norm` |
| `hc-down` | Unchained Qwen4 BF16 HC down projection with up to four rows. Batches scalar loads for a single row, reuses weights across three rows, and packs BF16 pairs for even row counts while preserving FP32 accumulation order |
| `hc-down-inject` | Issues the HC down projection and injection gates together after BF16 normalization. Requires the `hc-norm-split` and `hc-down` paths |
| `hc-up` | Unchained Qwen4 BF16 HC up projection and mix with up to four rows. Uses one Wave64 per channel to compute its four gates in parallel in the original FP32 order |
| `router` | Stable scatter for 128 local experts. Uses one wave for one row with up to 256 experts and top-k up to 8, and per-expert token masks for top-8 batches in the combined router operation |
| `hc-peer-wait` | Parallel peer ticket waits in the double-buffered TP4 HC collectives. Use with `hc-ar` or `gather-ar` |
| `hc-scalar-local-flags` | Peer notification with local polling for single-row BF16 HC collectives with width 2048 and four residual streams on double-buffered MI250 TP2 and TP4 groups. Payloads are read from peer staging |
| `gdn-fused-b1` | Direct BF16 GDN convolution and recurrence for single-token sequences with FP32 state. Enabled by default for Qwen4-35B TP2 batches and TP4 single rows. Preserves the BF16 rounding between the two operations |
| `gdn-input-ab` | Qwen4 combines the plain BF16 QKVZ and a/b projections in one dispatch for up to four rows |
| `gdn-per-head` | Uses one workgroup per value head on the eligible `gdn-fused-b1` path, with a counter per sequence and Q/K group bound to the model's execution stream |
| `lm-head-b1` | Plain BF16 single-row vocabulary projection at width 2048. Preloads the activation, uses a fixed-width reduction and streams the weights independently of the `gemm` variant |
| `moe-silu` | Routed BF16 gate/up and SwiGLU in one dispatch for up to 57 token rows. Keeps the two BF16 projection roundings and requires `moe` |

### Packed BF16 projections on CDNA2

The following defaults were measured with the Qwen4 BF16 model on one MI250
at TP2. M counts the rows of a projection. During ordinary full-batch decode
that usually equals the batch size. During prefill and speculative verification
one sequence can contribute multiple rows.

| Projection | Default packed rows |
|---|---|
| GDN QKVZ input | 2–32 when issued separately. The fused input and a/b operation takes priority through row 4. |
| Attention Q/gate and output | 5–64 |
| GDN output, QSA, shared down | 2–128 |
| Shared gate/up | 9–128 for the narrow row-split path, 2–128 otherwise |

The loader prepares each packed view from the local shard of the canonical
weight. The GDN input keeps the four Q/K/V/Z parts. Attention Q/gate splits
the output dimension and attention output splits the input dimension. These
three views add 960 MiB per GCD on Qwen4-35B-A3B at TP2, on top of roughly
0.38 GiB for the other packed projections. The same BF16 container works for
all paths. Each projection can fall back to its canonical weight.

At TP2, the BF16 shared gate/up projection uses a 512-by-2048 weight per
rank. On its packed rows, `gemm_nt_bf16_packed_silu` reuses that weight and
rounds gate and up to BF16 before applying SwiGLU. It uses eight waves and
two accumulation chains. The fused row does not inherit cached tuning
choices for `gemm_nt_bf16_packed`. A non-default split or chain count on
the separate projection can change the reduction order and BF16 results.

To compare with separate gate/up and SwiGLU launches, set
`RADIANCE_TUNE=gemm_nt_bf16_packed:tune_split=0` before starting the
server. This explicitly pins the original operator and inherits its
declared split. The optimized packed loads remain active. Use the same
tuning cache for both runs, with default axes for a bitwise comparison.
Any explicit pin for this projection or a `moe_sgu` buffer probe keeps
the two launches. Unset the pin and probe to restore automatic fusion.

`RADIANCE_CDNA2_PACKED_MFMA` controls the projection group. The following
settings override it per projection.

* `RADIANCE_CDNA2_PACKED_GDN_IN`
* `RADIANCE_CDNA2_PACKED_ATTN_QG`
* `RADIANCE_CDNA2_PACKED_ATTN_OUT`

Use `0` for the canonical path, `1` for the measured batch range or `all`
to include row 1 and use the common upper bound. Set
`RADIANCE_CDNA2_PACKED_MAX_ROWS` to override the upper bound across these
projections. To exercise the standalone GDN input at small M, also set
`RADIANCE_CDNA2_GDN_INPUT_AB_MAX_ROWS=0`.

`RADIANCE_CDNA2_PACKED_LM_HEAD=1` independently prepares a packed vocabulary
projection for 2–128 output rows. It keeps the canonical head for single-row
decode, draft consumers and selective logits. This adds about 0.47 GiB per
GCD at TP2. It remains opt-in. `RADIANCE_CDNA2_B1_ROWSPLIT=1` selects the
row-split projection for the B1 shared gate/up and QSA widths 512 and 640
at K=2048.

### Routed BF16 projections on CDNA2

The combined router operation keeps the top-8 tie order and BF16 normalization.
On Qwen4 TP2 it computes the shared gate alongside the router through M64.
At M2–16 one wave selects each token's routes in the scatter workgroup.
Above M16 selection and scatter run separately. For 128 local experts the
scatter can track up to 128 tokens in four 32-bit masks per expert. Counting
earlier tokens gives the stable position of each selected slot. The standalone
scatter still accepts repeated expert IDs within a token.

The default `moe` variant uses GEMV through M16. For sorted down inputs at
K=512, a half wave computes four adjacent columns when N is divisible by 32
and the packed grid has at least 448 blocks. Smaller grids use one column
per half wave. On the eligible top-8 path, `moe-silu` fuses gate/up with
SwiGLU through M57, retaining both BF16 rounding points. Down switches to
MFMA at M17 and gate/up at M58.

Each routed BF16 MFMA wave projects 64 columns for one expert. A wave
scans the GPU offsets to find its tile in the concatenation of expert
runs. Empty runs contribute no tiles. Separate blocks in the same launch
zero the unused suffix, while rows before the first offset are left intact.
This also works when graph replay changes the number of live routes.

With at most 16 allocated slots per local expert on average, a wave takes
16 rows and loads four consecutive K fragments at a time. Above that
budget it reuses weights across 48 rows and loads two K fragments at a
time. The budget uses the slot capacity before filtering by rank. With
top-8 and 128 local experts the two grids meet between M256 and M257.
Both handle partially filled experts. Lane pairs exchange halves of
16-byte loads to preserve the original K order of the 16×16×16 MFMA
instructions. Partial column tiles and the remaining K fragments use
masked loads. The weight layout and the K multiple of eight are unchanged.

The device test's `--moe-prefill-check` mode exercises both local rank
ranges with changing routes at M513 and M2048. It also compares dense
projection samples against independent FP64 dots. Run it with the
`gemm,moe,router` variants and the default row limits.

At M1–4 the default TP2 gather can feed the reduction and HC write directly.
Standalone gather builds its inverse map in shared memory for up to 128 rows,
768 slots and top-k up to 8 (M96 for top-8). Larger inputs use the separate
inverse map. All paths reuse the existing weight layout and workspace.

Set `RADIANCE_CDNA2_MOE_GEMV_MAX_ROWS` to an integer of at least 4 and
`RADIANCE_CDNA2_MOE_SILU_MAX_ROWS` to 0 (disable) or at least 4. An explicit
positive SwiGLU limit also requests fusion with the `moe` variant alone.
Both kernels validate the hardware grid limits before launch.

Changing reductions can affect BF16 rounding, routing and greedy output. For
a comparison with the previous CDNA2 defaults, leave `RADIANCE_CDNA2_VARIANTS`
and `RADIANCE_CDNA2_PACKED_MFMA` unset and start the same binary with

```sh
export RADIANCE_CDNA2_MOE_GEMV_MAX_ROWS=4
export RADIANCE_CDNA2_MOE_SILU_MAX_ROWS=0
export RADIANCE_CDNA2_PACKED_MAX_ROWS=16
export RADIANCE_CDNA2_PACKED_GDN_IN=0
export RADIANCE_CDNA2_PACKED_ATTN_QG=0
export RADIANCE_CDNA2_PACKED_ATTN_OUT=0
export RADIANCE_CDNA2_GDN_FUSED_PREFETCH_BYTES=0
```

### MI250 TP2 default comparison

The following single runs used 16 independent WikiText-2 prompts, exact TP2,
BF16 KV, a 512-token batch budget, greedy decoding, no speculation and no prefix
cache. Throughput counts all streams in their common decode window after
trimming six tokens at either end of each stream. The older build was
`29a0dac9`. Its tuned run raised the packed, routed GEMV and fused SwiGLU
limits to 64, 16 and 32 respectively.

| Prompt → generated tokens | Old default tok/s | Old tuned tok/s | New default tok/s | Median time to first token, old → new default |
|---|---:|---:|---:|---:|
| 128 → 160 | 453.42 | 572.45 | 619.66 | 525 → 572 ms |
| 1024 → 352 | 438.93 | 547.29 | 593.97 | 4125 → 4124 ms |

For a separate fixed-history test, 16 ordered prompts with distinct beginnings
were followed by the same 32 forced WikiText tokens. The top prediction changed
at 11 of 512 positions between the new default and the seven overrides above.
Repeating either configuration reproduced its own scores. This is a numerical
comparison. It does not establish model quality. With the overrides, greedy
generation on 125 synthetic sequences across batches 1, 4, 8, 16, 32 and 64
reproduced all 9,000 tokens from the old build.

### BF16 HyperConnection on CDNA2

HC uses 256-row chunks. The one-to-four-row Qwen4 variants also handle
a short final chunk. Each of the four 2048-wide streams has a separate
RMSNorm. The final HC read skips the optional injection gates.
Set `RADIANCE_CDNA2_HC_NORM_SPLIT_BATCH=0` to use the generic norm.

The aligned BF16 8192-to-256 projection uses 32 slices through 16 rows,
16 through 32, and 8 beyond that. Above 16 rows, four waves cooperate
on a 32-by-32 output tile and reuse 64-element K panels in LDS. Each
slice retains two alternating FP32 accumulation chains. The reduction
consumes the slice sums in order, then applies SiLU and rounds to BF16.
Set `RADIANCE_CDNA2_HC_DOWN_SPLIT_K=0` to disable split-K, `1` for the
default (starting at five rows), or `all` to include smaller chunks.
Changing the slice count or reduction order can change generated tokens.

At the default split settings, Qwen4 BF16 reads can join three to eight
complete chunks. Each workgroup then processes all eight K slices and
reduces them in registers. This path stores only the normalized inputs
and the low-rank activations in scratch (33 MiB at 2048 rows). The
injection kernel reads the rounded norms separately. Smaller reads use
the original FP32 partial buffer and can run injection in the reduction
dispatch. A partial final chunk retains its own projection dispatch.

The four-stream BF16 up projection uses 32-element K panels. Through 64
rows (192 for ranks 32 and 64), four waves share 16 input rows and each
computes one stream. Above that point, each wave owns 16 rows and mixes
all four streams in registers. Both paths round each sigmoid to BF16
before the four ordered multiply-adds.

Set `RADIANCE_CDNA2_HC_TILES=split` to keep the tiled projections with
256-row chunks and separate FP32 partials. Set it to `0` to restore the
previous kernels and scratch budget.

### Exact BF16 AllReduce on MI250

TP2 groups with a declared capacity above 2 MiB use one staging buffer.
Standalone reductions with a multiple of eight BF16 elements can load
vectors at any BF16-aligned address. One wave per block batches peer reads
and adds rank 0 then rank 1. Both ranks choose the same grid from the
element count, including when one fuses the HC write. The ready and done
exchanges retire every peer read before the next call can change the grid.
Set `RADIANCE_CDNA2_TP2_SINGLE_AR=0` to restore the single-buffer scalar
path and grid.

Double-buffered TP2 reductions use up to eight workgroups. Each owns the
same 256-element stripes across steps, including fused HC and gather.
For contiguous standalone reductions, the register kernel retains local
inputs across the exchange and batches peer reads before writing results.
It requires 16-byte aligned input and output, an element count and slot
capacity divisible by eight, and at most 786432 elements (eight workgroups
of up to 1024 threads, twelve vectors of eight BF16 values per thread).
All kernels retain the same stripe ownership and add rank 0 then rank 1.

By default the register kernel handles up to 16384 elements (eight
2048-wide rows). Each workgroup uses one wave and at most half of its
eight-vector tile. Larger sizes use the original vector or scalar kernel.
Dispatch depends on the element count and alignment, independently of
batch size and stage.

Set `RADIANCE_CDNA2_TP2_REGISTER_AR=1` to try all eligible register tiles.
A single wave then covers 32768 elements. Larger workgroups use twelve
vectors per lane, with separate launch bounds through 256 and 1024 threads.
At 16 rows the full single-wave tile reduced the time per reduction in
a 25-node HIP graph from 16.5–16.6 to 14.4–14.5 microseconds. On the AQL
decode graph, the per-step sum of the shorter rank times rose from 1.40
to 1.92 ms. In a separate uninstrumented run with the same HC kernels,
the original reduction achieved 647.79 tokens/s at B16 versus 636.28
with the full tile.

For contiguous partials that can use this kernel, HC normally runs the
reduction and residual write separately, even for one row. The MoE gather
keeps fusion for one row at top-k up to eight. Larger batches can split
small gathers when the scratch-free `moe` variant is enabled. Pitched
partials retain fusion. Set these options before loading the model.

* `RADIANCE_CDNA2_TP2_REGISTER_AR=0` restores the previous reduction and
  dispatch defaults on buffered TP2, including ordinary fusion for one
  row and gather fusion through 32 slots.
* `RADIANCE_CDNA2_HC_WRITE_MAX_ROWS=16` forces ordinary fusion through
  16 rows.
* `RADIANCE_CDNA2_HC_GATHER_MAX_SLOTS` overrides the contiguous top-k
  gather fusion limit for k up to eight. Values start at 32. Use `128`
  for up to 16 rows at top-8 or `256` for up to 32. Above 256 slots the
  fused kernel uses its existing scratch inverse.

### BF16 router and shared gate on CDNA2

The default `moe` variant distributes token rows across workgroups. One Wave64
computes a BF16 dot product in the original FP32 reduction order. The fused
router issues the shared gate as one additional column for up to 64 rows at
top-8, including batches above the 16-row single-workgroup top-k limit.
Larger chunks use a separate row-parallel shared gate. This also applies to
prefill. The row limits for routed expert GEMV and SwiGLU do not control
these projections.

### DFlash2 proposal scores on CDNA2

When DFlash2 is enabled and the target has a plain BF16 vocabulary projection,
the CDNA2 server defaults to `target`. It scores draft hidden states with
the existing target weights and writes FP32 logits. Each TP2 rank uses its
own vocabulary shard. The target verifier still computes its own logits
from the trunk hidden states. The setting does not enable speculation or
change the number of draft tokens.

For a container with the DFlash2 drafter, set these fields under the model
to verify four positions per sequence per step.

```yaml
    num-speculative-tokens: 3
    plugin-options:
      qwen4exp_fp8:
        cdna2-dflash-head: target
```

`coarse` uses the original 2-bit draft head. `rerank` selects 32 candidates
per vocabulary shard with that head and rescores them with BF16 weights.
Conversion keeps the 2-bit copy in the container for both options. Serving
with `target` skips loading that copy. Quantized target heads retain their
existing scoring paths.

### CDNA2 batch-size experiments

Set these environment variables before loading the model. They expose
alternate paths for benchmarking BF16 serving on a same-MI250 TP2 pair.

| Variable prefixed with `RADIANCE_CDNA2_` | Path |
| --- | --- |
| `PACKED_MAX_ROWS` | Upper bound for packed projections and, with `PACKED_LM_HEAD=1`, the packed vocabulary head. The kernels tile M in groups of 16. |
| `SKINNY_MAX_ROWS`, `ROWSPLIT_MAX_ROWS`, `LM_HEAD_MAX_ROWS` | Extend canonical BF16 skinny MFMA, narrow row-split GEMM, and the one-row vocabulary kernel tiled along M. |
| `GDN_INPUT_AB_MAX_ROWS`, `GDN_DIRECT_MAX_ROWS` | Bound the fused QKVZ and a/b projection and the direct convolution and recurrence path independently. |
| `GDN_AB_MAX_ROWS` | Bound the standalone BF16 a/b specialization for N=32 and K=2048. The default is 6656 rows. Set to 0 for the original GEMM dispatch. |
| `ATTN_KV=0` | Disable the joint K/V launch. The two canonical GEMMs again follow the shared skinny and row-split settings. |
| `QSA_BATCH=0` | Keep the original sparse BF16 launch width. See [CDNA2 BF16 sparse attention](QSA.md#cdna2-bf16-sparse-attention). |
| `ATTN_SINGLE_QUERY=0` | Use the general paged attention kernel for single-query BF16 rows, including sparse prefill and plain decode. |
| `QSA_WPT=0` | Issue the QSA work list, block keys and tail updates separately. See [QSA](QSA.md). |
| `ATTN_KV_FIRST_MAX_ROWS`, `QSA_DEFER_MAX_ROWS`, `QK_FUSE_MAX_ROWS` | Set the KV-first, deferred QSA key, and fused QK/RoPE row bounds. |
| `MOE_SILU_MAX_ROWS`, `MOE_GEMV_MAX_ROWS` | Select the upper bounds of fused gate/up plus SwiGLU and ordinary routed GEMV independently. |
| `TP2_REGISTER_AR=0\|1` | Use the previous buffered TP2 reduction and fusion defaults or enable all eligible register tiles. |
| `HC_WRITE_MAX_ROWS`, `HC_GATHER_MAX_SLOTS`, `HC_LOCAL_FLAGS_MAX_ROWS` | Extend the fused residual write and on-package local-flag collective. |
| `HC_DOWN_WAVE_MAX_ROWS`, `HC_UP_WAVE_MAX_ROWS` | Try row-wise Wave64 down and up projections for larger HC chunks. |
| `HC_DOWN_SPLIT_SLICES=8\|16\|32`, `HC_NORM_SPLIT_BATCH=fused` | Compare a fixed split-K geometry and a fused RMSNorm with injection. |

The optional `attn_kv_proj` reads the two canonical BF16 matrices separately
and writes the same K and V buffers in one launch. It leaves the Q/gate,
indexer, output and GDN projections independent. K must be 2048 and the local
projection width N a multiple of 16. At M up to 16, it preserves the
row-split reduction for N below 512. Above 16 rows it preserves the tiled
GEMM's MFMA input order. The launch covers up to 896 output tiles of 16×16
per matrix for N up to 1024, or 768 tiles for wider matrices. That covers
M up to 896 for N=256 on the 35B TP2 model. Larger steps, packed K/V
views and K/V LoRA targets keep the existing projections.

### CDNA2 GDN at TP2

The fused QKVZ and a/b projection still takes priority through four rows.
Standalone a/b uses two rows per workgroup at M=3–16 and one wave per
16×16 tile above 16 through the configured limit. Explicit extensions of
`ROWSPLIT_MAX_ROWS` or `SKINNY_MAX_ROWS` take priority above 16.
The a/b limit does not select the wider attention K/V projections.

Packed QKVZ with eight K splits reuses weight fragments across two
16-row tiles above 16 rows. Packed GDN output with four K splits uses
fixed K=2048 above four rows and two tiles above 64 rows. These changes
preserve the packed row ranges and accumulation order.

For Qwen4-35B BF16 at TP2, multiple independent single-token decode
sequences use the direct convolution and recurrence path up to the configured
batch and sequence limits. Mixed batches can use it for the decode prefix.
Speculative verification, accepted-prefix replay and multi-token sequences
keep the staged update. Set `RADIANCE_CDNA2_GDN_DIRECT_MAX_ROWS=1`
to restore the staged multi-sequence path.

The TP2 per-head implementation reserves 32 bytes per sequence in each
eligible instance. A second stream or insufficient counter capacity
falls back to one workgroup per Q/K group. In prefill, independent
eight-token convolution tiles share the original 64-token scan boundary.
Only the first tile of a sequence updates its convolution history.

The MI250 prefill schedule uses the following geometry per GCD.

* In the canonical BF16 GEMM, the local QKVZ weight has N=6144 and
  K=2048. Above 384 rows, 128×128 tiles visit up to eight token tiles
  per weight tile before advancing to the next weight tile. The dispatch
  uses shape, so a different BF16 projection with the same dimensions
  also matches. The output projection and a/b keep their own schedules.
* KKT keeps the lower Gram tiles in registers. A small grid splits work
  by value head when the upper bound on workgroups fits two per CU.
  Otherwise each key head shares its Gram tiles across its value heads.
* Scan uses 32 value columns per workgroup when four workgroups per
  value head and sequence fit in 104 CUs. Larger grids use 64 columns.
  With 16 local value heads this gives a single sequence 64 workgroups.
  Each workgroup still advances through 64-token chunks in order.

The device regression checks continuation at **aligned** call boundaries.
Splitting inside a chunk changes where the cumulative gate restarts and
where intermediate values are rounded.

### CDNA2 weight prefetch

For single-row BF16 GDN decode without speculation, the per-head recurrence
uses 16 extra workgroups to prefetch the first 4 MiB of the Qwen4-35B TP2
output projection. Other layouts retain the 1 MiB default.
`RADIANCE_CDNA2_GDN_FUSED_PREFETCH_BYTES` and
`RADIANCE_CDNA2_GDN_FUSED_PREFETCH_BLOCKS` control that work. Set the byte
count to 0 to disable it. The server option `--weight-prefetch off` disables
both standalone and fused prefetch.

For a standalone 256 KiB read on a second launch lane, set
`RADIANCE_CDNA2_PREFETCH_GDN_BYTES=262144`, `RADIANCE_CDNA2_PREFETCH_BLOCKS=8`
and `RADIANCE_CDNA2_PREFETCH_LANE1=1`. Explicit standalone GDN settings turn
off default fusion. An explicit positive fused byte count takes precedence
on eligible steps. The standalone GDN bounds are
`RADIANCE_CDNA2_PREFETCH_GDN_MAX_ROWS` and
`RADIANCE_CDNA2_PREFETCH_GDN_MAX_SEQS`. Attention output and router prefetch
remain opt-in via `RADIANCE_CDNA2_PREFETCH_ATTN_BYTES` and
`RADIANCE_CDNA2_PREFETCH_ROUTER_BYTES`. Use
`RADIANCE_CDNA2_PREFETCH_ATTN_MAX_ROWS` to set the attention row bound.

### Optional expert layout

At TP4, add the following model option to try splitting BF16 routed experts across pairs of GCDs.
Place ranks 0 and 1 on one MI250 module and ranks 2 and 3 on the other.

```yaml
    plugin-options:
      qwen4exp_fp8:
        bf16-expert-tp2: true
```

Each pair owns 128 experts and each GCD handles 256 of an expert's 512 intermediate columns.
The trunk and shared expert keep their TP4 layout. The existing TP4 reduction combines the
weighted expert partials. Splitting the down projection changes its BF16 rounding and can change
generated tokens. The loader packs the routed weight shards in memory because each shard spans
multiple ranges of the container.

## RDNA4 conversion and calibration

From a Radiance build with libr4d and libquant, export the BF16 reference with the native MTP block:

```sh
export RADIANCE_HOME="$PWD/build/radiance_home"
build/bin/rad-convert "$CHECKPOINT" --cpu --max-spec 3 \
    --kernels libr4d:libavx:libref -o qwen4-35b-a3b-bf16.rad
```

The [IQR-V4 recipe](../data/recipes/qwen4-35b-a3b-iqr-v4.recipe) uses four-bit trellis codes for routed gate/up projections and the W4NL codebook for their down projections. The MTP layer is block 40. The HC up projection uses 64-column groups, and the PLE table uses the scalar from Qwen’s [35B FP8 release](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/7e689cc8aa1658cac9c3186dacd502852f312385).

Collect BF16-domain Grams from the same checkpoint. The [calibration script](../scripts/qwen4_35b_calibrate.py) uses the eager Transformers model, observes both expert projections and replays the checkpoint’s MTP block with the next token supplied by the corpus. It checks the number of captured routed rows in each layer. It accepts a chat Parquet file with a `messages` column, such as [HuggingFaceH4/no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots/tree/e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b). Run it with PyTorch, transformers 5.26.0, safetensors and pyarrow. Choose a fresh result directory.

```sh
python scripts/qwen4_35b_calibrate.py "$CHECKPOINT" "$CHAT_PARQUET" "$RESULTS" \
    --sequences 32 --length 256 --batch-size 2 --threads 16
```

Add `--device cuda` to calibrate on one ROCm GPU. The script places one decoder layer on the card at a time, keeps the PLE embedding table in host RAM and collects the draft activations on the same card. It computes the held-out reference logits with the original BF16 Transformers model on CPU in either mode. With a small GDN/QSA/PLE/MTP fixture, streaming and full residency on the same R9700 produced 13 byte-identical Gram files and identical expert energies over 128 tokens.

This example uses 8,192 trunk tokens and 8,160 adjacent teacher-forced pairs for MTP. A down projection gets its own Gram when it saw at least 2,048 routed rows. Other experts use their layer’s pooled Gram. Increase the corpus to give more experts their own Gram. The collector also writes the measured pre-down activation energy per expert and one held-out BF16 logit vector. To protect selected expert pairs, put their BF16 cast rules in a separate recipe and pass it ahead of the base recipe. Check the conversion log for missing-Gram or round-to-nearest fallbacks.

```sh
export CALIB="$(realpath "$RESULTS/bf16-grams")"
build/bin/rad-convert "$CHECKPOINT" --cpu --max-spec 3 \
    --kernels libr4d:libavx:libref --kv-cache-dtype i8 \
    --recipe data/recipes/qwen4-35b-a3b-iqr-v4-protected.recipe \
    --recipe data/recipes/qwen4-35b-a3b-iqr-v4.recipe \
    -o qwen4-35b-a3b-iqr-v4.rad
```

The [BF16 protection overlay](../data/recipes/qwen4-35b-a3b-iqr-v4-protected.recipe) used for the local export keeps ten routed experts from five layers in BF16. These five pairs accounted for 32.81–47.38% of the measured pre-down energy in their respective layers. Sixty-six expert down projections reached the 2,048-row threshold for individual Grams across the 40 trunk layers and one MTP layer. The remaining ones used pooled Grams.

The model has eight query heads per KV head and uses four-token QSA pages. The RDNA4 kernel catalogue provides this combination for BF16 and int8 KV caches. With `--max-ctx 4096 --max-tok 128 --max-spec 3 --plan-only`, both cache types resolve offline. The base recipe plans 22,149 logical weights, including 21,353 assigned a quantization rule, and estimates 39.14 GiB before expert protection. For GPU packing, replace `--cpu` with `--gpus 0` for one visible GPU or `--gpus 0,1` for two. This enables the trellis quantizer on those GPUs. Host-only quantizers still run on CPU. The 1,024 × 2,048 gate/up matrix of expert 0 in layer 0 was also checked with the Gram from 8,192 real calibration tokens. The CPU and R9700 produced identical bytes in all five planes. With OpenBLAS enabled at build time, one conversion including Hessian factorization took 7.24 seconds on CPU and 1.58 seconds on the R9700. The eight GQA8 kernel entries passed the device numerical checks for prefill, decode and both fused gate variants. See [MoE calibration](MOE-W4.md#calibration) for the Gram file format and per-expert down-projection fallback.

## Validated 35B export

The exported RAD2 file with the protection overlay contains 22,149 logical weights in 42,168,680,448 bytes (39.27 GiB). The PLE n-gram table accounts for 19.07 GiB and all routed expert projections, including MTP, account for 16.25 GiB. All 20,992 routed projections matched their expected plane layouts. The 333 vision tensors and the 20 protected expert projections matched the BF16 container byte for byte. The SHA-256 of the local export was `d8cf7e224461c9fca8ec0bb732eef5b2ecfcd43029670290712ce89ff39e57e0`.

Eight short passages in English, Chinese, code, arithmetic and JSON provided 217 next-token positions on identical input IDs. The Radiance comparisons used BF16 KV and disabled drafting. KL is measured from the reference distribution to the candidate.

| Reference | Candidate | Top-1 matches | Mean KL |
|---|---|---:|---:|
| Transformers BF16 on CPU | Radiance BF16 on CPU | 199/217 | 0.02402 |
| Transformers BF16 on CPU | Radiance IQR-V4 on R9700 | 193/217 | 0.03972 |
| Radiance BF16 on CPU | Radiance IQR-V4 on R9700 | 192/217 | 0.03887 |

These measurements cover short-text numerical agreement across the listed backends. In a separate TP1 generation check using int8 KV and three speculative tokens, the converted model completed `The capital of France is` starting with `Paris.` and accepted 6 of 18 proposed draft tokens over a 12-token reply. The same instance identified two 256 × 256 solid-color images as red and blue.

## Data-free IQ8R & DFlash2 drafter

For a calibration-free rotated-int8 export (54.19 GiB with vision and PLE table), use the [IQ8R recipe](../data/recipes/qwen4-35b-a3b-iq8r.recipe). RadixArk’s [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter can be bundled during conversion or merged into an existing `.rad` container with `--reuse`:

```sh
build/bin/rad-convert "$CHECKPOINT" --reuse qwen4-35b-a3b-iq8r.rad \
    --recipe data/recipes/qwen4-35b-a3b-iq8r.recipe \
    --draft-model /srv/models/hf/RadixArk/Qwen4-35B-A3B-Dflash2 \
    -o qwen4-35b-a3b-iq8r-df2.rad
```

A pre-built container is published at [StillDeadcode/qwen4-35b-a3b-iq8r-rtn](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn).

## Self-calibrated IQ5R & IQ6R with a BF16 PLE table

[IQ5R](../data/recipes/qwen4-35b-a3b-iq5r-df2.recipe) and [IQ6R](../data/recipes/qwen4-35b-a3b-iq6r-df2.recipe)
quantise the routed experts as 5- or 6-bit trellis codes (GPTQ with one Gram a down-projection expert).
They keep the PLE n-gram table, router and hyper-connections in BF16, and bundle the DFlash2 drafter.
The Grams were recorded on the BF16 model over its own replies to public prompts, and are published at
[gostar77/qwen4-35b-a3b-hessians](https://huggingface.co/gostar77/qwen4-35b-a3b-hessians). IQ6R also
keeps 38 high-energy experts in BF16. Built containers:
[gostar77/qwen4-35b-a3b-iq5r-df2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2) (63.31 GiB) and
[gostar77/qwen4-35b-a3b-iq6r-df2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq6r-df2) (67.19 GiB).

The measurements below are KL against the BF16 container on 223 held-out documents (651,762
positions, radiance 2.6.0). "Stable" positions are those the int8-KV control moves by less than 0.01.

| Candidate | Mean KL | Median KL | Top-1 | Stable-position mean KL |
|---|---:|---:|---:|---:|
| IQ6R | 0.1566 | 0.00403 | 91.15 % | 0.01386 |
| IQ5R | 0.1648 | 0.00470 | 90.75 % | 0.01495 |
| IQ8R (data-free) | 0.1689 | 0.00448 | 90.77 % | 0.01443 |
| BF16 weights, int8 KV | 0.1366 | 0.00309 | 91.95 % | 0.00146 |

Over long sequences the model amplifies any perturbation. BF16 weights with only the KV cache in int8
already reach a mean KL of 0.137, so compare quants by median, tail, top-1 or stable-position KL
rather than mean KL alone. Measured per band of four layers, expert sensitivity differs by less than
4×, so uniform widths beat whole-bit mixed allocations at the same size.

## Calibrated community builds

GPTQ-calibrated containers built with this pipeline, with the MTP block and vision encoder kept:

- [davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4)
- [davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4)
- [davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R)

On one R9700 at tp 1, the IQ4R-V4 build decoded fastest with MTP depth 2. Mean decode over a BetterBench quick run, in tokens per second:

| `num-speculative-tokens` | 0 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Decode (tok/s) | 138 | 215 | 204 | 192 | 173 |

Set `num-speculative-tokens: 2` for this model rather than leaving it at `auto`.
