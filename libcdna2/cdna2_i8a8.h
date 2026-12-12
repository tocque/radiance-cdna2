/* Row-major INT8 codes, FP32 activation scales and one BF16 scale per weight
 * row and group. Included in cdna_gemm_q.hip after parsing the weight layout. */
#ifndef CDNA2_I8A8_H
#define CDNA2_I8A8_H

/* A wave covers 16 rows by 16 columns. The two operands use the same K permutation:
 * in each 64-byte strip the four lane groups load consecutive 16-byte fragments,
 * then each MFMA consumes one word per lane. Group sums are exact in int32, even at
 * 256 * 128^2. Apply scales only after each group, in the tiled kernel's order. */
template <int Group, int Prefetch>
__global__ __launch_bounds__(64)
void cdna2_i8a8_wave_kernel(const int8_t* __restrict__ a, const float* __restrict__ sa,
                            const int8_t* __restrict__ b, const uint16_t* __restrict__ sb,
                            uint16_t* __restrict__ y, int m, int n, int k, long long lda,
                            long long ldas, long long ldbs, long long ldy)
{
    constexpr int strips = Group / 64;
    const int r = threadIdx.x & 15, g = threadIdx.x >> 4;
    const int col = (int)blockIdx.x * 16 + r, m0 = (int)blockIdx.y * 16;
    const int row = m0 + r < m ? m0 + r : 0, wrow = col < n ? col : 0;
    const int8_t* ar = a + row * lda + 16 * g;
    const int8_t* br = b + (long long)wrow * k + 16 * g;
    v4float acc{};
    for (int base = 0; base < k / Group; base += Prefetch) {
        v4int av[Prefetch][strips], bv[Prefetch][strips];
        float xs[Prefetch][4];
        uint16_t ws[Prefetch];
#pragma unroll
        for (int u = 0; u < Prefetch; ++u) {
            const int i = base + u;
            ws[u] = sb[wrow * ldbs + i];
#pragma unroll
            for (int s = 0; s < strips; ++s) {
                av[u][s] = *(const v4int*)(ar + i * Group + 64 * s);
                bv[u][s] = *(const v4int*)(br + i * Group + 64 * s);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int out = m0 + 4 * g + j;
                xs[u][j] = sa[(out < m ? out : 0) * ldas + i];
            }
        }
#pragma unroll
        for (int u = 0; u < Prefetch; ++u) {
            v4int sum{};
#pragma unroll
            for (int s = 0; s < strips; ++s)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    sum = mfma_i8(av[u][s][j], bv[u][s][j], sum);
            const float scale = bf16_to_f32(ws[u]);
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += (float)sum[j] * (xs[u][j] * scale);
        }
    }
    if (col < n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int out = m0 + 4 * g + j;
            if (out < m) y[out * ldy + col] = f32_to_bf16(acc[j]);
        }
    }
}

static bool cdna2_i8a8_wave(const GemmOps& g, const WScaleZero& ws, long long ldas, hipStream_t s)
{
    static const int lo = cdna2_row_limit("RADIANCE_CDNA2_I8A8_MIN_ROWS", 5, 16 * 65535);
    static const int hi = cdna2_row_limit("RADIANCE_CDNA2_I8A8_MAX_ROWS", -1, 16 * 65535);
    // Above 64 rows the baseline uses 128x128 workgroups. Small output grids
    // still leave most CUs idle. Bound the number of 16x16 waves there, unless
    // the caller explicitly selects a row range (MAX_ROWS=0 disables it).
    if (g.M < lo || (hi >= 0 ? g.M > hi : g.M > 512)) return false;
    const dim3 grid((unsigned)((g.N + 15) / 16), (unsigned)((g.M + 15) / 16));
    if (hi < 0 && g.M > 64 && (long long)grid.x * grid.y > 1280) return false;
    if (ws.joined_base || ws.sdt || ws.s_row_shift ||
        !cdna_aligned(ws.scale, 2) || g.lda % 16 || !cdna_aligned(cdna_p(g.a), 16) ||
        !cdna_aligned(cdna_p(g.b), 16)) return false;

#define CDNA2_I8_WAVE(G, P)                                                                       \
    CDNA_KLAUNCH(CDNA_KNAME((cdna2_i8a8_wave_kernel<G, P>)), grid, dim3(64), s,                   \
                 (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),                      \
                 (const int8_t*)cdna_p(g.b), (const uint16_t*)ws.scale, (uint16_t*)cdna_p(g.y),   \
                 (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, ws.s_row_bytes / 2, g.ldc)
    if (g.group == 256) CDNA2_I8_WAVE(256, 1);
    else if (g.K % 256 == 0) CDNA2_I8_WAVE(128, 2);
    else CDNA2_I8_WAVE(128, 1);
#undef CDNA2_I8_WAVE
    return true;
}

#endif
