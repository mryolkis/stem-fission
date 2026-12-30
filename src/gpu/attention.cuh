// Each CTA handles 64 axial/audio or 128 spectral queries. K/V tiles
// are shared across warps. The key tile and the ordered sum of its 32-key
// subtiles follow the CUTLASS memory-efficient attention used by PyTorch.
__device__ __forceinline__ void mma(float *c, const uint32_t *a, const uint32_t *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t smem(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
template <int P> __device__ __forceinline__ int offset(int row, int col) {
    // Place the eight 16-byte stripes read by ldmatrix in distinct banks.
    // With pitch 32, adjacent rows already select different half-banks.
    int stripe = P == 80 ? (row & 4) * 2 : ((P == 32 ? row / 2 : row) * 8) & (P - 1);
    return row * P + (col ^ stripe);
}
// Pack a 64-key tile as four runs of 16 coefficients in MMA lane
// order. Missing keys get a -infinity bias, hence zero probability.
KERNEL pack_attention_bias(const B *src, B2 *dest, int keys, int pairs) {
    INDEX;
    if (i >= pairs)
        return;
    int pitch = ((keys + 63) / 64) * 32;
    int k = i % pitch;
    int col = 2 * ((k / 32) * 32 + (k % 8) * 4 + (k / 8) % 4);
    int base = i / pitch * keys + col;
    B pad = __ushort_as_bfloat16(0xff80);
    dest[i] = __halves2bfloat162(col < keys ? src[base] : pad, col + 1 < keys ? src[base + 1] : pad);
}

template <int D, bool SPECTRAL, bool Split, bool Values = false>
__device__ __forceinline__ void stage(B *shared, const B *src, int begin, int len, int step) {
    constexpr int K = D == 80 ? 128 : 64;
    constexpr int P = (D + 15) / 16 * 16;
    constexpr int threads = SPECTRAL ? 256 : 128;
    static_assert(K * P % (8 * threads) == 0);
#pragma unroll
    for (int j = 0; j < K * P / 8; j += threads) {
        int i = j + threadIdx.x;
        int row = i / (P / 8), col = (i % (P / 8)) * 8;
        int valid = (row + begin < len && col < D) ? 16 : 0;
        int idx = (row + begin) * step + col;
        int dest = offset<P>(row, col);
        if constexpr (!Values)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem(shared + dest)),
                         "l"(src + idx), "r"(valid));
        if constexpr (Values || !Split)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem(shared + K * P + dest)),
                         "l"(src + idx + (SPECTRAL ? D : len * D)), "r"(valid));
    }
    asm volatile("cp.async.commit_group;");
}

template <int D, bool SPECTRAL, bool GATED, bool BIAS>
__device__ __forceinline__ void attention(const B *q, const B *kv, const B *bias, const B *gate,
                                          const B *gain, B *out, int nq, int nk, int heads, int time_stride,
                                          int have_gain) {
    constexpr int K = D == 80 ? 128 : 64;
    constexpr int P = (D + 15) / 16 * 16;
    // The 128-key audio tile occupies 40 KiB. Share a single buffer
    // between steps here and for biased band attention, where keeping
    // more blocks resident helps hide the extra bias loads.
    constexpr bool split = D == 80 || (GATED && BIAS);
    __shared__ __align__(16) B tiles[split ? 1 : 2][2 * K * P];
    const int lane = threadIdx.x % 32, group = lane / 4, pair = (lane % 4) * 2;
    constexpr int Q = SPECTRAL ? 128 : 64;
    const int blocks = (nq + Q - 1) / Q, bh = blockIdx.x / blocks, h = bh % heads, batch = bh / heads;
    const int r0 = (blockIdx.x % blocks) * Q + (threadIdx.x / 32) * 16 + group;
    // The final time axis can request just a slice of the queries.
    // Its Q, K and V planes still have the full key length.
    q += SPECTRAL ? h * nq * D : bh * 3 * nk * D;
    kv += SPECTRAL ? (batch * nk * heads + h) * 2 * D : (bh * 3 + 1) * nk * D;
    const int step = SPECTRAL ? heads * 2 * D : D;
    stage<D, SPECTRAL, split>(tiles[0], kv, 0, nk, step);
    uint32_t a[P / 16][4];
#pragma unroll
    for (int k = 0; k < P / 16; k++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = r0 + (i % 2) * 8, c = k * 16 + (i / 2) * 8 + pair;
            a[k][i] = (r < nq && c < D) ? *reinterpret_cast<const uint32_t *>(q + r * D + c) : 0;
        }
    }
    float acc[P / 8][4] = {}, maximum[2] = {-__int_as_float(0x7f800000), -__int_as_float(0x7f800000)},
                  sum[2] = {};
#pragma unroll 1
    for (int base = 0; base < nk; base += K) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        // While MMA consumes one tile, asynchronously fill the other.
        int buffer = split ? 0 : (base / K) & 1;
        const B *tile = tiles[buffer];
        // With one buffer, load V during QK, then the next K during PV.
        if constexpr (split)
            stage<D, SPECTRAL, split, true>(tiles[0], kv, base, nk, step);
        else if (base + K < nk)
            stage<D, SPECTRAL, split>(tiles[1 - buffer], kv, base + K, nk, step);
        // Whole query warps in a partial tile can skip the math. All
        // warps still take part in the next asynchronous load and barrier.
        if ((SPECTRAL || (GATED && !BIAS)) && r0 - group >= nq)
            continue;
        float s[K / 8][4] = {};
#pragma unroll
        for (int k = 0; k < P / 16; k++) {
#pragma unroll
            for (int j = 0; j < K / 8; j += 2) {
                uint32_t b[4];
                int idx = offset<P>(8 * j + lane % 8 + lane / 16 * 8, k * 16 + ((lane / 8) % 2) * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                             : "r"(smem(tile + idx)));
                if (D == 24 && k == 1) {
                    // The last eight channels fill exactly one k8 MMA.
#pragma unroll
                    for (int l = 0; l < 2; l++) {
                        auto &c = s[j + l];
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                                     "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                     : "r"(a[k][0]), "r"(a[k][1]), "r"(b[2 * l]));
                    }
                } else {
                    mma(s[j], a[k], b);
                    mma(s[j + 1], a[k], b + 2);
                }
            }
        }
        if constexpr (split) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            if (base + K < nk)
                stage<D, SPECTRAL, split>(tiles[0], kv, base + K, nk, step);
        }
        // Only the last tile can contain missing keys. Give them
        // zero probability before applying the positive log2 scale.
        if (!BIAS && base + K > nk) {
#pragma unroll
            for (int j = 0; j < K / 8; j++) {
#pragma unroll
                for (int l = 0; l < 2; l++) {
                    if (base + j * 8 + pair + l >= nk) {
                        s[j][l] = -__int_as_float(0x7f800000);
                        s[j][l + 2] = -__int_as_float(0x7f800000);
                    }
                }
            }
        }
        // Each group of four adjacent lanes shares two query rows.
#pragma unroll
        for (int row = 0; row < 2; row++) {
            union BiasTile {
                uint4 v[2];
                B b[16];
            };
            [[maybe_unused]] BiasTile add;
            if constexpr (BIAS) {
                // Inactive queries in a partially occupied warp don't
                // store their results. Keep their reads in the last row.
                int r = h * nq + min(r0 + row * 8, nq - 1);
                int pos = r * ((nk + 63) & ~63) + base + (lane % 4) * 16;
                add.v[0] = *reinterpret_cast<const uint4 *>(bias + pos);
                add.v[1] = *reinterpret_cast<const uint4 *>(bias + pos + 8);
            }
            float m = maximum[row];
#pragma unroll
            for (int j = 0; j < K / 8; j++) {
#pragma unroll
                for (int l = 0; l < 2; l++) {
                    float z = __fmul_rn(s[j][2 * row + l], float(1.0 / sqrt(double(D))));
                    if constexpr (BIAS)
                        z += f(add.b[j * 2 + l]);
                    z *= 1.44269504088896f;
                    s[j][2 * row + l] = z;
                    m = fmaxf(m, z);
                }
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
            float scale = exp2f(maximum[row] - m);
            maximum[row] = m;
            float total = __fmul_rn(sum[row], scale);
#pragma unroll
            for (int tile32 = 0; tile32 < K / 32; tile32++) {
                float t = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
#pragma unroll
                    for (int l = 0; l < 2; l++) {
                        float &x = s[4 * tile32 + j][row * 2 + l];
                        x = exp2f(x - m);
                        t += x;
                    }
                }
                t += __shfl_xor_sync(0xffffffff, t, 1);
                t += __shfl_xor_sync(0xffffffff, t, 2);
                total += t;
            }
            sum[row] = total;
#pragma unroll
            for (int k = 0; k < P / 8; k++) {
                acc[k][row * 2] *= scale;
                acc[k][row * 2 + 1] *= scale;
            }
        }
#pragma unroll
        for (int j = 0; j < K / 16; j++) {
            uint32_t prob[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float *z = &s[2 * j + i / 2][(i % 2) * 2];
                prob[i] = pack(z[0], z[1]);
            }
#pragma unroll
            for (int k = 0; k < P / 8; k += 2) {
                uint32_t b[4];
                int idx = offset<P>(j * 16 + lane % 16, k * 8 + lane / 16 * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                             : "r"(smem(tile + K * P + idx)));
                mma(acc[k], prob, b);
                if (k + 1 < D / 8)
                    mma(acc[k + 1], prob, b + 2);
            }
        }
    }
    // The last tile never launches another prefetch. Reuse the idle
    // buffer to transpose each warp's 16 rows into 16-byte vectors.
    // With one buffer the final QK barrier already released the K half.
    int scratch = split ? 0 : 1 - ((nk - 1) / K & 1);
    B *packed = tiles[scratch] + (threadIdx.x / 32) * 16 * P;
#pragma unroll
    for (int row = 0; row < 2; row++) {
        float inv = 1.f / sum[row];
#pragma unroll
        for (int k = 0; k < D / 8; k++) {
            int idx = offset<P>(group + 8 * row, k * 8 + pair);
            *reinterpret_cast<uint32_t *>(packed + idx) =
                pack(acc[k][row * 2] * inv, acc[k][row * 2 + 1] * inv);
        }
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 16 * (D / 8); j += 32) {
        int i = j + lane;
        if (i >= 16 * (D / 8))
            break;
        int row = i / (D / 8), col = i % (D / 8) * 8;
        int r = r0 - group + row;
        if (r >= nq)
            break;
        int token = time_stride ? r * time_stride + batch : batch * nq + r;
        union Vec {
            uint4 v;
            B2 b[4];
        } value;
        value.v = *reinterpret_cast<const uint4 *>(packed + offset<P>(row, col));
        if constexpr (GATED) {
            B2 g = __bfloat162bfloat162(gate[token * heads + h]);
            if (have_gain) {
                B2 scale = __bfloat162bfloat162(gain[h]);
                Vec v;
                v.v = *reinterpret_cast<const uint4 *>(q + (2 * nk + r) * D + col);
#pragma unroll
                for (int j = 0; j < 4; j++)
                    value.b[j] = __hadd2(value.b[j], __hmul2(scale, v.b[j]));
            }
#pragma unroll
            for (int j = 0; j < 4; j++)
                value.b[j] = __hmul2(value.b[j], g);
        }
        *reinterpret_cast<uint4 *>(out + (token * heads + h) * D + col) = value.v;
    }
}

#define ATTENTION(NAME, D, S, G, A)                                                                          \
    extern "C" __global__ __launch_bounds__(S ? 256 : 128) void NAME(                                        \
        const B *q, const B *kv, const B *bias, const B *gate, const B *gain, B *out, int nq, int nk,        \
        int heads, int stride, int have_gain) {                                                              \
        attention<D, S, G, A>(q, kv, bias, gate, gain, out, nq, nk, heads, stride, have_gain);               \
    }
ATTENTION(audio64, 64, false, false, false)
ATTENTION(audio80, 80, false, false, false)
ATTENTION(axis64, 64, false, true, false)
ATTENTION(axis_bias64, 64, false, true, true)
ATTENTION(spectral24, 24, true, false, true)
ATTENTION(spectral32, 32, true, false, true)
