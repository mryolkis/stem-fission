// A time group spans 64 adjacent bands of every frame. Its rows
// remain in frame-major order in the input, gate, and attention output.
template <int D, bool Time> __device__ __forceinline__ int input_row(int row) {
    if constexpr (Time)
        return row / 64 * (D == 512 ? 256 : 128) + row % 64;
    return row;
}
// 128 tokens x 64 output channels. Each warp computes a 32 x 64 tile.
// Reuse the two buffers for the output shuffle after the last MMA.
// The gated layers take 32 value columns and their 32 matching gates.
// The last CTA for each group of 128 tokens computes only the six or
// eight head gates. It reuses the same input tile from L2 as Q, K and V.
template <int D, bool Time>
__device__ __forceinline__ void q_gate(const B *x, const B *w, const B *bias, B *out, int remaining) {
    constexpr int heads = D / 64;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, pair = lane % 4 * 2;
    float g[2][4] = {};

#pragma unroll 1
    for (int k = 0; k < D; k += 16) {
        uint32_t b[2] = {}, a[4];
        if (lane / 4 < heads) {
            auto wp = w + (lane / 4) * D + k + pair;
            b[0] = *reinterpret_cast<const uint32_t *>(wp);
            b[1] = *reinterpret_cast<const uint32_t *>(wp + 8);
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
#pragma unroll
            for (int l = 0; l < 4; l++) {
                int r = warp * 32 + lane / 4 + j * 16 + (l & 1) * 8;
                a[l] = r < remaining ? *reinterpret_cast<const uint32_t *>(x + input_row<D, Time>(r) * D + k +
                                                                           pair + l / 2 * 8)
                                     : 0;
            }
            mma(g[j], a, b);
        }
    }
    if (pair >= heads)
        return;
    auto b = __bfloat1622float2(*reinterpret_cast<const B2 *>(bias + pair));
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = warp * 32 + (lane / 4) + i * 8;
        if (r >= remaining)
            return;
        float *a = g[i / 2] + i % 2 * 2;
        *reinterpret_cast<uint32_t *>(out + input_row<D, Time>(r) * heads + pair) =
            pack(sigmoid(f(B(a[0] + b.x))), sigmoid(f(B(a[1] + b.y))));
    }
}

enum class Post { Rotary, Gelu, Spectral, Conv, Residual, EncoderQkv, EncoderFf };

template <int D, int Gate, bool Time>
__device__ __forceinline__ void load_tile(B *tile, const B *x, const B *w, int k, int remaining) {
#pragma unroll
    for (int j = 0; j < 6; j++) {
        int r = threadIdx.x / 4 + 32 * j, c = (threadIdx.x % 4) * 8;
        int wc = r - 128 + (Gate && j == 5 ? Gate - 32 : 0);
        const B *s = j < 4 ? x + input_row<D, Time>(r) * D : w + wc * D;
        int valid = (j >= 4 || r < remaining) ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem(tile + offset<32>(r, c))),
                     "l"(s + k + c), "r"(valid));
    }
    asm volatile("cp.async.commit_group;");
}

template <int D, Post P, bool Time = false>
__device__ __forceinline__ void project(const B *x, const B *weight, const B *bias, B *out, int rows,
                                        const B *__restrict__ gelu = nullptr, const float2 *table = nullptr,
                                        int n = 0, const B *gate_weight = nullptr, B *head_gate = nullptr) {
    constexpr int gate = P == Post::EncoderFf ? 4 * D : P == Post::Spectral ? 2 * D : P == Post::Conv ? D : 0;
    constexpr int width = gate ? 32 : 64;
    constexpr bool rotate = P == Post::Rotary || P == Post::EncoderQkv;
    constexpr int columns = gate ? gate : P == Post::Residual ? D / 2 : (rotate ? 3 : 4) * D;
    constexpr int blocks = columns / width + (P == Post::Rotary);
    __shared__ __align__(16) B tiles[2][192 * 32];
    int row = blockIdx.x / blocks * 128, col = blockIdx.x % blocks;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x += input_row<D, Time>(row) * D;
    if constexpr (P == Post::Rotary) {
        if (col == blocks - 1) {
            q_gate<D, Time>(x, gate_weight, bias, head_gate + input_row<D, Time>(row) * (D / 64), rows - row);
            return;
        }
    }
    weight += col * width * D;
    load_tile<D, gate, Time>(tiles[0], x, weight, 0, rows - row);
    float acc[2][8][4] = {};
#pragma unroll 1
    for (int k = 0; k < D; k += 32) {
        int p = (k / 32) & 1;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (k + 32 < D)
            load_tile<D, gate, Time>(tiles[1 - p], x, weight, k + 32, rows - row);
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            uint32_t a[2][4];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int idx = offset<32>(warp * 32 + i * 16 + lane % 16, t + lane / 16 * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                             : "r"(smem(tiles[p] + idx)));
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                uint32_t b[2];
                int idx = offset<32>(128 + 8 * j + lane % 8, t + ((lane / 8) % 2) * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b[0]), "=r"(b[1])
                             : "r"(smem(tiles[p] + idx)));
                mma(acc[0][j], a[0], b);
                mma(acc[1][j], a[1], b);
            }
        }
    }

    [[maybe_unused]] B2 biases[8];
    if constexpr (P != Post::Rotary) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c = j * 8 + (gate && j >= 4 ? gate - 32 : 0);
            biases[j] = *reinterpret_cast<const B2 *>(bias + col * width + c + lane % 4 * 2);
        }
    }
    __syncthreads();
    B *packed = &tiles[0][0];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = warp * 32 + i * 8 + lane / 4;
#pragma unroll
        for (int j = 0; j < width / 8; j++) {
            const float *v = acc[i / 2][j] + i % 2 * 2;
            B2 pair;
            if constexpr (P == Post::Rotary) {
                pair = __floats2bfloat162_rn(v[0], v[1]);
            } else {
                float2 b = __bfloat1622float2(biases[j]);
                B a = B(v[0] + b.x), z = B(v[1] + b.y);
                // Bias rounds in the projection. The activation and the
                // product have separate BF16 rounding points in SwiGLU.
                if constexpr (P == Post::Gelu) {
                    a = gelu[__bfloat16_as_ushort(a)];
                    z = gelu[__bfloat16_as_ushort(z)];
                } else if constexpr (gate) {
                    const float *u = acc[i / 2][j + 4] + i % 2 * 2;
                    float2 g = __bfloat1622float2(biases[j + 4]);
                    float gx = f(B(u[0] + g.x)), gy = f(B(u[1] + g.y));
                    if constexpr (P == Post::EncoderFf) {
                        // The encoder puts the SiLU half first, the separator second.
                        a = gx * f(B(silu(f(a))));
                        z = gy * f(B(silu(f(z))));
                    } else if constexpr (P == Post::Spectral) {
                        a = f(a) * f(B(silu(gx)));
                        z = f(z) * f(B(silu(gy)));
                    } else {
                        a = f(a) * sigmoid(gx);
                        z = f(z) * sigmoid(gy);
                    }
                }
                pair = __halves2bfloat162(a, z);
            }
            *reinterpret_cast<B2 *>(packed + offset<width>(r, j * 8 + lane % 4 * 2)) = pair;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < width / 8; j++) {
        int r = j * (1024 / width) + threadIdx.x / (width / 8), token = row + r;
        int c = threadIdx.x % (width / 8) * 8;
        if (token >= rows)
            break;
        union {
            uint4 v;
            B2 b[4];
        } data;
        data.v = *reinterpret_cast<const uint4 *>(packed + offset<width>(r, c));
        if constexpr (rotate) {
            // Encoder heads can span more than one 64-column tile.
            constexpr int hd = P == Post::EncoderQkv ? D / 16 : 64;
            constexpr int heads = D / hd;
            int channel = col * 64 + c;
            int h = channel / hd % heads, kind = channel / D, local = channel % hd;
            int seq = Time ? token % 64 : token / n;
            int pos = Time ? token / 64 : token % n;
            if (kind < 2) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    float2 t = table[pos * (hd / 2) + local / 2 + i], v = __bfloat1622float2(data.b[i]);
                    data.b[i] = __floats2bfloat162_rn(t.x * v.x - t.y * v.y, t.y * v.x + t.x * v.y);
                }
            }
            *reinterpret_cast<uint4 *>(out + (((seq * heads + h) * 3 + kind) * n + pos) * hd + local) =
                data.v;
        } else {
            auto dst = reinterpret_cast<uint4 *>(out + token * columns + col * width + c);
            if constexpr (P == Post::Residual) {
                decltype(data) x0;
                x0.v = *dst;
#pragma unroll
                for (int i = 0; i < 4; i++)
                    data.b[i] = __hadd2(data.b[i], x0.b[i]);
            }
            *dst = data.v;
        }
    }
}

#define QKV(Name, D, Time)                                                                                   \
    KERNEL Name(const B *x, const B *w, const float2 *table, B *out, int n, int rows, const B *gw,           \
                const B *gb, B *g) {                                                                         \
        project<D, Post::Rotary, Time>(x, w, gb, out, rows, nullptr, table, n, gw, g);                       \
    }
QKV(qkv384, 384, false)
QKV(qkv512, 512, false)
QKV(time_qkv384, 384, true)
QKV(time_qkv512, 512, true)
#undef QKV

KERNEL encoder_qkv1024(const B *x, const B *w, const B *b, B *out, int rows, const float2 *table) {
    project<1024, Post::EncoderQkv>(x, w, b, out, rows, nullptr, table, rows);
}
KERNEL encoder_qkv1280(const B *x, const B *w, const B *b, B *out, int rows, const float2 *table) {
    project<1280, Post::EncoderQkv>(x, w, b, out, rows, nullptr, table, rows);
}
KERNEL encoder_ff1024(const B *x, const B *w, const B *b, B *out, int rows, const B *) {
    project<1024, Post::EncoderFf>(x, w, b, out, rows);
}
KERNEL encoder_ff1280(const B *x, const B *w, const B *b, B *out, int rows, const B *) {
    project<1280, Post::EncoderFf>(x, w, b, out, rows);
}

KERNEL ff384(const B *x, const B *w, const B *b, B *out, int rows, const B *gelu) {
    project<384, Post::Gelu>(x, w, b, out, rows, gelu);
}
KERNEL ff512(const B *x, const B *w, const B *b, B *out, int rows, const B *gelu) {
    project<512, Post::Gelu>(x, w, b, out, rows, gelu);
}
KERNEL spectral128(const B *x, const B *w, const B *b, B *out, int rows, const B *) {
    project<128, Post::Spectral>(x, w, b, out, rows);
}
KERNEL spectral192(const B *x, const B *w, const B *b, B *out, int rows, const B *) {
    project<192, Post::Spectral>(x, w, b, out, rows);
}
KERNEL spectral_out128(const B *x, const B *w, const B *b, B *out, int rows) {
    project<256, Post::Residual>(x, w, b, out, rows);
}
KERNEL spectral_out192(const B *x, const B *w, const B *b, B *out, int rows) {
    project<384, Post::Residual>(x, w, b, out, rows);
}
KERNEL conv384(const B *x, const B *w, const B *b, B *out, int rows, const B *) {
    project<384, Post::Conv>(x, w, b, out, rows);
}

// A warp computes 64 tokens x 32 channels. The block finishes complete
// rows and reads them across channels for RMSNorm. Spectral attention
// (D=128/192) starts a new residual and can end in a partial tile.
// The larger axis projections add to the existing residual.
template <int D, bool Decoder>
__device__ __forceinline__ void load_output(B *tile, const B *x, const B *w, int k, int start,
                                            int remaining) {
#pragma unroll
    for (int j = 0; j < (D + 64) * 4; j += D) {
        int i = threadIdx.x + j;
        if (i >= (D + 64) * 4)
            break;
        int row = i / 4, col = (i % 4) * 8;
        const B *ptr;
        int valid;
        if constexpr (Decoder) {
            // The cuDNN decoder sweeps the 3x3 neighbourhood for
            // each group of 64 (Small) or 32 (Large) input channels.
            constexpr int C = D == 192 ? 512 : 384, W = D == 192 ? 256 : 128, group = D == 192 ? 32 : 64;
            int pos = k / group % 9, channel = k / (9 * group) * group + k % group;
            int t = start / W + pos / 3 - 1, bin = start % W + row + pos % 3 - 1;
            ptr = row < 64 ? x + (t * W + bin) * C + channel : w + (row - 64) * C * 9 + k;
            valid = row >= 64 || (unsigned(t) < 801 && unsigned(bin) < W) ? 16 : 0;
        } else {
            ptr = (row < 64 ? x + row * D : w + (row - 64) * D) + k;
            valid = D > 192 || row >= 64 || row < remaining ? 16 : 0;
        }
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem(tile + offset<32>(row, col))),
                     "l"(ptr + col), "r"(valid));
    }
    asm volatile("cp.async.commit_group;");
}

// Each block owns entire rows. Ordinary projections finish reading
// the input before normalizing in place. The decoder reads a wider
// neighbourhood and writes to a separate buffer.
template <int D, bool Bias, bool Decoder = false>
__device__ __forceinline__ void output_norm(const B *x, const B *w, const B *bias, B *residual, const B *norm,
                                            B *out, int rows = 0) {
    constexpr int tile = (64 + D) * 32, warps = D / 32, groups = (D + 127) / 128;
    extern __shared__ __align__(16) B mem[];
    int row = blockIdx.x * 64, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    constexpr int K = Decoder ? 9 * (D == 192 ? 512 : 384) : D;
    if constexpr (!Decoder)
        x += row * D;
    out += row * D;
    residual += row * D;
    load_output<D, Decoder>(mem, x, w, 0, row, rows - row);
    float acc[4][4][4] = {};
#pragma unroll(Decoder ? (D == 192 ? 3 : 1) : 2)
    for (int k = 0; k < K; k += 32) {
        int p = (k / 32) & 1;
        B *cur = mem + p * tile;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (k + 32 < K)
            load_output<D, Decoder>(mem + (1 - p) * tile, x, w, k + 32, row, rows - row);
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            uint32_t a[4][4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int idx = offset<32>(i * 16 + lane % 16, t + lane / 16 * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                             : "r"(smem(cur + idx)));
            }
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                int idx =
                    offset<32>(64 + warp * 32 + j * 8 + lane % 8 + lane / 16 * 8, t + ((lane / 8) % 2) * 8);
                uint32_t b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                             : "r"(smem(cur + idx)));
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    mma(acc[i][j], a[i], b);
                    mma(acc[i][j + 1], a[i], b + 2);
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int c = warp * 32 + j * 8 + lane % 4 * 2;
        [[maybe_unused]] float2 b;
        if constexpr (Bias)
            b = __bfloat1622float2(*reinterpret_cast<const B2 *>(bias + c));
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int r = i * 8 + lane / 4;
            const float *v = acc[i / 2][j] + i % 2 * 2;
            uint32_t pair;
            if constexpr (Bias)
                pair = pack(v[0] + b.x, v[1] + b.y);
            else
                pair = pack(v[0], v[1]);
            *reinterpret_cast<uint32_t *>(mem + r * D + (c ^ ((r % 8) * 8))) = pair;
        }
    }
    __syncthreads();
    // One warp handles the whole row. Match the four-element groups,
    // warp shuffles and even/odd final sum used by RMSNorm.
    union Four {
        uint2 v;
        B b[4];
        B2 h[2];
    };
    Four scale[groups];
#pragma unroll
    for (int a = 0; a < groups; a++)
        if (a * 128 + lane * 4 < D)
            scale[a].v = *reinterpret_cast<const uint2 *>(norm + a * 128 + lane * 4);
#pragma unroll
    for (int i = 0; i < (64 + warps - 1) / warps; i++) {
        int r = warp + i * warps;
        if (r >= 64 || (!Decoder && D <= 192 && row + r >= rows))
            break;
        Four u[groups];
        float sums[groups];
#pragma unroll
        for (int a = 0; a < groups; a++) {
            int c = a * 128 + lane * 4;
            u[a].v = make_uint2(0, 0);
            if (c < D) {
                u[a].v = *reinterpret_cast<const uint2 *>(mem + r * D + (c ^ ((r % 8) * 8)));
                if constexpr (Decoder || D > 192) {
                    Four x0;
                    x0.v = *reinterpret_cast<const uint2 *>(Decoder ? bias + c : residual + r * D + c);
                    u[a].h[0] = __hadd2(x0.h[0], u[a].h[0]);
                    u[a].h[1] = __hadd2(x0.h[1], u[a].h[1]);
                }
                if constexpr (!Decoder)
                    *reinterpret_cast<uint2 *>(residual + r * D + c) = u[a].v;
            }
            float s = 0;
#pragma unroll
            for (int j = 0; j < 4; j++)
                s += f(u[a].b[j]) * f(u[a].b[j]);
            sums[a] = warp_sum(s);
        }
        float even = sums[0], odd = 0;
        if constexpr (groups >= 2)
            odd = sums[1];
        if constexpr (groups >= 3)
            even += sums[2];
        if constexpr (groups == 4)
            odd += sums[3];
        float ss = even + odd;
        float inv = rsqrtf(ss / D + (D <= 192 ? 1e-6f : 1e-24f));
#pragma unroll
        for (int a = 0; a < groups; a++) {
            int c = a * 128 + lane * 4;
            if (c >= D)
                continue;
#pragma unroll
            for (int j = 0; j < 4; j++)
                u[a].b[j] = f(u[a].b[j]) * inv * f(scale[a].b[j]);
            *reinterpret_cast<uint2 *>(out + r * D + c) = u[a].v;
        }
    }
}
#define OUT_NORM(Name, D, Bias)                                                                              \
    extern "C" __global__ __launch_bounds__(D, 1) void Name(B *x, const B *w, const B *bias, B *residual,    \
                                                            const B *norm) {                                 \
        output_norm<D, Bias>(x, w, bias, residual, norm, x);                                                 \
    }
OUT_NORM(att_out384, 384, false)
OUT_NORM(att_out512, 512, false)
OUT_NORM(conv_out384, 384, true)
#undef OUT_NORM

KERNEL spectral_norm128(B *x, const B *w, B *residual, const B *norm, int rows) {
    output_norm<128, false>(x, w, nullptr, residual, norm, x, rows);
}
KERNEL spectral_norm192(B *x, const B *w, B *residual, const B *norm, int rows) {
    output_norm<192, false>(x, w, nullptr, residual, norm, x, rows);
}

KERNEL decoder128(const B *x, const B *w, const B *bias, const B *norm, B *out) {
    output_norm<128, false, true>(x, w, bias, out, norm, out);
}
KERNEL decoder192(const B *x, const B *w, const B *bias, const B *norm, B *out) {
    output_norm<192, false, true>(x, w, bias, out, norm, out);
}
