// A time group spans 64 adjacent bands of every frame. Its rows
// remain in frame-major order in the input, gate, and attention output.
template <int D, bool Time> __device__ __forceinline__ int input_row(int row) {
    if constexpr (Time)
        return row / 64 * (D == 512 ? 256 : 128) + row % 64;
    return row;
}
// Four 32 x 64 warp tiles. Stack them along rows for the separator.
// In the encoder, arrange them 2 x 2 to fit 1600 tokens exactly.
// Reuse the two buffers for the output shuffle after the last MMA.
// The gated layers take 32 value columns and their 32 matching gates.
// The last CTA for each group of 128 tokens computes only the six or
// eight head gates. It reuses the same input tile from L2 as Q, K and V.
template <int D, bool Time>
__device__ __forceinline__ void q_gate(const B *x, const B *w, const B *bias, B *out, int remaining) {
    constexpr int heads = D / 64;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, pair = lane % 4 * 2;
    float g[2][4] = {};

#pragma unroll 4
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

// The 3x3 spectrogram convolutions traverse the nine spatial positions
// within each group of input channels. Match the groups used by cuDNN
// on the original 801-frame tensor even for short, compacted inputs.
template <int C>
__device__ __forceinline__ const B *patch(const B *x, const B *w, int k, int start, int row, int frames,
                                         int &valid) {
    constexpr int width = C == 128 || C == 384 ? 128 : 256;
    constexpr int group = C == 128 || C == 512 ? 32 : 64;
    int pos = k / group % 9, channel = k / (9 * group) * group + k % group;
    int t = start / width + pos / 3 - 1, bin = start % width + row + pos % 3 - 1;
    valid = row >= 64 || (unsigned(t) < frames && unsigned(bin) < width) ? 16 : 0;
    return row < 64 ? x + (t * width + bin) * C + channel : w + (row - 64) * C * 9 + k;
}

enum class Post { Rotary, Gelu, Spectral, Conv, Residual, EncoderQkv, EncoderFf, Bands };

template <int D, int Gate, bool Time, bool Bands>
__device__ __forceinline__ void load_tile(B *tile, const B *x, const B *w, int k, int start, int rows) {
#pragma unroll
    for (int j = 0; j < 6; j++) {
        int r = threadIdx.x / 4 + 32 * j, c = (threadIdx.x % 4) * 8;
        const B *s;
        int valid;
        if constexpr (Bands) {
            int frames = rows / (D == 9 * 128 ? 128 : 256);
            s = patch<D / 9>(x, w, k, start, r, frames, valid);
        } else {
            constexpr int height = D >= 1024 ? 64 : 128;
            int wc = r - height;
            if constexpr (Gate)
                wc = wc / 64 * 32 + wc % 32 + (j % 2 ? Gate : 0);
            s = (r < height ? x + input_row<D, Time>(r) * D : w + wc * D) + k;
            valid = (r >= height || r < rows - start) ? 16 : 0;
        }
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem(tile + offset<32>(r, c))),
                     "l"(s + c), "r"(valid));
    }
    asm volatile("cp.async.commit_group;");
}

template <int D, Post P, bool Time = false>
__device__ __forceinline__ void project(const B *x, const B *weight, const B *bias, B *out, int rows,
                                        const B *__restrict__ gelu = nullptr, const float2 *table = nullptr,
                                        int n = 0, const B *gate_weight = nullptr, B *head_gate = nullptr,
                                        int first = 0, int end = 0) {
    constexpr int gate = P == Post::EncoderFf ? 4 * D : P == Post::Spectral ? 2 * D : P == Post::Conv ? D : 0;
    constexpr int parts = D >= 1024 ? 2 : 1, height = 128 / parts;
    constexpr int warp_width = gate ? 32 : 64, width = parts * warp_width;
    constexpr bool rotate = P == Post::Rotary || P == Post::EncoderQkv;
    constexpr bool bands = P == Post::Bands;
    constexpr int columns = bands ? (D == 9 * 128 ? 384 : 512)
                                  : gate ? gate : P == Post::Residual ? D / 2 : (rotate ? 3 : 4) * D;
    constexpr int blocks = columns / width + (P == Post::Rotary);
    __shared__ __align__(16) B tiles[2][192 * 32];
    int row = blockIdx.x / blocks * height, col = blockIdx.x % blocks;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int wr = warp / parts * 32, wc = warp % parts * 64;
    if constexpr (!bands)
        x += input_row<D, Time>(row) * D;
    if constexpr (P == Post::Rotary) {
        // A time tile spans two frames. Keep K and V for the whole
        // sequence but skip Q and gates outside the last layer's crop.
        if (Time && (col < D / 64 || col == blocks - 1) && (row + 128 <= first || row >= end))
            return;
        if (col == blocks - 1) {
            q_gate<D, Time>(x, gate_weight, bias, head_gate + input_row<D, Time>(row) * (D / 64), rows - row);
            return;
        }
    }
    weight += col * width * D;
    load_tile<D, gate, Time, bands>(tiles[0], x, weight, 0, row, rows);
    float acc[2][8][4] = {};
#pragma unroll 2
    for (int k = 0; k < D; k += 32) {
        int p = (k / 32) & 1;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (k + 32 < D)
            load_tile<D, gate, Time, bands>(tiles[1 - p], x, weight, k + 32, row, rows);
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            uint32_t a[2][4];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int idx = offset<32>(wr + i * 16 + lane % 16, t + lane / 16 * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                             : "r"(smem(tiles[p] + idx)));
            }
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                // One warp-wide load supplies two adjacent MMA columns.
                uint32_t b[4];
                int idx = offset<32>(height + wc + 8 * j + lane % 8 + lane / 16 * 8, t + (lane / 8 % 2) * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                             : "r"(smem(tiles[p] + idx)));
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    mma(acc[i][j], a[i], b);
                    mma(acc[i][j + 1], a[i], b + 2);
                }
            }
        }
    }

    [[maybe_unused]] B2 biases[8];
    if constexpr (P != Post::Rotary && !bands) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c = warp % parts * warp_width + j * 8 + (gate && j >= 4 ? gate - 32 : 0);
            biases[j] = *reinterpret_cast<const B2 *>(bias + col * width + c + lane % 4 * 2);
        }
    }
    __syncthreads();
    B *packed = &tiles[0][0];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = wr + i * 8 + lane / 4;
#pragma unroll
        for (int j = 0; j < warp_width / 8; j++) {
            const float *v = acc[i / 2][j] + i % 2 * 2;
            B2 pair;
            if constexpr (P == Post::Rotary || bands) {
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
            int c = warp % parts * warp_width + j * 8 + lane % 4 * 2;
            *reinterpret_cast<B2 *>(packed + offset<width>(r, c)) = pair;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < warp_width / 8; j++) {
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
            int channel = col * width + c;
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

// Limit registers to keep four 24 KiB projection tiles resident on Ada.
#define PROJECTION KERNEL __launch_bounds__(128, 4)
#define QKV(Name, D, Time)                                                                                   \
    PROJECTION Name(const B *x, const B *w, const float2 *table, B *out, int n, int rows, const B *gw,       \
                const B *gb, B *g, int first, int end) {                                                     \
        project<D, Post::Rotary, Time>(x, w, gb, out, rows, nullptr, table, n, gw, g, first, end);           \
    }
QKV(qkv384, 384, false)
QKV(qkv512, 512, false)
QKV(time_qkv384, 384, true)
QKV(time_qkv512, 512, true)
#undef QKV

PROJECTION encoder_qkv1024(const B *x, const B *w, const B *b, B *out, int rows, const float2 *table) {
    project<1024, Post::EncoderQkv>(x, w, b, out, rows, nullptr, table, rows);
}
PROJECTION encoder_qkv1280(const B *x, const B *w, const B *b, B *out, int rows, const float2 *table) {
    project<1280, Post::EncoderQkv>(x, w, b, out, rows, nullptr, table, rows);
}
PROJECTION encoder_ff1024(const B *x, const B *w, const B *b, B *out, int rows, const B *) {
    project<1024, Post::EncoderFf>(x, w, b, out, rows);
}
PROJECTION encoder_ff1280(const B *x, const B *w, const B *b, B *out, int rows, const B *) {
    project<1280, Post::EncoderFf>(x, w, b, out, rows);
}

PROJECTION ff384(const B *x, const B *w, const B *b, B *out, int rows, const B *gelu) {
    project<384, Post::Gelu>(x, w, b, out, rows, gelu);
}
PROJECTION ff512(const B *x, const B *w, const B *b, B *out, int rows, const B *gelu) {
    project<512, Post::Gelu>(x, w, b, out, rows, gelu);
}
PROJECTION spectral128(const B *x, const B *w, const B *b, B *out, int rows, const B *) {
    project<128, Post::Spectral>(x, w, b, out, rows);
}
PROJECTION spectral192(const B *x, const B *w, const B *b, B *out, int rows, const B *) {
    project<192, Post::Spectral>(x, w, b, out, rows);
}
PROJECTION spectral_out128(const B *x, const B *w, const B *b, B *out, int rows) {
    project<256, Post::Residual>(x, w, b, out, rows);
}
PROJECTION spectral_out192(const B *x, const B *w, const B *b, B *out, int rows) {
    project<384, Post::Residual>(x, w, b, out, rows);
}
PROJECTION conv384(const B *x, const B *w, const B *b, B *out, int rows, const B *) {
    project<384, Post::Conv>(x, w, b, out, rows);
}
PROJECTION bands384(const B *x, const B *w, B *out, int rows) {
    project<9 * 128, Post::Bands>(x, w, nullptr, out, rows);
}
PROJECTION bands512(const B *x, const B *w, B *out, int rows) {
    project<9 * 192, Post::Bands>(x, w, nullptr, out, rows);
}
#undef PROJECTION

// One warp per row. Preserve PyTorch's groups of four, warp shuffles
// and even/odd final sum even when a lane owns several groups.
template <int D, class Four>
__device__ __forceinline__ float warp_rms(const Four *u, float eps) {
    constexpr int groups = (D + 127) / 128;
    float sums[groups];
#pragma unroll
    for (int a = 0; a < groups; a++) {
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
    return rsqrtf((even + odd) / D + eps);
}

// The block finishes 64 whole rows before RMSNorm. With 384 channels
// two sets of warps can split the rows without spilling registers.
// Spectral attention (D=128/192) starts a new residual and can end
// in a partial tile.
// The larger axis projections add to the existing residual.
__host__ __device__ constexpr int output_threads(int d) { return d == 384 ? 2 * d : d; }

template <int D, bool Decoder>
__device__ __forceinline__ void load_output(B *tile, const B *x, const B *w, int k, int start,
                                            int remaining) {
#pragma unroll
    for (int j = 0; j < (D + 64) * 4; j += output_threads(D)) {
        int i = threadIdx.x + j;
        if (i >= (D + 64) * 4)
            break;
        int row = i / 4, col = (i % 4) * 8;
        const B *ptr;
        int valid;
        if constexpr (Decoder) {
            ptr = patch<D == 192 ? 512 : 384>(x, w, k, start, row, remaining, valid);
        } else {
            ptr = (row < 64 ? x + row * D : w + (row - 64) * D) + k;
            valid = D > 192 || row >= 64 || row < remaining ? 16 : 0;
        }
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem(tile + offset<32>(row, col))),
                     "l"(ptr + col), "r"(valid));
    }
    asm volatile("cp.async.commit_group;");
}

enum class Output { Attention, Conv, Down, Up, Decoder };

// Each block owns entire rows. Ordinary projections finish reading
// the input before normalizing in place. The decoder reads a wider
// neighbourhood and writes to a separate buffer.
template <int D, Output Op>
__device__ __forceinline__ void output_norm(const B *x, const B *w, const B *bias, B *residual, const B *norm,
                                            B *out, int rows = 0, const B *extra = nullptr) {
    constexpr bool Decoder = Op == Output::Decoder, Down = Op == Output::Down;
    constexpr bool Bias = Op == Output::Conv || Op == Output::Up;
    constexpr int tile = (64 + D) * 32, warps = output_threads(D) / 32, groups = (D + 127) / 128;
    constexpr int height = 64 * D / output_threads(D);
    extern __shared__ __align__(16) B mem[];
    int row = blockIdx.x * 64, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int first_row = warp / (D / 32) * height, first_col = warp % (D / 32) * 32;
    constexpr int K = Decoder ? 9 * (D == 192 ? 512 : 384) : D;
    if constexpr (!Decoder)
        x += row * D;
    out += row * D;
    residual += row * D;
    int remaining = Decoder ? rows : rows - row;
    load_output<D, Decoder>(mem, x, w, 0, row, remaining);
    float acc[height / 16][4][4] = {};
#pragma unroll(Decoder ? (D == 192 ? 3 : 1) : D == 384 ? 1 : D == 512 ? 4 : 2)
    for (int k = 0; k < K; k += 32) {
        int p = (k / 32) & 1;
        B *cur = mem + p * tile;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (k + 32 < K)
            load_output<D, Decoder>(mem + (1 - p) * tile, x, w, k + 32, row, remaining);
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            uint32_t a[height / 16][4];
#pragma unroll
            for (int i = 0; i < height / 16; i++) {
                int idx = offset<32>(first_row + i * 16 + lane % 16, t + lane / 16 * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                             : "r"(smem(cur + idx)));
            }
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                int idx =
                    offset<32>(64 + first_col + j * 8 + lane % 8 + lane / 16 * 8, t + ((lane / 8) % 2) * 8);
                uint32_t b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                             : "r"(smem(cur + idx)));
#pragma unroll
                for (int i = 0; i < height / 16; i++) {
                    mma(acc[i][j], a[i], b);
                    mma(acc[i][j + 1], a[i], b + 2);
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int c = first_col + j * 8 + lane % 4 * 2;
        [[maybe_unused]] float2 b;
        if constexpr (Bias)
            b = __bfloat1622float2(*reinterpret_cast<const B2 *>(bias + c));
#pragma unroll
        for (int i = 0; i < height / 8; i++) {
            int r = first_row + i * 8 + lane / 4;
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
#pragma unroll
        for (int a = 0; a < groups; a++) {
            int c = a * 128 + lane * 4;
            u[a].v = make_uint2(0, 0);
            if (c < D) {
                u[a].v = *reinterpret_cast<const uint2 *>(mem + r * D + (c ^ ((r % 8) * 8)));
                if constexpr (Decoder || D > 192) {
                    Four x0;
                    if constexpr (Op == Output::Up) {
                        // The three skips have 2*n-1 time steps. Only odd
                        // steps need the next row, which always exists.
                        constexpr int step = 128 * D;
                        int t = row / 128, p = t / 2 * step + (row % 128 + r) * D + c;
                        x0.v = *reinterpret_cast<const uint2 *>(extra + p);
                        if (t % 2) {
                            Four right;
                            right.v = *reinterpret_cast<const uint2 *>(extra + p + step);
#pragma unroll
                            for (int j = 0; j < 2; j++)
                                x0.h[j] = __hmul2(__hadd2(x0.h[j], right.h[j]), __float2bfloat162_rn(.5f));
                        }
                    } else {
                        // Downsampling and the decoder round the matrix
                        // product before the BF16 bias addition.
                        const B *add = Decoder || Down ? bias + c : residual + r * D + c;
                        x0.v = *reinterpret_cast<const uint2 *>(add);
                    }
                    u[a].h[0] = __hadd2(x0.h[0], u[a].h[0]);
                    u[a].h[1] = __hadd2(x0.h[1], u[a].h[1]);
                }
                if constexpr (!Decoder && !Down)
                    *reinterpret_cast<uint2 *>(residual + r * D + c) = u[a].v;
            }
        }
#pragma unroll
        for (int phase = 0; phase < (Down ? 2 : 1); phase++) {
            float inv = warp_rms<D>(u, D <= 192 ? 1e-6f : 1e-24f);
            bool activate = Down && !phase;
#pragma unroll
            for (int a = 0; a < groups; a++) {
                int c = a * 128 + lane * 4;
                if (c >= D)
                    continue;
                Four s;
                s.v = phase ? *reinterpret_cast<const uint2 *>(extra + c) : scale[a].v;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    B v = f(u[a].b[j]) * inv * f(s.b[j]);
                    u[a].b[j] = activate ? B(silu(f(v))) : v;
                }
                *reinterpret_cast<uint2 *>((activate ? residual : out) + r * D + c) = u[a].v;
            }
        }
    }
}
#define OUT_NORM(Name, D, Op)                                                                                \
    extern "C" __global__ __launch_bounds__(output_threads(D)) void Name(                                    \
        B *x, const B *w, const B *bias, B *residual, const B *norm) {                                       \
        output_norm<D, Output::Op>(x, w, bias, residual, norm, x);                                           \
    }
OUT_NORM(att_out384, 384, Attention)
OUT_NORM(att_out512, 512, Attention)
OUT_NORM(conv_out384, 384, Conv)
#undef OUT_NORM

KERNEL __launch_bounds__(768) down_norm(B *x, const B *w, const B *bias, B *residual, const B *norm,
                                        const B *next) {
    output_norm<384, Output::Down>(x, w, bias, residual, norm, x, 0, next);
}
KERNEL __launch_bounds__(768) upsample(B *x, const B *w, const B *bias, B *residual, const B *norm,
                                       const B *coarse) {
    output_norm<384, Output::Up>(x, w, bias, residual, norm, x, 0, coarse);
}

KERNEL spectral_norm128(B *x, const B *w, B *residual, const B *norm, int rows) {
    output_norm<128, Output::Attention>(x, w, nullptr, residual, norm, x, rows);
}
KERNEL spectral_norm192(B *x, const B *w, B *residual, const B *norm, int rows) {
    output_norm<192, Output::Attention>(x, w, nullptr, residual, norm, x, rows);
}

KERNEL decoder128(const B *x, const B *w, const B *bias, const B *norm, B *out, int frames) {
    output_norm<128, Output::Decoder>(x, w, bias, out, norm, out, frames);
}
KERNEL decoder192(const B *x, const B *w, const B *bias, const B *norm, B *out, int frames) {
    output_norm<192, Output::Decoder>(x, w, bias, out, norm, out, frames);
}
