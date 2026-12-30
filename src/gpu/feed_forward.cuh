// A block owns 64 tokens for an entire feed-forward layer. The input
// stays in shared memory alongside one strip of the 4*D hidden channels.
// The second product accumulates across strips in registers, in K order.
template <int K, int N, int Stride, int Unroll = 4>
__device__ __forceinline__ void ff_product(const B *input, const uint4 *weights,
                                            float (&acc)[4][N / 8][4], const uint4 *first = nullptr) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned base = smem(input + offset<64>(lane % 16, lane / 16 * 8));
    constexpr int columns = N / 16;
    union Fragment {
        uint4 v;
        uint32_t b[4];
    } next[columns];
    // Keep the following K fragment in flight during the current MMA.
    // One 16-channel K step spans Stride * 2 packed uint4 weights.
    weights += lane;
#pragma unroll
    for (int j = 0; j < columns; j++)
        next[j].v = first ? first[j] : __ldcg(weights + j * 32);
#pragma unroll Unroll
    for (unsigned k = 0; k < K / 16; k++) {
        Fragment w[columns];
        if (k + 1 < K / 16)
            weights += Stride * 2;
#pragma unroll
        for (int j = 0; j < columns; j++) {
            w[j] = next[j];
            next[j].v = k + 1 < K / 16 ? __ldcg(weights + j * 32) : uint4{};
        }
        // The 128-byte alignment keeps the four 32-byte column groups
        // inside their row. Each 64 x 64 strip occupies 8192 bytes.
        unsigned ptr = (base + k / 4 * 8192) ^ (k % 4 * 32);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            uint32_t a[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(ptr + i * 2048));
#pragma unroll
            for (int j = 0; j < columns; j++) {
                mma(acc[i][2 * j], a, w[j].b);
                mma(acc[i][2 * j + 1], a, w[j].b + 2);
            }
        }
    }
}

// Use packed BF16 loads and conversions, but keep both products in FP32.
template <int D> __device__ __forceinline__ void ff_rms(Quad *v, Quad *weight) {
    // D=192 uses only half of the last group. All lanes participate
    // in the reduction with zero padding before any are masked out.
    float inv = warp_rms<D>(v, D <= 192 ? 1e-6f : 1e-24f);
#pragma unroll
    for (int j = 0; j < (D + 127) / 128; j++) {
        if (j * 128 + threadIdx.x % 32 * 4 >= D)
            continue;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            float2 x = __bfloat1622float2(v[j].pair(i));
            float2 w = __bfloat1622float2(weight[j].pair(i));
            v[j].pair(i) = __floats2bfloat162_rn(x.x * inv * w.x, x.y * inv * w.y);
        }
    }
}

// Project attention (or Small's temporal convolution) before the MLP.
// Each 64-column strip is swizzled independently for the next ldmatrix.
template <int D>
__device__ __forceinline__ void prepare_ff(B *mem, const uint4 *projection, const B *bias,
                                           const B *scale, B *x, bool biased) {
    unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float acc[4][4][4] = {};
    ff_product<D, 32, D>(mem, projection + warp * 64, acc);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned c = warp * 32 + j * 8 + lane % 4 * 2;
        float2 b;
        if (D == 384 && biased)
            b = __bfloat1622float2(*reinterpret_cast<const B2 *>(bias + c));
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int r = i * 8 + lane / 4;
            auto v = acc[i / 2][j] + i % 2 * 2;
            int pos = c / 64 * 4096 + offset<64>(r, c % 64);
            *reinterpret_cast<uint32_t *>(mem + pos) =
                D == 384 && biased ? pack(v[0] + b.x, v[1] + b.y) : pack(v[0], v[1]);
        }
    }
    __syncthreads();
    constexpr int groups = D / 128;
    Quad w[groups];
#pragma unroll
    for (int j = 0; j < groups; j++)
        w[j] = get4(scale + j * 128 + lane * 4);
#pragma unroll (D == 384 ? 2 : 4)
    for (int i = 0; i < 64; i += D / 32) {
        int r = i + warp;
        if (D == 384 && r >= 64)
            break;
        Quad v[groups];
#pragma unroll
        for (int j = 0; j < groups; j++) {
            int c = j * 128 + lane * 4;
            int pos = c / 64 * 4096 + offset<64>(r, c % 64);
            v[j] = add4(get4(x + r * D + c), get4(mem + pos));
            put4(x + r * D + c, v[j]);
        }
        ff_rms<D>(v, w);
#pragma unroll
        for (int j = 0; j < groups; j++) {
            int c = j * 128 + lane * 4;
            put4(mem + c / 64 * 4096 + offset<64>(r, c % 64), v[j]);
        }
    }
    __syncthreads();
}

template <int D>
__device__ __forceinline__ void feed_forward(B *norm, const uint4 *proj, const B *bias, const B *scale_in,
                                             const uint4 *up, const B *up_bias,
                                             const uint4 *down, const B *down_bias, const B *__restrict__ gelu,
                                             B *x, const B *weight, const B *condition, const B *next,
                                             int valid, int start, int prepare, int split, int biased) {
    constexpr int warps = D / 32, slice = D == 384 ? 32 : 16, tile = warps * slice;
    constexpr int groups = D / 128, bands = D == 384 ? 128 : 256;
    static_assert((D + tile) * 64 * sizeof(B) == 96 * 1024);
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = blockIdx.x * 64;
    norm += row * D;
    x += row * D;
    extern __shared__ __align__(128) B mem[];
    B *hidden = mem + 64 * D;
    // A thread copies eight vectors spaced eight rows apart. All eight
    // share the same column permutation in the destination strip.
    int row0 = threadIdx.x / (D / 8), col0 = threadIdx.x % (D / 8) * 8;
    int dst = col0 / 64 * 4096 + offset<64>(row0, col0 % 64);
    const B *src = norm + threadIdx.x * 8;
#pragma unroll
    for (int j = 0; j < 8; j++)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(smem(mem + dst + j * 512)), "l"(src + j * 8 * D));
    asm volatile("cp.async.commit_group;");
    float acc[4][4][4] = {};
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    prepare_ff<D>(mem, proj, bias, scale_in, x, biased);
    for (unsigned k = 0; k < 4 * D; k += tile) {
        B2 biases[slice / 8];
#pragma unroll
        for (int j = 0; j < slice / 8; j++) {
            unsigned c = warp * slice + j * 8 + lane % 4 * 2;
            biases[j] = *reinterpret_cast<const B2 *>(up_bias + k + c);
        }
        float h[4][slice / 8][4] = {};
        ff_product<D, slice, 4 * D, D == 384 ? 2 : 4>(mem, up + (k + warp * slice) * 2, h);

        // Fetch the first down-projection weights while GELU reads its
        // table. Keeping the results in registers lets the other warps
        // finish consuming the previous strip before we reuse it.
        const uint4 *w = down + (k / 16 * D + warp * 32) * 2;
        uint4 first[2];
#pragma unroll
        for (int j = 0; j < 2; j++)
            first[j] = __ldcg(w + lane + j * 32);
        B2 activated[8][slice / 8];
#pragma unroll
        for (int j = 0; j < slice / 8; j++) {
            auto b = __bfloat1622float2(biases[j]);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                auto v = h[i / 2][j] + i % 2 * 2;
                // Both the affine result and GELU are rounded to BF16.
                uint32_t z = pack(v[0] + b.x, v[1] + b.y);
                activated[i][j] = __halves2bfloat162(gelu[z & 65535], gelu[z >> 16]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < slice / 8; j++) {
            unsigned c = warp * slice + j * 8 + lane % 4 * 2;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int r = 8 * i + lane / 4;
                int pos = c / 64 * 4096 + offset<64>(r, c % 64);
                *reinterpret_cast<B2 *>(hidden + pos) = activated[i][j];
            }
        }
        __syncthreads();
        ff_product<tile, 32, D, 2>(hidden, w, acc, first);
        // At 201 frames the reference Small GEMM uses two K partitions.
        // Store the first 768 channels' result as BF16, then restart the
        // FP32 accumulator. The original input is already resident in mem.
        if (D == 384 && split && k + tile == 2 * D) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float *v = acc[i][j];
                    reinterpret_cast<uint2 *>(norm)[(4 * i + j) * D + threadIdx.x] =
                        make_uint2(pack(v[0], v[1]), pack(v[2], v[3]));
#pragma unroll
                    for (int l = 0; l < 4; l++)
                        v[l] = 0;
                }
            }
        }
    }
    // The last hidden-tile barrier has already released mem. The down
    // projection reads only hidden, so we can store to mem immediately.
#pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned c = warp * 32 + j * 8 + lane % 4 * 2;
        auto b = __bfloat1622float2(*reinterpret_cast<const B2 *>(down_bias + c));
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int r = i * 8 + lane / 4;
            auto v = acc[i / 2][j] + i % 2 * 2;
            float a = v[0] + b.x, z = v[1] + b.y;
            if (D == 384 && split) {
                int idx = (i / 2 * 4 + j) * D + threadIdx.x;
                auto partial = __bfloat1622float2(reinterpret_cast<B2 *>(norm)[2 * idx + i % 2]);
                a += partial.x;
                z += partial.y;
            }
            *reinterpret_cast<uint32_t *>(mem + r * D + (c ^ (r % 8 * 8))) = pack(a, z);
        }
    }
    // A block never crosses a frame boundary. Condition, scale and
    // next-layer weights are shared by all the rows in this block.
    int t = (start + row) / bands;
    Quad scale[groups], following[groups], extra[groups];
#pragma unroll
    for (int j = 0; j < groups; j++) {
        int c = j * 128 + lane * 4;
        scale[j] = get4(weight + c);
        if (prepare)
            following[j] = get4(next + c);
        if (t < valid)
            extra[j] = get4(condition + t * D + c);
    }
    __syncthreads();
#pragma unroll 1
    for (int r = warp; r < 64; r += warps) {
        Quad v[groups];
#pragma unroll
        for (int j = 0; j < groups; j++) {
            int c = j * 128 + lane * 4;
            v[j] = add4(get4(x + r * D + c), get4(mem + r * D + (c ^ (r % 8 * 8))));
        }
        ff_rms<D>(v, scale);
        if (t < valid) {
#pragma unroll
            for (int j = 0; j < groups; j++)
                v[j] = add4(v[j], extra[j]);
        }
#pragma unroll
        for (int j = 0; j < groups; j++)
            put4(x + r * D + j * 128 + lane * 4, v[j]);
        if (prepare) {
            ff_rms<D>(v, following);
#pragma unroll
            for (int j = 0; j < groups; j++)
                put4(norm + r * D + j * 128 + lane * 4, v[j]);
        }
    }
}

#define FEED_FORWARD(Name, D)                                                                                 \
    KERNEL __launch_bounds__(D) Name(B *norm, const uint4 *proj, const B *bias, const B *scale_in,            \
                                     const uint4 *up, const B *ub, const uint4 *down, const B *db,            \
                                     const B *gelu, B *x, const B *weight, const B *cond, const B *next,      \
                                     int valid, int start, int prepare, int split, int biased) {              \
        feed_forward<D>(norm, proj, bias, scale_in, up, ub, down, db, gelu, x, weight, cond, next,            \
                        valid, start, prepare, split, biased);                                                \
    }
FEED_FORWARD(ff384, 384)
FEED_FORWARD(ff512, 512)
#undef FEED_FORWARD

// Finish spectral attention and its gated MLP without writing either
// the normalized projection or the 2*D hidden features to global memory.
template <int D>
__device__ __forceinline__ void spectral_ff(const B *input, const uint4 *proj, const B *scale,
                                            const uint4 *up, const B *ub, const uint4 *down, const B *db,
                                            const B *silu, B *out, int rows) {
    constexpr int warps = D / 16, groups = (D + 127) / 128;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int base = blockIdx.x * 64;
    input += base * D;
    out += base * D;
    extern __shared__ __align__(128) B mem[];
    B *hidden = mem + 64 * D;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = j * warps * 32 + threadIdx.x;
        int r = i / (D / 8), c = i % (D / 8) * 8;
        int pos = c / 64 * 4096 + offset<64>(r, c % 64);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(smem(mem + pos)), "l"(input + i * 8), "r"(base + r < rows ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;");
    float a[4][2][4] = {};
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    ff_product<D, 16, D, 2>(mem, proj + warp * 32, a);
    __syncthreads();
    // The final down projection uses the same MMA layout. Keep the
    // rounded residual with its owner through the intervening products.
    B2 residual[8][2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int c = warp * 16 + j * 8 + lane % 4 * 2;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int r = i * 8 + lane / 4;
            auto v = a[i / 2][j] + i % 2 * 2;
            residual[i][j] = __floats2bfloat162_rn(v[0], v[1]);
            *reinterpret_cast<B2 *>(mem + c / 64 * 4096 + offset<64>(r, c % 64)) = residual[i][j];
        }
    }
    __syncthreads();
    Quad weight[groups];
#pragma unroll
    for (int j = 0; j < groups; j++)
        if (j * 128 + lane * 4 < D)
            weight[j] = get4(scale + j * 128 + lane * 4);
#pragma unroll 2
    for (int r = warp; r < 64; r += warps) {
        Quad v[groups];
#pragma unroll
        for (int j = 0; j < groups; j++) {
            int c = j * 128 + lane * 4;
            v[j].v = make_uint2(0, 0);
            if (c < D)
                v[j] = get4(mem + c / 64 * 4096 + offset<64>(r, c % 64));
        }
        ff_rms<D>(v, weight);
#pragma unroll
        for (int j = 0; j < groups; j++) {
            int c = j * 128 + lane * 4;
            if (c < D)
                put4(mem + c / 64 * 4096 + offset<64>(r, c % 64), v[j]);
        }
    }
    __syncthreads();
    // Packed weights alternate 16 value columns and their 16 gates.
#pragma unroll
    for (int k = 0; k < 2; k++) {
        float h[4][4][4] = {};
        ff_product<D, 32, 4 * D, 2>(mem, up + (k * warps + warp) * 64, h);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int c = warp * 16 + j * 8 + lane % 4 * 2;
            auto b = __bfloat1622float2(*reinterpret_cast<const B2 *>(ub + k * D + c));
            auto g = __bfloat1622float2(*reinterpret_cast<const B2 *>(ub + (k + 2) * D + c));
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int r = i * 8 + lane / 4;
                auto v = h[i / 2][j] + i % 2 * 2;
                auto z = h[i / 2][j + 2] + i % 2 * 2;
                auto value = __floats2bfloat162_rn(v[0] + b.x, v[1] + b.y);
                auto gate = __floats2bfloat162_rn(z[0] + g.x, z[1] + g.y);
                int pos = k * 64 * D + c / 64 * 4096 + offset<64>(r, c % 64);
                *reinterpret_cast<B2 *>(hidden + pos) = swiglu(gate, value, silu);
            }
        }
    }
    __syncthreads();
    float acc[4][2][4] = {};
    ff_product<2 * D, 16, D, 2>(hidden, down + warp * 32, acc);
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int c = warp * 16 + j * 8 + lane % 4 * 2;
        auto b = __bfloat1622float2(*reinterpret_cast<const B2 *>(db + c));
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int r = i * 8 + lane / 4;
            auto v = acc[i / 2][j] + i % 2 * 2;
            B2 pair = __hadd2(residual[i][j], __floats2bfloat162_rn(v[0] + b.x, v[1] + b.y));
            *reinterpret_cast<B2 *>(mem + c / 64 * 4096 + offset<64>(r, c % 64)) = pair;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = j * warps * 32 + threadIdx.x;
        int r = i / (D / 8), c = i % (D / 8) * 8;
        if (base + r >= rows)
            break;
        int pos = c / 64 * 4096 + offset<64>(r, c % 64);
        reinterpret_cast<uint4 *>(out)[i] = *reinterpret_cast<uint4 *>(mem + pos);
    }
}

#define SPECTRAL_FF(Name, D)                                                                                  \
    KERNEL __launch_bounds__(2 * D) Name(const B *input, const uint4 *proj, const B *scale,                   \
                                          const uint4 *up, const B *ub, const uint4 *down, const B *db,       \
                                          const B *silu, B *out, int rows) {                                  \
        spectral_ff<D>(input, proj, scale, up, ub, down, db, silu, out, rows);                                \
    }
SPECTRAL_FF(spectral_ff128, 128)
SPECTRAL_FF(spectral_ff192, 192)
#undef SPECTRAL_FF
