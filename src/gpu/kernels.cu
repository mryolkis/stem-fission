#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

using B = __nv_bfloat16;
using B2 = __nv_bfloat162;
#define KERNEL extern "C" __global__ void
#define INDEX int i = blockDim.x * blockIdx.x + threadIdx.x
__device__ __forceinline__ float f(B x) { return __bfloat162float(x); }
__device__ __forceinline__ uint32_t pack(float x, float y) {
    B2 b = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<uint32_t *>(&b);
}
__device__ __forceinline__ float sigmoid(float x) { return __frcp_rn(1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int k = 16; k; k /= 2)
        x += __shfl_xor_sync(0xffffffff, x, k);
    return x;
}
#include "attention.cuh"
#include "projection.cuh"

// Sum one row of at most 512 channels, four consecutive values per
// thread. Preserve the reference reduction tree even for 3 warps.
__device__ __forceinline__ float rms_sum(float x) {
    x = warp_sum(x);
    if (blockDim.x == 32)
        return x;
    __shared__ float parts[4];
    if (threadIdx.x % 32 == 0)
        parts[threadIdx.x / 32] = x;
    __syncthreads();
    float even = parts[0], odd = parts[1];
    if (blockDim.x > 64)
        even += parts[2];
    if (blockDim.x > 96)
        odd += parts[3];
    return even + odd;
}

// Match the reduction tree of vectorized CUDA LayerNorm. Four consecutive
// channels form one vector. Each of the 128 lanes processes two vectors,
// or three for lanes 0..63 at width 1280.
struct Moments {
    float mean, ss, n;

    __device__ void push(float x) {
        float delta = x - mean;
        n += 1.f;
        mean += delta * (1.f / n);
        ss += delta * (x - mean);
    }

    __device__ void merge(Moments hi) {
        float delta = mean - hi.mean, count = n + hi.n;
        float inv = 1.f / count, w = n * inv;
        ss = (hi.ss + ss) + delta * delta * hi.n * w;
        mean = (hi.n * inv) * hi.mean + w * mean;
        n = count;
    }
};

__device__ __forceinline__ float2 layer_stats(const float *v, int n, int d) {
    Moments m = {};
#pragma unroll
    for (int j = 0; j < 8; ++j)
        m.push(v[j]);
    if (n == 12) {
#pragma unroll
        for (int j = 8; j < 12; ++j)
            m.push(v[j]);
    }
#pragma unroll
    for (int k = 16; k; k /= 2) {
        Moments hi = {__shfl_down_sync(0xffffffff, m.mean, k), __shfl_down_sync(0xffffffff, m.ss, k),
                      __shfl_down_sync(0xffffffff, m.n, k)};
        m.merge(hi);
    }
    __shared__ Moments warp[4];
    if (threadIdx.x % 32 == 0)
        warp[threadIdx.x / 32] = m;
    __syncthreads();
    if (threadIdx.x < 2) {
        m = warp[threadIdx.x];
        m.merge(warp[threadIdx.x + 2]);
        warp[threadIdx.x] = m;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        m.merge(warp[1]);
        warp[0] = m;
    }
    __syncthreads();
    return make_float2(warp[0].mean, rsqrtf(warp[0].ss / float(d) + 1e-5f));
}
union Quad {
    uint2 v;
    B b[4];
};
__device__ __forceinline__ Quad get4(const B *src) {
    Quad q;
    q.v = *reinterpret_cast<const uint2 *>(src);
    return q;
}
__device__ __forceinline__ void put4(B *dst, const Quad &q) { *reinterpret_cast<uint2 *>(dst) = q.v; }

__device__ __forceinline__ Quad rms(Quad x, Quad w, int d, float eps, bool activate) {
    float s = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
        s += f(x.b[j]) * f(x.b[j]);
    float inv = rsqrtf(rms_sum(s) / d + eps);
    Quad y;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        B a = f(x.b[j]) * inv * f(w.b[j]);
        y.b[j] = activate ? B(silu(f(a))) : a;
    }
    return y;
}

__device__ __forceinline__ Quad add4(Quad a, Quad b) {
#pragma unroll
    for (int j = 0; j < 4; j++)
        a.b[j] = __hadd(a.b[j], b.b[j]);
    return a;
}

// Keep the rounded residual for pooling and the next skip connection.
// The projection buffer can then hold the normalized input.
KERNEL layer_norm(B *input, const B *weight, const B *bias, B *output, int d, int add, B *features,
                  int layers, int layer) {
    __shared__ __align__(16) B tile[1280];
    int c = threadIdx.x * 4, i = blockIdx.x * d + c;
    float v[12];
    Quad w[3], b[3];
    int n = (c + 1024 < d) ? 12 : 8;
#pragma unroll
    for (int p = 0; p < 3; p++) {
        if (p * 4 < n) {
            Quad x = get4(input + i + p * 512);
            if (add) {
                x = add4(x, get4(output + i + p * 512));
                put4(input + i + p * 512, x);
            }
            if (layer >= 0 && layer + 1 != layers)
                put4(tile + c + p * 512, x);
            w[p] = get4(weight + c + p * 512);
            b[p] = get4(bias + c + p * 512);
#pragma unroll
            for (int j = 0; j < 4; j++)
                v[p * 4 + j] = f(x.b[j]);
        }
    }
    float2 s = layer_stats(v, n, d);
#pragma unroll
    for (int p = 0; p < 3; p++) {
        if (p * 4 < n) {
            Quad y;
#pragma unroll
            for (int j = 0; j < 4; j++)
                y.b[j] = f(w[p].b[j]) * ((v[p * 4 + j] - s.x) * s.y) + f(b[p].b[j]);
            put4(output + i + p * 512, y);
            if (layer + 1 == layers)
                put4(tile + c + p * 512, y);
        }
    }
    if (layer < 0)
        return;
    // Earlier layers pool the residual, already visible after layer_stats.
    // Only the last layer pools the just-normalized values.
    if (layer + 1 == layers)
        __syncthreads();
    int width = d / 128, index = blockIdx.x * 128 + threadIdx.x;
    const B *x = tile + threadIdx.x * width;
    float even = f(x[0]), odd = f(x[1]);
    if (width == 10) {
        even += f(x[8]);
        odd += f(x[9]);
    }
    even = (even + f(x[4])) + (f(x[2]) + f(x[6]));
    odd = (odd + f(x[5])) + (f(x[3]) + f(x[7]));
    features[((index / 1024) * layers + layer) * 1024 + index % 1024] = (even + odd) * (1.f / width);
}

KERNEL start_axis(const B *input, const B *cache, B *save, B *x, B *out, const B *bias, const B *weight,
                  const B *condition, const B *embed, const B *next, int d, int bands, int valid, int pass,
                  int reused, int count, int first, int end) {
    int c = threadIdx.x * 4, i = blockIdx.x * d + c;
    // Keep the five left boundary frames. Two additional rows on the
    // compressed grid are conv_out guards. The last zero-padded frame
    // has its own right edge and cannot use the constant interior.
    int t = blockIdx.x / bands, width = bands * d;
    Quad v;
    if (count == 801) {
        v = get4(x + i);
    } else if (t >= 5 && t < 5 + reused) {
        v = get4(cache + i - 5 * width);
    } else {
        int src = t < 5 || !reused ? t : t - (reused - 2);
        src = t == 800 ? count - 1 : min(src, count - 2);
        v = get4(input + (i + (src - t) * width));
    }
    if (t >= first && t < end)
        put4(save + (i - first * width), v);
    Quad a = add4(v, get4(bias + c));
    Quad y = rms(a, get4(weight + c), d, 1e-6f, false);
    if (pass >= 0)
        y = add4(y, get4(embed + pass * d + c));
    if (t < valid)
        y = add4(y, get4(condition + t * d + c));
    put4(x + i, y);
    __syncthreads(); // rms() reuses the shared partial sums.
    put4(out + i, rms(y, get4(next + c), d, 1e-24f, false));
}

// A warp keeps the whole residual in registers across both norms.
// Load the conditioning vector and next scale before the first reduction.
template <int D>
__device__ __forceinline__ void finish(B *x, B *delta, const B *weight, const B *condition, const B *next,
                                      int prepare, int valid, int start) {
    constexpr int groups = D / 128, bands = D == 384 ? 128 : 256;
    int row = blockIdx.x * 4 + threadIdx.x / 32, t = (row + start) / bands;
    Quad v[groups], w[groups], cond[groups], scale[groups];
#pragma unroll
    for (int j = 0; j < groups; j++) {
        int c = j * 128 + threadIdx.x % 32 * 4, i = row * D + c;
        v[j] = add4(get4(x + i), get4(delta + i));
        w[j] = get4(weight + c);
        if (t < valid)
            cond[j] = get4(condition + t * D + c);
        if (prepare)
            scale[j] = get4(next + c);
    }
#pragma unroll
    for (int phase = 0; phase < 2; phase++) {
        float inv = warp_rms<D>(v, 1e-24f);
#pragma unroll
        for (int j = 0; j < groups; j++) {
            Quad s = phase ? scale[j] : w[j];
#pragma unroll
            for (int l = 0; l < 4; l++)
                v[j].b[l] = f(v[j].b[l]) * inv * f(s.b[l]);
            if (!phase && t < valid)
                v[j] = add4(v[j], cond[j]);
            put4((phase ? delta : x) + row * D + j * 128 + threadIdx.x % 32 * 4, v[j]);
        }
        if (!prepare)
            break;
    }
}

KERNEL finish_axis(B *x, B *delta, const B *weight, const B *condition, const B *next, int d, int prepare,
                   int valid, int start) {
    if (d == 384)
        finish<384>(x, delta, weight, condition, next, prepare, valid, start);
    else
        finish<512>(x, delta, weight, condition, next, prepare, valid, start);
}

__device__ __forceinline__ float linspace(float lo, float hi, int i, int n) {
    if (n == 1)
        return lo;
    float step = (hi - lo) / (n - 1);
    return i < n / 2 ? lo + step * i : hi - step * (n - i - 1);
}

KERNEL rotary_table(float2 *table, int n, int d, int audio) {
    INDEX;
    if (i >= n * d / 2)
        return;
    int pos = i / (d / 2), k = i % (d / 2);
    float angle;
    if (audio) {
        int count = k < d / 4 ? n / 8 : 8;
        int coord = k < d / 4 ? pos / 8 : pos % 8;
        float t = linspace(-1.f, 1.f, coord, count);
        float exponent = linspace(0.f, 6.807354922057604f, k % (d / 4), d / 4);
        angle = t * (3.141592653589793f * powf(2.f, exponent));
    } else
        angle = pos * powf(10000.f, -2.f * k / d);
    sincosf(angle, &table[i].y, &table[i].x);
}

// Reorder projected tokens into contiguous sequences, rotating Q and K.
// A nonzero stride addresses the temporal axis without a tensor transpose.
KERNEL rotate(const uint4 *src, uint4 *dst, const float2 *table, int n, int d) {
    constexpr int heads = 16;
    // Eight channels per thread. Token boundaries always align to 16 B.
    int pair = threadIdx.x % (d / 8), head = threadIdx.x / (d / 8) % heads,
        kind = threadIdx.x / (heads * d / 8);
    int token = blockIdx.x;
    union {
        uint4 v;
        B2 b[4];
    } data;
    data.v = src[token * blockDim.x + threadIdx.x];
    if (kind != 2) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 t = table[token * d / 2 + pair * 4 + j], v = __bfloat1622float2(data.b[j]);
            data.b[j] = __floats2bfloat162_rn(t.x * v.x - t.y * v.y, t.y * v.x + t.x * v.y);
        }
    }
    dst[((head * 3 + kind) * n + token) * (d / 8) + pair] = data.v;
}

KERNEL gated(const B2 *x, B2 *out, int d, int count) {
    INDEX;
    if (i >= count)
        return;
    int off = (i / d) * 2 * d + i % d;
    float2 a = __bfloat1622float2(x[off]), b = __bfloat1622float2(x[off + d]);
    out[i] = __floats2bfloat162_rn(f(B(silu(a.x))) * b.x, f(B(silu(a.y))) * b.y);
}

// The GELU domain is exactly 65536 BF16 bit patterns. Build the function
// once on device, keeping the table in L2. The CUDA 13.2 libdevice erf
// changed the rounded BF16 result for seven finite inputs vs CUDA 13.0.
KERNEL make_gelu(B *table) {
    INDEX;
    float x = f(__ushort_as_bfloat16(i));
    B y = x * .5f * (1.f + erff(x * .7071067811865475f));
    switch (i) {
    case 49225:
        y = __ushort_as_bfloat16(47918);
        break;
    case 49281:
        y = __ushort_as_bfloat16(47338);
        break;
    case 49289:
        y = __ushort_as_bfloat16(47142);
        break;
    case 49298:
        y = __ushort_as_bfloat16(46912);
        break;
    case 49312:
        y = __ushort_as_bfloat16(46516);
        break;
    case 49320:
        y = __ushort_as_bfloat16(46248);
        break;
    case 49323:
        y = __ushort_as_bfloat16(46123);
        break;
    }
    table[i] = y;
}
KERNEL gelu(uint4 *x, const B *__restrict__ table, int n) {
    INDEX;
    if (i < n) {
        union {
            uint4 v;
            unsigned short u[8];
            B b[8];
        } in, out;
        in.v = x[i];
#pragma unroll
        for (int j = 0; j < 8; j++)
            out.b[j] = table[in.u[j]];
        x[i] = out.v;
    }
}

// Transpose contiguous NCHW convolution output into row-major tokens.
// Add the bias only after rounding the convolution to BF16.
KERNEL transpose_bias(const B *x, const B *bias, B *out, int rows, int d) {
    __shared__ B tile[32][34];
    int c0 = (blockIdx.x % (d / 32)) * 32, r0 = (blockIdx.x / (d / 32)) * 32;
    int a = threadIdx.x % 32, b = threadIdx.x / 32;
#pragma unroll
    for (int j = 0; j < 32; j += 8)
        if (r0 + a < rows)
            tile[b + j][a] = x[(c0 + b + j) * rows + r0 + a];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 32; j += 8)
        if (r0 + b + j < rows)
            out[(r0 + b + j) * d + c0 + a] = __hadd(tile[a][b + j], bias[c0 + a]);
}

KERNEL interpolate(const B *src, B *out, int layers, int steps) {
    int frame = blockIdx.x / layers, layer = blockIdx.x % layers;
    float sample = __fmul_rn(frame * .01f, 24000.f);
    float p = fminf(steps - 1.f, fmaxf(0, (sample - 479.5f) * (1.f / 960.f)));
    int left = int(p), right = min(left + 1, steps - 1);
    float w = f(B(p - left));
    float v[12];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        int i = layer * 1024 + k * 512 + threadIdx.x * 4;
        Quad a = get4(src + left * layers * 1024 + i), b = get4(src + right * layers * 1024 + i);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float u = f(a.b[j]), t = f(b.b[j]);
            v[k * 4 + j] = f(B(w < .5f ? u + w * (t - u) : t - (1.f - w) * (t - u)));
        }
    }
    float2 s = layer_stats(v, 8, 1024);
#pragma unroll
    for (int k = 0; k < 2; k++) {
        Quad y;
#pragma unroll
        for (int j = 0; j < 4; j++)
            y.b[j] = (v[k * 4 + j] - s.x) * s.y;
        put4(out + blockIdx.x * 1024 + k * 512 + threadIdx.x * 4, y);
    }
}

KERNEL adapter(const B *x, const B *w, const B *bias, B *out, int layers, int stride) {
    int frame = blockIdx.x / 4, c = (blockIdx.x % 4) * 256 + threadIdx.x;
    float sums[4] = {};
    for (int i = 0; i < layers; i++)
        sums[i % 4] += f(__hmul(x[(frame * stride * layers + i) * 1024 + c], w[i * 1024 + c]));
    float acc = sums[0] + sums[1] + sums[2] + sums[3];
    out[frame * 1024 + c] = f(B(acc)) + f(bias[c]);
}

// Three adjacent outputs reuse their overlapping input rows.
// The 9-tap time block also applies RMSNorm and SiLU. The 5-tap
// downsampling block passes its result directly to a linear layer.
template <int K, int Stride>
__device__ __forceinline__ void time_filter(const B *x, const B *w, const B *bias, const B *scale, B *out,
                                            int frames) {
    constexpr int R = 3;
    int b = blockIdx.x % 128, t0 = blockIdx.x / 128 * R, c = threadIdx.x * 4;
    Quad z = get4(bias + c);
    float sums[R][4];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int a = 0; a < 4; a++)
            sums[r][a] = f(z.b[a]);
    }
#pragma unroll
    for (int j = 0; j < K + (R - 1) * Stride; j++) {
        int t = t0 * Stride + j - K / 2;
        if (unsigned(t) < frames) {
            Quad data = get4(x + (t * 128 + b) * 384 + c);
#pragma unroll
            for (int r = 0; r < R; r++) {
                int p = j - r * Stride;
                if (unsigned(p) < K) {
                    Quad q = get4(w + p * 384 + c);
#pragma unroll
                    for (int a = 0; a < 4; a++)
                        sums[r][a] += f(data.b[a]) * f(q.b[a]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        if ((t0 + r) * Stride >= frames)
            break;
        Quad a;
#pragma unroll
        for (int j = 0; j < 4; j++)
            a.b[j] = sums[r][j];
        if constexpr (Stride == 1) {
            if (r)
                __syncthreads();
            a = rms(a, get4(scale + c), 384, 1e-24f, true);
        }
        put4(out + ((t0 + r) * 128 + b) * 384 + c, a);
    }
}

KERNEL conv_rms(const B *x, const B *w, const B *bias, const B *scale, B *out, int frames) {
    time_filter<9, 1>(x, w, bias, scale, out, frames);
}
KERNEL downsample(const B *x, const B *w, const B *bias, B *out, int frames) {
    time_filter<5, 2>(x, w, bias, nullptr, out, frames);
}

KERNEL adapter_conv(const B2 *x, const B *w, const B *bias, B2 *out, int frames, int d) {
    constexpr int k = 3;
    INDEX;
    int row = i / d, c = i % d * 2;
    if (row >= frames)
        return;
    // With a single time sample the transpose is also contiguous.
    // cuDNN then runs the convolution and adds bias in separate BF16 ops.
    if (frames == 1) {
        B2 scale = __halves2bfloat162(w[c * k + k / 2], w[(c + 1) * k + k / 2]);
        out[i] = __hadd2(__hmul2(x[i], scale), *reinterpret_cast<const B2 *>(bias + c));
        return;
    }
    float a = f(bias[c]), b = f(bias[c + 1]);
    for (int j = 0; j < k; j++) {
        int t = row + j - k / 2;
        if (t >= 0 && t < frames) {
            float2 v = __bfloat1622float2(x[t * d + i % d]);
            a += v.x * f(w[c * k + j]);
            b += v.y * f(w[(c + 1) * k + j]);
        }
    }
    out[i] = __floats2bfloat162_rn(a, b);
}

// Cephes I0 coefficients (see LICENSE_Cephes). Evaluate in float and in the
// same order as the CUDA i0 used by torchaudio's Kaiser window.
__device__ __constant__ float i0_coeff[] = {
    -4.4153416465e-18f, 3.3307945188e-17f,  -2.4312798465e-16f, 1.7153912856e-15f,  -1.1685332878e-14f,
    7.6761854986e-14f,  -4.8564467831e-13f, 2.9550526631e-12f,  -1.7268262914e-11f, 9.6758090354e-11f,
    -5.1897956016e-10f, 2.6598237247e-9f,   -1.3000250100e-8f,  6.0469950225e-8f,   -2.6707938539e-7f,
    1.1173875391e-6f,   -4.4167383585e-6f,  1.6448448071e-5f,   -5.7541950101e-5f,  1.8850288510e-4f,
    -5.7637557454e-4f,  1.6394756169e-3f,   -4.3243099951e-3f,  1.0546460395e-2f,   -2.3737414806e-2f,
    4.9305284240e-2f,   -9.4901097048e-2f,  1.7162090152e-1f,   -3.0468267234e-1f,  6.7679527441e-1f,
    -7.2331804879e-18f, -4.8305044859e-18f, 4.4656214203e-17f,  3.4612228677e-17f,  -2.8276239805e-16f,
    -3.4254856197e-16f, 1.7725601331e-15f,  3.8116806694e-15f,  -9.5548466988e-15f, -4.1505693473e-14f,
    1.5400862175e-14f,  3.8527783827e-13f,  7.1801244514e-13f,  -1.7941785315e-12f, -1.3215811840e-11f,
    -3.1499165280e-11f, 1.1889147108e-11f,  4.9406023882e-10f,  3.3962320257e-9f,   2.2666689905e-8f,
    2.0489185895e-7f,   2.8913705208e-6f,   6.8897583469e-5f,   3.3691164783e-3f,   8.0449041101e-1f};

__device__ __forceinline__ float bessel_i0(float x) {
    int k = x <= 8.f ? 0 : 30, end = k == 0 ? 30 : 55;
    float t = x <= 8.f ? .5f * x - 2.f : 32.f / x - 2.f;
    float a = i0_coeff[k], b = 0.f, c = 0.f;
    for (++k; k < end; k++) {
        c = b;
        b = a;
        a = t * b - c + i0_coeff[k];
    }
    float y = expf(x) * (.5f * (a - c));
    return x <= 8.f ? y : y / sqrtf(x);
}

// One FIR per rational phase. Tensor/scalar divisions in torchaudio
// multiply by a rounded reciprocal, tensor/tensor divisions use div.rn.
KERNEL sinc_coeff(float *taps, int src, int dst, int width, int hann) {
    INDEX;
    int pitch = src + 2 * width, phase = i / pitch;
    if (phase >= dst)
        return;
    float radius = hann ? 6.f : 64.f;
    double rate = min(src, dst) * (hann ? 0.99 : 0.95);
    float t = __fmul_rn(float(i % pitch - width), 1.f / src) + __fmul_rn(float(-phase), 1.f / dst);
    t = fmaxf(-radius, fminf(radius, t * float(rate)));
    float a = t * 3.141592653589793f;
    float w;
    if (hann) {
        float v = cosf(a * (1.f / 12.f));
        w = v * v;
    } else {
        float r = t / 64.f;
        w = bessel_i0(14.77f * sqrtf(1.f - __fmul_rn(r, r))) * (1.f / 271993.9375f);
    }
    taps[i] = (a == 0.f ? 1.f : sinf(a) / a) * (w * float(rate / src));
}

__device__ __forceinline__ float mel_hz(int m) {
    float x = linspace(0.f, 51.14316230071505f, m, 130);
    return x < 15.f ? (200.f / 3.f) * x : 1000.f * expf(0.06875177742094912f * (x - 15.f));
}

KERNEL mel_bank(float *filters) {
    int m = threadIdx.x;
    float lo = mel_hz(m), mid = mel_hz(m + 1), hi = mel_hz(m + 2);
    float hz = blockIdx.x * (24000.f / 1024.f);
    filters[blockIdx.x * 128 + m] =
        fmaxf(0.f, fminf((hz - lo) / (mid - lo), (hi - hz) / (hi - mid))) * (2.f / (hi - lo));
}

__device__ __forceinline__ float hann_window(int j, int n) {
    return .5f - .5f * cosf((6.283185307179586f / n) * j);
}

// Match torch.sum(audio.square(), -1) even for a near tie. The
// reduction treats each channel as a contiguous, four-float-aligned
// slice. Recreate its head, vector lanes and tail on interleaved PCM.
__device__ __forceinline__ float power_at(const float *pcm, int i) {
    float x = pcm[2 * i];
    return __fmul_rn(x, x);
}

KERNEL channel_power(const float *pcm, float *parts, int n) {
    int channel = blockIdx.x & 1, part = blockIdx.x / 2;
    pcm += channel;
    int lane = threadIdx.x, idx = part * blockDim.x + lane;
    int stride = blockDim.x * (gridDim.x / 2);
    float v[4] = {};
    if (n < 128) {
        v[0] = power_at(pcm, lane);
        if (lane + stride < n)
            v[0] += power_at(pcm, lane + stride);
    } else {
        int pad = channel * n % 4, start = (4 - pad) % 4;
        if (pad && idx >= pad && idx < 4)
            v[0] = power_at(pcm, idx - pad);
        for (int i = start + idx * 4; i + 3 < n; i += stride * 4) {
#pragma unroll
            for (int j = 0; j < 4; j++)
                v[j] += power_at(pcm, i + j);
        }
        int tail = n - (n - start) % 4;
        if (tail + idx < n)
            v[0] += power_at(pcm, tail + idx);
    }
    __shared__ float sm[512];
    float sum = v[0] + v[1] + v[2] + v[3];
    sm[lane] = sum;
    int width = min(int(blockDim.x), 256);
    int column = lane % width;
    for (int k = width / 2; k > 0; k /= 2) {
        __syncthreads();
        if (column < k) {
            sum += sm[lane + k];
            sm[lane] = sum;
        }
    }
    __syncthreads();
    if (lane == 0)
        parts[blockIdx.x] = blockDim.x == 512 ? sum + sm[256] : sum;
}

KERNEL pad_wave(const float2 *x, float *out, int n, int width, int pitch, int channel) {
    INDEX;
    if (i < n) {
        float2 v = x[i];
        if (channel == -2) {
            out[width + i] = v.x;
            out[width + i + pitch] = v.y;
        } else {
            out[width + i] = channel == 0 ? v.x : channel == 1 ? v.y : (v.x + v.y) * .5f;
        }
    }
}

KERNEL stereo(const float *x, float2 *out, int phases, int periods, int count) {
    INDEX;
    if (i < count) {
        int j = (i % phases) * periods + i / phases;
        out[i] = make_float2(x[j], x[j + phases * periods]);
    }
}

KERNEL mel_windows(const float *x, float *out, int count, int periods, int valid) {
    INDEX;
    if (i >= 800 * 1024)
        return;
    int t = i / 1024, j = i % 1024, p = abs(t * 240 + j - 392);
    int n = max(960, count);
    if (p >= n)
        p = 2 * n - 2 - p;
    float v = t < valid && unsigned(p) < unsigned(count) ? x[(p % 80) * periods + p / 80] : 0.f;
    out[i] = v * hann_window(j, 1024);
}

KERNEL magnitude(const float2 *spec, float *mag, int frames) {
    INDEX;
    if (i < frames * 513) {
        float2 v = spec[i];
        mag[(i % 513) * frames + i / 513] = sqrtf(__fmul_rn(v.x, v.x) + __fmul_rn(v.y, v.y) + 1e-9f);
    }
}
KERNEL log_mel(const float *energy, B *out, int n) {
    INDEX;
    if (i < n)
        out[i] = (logf(fmaxf(energy[i], 1e-5f)) + 4.089994846f) * (1.f / 2.024227716f);
}

constexpr int N = 352800, F = 801 * 1025;
KERNEL analysis(const float2 *sources, float *frames, int count) {
    INDEX;
    if (i >= count)
        return;
    int ch = i / (2048 * 801), t = (i / 2048) % 801, j = i % 2048;
    int p = abs(t * 441 + j - 1024);
    if (p >= N)
        p = 2 * N - 2 - p;
    float2 v = sources[(ch / 2) * N + p];
    frames[i] = (ch % 2 ? v.y : v.x) * hann_window(j, 2048);
}
KERNEL pack_spectrum(const float2 *spec, B *out, int channels) {
    INDEX;
    if (i >= F * channels)
        return;
    float2 v = spec[i];
    int j = (i / F) * 2 * F + i % F;
    out[j] = v.x;
    out[j + F] = v.y;
}
// A warp owns a row of 128 or 192 channels. In the last 64 channels
// two half-warps each contribute two elements of the original four.
// Exchange the pairs before summing to retain RMSNorm's reduction order.
template <int D> __device__ __forceinline__ void spectral_rms(float (&x)[D / 32], const float *w) {
    float s = 0;
#pragma unroll
    for (int i = 0; i < 4; i++)
        s += x[i] * x[i];
    s = warp_sum(s);
    if constexpr (D == 192) {
        const int lane = threadIdx.x % 32;
        float t0 = x[4], t1 = x[5], u0 = __shfl_xor_sync(0xffffffff, t0, 16),
              u1 = __shfl_xor_sync(0xffffffff, t1, 16);
        float e = lane < 16 ? t0 : u0, o = lane < 16 ? t1 : u1, l = lane < 16 ? u0 : t0,
              h = lane < 16 ? u1 : t1;
        float r = ((e * e + o * o) + l * l) + h * h;
#pragma unroll
        for (int k = 8; k; k /= 2)
            r += __shfl_xor_sync(0xffffffff, r, k);
        s += r;
    }
    float inv = rsqrtf(s / float(D) + 1e-6f);
#pragma unroll
    for (int i = 0; i < D / 32; i++)
        x[i] = f(B(x[i] * inv * w[i]));
}
// The first spectral convolution has only four or eight input channels.
// Match the scalar cuDNN accumulation in (channel, height, width) order.
// A block reuses an 82-bin strip across all output channels and writes
// only after the bias and two independently rounded normalizations.
template <int D, int C>
__device__ __forceinline__ void spectrum_input(const B *__restrict__ x, const B *__restrict__ w,
                                               const B *__restrict__ bias, const B *__restrict__ scale,
                                               const B *__restrict__ scale2, B *__restrict__ out, int reused) {
    constexpr int H = 801, W = 1025, warps = 8, G = 10, L = 4, S = D / 32, P = warps * G,
                  tiles = (W + P - 1) / P;
    __shared__ float strip[L * 3][P + 2];
    __shared__ __align__(16) float weights[L * 9][D];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int frame = blockIdx.x / tiles, base = blockIdx.x % tiles * P;
    // Keep an extra frame at both ends of the gap for conv_out.
    int t = frame < 6 ? frame : frame + reused;
    float y[G][S] = {};
    for (int c = 0; c < C; c += L) {
        if (c)
            __syncthreads();
#pragma unroll
        for (int j = tid; j < L * 3 * (P + 2); j += warps * 32) {
            int r = j / (P + 2), tf = t + r % 3 - 1, u = j % (P + 2), q = base + u - 1;
            strip[r][u] = unsigned(q) < W && unsigned(tf) < H ? f(x[((c + r / 3) * H + tf) * W + q]) : 0;
        }
#pragma unroll
        for (int j = tid; j < L * 9 * D; j += warps * 32)
            weights[j / D][j % D] = f(w[c * 9 * D + j]);
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 9 * L; r++) {
            __align__(16) float z[S];
            *reinterpret_cast<float4 *>(z) = *reinterpret_cast<float4 *>(&weights[r][lane * 4]);
            if constexpr (D == 192)
                *reinterpret_cast<float2 *>(z + 4) =
                    *reinterpret_cast<float2 *>(&weights[r][128 + (lane % 16) * 4 + (lane / 16) * 2]);
#pragma unroll
            for (int i = 0; i < G; i++) {
                float v = strip[r / 3][warp * G + i + r % 3];
#pragma unroll
                for (int j = 0; j < S; j++)
                    y[i][j] += v * z[j];
            }
        }
    }
    float a[S], b[S], e[S];
#pragma unroll
    for (int j = 0; j < S; j++) {
        int u = j < 4 ? lane * 4 + j : 128 + (lane % 16) * 4 + (lane / 16) * 2 + j - 4;
        a[j] = f(bias[u]);
        b[j] = f(scale[u]);
        e[j] = f(scale2[u]);
    }
#pragma unroll
    for (int i = 0; i < G; i++) {
#pragma unroll
        for (int j = 0; j < S; j++)
            y[i][j] = f(B(f(B(y[i][j])) + a[j]));
        spectral_rms<D>(y[i], b);
        spectral_rms<D>(y[i], e);
        int pos = base + warp * G + i;
        if (pos < W) {
            B *dst = out + (frame * W + pos) * D;
            *reinterpret_cast<uint2 *>(dst + lane * 4) =
                make_uint2(pack(y[i][0], y[i][1]), pack(y[i][2], y[i][3]));
            if constexpr (D == 192)
                *reinterpret_cast<uint32_t *>(dst + 128 + (lane % 16) * 4 + (lane / 16) * 2) =
                    pack(y[i][4], y[i][5]);
        }
    }
}

KERNEL spectrum_small(const B *x, const B *w, const B *b, const B *a, const B *e, B *out, int reused) {
    spectrum_input<128, 4>(x, w, b, a, e, out, reused);
}
KERNEL spectrum_large(const B *x, const B *w, const B *b, const B *a, const B *e, B *out, int reused) {
    spectrum_input<192, 8>(x, w, b, a, e, out, reused);
}
KERNEL spectrum_dereverb(const B *x, const B *w, const B *b, const B *a, const B *e, B *out, int reused) {
    spectrum_input<192, 4>(x, w, b, a, e, out, reused);
}

// A 128-bin strip stages one input row and its two neighbours in
// frequency. All three horizontal offsets reuse that row. Filters arrive
// as [D/32, 3, 3, N, 32], with four zero channels for Dereverb.
template <int D, int N>
__device__ __forceinline__ void mask_stage(B *tile, const B *x, const B *w, int frame, int bin, int k) {
    int t = threadIdx.x, y = frame + k % 3 - 1, col = t % 4 * 8;
#pragma unroll
    for (int r = t / 4; r < 130; r += 32) {
        int f = bin + r - 1;
        int valid = unsigned(y) < gridDim.x / 9 && unsigned(f) < 1025 ? 16 : 0;
        auto src = x + (y * 1025 + f) * D + k / 3 * 32 + col;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem(tile + offset<32>(r, col))),
                     "l"(src), "r"(valid));
    }
#pragma unroll
    for (int i = t; i < 3 * N * 4; i += 128) {
        auto src = w + k * (3 * N * 32) + i * 8;
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem(tile + offset<32>(130 + i / 4, col))),
            "l"(src));
    }
    asm volatile("cp.async.commit_group;");
}

// Match the implicit GEMM's exact reduction: 32 input channels, then
// the nine spatial positions in raster order, then the next 32 channels.
template <int D, int Inputs, int Outputs>
__device__ __forceinline__ void apply_mask(const B *x, const B *w, const B *bias, const float2 *spec,
                                           float2 *out) {
    constexpr int C = Inputs * Outputs * 4, W = C == 4 ? 8 : C;
    __shared__ __align__(16) B tiles[2][(130 + 3 * W) * 32];
    int bin = blockIdx.x % 9 * 128, frame = blockIdx.x / 9;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float acc[2][W / 8][4] = {};
    mask_stage<D, W>(tiles[0], x, w, frame, bin, 0);
#pragma unroll 3
    for (int k = 0; k < D / 32 * 3; k++) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (k + 1 < D / 32 * 3)
            mask_stage<D, W>(tiles[1 - k % 2], x, w, frame, bin, k + 1);
        B *tile = tiles[k % 2];
#pragma unroll
        for (int dx = 0; dx < 3; dx++) {
#pragma unroll
            for (int p = 0; p < 32; p += 16) {
                uint32_t b[W / 4];
                int rb = 130 + dx * W + lane % 8 + (W == 16 ? lane / 16 * 8 : 0);
                auto bp = smem(tile + offset<32>(rb, p + (lane / 8 % 2) * 8));
                if constexpr (W == 16) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                                 : "r"(bp));
                } else {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b[0]), "=r"(b[1])
                                 : "r"(bp));
                }
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    uint32_t a[4];
                    int ra = warp * 32 + i * 16 + dx + lane % 16;
                    auto ap = smem(tile + offset<32>(ra, p + lane / 16 * 8));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                                 : "r"(ap));
#pragma unroll
                    for (int j = 0; j < W / 8; j++)
                        mma(acc[i][j], a, b + 2 * j);
                }
            }
        }
    }
    // A warp owns 32 complete masks. Round the convolution before
    // adding the BF16 bias, then multiply the complex FP32 spectra.
    __syncthreads();
    B *mask = tiles[0] + warp * 32 * C;
#pragma unroll
    for (int j = 0; j < W / 8; j++) {
        int col = j * 8 + lane % 4 * 2;
        if (col >= C)
            continue;
        B2 b = *reinterpret_cast<const B2 *>(bias + col);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            auto z = acc[i / 2][j] + i % 2 * 2;
            *reinterpret_cast<B2 *>(mask + (i * 8 + lane / 4) * C + col) =
                __hadd2(__floats2bfloat162_rn(z[0], z[1]), b);
        }
    }
    __syncwarp();
    int r = bin + threadIdx.x;
    if (r >= 1025)
        return;
    int t = frame * 1025 + r;
#pragma unroll
    for (int c = 0; c < 2; c++) {
#pragma unroll
        for (int o = 0; o < Outputs; o++) {
            float2 acc = make_float2(0, 0);
#pragma unroll
            for (int j = 0; j < Inputs; j++) {
                float2 v = spec[(j * 2 + c) * F + t];
                int idx = lane * C + (o * Inputs + j) * 2 + c;
                float a = f(mask[idx]), b = f(mask[idx + C / 2]);
                acc.x += v.x * a - v.y * b;
                acc.y += v.y * a + v.x * b;
            }
            out[(o * 2 + c) * F + t] = acc;
        }
    }
}
KERNEL mask_small(const B *x, const B *w, const B *b, const float2 *spec, float2 *y) {
    apply_mask<128, 1, 4>(x, w, b, spec, y);
}
KERNEL mask_large(const B *x, const B *w, const B *b, const float2 *spec, float2 *y) {
    apply_mask<192, 2, 2>(x, w, b, spec, y);
}
KERNEL mask_dereverb(const B *x, const B *w, const B *b, const float2 *spec, float2 *y) {
    apply_mask<192, 1, 1>(x, w, b, spec, y);
}
KERNEL synthesis(const float *frames, float2 *out, int count) {
    INDEX;
    if (i >= count)
        return;
    int t = i % N + 1024;
    float2 s = make_float2(0, 0);
    float weight = 0;
    for (int k = max(0, (t - 2048 + 441) / 441); k <= min(t / 441, 800); k++) {
        int p = t - k * 441;
        float w = hann_window(p, 2048);
        int idx = ((i / N) * 2 * 801 + k) * 2048 + p;
        // irfft normalizes before windowing. Moving the power of two
        // into the final division changes subnormal samples.
        s.x += __fmul_rn(w, __fmul_rn(frames[idx], 1.f / 2048.f));
        s.y += __fmul_rn(w, __fmul_rn(frames[idx + 801 * 2048], 1.f / 2048.f));
        weight += __fmul_rn(w, w);
    }
    out[i] = make_float2(s.x / weight, s.y / weight);
}
KERNEL refine(const float2 *mix, float2 *src, int first) {
    INDEX;
    if (i >= N)
        return;
    float2 m = mix[i];
    float2 a = first ? make_float2(0, 0) : src[i], b = first ? make_float2(0, 0) : src[N + i];
    float x = (m.x - (a.x + b.x)) * .5f, y = (m.y - (a.y + b.y)) * .5f;
    src[i] = make_float2(a.x + x, a.y + y);
    src[N + i] = make_float2(b.x + x, b.y + y);
}

// The next window can still change all samples beyond emit. Keep those
// partial sums in a ring. Copy finalized samples only once per track.
// The two FP32 operations must round separately, like the CPU reference.
KERNEL overlap(float2 *samples, float *pending, int begin, int count, int offset, int emit, int first,
               int last, int ramp) {
    INDEX;
    if (i >= count)
        return;
    int t = begin + i;
    float gain = 1.f;
    if (!first && t < ramp)
        gain = linspace(0.f, 1.f, t, ramp);
    else if (!last && t >= N - ramp)
        gain = linspace(0.f, 1.f, N - 1 - t, ramp);
    int pos = (offset + i) % N;
    float2 *accum = reinterpret_cast<float2 *>(pending);
    float *weights = pending + 2 * N;
    float2 v = samples[i], s = accum[pos];
    float w = weights[pos] + gain;
    s.x += __fmul_rn(v.x, gain);
    s.y += __fmul_rn(v.y, gain);
    if (i < emit) {
        samples[i] = make_float2(__fdiv_rn(s.x, w), __fdiv_rn(s.y, w));
        s = make_float2(0, 0);
        w = 0.f;
    }
    accum[pos] = s;
    weights[pos] = w;
}
