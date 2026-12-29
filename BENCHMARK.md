# Bitwise accuracy and performance on the RTX 4070

**English** | [Русский](BENCHMARK.ru.md) | [User guide](README.md)

The test machine ran Windows x64 on a Ryzen 7 5700X and a GeForce RTX 4070 with 12 GiB of VRAM (SM 8.9, driver 617.14). The GPU also drove the desktop. Clock speeds and power limits were left at their defaults. The release build used Rust 1.101.0 and nvcc 13.2.51.

## Reference and scope

The reference was the unmodified [Meta Stem Fission revision 68b464e](https://github.com/facebookresearch/stem-fission/tree/68b464ecb92f6d6b60747e52a46279b77e401db5), running PyTorch and torchaudio 2.11.0+cu130 in the default CUDA BF16 mode on the same GPU. Both implementations used the same [official weights](https://huggingface.co/facebook/stem-fission/tree/ae009a93ae9a4eeecc05568b55ce9f13056ca335).

The [comparison script](tests/parity.py) generates the inputs, runs the CLI and calls the reference `StemSeparator.separate`. It checks the stem names and then every byte of the WAV files, including headers and all float32 bits, down to the sign of zero. It applies no time alignment, normalization, rounding or error tolerance.

| Model | Quality | Stems | Identical WAVs |
| --- | --- | --- | ---: |
| `v1-Small` | medium, high, highest | vocals, drums, bass, other | 24/24 |
| `v1-Large` | medium, high, highest | vocals, drums, bass, other | 24/24 |
| `dereverb-v1-Large` | medium, high, highest | vocals, reverb | 12/12 |

Each model and quality combination used two recordings. The first was a 48 kHz stereo signal with 48,001 frames and an impulse of `[0.35, -0.5]` every 127 frames. The second was 573,437 frames of mono noise at 44.1 kHz, long enough to trigger reflection padding even at 75% overlap. These 18 cases covered 37,286,280 float32 values.

The `--sweep` option adds 106 more cases.

| Inputs | Model | Cases | WAVs |
| --- | --- | ---: | ---: |
| 25 lengths from 1 to 529,200 frames and 11 sample rates from 8 to 192 kHz | Small | 36 | 144 |
| Requesting `other` followed by `vocals` at 48 kHz and at four encoder boundaries | Small | 5 | 10 |
| Different lengths and rates, including four stereo pairs with nearly equal channel energy | Dereverb | 18 | 36 |
| Vocals only, including encoder boundaries | Large | 14 | 14 |
| 16-, 24- and 32-bit PCM, full-window impulses, silence, negative zero, very quiet signals, a short 48 kHz input, opposite phases, a constant signal and a silent channel | All three | 33 | 110 |

**374 of 374 WAV files matched byte for byte.** The 124 cases covered 112,173,006 float32 values. Inputs with 504, 512, 1,024 and 1,032 tokens exercised the switch between cuBLASLt and the fused encoder projections.

### Additional checks

- With the Windows GPUI app in both languages, Small at `medium` produced four WAVs identical to the reference. Tests covered switching language during a job, preventing overwrites and cancellation.
- A longer 48 kHz stereo signal (1,536,321 frames) was tested with Small at `medium` and `highest`, Dereverb at `highest` and Large vocals at `highest`. All 11 WAVs and 33,799,062 float32 values matched exactly. This run preceded the Rust upgrade.
- The [Rust CUDA tests](tests/cuda.rs) verify 20 reference SHA-256 digests of output PCM for 48 kHz impulses and a full 44.1 kHz window. They cover cancellation before GPU upload and reuse of the same input after cancellation with an unfinished overlap.
- After cleanup and the move to Rust 1.101.0, the CLI passed all 374 WAV comparisons again. The CLI, GUI and DLL contain the same CUDA image with SM 8.9 machine code and compute_80 PTX. Its SHA-256 in the tested Windows build is `bae4d87fe94664b27e66832484eafff0342262d43e2039b04141e817b5a582de`.
- Before comparing complete WAV files, the [resampler](src/gpu/audio.rs) was tested separately in both directions between 44.1 kHz and 54 sample rates. All 1,709,967,854 float32 values matched across 1,886 comparisons with torchaudio. Six regression cases are in `resample_bits`. Convolution shapes matter for long inputs. Even splitting a signal into equal parts could change the cuDNN algorithm. At rates other than 44.1 kHz, the entire signal is held in GPU memory during resampling.
- Reconstruction after the inverse FFT was tested with amplitudes down to 2⁻¹³⁰. Normalization precedes multiplication by the window function to preserve subnormal values.
- Tests exercised partial blocks and boundary shapes for attention, projections, normalization, convolution, transposition, channel selection and overlap-add. NVIDIA Compute Sanitizer reported no errors in memcheck, initcheck, synccheck or racecheck.
- Across the C ABI, all ten outputs on a stereo impulse input and five outputs requested in a specific order matched the reference SHA-256 digests. The [C example](examples/separate.c) also produced four identical WAVs. The [C test](tests/ffi.c) covers cancellation, buffer sizes and a repeated call.

These results apply to the inputs and environment above. The GPU architecture, library builds, PyTorch math settings and input decoder can all change the result. In particular, the reference uses TorchCodec for compressed formats, while Rust uses Symphonia. To test the model independently of the decoder, use the same PCM array or an identical WAV file.

## Reproducing the tests

Only the GPU tests need weights and CUDA libraries. Rust tests use fixed SHA-256 digests of output samples. The Python script recomputes the reference from a local checkout in the [test environment](README.md#verifying-accuracy-and-speed).

```powershell
cargo build --release --locked
cargo test --release --locked -- --ignored
python tests/parity.py ../stem-fission-reference --sweep
```

## Performance against PyTorch

The Rust implementation ran 1.79–2.12× faster across the 12 configurations. For Large with all four stems, `medium` was the only setting faster than real time on this input.

Both implementations used the same eight-second, 44,100 Hz stereo signal from [examples/bench.rs](examples/bench.rs). The SHA-256 of the interleaved LR float32 bytes was `d64378b4b3ed3f00832425f2a36e11cf35c2a68b8380f4f9e4f5d197d7ac0bdf`. The [benchmark script](tests/benchmark.py) alternates between implementations with weights already loaded. Each series starts with a warm-up. Times are medians of nine runs for `medium` and three runs for `high` and `highest`.

| Model | Stems | Quality | PyTorch | Rust via C ABI | Speedup | Rust vs. real time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `v1-Small` | all four | medium | 0.5170 s | 0.2556 s | 2.02× | 31.30× |
| `v1-Small` | all four | high | 0.5342 s | 0.2582 s | 2.07× | 30.98× |
| `v1-Small` | all four | highest | 1.0117 s | 0.4775 s | 2.12× | 16.75× |
| `v1-Large` | vocals only | medium | 2.2338 s | 1.1297 s | 1.98× | 7.08× |
| `v1-Large` | vocals only | high | 5.9100 s | 3.2485 s | 1.82× | 2.46× |
| `v1-Large` | vocals only | highest | 13.5337 s | 6.3991 s | 2.11× | 1.25× |
| `v1-Large` | all four | medium | 5.9391 s | 3.3192 s | 1.79× | 2.41× |
| `v1-Large` | all four | high | 17.4952 s | 9.5569 s | 1.83× | 0.84× |
| `v1-Large` | all four | highest | 34.4837 s | 19.3132 s | 1.79× | 0.41× |
| `dereverb-v1-Large` | both | medium | 1.1579 s | 0.6345 s | 1.82× | 12.61× |
| `dereverb-v1-Large` | both | high | 1.0897 s | 0.5982 s | 1.82× | 13.37× |
| `dereverb-v1-Large` | both | highest | 1.0890 s | 0.5992 s | 1.82× | 13.35× |

The PyTorch timer starts at entry to `StemSeparator.separate` and ends after CUDA synchronization. The Rust timer covers the `sf_separate` call from Python via ctypes until the output buffer is filled. Timings include GPU transfers, overlap-add and returning PCM to system memory. They exclude loading weights, decoding and disk writes. After every call, outside the timed interval, the script checked stem order and every PCM bit against the first PyTorch result. All 33 stems across 12 configurations matched on every run, including warm-up.

For an input of exactly eight seconds, Small and Large process two windows at `medium` and `high` and four at `highest`. Dereverb processes one window at all three settings on this signal. For longer recordings the number of windows depends on boundary handling. The `other` stem in Large requires all three networks. Large uses three passes per network at `high` and `highest`. The `highest` setting also halves the hop length.

```powershell
cargo build --release --locked --lib --example bench
python tests/benchmark.py ../stem-fission-reference
python tests/benchmark.py ../stem-fission-reference --quality high --runs 3
python tests/benchmark.py ../stem-fission-reference --quality highest --runs 3

cargo run --release --locked --example bench -- --model v1-Small --runs 9
cargo run --release --locked --example bench -- --model v1-Large --stems vocals --runs 9
cargo run --release --locked --example bench -- --model dereverb-v1-Large --runs 9
```

The PyTorch measurements preceded the last formatting change to the GPU name in the console. The DLL digests below identify the binaries used for the native comparison. App localization followed those measurements.

## Effect of the optimizations

Both versions in this comparison use native inference. The previous Windows DLL had SHA-256 `00101e9642fdb7d53c52b634f776f09708859cc052d86c9cfbccd5375d7c316f`. The optimized DLL used for these measurements had SHA-256 `3aa1cbaeefa0d05cfc43cf7e07aa4e12b6ac0e80a0d72d8e8b9e6851719ff324`.

For `sf_separate`, both models were loaded at the same time. The table shows medians of eight runs after warm-up with the same eight-second input at `medium`. The call order alternated in each pair. The benchmark checked every result against the reference PCM outside the timed interval.

| Model | Before | After | Time saved |
| --- | ---: | ---: | ---: |
| Small, all stems | 0.3064 s | 0.2431 s | 20.7% |
| Large, vocals | 1.3196 s | 1.1727 s | 11.1% |
| Large, all stems | 3.5968 s | 3.1923 s | 11.2% |
| Dereverb, both stems | 0.6532 s | 0.5921 s | 9.4% |

For a 48 kHz stereo input of 1,536,321 frames (32.007 seconds), the median of six Small runs at `medium` with all four stems fell from 1.6665 s to 1.2992 s. The input was white noise from NumPy (`default_rng(42)`, `standard_normal((1536321, 2))`, converted to float32 and scaled by 0.0625). Every output bit matched PyTorch.

For `sf_create`, the timer starts at the function call and ends when the model handle returns. The table shows medians of four launches per version in separate processes with alternating order. Weights and DLLs were already in the filesystem cache. Python startup, loading the Rust DLL and the first separation are excluded.

| Model | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Small, all stems | 2.514 s | 0.630 s | 3.99× |
| Large, vocals | 4.494 s | 0.850 s | 5.29× |
| Large, all stems | 5.046 s | 1.050 s | 4.81× |
| Dereverb, both stems | 5.006 s | 0.950 s | 5.27× |

Memory profiling took place during optimization, before the final code cleanup and Rust upgrade. Peaks were computed from CUDA Memory Usage events in Nsight Systems. Each version ran separately with one model, a warm-up and one measured run on the same input. The table shows peak simultaneous active allocations. The CUDA pool may reserve additional memory. The driver, desktop and other processes also use VRAM.

| Model | Before, MiB | After, MiB | Reduction |
| --- | ---: | ---: | ---: |
| Small, all stems | 2096 | 1199 | 42.8% |
| Large, vocals | 3811 | 2385 | 37.4% |
| Large, all stems | 4058 | 2641 | 34.9% |
| Dereverb, both stems | 3801 | 2380 | 37.4% |

Timings depend on GPU clock speed, desktop activity and the filesystem cache. Nsight Compute hardware counters were unavailable on this machine. Kernel comparisons used CUDA Events and Nsight Systems traces.

## What affects accuracy and speed

- [Runtime libraries](src/gpu/runtime.rs) are pinned by SHA-256. Windows uses cuBLASLt 13.0.0.19, cuFFT 12.0.0.15 and cuDNN 9.19.0.56. The [linear layers](src/gpu/linear.rs) use the reference cuBLASLt workspace limit. Changing it can affect the reduction order and where rounding occurs.
- [Projection kernels](src/gpu/projection.cuh) use Tensor Cores with FP32 accumulation. Fused operations include QKV with rotary embeddings, gate computations and projections with activations. One block computes the attention output, residual and RMSNorm for 64 rows. Two shared-memory buffers overlap loading the next tile with multiplying the current one.
- The [encoder](src/gpu/encoder.rs) uses fused SwiGLU projections at 512 tokens and above and fused QKV projections above 1,024 tokens. Shorter inputs keep cuBLASLt because changing the reduction order affects low bits.
- [Attention](src/gpu/attention.cuh) performs both matrix multiplications in BF16 with FP32 accumulation. Loading keys and values via `cp.async` overlaps with computation. The kernel avoids materializing the full attention matrix. Its softmax evaluation order matches PyTorch on this machine.
- The [separator](src/gpu/separator.rs) groups independent sequences. For the 2,048-wide GELU layer in Large, the intermediate buffer uses 34.5 MiB instead of 801 MiB. cuBLASLt algorithm selection uses the original matrix shape. A single lookup table covers all BF16 inputs to GELU.
- The [CUDA kernels](src/gpu/kernels.cu) fuse input convolution with normalization and output convolution with complex masking. The device accumulates windows in order in a ring buffer. Only finalized samples are copied back to the CPU. Multiplication, addition and division round separately.
- The [audio pipeline](src/gpu/audio.rs) uses cuDNN convolutions, cuFFT plans and FP32 matrix multiplication for the mel spectrum. Convolution and linear plans are reused for matching shapes.
- The [loader](src/weights.rs) verifies all parts of each file in parallel while packing weights into BF16. CUDA context creation overlaps with library verification. GPU upload begins after the corresponding file has been verified.
