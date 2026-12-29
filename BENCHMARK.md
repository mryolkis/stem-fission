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

The `--sweep` option adds 123 more cases.

| Inputs | Model | Cases | WAVs |
| --- | --- | ---: | ---: |
| 25 lengths from 1 to 529,200 frames and 11 sample rates from 8 to 192 kHz | Small | 36 | 144 |
| Requesting `other` followed by `vocals` at 48 kHz and at four encoder boundaries | Small | 5 | 10 |
| Different lengths and rates, including four stereo pairs with nearly equal channel energy | Dereverb | 18 | 36 |
| Vocals only, including encoder boundaries | Large | 14 | 14 |
| 16-, 24- and 32-bit PCM, full-window impulses, silence, negative zero, very quiet signals, a short 48 kHz input, opposite phases, a constant signal and a silent channel | All three | 33 | 110 |
| First reusable span boundary and 75% overlap | Small | 4 | 16 |
| Final window shifted by 440, 441, 442 and 176,841 samples | Dereverb | 4 | 8 |
| Vocals at highest quality with 1, 176,400 and 352,801 frames | Large | 3 | 3 |
| Streaming CPU resampling at 48 kHz, 1,536,321 frames | Small, Dereverb | 2 | 5 |
| CPU input and GPU output filtering at 192 and 96 kHz | Small, Dereverb | 2 | 4 |
| A long pause between two clips with `other` and `vocals` selected | Small | 1 | 2 |
| Isolated impulse at an STFT boundary, vocals at `high` | Large | 1 | 1 |

**413 of 413 WAV files matched byte for byte.** The 141 cases covered 184,598,056 float32 values. Inputs with 504, 512, 1,024 and 1,032 tokens exercised the switch between cuBLASLt and the fused encoder projections.

### Additional checks

- The [Rust CUDA tests](tests/cuda.rs) verify 20 reference SHA-256 digests of output PCM for 48 kHz impulses and a full 44.1 kHz window. They cover cancellation before GPU upload and reuse of the same input after cancellation with an unfinished overlap.
- The CLI, GUI and DLL contain the same CUDA image with SM 8.9 machine code and compute_80 PTX. Its SHA-256 in the tested Windows build is `12b479d339289bf960d9f92defcfcb5f20cf3a86aa349756bee1942c70919f99`.
- The [resampler](src/gpu/audio.rs) passed all 14 reference SHA-256 checks in `resample_bits`, including very quiet signals and splits within filter periods. A separate test checked automatic selection against whole-recording GPU resampling in 1,974 cases. Streaming was active in 1,476 of these. An additional direct comparison used torchaudio for 658 cases from the full set. All 5,450,320,012 float32 values matched.
- Reconstruction after the inverse FFT was tested with amplitudes down to 2⁻¹³⁰. Normalization precedes multiplication by the window function to preserve subnormal values.
- Partial blocks in the new attention, projection, normalization, convolution and masking kernels passed NVIDIA Compute Sanitizer memcheck, initcheck, synccheck and racecheck. All three models also passed initcheck on an eight-second WAV. The streaming Dereverb path also passed initcheck with 3,072,003 frames at 96 kHz. Both outputs matched the reference bit for bit.
- The [C test](tests/ffi.c) checks buffer size, cancellation after several windows, preservation of the output buffer on cancellation and reuse of the handle. Direct writes and the callback path produced identical bits at 48 kHz. The [C example](examples/separate.c) wrote four WAVs identical to the reference.
- A further 42 C ABI cases matched PyTorch bit for bit on identical input PCM, covering 58,714,482 float32 values. A separate batch test of WAV, FLAC, MP3, Vorbis and AAC matched all 20 output WAVs against `b6d75e7`.
- Further PCM checks covered 94 inputs at different sample rates near the 16 s and 32 s thresholds, 19 cases with silence, pauses and subnormal values and 37 inputs with impulses at boundaries.
- The fallback path was exercised by changing the calling thread’s MXCSR flush-to-zero, denormals-are-zero and rounding modes. All four stems matched the reference digest across eight Small calls at 48 kHz (1,536,321 frames).

These results apply to the inputs and environment above. The GPU architecture, library builds, PyTorch math settings and input decoder can all change the result. In particular, the reference uses TorchCodec for compressed formats, while Rust uses Symphonia. To test the model independently of the decoder, use the same PCM array or an identical WAV file.

## Reproducing the tests

Only the GPU tests need weights and CUDA libraries. Rust tests use fixed SHA-256 digests of output samples. The Python script recomputes the reference from a local checkout in the [test environment](README.md#verifying-accuracy-and-speed).

```powershell
cargo build --release --locked
cargo test --release --locked -- --ignored
python tests/parity.py ../stem-fission-reference --sweep
```

## Performance against PyTorch

The Rust implementation ran 1.72–2.51× faster across the 12 configurations. For Large with all four stems, `medium` was the only setting faster than real time on this input.

Both implementations used the same eight-second, 44,100 Hz stereo signal from [examples/bench.rs](examples/bench.rs). The SHA-256 of the interleaved LR float32 bytes was `d64378b4b3ed3f00832425f2a36e11cf35c2a68b8380f4f9e4f5d197d7ac0bdf`. The [benchmark script](tests/benchmark.py) runs PyTorch first, then the native DLL, with weights already loaded. Each series starts with a warm-up. Times are medians of nine runs for `medium` and three runs for `high` and `highest`.

| Model | Stems | Quality | PyTorch | Rust via C ABI | Speedup | Rust vs. real time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `v1-Small` | all four | medium | 0.4948 s | 0.2221 s | 2.23× | 36.02× |
| `v1-Small` | all four | high | 0.4933 s | 0.2334 s | 2.11× | 34.28× |
| `v1-Small` | all four | highest | 0.9839 s | 0.3927 s | 2.51× | 20.37× |
| `v1-Large` | vocals only | medium | 1.9771 s | 1.0455 s | 1.89× | 7.65× |
| `v1-Large` | vocals only | high | 5.5998 s | 2.9588 s | 1.89× | 2.70× |
| `v1-Large` | vocals only | highest | 11.2811 s | 6.0465 s | 1.87× | 1.32× |
| `v1-Large` | all four | medium | 5.6324 s | 2.9394 s | 1.92× | 2.72× |
| `v1-Large` | all four | high | 16.5774 s | 8.6780 s | 1.91× | 0.92× |
| `v1-Large` | all four | highest | 34.3346 s | 17.5332 s | 1.96× | 0.46× |
| `dereverb-v1-Large` | both | medium | 1.0460 s | 0.5678 s | 1.84× | 14.09× |
| `dereverb-v1-Large` | both | high | 1.0484 s | 0.5674 s | 1.85× | 14.10× |
| `dereverb-v1-Large` | both | highest | 1.0547 s | 0.6144 s | 1.72× | 13.02× |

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

## Effect of the optimizations

Both DLLs were release builds with the same toolchain. The baseline DLL from `b6d75e7` had SHA-256 `ecb23f854a4e378c3641bb64b73d7a67f55a547b5db3c97a5ddc595c4a6aeed6`. The optimized DLL had SHA-256 `905eba5fa586b26caedee553fc9e174a87e2223386675ffafd9f9514ed1ff4cb`.

For `medium`, both versions processed the same eight-second input. Each launch used a separate process with one model loaded. Only the second `sf_separate` call was timed. The table shows medians of 12 pairs with alternating launch order. Every output bit was checked against PyTorch outside the timed interval. The optimized version won 12 out of 12 pairs for Small and both Large configurations and 10 out of 12 for Dereverb.

| Model | Before | After | Time saved |
| --- | ---: | ---: | ---: |
| Small, all stems | 0.2345 s | 0.2083 s | 11.2% |
| Large, vocals | 1.0911 s | 1.0302 s | 5.6% |
| Large, all stems | 3.0842 s | 2.8970 s | 6.1% |
| Dereverb, both stems | 0.5907 s | 0.5816 s | 1.5% |

A separate comparison kept both DLLs and models resident in the same process, alternating call order after warm-up. These medians cover 12 pairs at `medium` and four pairs at `highest`.

| Model | medium before | medium after | highest before | highest after |
| --- | ---: | ---: | ---: | ---: |
| Small, all stems | 0.2383 s | 0.2136 s | 0.4618 s | 0.3896 s |
| Large, vocals | 1.1048 s | 1.0475 s | 6.1945 s | 5.7553 s |
| Large, all stems | 3.1192 s | 2.9296 s | 18.3553 s | 17.1252 s |
| Dereverb, both stems | 0.5717 s | 0.5621 s | 0.5740 s | 0.5610 s |

One run with an intermediate build and both models loaded went the other way. For Large with all stems at `medium`, median time rose from 3.7618 to 4.0460 s. In a repeat of 24 pairs with load order reversed it fell from 3.2275 s to 3.0480 s. Neither series is included in the tables. Small differences are sensitive to background load.

A longer 48 kHz stereo test (1,536,321 frames) included resampling at `medium`. The input was white noise from NumPy (`default_rng(42)`, `standard_normal((1536321, 2))`, converted to float32 and scaled by 0.0625). These medians cover six pairs for Small and 12 pairs for Dereverb. Every PCM bit matched PyTorch.

| Model | Before | After | Time saved |
| --- | ---: | ---: | ---: |
| Small, all stems | 1.2694 s | 1.1297 s | 11.0% |
| Dereverb, both stems | 4.5991 s | 4.5003 s | 2.1% |

### Startup and file processing

Some cuDNN and cuBLASLt initialization now runs while loading the model. The table separates model creation from total latency between entry to `sf_create` and return of the first `sf_separate` result. Times are medians of six fresh processes per version, alternating order, for the eight-second input at `medium`. Weights were in the filesystem cache. For Small, moving some work into model creation added 60 ms to that step while reducing time to first result by 122 ms. Python startup and DLL loading are excluded.

| Model | Create before | Create after | First result before | First result after |
| --- | ---: | ---: | ---: | ---: |
| Small, all stems | 0.543 s | 0.604 s | 0.974 s | 0.852 s |
| Large, vocals | 0.768 s | 0.777 s | 2.062 s | 1.865 s |
| Large, all stems | 0.864 s | 0.868 s | 4.138 s | 3.803 s |
| Dereverb, both stems | 0.763 s | 0.768 s | 1.528 s | 1.376 s |

The batch CLI test timed two three-minute 44.1 kHz stereo recordings (MP3 and FLAC) from process startup through writing eight WAVs. With Small at `medium`, the medians of six pairs were 13.171 s and 11.792 s. All eight WAVs matched PyTorch when given the same decoded samples.

### GPU memory

Reusing spectral features costs additional GPU memory. The table shows peak simultaneous active allocations from CUDA Memory Usage events in Nsight Systems on the eight-second input at `medium`. Each version ran separately with one warm-up and two repetitions. The last row shows `highest` with a warm-up and one repetition. The CUDA pool may reserve additional memory. The figures exclude the driver, desktop and other processes.

| Model | Before, MiB | After, MiB |
| --- | ---: | ---: |
| Small, all stems | 1198.7 | 1235.3 |
| Large, vocals | 2385.0 | 2482.7 |
| Large, all stems | 2640.8 | 2934.0 |
| Dereverb, both stems | 2380.4 | 2380.4 |
| Large, all stems (`highest`) | 2640.8 | 3084.0 |

Timings depend on GPU clock speed, desktop activity and the filesystem cache. Nsight Compute hardware counters were unavailable on this machine. Kernel comparisons used CUDA Events and Nsight Systems traces.

## How the CPU and GPU share work

On long 48 kHz recordings the GPU starts the first window. The CPU then prepares incoming samples, converts finished stems back to the original rate and writes them to memory or temporary WAVs. At 192 kHz the CPU prepares the input and the GPU filters the output before transfer. The network runs on the GPU in both cases. The release DLL contains eight `vfmadd231ps` instructions with YMM registers in the CPU filter loop `fir_tail`. They vectorize over eight output phases while preserving tap order.

### Long recordings

The [benchmark](tests/benchmark.py) with `--stream` uses stereo noise from NumPy, 95 seconds plus 11 frames at each rate. The seed for `default_rng` is the rate plus the frame count. Values are converted to float32 and scaled by 0.0625. The table shows medians of six runs after warm-up for Small with all four stems at `medium`. Every result was checked bit for bit against PyTorch.

| Rate | PyTorch | DLL | Speedup | Real-time factor |
| --- | ---: | ---: | ---: | ---: |
| 48 kHz | 6.4170 s | 2.9329 s | 2.19× | 32.39× |
| 192 kHz | 6.5513 s | 3.0053 s | 2.18× | 31.61× |

```powershell
python tests/benchmark.py ../stem-fission-reference --stream --runs 6
```

On the same inputs, a separate native comparison alternated call order across six pairs. The last two columns show the observed process working-set peak in MiB during the first `sf_separate` call. Memory was measured separately in fresh processes with weights loaded and input and output buffers already touched. Periodic Windows samples can miss brief peaks.

| Rate | Before | After | Time saved | Peak RAM before, MiB | Peak RAM after, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 kHz | 3.2094 s | 2.9548 s | 7.9% | 1124.2 | 969.6 |
| 192 kHz | 3.4389 s | 3.0422 s | 11.5% | 2065.1 | 1526.3 |

Before the call, the process using the optimized DLL already had a working set about 336 MiB larger. For example, at 192 kHz the initial figures were 1070.9 MiB for the baseline and 1407.4 MiB for the optimized version. The table therefore compares absolute peaks.

### Isolating the resampling change

A test DLL built from the same source switched resampling paths in one process, keeping the network kernels fixed. The first path resampled the entire recording on the GPU. The second used the distribution chosen for release. Each median covers 12 runs per path after warm-up, varying the order. The paired percentage is the median of within-pair savings and can differ from the ratio of the two medians. The output PCM SHA-256 digests matched for every path.

| Input | Whole-recording GPU | Shared | Paired saving | Faster pairs out of 12 |
| --- | ---: | ---: | ---: | ---: |
| Small, 95 s, 48 kHz | 3.0487 s | 3.0045 s | 2.45% | 12 |
| Small, 95 s, 192 kHz | 3.2978 s | 3.1223 s | 5.47% | 12 |
| Dereverb, 32 s, 48 kHz | 4.6969 s | 4.6824 s | 0.51% | 7 |

For Small at 48 kHz, output filtering on the CPU accounts for most of the gain. Offloading only the output also won all 12 pairs against full GPU resampling, with a median paired saving of 2.08%. The additional effect of moving the input was smaller than run-to-run variation.

At 192 kHz, streaming the output on the GPU while retaining whole-recording GPU input filtering saved a median 3.94% within pairs relative to processing both directions in full. With GPU output streaming enabled, moving the input filtering to the CPU saved a further 1.10% and won 11 of 12 pairs. For Dereverb at 48 kHz, the difference was comparable to run-to-run variation.

### Overlap

For Small at `medium`, an instrumented Nsight Systems run marked CPU input preparation and processing of the previous block. Two runs after warm-up measured 4.50–4.72 ms of this work for 32 s at 44.1 kHz and 44.27–47.31 ms for 32.007 s at 48 kHz. In the latter case GPU kernels overlapped 98.36–98.37% of this CPU work. Across both inputs, kernels ran for 96.89–97.11% of the interval from the first window upload to the final flush. Preparation before the first window is excluded.

On the 95 s inputs at 48 and 192 kHz, `nvidia-smi` reported average device utilization of 96.3% and 93.6%, respectively, during six DLL calls per input. The median was 99% at both rates. At 48 kHz, 17 out of 87 polls showed 100%, as did 14 out of 88 at 192 kHz. Excluding the first second of every call, the means were 99.17% and 99.12%. The poll interval was 200 ms. The readings include desktop activity and the device sampling interval can overlap the gap before each call.

For the same calls, process CPU time divided by wall time was 1.02 and 0.98. These ratios are average logical processor equivalents over the full call. Short parallel CPU phases alternate with waiting on the GPU.

The SM 8.9 code contains `HMMA.16816.F32.BF16` instructions in 35 custom kernels. Their launches accounted for 71.3–72.5% of total kernel time in the five eight-second GPU-memory traces. These are whole-kernel durations, including loads and scalar instructions. They do not measure Tensor Core occupancy. cuBLASLt kernels are excluded from the numerator.

In an isolated CUDA Events benchmark using the same SM 8.9 binary, `ff512` (8,832 rows) and `ff384` (11,776 rows) reached 59.89 and 58.73 TFLOP/s. The best median in a separate loop issuing BF16 MMA with FP32 accumulation was 66.01 TFLOP/s. The calculation counts 2 × M × N × K operations per matrix multiplication. These figures apply only to individual kernels.

Running a sample 8,832 × 512 × 2,048 linear layer on 16 CPU threads of the Ryzen 7 5700X took 34.15 ms with FP32 inputs ready, versus 0.408 ms on the GPU. Even after rounding to BF16, 5,426 of 18,087,936 values differed. Matrix operations therefore stay on the GPU.

### When the streaming filter is used

Rates are in Hz. Duration is based on the frame count after conversion to 44,100 Hz.

| Path | Minimum | Original sample rate, Hz |
| --- | ---: | --- |
| CPU input | 32 s | 9600, 12000, 24000, 48000, 88200, 96000, 176400, 192000, 384000 |
| CPU output | 32 s | 8000, 12000, 16000, 24000, 48000 |
| GPU output | 16 s | 9600, 11025, 22050, 32000, 37800, 64000, 96000, 176400, 192000, 384000 |

Streaming paths require SM 8.9 and a check of the selected cuDNN engine. The CPU path needs Windows x64, AVX2 and FMA, at least four available logical processors, round-to-nearest and subnormal support. It requires engine 28, also checked on the first input window for input filtering. GPU output needs the same engine (28, 48 or 53) for the whole recording and the block. Each direction falls back to whole-recording GPU processing if its conditions fail. At 44,100 Hz this resampling step is unnecessary.

## What affects accuracy and speed

- [Runtime libraries](src/gpu/runtime.rs) are pinned by SHA-256. Windows uses cuBLASLt 13.0.0.19, cuFFT 12.0.0.15 and cuDNN 9.19.0.56. The [linear layers](src/gpu/linear.rs) use the reference cuBLASLt workspace limit. Changing it can affect the reduction order and where rounding occurs.
- [Projections](src/gpu/projection.cuh) use BF16 Tensor Core operations with FP32 accumulation. The encoder uses 64 × 128 tiles and the separator 128 × 64. Small combines time downsampling and upsampling with projection and normalization. The encoder fuses residual addition into the next LayerNorm.
- The [encoder](src/gpu/encoder.rs) uses fused SwiGLU projections at 512 tokens and above and fused QKV projections above 1,024 tokens. Shorter inputs keep cuBLASLt because changing the reduction order affects low bits.
- [Attention](src/gpu/attention.cuh) performs both matrix multiplications in BF16 with FP32 accumulation. Loading keys and values via `cp.async` overlaps with computation. The kernel avoids materializing the full attention matrix. Its softmax evaluation order matches PyTorch on this machine.
- The [separator](src/gpu/separator.rs) groups independent sequences. For the 2,048-wide GELU layer in Large, the intermediate buffer uses 34.5 MiB instead of 801 MiB. cuBLASLt algorithm selection uses the original matrix shape. A single lookup table covers all BF16 inputs to GELU.
- On the first pass, the [separator](src/gpu/separator.rs) reuses the spectral branch across consecutive windows only if the shift is a multiple of 441 samples and all five STFT frames needed by the two convolutions lie fully inside both windows. Large recomputes these features for refinement passes because their inputs change. The cache belongs to one recording.
- The final layer computes only attention queries needed for real samples, keeping all keys and values. The retained interval includes the convolution and inverse STFT margins. Smaller tensors could change cuDNN’s accumulation order, so custom 3 × 3 spectral convolutions keep this order fixed. cuFFT plan dimensions are unchanged.
- The [CUDA kernels](src/gpu/kernels.cu) fuse input convolution with normalization and output convolution with complex masking. The device accumulates windows in order in a ring buffer. Only finalized samples are copied back to the CPU. Multiplication, addition and division round separately.
- The [audio pipeline](src/gpu/audio.rs) uses cuDNN convolutions, cuFFT plans and FP32 matrix multiplication for the mel spectrum. Convolution and linear plans are reused for matching shapes.
- The [loader](src/weights.rs) verifies all parts of each file in parallel while packing weights into BF16. CUDA context creation overlaps with library verification. GPU upload begins after the corresponding file has been verified. The CPU prepares cuDNN and cuBLASLt during upload. Large and Dereverb reuse pinned staging buffers for large matrices.
- During [file processing](src/lib.rs) the CPU decodes the first recording while loading the model and prepares the next one during inference. After resampling, the CPU computes the residual in one memory pass, preserving the original addition order.
