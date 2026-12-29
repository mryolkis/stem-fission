# Stem Fission in Rust

**English** | [Русский](README.ru.md)

Separate audio into vocals, drums, bass and other instruments, or remove reverb from an isolated vocal. The GPUI desktop app, command line and C ABI share one native Rust and CUDA implementation of [Meta Stem Fission](https://github.com/facebookresearch/stem-fission/tree/68b464ecb92f6d6b60747e52a46279b77e401db5). Audio stays on your computer. Running the program requires no Python, PyTorch, LibTorch or FFmpeg.

On an RTX 4070, all three models were tested against the original implementation with PyTorch 2.11.0+cu130 at `medium`, `high` and `highest` quality. **All 413 WAV files matched byte for byte** across 141 cases and 184,598,056 float32 values. On an eight-second input the Rust implementation ran 1.72–2.51× faster than PyTorch. See [measurements, test coverage and limitations](BENCHMARK.md).

## Getting started on Windows

Download [stem-fission-windows-x64.zip](https://github.com/mryolkis/stem-fission/releases/latest/download/stem-fission-windows-x64.zip) and extract it. The archive contains the desktop app, the CLI, the C ABI DLL and its MSVC import library. [All releases](https://github.com/mryolkis/stem-fission/releases)

1. Open **stem-fission-gui.exe**. Drop audio files into the window or click **Choose files**.
2. Select the model, quality, stems and output folder. **Weights folder** lets you select a local model directory.
3. Click **Separate**, then **Open folder** when the job finishes. The default destination is `%USERPROFILE%\Music\separated\<input name>`.

Use `Ctrl+O` to add files, `Enter` to start a job or open the finished output, and `Esc` to stop processing. **Stop** takes effect at the next progress notification. Files already written stay on disk. You can also pass paths as arguments to `stem-fission-gui.exe`. On Windows, GPUI draws the interface using Direct3D 11 and CUDA runs inference.

### Requirements and first run

You need an NVIDIA GPU with BF16 support (SM 8.0 or later), a CUDA 13-compatible driver and the Microsoft Visual C++ x64 runtime (`VCRUNTIME140.dll`). Testing used Windows x64, a 12 GiB RTX 4070 and driver 617.14. The executables include compiled CUDA kernels. You only need the CUDA Toolkit to build from source. The neural network requires a GPU even when the CPU shares the audio processing.

On the first separation, Windows downloads missing cuBLASLt, cuFFT and cuDNN archives from NVIDIA. An empty cache requires about 961 MB of downloads plus the weights for your model. Once cached, these files work offline. The downloader checks the SHA-256 of every archive. The first model load in each process checks DLL sizes and digests before loading the libraries. The cache is at `%LOCALAPPDATA%\StemFission\cuda-13.0.0-cudnn-9.19.0`.

For an offline installation, copy the verified DLLs to the same directory on another computer or put them next to the executable. The [runtime manifest](src/gpu/runtime.rs) pins the same Windows libraries used by PyTorch 2.11.0+cu130. If a host using the C ABI has already loaded a different DLL with the same name, model creation fails and identifies the incompatible file.

## Language

The GUI and CLI use the first supported language in the operating system's preferred UI languages. English and Russian are available, including regional variants such as `en-US`, `en-GB` and `ru-RU`. The fallback is English.

Click **Русский** or **English** in the top bar to switch for the current session. You can do this during processing without changing the queue, settings or progress. To override the startup language of either app, set `STEM_FISSION_LANG` to `en` or `ru`. Clear it to restore automatic selection.

```powershell
$env:STEM_FISSION_LANG = 'en'
.\stem-fission.exe --help
$env:STEM_FISSION_LANG = ''
```

CLI flags, model identifiers, stem names and output file names stay the same in both languages. The CLI writes progress to stderr and saved file paths to stdout. Low-level diagnostics from dependencies and C ABI errors may remain in English.

## Command line

Run these PowerShell commands from the directory containing the executables.

```powershell
# Get all four stems quickly
.\stem-fission.exe song.wav --model v1-Small

# Extract vocals and bass from two files
.\stem-fission.exe song.flac second.mp3 --model v1-Large --quality high --stems vocals bass -o stems

# Remove reverb from an isolated vocal track
.\stem-fission.exe stems\song\vocals.wav --model dereverb-v1-Large -o dry

.\stem-fission.exe --help
```

The CLI defaults to `v1-Large`, `highest` quality and `.\separated\<input name>`. Put file names before `--stems`. Separate stems with spaces or commas. Use `--device cuda:1` to select a different GPU. Pass multiple files in a single invocation to load weights once.

### Audio formats and memory use

The decoder accepts mono and stereo WAV, FLAC, MP3, Ogg Vorbis and M4A with AAC. Mono is duplicated to stereo. The output is stereo float32 WAV with the sample rate and frame count of the decoded input. Samples above 0 dBFS are preserved. For ordinary M4A files with a single edit offset, the decoder accounts for encoder delay and a partial final packet. Complex MP4 edit lists are unsupported. For bitwise comparisons, use identical PCM or WAV input. Different MP3, AAC and Vorbis decoders may disagree on boundary samples and PCM values.

Resampling supports 1–768 kHz. Unusual rate ratios with large denominators may exceed the available GPU memory.

### How the CPU and GPU share work

The GPU runs the network on eight-second windows. While the GPU encodes one window, the CPU prepares the next samples and processes the finalized part of the preceding window. The CPU checks samples, calculates the residual for `other` or `reverb` and writes temporary WAVs. The final filenames appear after successful inference. In batch mode the CPU decodes the first recording during model loading, then prepares at most one additional recording ahead of the GPU.

On the tested system, the CPU also handles eligible resampling work on long recordings using AVX2 and FMA. For example, 48 kHz recordings of 32 seconds or longer can use this path in both directions. Convolutions that require cuDNN for bitwise agreement stay on the GPU. Other sample rates, hardware or library plans can fall back to whole-recording GPU resampling, which may use more VRAM. See the [benchmark report](BENCHMARK.md) for conditions and results.

Each input gets its own folder. Use separate output destinations for files that have the same base name and different extensions. Existing WAV files are protected against overwriting.

## Models and quality

| Model | Purpose | Default quality | Weight download |
| --- | --- | --- | --- |
| `v1-Small` | Predicts vocals, drums, bass and other together | medium | 1.77 GB |
| `v1-Large` | Separate models for vocals, drums and bass. Computes other by subtraction | highest | Up to 4.14 GB |
| `dereverb-v1-Large` | Splits isolated vocals into dry vocals and reverb | highest | 3.63 GB |

Large can run faster when you request one instrument. Computing `other` requires all three networks. Small always predicts all four stems. For Dereverb, `reverb` is the input signal minus the dry vocals.

| Quality | Overlap of 8-second windows | Passes for v1-Large |
| --- | --- | --- |
| medium | 50% | 1 |
| high | 50% | 3 |
| highest | 75% | 3 |

Small and Dereverb always use a single pass. For those models `high` and `medium` are equivalent, so the GUI shows the two distinct settings. Window boundaries, reflection padding and crossfades follow the reference implementation.

## Model weights

The program downloads only the missing [official .pt files](https://huggingface.co/facebook/stem-fission/tree/ae009a93ae9a4eeecc05568b55ce9f13056ca335). Each file gets its final name after its size and full SHA-256 have been verified. The default cache is `~/.cache/torch/hub/checkpoints`. The loader respects `TORCH_HOME` and `XDG_CACHE_HOME`. Change the directory with `--weights-dir` or **Weights folder**. For offline use, place the files there with their original names. If a hash fails, move the damaged file out of the cache and retry.

The loader verifies every byte of cached weights and DLLs in parallel. It splits each file into eight parts at 64-byte boundaries, concatenates their 32-byte digests and checks the SHA-256 of that sequence against a pinned value. The pinned values were derived after the full SHA-256 checks. On Windows, the loader prevents modification during verification.

The loader supports the eight files in the [weights manifest](src/weights.rs). It packs values into BF16 while reading. The temporary buffer for the Large encoder uses about 1.56 GiB of RAM. After verification, the loader reads metadata without executing pickle code. It does not create another copy of the weights on disk.

## Build from source

[rust-toolchain.toml](rust-toolchain.toml) pins Rust 1.101.0, rustfmt and Clippy. Building requires the CUDA Toolkit with `nvcc` and a C++ compiler. On Windows use Developer PowerShell for VS 2022 with x64 MSVC. Testing used MSVC 14.44 and CUDA Toolkit 13.2 (nvcc 13.2.51). Use that compiler version to reproduce the measurements. On Linux, cuBLASLt, cuFFT and cuDNN must be on the system library search path. Automatic DLL installation is specific to Windows.

```powershell
cargo build --release --locked
cargo build --release --locked --no-default-features
```

The first command builds the GUI, CLI and library in `target/release`. The second builds just the CLI and library. The CUDA image contains SM 8.9 machine code and compute_80 PTX. Verify accuracy and speed separately on other GPUs.

## GitHub Actions

The [Windows CUDA workflow](.github/workflows/windows.yml) runs for pull requests, pushes to `main` or `master`, version tags such as `v1.0.0` and manual runs. On Windows Server 2022, it installs pinned Rust and CUDA tools, checks the NVIDIA archive digests, runs the formatting check and Clippy, builds the project, runs ordinary tests and the CLI help command, and compiles two C clients. These checks require no GPU. Run the tests marked `--ignored` and the PyTorch comparison separately on an NVIDIA machine.

The `stem-fission-windows-x64` artifact contains a single ZIP with four binaries. Pushing a tag matching `v[0-9]*` starts a separate release job. That job verifies the ZIP against the SHA-256 from the build job and attaches the tested archive to the GitHub release without rebuilding. Only the release job has `contents: write` permission. To package locally, run `./.github/scripts/package.ps1` in PowerShell 7 from the repository root after building.

## C ABI and Rust API

The [C header](include/stem_fission.h) and examples are in the repository. The Windows library is `stem_fission_core.dll` and the MSVC import library is `stem_fission_core.dll.lib`. See [examples/separate.c](examples/separate.c) for file input and [tests/ffi.c](tests/ffi.c) for PCM buffers and cancellation.

```powershell
cl /Iinclude examples\separate.c target\release\stem_fission_core.dll.lib /Fetarget\release\separate.exe
.\target\release\separate.exe song.wav result
```

1. Call `sf_create` once. Pass strings as UTF-8. Use each handle from a single thread.
2. For files, call `sf_separate_file` with the destination folder for the stems. For PCM, call `sf_separate` with interleaved float32 input. The output layout is `[stem][frame][2]`. Allocate `sf_stem_count(handle) * frames * 2` floats. Use `sf_stem_name` to read the stem order. With no callback the library fills the buffer incrementally. Read the output only on success. Cancellation through a callback leaves the buffer unchanged.
3. On failure, read `sf_last_error()` on the same thread. Call `sf_destroy` after the last input.

In Rust, use `stem_fission_core::Separator::new` and `Separator::separate`. See [examples/bench.rs](examples/bench.rs) for model reuse.

## Verifying accuracy and speed

The [CUDA tests](tests/cuda.rs) include 20 reference SHA-256 digests. They cover all stems of all three models at `medium` quality on stereo impulses at 48 kHz and 44.1 kHz. Each digest includes the bits of every float32 sample in interleaved LR order. The original Python project produced the digests on the same machine. The `resample_bits` test checks short and long inputs. The tests also cover cancellation before GPU upload and reuse after stopping between windows. These tests run without Python.

```powershell
cargo fmt --all -- --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked
# The following checks require a GPU and weights for all three models
cargo test --release --locked -- --ignored
cargo run --release --locked --example bench -- --model v1-Small
cargo run --release --locked --example bench -- --model v1-Large --stems vocals
```

For every quality setting, [tests/parity.py](tests/parity.py) generates test inputs, runs both implementations and compares complete WAV files, including the headers. The `--sweep` flag adds 123 cases with different sample rates, window boundaries and encoder input sizes. It covers stem selection, louder-channel selection, integer PCM, silence, signed zeros, low amplitudes and streaming resampler boundaries. Run it from the project root in a separate Python 3.11+ environment with PyTorch and torchaudio 2.11.0+cu130 and NumPy. The original project uses its own WAV decoder.

```powershell
git clone https://github.com/facebookresearch/stem-fission ../stem-fission-reference
git -C ../stem-fission-reference checkout 68b464ecb92f6d6b60747e52a46279b77e401db5
python tests/parity.py ../stem-fission-reference --sweep
```

In the same environment, [tests/benchmark.py](tests/benchmark.py) runs PyTorch and then the C ABI on the same stereo input from the Rust benchmark. It checks every result, including warm-up, against the first PyTorch output. Timings exclude loading weights. The `--stream` option tests Small on 95 seconds plus 11 frames at both 48 and 192 kHz, including CPU and GPU resampling.

```powershell
cargo build --release --locked --lib --example bench
python tests/benchmark.py ../stem-fission-reference
python tests/benchmark.py ../stem-fission-reference --quality high --runs 3
python tests/benchmark.py ../stem-fission-reference --quality highest --runs 3
python tests/benchmark.py ../stem-fission-reference --stream --runs 6
```

See the [benchmark report and limitations](BENCHMARK.md). The repository retains the licenses for the [original project](LICENSE), [encoder](LICENSE_PupuM2D) and [Cephes coefficients](LICENSE_Cephes). The CUDA integration with cudarc draws on [DeFormer](https://github.com/mryolkis/deformer/tree/b3ed95ba0d153940bf7ce5e9f6c51d1fea26cf0f).
