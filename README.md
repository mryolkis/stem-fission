# Stem Fission in Rust

**English** · [Русский](README.ru.md) · [Settings](#passes-overlap-and-tta) · [CLI](#command-line) · [Build](#build-from-source) · [API](#using-the-library) · [Accuracy and speed](BENCHMARK.md) · [MUSDB18-HQ evaluation](BENCHMARK.md#separation-quality)

Stem Fission splits a recording into vocals, drums, bass and other instruments. A separate model removes reverb from isolated vocals. The desktop app, command line and library share one Rust and CUDA implementation of [Meta Stem Fission](https://github.com/facebookresearch/stem-fission/tree/68b464ecb92f6d6b60747e52a46279b77e401db5). Audio stays on your computer.

On an RTX 4070 the new CUDA kernels matched PyTorch byte for byte on [all 421 tested WAV files](BENCHMARK.md#matching-pytorch) with TTA off. On an eight-second stereo input at `medium`, inference ran [1.96–2.42× faster than PyTorch](BENCHMARK.md#inference-speed) and took 5.43–6.18% less time than the previous native build.

## Quick start on Windows

You need **Windows x64**, an NVIDIA GPU with BF16 Tensor Cores (SM 8.0 or later), a CUDA 13-compatible driver and the Microsoft Visual C++ x64 runtime. The prebuilt apps run without Python, PyTorch, FFmpeg or the CUDA Toolkit.

1. Extract the [Windows x64 ZIP](https://github.com/mryolkis/stem-fission/releases/latest/download/stem-fission-windows-x64.zip) or [build from source](#build-from-source).
2. Open `stem-fission-gui.exe`. Drop one or more files into the window or click **Choose files**.
3. Choose **Small** for a quick four-stem split. Keep **Large** for iterative refinement. Select the stems and output folder.
4. Click **Separate**. The first run downloads NVIDIA libraries and weights for the selected model. When the job finishes, click **Open folder**.

Manual pass counts, overlap and TTA are available starting with [v0.3.0](https://github.com/mryolkis/stem-fission/releases/tag/v0.3.0). Run `.\stem-fission.exe --version` to check your build and `.\stem-fission.exe --help` to list the available options.

![Stem Fission with Large, 5 passes, 0.5 overlap and three input variants selected](docs/gui-en.png)

To reproduce the settings in the screenshot, run this command in PowerShell from the application folder.

```powershell
.\stem-fission.exe song.wav --model v1-Large --passes 5 --overlap 0.5 --tta -o D:\Stems
```

This creates `vocals.wav`, `drums.wav`, `bass.wav` and `other.wav` in `D:\Stems\song`. Large defaults to **3 passes, 0.75 overlap and TTA off**.

## Choosing a model

| GUI and CLI model | Output | Default passes | Default overlap | Weight download |
| --- | --- | ---: | ---: | ---: |
| Large · `v1-Large` | `vocals`, `drums`, `bass`, `other` | 3 | 0.75 | 3.62–4.14 GB |
| Small · `v1-Small` | The same four stems in one network pass | 1 | 0.5 | 1.77 GB |
| Dereverb · `dereverb-v1-Large` | Dry `vocals` and `reverb` | 1 | 0.75 | 3.63 GB |

**For vocals alone**, select only `vocals` in Large. It loads the shared encoder and the vocal network. Requesting `other` requires all three networks because Large subtracts the sum of vocals, drums and bass from the mix. Small always computes all four stems, even if you save only one.

**For an instrumental**, subtract `vocals` from the original mix. The backing track includes drums and bass. The `other` stem excludes them. The evaluation script calls the backing track `instrum`. It is not a valid `--stems` value.

**For dry vocals**, give Dereverb an isolated vocal track. The model estimates the dry voice. The difference between the input and the dry voice goes to `reverb.wav`.

## Passes, overlap and TTA

In the GUI, edit **Passes** and **Overlap** under **Separation**. Switching models selects all stems for the new model and restores its numeric defaults. The TTA switches keep their state.

### How many times to refine a window

For Large, `--passes N` accepts a positive integer. Each pass refines the previous estimate within the same window. The model has three learned pass embeddings. Passes four and up reuse the third embedding while continuing to refine the signal. Only the last estimate is returned. Small and Dereverb always use one pass.

On the [eight-second RTX 4070 benchmark](BENCHMARK.md#inference-speed), Large took **0.97 s for one pass, 2.74 s for three and 4.66 s for five** with vocals only, 0.5 overlap and TTA off. These times exclude model loading. The encoder runs once per window for all passes.

### How often to start a new window

The model processes eight-second windows at 44.1 kHz. `--overlap` is the fraction shared with the next window, from `0` to `0.99` inclusive. Both decimal points and commas work. The GUI displays the window hop as you type, approximately `8 × (1 − overlap)` seconds.

| Overlap | Window hop | Windows on a long recording relative to 0.5 |
| ---: | ---: | ---: |
| 0 | 8 s | ×0.5 |
| 0.5 | 4 s | ×1 |
| 0.75 | 2 s | ×2 |
| 0.875 | 1 s | ×4 |
| 0.99 | 0.08 s | ×50 |

At zero overlap, windows meet end to end. Where they overlap, the program divides the weighted sum of the estimates by the sum of their weights. The weight changes linearly over up to 0.8 seconds at interior edges. Boundary handling also affects the window count on short inputs.

### What TTA averages

Test-time augmentation (TTA) adds runs on modified copies of the input. The program restores channel order and polarity in each output, then averages the resulting tracks with equal weights following [MSST's TTA method](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/ab36bf44349ef66937cab824ee4007cef8ffa782/utils/model_utils.py#L493-L539).

| GUI switch | CLI option | Input variants |
| --- | --- | --- |
| All off | Default | ×1 · original |
| Swap left / right | `--tta-swap` | ×2 · original and channel-swapped |
| Invert polarity | `--tta-polarity` | ×2 · original and both channels negated |
| TTA | `--tta` | ×3 · original, channel-swapped and polarity-inverted |

The **TTA** switch controls both switches below it. To use one transform, turn on just that individual switch. **Input variants** counts the original too. Each variant uses the same pass count and overlap.

With **5 passes and full TTA**, each active Large network can run 5 × 3 = 15 refinements per window. If the channels match bit for bit or one is the exact negative of the other, two variants have identical inputs. The network then needs only 10 refinements. Each variant keeps its own inverse transform, weight in the average and progress count. A full-song quality advantage for five passes with TTA has yet to be established.

## Command line

Run these examples in PowerShell from the folder containing `stem-fission.exe`. Each example writes to a separate destination so you can compare results on the same input.

```powershell
# Split two recordings into four stems with one model load
.\stem-fission.exe song.wav "Second song.mp3" --model v1-Small -o fast

# Extract vocals and then remove their reverb
.\stem-fission.exe song.wav --stems vocals -o voice
.\stem-fission.exe .\voice\song\vocals.wav --model dereverb-v1-Large -o dry

# Compare ordinary separation and TTA at the same pass count and overlap
.\stem-fission.exe song.wav --passes 3 --overlap 0.5 -o plain
.\stem-fission.exe song.wav --passes 3 --overlap 0.5 --tta -o augmented

# Extract two stems on a second GPU using local weights
.\stem-fission.exe mix.flac --device cuda:1 --weights-dir D:\Models --stems vocals bass -o duo
```

| Option | Usage |
| --- | --- |
| `--model` | Exact model name from the table above. Defaults to `v1-Large`. |
| `--stems` | Space- or comma-separated stem names without duplicates. Put file names before `--stems`. Omit it to save all stems supported by the model. |
| `--quality` | Preset for the two numeric settings below. |
| `--passes`, `--overlap` | Each overrides its own preset value regardless of argument order. |
| `--tta`, `--tta-swap`, `--tta-polarity` | Enable both transforms or just one. Combining the shortcut with an individual option never counts a variant twice. |
| `-o`, `--output-dir` | Output root. Defaults to `.\separated`. |
| `--weights-dir` | Folder containing `.pt` files. |
| `--device` | Zero-based GPU index. `cuda`, `cuda:0` and `0` all select the first GPU. |
| `-h`, `--help` · `-V`, `--version` | Show help or the application version. |

The CLI option `--quality` sets only the pass count and overlap. Small defaults to `medium`. Large and Dereverb default to `highest`. Small and Dereverb run one pass under every preset.

| Preset | Large passes | Overlap for all models |
| --- | ---: | ---: |
| `medium` | 1 | 0.5 |
| `high` | 3 | 0.5 |
| `highest` | 3 | 0.75 |

For example, `--quality medium --passes 5` keeps overlap at 0.5. Specifying just `--passes 5` keeps the Large default of 0.75. TTA settings are independent of the preset.

The CLI sends saved paths to `stdout`. Progress and diagnostics go to `stderr`. Exit codes are `0` for success, `1` for a processing error and `2` for an argument parsing error.

## Files and folders

The decoder accepts mono and stereo WAV, FLAC, MP3, Ogg Vorbis and AAC in M4A/MP4. It selects one audio track and duplicates mono to both channels. For AAC it handles a single MP4 edit for encoder delay. Complex MP4 edit lists are unsupported.

Each result is a **stereo float32 WAV** with the sample rate and frame count of the decoded input. Samples above 0 dBFS are preserved without clipping. Supported rates range from 1 to 768 kHz. Unusual conversion ratios can require substantial GPU memory. The RIFF size limit is just under 4 GiB per output file.

| Interface | Default location for vocals from `song.wav` |
| --- | --- |
| GUI | `%USERPROFILE%\Music\separated\song\vocals.wav` |
| CLI | `.\separated\song\vocals.wav` |
| DLL via `sf_separate_file` | `vocals.wav` directly inside the supplied directory |

The GUI and CLI reject a batch if two file names produce the same output folder. Process `song.wav` and `song.flac` in separate runs with different `-o` values. Existing output files are never overwritten.

Temporary WAVs live in the destination folder for the current song. They receive their final names after separation succeeds. Click **Stop** or press `Esc` to cancel. A normal stop removes unfinished files and keeps stems already saved.

## Keyboard and language

| GUI keys | Action |
| --- | --- |
| `Ctrl+O` | Add files. You can also pass file paths when launching `stem-fission-gui.exe`. |
| `Tab` | Start editing. In Large, move between the two fields. In other models, finish editing overlap. |
| `Ctrl+A`, `Ctrl+V` | Select or paste a number in the active field. |
| `Enter` | Commit an edit. Outside a field, start separation or open the completed output folder. |
| `Esc` | Cancel an edit. During processing, request a stop at the next progress notification. |

The app uses the first supported language in the system preferences and falls back to English. Click **Русский** or **English** in the top bar to switch for the session, even during processing. Both apps accept `en` and `ru` in `STEM_FISSION_LANG`. The last command restores automatic language selection.

```powershell
$env:STEM_FISSION_LANG = 'en'
.\stem-fission.exe --help
Remove-Item Env:\STEM_FISSION_LANG
```

Model identifiers, CLI options and file names are the same in both languages. Library errors and some dependency diagnostics appear in English.

## First run and offline use

On Windows the program downloads missing cuBLASLt, cuFFT and cuDNN archives from NVIDIA (about 961 MB combined) and the [weights needed for the model](https://huggingface.co/facebook/stem-fission/tree/ae009a93ae9a4eeecc05568b55ce9f13056ca335). Each file is downloaded once and checked for size and SHA-256.

- **Weights** can be set with **Weights folder** or `--weights-dir`. Otherwise the program uses `%TORCH_HOME%\hub\checkpoints` if `TORCH_HOME` is set, then `%XDG_CACHE_HOME%\torch\hub\checkpoints` if `XDG_CACHE_HOME` is set. The fallback is `%USERPROFILE%\.cache\torch\hub\checkpoints`.
- **NVIDIA libraries** are cached at `%LOCALAPPDATA%\StemFission\cuda-13.0.0-cudnn-9.19.0`. On Windows the loader checks any DLL already loaded, then the executable folder, then the cache. For a C API host the executable folder means the directory of the host `.exe`.

For offline use, copy the verified DLLs and `.pt` files to the corresponding folders using their original names. See the [weight manifest](src/weights.rs) and [library manifest](src/gpu/runtime.rs) for file names and checksums. Include weights for every stem you plan to use.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| **Separate** is disabled | Add a file, select at least one stem, check the numeric fields and look for the GPU name in the top bar. The GUI uses device 0. |
| `Output already exists` or `Duplicate output folder` | Choose a new output directory or process inputs with the same base name in separate runs. |
| SHA-256 error | Check the path in the error. Move the damaged file out of the cache and retry the download. |
| `Unexpected CUDA library` | Check the DLL path and version. If a C API host has loaded a different version, run separation in a separate process. |
| Out of memory | Try Small or request only the Large stems you need. Disable TTA to save system RAM and VRAM. Inputs at 44.1 kHz need no resampling. |

## Build from source

Open **Developer PowerShell for VS 2022** with the x64 MSVC compiler at the repository root. Install rustup and a CUDA Toolkit with `nvcc` on `PATH`. The [toolchain file](rust-toolchain.toml) selects Rust 1.101.0, rustfmt and Clippy. The measurement system used MSVC 14.44 and `nvcc` 13.2.51.

```powershell
cargo build --release --locked --bins --lib
.\target\release\stem-fission.exe --help
```

The build places the GUI, CLI, `stem_fission_core.dll` and MSVC import library `stem_fission_core.dll.lib` in `target\release`. For just the CLI and library, run `cargo build --release --locked --no-default-features --bin stem-fission --lib`.

The [CUDA build script](build.rs) embeds SM 8.9 machine code and compute_80 PTX. Outside Windows, make cuBLASLt, cuFFT and cuDNN available through the system library search path. Automatic DLL installation and the measurements in this guide apply to Windows.

The [Windows CUDA workflow](.github/workflows/windows.yml) checks formatting, Clippy, compilation, ordinary tests, CLI help and two C client builds on Windows Server 2022 without a GPU. The [packaging script](.github/scripts/package.ps1) creates `dist\stem-fission-windows-x64.zip` with four binaries. On a tag push such as `v1.2.3`, the release job verifies the SHA-256 and attaches that archive to the release.

## Using the library

### C and C++

Use the [C header](include/stem_fission.h) and import library from the same build as the DLL. The [C example](examples/separate.c) runs Small and writes WAVs directly into the requested folder.

```powershell
cl.exe /nologo /O2 /Iinclude examples\separate.c target\release\stem_fission_core.dll.lib /Fotarget\release\ /Fetarget\release\separate.exe
.\target\release\separate.exe song.wav result
```

To change settings between runs, keep the same handle and call `sf_set_inference`. This example uses Large with five passes, full TTA and all four stems.

```c
#include "stem_fission.h"
#include <stdio.h>

int main(void) {
    SfSeparator *net = sf_create("v1-Large", NULL, NULL, NULL, 0);
    int ok = net
        && sf_set_inference(net, 5, 0.5, SF_TTA_SWAP | SF_TTA_POLARITY) == 0
        && sf_separate_file(net, "song.wav", "five", NULL, NULL) == 0;
    if (!ok) fprintf(stderr, "%s\n", sf_last_error());
    sf_destroy(net);
    return !ok;
}
```

- Pass NUL-terminated UTF-8 strings. Keep each handle on one thread and avoid calling back into it from a progress callback.
- `sf_set_inference(handle, passes, overlap, flags)` changes all three settings without reloading weights. Combine flags with bitwise OR. Use `0` to turn off TTA. On error the function returns `-1` and keeps the previous settings.
- For PCM, use `sf_separate` with mono or interleaved L/R float32 input. Allocate a separate output buffer of `sf_stem_count(handle) × frames × 2` floats in `[stem][frame][channel]` order. The order follows the selection at creation. Read the names with `sf_stem_name`.
- The callback receives `done = 0` before the first window and an update after each window. `total` includes all TTA variants. Returning nonzero cancels processing and leaves the PCM output buffer untouched. Without a callback the library may fill the buffer incrementally. Read the data only after a return code of `0`.
- On failure, read `sf_last_error()` on the same thread before the next error. Call `sf_destroy` when finished. The [C ABI test](tests/ffi.c) demonstrates buffer handling and cancellation.

### Rust

Fill in `stem_fission_core::Options` and call `Separator::new` once. The `separate` method takes stereo frames as `&[[f32; 2]]`, a sample rate in Hz and a progress handler. It returns `(Stem, Track)` pairs. Use `process_file` to save a single input in the given directory, or `process` for a batch with one subfolder per input. See [examples/bench.rs](examples/bench.rs) for model reuse.

Run `cargo doc --release --locked --no-deps --lib` to generate the API reference at `target/doc/stem_fission_core/index.html`. It includes a Large example with five passes and both TTA transforms.

## Verification and licenses

The [measurement report](BENCHMARK.md) covers byte comparisons with PyTorch, TTA checks, eight MSST metrics, timing and the CPU/GPU workload split. It includes commands to reproduce the checks.

The repository includes the [project license](LICENSE), [PupuM2D encoder license](LICENSE_PupuM2D) and [Cephes license](LICENSE_Cephes). The CUDA integration with cudarc draws on [DeFormer](https://github.com/mryolkis/deformer/tree/b3ed95ba0d153940bf7ce5e9f6c51d1fea26cf0f).
