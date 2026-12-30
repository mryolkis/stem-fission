# Stem Fission accuracy and performance on the RTX 4070

**English** · [Русский](BENCHMARK.ru.md) · [User guide](README.md) · [Reproduce the measurements](#reproducing-the-measurements) · [Earlier measurements](#earlier-measurements) · [SHA-256](#checksums)

| Question | Finding |
| --- | --- |
| [Does the output match PyTorch?](#matching-pytorch) | The new CUDA kernels matched **421 of 421 WAV files byte for byte** with TTA off. |
| [Does TTA average the right outputs?](#checking-tta) | With five Large passes and 0.5 overlap, all four stems matched the average of three independent runs. |
| [Does separation improve?](#separation-quality) | A MUSDB18-HQ script compares estimates with isolated stems. Five passes with and without TTA have yet to be compared on full songs. |
| [How fast is inference?](#inference-speed) | At `medium` with TTA off the new DLL ran **1.96–2.42× faster than PyTorch** on the eight-second input and beat the previous DLL in 39 of 40 pairs. |
| [How much does sharing work help?](#cpu-and-gpu-work) | On long recordings with Small, streaming the filters saved 2.45% at 48 kHz and 5.47% at 192 kHz in paired measurements. |

## Hardware and software

The test system ran Windows x64 on a Ryzen 7 5700X and a GeForce RTX 4070 with 12 GiB of VRAM (SM 8.9, driver 617.14). The GPU also drove the desktop. Clock speeds and power limits were left at their defaults. Release builds used Rust 1.101.0, MSVC 14.44 and `nvcc` 13.2.51.

The reference was [Meta Stem Fission revision 68b464e](https://github.com/facebookresearch/stem-fission/tree/68b464ecb92f6d6b60747e52a46279b77e401db5) with PyTorch and torchaudio 2.11.0+cu130 on the same GPU in the default CUDA BF16 mode. Both implementations used the same [weights](https://huggingface.co/facebook/stem-fission/tree/ae009a93ae9a4eeecc05568b55ce9f13056ca335). The [Windows loader](src/gpu/runtime.rs) checks for specific builds of cuBLASLt 13.0.0.19, cuFFT 12.0.0.15 and cuDNN 9.19.0.56.

### Which build each result covers

| Build | Measurements | DLL SHA-256 prefix |
| --- | --- | --- |
| [v0.2.0](https://github.com/mryolkis/stem-fission/tree/d36e4e1) | All three quality presets and the baseline for later optimizations | `17ec3d21b9da` |
| Optimized kernels before the linear fade was simplified | 419 WAV files, timing against PyTorch and v0.2.0 | `d689afd11d47` |
| Simplified linear fade | Baseline DLL for checking the TTA changes | `6f01998d3156` |
| Two individual TTA switches | DLL comparison and the five-pass TTA check | `dc489d28b17b` |
| Fused kernels and tuned projections | 421 WAVs, paired inference timings and TTA | `91eb97cb8c75` |

The [checksums](#checksums) distinguish builds with the same version string. Two new regression tests extend the earlier 419-file comparison. The timings and the full 421-WAV comparison preceded the version bump. The local v0.4.0 build contains the same CUDA image `184d0c2386f4`, byte for byte.

## Matching PyTorch

[tests/parity.py](tests/parity.py) generates the inputs, runs the CLI and calls `StemSeparator.separate` in the reference project. It checks the set of stem names and then every byte of each WAV, including the header and the sign of zero. It applies no time alignment, normalization or numerical tolerance. All these comparisons run **with TTA off**.

The basic test covers all combinations of three models and three presets. Each combination uses two inputs. The first is a 48 kHz stereo signal of 48,001 frames with an impulse of `[0.35, -0.5]` every 127 frames. The second is 573,437 frames of mono noise at 44.1 kHz. This crosses the reflection padding threshold even at 0.75 overlap.

| Model | Presets | Stems | Identical WAVs |
| --- | --- | --- | ---: |
| `v1-Small` | medium, high, highest | vocals, drums, bass, other | 24/24 |
| `v1-Large` | medium, high, highest | vocals, drums, bass, other | 24/24 |
| `dereverb-v1-Large` | medium, high, highest | vocals, reverb | 12/12 |

The basic 18 cases covered 60 WAVs and 37,286,280 float32 values. The `--sweep` flag adds 128 cases and 361 WAVs for a total of **146 cases, 421 WAVs and 190,925,908 float32 values**.

<details>
<summary>Additional inputs covered by --sweep</summary>

| Inputs | Model | Cases | WAVs |
| --- | --- | ---: | ---: |
| 25 lengths from 1 to 529,200 frames and 11 sample rates from 8 to 192 kHz | Small | 36 | 144 |
| Requesting `other` followed by `vocals` at 48 kHz and at four encoder boundaries | Small | 5 | 10 |
| Different lengths and rates, including four stereo pairs with nearly equal channel energy | Dereverb | 18 | 36 |
| Vocals only, including encoder boundaries | Large | 14 | 14 |
| 16-, 24- and 32-bit PCM, full-window impulses, silence, negative zero, very quiet signals, a short 48 kHz input, opposite phases, a constant signal and a silent channel | All three | 33 | 110 |
| First boundary for reusing spectral features and 75% overlap | Small | 4 | 16 |
| Final window shifted by 440, 441, 442 and 176,841 samples | Dereverb | 4 | 8 |
| Vocals at highest quality with 1, 176,400 and 352,801 frames | Large | 3 | 3 |
| Streaming CPU resampling at 48 kHz, 1,536,321 frames | Small, Dereverb | 2 | 5 |
| CPU input and GPU output filtering at 192 and 96 kHz | Small, Dereverb | 2 | 4 |
| A long pause between two clips with `other` and `vocals` selected | Small | 1 | 2 |
| Isolated impulse at an STFT boundary and 9,000 frames of noise scaled by 2⁻¹³⁰, vocals at `high` | Large | 2 | 2 |
| Five passes and 0.5 overlap, vocals, 176,401 frames | Large | 1 | 1 |
| No overlap, 352,801 frames, all stems. 0.99 overlap, 31,000 frames, vocals | Small | 2 | 5 |
| 1,536,321 frames at 48 kHz, vocals, hop of 50,400 samples at 44.1 kHz | Small | 1 | 1 |

Inputs with 504, 512, 1,024 and 1,032 tokens exercise the switches between cuBLASLt and fused encoder projections. For the last four cases the script sets the pass count and hop divisor on the PyTorch object. A divisor of `n` corresponds to an overlap fraction of `1 − 1/n` for the tested divisors 1, 2, 4, 7 and 100. The reference code and weights stay unchanged.

</details>

Two cases in the sweep explain why the new DLL can differ from `dc489d28b17b`. On the 48 kHz Small input, a 50,400-sample hop ends partway through the 147 phases of the input filter. The old DLL differed from Meta in 2,853,290 of 3,072,642 vocal samples. The new filter finishes each partial period before advancing. On the 9,000-frame input scaled by 2⁻¹³⁰, Large needs a separate FP32 rounding when it halves the correction before adding it. The old DLL differed in 8,195 of 18,000 samples after three passes. Both cases now match Meta exactly.

An exact comparison requires the same decoded PCM. Rust uses Symphonia. The reference reads ordinary WAVs with its own code and uses TorchCodec for compressed formats. MP3, AAC and Vorbis decoders may differ in sample values and boundaries. A different GPU, different library versions or PyTorch math settings can also change the low bits.

## Checking TTA

For each selected stem, let `F` denote ordinary separation, `S` a channel swap and `x` the stereo input. Full TTA computes

```text
(F(x) + S(F(S(x))) - F(-x)) / 3
```

With one transform, the program averages the original estimate and the corresponding restored estimate. Every variant uses the same overlap and pass count. With five passes and full TTA, averaging uses the fifth estimate from each variant.

The [window loop](src/lib.rs) processes variants together. They have separate overlap buffers and resampling histories. The [encoder and adapters](src/gpu/separator.rs) run again only if the BF16 input differs bit for bit from the preceding variant of the same window. When L = R, swapping the channels reproduces the original. When L = −R, the swap and inversion produce the same input. A bitwise check across the entire recording, including the sign of zero, allows those pairs to share a prediction. Each term still uses its own inverse transform. Addition order and progress counts stay the same.

| Check | How the reference was obtained | Result |
| --- | --- | --- |
| [Small at 48 kHz](tests/cuda.rs), 288,011 frames, 0.25 overlap | Run the original signal, swapped channels and inverted input independently. Restore channel order and polarity. | Vocals and bass matched bit for bit with either transform and with both. Window progress was also checked. |
| [Large and Dereverb at 44.1 kHz](tests/cuda.rs), 0.5 overlap | Average three independent PyTorch runs. Large uses two 6,247-frame inputs with L = R and L = −R. Dereverb uses 74,251 frames with equal channel power but different signals. | Five-pass vocals and both Dereverb tracks matched bit for bit. All three variants counted toward progress. |
| Full TTA on 32 s inputs with pauses, Small at 48 and 192 kHz and Dereverb at 96 kHz | Compare with three independent PyTorch runs. The 48 kHz input uses a hop divisor of seven, the other two use two. | All 73,733,148 float32 values across ten output tracks matched. |
| Window boundaries in Small and Large at 44.1 and 48 kHz | Test lengths one sample either side of a hop and exactly on it, no overlap, TTA, mono, opposite channels and signed zeros. Average the corresponding independent Meta runs for each mode. | All 15,232,876 float32 values on 38 tracks matched. |
| Packaged Windows CLI, Large vocals, 48 kHz, 200,103 stereo frames | Use five passes, 0.5 overlap and both TTA transforms. Save the average of three independent PyTorch runs as a WAV. | The entire WAV matched byte for byte. |
| Large at 44.1 kHz, 189,893 frames, **5 passes and 0.5 overlap** | Compare full TTA through the [Python DLL wrapper](tests/musdb.py) with the average of three independent five-pass runs. | All 1,519,144 float32 values across four stems matched. |
| Small at 44.1 kHz, nine signals | Compare DLLs `6f01998d3156` and `dc489d28b17b` at overlap values of 0, one shared sample, 0.02, 0.5, 0.75 and 0.99. Also compare all three TTA settings at 0.5. | All 18,163,512 float32 values across 36 output tracks matched. |

These synthetic checks verify the order of operations. Measuring how well a model separates vocals or bass requires the isolated tracks of a song.

## Separation quality

[tests/musdb.py](tests/musdb.py) runs the DLL for all four stems and calls [MSST's `get_metrics`](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/ab36bf44349ef66937cab824ee4007cef8ffa782/utils/metrics.py#L460-L550). Matching PyTorch measures implementation fidelity. Comparing with the original isolated stems measures separation quality. An exact implementation can still make separation errors.

### Running on a local dataset

Use a [built DLL](README.md#build-from-source) and the [Python environment](#python-environment) below. Run the following from the project root and substitute the path to your local MUSDB18-HQ `test` folder or ZIP.

```powershell
git clone https://github.com/ZFTurbo/Music-Source-Separation-Training.git ..\Music-Source-Separation-Training
git -C ..\Music-Source-Separation-Training checkout ab36bf44349ef66937cab824ee4007cef8ffa782
python -m pip install soundfile==0.14.0 librosa==1.0.1 auraloss==0.4.0 torch-log-wmse==1.1.0
python tests/musdb.py --help
```

Use `--clip 8` to compare eight-second excerpts first. For each song the script splits the audio into complete non-overlapping blocks. It picks the block that maximizes the lower of the mean vocal and backing powers. Every setting gets the same excerpt.

```powershell
python tests/musdb.py D:\MUSDB18-HQ\test --msst ..\Music-Source-Separation-Training --clip 8 --cases base swap polarity tta --out target/musdb-clips
```

To compare **three and five passes with and without TTA** at 0.5 and 0.75 overlap on full songs, omit `--clip`. A full run can take considerable time.

```powershell
python tests/musdb.py D:\MUSDB18-HQ\test --msst ..\Music-Source-Separation-Training --cases pass3 pass3-tta pass5 pass5-tta highest highest-tta pass5-o75 pass5-o75-tta --out target/musdb-full
```

The defaults are `v1-Large`, `base`, `target/release/stem_fission_core.dll` and `target/musdb`. Use `--dll` to select a different build. From a folder containing the unpacked DLL and scripts, add `--dll .\stem_fission_core.dll`. The `--device cpu` option changes the device used to calculate metrics. The model still runs on CUDA device 0.

### All `--cases` values

Each cell gives a case identifier from the script. A dash means the script has no case for that combination. Only rows with one pass are valid for `--model v1-Small`. In particular, `base` means one pass at 0.5 overlap even for Large.

| Passes | Overlap | No TTA | Swap L/R | Invert | Both |
| ---: | ---: | --- | --- | --- | --- |
| 1 | 0 | `o0` | — | — | — |
| 1 | 0.25 | `o25` | — | — | — |
| 1 | 0.5 | `base` | `swap` | `polarity` | `tta` |
| 1 | 0.75 | `o75` | — | — | `o75-tta` |
| 1 | 0.875 | `o875` | — | — | — |
| 2 | 0 | `pass2-o0` | — | — | — |
| 2 | 0.5 | `pass2` | — | — | — |
| 2 | 0.75 | `pass2-o75` | — | — | — |
| 3 | 0.25 | `pass3-o25` | — | — | — |
| 3 | 0.5 | `pass3` | `pass3-swap` | `pass3-polarity` | `pass3-tta` |
| 3 | 0.75 | `highest` | `highest-swap` | `highest-polarity` | `highest-tta` |
| 4 | 0.5 | `pass4` | — | — | — |
| 4 | 0.75 | `pass4-o75` | — | — | — |
| 5 | 0.5 | `pass5` | `pass5-swap` | `pass5-polarity` | `pass5-tta` |
| 5 | 0.75 | `pass5-o75` | — | — | `pass5-o75-tta` |

### Reference tracks

For each song in a directory or ZIP, provide equal-length 44.1 kHz stereo files named `mixture.wav`, `vocals.wav`, `drums.wav`, `bass.wav` and `other.wav`. The script skips the `train` folder. The instrumental estimate `instrum` is the mix minus the predicted vocals. The instrumental reference is the same mix minus the original vocals.

Prepared pairs also work. Each record in `index.json` corresponds to a file `<id>.npy` containing an `int16` array of shape `[2, 2, frames]`. The first axis holds mixture and vocals, the second left and right channels. The key is the final component of the `id` field after `/`. Pairs alone support `vocals` and `instrum`. To score the remaining stems, pass the original WAV folder or ZIP via `--refs`. The script matches pairs using the CRC32 values of both the mixture and vocal WAVs.

### Reading the report

Higher is better for each of the eight scores in this MSST revision. Compare the same metric and stem across the same songs.

| Column | What it measures |
| --- | --- |
| `sdr` | Ratio of reference energy to error energy in dB over both channels and the whole signal. The numerator and denominator each include `1e-8`. |
| `si_sdr` | Energy ratio in dB after fitting a common gain factor to the reference. |
| `l1_freq` | Mean absolute STFT magnitude error with FFT size 2,048 and hop 1,024, converted to `100 / (1 + 10 × error)`. |
| `log_wmse` | Logarithmic weighted mean square error score that also uses the original mix. |
| `aura_stft` | Score based on spectral convergence and log magnitudes from `auraloss.freq.STFTLoss`. |
| `aura_mrstft` | Mel-scale score at three FFT sizes of 1,024, 2,048 and 4,096. |
| `bleedless` | Penalizes levels above the reference in mel-spectrogram bins. Less excess energy earns a higher score. |
| `fullness` | Penalizes levels below the reference in the same bins. Less missing energy earns a higher score. |

- `tracks.csv` is flushed after each stem. `elapsed_s` measures one `sf_separate` call for all stems. The same timing appears on multiple rows for that call. It excludes scoring.
- `matrix.csv` is updated after each song. It contains arithmetic means across songs grouped by model, clip length, case and stem. `tracks` gives the number of records in a group. The values of `flags` are `0` for no TTA, `1` for a swap, `2` for polarity inversion and `3` for both.
- To resume, repeat the command using the same `--out`. The script skips combinations of model, clip length, song, case and stem already recorded. Use a fresh directory when changing the dataset, DLL or metric implementation. The script saves no prediction WAVs.

To estimate the TTA effect, compare `pass5-tta` with `pass5`, for example. Subtract the second score from the first for each song present in both groups, then average the differences. For interrupted runs, match song IDs in `tracks.csv`. The means in `matrix.csv` can cover different songs. A four-stem average includes `vocals`, `drums`, `bass` and `other`. Score the instrumental separately because it shares the vocal error.

## Inference speed

The [timing script](tests/benchmark.py) runs PyTorch first, then the DLL through `ctypes`. Both receive the same [synthetic stereo signal](examples/bench.rs) of eight seconds at 44.1 kHz. Each series starts with one warm-up. Times are medians with weights already loaded. Calls are synchronized with CUDA.

Timing covers `StemSeparator.separate` or `sf_separate` through availability of the PCM in system memory, including transfers and combining windows. It excludes loading weights, decoding and writing WAVs. After each call, including warm-up, the script separately checks stem order and every PCM bit against the first PyTorch result.

### Inference with the new kernels

We compared DLL `91eb97cb8c75` with the previous DLL `dc489d28b17b` at identical settings. Both were resident in the same process, with call order alternating between pairs. Time change is the ratio of new to previous median time minus one. The final column counts pairs in which the new DLL was faster. The speedup relative to PyTorch is separate.

For Large vocals with 0.5 overlap, four extra passes increased median time from 0.9745 to 4.6643 s. The difference between the one-pass and five-pass medians gives 0.922 s per additional pass over the eight-second clip, down from 0.973 s with the previous DLL. This estimate uses whole-call timings. Passes four and five reuse the third learned embedding, but each still consumes the preceding waveform.

#### 0.5 overlap, TTA off

| Model and stems | Passes | PyTorch, s | Previous DLL, s | New DLL, s | vs PyTorch | Time change | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small, all | 1 | 0.4952 | 0.2164 | 0.2047 | 2.42× | −5.43% | 9/10 |
| Dereverb, both | 1 | 1.0400 | 0.5607 | 0.5301 | 1.96× | −5.46% | 10/10 |
| Large, vocals | 1 | 1.9600 | 1.0330 | 0.9745 | 2.01× | −5.66% | 10/10 |
| Large, vocals | 2 | 3.7831 | 1.9770 | 1.8600 | 2.03× | −5.92% | 8/8 |
| Large, vocals | 3 | 5.6051 | 2.9159 | 2.7377 | 2.05× | −6.11% | 7/8 |
| Large, vocals | 4 | 7.4395 | 3.8805 | 3.6533 | 2.04× | −5.85% | 8/8 |
| Large, vocals | 5 | 9.3469 | 4.9251 | 4.6643 | 2.00× | −5.30% | 8/8 |
| Large, vocals | 8 | 14.7689 | 7.6773 | 7.2128 | 2.05× | −6.05% | 4/4 |
| Large, vocals | 10 | 18.5160 | 9.5151 | 8.9117 | 2.08× | −6.34% | 4/4 |
| Large, all | 1 | 5.6207 | 2.9042 | 2.7248 | 2.06× | −6.18% | 10/10 |

A separate series compared DLL `91eb97cb8c75` with the first fused build `d0ebf2c1d8cc`. On the same Large vocals input without TTA, medians fell from 2.9125 to 2.8503 s (−2.14%) at three passes and from 4.8323 to 4.7180 s (−2.37%) at five. The later build was faster in all 20 pairs. Each pair produced identical PCM bits. The changes from these separate comparisons are not additive.

With full TTA on the same input we compared DLL `91eb97cb8c75` to a local [v0.3.0](https://github.com/mryolkis/stem-fission/tree/501b0ce) build without the GUI (`7925b709091f`). Large vocals took 8.0761 s instead of 8.8131 s at three passes and 13.4013 s instead of 14.5408 s at five. The newer build won all 12 pairs with identical PCM bits.

### Optimized kernels and PyTorch

Build `d689afd11d47`, `medium`, nine repeats, TTA off. Every model here uses one pass and 0.5 overlap.

| Model | Preset | PyTorch, s | DLL, s | Speedup | Audio / DLL time |
| --- | --- | ---: | ---: | ---: | ---: |
| Small, all stems | medium | 0.4698 | 0.2092 | 2.25× | 38.23× |
| Large, vocals | medium | 1.8602 | 1.0043 | 1.85× | 7.97× |
| Dereverb, both stems | medium | 0.9936 | 0.5493 | 1.81× | 14.56× |
| Large, all stems | medium | 5.3446 | 2.8272 | 1.89× | 2.83× |

### Comparison with v0.2.0

A separate experiment kept both DLLs and their weights in memory. Each configuration ran for 28 pairs of calls at `medium` after warm-up, 14 with each build first. PCM matched the reference in every pair. Time saved is the median of `1 − new time / previous time` within pairs. It can differ from the ratio of the two medians in the table.

| Model | v0.2.0, s | Optimized DLL, s | Time saved | Pairs won |
| --- | ---: | ---: | ---: | ---: |
| Small, all stems | 0.2058 | 0.2026 | +1.46% | 26/28 |
| Large, vocals | 1.0084 | 0.9988 | +0.97% | 25/28 |
| Dereverb, both stems | 0.5494 | 0.5432 | +1.19% | 26/28 |
| Large, all stems | 2.8460 | 2.8193 | +0.90% | 25/28 |

The difference between native builds is about 1%. At this scale GPU clocks and background load matter. The speedup over PyTorch in the preceding table already includes earlier optimizations.

### Three presets in v0.2.0

[Release v0.2.0](https://github.com/mryolkis/stem-fission/releases/tag/v0.2.0) was measured in all 12 configurations. There were nine repeats at `medium` and three at `high` and `highest`. All 33 output stems matched PyTorch on every repeat.

| Model | Stems | Preset | PyTorch | DLL | Speedup | Audio / DLL time |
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

Exactly eight seconds produce two windows for Small and Large at 0.5 overlap and four at 0.75. Dereverb has one window on this input at every preset. Small and Dereverb have identical settings at `medium` and `high`. The small timing differences between those presets illustrate run-to-run variation.

## CPU and GPU work

While the model loads, the CPU verifies weights and decodes the first recording. It can then decode up to one more recording ahead of the GPU. While the GPU encodes each window, the CPU prepares incoming samples and consumes the finished part of the preceding window. The CPU also checks for non-finite values, computes `other` for Large or `reverb` for Dereverb and writes temporary WAVs. The network always runs on the GPU.

TTA processes input variants sequentially. System memory holds one full stereo float32 sum per selected stem and one buffer for the transformed input. This adds about `8 × frames × (stem count + 1)` bytes beyond the input PCM and working buffers. Three minutes at 44.1 kHz with four stems add about 303 MiB. With TTA off, finalized spans can go to disk as they become available when the resampling path allows it.

### When resampling runs in blocks

At 44.1 kHz no sample rate conversion is needed. At other rates the [filter implementation](src/gpu/audio.rs) chooses the input and output paths independently. Duration thresholds use the frame count after conversion to 44.1 kHz.

| Path | Minimum duration | Original sample rate, Hz |
| --- | ---: | --- |
| CPU input | 32 s | 9600, 12000, 24000, 48000, 88200, 96000, 176400, 192000, 384000 |
| CPU output | 32 s | 8000, 12000, 16000, 24000, 48000 |
| GPU output | 16 s | 9600, 11025, 22050, 32000, 37800, 64000, 96000, 176400, 192000, 384000 |

- All three paths require SM 8.9 and a compatible cuDNN engine. The CPU filter requires engine 28. For input filtering, this is checked again for the initial window, which runs on the GPU.
- The CPU filter requires Windows x64, AVX2, FMA, at least four available logical processors, round-to-nearest and subnormal support. It processes eight phases in parallel while preserving the summation order over taps.
- For streaming GPU output the cuDNN engine must match for the block and the full recording and be one of 28, 48 or 53. If a direction fails its checks, that direction falls back to whole-recording GPU processing. This can increase VRAM use.

### Long recordings

In `--stream` mode [tests/benchmark.py](tests/benchmark.py) uses 95 seconds plus 11 frames of stereo noise. The seed for `numpy.random.default_rng` is the sample rate plus the frame count. Values are converted to float32 and multiplied by 0.0625. The table shows medians of six repeats after warm-up for Small with all four stems at `medium`. All bits were checked against PyTorch. These measurements date from the introduction of streaming.

| Rate | PyTorch | DLL | Speedup | Audio / DLL time |
| --- | ---: | ---: | ---: | ---: |
| 48 kHz | 6.4170 s | 2.9329 s | 2.19× | 32.39× |
| 192 kHz | 6.5513 s | 3.0053 s | 2.18× | 31.61× |

A separate series compared two native builds on the same input before and after moving work to the CPU. Call order alternated across six pairs. Peak working sets were measured in separate fresh processes during the first `sf_separate` call. Weights were loaded and the input and output pages had already been touched.

| Rate | Before | After | Time saved | Peak RAM before, MiB | Peak RAM after, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 kHz | 3.2094 s | 2.9548 s | 7.9% | 1124.2 | 969.6 |
| 192 kHz | 3.4389 s | 3.0422 s | 11.5% | 2065.1 | 1526.3 |

At 192 kHz, the working sets before the call were 1,070.9 and 1,407.4 MiB respectively. The table therefore compares absolute peaks. Periodic Windows samples can miss brief peaks.

### Isolating the filter change

For this experiment one test DLL switched resampling paths in the same process, keeping network kernels fixed. There were 12 pairs after warm-up in varying order. PCM checksums matched.

| Input | Whole recording on GPU | In blocks | Paired saving | Wins out of 12 |
| --- | ---: | ---: | ---: | ---: |
| Small, 95 s, 48 kHz | 3.0487 s | 3.0045 s | 2.45% | 12 |
| Small, 95 s, 192 kHz | 3.2978 s | 3.1223 s | 5.47% | 12 |
| Dereverb, 32 s, 48 kHz | 4.6969 s | 4.6824 s | 0.51% | 7 |

At 48 kHz on Small, moving only the output filter to the CPU saved 2.08% in the median pair and won all 12 pairs. The additional effect of moving the input was smaller than run-to-run variation. For Dereverb the difference was also comparable to run-to-run variation.

At 192 kHz, streaming the output on the GPU saved 3.94% while retaining whole-recording GPU input filtering. With GPU output streaming already enabled, moving the input to the CPU saved another 1.10% and won 11 of 12 pairs.

### Interpreting GPU utilization

Nsight Systems traced an eight-second Large vocals call with three passes and 0.5 overlap, after one warm-up. Between the first input padding and the final output, DLL `dc489d28b17b` launched 9,608 CUDA kernels. The new CUDA image `184d0c2386f4` launched 1,707. Across the two windows the new trace contains six refinements, 96 calls to `ff512` and two encoder runs. Feed-forward took 57.0% of aggregate kernel time, the two QKV projections 18.9% and axial attention 14.3%. The matrix dimensions and pass count stayed the same.

Why do extra passes still take time? In one full, uncropped Large window, one separator processes `801 × 256` tokens of width 512 along two axes in each of eight layers. Counting two operations per multiply-add, the QKV, output and feed-forward projections alone take `16 × 801 × 256 × 24 × 512²` operations per pass, about 20.64 TFLOP. The attention products add about 3.55 TFLOP. These counts exclude the encoder shared across passes, the spectral layers and waveform reconstruction.

On the same stereo fixture with all Large stems, one pass, 0.5 overlap and full TTA, launches fell from 29,028 to 3,897. The new code ran the encoder twice for six mel inputs. It computed all 18 separator estimates. The final stem is the residual. These traces measure work on the GPU. The [inference timings](#inference-speed) include CPU work and transfers.

We traced each DLL separately through the C API on that input. The table shows peak active device allocations reported by Nsight Systems. It excludes memory that the driver and allocation pool keep in reserve. Grouping QKV for up to half a window increased the size of the temporary buffer. The full TTA case keeps a separate spectral cache and overlap state for each input variant.

| Large, 0.5 overlap | Previous DLL, MiB | New DLL, MiB |
| --- | ---: | ---: |
| Vocals, three passes, TTA off | 2,482.7 | 2,631.9 |
| All stems, one pass, full TTA | 2,934.0 | 3,670.4 |

Two Nsight Systems traces after warm-up for Small at `medium` measured a total of 4.50–4.72 ms of CPU input preparation and processing of the previous block for 32 s at 44.1 kHz, and 44.27–47.31 ms for 32.007 s at 48 kHz. In the latter case GPU kernels overlapped 98.36–98.37% of this CPU work. Across both inputs, kernels ran during 96.89–97.11% of the interval from the first window upload to the final flush. Preparation of the first window preceded that interval.

On the long signals above, `nvidia-smi` was polled every 200 ms during six DLL calls per input. The readings include desktop activity. The device sampling interval can overlap the gap before each call.

| Rate | Mean GPU use | Median | Polls at 100% | Mean excluding first second of each call | CPU time / wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 kHz | 96.3% | 99% | 17 of 87 | 99.17% | 1.02 |
| 192 kHz | 93.6% | 99% | 14 of 88 | 99.12% | 0.98 |

The last column shows average logical processor equivalents over the call. Short parallel CPU phases alternate with waiting on the GPU. A layer of size 8,832 × 512 × 2,048 with FP32 inputs ready took 34.15 ms on 16 CPU threads and 0.408 ms on the GPU. Even after rounding to BF16, 5,426 of 18,087,936 values differed. Matrix work stayed on the GPU.

An earlier SM 8.9 build contained `HMMA.16816.F32.BF16` instructions in 35 custom kernels. In five traces on the eight-second input those kernels accounted for 71.3–72.5% of total kernel time. The numerator includes entire launches with their loads and scalar instructions, excluding cuBLASLt. This percentage cannot establish Tensor Core occupancy. Nsight Compute hardware counters were unavailable.

Before the feed-forward rewrite, a separate CUDA Events test of `ff512` with 8,832 rows and `ff384` with 11,776 rows reached 59.89 and 58.73 TFLOP/s. The best median for a standalone loop of BF16 MMA with FP32 accumulation was 66.01 TFLOP/s. The calculation counts `2 × M × N × K` operations per matrix multiplication. These are individual kernel measurements.

## Reproducing the measurements

Start with the [compiler and CUDA Toolkit setup](README.md#build-from-source). Run the commands in PowerShell from the repository root. Choose the group of checks relevant to your comparison.

### Build and Rust tests

These steps use `nvcc`. Building the project, running ordinary tests and viewing help do not require a GPU.

```powershell
cargo fmt --all -- --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo build --release --locked --bins --lib
cargo test --release --locked
.\target\release\stem-fission.exe --help
```

Tests marked `--ignored` require a GPU, CUDA libraries and weights. The first command below checks TTA on Small only. The second runs that check and the other GPU tests, which need all three models. The last measures inference time without Python.

```powershell
cargo test --release --locked --test cuda tta_matches_independent_runs -- --ignored --exact
cargo test --release --locked -- --ignored --test-threads=1
cargo run --release --locked --example bench -- --model v1-Large --stems vocals --passes 5 --overlap 0.5 --runs 9
```

The [CUDA tests](tests/cuda.rs) contain 20 PCM checksums for all models at `medium` on impulses at 48 and 44.1 kHz, plus four for full TTA. The [`resample_bits` test](src/gpu/audio.rs) checks another 14 digests for sample rate conversion. These reference values were produced on the system above.

### Python environment

For PyTorch comparisons and quality metrics, use a separate environment with Python 3.11 or later. The MSST setup was checked with Python 3.12.9. Install the `2.11.0+cu130` builds of PyTorch and torchaudio and install NumPy. Check the versions before measuring.

```powershell
python -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install numpy
python -c "import torch, torchaudio, numpy; print(torch.__version__, torchaudio.__version__, numpy.__version__)"
```

[MUSDB18-HQ evaluation](#separation-quality) also needs MSST. The following two checks use a local copy of Meta's project. The scripts import it from the supplied path. Its built-in decoder handles the generated WAV files.

```powershell
git clone https://github.com/facebookresearch/stem-fission.git ..\stem-fission-reference
git -C ..\stem-fission-reference checkout 68b464ecb92f6d6b60747e52a46279b77e401db5
```

### WAV comparisons and timing

Running `parity.py` alone checks 18 cases. The `--sweep` flag includes them and the additional inputs. The `bench` example generates the PCM used for the timing tables above. The `--stream` option generates long inputs in NumPy.

```powershell
python tests/parity.py ..\stem-fission-reference --sweep
cargo build --release --locked --lib --example bench
python tests/benchmark.py ..\stem-fission-reference --quality medium --runs 10
python tests/benchmark.py ..\stem-fission-reference --quality highest --runs 4
python tests/benchmark.py ..\stem-fission-reference --tta --runs 4
python tests/benchmark.py ..\stem-fission-reference --stream --runs 4
python tests/benchmark.py ..\stem-fission-reference --stream --tta --runs 3
```

Use `--passes` to time Large vocals at a fixed overlap. Add `--all-stems` to measure all four outputs or `--tta` for both transforms. The default `medium` preset uses 0.5 overlap and `--quality highest` uses 0.75. The optional `--baseline` takes a second DLL built with the same C API. The script keeps both models in VRAM, alternates call order and checks both against PyTorch. Omit that option to load one model at a time.

```powershell
python tests/benchmark.py ..\stem-fission-reference --passes 2 3 4 5 --runs 8
python tests/benchmark.py ..\stem-fission-reference --passes 8 10 --runs 4
python tests/benchmark.py ..\stem-fission-reference --stream --passes 3 5 --runs 3
python tests/benchmark.py ..\stem-fission-reference --stream --passes 3 --all-stems --runs 3
python tests/benchmark.py ..\stem-fission-reference --passes 3 5 --all-stems --runs 4
python tests/benchmark.py ..\stem-fission-reference --passes 2 3 4 5 --tta --runs 4
python tests/benchmark.py ..\stem-fission-reference --passes 5 --tta --mono --runs 4
python tests/benchmark.py ..\stem-fission-reference --passes 5 --all-stems --tta --runs 3 --baseline ..\previous\stem_fission_core.dll
```

## Technical notes

### Changes since v0.2.0

- [Model loading](src/gpu/mod.rs) packs output projection and decoder filter weights once into the layout used by Tensor Core instructions. All models can reuse pinned buffers for large matrices. Separate CPU threads prepare cuDNN and cuBLASLt while FFT plans are created and weights are uploaded.
- The [encoder](src/gpu/encoder.rs) combines LayerNorm and feature pooling. Intermediate layers pool features before normalization. The final layer pools the normalized result. Custom SwiGLU projections start at 512 tokens and QKV projections above 1,024. Smaller shapes retain cuBLASLt to preserve the reduction order.
- [GELU and SiLU](src/gpu/kernels.cu) use two 128 KiB tables indexed by the BF16 input bits. SwiGLU rounds SiLU to BF16 before the product. Small's convolution keeps its sigmoid in FP32 through the product.
- [Attention](src/gpu/attention.cuh) uses shared memory freed at the end of the computation to write results in 16-byte vectors. [Projection kernels](src/gpu/projection.cuh) reuse shared memory for the matrix product and subsequent RMSNorm. The decoder alternates between two strips of 66 frequency bins. Matrix operations use BF16 with FP32 accumulation.
- The [window code](src/lib.rs) computes the hop in samples as `352800 − round(352800 × overlap)`. The linear fade length is bounded by the overlap and by 35,280 samples. It is zero for zero or one shared sample. The [CUDA kernel](src/gpu/kernels.cu) accumulates windows in order in a ring buffer, rounding the product, sum and division separately.

### Preserving the order of operations

When a recording ends one sample past a hop, the final window can contain just one real sample at position zero. If a fade is active, its weight there is exactly zero. The separator emits the pending sum from previous windows and reports all requested passes without running the network on that window. The first window and windows without a fade still run normally.

The first 176,401 stereo frames of the test input have this property at 0.5 overlap. With five Large vocals passes and TTA off, the median fell from 4.4718 to 2.3153 s (−48.22%) across five pairs. PyTorch took 9.2167 s. The new DLL won all five pairs and every PCM bit matched PyTorch. This saving is specific to the boundary case.

The [separator](src/gpu/separator.rs) computes the first spectrum once per window for all selected Large networks. It reuses spectral features across windows only on the first pass, for a hop divisible by 441 samples, when all five STFT frames needed for the two convolutions lie fully inside both windows. Each refinement needs the preceding waveform. The [synthesis kernel](src/gpu/kernels.cu) applies the mixture correction immediately after overlap-add and stores both estimates until the final pass. The last layer retains the necessary attention queries with margins for convolution and inverse STFT while keeping all keys and values.

The [feed-forward kernel](src/gpu/feed_forward.cuh) keeps 64 tokens and one strip of GELU activations in 96 KiB of shared memory per block. It combines the output projection, residual additions, RMSNorm and both feed-forward products. Each warp loads the next weight fragment while computing the current product. The shared-memory column permutation repeats every eight rows, so each thread computes it once for all eight copies.

The kernel fetches the first weights of the second projection while looking up GELU. It keeps the activations in registers until every warp has finished reading the previous strip. The second product accumulates in FP32 in channel order. For Small at 201 frames the reference uses two partitions of 768 channels. The kernel rounds the first partial result to BF16 and adds it after applying the bias to the second.

Large projects Q, K and V for up to 128 bands at a time on the time axis and 401 frames on the frequency axis. Each group contains complete independent sequences, so attention sees every key. Each [projection block](src/gpu/projection.cuh) covers 64 rows and 128 columns for two adjacent heads. Two such blocks share a gate calculation for 128 rows.

The spectral encoder groups 41 frames for Small and 34 for Large and Dereverb. All spectral decoders group 41 frames. A [single kernel](src/gpu/feed_forward.cuh) combines the output projection, RMSNorm, the gated feed-forward layer and the residual addition. It keeps the intermediate activations in 48 KiB of shared memory for Small and 72 KiB for the other models. The products still round to BF16 at the original boundaries.

[Linear layers](src/gpu/linear.rs) keep the original matrix shape for cuBLASLt algorithm selection and the same workspace limit. cuFFT plan dimensions stay unchanged. Reconstruction normalizes the inverse FFT before applying the window. Large rounds the mixture correction to FP32 after halving it and before adding it to either estimate. A fused multiply-add can change subnormal values and propagate the difference to later passes.

The [input FIR](src/gpu/audio.rs) finishes the current filter period when a window ends between phases. The next span starts at phase zero. For TTA the CPU transforms just the input span and its filter margins. Each variant keeps its own resampled input, spectral cache and overlap state, so TTA can use more memory than a single run.

The [weight loader](src/weights.rs) checks cached files in eight parts split at 64-byte boundaries. It concatenates the eight 32-byte digests in file order and compares the SHA-256 of that sequence against a pinned value. The part digests were derived after full-file SHA-256 verification. On Windows files are protected against writes during reading. The loader packs weights into BF16 while reading, without creating a second copy on disk. The temporary buffer for the Large encoder uses about 1.56 GiB of RAM.

### Further checks during development

These experiments took place at different stages of development. They are separate from the 421-WAV comparison.

- The SiLU and GELU tables matched CUDA PyTorch for all 65,280 finite BF16 inputs. On the RTX 4070 the packed SwiGLU product and residual addition matched the scalar operations on all 4,261,478,400 pairs of finite BF16 values.
- In 32 comparisons with Meta on the three models, one channel contained both signs of zero or the noise scale ranged from 2⁻¹¹⁶ to 2⁻¹⁴⁹. All output bits matched. Large ran with one and three passes.
- A separate comparison with Meta included two passes for bass, four for drums, six for vocals, residual-only requests, equal or opposite channels and both TTA transforms individually and together. All 23,914,164 float32 values on 44 tracks matched.
- The new kernels passed Compute Sanitizer `memcheck`, `initcheck`, `synccheck` and `racecheck` in isolated tests with partial tiles and both Small reduction paths. The embedded PTX also passed those numerical smoke tests after JIT compilation on this GPU. Assembling the PTX for the other supported targets checked compilation only. When targeting 11 architectures from SM 8.0 through SM 12.1, `ptxas` reported no register spills in the four QKV kernels and the four feed-forward kernels.
- Automatic filter selection was compared with whole-recording GPU resampling on 1,974 inputs. Streaming was active in 1,476. An additional torchaudio comparison covered 658 inputs. All 5,450,320,012 float32 values matched.
- Other checks covered 94 inputs near the 16 and 32 s thresholds, 19 inputs with pauses, silence and subnormal values, and 37 inputs with impulses at boundaries. Changing MXCSR rounding and subnormal modes exercised GPU fallback. All four stems matched across eight Small calls on 1,536,321 frames at 48 kHz.
- The [C client](tests/ffi.c) checks buffer size, cancellation, preservation of the output and handle reuse. Direct writes and the callback path matched at 48 kHz. The [C example](examples/separate.c) produced four WAVs identical to the reference. A separate set of 42 C ABI cases matched PyTorch on all 58,714,482 float32 values.
- For WAV, FLAC, MP3, Vorbis and AAC, 20 output WAVs matched revision `b6d75e7`. This compares two native decoding paths.
- Partial blocks in attention, projection, normalization, convolution and masking kernels were checked with NVIDIA Compute Sanitizer `memcheck`, `initcheck`, `synccheck` and `racecheck`. All models passed `initcheck` on an eight-second WAV. Streaming Dereverb on 3,072,003 frames at 96 kHz also matched both reference stems.

## Earlier measurements

<details>
<summary>Time to first result, inference times and GPU memory</summary>

This series compared [`b6d75e7`](https://github.com/mryolkis/stem-fission/tree/b6d75e7) with the first optimized DLL `905eba5fa586`. Both were release builds with the same toolchain. On the eight-second input at `medium` we ran 12 pairs of separate processes with alternating launch order. Only the second `sf_separate` call was timed. Results were checked against PyTorch outside the timed interval. Small and both Large configurations improved in all 12 pairs, Dereverb in 10 of 12.

| Model | Before | After | Time saved |
| --- | ---: | ---: | ---: |
| Small, all stems | 0.2345 s | 0.2083 s | 11.2% |
| Large, vocals | 1.0911 s | 1.0302 s | 5.6% |
| Large, all stems | 3.0842 s | 2.8970 s | 6.1% |
| Dereverb, both stems | 0.5907 s | 0.5816 s | 1.5% |

A comparison with both models resident in the same process covered 12 pairs at `medium` and four at `highest` after warm-up.

| Model | medium before | medium after | highest before | highest after |
| --- | ---: | ---: | ---: | ---: |
| Small, all stems | 0.2383 s | 0.2136 s | 0.4618 s | 0.3896 s |
| Large, vocals | 1.1048 s | 1.0475 s | 6.1945 s | 5.7553 s |
| Large, all stems | 3.1192 s | 2.9296 s | 18.3553 s | 17.1252 s |
| Dereverb, both stems | 0.5717 s | 0.5621 s | 0.5740 s | 0.5610 s |

In one series with an intermediate build, time for Large with all stems at `medium` rose from 3.7618 to 4.0460 s. With load order reversed it fell from 3.2275 to 3.0480 s across 24 pairs. Neither series is included in the tables.

A longer input at `medium` with resampling covered six pairs for Small and 12 for Dereverb. The 1,536,321 stereo frames at 48 kHz came from `numpy.random.default_rng(42).standard_normal((1536321, 2))`, converted to float32 and multiplied by 0.0625. PCM matched PyTorch.

| Model | Before | After | Time saved |
| --- | ---: | ---: | ---: |
| Small, all stems | 1.2694 s | 1.1297 s | 11.0% |
| Dereverb, both stems | 4.5991 s | 4.5003 s | 2.1% |

### Startup and file processing

These are medians of six fresh processes per build with weights in the filesystem cache. Creation columns measure `sf_create`. Time to first result runs from entry to `sf_create` through the first `sf_separate` result on the eight-second input at `medium`. Python startup and DLL loading are excluded.

| Model | Create before | Create after | First result before | First result after |
| --- | ---: | ---: | ---: | ---: |
| Small, all stems | 0.543 s | 0.604 s | 0.974 s | 0.852 s |
| Large, vocals | 0.768 s | 0.777 s | 2.062 s | 1.865 s |
| Large, all stems | 0.864 s | 0.868 s | 4.138 s | 3.803 s |
| Dereverb, both stems | 0.763 s | 0.768 s | 1.528 s | 1.376 s |

The CLI processed two three-minute MP3 and FLAC recordings at 44.1 kHz with Small at `medium` in 13.171 s before the changes and 11.792 s after. These are medians of six pairs from process startup through writing eight WAVs. All eight files matched PyTorch on the same decoded PCM.

### Peak active GPU allocations

Nsight Systems tracked concurrent active CUDA allocations on the eight-second input. Each version had a warm-up and two repeats at `medium`, one repeat at `highest`. CUDA pool reserves, the driver, desktop and other applications may need additional memory. These numbers cannot establish minimum VRAM requirements.

| Model | Before, MiB | After, MiB |
| --- | ---: | ---: |
| Small, all stems | 1198.7 | 1235.3 |
| Large, vocals | 2385.0 | 2482.7 |
| Large, all stems | 2640.8 | 2934.0 |
| Dereverb, both stems | 2380.4 | 2380.4 |
| Large, all stems (`highest`) | 2640.8 | 3084.0 |

</details>

## Checksums

These digests identify the measured files. A separate local build may produce a different DLL digest.

| File | SHA-256 |
| --- | --- |
| DLL built from `b6d75e7` | `ecb23f854a4e378c3641bb64b73d7a67f55a547b5db3c97a5ddc595c4a6aeed6` |
| First optimized DLL | `905eba5fa586b26caedee553fc9e174a87e2223386675ffafd9f9514ed1ff4cb` |
| v0.2.0 DLL | `17ec3d21b9da5bf1dd7ee99488a9c6e696959f27f307509b0c68e8db47a73154` |
| DLL used to time the optimized kernels | `d689afd11d47b28c56b814965e8b58012bd2f6be6bf12b4de74e0e30bf534374` |
| DLL before simplifying TTA | `6f01998d3156c67e58f9caba4793bed434371359b3828b575f76f6a9ae1e6734` |
| DLL used to check five passes with TTA | `dc489d28b17bba2348ac798f127b78fd6c7702a6b107eb2d887cde645dcb69cd` |
| DLL with fused feed-forward and refinement kernels | `d0ebf2c1d8cc7ce056ca09aee685f097a4c93fc99b715044bed0fe22790e2e37` |
| DLL with tuned multi-pass and spectral layers | `91eb97cb8c75e7fcf50c6ec3806c0fb3938759d426928336cff9f3bc65f4b335` |
| CLI for the 421-WAV comparison | `26dc87c781efe2420f1cc10d462f8875d00c565d2f8cc28c120e6014dd2bdbcd` |
| GUI with the same kernels | `792d7540e27353fe54590637bf91cafcb32236145d6f0e1c289a57ebfc5b0197` |
| CUDA image shared by this CLI, GUI and DLL | `184d0c2386f42dc1314f2d7616be54578041bf1b081fa259c212eca017e6baa9` |
| v0.3.0 DLL without the GUI | `7925b709091f06fc580d88e4fa7427e12bca36c5718160a2be22f45a2ed0246f` |
| Local v0.4.0 DLL | `9c3bd93b8af25c2f52510aa19e83b04235da2362c776b989cf9de2d030da63ad` |
| Local v0.4.0 CLI | `3c8ca7d231087be4868287314d6f85909467d088a3734ca2c2310904c198401a` |
| Local v0.4.0 GUI | `a5972a26cbd9285f23317495f3b8a95a8d5b444060fc66ded844225f5557b1a7` |
| Local v0.4.0 `stem-fission-windows-x64-fused.zip` | `83425f5a2220fba4141b0c97d6049dd085c90268b81000db29e173a656c21a8a` |
| CUDA image for the 419-WAV comparison | `318ac703a25feaa6a10989b61c52c0412451fc738e002249d70e1021e39b195b` |
| Shared GUI, CLI and DLL CUDA image after simplifying the linear fade | `8bb8ba79a0fb34f5309188635fd993030878a7de6eda49be90c7c69478e84d75` |
| Eight-second benchmark PCM, interleaved L/R float32 | `d64378b4b3ed3f00832425f2a36e11cf35c2a68b8380f4f9e4f5d197d7ac0bdf` |
