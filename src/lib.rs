//! Separate audio into stereo stems with Meta Stem Fission on CUDA.
//!
//! Use [`process`] for a batch of files. For an application that supplies PCM or
//! chooses a destination for each input, create a [`Separator`] and reuse it.
//! Creating the separator loads model weights and may download missing files.
//!
//! # Extract vocals with five passes and both TTA transforms
//!
//! ```no_run
//! use stem_fission_core::{Frame, Model, Options, Separator, Stem, Tta};
//!
//! # fn main() -> anyhow::Result<()> {
//! let options = Options {
//!     model: Model::Large,
//!     passes: Some(5),
//!     overlap: Some(0.5),
//!     tta: Tta { swap: true, polarity: true },
//!     stems: vec![Stem::Vocals],
//!     ..Options::default()
//! };
//! let mut net = Separator::new(&options, &mut |_| Ok(()))?;
//! let input: Vec<Frame> = vec![[0.0, 0.0]; 44_100];
//! let tracks = net.separate(&input, 44_100, &mut |_| Ok(()))?;
//! assert_eq!(tracks[0].0, Stem::Vocals);
//! assert_eq!(tracks[0].1.len(), input.len());
//! # Ok(())
//! # }
//! ```

mod audio;
mod ffi;
mod gpu;
mod weights;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use std::path::{Path, PathBuf};
/// Torch Hub checkpoints directory, honoring `TORCH_HOME` and `XDG_CACHE_HOME`.
pub use weights::default_dir as default_weights_dir;

const RATE: usize = 44100;
const WINDOW: usize = 8 * RATE;
/// One stereo PCM frame in `[left, right]` order.
pub type Frame = [f32; 2];
/// A complete recording or stem at its original sample rate.
pub type Track = Vec<Frame>;
/// Separated tracks in the order returned by [`Separator::stems`].
pub type Output = Vec<(Stem, Track)>;

/// Network family. Only [`Model::Large`] performs iterative refinement.
#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum, Default)]
pub enum Model {
    #[value(name = "v1-Small")]
    Small,
    #[default]
    #[value(name = "v1-Large")]
    Large,
    #[value(name = "dereverb-v1-Large")]
    Dereverb,
}
/// Starting values for pass count and overlap. See [`Options::passes`] and [`Options::overlap`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
pub enum Quality {
    Medium,
    High,
    Highest,
}
/// Output track identifier. Dereverb returns dry vocals and reverb.
#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
pub enum Stem {
    Vocals,
    Drums,
    Bass,
    Other,
    Reverb,
}

impl Stem {
    /// File name without the `.wav` extension and the identifier used by the CLI and C API.
    pub fn name(self) -> &'static str {
        match self {
            Self::Vocals => "vocals",
            Self::Drums => "drums",
            Self::Bass => "bass",
            Self::Other => "other",
            Self::Reverb => "reverb",
        }
    }
}

impl Model {
    /// Available stems in the default output order for this model.
    pub fn stems(self) -> &'static [Stem] {
        use Stem::*;
        match self {
            Self::Dereverb => &[Vocals, Reverb],
            _ => &[Vocals, Drums, Bass, Other],
        }
    }
    /// Small uses `Medium`. Large and Dereverb use `Highest`.
    pub fn default_quality(self) -> Quality {
        if self == Self::Small {
            Quality::Medium
        } else {
            Quality::Highest
        }
    }
    fn residual(self) -> Option<Stem> {
        match self {
            Self::Small => None,
            Self::Large => Some(Stem::Other),
            Self::Dereverb => Some(Stem::Reverb),
        }
    }
}

/// MSST-style test-time augmentation. Each transform includes the original input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::Args)]
pub struct Tta {
    /// Average with a left/right channel swap
    #[arg(long = "tta-swap", alias = "tta-swap-channels")]
    pub swap: bool,
    /// Average with both channels inverted
    #[arg(long = "tta-polarity", alias = "tta-invert")]
    pub polarity: bool,
}

impl Tta {
    fn views(self) -> impl Iterator<Item = View> {
        [
            Some(View::Original),
            self.swap.then_some(View::Swap),
            self.polarity.then_some(View::Invert),
        ]
        .into_iter()
        .flatten()
    }

    /// Number of input variants, including the original once and one per enabled transform.
    pub fn count(self) -> usize {
        self.views().count()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Original,
    Swap,
    Invert,
}

impl View {
    // Each transform is its own inverse.
    fn apply(self, [l, r]: Frame) -> Frame {
        match self {
            Self::Original => [l, r],
            Self::Swap => [r, l],
            Self::Invert => [-l, -r],
        }
    }
}

#[derive(Clone, Copy)]
struct Inference {
    passes: usize,
    hop: usize,
    tta: Tta,
}

impl Inference {
    fn new(model: Model, passes: u32, overlap: f64, tta: Tta) -> Result<Self> {
        ensure!(passes > 0, "Passes must be positive");
        ensure!(
            passes == 1 || model == Model::Large,
            "Only v1-Large supports multiple refinement passes"
        );
        ensure!(
            (0.0..=0.99).contains(&overlap),
            "Overlap must be between 0 and 0.99"
        );
        let hop = WINDOW - (WINDOW as f64 * overlap).round() as usize;
        Ok(Self {
            passes: passes as usize,
            hop,
            tta,
        })
    }

    fn fade(self) -> usize {
        let n = WINDOW - self.hop;
        // A one-sample overlap cannot have two zero endpoints.
        if n < 2 { 0 } else { n.min(WINDOW / 10) }
    }
}

/// Settings for one [`Separator`] or a batch passed to [`process`].
///
/// By default, Large returns all four stems with three passes, 0.75 overlap and TTA off.
/// Explicit numeric settings override the corresponding preset values independently.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Selects the network weights and available stems.
    pub model: Model,
    /// Use the model default when omitted.
    pub quality: Option<Quality>,
    /// Positive refinement count per window. Small and Dereverb accept only 1.
    pub passes: Option<u32>,
    /// Fraction of an eight-second window shared with the next, 0 to 0.99.
    pub overlap: Option<f64>,
    /// Restore each transformed output and average it with the original estimate.
    pub tta: Tta,
    /// Empty selects all stems supported by the model.
    pub stems: Vec<Stem>,
    /// Folder containing the official `.pt` files. Defaults to [`default_weights_dir`].
    pub weights_dir: Option<PathBuf>,
    /// Zero-based CUDA device index.
    pub device: usize,
}

impl Options {
    /// Selected preset before numeric overrides.
    pub fn quality(&self) -> Quality {
        self.quality.unwrap_or_else(|| self.model.default_quality())
    }

    /// Effective pass count. By default Large uses three on `High` and `Highest`, one otherwise.
    pub fn passes(&self) -> u32 {
        self.passes.unwrap_or_else(|| {
            if self.model == Model::Large && self.quality() != Quality::Medium {
                3
            } else {
                1
            }
        })
    }

    /// Effective overlap fraction. `Highest` starts at 0.75 and the other presets at 0.5.
    pub fn overlap(&self) -> f64 {
        self.overlap.unwrap_or_else(|| {
            if self.quality() == Quality::Highest {
                0.75
            } else {
                0.5
            }
        })
    }

    /// Resolve the stem list and reject duplicates or stems unavailable for this model.
    pub fn selection(&self) -> Result<&[Stem]> {
        let all = self.model.stems();
        if self.stems.is_empty() {
            return Ok(all);
        }
        for (i, s) in self.stems.iter().enumerate() {
            ensure!(
                all.contains(s),
                "{} is unavailable for {:?}",
                s.name(),
                self.model
            );
            ensure!(!self.stems[..i].contains(s), "Duplicate stem {}", s.name());
        }
        Ok(&self.stems)
    }
}

/// Synchronous notifications during loading, separation and file output.
#[derive(Clone, Debug)]
pub enum Progress {
    Weights {
        name: &'static str,
        done: u64,
        size: u64,
        download: bool,
    },
    Loading(&'static str),
    Device(String),
    File(PathBuf),
    /// Completed windows for one file, counting all TTA variants. Starts at zero.
    Chunk {
        done: usize,
        total: usize,
    },
    /// One-based refinement step for a Large network in the current window.
    Pass {
        stem: Stem,
        step: usize,
        passes: usize,
    },
    Saved(PathBuf),
}
/// Return an error to stop at the next progress notification.
pub type Report<'a> = dyn FnMut(Progress) -> Result<()> + 'a;

/// Loaded CUDA model and settings. Reuse this instance for inputs with the same options.
pub struct Separator {
    gpu: gpu::Gpu,
    stems: Vec<Stem>,
    model: Model,
    inference: Inference,
}

impl Separator {
    /// Validate the settings and load the weights needed for the selected stems.
    pub fn new(options: &Options, report: &mut Report<'_>) -> Result<Self> {
        let stems = options.selection()?.to_vec();
        let model = options.model;
        let inference = Inference::new(model, options.passes(), options.overlap(), options.tta)?;
        let gpu = gpu::Gpu::new(options, &stems, report)?;
        Ok(Self {
            gpu,
            stems,
            model,
            inference,
        })
    }
    /// Output order resolved when the model was loaded.
    pub fn stems(&self) -> &[Stem] {
        &self.stems
    }

    /// Separate nonempty, finite stereo PCM sampled at `sample_rate` Hz.
    ///
    /// Each returned track has the input frame count and sample rate. To supply
    /// mono audio, duplicate each sample into both channels. Returning an error
    /// from `report` cancels the call.
    pub fn separate(
        &mut self,
        input: &[Frame],
        sample_rate: u32,
        report: &mut Report<'_>,
    ) -> Result<Output> {
        let mut out: Output = self.stems.iter().map(|&s| (s, Vec::new())).collect();
        self.infer(input, sample_rate, report, |i, span, data| {
            let n = span.len();
            let track = &mut out[i].1;
            if n == input.len() {
                // A whole track from cuDNN or a single short window can
                // be returned directly, including very large 192 kHz stems.
                data.truncate(n);
                *track = std::mem::take(data);
            } else {
                if track.is_empty() {
                    track.reserve_exact(input.len());
                }
                track.extend_from_slice(&data[..n]);
            }
            Ok(())
        })?;
        Ok(out)
    }

    // Memory and WAV outputs consume the same finalized stereo spans.
    fn infer(
        &self,
        input: &[Frame],
        sample_rate: u32,
        report: &mut Report<'_>,
        mut write: impl FnMut(usize, std::ops::Range<usize>, &mut Track) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            !input.is_empty() && sample_rate > 0,
            "Expected non-empty PCM with a positive sample rate"
        );
        ensure!(finite(input), "Non-finite PCM input");
        let tta = self.inference.tta;
        let views = tta.count();
        if views == 1 {
            return self.infer_once(input, sample_rate, report, write);
        }

        let mut sums = vec![vec![[0.; 2]; input.len()]; self.stems.len()];
        let mut transformed = Vec::with_capacity(input.len());
        for (index, view) in tta.views().enumerate() {
            let pcm = if view == View::Original {
                input
            } else {
                transformed.clear();
                transformed.extend(input.iter().map(|&s| view.apply(s)));
                &transformed
            };
            let mut progress = |event| match event {
                Progress::Chunk { done: 0, .. } if index != 0 => Ok(()),
                Progress::Chunk { done, total } => report(Progress::Chunk {
                    done: index * total + done,
                    total: views * total,
                }),
                event => report(event),
            };
            self.infer_once(pcm, sample_rate, &mut progress, |i, span, track| {
                let samples = &track[..span.len()];
                for (sum, &sample) in sums[i][span].iter_mut().zip(samples) {
                    let [l, r] = view.apply(sample);
                    sum[0] += l;
                    sum[1] += r;
                }
                Ok(())
            })?;
        }
        for (i, track) in sums.iter_mut().enumerate() {
            for x in track.as_flattened_mut() {
                *x /= views as f32;
            }
            ensure!(finite(track), "Non-finite model output");
            write(i, 0..input.len(), track)?;
        }
        Ok(())
    }

    fn infer_once(
        &self,
        input: &[Frame],
        sample_rate: u32,
        report: &mut Report<'_>,
        mut write: impl FnMut(usize, std::ops::Range<usize>, &mut Track) -> Result<()>,
    ) -> Result<()> {
        let rate = sample_rate as usize;
        let native = rate == RATE;
        let (mut converted, input_fir) = if native {
            (Vec::new(), None)
        } else {
            self.gpu.prepare_input(input, rate)?
        };
        let frames = if native { input.len() } else { converted.len() };
        let extend = self.model != Model::Dereverb;
        let hop = self.inference.hop;
        let (padding, starts) = windows(frames, extend, hop);
        let output_fir = self.gpu.output_fir(frames, rate)?;
        // Dereverb emits a complete last window. Other models emit at
        // most one hop, even when the last window contains reflection.
        let max_span = if extend {
            starts.get(1).copied().unwrap_or(WINDOW)
        } else {
            WINDOW
        };
        let device_fir = self.gpu.device_fir(frames, rate, input.len(), max_span)?;
        let direct = native || device_fir.is_some();
        let capacity = if let Some(fir) = &device_fir {
            fir.capacity()
        } else if native {
            WINDOW.min(frames)
        } else {
            output_fir.as_ref().map_or(frames, |f| f.capacity())
        };
        let mut estimates = self.gpu.estimates(capacity, &self.stems, device_fir)?;
        let mut resampled: Output = estimates
            .tracks
            .iter()
            .map(|(s, _)| (*s, Vec::new()))
            .collect();
        let rest = self.model.residual().filter(|s| self.stems.contains(s));
        let mut written = 0;
        // read counts downloaded frames, written counts frames at the input
        // rate. Only the fallback needs a complete unresampled recording.
        let mut emit = |tracks: &mut Output, read: usize, last: bool| -> Result<usize> {
            let mut end = read;
            let mut dest = 0;
            let data = if let Some(fir) = &output_fir {
                let valid = fir.offset(read, written);
                let n = fir.end(read, last).min(input.len());
                if !last && n == written {
                    return Ok(valid);
                }
                end = if last { input.len() } else { n };
                let start = written;
                let pairs = tracks.iter_mut().zip(&mut resampled);
                let ok = check_spans(pairs, |_, ((_, x), (_, y))| {
                    y.resize(end - start, [0.; 2]);
                    fir.filter(&mut x[..valid], &mut y[..n - start], last);
                    y[n - start..].fill([0.; 2]);
                    rest.is_some() || finite(y)
                });
                ensure!(ok, "Non-finite model output");
                if !last {
                    dest = fir.offset(read, n);
                }
                &mut resampled
            } else {
                if !direct {
                    if !last {
                        return Ok(read);
                    }
                    for (_, pcm) in tracks.iter_mut() {
                        *pcm = self.gpu.resample(pcm, RATE, rate)?;
                        pcm.resize(input.len(), [0.; 2]);
                    }
                    end = input.len();
                }
                if rest.is_none() {
                    ensure!(
                        tracks.iter().all(|(_, pcm)| finite(&pcm[..end - written])),
                        "Non-finite model output"
                    );
                }
                tracks
            };
            let n = end - written;
            if n > 0 {
                let mut extra = if rest.is_some() {
                    residual(&input[written..end], data)?
                } else {
                    Vec::new()
                };
                for (i, &s) in self.stems.iter().enumerate() {
                    let pcm = if Some(s) == rest {
                        &mut extra
                    } else {
                        &mut data
                            .iter_mut()
                            .find(|(k, _)| *k == s)
                            .context("Missing stem")?
                            .1
                    };
                    write(i, written..end, pcm)?;
                }
                written = end;
            }
            Ok(dest)
        };

        let mut read = 0;
        let mut scratch = Vec::new();
        report(Progress::Chunk {
            done: 0,
            total: starts.len(),
        })?;
        for (i, &start) in starts.iter().enumerate() {
            let window = Window::new(start, starts.get(i + 1).copied(), frames, padding);
            let mix = if native { input } else { &converted };
            let valid = window.valid;
            let left = start + window.src.start;
            let right = start + window.src.end;
            let dst = left - padding..right - padding;
            let end = start + valid;
            // Interior windows are already contiguous in the input.
            let chunk = if dst.len() == WINDOW {
                &mix[dst]
            } else {
                scratch.clear();
                scratch.reserve(WINDOW);
                scratch.extend((start..left).map(|t| mix[padding - t]));
                scratch.extend_from_slice(&mix[dst]);
                scratch.extend((right..end).map(|t| mix[2 * frames - 2 - (t - padding)]));
                if extend && valid > WINDOW / 2 {
                    // Reflect without repeating the last sample.
                    let stop = valid - 1;
                    scratch.extend_from_within(stop - (WINDOW - valid)..stop);
                    scratch[valid..].reverse();
                } else {
                    scratch.resize(WINDOW, [0.; 2]);
                }
                &scratch
            };
            // Queue the input upload and encoder on the private stream.
            // Prepare the next hop and consume the previous download
            // while that work runs. No worker survives a progress callback.
            let encoded = self.gpu.begin(chunk, valid)?;
            if let Some(fir) = &input_fir {
                let ready = (start + WINDOW).min(frames);
                let end = (ready + window.hop.unwrap_or(0)).min(frames);
                fir.prefetch(input, ready, &mut converted[ready..end]);
            }
            let dest = emit(&mut estimates.tracks, read, false)?;
            read = self.gpu.run(
                encoded,
                window,
                self.inference,
                &mut estimates,
                dest,
                report,
            )?;
            report(Progress::Chunk {
                done: i + 1,
                total: starts.len(),
            })?;
        }
        emit(&mut estimates.tracks, read, true)?;
        Ok(())
    }

    /// Write each selected stem directly to `dir` as a stereo float32 WAV.
    /// An existing output file causes an error.
    pub fn process_file(&mut self, path: &Path, dir: &Path, report: &mut Report<'_>) -> Result<()> {
        check_output(dir, &self.stems)?;
        self.process_pcm(audio::decode(path)?, dir, report)
    }

    fn process_pcm(
        &mut self,
        (pcm, rate): (Track, u32),
        dir: &Path,
        report: &mut Report<'_>,
    ) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        // Stream into temporary files while the GPU processes later windows.
        // On cancellation any unpublished files are removed by their owners.
        let mut files = self
            .stems
            .iter()
            .map(|_| audio::start_wav(dir, pcm.len(), rate))
            .collect::<Result<Vec<_>>>()?;
        self.infer(&pcm, rate, report, |i, span, x| {
            audio::write_frames(&mut files[i], &x[..span.len()])
        })?;
        publish(dir, &self.stems, files, report)
    }
}

fn publish(
    dir: &Path,
    stems: &[Stem],
    files: Vec<tempfile::NamedTempFile>,
    report: &mut Report<'_>,
) -> Result<()> {
    for (s, temp) in stems.iter().zip(files) {
        let path = dir.join(format!("{}.wav", s.name()));
        temp.persist_noclobber(&path)
            .with_context(|| format!("Writing {}", path.display()))?;
        report(Progress::Saved(path))?;
    }
    Ok(())
}

fn check_output(dir: &Path, stems: &[Stem]) -> Result<()> {
    for s in stems {
        let dest = dir.join(format!("{}.wav", s.name()));
        ensure!(
            !dest.try_exists()?,
            "Output already exists: {}",
            dest.display()
        );
    }
    Ok(())
}

fn windows(n: usize, extend: bool, hop: usize) -> (usize, Vec<usize>) {
    if hop == WINDOW {
        return (0, (0..n).step_by(hop).collect());
    }
    let margin = WINDOW - hop;
    if extend {
        let pad = if n > 2 * margin { margin } else { 0 };
        (pad, (0..pad + n).step_by(hop).collect())
    } else {
        let last = n.saturating_sub(WINDOW);
        (0, (0..last).step_by(hop).chain([last]).collect())
    }
}

// src covers the real samples in this padded window. The prefix
// ending before the next window is final and can be copied to dst.
struct Window {
    valid: usize,
    hop: Option<usize>,
    src: std::ops::Range<usize>,
    dst: std::ops::Range<usize>,
    first: bool,
    last: bool,
}

impl Window {
    fn new(start: usize, next: Option<usize>, frames: usize, pad: usize) -> Self {
        let length = frames + 2 * pad;
        let end = (start + WINDOW).min(length);
        let left = start.max(pad);
        let right = end.min(pad + frames);
        let done = next.unwrap_or(right).max(pad);
        Self {
            valid: end - start,
            hop: next.map(|n| n - start),
            src: left - start..right - start,
            dst: left - pad..done - pad,
            first: start == 0,
            last: end == length,
        }
    }
}

// Run the first span on the caller, avoiding worker startup for short
// clips. Four spans saturated memory bandwidth for the PCM checks.
fn check_spans<T: Send>(
    mut spans: impl ExactSizeIterator<Item = T>,
    check: impl Fn(usize, T) -> bool + Sync,
) -> bool {
    let Some(first) = spans.next() else {
        return true;
    };
    if spans.len() == 0 {
        return check(0, first);
    }
    std::thread::scope(|scope| {
        let check = &check;
        let jobs: Vec<_> = spans
            .enumerate()
            .map(|(i, part)| scope.spawn(move || check(i + 1, part)))
            .collect();
        check(0, first) && jobs.into_iter().all(|j| j.join().unwrap())
    })
}

fn finite(pcm: &[Frame]) -> bool {
    let block = pcm.len().div_ceil(4).max(1 << 19);
    check_spans(pcm.chunks(block), |_, samples| {
        // A non-short-circuit reduction lets LLVM check several samples per instruction.
        samples
            .as_flattened()
            .iter()
            .fold(true, |ok, x| ok & x.is_finite())
    })
}

fn residual(input: &[Frame], tracks: &Output) -> Result<Track> {
    ensure!(matches!(tracks.len(), 1 | 3), "Missing residual stems");
    let mut result = vec![[0.; 2]; input.len()];
    let block = input.len().div_ceil(4).max(WINDOW);
    // Check the resampled stems in the same pass. Split across samples
    // only, preserving PyTorch's left-to-right order within each sum.
    let ok = check_spans(result.chunks_mut(block), |i, out| {
        let r = i * block..i * block + out.len();
        let src = |k: usize| &tracks[k].1[r.clone()];
        let pairs = out.iter_mut().zip(&input[r.clone()]).zip(src(0));
        let mut ok = true;
        if tracks.len() == 1 {
            for ((y, x), v) in pairs {
                for c in 0..2 {
                    ok &= v[c].is_finite();
                    y[c] = x[c] - v[c];
                }
            }
        } else {
            for ((((y, x), v), d), b) in pairs.zip(src(1)).zip(src(2)) {
                for c in 0..2 {
                    ok &= v[c].is_finite() & d[c].is_finite() & b[c].is_finite();
                    y[c] = x[c] - (v[c] + d[c] + b[c]);
                }
            }
        }
        ok
    });
    ensure!(ok, "Non-finite model output");
    Ok(result)
}

/// Process files in input order with one model load and a subfolder per input.
///
/// The folder name is the input file name without its extension. Duplicate
/// destination folders and existing target WAVs are rejected before loading
/// the model. Completed outputs remain on disk if a later input fails.
pub fn process(
    options: &Options,
    inputs: &[PathBuf],
    output: &Path,
    report: &mut Report<'_>,
) -> Result<()> {
    ensure!(!inputs.is_empty(), "No audio files");
    let stems = options.selection()?;
    let mut dirs = Vec::new();
    for path in inputs {
        ensure!(path.is_file(), "File not found: {}", path.display());
        let name = path.file_stem().context("Missing file name")?;
        ensure!(name != "." && name != "..", "Unsafe output directory name");
        let dir = output.join(name);
        ensure!(
            !dirs
                .iter()
                .any(|d: &PathBuf| d.to_string_lossy().to_lowercase()
                    == dir.to_string_lossy().to_lowercase()),
            "Duplicate output folder {}",
            dir.display()
        );
        check_output(&dir, stems)?;
        dirs.push(dir);
    }
    // Decode the first file during model loading, then stay at most one
    // song ahead of the GPU. Report progress and errors in input order.
    std::thread::scope(|scope| {
        let (send, recv) = std::sync::mpsc::sync_channel(0);
        scope.spawn(move || {
            for path in inputs {
                let audio = audio::decode(path);
                let failed = audio.is_err();
                if send.send(audio).is_err() || failed {
                    break;
                }
            }
        });
        let mut net = Separator::new(options, report)?;
        for (path, dir) in inputs.iter().zip(dirs) {
            report(Progress::File(path.clone()))?;
            check_output(&dir, stems)?;
            net.process_pcm(recv.recv()??, &dir, report)?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use Stem::*;

    #[test]
    fn release_defaults_and_dependencies() {
        assert_eq!(
            Options::default().selection().unwrap(),
            [Vocals, Drums, Bass, Other]
        );
        assert_eq!(Model::Small.default_quality(), Quality::Medium);
        assert_eq!(Model::Large.default_quality(), Quality::Highest);
        assert_eq!(Model::Dereverb.stems(), [Vocals, Reverb]);
        assert_eq!(Model::Large.checkpoints(&[Vocals]).1.len(), 1);
        assert_eq!(Model::Large.checkpoints(&[Other]).1.len(), 3);
        assert_eq!(Model::Dereverb.checkpoints(&[Reverb]).1[0].1, [Vocals]);
        assert_eq!(
            Model::Small.checkpoints(&[Vocals]).1[0].1,
            [Drums, Bass, Other, Vocals]
        );
        for stems in [vec![Reverb], vec![Bass, Bass]] {
            let options = Options {
                stems,
                ..Default::default()
            };
            assert!(options.selection().is_err());
        }
    }

    #[test]
    fn custom_quality_and_tta() -> Result<()> {
        let mut opts = Options::default();
        assert_eq!(
            (opts.passes(), opts.overlap(), opts.tta.count()),
            (3, 0.75, 1)
        );
        opts.quality = Some(Quality::Medium);
        assert_eq!((opts.passes(), opts.overlap()), (1, 0.5));
        opts.passes = Some(5);
        opts.overlap = Some(0.99);
        opts.tta = Tta {
            swap: true,
            polarity: true,
        };
        assert_eq!(opts.tta.count(), 3);
        for view in opts.tta.views() {
            let frame = [0.125, -0.75];
            assert_eq!(view.apply(view.apply(frame)), frame);
        }
        let config = Inference::new(opts.model, opts.passes(), opts.overlap(), opts.tta)?;
        assert_eq!(
            (config.passes, config.hop, config.fade()),
            (5, WINDOW / 100, WINDOW / 10)
        );
        for overlap in [-0.01, 0.991, f64::NAN, f64::INFINITY] {
            assert!(Inference::new(Model::Large, 1, overlap, opts.tta).is_err());
        }
        for (model, passes) in [(Model::Small, 2), (Model::Dereverb, 2), (Model::Large, 0)] {
            assert!(Inference::new(model, passes, 0.5, opts.tta).is_err());
        }
        for (margin, fade) in [
            (0, 0),
            (1, 0),
            (2, 2),
            (200, 200),
            (WINDOW / 4, WINDOW / 10),
        ] {
            let config = Inference::new(Model::Large, 1, margin as f64 / WINDOW as f64, opts.tta)?;
            assert_eq!((config.hop, config.fade()), (WINDOW - margin, fade));
        }
        Ok(())
    }

    #[test]
    fn last_window_and_reflection_boundary() {
        let half = WINDOW / 2;
        assert_eq!(windows(WINDOW, true, half), (0, vec![0, half]));
        assert_eq!(
            windows(WINDOW + 1, true, half),
            (half, vec![0, half, WINDOW, WINDOW + half])
        );
        assert_eq!(windows(WINDOW + 1, false, WINDOW / 4), (0, vec![0, 1]));
        assert_eq!(windows(1, false, half), (0, vec![0]));
        for extend in [false, true] {
            assert_eq!(windows(WINDOW + 1, extend, WINDOW), (0, vec![0, WINDOW]));
            let n = 3 * WINDOW + 17;
            let (pad, starts) = windows(n, extend, WINDOW / 100);
            let mut end = 0;
            for (i, &start) in starts.iter().enumerate() {
                let w = Window::new(start, starts.get(i + 1).copied(), n, pad);
                assert_eq!(w.dst.start, end);
                assert!(w.dst.len() <= w.src.len() && w.src.end <= w.valid);
                end = w.dst.end;
            }
            assert_eq!(end, n);
        }
    }

    #[test]
    fn no_crossfade_gaps() {
        for n in [
            1,
            WINDOW / 4,
            WINDOW / 2 + 1,
            WINDOW,
            WINDOW + 1,
            3 * WINDOW / 2 - 1,
            3 * WINDOW / 2,
            3 * WINDOW / 2 + 1,
            2 * WINDOW + 37,
        ] {
            for hop in [
                WINDOW,
                WINDOW - 1,
                WINDOW - 2,
                WINDOW - 1723,
                WINDOW / 2,
                WINDOW / 4,
            ] {
                for extend in [true, false] {
                    let (p, starts) = windows(n, extend, hop);
                    let mut done = 0;
                    let mut ring = vec![0u32; WINDOW];
                    for (i, &s) in starts.iter().enumerate() {
                        let w = Window::new(s, starts.get(i + 1).copied(), n, p);
                        assert_eq!(w.dst.start, done);
                        assert!(
                            w.dst.len() <= w.src.len() && w.src.end <= w.valid && w.valid <= WINDOW
                        );
                        for (j, t) in w.src.enumerate() {
                            let weight = &mut ring[(done + j) % WINDOW];
                            if WINDOW - hop < 2 || (w.first || t > 0) && (w.last || t + 1 < WINDOW)
                            {
                                *weight += 1;
                            }
                            if j < w.dst.len() {
                                assert!(*weight > 0);
                                *weight = 0;
                            }
                        }
                        done = w.dst.end;
                    }
                    assert_eq!(done, n);
                    assert!(ring.iter().all(|&x| x == 0));
                }
            }
        }
    }

    #[test]
    fn preserve_float_samples_and_existing_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("тест");
        let samples = [[1.25, -2.0], [-0.001, 0.]];
        std::fs::create_dir_all(&out)?;
        let mut temp = audio::start_wav(&out, samples.len(), 48000)?;
        audio::write_frames(&mut temp, &samples[..1])?;
        audio::write_frames(&mut temp, &samples[1..])?;
        publish(&out, &[Vocals], vec![temp], &mut |_| Ok(()))?;
        let temp = audio::start_wav(&out, 1, 44100)?;
        assert!(publish(&out, &[Vocals], vec![temp], &mut |_| Ok(())).is_err());
        let (pcm, rate) = audio::decode(&out.join("vocals.wav"))?;
        assert_eq!(pcm, samples);
        assert_eq!(rate, 48000);
        Ok(())
    }

    #[test]
    fn cancelled_write_only_publishes_reported_stems() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let stems = [Drums, Vocals, Bass];
        let files = stems
            .iter()
            .map(|_| audio::start_wav(dir.path(), 0, 44100))
            .collect::<Result<_>>()?;
        let first = dir.path().join("drums.wav");
        let result = publish(dir.path(), &stems, files, &mut |event| {
            assert!(matches!(event, Progress::Saved(ref path) if path == &first));
            anyhow::bail!("cancelled")
        });
        assert_eq!(result.unwrap_err().to_string(), "cancelled");
        assert!(first.is_file());
        assert_eq!(std::fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn parallel_residual_preserves_order_and_checks_each_span() -> Result<()> {
        let n = 2 * WINDOW + 3;
        let input = vec![[1., -0.]; n];
        let mut tracks = vec![
            (Vocals, vec![[1e12, 0.]; n]),
            (Drums, vec![[-1e12, 0.]; n]),
            (Bass, vec![[1., 0.]; n]),
        ];
        let out = residual(&input, &tracks)?;
        assert!(
            out.iter()
                .all(|p| p.map(f32::to_bits) == [0, (-0f32).to_bits()])
        );
        for i in [0, n / 2, n - 1] {
            tracks[2].1[i][1] = f32::NAN;
            assert!(!finite(&tracks[2].1));
            assert!(residual(&input, &tracks).is_err());
            tracks[2].1[i][1] = 0.;
        }
        Ok(())
    }

    #[test]
    fn mono_pcm_is_duplicated() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mono.wav");
        let mut writer = hound::WavWriter::create(
            &path,
            hound::WavSpec {
                channels: 1,
                sample_rate: 22050,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        for s in [i16::MIN, 16384, 0] {
            writer.write_sample(s)?;
        }
        writer.finalize()?;
        assert_eq!(
            audio::decode(&path)?,
            (vec![[-1.; 2], [0.5; 2], [0.; 2]], 22050)
        );
        Ok(())
    }

    #[test]
    fn validate_before_cuda() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let input = root.join("song.wav");
        std::fs::write(&input, [])?;
        let mut unexpected = |_| panic!("validation should not initialize a GPU");
        let opt = Options::default();
        assert!(process(&opt, &[input.clone(), input.clone()], root, &mut unexpected).is_err());
        std::fs::create_dir(root.join("song"))?;
        std::fs::hard_link(&input, root.join("song/vocals.wav"))?;
        assert!(process(&opt, &[input], root, &mut unexpected).is_err());
        Ok(())
    }
}
