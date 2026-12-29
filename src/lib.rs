//! Native CUDA inference for Meta Stem Fission. Stereo PCM is interleaved.
mod audio;
mod ffi;
mod gpu;
mod weights;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use std::path::{Path, PathBuf};
pub use weights::default_dir as default_weights_dir;

const RATE: usize = 44100;
const WINDOW: usize = 8 * RATE;
pub type Frame = [f32; 2];
pub type Track = Vec<Frame>;
pub type Output = Vec<(Stem, Track)>;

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
#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
pub enum Quality {
    Medium,
    High,
    Highest,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
pub enum Stem {
    Vocals,
    Drums,
    Bass,
    Other,
    Reverb,
}

impl Stem {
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
    pub fn stems(self) -> &'static [Stem] {
        use Stem::*;
        match self {
            Self::Dereverb => &[Vocals, Reverb],
            _ => &[Vocals, Drums, Bass, Other],
        }
    }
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

#[derive(Clone, Debug, Default)]
pub struct Options {
    pub model: Model,
    pub quality: Option<Quality>,
    /// Empty selects all stems supported by the model.
    pub stems: Vec<Stem>,
    pub weights_dir: Option<PathBuf>,
    pub device: usize,
}

impl Options {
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
    Chunk {
        done: usize,
        total: usize,
    },
    Pass {
        stem: Stem,
        step: usize,
        passes: usize,
    },
    Saved(PathBuf),
}
/// Return an error to stop at the next progress notification.
pub type Report<'a> = dyn FnMut(Progress) -> Result<()> + 'a;

pub struct Separator {
    gpu: gpu::Gpu,
    stems: Vec<Stem>,
    model: Model,
    quality: Quality,
}

impl Separator {
    pub fn new(options: &Options, report: &mut Report<'_>) -> Result<Self> {
        let stems = options.selection()?.to_vec();
        let gpu = gpu::Gpu::new(options, &stems, report)?;
        let model = options.model;
        Ok(Self {
            gpu,
            stems,
            model,
            quality: options.quality.unwrap_or_else(|| model.default_quality()),
        })
    }
    pub fn stems(&self) -> &[Stem] {
        &self.stems
    }

    pub fn separate(
        &mut self,
        input: &[Frame],
        sample_rate: u32,
        report: &mut Report<'_>,
    ) -> Result<Output> {
        ensure!(
            !input.is_empty() && sample_rate > 0,
            "Expected non-empty PCM with a positive sample rate"
        );
        ensure!(finite(input), "Non-finite PCM input");
        let resampled;
        let mix = if sample_rate as usize == RATE {
            input
        } else {
            resampled = self.gpu.resample(input, sample_rate as usize, RATE)?;
            &resampled
        };
        let extend = self.model != Model::Dereverb;
        let passes = if self.model == Model::Large && self.quality != Quality::Medium {
            3
        } else {
            1
        };
        let (padding, starts) = windows(mix.len(), extend, self.quality);
        let mut estimates = self.gpu.estimates(mix.len(), &self.stems)?;
        let mut scratch = Vec::new();
        report(Progress::Chunk {
            done: 0,
            total: starts.len(),
        })?;
        for (i, &start) in starts.iter().enumerate() {
            let window = Window::new(start, starts.get(i + 1).copied(), mix.len(), padding);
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
                scratch.extend((right..end).map(|t| mix[2 * mix.len() - 2 - (t - padding)]));
                if extend && valid > WINDOW / 2 {
                    for j in valid..WINDOW {
                        scratch.push(scratch[2 * valid - 2 - j]);
                    }
                } else {
                    scratch.resize(WINDOW, [0.; 2]);
                }
                &scratch
            };
            self.gpu
                .run(chunk, window, passes, &mut estimates, report)?;
            report(Progress::Chunk {
                done: i + 1,
                total: starts.len(),
            })?;
        }
        let mut total: Output = estimates.into_iter().map(|e| (e.stem, e.pcm)).collect();
        for (_, track) in &mut total {
            if sample_rate as usize != RATE {
                *track = self.gpu.resample(track, RATE, sample_rate as usize)?;
                track.resize(input.len(), [0.; 2]);
            }
            ensure!(finite(track), "Non-finite model output");
        }
        if let Some(s) = self.model.residual().filter(|s| self.stems.contains(s)) {
            // Sum complete tracks in the original order before subtraction.
            let mut track = total[0].1.clone();
            for (_, stem) in &total[1..] {
                for (p, &x) in track.as_flattened_mut().iter_mut().zip(stem.as_flattened()) {
                    *p += x;
                }
            }
            for (p, &x) in track
                .as_flattened_mut()
                .iter_mut()
                .zip(input.as_flattened())
            {
                *p = x - *p;
            }
            total.push((s, track));
        }
        self.stems
            .iter()
            .map(|s| {
                let index = total
                    .iter()
                    .position(|(name, _)| name == s)
                    .context("Missing stem")?;
                Ok(total.swap_remove(index))
            })
            .collect()
    }

    pub fn process_file(&mut self, path: &Path, dir: &Path, report: &mut Report<'_>) -> Result<()> {
        check_output(dir, &self.stems)?;
        let (pcm, rate) =
            audio::decode(path).with_context(|| format!("Reading {}", path.display()))?;
        let tracks = self.separate(&pcm, rate, report)?;
        std::fs::create_dir_all(dir)?;
        for (stem, track) in tracks {
            let out = dir.join(format!("{}.wav", stem.name()));
            audio::save(&out, &track, rate)?;
            report(Progress::Saved(out))?;
        }
        Ok(())
    }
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

fn windows(n: usize, extend: bool, quality: Quality) -> (usize, Vec<usize>) {
    let hop = WINDOW / if quality == Quality::Highest { 4 } else { 2 };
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
            src: left - start..right - start,
            dst: left - pad..done - pad,
            first: start == 0,
            last: end == length,
        }
    }
}

fn finite(pcm: &[Frame]) -> bool {
    // A non-short-circuit reduction lets LLVM check several samples per instruction.
    pcm.as_flattened()
        .iter()
        .fold(true, |ok, x| ok & x.is_finite())
}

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
    let mut net = Separator::new(options, report)?;
    for (path, dir) in inputs.iter().zip(dirs) {
        report(Progress::File(path.clone()))?;
        net.process_file(path, &dir, report)?;
    }
    Ok(())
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
    fn last_window_and_reflection_boundary() {
        let half = WINDOW / 2;
        assert_eq!(windows(WINDOW, true, Quality::Medium), (0, vec![0, half]));
        assert_eq!(
            windows(WINDOW + 1, true, Quality::High),
            (half, vec![0, half, WINDOW, WINDOW + half])
        );
        assert_eq!(
            windows(WINDOW + 1, false, Quality::Highest),
            (0, vec![0, 1])
        );
        assert_eq!(windows(1, false, Quality::Medium), (0, vec![0]));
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
            for q in [Quality::Medium, Quality::Highest] {
                for extend in [true, false] {
                    let (p, starts) = windows(n, extend, q);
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
                            if (w.first || t > 0) && (w.last || t + 1 < w.valid) {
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
        let path = dir.path().join("тест.wav");
        let samples = [[1.25, -2.0], [-0.001, 0.]];
        audio::save(&path, &samples, 48000)?;
        assert!(audio::save(&path, &[[0.; 2]], 44100).is_err());
        let (pcm, rate) = audio::decode(&path)?;
        assert_eq!(pcm, samples);
        assert_eq!(rate, 48000);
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
