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
        let rate = sample_rate as usize;
        let native = rate == RATE;
        let (mut converted, input_fir) = if native {
            (Vec::new(), None)
        } else {
            self.gpu.prepare_input(input, rate)?
        };
        let frames = if native { input.len() } else { converted.len() };
        let extend = self.model != Model::Dereverb;
        let passes = if self.model == Model::Large && self.quality != Quality::Medium {
            3
        } else {
            1
        };
        let (padding, starts) = windows(frames, extend, self.quality);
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
            read = self
                .gpu
                .run(encoded, window, passes, &mut estimates, dest, report)?;
            report(Progress::Chunk {
                done: i + 1,
                total: starts.len(),
            })?;
        }
        emit(&mut estimates.tracks, read, true)?;
        Ok(())
    }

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
