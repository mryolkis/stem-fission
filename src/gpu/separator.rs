use super::audio::DeviceFir;
use super::*;
use std::ops::Range;

// The inverse FFT at t covers [441*t - 1024, 441*t + 1023].
// Each 3x3 decoder convolution needs one more neighbouring frame.
fn decoder_frames(samples: &Range<usize>) -> Range<usize> {
    let first = samples.start.saturating_sub(1023).div_ceil(441);
    let end = (samples.end + 1024).div_ceil(441);
    first.saturating_sub(2)..(end + 2).min(FRAMES)
}

// A mask cannot create energy where both spectra are exactly zero.
// Include both signs of zero, but never discard a subnormal. The STFT
// reflects at the boundaries, so allow one extra sample at either end
// for its asymmetric [-1024, 1023] window.
fn signal_frames(pcm: &[Frame]) -> Option<Range<usize>> {
    let samples = pcm.as_flattened();
    let nonzero = |v: &f32| v.to_bits() << 1 != 0;
    let first = samples.iter().position(nonzero)? / 2;
    let last = samples.iter().rposition(nonzero)? / 2;
    Some(decoder_frames(&(first.saturating_sub(1)..last + 2)))
}

fn refined_frames(signal: &Range<usize>, step: usize) -> Range<usize> {
    // Each synthesis and analysis pair can reach four more hops.
    // Two length-2048 windows overlap at 4*441 but never at 5*441.
    let spread = 4 * step.min(FRAMES);
    signal.start.saturating_sub(spread)..(signal.end + spread).min(FRAMES)
}

// Spectral attention has no time mixing. Reuse its enclosing convolutions
// only where all five STFT windows lie inside both chunks.
// In particular Dereverb can have a final hop off the 441-sample grid.
fn shared_frames(window: &Window) -> Range<usize> {
    let Some(hop) = window.hop.filter(|h| h.is_multiple_of(441)) else {
        return 0..0;
    };
    let first = hop / 441 + 5; // ceil(1024 / 441) + two convolution neighbours
    let end = (window.valid.saturating_sub(1024) / 441).saturating_sub(1);
    if end > first + 2 { first..end } else { 0..0 }
}

#[test]
fn decoder_keeps_both_edges_of_each_transform() {
    for frame in 0..FRAMES {
        let center = 441 * frame;
        for sample in [center.saturating_sub(1024), (center + 1023).min(WINDOW - 1)] {
            let range = decoder_frames(&(sample..sample + 1));
            assert!(range.contains(&frame.saturating_sub(2)));
            assert!(range.contains(&(frame + 2).min(FRAMES - 1)));
        }
    }
}

#[test]
fn spectral_reuse_needs_aligned_complete_windows() {
    let hop = WINDOW / 2;
    let window = |n, shift| Window::new(0, Some(shift), n, 0);
    // Five frames on each boundary need padding or a neighbouring convolution.
    assert_eq!(shared_frames(&window(WINDOW, hop)), 405..796);
    assert_eq!(shared_frames(&window(WINDOW, hop - 1)), 0..0);
    let first = hop + 9 * 441 + 1024;
    assert_eq!(shared_frames(&window(first - 1, hop)), 0..0);
    assert_eq!(shared_frames(&window(first, hop)), 405..408);
}

#[test]
fn signal_extent_includes_fft_reflections_and_refinement() {
    let mut x = vec![[0., -0.]; WINDOW];
    assert_eq!(signal_frames(&x), None);
    x[WINDOW / 2][1] = f32::from_bits(1);
    let active = signal_frames(&x).unwrap();
    assert_eq!(active, 396..405);
    assert_eq!(refined_frames(&active, 2), 388..413);
    x[1024][0] = 1.;
    x[WINDOW - 1025][1] = -1.;
    assert_eq!(signal_frames(&x), Some(0..FRAMES));
}

pub(crate) struct Encoded {
    mix: Pcm,
    features: Tensor,
    signal: Range<usize>,
}

// State belongs to one recording, including when a job is cancelled.
pub(crate) struct Estimates {
    pub tracks: crate::Output,
    channels: Vec<Channel>,
    filter: Option<DeviceFir>,
    spectra: Vec<Option<Tensor>>,
}

struct Channel {
    index: usize,
    pending: Pcm,
    history: Option<(Pcm, usize)>,
}

impl Gpu {
    pub fn estimates(
        &self,
        frames: usize,
        stems: &[Stem],
        filter: Option<DeviceFir>,
    ) -> Result<Estimates> {
        // Small produces all stems in one network. The other models may
        // need unselected stems to compute the residual after resampling.
        let mut tracks = Vec::new();
        let mut channels = Vec::new();
        for (channel, stem) in self
            .separators
            .iter()
            .flat_map(|(_, s)| s.iter().copied().enumerate())
            .filter(|(_, stem)| self.model != Model::Small || stems.contains(stem))
        {
            tracks.push((stem, vec![[0.; 2]; frames]));
            channels.push(Channel {
                index: channel,
                pending: self.stream.alloc_zeros(3 * WINDOW)?,
                history: None,
            });
        }
        Ok(Estimates {
            tracks,
            channels,
            filter,
            spectra: self.separators.iter().map(|_| None).collect(),
        })
    }

    // PyTorch reduces contiguous vectors of four with up to 256 lanes
    // per row, adding a second row and then more blocks for long signals.
    // The global reduction has at most 44 partial sums per channel.
    fn loudest(&self, mix: &Pcm, valid: usize) -> Result<i32> {
        let lanes = if valid < 128 { valid } else { valid / 4 }.min(256);
        let width = 1usize << lanes.ilog2();
        let threads = if valid.div_ceil(width) >= 32 {
            2 * width
        } else {
            width
        };
        let work = valid.div_ceil(threads);
        let blocks = if work >= 256 { work.div_ceil(16) } else { 1 };
        let mut partial = unsafe { self.stream.alloc::<f32>(2 * blocks)? };
        launch!(self, "channel_power", 2 * blocks, threads; mix, &mut partial, &(valid as i32));
        let mut sums = [0f32; 128];
        self.stream.memcpy_dtoh(&partial, &mut sums[..2 * blocks])?;
        for stride in [64, 32, 16, 8, 4, 2] {
            for i in 0..stride {
                sums[i] += sums[i + stride];
            }
        }
        Ok(i32::from(sums[1] > sums[0]))
    }

    // Queue the encoder first so the caller can do useful host work
    // before submitting the separator on this same private stream.
    pub fn begin(&self, chunk: &[Frame], valid: usize) -> Result<Option<Encoded>> {
        // Include reflected padding, but avoid scanning a known zero tail.
        let n = if self.model != Model::Dereverb && valid > WINDOW / 2 {
            WINDOW
        } else {
            valid
        };
        let Some(signal) = signal_frames(&chunk[..n]) else {
            return Ok(None);
        };
        let mix = self.stream.clone_htod(chunk.as_flattened())?;
        let channel = if self.model == Model::Dereverb {
            self.loudest(&mix, valid)?
        } else {
            -1
        };
        let features = self.encode(&mix, valid, channel)?;
        Ok(Some(Encoded {
            mix,
            features,
            signal,
        }))
    }

    pub fn run(
        &self,
        encoded: Option<Encoded>,
        window: Window,
        inference: crate::Inference,
        result: &mut Estimates,
        dest: usize,
        report: &mut Report<'_>,
    ) -> Result<usize> {
        let passes = inference.passes;
        let crop = decoder_frames(&window.src);
        let mut ready = window.dst.clone();
        let mut offset = 0;
        for ((w, names), cache) in self.separators.iter().zip(&mut result.spectra) {
            let mut pass = |step: usize| {
                report(Progress::Pass {
                    stem: names[0],
                    step: step + 1,
                    passes,
                })
            };
            let mut out = if let Some(Encoded {
                mix,
                features,
                signal,
            }) = &encoded
            {
                let last = refined_frames(signal, passes - 1);
                let mut output_frames = last.start.max(crop.start)..last.end.min(crop.end);
                if output_frames.is_empty() {
                    output_frames = crop.clone();
                }
                let residuals = self.adapters(w, features)?;
                if self.model == Model::Large {
                    let mut src = unsafe { self.stream.alloc::<f32>(4 * WINDOW)? };
                    launch!(self, "refine", WINDOW.div_ceil(256), 256; mix, &mut src, &1i32);
                    // PyTorch reuses the last learned pass embedding for
                    // every subsequent refinement of the same estimate.
                    let embeddings = w["pass_embedding"].len() / self.dimensions().1;
                    ensure!(embeddings > 0, "Missing pass embedding");
                    for step in 0..passes {
                        pass(step)?;
                        let (spec, input) = self.stft(&src)?;
                        drop(src);
                        // Retain every potentially nonzero mask plus both
                        // convolution neighbours for intermediate estimates.
                        let active = refined_frames(signal, step);
                        let count = active.end;
                        let frames = if step + 1 == passes {
                            output_frames.clone()
                        } else {
                            active
                        };
                        let reuse = (step == 0).then_some((&window, &mut *cache));
                        let embedding = step.min(embeddings - 1) as i32;
                        let bands =
                            self.band_tokens(w, input, count, reuse, &residuals[0], embedding)?;
                        let decoded = self.transform(w, bands, &residuals, &frames)?;
                        src = self.istft(w, &spec, decoded, frames.start)?;
                        launch!(self, "refine", WINDOW.div_ceil(256), 256; mix, &mut src, &0i32);
                    }
                    src
                } else {
                    let (spec, input) = self.stft(mix)?;
                    let bands = self.band_tokens(
                        w,
                        input,
                        signal.end,
                        Some((&window, cache)),
                        &residuals[0],
                        -1,
                    )?;
                    let decoded = self.transform(w, bands, &residuals, &output_frames)?;
                    self.istft(w, &spec, decoded, output_frames.start)?
                }
            } else {
                // Earlier windows can still contribute to these samples.
                // Keep the overlap weights and callback sequence intact.
                *cache = None;
                if self.model == Model::Large {
                    for step in 0..passes {
                        pass(step)?;
                    }
                }
                self.stream.alloc_zeros(2 * WINDOW * names.len())?
            };
            let count = if self.model == Model::Small {
                result.tracks.len()
            } else {
                names.len()
            };
            let tracks = &mut result.channels[offset..offset + count];
            let emitted = window.dst.len();
            for channel in &mut *tracks {
                let base = 2 * (channel.index * WINDOW + window.src.start);
                let mut samples = out.slice_mut(base..base + 2 * window.src.len());
                launch!(self, "overlap", window.src.len().div_ceil(256), 256;
                    &mut samples, &mut channel.pending, &(window.src.start as i32),
                    &(window.src.len() as i32), &((window.dst.start % WINDOW) as i32),
                    &(emitted as i32), &i32::from(window.first), &i32::from(window.last),
                    &(inference.fade() as i32));
            }
            // Download only the finalized prefix. With a streaming FIR,
            // dest skips the filter margin kept from the preceding window.
            if emitted != 0 {
                for (channel, (_, pcm)) in tracks.iter_mut().zip(&mut result.tracks[offset..]) {
                    let base = 2 * (channel.index * WINDOW + window.src.start);
                    let samples = out.slice(base..base + 2 * emitted);
                    if let Some(fir) = &result.filter {
                        ready = fir.download(self, &mut channel.history, &samples, &window, pcm)?;
                    } else {
                        self.stream
                            .memcpy_dtoh(&samples, pcm[dest..dest + emitted].as_flattened_mut())?;
                    }
                }
            }
            offset += count;
        }
        if ready.is_empty() {
            // Some windows have no blocking download. Wait once for all
            // stems before reporting completion. Querying the event keeps
            // the stream's allocation pool warm for the next window.
            use cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING;
            let done = self.stream.record_event(Some(CU_EVENT_DISABLE_TIMING))?;
            while !done.try_is_complete()? {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        }
        Ok(ready.end)
    }

    fn strides(&self) -> [usize; 9] {
        if self.model == Model::Small {
            [1, 1, 2, 4, 8, 8, 4, 2, 1]
        } else {
            [1; 9]
        }
    }

    fn adapters(&self, w: &Weights, features: &Tensor) -> Result<Vec<Tensor>> {
        let layers = w["adapters.0.layer_weight"].len() / 1024;
        let frames = features.len() / layers / 1024;
        let mut residuals = Vec::new();
        for (index, stride) in self.strides().into_iter().enumerate() {
            let p = format!("adapters.{index}");
            let n = frames.div_ceil(stride);
            let mut input = self.tensor(n * 1024)?;
            launch!(self, "adapter", n * 4, 256;
                features, &w[&format!("{p}.layer_weight")], &w[&format!("{p}.layer_bias")],
                &mut input, &(layers as i32), &(stride as i32));
            let x = self.linear(w, &format!("{p}.proj_in"), &input, 1024)?;
            let x = self.linear(w, &format!("{p}.proj_out"), &x, x.len() / n)?;
            let weight = &w[&format!("{p}.conv.weight")];
            let bias = &w[&format!("{p}.conv.bias")];
            let d = bias.len();
            ensure!(weight.len() == 3 * d && x.len() == n * d);
            let mut r = self.tensor(x.len())?;
            launch!(self, "adapter_conv", (x.len() / 2).div_ceil(256), 256;
                &x, weight, bias, &mut r, &(n as i32), &((d / 2) as i32));
            residuals.push(r);
        }
        Ok(residuals)
    }

    // One block completes all channels of each token, rounds the projection
    // and residual separately, then computes RMSNorm without a temporary.
    fn project_norm(
        &self,
        w: &Weights,
        p: &str,
        scale: &Tensor,
        input: &mut CudaViewMut<'_, B>,
        x: &mut CudaViewMut<'_, B>,
    ) -> Result<()> {
        let d = scale.len();
        let rows = x.len() / d;
        let bias = w.get(&format!("{p}.bias"));
        let name = match (d, bias.is_some()) {
            (512, false) => "att_out512",
            (384, false) => "att_out384",
            (384, true) => "conv_out384",
            _ => anyhow::bail!("Unexpected output projection {p}"),
        };
        ensure!(rows.is_multiple_of(64) && input.len() == rows * d && x.len() == input.len());
        let (tile, threads) = if d == 384 { (32, 384) } else { (64, 1024) };
        launch!(self, name, rows / tile, threads, output_smem(d);
            input, &w[&format!("{p}.weight")], bias.unwrap_or(scale), x, scale);
        Ok(())
    }

    // Tile the two feed-forward projections together. The GELU buffer
    // stays near the 4070's L2 capacity and the second projection reuses
    // the input allocation. On the two shortest Small axes this takes
    // at most two tiles, keeping the original cuBLASLt reduction plan.
    fn finish_axis(
        &self,
        w: &Weights,
        p: &str,
        (x, norm): (&mut Tensor, &mut Tensor),
        active: Range<usize>,
        next: Option<&Tensor>,
        condition: Option<&Tensor>,
    ) -> Result<()> {
        let scale = &w[&format!("{p}.norm.weight")];
        let d = scale.len();
        ensure!(matches!(d, 384 | 512) && x.len() == norm.len());
        let valid = condition.map_or(0, |r| r.len() / d);
        let rows = x.len() / d;
        let tile = if d == 512 {
            8832
        } else if rows <= 25728 {
            14720
        } else {
            11776
        };
        let mut hidden = self.tensor(tile.min(active.len()) * 4 * d)?;
        let ff = if d == 512 { "ff512" } else { "ff384" };
        let a = &w[&format!("{p}.feed_forward.1.weight")];
        let ab = &w[&format!("{p}.feed_forward.1.bias")];
        let b = &w[&format!("{p}.feed_forward.3.weight")];
        let bb = &w[&format!("{p}.feed_forward.3.bias")];
        for start in active.clone().step_by(tile) {
            let count = tile.min(active.end - start);
            let range = start * d..(start + count) * d;
            let source = norm.slice(range.clone());
            launch!(self, ff, count.div_ceil(128) * (d / 16), 128;
                &source, a, ab, &mut hidden, &(count as i32), &self.gelu);
            let mut delta = norm.slice_mut(range.clone());
            self.blas.project(
                &hidden.slice(..count * 4 * d),
                b,
                Some(bb),
                [rows, 4 * d],
                &mut delta,
            )?;
            let mut residual = x.slice_mut(range);
            launch!(self, "finish_axis", count / 4, 128;
                &mut residual, &mut delta, scale, condition.unwrap_or(scale), next.unwrap_or(scale),
                &(d as i32), &i32::from(next.is_some()), &(valid as i32), &(start as i32));
        }
        Ok(())
    }

    fn spectral(
        &self,
        w: &Weights,
        p: &str,
        norm: Tensor,
        keys: usize,
        queries: usize,
    ) -> Result<Tensor> {
        let q = &w[&format!("{p}.queries")];
        let d = q.len() / queries;
        ensure!(matches!(d, 128 | 192) && norm.len().is_multiple_of(keys * d));
        let frames = norm.len() / (keys * d);
        let heads = if d == 128 { 4 } else { 8 };
        // Frames attend only to their own frequencies. Group adjacent
        // frames so K/V and the two projections fit in L2. Select the K/V
        // reduction on the original shape, also for the final partial group.
        let kvw = &w[&format!("{p}.key_value.weight")];
        let kvb = w.get(&format!("{p}.key_value.bias"));
        let bias = &w[&format!("{p}.bias")];
        let ff_in = format!("{p}.feed_forward_in");
        let (name, project, add) = if d == 128 {
            ("spectral32", "spectral_norm128", "spectral_out128")
        } else {
            ("spectral24", "spectral_norm192", "spectral_out192")
        };
        let mut x = self.tensor(frames * queries * d)?;
        let tile = 32;
        for start in (0..frames).step_by(tile) {
            let count = tile.min(frames - start);
            let input = norm.slice(start * keys * d..(start + count) * keys * d);
            let mut kv = self.tensor(2 * input.len())?;
            self.blas
                .project(&input, kvw, kvb, [FRAMES * keys, d], &mut kv)?;
            let rows = count * queries;
            let mut att = self.tensor(rows * d)?;
            launch!(self, name, count * heads * queries.div_ceil(128), 256;
                q, &kv, bias, q, q, &mut att, &(queries as i32), &(keys as i32), &(heads as i32),
                &0i32, &0i32);
            drop(kv);
            let mut out = x.slice_mut(start * queries * d..(start + count) * queries * d);
            launch!(self, project, rows.div_ceil(64), 2 * d, output_smem(d);
                &mut att, &w[&format!("{p}.out.weight")], &mut out,
                &w[&format!("{p}.feed_forward_norm.weight")], &(rows as i32));
            let ff = self.activated(w, &ff_in, att.as_view(), d)?;
            launch!(self, add, rows.div_ceil(128) * (d / 64), 128;
                &ff, &w[&format!("{p}.feed_forward_out.weight")],
                &w[&format!("{p}.feed_forward_out.bias")], &mut out, &(rows as i32));
        }
        Ok(x)
    }

    fn axis(
        &self,
        w: &Weights,
        p: &str,
        (x, norm): (&mut Tensor, &mut Tensor),
        active: Range<usize>,
        stride: usize,
    ) -> Result<()> {
        let a = format!("{p}.attention");
        let d = w[&format!("{a}.norm.weight")].len();
        let heads = d / 64;
        let rows = x.len() / d;
        let n = rows
            .checked_div(stride)
            .unwrap_or_else(|| self.dimensions().0);
        let conv = stride != 0 && self.model == Model::Small;
        let ff_scale = &w[&format!("{p}.feed_forward.0.weight")];
        {
            // QKV is local to a group of independent sequences. Reuse
            // the normalized input for the attention result once each
            // group has been projected on this stream.
            let (project, tile) = match (d, stride) {
                (384, 128) => ("time_qkv384", 64),
                (512, 256) => ("time_qkv512", 64),
                (384, 0) => ("qkv384", 64),
                (512, 0) => ("qkv512", 128),
                _ => anyhow::bail!("Unexpected attention shape"),
            };
            // Time attention needs every key and value, even for a
            // cropped query interval. Band sequences are independent.
            let (batches, queries) = if stride == 0 {
                (active.start / n..active.end / n, 0..n)
            } else {
                ensure!(rows == n * stride);
                (0..stride, active.start / stride..active.end / stride)
            };
            let mut gate = self.tensor(rows * heads)?;
            let mut packed = self.tensor(tile.min(batches.len()) * n * 3 * d)?;
            let qkv = &w[&format!("{a}.qkv.weight")];
            let gw = &w[&format!("{a}.gate.weight")];
            let gb = &w[&format!("{a}.gate.bias")];
            let bias = w.get(&format!("{a}.bias"));
            let gain = w.get(&format!("{a}.value_gain"));
            let name = if bias.is_some() {
                "axis_bias64"
            } else {
                "axis64"
            };
            for start in batches.clone().step_by(tile) {
                let count = tile.min(batches.end - start);
                let len = count * n;
                let first = if stride == 0 { start * n } else { start };
                launch!(self, project, len.div_ceil(128) * (heads * 3 + 1), 128;
                    &norm.slice(first * d..), qkv, &self.axis_rotary, &mut packed, &(n as i32), &(len as i32),
                    gw, gb, &mut gate.slice_mut(first * heads..),
                    &((queries.start * 64) as i32), &((queries.end * 64) as i32));
                let dest = first + queries.start * stride;
                launch!(self, name, count * heads * queries.len().div_ceil(64), 128;
                    &packed.slice(queries.start * 64..), &packed, bias.unwrap_or(&gate),
                    &gate.slice(dest * heads..), gain.unwrap_or(&gate), &mut norm.slice_mut(dest * d..),
                    &(queries.len() as i32), &(n as i32), &(heads as i32), &(stride as i32),
                    &i32::from(gain.is_some()));
            }
        }
        let scale = if conv {
            &w[&format!("{p}.conv.norm_in.weight")]
        } else {
            ff_scale
        };
        let mut norm = norm.slice_mut(active.start * d..active.end * d);
        let mut x = x.slice_mut(active.start * d..active.end * d);
        self.project_norm(w, &format!("{a}.out"), scale, &mut norm, &mut x)?;
        if conv {
            let c = format!("{p}.conv");
            let input = self.activated(w, &format!("{c}.proj_in"), norm.as_view(), d)?;
            let weight = &w[&format!("{c}.conv.weight")];
            ensure!(d == 384 && stride == 128 && weight.len() == 9 * d);
            let frames = active.len() / stride;
            launch!(self, "conv_rms", frames.div_ceil(3) * stride, 96;
                &input, weight, &w[&format!("{c}.conv.bias")], &w[&format!("{c}.norm_out.weight")],
                &mut norm, &(frames as i32));
            drop(input);
            self.project_norm(w, &format!("{c}.proj_out"), ff_scale, &mut norm, &mut x)?;
        }
        Ok(())
    }

    fn dimensions(&self) -> (usize, usize, usize) {
        if self.model == Model::Small {
            (128, 384, 128)
        } else {
            (256, 512, 192)
        }
    }

    fn band_tokens(
        &self,
        w: &Weights,
        input: Tensor,
        count: usize,
        reuse: Option<(&Window, &mut Option<Tensor>)>,
        r: &Tensor,
        pass: i32,
    ) -> Result<(Tensor, Tensor)> {
        let (bands, d, spec) = self.dimensions();
        let kernel = match self.model {
            Model::Small => "spectrum_small",
            Model::Large => "spectrum_large",
            Model::Dereverb => "spectrum_dereverb",
        };
        let width = bands * d;
        let previous = reuse.as_ref().and_then(|(_, cache)| cache.as_ref());
        let shared = previous.map_or(0, |x| x.len() / width);
        // conv_out needs one extra frame on each side of a cached span.
        // Keep the constant interior and final edge of any zero tail.
        let skip = shared.saturating_sub(2);
        // Even when the cache extends into a silent tail, keep its right
        // convolution guard and the two representatives of the zero tail.
        let input_frames = (count.max(shared + 5) + 2).min(FRAMES) - skip;
        let mut x = self.tensor(input_frames * FREQ * spec)?;
        launch!(self, kernel, input_frames * FREQ.div_ceil(80), 256;
            &input, &w["encoder.conv_in.weight"], &w["encoder.conv_in.bias"],
            &w["encoder.norm_in.weight"], &w["encoder.attention.norm.weight"], &mut x, &(skip as i32));
        drop(input);
        let tokens = self.spectral(w, "encoder.attention", x, FREQ, bands)?;
        let conv = if d == 384 { "bands384" } else { "bands512" };
        let rows = input_frames * bands;
        let mut compact = self.tensor(rows * d)?;
        launch!(self, conv, rows / 64 * (d / 128), 128;
            &tokens, &w["encoder.conv_out.weight"], &mut compact, &(rows as i32));
        drop(tokens);
        let keep = reuse
            .as_ref()
            .map_or(0..0, |(window, _)| shared_frames(window));
        let mut save = self.tensor(keep.len() * width)?;
        // A full grid needs no expansion. Each block consumes its own
        // convolution result before writing the residual back in place.
        let (input, mut x) = if input_frames == FRAMES {
            (None, compact)
        } else {
            (Some(compact), self.tensor(FRAMES * width)?)
        };
        let mut norm = self.tensor(x.len())?;
        launch!(self, "start_axis", FRAMES * bands, d / 4;
            input.as_ref().unwrap_or(r), previous.unwrap_or(r), &mut save, &mut x, &mut norm,
            &w["encoder.conv_out.bias"], &w["encoder.norm_out.weight"],
            r, w.get("pass_embedding").unwrap_or(r), &w["layers.0.time.attention.norm.weight"],
            &(d as i32), &(bands as i32), &((r.len() / d) as i32), &pass,
            &(shared as i32), &(input_frames as i32), &(keep.start as i32), &(keep.end as i32));
        if let Some((_, cache)) = reuse {
            *cache = (!keep.is_empty()).then_some(save);
        }
        Ok((x, norm))
    }

    fn transform(
        &self,
        w: &Weights,
        (mut x, mut norm): (Tensor, Tensor),
        residuals: &[Tensor],
        frames: &Range<usize>,
    ) -> Result<Tensor> {
        let (bands, d, spec) = self.dimensions();
        let mut skips = Vec::new();
        let strides = self.strides();
        for i in 0..8 {
            let time = format!("layers.{i}.time");
            let band = format!("layers.{i}.band");
            if strides[i + 1] > strides[i] {
                let p = format!("downsample.{}", skips.len());
                let frames = x.len() / bands / d;
                let rows = frames.div_ceil(2) * bands;
                norm = self.tensor(rows * d)?;
                launch!(self, "downsample", frames.div_ceil(6) * bands, 96;
                    &x, &w[&format!("{p}.conv.weight")], &w[&format!("{p}.conv.bias")],
                    &mut norm, &(frames as i32));
                skips.push(x);
                x = self.tensor(rows * d)?;
                launch!(self, "down_norm", rows / 32, 384, output_smem(d);
                    &mut norm, &w[&format!("{p}.proj.weight")], &w[&format!("{p}.proj.bias")],
                    &mut x, &w[&format!("{p}.norm.weight")], &w[&format!("{time}.attention.norm.weight")]);
            } else if strides[i + 1] < strides[i] {
                norm = skips.pop().unwrap();
                let p = format!("upsample.{}.proj", skips.len());
                let mut up = self.tensor(norm.len())?;
                debug_assert_eq!(up.len(), 2 * x.len() - bands * d);
                launch!(self, "upsample", up.len() / d / 32, 384, output_smem(d);
                    &mut norm, &w[&format!("{p}.weight")], &w[&format!("{p}.bias")],
                    &mut up, &w[&format!("{time}.attention.norm.weight")], &x);
                x = up;
            }
            let n = x.len() / bands / d;
            // Only the last layer has no subsequent global time attention.
            // Small's nine-tap time convolution consumes four extra frames
            // on either side, which we can discard before feed-forward.
            let active = if i == 7 {
                frames.start * bands..frames.end * bands
            } else {
                0..n * bands
            };
            let time_rows = if i == 7 && self.model == Model::Small {
                frames.start.saturating_sub(4) * bands..(frames.end + 4).min(n) * bands
            } else {
                active.clone()
            };
            self.axis(w, &time, (&mut x, &mut norm), time_rows, bands)?;
            self.finish_axis(
                w,
                &time,
                (&mut x, &mut norm),
                active.clone(),
                Some(&w[&format!("{band}.attention.norm.weight")]),
                None,
            )?;
            self.axis(w, &band, (&mut x, &mut norm), active.clone(), 0)?;
            let next = (i < 7 && strides[i + 2] == strides[i + 1])
                .then(|| &w[&format!("layers.{}.time.attention.norm.weight", i + 1)]);
            self.finish_axis(
                w,
                &band,
                (&mut x, &mut norm),
                active,
                next,
                Some(&residuals[i + 1]),
            )?;
        }
        drop(norm);
        let kernel = if spec == 128 {
            "decoder128"
        } else {
            "decoder192"
        };
        let mut decoded = self.tensor(frames.len() * bands * spec)?;
        // The decoder reuses the two padded frequency strips for its output tile.
        let smem = output_smem(spec).max(2 * 66 * 64 * size_of::<B>() as u32);
        launch!(self, kernel, frames.len() * bands / 64, 2 * spec, smem;
            &x.slice(frames.start * bands * d..), &w["decoder.conv_in.weight"],
            &w["decoder.conv_in.bias"], &w["decoder.attention.norm.weight"],
            &mut decoded, &(frames.len() as i32));
        drop(x);
        self.spectral(w, "decoder.attention", decoded, bands, FREQ)
    }
}
