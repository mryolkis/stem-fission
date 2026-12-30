use super::*;
use crate::View;

// On shorter recordings the first and last FIR spans dominate. There
// are too few intervening windows to hide their cost behind the encoder.
const CPU_STREAM_FRAMES: usize = 4 * WINDOW;

fn cpu_fir_available() -> bool {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        // The FMA must round to nearest and preserve subnormals, including
        // when a C caller has changed its floating-point environment.
        #[allow(deprecated)]
        let control = unsafe { std::arch::x86_64::_mm_getcsr() };
        control & 0xe040 == 0
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && std::thread::available_parallelism().is_ok_and(|n| n.get() >= 4)
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    false
}

// Start each span on a complete polyphase period, with the left
// filter margin already included in input. Vectorize over eight output
// phases and four periods, never across the reduction over taps.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe fn fir_tail(
    input: &[Frame],
    out: &mut [Frame],
    weights: &[[f32; 8]],
    src: usize,
    dst: usize,
) {
    let taps = weights.len() / dst.div_ceil(8);
    // Include the complete FIR margin on either side of the span.
    // Starting from +0, each FMA with a signed zero returns +0.
    let used = out.len().div_ceil(dst).saturating_sub(1) * src + taps;
    if input[..used.min(input.len())]
        .as_flattened()
        .iter()
        .all(|v| v.to_bits() << 1 == 0)
    {
        out.fill([0.; 2]);
        return;
    }
    let needed = 3 * src + taps;
    for (block, y) in out.chunks_mut(4 * dst).enumerate() {
        let mut x = &input[block * 4 * src..];
        let mut padded;
        if x.len() < needed {
            padded = x.to_vec();
            padded.resize(needed, [0.; 2]);
            x = &padded;
        }
        let rows: [&[Frame]; 4] = std::array::from_fn(|b| &x[b * src..b * src + taps]);
        for (phase, filter) in weights.chunks_exact(taps).enumerate() {
            let mut sums = [[[0f32; 8]; 2]; 4];
            for (t, coefficients) in filter.iter().enumerate() {
                for (row, sum) in rows.iter().zip(&mut sums) {
                    for (&v, lanes) in row[t].iter().zip(sum) {
                        for (a, &c) in lanes.iter_mut().zip(coefficients) {
                            *a = v.mul_add(c, *a);
                        }
                    }
                }
            }
            for (row, sum) in y.chunks_mut(dst).zip(&sums) {
                let Some(tail) = row.get_mut(phase * 8..) else {
                    break;
                };
                for (lane, sample) in tail.iter_mut().take(8).enumerate() {
                    *sample = [sum[0][lane], sum[1][lane]];
                }
            }
        }
    }
}

// All positions count stereo frames. The CPU and GPU filters both finish
// non-final spans at phase boundaries, retaining the incomplete period.
pub(crate) struct Fir<T = Vec<[f32; 8]>> {
    src: usize,
    dst: usize,
    width: usize,
    count: usize,
    weights: T,
}

impl Fir {
    pub fn prefetch(
        &self,
        input: &[Frame],
        view: View,
        out: &mut [Frame],
        span: std::ops::Range<usize>,
    ) {
        // The first window was computed on CUDA, including its left edge.
        // A custom hop can end mid-period. Finish that period now so the
        // next call starts at phase zero without repeating any samples.
        let boundary = |n: usize| n.next_multiple_of(self.dst).min(out.len());
        let start = boundary(span.start);
        let end = boundary(span.end);
        let out = &mut out[start..end];
        if out.is_empty() {
            return;
        }
        let first = start / self.dst * self.src - self.width;
        let last = end.div_ceil(self.dst) * self.src + self.width;
        let input = view.pcm(&input[first..last.min(input.len())]);
        // A single phase or a very long filter can take most of the
        // encoder interval. Split at complete groups of four periods.
        let block = if self.dst == 1 || self.src > 640 {
            out.len().div_ceil(4).next_multiple_of(4 * self.dst)
        } else {
            out.len()
        };
        crate::check_spans(out.chunks_mut(block), |i, part| {
            let pos = i * block / self.dst * self.src;
            // cpu_fir_available checked the required CPU features.
            unsafe { fir_tail(&input[pos..], part, &self.weights, self.src, self.dst) }
            true
        });
    }

    pub fn capacity(&self) -> usize {
        WINDOW + 2 * self.width + self.src
    }

    pub fn filter(&self, x: &mut [Frame], y: &mut [Frame], last: bool) {
        // cpu_fir_available checked the required CPU features.
        unsafe { fir_tail(x, y, &self.weights, self.src, self.dst) }
        if !last {
            x.copy_within(y.len() / self.dst * self.src.., 0);
        }
    }
}

impl<T> Fir<T> {
    // Prefix of the next download buffer occupied by the previous FIR
    // margin and an incomplete period. At the start it holds left padding.
    pub fn offset(&self, read: usize, written: usize) -> usize {
        self.width + read - written / self.dst * self.src
    }

    pub fn end(&self, read: usize, last: bool) -> usize {
        if last {
            self.count
        } else {
            read.saturating_sub(self.width) / self.src * self.dst
        }
    }
}

#[test]
fn input_filter_keeps_phase_and_tta_at_partial_hops() {
    if !cpu_fir_available() {
        return;
    }
    let fir = Fir {
        src: 3,
        dst: 5,
        width: 1,
        count: 34,
        weights: vec![[1., 0.5, 0.25, 0.125, 0.0625, 0., 0., 0.]; 5],
    };
    let input: Track = (0..20).map(|i| [i as f32, (3 * i + 1) as f32]).collect();
    // As in inference, skip a complete prefix already computed on CUDA.
    // A three-sample hop sometimes needs no new five-phase period.
    for view in [View::Original, View::Swap, View::Invert] {
        let mut full = vec![[0.; 2]; fir.count];
        let mut parts = full.clone();
        fir.prefetch(&view.pcm(&input), View::Original, &mut full, 5..fir.count);
        for start in (5..fir.count).step_by(3) {
            fir.prefetch(&input, view, &mut parts, start..start + 3);
        }
        assert_eq!(
            bytemuck::cast_slice::<_, u32>(&parts),
            bytemuck::cast_slice::<_, u32>(&full)
        );
    }
}

// Keep PyTorch's cuDNN engine for TF32 and small phase counts. Filter
// the overlap result before it leaves the GPU and transfer it only once.
pub(crate) struct DeviceFir {
    filter: Fir<Pcm>,
    periods: usize,
    output_len: usize,
}

impl DeviceFir {
    pub fn capacity(&self) -> usize {
        self.periods * self.filter.dst
    }

    pub(super) fn download(
        &self,
        gpu: &Gpu,
        history: &mut Option<(Pcm, usize)>,
        samples: &CudaView<'_, f32>,
        window: &Window,
        out: &mut [Frame],
    ) -> Result<std::ops::Range<usize>> {
        let fir = &self.filter;
        let last = window.hop.is_none();
        let start = fir.end(window.dst.start, false);
        let end = fir.end(window.dst.end, last).min(self.output_len);
        let written = if last { self.output_len } else { end };
        let offset = fir.offset(window.dst.start, start);
        let pitch = self.periods * fir.src + 2 * fir.width;
        let len = window.dst.len();
        ensure!(offset + len <= pitch && start <= end && written - start <= out.len());
        let mut x = gpu.stream.alloc_zeros::<f32>(2 * pitch)?;
        if let Some((previous, valid)) = history.take() {
            ensure!(offset <= valid);
            // Each planar channel contributes the same left filter margin.
            for base in [0, pitch] {
                let stop = base + valid;
                gpu.stream.memcpy_dtod(
                    &previous.slice(stop - offset..stop),
                    &mut x.slice_mut(base..base + offset),
                )?;
            }
        }
        launch!(gpu, "pad_wave", len.div_ceil(256), 256;
            samples, &mut x, &(len as i32), &(offset as i32), &(pitch as i32), &(-2i32));
        if end > start {
            let conv = gpu.filter_wave(&x, &fir.weights, 2, fir.src, fir.width)?;
            gpu.download_stereo(conv, fir.dst, &mut out[..end - start])?;
        }
        out[end - start..written - start].fill([0.; 2]);
        if !last {
            *history = Some((x, offset + len));
        }
        Ok(start..written)
    }
}

impl Gpu {
    // torchaudio convolves the padded, planar signal with one FIR per
    // resampling phase. A channel of -2 means keep both channels.
    fn resample_conv(
        &self,
        input: impl std::borrow::Borrow<Pcm>,
        valid: usize,
        channel: i32,
        src: usize,
        width: usize,
        taps: &Pcm,
    ) -> Result<Pcm> {
        let pitch = valid + src + 2 * width;
        let channels = if channel == -2 { 2 } else { 1 };
        let mut padded = self.stream.alloc_zeros::<f32>(pitch * channels)?;
        launch!(self, "pad_wave", valid.div_ceil(256), 256;
            input.borrow(), &mut padded, &(valid as i32), &(width as i32), &(pitch as i32), &channel);
        // The stereo upload is no longer needed during convolution.
        drop(input);
        self.filter_wave(&padded, taps, channels, src, width)
    }

    fn filter_wave(
        &self,
        padded: &Pcm,
        taps: &Pcm,
        channels: usize,
        src: usize,
        width: usize,
    ) -> Result<Pcm> {
        self.convolution(
            padded,
            taps,
            [channels, 1, 1, padded.len() / channels],
            [1, src + 2 * width],
            [1, src],
            0,
        )
    }

    fn resample_shape(frames: usize, src: usize, dst: usize) -> Result<[usize; 4]> {
        ensure!(
            src.max(dst) <= 768000 && src.min(dst) >= 1000,
            "Unsupported sample rate: {src} -> {dst}"
        );
        let (mut a, mut b) = (src, dst);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let (src, dst) = (src / a, dst / a);
        let width = (64. * src as f64 / (src.min(dst) as f64 * 0.95)).ceil() as usize;
        let len = dst * (2 * width + src);
        ensure!(
            len <= i32::MAX as usize,
            "Resampling filter exceeds CUDA tensor limits"
        );
        let periods = frames / src + 1;
        ensure!(
            periods * dst <= (i32::MAX as usize) / 2
                && frames + src + 2 * width <= (i32::MAX as usize) / 2,
            "Resampling signal exceeds CUDA tensor limits"
        );
        // torchaudio slices the convolution at a float32-rounded length.
        let count = ((frames * dst) as f64 / src as f64) as f32;
        let n = (count.ceil() as usize).min(periods * dst);
        Ok([src, dst, width, n])
    }

    fn sinc(&self, src: usize, dst: usize, width: usize) -> Result<Pcm> {
        let len = dst * (2 * width + src);
        let mut taps = unsafe { self.stream.alloc::<f32>(len)? };
        launch!(self, "sinc_coeff", len.div_ceil(256), 256;
            &mut taps, &(src as i32), &(dst as i32), &(width as i32), &0i32);
        Ok(taps)
    }

    fn cpu_fir(&self, frames: usize, src: usize, dst: usize, width: usize) -> Result<bool> {
        Ok(cpu_fir_available()
            && self.stream.context().compute_capability()? == (8, 9)
            && self.dnn.fir_engine(frames, src, dst, width) == Some(28))
    }

    fn host_filter(&self, taps: &Pcm, [src, dst, width, count]: [usize; 4]) -> Result<Fir> {
        // Use the very same sinc coefficients on both processors.
        let raw = self.stream.clone_dtoh(taps)?;
        let pitch = src + 2 * width;
        let mut weights = vec![[0f32; 8]; dst.div_ceil(8) * pitch];
        for (p, filter) in raw.chunks_exact(pitch).enumerate() {
            for (t, &v) in filter.iter().enumerate() {
                weights[p / 8 * pitch + t][p % 8] = v;
            }
        }
        Ok(Fir {
            src,
            dst,
            width,
            count,
            weights,
        })
    }

    pub fn output_fir(&self, frames: usize, rate: usize) -> Result<Option<Fir>> {
        if !matches!(rate, 8000 | 12000 | 16000 | 24000 | 48000) || frames < CPU_STREAM_FRAMES {
            return Ok(None);
        }
        let shape @ [src, dst, width, _] = Self::resample_shape(frames, crate::RATE, rate)?;
        if !self.cpu_fir(frames, src, dst, width)? {
            return Ok(None);
        }
        let taps = self.sinc(src, dst, width)?;
        Ok(Some(self.host_filter(&taps, shape)?))
    }

    pub fn device_fir(
        &self,
        frames: usize,
        rate: usize,
        output_len: usize,
        hop: usize,
    ) -> Result<Option<DeviceFir>> {
        // Avoiding a full round trip already pays off at 16 s for
        // high sample rates, even without any CPU resampling.
        if frames < 2 * WINDOW
            || !matches!(
                rate,
                9600 | 11025 | 22050 | 32000 | 37800 | 64000 | 96000 | 176400 | 192000 | 384000
            )
            || self.stream.context().compute_capability()? != (8, 9)
        {
            return Ok(None);
        }
        let [src, dst, width, count] = Self::resample_shape(frames, crate::RATE, rate)?;
        // Allow both filter margins and a partial period on an uneven hop.
        let periods = (hop + 2 * width).div_ceil(src) + 1;
        let engine = self.dnn.fir_engine(frames, src, dst, width);
        if !matches!(engine, Some(28 | 48 | 53))
            || self.dnn.fir_engine((periods - 1) * src, src, dst, width) != engine
        {
            return Ok(None);
        }
        let weights = self.sinc(src, dst, width)?;
        Ok(Some(DeviceFir {
            filter: Fir {
                src,
                dst,
                width,
                count,
                weights,
            },
            periods,
            output_len,
        }))
    }

    pub fn prepare_input(
        &self,
        input: &[Frame],
        rate: usize,
        view: View,
    ) -> Result<(Track, Option<Fir>)> {
        let shape @ [src, dst, width, n] = Self::resample_shape(input.len(), rate, crate::RATE)?;
        let taps = self.sinc(src, dst, width)?;
        let mut data = vec![[0.; 2]; n];
        // Prime a complete window, then let the CPU prepare later hops
        // during the encoder. Check both plans before changing the shape.
        if matches!(
            rate,
            9600 | 12000 | 24000 | 48000 | 88200 | 96000 | 176400 | 192000 | 384000
        ) && n >= CPU_STREAM_FRAMES
        {
            debug_assert!(WINDOW.is_multiple_of(dst));
            let prefix = WINDOW / dst * src + width;
            if self.cpu_fir(input.len(), src, dst, width)?
                && self.dnn.fir_engine(prefix, src, dst, width) == Some(28)
            {
                let fir = self.host_filter(&taps, shape)?;
                let pcm = view.pcm(&input[..prefix]);
                self.gpu_resample(&pcm, taps, &mut data[..WINDOW], shape)?;
                return Ok((data, Some(fir)));
            }
        }
        self.gpu_resample(&view.pcm(input), taps, &mut data, shape)?;
        Ok((data, None))
    }

    fn gpu_resample(
        &self,
        x: &[Frame],
        taps: Pcm,
        out: &mut [Frame],
        [src, dst, width, _]: [usize; 4],
    ) -> Result<()> {
        let valid = x.len();
        let x = self.stream.clone_htod(x.as_flattened())?;
        let conv = self.resample_conv(x, valid, -2, src, width, &taps)?;
        drop(taps);
        self.download_stereo(conv, dst, out)
    }

    fn download_stereo(&self, conv: Pcm, dst: usize, out: &mut [Frame]) -> Result<()> {
        let periods = conv.len() / (2 * dst);
        let n = out.len();
        let mut y: Pcm = unsafe { self.stream.alloc(n * 2)? };
        launch!(self, "stereo", n.div_ceil(256), 256;
            &conv, &mut y, &(dst as i32), &(periods as i32), &(n as i32));
        drop(conv);
        self.stream.memcpy_dtoh(&y, out.as_flattened_mut())?;
        Ok(())
    }

    pub fn resample(&self, input: &[Frame], src: usize, dst: usize) -> Result<Track> {
        let shape @ [src, dst, width, n] = Self::resample_shape(input.len(), src, dst)?;
        let taps = self.sinc(src, dst, width)?;
        let mut out = vec![[0.; 2]; n];
        self.gpu_resample(input, taps, &mut out, shape)?;
        Ok(out)
    }

    pub(super) fn patches(&self, mix: &Pcm, valid: usize, channel: i32) -> Result<Tensor> {
        let count = (((valid * 80) as f64 / 147.) as f32).ceil() as usize;
        let mel_frames = (count / 240).max(4);
        let mono = self.resample_conv(mix, valid, channel, 147, 12, &self.hann)?;
        let mut frames: Pcm = unsafe { self.stream.alloc(800 * 1024)? };
        launch!(self, "mel_windows", 800 * 4, 256;
            &mono, &mut frames, &(count as i32), &((valid / 147 + 1) as i32),
            &(mel_frames as i32));
        let mut spectrum = unsafe { self.stream.alloc::<float2>(800 * 513)? };
        self.mel.exec_r2c(&frames, &mut spectrum)?;
        let mut mag: Pcm = unsafe { self.stream.alloc(mel_frames * 513)? };
        launch!(self, "magnitude", (mel_frames * 513).div_ceil(256), 256;
            &spectrum, &mut mag, &(mel_frames as i32));
        let n = mel_frames * 128;
        let mut energy: Pcm = unsafe { self.stream.alloc(n)? };
        self.blas
            .project(&mag, &self.filters, None, [mel_frames, 513], &mut energy)?;
        let mut mel = self.tensor(n)?;
        launch!(self, "log_mel", n.div_ceil(256), 256; &energy, &mut mel, &(n as i32));
        Ok(mel)
    }

    pub(super) fn stft(&self, sources: &Pcm) -> Result<(CudaSlice<float2>, Tensor)> {
        let inputs = sources.len() / WINDOW;
        let initial = self.model == Model::Large && inputs == 2;
        let channels = if initial { 4 } else { inputs };
        let n = inputs * FRAMES * 2048;
        let mut frames: Pcm = unsafe { self.stream.alloc(channels * FRAMES * 2048)? };
        launch!(self, "analysis", n.div_ceil(256), 256;
            sources, &mut frames, &(n as i32), &i32::from(initial));
        let bins = channels * FRAMES * FREQ;
        let mut spec = unsafe { self.stream.alloc(bins)? };
        self.analysis.exec_r2c(&frames, &mut spec)?;
        let mut packed = self.tensor(bins * 2)?;
        launch!(self, "pack_spectrum", bins.div_ceil(256), 256;
            &spec, &mut packed, &(channels as i32));
        Ok((spec, packed))
    }

    pub(super) fn istft(
        &self,
        w: &Weights,
        spec: &CudaSlice<float2>,
        decoded: Tensor,
        first_frame: usize,
        mix: &Pcm,
        last: bool,
    ) -> Result<Pcm> {
        let (kernel, d, inputs, outputs) = match self.model {
            Model::Small => ("mask_small", 128, 1, 4),
            Model::Large => ("mask_large", 192, 2, 2),
            Model::Dereverb => ("mask_dereverb", 192, 1, 1),
        };
        let bins = outputs * 2 * FRAMES * FREQ;
        let count = decoded.len() / (FREQ * d);
        ensure!(spec.len() == FRAMES * FREQ * 2 * inputs && first_frame + count <= FRAMES);
        // Keep the cuFFT batch and channel pitch unchanged. The omitted
        // transforms cannot contribute to any sample in this window's crop.
        let mut masked = if count == FRAMES {
            unsafe { self.stream.alloc::<float2>(bins)? }
        } else {
            self.stream.alloc_zeros(bins)?
        };
        let offset = first_frame * FREQ;
        launch!(self, kernel, count * FREQ.div_ceil(128), 128;
            &decoded, &w["decoder.conv_out.weight"], &w["decoder.conv_out.bias"],
            &spec.slice(offset..), &mut masked.slice_mut(offset..));
        drop(decoded);
        let mut frames = unsafe { self.stream.alloc::<f32>(outputs * 2 * FRAMES * 2048)? };
        self.synthesis.exec_c2r(&mut masked, &mut frames)?;
        let n = if self.model == Model::Large && last {
            WINDOW
        } else {
            outputs * WINDOW
        };
        let mut out = unsafe { self.stream.alloc(2 * n)? };
        if self.model == Model::Large {
            launch!(self, "refine", WINDOW.div_ceil(256), 256;
                &frames, mix, &mut out, &i32::from(last));
        } else {
            launch!(self, "synthesis", n.div_ceil(256), 256; &frames, &mut out, &(n as i32));
        }
        Ok(out)
    }
}

#[cfg(test)]
#[test]
#[ignore = "torchaudio 2.11.0+cu130 on RTX 4070 with v1-Small weights"]
fn resample_bits() -> Result<()> {
    use sha2::{Digest, Sha256};
    let opt = Options {
        model: Model::Small,
        ..Default::default()
    };
    let gpu = Gpu::new(&opt, opt.model.stems(), &mut |_| Ok(()))?;
    // SHA-256 of torchaudio.functional.resample in interleaved LR order.
    // Includes short FIRs, subnormals and long recordings with different ratios.
    for (src, dst, n, quiet, expected) in [
        (
            44100,
            9600,
            25732,
            true,
            "cf706546adac92c5062de350e8ff8cbe66baacd68f6e222580118cf1187a1c71",
        ),
        (
            48000,
            44100,
            43,
            false,
            "da0caac34f5acca6c43b125dfeb87b18058ba71367be61fd7ce7566ca2afdb24",
        ),
        (
            44100,
            48000,
            1287,
            false,
            "a2e5753dc26d208c0f75a3a57e4aae281888f5570ab7acf48190079a363ad8a7",
        ),
        (
            48000,
            44100,
            8389049,
            false,
            "c2dd4ed671eb963c64ddefc7ae217241b4febc9fa3716ad3f429f14f662ab2cb",
        ),
        (
            44100,
            48000,
            15414513,
            false,
            "f9874f445b3191fab5c74a0fdc412efcb46e8eb7a9a659ba40f4f4caf364e413",
        ),
        (
            11025,
            44100,
            4348264,
            false,
            "5ff698f56c7e24c7827a81cd0ee41def49008dee01011ca0dde3699985344547",
        ),
        (
            24000,
            44100,
            768001,
            true,
            "aa99b2a544f9d7da0fc2618fdc85b58137e9ce84124925d26d20622028634dd7",
        ),
        (
            96000,
            44100,
            4772762,
            false,
            "d038d1833f0829ef37c4a3d6971065fbce1d1c2f7e1219be520fa6c369908e38",
        ),
        (
            192000,
            44100,
            8389049,
            true,
            "3dff91ffdd87ce476d21bc312680de129b31342ba4fc618ca7fd95d0257b623d",
        ),
        (
            44100,
            8000,
            2097151,
            true,
            "f063f45e7a14eac69c6483169cdb4c2748b0789a60d063706cd3daa09b081232",
        ),
        (
            44100,
            12000,
            2097152,
            false,
            "9b3552588ddb6f061eeefc8dd36dfb4ff65a9bd5d1bdef247c8ef9a7279e3588",
        ),
        (
            44100,
            16000,
            4772762,
            false,
            "7bffec2160bf6a26a8cd61abcddcc0323ec88c3d780450358cb74a7ed60afcff",
        ),
        (
            44100,
            24000,
            1536321,
            false,
            "49c9ea4bbeb4b1f7e0fefe00f1bf05a0d228fd7fa76d8b2b1e397a95465f168d",
        ),
        (
            44100,
            48000,
            1536321,
            true,
            "d25e1f3156d1f4184118e665c102f01772e7d89828b45c87267c37e5a8060e95",
        ),
    ] {
        let mut x = vec![[0f32; 2]; n];
        for (i, p) in x.as_flattened_mut().iter_mut().enumerate() {
            *p = (((i * 273357 + 131071) % 65536) as i32 - 32768) as f32 / 65536.;
            if quiet {
                *p *= 2.0f32.powi(-119);
            }
        }
        let y = if dst == crate::RATE {
            let (mut y, fir) = gpu.prepare_input(&x, src, View::Original)?;
            if let Some(fir) = fir {
                let hop = WINDOW / 4 - 1;
                for start in (WINDOW..y.len()).step_by(hop) {
                    fir.prefetch(&x, View::Original, &mut y, start..start + hop);
                }
            }
            y
        } else if let Some(fir) = gpu.output_fir(n, dst)? {
            let mut y = vec![[0.; 2]; fir.count];
            let mut buffer = vec![[0.; 2]; fir.capacity()];
            let (mut read, mut written) = (0, 0);
            // Deliberately cut through periods, including at the right edge.
            for part in x.chunks(WINDOW / 2 - 1) {
                let pos = fir.offset(read, written);
                buffer[pos..pos + part.len()].copy_from_slice(part);
                read += part.len();
                let end = fir.end(read, read == n);
                fir.filter(
                    &mut buffer[..pos + part.len()],
                    &mut y[written..end],
                    read == n,
                );
                written = end;
            }
            y
        } else {
            gpu.resample(&x, src, dst)?
        };
        let digest = Sha256::digest(bytemuck::cast_slice(&y));
        assert_eq!(
            format!("{digest:x}"),
            expected,
            "{src} to {dst}, {n} frames"
        );
    }
    Ok(())
}
