use super::*;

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
        self.convolution(
            &padded,
            taps,
            [channels, 1, 1, pitch],
            [1, src + 2 * width],
            [1, src],
            0,
        )
    }

    pub fn resample(&self, input: &[Frame], src: usize, dst: usize) -> Result<Track> {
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
        let mut taps = unsafe { self.stream.alloc::<f32>(len)? };
        launch!(self, "sinc_coeff", len.div_ceil(256), 256;
            &mut taps, &(src as i32), &(dst as i32), &(width as i32), &0i32);
        // Use the entire padded signal, as in torchaudio. Changing its
        // length can make cuDNN choose a different engine and reduction.
        let periods = input.len() / src + 1;
        ensure!(
            periods * dst <= (i32::MAX as usize) / 2
                && input.len() + src + 2 * width <= (i32::MAX as usize) / 2,
            "Resampling signal exceeds CUDA tensor limits"
        );
        let x = self.stream.clone_htod(input.as_flattened())?;
        let conv = self.resample_conv(x, input.len(), -2, src, width, &taps)?;
        drop(taps);
        // torchaudio slices the convolution at a float32-rounded length.
        let count = ((input.len() * dst) as f64 / src as f64) as f32;
        let n = (count.ceil() as usize).min(periods * dst);
        let mut y: Pcm = unsafe { self.stream.alloc(n * 2)? };
        launch!(self, "stereo", n.div_ceil(256), 256;
            &conv, &mut y, &(dst as i32), &(periods as i32), &(n as i32));
        drop(conv);
        let mut result = vec![[0.; 2]; n];
        self.stream.memcpy_dtoh(&y, result.as_flattened_mut())?;
        Ok(result)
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
        let channels = sources.len() / WINDOW;
        let n = channels * FRAMES * 2048;
        let mut frames: Pcm = unsafe { self.stream.alloc(n)? };
        launch!(self, "analysis", n.div_ceil(256), 256; sources, &mut frames, &(n as i32));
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
    ) -> Result<Pcm> {
        let (kernel, d, inputs, outputs) = match self.model {
            Model::Small => ("mask_small", 128, 1, 4),
            Model::Large => ("mask_large", 192, 2, 2),
            Model::Dereverb => ("mask_dereverb", 192, 1, 1),
        };
        let bins = outputs * 2 * FRAMES * FREQ;
        ensure!(spec.len() == FRAMES * FREQ * 2 * inputs && decoded.len() == FRAMES * FREQ * d);
        let mut masked = unsafe { self.stream.alloc::<float2>(bins)? };
        launch!(self, kernel, FRAMES * FREQ.div_ceil(128), 128;
            &decoded, &w["decoder.conv_out.weight"], &w["decoder.conv_out.bias"], spec, &mut masked);
        drop(decoded);
        let mut frames = unsafe { self.stream.alloc::<f32>(outputs * 2 * FRAMES * 2048)? };
        self.synthesis.exec_c2r(&mut masked, &mut frames)?;
        let n = outputs * WINDOW;
        let mut out = unsafe { self.stream.alloc(2 * n)? };
        launch!(self, "synthesis", n.div_ceil(256), 256; &frames, &mut out, &(n as i32));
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
    ] {
        let mut x = vec![[0f32; 2]; n];
        for (i, p) in x.as_flattened_mut().iter_mut().enumerate() {
            *p = (((i * 273357 + 131071) % 65536) as i32 - 32768) as f32 / 65536.;
            if quiet {
                *p *= 2.0f32.powi(-119);
            }
        }
        let y = gpu.resample(&x, src, dst)?;
        let digest = Sha256::digest(bytemuck::cast_slice(&y));
        assert_eq!(
            format!("{digest:x}"),
            expected,
            "{src} to {dst}, {n} frames"
        );
    }
    Ok(())
}
