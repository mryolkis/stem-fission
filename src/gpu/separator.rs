use super::*;

// One window of partial sums and weights suffices for arbitrary track lengths.
pub(crate) struct Estimate {
    pub stem: Stem,
    pub pcm: Track,
    channel: usize,
    pending: Pcm,
}

impl Gpu {
    pub fn estimates(&self, frames: usize, stems: &[Stem]) -> Result<Vec<Estimate>> {
        // Small infers all stems together. The other models may need
        // unselected tracks to construct the residual after resampling.
        self.separators
            .iter()
            .flat_map(|(_, s)| s.iter().copied().enumerate())
            .filter(|(_, stem)| self.model != Model::Small || stems.contains(stem))
            .map(|(channel, stem)| {
                Ok(Estimate {
                    stem,
                    pcm: vec![[0.; 2]; frames],
                    channel,
                    pending: self.stream.alloc_zeros(3 * WINDOW)?,
                })
            })
            .collect()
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

    pub fn run(
        &self,
        chunk: &[Frame],
        window: Window,
        passes: usize,
        result: &mut [Estimate],
        report: &mut Report<'_>,
    ) -> Result<()> {
        let valid = window.valid;
        let mix = self.stream.clone_htod(chunk.as_flattened())?;
        let channel = if self.model == Model::Dereverb {
            self.loudest(&mix, valid)?
        } else {
            -1
        };
        let features = self.encode(&mix, valid, channel)?;
        let mut offset = 0;
        for (w, names) in &self.separators {
            let residuals = self.adapters(w, &features)?;
            let mut out = if self.model == Model::Large {
                let mut src = unsafe { self.stream.alloc::<f32>(4 * WINDOW)? };
                launch!(self, "refine", WINDOW.div_ceil(256), 256; &mix, &mut src, &1i32);
                for step in 0..passes {
                    report(Progress::Pass {
                        stem: names[0],
                        step: step + 1,
                        passes,
                    })?;
                    let (spec, input) = self.stft(&src)?;
                    drop(src);
                    let decoded = self.transform(w, input, &residuals, step as i32)?;
                    src = self.istft(w, &spec, decoded)?;
                    launch!(self, "refine", WINDOW.div_ceil(256), 256; &mix, &mut src, &0i32);
                }
                src
            } else {
                let (spec, input) = self.stft(&mix)?;
                let decoded = self.transform(w, input, &residuals, -1)?;
                self.istft(w, &spec, decoded)?
            };
            let count = if self.model == Model::Small {
                result.len()
            } else {
                names.len()
            };
            let tracks = &mut result[offset..offset + count];
            let emitted = window.dst.len();
            for track in &mut *tracks {
                let base = 2 * (track.channel * WINDOW + window.src.start);
                let mut samples = out.slice_mut(base..base + 2 * window.src.len());
                launch!(self, "overlap", window.src.len().div_ceil(256), 256;
                    &mut samples, &mut track.pending, &(window.src.start as i32),
                    &(window.src.len() as i32), &((window.dst.start % WINDOW) as i32),
                    &(emitted as i32), &i32::from(window.first), &i32::from(window.last));
            }
            if emitted == 0 {
                self.stream.synchronize()?;
            } else {
                for track in tracks {
                    let base = 2 * (track.channel * WINDOW + window.src.start);
                    self.stream.memcpy_dtoh(
                        &out.slice(base..base + 2 * emitted),
                        track.pcm[window.dst.clone()].as_flattened_mut(),
                    )?;
                }
            }
            offset += count;
        }
        Ok(())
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

    // One block completes all channels of 64 tokens, rounds the projection
    // and residual separately, then computes RMSNorm without a temporary.
    fn project_norm(
        &self,
        w: &Weights,
        p: &str,
        scale: &Tensor,
        mut input: Tensor,
        x: &mut Tensor,
    ) -> Result<Tensor> {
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
        launch!(self, name, rows / 64, d, output_smem(d);
            &mut input, &w[&format!("{p}.weight")], bias.unwrap_or(scale), x, scale);
        Ok(input)
    }

    // Tile the two feed-forward projections together. The GELU buffer
    // stays near the 4070's L2 capacity and the second projection reuses
    // the input allocation. The shorter Small axes use their full shape.
    fn finish_axis(
        &self,
        w: &Weights,
        p: &str,
        x: &mut Tensor,
        mut norm: Tensor,
        next: Option<&Tensor>,
        condition: Option<(&Tensor, usize)>,
    ) -> Result<Tensor> {
        let scale = &w[&format!("{p}.norm.weight")];
        let d = scale.len();
        ensure!(matches!(d, 384 | 512) && x.len() == norm.len());
        let (r, bands) = condition.unwrap_or((scale, 1));
        let valid = if condition.is_some() { r.len() / d } else { 0 };
        let rows = x.len() / d;
        let tile = if rows >= 51328 {
            if d == 512 { 8832 } else { 11776 }
        } else {
            rows
        };
        let mut hidden = self.tensor(tile * 4 * d)?;
        let ff = if d == 512 { "ff512" } else { "ff384" };
        let a = &w[&format!("{p}.feed_forward.1.weight")];
        let ab = &w[&format!("{p}.feed_forward.1.bias")];
        let b = &w[&format!("{p}.feed_forward.3.weight")];
        let bb = &w[&format!("{p}.feed_forward.3.bias")];
        for start in (0..rows).step_by(tile) {
            let count = tile.min(rows - start);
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
            launch!(self, "finish_axis", count, d / 4;
                &mut residual, &mut delta, scale, r, next.unwrap_or(scale), &(d as i32),
                &i32::from(next.is_some()), &(bands as i32), &(valid as i32), &(start as i32));
        }
        Ok(norm)
    }

    fn spectral(
        &self,
        w: &Weights,
        p: &str,
        norm: Tensor,
        keys: usize,
        queries: usize,
    ) -> Result<Tensor> {
        let d = norm.len() / (FRAMES * keys);
        ensure!(matches!(d, 128 | 192));
        let heads = if d == 128 { 4 } else { 8 };
        // Frames attend only to their own frequencies. Group adjacent
        // frames so K/V and the two projections fit in L2. Select the K/V
        // reduction on the original shape, also for the final partial group.
        let kvw = &w[&format!("{p}.key_value.weight")];
        let kvb = w.get(&format!("{p}.key_value.bias"));
        let q = &w[&format!("{p}.queries")];
        let bias = &w[&format!("{p}.bias")];
        let ff_in = format!("{p}.feed_forward_in");
        let (name, project, add) = if d == 128 {
            ("spectral32", "spectral_norm128", "spectral_out128")
        } else {
            ("spectral24", "spectral_norm192", "spectral_out192")
        };
        let mut x = self.tensor(FRAMES * queries * d)?;
        let tile = 32;
        for start in (0..FRAMES).step_by(tile) {
            let count = tile.min(FRAMES - start);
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
            launch!(self, project, rows.div_ceil(64), d, output_smem(d);
                &mut att, &w[&format!("{p}.out.weight")], &mut out,
                &w[&format!("{p}.feed_forward_norm.weight")], &(rows as i32));
            let ff = self.activated(w, &ff_in, &att, d)?;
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
        x: &mut Tensor,
        norm: Tensor,
        table: &Pcm,
        stride: usize,
    ) -> Result<Tensor> {
        let a = format!("{p}.attention");
        let d = w[&format!("{a}.norm.weight")].len();
        let heads = d / 64;
        let rows = x.len() / d;
        let n = table.len() / 64;
        let conv = stride != 0 && self.model == Model::Small;
        let ff_scale = &w[&format!("{p}.feed_forward.0.weight")];
        let mut norm = {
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
            let batches = rows / n;
            ensure!(rows == n * batches && (stride == 0 || batches == stride));
            let mut att = norm;
            let mut gate = self.tensor(rows * heads)?;
            let mut packed = self.tensor(tile.min(batches) * n * 3 * d)?;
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
            for start in (0..batches).step_by(tile) {
                let count = tile.min(batches - start);
                let len = count * n;
                let first = if stride == 0 { start * n } else { start };
                launch!(self, project, len.div_ceil(128) * (heads * 3 + 1), 128;
                    &att.slice(first * d..), qkv, table, &mut packed, &(n as i32), &(len as i32),
                    gw, gb, &mut gate.slice_mut(first * heads..));
                launch!(self, name, count * heads * n.div_ceil(64), 128;
                    &packed, &packed, bias.unwrap_or(&gate), &gate.slice(first * heads..),
                    gain.unwrap_or(&gate), &mut att.slice_mut(first * d..),
                    &(n as i32), &(n as i32), &(heads as i32), &(stride as i32),
                    &i32::from(gain.is_some()));
            }
            drop(packed);
            let scale = if conv {
                &w[&format!("{p}.conv.norm_in.weight")]
            } else {
                ff_scale
            };
            self.project_norm(w, &format!("{a}.out"), scale, att, x)?
        };
        let norm = if conv {
            let c = format!("{p}.conv");
            let input = self.activated(w, &format!("{c}.proj_in"), &norm, d)?;
            let weight = &w[&format!("{c}.conv.weight")];
            ensure!(d == 384 && stride == 128 && weight.len() == 9 * d);
            launch!(self, "conv_rms", n.div_ceil(3) * stride, 96;
                &input, weight, &w[&format!("{c}.conv.bias")], &w[&format!("{c}.norm_out.weight")],
                &mut norm, &(n as i32));
            drop(input);
            self.project_norm(w, &format!("{c}.proj_out"), ff_scale, norm, x)?
        } else {
            norm
        };
        Ok(norm)
    }

    fn transform(
        &self,
        w: &Weights,
        input: Tensor,
        residuals: &[Tensor],
        pass: i32,
    ) -> Result<Tensor> {
        let (bands, d) = if self.model == Model::Small {
            (128, 384)
        } else {
            (256, 512)
        };
        let spec = if self.model == Model::Small { 128 } else { 192 };
        let kernel = match self.model {
            Model::Small => "spectrum_small",
            Model::Large => "spectrum_large",
            Model::Dereverb => "spectrum_dereverb",
        };
        let mut x = self.tensor(FRAMES * FREQ * spec)?;
        launch!(self, kernel, FRAMES * FREQ.div_ceil(80), 256;
            &input, &w["encoder.conv_in.weight"], &w["encoder.conv_in.bias"],
            &w["encoder.norm_in.weight"], &w["encoder.attention.norm.weight"], &mut x);
        drop(input);
        x = self.spectral(w, "encoder.attention", x, FREQ, bands)?;
        x = self.convolution(
            &x,
            &w["encoder.conv_out.weight"],
            [1, spec, FRAMES, bands],
            [3, 3],
            [1, 1],
            1,
        )?;
        let r = &residuals[0];
        let mut norm = self.tensor(x.len())?;
        launch!(self, "start_axis", x.len() / d, d / 4;
            &mut x, &mut norm, &w["encoder.conv_out.bias"], &w["encoder.norm_out.weight"],
            r, w.get("pass_embedding").unwrap_or(r), &w["layers.0.time.attention.norm.weight"],
            &(d as i32), &(bands as i32), &((r.len() / d) as i32), &pass);
        let band_table = self.rotary(bands, 64, false)?;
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
                self.blas.project(
                    &norm,
                    &w[&format!("{p}.proj.weight")],
                    None,
                    [rows, d],
                    &mut x,
                )?;
                launch!(self, "down_norm", rows, 96;
                    &mut x, &mut norm, &w[&format!("{p}.proj.bias")], &w[&format!("{p}.norm.weight")],
                    &w[&format!("{time}.attention.norm.weight")]);
            } else if strides[i + 1] < strides[i] {
                norm = skips.pop().unwrap();
                let mut up = self.linear(w, &format!("upsample.{}.proj", skips.len()), &norm, d)?;
                launch!(self, "upsample", up.len() / d, 96;
                    &x, &mut up, &mut norm, &w[&format!("{time}.attention.norm.weight")],
                    &((x.len() / bands / d) as i32));
                x = up;
            }
            let time_table = self.rotary(x.len() / bands / d, 64, false)?;
            norm = self.axis(w, &time, &mut x, norm, &time_table, bands)?;
            norm = self.finish_axis(
                w,
                &time,
                &mut x,
                norm,
                Some(&w[&format!("{band}.attention.norm.weight")]),
                None,
            )?;
            norm = self.axis(w, &band, &mut x, norm, &band_table, 0)?;
            let next = (i < 7 && strides[i + 2] == strides[i + 1])
                .then(|| &w[&format!("layers.{}.time.attention.norm.weight", i + 1)]);
            norm = self.finish_axis(
                w,
                &band,
                &mut x,
                norm,
                next,
                Some((&residuals[i + 1], bands)),
            )?;
        }
        drop(norm);
        let kernel = if spec == 128 {
            "decoder128"
        } else {
            "decoder192"
        };
        let mut decoded = self.tensor(FRAMES * bands * spec)?;
        launch!(self, kernel, FRAMES * bands / 64, spec, output_smem(spec);
            &x, &w["decoder.conv_in.weight"], &w["decoder.conv_in.bias"],
            &w["decoder.attention.norm.weight"], &mut decoded);
        drop(x);
        self.spectral(w, "decoder.attention", decoded, bands, FREQ)
    }
}
