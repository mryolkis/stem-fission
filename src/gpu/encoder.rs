use super::*;

impl Gpu {
    fn gated(&self, x: Tensor, d: usize) -> Result<Tensor> {
        let n = x.len() / 4;
        let mut y = self.tensor(2 * n)?;
        launch!(self, "gated", n.div_ceil(256), 256; &x, &mut y, &((d / 2) as i32), &(n as i32));
        Ok(y)
    }

    pub(super) fn encode(&self, mix: &Pcm, valid: usize, channel: i32) -> Result<Tensor> {
        let w = &self.encoder;
        let (d, layers) = if self.model == Model::Small {
            (1024, 25)
        } else {
            (1280, 33)
        };
        let mel = self.patches(mix, valid, channel)?;
        let patches = self.convolution(
            &mel,
            &w["patch_embedding.weight"],
            [1, 1, mel.len() / 128, 128],
            [4, 16],
            [4, 16],
            0,
        )?;
        let mut patches = self.transpose_bias(patches, &w["patch_embedding.bias"])?;
        let tokens = patches.len() / d;
        let steps = tokens / 8;
        ensure!(tokens.is_multiple_of(8));
        let mut pooled = self.tensor(steps * 1024 * layers)?;
        let mut normalize = |p: &str,
                             x: &mut Tensor,
                             projection: Option<Tensor>,
                             layer: Option<usize>|
         -> Result<Tensor> {
            let scale = &w[&format!("{p}.weight")];
            let bias = &w[&format!("{p}.bias")];
            let add = projection.is_some();
            let mut y = match projection {
                Some(y) => y,
                None => self.tensor(x.len())?,
            };
            ensure!(
                scale.len() == d && bias.len() == d && x.len() == tokens * d && x.len() == y.len()
            );
            launch!(self, "layer_norm", tokens, 128;
                x, scale, bias, &mut y, &(d as i32), &i32::from(add),
                &mut pooled, &(layers as i32), &layer.map_or(-1, |i| i as i32));
            Ok(y)
        };
        let mut x = normalize("patch_norm", &mut patches, None, None)?;
        drop(patches);
        let table = self.audio_rotary(tokens, d / 16)?;
        let mut projection = None;
        for layer in 0..layers {
            let p = format!("blocks.{layer}");
            let last = layer + 1 == layers;
            let norm = if last {
                "norm"
            } else {
                &format!("{p}.attention_norm")
            };
            let input = normalize(norm, &mut x, projection, Some(layer))?;
            if last {
                break;
            }
            // The smaller GEMMs can select split-K or a different
            // accumulation order on Ada. Preserve cuBLASLt for them.
            let mut qkv = self.tensor(3 * x.len())?;
            if tokens > 1024 {
                let kernel = if d == 1024 {
                    "encoder_qkv1024"
                } else {
                    "encoder_qkv1280"
                };
                launch!(self, kernel, tokens.div_ceil(64) * (3 * d / 128), 128;
                    &input, &w[&format!("{p}.qkv.weight")], &w[&format!("{p}.qkv.bias")],
                    &mut qkv, &(tokens as i32), &table);
            } else {
                let raw = self.linear(w, &format!("{p}.qkv"), &input, d)?;
                launch!(self, "rotate", tokens, 3 * d / 8;
                    &raw, &mut qkv, &table, &(tokens as i32), &((d / 16) as i32));
            }
            drop(input);
            let mut att = self.tensor(x.len())?;
            let name = if d == 1024 { "audio64" } else { "audio80" };
            launch!(self, name, tokens.div_ceil(64) * 16, 128;
                &qkv, &qkv, &qkv, &qkv, &qkv, &mut att, &(tokens as i32), &(tokens as i32),
                &16i32, &0i32, &0i32);
            drop(qkv);
            let delta = self.linear(w, &format!("{p}.attention_out"), &att, d)?;
            drop(att);
            let input = normalize(&format!("{p}.feed_forward_norm"), &mut x, Some(delta), None)?;
            let name = format!("{p}.feed_forward_in");
            let ff = if tokens >= 512 {
                self.activated(w, &name, input.as_view(), d)?
            } else {
                let ff = self.linear(w, &name, &input, d)?;
                self.gated(ff, d * 4)?
            };
            drop(input);
            projection = Some(self.linear(w, &format!("{p}.feed_forward_out"), &ff, 4 * d)?);
        }
        let frames = valid.div_ceil(441);
        let mut features = self.tensor(frames * layers * 1024)?;
        launch!(self, "interpolate", frames * layers, 128;
            &pooled, &mut features, &(layers as i32), &(steps as i32));
        Ok(features)
    }
}
