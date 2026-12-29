use super::*;

impl Gpu {
    fn layer_norm(&self, w: &Weights, p: &str, x: &Tensor) -> Result<Tensor> {
        let scale = &w[&format!("{p}.weight")];
        let bias = &w[&format!("{p}.bias")];
        let d = scale.len();
        ensure!(matches!(d, 1024 | 1280) && x.len().is_multiple_of(d));
        let mut y = self.tensor(x.len())?;
        launch!(self, "layer_norm", x.len() / d, 128; x, scale, bias, &mut y, &(d as i32));
        Ok(y)
    }

    fn project_add(
        &self,
        w: &Weights,
        p: &str,
        input: &Tensor,
        ci: usize,
        x: &mut Tensor,
    ) -> Result<()> {
        let projection = self.linear(w, p, input, ci)?;
        ensure!(x.len() == projection.len() && x.len().is_multiple_of(2));
        let n = x.len() / 2;
        launch!(self, "add_residual", n.div_ceil(256), 256; x, &projection, &(n as i32));
        Ok(())
    }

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
        let patches = self.transpose_bias(patches, &w["patch_embedding.bias"])?;
        let tokens = patches.len() / d;
        let steps = tokens / 8;
        let mut x = self.layer_norm(w, "patch_norm", &patches)?;
        let table = self.rotary(tokens, d / 16, true)?;
        let mut pooled = self.tensor(steps * 1024 * layers)?;
        for layer in 0..layers {
            if layer != 0 {
                let p = format!("blocks.{}", layer - 1);
                let input = self.layer_norm(w, &format!("{p}.attention_norm"), &x)?;
                // The smaller GEMMs can select split-K or a different
                // accumulation order on Ada. Preserve cuBLASLt for them.
                let mut qkv = self.tensor(3 * x.len())?;
                if tokens > 1024 {
                    let kernel = if d == 1024 {
                        "encoder_qkv1024"
                    } else {
                        "encoder_qkv1280"
                    };
                    launch!(self, kernel, tokens.div_ceil(128) * (3 * d / 64), 128;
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
                self.project_add(w, &format!("{p}.attention_out"), &att, d, &mut x)?;
                drop(att);
                let input = self.layer_norm(w, &format!("{p}.feed_forward_norm"), &x)?;
                let name = format!("{p}.feed_forward_in");
                let ff = if tokens >= 512 {
                    self.activated(w, &name, &input, d)?
                } else {
                    let ff = self.linear(w, &name, &input, d)?;
                    self.gated(ff, d * 4)?
                };
                drop(input);
                self.project_add(w, &format!("{p}.feed_forward_out"), &ff, 4 * d, &mut x)?;
                if layer + 1 == layers {
                    x = self.layer_norm(w, "norm", &x)?;
                }
            }
            launch!(self, "pool", steps * 4, 256;
                &x, &mut pooled, &((d / 128) as i32), &(layers as i32), &(layer as i32),
                &((steps * 1024) as i32));
        }
        let frames = valid.div_ceil(441);
        let mut features = self.tensor(frames * layers * 1024)?;
        launch!(self, "interpolate", frames * layers, 128;
            &pooled, &mut features, &(layers as i32), &(steps as i32));
        Ok(features)
    }
}
