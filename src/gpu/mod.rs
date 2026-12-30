use crate::{
    Frame, Model, Options, Progress, Report, Stem, Track, WINDOW, Window,
    weights::{Archive, Checkpoint},
};
use anyhow::{Context, Result, ensure};
use cudarc::{
    cufft::{
        CudaFft,
        sys::{cufftType::*, float2},
    },
    driver::{
        CudaContext, CudaModule, CudaSlice, CudaStream, CudaView, LaunchConfig, PushKernelArg,
    },
    nvrtc::Ptx,
};
use half::bf16 as B;
use std::{collections::HashMap, sync::Arc};

type Tensor = CudaSlice<B>;
type Pcm = CudaSlice<f32>;
type Weights = HashMap<String, Tensor>;
const FRAMES: usize = 801;
const FREQ: usize = 1025;
const FF_SMEM: u32 = 96 * 1024;

fn output_smem(d: usize) -> u32 {
    // Stage a complete row tile for both the matrix product and RMSNorm.
    let rows = if d == 384 { 32 } else { 64 };
    (rows * d * size_of::<B>()) as u32
}

macro_rules! launch {
    ($g:expr, $name:expr, $grid:expr, $block:expr; $($arg:expr),+ $(,)?) => {{
        launch!($g, $name, $grid, $block, 0; $($arg),+)
    }};
    ($g:expr, $name:expr, $grid:expr, $block:expr, $sm:expr; $($arg:expr),+ $(,)?) => {{
        let kernel = $g.module.load_function($name)?;
        let config = LaunchConfig {
            grid_dim: ($grid as u32, 1, 1),
            block_dim: ($block as u32, 1, 1),
            shared_mem_bytes: $sm,
        };
        // Every launch is on the sole stream. The signatures and lengths
        // below match kernels.cu and the fixed, verified model dimensions.
        unsafe { $g.stream.launch_builder(&kernel)$(.arg($arg))+.launch(config) }
            .with_context(|| format!("CUDA kernel {}", $name))?;
    }}
}
mod audio;
mod conv;
use conv::Dnn;
mod linear;
use linear::Blas;
mod encoder;
#[cfg(windows)]
mod runtime;
mod separator;

pub(crate) struct Gpu {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    blas: Blas,
    dnn: Dnn,
    gelu: Tensor,
    silu: Tensor,
    axis_rotary: Pcm,
    mel: CudaFft,
    analysis: CudaFft,
    synthesis: CudaFft,
    filters: CudaSlice<f32>,
    hann: CudaSlice<f32>,
    encoder: Weights,
    separators: Vec<(Weights, Vec<Stem>)>,
    model: Model,
}

impl Gpu {
    pub fn new(opt: &Options, stems: &[Stem], report: &mut Report<'_>) -> Result<Self> {
        let dir = opt
            .weights_dir
            .clone()
            .unwrap_or_else(crate::default_weights_dir);
        let (enc, nets) = opt.model.checkpoints(stems);
        let files: Vec<_> = std::iter::once(enc)
            .chain(nets.iter().map(|(ck, _)| *ck))
            .collect();
        // Validate the device before downloading any missing weights.
        std::thread::scope(|scope| {
            let mut gpu = None;
            for ck in &files {
                if !ck.path(&dir).try_exists()? {
                    if gpu.is_none() {
                        gpu = Some(Self::init(opt, report, scope)?);
                    }
                    ck.download(&dir, report)?;
                }
            }
            // Start verification while CUDA loads. A zero-capacity channel lets
            // the reader prepare at most one more file during each GPU upload.
            let (send, recv) = std::sync::mpsc::sync_channel(0);
            scope.spawn(move || {
                for ck in files {
                    if send.send(ck.prepare(&dir)).is_err() {
                        break;
                    }
                }
            });
            let mut gpu = match gpu {
                Some(gpu) => gpu,
                None => Self::init(opt, report, scope)?,
            };
            let mut load = |ck: Checkpoint| -> Result<Weights> {
                report(ck.progress(false))?;
                let archive = recv.recv()??;
                report(ck.progress(true))?;
                let weights = gpu.load(&archive, report)?;
                // Release the large host buffers while uploading the next model.
                scope.spawn(move || drop(archive));
                Ok(weights)
            };
            let encoder = load(enc)?;
            let mut separators = Vec::new();
            for (ck, names) in nets {
                separators.push((load(ck)?, names));
            }
            gpu.encoder = encoder;
            gpu.separators = separators;
            // Pinned host buffers need copy events until loading finishes.
            // Inference uses only this handle's single private stream.
            unsafe {
                gpu.stream.context().disable_event_tracking();
            }
            Ok(gpu)
        })
    }

    fn init<'s>(
        opt: &Options,
        report: &mut Report<'_>,
        scope: &'s std::thread::Scope<'s, '_>,
    ) -> Result<Self> {
        #[cfg(windows)]
        runtime::driver()?;
        #[cfg(not(windows))]
        unsafe {
            ensure!(
                cudarc::driver::sys::is_culib_present(),
                "NVIDIA CUDA driver not found"
            );
        }
        // The driver can retain the primary context while the independent
        // CUDA libraries are being verified. Keep reports on the caller.
        #[cfg(windows)]
        let ctx = std::thread::scope(|scope| -> Result<_> {
            let init = scope.spawn(|| CudaContext::new(opt.device));
            runtime::load(report)?;
            init.join()
                .map_err(|_| anyhow::anyhow!("CUDA driver initialization failed"))?
                .context("Cannot open CUDA device")
        })?;
        #[cfg(not(windows))]
        let ctx = CudaContext::new(opt.device).context("Cannot open CUDA device")?;
        ctx.bind_to_thread()?;
        // Windows already loaded and verified all three libraries by path.
        #[cfg(not(windows))]
        unsafe {
            ensure!(
                cudarc::cudnn::sys::is_culib_present(),
                "cuDNN 9.19 not found"
            );
            ensure!(
                cudarc::cublaslt::sys::is_culib_present(),
                "cuBLASLt not found. Check CUDA Toolkit 13 on PATH."
            );
            ensure!(
                cudarc::cufft::sys::is_culib_present(),
                "cuFFT not found. Check CUDA Toolkit 13 on PATH."
            );
        }
        let (major, minor) = ctx.compute_capability()?;
        ensure!(major >= 8, "GPU lacks BF16 Tensor Cores (requires SM 8.0+)");
        report(Progress::Device(format!(
            "{}, SM {major}.{minor}, {} MiB",
            ctx.name()?,
            ctx.total_mem()? >> 20
        )))?;
        let stream = ctx.new_stream()?;
        let module = ctx.load_module(Ptx::from_binary(
            include_bytes!(concat!(env!("OUT_DIR"), "/fission.fatbin")).to_vec(),
        ))?;
        use cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
        let ff = if opt.model == Model::Small {
            "ff384"
        } else {
            "ff512"
        };
        module.load_function(ff)?.set_attribute(
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            FF_SMEM as i32,
        )?;
        // The spectral kernel keeps the projection and two hidden
        // channels per input channel in shared memory (48 or 72 KiB).
        if opt.model != Model::Small {
            module.load_function("spectral_ff192")?.set_attribute(
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                3 * output_smem(192) as i32,
            )?;
        }
        let blas = Blas::new(&stream)?;
        // Load both libraries' engines on independent CPU threads during
        // FFT setup and uploads. The queries run no kernels and leave
        // plan selection to the first real call.
        let preload_stream = stream.clone();
        scope.spawn(move || {
            if preload_stream.context().bind_to_thread().is_ok() {
                let _ = Dnn::preload(&preload_stream);
            }
        });
        scope.spawn(move || {
            if ctx.bind_to_thread().is_ok() {
                let _ = Blas::preload();
            }
        });
        let mel = CudaFft::plan_1d(1024, CUFFT_R2C, 800, stream.clone())?;
        let inputs = if opt.model == Model::Large { 2 } else { 1 };
        let outputs = match opt.model {
            Model::Large => 2,
            Model::Small => 4,
            Model::Dereverb => 1,
        };
        let analysis = CudaFft::plan_1d(2048, CUFFT_R2C, 801 * 2 * inputs, stream.clone())?;
        let synthesis = CudaFft::plan_1d(2048, CUFFT_C2R, 801 * 2 * outputs, stream.clone())?;
        let dnn = Dnn::new(&stream)?;
        let mut gpu = Self {
            filters: unsafe { stream.alloc(128 * 513)? },
            hann: unsafe { stream.alloc(80 * 171)? },
            gelu: unsafe { stream.alloc(65536)? },
            silu: unsafe { stream.alloc(65536)? },
            axis_rotary: unsafe { stream.alloc(FRAMES * 64)? },
            stream,
            module,
            blas,
            dnn,
            mel,
            analysis,
            synthesis,
            encoder: Weights::new(),
            separators: Vec::new(),
            model: opt.model,
        };
        launch!(gpu, "make_activations", 256, 256; &mut gpu.gelu, &mut gpu.silu);
        // Unlike the audio encoder, both separator axes use absolute
        // positions. Every shorter axis reads a prefix of this table.
        launch!(gpu, "rotary_table", (FRAMES * 32).div_ceil(256), 256;
            &mut gpu.axis_rotary, &(FRAMES as i32), &64i32, &0i32);
        launch!(gpu, "mel_bank", 513, 128; &mut gpu.filters);
        launch!(gpu, "sinc_coeff", (80usize * 171).div_ceil(256), 256;
            &mut gpu.hann, &147i32, &80i32, &12i32, &1i32);
        Ok(gpu)
    }

    fn load(&self, archive: &Archive, report: &mut Report<'_>) -> Result<Weights> {
        let mut weights = Weights::new();
        let mut staging = HashMap::new();
        let mut upload = |data: &[B]| -> Result<Tensor> {
            // Use the same pinned staging for both prepacked and plain
            // matrices. Reusing the buffer waits for its last PCIe copy.
            if data.len() >= 1 << 20 {
                let slot = staging.entry(data.len()).or_insert_with(|| unsafe {
                    self.stream.context().alloc_pinned::<B>(data.len()).ok()
                });
                if let Some(buf) = slot {
                    buf.as_mut_slice()?.copy_from_slice(data);
                    return Ok(self.stream.clone_htod(&*buf)?);
                }
            }
            Ok(self.stream.clone_htod(data)?)
        };
        archive.read(report, |name, data| {
            let spec = if self.model == Model::Small { 128 } else { 192 };
            let d = if self.model == Model::Small { 384 } else { 512 };
            let output = match name {
                "encoder.attention.feed_forward_in.weight"
                | "decoder.attention.feed_forward_in.weight" => Some((4 * spec, spec)),
                "encoder.attention.feed_forward_out.weight"
                | "decoder.attention.feed_forward_out.weight" => Some((spec, 2 * spec)),
                "decoder.conv_in.weight" => Some((spec, 9 * d)),
                _ if name.ends_with(".feed_forward.1.weight") => Some((4 * d, d)),
                _ if name.ends_with(".feed_forward.3.weight") => Some((d, 4 * d)),
                "encoder.attention.out.weight" | "decoder.attention.out.weight" => {
                    Some((spec, spec))
                }
                _ if name.ends_with(".attention.out.weight")
                    || name.ends_with(".conv.proj_out.weight")
                    || name.ends_with(".proj.weight")
                        && (name.starts_with("downsample.") || name.starts_with("upsample.")) =>
                {
                    Some((d, d))
                }
                _ => None,
            };
            let tensor = if let Some((cols, inner)) = output {
                ensure!(data.len() == cols * inner, "Invalid projection {name}");
                let src = upload(data)?;
                let mut packed = self.tensor(data.len())?;
                launch!(self, "pack_output", data.len().div_ceil(8 * 256), 256;
                    &src, &mut packed, &(cols as i32), &(inner as i32));
                packed
            } else if name.ends_with(".attention.bias") {
                let keys = if name == "encoder.attention.bias" {
                    FREQ
                } else if self.model == Model::Small {
                    128usize
                } else {
                    256usize
                };
                ensure!(data.len().is_multiple_of(keys));
                let src = upload(data)?;
                let n = data.len() / keys * keys.next_multiple_of(64) / 2;
                let mut packed = self.tensor(n * 2)?;
                launch!(self, "pack_attention_bias", n.div_ceil(256), 256;
                    &src, &mut packed, &(keys as i32), &(n as i32));
                packed
            } else if name == "encoder.conv_in.weight"
                || name.ends_with(".time.conv.conv.weight")
                || (name.starts_with("downsample.") && name.ends_with(".conv.weight"))
            {
                // All filters use the same coefficient at a given step.
                let mut packed = vec![B::ZERO; data.len()];
                let outputs = if name == "encoder.conv_in.weight" {
                    spec
                } else {
                    384
                };
                ensure!(data.len().is_multiple_of(outputs));
                let k = data.len() / outputs;
                for (i, &v) in data.iter().enumerate() {
                    packed[(i % k) * outputs + i / k] = v;
                }
                self.stream.clone_htod(&packed)?
            } else if name == "decoder.conv_out.weight" {
                // The mask convolution stages 32 input channels at a time.
                let channels = if self.model == Model::Dereverb { 4 } else { 16 };
                ensure!(data.len() == channels * spec * 9);
                let pitch = channels.max(8);
                let mut packed = vec![B::ZERO; pitch * spec * 9];
                for (i, &v) in data.iter().enumerate() {
                    let c = i / 9 % spec;
                    let k = c / 32 * 9 + i % 9;
                    let out = i / (9 * spec);
                    packed[(k * pitch + out) * 32 + c % 32] = v;
                }
                self.stream.clone_htod(&packed)?
            } else if name == "encoder.conv_out.weight" {
                let group = if d == 384 { 32 } else { 64 };
                let pitch = 9 * group;
                ensure!(data.len().is_multiple_of(pitch));
                let mut packed = vec![B::ZERO; data.len()];
                for (a, b) in data.chunks_exact(pitch).zip(packed.chunks_exact_mut(pitch)) {
                    for c in 0..group {
                        for k in 0..9 {
                            b[k * group + c] = a[c * 9 + k];
                        }
                    }
                }
                self.stream.clone_htod(&packed)?
            } else {
                upload(data)?
            };
            weights.insert(name.to_owned(), tensor);
            Ok(())
        })?;
        Ok(weights)
    }

    fn tensor(&self, len: usize) -> Result<Tensor> {
        // All callers write every element before the tensor is read.
        Ok(unsafe { self.stream.alloc(len)? })
    }

    fn transpose_bias(&self, x: Tensor, bias: &Tensor) -> Result<Tensor> {
        let d = bias.len();
        let rows = x.len() / d;
        let mut y = self.tensor(x.len())?;
        launch!(self, "transpose_bias", rows.div_ceil(32) * (d / 32), 256;
            &x, bias, &mut y, &(rows as i32), &(d as i32));
        Ok(y)
    }

    fn linear(&self, w: &Weights, p: &str, x: &Tensor, ci: usize) -> Result<Tensor> {
        let weight = &w[&format!("{p}.weight")];
        let bias = w.get(&format!("{p}.bias"));
        let mut y = self.tensor(x.len() / ci * (weight.len() / ci))?;
        self.blas
            .project(x, weight, bias, [x.len() / ci, ci], &mut y)
            .with_context(|| p.to_string())?;
        if p.starts_with("adapters.") && p.ends_with(".proj_in") {
            let n = y.len() / 8;
            launch!(self, "gelu", n.div_ceil(256), 256; &mut y, &self.gelu, &(n as i32));
        }
        Ok(y)
    }

    // The encoder uses 64 x 128 tiles, the separator 128 x 64. Each
    // pair of projected channels immediately produces one gated output.
    fn activated(&self, w: &Weights, p: &str, x: CudaView<'_, B>, d: usize) -> Result<Tensor> {
        let rows = x.len() / d;
        let bias = &w[&format!("{p}.bias")];
        let weights = &w[&format!("{p}.weight")];
        let (kernel, output) = match (d, bias.len()) {
            (384, 768) => ("conv384", d),
            (1024, 8192) => ("encoder_ff1024", 4 * d),
            (1280, 10240) => ("encoder_ff1280", 4 * d),
            _ => anyhow::bail!("Unexpected projection shape for {p}"),
        };
        let grid = if d >= 1024 {
            rows.div_ceil(64) * (bias.len() / 128)
        } else {
            rows.div_ceil(128) * (bias.len() / 64)
        };
        let mut y = self.tensor(rows * output)?;
        launch!(self, kernel, grid, 128; &x, weights, bias, &mut y, &(rows as i32), &self.silu);
        Ok(y)
    }

    fn audio_rotary(&self, n: usize, d: usize) -> Result<Pcm> {
        let mut table = unsafe { self.stream.alloc(n * d)? };
        launch!(self, "rotary_table", (n * d / 2).div_ceil(256), 256;
            &mut table, &(n as i32), &(d as i32), &1i32);
        Ok(table)
    }
}
