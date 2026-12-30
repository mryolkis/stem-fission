//! Warm inference benchmark. Excludes model loading, decoding and WAV writes.
use anyhow::Result;
use clap::{Parser, ValueEnum};
use std::io::Write;
use stem_fission_core::{Model, Options, Quality, Separator, Stem, Tta};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "v1-Small")]
    model: Model,
    #[arg(long, default_value = "medium")]
    quality: Quality,
    /// Refinements per window for Large
    #[arg(long)]
    passes: Option<u32>,
    /// Fraction of a window shared with the next
    #[arg(long)]
    overlap: Option<f64>,
    /// Include both the swapped and inverted inputs
    #[arg(long)]
    tta: bool,
    #[command(flatten)]
    transforms: Tta,
    #[arg(long, value_delimiter = ',')]
    stems: Vec<Stem>,
    #[arg(long,default_value_t=5,value_parser=clap::value_parser!(u32).range(1..))]
    runs: u32,
    /// Only write the stereo f32 fixture for tests/benchmark.py.
    #[arg(long)]
    write_pcm: Option<std::path::PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let x: Vec<_> = (0..44100 * 8)
        .map(|i| {
            let t = i as f32 / 44100.;
            [
                0.1 * (t * (1200. + 181. * t)).sin(),
                0.12 * (t * (2100. + 317. * t)).cos(),
            ]
        })
        .collect();
    if let Some(path) = args.write_pcm {
        std::fs::File::create_new(path)?.write_all(bytemuck::cast_slice(&x))?;
        return Ok(());
    }
    let opt = Options {
        model: args.model,
        quality: Some(args.quality),
        passes: args.passes,
        overlap: args.overlap,
        tta: Tta {
            swap: args.tta || args.transforms.swap,
            polarity: args.tta || args.transforms.polarity,
        },
        stems: args.stems,
        ..Options::default()
    };
    let mut net = Separator::new(&opt, &mut |_| Ok(()))?;
    let mut times = Vec::new();
    for i in 0..=args.runs {
        let start = std::time::Instant::now();
        let y = net.separate(&x, 44100, &mut |_| Ok(()))?;
        let elapsed = start.elapsed().as_secs_f64();
        std::hint::black_box(y);
        println!("run {i}  {elapsed:.4} s");
        if i != 0 {
            times.push(elapsed);
        }
    }
    times.sort_by(f64::total_cmp);
    let median = (times[(times.len() - 1) / 2] + times[times.len() / 2]) * 0.5;
    println!(
        "{} {:?} {:?}  passes={} overlap={} views={}  median {median:.4} s  {:.2}x real-time",
        args.model.to_possible_value().unwrap().get_name(),
        args.quality,
        net.stems(),
        opt.passes(),
        opt.overlap(),
        opt.tta.count(),
        8. / median
    );
    Ok(())
}
