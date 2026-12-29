mod locale;

use anyhow::Result;
use clap::{
    CommandFactory, FromArgMatches, Parser,
    error::{ContextKind, ErrorKind},
};
use locale::Language;
use std::process::ExitCode;
use std::{path::PathBuf, time::Instant};
use stem_fission_core::{Model, Options, Progress, Quality, Stem, process};

#[derive(Parser)]
#[command(
    version,
    about = "Separate music into stereo float32 WAV stems using CUDA"
)]
struct Cli {
    /// Mono or stereo files, e.g. WAV, FLAC, MP3, Vorbis, M4A (AAC)
    #[arg(required = true)]
    songs: Vec<PathBuf>,
    #[arg(long, value_enum, default_value = "v1-Large")]
    model: Model,
    /// Stems to write, default all. Put file names before this option.
    #[arg(long,value_enum,num_args=1..,value_delimiter=',')]
    stems: Vec<Stem>,
    /// Defaults to medium for v1-Small, highest otherwise
    #[arg(long, value_enum)]
    quality: Option<Quality>,
    /// Writes <output-dir>/<song>/<stem>.wav without overwriting
    #[arg(short = 'o', long, default_value = "separated")]
    output_dir: PathBuf,
    /// Directory for official .pt files (defaults to Torch hub cache)
    #[arg(long)]
    weights_dir: Option<PathBuf>,
    /// CUDA device, e.g. cuda, cuda:1 or 0
    #[arg(long,default_value="cuda",value_parser=device)]
    device: usize,
}

fn device(s: &str) -> Result<usize, String> {
    if s == "cuda" {
        return Ok(0);
    }
    s.strip_prefix("cuda:")
        .unwrap_or(s)
        .parse()
        .map_err(|_| "Expected cuda or cuda:N (CUDA GPU required)".into())
}

fn command(lang: Language) -> clap::Command {
    let cli = Cli::command();
    if lang == Language::English {
        return cli;
    }
    cli.override_help(
        r#"Разделение аудио на стереодорожки WAV float32 с помощью CUDA

Запуск
  stem-fission [ПАРАМЕТРЫ] <ФАЙЛЫ>...

Файлы
  Моно или стерео WAV, FLAC, MP3, Ogg Vorbis или M4A (AAC).
  Перечисляйте имена файлов перед --stems.

Параметры
      --model <МОДЕЛЬ>       v1-Small, v1-Large (по умолчанию), dereverb-v1-Large
      --stems <ДОРОЖКИ>...   vocals, drums, bass, other, reverb. По умолчанию все доступные
      --quality <КАЧЕСТВО>   medium, high, highest. Для v1-Small по умолчанию medium,
                             для остальных моделей highest
  -o, --output-dir <ПАПКА>   Папка результата, по умолчанию separated. Файлы не перезаписываются
      --weights-dir <ПАПКА>  Каталог файлов .pt, по умолчанию кэш Torch Hub
      --device <УСТРОЙСТВО>  Устройство NVIDIA, например cuda, cuda:1 или 0
  -h, --help                 Показать справку
  -V, --version              Показать версию"#,
    )
}

fn argument_error(error: &clap::Error) -> String {
    let field = |key| error.get(key).map(ToString::to_string).unwrap_or_default();
    let argument = field(ContextKind::InvalidArg);
    let arg = argument
        .split_once(" <")
        .map_or(argument.as_str(), |(name, _)| name);
    let value = field(ContextKind::InvalidValue);
    let mut reason = match error.kind() {
        ErrorKind::MissingRequiredArgument => "Укажите хотя бы один аудиофайл".to_owned(),
        ErrorKind::UnknownArgument => format!("Неизвестный параметр {arg}"),
        ErrorKind::ArgumentConflict => format!("Повторный или несовместимый параметр {arg}"),
        ErrorKind::ValueValidation if arg.starts_with("--device") => {
            "Укажите устройство CUDA, например cuda, cuda:1 или 0".into()
        }
        _ if value.is_empty() => format!("Проверьте значение параметра {arg}"),
        _ => format!("Недопустимое значение «{value}» для {arg}"),
    };
    if let Some(valid) = error.get(ContextKind::ValidValue) {
        reason.push_str(&format!(". Допустимые значения — {valid}"));
    }
    format!("{reason}\nСправка — stem-fission --help")
}

fn main() -> ExitCode {
    let lang = Language::detect();
    let args = match command(lang)
        .try_get_matches()
        .and_then(|mut matches| Cli::from_arg_matches_mut(&mut matches))
    {
        Ok(args) => args,
        Err(error) if lang == Language::Russian && error.use_stderr() => {
            eprintln!("{}", argument_error(&error));
            return ExitCode::from(2);
        }
        Err(error) => error.exit(),
    };
    if let Err(error) = run(args, lang) {
        let message = format!("{error:#}");
        if lang == Language::Russian {
            let (title, details) = lang.failure(&message);
            eprintln!("{title}\n{details}");
        } else {
            eprintln!("Error: {message}");
        }
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run(args: Cli, lang: Language) -> Result<()> {
    let seconds = lang.text("s", "с");
    let mib = lang.text("MiB", "МиБ");
    let options = Options {
        model: args.model,
        quality: args.quality,
        stems: args.stems,
        weights_dir: args.weights_dir,
        device: args.device,
    };
    let start = Instant::now();
    let mut timer = start;
    process(&options, &args.songs, &args.output_dir, &mut |event| {
        match event {
            Progress::Device(name) => eprintln!("{name}"),
            Progress::Weights {
                name,
                done,
                size,
                download,
            } if done == 0 || download && (done == size || done % (32 << 20) == 0) => {
                let verb = if download {
                    lang.text("Downloading", "Загрузка")
                } else {
                    lang.text("Verifying", "Проверка")
                };
                eprintln!("{verb} {name}  {} / {} {mib}", done >> 20, size >> 20);
            }
            Progress::File(p) => {
                timer = Instant::now();
                eprintln!("{} {}", lang.text("Separating", "Обработка"), p.display());
            }
            Progress::Chunk { done, total } if done > 0 => {
                eprintln!(
                    "  {done}/{total}  {:.3} {seconds}",
                    timer.elapsed().as_secs_f32()
                )
            }
            Progress::Saved(path) => println!("{}", path.display()),
            _ => {}
        }
        Ok(())
    })?;
    eprintln!(
        "{} {:.3} {seconds}",
        lang.text("Total", "Всего"),
        start.elapsed().as_secs_f32()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_help_pages_list_the_same_options() {
        for lang in [Language::Russian, Language::English] {
            let mut cmd = command(lang);
            let help = cmd.render_help().to_string();
            assert!(help.contains(lang.text("Separate music", "Разделение аудио")));
            for flag in cmd.get_arguments().filter_map(|arg| arg.get_long()) {
                assert!(help.contains(&format!("--{flag}")), "{flag}");
            }
            let matches = command(lang)
                .try_get_matches_from([
                    "stem-fission",
                    "a.wav",
                    "--stems",
                    "bass,vocals",
                    "--device",
                    "cuda:1",
                ])
                .unwrap();
            let args = Cli::from_arg_matches(&matches).unwrap();
            assert_eq!(args.stems, [Stem::Bass, Stem::Vocals]);
            assert_eq!(args.device, 1);
        }
    }

    #[test]
    fn invalid_arguments_preserve_user_input() {
        let error = command(Language::Russian)
            .try_get_matches_from(["stem-fission", "a.wav", "--model", "not-a-model"])
            .unwrap_err();
        let explanation = argument_error(&error);
        for term in ["--model", "not-a-model", "v1-Large", "--help"] {
            assert!(explanation.contains(term), "{explanation}");
        }
    }
}
