#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

mod art;
mod input;
mod job;
#[path = "../../locale.rs"]
mod locale;
mod ui;

use cudarc::driver::result as cuda;
use gpui::{
    App, Bounds, Context, FocusHandle, TitlebarOptions, Window, WindowBounds, WindowOptions,
    prelude::*, px, size,
};
use input::{Edit, Field};
use job::Run;
use locale::Language;
use rfd::FileDialog;
use std::{path::PathBuf, time::Duration};
use stem_fission_core::{Model, Options, default_weights_dir};

const FORMATS: &[&str] = &["wav", "flac", "mp3", "m4a", "ogg", "mp4"];

fn main() {
    gpui_platform::application()
        .with_quit_mode(gpui::QuitMode::LastWindowClosed)
        .run(|cx: &mut App| {
            let opening = cx.open_window(window_options(cx), |window, cx| {
                cx.new(|cx| {
                    let mut studio = Studio::new(window, cx);
                    studio.add(std::env::args_os().skip(1).map(PathBuf::from));
                    studio
                })
            });
            cx.spawn(async move |cx| {
                if let Err(error) = opening.await {
                    rfd::MessageDialog::new()
                        .set_title("Stem Fission")
                        .set_level(rfd::MessageLevel::Error)
                        .set_description(format!(
                            "{} {error:#}",
                            Language::detect()
                                .text("Could not open the window.", "Не удалось открыть окно.")
                        ))
                        .show();
                    cx.update(|cx| cx.quit());
                }
            })
            .detach();
            cx.activate(true);
        });
}

fn window_options(cx: &App) -> WindowOptions {
    let bounds = Bounds::centered(None, size(px(1120.), px(744.)), cx);
    WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        window_min_size: Some(size(px(860.), px(590.))),
        titlebar: Some(TitlebarOptions {
            title: Some("Stem Fission".into()),
            ..Default::default()
        }),
        ..Default::default()
    }
}

struct Input {
    path: PathBuf,
    bytes: u64,
}

struct Studio {
    lang: Language,
    focus: FocusHandle,
    gpu: Option<String>,
    files: Vec<Input>,
    out: PathBuf,
    options: Options,
    edit: Option<Edit>,
    run: Run,
}

impl Studio {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let gpu = if unsafe { cudarc::driver::sys::is_culib_present() } {
            cuda::init()
                .and_then(|_| cuda::device::get(0))
                .and_then(cuda::device::get_name)
                .ok()
        } else {
            None
        };
        let model = Model::default();
        Self {
            lang: Language::detect(),
            focus,
            gpu,
            files: Vec::new(),
            out: std::env::home_dir()
                .unwrap_or_default()
                .join("Music")
                .join("separated"),
            options: Options {
                model,
                stems: model.stems().to_vec(),
                ..Default::default()
            },
            edit: None,
            run: Run::Idle,
        }
    }

    fn set_model(&mut self, model: Model) {
        if self.options.model != model {
            self.edit = None;
            self.options.model = model;
            self.options.stems = model.stems().to_vec();
            self.options.passes = None;
            self.options.overlap = None;
            self.run = Run::Idle;
        }
    }

    fn add(&mut self, files: impl IntoIterator<Item = PathBuf>) {
        if self.run.running() {
            return;
        }
        for path in files {
            if let Ok(meta) = path.metadata()
                && meta.is_file()
                && !self.files.iter().any(|f| f.path == path)
            {
                self.files.push(Input {
                    path,
                    bytes: meta.len(),
                });
                self.run = Run::Idle;
            }
        }
    }

    fn choose(&mut self, window: &Window) {
        if let Some(paths) = FileDialog::new()
            .set_parent(window)
            .set_title(self.lang.text("Choose audio files", "Выберите аудиофайлы"))
            .add_filter(self.lang.text("Audio", "Аудио"), FORMATS)
            .pick_files()
        {
            self.add(paths);
        }
    }

    fn folder(&mut self, weights: bool, window: &Window) {
        let (title, dir) = if weights {
            (
                self.lang.text("Weights folder", "Папка весов"),
                self.options
                    .weights_dir
                    .clone()
                    .unwrap_or_else(default_weights_dir),
            )
        } else {
            (
                self.lang.text("Output folder", "Папка результата"),
                self.out.clone(),
            )
        };
        if let Some(path) = FileDialog::new()
            .set_parent(window)
            .set_title(title)
            .set_directory(dir)
            .pick_folder()
        {
            if weights {
                self.options.weights_dir = Some(path);
            } else {
                self.out = path;
            }
            self.run = Run::Idle;
        }
    }

    fn ready(&self) -> bool {
        !self.files.is_empty()
            && !self.options.stems.is_empty()
            && self.gpu.is_some()
            && self.edit.as_ref().is_none_or(|e| e.value().is_some())
    }

    fn primary(&mut self, cx: &mut Context<Self>) {
        match self.run {
            Run::Done(_) => cx.open_with_system(&self.out),
            Run::Running(_) => self.run.cancel(),
            _ if self.ready() => {
                self.finish_edit();
                let files = self.files.iter().map(|f| f.path.clone()).collect();
                self.run = Run::start(self.options.clone(), files, self.out.clone());
                cx.spawn(async move |this, cx| {
                    loop {
                        cx.background_executor()
                            .timer(Duration::from_millis(100))
                            .await;
                        let active = this.update(cx, |this, cx| {
                            this.run.poll();
                            cx.notify();
                            this.run.running()
                        });
                        if active.ok() != Some(true) {
                            break;
                        }
                    }
                })
                .detach();
            }
            _ => {}
        }
        cx.notify();
    }
}
