use super::Language;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};
use stem_fission_core::{Options, Progress, Stem, process};

pub fn stem_name(stem: Stem, lang: Language) -> &'static str {
    match stem {
        Stem::Vocals => lang.text("Vocals", "Вокал"),
        Stem::Drums => lang.text("Drums", "Ударные"),
        Stem::Bass => lang.text("Bass", "Бас"),
        Stem::Other => lang.text("Other", "Остальное"),
        Stem::Reverb => lang.text("Reverb", "Реверберация"),
    }
}

#[derive(Default)]
pub enum Run {
    #[default]
    Idle,
    Running(Job),
    Cancelled,
    Failed(String),
    Done(Duration),
}

pub struct Job {
    updates: mpsc::Receiver<Result<Progress, String>>,
    cancelled: Arc<AtomicBool>,
    count: usize,
    pub started: Instant,
    pub file: usize,
    progress: Option<Progress>,
    chunk: (usize, usize),
    pub fraction: f32,
}

impl Run {
    pub fn start(options: Options, files: Vec<PathBuf>, dir: PathBuf) -> Self {
        let (tx, updates) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let stop = cancelled.clone();
        let count = files.len();
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(|| {
                process(&options, &files, &dir, &mut |event| {
                    anyhow::ensure!(!stop.load(Ordering::Relaxed), "Cancelled");
                    if let Progress::Weights { done, size, .. } = event
                        && done != size
                        && done % (8 << 20) != 0
                    {
                        return Ok(());
                    }
                    tx.send(Ok(event))?;
                    Ok(())
                })
            })
            .unwrap_or_else(|_| Err(anyhow::anyhow!("CUDA processing failed")));
            if let Err(error) = result {
                let _ = tx.send(Err(format!("{error:#}")));
            }
        });
        Self::Running(Job {
            updates,
            cancelled,
            count,
            started: Instant::now(),
            file: 0,
            progress: None,
            chunk: (0, 0),
            fraction: 0.,
        })
    }

    pub fn running(&self) -> bool {
        matches!(self, Self::Running(_))
    }

    pub fn cancel(&self) {
        if let Self::Running(job) = self {
            job.cancelled.store(true, Ordering::Relaxed);
        }
    }

    pub fn poll(&mut self) {
        let Self::Running(job) = self else { return };
        loop {
            match job.updates.try_recv() {
                Ok(Ok(event)) => job.update(event),
                Ok(Err(message)) => {
                    *self = if job.cancelling() {
                        Self::Cancelled
                    } else {
                        Self::Failed(message)
                    };
                    return;
                }
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => {
                    *self = Self::Done(job.started.elapsed());
                    return;
                }
            }
        }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

impl Job {
    pub fn cancelling(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    fn update(&mut self, event: Progress) {
        match event {
            Progress::Weights { done, size, .. } => self.fraction = done as f32 / size as f32,
            Progress::Loading(_) | Progress::Device(_) => self.fraction = 0.,
            Progress::File(_) => {
                self.file += 1;
                self.fraction = (self.file - 1) as f32 / self.count as f32;
            }
            Progress::Chunk { done, total } => {
                self.fraction =
                    (self.file as f32 - 1. + done as f32 / total as f32) / self.count as f32;
                self.chunk = (done, total);
            }
            Progress::Pass { .. } | Progress::Saved(_) => {}
        }
        self.progress = Some(event);
    }

    // Keep progress as data so changing the language never interrupts a running job.
    pub fn labels(&self, lang: Language) -> (String, String) {
        if self.cancelling() {
            return (lang.text("Stopping", "Остановка").into(), String::new());
        }
        let of = lang.text("of", "из");
        let Some(event) = &self.progress else {
            return (
                lang.text("Preparing CUDA", "Подготовка CUDA").into(),
                String::new(),
            );
        };
        match event {
            Progress::Weights {
                name,
                done,
                size,
                download,
            } => {
                let task = match (name.ends_with(".zip"), download) {
                    (true, true) => {
                        lang.text("Downloading CUDA libraries", "Загрузка библиотек CUDA")
                    }
                    (true, false) => {
                        lang.text("Verifying CUDA libraries", "Проверка библиотек CUDA")
                    }
                    (false, true) => lang.text("Downloading weights", "Загрузка весов"),
                    (false, false) => lang.text("Verifying weights", "Проверка весов"),
                };
                (
                    task.into(),
                    format!(
                        "{} {of} {} {}",
                        done >> 20,
                        size >> 20,
                        lang.text("MiB", "МиБ")
                    ),
                )
            }
            Progress::Loading(_) | Progress::Device(_) => (
                lang.text("Preparing model", "Подготовка модели").into(),
                String::new(),
            ),
            Progress::File(_) => (
                format!(
                    "{} {} {of} {}",
                    lang.text("Reading file", "Чтение файла"),
                    self.file,
                    self.count
                ),
                String::new(),
            ),
            Progress::Chunk { .. } | Progress::Pass { .. } | Progress::Saved(_) => {
                let mut title = format!(
                    "{} {} {of} {}",
                    lang.text("File", "Файл"),
                    self.file,
                    self.count
                );
                let (done, total) = self.chunk;
                if done == total {
                    return (
                        title,
                        lang.text("Saving stems", "Сохранение дорожек").into(),
                    );
                }
                title.push_str(&format!(
                    ", {} {} {of} {total}",
                    lang.text("chunk", "фрагмент"),
                    done + 1
                ));
                let detail = match event {
                    Progress::Pass { stem, step, passes } if *passes > 1 => format!(
                        "{}, {} {step} {of} {passes}",
                        stem_name(*stem, lang),
                        lang.text("pass", "проход")
                    ),
                    Progress::Pass { stem, .. } => stem_name(*stem, lang).into(),
                    _ => lang.text("Separating audio", "Разделение аудио").into(),
                };
                (title, detail)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_progress_and_cancellation() {
        let (tx, updates) = mpsc::channel();
        let mut run = Run::Running(Job {
            updates,
            count: 2,
            file: 0,
            fraction: 0.,
            started: Instant::now(),
            cancelled: Arc::default(),
            progress: None,
            chunk: (0, 0),
        });
        for event in [
            Progress::File("first.wav".into()),
            Progress::Chunk { done: 1, total: 1 },
            Progress::File("second.wav".into()),
            Progress::Chunk { done: 1, total: 2 },
            Progress::Pass {
                stem: Stem::Vocals,
                step: 2,
                passes: 3,
            },
        ] {
            tx.send(Ok(event)).unwrap();
        }
        run.poll();
        let Run::Running(job) = &run else {
            panic!("queue ended early")
        };
        assert_eq!(job.fraction, 0.75);
        assert_eq!(
            job.labels(Language::Russian),
            (
                "Файл 2 из 2, фрагмент 2 из 2".into(),
                "Вокал, проход 2 из 3".into()
            )
        );
        assert_eq!(
            job.labels(Language::English),
            (
                "File 2 of 2, chunk 2 of 2".into(),
                "Vocals, pass 2 of 3".into()
            )
        );

        run.cancel();
        tx.send(Err("cancelled".into())).unwrap();
        run.poll();
        assert!(matches!(run, Run::Cancelled));
    }
}
