use super::{
    FORMATS, Language, Studio,
    art::*,
    job::{Run, stem_name},
};
use gpui::{
    ClipboardItem, Context, Div, ExternalPaths, FontWeight, KeyDownEvent, Stateful, Window, div,
    prelude::*, px, relative, rgb,
};
use stem_fission_core::{Model, Quality, Stem};

const BG: u32 = 0x101116;
const PANEL: u32 = 0x191a21;
const TILE: u32 = 0x21222b;
const HOVER: u32 = 0x2a2b36;
const EDGE: u32 = 0x323340;
const TEXT: u32 = 0xf3f3fa;
const SUB: u32 = 0xa5a7bc;
const LAVENDER: u32 = 0xbeadff;
const MINT: u32 = 0x77ddbf;
const RED: u32 = 0xff9796;
const DOCK: f32 = 364.;

fn row() -> Div {
    div().flex().flex_row().items_center()
}
fn col() -> Div {
    div().flex().flex_col()
}

fn heading(label: &'static str, size: f32) -> Div {
    div()
        .text_size(px(size))
        .font_weight(FontWeight::SEMIBOLD)
        .child(label)
}

fn secondary() -> Div {
    div().text_size(px(13.)).text_color(rgb(SUB))
}

fn tag(label: impl Into<gpui::SharedString>) -> Div {
    div()
        .flex_none()
        .px(px(8.))
        .py(px(3.))
        .rounded(px(5.))
        .text_size(px(12.))
        .font_weight(FontWeight::MEDIUM)
        .bg(rgb(0x282933))
        .text_color(rgb(0xc8cadb))
        .child(label.into())
}

fn metric(label: &'static str, value: impl ToString) -> Div {
    row().gap(px(8.)).child(secondary().child(label)).child(
        div()
            .text_size(px(14.))
            .font_weight(FontWeight::SEMIBOLD)
            .child(value.to_string()),
    )
}

fn action(id: &'static str, enabled: bool) -> Stateful<Div> {
    row()
        .id(id)
        .justify_center()
        .gap(px(8.))
        .rounded(px(8.))
        .px(px(12.))
        .h(px(34.))
        .text_size(px(14.))
        .font_weight(FontWeight::MEDIUM)
        .when(enabled, |s| s.cursor_pointer().hover(|s| s.bg(rgb(HOVER))))
        .when(!enabled, |s| s.opacity(0.55))
}

fn stem_color(stem: Stem) -> u32 {
    match stem {
        Stem::Vocals => LAVENDER,
        Stem::Drums => 0xff9d88,
        Stem::Bass => 0x7dbaff,
        Stem::Other => MINT,
        Stem::Reverb => 0x75d4ed,
    }
}

impl Studio {
    fn header(&self, cx: &mut Context<Self>) -> Div {
        let enabled = !self.run.running();
        let logo = row().gap(px(3.)).children(
            [
                (12., 0x9290ff),
                (24., 0xa39aff),
                (33., 0xb29fff),
                (18., 0xd396ff),
                (10., 0xf498d8),
            ]
            .into_iter()
            .map(|(h, c)| div().w(px(4.)).h(px(h)).rounded_full().bg(rgb(c))),
        );
        let gpu = self
            .gpu
            .as_deref()
            .map(|name| name.trim_start_matches("NVIDIA GeForce "))
            .unwrap_or(self.lang.text("CUDA unavailable", "CUDA недоступна"));
        row()
            .h(px(72.))
            .flex_none()
            .px(px(28.))
            .gap(px(14.))
            .border_b_1()
            .border_color(rgb(EDGE))
            .child(logo)
            .child(heading("Stem Fission", 22.))
            .child(div().flex_1())
            .child(
                secondary()
                    .when(self.gpu.is_none(), |s| s.text_color(rgb(RED)))
                    .child(gpu.to_owned()),
            )
            .child(div().w(px(1.)).h(px(20.)).ml(px(10.)).bg(rgb(EDGE)))
            .child(
                action("weights", enabled)
                    .child(icon(WEIGHTS, 18., SUB))
                    .child(self.lang.text("Weights folder", "Папка весов"))
                    .when(enabled, |s| {
                        s.on_click(cx.listener(|this, _, window, cx| {
                            this.folder(true, window);
                            cx.notify();
                        }))
                    }),
            )
            .child(
                action("language", true)
                    .text_color(rgb(LAVENDER))
                    .child(self.lang.text("Русский", "English"))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.lang = match this.lang {
                            Language::English => Language::Russian,
                            Language::Russian => Language::English,
                        };
                        cx.notify();
                    })),
            )
    }

    fn add_button(&self, prominent: bool, cx: &mut Context<Self>) -> Stateful<Div> {
        let enabled = !self.run.running();
        action("choose", enabled)
            .when(prominent, |s| {
                s.h(px(44.))
                    .px(px(21.))
                    .bg(rgb(LAVENDER))
                    .text_color(rgb(BG))
                    .font_weight(FontWeight::SEMIBOLD)
                    .hover(|s| s.bg(rgb(0xd0c3ff)))
            })
            .when(!prominent, |s| s.bg(rgb(TILE)).text_color(rgb(LAVENDER)))
            .child(icon(PLUS, 18., if prominent { BG } else { LAVENDER }))
            .child(if prominent {
                self.lang.text("Choose files", "Выбрать файлы")
            } else {
                self.lang.text("Add", "Добавить")
            })
            .when(enabled, |s| {
                s.on_click(cx.listener(|this, _, window, cx| {
                    this.choose(window);
                    cx.notify();
                }))
            })
    }

    fn queue(&self, cx: &mut Context<Self>) -> Div {
        let enabled = !self.run.running();
        let empty = self.files.is_empty();
        let header = row()
            .h(px(36.))
            .flex_none()
            .gap(px(10.))
            .child(heading(self.lang.text("Audio files", "Аудиофайлы"), 21.))
            .when(!empty, |s| {
                s.child(
                    secondary()
                        .px(px(9.))
                        .py(px(2.))
                        .rounded(px(7.))
                        .bg(rgb(TILE))
                        .child(self.files.len().to_string()),
                )
                .child(div().flex_1())
                .child(
                    action("clear", enabled)
                        .text_color(rgb(SUB))
                        .child(self.lang.text("Clear", "Очистить"))
                        .when(enabled, |s| {
                            s.on_click(cx.listener(|this, _, _, cx| {
                                this.files.clear();
                                this.run = Run::Idle;
                                cx.notify();
                            }))
                        }),
                )
                .child(self.add_button(false, cx))
            });
        let target = col()
            .flex_1()
            .min_h_0()
            .rounded(px(16.))
            .overflow_hidden()
            .border_1()
            .border_color(rgb(EDGE))
            .bg(rgb(0x171820))
            .when(enabled, |s| {
                s.drag_over::<ExternalPaths>(|s, _, _, _| {
                    s.bg(rgb(0x272437)).border_color(rgb(LAVENDER))
                })
            });
        let files = if empty {
            target
                .border_color(rgb(0x403b55))
                .items_center()
                .justify_center()
                .px(px(26.))
                .py(px(18.))
                .child(waveform())
                .child(
                    heading(
                        self.lang
                            .text("Drop audio files here", "Перетащите аудио сюда"),
                        22.,
                    )
                    .mt(px(12.)),
                )
                .child(
                    row()
                        .mt(px(13.))
                        .gap(px(7.))
                        .children(FORMATS.iter().map(|name| tag(name.to_uppercase()))),
                )
                .child(row().mt(px(24.)).child(self.add_button(true, cx)))
        } else {
            target.child(col().id("files").size_full().overflow_y_scroll().children(
                self.files.iter().enumerate().map(|(i, f)| {
                    let done = matches!(self.run, Run::Done(_))
                        || matches!(&self.run, Run::Running(j) if j.file > i+1);
                    let active = matches!(&self.run, Run::Running(j) if j.file == i+1);
                    let name = f
                        .path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned();
                    let format = f
                        .path
                        .extension()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_uppercase();
                    let size = format!(
                        "{:.2} {}",
                        f.bytes as f64 / 1048576.,
                        self.lang.text("MiB", "МиБ")
                    );
                    row()
                        .gap(px(14.))
                        .px(px(16.))
                        .h(px(70.))
                        .flex_none()
                        .when(i > 0, |s| s.border_t_1().border_color(rgb(EDGE)))
                        .when(active, |s| {
                            s.bg(rgb(0x282537)).when(i == 0, |s| s.rounded_t(px(15.)))
                        })
                        .child(
                            row()
                                .flex_none()
                                .size(px(38.))
                                .justify_center()
                                .bg(rgb(0x302b42))
                                .rounded(px(10.))
                                .child(icon(AUDIO, 22., LAVENDER)),
                        )
                        .child(
                            col()
                                .flex_1()
                                .min_w_0()
                                .gap(px(3.))
                                .child(div().font_weight(FontWeight::MEDIUM).truncate().child(name))
                                .child(secondary().child(size)),
                        )
                        .when(!format.is_empty() && format.len() <= 6, |s| {
                            s.child(tag(format))
                        })
                        .when(done, |s| s.child(icon(CHECK, 20., MINT)))
                        .when(active, |s| {
                            s.child(
                                secondary()
                                    .text_color(rgb(LAVENDER))
                                    .child(self.lang.text("Processing", "В работе")),
                            )
                        })
                        .when(enabled, |s| {
                            s.child(
                                row()
                                    .id(("remove", i))
                                    .size(px(32.))
                                    .rounded(px(6.))
                                    .cursor_pointer()
                                    .justify_center()
                                    .hover(|s| s.bg(rgb(HOVER)))
                                    .child(icon(X, 17., SUB))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.files.remove(i);
                                        this.run = Run::Idle;
                                        cx.notify();
                                    })),
                            )
                        })
                }),
            ))
        };
        let output = col()
            .gap(px(10.))
            .flex_none()
            .child(
                row()
                    .justify_between()
                    .child(heading(
                        self.lang.text("Output folder", "Папка результата"),
                        16.,
                    ))
                    .child(tag("WAV Float32")),
            )
            .child(
                row()
                    .id("output")
                    .h(px(46.))
                    .gap(px(12.))
                    .px(px(14.))
                    .rounded(px(9.))
                    .bg(rgb(PANEL))
                    .border_1()
                    .border_color(rgb(EDGE))
                    .child(icon(FOLDER, 20., LAVENDER))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .child(self.out.display().to_string()),
                    )
                    .child(icon(EDIT, 16., SUB))
                    .when(enabled, |s| {
                        s.cursor_pointer()
                            .hover(|s| s.bg(rgb(TILE)))
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.folder(false, window);
                                cx.notify();
                            }))
                    }),
            );
        col()
            .flex_1()
            .min_w_0()
            .p(px(28.))
            .gap(px(20.))
            .child(header)
            .child(files)
            .child(output)
    }

    fn settings(&self, compact: bool, cx: &mut Context<Self>) -> Stateful<Div> {
        let space = if compact { px(5.) } else { px(9.) };
        let enabled = !self.run.running();
        let model = self.options.model;
        let models = col()
            .gap(space)
            .child(
                heading(self.lang.text("Model", "Модель"), 17.).mb(px(if compact {
                    0.
                } else {
                    4.
                })),
            )
            .children(
                [
                    (
                        Model::Large,
                        "Large",
                        self.lang
                            .text("Detailed stem separation", "Детальное разделение"),
                    ),
                    (
                        Model::Small,
                        "Small",
                        self.lang.text("Faster processing", "Быстрая обработка"),
                    ),
                    (
                        Model::Dereverb,
                        "Dereverb",
                        self.lang
                            .text("Separate vocals and reverb", "Вокал и реверберация"),
                    ),
                ]
                .into_iter()
                .enumerate()
                .map(|(i, (value, title, details))| {
                    let active = model == value;
                    row()
                        .id(("model", i))
                        .px(px(15.))
                        .h(px(if compact { 50. } else { 63. }))
                        .gap(px(13.))
                        .rounded(px(11.))
                        .bg(rgb(if active { 0x302b42 } else { TILE }))
                        .border_1()
                        .border_color(rgb(if active { 0xa08be6 } else { EDGE }))
                        .child(
                            col()
                                .flex_1()
                                .gap(px(1.))
                                .child(heading(title, 16.))
                                .child(secondary().child(details)),
                        )
                        .when(active, |s| s.child(icon(CHECK, 20., LAVENDER)))
                        .when(enabled && !active, |s| {
                            s.cursor_pointer()
                                .hover(|s| s.bg(rgb(HOVER)))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.set_model(value);
                                    cx.notify();
                                }))
                        })
                }),
            );
        let quality = self
            .options
            .quality
            .unwrap_or_else(|| model.default_quality());
        let passes = if model == Model::Large && quality != Quality::Medium {
            3
        } else {
            1
        };
        let overlap = if quality == Quality::Highest { 75 } else { 50 };
        let levels = [
            (Quality::Medium, self.lang.text("Medium", "Среднее")),
            (Quality::High, self.lang.text("High", "Высокое")),
            (Quality::Highest, self.lang.text("Highest", "Максимум")),
        ];
        let segment = row()
            .h(px(if compact { 36. } else { 42. }))
            .p(px(4.))
            .gap(px(3.))
            .rounded(px(10.))
            .bg(rgb(BG))
            .children(
                levels
                    .into_iter()
                    .enumerate()
                    .filter(|(_, (q, _))| model == Model::Large || *q != Quality::High)
                    .map(|(i, (q, label))| {
                        let active = q == quality;
                        row()
                            .id(("quality", i))
                            .justify_center()
                            .h_full()
                            .flex_1()
                            .rounded(px(7.))
                            .text_size(px(13.))
                            .text_color(rgb(if active { TEXT } else { SUB }))
                            .child(label)
                            .when(active, |s| {
                                s.bg(rgb(0x403957)).font_weight(FontWeight::SEMIBOLD)
                            })
                            .when(enabled && !active, |s| {
                                s.cursor_pointer()
                                    .hover(|s| s.bg(rgb(TILE)))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.options.quality = Some(q);
                                        this.run = Run::Idle;
                                        cx.notify();
                                    }))
                            })
                    }),
            );
        let quality = col()
            .gap(space)
            .child(heading(self.lang.text("Quality", "Качество"), 17.))
            .child(segment)
            .child(
                row()
                    .justify_between()
                    .px(px(3.))
                    .child(metric(self.lang.text("Passes", "Проходы"), passes))
                    .child(metric(
                        self.lang.text("Overlap", "Перекрытие"),
                        format!("{overlap}%"),
                    )),
            );
        let all = model.stems();
        let full = self.options.stems.len() == all.len();
        let stems = col()
            .gap(space)
            .child(
                row()
                    .justify_between()
                    .child(heading(self.lang.text("Stems", "Дорожки"), 17.))
                    .child(
                        action("all", enabled)
                            .h(px(28.))
                            .px(px(5.))
                            .text_size(px(13.))
                            .text_color(rgb(LAVENDER))
                            .child(if full {
                                self.lang.text("Deselect all", "Снять все")
                            } else {
                                self.lang.text("Select all", "Выбрать все")
                            })
                            .when(enabled, |s| {
                                s.on_click(cx.listener(move |this, _, _, cx| {
                                    this.options.stems =
                                        if full { Vec::new() } else { all.to_vec() };
                                    this.run = Run::Idle;
                                    cx.notify();
                                }))
                            }),
                    ),
            )
            .children(all.chunks(2).map(|pair| {
                row().gap(px(9.)).children(pair.iter().copied().map(|stem| {
                    let selected = self.options.stems.contains(&stem);
                    let color = stem_color(stem);
                    row()
                        .id(stem.name())
                        .h(px(if compact { 36. } else { 42. }))
                        .flex_1()
                        .px(px(10.))
                        .gap(px(8.))
                        .rounded(px(9.))
                        .bg(rgb(TILE))
                        .border_1()
                        .border_color(rgb(EDGE))
                        .text_size(px(14.))
                        .child(
                            row()
                                .size(px(16.))
                                .rounded(px(4.))
                                .flex_none()
                                .justify_center()
                                .when(selected, |s| s.bg(rgb(color)).child(icon(CHECK, 13., BG)))
                                .when(!selected, |s| s.border_1().border_color(rgb(0x78798c))),
                        )
                        .child(stem_name(stem, self.lang))
                        .when(!selected, |s| s.text_color(rgb(SUB)))
                        .when(enabled, |s| {
                            s.cursor_pointer()
                                .hover(|s| s.bg(rgb(HOVER)))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if selected {
                                        this.options.stems.retain(|&s| s != stem);
                                    } else {
                                        this.options.stems.push(stem);
                                    }
                                    this.run = Run::Idle;
                                    cx.notify();
                                }))
                        })
                }))
            }));
        col()
            .id("options")
            .w(px(DOCK))
            .flex_none()
            .overflow_y_scroll()
            .border_l_1()
            .border_color(rgb(EDGE))
            .bg(rgb(PANEL))
            .child(
                col()
                    .px(px(26.))
                    .py(px(if compact { 14. } else { 26. }))
                    .gap(px(if compact { 12. } else { 24. }))
                    .flex_none()
                    .child(models)
                    .child(quality)
                    .child(stems)
                    .when(!enabled, |s| s.opacity(0.75)),
            )
    }

    fn footer(&self, cx: &mut Context<Self>) -> Div {
        let status = match &self.run {
            Run::Running(job) => {
                let elapsed = job.started.elapsed().as_secs();
                let (message, detail) = job.labels(self.lang);
                col()
                    .gap(px(3.))
                    .child(
                        row()
                            .gap(px(8.))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .font_weight(FontWeight::MEDIUM)
                                    .truncate()
                                    .child(message),
                            )
                            .child(secondary().child(format!("{:.0}%", job.fraction * 100.)))
                            .child(icon(TIMER, 15., SUB))
                            .child(secondary().child(format!(
                                "{}:{:02}",
                                elapsed / 60,
                                elapsed % 60
                            ))),
                    )
                    .when(!detail.is_empty(), |s| {
                        s.child(secondary().truncate().child(detail))
                    })
                    .child(
                        div()
                            .mt(px(4.))
                            .w_full()
                            .h(px(5.))
                            .rounded_full()
                            .bg(rgb(EDGE))
                            .child(
                                div()
                                    .h_full()
                                    .rounded_full()
                                    .bg(rgb(LAVENDER))
                                    .w(relative(job.fraction)),
                            ),
                    )
            }
            Run::Done(elapsed) => row()
                .gap(px(10.))
                .child(icon(CHECK, 20., MINT))
                .child(format!(
                    "{} {:.1} {}",
                    self.lang.text("Completed in", "Готово за"),
                    elapsed.as_secs_f32(),
                    self.lang.text("s", "с")
                )),
            Run::Failed(message) => {
                let (title, details) = self.lang.failure(message);
                row()
                    .gap(px(10.))
                    .child(icon(WARNING, 19., RED))
                    .child(
                        col()
                            .flex_1()
                            .min_w_0()
                            .gap(px(2.))
                            .child(div().truncate().text_color(rgb(RED)).child(title))
                            .child(secondary().truncate().child(details.to_owned())),
                    )
                    .child(
                        action("copy", true)
                            .child(icon(COPY, 16., SUB))
                            .child(self.lang.text("Copy", "Копировать"))
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Run::Failed(msg) = &this.run {
                                    cx.write_to_clipboard(ClipboardItem::new_string(msg.clone()));
                                }
                            })),
                    )
            }
            Run::Cancelled => secondary().child(
                self.lang
                    .text("Processing stopped", "Обработка остановлена"),
            ),
            Run::Idle if self.gpu.is_none() => row()
                .gap(px(8.))
                .child(icon(WARNING, 19., RED))
                .child(self.lang.text(
                    "Check your GPU and NVIDIA driver",
                    "Проверьте видеокарту и драйвер NVIDIA",
                )),
            Run::Idle if self.files.is_empty() => row()
                .gap(px(10.))
                .text_color(rgb(SUB))
                .child(
                    div()
                        .text_size(px(12.))
                        .py(px(3.))
                        .px(px(8.))
                        .border_1()
                        .border_color(rgb(EDGE))
                        .rounded(px(5.))
                        .child("Ctrl + O"),
                )
                .child(self.lang.text("Add audio files", "Добавить аудиофайлы")),
            Run::Idle if self.options.stems.is_empty() => secondary().text_color(rgb(RED)).child(
                self.lang
                    .text("Select at least one stem", "Выберите хотя бы одну дорожку"),
            ),
            Run::Idle => row()
                .gap(px(28.))
                .child(metric(
                    self.lang.text("Files in queue", "Файлов в очереди"),
                    self.files.len(),
                ))
                .child(metric(
                    self.lang.text("Stems per file", "Дорожек на файл"),
                    self.options.stems.len(),
                )),
        };
        let (label, arrow, bg, enabled) = match &self.run {
            Run::Running(job) => (
                self.lang.text("Stop", "Остановить"),
                None,
                RED,
                !job.cancelling(),
            ),
            Run::Done(_) => (
                self.lang.text("Open folder", "Открыть папку"),
                Some(OPEN),
                MINT,
                true,
            ),
            _ => (
                self.lang.text("Separate", "Разделить"),
                Some(ARROW),
                LAVENDER,
                self.ready(),
            ),
        };
        let ink = if enabled { BG } else { SUB };
        row()
            .h(px(88.))
            .flex_none()
            .border_t_1()
            .border_color(rgb(EDGE))
            .bg(rgb(0x16171e))
            .child(status.flex_1().min_w_0().mx(px(28.)))
            .child(
                action("primary", enabled)
                    .mx(px(26.))
                    .w(px(DOCK - 52.))
                    .h(px(48.))
                    .rounded(px(11.))
                    .flex_none()
                    .text_size(px(16.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(ink))
                    .bg(rgb(if enabled { bg } else { 0x383949 }))
                    .when(self.run.running(), |s| {
                        s.child(div().size(px(12.)).rounded(px(2.5)).bg(rgb(ink)))
                    })
                    .child(label)
                    .when_some(arrow, |s, path| s.child(icon(path, 20., ink)))
                    .when(enabled, |s| {
                        s.hover(move |s| {
                            s.bg(rgb(match bg {
                                RED => 0xffafad,
                                MINT => 0x92e9d1,
                                _ => 0xd4caff,
                            }))
                        })
                        .on_click(cx.listener(|this, _, _, cx| this.primary(cx)))
                    }),
            )
    }
}

impl Render for Studio {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let compact = window.viewport_size().height < px(742.);
        col()
            .size_full()
            .track_focus(&self.focus)
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .text_size(px(14.))
            .when(cfg!(windows), |s| s.font_family("Segoe UI"))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                this.add(paths.paths().iter().cloned());
                cx.notify();
            }))
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                let key = &event.keystroke;
                match key.key.as_str() {
                    "o" if key.modifiers.control && !this.run.running() => {
                        this.choose(window);
                        cx.notify();
                    }
                    "enter" if !this.run.running() && !event.is_held => this.primary(cx),
                    "escape" if this.run.running() => this.primary(cx),
                    _ => {}
                }
            }))
            .child(self.header(cx).when(compact, |s| s.h(px(60.))))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .child(self.queue(cx))
                    .child(self.settings(compact, cx)),
            )
            .child(self.footer(cx).when(compact, |s| s.h(px(72.))))
    }
}
