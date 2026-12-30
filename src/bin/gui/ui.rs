use super::{
    FORMATS, Field, Language, Studio,
    art::*,
    job::{Run, stem_name},
};
use gpui::{
    ClipboardItem, Context, Div, ExternalPaths, FontWeight, KeyDownEvent, Stateful, Window, div,
    prelude::*, px, relative, rgb,
};
use stem_fission_core::{Model, Stem, Tta};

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

struct Help(&'static str);

impl Render for Help {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .w(px(288.))
            .p(px(12.))
            .bg(rgb(TILE))
            .rounded(px(7.))
            .border_1()
            .border_color(rgb(EDGE))
            .shadow_md()
            .when(cfg!(windows), |s| s.font_family("Segoe UI"))
            .text_size(px(13.))
            .line_height(px(18.))
            .text_color(rgb(TEXT))
            .child(self.0)
    }
}

fn explain(text: &'static str) -> impl Fn(&mut Window, &mut gpui::App) -> gpui::AnyView {
    move |_, cx| cx.new(|_| Help(text)).into()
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

    fn number(&self, field: Field, cx: &mut Context<Self>) -> Stateful<Div> {
        let enabled =
            !self.run.running() && (field != Field::Passes || self.options.model == Model::Large);
        let editing = self.edit.as_ref().filter(|e| e.field == field);
        let border = match editing {
            Some(e) if e.value().is_none() => RED,
            Some(_) => LAVENDER,
            None => EDGE,
        };
        let mut cell = row()
            .id(("input", field as usize))
            .w_full()
            .h(px(35.))
            .flex_none()
            .px(px(5.))
            .justify_center()
            .overflow_hidden()
            .rounded(px(6.))
            .bg(rgb(BG))
            .border_1()
            .border_color(rgb(border))
            .text_size(px(14.))
            .font_weight(FontWeight::MEDIUM)
            .when(!enabled, |s| s.opacity(0.55))
            .when(enabled, |s| {
                s.cursor_text()
                    .hover(|s| s.bg(rgb(TILE)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        if this.edit.as_ref().is_none_or(|e| e.field != field) && this.finish_edit()
                        {
                            this.begin_edit(field);
                        }
                        cx.notify();
                    }))
            });
        if let Some(edit) = editing {
            cell = cell.on_mouse_down_out(cx.listener(|this, _, _, cx| {
                this.finish_edit();
                cx.notify();
            }));
            if let Some(pos) = edit.caret {
                let (left, right) = edit.text.split_at(pos);
                cell.child(left.to_owned())
                    .child(div().w(px(1.)).h(px(15.)).bg(rgb(LAVENDER)))
                    .child(right.to_owned())
            } else {
                cell.child(div().bg(rgb(0x51417b)).child(edit.text.clone()))
            }
        } else {
            let cell = cell.child(field.display(&self.options, self.lang));
            match field {
                Field::Passes => cell.tooltip(explain(self.lang.text(
                    "Each pass refines the last result. Only Large supports multiple passes.",
                    "Каждый проход уточняет предыдущий результат. Несколько проходов доступны только у Large.",
                ))),
                Field::Overlap => cell.tooltip(explain(self.lang.text(
                    "Fraction shared by adjacent 8-second windows. On a long track, 0.99 produces about 50 times as many windows as 0.5.",
                    "Общая доля соседних окон по 8 с. На длинном треке при 0,99 получается примерно в 50 раз больше окон, чем при 0,5.",
                ))),
            }
        }
    }

    fn model_selector(&self, cx: &mut Context<Self>) -> Div {
        let models = [
            (Model::Large, "Large"),
            (Model::Small, "Small"),
            (Model::Dereverb, "Dereverb"),
        ];
        row()
            .h(px(37.))
            .p(px(3.))
            .gap(px(3.))
            .rounded(px(10.))
            .bg(rgb(BG))
            .children(models.into_iter().map(|(model, label)| {
                let active = self.options.model == model;
                row()
                    .id(("model", model as usize))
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
                    .when(!self.run.running(), |s| {
                        s.cursor_pointer()
                            .when(!active, |s| s.hover(|s| s.bg(rgb(TILE))))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.set_model(model);
                                cx.notify();
                            }))
                    })
            }))
    }

    fn settings(&self, height: gpui::Pixels, cx: &mut Context<Self>) -> Stateful<Div> {
        let compact = height < px(742.);
        let space = if compact { px(3.) } else { px(5.) };
        let enabled = !self.run.running();
        let opts = &self.options;
        let model = opts.model;
        let lang = self.lang;
        let model_hint = match model {
            Model::Large => lang.text("Detailed separation", "Детальное разделение"),
            Model::Small => lang.text("Faster processing", "Быстрая обработка"),
            Model::Dereverb => lang.text("Vocals and reverb", "Вокал и реверберация"),
        };
        let model_label = lang.text("Model", "Модель");
        let selector = self.model_selector(cx);
        let models = if height < px(670.) {
            row()
                .gap(px(5.))
                .child(heading(model_label, 14.).w(px(66.)))
                .child(selector.flex_1())
        } else {
            col()
                .gap(space)
                .child(
                    row()
                        .justify_between()
                        .child(heading(model_label, 17.))
                        .child(secondary().child(model_hint)),
                )
                .child(selector)
        };
        let overlap = self
            .edit
            .as_ref()
            .filter(|e| e.field == Field::Overlap)
            .and_then(|e| e.value())
            .unwrap_or_else(|| opts.overlap());
        let step = format!("{:.3}", 8. * (1. - overlap));
        let step = step
            .trim_end_matches('0')
            .trim_end_matches('.')
            .replace('.', lang.text(".", ","));
        let hint = format!(
            "{} {step} {}",
            lang.text("Window hop", "Шаг окна"),
            lang.text("s", "с")
        );
        let field = |label: &'static str, input| {
            col()
                .flex_1()
                .gap(space)
                .child(secondary().child(label))
                .child(input)
        };
        let separation = col()
            .gap(space)
            .child(
                row()
                    .justify_between()
                    .child(heading(lang.text("Separation", "Разделение"), 17.))
                    .child(secondary().child(hint)),
            )
            .child(
                row()
                    .gap(px(14.))
                    .child(field(
                        lang.text("Passes", "Число проходов"),
                        self.number(Field::Passes, cx),
                    ))
                    .child(field(
                        lang.text("Overlap", "Перекрытие"),
                        self.number(Field::Overlap, cx),
                    )),
            );
        let tta = opts.tta;
        let toggle = |en: &'static str, ru, help, checked, apply: fn(&mut Tta, bool)| {
            row()
                .id(en)
                .tooltip(explain(help))
                .h(px(if compact { 38. } else { 42. }))
                .rounded(px(5.))
                .gap(px(10.))
                .text_size(px(13.))
                .child(div().flex_1().child(lang.text(en, ru)))
                .child(
                    row()
                        .w(px(29.))
                        .h(px(16.))
                        .p(px(2.))
                        .rounded_full()
                        .bg(rgb(if checked { MINT } else { 0x484959 }))
                        .when(checked, |s| s.justify_end())
                        .child(div().size(px(12.)).rounded_full().bg(rgb(if checked {
                            BG
                        } else {
                            TEXT
                        }))),
                )
                .when(enabled, |s| {
                    s.cursor_pointer()
                        .hover(|s| s.bg(rgb(TILE)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if this.finish_edit() {
                                apply(&mut this.options.tta, !checked);
                                this.run = Run::Idle;
                                cx.notify();
                            }
                        }))
                })
        };
        let enhancements = col()
            .child(
                row()
                    .justify_between()
                    .mb(space)
                    .child(heading(lang.text("Enhancements", "Улучшения"), 17.))
                    .child(tag(format!(
                        "{} ×{}",
                        lang.text("Input variants", "Варианты входа"),
                        tta.count()
                    ))),
            )
            .child(toggle(
                "TTA",
                "TTA",
                lang.text(
                    "Enable both options below. The output averages three runs after restoring channel order and polarity.",
                    "Включает оба переключателя ниже. Усредняются три результата после восстановления порядка каналов и полярности.",
                ),
                tta.swap && tta.polarity,
                |tta, v| {
                    tta.swap = v;
                    tta.polarity = v;
                },
            ))
            .child(
                toggle(
                    "Swap left / right",
                    "Поменять L/R",
                    lang.text(
                        "Run an extra separation with left and right swapped. Restore the channel order before averaging.",
                        "Добавляет вариант с переставленными левым и правым каналами. Перед усреднением порядок каналов восстанавливается.",
                    ),
                    tta.swap,
                    |tta, v| tta.swap = v,
                )
                .pl(px(14.)),
            )
            .child(
                toggle(
                    "Invert polarity",
                    "Инверсия полярности",
                    lang.text(
                        "Run an extra separation with the sign reversed in both channels. Restore the sign before averaging.",
                        "Добавляет вариант с обратным знаком сигнала в обоих каналах. Перед усреднением знак восстанавливается.",
                    ),
                    tta.polarity,
                    |tta, v| tta.polarity = v,
                )
                .pl(px(14.)),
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
                        .h(px(if compact { 32. } else { 36. }))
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
                    .py(px(if compact { 14. } else { 20. }))
                    .gap(px(if compact { 18. } else { 30. }))
                    .flex_none()
                    .child(models)
                    .child(separation)
                    .child(enhancements)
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
            Run::Idle if self.edit.as_ref().is_some_and(|e| e.value().is_none()) => row()
                .gap(px(8.))
                .text_color(rgb(RED))
                .child(icon(WARNING, 19., RED))
                .child(self.edit.as_ref().unwrap().field.hint(self.lang)),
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
                if this.edit.is_some() {
                    this.edit_key(key, cx);
                    return;
                }
                match key.key.as_str() {
                    "tab" if !this.run.running() => {
                        let field = if this.options.model == Model::Large {
                            Field::Passes
                        } else {
                            Field::Overlap
                        };
                        this.begin_edit(field);
                        cx.notify();
                    }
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
                    .child(self.settings(window.viewport_size().height, cx)),
            )
            .child(self.footer(cx).when(compact, |s| s.h(px(72.))))
    }
}
