use super::{
    FORMATS, Field, Language, Studio,
    art::*,
    job::{Run, stem_name},
};
use gpui::{
    ClipboardItem, Context, Div, ExternalPaths, FontWeight, KeyDownEvent, Role, SharedString,
    Stateful, Window, div, prelude::*, px, relative, rgb,
};
use stem_fission_core::{Model, Tta};

const BG: u32 = 0x151719;
const PANEL: u32 = 0x1e2023;
const CONTROL: u32 = 0x2a2d31;
const HOVER: u32 = 0x34383d;
const EDGE: u32 = 0x36393d;
const OUTLINE: u32 = 0x696e74;
const TEXT: u32 = 0xeff0f1;
const SUB: u32 = 0xa6abb1;
const ACCENT: u32 = 0x8ddac2;
const ACCENT_HOVER: u32 = 0xa4e5d1;
const SELECTED: u32 = 0x253c36;
const RED: u32 = 0xff9990;
const DOCK: f32 = 348.;
const INSET: f32 = 22.;
const FILE_HEIGHT: f32 = 42.;

fn row() -> Div {
    div().flex().flex_row().items_center()
}
fn col() -> Div {
    div().flex().flex_col()
}

struct Help(SharedString);

impl Render for Help {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .max_w(px(360.))
            .px(px(12.))
            .py(px(8.))
            .bg(rgb(CONTROL))
            .rounded(px(4.))
            .border_1()
            .border_color(rgb(OUTLINE))
            .when(cfg!(windows), |s| s.font_family("Segoe UI"))
            .text_size(px(13.))
            .line_height(px(18.))
            .text_color(rgb(TEXT))
            // Let long Windows paths wrap between folder names.
            .child(self.0.replace('\\', "\\\u{200b}"))
    }
}

fn explain(text: impl Into<SharedString>) -> impl Fn(&mut Window, &mut gpui::App) -> gpui::AnyView {
    let text = text.into();
    move |_, cx| cx.new(|_| Help(text.clone())).into()
}

fn heading(label: &'static str) -> Div {
    div()
        .text_size(px(15.))
        .font_weight(FontWeight::SEMIBOLD)
        .child(label)
}

fn secondary() -> Div {
    div().text_size(px(13.)).text_color(rgb(SUB))
}

fn metric(label: &'static str, value: impl ToString) -> Div {
    row().gap(px(6.)).child(secondary().child(label)).child(
        div()
            .font_weight(FontWeight::SEMIBOLD)
            .child(value.to_string()),
    )
}

fn button(label: &'static str) -> Div {
    row()
        .flex_none()
        .justify_center()
        .gap(px(7.))
        .rounded(px(5.))
        .px(px(10.))
        .h(px(32.))
        .text_size(px(13.))
        .font_weight(FontWeight::MEDIUM)
        .child(label)
}

fn action(id: &'static str, label: &'static str, enabled: bool) -> Stateful<Div> {
    button(label)
        .id(id)
        .role(Role::Button)
        .aria_label(label)
        .when(enabled, |s| s.cursor_pointer().hover(|s| s.bg(rgb(HOVER))))
        .when(!enabled, |s| s.opacity(0.55))
}

impl Studio {
    fn header(&self, cx: &mut Context<Self>) -> Div {
        let enabled = !self.run.running();
        let gpu = self
            .gpu
            .as_deref()
            .map(|name| name.trim_start_matches("NVIDIA GeForce "))
            .unwrap_or(self.lang.text("CUDA unavailable", "CUDA недоступна"));
        row()
            .h(px(52.))
            .flex_none()
            .pl(px(INSET))
            .pr(px(INSET - 10.))
            .gap(px(10.))
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(EDGE))
            .child(icon(AUDIO, 22., ACCENT))
            .child(heading("Stem Fission").text_size(px(16.)))
            .child(div().flex_1())
            .child(
                secondary()
                    .truncate()
                    .when(self.gpu.is_none(), |s| s.text_color(rgb(RED)))
                    .child(gpu.to_owned()),
            )
            .child(div().w(px(1.)).h(px(16.)).ml(px(10.)).bg(rgb(OUTLINE)))
            .child(
                action(
                    "weights",
                    self.lang.text("Weights folder", "Папка весов"),
                    enabled,
                )
                .flex_row_reverse()
                .child(icon(WEIGHTS, 16., SUB))
                .when(enabled, |s| {
                    s.on_click(cx.listener(|this, _, window, cx| {
                        this.folder(true, window);
                        cx.notify();
                    }))
                }),
            )
            .child(
                action("language", self.lang.text("Русский", "English"), true).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.lang = match this.lang {
                            Language::English => Language::Russian,
                            Language::Russian => Language::English,
                        };
                        cx.notify();
                    }),
                ),
            )
    }

    fn add_button(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let enabled = !self.run.running();
        let empty = self.files.is_empty();
        let label = if empty {
            self.lang.text("Choose files", "Выбрать файлы")
        } else {
            self.lang.text("Add", "Добавить")
        };
        let button = action("choose", label, enabled)
            .aria_keyshortcuts("Ctrl+O")
            .when(enabled, |s| {
                s.on_click(cx.listener(|this, _, window, cx| {
                    this.choose(window);
                    cx.notify();
                }))
            });
        if empty {
            button
                .h(px(38.))
                .px(px(16.))
                .gap(px(14.))
                .bg(rgb(ACCENT))
                .text_color(rgb(BG))
                .text_size(px(14.))
                .font_weight(FontWeight::SEMIBOLD)
                .hover(|s| s.bg(rgb(ACCENT_HOVER)))
                .child(
                    div()
                        .border_l_1()
                        .border_color(rgb(0x609e8b))
                        .pl(px(14.))
                        .text_size(px(13.))
                        .font_weight(FontWeight::NORMAL)
                        .text_color(rgb(0x23473e))
                        .child("Ctrl+O"),
                )
        } else {
            button
                .bg(rgb(CONTROL))
                .flex_row_reverse()
                .child(icon(PLUS, 16., TEXT))
        }
    }

    fn queue(&self, cx: &mut Context<Self>) -> Div {
        let enabled = !self.run.running();
        let target = col()
            .flex_1()
            .min_h_0()
            .overflow_hidden()
            .when(enabled, |s| {
                s.drag_over::<ExternalPaths>(|s, _, _, _| s.bg(rgb(SELECTED)))
            });
        if self.files.is_empty() {
            return target
                .items_center()
                .justify_center()
                .child(icon(AUDIO_FILE, 44., SUB))
                .child(
                    heading(
                        self.lang
                            .text("Drop audio files here", "Перетащите аудио сюда"),
                    )
                    .text_size(px(18.))
                    .line_height(px(24.))
                    .mt(px(16.)),
                )
                .child(
                    secondary()
                        .mt(px(6.))
                        .child(FORMATS.join("   ").to_uppercase()),
                )
                .child(row().mt(px(20.)).child(self.add_button(cx)));
        }

        let label = self.lang.text("Audio files", "Аудиофайлы");
        let header = row()
            .h(px(64.))
            .flex_none()
            .px(px(INSET))
            .gap(px(8.))
            .border_b_1()
            .border_color(rgb(EDGE))
            .child(heading(label))
            .child(div().flex_1())
            .child(
                action("clear", self.lang.text("Clear", "Очистить"), enabled)
                    .text_color(rgb(SUB))
                    .when(enabled, |s| {
                        s.on_click(cx.listener(|this, _, _, cx| {
                            this.files.clear();
                            this.run = Run::Idle;
                            cx.notify();
                        }))
                    }),
            )
            .child(self.add_button(cx));

        let files = self.files.iter().enumerate().map(|(i, f)| {
            let done = matches!(self.run, Run::Done(_))
                || matches!(&self.run, Run::Running(j) if j.file > i + 1);
            let active = matches!(&self.run, Run::Running(j) if j.file == i + 1);
            let name = SharedString::from(
                f.path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
            );
            let size = format!(
                "{:.2} {}",
                f.bytes as f64 / 1048576.,
                self.lang.text("MiB", "МиБ")
            )
            .replace('.', self.lang.text(".", ","));
            let remove = self.lang.text("Remove from queue", "Убрать из очереди");
            row()
                .id(("file", i))
                .role(Role::ListItem)
                .aria_label(name.clone())
                .h(px(FILE_HEIGHT))
                .flex_none()
                .pl(px(INSET))
                // Keep sizes aligned when the remove button is hidden during a run.
                .pr(px(if enabled { INSET - 6. } else { INSET + 36. }))
                .gap(px(12.))
                .border_b_1()
                .border_color(rgb(0x292c2f))
                .when(active, |s| s.bg(rgb(SELECTED)))
                .when(enabled, |s| s.hover(|s| s.bg(rgb(PANEL))))
                .child(
                    row()
                        .w(px(24.))
                        .flex_none()
                        .when(done, |s| s.child(icon(CHECK, 17., ACCENT)))
                        .when(active, |s| s.child(icon(AUDIO, 17., ACCENT)))
                        .when(!done && !active, |s| {
                            s.child(secondary().child((i + 1).to_string()))
                        }),
                )
                .child(
                    div()
                        .id(("filename", i))
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_ellipsis_middle()
                        .child(name.clone())
                        .tooltip(explain(f.path.display().to_string())),
                )
                .when(active, |s| {
                    s.child(
                        secondary()
                            .text_color(rgb(ACCENT))
                            .child(self.lang.text("Processing", "В работе")),
                    )
                })
                .child(secondary().text_right().flex_none().child(size))
                .when(enabled, |s| {
                    s.child(
                        row()
                            .id(("remove", i))
                            .role(Role::Button)
                            .aria_label(format!("{remove} {name}"))
                            .size(px(30.))
                            .rounded(px(4.))
                            .cursor_pointer()
                            .justify_center()
                            .hover(|s| s.bg(rgb(HOVER)))
                            .child(icon(X, 16., SUB))
                            .tooltip(explain(remove))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.files.remove(i);
                                this.run = Run::Idle;
                                cx.notify();
                            })),
                    )
                })
        });
        target.child(header).child(
            col()
                .id("files")
                .role(Role::List)
                .aria_label(label)
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .children(files),
        )
    }

    fn output(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let enabled = !self.run.running();
        let path = self.out.display().to_string();
        let label = self.lang.text("Output folder", "Папка результата");
        row()
            .id("output")
            .group("output")
            .flex_1()
            .min_w_0()
            .mx(px(INSET))
            .gap(px(12.))
            .child(icon(FOLDER, 21., SUB))
            .child(
                col()
                    .flex_1()
                    .min_w_0()
                    .gap(px(3.))
                    .child(
                        row()
                            .gap(px(12.))
                            .child(heading(label))
                            .child(secondary().child("WAV Float32")),
                    )
                    .child(
                        secondary()
                            .truncate()
                            .text_ellipsis_start()
                            .child(path.clone()),
                    ),
            )
            .child(
                button(self.lang.text("Change…", "Изменить…"))
                    .border_1()
                    .border_color(rgb(OUTLINE))
                    .when(enabled, |s| s.group_hover("output", |s| s.bg(rgb(HOVER))))
                    .when(!enabled, |s| s.opacity(0.55)),
            )
            .aria_label(label)
            .aria_value(path.clone())
            .tooltip(explain(path))
            .when(enabled, |s| {
                s.role(Role::Button).cursor_pointer().on_click(cx.listener(
                    |this, _, window, cx| {
                        this.folder(false, window);
                        cx.notify();
                    },
                ))
            })
    }

    fn number(&self, field: Field, label: &'static str, cx: &mut Context<Self>) -> Div {
        let enabled =
            !self.run.running() && (field != Field::Passes || self.options.model == Model::Large);
        let editing = self.edit.as_ref().filter(|e| e.field == field);
        let border = match editing {
            Some(e) if e.value().is_none() => RED,
            Some(_) => ACCENT,
            None => OUTLINE,
        };
        let mut cell = row()
            .id(("input", field as usize))
            .role(Role::NumberInput)
            .aria_label(label)
            .w_full()
            .h(px(34.))
            .flex_none()
            .px(px(5.))
            .justify_center()
            .overflow_hidden()
            .rounded(px(4.))
            .bg(rgb(BG))
            .border_1()
            .border_color(rgb(border))
            .text_size(px(14.))
            .font_weight(FontWeight::MEDIUM)
            .when(!enabled, |s| s.opacity(0.55))
            .when(enabled, |s| {
                s.cursor_text()
                    .hover(|s| s.bg(rgb(CONTROL)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        if this.edit.as_ref().is_none_or(|e| e.field != field) && this.finish_edit()
                        {
                            this.begin_edit(field);
                        }
                        cx.notify();
                    }))
            });
        let input = if let Some(edit) = editing {
            cell = cell
                .aria_value(edit.text.clone())
                .aria_active_descendant()
                .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                    this.finish_edit();
                    cx.notify();
                }));
            if let Some(pos) = edit.caret {
                let (left, right) = edit.text.split_at(pos);
                cell.child(left.to_owned())
                    .child(div().w(px(1.)).h(px(16.)).bg(rgb(ACCENT)))
                    .child(right.to_owned())
            } else {
                cell.child(div().bg(rgb(0x306555)).child(edit.text.clone()))
            }
        } else {
            let value = field.display(&self.options, self.lang);
            let cell = cell.aria_value(value.clone()).child(value);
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
        };
        col()
            .flex_1()
            .gap(px(4.))
            .child(secondary().child(label))
            .child(input)
    }

    fn model_selector(&self, cx: &mut Context<Self>) -> Div {
        let models = [
            (Model::Large, "Large"),
            (Model::Small, "Small"),
            (Model::Dereverb, "Dereverb"),
        ];
        row()
            .h(px(36.))
            .p(px(2.))
            .gap(px(2.))
            .rounded(px(5.))
            .bg(rgb(BG))
            .children(models.into_iter().map(|(model, label)| {
                let active = self.options.model == model;
                row()
                    .id(("model", model as usize))
                    .role(Role::RadioButton)
                    .aria_label(label)
                    .aria_toggled(active.into())
                    .justify_center()
                    .h_full()
                    .flex_1()
                    .rounded(px(4.))
                    .text_color(rgb(if active { TEXT } else { SUB }))
                    .child(label)
                    .when(active, |s| {
                        s.bg(rgb(HOVER)).font_weight(FontWeight::SEMIBOLD)
                    })
                    .when(!self.run.running(), |s| {
                        s.cursor_pointer()
                            .when(!active, |s| {
                                s.hover(|s| s.bg(rgb(CONTROL)).text_color(rgb(TEXT)))
                            })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.set_model(model);
                                cx.notify();
                            }))
                    })
            }))
    }

    fn settings(&self, height: gpui::Pixels, cx: &mut Context<Self>) -> Stateful<Div> {
        let compact = height < px(670.);
        let space = px(if compact { 6. } else { 10. });
        let item_height = px(if compact { 30. } else { 36. });
        let enabled = !self.run.running();
        let opts = &self.options;
        let model = opts.model;
        let lang = self.lang;
        let model_hint = match model {
            Model::Large => lang.text("Detailed separation", "Детальное разделение"),
            Model::Small => lang.text("Faster processing", "Быстрая обработка"),
            Model::Dereverb => lang.text("Vocals and reverb", "Вокал и реверберация"),
        };
        let section = |label| {
            row()
                .h(px(24.))
                .mb(space)
                .justify_between()
                .child(heading(label))
        };
        let models = col()
            .child(section(lang.text("Model", "Модель")).child(secondary().child(model_hint)))
            .child(self.model_selector(cx));

        let hint = if let Some(edit) = self.edit.as_ref().filter(|e| e.value().is_none()) {
            secondary()
                .text_color(rgb(RED))
                .child(edit.field.hint(lang))
        } else {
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
            secondary().child(format!(
                "{} {step} {}",
                lang.text("Window hop", "Шаг окна"),
                lang.text("s", "с")
            ))
        };
        let separation = col()
            .child(section(lang.text("Separation", "Разделение")).child(hint))
            .child(
                row()
                    .gap(px(16.))
                    .child(self.number(Field::Passes, lang.text("Passes", "Число проходов"), cx))
                    .child(self.number(Field::Overlap, lang.text("Overlap", "Перекрытие"), cx)),
            );
        let tta = opts.tta;
        let toggle = |en: &'static str, ru, help, checked: bool, apply: fn(&mut Tta, bool)| {
            row()
                .id(en)
                .role(Role::Switch)
                .aria_label(lang.text(en, ru))
                .aria_toggled(checked.into())
                .tooltip(explain(help))
                .h(item_height)
                .mx(px(-6.))
                .px(px(6.))
                .rounded(px(4.))
                .gap(px(10.))
                .child(div().flex_1().child(lang.text(en, ru)))
                .child(
                    row()
                        .w(px(32.))
                        .h(px(18.))
                        .p(px(3.))
                        .rounded_full()
                        .bg(rgb(if checked { ACCENT } else { OUTLINE }))
                        .when(checked, |s| s.justify_end())
                        .child(div().size(px(12.)).rounded_full().bg(rgb(if checked {
                            BG
                        } else {
                            TEXT
                        }))),
                )
                .when(enabled, |s| {
                    s.cursor_pointer()
                        .hover(|s| s.bg(rgb(CONTROL)))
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
                section(lang.text("Enhancements", "Улучшения"))
                    .child(secondary().child(format!(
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
                .ml(px(10.)),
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
                .ml(px(10.)),
            );
        let all = model.stems();
        let full = self.options.stems.len() == all.len();
        let all_label = if full {
            lang.text("Deselect all", "Снять все")
        } else {
            lang.text("Select all", "Выбрать все")
        };
        let stems = col()
            .child(
                section(lang.text("Stems", "Дорожки")).child(
                    action("all", all_label, enabled)
                        .h(px(28.))
                        .px(px(6.))
                        .mr(px(-6.))
                        .text_color(rgb(ACCENT))
                        .when(enabled, |s| {
                            s.on_click(cx.listener(move |this, _, _, cx| {
                                this.options.stems = if full { Vec::new() } else { all.to_vec() };
                                this.run = Run::Idle;
                                cx.notify();
                            }))
                        }),
                ),
            )
            .children(all.chunks(2).map(|pair| {
                row()
                    .gap(px(16.))
                    .children(pair.iter().copied().map(|stem| {
                        let selected = self.options.stems.contains(&stem);
                        row()
                            .id(stem.name())
                            .role(Role::CheckBox)
                            .aria_label(stem_name(stem, lang))
                            .aria_toggled(selected.into())
                            .h(item_height)
                            .flex_1()
                            .mx(px(-6.))
                            .px(px(6.))
                            .gap(px(9.))
                            .rounded(px(4.))
                            .child(
                                row()
                                    .size(px(16.))
                                    .rounded(px(3.))
                                    .flex_none()
                                    .justify_center()
                                    .when(selected, |s| {
                                        s.bg(rgb(ACCENT)).child(icon(CHECK, 14., BG))
                                    })
                                    .when(!selected, |s| s.border_1().border_color(rgb(0x82878e))),
                            )
                            .child(stem_name(stem, self.lang))
                            .when(enabled, |s| {
                                s.cursor_pointer().hover(|s| s.bg(rgb(CONTROL))).on_click(
                                    cx.listener(move |this, _, _, cx| {
                                        if selected {
                                            this.options.stems.retain(|&s| s != stem);
                                        } else {
                                            this.options.stems.push(stem);
                                        }
                                        this.run = Run::Idle;
                                        cx.notify();
                                    }),
                                )
                            })
                    }))
            }));
        let divider = || div().h(px(1.)).bg(rgb(EDGE));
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
                    .px(px(INSET))
                    .py(px(if compact { 12. } else { 22. }))
                    .h_full()
                    .max_h(px(620.))
                    .justify_between()
                    .flex_none()
                    .child(models)
                    .child(divider())
                    .child(stems)
                    .child(divider())
                    .child(separation)
                    .child(divider())
                    .child(enhancements)
                    .when(!enabled, |s| s.opacity(0.75)),
            )
    }

    fn status(&self, cx: &mut Context<Self>) -> Div {
        // Reserve one extra queue row for progress and diagnostics, even between files.
        let detail_height = px(53. + FILE_HEIGHT);
        let status = match &self.run {
            Run::Running(job) => {
                let elapsed = job.started.elapsed().as_secs();
                let (message, detail) = job.labels(self.lang);
                col()
                    .min_h(detail_height)
                    .justify_center()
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
                    .child(secondary().h(px(20.)).truncate().child(detail))
                    .child(
                        div()
                            .mt(px(4.))
                            .w_full()
                            .h(px(4.))
                            .bg(rgb(EDGE))
                            .child(div().h_full().bg(rgb(ACCENT)).w(relative(job.fraction))),
                    )
            }
            Run::Done(elapsed) => row().gap(px(10.)).child(icon(CHECK, 20., ACCENT)).child(
                format!(
                    "{} {:.1} {}",
                    self.lang.text("Completed in", "Готово за"),
                    elapsed.as_secs_f32(),
                    self.lang.text("s", "с")
                )
                .replace('.', self.lang.text(".", ",")),
            ),
            Run::Failed(message) => {
                let (title, details) = self.lang.failure(message);
                row()
                    .min_h(detail_height)
                    .gap(px(10.))
                    .child(icon(WARNING, 19., RED))
                    .child(
                        col()
                            .flex_1()
                            .min_w_0()
                            .gap(px(2.))
                            .child(div().text_color(rgb(RED)).child(title))
                            .child(
                                secondary()
                                    .id("error-details")
                                    .truncate()
                                    .text_ellipsis_start()
                                    .child(details.to_owned())
                                    .tooltip(explain(details.to_owned())),
                            ),
                    )
                    .child(
                        action("copy", self.lang.text("Copy", "Копировать"), true)
                            .flex_row_reverse()
                            .child(icon(COPY, 16., SUB))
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
            Run::Idle if self.files.is_empty() => return div(),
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
        status
            .flex_none()
            .px(px(INSET))
            .py(px(16.))
            .border_t_1()
            .border_color(rgb(EDGE))
    }

    fn footer(&self, cx: &mut Context<Self>) -> Div {
        let (label, bg, enabled) = match &self.run {
            Run::Running(job) => (self.lang.text("Stop", "Остановить"), RED, !job.cancelling()),
            Run::Done(_) => (self.lang.text("Open folder", "Открыть папку"), ACCENT, true),
            _ => (
                self.lang.text("Separate", "Разделить"),
                ACCENT,
                self.ready(),
            ),
        };
        let ink = if enabled { BG } else { TEXT };
        row()
            .h(px(80.))
            .flex_none()
            .border_t_1()
            .border_color(rgb(EDGE))
            .bg(rgb(PANEL))
            .child(self.output(cx))
            .child(
                action("primary", label, enabled)
                    .mx(px(INSET))
                    .w(px(DOCK - 2. * INSET))
                    .h(px(40.))
                    .text_size(px(15.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(ink))
                    .bg(rgb(if enabled { bg } else { HOVER }))
                    .when(self.run.running(), |s| {
                        s.flex_row_reverse()
                            .child(div().size(px(11.)).rounded(px(2.)).bg(rgb(ink)))
                    })
                    .when(matches!(self.run, Run::Done(_)), |s| {
                        s.child(icon(OPEN, 17., ink))
                    })
                    .when(enabled, |s| {
                        s.hover(move |s| s.bg(rgb(if bg == RED { 0xffb3ac } else { ACCENT_HOVER })))
                            .on_click(cx.listener(|this, _, _, cx| this.primary(cx)))
                    }),
            )
    }
}

impl Render for Studio {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        col()
            .size_full()
            .track_focus(&self.focus)
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .text_size(px(14.))
            .line_height(px(20.))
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
            .child(self.header(cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .child(
                        col()
                            .flex_1()
                            .min_w_0()
                            .child(self.queue(cx))
                            .child(self.status(cx)),
                    )
                    .child(self.settings(window.viewport_size().height, cx)),
            )
            .child(self.footer(cx))
    }
}
