use super::{Language, Options, Run, Studio, locale};
use gpui::{Context, Keystroke};
use stem_fission_core::Model;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Field {
    Passes,
    Overlap,
}

impl Field {
    pub fn display(self, options: &Options, lang: Language) -> String {
        match self {
            Self::Passes => options.passes().to_string(),
            Self::Overlap => options
                .overlap()
                .to_string()
                .replace('.', lang.text(".", ",")),
        }
    }

    pub fn hint(self, lang: Language) -> &'static str {
        match self {
            Self::Passes => lang.text("Enter a positive pass count", "Укажите число проходов от 1"),
            Self::Overlap => lang.text(
                "Enter an overlap from 0 to 0.99",
                "Укажите перекрытие от 0 до 0,99",
            ),
        }
    }
}

pub struct Edit {
    pub field: Field,
    pub text: String,
    // These fields accept only ASCII digits and decimal separators.
    // None means the whole value is selected for replacement.
    pub caret: Option<usize>,
}

impl Edit {
    pub fn value(&self) -> Option<f64> {
        if self.field == Field::Overlap {
            locale::overlap(&self.text).ok()
        } else {
            self.text
                .parse::<u32>()
                .ok()
                .filter(|&n| n > 0)
                .map(f64::from)
        }
    }

    fn key(&mut self, key: &Keystroke, paste: Option<String>) {
        let n = self.text.len();
        let pos = self.caret.unwrap_or(n);
        let ctrl = key.modifiers.control || key.modifiers.platform;
        self.caret = match key.key.as_str() {
            "a" if ctrl => None,
            "left" => Some(self.caret.unwrap_or(0).saturating_sub(1)),
            "right" => Some((pos + 1).min(n)),
            "home" => Some(0),
            "end" => Some(n),
            "backspace" | "delete" => {
                let (start, end) = if self.caret.is_none() {
                    (0, n)
                } else if key.key == "backspace" {
                    (pos.saturating_sub(1), pos)
                } else {
                    (pos, (pos + 1).min(n))
                };
                self.text.replace_range(start..end, "");
                Some(start)
            }
            _ => {
                let input = if ctrl {
                    paste.as_deref().unwrap_or("").trim()
                } else {
                    key.key_char.as_deref().unwrap_or(&key.key)
                };
                if input.is_empty()
                    || input.len() > 16
                    || !input.chars().all(|c| {
                        c.is_ascii_digit() || self.field == Field::Overlap && matches!(c, '.' | ',')
                    })
                {
                    return;
                }
                let start = self.caret.unwrap_or(0);
                if n - (pos - start) + input.len() > 16 {
                    return;
                }
                self.text.replace_range(start..pos, input);
                Some(start + input.len())
            }
        };
    }
}

impl Studio {
    pub fn begin_edit(&mut self, field: Field) {
        self.edit = Some(Edit {
            field,
            text: field.display(&self.options, self.lang),
            caret: None,
        });
        self.run = Run::Idle;
    }

    pub fn finish_edit(&mut self) -> bool {
        let Some(edit) = &self.edit else { return true };
        let Some(value) = edit.value() else {
            return false;
        };
        match edit.field {
            Field::Passes => self.options.passes = Some(value as u32),
            Field::Overlap => self.options.overlap = Some(value),
        }
        self.edit = None;
        true
    }

    pub fn edit_key(&mut self, key: &Keystroke, cx: &mut Context<Self>) {
        let Some(edit) = &mut self.edit else { return };
        match key.key.as_str() {
            "escape" => self.edit = None,
            "enter" => {
                self.finish_edit();
            }
            "tab" => {
                let next = match edit.field {
                    Field::Passes => Field::Overlap,
                    Field::Overlap => Field::Passes,
                };
                if self.finish_edit() && self.options.model == Model::Large {
                    self.begin_edit(next);
                }
            }
            _ => {
                let paste = if (key.modifiers.control || key.modifiers.platform) && key.key == "v" {
                    cx.read_from_clipboard().and_then(|item| item.text())
                } else {
                    None
                };
                edit.key(key, paste);
            }
        }
        cx.notify();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_number_and_validate() {
        let mut e = Edit {
            field: Field::Overlap,
            text: "0.5".into(),
            caret: None,
        };
        for key in ["0", ",", "9", "8", "left", "delete", "9"] {
            e.key(&Keystroke::parse(key).unwrap(), None);
        }
        assert_eq!(e.value(), Some(0.99));
        e.key(&Keystroke::parse("ctrl-a").unwrap(), None);
        e.key(&Keystroke::parse("ctrl-v").unwrap(), Some(" 1.0 ".into()));
        assert_eq!(e.value(), None);
        e.field = Field::Passes;
        e.caret = None;
        e.key(&Keystroke::parse("5").unwrap(), None);
        assert_eq!(e.value(), Some(5.));
        e.key(&Keystroke::parse("backspace").unwrap(), None);
        assert_eq!(e.value(), None);
        e.key(&Keystroke::parse("0").unwrap(), None);
        assert_eq!(e.value(), None);
    }
}
