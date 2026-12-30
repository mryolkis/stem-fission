//! Display language for the CLI and desktop app. The C ABI stays language-neutral.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Language {
    English,
    Russian,
}

pub fn overlap(s: &str) -> Result<f64, String> {
    s.replace(',', ".")
        .parse::<f64>()
        .ok()
        .filter(|v| (0.0..=0.99).contains(v))
        .ok_or_else(|| "Expected an overlap between 0 and 0.99".into())
}

impl Language {
    pub fn detect() -> Self {
        std::env::var("STEM_FISSION_LANG")
            .ok()
            .and_then(|tag| Self::from_tag(&tag))
            .or_else(|| sys_locale::get_locales().find_map(|tag| Self::from_tag(&tag)))
            .unwrap_or(Self::English)
    }

    fn from_tag(tag: &str) -> Option<Self> {
        let primary = tag.trim().split(['-', '_', '.', '@']).next()?;
        if primary.eq_ignore_ascii_case("ru") {
            Some(Self::Russian)
        } else if primary.eq_ignore_ascii_case("en") {
            Some(Self::English)
        } else {
            None
        }
    }

    pub fn text(self, en: &'static str, ru: &'static str) -> &'static str {
        match self {
            Self::English => en,
            Self::Russian => ru,
        }
    }

    // Keep file names and technical details intact for diagnostics.
    pub fn failure(self, message: &str) -> (&'static str, &str) {
        for (prefix, en, ru) in [
            (
                "Output already exists: ",
                "File already exists. Choose a different output folder",
                "Файл уже существует. Выберите другую папку",
            ),
            (
                "Duplicate output folder ",
                "Two inputs have the same output folder",
                "Два файла сохраняются в одну папку",
            ),
            (
                "Only v1-Large supports multiple refinement passes",
                "Only v1-Large supports multiple refinement passes",
                "Несколько проходов поддерживает только v1-Large",
            ),
            ("File not found: ", "File not found", "Файл не найден"),
            (
                "Duplicate stem ",
                "Stem selected twice",
                "Дорожка указана дважды",
            ),
            ("Opening ", "Could not open file", "Не удалось открыть файл"),
            (
                "Verifying ",
                "File verification failed",
                "Файл не прошёл проверку",
            ),
            (
                "Unexpected size of ",
                "Unexpected file size",
                "Неверный размер файла",
            ),
            (
                "Reading ",
                "Could not read audio",
                "Не удалось прочитать аудио",
            ),
            (
                "Writing ",
                "Could not save audio",
                "Не удалось сохранить аудио",
            ),
        ] {
            if let Some(detail) = message.strip_prefix(prefix) {
                return (self.text(en, ru), detail);
            }
        }
        if let Some((stem, _)) = message.split_once(" is unavailable for ") {
            return (
                self.text(
                    "This model does not support the requested stem",
                    "Для выбранной модели эта дорожка недоступна",
                ),
                stem,
            );
        }
        let title = if message.contains("CUDA") || message.contains("cuDNN") {
            self.text(
                "Check your NVIDIA driver and CUDA libraries",
                "Проверьте драйвер NVIDIA и библиотеки CUDA",
            )
        } else {
            self.text("Processing failed", "Не удалось выполнить обработку")
        };
        (title, message)
    }
}

#[cfg(test)]
mod tests {
    use super::Language;

    #[test]
    fn language_tags() {
        for tag in ["ru", "RU-ru", "ru_RU.UTF-8", "ru-KZ", " ru@cyrillic "] {
            assert_eq!(Language::from_tag(tag), Some(Language::Russian));
        }
        for tag in ["en", "en-US", "EN_GB"] {
            assert_eq!(Language::from_tag(tag), Some(Language::English));
        }
        for tag in ["", "auto", "uk-UA", "fr-FR", "russian", "C.UTF-8"] {
            assert_eq!(Language::from_tag(tag), None);
        }
    }

    #[test]
    fn errors_keep_paths_in_both_languages() {
        let path = r"C:\Звук\input\vocals.wav";
        let message = format!("Output already exists: {path}");
        let (en, english_path) = Language::English.failure(&message);
        let (ru, russian_path) = Language::Russian.failure(&message);
        assert_ne!(en, ru);
        assert_eq!(english_path, path);
        assert_eq!(russian_path, path);
    }
}
