use gpui::{Svg, prelude::*, px, rgb, svg};

pub const PLUS: &str = "M12 5v14M5 12h14";
pub const X: &str = "M6 6l12 12M18 6L6 18";
pub const FOLDER: &str =
    "M2 7V5a1 1 0 0 1 1-1h6l2 2h9a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V7zm0 2h20";
pub const AUDIO: &str = "M3 9v6M7.5 5v14M12 2v20M16.5 7v10M21 9v6";
pub const AUDIO_FILE: &str = "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M8 14v2m2.67-4v6m2.66-7v8M16 14v2";
pub const CHECK: &str = "M4 12l5 5L20 6";
pub const OPEN: &str = "M6 18 18 6M7 6h11v11";
pub const WEIGHTS: &str = "M12 3 2 8l10 5 10-5-10-5zm-10 9 10 5 10-5M2 16l10 5 10-5";
pub const TIMER: &str = "M12 7v5l3 2M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0";
pub const COPY: &str = "M8 8h13v13H8zM15 5V3H3v12h2";
pub const WARNING: &str = "M12 8v5m0 3v.1M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0";

pub fn icon(d: &str, size: f32, color: u32) -> Svg {
    let stroke = if size > 32. { 1.25 } else { 1.85 };
    let source = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24"><path d="{d}" fill="none" stroke="black" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round"/></svg>"#
    );
    svg()
        .data(source.as_bytes())
        .size(px(size))
        .flex_none()
        .text_color(rgb(color))
}
