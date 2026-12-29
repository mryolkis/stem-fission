use gpui::{
    ColorSpace, PathBuilder, Svg, canvas, linear_color_stop, linear_gradient, point, prelude::*,
    px, rgb, rgba, svg,
};

pub const PLUS: &str = "M12 5v14M5 12h14";
pub const X: &str = "M6 6l12 12M18 6L6 18";
pub const FOLDER: &str =
    "M2 7V5a1 1 0 0 1 1-1h6l2 2h9a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V7zm0 2h20";
pub const AUDIO: &str = "M3 10v4M7.5 6v12M12 2v20M16.5 8v8M21 5v14";
pub const CHECK: &str = "M4 12l5 5L20 6";
pub const ARROW: &str = "M5 12h14m-6-6 6 6-6 6";
pub const OPEN: &str = "M6 18 18 6M7 6h11v11";
pub const EDIT: &str =
    "M3 21l4.8-1 13-13a2 2 0 0 0 0-2.8l-1-1a2 2 0 0 0-2.8 0l-13 13L3 21zm12-16 4 4";
pub const WEIGHTS: &str = "M12 3 2 8l10 5 10-5-10-5zm-10 9 10 5 10-5M2 16l10 5 10-5";
pub const TIMER: &str = "M12 7v5l3 2M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0";
pub const COPY: &str = "M8 8h13v13H8zM15 5V3H3v12h2";
pub const WARNING: &str = "M12 8v5m0 3v.1M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0";

pub fn icon(d: &str, size: f32, color: u32) -> Svg {
    let source = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24"><path d="{d}" fill="none" stroke="black" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/></svg>"#
    );
    svg()
        .data(source.as_bytes())
        .size(px(size))
        .flex_none()
        .text_color(rgb(color))
}

// A decorative waveform on the empty drop target. The two envelopes
// separate in the middle and taper to a common baseline at either end.
pub fn waveform() -> impl IntoElement {
    canvas(
        |_, _, _| (),
        |bounds, (), window, _| {
            let width = bounds.size.width.as_f32();
            let height = bounds.size.height.as_f32();
            let center = bounds.center();
            for layer in 0..28 {
                let t = layer as f32 / 27.;
                let mut line = PathBuilder::stroke(px(1.25));
                for j in 0..=180 {
                    let x = j as f32 / 180.;
                    let edge = (std::f32::consts::PI * x).sin().powi(2);
                    let a = (x * 15. + t * 3.6 + 0.3).sin();
                    let b = (x * 26. - t * 3.2 - 0.6).cos();
                    let y = edge * (a * 0.29 + b * 0.13 + (t - 0.5) * 0.14);
                    let p = center + point(px((x - 0.5) * width), px(y * height));
                    if j == 0 {
                        line.move_to(p);
                    } else {
                        line.line_to(p);
                    }
                }
                let alpha = (90. + 140. * (2. * t - 1.).abs()) as u32;
                let gradient = linear_gradient(
                    90.,
                    linear_color_stop(rgba(0x677dff00 | alpha), 0.1),
                    linear_color_stop(rgba(0xe98aff00 | alpha), 0.9),
                )
                .color_space(ColorSpace::Oklab);
                if let Ok(path) = line.build() {
                    window.paint_path(path, gradient);
                }
            }
        },
    )
    .w_full()
    .max_w(px(448.))
    .h(px(134.))
    .flex_shrink_1()
}
