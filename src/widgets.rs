//! Hand-drawn controls: knobs, the sound picture, meters and the waveform strip.

use calmwave_dsp::Analysis;
use egui::{
    epaint::Mesh, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Response, Sense, Stroke,
    StrokeKind, Ui, Vec2,
};
use std::f32::consts::PI;

pub const BG: Color32 = Color32::from_rgb(0x12, 0x14, 0x1a);
pub const PANEL: Color32 = Color32::from_rgb(0x1b, 0x1e, 0x27);
pub const PANEL_HI: Color32 = Color32::from_rgb(0x24, 0x28, 0x33);
pub const LINE: Color32 = Color32::from_rgb(0x2e, 0x33, 0x40);
pub const TEXT: Color32 = Color32::from_rgb(0xe6, 0xe8, 0xee);
pub const DIM: Color32 = Color32::from_rgb(0x8a, 0x90, 0xa0);
pub const VOICE: Color32 = Color32::from_rgb(0xf2, 0xa5, 0x41);
pub const AMBIENCE: Color32 = Color32::from_rgb(0x3c, 0xc6, 0xb4);
pub const ECHO: Color32 = Color32::from_rgb(0x9b, 0x7b, 0xff);
pub const NEUTRAL: Color32 = Color32::from_rgb(0xb8, 0xc0, 0xd0);

/// Text ready to draw: Arabic / Persian letters are joined (presentation forms) and
/// right-to-left runs put in visual order, which the text renderer doesn't do by itself.
pub fn display_text(s: &str) -> String {
    let rtl = s.chars().any(|c| matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF));
    if !rtl {
        return s.to_string();
    }
    let shaped = ar_reshaper::reshape_line(s);
    // the window reads left to right; Arabic runs inside it read right to left
    let info = unicode_bidi::BidiInfo::new(&shaped, Some(unicode_bidi::Level::ltr()));
    let mut out = String::new();
    for para in &info.paragraphs {
        out.push_str(&info.reorder_line(para, para.range.clone()));
    }
    out
}

/// Add a system font with Arabic (and other) letters as a fallback, so file names in any
/// language show as letters instead of boxes.
pub fn add_fallback_fonts(ctx: &egui::Context) {
    let candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    ];
    let Some(bytes) = candidates.iter().find_map(|p| std::fs::read(p).ok()) else { return };
    let mut fonts = egui::FontDefinitions::default();
    fonts
        .font_data
        .insert("system-fallback".into(), std::sync::Arc::new(egui::FontData::from_owned(bytes)));
    for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
        fonts.families.entry(fam).or_default().push("system-fallback".into());
    }
    ctx.set_fonts(fonts);
}

pub fn with_alpha(c: Color32, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

/// A rotary knob. `value` is in `range`; drag up/down, double-click to reset.
#[allow(clippy::too_many_arguments)]
pub fn knob(
    ui: &mut Ui,
    value: &mut f32,
    range: (f32, f32),
    default: f32,
    diameter: f32,
    color: Color32,
    label: &str,
    format: impl Fn(f32) -> String,
    enabled: bool,
) -> Response {
    let size = Vec2::new(diameter + 24.0, diameter + 44.0);
    let (rect, mut resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let (lo, hi) = range;
    if resp.dragged() {
        let fine = ui.input(|i| i.modifiers.shift);
        let speed = if fine { 0.0012 } else { 0.005 };
        let d = -resp.drag_delta().y + resp.drag_delta().x * 0.3;
        let t = ((*value - lo) / (hi - lo) + d * speed).clamp(0.0, 1.0);
        *value = lo + t * (hi - lo);
        resp.mark_changed();
    }
    if resp.double_clicked() {
        *value = default;
        resp.mark_changed();
    }
    if resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 {
            let t = ((*value - lo) / (hi - lo) + scroll * 0.001).clamp(0.0, 1.0);
            *value = lo + t * (hi - lo);
            resp.mark_changed();
        }
    }

    let painter = ui.painter_at(rect.expand(4.0));
    painter.text(
        Pos2::new(rect.center().x, rect.top() + 7.0),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(13.0),
        if enabled { TEXT } else { DIM },
    );
    let center = Pos2::new(rect.center().x, rect.top() + 18.0 + diameter / 2.0);
    let r = diameter / 2.0;
    let start = 0.75 * PI;
    let sweep = 1.5 * PI;
    let t = ((*value - lo) / (hi - lo)).clamp(0.0, 1.0);
    let col = if enabled { color } else { with_alpha(color, 70) };

    // body
    painter.circle_filled(center, r - 6.0, PANEL_HI);
    painter.circle_stroke(center, r - 6.0, Stroke::new(1.0, LINE));
    // track + value arc
    arc(&painter, center, r, start, start + sweep, Stroke::new(4.0, LINE));
    arc(&painter, center, r, start, start + sweep * t, Stroke::new(4.0, col));
    // pointer
    let a = start + sweep * t;
    let dir = Vec2::new(a.cos(), a.sin());
    painter.line_segment(
        [center + dir * (r * 0.25), center + dir * (r - 11.0)],
        Stroke::new(3.0, if enabled { TEXT } else { DIM }),
    );
    if resp.hovered() || resp.dragged() {
        painter.circle_stroke(center, r + 4.0, Stroke::new(1.0, with_alpha(col, 120)));
    }
    // the value line: click it to type a number with the keyboard
    let value_rect = Rect::from_center_size(Pos2::new(rect.center().x, rect.bottom() - 9.0), Vec2::new(rect.width(), 18.0));
    let edit_id = resp.id.with("typed");
    let mut editing: Option<String> = ui.data(|d| d.get_temp::<String>(edit_id));
    let shown = format(*value);
    if editing.is_none() && resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            if value_rect.contains(pos) {
                editing = Some(editable_text(&shown));
                ui.data_mut(|d| d.insert_temp(edit_id, editing.clone().unwrap()));
                ui.memory_mut(|m| m.request_focus(edit_id.with("box")));
            }
        }
    }
    if let Some(mut text) = editing {
        let te = egui::TextEdit::singleline(&mut text)
            .id(edit_id.with("box"))
            .font(FontId::monospace(12.0))
            .align(egui::Align2::CENTER_CENTER)
            .desired_width(value_rect.width() - 8.0);
        let r = ui.put(value_rect.shrink2(Vec2::new(4.0, 0.0)), te);
        let (enter, escape) = ui.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Escape)));
        if escape {
            ui.data_mut(|d| d.remove::<String>(edit_id));
        } else if enter || r.lost_focus() {
            if let Some(v) = parse_typed(&text, &shown, range) {
                *value = v;
                resp.mark_changed();
            }
            ui.data_mut(|d| d.remove::<String>(edit_id));
        } else {
            ui.data_mut(|d| d.insert_temp(edit_id, text));
        }
    } else {
        painter.text(
            value_rect.center(),
            Align2::CENTER_CENTER,
            shown,
            FontId::monospace(12.0),
            if enabled { col } else { DIM },
        );
    }
    resp.on_hover_text("Drag up/down (Shift = fine), scroll, double-click to reset.\nClick the number to type a value, then Enter.")
}

/// The number part of a shown value, ready to edit ("-12.0 dB" -> "-12.0", "off" -> "off").
fn editable_text(shown: &str) -> String {
    shown.trim_end_matches(" dB").trim_end_matches('%').trim_end_matches(" s").trim().to_string()
}

/// Read a typed value in the knob's own units. Percent knobs take "55" or "55%"; "off" (or
/// anything at or below the bottom) gives the lowest value. Out-of-range numbers are clamped.
pub fn parse_typed(text: &str, shown: &str, range: (f32, f32)) -> Option<f32> {
    let t = text.trim().to_lowercase();
    if t == "off" || t == "-inf" {
        return Some(range.0);
    }
    let num: String = t
        .trim_end_matches("db")
        .trim_end_matches('%')
        .trim_end_matches('s')
        .trim()
        .replace(',', ".")
        .replace('\u{2212}', "-");
    let mut v: f32 = num.parse().ok()?;
    if shown.trim_end().ends_with('%') {
        v /= 100.0;
    }
    Some(v.clamp(range.0, range.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arabic_names_are_joined_and_ordered() {
        let s = display_text("المريض الغاضب.wav");
        assert!(s.ends_with(".wav"), "{s}");
        assert!(s.chars().any(|c| (0xFE70..=0xFEFF).contains(&(c as u32))), "not joined: {s}");
        assert_eq!(display_text("plain name.wav"), "plain name.wav");
    }

    #[test]
    fn typed_values() {
        assert_eq!(parse_typed("-12", "+0.0 dB", (-60.0, 12.0)), Some(-12.0));
        assert_eq!(parse_typed("-12.5 dB", "+0.0 dB", (-60.0, 12.0)), Some(-12.5));
        assert_eq!(parse_typed("off", "+0.0 dB", (-60.0, 12.0)), Some(-60.0));
        assert_eq!(parse_typed("40", "55%", (0.0, 1.0)), Some(0.4));
        assert_eq!(parse_typed("0,8 s", "0.60 s", (0.2, 2.0)), Some(0.8));
        assert_eq!(parse_typed("99", "+0.0 dB", (-60.0, 12.0)), Some(12.0));
        assert_eq!(parse_typed("abc", "+0.0 dB", (-60.0, 12.0)), None);
    }
}

fn arc(painter: &egui::Painter, c: Pos2, r: f32, a0: f32, a1: f32, stroke: Stroke) {
    if a1 <= a0 + 0.001 {
        return;
    }
    let steps = ((a1 - a0) * 18.0).ceil() as usize + 1;
    let pts: Vec<Pos2> = (0..=steps)
        .map(|i| {
            let a = a0 + (a1 - a0) * i as f32 / steps as f32;
            c + Vec2::new(a.cos(), a.sin()) * r
        })
        .collect();
    painter.line(pts, stroke);
}

/// Format a part gain in dB.
pub fn fmt_db(v: f32) -> String {
    if v <= calmwave_dsp::MIN_DB + 0.01 {
        "off".to_string()
    } else {
        format!("{v:+.1} dB")
    }
}

const F_LO: f32 = 30.0;
const F_HI: f32 = 20_000.0;
const DB_LO: f32 = -100.0;
const DB_HI: f32 = -10.0;

fn x_of(rect: Rect, f: f32) -> f32 {
    let t = (f.max(F_LO).ln() - F_LO.ln()) / (F_HI.ln() - F_LO.ln());
    rect.left() + t * rect.width()
}

fn y_of(rect: Rect, p: f32) -> f32 {
    let db = 10.0 * p.max(1e-14).log10();
    let t = ((db - DB_LO) / (DB_HI - DB_LO)).clamp(0.0, 1.0);
    rect.bottom() - t * rect.height()
}

/// The sound picture: stacked voice / ambience / echo, with the output drawn on top.
pub fn spectrum(ui: &mut Ui, a: &Analysis, height: f32, show: [bool; 3]) {
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(8), Color32::from_rgb(0x0d, 0x0f, 0x14));
    let plot = rect.shrink2(Vec2::new(10.0, 10.0));
    let plot = Rect::from_min_max(plot.min, Pos2::new(plot.max.x, plot.max.y - 12.0));

    // grid
    for f in [50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0] {
        let x = x_of(plot, f);
        painter.line_segment([Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())], Stroke::new(1.0, with_alpha(LINE, 160)));
        let lbl = if f >= 1000.0 { format!("{}k", f / 1000.0) } else { format!("{f}") };
        painter.text(Pos2::new(x, rect.bottom() - 8.0), Align2::CENTER_CENTER, lbl, FontId::proportional(10.0), DIM);
    }
    for db in [-90.0f32, -70.0, -50.0, -30.0] {
        let y = y_of(plot, 10f32.powf(db / 10.0));
        painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], Stroke::new(1.0, with_alpha(LINE, 110)));
        painter.text(Pos2::new(plot.left() + 2.0, y - 7.0), Align2::LEFT_CENTER, format!("{db}"), FontId::proportional(9.0), with_alpha(DIM, 160));
    }

    // bucket bins into columns along the log axis so the picture is even
    let cols = (plot.width() / 3.0) as usize;
    let mut voice = vec![0.0f32; cols];
    let mut amb = vec![0.0f32; cols];
    let mut echo = vec![0.0f32; cols];
    let mut out = vec![0.0f32; cols];
    let mut cnt = vec![0u32; cols];
    let Some((first, lastc)) = a.log_columns(F_LO, F_HI, [&mut voice, &mut amb, &mut echo, &mut out], &mut cnt) else {
        return;
    };
    let xs: Vec<f32> = (0..cols).map(|c| plot.left() + (c as f32 + 0.5) / cols as f32 * plot.width()).collect();

    // each part drawn from the floor up, translucent, voice last so it sits on top
    let layers: [(&Vec<f32>, Color32, bool); 3] = [(&amb, AMBIENCE, show[1]), (&echo, ECHO, show[2]), (&voice, VOICE, show[0])];
    for (layer, color, visible) in layers {
        if !visible {
            continue;
        }
        let mut mesh = Mesh::default();
        for c in first..=lastc {
            let y1 = y_of(plot, layer[c]);
            mesh.colored_vertex(Pos2::new(xs[c], plot.bottom()), with_alpha(color, 10));
            mesh.colored_vertex(Pos2::new(xs[c], y1), with_alpha(color, 90));
        }
        let n = (lastc - first + 1) as u32;
        for i in 0..n.saturating_sub(1) {
            let b = 2 * i;
            mesh.add_triangle(b, b + 1, b + 2);
            mesh.add_triangle(b + 1, b + 3, b + 2);
        }
        painter.add(mesh);
        let line: Vec<Pos2> = (first..=lastc).map(|c| Pos2::new(xs[c], y_of(plot, layer[c]))).collect();
        painter.line(line, Stroke::new(1.5, color));
    }
    // output line
    let line: Vec<Pos2> = (first..=lastc).map(|c| Pos2::new(xs[c], y_of(plot, out[c]))).collect();
    painter.line(line, Stroke::new(1.6, with_alpha(Color32::WHITE, 220)));

    // legend
    let mut x = plot.right() - 300.0;
    for (name, col) in [("Voice", VOICE), ("Ambience", AMBIENCE), ("Echo", ECHO), ("Result", Color32::WHITE)] {
        painter.rect_filled(Rect::from_center_size(Pos2::new(x, plot.top() + 8.0), Vec2::splat(9.0)), CornerRadius::same(2), col);
        painter.text(Pos2::new(x + 9.0, plot.top() + 8.0), Align2::LEFT_CENTER, name, FontId::proportional(11.0), TEXT);
        x += 76.0;
    }
}

/// A vertical level meter (linear peak level in, drawn in dB).
pub fn meter(ui: &mut Ui, level: f32, label: &str, size: Vec2) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter_at(rect.expand(2.0));
    let bar = Rect::from_min_max(rect.min, Pos2::new(rect.max.x, rect.max.y - 16.0));
    painter.rect_filled(bar, CornerRadius::same(3), Color32::from_rgb(0x0d, 0x0f, 0x14));
    let db = 20.0 * level.max(1e-6).log10();
    let t = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
    let fill = Rect::from_min_max(Pos2::new(bar.left() + 2.0, bar.bottom() - 2.0 - t * (bar.height() - 4.0)), Pos2::new(bar.right() - 2.0, bar.bottom() - 2.0));
    let col = if db > -1.0 { Color32::from_rgb(0xff, 0x55, 0x55) } else if db > -12.0 { VOICE } else { AMBIENCE };
    painter.rect_filled(fill, CornerRadius::same(2), col);
    for mark in [-48.0f32, -36.0, -24.0, -12.0, -6.0] {
        let y = bar.bottom() - 2.0 - ((mark + 60.0) / 60.0) * (bar.height() - 4.0);
        painter.line_segment([Pos2::new(bar.left(), y), Pos2::new(bar.left() + 3.0, y)], Stroke::new(1.0, DIM));
    }
    painter.text(Pos2::new(rect.center().x, rect.bottom() - 6.0), Align2::CENTER_CENTER, label, FontId::proportional(10.0), DIM);
}

/// A horizontal bar showing what share of the sound each part has.
pub fn share_bar(ui: &mut Ui, shares: [f32; 3], width: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 8.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(0x0d, 0x0f, 0x14));
    let total: f32 = shares.iter().sum::<f32>().max(1e-6);
    let mut x = rect.left();
    for (s, c) in shares.iter().zip([VOICE, AMBIENCE, ECHO]) {
        let w = rect.width() * s / total;
        painter.rect_filled(Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(w, rect.height())), CornerRadius::ZERO, c);
        x += w;
    }
    painter.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0, LINE), StrokeKind::Inside);
}

/// The recording overview with a playhead; returns a new position (0..1) when clicked/dragged.
pub fn waveform(ui: &mut Ui, overview: Option<&[(f32, f32)]>, pos: f32, height: f32) -> Option<WaveSeek> {
    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(0x0d, 0x0f, 0x14));
    let Some(ov) = overview else {
        painter.text(rect.center(), Align2::CENTER_CENTER, "Open a WAV file or drop one here", FontId::proportional(12.0), DIM);
        return None;
    };
    let mid = rect.center().y;
    let h = rect.height() * 0.45;
    let n = ov.len().max(1);
    let play_x = rect.left() + pos.clamp(0.0, 1.0) * rect.width();
    for (i, (lo, hi)) in ov.iter().enumerate() {
        let x = rect.left() + (i as f32 + 0.5) / n as f32 * rect.width();
        let col = if x <= play_x { VOICE } else { with_alpha(NEUTRAL, 120) };
        painter.line_segment([Pos2::new(x, mid - hi * h * 1.3), Pos2::new(x, mid - lo * h * 1.3)], Stroke::new(1.0, col));
    }
    painter.line_segment([Pos2::new(play_x, rect.top()), Pos2::new(play_x, rect.bottom())], Stroke::new(2.0, Color32::WHITE));
    let at = |p: Pos2| ((p.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
    // The release comes first: if a frame reports both "dragged" and "drag stopped", the jump
    // must still be the settled one.
    if resp.clicked() || resp.drag_stopped() {
        if let Some(p) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.latest_pos())) {
            return Some(WaveSeek { frac: at(p), settled: true });
        }
    }
    if resp.dragged() {
        if let Some(p) = resp.interact_pointer_pos() {
            return Some(WaveSeek { frac: at(p), settled: false });
        }
    }
    None
}

/// A jump requested on the waveform strip.
pub struct WaveSeek {
    /// Where to, as a fraction of the recording (0..1).
    pub frac: f32,
    /// False while the mouse is still being dragged (scrubbing), true for a click or the
    /// moment the mouse is let go, which is when the engine takes the time to get ready.
    pub settled: bool,
}
