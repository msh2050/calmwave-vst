//! Calmwave VST3: the same voice / ambience / echo engine as the standalone app, inside your DAW.

use calmwave_dsp::presets::{effective_parts_db, matching_preset, Preset, DEFAULT_PRESET, PRESETS};
use calmwave_dsp::{Processor, Settings, MAX_DB, MIN_DB};
use nih_plug::prelude::*;
use nih_plug_egui::egui::{self, epaint::Mesh, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Vec2};
use nih_plug_egui::{create_egui_editor, EguiState};
use std::f32::consts::PI;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

const BG: Color32 = Color32::from_rgb(0x12, 0x14, 0x1a);
const PANEL: Color32 = Color32::from_rgb(0x1b, 0x1e, 0x27);
const PANEL_HI: Color32 = Color32::from_rgb(0x24, 0x28, 0x33);
const LINE: Color32 = Color32::from_rgb(0x2e, 0x33, 0x40);
const TEXT: Color32 = Color32::from_rgb(0xe6, 0xe8, 0xee);
const DIM: Color32 = Color32::from_rgb(0x8a, 0x90, 0xa0);
const VOICE: Color32 = Color32::from_rgb(0xf2, 0xa5, 0x41);
const AMBIENCE: Color32 = Color32::from_rgb(0x3c, 0xc6, 0xb4);
const ECHO: Color32 = Color32::from_rgb(0x9b, 0x7b, 0xff);
const NEUTRAL: Color32 = Color32::from_rgb(0xb8, 0xc0, 0xd0);
const WELL: Color32 = Color32::from_rgb(0x0d, 0x0f, 0x14);

/// Columns of the sound picture handed from the audio thread to the window.
const SPEC_COLS: usize = 96;
const SPEC_F_LO: f32 = 30.0;
const SPEC_F_HI: f32 = 20_000.0;
const SPEC_DB_LO: f32 = -100.0;
const SPEC_DB_HI: f32 = -10.0;
/// Marker in `Readout::spec_range` for "nothing to show yet".
const NO_RANGE: u32 = u32::MAX;

/// An f32 shared between the audio thread and the editor without locks.
#[derive(Default)]
struct AtomicF(AtomicU32);
impl AtomicF {
    fn set(&self, v: f32) {
        self.0.store(v.to_bits(), Ordering::Relaxed);
    }
    fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
}

/// What the audio thread tells the window, all lock-free.
struct Readout {
    share: [AtomicF; 3],
    in_level: AtomicF,
    out_level: AtomicF,
    /// The network's smoothed voice-activity probability (0..1), for the "voice" light.
    voice_activity: AtomicF,
    /// The sound picture: `SPEC_COLS` log-spaced columns each of voice, ambience, echo, output.
    spec: Vec<AtomicF>,
    /// First and last column that hold data, as `first << 16 | last`, or `NO_RANGE`.
    spec_range: AtomicU32,
}

impl Default for Readout {
    fn default() -> Self {
        Self {
            share: Default::default(),
            in_level: AtomicF::default(),
            out_level: AtomicF::default(),
            voice_activity: AtomicF::default(),
            spec: (0..4 * SPEC_COLS).map(|_| AtomicF::default()).collect(),
            spec_range: AtomicU32::new(NO_RANGE),
        }
    }
}

impl Readout {
    /// Copy what the engine is hearing into the shared numbers; `picture` also refreshes the
    /// sound picture. Allocates nothing, so it is safe on the audio thread.
    fn publish(&self, a: &calmwave_dsp::Analysis, picture: bool) {
        self.share[0].set(a.share_voice);
        self.share[1].set(a.share_ambience);
        self.share[2].set(a.share_echo);
        self.in_level.set(a.in_level);
        self.out_level.set(a.out_level);
        self.voice_activity.set(if a.ai_active { a.voice_activity } else { 0.0 });
        if !picture {
            return;
        }
        let mut cols = [[0.0f32; SPEC_COLS]; 4];
        let mut counts = [0u32; SPEC_COLS];
        let [v, m, e, o] = &mut cols;
        let range = a.log_columns(SPEC_F_LO, SPEC_F_HI, [v, m, e, o], &mut counts);
        for (part, values) in cols.iter().enumerate() {
            for (c, x) in values.iter().enumerate() {
                self.spec[part * SPEC_COLS + c].set(*x);
            }
        }
        self.spec_range
            .store(range.map_or(NO_RANGE, |(first, last)| ((first as u32) << 16) | last as u32), Ordering::Relaxed);
    }
}

pub struct Calmwave {
    params: Arc<CalmwaveParams>,
    processor: Option<Processor>,
    readout: Arc<Readout>,
    sample_rate: f32,
    /// Samples since the sound picture was last refreshed.
    since_picture: usize,
}

#[derive(Params)]
pub struct CalmwaveParams {
    #[persist = "editor-state"]
    editor_state: Arc<EguiState>,
    #[id = "voice"]
    pub voice: FloatParam,
    #[id = "ambience"]
    pub ambience: FloatParam,
    #[id = "echo"]
    pub echo: FloatParam,
    #[id = "sensitivity"]
    pub sensitivity: FloatParam,
    #[id = "room"]
    pub room: FloatParam,
    #[id = "output"]
    pub output: FloatParam,
    #[id = "bypass"]
    pub bypass: BoolParam,
    #[id = "ai"]
    pub ai: BoolParam,
    #[id = "silence"]
    pub silence: FloatParam,
    #[id = "voice_solo"]
    pub voice_solo: BoolParam,
    #[id = "voice_mute"]
    pub voice_mute: BoolParam,
    #[id = "ambience_solo"]
    pub ambience_solo: BoolParam,
    #[id = "ambience_mute"]
    pub ambience_mute: BoolParam,
    #[id = "echo_solo"]
    pub echo_solo: BoolParam,
    #[id = "echo_mute"]
    pub echo_mute: BoolParam,
}

fn part_param(name: &str, default: f32) -> FloatParam {
    FloatParam::new(name, default, FloatRange::Linear { min: MIN_DB, max: MAX_DB })
        .with_step_size(0.1)
        .with_value_to_string(Arc::new(|v| {
            if v <= MIN_DB + 0.01 {
                "off".to_string()
            } else {
                format!("{v:+.1} dB")
            }
        }))
        .with_string_to_value(Arc::new(|s| {
            let s = s.trim().trim_end_matches("dB").trim();
            if s.eq_ignore_ascii_case("off") {
                Some(MIN_DB)
            } else {
                s.parse().ok()
            }
        }))
}

impl Default for CalmwaveParams {
    fn default() -> Self {
        // A new instance starts on the same preset as the standalone app.
        let start = DEFAULT_PRESET;
        Self {
            editor_state: EguiState::from_size(880, 520),
            voice: part_param("Voice", start.parts[0]),
            ambience: part_param("Ambience", start.parts[1]),
            echo: part_param("Echo", start.parts[2]),
            sensitivity: FloatParam::new("Sensitivity", start.sensitivity, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_unit(" %")
                .with_value_to_string(formatters::v2s_f32_percentage(0))
                .with_string_to_value(formatters::s2v_f32_percentage()),
            room: FloatParam::new("Room size", start.room, FloatRange::Linear { min: 0.2, max: 2.0 })
                .with_unit(" s")
                .with_value_to_string(formatters::v2s_f32_rounded(2)),
            output: FloatParam::new("Output", start.output, FloatRange::Linear { min: -24.0, max: 12.0 })
                .with_unit(" dB")
                .with_value_to_string(formatters::v2s_f32_rounded(1)),
            // Deliberately NOT flagged with `.make_bypass()` (VST3 kIsBypass): SoundCraft's VST3 host
            // hides kIsBypass parameters and drops edits to them, so the window's Bypass button did
            // nothing there. As an ordinary on/off parameter it works in every host; the host's own
            // bypass (REAPER, SoundCraft Ctrl+click) still works as before.
            bypass: BoolParam::new("Bypass", false),
            ai: BoolParam::new("AI", true),
            silence: FloatParam::new("Silence", 0.5, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_unit(" %")
                .with_value_to_string(formatters::v2s_f32_percentage(0))
                .with_string_to_value(formatters::s2v_f32_percentage()),
            voice_solo: BoolParam::new("Voice solo", false),
            voice_mute: BoolParam::new("Voice mute", false),
            ambience_solo: BoolParam::new("Ambience solo", false),
            ambience_mute: BoolParam::new("Ambience mute", false),
            echo_solo: BoolParam::new("Echo solo", false),
            echo_mute: BoolParam::new("Echo mute", false),
        }
    }
}

impl Default for Calmwave {
    fn default() -> Self {
        Self {
            params: Arc::new(CalmwaveParams::default()),
            processor: None,
            readout: Arc::new(Readout::default()),
            sample_rate: 48_000.0,
            since_picture: 0,
        }
    }
}

impl CalmwaveParams {
    /// The engine's settings: the knobs, with Solo and Mute applied the same way as in the app.
    pub fn settings(&self) -> Settings {
        let [voice_db, ambience_db, echo_db] = effective_parts_db(
            [self.voice.value(), self.ambience.value(), self.echo.value()],
            [self.voice_mute.value(), self.ambience_mute.value(), self.echo_mute.value()],
            [self.voice_solo.value(), self.ambience_solo.value(), self.echo_solo.value()],
        );
        Settings {
            voice_db,
            ambience_db,
            echo_db,
            output_db: self.output.value(),
            sensitivity: self.sensitivity.value(),
            room_size: self.room.value(),
            bypass: self.bypass.value(),
            ai: self.ai.value(),
            silence: self.silence.value(),
        }
    }
}

impl Plugin for Calmwave {
    const NAME: &'static str = "Calmwave";
    const VENDOR: &'static str = "Calmwave";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(2),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(1),
            ..AudioIOLayout::const_default()
        },
    ];

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn initialize(
        &mut self,
        layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl InitContext<Self>,
    ) -> bool {
        let ch = layout.main_output_channels.map(|c| c.get() as usize).unwrap_or(2);
        let p = Processor::new(buffer_config.sample_rate, ch);
        context.set_latency_samples(p.latency() as u32);
        self.processor = Some(p);
        self.sample_rate = buffer_config.sample_rate;
        self.since_picture = usize::MAX / 2; // draw the first picture at once
        true
    }

    fn reset(&mut self) {
        if let Some(p) = &mut self.processor {
            p.reset();
        }
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        _context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let Some(p) = &mut self.processor else {
            return ProcessStatus::Normal;
        };
        let s = self.params.settings();
        if p.settings() != s {
            p.set_settings(s);
        }
        let samples = buffer.samples();
        p.process_planar(buffer.as_slice());
        // The sound picture changes slowly enough to hand over about 30 times a second.
        self.since_picture = self.since_picture.saturating_add(samples);
        let picture = self.since_picture as f32 >= 0.03 * self.sample_rate;
        if picture {
            self.since_picture = 0;
        }
        #[cfg(feature = "standalone")]
        if preview::DEMO_RUNNING.load(Ordering::Relaxed) {
            return ProcessStatus::Normal; // the preview's own demo feed is drawing the window
        }
        self.readout.publish(p.analysis(), picture);
        ProcessStatus::Normal
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        let params = self.params.clone();
        let readout = self.readout.clone();
        #[cfg(feature = "standalone")]
        preview::start_demo_feed(params.clone(), readout.clone());
        create_egui_editor(
            self.params.editor_state.clone(),
            (),
            |ctx, _| {
                let mut v = egui::Visuals::dark();
                v.panel_fill = BG;
                v.window_fill = PANEL;
                v.extreme_bg_color = WELL;
                v.widgets.inactive.weak_bg_fill = PANEL_HI;
                v.widgets.inactive.bg_fill = PANEL_HI;
                v.widgets.hovered.weak_bg_fill = Color32::from_rgb(0x30, 0x35, 0x44);
                v.widgets.active.weak_bg_fill = Color32::from_rgb(0x3a, 0x40, 0x52);
                v.selection.bg_fill = Color32::from_rgb(0x7a, 0x52, 0x1c);
                v.selection.stroke = Stroke::new(1.0_f32, VOICE);
                ctx.set_visuals(v);
                ctx.style_mut(|st| {
                    st.spacing.item_spacing = Vec2::new(8.0, 6.0);
                    st.spacing.button_padding = Vec2::new(8.0, 4.0);
                });
            },
            move |ctx, setter, _| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::default().fill(BG).inner_margin(14.0))
                    .show(ctx, |ui| draw_editor(ui, &params, setter, &readout));
                ctx.request_repaint_after(std::time::Duration::from_millis(33));
            },
        )
    }
}

/// Set a parameter from the window, telling the host where the gesture starts and ends.
fn set_param<P: Param>(setter: &ParamSetter, param: &P, value: P::Plain) {
    setter.begin_set_parameter(param);
    setter.set_parameter(param, value);
    setter.end_set_parameter(param);
}

/// Put every control on a preset's values and clear Solo and Mute, like the app does.
fn apply_preset(setter: &ParamSetter, params: &CalmwaveParams, p: &Preset) {
    set_param(setter, &params.voice, p.parts[0]);
    set_param(setter, &params.ambience, p.parts[1]);
    set_param(setter, &params.echo, p.parts[2]);
    set_param(setter, &params.sensitivity, p.sensitivity);
    set_param(setter, &params.room, p.room);
    set_param(setter, &params.output, p.output);
    for b in [
        &params.voice_solo,
        &params.voice_mute,
        &params.ambience_solo,
        &params.ambience_mute,
        &params.echo_solo,
        &params.echo_mute,
    ] {
        set_param(setter, b, false);
    }
}

fn draw_editor(ui: &mut egui::Ui, params: &CalmwaveParams, setter: &ParamSetter, readout: &Readout) {
    // header
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("CALMWAVE").font(FontId::proportional(20.0)).strong().color(TEXT));
        ui.label(egui::RichText::new("voice · ambience · echo").color(DIM));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let on = params.bypass.value();
            if ui.add(egui::Button::new(egui::RichText::new("  Bypass  ").strong()).selected(on)).clicked() {
                set_param(setter, &params.bypass, !on);
            }
            let ai_on = params.ai.value();
            let ai_label = if ai_on { "  AI on  " } else { "  AI off  " };
            let ai_btn = ui.add(egui::Button::new(egui::RichText::new(ai_label).strong()).selected(ai_on));
            if ai_btn.clicked() {
                set_param(setter, &params.ai, !ai_on);
            }
            ai_btn.on_hover_text("AI: Calmwave's own neural network splits every frequency into voice, echo and background.\nOff: the classic noise and echo trackers.");
            // the "voice heard" light, driven by the network
            let (r, _) = ui.allocate_exact_size(Vec2::new(64.0, 26.0), Sense::hover());
            let v = if ai_on { readout.voice_activity.get().clamp(0.0, 1.0) } else { 0.0 };
            let c = r.left_center() + Vec2::new(8.0, 0.0);
            ui.painter().circle_filled(c, 5.5, with_alpha(VOICE, (40.0 + 215.0 * v) as u8));
            ui.painter().circle_stroke(c, 5.5, Stroke::new(1.0_f32, with_alpha(VOICE, 140)));
            ui.painter().text(
                c + Vec2::new(10.0, 0.0),
                Align2::LEFT_CENTER,
                "voice",
                FontId::proportional(12.0),
                if v > 0.5 { TEXT } else { DIM },
            );
            // presets: shown as "Custom" once the knobs no longer match one
            let current = matching_preset(
                [params.voice.value(), params.ambience.value(), params.echo.value()],
                params.sensitivity.value(),
                params.room.value(),
                params.output.value(),
            )
            .map_or("Custom", |p| p.name);
            egui::ComboBox::from_id_salt("preset").selected_text(current).width(170.0).show_ui(ui, |ui| {
                for p in PRESETS {
                    if ui.selectable_label(current == p.name, p.name).clicked() {
                        apply_preset(setter, params, &p);
                    }
                }
            });
            ui.label(egui::RichText::new("Preset").color(DIM));
        });
    });
    ui.add_space(10.0);

    let solos = [params.voice_solo.value(), params.ambience_solo.value(), params.echo_solo.value()];
    let mutes = [params.voice_mute.value(), params.ambience_mute.value(), params.echo_mute.value()];
    let any_solo = solos.iter().any(|s| *s);
    let shown = [0, 1, 2].map(|i| !mutes[i] && (!any_solo || solos[i]));
    draw_spectrum(ui, readout, 160.0, shown);
    ui.add_space(6.0);

    // share bar
    let shares = [readout.share[0].get(), readout.share[1].get(), readout.share[2].get()];
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("What's in the sound").size(11.0).color(DIM));
        let w = ui.available_width();
        let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 8.0), Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, WELL);
        let total: f32 = shares.iter().sum::<f32>().max(1e-6);
        let mut x = rect.left();
        for (s, c) in shares.iter().zip([VOICE, AMBIENCE, ECHO]) {
            let ww = rect.width() * s / total;
            painter.rect_filled(Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(ww, rect.height())), 0.0, c);
            x += ww;
        }
    });
    ui.add_space(10.0);

    // the three parts
    let hints = ["The direct sound of the voice", "Fans, hum, sirens, music, traffic", "The room's reflections"];
    ui.horizontal(|ui| {
        let parts = [
            (&params.voice, &params.voice_solo, &params.voice_mute, VOICE),
            (&params.ambience, &params.ambience_solo, &params.ambience_mute, AMBIENCE),
            (&params.echo, &params.echo_solo, &params.echo_mute, ECHO),
        ];
        for (i, (p, solo, mute, c)) in parts.into_iter().enumerate() {
            let audible = shown[i] && !params.bypass.value();
            egui::Frame::default()
                .fill(PANEL)
                .corner_radius(10.0)
                .stroke(Stroke::new(1.0_f32, if audible { with_alpha(c, 90) } else { LINE }))
                .inner_margin(10.0)
                .show(ui, |ui| {
                    ui.set_width(160.0);
                    ui.vertical_centered(|ui| {
                        knob(ui, p, setter, 84.0, c, Some(0.0), audible);
                        ui.label(egui::RichText::new(hints[i]).size(11.0).color(DIM));
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            let total = 3.0 * 34.0 + 2.0 * ui.spacing().item_spacing.x;
                            ui.add_space(((ui.available_width() - total) / 2.0).max(0.0));
                            let s_on = solo.value();
                            if ui
                                .add(egui::Button::new(egui::RichText::new("S").strong()).selected(s_on).min_size(Vec2::new(34.0, 22.0)))
                                .on_hover_text("Solo: hear only this part")
                                .clicked()
                            {
                                set_param(setter, solo, !s_on);
                            }
                            let m_on = mute.value();
                            if ui
                                .add(egui::Button::new(egui::RichText::new("M").strong()).selected(m_on).min_size(Vec2::new(34.0, 22.0)))
                                .on_hover_text("Mute this part")
                                .clicked()
                            {
                                set_param(setter, mute, !m_on);
                            }
                            if ui.add(egui::Button::new("0").min_size(Vec2::new(34.0, 22.0))).on_hover_text("Back to 0 dB").clicked() {
                                set_param(setter, p, 0.0);
                            }
                        });
                        ui.label(egui::RichText::new(format!("{:.0}% of the sound", shares[i] * 100.0)).size(11.0).color(c));
                    });
                });
        }
        egui::Frame::default()
            .fill(PANEL)
            .corner_radius(10.0)
            .stroke(Stroke::new(1.0_f32, LINE))
            .inner_margin(10.0)
            .show(ui, |ui| {
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        knob(ui, &params.sensitivity, setter, 46.0, NEUTRAL, None, true);
                        knob(ui, &params.room, setter, 46.0, NEUTRAL, None, true);
                        knob(ui, &params.silence, setter, 46.0, AMBIENCE, None, params.ai.value());
                    });
                    ui.horizontal(|ui| {
                        knob(ui, &params.output, setter, 46.0, NEUTRAL, None, true);
                        meter(ui, readout.in_level.get(), "IN");
                        meter(ui, readout.out_level.get(), "OUT");
                    });
                });
            });
    });
    ui.add_space(8.0);
    ui.label(
        egui::RichText::new("Drag knobs up/down · Shift = fine · double-click = reset · click a value to type it")
            .size(11.0)
            .color(DIM),
    );
}

fn with_alpha(c: Color32, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

fn spec_x(rect: Rect, f: f32) -> f32 {
    let t = (f.max(SPEC_F_LO).ln() - SPEC_F_LO.ln()) / (SPEC_F_HI.ln() - SPEC_F_LO.ln());
    rect.left() + t * rect.width()
}

fn spec_y(rect: Rect, p: f32) -> f32 {
    let db = 10.0 * p.max(1e-14).log10();
    let t = ((db - SPEC_DB_LO) / (SPEC_DB_HI - SPEC_DB_LO)).clamp(0.0, 1.0);
    rect.bottom() - t * rect.height()
}

/// The sound picture: stacked voice / ambience / echo with the output on top (same as the app).
fn draw_spectrum(ui: &mut egui::Ui, readout: &Readout, height: f32, show: [bool; 3]) {
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 8.0, WELL);
    let plot = rect.shrink2(Vec2::new(10.0, 10.0));
    let plot = Rect::from_min_max(plot.min, Pos2::new(plot.max.x, plot.max.y - 12.0));

    for f in [50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0] {
        let x = spec_x(plot, f);
        painter.line_segment([Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())], Stroke::new(1.0_f32, with_alpha(LINE, 160)));
        let lbl = if f >= 1000.0 { format!("{}k", f / 1000.0) } else { format!("{f}") };
        painter.text(Pos2::new(x, rect.bottom() - 8.0), Align2::CENTER_CENTER, lbl, FontId::proportional(10.0), DIM);
    }
    for db in [-90.0f32, -70.0, -50.0, -30.0] {
        let y = spec_y(plot, 10f32.powf(db / 10.0));
        painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], Stroke::new(1.0_f32, with_alpha(LINE, 110)));
        painter.text(Pos2::new(plot.left() + 2.0, y - 7.0), Align2::LEFT_CENTER, format!("{db}"), FontId::proportional(9.0), with_alpha(DIM, 160));
    }

    let range = readout.spec_range.load(Ordering::Relaxed);
    if range != NO_RANGE {
        let (first, last) = ((range >> 16) as usize, (range & 0xffff) as usize);
        let col = |part: usize| -> Vec<f32> { (0..SPEC_COLS).map(|c| readout.spec[part * SPEC_COLS + c].get()).collect() };
        let (voice, amb, echo, out) = (col(0), col(1), col(2), col(3));
        let xs: Vec<f32> = (0..SPEC_COLS).map(|c| plot.left() + (c as f32 + 0.5) / SPEC_COLS as f32 * plot.width()).collect();
        if first < last && last < SPEC_COLS {
            // each part drawn from the floor up, translucent, voice last so it sits on top
            let layers: [(&Vec<f32>, Color32, bool); 3] = [(&amb, AMBIENCE, show[1]), (&echo, ECHO, show[2]), (&voice, VOICE, show[0])];
            for (layer, color, visible) in layers {
                if !visible {
                    continue;
                }
                let mut mesh = Mesh::default();
                for c in first..=last {
                    mesh.colored_vertex(Pos2::new(xs[c], plot.bottom()), with_alpha(color, 10));
                    mesh.colored_vertex(Pos2::new(xs[c], spec_y(plot, layer[c])), with_alpha(color, 90));
                }
                for i in 0..(last - first) as u32 {
                    let b = 2 * i;
                    mesh.add_triangle(b, b + 1, b + 2);
                    mesh.add_triangle(b + 1, b + 3, b + 2);
                }
                painter.add(egui::Shape::mesh(mesh));
                let line: Vec<Pos2> = (first..=last).map(|c| Pos2::new(xs[c], spec_y(plot, layer[c]))).collect();
                painter.add(egui::Shape::line(line, Stroke::new(1.5_f32, color)));
            }
            let line: Vec<Pos2> = (first..=last).map(|c| Pos2::new(xs[c], spec_y(plot, out[c]))).collect();
            painter.add(egui::Shape::line(line, Stroke::new(1.6_f32, with_alpha(Color32::WHITE, 220))));
        }
    }

    // legend
    let mut x = plot.right() - 300.0;
    for (name, c) in [("Voice", VOICE), ("Ambience", AMBIENCE), ("Echo", ECHO), ("Result", Color32::WHITE)] {
        painter.rect_filled(Rect::from_center_size(Pos2::new(x, plot.top() + 8.0), Vec2::splat(9.0)), 2.0, c);
        painter.text(Pos2::new(x + 9.0, plot.top() + 8.0), Align2::LEFT_CENTER, name, FontId::proportional(11.0), TEXT);
        x += 76.0;
    }
}

/// A rotary knob for a parameter. `reset` is what a double-click sets (the parameter's own
/// default when `None`); `enabled` false only dims it.
fn knob(ui: &mut egui::Ui, param: &FloatParam, setter: &ParamSetter, diameter: f32, color: Color32, reset: Option<f32>, enabled: bool) {
    let size = Vec2::new(diameter + 24.0, diameter + 44.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    if resp.drag_started() {
        setter.begin_set_parameter(param);
    }
    if resp.dragged() {
        let fine = ui.input(|i| i.modifiers.shift);
        let speed = if fine { 0.0012 } else { 0.005 };
        let d = -resp.drag_delta().y + resp.drag_delta().x * 0.3;
        let t = (param.unmodulated_normalized_value() + d * speed).clamp(0.0, 1.0);
        setter.set_parameter_normalized(param, t);
    }
    if resp.drag_stopped() {
        setter.end_set_parameter(param);
    }
    if resp.double_clicked() {
        set_param(setter, param, reset.unwrap_or_else(|| param.default_plain_value()));
    }
    // mouse wheel over the knob: one notch moves 2% of the range (Shift = 0.2%)
    if resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 {
            let fine = ui.input(|i| i.modifiers.shift);
            let per_notch = if fine { 0.002 } else { 0.02 };
            let t = (param.unmodulated_normalized_value() + scroll / 50.0 * per_notch).clamp(0.0, 1.0);
            setter.begin_set_parameter(param);
            setter.set_parameter_normalized(param, t);
            setter.end_set_parameter(param);
        }
    }

    let color = if enabled { color } else { with_alpha(color, 70) };
    let painter = ui.painter_at(rect.expand(4.0));
    painter.text(Pos2::new(rect.center().x, rect.top() + 7.0), Align2::CENTER_CENTER, param.name(), FontId::proportional(13.0), if enabled { TEXT } else { DIM });
    let center = Pos2::new(rect.center().x, rect.top() + 18.0 + diameter / 2.0);
    let r = diameter / 2.0;
    let start = 0.75 * PI;
    let sweep = 1.5 * PI;
    let t = param.unmodulated_normalized_value();
    painter.circle_filled(center, r - 6.0, PANEL_HI);
    painter.circle_stroke(center, r - 6.0, Stroke::new(1.0_f32, LINE));
    arc(&painter, center, r, start, start + sweep, Stroke::new(4.0_f32, LINE));
    arc(&painter, center, r, start, start + sweep * t, Stroke::new(4.0_f32, color));
    let a = start + sweep * t;
    let dir = Vec2::new(a.cos(), a.sin());
    painter.line_segment([center + dir * (r * 0.25), center + dir * (r - 11.0)], Stroke::new(3.0_f32, if enabled { TEXT } else { DIM }));
    // the value line: click it to type a value with the keyboard (Enter applies, Esc cancels)
    let value_rect = Rect::from_center_size(Pos2::new(rect.center().x, rect.bottom() - 9.0), Vec2::new(rect.width(), 18.0));
    let edit_id = resp.id.with("typed");
    let mut editing: Option<String> = ui.data(|d| d.get_temp::<String>(edit_id));
    if editing.is_none() && resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            if value_rect.contains(pos) {
                let shown = param.to_string();
                let text = shown.trim_end_matches(" dB").trim_end_matches(" %").trim_end_matches('%').trim_end_matches(" s").trim().to_string();
                ui.data_mut(|d| d.insert_temp(edit_id, text.clone()));
                ui.memory_mut(|m| m.request_focus(edit_id.with("box")));
                editing = Some(text);
            }
        }
    }
    if let Some(mut text) = editing {
        let te = egui::TextEdit::singleline(&mut text)
            .id(edit_id.with("box"))
            .font(FontId::monospace(12.0))
            .horizontal_align(egui::Align::Center)
            .desired_width(value_rect.width() - 8.0);
        let r = ui.put(value_rect.shrink2(Vec2::new(4.0, 0.0)), te);
        let (enter, escape) = ui.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Escape)));
        if escape {
            ui.data_mut(|d| d.remove::<String>(edit_id));
        } else if enter || r.lost_focus() {
            let cleaned = text.trim().replace(',', ".");
            if let Some(n) = param.string_to_normalized_value(&cleaned) {
                setter.begin_set_parameter(param);
                setter.set_parameter_normalized(param, n);
                setter.end_set_parameter(param);
            }
            ui.data_mut(|d| d.remove::<String>(edit_id));
        } else {
            ui.data_mut(|d| d.insert_temp(edit_id, text));
        }
    } else {
        painter.text(value_rect.center(), Align2::CENTER_CENTER, param.to_string(), FontId::monospace(12.0), color);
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
    painter.add(egui::Shape::line(pts, stroke));
}

fn meter(ui: &mut egui::Ui, level: f32, label: &str) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(18.0, 98.0), Sense::hover());
    let painter = ui.painter_at(rect.expand(2.0));
    let bar = Rect::from_min_max(rect.min, Pos2::new(rect.max.x, rect.max.y - 16.0));
    painter.rect_filled(bar, 3.0, WELL);
    let db = 20.0 * level.max(1e-6).log10();
    let t = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
    let fill = Rect::from_min_max(
        Pos2::new(bar.left() + 2.0, bar.bottom() - 2.0 - t * (bar.height() - 4.0)),
        Pos2::new(bar.right() - 2.0, bar.bottom() - 2.0),
    );
    let col = if db > -1.0 { Color32::from_rgb(0xff, 0x55, 0x55) } else if db > -12.0 { VOICE } else { AMBIENCE };
    painter.rect_filled(fill, 2.0, col);
    painter.text(Pos2::new(rect.center().x, rect.bottom() - 6.0), Align2::CENTER_CENTER, label, FontId::proportional(10.0), DIM);
}

/// Only in the `standalone` preview build: plays a speech clip through the engine so the window
/// has something to show when no sound card input is connected.
#[cfg(feature = "standalone")]
mod preview {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// True once the demo feed is running; the real audio path then leaves the window alone.
    pub static DEMO_RUNNING: AtomicBool = AtomicBool::new(false);

    pub fn start_demo_feed(params: Arc<CalmwaveParams>, readout: Arc<Readout>) {
        if std::env::var_os("CALMWAVE_PREVIEW_DEMO").is_none() || DEMO_RUNNING.swap(true, Ordering::Relaxed) {
            return;
        }
        std::thread::spawn(move || {
            let wav: &[u8] = include_bytes!("../../dsp/testdata/heldout_speaker48k.wav");
            let at = wav.windows(4).position(|w| w == b"data").expect("data chunk") + 8;
            let speech: Vec<f32> =
                wav[at..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0 * 0.8).collect();
            let mut p = Processor::new(48_000.0, 1);
            let mut pos = 0;
            let mut blocks = 0usize;
            loop {
                let mut block: Vec<f32> = (0..480).map(|i| speech[(pos + i) % speech.len()]).collect();
                pos = (pos + 480) % speech.len();
                p.set_settings(params.settings());
                p.process_planar(&mut [&mut block[..]]);
                blocks += 1;
                readout.publish(p.analysis(), blocks % 3 == 0);
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        });
    }
}

impl Vst3Plugin for Calmwave {
    const VST3_CLASS_ID: [u8; 16] = *b"CalmwaveVoiceCln";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[Vst3SubCategory::Fx, Vst3SubCategory::Restoration];
}

nih_export_vst3!(Calmwave);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_instance_starts_on_the_apps_preset() {
        let s = CalmwaveParams::default().settings();
        let want = DEFAULT_PRESET;
        assert_eq!([s.voice_db, s.ambience_db, s.echo_db], want.parts);
        assert_eq!((s.sensitivity, s.room_size, s.output_db), (want.sensitivity, want.room, want.output));
        assert!(s.ai && !s.bypass);
        assert_eq!(s.silence, 0.5);
    }

    /// Projects saved with an earlier build must still find their settings: these ids must not change.
    #[test]
    fn parameter_ids_are_stable_and_unique() {
        let p = CalmwaveParams::default();
        let ids: Vec<String> = p.param_map().into_iter().map(|(id, _, _)| id).collect();
        for old in ["voice", "ambience", "echo", "sensitivity", "room", "output", "bypass", "ai", "silence"] {
            assert!(ids.iter().any(|i| i == old), "parameter id '{old}' is gone");
        }
        let mut sorted = ids.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len(), "duplicate ids: {ids:?}");
        assert_eq!(ids.len(), 15);
    }

    // ---- a stand-in host: just enough to call `initialize` and `process` like a DAW does ----

    struct StubInit(std::cell::Cell<u32>);
    impl InitContext<Calmwave> for StubInit {
        fn plugin_api(&self) -> PluginApi {
            PluginApi::Vst3
        }
        fn execute(&self, _task: ()) {}
        fn set_latency_samples(&self, samples: u32) {
            self.0.set(samples);
        }
        fn set_current_voice_capacity(&self, _capacity: u32) {}
    }

    struct StubProcess;
    impl ProcessContext<Calmwave> for StubProcess {
        fn plugin_api(&self) -> PluginApi {
            PluginApi::Vst3
        }
        fn execute_background(&self, _task: ()) {}
        fn execute_gui(&self, _task: ()) {}
        fn transport(&self) -> &Transport {
            unimplemented!("Calmwave never asks for the transport")
        }
        fn next_event(&mut self) -> Option<PluginNoteEvent<Calmwave>> {
            None
        }
        fn send_event(&mut self, _event: PluginNoteEvent<Calmwave>) {}
        fn set_latency_samples(&self, _samples: u32) {}
        fn set_current_voice_capacity(&self, _capacity: u32) {}
    }

    fn config(sample_rate: f32) -> BufferConfig {
        BufferConfig { sample_rate, min_buffer_size: None, max_buffer_size: 1024, process_mode: ProcessMode::Realtime }
    }

    /// The latency a host is told must be the delay the sound really has, at every sample rate.
    #[test]
    fn reported_latency_is_the_real_delay() {
        for (rate, layout, channels) in [(44_100.0f32, 0, 2usize), (48_000.0, 0, 2), (48_000.0, 1, 1), (88_200.0, 0, 2), (96_000.0, 0, 2), (192_000.0, 0, 2)] {
            let mut plugin = Calmwave::default();
            let mut ctx = StubInit(std::cell::Cell::new(0));
            assert!(plugin.initialize(&Calmwave::AUDIO_IO_LAYOUTS[layout], &config(rate), &mut ctx));
            let reported = ctx.0.get() as usize;
            // what the engine really does to a click, with everything switched off (bypass)
            let mut engine = Processor::new(rate, channels);
            engine.set_settings(Settings { bypass: true, ..Settings::default() });
            let mut x = vec![0.0f32; 4 * reported * channels];
            let click_at = 700;
            for c in 0..channels {
                x[click_at * channels + c] = 1.0;
            }
            engine.process_interleaved(&mut x);
            let at = x.iter().step_by(channels).position(|v| v.abs() > 0.5).expect("click comes out");
            assert_eq!(at - click_at, reported, "{rate} Hz, {channels} ch: reported {reported}, real delay {}", at - click_at);
            assert_eq!(reported, engine.latency());
        }
        // the numbers a host will see, written out so a change is noticed
        let mut plugin = Calmwave::default();
        let mut ctx = StubInit(std::cell::Cell::new(0));
        plugin.initialize(&Calmwave::AUDIO_IO_LAYOUTS[0], &config(48_000.0), &mut ctx);
        assert_eq!(ctx.0.get(), 512);
        plugin.initialize(&Calmwave::AUDIO_IO_LAYOUTS[0], &config(96_000.0), &mut ctx);
        assert_eq!(ctx.0.get(), 1024);
    }

    /// Run audio through the plugin's own `process`, in the awkward block sizes hosts use, and
    /// check it comes out exactly as the engine alone would produce it.
    #[test]
    fn process_matches_the_engine_in_any_block_size() {
        let rate = 48_000.0;
        let mut plugin = Calmwave::default();
        let mut ctx = StubInit(std::cell::Cell::new(0));
        assert!(plugin.initialize(&Calmwave::AUDIO_IO_LAYOUTS[0], &config(rate), &mut ctx));

        let len = 48_000;
        let left: Vec<f32> = (0..len).map(|i| 0.3 * (i as f32 * 0.03).sin() + 0.02 * ((i * 7919 % 101) as f32 / 50.0 - 1.0)).collect();
        let right: Vec<f32> = left.iter().map(|v| v * 0.7).collect();

        let mut reference = Processor::new(rate, 2);
        reference.set_settings(plugin.params.settings());
        let (mut want_l, mut want_r) = (left.clone(), right.clone());
        {
            let mut r: [&mut [f32]; 2] = [&mut want_l, &mut want_r];
            reference.process_planar(&mut r);
        }

        let (mut got_l, mut got_r) = (left.clone(), right.clone());
        let sizes = [1usize, 7, 32, 64, 480, 33, 1024, 200];
        let (mut at, mut k) = (0usize, 0usize);
        while at < len {
            let n = sizes[k % sizes.len()].min(len - at);
            k += 1;
            let mut buffer = Buffer::default();
            let (l, r) = (&mut got_l[at..at + n], &mut got_r[at..at + n]);
            // SAFETY: both slices live until the end of this iteration and have `n` samples.
            unsafe {
                buffer.set_slices(n, |slices| {
                    slices.clear();
                    slices.push(&mut *l);
                    slices.push(&mut *r);
                });
            }
            let mut aux = AuxiliaryBuffers { inputs: &mut [], outputs: &mut [] };
            assert!(matches!(plugin.process(&mut buffer, &mut aux, &mut StubProcess), ProcessStatus::Normal));
            at += n;
        }
        // the engine is block-size independent, so the two must agree to the last bit
        assert_eq!(got_l, want_l);
        assert_eq!(got_r, want_r);
        assert!(got_l.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn the_window_gets_a_picture_of_the_sound() {
        let r = Readout::default();
        // nothing heard yet: nothing to draw, and no panic
        r.publish(&calmwave_dsp::Analysis::default(), true);
        assert_eq!(r.spec_range.load(Ordering::Relaxed), NO_RANGE);

        let mut p = Processor::new(48_000.0, 1);
        let mut x: Vec<f32> = (0..48_000).map(|i| 0.3 * (i as f32 * 0.05).sin() + 0.01 * ((i * 7919 % 101) as f32 / 50.0 - 1.0)).collect();
        p.process_interleaved(&mut x);
        r.publish(p.analysis(), true);
        let range = r.spec_range.load(Ordering::Relaxed);
        assert_ne!(range, NO_RANGE);
        let (first, last) = ((range >> 16) as usize, (range & 0xffff) as usize);
        assert!(first < last && last < SPEC_COLS, "{first}..{last}");
        assert!(r.spec.iter().all(|v| v.get().is_finite()));
        assert!(r.spec[3 * SPEC_COLS + last].get() > 0.0, "the output line has data");
        assert!(r.in_level.get() > 0.0);
    }
}
