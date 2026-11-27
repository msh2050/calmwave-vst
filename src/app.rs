//! The Calmwave window.

use crate::applog;
use crate::engine::{self, lock, Engine, Output, SharedEngine};
use crate::settings::{self, Saved};
use crate::wavio::{self, Clip};
use crate::widgets::{self, *};
use calmwave_dsp::presets::{effective_parts_db, Preset, PRESETS};
use calmwave_dsp::{Analysis, Settings, MAX_DB, MIN_DB};
use egui::{Align, Button, Color32, CornerRadius, FontId, Frame, Layout, Margin, RichText, Stroke, Vec2};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PART_NAMES: [&str; 3] = ["Voice", "Ambience", "Echo"];
const PART_HINTS: [&str; 3] = [
    "The direct sound of the voice",
    "Fans, hum, traffic, sirens, music",
    "The room's reflections trailing the voice",
];
const PART_COLORS: [Color32; 3] = [VOICE, AMBIENCE, ECHO];

/// How long after the last change the settings file is written.
const SAVE_DELAY: Duration = Duration::from_secs(1);
/// How often a lost sound output is tried again.
const RECONNECT_EVERY: Duration = Duration::from_secs(2);

pub struct ShotRequest {
    pub path: PathBuf,
    frames: u32,
    requested: bool,
    done: Arc<AtomicBool>,
}

impl ShotRequest {
    pub fn new(path: PathBuf) -> Self {
        Self { path, frames: 0, requested: false, done: Arc::new(AtomicBool::new(false)) }
    }
}

/// A recording read in the background: (which request, the file, the result).
type Loaded = (u64, PathBuf, Result<Clip, String>);
/// The sound card's new rate and the recording prepared for it (None: nothing was loaded),
/// together with the recording it was made from.
type Retargeted = (u32, Option<Arc<Clip>>, Option<Arc<Clip>>);

pub struct CalmwaveApp {
    ctx: egui::Context,
    engine: SharedEngine,
    output: Option<Output>,
    audio_note: String,
    /// The sound output the person chose (None = the system's default) and the ones last seen.
    preferred_device: Option<String>,
    devices: Vec<String>,
    devices_checked: Option<Instant>,
    reconnect_at: Option<Instant>,
    rate_tx: Sender<Retargeted>,
    rate_rx: Receiver<Retargeted>,
    rate_change_pending: bool,
    parts: [f32; 3],
    solo: [bool; 3],
    mute: [bool; 3],
    sensitivity: f32,
    room: f32,
    output_db: f32,
    bypass: bool,
    ai: bool,
    silence: f32,
    preset: &'static str,
    analysis: Analysis,
    playing: bool,
    last_tick: Option<Instant>,
    status: String,
    // opening a file (in the background)
    load_gen: u64,
    loading: Option<String>,
    load_tx: Sender<Loaded>,
    load_rx: Receiver<Loaded>,
    folder: Option<PathBuf>,
    // saving the cleaned file (in the background)
    export_result: Arc<Mutex<Option<String>>>,
    exporting: bool,
    export_progress: Arc<AtomicU32>,
    export_cancel: Arc<AtomicBool>,
    // what is remembered between runs
    saved_last: Saved,
    save_due: Option<Instant>,
    persist: bool,
    shot: Option<ShotRequest>,
}

impl CalmwaveApp {
    pub fn new(cc: &eframe::CreationContext<'_>, shot: Option<ShotRequest>, open: Option<PathBuf>) -> Self {
        setup_style(&cc.egui_ctx);
        // In picture mode we never touch the sound card or the saved settings.
        let persist = shot.is_none();
        let saved = if persist { settings::load() } else { Saved::default() };
        let preferred_device = saved.device.clone();
        let rate = if shot.is_some() { 48_000 } else { engine::output_rate(preferred_device.as_deref()).unwrap_or(48_000) };
        let engine: SharedEngine = Arc::new(Mutex::new(Engine::new(rate)));
        let demo = Clip::new("Demo - voice in a noisy room".into(), crate::demo::make_demo(rate as f32, 9.0), rate);
        {
            let mut e = lock(&engine);
            e.clip = Some(Arc::new(demo));
            if shot.is_some() {
                // start mid-sentence so the picture shows speech, not a pause
                e.playing = true;
                e.pos = (2.4 * rate as f32) as usize;
            }
        }
        let (load_tx, load_rx) = channel();
        let (rate_tx, rate_rx) = channel();
        let mut app = Self {
            ctx: cc.egui_ctx.clone(),
            engine,
            output: None,
            audio_note: if shot.is_some() { "Preview mode (silent)".to_string() } else { String::new() },
            preferred_device,
            devices: Vec::new(),
            devices_checked: None,
            reconnect_at: None,
            rate_tx,
            rate_rx,
            rate_change_pending: false,
            parts: saved.parts,
            solo: [false; 3],
            mute: [false; 3],
            sensitivity: saved.sensitivity,
            room: saved.room,
            output_db: saved.output_db,
            bypass: false,
            ai: saved.ai,
            silence: saved.silence,
            preset: PRESETS.iter().find(|p| p.name == saved.preset).map_or("Custom", |p| p.name),
            analysis: Analysis::default(),
            playing: false,
            last_tick: None,
            status: "Demo recording loaded - press Play, or open your own WAV file.".into(),
            load_gen: 0,
            loading: None,
            load_tx,
            load_rx,
            folder: saved.folder.as_ref().map(PathBuf::from),
            export_result: Arc::new(Mutex::new(None)),
            exporting: false,
            export_progress: Arc::new(AtomicU32::new(0)),
            export_cancel: Arc::new(AtomicBool::new(false)),
            saved_last: saved,
            save_due: None,
            persist,
            shot,
        };
        if app.shot.is_none() {
            app.connect_output();
        }
        if let Some(p) = open {
            app.load_file(p);
        }
        app
    }

    fn apply_preset(&mut self, p: Preset) {
        self.parts = p.parts;
        self.sensitivity = p.sensitivity;
        self.room = p.room;
        self.output_db = p.output;
        self.solo = [false; 3];
        self.mute = [false; 3];
        self.preset = p.name;
    }

    fn effective_settings(&self) -> Settings {
        let [voice_db, ambience_db, echo_db] = effective_parts_db(self.parts, self.mute, self.solo);
        Settings {
            voice_db,
            ambience_db,
            echo_db,
            output_db: self.output_db,
            sensitivity: self.sensitivity,
            room_size: self.room,
            bypass: self.bypass,
            ai: self.ai,
            silence: self.silence,
        }
    }

    // ---------------------------------------------------------------- sound output

    /// Open the chosen sound output (or the default one). If it runs at another rate than the
    /// engine, the recording is first prepared for that rate in the background.
    fn connect_output(&mut self) {
        self.output = None;
        let name = self.preferred_device.clone();
        let Some(rate) = engine::output_rate(name.as_deref()) else {
            self.audio_note = "No sound output - the preview is silent".into();
            self.reconnect_at = Some(Instant::now() + RECONNECT_EVERY);
            return;
        };
        if rate != lock(&self.engine).rate {
            self.begin_rate_change(rate);
            return;
        }
        match engine::start_output(self.engine.clone(), name.as_deref()) {
            Ok(o) if o.rate != rate => {
                // the device changed its format between asking and opening: start over
                applog::line(format!("{} now runs at {} Hz, not {rate} Hz", o.device_name, o.rate));
                drop(o);
                self.begin_rate_change(rate);
            }
            Ok(o) => {
                applog::line(format!("sound output: {} at {} Hz", o.device_name, o.rate));
                self.audio_note = format!("Output: {}", o.device_name);
                self.output = Some(o);
                self.reconnect_at = None;
            }
            Err(e) => {
                applog::line(format!("could not open the sound output: {e}"));
                self.audio_note = format!("No sound output ({e}) - the preview is silent");
                self.reconnect_at = Some(Instant::now() + RECONNECT_EVERY);
            }
        }
    }

    fn begin_rate_change(&mut self, rate: u32) {
        let from = lock(&self.engine).clip.clone();
        self.rate_change_pending = true;
        self.audio_note = format!("Switching to {rate} Hz…");
        let tx = self.rate_tx.clone();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let prepared = from.as_ref().map(|c| Arc::new(c.retargeted(rate)));
            let _ = tx.send((rate, prepared, from));
            ctx.request_repaint();
        });
    }

    /// Notice a lost output, try to bring it back, and take in a recording prepared for a new rate.
    fn watch_output(&mut self) {
        let now = Instant::now();
        let lost = self.output.as_ref().is_some_and(|o| o.status.lost.load(Ordering::Relaxed));
        if lost {
            if let Some(o) = self.output.take() {
                applog::line(format!("lost the sound output {}", o.device_name));
            }
            self.audio_note = "Sound output lost - trying to reconnect…".into();
            self.reconnect_at = Some(now + RECONNECT_EVERY);
        } else if let Some(o) = &self.output {
            let n = o.status.dropouts.load(Ordering::Relaxed);
            self.audio_note = if n > 0 { format!("Output: {} ({n} dropouts)", o.device_name) } else { format!("Output: {}", o.device_name) };
        }
        while let Ok((rate, prepared, from)) = self.rate_rx.try_recv() {
            self.rate_change_pending = false;
            let current = lock(&self.engine).clip.clone();
            let same = match (&current, &from) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
            if !same {
                // another recording was opened meanwhile: prepare that one instead
                self.begin_rate_change(rate);
                continue;
            }
            let replaced = lock(&self.engine).change_rate(rate, prepared);
            drop(replaced);
            applog::line(format!("engine now runs at {rate} Hz"));
            self.connect_output();
        }
        if self.output.is_none() && !self.rate_change_pending && self.shot.is_none() {
            if let Some(t) = self.reconnect_at {
                if now >= t {
                    self.connect_output();
                }
            }
        }
    }

    // ---------------------------------------------------------------- files

    fn load_file(&mut self, path: PathBuf) {
        let rate = lock(&self.engine).rate;
        self.load_gen += 1;
        let id = self.load_gen;
        let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        self.status = format!("Loading {name}…   (Esc cancels)");
        self.loading = Some(name);
        let (tx, ctx) = (self.load_tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let r = wavio::load_wav(&path, rate);
            let _ = tx.send((id, path, r));
            ctx.request_repaint();
        });
    }

    /// Take in a recording that finished loading (and ignore ones that were cancelled or
    /// replaced by a newer request).
    fn finish_loading(&mut self) {
        while let Ok((id, path, result)) = self.load_rx.try_recv() {
            if id != self.load_gen {
                continue;
            }
            self.loading = None;
            match result {
                Ok(clip) => {
                    let rate = lock(&self.engine).rate;
                    let clip = if clip.sample_rate != rate { clip.retargeted(rate) } else { clip };
                    self.status = format!("Loaded {} ({:.1} s)", clip.name, clip.seconds());
                    if let Some(note) = &clip.note {
                        self.status.push(' ');
                        self.status.push_str(note);
                    }
                    self.folder = path.parent().map(|p| p.to_path_buf());
                    let old = lock(&self.engine).replace_clip(Arc::new(clip));
                    drop(old);
                }
                Err(err) => {
                    applog::line(format!("could not open {}: {err}", path.display()));
                    self.status = err;
                }
            }
        }
    }

    fn open_dialog(&mut self) {
        let mut dialog = rfd::FileDialog::new().add_filter("WAV audio", &["wav", "wave"]);
        if let Some(f) = &self.folder {
            dialog = dialog.set_directory(f);
        }
        if let Some(p) = dialog.pick_file() {
            self.load_file(p);
        }
    }

    fn export_dialog(&mut self) {
        let Some(clip) = lock(&self.engine).clip.clone() else {
            self.status = "Nothing to save - open a recording first.".into();
            return;
        };
        let stem = clip.name.trim_end_matches(".wav").trim_end_matches(".WAV").replace(['/', '\\', ':'], "-");
        let mut dialog = rfd::FileDialog::new().add_filter("WAV audio", &["wav"]).set_file_name(format!("{stem} (cleaned).wav"));
        if let Some(f) = &self.folder {
            dialog = dialog.set_directory(f);
        }
        let Some(path) = dialog.save_file() else {
            return;
        };
        let settings = self.effective_settings();
        let result = self.export_result.clone();
        let (progress, cancel, ctx) = (self.export_progress.clone(), self.export_cancel.clone(), self.ctx.clone());
        progress.store(0f32.to_bits(), Ordering::Relaxed);
        cancel.store(false, Ordering::Relaxed);
        self.exporting = true;
        self.status = "Cleaning and saving…".into();
        std::thread::spawn(move || {
            // the file's own rate and channels, not the sound card's
            let src = clip.export_source();
            let cleaned = calmwave_dsp::render_offline_progress(
                src.samples,
                src.channels,
                src.sample_rate as f32,
                settings,
                calmwave_dsp::net::builtin_model(),
                |p| {
                    progress.store(p.to_bits(), Ordering::Relaxed);
                    ctx.request_repaint();
                    !cancel.load(Ordering::Relaxed)
                },
            );
            let msg = match cleaned {
                None => "Saving cancelled - nothing was written.".to_string(),
                Some(out) => match wavio::save_wav(&path, &out, src.channels, src.sample_rate, src.format) {
                    Ok(()) => format!("Saved {} ({})", path.display(), src.describe()),
                    Err(e) => {
                        applog::line(format!("could not save {}: {e}", path.display()));
                        e
                    }
                },
            };
            *result.lock().unwrap_or_else(|p| p.into_inner()) = Some(msg);
            ctx.request_repaint();
        });
    }

    /// Jump to a point of the recording. While the mouse is still dragging (`settled` false) the
    /// engine just restarts; when the person lets go, a processor that has listened to the
    /// couple of seconds before that point takes over, so what they hear matches what
    /// "Save cleaned" will write for the same moment.
    fn seek_to(&mut self, frac: f32, settled: bool) {
        let (clip, settings, rate) = {
            let e = lock(&self.engine);
            (e.clip.clone(), e.processor.settings(), e.rate)
        };
        let Some(clip) = clip else { return };
        let frame = ((frac * clip.frames() as f32) as usize).min(clip.frames().saturating_sub(1));
        if !settled {
            lock(&self.engine).seek(frame);
            return;
        }
        // The listening takes a few tens of milliseconds, so it is done here, not under the lock
        // the sound card thread needs.
        let preroll = (calmwave_dsp::SEEK_PREROLL_SECONDS * rate as f32) as usize;
        let processor = calmwave_dsp::warmed_up(&clip.samples, 2, rate as f32, settings, frame, preroll);
        let replaced = lock(&self.engine).finish_seek(&clip, frame, processor);
        drop(replaced);
    }

    /// Move `seconds` forward (or back) from where playback is.
    fn jump_seconds(&mut self, seconds: f32) {
        let (frames, pos, rate) = {
            let e = lock(&self.engine);
            match &e.clip {
                Some(c) => (c.frames(), e.pos, c.sample_rate),
                None => return,
            }
        };
        let target = (pos as f32 + seconds * rate as f32).clamp(0.0, frames.saturating_sub(1) as f32);
        self.seek_to(target / frames.max(1) as f32, true);
    }

    fn toggle_play(&mut self) {
        let mut e = lock(&self.engine);
        if e.clip.is_some() {
            e.playing = !e.playing;
        }
    }

    // ---------------------------------------------------------------- what is remembered

    fn current_saved(&self) -> Saved {
        Saved {
            parts: self.parts,
            sensitivity: self.sensitivity,
            room: self.room,
            output_db: self.output_db,
            ai: self.ai,
            silence: self.silence,
            preset: self.preset.to_string(),
            device: self.preferred_device.clone(),
            folder: self.folder.as_ref().map(|f| f.to_string_lossy().to_string()),
        }
    }

    /// Write the settings a moment after the last change (and at once with `now`).
    fn remember(&mut self, now: bool) {
        if !self.persist {
            return;
        }
        let cur = self.current_saved();
        if cur != self.saved_last {
            self.saved_last = cur;
            self.save_due = Some(Instant::now() + SAVE_DELAY);
        }
        if let Some(t) = self.save_due {
            if now || Instant::now() >= t {
                settings::save(&self.saved_last);
                self.save_due = None;
            }
        }
    }

    /// Push settings, run the silent preview if there is no sound card, copy the analysis.
    fn tick(&mut self) {
        let s = self.effective_settings();
        let now = Instant::now();
        let dt = self.last_tick.map(|t| (now - t).as_secs_f32()).unwrap_or(0.0);
        self.last_tick = Some(now);
        {
            let mut e = lock(&self.engine);
            e.set_settings(s);
            if self.output.is_none() {
                let mut dt = dt.min(0.1);
                if self.shot.is_some() {
                    dt = dt.max(1.0 / 60.0);
                }
                let frames = (dt * e.rate as f32) as usize;
                if frames > 0 {
                    let mut scratch = vec![0.0f32; frames * 2];
                    e.render(&mut scratch, 2);
                }
            }
            self.playing = e.playing;
            self.analysis.clone_from(e.processor.analysis());
        }
        self.watch_output();
        self.finish_loading();
        if let Some(msg) = self.export_result.lock().unwrap_or_else(|p| p.into_inner()).take() {
            self.status = msg;
            self.exporting = false;
        }
        self.remember(false);
    }

    fn handle_screenshot(&mut self, ctx: &egui::Context) {
        let Some(shot) = &mut self.shot else { return };
        ctx.request_repaint();
        shot.frames += 1;
        if shot.done.load(Ordering::SeqCst) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if shot.frames >= 120 && !shot.requested {
            shot.requested = true;
            let path = shot.path.clone();
            let done = shot.done.clone();
            let ctx2 = ctx.clone();
            ctx.request_screenshot(move |img| {
                let [w, h] = img.size;
                let mut rgba = Vec::with_capacity(w * h * 4);
                for p in &img.pixels {
                    rgba.extend_from_slice(&[p.r(), p.g(), p.b(), 255]);
                }
                if let Some(dir) = path.parent() {
                    let _ = std::fs::create_dir_all(dir);
                }
                if let Err(e) = image::save_buffer(&path, &rgba, w as u32, h as u32, image::ColorType::Rgba8) {
                    eprintln!("could not save screenshot: {e}");
                }
                done.store(true, Ordering::SeqCst);
                ctx2.request_repaint();
            });
        }
        if shot.frames > 900 {
            eprintln!("screenshot timed out");
            std::process::exit(2);
        }
    }

    // ---------------------------------------------------------------- drawing

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            let (r, _) = ui.allocate_exact_size(Vec2::new(26.0, 26.0), egui::Sense::hover());
            let p = ui.painter();
            p.circle_filled(r.center(), 12.0, PANEL_HI);
            for (i, c) in [VOICE, AMBIENCE, ECHO].iter().enumerate() {
                let y = r.center().y + (i as f32 - 1.0) * 5.0;
                let w = [7.0, 9.0, 5.0][i];
                p.line_segment([egui::pos2(r.center().x - w, y), egui::pos2(r.center().x + w, y)], Stroke::new(2.5, *c));
            }
            ui.label(RichText::new("CALMWAVE").font(FontId::proportional(20.0)).strong().color(TEXT));
            ui.label(RichText::new("voice · ambience · echo").color(DIM));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let bypass = ui.add(Button::new(RichText::new("  Bypass  ").strong()).selected(self.bypass));
                if bypass.clicked() {
                    self.bypass = !self.bypass;
                }
                bypass.on_hover_text("Hear the original sound (A/B compare)");
                let ai_label = if self.ai { "  AI on  " } else { "  AI off  " };
                let ai = ui.add(Button::new(RichText::new(ai_label).strong()).selected(self.ai));
                if ai.clicked() {
                    self.ai = !self.ai;
                }
                ai.on_hover_text(
                    "AI: Calmwave's own neural network splits every frequency into voice, echo and background.\nOff: the classic noise and echo trackers.",
                );
                // voice-heard light, driven by the network
                let (r, _) = ui.allocate_exact_size(Vec2::new(64.0, 26.0), egui::Sense::hover());
                let p = ui.painter();
                let v = if self.ai { self.analysis.voice_activity.clamp(0.0, 1.0) } else { 0.0 };
                let c = r.left_center() + Vec2::new(8.0, 0.0);
                p.circle_filled(c, 5.5, widgets::with_alpha(VOICE, (40.0 + 215.0 * v) as u8));
                p.circle_stroke(c, 5.5, Stroke::new(1.0, widgets::with_alpha(VOICE, 140)));
                p.text(
                    c + Vec2::new(10.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    "voice",
                    FontId::proportional(12.0),
                    if v > 0.5 { TEXT } else { DIM },
                );
                egui::ComboBox::from_id_salt("preset")
                    .selected_text(self.preset)
                    .width(170.0)
                    .show_ui(ui, |ui| {
                        for p in PRESETS {
                            if ui.selectable_label(self.preset == p.name, p.name).clicked() {
                                self.apply_preset(p);
                            }
                        }
                    });
                ui.label(RichText::new("Preset").color(DIM));
            });
        });
    }

    fn part_card(&mut self, ui: &mut egui::Ui, i: usize, width: f32) {
        let color = PART_COLORS[i];
        let any_solo = self.solo.iter().any(|s| *s);
        let audible = !self.mute[i] && (!any_solo || self.solo[i]) && !self.bypass;
        let share = [self.analysis.share_voice, self.analysis.share_ambience, self.analysis.share_echo][i];
        Frame::new()
            .fill(PANEL)
            .corner_radius(CornerRadius::same(10))
            .stroke(Stroke::new(1.0, if audible { widgets::with_alpha(color, 90) } else { LINE }))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(width);
                ui.vertical_centered(|ui| {
                    let before = self.parts[i];
                    let r = knob(ui, &mut self.parts[i], (MIN_DB, MAX_DB), 0.0, 84.0, color, PART_NAMES[i], fmt_db, audible);
                    if r.changed() && before != self.parts[i] {
                        self.preset = "Custom";
                    }
                    ui.label(RichText::new(PART_HINTS[i]).size(11.0).color(DIM));
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let total = 3.0 * 34.0 + 2.0 * ui.spacing().item_spacing.x;
                        ui.add_space(((ui.available_width() - total) / 2.0).max(0.0));
                        let solo = ui.add(Button::new(RichText::new("S").strong()).selected(self.solo[i]).min_size(Vec2::new(34.0, 22.0)));
                        if solo.on_hover_text("Solo: hear only this part").clicked() {
                            self.solo[i] = !self.solo[i];
                        }
                        let mute = ui.add(Button::new(RichText::new("M").strong()).selected(self.mute[i]).min_size(Vec2::new(34.0, 22.0)));
                        if mute.on_hover_text("Mute this part").clicked() {
                            self.mute[i] = !self.mute[i];
                        }
                        let reset = ui.add(Button::new("0").min_size(Vec2::new(34.0, 22.0)));
                        if reset.on_hover_text("Back to 0 dB").clicked() {
                            self.parts[i] = 0.0;
                            self.preset = "Custom";
                        }
                    });
                    ui.add_space(2.0);
                    ui.label(RichText::new(format!("{:.0}% of the sound", share * 100.0)).size(11.0).color(color));
                });
            });
    }

    fn side_card(&mut self, ui: &mut egui::Ui, width: f32) {
        Frame::new()
            .fill(PANEL)
            .corner_radius(CornerRadius::same(10))
            .stroke(Stroke::new(1.0, LINE))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(width);
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    let r1 = knob(ui, &mut self.sensitivity, (0.0, 1.0), 0.5, 46.0, NEUTRAL, "Sensitivity", |v| format!("{:.0}%", v * 100.0), true)
                        .on_hover_text("How eagerly sound is treated as background or echo");
                    let r2 = knob(ui, &mut self.room, (0.2, 2.0), 0.6, 46.0, NEUTRAL, "Room size", |v| format!("{v:.2} s"), true)
                        .on_hover_text("How long the room's echo lasts");
                    let r3 = knob(ui, &mut self.silence, (0.0, 1.0), 0.5, 46.0, AMBIENCE, "Silence", |v| format!("{:.0}%", v * 100.0), self.ai)
                        .on_hover_text("Silence cleanup: when nobody speaks, the AI hands leftover noise to the background\nand turns background and echo down further (up to 3x their setting). Needs AI on.");
                    if r1.changed() || r2.changed() || r3.changed() {
                        self.preset = "Custom";
                    }
                });
                ui.horizontal(|ui| {
                    knob(ui, &mut self.output_db, (-24.0, 12.0), 0.0, 46.0, NEUTRAL, "Output", |v| format!("{v:+.1} dB"), true);
                    ui.add_space(14.0);
                    meter(ui, self.analysis.in_level, "IN", Vec2::new(18.0, 98.0));
                    ui.add_space(6.0);
                    meter(ui, self.analysis.out_level, "OUT", Vec2::new(18.0, 98.0));
                });
                });
            });
    }

    /// Choose which sound output to play through.
    fn device_picker(&mut self, ui: &mut egui::Ui) {
        let shown = self.preferred_device.clone().unwrap_or_else(|| "System default".to_string());
        let mut chosen: Option<Option<String>> = None;
        egui::ComboBox::from_id_salt("device")
            .selected_text(RichText::new(widgets::display_text(&shown)).size(11.0))
            .width(200.0)
            .show_ui(ui, |ui| {
                // listing the outputs takes a moment, so not on every frame the menu is open
                if self.devices_checked.is_none_or(|t| t.elapsed() > Duration::from_secs(2)) {
                    self.devices = engine::output_device_names();
                    self.devices_checked = Some(Instant::now());
                }
                if ui.selectable_label(self.preferred_device.is_none(), "System default").clicked() {
                    chosen = Some(None);
                }
                for d in &self.devices {
                    if ui.selectable_label(self.preferred_device.as_deref() == Some(d.as_str()), widgets::display_text(d)).clicked() {
                        chosen = Some(Some(d.clone()));
                    }
                }
            });
        if let Some(choice) = chosen {
            if choice != self.preferred_device {
                self.preferred_device = choice;
                self.connect_output();
            }
        }
    }

    fn transport(&mut self, ui: &mut egui::Ui) {
        let (playing, looping, clip, pos) = {
            let e = lock(&self.engine);
            (e.playing, e.looping, e.clip.clone(), e.pos)
        };
        ui.horizontal(|ui| {
            let big = Vec2::new(78.0, 28.0);
            if ui.add(Button::new("Open…").min_size(big)).on_hover_text("Open a WAV recording").clicked() {
                self.open_dialog();
            }
            let label = if playing { "Pause" } else { "Play" };
            if ui.add(Button::new(RichText::new(label).strong()).selected(playing).min_size(big)).on_hover_text("Space").clicked() {
                self.toggle_play();
            }
            if ui.add(Button::new("Stop").min_size(big)).clicked() {
                let mut e = lock(&self.engine);
                e.playing = false;
                e.seek(0);
            }
            if ui.add(Button::new("Loop").selected(looping).min_size(Vec2::new(56.0, 28.0))).clicked() {
                let mut e = lock(&self.engine);
                e.looping = !e.looping;
            }
            if self.exporting {
                let p = f32::from_bits(self.export_progress.load(Ordering::Relaxed)).clamp(0.0, 1.0);
                ui.add(egui::ProgressBar::new(p).desired_width(110.0).text(format!("{:.0}%", p * 100.0)));
                if ui.add(Button::new("Cancel").min_size(Vec2::new(60.0, 28.0))).on_hover_text("Stop cleaning; nothing is written").clicked() {
                    self.export_cancel.store(true, Ordering::Relaxed);
                }
            } else {
                let save = ui.add(Button::new("Save cleaned…").min_size(Vec2::new(110.0, 28.0)));
                if save.on_hover_text("Clean the whole recording and save it as a WAV").clicked() {
                    self.export_dialog();
                }
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some(c) = &clip {
                    let t = pos as f32 / c.sample_rate as f32;
                    ui.label(RichText::new(format!("{} / {}", mmss(t), mmss(c.seconds()))).monospace().color(TEXT));
                    ui.label(RichText::new(widgets::display_text(&c.name)).color(DIM));
                }
            });
        });
        ui.add_space(4.0);
        let frac = clip.as_ref().map(|c| pos as f32 / c.frames().max(1) as f32).unwrap_or(0.0);
        if let Some(s) = waveform(ui, clip.as_ref().map(|c| c.overview.as_slice()), frac, 54.0) {
            self.seek_to(s.frac, s.settled);
        }
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new(widgets::display_text(&self.status)).size(11.0).color(DIM));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                self.device_picker(ui);
                ui.label(RichText::new(&self.audio_note).size(11.0).color(DIM));
            });
        });
    }
}

fn mmss(t: f32) -> String {
    let t = t.max(0.0);
    format!("{}:{:04.1}", (t / 60.0) as u32, t % 60.0)
}

fn setup_style(ctx: &egui::Context) {
    widgets::add_fallback_fonts(ctx);
    let mut v = egui::Visuals::dark();
    v.panel_fill = BG;
    v.window_fill = PANEL;
    v.extreme_bg_color = Color32::from_rgb(0x0d, 0x0f, 0x14);
    v.widgets.inactive.weak_bg_fill = PANEL_HI;
    v.widgets.inactive.bg_fill = PANEL_HI;
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(0x30, 0x35, 0x44);
    v.widgets.active.weak_bg_fill = Color32::from_rgb(0x3a, 0x40, 0x52);
    v.selection.bg_fill = Color32::from_rgb(0x7a, 0x52, 0x1c);
    v.selection.stroke = Stroke::new(1.0, VOICE);
    ctx.set_visuals(v);
    ctx.global_style_mut(|s| {
        s.spacing.item_spacing = Vec2::new(8.0, 6.0);
        s.spacing.button_padding = Vec2::new(8.0, 4.0);
    });
}

impl eframe::App for CalmwaveApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.tick();
        self.handle_screenshot(&ctx);

        // keyboard + drag-and-drop
        if !ctx.egui_wants_keyboard_input() {
            let (space, open, left, right, home, esc) = ctx.input(|i| {
                (
                    i.key_pressed(egui::Key::Space),
                    i.modifiers.command && i.key_pressed(egui::Key::O),
                    i.key_pressed(egui::Key::ArrowLeft),
                    i.key_pressed(egui::Key::ArrowRight),
                    i.key_pressed(egui::Key::Home),
                    i.key_pressed(egui::Key::Escape),
                )
            });
            if space {
                self.toggle_play();
            }
            if open {
                self.open_dialog();
            }
            if left {
                self.jump_seconds(-5.0);
            }
            if right {
                self.jump_seconds(5.0);
            }
            if home {
                lock(&self.engine).seek(0);
            }
            if esc && self.loading.is_some() {
                self.load_gen += 1; // whatever is being read is no longer wanted
                self.loading = None;
                self.status = "Opening cancelled.".into();
            }
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if let Some(p) = dropped.into_iter().next() {
            self.load_file(p);
        }

        egui::Panel::top("header")
            .frame(Frame::new().fill(PANEL).inner_margin(Margin::symmetric(14, 10)))
            .show(ui, |ui| self.header(ui));
        egui::Panel::bottom("transport")
            .frame(Frame::new().fill(PANEL).inner_margin(Margin::symmetric(14, 10)))
            .show(ui, |ui| self.transport(ui));
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(14)))
            .show(ui, |ui| {
                let shown = [!self.mute[0], !self.mute[1], !self.mute[2]];
                let spec_h = (ui.available_height() - 285.0).clamp(120.0, 420.0);
                spectrum(ui, &self.analysis, spec_h, shown);
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("What's in the sound").size(11.0).color(DIM));
                    let w = (ui.available_width() - 4.0).max(50.0);
                    share_bar(ui, [self.analysis.share_voice, self.analysis.share_ambience, self.analysis.share_echo], w);
                });
                ui.add_space(8.0);
                let gap = 10.0;
                let total = ui.available_width();
                let side_w = 236.0;
                let card_w = ((total - (side_w + 22.0) - 3.0 * gap) / 3.0 - 22.0).max(140.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for i in 0..3 {
                        self.part_card(ui, i, card_w);
                    }
                    self.side_card(ui, side_w);
                });
            });

        // keep the meters and the picture moving while something is happening, otherwise rest
        let busy = self.playing || self.exporting || self.loading.is_some() || self.rate_change_pending;
        ctx.request_repaint_after(Duration::from_millis(if busy { 16 } else { 100 }));
        let _ = PART_NAMES.len();
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.remember(true);
    }
}
