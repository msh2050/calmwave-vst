//! Calmwave - a voice / ambience / echo cleanup tool (standalone app).
//! The same engine is wrapped as a VST3 plugin in the `vst3` folder.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod applog;
mod demo;
mod engine;
mod settings;
mod wavio;
mod widgets;

use std::path::PathBuf;

fn main() -> eframe::Result {
    applog::init();
    let args: Vec<String> = std::env::args().collect();
    let shot = args
        .iter()
        .position(|a| a == "--screenshot")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from);
    // a WAV file given on the command line (or dropped onto the program) opens at start
    let open = args
        .iter()
        .enumerate()
        .skip(1)
        .find(|(i, a)| !a.starts_with("--") && args.get(i - 1).map(|p| p != "--screenshot").unwrap_or(true))
        .map(|(_, a)| PathBuf::from(a));

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Calmwave")
        .with_inner_size([1000.0, 700.0])
        .with_min_inner_size([920.0, 660.0]);
    if shot.is_some() {
        viewport = viewport.with_active(false);
        #[cfg(windows)]
        {
            viewport = viewport.with_window_level(egui::WindowLevel::AlwaysOnBottom);
        }
    }

    #[allow(unused_mut)]
    let mut options = eframe::NativeOptions { viewport, ..Default::default() };
    #[cfg(target_os = "macos")]
    if shot.is_some() {
        options.event_loop_builder = Some(Box::new(|builder| {
            use winit::platform::macos::EventLoopBuilderExtMacOS;
            builder.with_activate_ignoring_other_apps(false);
        }));
    }

    let shot_req = shot.map(app::ShotRequest::new);
    eframe::run_native(
        "Calmwave",
        options,
        Box::new(move |cc| Ok(Box::new(app::CalmwaveApp::new(cc, shot_req, open)))),
    )
}
