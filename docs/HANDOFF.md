# Calmwave — developer handoff

Written 2026-11-27 at the end of the first "make it behave in real hosts" round. Read this first when you
pick the project up again, then `README.md` for the DSP/network details and `docs/VST-PLAYBOOK.md` for the
general lessons that apply to any other VST you build.

## 1. What exists

| Part | Folder | Notes |
|---|---|---|
| DSP engine | `dsp/` | STFT engine + 3-way GRU network (≈427k parameters), classic trackers when AI is off. Crate `calmwave-dsp`, MIT. Weights in `dsp/model/calmwave_net.bin`. |
| Standalone app | `src/` | eframe/egui app: open a WAV, play, knobs, *Save cleaned…*. MIT. |
| VST3 plugin | `vst3/` | nih-plug + nih_plug_egui. **Its own Cargo workspace** (so the app never needs the plugin framework). GPL-3.0-or-later. |
| Training scripts | `train/` | Python/PyTorch: data synthesis, training, benchmark (`train/bench`). The data (`train/data`, ≈43 GB) is **not** in the repo — see README "Training the network yourself". |
| Dev kit | `devkit/` | Windows helper scripts for installing and testing a VST3 in real hosts (section 5). |

## 2. Build, test, install

```powershell
# engine tests (includes the Rust-vs-Python reference test)
cd dsp ; cargo test

# standalone app
cargo run --release

# VST3 plugin  ->  vst3/bundle/Calmwave.vst3
cd vst3 ; powershell -File build-vst3.ps1

# look at the plugin window without any host (demo speech fed in)
cd vst3
$env:CALMWAVE_PREVIEW_DEMO = "1"
cargo run --release --features standalone --bin calmwave-preview -- --backend dummy
```

Install = copy `vst3/bundle/Calmwave.vst3` into `C:\Program Files\Common Files\VST3`. That folder needs
administrator rights and the DLL is **locked while any host has the plugin loaded** — close the host first.
`devkit/install-vst3.ps1` does the elevated copy and verifies a SHA-256 match (a plain `Copy-Item` that fails
silently once cost a debugging round: the install "succeeded" but the old build stayed).

Toolchain used: Rust 1.99, `nih_plug` + `nih_plug_egui` pinned to rev `de42101…` (see `vst3/Cargo.toml`),
egui 0.31.1, baseview via nih_plug_egui.

## 3. What changed in this round (and why)

1. **Mouse wheel on knobs** (`vst3/src/lib.rs`, `knob()`): knobs only handled drag, double-click and typed
   values. Added wheel support: one notch = 2 % of the range, Shift = 0.2 %. Uses
   `ui.input(|i| i.smooth_scroll_delta.y)` while the knob is hovered, wrapped in
   `begin_set_parameter / set_parameter_normalized / end_set_parameter` so hosts record it as one gesture.
2. **Bypass button did nothing in SoundCraft** (worked in REAPER): the parameter was created with
   `BoolParam::new("Bypass", false).make_bypass()`, which sets the VST3 `kIsBypass` flag. SoundCraft's
   VST3 host (`crates/vst3-host`) deliberately hides `kIsBypass` parameters and drops edits to them. It is now a
   plain on/off parameter. Host-level bypass (REAPER's own, SoundCraft Ctrl+click on the insert slot) is
   unaffected. Trade-off: hosts that link the official bypass flag to their bypass button lose that link.

## 4. Known issues / ideas for next time

* Observed: the first click on a freshly opened plugin window was ignored in the standalone preview and in
  SoundCraft; a second click worked. Cause not investigated (probably window focus in egui/baseview).
* The plugin window appeared not to be resizable (fixed `EguiState` size). A resizable editor could help on
  high-DPI screens.
* SoundCraft (pre-alpha) sometimes starts minimised (window parked at -32000,-32000) after a restart; its
  screenshot call then times out until the window is restored (`ShowWindow(hwnd, SW_RESTORE)`). REAPER was the
  more dependable reference host.
* The network is trained on English audiobooks + generated/ESC-50 backgrounds; ESC-50 is **non-commercial**
  (CC BY-NC 3.0). Retrain without it before any commercial use. Real songs and real room impulse responses
  are untested (see README "Possible next steps").
* Latency is ≈11 ms (512 samples at 44.1/48 kHz) and is reported to the host.

## 5. How the plugin was tested in hosts (repeatable)

* **REAPER 7** (free evaluation) driven through the `reaper-mcp-server` MCP (pip package, uses python-reapy;
  REAPER must be running and `reapy.configure_reaper()` must have been run once with REAPER open).
  `devkit/reaper_mcp_smoke.py` creates a track, imports audio and adds the plugin; `reapy` then reads the
  parameter values. **Parameter reads in REAPER lag by about two seconds** — wait before concluding that a
  value did not change.
* **SoundCraft** (`soundcraft-cli`): start the app with `--control 7801`, then `soundcraft-cli app --port 7801
  mix.insert ...` / `session.inspect '{"detail":"full"}'` to add the plugin and read its parameters.
* **Mouse input**: posting window messages (`PostMessage`) had no effect on the egui window in these tests, and a
  very quick press/release gave unreliable results. Real `mouse_event` input with ~500 ms hover and a
  ≥150 ms press worked (clicks, drags and the wheel).
  `devkit/winui.ps1` wraps this and also captures a window with `PrintWindow` even when covered.
* Always put the test host window where nothing (video players!) covers it, or the clicks land elsewhere.

## 6. Housekeeping rules that worked

* Back up the installed plugin and the source before every change; keep each build with a name.
* After every install compare hashes of the build and the installed file.
* Change one thing at a time and re-test with the same real-mouse recipe.
