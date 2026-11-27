# VST3 development playbook (lessons from Calmwave)

For the next plugin. Everything here was learned on Windows 11 with Rust + nih-plug + egui; the host
lessons apply to any framework.

## 1. Project skeleton that worked

* Keep the **DSP engine in its own crate** (`dsp/`, no plugin framework) and test it offline with
  `cargo test` — including a test that reproduces the training framework's output bit-for-bit if you use ML.
* Put the plugin in a **separate Cargo workspace** (`vst3/`) so the engine and any app never depend on the
  plugin framework. Pin `nih_plug` / `nih_plug_egui` to an exact git `rev`.
* Ship a **standalone preview binary** (`--features standalone`, `nih_plug/standalone`, `--backend dummy`) that opens
  the plugin window with a demo signal. It is the fastest way to iterate on the GUI and to screenshot it.
* A `build-vst3.ps1` that builds, assembles `Contents/x86_64-win/<Name>.vst3` and copies licence notices into
  `Contents/Resources`.

## 2. GUI checklist (egui via nih_plug_egui)

Every control should support all of: drag (vertical, Shift = fine), **mouse wheel** (call
`begin_set_parameter` / `set_parameter_normalized` / `end_set_parameter` so the host records one gesture),
double-click reset, and typing a value. Calmwave shipped without the wheel and users noticed.
Show a hint line that lists the gestures. Use `setter.begin/set/end` for every change, never write the
parameter directly.

## 3. Host compatibility traps

| Trap | Symptom | Fix |
|---|---|---|
| `BoolParam::make_bypass()` (VST3 `kIsBypass`) | Plugin's own Bypass button does **nothing in SoundCraft** (its host hides `kIsBypass` params and drops edits); fine in REAPER | Use a normal on/off parameter and let the host's own bypass handle host-level bypass. |
| DLL locked while a host has the plugin loaded | `Copy-Item` into `C:\Program Files\Common Files\VST3` fails or silently keeps the old file | Close every host first; install with `devkit/install-vst3.ps1` (hash-verified). |
| Parameter order / ids | nih-plug ids are hashes of the `#[id = "..."]` strings; changing them breaks saved sessions | Never rename an `#[id]` once released. |
| Latency | Wrong alignment against other tracks | `context.set_latency_samples(...)` in `initialize`. |
| Plugin window bigger than the host's frame (seen with iZotope RX inside SoundCraft on a 125 % display) | Cut-off window, extra space just stays black | Host-side DPI problem. Workaround for that host only: set the host exe to *DPI unaware* via `HKCU\...\AppCompatFlags\Layers` (`~ DPIUNAWARE`). Not a plugin bug. |

Host notes: **REAPER** (free evaluation, fully functional) is the most dependable reference host and has
community MCP servers; **SoundCraft** is pre-alpha but scriptable (`--control PORT` + `soundcraft-cli app ...`).
A community MCP server for Cakewalk SONAR also exists (wushiray/cakewalkmcp) — untested here.

## 4. Test recipe (do this before you say "fixed")

1. Build → back up the installed plugin → install (hash check).
2. Close every host, reopen, **rescan** if the host caches plugin lists.
3. In REAPER (via MCP / reapy): create a track, import audio, add the plugin, open its UI, then drive the
   window with **real mouse input** (`devkit/winui.ps1`): ~500 ms hover, ≥150 ms press. Posting window messages
   and very short clicks gave false negatives.
4. Read parameters back **after waiting ~2 s** (REAPER's readback lags) and take a screenshot
   (`Capture-Window`, which uses `PrintWindow` and works even if the window is covered).
5. Repeat the click/wheel test in a second host. Bugs that appear in only one host are usually host quirks
   (like the bypass flag) — read that host's source if it is open source.
6. Control tests matter: before concluding "wheel does nothing", prove your input method works with something
   that must work (a knob drag).

## 5. Things that wasted time

* Testing while a full-screen video player covered the screen — clicks went to the player.
* Trusting a one-shot synthetic click as a "negative" result.
* Installing while a host held the DLL (the script reported success).
* Reading REAPER parameters immediately after changing them.

## 6. Licensing reminders

* nih-plug's VST3 bindings are GPLv3 → a distributed VST3 build must be GPLv3 (this repo says so).
* Check every training dataset's licence (ESC-50 is CC BY-NC: no commercial use of a model trained with it
  unless you retrain without it). Keep the attribution files in the VST3 bundle's `Resources`.

## 7. Ideas queue for other VSTs

* Reuse `knob()` (drag + wheel + double-click + typed value) and the spectrum / share-bar drawing from
  `vst3/src/lib.rs` as a small shared crate.
* Add a resizable editor and a scale-factor option.
* A CI job that builds the VST3 and runs the engine tests on every push.
