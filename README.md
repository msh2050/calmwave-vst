# Calmwave

**English** · [العربية](README.ar.md)

**Voice cleanup in three knobs — a standalone app and a VST3 plugin with a small neural network, written in Rust.**

<p align="center">
  <img src="docs/images/plugin.png" alt="Calmwave VST3 plugin window" width="640"><br>
  <em>The VST3 plugin window</em>
</p>
<p align="center">
  <img src="docs/images/app.png" alt="Calmwave standalone app" width="640"><br>
  <em>The standalone app with its demo recording</em>
</p>

| | |
|---|---|
| **Plugin** | VST3 (Windows), built with [nih-plug](https://github.com/robbert-vdh/nih-plug) + egui — GPL-3.0-or-later |
| **App / engine** | Rust, egui — MIT |
| **Tested in** | REAPER 7, SoundCraft (pre-alpha) |
| **Docs** | [Developer handoff](docs/HANDOFF.md) · [VST development playbook](docs/VST-PLAYBOOK.md) |

Voice cleanup in three knobs: **Voice**, **Ambience** (background: fans, hum, hiss, traffic, sirens, music) and
**Echo** (the room's reflections). Each part can be turned down, turned off, boosted, soloed or muted.
At 0 dB on every knob the sound passes through unchanged.

## Standalone app
`cargo run --release`. Open or drop a WAV file (a demo recording is loaded at start), press Play,
turn the knobs, then use *Save cleaned…* to write the result. The saved file keeps the recording's own sample rate and channels (mono stays mono) and is written as 24-bit, or 32-bit float if the original was float. Clicking the waveform to jump lets the engine listen to the 2.5 s before that point first, so the sound right after a jump is the same as when playing straight through (measured: a 50 dB match, against 13 dB when starting cold). The preview runs at the sound card's rate and the saved file at the file's own rate, so the two match exactly only when those rates are equal.
The **AI on/off** button switches Calmwave's own neural network; the *voice* light shows when it hears speech.
You can also start it with a WAV file (`calmwave.exe "my file.wav"`, or drop a file onto the program).
File names in Arabic and other right-to-left scripts are shown with joined letters in the right order.

**Opening, saving and the sound card.** Files open in the background (Esc cancels), and *Save cleaned…*
shows its progress with a Cancel button. The box at the bottom right chooses the sound output; if the
output disappears (unplugged, driver reset) the app says so, keeps running silently and reconnects by
itself, and if the new output runs at another sample rate the recording is prepared for it.
Keys: Space play / pause, Ctrl+O open, Left / Right jump 5 s, Home to the start.
The knobs, the chosen output and the last folder are remembered in `%APPDATA%\Calmwave\settings.txt`
(safe to delete); errors go to `%APPDATA%\Calmwave\calmwave.log`.

**Typing values:** click the number under any knob (in the app and the plugin), type a value
(`-12`, `-12 dB`, `off`, `55` for 55 %) and press Enter; Esc cancels.

**Silence** (Silence cleanup, AI on, default 50 %): when nobody speaks, leftover noise that the network
still called voice is handed to the background, and background and echo are turned down further,
up to three times their knob setting at 100 %. It does nothing when Ambience and Echo are at 0 dB,
so "all at 0 dB" still passes the sound through unchanged. On a 76-second real recording with
Ambience and Echo at -12 dB, the gaps between words lost 10.0 dB with it off, 18.3 dB at 50 % and
28.9 dB at 100 %, while the speech parts changed from -3.2 to -3.6 and -4.0 dB (that figure also
holds the quiet tails of words and the part of the speech that Ambience and Echo remove).
`dsp/examples/analyse.rs` repeats this measurement on any WAV file.

## VST3 plugin
Run `vst3/build-vst3.ps1`. Copy `vst3/bundle/Calmwave.vst3` to
`C:\Program Files\Common Files\VST3`, then rescan plugins in your music software.
The plugin delays the sound by about 11 ms (512 samples at 44.1 and 48 kHz, 1024 at 96 kHz) and
reports this to the host, so the host can compensate. It has an **AI** parameter (on by default).
Its window has the same controls as the app: the sound picture, the preset menu (the same six presets),
Solo / Mute / 0 dB under each of Voice, Ambience and Echo, the *voice* light and the meters. Solo and Mute
are ordinary automatable parameters. A new instance starts on the *Clean voice* preset, like the app
(double-clicking a Voice / Ambience / Echo knob, or its *0* button, sets 0 dB).
`vst3/Cargo.toml` pins the plugin framework (nih-plug) to one exact revision.

To look at the plugin window without a music program, from the `vst3` folder:
`$env:CALMWAVE_PREVIEW_DEMO = "1"; cargo run --release --features standalone --bin calmwave-preview -- --backend dummy`
(the demo variable plays a speech clip through the engine so the window has something to show).
The VST3 interface code it is built on is GPLv3, so sharing the plugin means sharing it under the GPLv3.

## How it works
A short-time Fourier analysis (10.7 ms window, 50 % overlap) splits each moment of sound into frequencies.

* **AI on (default): Calmwave's own 3-way network.** Every 5.3 ms it looks at 55 frequency bands
  (0-8 kHz; 100 Hz wide up to 4 kHz, so almost bin by bin where a voice and a tonal noise such as a
  siren, fan whine or a musical note overlap): each band's level, how far it sits above a running
  floor, and, for the lowest 32 frequencies, how the phase moved since the last frame. A GRU network
  (about 427,000 parameters; it runs about 30 times faster than real time on one core of this
  computer, so a stereo instance needs roughly 3 % of a core) then gives:
  - for each band, the share that is voice, echo and background (they always add up to 1);
  - **phase-aware filters** ("deep filtering", the idea behind DeepFilterNet) for the lowest
    32 frequencies (up to about 3 kHz). They rebuild the voice from the current and three previous
    frames, with its phase, instead of only turning loudness up and down. The filters ease off where
    the network is sure the sound is already clean voice. The voice and "everything else" always add
    back up to the original, so 0 dB on every knob still passes the sound through unchanged.
    (In the current network these filters add little over the plain shares; the training measures
    both.)
  Above 8 kHz the shares of its top three bands carry on. Sensitivity and Room size nudge the
  shares towards background and echo. Where the network hears little voice, the classic background
  tracker may raise the background share (never during speech).
* **AI off: the classic trackers.** Background comes from a minimum-statistics noise tracker with a
  decision-directed Wiener gain (Ephraim & Malah). Echo comes from a statistical late-reverb model
  (Lebart).

### Measured results
Everything below is measured by the scripts in `train/bench/` (`bash bench/evaluate.sh`), on
speakers the network never trained on (LibriSpeech speakers kept out of training).

**1. The original five tests**, signal-to-error against the clean voice in dB (higher is better),
held-out human speaker, rooms and noises from generators the trainer never used:

| Test material | Input | Classic | Previous network | Network now |
|---|---|---|---|---|
| Speech + loud room rumble | -4.8 | 2.0 | 3.6 | 3.5 |
| Speech + noise that changes level | 3.4 | 4.8 | 8.0 | 8.7 |
| Speech + fan and hum | 10.0 | 9.8 | 14.1 | 14.3 |
| Speech + full-band hiss | 19.2 | 20.0 | 26.3 | 26.6 |
| Speech in a reverberant room (Echo off) | 5.3 | 7.3 | 7.8 | 8.0 |

**2. Sirens, fans and appliances, music, alarms.** Three held-out speakers, each mixed with the
sound at three levels (voice 10, 3 and -3 dB above it), Ambience off, Echo 0 dB. Two numbers per
cell: *gain* (how much closer to the clean voice than the mix, SI-SDR in dB) / *quiet-gap cut* (how
much the sound in the pauses of the speech was turned down, dB); higher is better for both.

| Sound mixed with the speech | Classic | Previous network | Network now |
|---|---|---|---|
| **Real recordings (ESC-50 fold 5, never trained on), all** | 2.1 / 13.8 | 3.7 / 16.7 | **6.6 / 24.7** |
| real sirens | 1.5 / 5.9 | 1.5 / 18.7 | 5.2 / 26.8 |
| real car horns | -0.7 / 2.3 | 1.3 / 6.7 | 6.8 / 23.0 |
| real vacuum cleaners | 2.5 / 6.9 | 4.3 / 19.3 | 5.5 / 28.7 |
| real engines | 3.8 / 28.8 | 5.7 / 24.6 | 6.3 / 26.4 |
| real washing machines | 2.6 / 31.9 | 5.2 / 22.7 | 5.5 / 24.1 |
| real helicopters | 7.2 / 29.6 | 6.7 / 19.6 | 8.9 / 22.4 |
| real alarms (clock, beeps) | 0.3 / 0.9 | 0.2 / 0.0 | 7.7 / 17.3 |
| **Generated sounds, all** | 1.8 / 11.7 | 3.9 / 17.6 | **6.5 / 26.5** |
| generated sirens (wail, yelp, hi-lo) | 1.5 / 3.4 | 2.8 / 10.8 | 7.5 / 28.3 |
| generated fans, vacuum, air-con | 3.2 / 22.9 | 5.8 / 25.8 | 6.7 / 27.8 |
| generated music (pop, piano, sung) | 0.8 / 6.2 | 2.0 / 10.9 | 5.2 / 23.0 |

**3. Does it leave clean speech alone?** Three real speakers and a text-to-speech voice, no
background at all: the level changes by 0.0 dB (0.1 dB for the computer voice), and the output
stays within 37-47 dB SI-SDR of the untouched speech for the real speakers (31 dB for the computer
voice; the previous network 41-61 and 42 dB). That is a small, inaudible-scale change, but the
current network does touch the voice a little more than the previous one.

**What this does not show.** The music in the tests is generated (pop band, piano, a vowel-singing
line); real songs were not available for training or testing, so how well real recordings of songs
with lyrics are handled is untested. A network that does not know which voice you want cannot be
fully sure that a singer in the background is not the speaker. The generated sirens, fans and music
come from the same author as the training generators (written separately, but a shared way of
thinking about the sounds), so the real-recording rows are the ones to trust. Real microphone
recordings still need a listening test.

## Training the network yourself (`train/`)
Needs Python with numpy, scipy and soundfile (for making the data) and PyTorch. A graphics card
makes training about ten times faster (the 427k-parameter network trains in about 15 minutes on an
RTX 3080, about three hours on a CPU); PyTorch picks it up by itself, `CW_DEVICE=cpu` forces the CPU.
1. Download LibriSpeech `dev-clean` and `test-clean` (https://www.openslr.org/12) into `train/data/`.
2. Optional, for real background recordings: unpack ESC-50 (https://github.com/karoldvl/ESC-50, CC BY-NC,
   see `THIRD-PARTY-ESC50.txt`) below `train/data/esc50/`. Without it only generated backgrounds are used.
3. Make the data: `python make_data.py "data/LibriSpeech/dev-clean;data/LibriSpeech/test-clean" data/v/part0.npz 700 900 train`,
   repeated with other seeds (14 parts = 9,800 clips), plus `... data/v/val.npz 300 77 val`. The backgrounds are
   the original seven kinds plus sirens, music, machines, alarms, weather and (if present) ESC-50
   (`synth_train.py`); the voice is varied in pitch, tone, loudness and band (`vary_voice`).
4. Train: `python train.py data/v/part0.npz,data/v/part1.npz,... data/v/val.npz model.bin 40`
   (`CW_HIDDEN` / `CW_EMBED` change the size; a network with 384 units was no better). Use this first-stage result.
   The older second stage (`CW_LOG_LOSS=1 CW_DF_WEIGHT=0.05 CW_LR=7e-4 ... 15 model.bin`) made the real-recording
   results slightly worse and is no longer used.
5. Compare with the one built in: `python bench/make_bench.py`, `python bench/make_bench.py --real`, then
   `bash bench/evaluate.sh mynet=model.bin` (run from `train/`).
6. Install it: copy it to `dsp/model/calmwave_net.bin`, run `python export_testvec.py ../dsp/model/calmwave_net.bin ../dsp/testdata`,
   then `cargo test` in `dsp/`. The `matches_python_reference` test proves the Rust engine computes exactly what Python
   trained. `python -m unittest test_pipeline` checks the training code itself.

## Possible next steps
* Train and test on real songs and real room impulse responses (the music so far is generated), and on
  speech in other languages (the training speech is English audiobooks).
* A listening test on real microphone recordings; the numbers above are measured, not heard.
* **WPE dereverberation** to strengthen echo removal in very reverberant rooms.

## Licence
The VST3 plugin (`vst3/`) is **GPL-3.0-or-later** (see `LICENSE`; the VST3 bindings it is built on are
GPLv3). The standalone app (`src/`) and the DSP engine (`dsp/`) are **MIT** (see `LICENSE-MIT`).
The trained network was built with data under the licences listed below — read them before any commercial use.

## Third-party notices
The network was trained with LibriSpeech speech (dev-clean and test-clean, CC BY 4.0), and one held-out LibriSpeech speaker is used as a test clip in `dsp/testdata`. See `THIRD-PARTY-LIBRISPEECH.txt`,
which the build script also copies into the VST3 bundle. No LibriSpeech audio is shipped.
The test-only speech file in `dsp/testdata` was made with Windows text-to-speech and is not shipped.
The network was also trained with real background recordings from ESC-50 (CC BY-NC 3.0: **non-commercial
use**); see `THIRD-PARTY-ESC50.txt`, which the build script also copies into the VST3 bundle. Retrain without
ESC-50 before using Calmwave commercially.
