//! What Calmwave remembers between runs: the knobs, the chosen sound output and the folder last
//! opened. A plain text file of `key=value` lines, so a damaged or hand-edited file can never stop
//! the program from starting: unknown or unreadable lines are ignored and values are kept in range.

use calmwave_dsp::presets::DEFAULT_PRESET;
use calmwave_dsp::{MAX_DB, MIN_DB};
use std::path::PathBuf;

#[derive(Clone, Debug, PartialEq)]
pub struct Saved {
    pub parts: [f32; 3],
    pub sensitivity: f32,
    pub room: f32,
    pub output_db: f32,
    pub ai: bool,
    pub silence: f32,
    /// Name of the preset the knobs were on, or "Custom".
    pub preset: String,
    /// Sound output chosen by the person (None = the system's default).
    pub device: Option<String>,
    /// Folder the last recording was opened from.
    pub folder: Option<String>,
}

impl Default for Saved {
    fn default() -> Self {
        let p = DEFAULT_PRESET;
        Self {
            parts: p.parts,
            sensitivity: p.sensitivity,
            room: p.room,
            output_db: p.output,
            ai: true,
            silence: 0.5,
            preset: p.name.to_string(),
            device: None,
            folder: None,
        }
    }
}

impl Saved {
    pub fn to_text(&self) -> String {
        let one_line = |s: &str| s.replace(['\n', '\r'], " ");
        let mut t = String::from("# Calmwave settings (safe to delete)\n");
        for (name, v) in ["voice", "ambience", "echo"].iter().zip(self.parts) {
            t += &format!("{name}={v}\n");
        }
        t += &format!("sensitivity={}\nroom={}\noutput={}\nai={}\nsilence={}\n", self.sensitivity, self.room, self.output_db, self.ai, self.silence);
        t += &format!("preset={}\n", one_line(&self.preset));
        if let Some(d) = &self.device {
            t += &format!("device={}\n", one_line(d));
        }
        if let Some(f) = &self.folder {
            t += &format!("folder={}\n", one_line(f));
        }
        t
    }

    pub fn from_text(text: &str) -> Self {
        let mut s = Saved::default();
        let num = |v: &str, lo: f32, hi: f32| v.trim().parse::<f32>().ok().filter(|x| x.is_finite()).map(|x| x.clamp(lo, hi));
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            match k.trim() {
                "voice" => s.parts[0] = num(v, MIN_DB, MAX_DB).unwrap_or(s.parts[0]),
                "ambience" => s.parts[1] = num(v, MIN_DB, MAX_DB).unwrap_or(s.parts[1]),
                "echo" => s.parts[2] = num(v, MIN_DB, MAX_DB).unwrap_or(s.parts[2]),
                "sensitivity" => s.sensitivity = num(v, 0.0, 1.0).unwrap_or(s.sensitivity),
                "room" => s.room = num(v, 0.2, 2.0).unwrap_or(s.room),
                "output" => s.output_db = num(v, -24.0, 12.0).unwrap_or(s.output_db),
                "silence" => s.silence = num(v, 0.0, 1.0).unwrap_or(s.silence),
                "ai" => s.ai = v.trim() != "false",
                "preset" if !v.trim().is_empty() => s.preset = v.trim().to_string(),
                "device" if !v.trim().is_empty() => s.device = Some(v.trim().to_string()),
                "folder" if !v.trim().is_empty() => s.folder = Some(v.trim().to_string()),
                _ => {}
            }
        }
        s
    }
}

fn path() -> Option<PathBuf> {
    crate::applog::config_dir().map(|d| d.join("settings.txt"))
}

/// The saved settings, or the defaults when there are none (or the file cannot be read).
pub fn load() -> Saved {
    path().and_then(|p| std::fs::read_to_string(p).ok()).map(|t| Saved::from_text(&t)).unwrap_or_default()
}

/// Write the settings (best effort; a failure is only logged).
pub fn save(s: &Saved) {
    let Some(p) = path() else { return };
    if let Some(dir) = p.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    // write beside the file and rename, so a crash cannot leave half a file
    let tmp = p.with_extension("tmp");
    if let Err(e) = std::fs::write(&tmp, s.to_text()).and_then(|_| std::fs::rename(&tmp, &p)) {
        crate::applog::line(format!("could not save settings: {e}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let s = Saved {
            parts: [1.5, -30.0, MIN_DB],
            sensitivity: 0.7,
            room: 1.25,
            output_db: -3.5,
            ai: false,
            silence: 0.25,
            preset: "Custom".into(),
            device: Some("Speakers (Realtek(R) Audio)".into()),
            folder: Some(r"C:\Users\someone\My Recordings".into()),
        };
        assert_eq!(Saved::from_text(&s.to_text()), s);
        assert_eq!(Saved::from_text(&Saved::default().to_text()), Saved::default());
    }

    #[test]
    fn damaged_files_are_survivable() {
        let d = Saved::default();
        assert_eq!(Saved::from_text(""), d);
        assert_eq!(Saved::from_text("\u{0}\u{1}garbage\n=\n===\nvoice\n"), d);
        // out of range and not-a-number values are clamped or ignored
        let s = Saved::from_text("voice=99\nambience=-500\necho=nan\nsensitivity=7\nroom=0\noutput=inf\nsilence=-1\nai=maybe\n");
        assert_eq!(s.parts, [MAX_DB, MIN_DB, d.parts[2]]);
        assert_eq!((s.sensitivity, s.room, s.silence), (1.0, 0.2, 0.0));
        assert_eq!(s.output_db, d.output_db, "infinity is not a number");
        assert!(s.ai, "anything but 'false' keeps AI on");
        // newlines in a name cannot break the file apart
        let s = Saved { device: Some("a\nb=c".into()), ..d };
        assert_eq!(Saved::from_text(&s.to_text()).device.as_deref(), Some("a b=c"));
    }
}
