//! Where Calmwave keeps its own files (settings, log) and a small log file.
//!
//! The Windows build has no console window, so without a log file an error such as "the sound
//! card went away" or a crash would leave no trace at all.

use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;

/// The folder for settings and the log: `%APPDATA%\Calmwave` on Windows, `~/Library/Application
/// Support/Calmwave` on macOS, `~/.config/Calmwave` elsewhere. `CALMWAVE_CONFIG_DIR` overrides it.
pub fn config_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("CALMWAVE_CONFIG_DIR") {
        return Some(PathBuf::from(d));
    }
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support"))
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
    };
    base.map(|b| b.join("Calmwave"))
}

static LOG_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Longest the log file may grow before the oldest half is dropped at the next start.
const MAX_LOG_BYTES: u64 = 512 * 1024;

/// Set up the log file and make crashes (panics) end up in it.
pub fn init() {
    let path = config_dir().map(|d| d.join("calmwave.log"));
    if let Some(p) = &path {
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if std::fs::metadata(p).map(|m| m.len() > MAX_LOG_BYTES).unwrap_or(false) {
            if let Ok(old) = std::fs::read(p) {
                let keep = &old[old.len() / 2..];
                // start at a whole line
                let start = keep.iter().position(|b| *b == b'\n').map_or(0, |i| i + 1);
                let _ = std::fs::write(p, &keep[start..]);
            }
        }
    }
    let _ = LOG_PATH.set(path);
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        line(format!("PANIC: {info}"));
        previous(info);
    }));
    line(format!("Calmwave {} started", env!("CARGO_PKG_VERSION")));
}

/// Add one line (with the time, UTC) to the log file and to the console, if there is one.
pub fn line(msg: impl AsRef<str>) {
    let msg = msg.as_ref();
    eprintln!("{msg}");
    let Some(Some(path)) = LOG_PATH.get() else { return };
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let _ = writeln!(f, "{} {}", utc_stamp(secs), msg.replace('\n', " | "));
    }
}

/// "2026-11-27 13:45:09" for a Unix time (UTC), without a date library.
pub fn utc_stamp(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // civil date from days since 1970-01-01 (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}", rem / 3600, rem % 3600 / 60, rem % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_stamps() {
        assert_eq!(utc_stamp(0), "1970-01-01 00:00:00");
        assert_eq!(utc_stamp(951_782_400), "2000-02-29 00:00:00"); // a leap day
        assert_eq!(utc_stamp(1_795_773_085), "2026-11-27 09:51:25");
        assert_eq!(utc_stamp(86_399), "1970-01-01 23:59:59");
    }
}
