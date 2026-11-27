//! The presets and the Solo / Mute rule, shared by the standalone app and the VST3 plugin so
//! both always offer the same starting points and treat the buttons the same way.

use crate::MIN_DB;

/// A starting point for the knobs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preset {
    pub name: &'static str,
    /// Voice, Ambience and Echo gains in dB (`MIN_DB` = off).
    pub parts: [f32; 3],
    pub sensitivity: f32,
    /// Room size in seconds.
    pub room: f32,
    /// Output gain in dB.
    pub output: f32,
}

/// All presets; the first one is what the app and the plugin start with.
pub const PRESETS: [Preset; 6] = [
    Preset { name: "Clean voice", parts: [0.0, MIN_DB, -18.0], sensitivity: 0.55, room: 0.6, output: 0.0 },
    Preset { name: "Natural (no change)", parts: [0.0, 0.0, 0.0], sensitivity: 0.5, room: 0.6, output: 0.0 },
    Preset { name: "Dry studio voice", parts: [1.0, -24.0, MIN_DB], sensitivity: 0.65, room: 0.8, output: 0.0 },
    Preset { name: "Podcast", parts: [2.0, -30.0, -12.0], sensitivity: 0.5, room: 0.5, output: 1.0 },
    Preset { name: "Ambience only", parts: [MIN_DB, 0.0, 0.0], sensitivity: 0.5, room: 0.6, output: 0.0 },
    Preset { name: "Echo only", parts: [MIN_DB, MIN_DB, 6.0], sensitivity: 0.5, room: 0.6, output: 0.0 },
];

/// The preset the app and the plugin start with.
pub const DEFAULT_PRESET: Preset = PRESETS[0];

/// The preset whose values the knobs currently show (to within a hair), if any.
pub fn matching_preset(parts: [f32; 3], sensitivity: f32, room: f32, output: f32) -> Option<&'static Preset> {
    let close = |a: f32, b: f32, tol: f32| (a - b).abs() <= tol;
    PRESETS.iter().find(|p| {
        p.parts.iter().zip(parts).all(|(a, b)| close(*a, b, 0.05))
            && close(p.sensitivity, sensitivity, 0.005)
            && close(p.room, room, 0.005)
            && close(p.output, output, 0.05)
    })
}

/// The gain a part really gets once Solo and Mute are taken into account: a muted part is off,
/// and while any part is soloed every part that is not soloed is off too.
pub fn effective_part_db(db: f32, muted: bool, soloed: bool, any_solo: bool) -> f32 {
    if muted || (any_solo && !soloed) {
        MIN_DB
    } else {
        db
    }
}

/// `effective_part_db` for all three parts at once.
pub fn effective_parts_db(parts: [f32; 3], mute: [bool; 3], solo: [bool; 3]) -> [f32; 3] {
    let any_solo = solo.iter().any(|s| *s);
    [0, 1, 2].map(|i| effective_part_db(parts[i], mute[i], solo[i], any_solo))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MAX_DB;

    #[test]
    fn presets_are_sane_and_found_again() {
        for (i, p) in PRESETS.iter().enumerate() {
            assert!(p.parts.iter().all(|v| (MIN_DB..=MAX_DB).contains(v)), "{}: part gain out of range", p.name);
            assert!((0.0..=1.0).contains(&p.sensitivity), "{}: sensitivity", p.name);
            assert!((0.2..=2.0).contains(&p.room), "{}: room size", p.name);
            assert!((-24.0..=12.0).contains(&p.output), "{}: output", p.name);
            assert!(PRESETS.iter().skip(i + 1).all(|q| q.name != p.name), "{}: duplicate name", p.name);
            let found = matching_preset(p.parts, p.sensitivity, p.room, p.output).expect(p.name);
            assert_eq!(found.name, p.name);
        }
        assert_eq!(DEFAULT_PRESET.name, "Clean voice");
        assert!(matching_preset([3.0, 0.0, 0.0], 0.5, 0.6, 0.0).is_none());
    }

    #[test]
    fn solo_and_mute() {
        let parts = [0.0, -12.0, -18.0];
        let none = [false; 3];
        // nothing pressed: untouched
        assert_eq!(effective_parts_db(parts, none, none), parts);
        // mute turns one part off
        assert_eq!(effective_parts_db(parts, [false, true, false], none), [0.0, MIN_DB, -18.0]);
        // solo keeps only the soloed part, whatever the others were set to
        assert_eq!(effective_parts_db(parts, none, [false, true, false]), [MIN_DB, -12.0, MIN_DB]);
        // two solos keep both
        assert_eq!(effective_parts_db(parts, none, [true, false, true]), [0.0, MIN_DB, -18.0]);
        // mute wins over solo on the same part
        assert_eq!(effective_parts_db(parts, [false, true, false], [false, true, false]), [MIN_DB, MIN_DB, MIN_DB]);
    }
}
