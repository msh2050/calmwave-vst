//! Opens the Calmwave plugin's window as a normal program, for looking at the interface without
//! a DAW. Build and run (from the `vst3` folder):
//!
//!   $env:CALMWAVE_PREVIEW_DEMO = "1"
//!   cargo run --release --features standalone --bin calmwave-preview -- --backend dummy
use calmwave_vst3::Calmwave;
use nih_plug::prelude::*;

fn main() {
    nih_export_standalone::<Calmwave>();
}
