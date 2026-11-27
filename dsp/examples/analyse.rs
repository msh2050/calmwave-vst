//! Diagnostic: run a WAV through the engine with the person's settings (Voice 0, Ambience -12,
//! Echo -12) and report, in quiet stretches and in speech, how loud the input and output are and
//! what share the engine gives each part.
//! usage: cargo run --release --example analyse -- <file.wav> [--model network.bin]
use calmwave_dsp::net::NetModel;
use calmwave_dsp::{Processor, Settings};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("wav path").clone();
    // a freshly trained network to try instead of the built-in one
    let model: Option<&'static NetModel> = match args.iter().position(|a| a == "--model").and_then(|i| args.get(i + 1)) {
        Some(m) => Some(&*Box::leak(Box::new(NetModel::parse(&std::fs::read(m).expect("model file")).expect("a Calmwave network file")))),
        None => calmwave_dsp::net::builtin_model(),
    };
    let mut r = hound::WavReader::open(&path).expect("open wav");
    let spec = r.spec();
    let ch = spec.channels as usize;
    let sr = spec.sample_rate as f32;
    let data: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().map(|s| s.unwrap()).collect(),
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.unwrap() as f32 * scale).collect()
        }
    };
    for silence in [0.0f32, 0.5, 1.0] {
    println!("--- Silence cleanup {:.0}%", silence * 100.0);
    let mut p = Processor::with_model(sr, ch, model);
    let mut st = Settings::default();
    st.ambience_db = -12.0;
    st.echo_db = -12.0;
    st.silence = silence;
    p.set_settings(st);
    let lat = p.latency();
    let mut out = data.clone();
    let block = (0.1 * sr) as usize * ch;
    let mut info = Vec::new();
    for c in out.chunks_mut(block) {
        p.process_interleaved(c);
        let a = p.analysis();
        info.push((a.voice_activity, a.share_voice, a.share_ambience, a.share_echo));
    }
    let db = |x: &[f32]| 10.0 * (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32 + 1e-20).log10();
    let mut rows = Vec::new();
    for (i, inf) in info.iter().enumerate() {
        let s = i * block;
        let e = (s + block).min(data.len());
        let os = (s + lat * ch).min(out.len());
        let oe = (e + lat * ch).min(out.len());
        rows.push((i as f32 * 0.1, db(&data[s..e]), db(&out[os..oe]), *inf));
    }
    let mut sorted: Vec<f32> = rows.iter().map(|r| r.1).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let quiet_thr = sorted[sorted.len() / 5] + 6.0;
    let (mut qi, mut qo, mut qn, mut qv) = (0.0, 0.0, 0, 0.0);
    let (mut si, mut so, mut sn) = (0.0, 0.0, 0);
    for r in &rows {
        if r.1 < quiet_thr {
            qi += r.1;
            qo += r.2;
            qv += r.3 .1;
            qn += 1;
        } else {
            si += r.1;
            so += r.2;
            sn += 1;
        }
    }
    println!("quiet stretches ({qn} x 0.1 s): input {:.1} dB, output {:.1} dB, removed {:.1} dB, voice share {:.2}",
        qi / qn as f32, qo / qn as f32, (qi - qo) / qn as f32, qv / qn as f32);
    println!("speech ({sn} x 0.1 s): input {:.1} dB, output {:.1} dB, removed {:.1} dB", si / sn as f32, so / sn as f32, (si - so) / sn as f32);
    }
}
