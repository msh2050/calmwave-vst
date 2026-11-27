//! Clean every WAV file of a folder with the engine and write the results to another folder, for
//! scoring with `train/bench/score.py`. Used to compare the built-in network, a freshly trained
//! one and the classic trackers on the same test recordings.
//!
//! usage: cargo run --release --example bench -- <in_dir> <out_dir> [--model file.bin | --classic]
//!        [--ambience dB] [--echo dB] [--silence 0..1]
//! Defaults: Voice 0 dB, Ambience off, Echo 0 dB, everything else as in the app.
use calmwave_dsp::net::NetModel;
use calmwave_dsp::{render_offline_with_model, Settings, MIN_DB};
use std::path::PathBuf;

fn read_wav(path: &std::path::Path) -> (Vec<f32>, usize, u32) {
    let mut r = hound::WavReader::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let spec = r.spec();
    let data: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().map(|s| s.unwrap()).collect(),
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.unwrap() as f32 * scale).collect()
        }
    };
    (data, spec.channels as usize, spec.sample_rate)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (inp, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]));
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let mut st = Settings { ambience_db: MIN_DB, ..Settings::default() };
    if let Some(v) = flag("--ambience") {
        st.ambience_db = v.parse().unwrap();
    }
    if let Some(v) = flag("--echo") {
        st.echo_db = v.parse().unwrap();
    }
    if let Some(v) = flag("--silence") {
        st.silence = v.parse().unwrap();
    }
    let classic = args.iter().any(|a| a == "--classic");
    st.ai = !classic;
    let model: Option<&'static NetModel> = flag("--model").map(|p| {
        let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"));
        &*Box::leak(Box::new(NetModel::parse(&bytes).unwrap_or_else(|e| panic!("{p}: {e}"))))
    });
    let model = if classic { None } else { model.or_else(calmwave_dsp::net::builtin_model) };
    std::fs::create_dir_all(&out).unwrap();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&inp)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "wav") && !p.to_string_lossy().ends_with(".voice.wav"))
        .collect();
    files.sort();
    for f in &files {
        let (data, ch, sr) = read_wav(f);
        let cleaned = render_offline_with_model(&data, ch, sr as f32, st, model);
        let spec = hound::WavSpec { channels: ch as u16, sample_rate: sr, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut w = hound::WavWriter::create(out.join(f.file_name().unwrap()), spec).unwrap();
        for s in cleaned {
            w.write_sample(s).unwrap();
        }
        w.finalize().unwrap();
    }
    eprintln!("cleaned {} files -> {}", files.len(), out.display());
}
