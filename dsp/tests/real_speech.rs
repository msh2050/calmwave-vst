//! Realistic-speech check with two voices the network never trained on: a synthesised voice
//! (Windows text-to-speech) and a held-out LibriSpeech speaker (CC BY 4.0; speaker 8455, not in
//! the training set). Both are mixed with backgrounds and a room the trainer never used, then
//! cleaned by the classic engine and Calmwave's own network.

use calmwave_dsp::{render_offline, Processor, Settings, MIN_DB};

fn load_speech(file: &str) -> Vec<f32> {
    let path = format!("{}/testdata/{file}", env!("CARGO_MANIFEST_DIR"));
    let mut r = hound::WavReader::open(&path).expect(&path);
    let v: Vec<f32> = r.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
    let peak = v.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-6);
    v.iter().map(|x| x * 0.5 / peak).collect()
}

fn rng(seed: u32) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
    }
}

fn snr(clean: &[f32], out: &[f32], skip: usize) -> f32 {
    let es: f32 = clean[skip..].iter().map(|v| v * v).sum();
    let ee: f32 = out[skip..].iter().zip(&clean[skip..]).map(|(o, v)| (o - v) * (o - v)).sum();
    10.0 * (es / ee.max(1e-12)).log10()
}

/// (input, classic, net) signal-to-error against `target`.
fn two_ways(mix: &[f32], target: &[f32], sr: f32, amb_db: f32, echo_db: f32) -> (f32, f32, f32) {
    let skip = (sr * 1.5) as usize;
    let mut st = Settings::default();
    st.ambience_db = amb_db;
    st.echo_db = echo_db;
    st.ai = false;
    let c = render_offline(mix, 1, sr, st);
    st.ai = true;
    let n = render_offline(mix, 1, sr, st);
    (snr(target, mix, skip), snr(target, &c, skip), snr(target, &n, skip))
}

/// Schroeder-style room (combs + allpasses), unlike the trainer's generated rooms.
fn schroeder(x: &[f32], sr: f32, rt60: f32) -> (Vec<f32>, Vec<f32>) {
    let mut combs: Vec<(Vec<f32>, usize, f32)> = [29.7f32, 37.1, 41.1, 43.7]
        .iter()
        .map(|ms| {
            let len = (ms / 1000.0 * sr) as usize;
            (vec![0.0; len], 0, 10f32.powf(-3.0 * (len as f32 / sr) / rt60))
        })
        .collect();
    let mut wet = Vec::with_capacity(x.len());
    for &v in x {
        let mut y = 0.0;
        for (buf, pos, fb) in &mut combs {
            let out = buf[*pos];
            buf[*pos] = v + out * *fb;
            *pos = (*pos + 1) % buf.len();
            y += out;
        }
        wet.push(0.25 * y);
    }
    // the first 50 ms of the room counts as part of the voice
    let split = (0.05 * sr) as usize;
    let mut early = x.to_vec();
    let mut late = vec![0.0; x.len()];
    // impulse response of the room, to split early and late
    let mut ir_combs: Vec<(Vec<f32>, usize, f32)> = combs.iter().map(|(b, _, f)| (vec![0.0; b.len()], 0, *f)).collect();
    let mut ir = Vec::new();
    for i in 0..(sr * 2.0) as usize {
        let v = if i == 0 { 1.0 } else { 0.0 };
        let mut y = 0.0;
        for (buf, pos, fb) in &mut ir_combs {
            let out = buf[*pos];
            buf[*pos] = v + out * *fb;
            *pos = (*pos + 1) % buf.len();
            y += out;
        }
        ir.push(0.25 * y);
    }
    for (i, &h) in ir.iter().enumerate() {
        if h == 0.0 {
            continue;
        }
        let dst = if i < split { &mut early } else { &mut late };
        for (j, &v) in x.iter().enumerate() {
            if i + j >= x.len() {
                break;
            }
            dst[i + j] += h * v;
        }
    }
    let _ = wet;
    (early, late)
}

#[test]
fn real_speech_classic_vs_net() {
    for (voice, file) in [("computer voice", "speech48k.wav"), ("held-out human", "heldout_speaker48k.wav")] {
        eprintln!("=== {voice}");
        one_voice(file);
    }
}

fn one_voice(file: &str) {
    let sr = 48_000.0;
    let speech = load_speech(file);
    let len = speech.len();
    let mut next = rng(99);
    let mut p = [0.0f32; 3];
    let room: Vec<f32> = (0..len)
        .map(|_| {
            let w = next();
            p[0] = 0.997 * p[0] + 0.029 * w;
            p[1] = 0.985 * p[1] + 0.032 * w;
            p[2] = 0.950 * p[2] + 0.048 * w;
            p[0] + p[1] + p[2] + 0.02 * w
        })
        .collect();
    let mut next = rng(7);
    let mut lp = 0.0f32;
    let changing: Vec<f32> = (0..len)
        .map(|i| {
            lp = 0.85 * lp + 0.15 * next();
            let seg = (i as f32 / (0.9 * sr)) as usize;
            lp * if seg % 2 == 0 { 0.05 } else { 0.3 }
        })
        .collect();
    let mut next = rng(3);
    let fan: Vec<f32> = (0..len)
        .map(|i| {
            let t = i as f32 / sr;
            0.02 * (2.0 * std::f32::consts::PI * 120.0 * t).sin() + 0.015 * next()
        })
        .collect();
    let mut next = rng(17);
    let hiss: Vec<f32> = (0..len).map(|_| 0.01 * next()).collect(); // full-band, up to 24 kHz

    eprintln!("{:>16} | input | classic | own net   (dB, higher is better)", "background");
    let mut net_vs_classic = Vec::new();
    for (name, noise, gain) in [
        ("room tone", &room, 0.25f32),
        ("changing noise", &changing, 1.0),
        ("fan + hum", &fan, 1.0),
        ("full-band hiss", &hiss, 1.0),
    ] {
        let mix: Vec<f32> = speech.iter().zip(noise.iter()).map(|(s, n)| s + gain * n).collect();
        let (a, c, n) = two_ways(&mix, &speech, sr, MIN_DB, 0.0);
        eprintln!("{name:>16} | {a:5.1} | {c:7.1} | {n:7.1}");
        assert!(n > a, "{name}: the network made it worse");
        net_vs_classic.push(n - c);
    }

    // echo: remove the late room sound only, keep voice + first 50 ms
    let (early, late) = schroeder(&speech, sr, 0.9);
    let mix: Vec<f32> = early.iter().zip(&late).map(|(e, l)| e + l).collect();
    let (a, c, n) = two_ways(&mix, &early, sr, 0.0, MIN_DB);
    eprintln!("{:>16} | {a:5.1} | {c:7.1} | {n:7.1}", "echo removal");
    assert!(n > a, "echo removal made it worse");

    // voice light: does the network recognise this as speech?
    let mut pr = Processor::new(sr, 1);
    let mut buf = speech.clone();
    let mut vad_sum = 0.0;
    let mut cnt = 0;
    for chunk in buf.chunks_mut(480) {
        pr.process_interleaved(chunk);
        vad_sum += pr.analysis().voice_activity;
        cnt += 1;
    }
    eprintln!("mean voice-light level on clean speech: {:.2}", vad_sum / cnt as f32);
    eprintln!("own net minus classic per background: {net_vs_classic:?}");
}
