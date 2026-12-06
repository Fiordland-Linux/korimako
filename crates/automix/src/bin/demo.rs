//! Renders a synthetic A->B transition to demo_transition.wav and prints the plan.
//! Usage: automix-demo [out.wav]
use automix::synth::*;
use automix::*;
use std::sync::Arc;

fn main() {
    let sr = 44100;
    let out_path = std::env::args().nth(1).unwrap_or("demo_transition.wav".into());
    let a = Arc::new(Track::new("A", generate(&SynthSpec { bpm: 120.0, seed: 1, ..Default::default() }).pcm, sr));
    let b = Arc::new(Track::new("B", generate(&SynthSpec { bpm: 124.0, seed: 2, lead_silence_s: 0.9, ..Default::default() }).pcm, sr));
    let mut e = Engine::new(Config::default(), sr);
    e.play(a.clone());
    let p = e.queue_next(b, false).unwrap();
    println!("{}", serde_json::to_string_pretty(&p).unwrap());
    let pad = 10 * sr as usize;
    let from = p.a_start - pad;
    let mut skip = vec![0f32; 2 * (from - a.analysis.audible_start)];
    e.render(&mut skip);
    let mut out = vec![0f32; 2 * (p.len + 2 * pad)];
    e.render(&mut out);
    let mut w = hound::WavWriter::create(&out_path, hound::WavSpec { channels: 2, sample_rate: sr, bits_per_sample: 16, sample_format: hound::SampleFormat::Int }).unwrap();
    for v in out { w.write_sample((v.clamp(-1.0, 1.0) * 32767.0) as i16).unwrap(); }
    w.finalize().unwrap();
    println!("wrote {out_path} (10 s of A, the blend, 10 s of B); events: {:?}", e.drain_events());
}
