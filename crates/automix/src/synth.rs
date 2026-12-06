//! Deterministic synthetic songs with known ground truth (beats, sections, outro style).
//! Used by the tests/demo because the sandbox has no music; real-music validation is separate.
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct SynthSpec {
    pub bpm: f64,
    pub root: u8, // pitch class 0..11
    pub minor: bool,
    pub sr: u32,
    pub lead_silence_s: f64,
    pub intro_bars: usize,
    pub intro_kick: bool,
    pub verse_bars: usize,
    pub chorus_bars: usize,
    pub outro_bars: usize,
    /// true: amplitude fades linearly to silence over the outro; false: hard stop at full energy.
    pub outro_fade: bool,
    pub tail_silence_s: f64,
    pub seed: u64,
}
impl Default for SynthSpec {
    fn default() -> Self {
        Self { bpm: 120.0, root: 9, minor: true, sr: 44100, lead_silence_s: 0.6, intro_bars: 8, intro_kick: true,
               verse_bars: 16, chorus_bars: 16, outro_bars: 8, outro_fade: true, tail_silence_s: 1.5, seed: 1 }
    }
}
pub struct Synth {
    pub pcm: Vec<f32>, // interleaved stereo
    pub beats: Vec<f64>,
    pub music_end_s: f64,
}

struct Rng(u64);
impl Rng { fn n(&mut self) -> f32 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 } }
fn hz(m: f64) -> f64 { 440.0 * 2f64.powf((m - 69.0) / 12.0) }

pub fn generate(s: &SynthSpec) -> Synth {
    let sr = s.sr as f64;
    let spb = 60.0 / s.bpm;
    let bars = s.intro_bars + s.verse_bars + s.chorus_bars + s.outro_bars;
    let music_len = bars as f64 * 4.0 * spb;
    let total = ((s.lead_silence_s + music_len + s.tail_silence_s) * sr) as usize;
    let music_end = ((s.lead_silence_s + music_len) * sr) as usize;
    let mut buf = vec![0f32; total];
    let rng = Rng(s.seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let prog: [f64; 4] = if s.minor { [0.0, 8.0, 3.0, 10.0] } else { [0.0, 9.0, 5.0, 7.0] };
    let third = if s.minor { 3.0 } else { 4.0 };
    let section = |bar: usize| -> u8 {
        if bar < s.intro_bars { 0 } else if bar < s.intro_bars + s.verse_bars { 1 }
        else if bar < s.intro_bars + s.verse_bars + s.chorus_bars { 2 } else { 3 }
    };
    let mut add = |start: usize, f: &mut dyn FnMut(usize, f64) -> f32, len: usize| {
        for i in 0..len {
            let idx = start + i;
            if idx >= music_end { break; }
            buf[idx] += f(i, i as f64 / sr);
        }
    };
    let mut beats = vec![];
    for k in 0..bars * 4 {
        let t = s.lead_silence_s + k as f64 * spb;
        beats.push(t);
        let (bar, bib) = (k / 4, k % 4);
        let sec = section(bar);
        let start = (t * sr) as usize;
        let down = if bib == 0 { 1.0f32 } else { 0.8 };
        if sec != 0 || s.intro_kick {
            let mut ph = 0.0f64;
            add(start, &mut |_, tt| { ph += 2.0 * PI * (45.0 + 100.0 * (-tt * 28.0).exp()) / sr; (ph.sin() * (-tt * 8.0).exp()) as f32 * 0.9 * down }, (0.3 * sr) as usize);
        }
        if sec != 0 && (bib == 1 || bib == 3) {
            let mut r = Rng(rng.0 ^ k as u64);
            add(start, &mut |_, tt| r.n() * (-tt * 22.0).exp() as f32 * 0.35 + ((2.0 * PI * 185.0 * tt).sin() * (-tt * 28.0).exp()) as f32 * 0.2, (0.2 * sr) as usize);
        }
        for h in 0..2 {
            let hs = start + (h as f64 * spb / 2.0 * sr) as usize;
            let mut r = Rng(rng.0 ^ (k * 2 + h) as u64 ^ 0xABCD);
            let mut prev = 0f32;
            let amp = if sec == 0 { 0.08 } else { 0.12 };
            add(hs, &mut |_, tt| { let n = r.n(); let v = (n - prev) * 0.5; prev = n; v * (-tt * 90.0).exp() as f32 * amp }, (0.08 * sr) as usize);
        }
        let off = prog[bar % 4];
        if sec != 0 {
            let f = hz(36.0 + s.root as f64 + off);
            let mut lp = 0f32;
            let amp = if bib == 0 { 0.6 } else { 0.45 };
            add(start, &mut |_, tt| {
                let saw = (2.0 * ((f * tt) % 1.0) - 1.0) as f32;
                lp += 0.06 * (saw - lp);
                lp * amp * (tt / 0.005).min(1.0) as f32 * (-tt * 3.0).exp() as f32
            }, (spb * 0.95 * sr) as usize);
        }
        if sec == 2 {
            for e in 0..2 {
                let ls = start + (e as f64 * spb / 2.0 * sr) as usize;
                let note = [0.0, third, 7.0, 12.0][(k * 2 + e) % 4] + off;
                let f = hz(72.0 + s.root as f64 + note);
                add(ls, &mut |_, tt| ((2.0 * PI * f * tt).sin() * (-tt * 6.0).exp()) as f32 * 0.07, (spb / 2.0 * sr) as usize);
            }
        }
        if bib == 0 {
            for &iv in &[0.0, third, 7.0] {
                let f = hz(57.0 + s.root as f64 + off + iv);
                let blen = (4.0 * spb * sr) as usize;
                add(start, &mut |i, tt| {
                    let tri = (4.0 * (((f * tt) + 0.25) % 1.0 - 0.5).abs() - 1.0) as f32;
                    let env = (tt / 0.3).min(1.0) as f32 * ((blen - i) as f32 / (0.05 * sr as f32)).min(1.0);
                    tri * 0.05 * env
                }, blen);
            }
        }
    }
    if s.outro_fade {
        let o0 = (s.lead_silence_s + (bars - s.outro_bars) as f64 * 4.0 * spb) * sr;
        for i in (o0 as usize)..music_end.min(total) {
            buf[i] *= (1.0 - (i as f64 - o0) / (music_end as f64 - o0)).max(0.0) as f32;
        }
    }
    let pk = buf.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let mut pcm = Vec::with_capacity(total * 2);
    for v in &buf { let x = v * 0.8 / pk; pcm.push(x); pcm.push(x); }
    Synth { pcm, beats, music_end_s: music_end as f64 / sr }
}
