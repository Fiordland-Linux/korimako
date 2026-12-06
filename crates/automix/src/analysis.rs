//! Per-track analysis: audible range, beat grid (DP tracker), bars, energy, outro, loudness, key.
use crate::dsp::Biquad;
use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

pub const HOP: usize = 256;
pub const WIN: usize = 1024;
pub const SCHEMA: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Analysis {
    pub schema: u32,
    pub sr: u32,
    pub frames: usize,
    /// First/last audible frame (> -50 dBFS in 10 ms blocks).
    pub audible_start: usize,
    pub audible_end: usize,
    /// Beat times in seconds.
    pub beats: Vec<f64>,
    pub bpm: f64,
    pub beat_conf: f32,
    /// beats[i] is a downbeat iff i % 4 == downbeat_phase.
    pub downbeat_phase: usize,
    /// RMS dBFS of each beat interval.
    pub beat_db: Vec<f32>,
    /// Vocal-band (300..3000 Hz) energy ratio per beat (0..1).
    #[serde(default)]
    pub beat_vocal: Vec<f32>,
    pub body_db: f32,
    /// First beat of the outro (energy stays below body-4 dB until the end). == beats.len() if none.
    pub outro_start_beat: usize,
    pub lufs: f32,
    /// 0..11 major tonic, 12..23 minor tonic (+12).
    pub key: u8,
    pub key_conf: f32,
}

fn db(x: f64) -> f32 { (10.0 * (x + 1e-12).log10()) as f32 }

pub fn analyze(pcm: &[f32], sr: u32) -> Analysis {
    let frames = pcm.len() / 2;
    let mono: Vec<f32> = (0..frames).map(|i| 0.5 * (pcm[2 * i] + pcm[2 * i + 1])).collect();

    // ---- audible range
    let blk = (sr / 100).max(1) as usize;
    let nblk = frames / blk;
    let (mut a0, mut a1) = (None, None);
    for b in 0..nblk {
        let e: f64 = mono[b * blk..(b + 1) * blk].iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / blk as f64;
        if db(e) > -50.0 {
            if a0.is_none() { a0 = Some(b * blk); }
            a1 = Some((b + 1) * blk);
        }
    }
    let audible_start = a0.unwrap_or(0);
    let audible_end = a1.unwrap_or(frames).min(frames);

    // ---- loudness
    let lufs = {
        use ebur128::{EbuR128, Mode};
        match EbuR128::new(2, sr, Mode::I) {
            Ok(mut m) => { let _ = m.add_frames_f32(pcm); m.loudness_global().unwrap_or(-23.0) as f32 }
            Err(_) => -23.0,
        }
    };
    let lufs = if lufs.is_finite() { lufs } else { -23.0 };

    // ---- beats
    let fps = sr as f64 / HOP as f64;
    let o = onset_env(&mono, sr);
    let bpm0 = estimate_tempo(&o, fps);
    let period = fps * 60.0 / bpm0;
    let end_frame = (audible_end / HOP).min(o.len().saturating_sub(1));
    let bidx = dp_beats(&o, period, end_frame);
    let mut beats: Vec<f64> = bidx.iter().map(|&f| f as f64 * HOP as f64 / sr as f64).collect();
    // Drop off-grid beats at the edges (e.g. the click of a hard stop reads as an onset).
    if beats.len() > 8 {
        let mut ibi: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
        ibi.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = ibi[ibi.len() / 2];
        while beats.len() > 8 && ((beats[beats.len() - 1] - beats[beats.len() - 2]) / med - 1.0).abs() > 0.12 { beats.pop(); }
        while beats.len() > 8 && ((beats[1] - beats[0]) / med - 1.0).abs() > 0.12 { beats.remove(0); }
    }
    let bidx: Vec<usize> = beats.iter().map(|&t| ((t * sr as f64 / HOP as f64).round() as usize).min(o.len() - 1)).collect();
    let (bpm, beat_conf) = if beats.len() >= 8 {
        let mut ibi: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
        ibi.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = ibi[ibi.len() / 2];
        let mean = ibi.iter().sum::<f64>() / ibi.len() as f64;
        let sd = (ibi.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / ibi.len() as f64).sqrt();
        let cv = sd / mean;
        let omean = o.iter().sum::<f32>() / o.len() as f32;
        let bmean = bidx.iter().map(|&f| o[f]).sum::<f32>() / bidx.len() as f32;
        let strength = ((bmean / omean.max(1e-6) - 1.0) / 2.0).clamp(0.0, 1.0);
        let reg = 1.0 - (((cv - 0.02) / 0.08).clamp(0.0, 1.0)) as f32;
        let good: Vec<f64> = ibi.iter().cloned().filter(|x| (x / med - 1.0).abs() < 0.25).collect();
        let m2 = good.iter().sum::<f64>() / good.len().max(1) as f64;
        (60.0 / m2, strength * reg)
    } else { (bpm0, 0.0) };

    // ---- per-beat energy, bar phase, outro
    let mut pre = vec![0f64; frames + 1];
    for i in 0..frames { pre[i + 1] = pre[i] + (mono[i] as f64).powi(2); }
    let mut lo = vec![0f32; frames];
    {
        let mut f1 = Biquad::new(false, 150.0, sr as f64);
        let mut f2 = f1;
        for i in 0..frames { lo[i] = f2.process(f1.process(mono[i] as f64)) as f32; }
    }
    let mut prel = vec![0f64; frames + 1];
    for i in 0..frames { prel[i + 1] = prel[i] + (lo[i] as f64).powi(2); }
    let mut voc = vec![0f32; frames];
    {
        let mut hp = Biquad::new(true, 300.0, sr as f64);
        let mut lp = Biquad::new(false, 3000.0, sr as f64);
        for i in 0..frames { voc[i] = lp.process(hp.process(mono[i] as f64)) as f32; }
    }
    let mut prev_voc = vec![0f64; frames + 1];
    for i in 0..frames { prev_voc[i + 1] = prev_voc[i] + (voc[i] as f64).powi(2); }
    let srf = sr as f64;
    let seg = |p: &Vec<f64>, t0: f64, t1: f64| -> f64 {
        let a = ((t0 * srf).max(0.0) as usize).min(frames);
        let b = ((t1 * srf).max(0.0) as usize).min(frames);
        if b <= a { 0.0 } else { (p[b] - p[a]) / (b - a) as f64 }
    };
    let nb = beats.len();
    let spb = 60.0 / bpm;
    let beat_db: Vec<f32> = (0..nb)
        .map(|k| { let t1 = if k + 1 < nb { beats[k + 1] } else { beats[k] + spb }; db(seg(&pre, beats[k], t1)) })
        .collect();
    let beat_vocal: Vec<f32> = (0..nb)
        .map(|k| {
            let t1 = if k + 1 < nb { beats[k + 1] } else { beats[k] + spb };
            let tot = seg(&pre, beats[k], t1).max(1e-12);
            (seg(&prev_voc, beats[k], t1) / tot).clamp(0.0, 1.0) as f32
        })
        .collect();
    // downbeat detection: kick energy + bar-level energy accent + onset change vs previous beat
    let mut score = [0f64; 4];
    let mut cnt = [0f64; 4];
    for k in 0..nb {
        let kick = seg(&prel, beats[k] - 0.02, beats[k] + 0.10);
        let full = seg(&pre, beats[k] - 0.02, beats[k] + 0.10);
        let bar_e = seg(&pre, beats[k], (beats[k] + 4.0 * spb).min(frames as f64 / srf));
        let prev_full = if k > 0 { seg(&pre, beats[k - 1] - 0.02, beats[k - 1] + 0.10) } else { 0.0 };
        let accent = (full - prev_full).max(0.0);
        let e = kick + 0.35 * full + 0.25 * accent + 0.10 * bar_e;
        score[k % 4] += e;
        cnt[k % 4] += 1.0;
    }
    let mut downbeat_phase = 0;
    let mut bestv = -1.0;
    for p in 0..4 {
        let mut v = if cnt[p] > 0.0 { score[p] / cnt[p] } else { 0.0 };
        if p == 0 { v *= 1.05; }
        if v > bestv { bestv = v; downbeat_phase = p; }
    }
    let mut sorted: Vec<f32> = beat_db.iter().cloned().filter(|&d| d > -60.0).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let body_db = if sorted.is_empty() { -30.0 } else { sorted[(sorted.len() * 3 / 4).min(sorted.len() - 1)] };
    let mut k = nb;
    while k > 0 && beat_db[k - 1] < body_db - 4.0 { k -= 1; }
    let outro_start_beat = k;

    let (key, key_conf) = estimate_key(&mono, sr, audible_start, audible_end);

    Analysis { schema: SCHEMA, sr, frames, audible_start, audible_end, beats, bpm, beat_conf,
               downbeat_phase, beat_db, beat_vocal, body_db, outro_start_beat, lufs, key, key_conf }
}

pub fn onset_env(mono: &[f32], sr: u32) -> Vec<f32> {
    let n_frames = mono.len() / HOP + 1;
    let fft = FftPlanner::<f32>::new().plan_fft_forward(WIN);
    let win: Vec<f32> = (0..WIN).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / WIN as f32).cos()).collect();
    let kmax = ((8000.0 * WIN as f32 / sr as f32) as usize).min(WIN / 2);
    let mut prev = vec![0f32; kmax];
    let mut flux = vec![0f32; n_frames];
    let mut buf = vec![Complex::new(0f32, 0f32); WIN];
    for f in 0..n_frames {
        let start = (f * HOP) as isize - (WIN / 2) as isize;
        for i in 0..WIN {
            let idx = start + i as isize;
            let v = if idx >= 0 && (idx as usize) < mono.len() { mono[idx as usize] } else { 0.0 };
            buf[i] = Complex::new(v * win[i], 0.0);
        }
        fft.process(&mut buf);
        let mut s = 0f32;
        for k in 0..kmax {
            let m = (1.0 + 10.0 * buf[k].norm()).ln();
            let d = m - prev[k];
            if d > 0.0 && f > 0 { s += d; }
            prev[k] = m;
        }
        flux[f] = s;
    }
    let w = ((0.4 * sr as f32 / HOP as f32) as usize).max(3);
    let mut pre = vec![0f64; n_frames + 1];
    for i in 0..n_frames { pre[i + 1] = pre[i] + flux[i] as f64; }
    let mut o = vec![0f32; n_frames];
    for i in 0..n_frames {
        let a = i.saturating_sub(w / 2);
        let b = (i + w / 2 + 1).min(n_frames);
        let mean = (pre[b] - pre[a]) / (b - a) as f64;
        o[i] = (flux[i] as f64 - mean).max(0.0) as f32;
    }
    let nz: Vec<f32> = o.iter().cloned().filter(|&v| v > 0.0).collect();
    let rms = if nz.is_empty() { 1.0 } else { (nz.iter().map(|v| v * v).sum::<f32>() / nz.len() as f32).sqrt() };
    for v in &mut o { *v /= rms.max(1e-6); }
    o
}

fn estimate_tempo(o: &[f32], fps: f64) -> f64 {
    let lag_min = (fps * 60.0 / 200.0).floor() as usize;
    let lag_max = (fps * 60.0 / 60.0).ceil() as usize;
    let n = o.len();
    if n < lag_max * 4 { return 120.0; }
    let mut ac = vec![0f64; lag_max + 2];
    for lag in (lag_min - 1)..=(lag_max + 1) {
        let mut s = 0f64;
        for t in 0..n - lag { s += (o[t] * o[t + lag]) as f64; }
        ac[lag] = s / (n - lag) as f64;
    }
    let weight = |lag: usize| {
        let bpm = 60.0 * fps / lag as f64;
        (-0.5 * ((bpm / 120.0).log2() / 0.8).powi(2)).exp()
    };
    let mut best = lag_min;
    let mut bv = f64::MIN;
    for lag in lag_min..=lag_max {
        let v = ac[lag] * weight(lag);
        if v > bv { bv = v; best = lag; }
    }
    let (y0, y1, y2) = (ac[best - 1], ac[best], ac[best + 1]);
    let den = y0 - 2.0 * y1 + y2;
    let off = if den.abs() > 1e-12 { 0.5 * (y0 - y2) / den } else { 0.0 };
    60.0 * fps / (best as f64 + off.clamp(-1.0, 1.0))
}

/// Ellis (2007) dynamic-programming beat tracker.
fn dp_beats(o: &[f32], period: f64, end_frame: usize) -> Vec<usize> {
    let n = o.len();
    if n == 0 { return vec![]; }
    let lambda = 100.0f64;
    let lo = ((period * 0.5).round() as usize).max(1);
    let hi = (period * 2.0).round() as usize;
    let pen: Vec<f32> = (lo..=hi).map(|d| (lambda * (d as f64 / period).ln().powi(2)) as f32).collect();
    let mut cs = vec![0f32; n];
    let mut back = vec![-1i64; n];
    for t in 0..n {
        let (mut best, mut bp) = (f32::MIN, -1i64);
        for d in lo..=hi {
            if d > t { break; }
            let p = t - d;
            let v = cs[p] - pen[d - lo];
            if v > best { best = v; bp = p as i64; }
        }
        if bp >= 0 && best > 0.0 { cs[t] = o[t] + best; back[t] = bp; } else { cs[t] = o[t]; }
    }
    let search_lo = end_frame.saturating_sub((2.0 * period) as usize);
    let mut end = search_lo;
    let mut bv = f32::MIN;
    for t in search_lo..=end_frame.min(n - 1) { if cs[t] > bv { bv = cs[t]; end = t; } }
    let mut out = vec![end];
    let mut cur = end as i64;
    while back[cur as usize] >= 0 { cur = back[cur as usize]; out.push(cur as usize); }
    out.reverse();
    out
}

const KK_MAJ: [f64; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const KK_MIN: [f64; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

fn estimate_key(mono: &[f32], sr: u32, a0: usize, a1: usize) -> (u8, f32) {
    const N: usize = 8192;
    let fft = FftPlanner::<f32>::new().plan_fft_forward(N);
    let win: Vec<f32> = (0..N).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N as f32).cos()).collect();
    let mut chroma = [0f64; 12];
    let hop = (sr as usize) / 2;
    let mut buf = vec![Complex::new(0f32, 0f32); N];
    let mut s = a0;
    while s + N <= a1.min(mono.len()) {
        for i in 0..N { buf[i] = Complex::new(mono[s + i] * win[i], 0.0); }
        fft.process(&mut buf);
        for k in 1..N / 2 {
            let f = k as f64 * sr as f64 / N as f64;
            if !(65.0..2100.0).contains(&f) { continue; }
            let pc = ((12.0 * (f / 440.0).log2() + 69.0).round() as i64).rem_euclid(12) as usize;
            chroma[pc] += (buf[k].norm() as f64).sqrt();
        }
        s += hop;
    }
    let corr = |prof: &[f64; 12], t: usize| -> f64 {
        let xs: Vec<f64> = (0..12).map(|pc| chroma[pc]).collect();
        let ys: Vec<f64> = (0..12).map(|pc| prof[(pc + 12 - t) % 12]).collect();
        let (mx, my) = (xs.iter().sum::<f64>() / 12.0, ys.iter().sum::<f64>() / 12.0);
        let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
        for i in 0..12 { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx).powi(2); syy += (ys[i] - my).powi(2); }
        sxy / (sxx * syy).sqrt().max(1e-12)
    };
    let mut scores: Vec<(f64, u8)> = Vec::new();
    for t in 0..12 { scores.push((corr(&KK_MAJ, t), t as u8)); scores.push((corr(&KK_MIN, t), 12 + t as u8)); }
    scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    (scores[0].1, (scores[0].0 - scores[1].0) as f32)
}

/// 1.0 same key, 0.9 relative major/minor, 0.8 fifth neighbour, 0.5 parallel / unknown, 0 otherwise.
pub fn key_compat(a: u8, ac: f32, b: u8, bc: f32) -> f32 {
    if ac < 0.02 || bc < 0.02 { return 0.5; }
    let (ta, ma) = (a % 12, a >= 12);
    let (tb, mb) = (b % 12, b >= 12);
    if a == b { return 1.0; }
    if ma != mb {
        let (maj, min) = if ma { (tb, ta) } else { (ta, tb) };
        if (maj + 9) % 12 == min { return 0.9; }
        if ta == tb { return 0.5; }
        return 0.0;
    }
    let d = (ta + 12 - tb) % 12;
    if d == 7 || d == 5 { 0.8 } else { 0.0 }
}
