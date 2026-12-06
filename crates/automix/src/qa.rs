//! Measurement helpers used by the quality gates.
pub fn peak(x: &[f32]) -> f32 { x.iter().fold(0.0f32, |m, v| m.max(v.abs())) }

/// RMS dBFS over `win_s` windows every `hop_s`, interleaved stereo input.
pub fn rms_db_curve(pcm: &[f32], sr: u32, win_s: f64, hop_s: f64) -> Vec<f32> {
    let frames = pcm.len() / 2;
    let (w, h) = ((win_s * sr as f64) as usize, (hop_s * sr as f64) as usize);
    let mut out = vec![];
    let mut s = 0;
    while s + w <= frames {
        let e: f64 = (s..s + w).map(|i| 0.5 * ((pcm[2 * i] as f64).powi(2) + (pcm[2 * i + 1] as f64).powi(2))).sum::<f64>() / w as f64;
        out.push((10.0 * (e + 1e-12).log10()) as f32);
        s += h;
    }
    out
}

fn onset_curve(pcm: &[f32], sr: u32, block_s: f64) -> Vec<f32> {
    let frames = pcm.len() / 2;
    let b = (block_s * sr as f64) as usize;
    let n = frames / b;
    let e: Vec<f32> = (0..n).map(|k| {
        let s: f64 = (k * b..(k + 1) * b).map(|i| 0.5 * (pcm[2 * i] as f64).abs() + 0.5 * (pcm[2 * i + 1] as f64).abs()).sum::<f64>() / b as f64;
        (1.0 + 200.0 * s).ln() as f32
    }).collect();
    (0..n).map(|k| if k == 0 { 0.0 } else { (e[k] - e[k - 1]).max(0.0) }).collect()
}

/// Lag (ms) of `b` relative to `a` that maximises onset-envelope cross-correlation (|lag| <= max_ms).
pub fn onset_lag_ms(a: &[f32], b: &[f32], sr: u32, max_ms: f64) -> f64 {
    let block = 0.002;
    let (oa, ob) = (onset_curve(a, sr, block), onset_curve(b, sr, block));
    let maxl = (max_ms / 1000.0 / block) as isize;
    let (mut best, mut bl) = (f32::MIN, 0isize);
    for lag in -maxl..=maxl {
        let mut s = 0f32;
        for i in 0..oa.len() as isize {
            let j = i + lag;
            if j >= 0 && (j as usize) < ob.len() { s += oa[i as usize] * ob[j as usize]; }
        }
        if s > best { best = s; bl = lag; }
    }
    bl as f64 * block * 1000.0
}
