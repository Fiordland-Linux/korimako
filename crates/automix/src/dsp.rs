//! DSP primitives: biquads, band split, sweep filters, soft limiter, WSOLA time-stretcher.
use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default)]
pub struct Biquad {
    b0: f64, b1: f64, b2: f64, a1: f64, a2: f64, z1: f64, z2: f64,
}
impl Biquad {
    pub fn new(hp: bool, fc: f64, sr: f64) -> Self {
        let mut b = Self::default();
        b.set(hp, fc, sr);
        b
    }
    /// RBJ 2nd-order Butterworth. Keeps filter state (safe to retune while running).
    pub fn set(&mut self, hp: bool, fc: f64, sr: f64) {
        let fc = fc.clamp(10.0, sr * 0.45);
        let w0 = 2.0 * PI * fc / sr;
        let alpha = w0.sin() / (2.0 * FRAC_1_SQRT_2);
        let cw = w0.cos();
        let (b0, b1, b2) = if hp {
            ((1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0)
        } else {
            ((1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0)
        };
        let a0 = 1.0 + alpha;
        self.b0 = b0 / a0; self.b1 = b1 / a0; self.b2 = b2 / a0;
        self.a1 = -2.0 * cw / a0; self.a2 = (1.0 - alpha) / a0;
    }
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Linkwitz-Riley 4th-order crossover: (low, high). low+high is magnitude-flat (all-pass).
#[derive(Clone, Debug)]
pub struct BandSplit { lp: [[Biquad; 2]; 2], hp: [[Biquad; 2]; 2] }
impl BandSplit {
    pub fn new(fc: f64, sr: f64) -> Self {
        let l = Biquad::new(false, fc, sr);
        let h = Biquad::new(true, fc, sr);
        Self { lp: [[l, l], [l, l]], hp: [[h, h], [h, h]] }
    }
    #[inline]
    pub fn split(&mut self, ch: usize, x: f32) -> (f32, f32) {
        let m = self.lp[ch][0].process(x as f64);
        let l = self.lp[ch][1].process(m);
        let m = self.hp[ch][0].process(x as f64);
        let h = self.hp[ch][1].process(m);
        (l as f32, h as f32)
    }
}

/// 4th-order (2 cascaded) sweepable LP or HP, per channel.
#[derive(Clone, Debug)]
pub struct Sweep2 { f: [[Biquad; 2]; 2], hp: bool, sr: f64, fc: f64 }
impl Sweep2 {
    pub fn new(hp: bool, fc: f64, sr: f64) -> Self {
        let b = Biquad::new(hp, fc, sr);
        Self { f: [[b, b], [b, b]], hp, sr, fc }
    }
    pub fn set_fc(&mut self, fc: f64) {
        if (fc / self.fc - 1.0).abs() < 0.003 { return; }
        self.fc = fc;
        for ch in 0..2 { for s in 0..2 { self.f[ch][s].set(self.hp, fc, self.sr); } }
    }
    #[inline]
    pub fn process(&mut self, ch: usize, x: f32) -> f32 {
        let m = self.f[ch][0].process(x as f64);
        self.f[ch][1].process(m) as f32
    }
}

#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Memoryless soft limiter: identity below threshold, asymptotic to 1.0 above.
#[inline]
pub fn soft_limit(x: f32) -> f32 {
    const TH: f32 = 0.92;
    let a = x.abs();
    if a <= TH { x } else { x.signum() * (TH + (1.0 - TH) * ((a - TH) / (1.0 - TH)).tanh()) }
}

/// Pre-allocated stereo echo delay line for EchoOut transitions.
pub struct EchoDelay {
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    idx: usize,
    delay: usize,
}
impl EchoDelay {
    pub fn new(sr: u32) -> Self {
        let cap = (sr as usize).max(1);
        let delay = ((sr as f32 * 0.375) as usize).clamp(1, cap - 1);
        Self { buf_l: vec![0.0; cap], buf_r: vec![0.0; cap], idx: 0, delay }
    }
    #[inline]
    pub fn process(&mut self, ch: usize, x: f32, wet: f32) -> f32 {
        let len = self.buf_l.len();
        let r = (self.idx + len - self.delay) % len;
        if ch == 0 {
            let d = self.buf_l[r];
            self.buf_l[self.idx] = x + self.buf_r[r] * 0.45;
            x + d * wet
        } else {
            let d = self.buf_r[r];
            self.buf_r[self.idx] = x + self.buf_l[r] * 0.45;
            self.idx = (self.idx + 1) % len;
            x + d * wet
        }
    }
}

// ---------------------------------------------------------------- WSOLA ----
pub const GN: usize = 2048; // grain length (frames)
pub const HS: usize = 1024; // synthesis hop (frames) = GN/2
const DELTA: isize = 220; // search radius (~5 ms @44.1k)

/// Streaming pitch-preserving time-stretcher over an in-memory interleaved-stereo buffer.
/// `rate` = source frames consumed per output frame (1.05 = 5% faster). Rate may change any time.
pub struct Wsola {
    src: Arc<Vec<f32>>,
    nframes: usize,
    pos: f64,
    prev_c: isize,
    first: bool,
    rate: f64,
    ola: Vec<f32>,
    queue: Vec<f32>,
    qread: usize,
    win: Vec<f32>,
}
impl Wsola {
    pub fn new(src: Arc<Vec<f32>>, start: usize, rate: f64) -> Self {
        let nframes = src.len() / 2;
        let win = (0..GN)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / GN as f32).cos())
            .collect();
        Self { src, nframes, pos: start as f64, prev_c: 0, first: true, rate,
               ola: vec![0.0; GN * 2], queue: Vec::with_capacity(65536), qread: 0, win }
    }
    pub fn set_rate(&mut self, r: f64) { self.rate = r; }
    #[inline]
    fn mono(&self, i: isize) -> f32 {
        if i < 0 || i as usize >= self.nframes { 0.0 } else {
            let k = i as usize * 2;
            0.5 * (self.src[k] + self.src[k + 1])
        }
    }
    fn best(&self, nominal: isize, target: isize) -> isize {
        const M: usize = HS / 4;
        let mut rf = [0f32; M];
        let mut er = 0f32;
        for j in 0..M { let v = self.mono(target + 4 * j as isize); rf[j] = v; er += v * v; }
        if er < 1e-9 { return nominal; }
        let (mut best, mut bs) = (nominal, f32::NEG_INFINITY);
        for d in 0..=DELTA {
            for &sg in &[1isize, -1] {
                if d == 0 && sg == -1 { continue; }
                let c = nominal + sg * d;
                let (mut dot, mut ec) = (0f32, 0f32);
                for j in 0..M { let v = self.mono(c + 4 * j as isize); dot += v * rf[j]; ec += v * v; }
                let s = dot / (ec * er + 1e-12).sqrt() - 1e-4 * d as f32 / DELTA as f32;
                if s > bs { bs = s; best = c; }
            }
        }
        best
    }
    fn grain(&mut self) {
        let nominal = self.pos.round() as isize;
        let c = if self.first { nominal } else { self.best(nominal, self.prev_c + HS as isize) };
        for i in 0..GN {
            let idx = c + i as isize;
            let w = if self.first && i < HS { 1.0 } else { self.win[i] };
            if idx >= 0 && (idx as usize) < self.nframes {
                let k = idx as usize * 2;
                self.ola[2 * i] += w * self.src[k];
                self.ola[2 * i + 1] += w * self.src[k + 1];
            }
        }
        self.queue.extend_from_slice(&self.ola[..2 * HS]);
        self.ola.copy_within(2 * HS.., 0);
        let n = self.ola.len();
        for v in &mut self.ola[n - 2 * HS..] { *v = 0.0; }
        self.prev_c = c;
        self.first = false;
        self.pos += HS as f64 * self.rate;
    }
    pub fn queued(&self) -> usize { self.queue.len() / 2 - self.qread }
    pub fn read(&mut self, out: &mut [f32], frames: usize) {
        while self.queued() < frames { self.grain(); }
        out[..frames * 2].copy_from_slice(&self.queue[self.qread * 2..(self.qread + frames) * 2]);
        self.qread += frames;
        if self.qread > 16384 {
            self.queue.drain(..self.qread * 2);
            self.qread = 0;
        }
    }
    /// Source position (frames) of the next output frame (exact at rate 1.0, within ~5 ms otherwise).
    pub fn src_pos(&self) -> f64 { self.pos - self.queued() as f64 * self.rate }
}
