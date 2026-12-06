//! Streaming mixer. `Engine::render` fills interleaved stereo f32 and is sample-accurate:
//! the transition starts on the exact frame the plan says, driven by A's source position,
//! never by a timer or a "time remaining" poll.
use crate::analysis::{analyze, Analysis};
use crate::dsp::{smoothstep, soft_limit, BandSplit, EchoDelay, Sweep2, Wsola};
use crate::plan::{plan, Kind, Plan, PlanHint};
use std::f32::consts::FRAC_PI_2;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Config {
    /// Deck gain target. None = play tracks at native level (not recommended for mixing).
    pub target_lufs: Option<f32>,
    /// Max |rate-1| for beat-matching; beyond this the planner falls back to FilterBlend.
    pub max_stretch: f64,
    /// A's transition must finish this long before A's audible end.
    pub end_guard_s: f64,
    /// Beats over which B's tempo eases back to native after the overlap.
    pub ramp_beats: u32,
    pub min_confidence: f32,
}
impl Default for Config {
    fn default() -> Self {
        Self { target_lufs: Some(-14.0), max_stretch: 0.07, end_guard_s: 0.35, ramp_beats: 32, min_confidence: 0.3 }
    }
}

/// Decoded stereo PCM (interleaved f32) at the engine sample rate + its analysis.
pub struct Track {
    pub id: String,
    pub pcm: Arc<Vec<f32>>,
    pub sr: u32,
    pub analysis: Analysis,
}
impl Track {
    pub fn new(id: &str, pcm: Vec<f32>, sr: u32) -> Self {
        let analysis = analyze(&pcm, sr);
        Self { id: id.into(), pcm: Arc::new(pcm), sr, analysis }
    }
    pub fn with_analysis(id: &str, pcm: Vec<f32>, sr: u32, analysis: Analysis) -> Self {
        Self { id: id.into(), pcm: Arc::new(pcm), sr, analysis }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    TransitionStart { from: String, to: String, kind: Kind, len_frames: usize },
    TrackChanged { id: String },
    Ended,
}

enum DeckKind { Direct(usize), Stretch(Wsola) }
struct Deck {
    track: Arc<Track>,
    gain: f32,
    kind: DeckKind,
    out_count: u64,
    rate0: f64,
    ramp_start: u64,
    ramp_len: u64,
    /// Source frame after which this deck is guaranteed to run at rate 1.0.
    rate1_after_src: usize,
}
impl Deck {
    fn direct(track: Arc<Track>, gain: f32, start: usize) -> Self {
        Self { track, gain, kind: DeckKind::Direct(start), out_count: 0, rate0: 1.0, ramp_start: 0, ramp_len: 0, rate1_after_src: 0 }
    }
    fn stretched(track: Arc<Track>, gain: f32, start: usize, rate0: f64, ramp_start: u64, ramp_len: u64) -> Self {
        let w = Wsola::new(track.pcm.clone(), start, rate0);
        let r1 = start as f64 + rate0 * ramp_start as f64 + ramp_len as f64 * (1.0 + rate0) / 2.0;
        Self { track, gain, kind: DeckKind::Stretch(w), out_count: 0, rate0, ramp_start, ramp_len,
               rate1_after_src: r1.ceil() as usize + crate::dsp::GN }
    }
    fn read(&mut self, out: &mut [f32], n: usize) {
        match &mut self.kind {
            DeckKind::Direct(pos) => {
                let src = &self.track.pcm;
                for i in 0..n {
                    let k = (*pos + i) * 2;
                    if k + 1 < src.len() { out[2 * i] = src[k]; out[2 * i + 1] = src[k + 1]; }
                    else { out[2 * i] = 0.0; out[2 * i + 1] = 0.0; }
                }
                *pos += n;
            }
            DeckKind::Stretch(w) => {
                w.set_rate(Self::rate_for(self.rate0, self.ramp_start, self.ramp_len, self.out_count));
                w.read(out, n);
            }
        }
        for v in &mut out[..n * 2] { *v *= self.gain; }
        self.out_count += n as u64;
    }
    fn rate_for(rate0: f64, rs: u64, rl: u64, k: u64) -> f64 {
        if k < rs { rate0 } else if rl == 0 || k >= rs + rl { 1.0 } else {
            let u = (k - rs) as f32 / rl as f32;
            rate0 + (1.0 - rate0) * smoothstep(0.0, 1.0, u) as f64
        }
    }
    fn src_pos(&self) -> f64 {
        match &self.kind { DeckKind::Direct(p) => *p as f64, DeckKind::Stretch(w) => w.src_pos() }
    }
    fn finished(&self) -> bool { self.src_pos() >= (self.track.pcm.len() / 2) as f64 }
}

struct Transition {
    plan: Plan,
    b: Deck,
    elapsed: usize,
    a_split: BandSplit,
    b_split: BandSplit,
    a_sweep: Sweep2, // LP on A's upper band
    b_sweep: Sweep2, // HP on B's upper band (FilterBlend only)
    echo: EchoDelay,
}

pub struct Engine {
    cfg: Config,
    sr: u32,
    cur: Option<Deck>,
    pending: Option<(Arc<Track>, Plan)>,
    trans: Option<Transition>,
    events: Vec<Event>,
    ended: bool,
    sa: Vec<f32>,
    sb: Vec<f32>,
    /// Test hook: 0 = only A, 1 = only B during overlaps (raw, unfiltered).
    pub debug_solo: Option<u8>,
}

const BLOCK: usize = 128;

impl Engine {
    pub fn new(cfg: Config, sr: u32) -> Self {
        Self { cfg, sr, cur: None, pending: None, trans: None, events: vec![], ended: false,
               sa: vec![0.0; BLOCK * 2], sb: vec![0.0; BLOCK * 2], debug_solo: None }
    }
    fn gain_for(&self, t: &Track) -> f32 {
        match self.cfg.target_lufs {
            Some(target) => 10f32.powf((target - t.analysis.lufs).clamp(-12.0, 12.0) / 20.0),
            None => 1.0,
        }
    }
    /// Start playing `t` immediately from its audible start.
    pub fn play(&mut self, t: Arc<Track>) {
        assert_eq!(t.sr, self.sr, "resample to the engine rate first");
        let g = self.gain_for(&t);
        let start = t.analysis.audible_start;
        self.cur = Some(Deck::direct(t, g, start));
        self.pending = None; self.trans = None; self.ended = false;
    }
    /// Plan the transition into `next` and arm it. Returns the plan (for UI / logging).
    pub fn queue_next(&mut self, next: Arc<Track>, gapless: bool) -> Option<Plan> {
        self.queue_next_with(next, gapless, false)
    }

    pub fn queue_next_with(&mut self, next: Arc<Track>, gapless: bool, classic_crossfade: bool) -> Option<Plan> {
        assert_eq!(next.sr, self.sr);
        let cur = self.cur.as_ref()?;
        let pos = cur.src_pos() as usize;
        let min_a_start = cur.rate1_after_src.max(pos + (0.3 * self.sr as f64) as usize);
        let hint = PlanHint { gapless, classic_crossfade, min_a_start };
        let p = plan(&cur.track.analysis, &next.analysis, &self.cfg, &hint);
        self.pending = Some((next, p.clone()));
        Some(p)
    }
    pub fn clear_next(&mut self) { self.pending = None; }
    pub fn drain_events(&mut self) -> Vec<Event> { std::mem::take(&mut self.events) }
    /// 0..1 while a transition is running (drive the two-title / two-cover blend animation).
    pub fn progress(&self) -> Option<f32> {
        self.trans.as_ref().map(|t| if t.plan.len == 0 { 1.0 } else { t.elapsed as f32 / t.plan.len as f32 })
    }
    pub fn current_id(&self) -> Option<&str> { self.cur.as_ref().map(|d| d.track.id.as_str()) }
    pub fn incoming_id(&self) -> Option<&str> { self.trans.as_ref().map(|t| t.b.track.id.as_str()) }
    pub fn position_s(&self) -> f64 { self.cur.as_ref().map_or(0.0, |d| d.src_pos() / self.sr as f64) }
    pub fn duration_s(&self) -> f64 { self.cur.as_ref().map_or(0.0, |d| d.track.analysis.frames as f64 / self.sr as f64) }

    pub fn seek(&mut self, frame: usize) {
        let Some(cur) = self.cur.take() else { return };
        let max_f = (cur.track.pcm.len() / 2).saturating_sub(1);
        let pos = frame.min(max_f);
        self.cur = Some(Deck::direct(cur.track, cur.gain, pos));
        self.trans = None;
        self.ended = false;
        if let Some((next, _)) = self.pending.take() {
            let _ = self.queue_next(next, false);
        }
    }

    pub fn render(&mut self, out: &mut [f32]) {
        let total = out.len() / 2;
        let mut done = 0;
        while done < total {
            let n = (total - done).min(BLOCK);
            self.render_block(&mut out[done * 2..(done + n) * 2], n);
            done += n;
        }
    }

    fn render_block(&mut self, out: &mut [f32], n: usize) {
        if self.trans.is_some() { return self.mix_transition(out, n); }
        if let (Some(cur), Some((_, p))) = (&self.cur, &self.pending) {
            let (pos, start) = (cur.src_pos(), p.a_start as f64);
            let until = if pos >= start { 0 } else { (start - pos).ceil() as usize };
            if until < n {
                if until > 0 { self.play_cur(&mut out[..until * 2], until); }
                self.begin_transition();
                return self.render_block(&mut out[until * 2..], n - until);
            }
        }
        self.play_cur(out, n);
    }

    fn play_cur(&mut self, out: &mut [f32], n: usize) {
        match self.cur.as_mut() {
            None => out[..n * 2].fill(0.0),
            Some(c) => {
                c.read(out, n);
                for v in &mut out[..n * 2] { *v = soft_limit(*v); }
                if c.finished() && self.pending.is_none() && !self.ended {
                    self.ended = true;
                    self.events.push(Event::Ended);
                }
            }
        }
    }

    fn begin_transition(&mut self) {
        let (next, p) = self.pending.take().unwrap();
        let from = self.cur.as_ref().unwrap().track.id.clone();
        self.events.push(Event::TransitionStart { from, to: next.id.clone(), kind: p.kind, len_frames: p.len });
        let g = self.gain_for(&next);
        if p.len == 0 {
            self.events.push(Event::TrackChanged { id: next.id.clone() });
            self.cur = Some(Deck::direct(next, g, p.b_start));
            return;
        }
        let b = Deck::stretched(next, g, p.b_start, p.b_rate, p.len as u64, p.ramp_len as u64);
        let sr = self.sr as f64;
        self.trans = Some(Transition {
            plan: p, b, elapsed: 0,
            a_split: BandSplit::new(200.0, sr), b_split: BandSplit::new(200.0, sr),
            a_sweep: Sweep2::new(false, 18000.0, sr), b_sweep: Sweep2::new(true, 20.0, sr),
            echo: EchoDelay::new(self.sr),
        });
    }

    fn finish_transition(&mut self) {
        let tr = self.trans.take().unwrap();
        self.events.push(Event::TrackChanged { id: tr.b.track.id.clone() });
        self.cur = Some(tr.b);
    }

    fn mix_transition(&mut self, out: &mut [f32], n: usize) {
        let rem = { let t = self.trans.as_ref().unwrap(); t.plan.len - t.elapsed };
        if rem == 0 { self.finish_transition(); return self.render_block(out, n); }
        if n > rem {
            self.mix_transition(&mut out[..rem * 2], rem);
            return self.render_block(&mut out[rem * 2..], n - rem);
        }
        let mut tr = self.trans.take().unwrap();
        let cur = self.cur.as_mut().unwrap();
        cur.read(&mut self.sa, n);
        tr.b.read(&mut self.sb, n);
        let len = tr.plan.len as f32;
        for i in 0..n {
            match self.debug_solo {
                Some(0) => { out[2 * i] = self.sa[2 * i]; out[2 * i + 1] = self.sa[2 * i + 1]; continue; }
                Some(_) => { out[2 * i] = self.sb[2 * i]; out[2 * i + 1] = self.sb[2 * i + 1]; continue; }
                None => {}
            }
            let t = ((tr.elapsed + i) as f32 / len).min(1.0);
            if i % 32 == 0 {
                let (_, fa, fb) = gains(tr.plan.kind, t, tr.plan.swap_width, tr.plan.vocal_overlap);
                tr.a_sweep.set_fc(fa);
                tr.b_sweep.set_fc(fb);
            }
            let (g, _, _) = gains(tr.plan.kind, t, tr.plan.swap_width, tr.plan.vocal_overlap);
            for ch in 0..2 {
                if tr.plan.kind == Kind::EchoOut {
                    let ga = (FRAC_PI_2 * smoothstep(0.0, 0.75, t)).cos();
                    let wet = (t * 0.65).min(0.55);
                    let ea = tr.echo.process(ch, self.sa[2 * i + ch] * ga, wet);
                    let gb = if t < 0.35 { 0.0 } else { (FRAC_PI_2 * smoothstep(0.35, 1.0, t)).sin() };
                    out[2 * i + ch] = soft_limit(ea + self.sb[2 * i + ch] * gb);
                    continue;
                }
                let (al, ar) = tr.a_split.split(ch, self.sa[2 * i + ch]);
                let (bl, br) = tr.b_split.split(ch, self.sb[2 * i + ch]);
                let ar = tr.a_sweep.process(ch, ar);
                let br = tr.b_sweep.process(ch, br);
                // The crossover is all-pass, not identity: blend to the raw signals at the very
                // start/end so entering/leaving the filtered path can never click.
                let pa = 1.0 - smoothstep(0.0, 0.04, t);
                let qb = smoothstep(0.96, 1.0, t);
                let bands = g[0] * al + g[1] * ar + g[2] * bl + g[3] * br;
                let y = (1.0 - pa - qb) * bands + pa * self.sa[2 * i + ch] + qb * self.sb[2 * i + ch];
                out[2 * i + ch] = soft_limit(y);
            }
        }
        tr.elapsed += n;
        let done = tr.elapsed >= tr.plan.len;
        self.trans = Some(tr);
        if done { self.finish_transition(); }
    }
}

/// ([A low, A rest, B low, B rest] gains, A low-pass fc, B high-pass fc) at progress t in 0..1.
fn gains(kind: Kind, t: f32, swap_w: f32, vocal_overlap: bool) -> ([f32; 4], f64, f64) {
    match kind {
        Kind::BeatmatchBassSwap => {
            let s_a = if vocal_overlap { smoothstep(0.04, 0.55, t) } else { smoothstep(0.08, 0.92, t) };
            let s_b = smoothstep(0.08, 0.92, t);
            let (gar, gbr) = ((FRAC_PI_2 * s_a).cos(), (FRAC_PI_2 * s_b).sin());
            let hw = swap_w.max(0.004) / 2.0;
            let sw = smoothstep(0.5 - hw, 0.5 + hw, t);
            let (gal, gbl) = ((FRAC_PI_2 * sw).cos(), (FRAC_PI_2 * sw).sin());
            let fa = if t < 0.5 { 18000.0 } else { 18000.0 * (500.0f64 / 18000.0).powf(smoothstep(0.5, 1.0, t) as f64) };
            ([gal, gar, gbl, gbr], fa, 20.0)
        }
        _ => {
            let s = smoothstep(0.0, 1.0, t);
            let gal = (FRAC_PI_2 * smoothstep(0.0, 0.6, t)).cos();
            let gar = (FRAC_PI_2 * s).cos();
            let gbr = (FRAC_PI_2 * smoothstep(0.0, 0.8, t)).sin();
            let gbl = (FRAC_PI_2 * smoothstep(0.3, 1.0, t)).sin();
            let fa = 18000.0 * (300.0f64 / 18000.0).powf(s as f64);
            let fb = 3000.0 * (30.0f64 / 3000.0).powf(smoothstep(0.0, 0.8, t) as f64);
            ([gal, gar, gbl, gbr], fa, fb)
        }
    }
}
