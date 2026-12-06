//! Transition planner. Pure function: no I/O, no audio. Never schedules a transition that
//! would run past A's audible end, so the mix can never "cut" because A ran out.
use crate::analysis::{key_compat, Analysis};
use crate::engine::Config;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Kind {
    /// Tempo-matched overlap, B enters with lows cut, bass swap at midpoint, A filter-swept out.
    BeatmatchBassSwap,
    /// Echo tail on A, B enters cleanly on a downbeat (used when tempo or key is incompatible).
    EchoOut,
    /// No tempo match: A low-pass sweeps closed while B high-pass sweeps open, equal power.
    FilterBlend,
    /// No overlap: A plays to its audible end, B starts at its audible start (albums / live).
    Gapless,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Plan {
    pub kind: Kind,
    /// Frame in A (source == output, A plays at native rate) where the transition begins.
    pub a_start: usize,
    /// Overlap length in output frames. 0 for Gapless.
    pub len: usize,
    /// Frame in B's source where it enters.
    pub b_start: usize,
    /// Source frames consumed per output frame by B during the overlap (1.0 = native).
    pub b_rate: f64,
    /// Frames over which B's rate eases back to 1.0 after the overlap.
    pub ramp_len: usize,
    pub beats: u32,
    /// Bass-swap width as a fraction of the overlap (tight when A is loud, wide when A is fading out).
    pub swap_width: f32,
    pub vocal_overlap: bool,
    pub score: f32,
    pub reason: String,
}
impl Plan {
    pub fn a_end(&self) -> usize { self.a_start + self.len }
}

#[derive(Clone, Debug, Default)]
pub struct PlanHint {
    pub gapless: bool,
    pub classic_crossfade: bool,
    /// A's transition may not start before this source frame (e.g. A is still easing its tempo).
    pub min_a_start: usize,
}

fn first_downbeat(a: &Analysis) -> Option<usize> {
    let t0 = a.audible_start as f64 / a.sr as f64 - 0.05;
    (0..a.beats.len()).find(|&i| a.beats[i] >= t0 && i % 4 == a.downbeat_phase)
}

pub fn plan(a: &Analysis, b: &Analysis, cfg: &Config, hint: &PlanHint) -> Plan {
    let sr = a.sr as f64;
    let a_end_s = a.audible_end as f64 / sr;
    let a_aud_s = a.audible_start as f64 / sr;
    let guard = cfg.end_guard_s;
    let min_start_s = (a_aud_s + 0.3 * (a_end_s - a_aud_s)).max(hint.min_a_start as f64 / sr);

    let gapless = |reason: &str| Plan {
        kind: Kind::Gapless, a_start: a.audible_end, len: 0, b_start: 0,
        b_rate: 1.0, ramp_len: 0, beats: 0, swap_width: 0.0, vocal_overlap: false, score: 0.0, reason: reason.into(),
    };
    if hint.gapless { return gapless("gapless hint"); }

    let mut key_clash = false;
    let why: String;
    if hint.classic_crossfade {
        why = "classic crossfade".into();
    } else {
        let beat_ok = a.beat_conf >= cfg.min_confidence && b.beat_conf >= cfg.min_confidence
            && a.beats.len() >= 32 && b.beats.len() >= 32;
        if beat_ok {
            let compat = key_compat(a.key, a.key_conf, b.key, b.key_conf);
            if a.key_conf >= 0.15 && b.key_conf >= 0.15 && compat < 0.5 {
                why = "incompatible keys".into();
                key_clash = true;
            } else {
                match best_beatmatch(a, b, cfg, min_start_s, a_end_s - guard) {
                    Ok(p) => return p,
                    Err(e) => why = e,
                }
            }
        } else {
            why = format!("low beat confidence (A {:.2}, B {:.2})", a.beat_conf, b.beat_conf);
        }
    }

    // ---- fallback: EchoOut for key clashes, 5s FilterBlend otherwise
    let avail = a_end_s - guard - min_start_s;
    let len_s = 5.0f64.min(avail);
    if len_s < 1.0 {
        return gapless(&format!("no room for overlap ({why}); playing A to its audible end"));
    }
    let t0 = a_end_s - guard - len_s;
    let b_start = 0;
    let kind = if key_clash && len_s >= 3.5 { Kind::EchoOut } else { Kind::FilterBlend };
    Plan {
        kind,
        a_start: (t0 * sr) as usize,
        len: (len_s * sr) as usize,
        b_start,
        b_rate: 1.0, ramp_len: 0, beats: 0, swap_width: 0.0, vocal_overlap: false, score: 0.0,
        reason: format!("fallback {kind:?}: {why}"),
    }
}

fn best_beatmatch(a: &Analysis, b: &Analysis, cfg: &Config, min_start_s: f64, max_end_s: f64) -> Result<Plan, String> {
    let sr = a.sr as f64;
    let nb = a.beats.len();
    let j0 = first_downbeat(b).ok_or("B has no downbeat")?;
    let m = 32.min(b.beats.len() - 1 - j0);
    if m < 8 { return Err("B too short for beat grid".into()); }
    let spb_b = (b.beats[j0 + m] - b.beats[j0]) / m as f64;
    let first_a = first_downbeat(a).ok_or("A has no downbeat")?;
    let outro_beats = nb - a.outro_start_beat;
    let a_dur_end = a.beats.last().copied().unwrap_or(0.0);

    let mut best: Option<(f32, Plan)> = None;
    let mut worst_stretch = 0.0f64;
    for &l in &[32usize, 16, 8] {
        for i in 0..nb {
            if i + l >= nb { break; }
            if i % 4 != a.downbeat_phase { continue; }
            let (t0, t1) = (a.beats[i], a.beats[i + l]);
            if t0 < min_start_s || t1 > max_end_s { continue; }
            let spb_a = (t1 - t0) / l as f64;
            // allow 1x, 2x, 1/2x tempo relations; pick the one closest to unity
            let r = [1.0f64, 2.0, 0.5].iter().map(|mult| spb_b * mult / spb_a)
                .min_by(|x, y| (x - 1.0).abs().partial_cmp(&(y - 1.0).abs()).unwrap()).unwrap();
            worst_stretch = worst_stretch.max((r - 1.0).abs());
            if (r - 1.0).abs() > cfg.max_stretch { continue; }

            let tgt = if outro_beats >= 8 && a.outro_start_beat < nb {
                a.beats[a.outro_start_beat]
            } else {
                a_dur_end.min(max_end_s) - l as f64 * spb_a
            };
            let mut sc = -(0.15 * (t0 - tgt).abs()) as f32;
            sc -= (0.12 * ((t1 - t0) - 5.0).abs()) as f32;
            sc += match l {
                32 => if outro_beats >= 32 { 0.35 } else { -0.4 },
                16 => 0.25,
                _ => -0.8,
            };
            if i >= first_a && (i - first_a) % 16 == 0 { sc += 0.3; }
            sc += key_compat(a.key, a.key_conf, b.key, b.key_conf);
            sc -= 0.03 * (a.beat_db[i] - b.beat_db[j0]).abs();
            sc -= (4.0 * (r - 1.0).abs()) as f32;

            let voc_avg = |v: &[f32], lo: usize, hi: usize| -> f32 {
                if hi <= lo || hi > v.len() { 0.0 } else { v[lo..hi].iter().sum::<f32>() / (hi - lo) as f32 }
            };
            let voc_a = voc_avg(&a.beat_vocal, i, i + l);
            let voc_b = voc_avg(&b.beat_vocal, j0, (j0 + l).min(b.beat_vocal.len()));
            let vocal_overlap = voc_a > 0.45 && voc_b > 0.45;
            if vocal_overlap {
                sc -= 2.5;
                if l > 8 { sc -= 1.0; }
            }

            if best.as_ref().map_or(true, |(s, _)| sc > *s) {
                let len = ((t1 - t0) * sr).round() as usize;
                let avg = |lo: usize, hi: usize| a.beat_db[lo..hi].iter().sum::<f32>() / (hi - lo) as f32;
                let depth = (avg(i, i + 4) - avg(i + l - 4, i + l)).max(0.0);
                let swap_width = (0.25 / l as f32).max((depth / 15.0).clamp(0.0, 1.0) * 0.3);
                let lead_s = if b.beats[j0] <= 1.0 { b.beats[j0] / r } else { 0.0 };
                let a_start_f = ((t0 - lead_s).max(min_start_s) * sr).round() as usize;
                best = Some((sc, Plan {
                    kind: Kind::BeatmatchBassSwap,
                    a_start: a_start_f,
                    len,
                    b_start: 0,
                    b_rate: r,
                    ramp_len: (cfg.ramp_beats as f64 * spb_a * sr) as usize,
                    beats: l as u32,
                    swap_width,
                    vocal_overlap,
                    score: sc,
                    reason: format!("{l} beats, A beat {i} @ {t0:.2}s, stretch {:+.2}%", (r - 1.0) * 100.0),
                }));
            }
        }
    }
    best.map(|(_, p)| p).ok_or_else(|| {
        if worst_stretch > cfg.max_stretch {
            format!("tempo gap too large (needs {:.1}% stretch, cap {:.1}%)", worst_stretch * 100.0, cfg.max_stretch * 100.0)
        } else { "no phrase-aligned window fits before A's audible end".into() }
    })
}
