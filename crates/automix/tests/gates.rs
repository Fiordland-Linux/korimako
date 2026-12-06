use automix::qa::*;
use automix::synth::*;
use automix::*;
use std::sync::Arc;

const SR: u32 = 44100;

fn mk(id: &str, spec: &SynthSpec) -> (Arc<Track>, Synth) {
    let s = generate(spec);
    (Arc::new(Track::new(id, s.pcm.clone(), SR)), s)
}
fn spec_a() -> SynthSpec { SynthSpec { bpm: 120.0, root: 9, minor: true, outro_fade: true, seed: 1, ..Default::default() } }
fn spec_b() -> SynthSpec { SynthSpec { bpm: 124.0, root: 9, minor: true, outro_fade: true, seed: 2, lead_silence_s: 0.9, ..Default::default() } }

#[test]
fn analysis_matches_ground_truth() {
    for (spec, name) in [(spec_a(), "A fade"), (SynthSpec { outro_fade: false, bpm: 128.0, seed: 3, ..Default::default() }, "hard stop 128")] {
        let (t, s) = mk(name, &spec);
        let a = &t.analysis;
        println!("{name}: bpm {:.3} (true {}), conf {:.2}, beats {} (true {}), phase {}, audible_end {:.2}s (music end {:.2}s), outro_start_beat {}/{}, lufs {:.1}, key {} conf {:.2}",
            a.bpm, spec.bpm, a.beat_conf, a.beats.len(), s.beats.len(), a.downbeat_phase,
            a.audible_end as f64 / SR as f64, s.music_end_s, a.outro_start_beat, a.beats.len(), a.lufs, a.key, a.key_conf);
        assert!((a.bpm / spec.bpm - 1.0).abs() < 0.003, "bpm");
        // beats vs truth: constant bias allowed (onset detector latency), jitter must be small
        let diffs: Vec<f64> = a.beats.iter().filter(|&&b| b < s.music_end_s - 0.1).map(|&b| s.beats.iter().map(|&t| b - t).min_by(|x, y| x.abs().partial_cmp(&y.abs()).unwrap()).unwrap()).collect();
        let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
        let maxdev = diffs.iter().map(|d| (d - mean).abs()).fold(0.0, f64::max);
        println!("   beat bias {:.1} ms, max jitter {:.1} ms", mean * 1000.0, maxdev * 1000.0);
        assert!(maxdev < 0.015, "beat jitter");
        assert!(mean.abs() < 0.03, "beat bias");
        // downbeats must land on true bar starts
        let k0 = a.downbeat_phase;
        let t0 = a.beats[k0];
        let nearest = s.beats.iter().enumerate().min_by(|x, y| (x.1 - t0).abs().partial_cmp(&(y.1 - t0).abs()).unwrap()).unwrap().0;
        assert_eq!(nearest % 4, 0, "downbeat phase wrong");
        assert!(a.beat_conf > 0.5);
    }
}

#[test]
fn planner_never_runs_past_audible_end_and_respects_caps() {
    let cfg = Config::default();
    let cases = [
        (spec_a(), spec_b(), "fade->fade +3.3%"),
        (SynthSpec { outro_fade: false, ..spec_a() }, spec_b(), "hardstop->fade"),
        (spec_a(), SynthSpec { bpm: 140.0, seed: 4, ..spec_b() }, "tempo gap 16%"),
        (spec_a(), SynthSpec { bpm: 60.0, seed: 5, ..spec_b() }, "half-time"),
        (SynthSpec { verse_bars: 2, chorus_bars: 2, intro_bars: 2, outro_bars: 2, ..spec_a() }, spec_b(), "very short A"),
    ];
    for (sa, sb, name) in cases {
        let (ta, _) = mk("a", &sa);
        let (tb, _) = mk("b", &sb);
        let p = plan(&ta.analysis, &tb.analysis, &cfg, &PlanHint::default());
        let aend = ta.analysis.audible_end;
        println!("{name}: {:?} a_start {:.2}s len {:.2}s rate {:.4} ({})", p.kind, p.a_start as f64 / SR as f64, p.len as f64 / SR as f64, p.b_rate, p.reason);
        assert!(p.a_end() as f64 <= aend as f64 - cfg.end_guard_s * SR as f64 + SR as f64 * 0.02 || p.kind == Kind::Gapless, "{name}: transition overruns A");
        assert!((p.b_rate - 1.0).abs() <= cfg.max_stretch + 1e-9, "{name}: stretch beyond cap");
        if p.kind == Kind::BeatmatchBassSwap {
            assert!(matches!(p.beats, 8 | 16 | 32));
        }
    }
    // explicit expectations
    let (ta, _) = mk("a", &spec_a());
    let (tb, _) = mk("b", &spec_b());
    assert_eq!(plan(&ta.analysis, &tb.analysis, &cfg, &PlanHint::default()).kind, Kind::BeatmatchBassSwap);
    let (tc, _) = mk("c", &SynthSpec { bpm: 140.0, seed: 4, ..spec_b() });
    assert_eq!(plan(&ta.analysis, &tc.analysis, &cfg, &PlanHint::default()).kind, Kind::FilterBlend, "16% gap must not be beatmatched");
    assert_eq!(plan(&ta.analysis, &tb.analysis, &cfg, &PlanHint { gapless: true, ..Default::default() }).kind, Kind::Gapless);
}

/// Render everything from `from_s` of A until `after_s` after the transition ends.
fn render_mix(ta: &Arc<Track>, tb: &Arc<Track>, cfg: Config, solo: Option<u8>, pad_s: f64) -> (Vec<f32>, Plan, usize, Vec<Event>) {
    let mut e = Engine::new(cfg, SR);
    e.debug_solo = solo;
    e.play(ta.clone());
    let p = e.queue_next(tb.clone(), false).unwrap();
    let from = p.a_start.saturating_sub((pad_s * SR as f64) as usize);
    // skip to just before the transition (decks are streaming; render & discard)
    let mut skip = vec![0f32; 2 * (from - ta.analysis.audible_start)];
    e.render(&mut skip);
    let total = p.len + 2 * (pad_s * SR as f64) as usize;
    let mut out = vec![0f32; total * 2];
    e.render(&mut out);
    let ev = e.drain_events();
    (out, p.clone(), p.a_start - from, ev)
}

#[test]
fn mix_has_no_cut_no_clip_no_dip() {
    let cfg = Config::default();
    let hop = SR as usize / 10;
    for (sa, name) in [(spec_a(), "fade outro"), (SynthSpec { outro_fade: false, ..spec_a() }, "hard-stop outro")] {
        let (ta, _) = mk("a", &sa);
        let (tb, _) = mk("b", &spec_b());
        let (mix, p, off, ev) = render_mix(&ta, &tb, cfg.clone(), None, 4.0);
        let (sol_a, _, _, _) = render_mix(&ta, &tb, cfg.clone(), Some(0), 4.0);
        let (sol_b, _, _, _) = render_mix(&ta, &tb, cfg.clone(), Some(1), 4.0);
        assert_eq!(p.kind, Kind::BeatmatchBassSwap);
        assert!(peak(&mix) < 1.0, "clipping");
        let (cm, ca, cb) = (rms_db_curve(&mix, SR, 1.0, 0.1), rms_db_curve(&sol_a, SR, 1.0, 0.1), rms_db_curve(&sol_b, SR, 1.0, 0.1));
        let (tr0, tr1) = (off / hop, ((off + p.len) / hop).min(cm.len()));
        // inside the overlap the blend must never dip below BOTH songs, nor surge above them
        let mut worst_dip = f32::MAX; let mut worst_surge = f32::MIN;
        for k in tr0..tr1 {
            worst_dip = worst_dip.min(cm[k] - ca[k].min(cb[k]));
            worst_surge = worst_surge.max(cm[k] - ca[k].max(cb[k]));
        }
        // level step between consecutive 100 ms hops, from 1 s before the blend to 1 s after it
        let (s0, s1) = (tr0.saturating_sub(10), (tr1 + 10).min(cm.len()));
        let max_step = cm[s0..s1].windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        let a_nat_step = ca[s0..tr0 + 1].windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        println!("{name}: {} | swap width {:.2} | min(mix-min(A,B)) {:.1} dB, max(mix-max(A,B)) {:.1} dB | max 100ms step {:.2} dB (A alone before blend: {:.2})",
            p.reason, p.swap_width, worst_dip, worst_surge, max_step, a_nat_step);
        assert!(worst_dip > -3.0, "{name}: loudness dip during blend");
        assert!(worst_surge < 3.5, "{name}: loudness surge during blend");
        let at = cm[s0..s1].windows(2).map(|w| (w[1] - w[0]).abs()).enumerate().fold((0, 0.0f32), |m, (i, v)| if v > m.1 { (i, v) } else { m }).0;
        println!("   largest step at +{:.1}s of the window (blend spans {:.1}s..{:.1}s)", (s0 + at) as f64 / 10.0 - tr0 as f64 / 10.0, 0.0, (tr1 - tr0) as f64 / 10.0);
        let max_500 = cm[s0..s1].windows(6).map(|w| (w[5] - w[0]).abs()).fold(0.0, f32::max);
        println!("   max change over 500 ms: {max_500:.2} dB");
        assert!(max_500 < 7.0, "{name}: level jumped >7 dB inside 500 ms");
        assert!(max_step < 4.0, "{name}: abrupt level jump (a cut)");
        assert!(ev.contains(&Event::TrackChanged { id: "b".into() }));
        assert!(cm[tr1.min(cm.len() - 1)..].iter().cloned().fold(f32::MIN, f32::max) > -30.0, "silence after blend");
    }
}

#[test]
fn tempo_matched_beats_are_aligned() {
    let cfg = Config::default();
    let (ta, _) = mk("a", &spec_a());
    let (tb, _) = mk("b", &spec_b());
    let (a_only, p, _, _) = render_mix(&ta, &tb, cfg.clone(), Some(0), 0.0);
    let (b_only, _, _, _) = render_mix(&ta, &tb, cfg, Some(1), 0.0);
    assert_eq!(a_only.len(), b_only.len());
    // compare the first 3/4 of the overlap (both decks' kicks/hats present)
    let n = (p.len * 3 / 4) * 2;
    let lag = onset_lag_ms(&a_only[..n], &b_only[..n], SR, 120.0);
    println!("A vs B onset lag in overlap: {lag:.1} ms (rate {:.4})", p.b_rate);
    assert!(lag.abs() <= 20.0, "beats misaligned by {lag} ms");
}

#[test]
fn wsola_preserves_pitch_and_duration() {
    use automix::dsp::Wsola;
    let n = SR as usize * 6;
    let mut pcm = vec![0f32; n * 2];
    for i in 0..n { let v = (2.0 * std::f64::consts::PI * 440.0 * i as f64 / SR as f64).sin() as f32 * 0.5; pcm[2 * i] = v; pcm[2 * i + 1] = v; }
    for rate in [0.94f64, 1.0, 1.065] {
        let mut w = Wsola::new(Arc::new(pcm.clone()), 0, rate);
        let frames = SR as usize * 4;
        let mut out = vec![0f32; frames * 2];
        w.read(&mut out, frames);
        // pitch via zero crossings in the middle second
        let seg: Vec<f32> = (SR as usize..2 * SR as usize).map(|i| out[2 * i]).collect();
        let zc = seg.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count() as f64;
        println!("rate {rate}: measured {zc:.1} Hz, src consumed {:.3}s for 4 s out", w.src_pos() / SR as f64);
        assert!((zc - 440.0).abs() < 3.0, "pitch shifted");
        let expect = rate * 4.0;
        assert!((w.src_pos() / SR as f64 - expect).abs() < 0.05, "duration off");
    }
}

#[test]
fn gapless_passthrough_is_bit_exact() {
    let cfg = Config { target_lufs: None, ..Default::default() };
    let (ta, _) = mk("a", &spec_a());
    let (tb, _) = mk("b", &spec_b());
    let mut e = Engine::new(cfg, SR);
    e.play(ta.clone());
    let p = e.queue_next(tb.clone(), true).unwrap();
    assert_eq!(p.kind, Kind::Gapless);
    let a0 = ta.analysis.audible_start;
    let na = p.a_start - a0;
    let nb = 3 * SR as usize;
    let mut out = vec![0f32; (na + nb) * 2];
    e.render(&mut out);
    for i in (0..na * 2).step_by(997) { assert!((out[i] - ta.pcm[a0 * 2 + i]).abs() < 1e-6); }
    for i in (0..nb * 2).step_by(997) { assert!((out[na * 2 + i] - tb.pcm[p.b_start * 2 + i]).abs() < 1e-6, "B not bit exact at {i}"); }
}

#[test]
fn three_track_chain_with_tempo_ramp() {
    // A -> B (+3.3%) -> C: B's ramp must finish before B's own transition, rate must be 1.0 at B's a_start
    let cfg = Config::default();
    let (ta, _) = mk("a", &spec_a());
    let (tb, _) = mk("b", &spec_b());
    let (tc, _) = mk("c", &SynthSpec { bpm: 126.0, seed: 6, ..spec_b() });
    let mut e = Engine::new(cfg, SR);
    e.play(ta.clone());
    let p1 = e.queue_next(tb.clone(), false).unwrap();
    let mut buf = vec![0f32; SR as usize * 4];
    let mut p2: Option<Plan> = None;
    let mut guard = 0;
    let mut evs = vec![];
    loop {
        e.render(&mut buf);
        evs.extend(e.drain_events());
        if p2.is_none() && e.current_id() == Some("b") && e.progress().is_none() {
            p2 = e.queue_next(tc.clone(), false);
        }
        if evs.iter().any(|x| matches!(x, Event::TrackChanged { id } if id == "c")) { break; }
        guard += 1;
        assert!(guard < 200, "never reached C: {evs:?}");
    }
    let p2 = p2.unwrap();
    println!("chain: {:?} then {:?} ({})", p1.kind, p2.kind, p2.reason);
    assert!(!evs.contains(&Event::Ended), "playback ended instead of transitioning");
    assert!(p2.a_start as f64 >= tb.analysis.audible_start as f64 + p1.b_rate * p1.len as f64);
}
