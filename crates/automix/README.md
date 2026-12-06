# automix: AutoMix-style transition engine (Rust)

Deps are all FOSS: rustfft (MIT/Apache), ebur128 (MIT), serde/serde_json (MIT/Apache), hound (Apache, tools/tests only).
No GPL code, so no Rubber Band: time-stretch is a built-in WSOLA (`dsp::Wsola`).

## Pipeline
decode+resample (app: symphonia/rubato, interleaved stereo f32 at ONE engine rate) -> `Track::new` (runs `analyze`, cache the `Analysis` JSON by content hash and use `Track::with_analysis` next time) -> `Engine`.

```rust
let mut eng = Engine::new(Config::default(), 44100);
eng.play(track_a);
let plan = eng.queue_next(track_b, /*gapless_album=*/false);   // call as soon as B is decoded+analysed; log plan.reason
// mixer thread, in a loop, keeping a ring buffer ~150 ms ahead of the cpal callback:
eng.render(&mut block);                                         // interleaved stereo f32
for ev in eng.drain_events() { /* TransitionStart / TrackChanged / Ended */ }
let t = eng.progress();                  // Some(0..1) during the overlap: drive the two-cover/two-title blend animation
eng.current_id(); eng.incoming_id();     // outgoing / incoming track ids for the UI
```

## Why it does not "cut" (what the old build almost certainly did wrong)
1. The start is `Plan.a_start`, a frame in A's source, checked inside `render` to the exact sample. No timers, no "seconds remaining" polling on the UI thread.
2. `plan()` only accepts windows that END >= `end_guard_s` before A's *audible* end (last frame > -50 dBFS), so a transition can never be scheduled onto silence or past the decoded length. If no window fits it shortens to a filter blend, and if even that does not fit, A plays out to its audible end (Gapless). It never switches early.
3. A is never stopped when B starts. A keeps playing at native rate and its bands are faded/swept out by the plan; it is released only when its gain is 0.
4. B enters on its first downbeat (leading silence trimmed), not frame 0, with its bass cut.
5. Beatmatch: both decks on a shared beat grid, B time-stretched (|stretch| <= 7%) then eased back to native tempo over 32 beats (`ramp_len`).
6. Bass swap on a bar line: exactly one bassline at a time; width is wider when A is fading out so the level does not step (`Plan.swap_width`).
7. Equal-power band gains, LR4 crossover, soft limiter on master.

## Kinds
`BeatmatchBassSwap` (8/16/32 beats, phrase-aligned) / `FilterBlend` (no tempo match: LP sweep on A, HP sweep on B, ~6 s) / `Gapless` (album hint or no room).

## Tests (`cargo test --release`)
Synthetic songs with known beats (src/synth.rs): BPM within 0.3%, beat jitter < 15 ms, downbeat phase, planner never overruns A's audible end,
16% tempo gap => fallback, stretch cap, no clip, no dip/surge vs A-only/B-only renders, no level jump, beat alignment A vs B in the overlap <= 20 ms,
WSOLA keeps pitch (440 Hz -> 440 Hz at +-6.5%), gapless is bit-exact, A->B->C chain with tempo ramp.
`cargo run --release --bin automix-demo` writes a listenable WAV.

## Known limits (be honest with yourself)
- Validated on SYNTHETIC music only. Run it on real tracks and tune `beat_conf` thresholds, `max_stretch`, loudness targets.
- Downbeat detection is a heuristic (low-band accent per bar position). Wrong phase = bass swap lands on beat 3 (still on the beat grid).
- No vocal-overlap avoidance and no EchoOut transition yet.
- Constant-tempo assumption inside a window (grid is per-beat, so drift is tolerated, but live bands will be rougher).
- `render` is not allocation-free at the moment a transition begins (creates the stretcher). Run it on a mixer thread feeding a ring buffer, not inside the cpal callback.
- WSOLA is decent for +-7%; swap in Rubber Band later if licensing allows.
