use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;

use anyhow::{Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossbeam_channel::{Receiver, Sender, unbounded};
use rtrb::RingBuffer;
use sha2::{Digest, Sha256};

use crate::analysis::{Analysis, SCHEMA, analyze};
use crate::decode::decode_interleaved;
use crate::engine::{Config, Engine, Event, Track};
use crate::plan::{Kind, Plan};

pub enum PlayerCmd {
    Load {
        id: String,
        source: String,
        start_secs: f64,
    },
    QueueNext {
        id: String,
        source: String,
        automix: bool,
        gapless: bool,
    },
    ClearNext,
    Pause(bool),
    Toggle,
    Seek(f64),
    Volume(f64),
    Stop,
}

#[derive(Debug, Clone)]
pub enum PlayerEvt {
    Pos(f64),
    Duration(f64),
    Paused(bool),
    Buffering(bool),
    Loaded,
    TransitionPlanned(Plan),
    TransitionStart {
        from: String,
        to: String,
        kind: Kind,
    },
    TransitionProgress(f32),
    Switched(String),
    Ended,
    Failed(String),
}

#[derive(Clone)]
pub struct AutoMixPlayer {
    tx: Sender<PlayerCmd>,
}

impl AutoMixPlayer {
    pub fn spawn<F: Fn(PlayerEvt) + Send + 'static>(
        cache_dir: PathBuf,
        volume: f64,
        on: F,
    ) -> Result<Self> {
        let (tx, rx) = unbounded::<PlayerCmd>();
        let (ok_tx, ok_rx) = crossbeam_channel::bounded::<Result<()>>(1);

        std::thread::Builder::new()
            .name("automix-mixer".into())
            .spawn(move || {
                let host = cpal::default_host();
                let device = match host.default_output_device() {
                    Some(d) => d,
                    None => {
                        let _ = ok_tx.send(Err(anyhow!("no audio output device")));
                        return;
                    }
                };
                let config = match device.default_output_config() {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = ok_tx.send(Err(anyhow!("audio config: {e}")));
                        return;
                    }
                };
                let sr = config.sample_rate().0;
                let channels = config.channels() as usize;

                // lock-free ring buffer between mixer thread and cpal audio callback
                let rb_samples = (sr as usize * 2) / 4; // ~250ms stereo buffer
                let (mut rb_tx, mut rb_rx) = RingBuffer::<f32>::new(rb_samples.max(4096));

                let paused_flag = Arc::new(AtomicBool::new(false));
                let flush_flag = Arc::new(AtomicBool::new(false));
                let vol_bits = Arc::new(AtomicU32::new(((volume / 100.0).clamp(0.0, 1.0) as f32).to_bits()));
                let p_cb = paused_flag.clone();
                let f_cb = flush_flag.clone();
                let v_cb = vol_bits.clone();

                // audio callback: zero allocations, only pops pre-mixed samples from ring buffer
                let stream = match device.build_output_stream(
                    &config.into(),
                    move |data: &mut [f32], _| {
                        if f_cb.swap(false, Ordering::AcqRel) {
                            while rb_rx.pop().is_ok() {}
                        }
                        let vol = f32::from_bits(v_cb.load(Ordering::Relaxed));
                        if p_cb.load(Ordering::Relaxed) {
                            data.fill(0.0);
                            return;
                        }
                        let frames = data.len() / channels.max(1);
                        for f in 0..frames {
                            let l = rb_rx.pop().unwrap_or(0.0) * vol;
                            let r = rb_rx.pop().unwrap_or(0.0) * vol;
                            let base = f * channels;
                            if channels >= 2 {
                                data[base] = l;
                                data[base + 1] = r;
                                for c in 2..channels {
                                    data[base + c] = 0.0;
                                }
                            } else if channels == 1 {
                                data[base] = 0.5 * (l + r);
                            }
                        }
                    },
                    |_| {},
                    None,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = ok_tx.send(Err(anyhow!("cpal stream: {e}")));
                        return;
                    }
                };

                if let Err(e) = stream.play() {
                    let _ = ok_tx.send(Err(anyhow!("cpal play: {e}")));
                    return;
                }
                let _ = ok_tx.send(Ok(()));

                mixer_loop(
                    sr,
                    cache_dir,
                    rx,
                    &mut rb_tx,
                    &paused_flag,
                    &flush_flag,
                    &vol_bits,
                    on,
                );
                drop(stream);
            })?;

        ok_rx.recv()??;
        Ok(Self { tx })
    }

    pub fn send(&self, c: PlayerCmd) {
        let _ = self.tx.send(c);
    }
}

enum WorkMsg {
    Primary(u64, Result<Arc<Track>>, f64),
    Next(u64, Result<Arc<Track>>, bool, bool),
}

fn hash_pcm(pcm: &[f32], sr: u32) -> String {
    let mut h = Sha256::new();
    h.update(sr.to_le_bytes());
    let step = (pcm.len() / 8192).max(1);
    for i in (0..pcm.len()).step_by(step) {
        h.update(pcm[i].to_le_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn load_and_analyze(id: &str, source: &str, sr: u32, cache_dir: &PathBuf) -> Result<Arc<Track>> {
    let pcm = decode_interleaved(source, sr)?;
    let key = hash_pcm(&pcm, sr);
    let cache_file = cache_dir.join(format!("{key}.v{SCHEMA}.json"));
    let analysis = std::fs::read(&cache_file)
        .ok()
        .and_then(|b| serde_json::from_slice::<Analysis>(&b).ok())
        .filter(|a| a.schema == SCHEMA)
        .unwrap_or_else(|| {
            let a = analyze(&pcm, sr);
            let _ = std::fs::create_dir_all(cache_dir);
            if let Ok(b) = serde_json::to_vec(&a) {
                let _ = std::fs::write(&cache_file, b);
            }
            a
        });
    Ok(Arc::new(Track::with_analysis(id, pcm, sr, analysis)))
}

fn mixer_loop<F: Fn(PlayerEvt)>(
    sr: u32,
    cache_dir: PathBuf,
    rx: Receiver<PlayerCmd>,
    rb_tx: &mut rtrb::Producer<f32>,
    paused_flag: &AtomicBool,
    flush_flag: &AtomicBool,
    vol_bits: &AtomicU32,
    on: F,
) {
    let mut engine = Engine::new(Config::default(), sr);
    let (wtx, wrx) = unbounded::<WorkMsg>();
    let mut primary_serial = 0u64;
    let mut next_serial = 0u64;
    let mut has_audio = false;
    let mut mix_buf = vec![0.0f32; 512 * 2];
    let mut pos_acc = 0usize;
    let mut last_trans_prog = -1.0f32;

    loop {
        while let Ok(cmd) = rx.try_recv() {
            match cmd {
                PlayerCmd::Load {
                    id,
                    source,
                    start_secs,
                } => {
                    primary_serial += 1;
                    next_serial += 1;
                    has_audio = false;
                    let s = primary_serial;
                    let tx = wtx.clone();
                    let cd = cache_dir.clone();
                    on(PlayerEvt::Buffering(true));
                    std::thread::spawn(move || {
                        let res = load_and_analyze(&id, &source, sr, &cd);
                        let _ = tx.send(WorkMsg::Primary(s, res, start_secs));
                    });
                }
                PlayerCmd::QueueNext {
                    id,
                    source,
                    automix,
                    gapless,
                } => {
                    next_serial += 1;
                    let s = next_serial;
                    let tx = wtx.clone();
                    let cd = cache_dir.clone();
                    let classic = !automix;
                    std::thread::spawn(move || {
                        let res = load_and_analyze(&id, &source, sr, &cd);
                        let _ = tx.send(WorkMsg::Next(s, res, gapless, classic));
                    });
                }
                PlayerCmd::ClearNext => {
                    next_serial += 1;
                    engine.clear_next();
                }
                PlayerCmd::Pause(p) => {
                    paused_flag.store(p, Ordering::Relaxed);
                    on(PlayerEvt::Paused(p));
                }
                PlayerCmd::Toggle => {
                    let p = !paused_flag.load(Ordering::Relaxed);
                    paused_flag.store(p, Ordering::Relaxed);
                    on(PlayerEvt::Paused(p));
                }
                PlayerCmd::Seek(secs) => {
                    let frame = (secs.max(0.0) * sr as f64).round() as usize;
                    engine.seek(frame);
                    flush_flag.store(true, Ordering::Release);
                    on(PlayerEvt::Pos(secs.max(0.0)));
                }
                PlayerCmd::Volume(v) => {
                    vol_bits.store(((v / 100.0).clamp(0.0, 1.0) as f32).to_bits(), Ordering::Relaxed);
                }
                PlayerCmd::Stop => {
                    primary_serial += 1;
                    next_serial += 1;
                    has_audio = false;
                    engine = Engine::new(Config::default(), sr);
                }
            }
        }

        while let Ok(msg) = wrx.try_recv() {
            match msg {
                WorkMsg::Primary(s, res, start) => {
                    if s != primary_serial {
                        continue;
                    }
                    match res {
                        Ok(track) => {
                            let dur = track.analysis.frames as f64 / sr as f64;
                            engine.play(track);
                            if start > 0.1 {
                                engine.seek((start * sr as f64).round() as usize);
                            }
                            flush_flag.store(true, Ordering::Release);
                            has_audio = true;
                            paused_flag.store(false, Ordering::Relaxed);
                            on(PlayerEvt::Duration(dur));
                            on(PlayerEvt::Buffering(false));
                            on(PlayerEvt::Loaded);
                            on(PlayerEvt::Paused(false));
                        }
                        Err(e) => {
                            on(PlayerEvt::Buffering(false));
                            on(PlayerEvt::Failed(e.to_string()));
                        }
                    }
                }
                WorkMsg::Next(s, res, gapless, classic) => {
                    if s != next_serial {
                        continue;
                    }
                    if let Ok(track) = res {
                        if let Some(p) = engine.queue_next_with(track, gapless, classic) {
                            on(PlayerEvt::TransitionPlanned(p));
                        }
                    }
                }
            }
        }

        if has_audio && !paused_flag.load(Ordering::Relaxed) && rb_tx.slots() >= mix_buf.len() {
            engine.render(&mut mix_buf);
            if let Ok(chunk) = rb_tx.write_chunk_uninit(mix_buf.len()) {
                chunk.fill_from_iter(mix_buf.iter().copied());
            }
            pos_acc += mix_buf.len() / 2;
            if pos_acc >= (sr as usize / 5).max(1) {
                pos_acc = 0;
                on(PlayerEvt::Pos(engine.position_s()));
            }
            if let Some(prog) = engine.progress() {
                if (prog - last_trans_prog).abs() >= 0.002 || prog >= 0.999 {
                    last_trans_prog = prog;
                    on(PlayerEvt::TransitionProgress(prog));
                }
            } else {
                last_trans_prog = -1.0;
            }
            for ev in engine.drain_events() {
                match ev {
                    Event::TransitionStart { from, to, kind, .. } => {
                        on(PlayerEvt::TransitionStart { from, to, kind });
                    }
                    Event::TrackChanged { id } => {
                        on(PlayerEvt::Duration(engine.duration_s()));
                        on(PlayerEvt::Switched(id));
                    }
                    Event::Ended => {
                        has_audio = false;
                        on(PlayerEvt::Ended);
                    }
                }
            }
        } else {
            std::thread::sleep(Duration::from_millis(8));
        }
    }
}
