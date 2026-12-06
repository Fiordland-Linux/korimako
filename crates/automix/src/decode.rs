use std::fs::File;
use std::path::Path;
use std::process::Command;

use anyhow::{Result, anyhow};
use rubato::{FftFixedIn, Resampler};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Decode a local file (via symphonia) or URL/fallback (via ffmpeg) to interleaved stereo f32 at `target_sr`.
pub fn decode_interleaved(source: &str, target_sr: u32) -> Result<Vec<f32>> {
    if !source.starts_with("http://") && !source.starts_with("https://") {
        let p = Path::new(source);
        if p.exists() {
            if let Ok((pcm, sr)) = decode_symphonia(p) {
                return resample_interleaved(pcm, sr, target_sr);
            }
        }
    }
    decode_ffmpeg(source, target_sr)
}

fn decode_symphonia(path: &Path) -> Result<(Vec<f32>, u32)> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| anyhow!("no audio track"))?;
    let track_id = track.id;
    let sr = track
        .codec_params
        .sample_rate
        .ok_or_else(|| anyhow!("unknown sample rate"))?;
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;

    let mut out = Vec::new();
    let mut sbuf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        let Ok(decoded) = decoder.decode(&packet) else {
            continue;
        };
        let spec = *decoded.spec();
        let ch = spec.channels.count().max(1);
        let cap = decoded.capacity() as u64;
        let sb = sbuf.get_or_insert_with(|| SampleBuffer::<f32>::new(cap, spec));
        if sb.capacity() < decoded.frames() * ch {
            *sb = SampleBuffer::<f32>::new(cap, spec);
        }
        sb.copy_interleaved_ref(decoded);
        for frame in sb.samples().chunks_exact(ch) {
            out.push(frame[0]);
            out.push(if ch > 1 { frame[1] } else { frame[0] });
        }
    }
    if out.is_empty() {
        return Err(anyhow!("empty decoded stream"));
    }
    Ok((out, sr))
}

fn decode_ffmpeg(source: &str, target_sr: u32) -> Result<Vec<f32>> {
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            source,
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "2",
            "-ar",
            &target_sr.to_string(),
            "-",
        ])
        .output()?;
    if !out.status.success() || out.stdout.len() < 8 {
        return Err(anyhow!(
            "ffmpeg decode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let mut pcm = Vec::with_capacity(out.stdout.len() / 4);
    for c in out.stdout.chunks_exact(4) {
        pcm.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(pcm)
}

fn resample_interleaved(pcm: Vec<f32>, src_sr: u32, dst_sr: u32) -> Result<Vec<f32>> {
    if src_sr == dst_sr || pcm.is_empty() {
        return Ok(pcm);
    }
    let frames = pcm.len() / 2;
    let mut l = Vec::with_capacity(frames);
    let mut r = Vec::with_capacity(frames);
    for i in 0..frames {
        l.push(pcm[2 * i]);
        r.push(pcm[2 * i + 1]);
    }
    let chunk = 1024usize;
    let mut res = FftFixedIn::<f32>::new(src_sr as usize, dst_sr as usize, chunk, 2, 2)?;
    let mut out = Vec::with_capacity(((frames as f64 * dst_sr as f64 / src_sr as f64) as usize + 1024) * 2);
    let mut pos = 0;
    while pos + chunk <= frames {
        let res_ch = res.process(&[&l[pos..pos + chunk], &r[pos..pos + chunk]], None)?;
        for i in 0..res_ch[0].len() {
            out.push(res_ch[0][i]);
            out.push(res_ch[1][i]);
        }
        pos += chunk;
    }
    if pos < frames {
        let mut rl = l[pos..].to_vec();
        let mut rr = r[pos..].to_vec();
        rl.resize(chunk, 0.0);
        rr.resize(chunk, 0.0);
        let res_ch = res.process(&[&rl[..], &rr[..]], None)?;
        let keep = ((frames - pos) as f64 * dst_sr as f64 / src_sr as f64).ceil() as usize;
        for i in 0..keep.min(res_ch[0].len()) {
            out.push(res_ch[0][i]);
            out.push(res_ch[1][i]);
        }
    }
    Ok(out)
}
