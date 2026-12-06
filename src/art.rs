use material_colors::color::Rgb;
use material_colors::dynamic_color::Variant;
use material_colors::scheme::Scheme;
use material_colors::theme::ThemeBuilder;

pub struct Pixels {
    pub rgba: Vec<u8>,
    pub size: u32,
}

pub fn hires(url: &str, size: u32) -> String {
    if (url.contains("googleusercontent.com") || url.contains("ggpht.com"))
        && let Some(i) = url.rfind('=')
    {
        return format!("{}=w{size}-h{size}-l90-rj", &url[..i]);
    }
    url.to_string()
}

pub fn decode(bytes: &[u8], size: u32) -> Option<Pixels> {
    let img = image::load_from_memory(bytes).ok()?;
    let (w, h) = (img.width(), img.height());
    let side = w.min(h);
    if side == 0 {
        return None;
    }
    let cropped = img.crop_imm((w - side) / 2, (h - side) / 2, side, side);
    let out = if side > size {
        cropped.resize_exact(size, size, image::imageops::FilterType::Triangle)
    } else {
        cropped
    };
    let rgba = out.to_rgba8();
    let s = rgba.width();
    Some(Pixels {
        rgba: rgba.into_raw(),
        size: s,
    })
}

static CACHE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

pub fn set_cache(dir: std::path::PathBuf) {
    let _ = std::fs::create_dir_all(&dir);
    let _ = CACHE.set(dir);
}

fn cache_path(url: &str) -> Option<std::path::PathBuf> {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in url.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    Some(CACHE.get()?.join(format!("{h:016x}")))
}

pub async fn fetch(http: &reqwest::Client, url: &str) -> Option<Vec<u8>> {
    if url.starts_with('/') {
        return tokio::fs::read(url).await.ok();
    }
    let cp = cache_path(url);
    if let Some(p) = &cp
        && let Ok(b) = tokio::fs::read(p).await
    {
        return Some(b);
    }
    let r = http.get(url).send().await.ok()?;
    if !r.status().is_success() {
        return None;
    }
    let b = r.bytes().await.ok()?.to_vec();
    if let Some(p) = cp {
        let tmp = p.with_extension("tmp");
        if tokio::fs::write(&tmp, &b).await.is_ok() {
            let _ = tokio::fs::rename(&tmp, &p).await;
        }
    }
    Some(b)
}

pub fn prune_cache(max_bytes: u64) {
    let Some(dir) = CACHE.get() else { return };
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut v: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = rd
        .flatten()
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            Some((
                m.accessed().or_else(|_| m.modified()).ok()?,
                m.len(),
                e.path(),
            ))
        })
        .collect();
    let mut total: u64 = v.iter().map(|x| x.1).sum();
    if total <= max_bytes {
        return;
    }
    v.sort_by_key(|x| x.0);
    for (_, n, p) in v {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_file(&p).is_ok() {
            total -= n;
        }
    }
}

pub async fn load(http: &reqwest::Client, url: &str, size: u32) -> Option<Pixels> {
    let bytes = fetch(http, url).await?;
    tokio::task::spawn_blocking(move || decode(&bytes, size))
        .await
        .ok()?
}

pub fn source_color(p: &Pixels) -> Rgb {
    source_color_wh(&p.rgba, p.size, p.size)
}

pub fn source_color_wh(rgba: &[u8], w: u32, h: u32) -> Rgb {
    let step = (w.min(h) as usize / 48).max(1);
    let mut px = Vec::new();
    for y in (0..h as usize).step_by(step) {
        for x in (0..w as usize).step_by(step) {
            let i = (y * w as usize + x) * 4;
            if i + 3 < rgba.len() && rgba[i + 3] > 200 {
                px.push(Rgb::new(rgba[i], rgba[i + 1], rgba[i + 2]));
            }
        }
    }
    if px.is_empty() {
        return Rgb::new(0x8e, 0xc5, 0xff);
    }
    material_colors::image::extract_color(&px)
}

pub fn scheme(source: Rgb) -> Scheme {
    ThemeBuilder::with_source(source)
        .variant(Variant::TonalSpot)
        .build()
        .schemes
        .dark
}

pub fn backdrop(p: &Pixels) -> Pixels {
    backdrop_wh(&p.rgba, p.size, p.size)
}

pub fn backdrop_wh(rgba: &[u8], w: u32, h: u32) -> Pixels {
    let Some(img) = image::RgbaImage::from_raw(w, h, rgba.to_vec()) else {
        return Pixels {
            rgba: vec![0; 4],
            size: 1,
        };
    };
    let small = image::imageops::resize(&img, 48, 48, image::imageops::FilterType::Triangle);
    let b = image::imageops::blur(&small, 5.0);
    let mut out = image::imageops::resize(&b, 96, 96, image::imageops::FilterType::CatmullRom);
    for px in out.pixels_mut() {
        for c in &mut px.0[..3] {
            *c = (*c as f32 * 0.8) as u8;
        }
        px.0[3] = 255;
    }
    Pixels {
        rgba: out.into_raw(),
        size: 96,
    }
}

fn sample_bilinear(buf: &[u8], w: u32, h: u32, u: f32, v: f32) -> [u8; 4] {
    let x = (u * (w - 1) as f32).clamp(0.0, (w - 1) as f32);
    let y = (v * (h - 1) as f32).clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let mut out = [0u8; 4];
    let p00 = ((y0 * w + x0) * 4) as usize;
    let p10 = ((y0 * w + x1) * 4) as usize;
    let p01 = ((y1 * w + x0) * 4) as usize;
    let p11 = ((y1 * w + x1) * 4) as usize;
    for c in 0..4 {
        let a = buf[p00 + c] as f32 * (1.0 - fx) + buf[p10 + c] as f32 * fx;
        let b = buf[p01 + c] as f32 * (1.0 - fx) + buf[p11 + c] as f32 * fx;
        out[c] = (a * (1.0 - fy) + b * fy).round().clamp(0.0, 255.0) as u8;
    }
    out
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Pre-render `n_frames` of the circle -> 9-sided cookie -> 3-ring clockwise sweep from top -> circle morph.
pub fn prerender_cookie9_frames(
    cb: &[u8],
    cw: u32,
    ch: u32,
    nb: &[u8],
    nw: u32,
    nh: u32,
    n_frames: usize,
) -> Vec<(Vec<u8>, u32)> {
    if cw < 2 || ch < 2 || nw < 2 || nh < 2 || n_frames == 0 {
        return vec![];
    }
    let size = 480u32;
    let c_resized = image::RgbaImage::from_raw(cw, ch, cb.to_vec())
        .map(|im| image::imageops::resize(&im, size, size, image::imageops::FilterType::CatmullRom).into_raw());
    let n_resized = image::RgbaImage::from_raw(nw, nh, nb.to_vec())
        .map(|im| image::imageops::resize(&im, size, size, image::imageops::FilterType::CatmullRom).into_raw());
    let (cb, cw, ch) = match &c_resized {
        Some(v) => (v.as_slice(), size, size),
        None => (cb, cw, ch),
    };
    let (nb, nw, nh) = match &n_resized {
        Some(v) => (v.as_slice(), size, size),
        None => (nb, nw, nh),
    };

    let half = (size as f32) * 0.5;
    let tau = std::f32::consts::TAU;
    let frac_pi_2 = std::f32::consts::FRAC_PI_2;

    // precompute polar coordinates and 9-lobe trig basis once
    let mut lut = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        let dy = (y as f32 + 0.5 - half) / half;
        for x in 0..size {
            let dx = (x as f32 + 0.5 - half) / half;
            let r = (dx * dx + dy * dy).sqrt();
            let theta = dy.atan2(dx);
            let t9 = 9.0 * theta;
            let cw_from_top = (theta + frac_pi_2).rem_euclid(tau);
            lut.push((dx, dy, r, t9.cos(), t9.sin(), cw_from_top));
        }
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(n_frames);
    let chunk_size = n_frames.div_ceil(n_threads);
    let lut_ref = &lut;

    let sample_ring = |dx: f32, dy: f32, cw_top: f32, sweep: f32, ca: f32, sa: f32| -> [u8; 4] {
        let sweep_angle = sweep * (tau + 0.45);
        let blend = 1.0 - smoothstep(sweep_angle - 0.45, sweep_angle, cw_top);
        let u_cur = (dx / 1.78) + 0.5;
        let v_cur = (dy / 1.78) + 0.5;
        if blend <= 0.001 {
            sample_bilinear(cb, cw, ch, u_cur, v_cur)
        } else {
            let rx = dx * ca - dy * sa;
            let ry = dx * sa + dy * ca;
            let u_next = (rx / 1.78) + 0.5;
            let v_next = (ry / 1.78) + 0.5;
            if blend >= 0.999 {
                sample_bilinear(nb, nw, nh, u_next, v_next)
            } else {
                let c_px = sample_bilinear(cb, cw, ch, u_cur, v_cur);
                let n_px = sample_bilinear(nb, nw, nh, u_next, v_next);
                [
                    (c_px[0] as f32 * (1.0 - blend) + n_px[0] as f32 * blend) as u8,
                    (c_px[1] as f32 * (1.0 - blend) + n_px[1] as f32 * blend) as u8,
                    (c_px[2] as f32 * (1.0 - blend) + n_px[2] as f32 * blend) as u8,
                    255,
                ]
            }
        }
    };

    let render_frame = |fi: usize| -> (Vec<u8>, u32) {
        let p = fi as f32 / (n_frames.max(2) - 1) as f32;
        let morph = if p < 0.12 {
            smoothstep(0.0, 0.12, p)
        } else if p > 0.88 {
            1.0 - smoothstep(0.88, 1.0, p)
        } else {
            1.0
        };
        let frame_rot = p * 0.35;
        let (cr9, sr9) = ((9.0 * frame_rot).cos(), (9.0 * frame_rot).sin());

        let r1_s = smoothstep(0.08, 0.55, p);
        let r2_s = smoothstep(0.24, 0.73, p);
        let r3_s = smoothstep(0.40, 0.90, p);

        let a1 = -(1.0 - r1_s) * 0.55;
        let a2 = -(1.0 - r2_s) * 0.70;
        let a3 = -(1.0 - r3_s) * 0.85;
        let (ca1, sa1) = (a1.cos(), a1.sin());
        let (ca2, sa2) = (a2.cos(), a2.sin());
        let (ca3, sa3) = (a3.cos(), a3.sin());

        let mut out = vec![0u8; (size * size * 4) as usize];
        let ring_aa = 0.008f32;
        for (idx_px, &(dx, dy, r, ct9, st9, cw_top)) in lut_ref.iter().enumerate() {
            if r > 0.99 {
                continue;
            }
            let cos_rot = ct9 * cr9 + st9 * sr9;
            let edge_r = 0.89 * (1.0 + 0.085 * morph * cos_rot);
            let aa = ((edge_r - r) * half * 0.9).clamp(0.0, 1.0);
            if aa <= 0.001 {
                continue;
            }

            let sin_rot = st9 * cr9 - ct9 * sr9;
            let rw = r + 0.018 * morph * sin_rot;

            let px = if rw >= 0.60 + ring_aa {
                sample_ring(dx, dy, cw_top, r1_s, ca1, sa1)
            } else if rw <= 0.60 - ring_aa && rw >= 0.30 + ring_aa {
                sample_ring(dx, dy, cw_top, r2_s, ca2, sa2)
            } else if rw <= 0.30 - ring_aa {
                sample_ring(dx, dy, cw_top, r3_s, ca3, sa3)
            } else if rw > 0.45 {
                let t = smoothstep(0.60 - ring_aa, 0.60 + ring_aa, rw);
                let p_in = sample_ring(dx, dy, cw_top, r2_s, ca2, sa2);
                let p_out = sample_ring(dx, dy, cw_top, r1_s, ca1, sa1);
                [
                    (p_in[0] as f32 * (1.0 - t) + p_out[0] as f32 * t) as u8,
                    (p_in[1] as f32 * (1.0 - t) + p_out[1] as f32 * t) as u8,
                    (p_in[2] as f32 * (1.0 - t) + p_out[2] as f32 * t) as u8,
                    255,
                ]
            } else {
                let t = smoothstep(0.30 - ring_aa, 0.30 + ring_aa, rw);
                let p_in = sample_ring(dx, dy, cw_top, r3_s, ca3, sa3);
                let p_out = sample_ring(dx, dy, cw_top, r2_s, ca2, sa2);
                [
                    (p_in[0] as f32 * (1.0 - t) + p_out[0] as f32 * t) as u8,
                    (p_in[1] as f32 * (1.0 - t) + p_out[1] as f32 * t) as u8,
                    (p_in[2] as f32 * (1.0 - t) + p_out[2] as f32 * t) as u8,
                    255,
                ]
            };

            let o = idx_px * 4;
            out[o] = px[0];
            out[o + 1] = px[1];
            out[o + 2] = px[2];
            out[o + 3] = ((px[3] as f32) * aa).round() as u8;
        }
        (out, size)
    };

    let chunks: Vec<Vec<(Vec<u8>, u32)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let start = t * chunk_size;
            let end = ((t + 1) * chunk_size).min(n_frames);
            if start >= end {
                continue;
            }
            handles.push(s.spawn(move || (start..end).map(render_frame).collect()));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    chunks.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn bench_prerender_cookie9() {
        let cb = vec![128u8; 720 * 720 * 4];
        let nb = vec![200u8; 720 * 720 * 4];
        let t0 = Instant::now();
        let frames = prerender_cookie9_frames(&cb, 720, 720, &nb, 720, 720, 300);
        let dt = t0.elapsed();
        println!("prerender_cookie9_frames(720->480, 300 frames): {:?}", dt);
        assert_eq!(frames.len(), 300);
        assert_eq!(frames[0].1, 480);
        // center pixel starts as cb (128) and ends as nb (200)
        let center = ((240 * 480 + 240) * 4) as usize;
        assert!((frames[0].0[center] as i32 - 128).abs() <= 2);
        assert!((frames[299].0[center] as i32 - 200).abs() <= 2);
        assert!(dt.as_secs_f32() < 2.0, "too slow: {:?}", dt);
    }

    #[test]
    fn non_square_color_backdrop_and_cookie9() {
        let red = [200u8, 20, 20, 255].repeat(640 * 360);
        let gold = [240u8, 220, 60, 255].repeat(640 * 360);
        let sc_red = scheme(source_color_wh(&red, 640, 360));
        let sc_gold = scheme(source_color_wh(&gold, 640, 360));
        assert_ne!(sc_red.primary, sc_gold.primary);
        let bd = backdrop_wh(&gold, 640, 360);
        assert_eq!(bd.size, 96);
        assert_eq!(bd.rgba.len(), 96 * 96 * 4);
        let frames = prerender_cookie9_frames(&red, 640, 360, &gold, 640, 360, 10);
        assert_eq!(frames.len(), 10);
        assert_eq!(frames[0].1, 480);
    }
}
