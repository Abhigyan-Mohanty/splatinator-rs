//! Video -> sharp frames in one decoding pass. ffmpeg decodes (Intel VA-API when possible) and pipes several
//! candidates per wanted frame; the sharpest of each group is kept, so motion-blurred frames never reach COLMAP.
use crate::{pipeline::Tools, runner::Ctx};
use anyhow::{bail, Context, Result};
use std::{
    io::{BufReader, Read},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
};

pub struct Video { pub w: usize, pub h: usize, pub fps: f64 }

pub fn probe(t: &Tools, v: &Path) -> Result<Video> {
    let o = Command::new(&t.ffprobe).args(["-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate:stream_side_data=rotation", "-of", "default=nw=1"]).arg(v).output()?;
    let s = String::from_utf8_lossy(&o.stdout).to_string();
    let get = |k: &str| s.lines().find_map(|l| l.strip_prefix(k).and_then(|l| l.strip_prefix('=')).map(str::to_string));
    let (mut w, mut h): (usize, usize) = (
        get("width").context("this file has no readable video")?.parse()?, get("height").context("no height")?.parse()?);
    let rate = get("avg_frame_rate").unwrap_or_default();
    let (n, d) = rate.split_once('/').unwrap_or((&rate, "1"));
    let fps = n.parse::<f64>().unwrap_or(0.) / d.parse::<f64>().unwrap_or(1.);
    // Phones store portrait video sideways plus a rotation flag; ffmpeg turns it upright for us.
    if get("rotation").and_then(|r| r.parse::<f64>().ok()).is_some_and(|r| (r.abs() as i64 / 90) % 2 == 1) {
        std::mem::swap(&mut w, &mut h);
    }
    Ok(Video { w, h, fps: if fps.is_finite() && fps > 0. { fps } else { 30. } })
}

/// Output size: longest side at most `side`, both even, never enlarged.
pub fn fit(w: usize, h: usize, side: usize) -> (usize, usize) {
    let k = (side as f64 / w.max(h) as f64).min(1.);
    let e = |x: usize| (((x as f64 * k) / 2.).round() as usize * 2).max(2);
    (e(w), e(h))
}

/// Variance of the Laplacian on the green channel, every second row. Higher = sharper.
pub fn sharpness(rgb: &[u8], w: usize, h: usize) -> f64 {
    let (mut sum, mut sq, mut n) = (0i64, 0i64, 0i64);
    let st = w * 3;
    for y in (1..h - 1).step_by(2) {
        let (up, row, dn) = (&rgb[(y - 1) * st..y * st], &rgb[y * st..(y + 1) * st], &rgb[(y + 1) * st..(y + 2) * st]);
        let (mut a, mut b) = (0i32, 0i64);
        for x in 1..w - 1 {
            let i = x * 3 + 1;
            let l = 4 * row[i] as i32 - row[i - 3] as i32 - row[i + 3] as i32 - up[i] as i32 - dn[i] as i32;
            a += l;
            b += (l * l) as i64;
        }
        sum += a as i64;
        sq += b;
        n += w as i64 - 2;
    }
    let m = sum as f64 / n as f64;
    sq as f64 / n as f64 - m * m
}

fn decoder(t: &Tools, v: &Path, hw: bool, rate: f64, w: usize, h: usize) -> Result<Child> {
    let mut c = Command::new(&t.ffmpeg);
    c.args(["-v", "error", "-nostdin"]);
    if hw { c.args(["-hwaccel", "vaapi", "-hwaccel_device", "/dev/dri/renderD128"]); }
    c.arg("-i").arg(v).args(["-map", "0:v:0", "-vf", &format!("fps={rate:.4},scale={w}:{h}:flags=area,format=rgb24"),
        "-f", "rawvideo", "-"]);
    Ok(c.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?)
}

pub fn extract(ctx: &Ctx, t: &Tools, v: &Path, out: &Path, fps: f64, side: usize) -> Result<usize> {
    let info = probe(t, v)?;
    let (w, h) = fit(info.w, info.h, side);
    let group = ((info.fps / fps).floor() as usize).clamp(1, 4);
    let rate = (fps * group as f64).min(info.fps);
    ctx.say(format!("Video {}x{} at {:.0} fps -> {w}x{h}, best of {group} for each of {fps} frames per second", info.w, info.h, info.fps));
    for hw in [true, false] {
        let n = decode(ctx, decoder(t, v, hw, rate, w, h)?, out, w, h, group)?;
        if n > 0 { return Ok(n) }
        if hw { ctx.say("Intel video decoding is not available for this file, using the CPU") }
    }
    bail!("No frames could be read from the video")
}

fn decode(ctx: &Ctx, mut ch: Child, out: &Path, w: usize, h: usize, group: usize) -> Result<usize> {
    let mut rd = BufReader::with_capacity(1 << 20, ch.stdout.take().unwrap());
    // Two encoders keep up with the decoder; the small queue bounds memory.
    let (tx, rx) = mpsc::sync_channel::<(usize, Vec<u8>)>(3);
    let rx = std::sync::Mutex::new(rx);
    let mut saved = 0;
    let res = thread::scope(|s| -> Result<()> {
        let jobs: Vec<_> = (0..2).map(|_| s.spawn(|| -> Result<()> {
            loop {
                let Ok((i, px)) = rx.lock().unwrap().recv() else { return Ok(()) };
                jpeg_encoder::Encoder::new_file(out.join(format!("{i:05}.jpg")), 95)?
                    .encode(&px, w as u16, h as u16, jpeg_encoder::ColorType::Rgb)?;
            }
        })).collect();
        let (mut buf, mut best, mut score, mut k) = (vec![0u8; w * h * 3], vec![0u8; w * h * 3], -1f64, 0);
        let mut end = false;
        while !end {
            if let Err(e) = ctx.check() { let _ = ch.kill(); let _ = ch.wait(); drop(tx); return Err(e) }
            end = rd.read_exact(&mut buf).is_err();
            if !end {
                let q = sharpness(&buf, w, h);
                if q > score { score = q; std::mem::swap(&mut buf, &mut best); }
                k += 1;
            }
            if k == group || (end && k > 0) {
                if tx.send((saved, best.clone())).is_err() { break }
                saved += 1;
                (score, k) = (-1., 0);
                if saved % 50 == 0 { ctx.say(format!("{saved} frames kept")) }
            }
        }
        drop(tx);
        for j in jobs { j.join().unwrap()?; }
        Ok(())
    });
    let st = ch.wait()?;
    res?;
    if !st.success() && saved > 0 { ctx.say("The video ended with a read error; using the frames before it") }
    Ok(saved)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes() {
        assert_eq!(fit(3840, 2160, 1600), (1600, 900));
        assert_eq!(fit(2160, 3840, 1600), (900, 1600));
        assert_eq!(fit(640, 480, 1600), (640, 480));
        assert_eq!(fit(1919, 1079, 1600), (1600, 900));
    }
    #[test]
    fn blur_scores_lower() {
        let (w, h) = (64, 64);
        let img = |soft: bool| -> Vec<u8> { (0..w * h).flat_map(|i| {
            let x = i % w;
            let v = if soft { (128. + 100. * (x as f64 / 10.).sin()) as u8 } else if x / 4 % 2 == 0 { 28 } else { 228 };
            [v, v, v] }).collect() };
        assert!(sharpness(&img(false), w, h) > 20. * sharpness(&img(true), w, h));
    }
}
