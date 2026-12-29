use crate::{frames, runner::{run, Ctx, Filter}};
use anyhow::{bail, Context, Result};
use std::{fs, os::unix::process::CommandExt, path::{Path, PathBuf}, process::{Command, Stdio}, time::Instant};

const MARK: &str = "splatinator.txt";

#[derive(Clone)]
pub struct Tools { pub colmap: PathBuf, pub ffmpeg: PathBuf, pub ffprobe: PathBuf, pub brush: PathBuf }

impl Tools {
    /// $SPLATINATOR_TOOLS, else a tools/ folder in a parent of the program.
    pub fn find() -> Result<Self> {
        let exe = std::env::current_exe()?.canonicalize()?;
        let dir = std::env::var_os("SPLATINATOR_TOOLS").map(PathBuf::from)
            .or_else(|| exe.ancestors().skip(1).map(|p| p.join("tools")).find(|p| p.join("env/bin").is_dir()))
            .context("COLMAP and Brush are missing. Run ./setup.sh in the Splatinator folder")?;
        let b = dir.join("env/bin");
        let t = Self { colmap: b.join("colmap"), ffmpeg: b.join("ffmpeg"), ffprobe: b.join("ffprobe"), brush: dir.join("brush/brush_app") };
        for p in [&t.colmap, &t.ffmpeg, &t.ffprobe, &t.brush] {
            if !p.is_file() { bail!("{} is missing. Run ./setup.sh", p.display()) }
        }
        Ok(t)
    }
}

/// Everything that trades time for detail. The ceilings come from measurements on the MX330 (2 GB).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Quality { Fast, Balanced, High }

pub struct Preset { pub side: usize, pub features: u32, pub overlap: u32, pub train_side: u32, pub splats: u32, pub steps: u32, /** percent of the steps done at full size */ pub full: u32, pub sh: u32 }

impl Quality {
    pub fn preset(self) -> Preset {
        match self {
            Quality::Fast => Preset { side: 1280, features: 3000, overlap: 8, train_side: 640, splats: 150_000, steps: 3000, full: 100, sh: 1 },
            Quality::Balanced => Preset { side: 1600, features: 4096, overlap: 10, train_side: 800, splats: 300_000, steps: 7000, full: 100, sh: 2 },
            Quality::High => Preset { side: 1920, features: 8192, overlap: 12, train_side: 1120, splats: 600_000, steps: 20_000, full: 100, sh: 2 },
        }
    }
}

#[derive(Clone)]
pub struct Job { pub inputs: Vec<PathBuf>, pub out: PathBuf, pub fps: f64, pub quality: Quality, pub train: bool, pub steps: Option<u32> }

fn ext(p: &Path) -> String { p.extension().unwrap_or_default().to_string_lossy().to_lowercase() }
fn is_photo(p: &Path) -> bool { matches!(ext(p).as_str(), "jpg" | "jpeg" | "png") }

/// A video, a list of photos, or folders of photos.
fn expand(inputs: &[PathBuf]) -> Result<(bool, Vec<PathBuf>)> {
    let mut v = vec![];
    for p in inputs {
        if p.is_dir() {
            let mut d: Vec<_> = fs::read_dir(p)?.flatten().map(|e| e.path()).filter(|p| is_photo(p)).collect();
            d.sort();
            v.extend(d);
        } else if p.is_file() { v.push(p.clone()) } else { bail!("{} does not exist", p.display()) }
    }
    let photos = v.iter().filter(|p| is_photo(p)).count();
    match (photos, v.len()) {
        (_, 0) => bail!("No photos or video found"),
        (0, 1) => Ok((true, v)),
        (a, b) if a == b => Ok((false, v)),
        _ => bail!("Choose one video, or only photos (jpg, png)"),
    }
}

/// Makes the project folder. Only folders this program made are ever cleared, and only its own files in them.
fn prepare(out: &Path) -> Result<()> {
    if out.exists() && fs::read_dir(out)?.next().is_some() {
        if !out.join(MARK).is_file() { bail!("{} already has other files in it. Choose another project name", out.display()) }
        for d in ["input", "work", "images", "sparse", "stereo"] {
            let p = out.join(d);
            if p.is_dir() { fs::remove_dir_all(p)? }
        }
        for f in ["run-colmap-geometric.sh", "run-colmap-photometric.sh"] { let _ = fs::remove_file(out.join(f)); }
    }
    for d in ["input", "work/global", "work/incremental"] { fs::create_dir_all(out.join(d))? }
    fs::write(out.join(MARK), "Made by Splatinator. Its own files here are replaced when the project is run again.\n")?;
    Ok(())
}

/// COLMAP: show only how far the camera solver is.
fn quiet() -> Filter {
    Box::new(|l| l.split_once("num_reg_frames=").and_then(|x| x.1.trim_end_matches(')').parse::<u32>().ok()).filter(|n| n % 20 == 0).map(|n| format!("   {n} images placed so far")))
}

/// Brush: "[4s] ...  50/100  Steps (8.9/s, 6s remaining)" becomes one line per 5 %.
fn progress() -> Filter {
    let mut next = 5;
    Box::new(move |l| {
        if l.contains("panicked") || l.contains("Error") { return Some(l.into()) }
        let (a, b) = l.split_once(" Steps (")?;
        let (n, of) = a.split_whitespace().last()?.split_once('/')?;
        let (n, of) = (n.parse::<u64>().ok()?, of.parse::<u64>().ok().filter(|x| *x > 0)?);
        let pc = n * 100 / of;
        if pc < next { return None }
        next = pc / 5 * 5 + 5;
        Some(format!("   {pc}%  step {n} of {of}  {}", b.split_once(", ")?.1.trim_end_matches(')')))
    })
}

fn colmap(t: &Tools, cmd: &str) -> Command {
    let mut c = Command::new(&t.colmap);
    c.arg(cmd).env("QT_QPA_PLATFORM", "offscreen");
    c
}

fn registered(model: &Path) -> usize {
    if !model.join("images.bin").is_file() { return 0 }
    // images.bin starts with the number of registered images (u64, little endian).
    fs::read(model.join("images.bin")).ok().and_then(|b| b.get(..8).map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize)).unwrap_or(0)
}

/// The model with most images among the numbered folders in `dir`.
fn best_model(dir: &Path) -> Option<(PathBuf, usize)> {
    fs::read_dir(dir).ok()?.flatten().map(|e| { let p = e.path(); let n = registered(&p); (p, n) }).filter(|m| m.1 > 0).max_by_key(|m| m.1)
}

pub fn process(ctx: &Ctx, t: &Tools, job: &Job) -> Result<PathBuf> {
    let start = Instant::now();
    let q = job.quality.preset();
    let (video, files) = expand(&job.inputs)?;
    let out = std::path::absolute(&job.out)?;
    prepare(&out)?;
    let (img, db) = (out.join("input"), out.join("work/database.db"));
    let mut times = vec![];
    let mut done = |ctx: &Ctx, n: &'static str, s: f64| { ctx.say(format!("   {n}: {s:.1} s")); times.push((n, s)); };

    ctx.say("1/6 Reading the images");
    let s = Instant::now();
    let n = if video { frames::extract(ctx, t, &files[0], &img, job.fps, q.side)? } else {
        for (i, f) in files.iter().enumerate() {
            std::os::unix::fs::symlink(f.canonicalize()?, img.join(format!("{i:05}.{}", ext(f))))?;
        }
        files.len()
    };
    done(ctx, "images", s.elapsed().as_secs_f64());
    if n < 3 { bail!("Only {n} images: a reconstruction needs at least 20 overlapping views") }
    if n < 20 { ctx.say(format!("Only {n} images. 50 or more overlapping views work best")) }

    ctx.say(format!("2/6 Finding features in {n} images"));
    let d = run(ctx, "Feature extraction", colmap(t, "feature_extractor").arg("--image_path").arg(&img).arg("--database_path").arg(&db)
        .args(["--ImageReader.single_camera", if video { "1" } else { "0" }, "--ImageReader.camera_model", "SIMPLE_RADIAL",
            "--FeatureExtraction.max_image_size", &q.side.to_string(), "--SiftExtraction.max_num_features", &features(q.features, n).to_string()]), false, quiet)?;
    done(ctx, "features", d.as_secs_f64());

    ctx.say("3/6 Matching");
    let mut m = colmap(t, if video || n > 200 { "sequential_matcher" } else { "exhaustive_matcher" });
    m.arg("--database_path").arg(&db);
    if video || n > 200 { m.args(["--SequentialMatching.overlap", &q.overlap.to_string()]); }
    let d = run(ctx, "Matching", &mut m, false, quiet)?;
    done(ctx, "matching", d.as_secs_f64());

    ctx.say("4/6 Working out the camera positions");
    let s = Instant::now();
    let model = solve(ctx, t, &out, &db, &img, n)?;
    done(ctx, "cameras", s.elapsed().as_secs_f64());

    ctx.say("5/6 Removing lens distortion");
    let d = run(ctx, "Undistortion", colmap(t, "image_undistorter").arg("--image_path").arg(&img).arg("--input_path").arg(&model)
        .arg("--output_path").arg(&out).args(["--output_type", "COLMAP", "--max_image_size", &q.side.to_string()]), false, quiet)?;
    let zero = out.join("sparse/0");
    fs::create_dir_all(&zero)?;
    for e in fs::read_dir(out.join("sparse"))?.flatten().map(|e| e.path()).filter(|p| p.is_file()) {
        fs::rename(&e, zero.join(e.file_name().unwrap()))?;
    }
    done(ctx, "undistortion", d.as_secs_f64());

    if job.train {
        let steps = job.steps.unwrap_or(q.steps);
        ctx.say(format!("6/6 Training the splat: {steps} steps, up to {} splats", q.splats));
        let d = train(ctx, t, &out, &q, steps)?;
        done(ctx, "training", d);
    }
    let r = times.iter().map(|(n, s)| format!("{n}\t{s:.1}\n")).collect::<String>();
    fs::write(out.join("timings.tsv"), r)?;
    ctx.say(format!("Done in {:.0} s: {}", start.elapsed().as_secs_f64(), out.display()));
    Ok(out)
}

/// The step-by-step solver first: measured here, it was more accurate than the global one (0.62 against 0.69-0.90 px)
/// and no slower on larger sets. The global solver is the second chance when too few images are placed.
/// Solver time grows with images x features, and large sets overlap more, so each image can carry fewer.
fn features(preset: u32, n: usize) -> u32 { if n > 120 { (preset * 120 / n as u32).max(2000).min(preset) } else { preset } }

fn solve(ctx: &Ctx, t: &Tools, out: &Path, db: &Path, img: &Path, n: usize) -> Result<PathBuf> {
    let order = [("Step-by-step solver", "mapper", "work/incremental", INCREMENTAL), ("Global solver", "global_mapper", "work/global", GLOBAL)];
    let mut best: Option<(PathBuf, usize)> = None;
    for (i, (name, cmd, dir, args)) in order.into_iter().enumerate() {
        if i > 0 { ctx.say(format!("   Too few images placed; trying the {}", name.to_lowercase())) }
        let o = out.join(dir);
        let r = run(ctx, name, colmap(t, cmd).arg("--database_path").arg(db).arg("--image_path").arg(img).arg("--output_path").arg(&o).args(args).args(if cmd == "mapper" && n <= 120 { SMALL } else { &[] }), false, quiet);
        ctx.check()?;
        if let Err(e) = r { ctx.say(format!("{name}: {e}")) }
        if let Some(m) = best_model(&o) {
            ctx.say(format!("   {name}: {} of {n} images placed", m.1));
            if best.as_ref().map_or(true, |b| m.1 > b.1) { best = Some(m) }
        }
        if best.as_ref().is_some_and(|b| b.1 * 10 >= n * 9) { break }
    }
    best.map(|b| b.0).context("The images do not overlap enough. Film more slowly, keep the subject in view, or use more frames per second")
}

pub const GLOBAL: &[&str] = &["--GlobalMapper.ba_num_iterations", "2", "--GlobalMapper.ba_ceres_max_num_iterations", "40",
    "--GlobalMapper.keep_max_num_tracks", "10000"];
/// Fewer, cheaper adjustment rounds: 22 s instead of 51 s on 72 images, with the same error (0.62 px).
pub const INCREMENTAL: &[&str] = &["--Mapper.ba_global_frames_ratio", "1.4", "--Mapper.ba_global_points_ratio", "1.4",
    "--Mapper.ba_global_max_refinements", "1", "--Mapper.ba_global_max_num_iterations", "20", "--Mapper.ba_global_ignore_redundant_points3D", "1"];
/// Also cheaper rounds after each new image. Good on 72 images, but slower than leaving it out on 236.
const SMALL: &[&str] = &["--Mapper.ba_local_max_refinements", "1", "--Mapper.ba_local_max_num_iterations", "15"];

/// Brush tunes itself for the GPU and stores the result in ./target. One shared folder avoids repeating that per project.
fn cache(fallback: &Path) -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")));
    match base.map(|b| b.join("splatinator")) { Some(d) if fs::create_dir_all(&d).is_ok() => d, _ => fallback.into() }
}

/// Every step costs the GPU as much as it has pixels to compare, so most steps run on half-size images (a quarter of
/// the pixels) and the rest at full size, starting from that result.
fn train(ctx: &Ctx, t: &Tools, out: &Path, q: &Preset, steps: u32) -> Result<f64> {
    // A folder of its own: Brush starts from any single .ply it finds, and an earlier splat has other coordinates.
    let dir = out.join("work/train");
    if dir.exists() { fs::remove_dir_all(&dir)? }
    fs::create_dir_all(&dir)?;
    for n in ["images", "sparse"] { std::os::unix::fs::symlink(out.join(n).canonicalize()?, dir.join(n))? }
    let full = if steps >= 1000 { steps * q.full / 100 } else { steps };
    let coarse = steps - full;
    let mut secs = 0.;
    if coarse > 0 {
        let mut c = trainer(t, &dir, "coarse.ply", q, coarse, q.train_side / 2);
        c.args(["--growth-stop-iter", &(coarse * 3 / 4).to_string()]);
        secs += run(ctx, "Training on half-size images", &mut c, true, progress)?.as_secs_f64();
        fs::rename(dir.join("coarse.ply"), dir.join("init.ply")).context("Training ended without writing a splat")?;
        ctx.say(format!("   Now {full} steps at full size"));
    }
    let mut c = trainer(t, &dir, "result.ply", q, full, q.train_side);
    if coarse > 0 { c.args(["--growth-stop-iter", &(full / 4).to_string(), "--lr-mean", "5e-6"]); } else { c.args(["--growth-stop-iter", &(full / 2).to_string()]); }
    secs += run(ctx, "Training", &mut c, true, progress)?.as_secs_f64();
    if !dir.join("result.ply").is_file() { bail!("Training ended without writing a splat") }
    if let Some(old) = keep_old(out)? { ctx.say(format!("   The earlier splat is kept as {old}")) }
    fs::rename(dir.join("result.ply"), out.join("splat.ply"))?;
    Ok(secs)
}

/// Gives an existing splat.ply the first free name splat-1.ply, splat-2.ply, ...
fn keep_old(out: &Path) -> Result<Option<String>> {
    let old = out.join("splat.ply");
    if !old.is_file() { return Ok(None) }
    let name = (1..).map(|i| format!("splat-{i}.ply")).find(|n| !out.join(n).exists()).unwrap();
    fs::rename(old, out.join(&name))?;
    Ok(Some(name))
}

fn trainer(t: &Tools, dir: &Path, name: &str, q: &Preset, steps: u32, side: u32) -> Command {
    let mut c = Command::new(&t.brush);
    c.arg(dir).current_dir(cache(dir)).env("WGPU_POWER_PREF", "high")
        .args(["--total-steps", &steps.to_string(), "--export-every", &steps.to_string(), "--export-name", name, "--export-path"]).arg(dir)
        .args(["--max-splats", &q.splats.to_string(), "--max-resolution", &side.to_string(), "--sh-degree", &q.sh.to_string()]);
    c
}

/// Opens a finished splat (or a project) in the Brush viewer, independent of this program.
pub fn view(t: &Tools, p: &Path) -> Result<()> {
    let p = p.canonicalize().with_context(|| format!("{} does not exist", p.display()))?;
    let f = if p.is_dir() && p.join("splat.ply").is_file() { p.join("splat.ply") } else { p };
    let mut c = Command::new(&t.brush);
    c.arg(&f).arg("--with-viewer").current_dir(cache(Path::new("."))).process_group(0).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    let mut child = c.spawn().context("Brush did not start")?;
    std::thread::spawn(move || child.wait()); // otherwise a closed viewer stays behind as a dead process
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tmp(n: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("splatinator-{n}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }
    #[test]
    fn never_clears_a_folder_it_did_not_make() {
        let p = tmp("own");
        fs::create_dir(p.join("images")).unwrap();
        fs::write(p.join("images/mine.jpg"), "x").unwrap();
        assert!(prepare(&p).is_err());
        assert!(p.join("images/mine.jpg").exists());
        fs::remove_dir_all(p).unwrap();
    }
    #[test]
    fn rerun_keeps_photo_originals_and_unknown_files() {
        let (p, src) = (tmp("rerun"), tmp("src"));
        fs::write(src.join("a.jpg"), "x").unwrap();
        prepare(&p).unwrap();
        std::os::unix::fs::symlink(src.join("a.jpg"), p.join("input/00000.jpg")).unwrap();
        fs::write(p.join("splat.ply"), "old").unwrap();
        prepare(&p).unwrap();
        assert!(src.join("a.jpg").exists() && p.join("splat.ply").exists());
        assert_eq!(fs::read_dir(p.join("input")).unwrap().count(), 0);
        for d in [p, src] { fs::remove_dir_all(d).unwrap() }
    }
    #[test]
    fn earlier_splats_are_kept() {
        let p = tmp("old");
        assert_eq!(keep_old(&p).unwrap(), None);
        for (i, t) in ["a", "b"].iter().enumerate() {
            fs::write(p.join("splat.ply"), t).unwrap();
            assert_eq!(keep_old(&p).unwrap(), Some(format!("splat-{}.ply", i + 1)));
        }
        assert_eq!((fs::read_to_string(p.join("splat-1.ply")).unwrap(), p.join("splat.ply").exists()), ("a".into(), false));
        fs::remove_dir_all(p).unwrap();
    }
    #[test]
    fn training_progress() {
        let mut p = progress();
        assert_eq!(p("[2s] ooo  1/100  Steps (3/s, 27s remaining)"), None);
        assert_eq!(p("[4s] ooo  50/100     Steps (8.9/s, 6s remaining)").unwrap(), "   50%  step 50 of 100  6s remaining");
        assert_eq!(p("[4s] ooo  52/100     Steps (8.9/s, 6s remaining)"), None);
    }
    #[test]
    fn large_sets_use_fewer_features() {
        assert_eq!([features(4096, 60), features(4096, 236), features(4096, 1000), features(1500, 1000)], [4096, 2082, 2000, 1500]);
    }
    #[test]
    fn inputs() {
        let p = tmp("in");
        for f in ["b.JPG", "a.png", "v.mp4", "n.txt"] { fs::write(p.join(f), "x").unwrap() }
        let (v, f) = expand(&[p.clone()]).unwrap();
        assert!(!v && f.len() == 2 && f[0].ends_with("a.png"));
        assert!(expand(&[p.join("v.mp4")]).unwrap().0);
        assert!(expand(&[p.join("v.mp4"), p.join("a.png")]).is_err());
        fs::remove_dir_all(p).unwrap();
    }
}
