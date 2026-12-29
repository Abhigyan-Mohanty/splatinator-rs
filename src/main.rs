mod frames; mod gui; mod pipeline; mod runner;
use anyhow::{bail, Result};
use pipeline::{Job, Quality, Tools};
use runner::Ctx;
use std::{path::PathBuf, sync::{atomic::{AtomicBool, Ordering}, Arc, OnceLock}};

const HELP: &str = "splatinator: video or photos to a Gaussian splat

  splatinator                              open the window
  splatinator make INPUT... -o FOLDER      one video, photos, or folders of photos
      --quality fast|balanced|high         default balanced
      --fps N                              frames kept per second of video (default 2)
      --steps N                            training steps (default depends on quality)
      --no-train                           stop after the camera positions
      --max-cpu C  --max-gpu C             pause above these temperatures (default 94 and 84)
  splatinator view FOLDER|FILE.ply         open a result in the Brush viewer
  splatinator check                        show the tools and temperatures";

static CANCEL: OnceLock<Arc<AtomicBool>> = OnceLock::new();
extern "C" fn on_int(_: i32) { if let Some(c) = CANCEL.get() { c.store(true, Ordering::Relaxed) } }

fn main() -> Result<()> {
    let mut a = std::env::args().skip(1);
    match a.next().as_deref() {
        None => gui::open(),
        Some("make") => make(a),
        Some("view") => pipeline::view(&Tools::find()?, &PathBuf::from(a.next().unwrap_or_else(|| ".".into()))),
        Some("check") => {
            let t = Tools::find()?;
            for p in [&t.colmap, &t.ffmpeg, &t.brush] { println!("ok  {}", p.display()) }
            println!("CPU {:?} C, GPU {:?} C", runner::cpu_temp(), runner::gpu_temp());
            Ok(())
        }
        Some("-h" | "--help" | "help") => { println!("{HELP}"); Ok(()) }
        Some(x) => bail!("Unknown command {x}\n\n{HELP}"),
    }
}

fn make(mut a: impl Iterator<Item = String>) -> Result<()> {
    let mut j = Job { inputs: vec![], out: PathBuf::new(), fps: 2., quality: Quality::Balanced, train: true, steps: None };
    let (mut cpu, mut gpu) = (94, 84);
    while let Some(x) = a.next() {
        let mut val = || a.next().ok_or_else(|| anyhow::anyhow!("{x} needs a value"));
        match x.as_str() {
            "-o" | "--output" => j.out = val()?.into(),
            "--quality" => j.quality = match val()?.as_str() { "fast" => Quality::Fast, "balanced" => Quality::Balanced, "high" => Quality::High, q => bail!("Unknown quality {q}") },
            "--fps" => j.fps = val()?.parse()?,
            "--steps" => j.steps = Some(val()?.parse()?),
            "--max-cpu" => cpu = val()?.parse()?,
            "--max-gpu" => gpu = val()?.parse()?,
            "--no-train" => j.train = false,
            s if s.starts_with('-') => bail!("Unknown option {s}\n\n{HELP}"),
            _ => j.inputs.push(x.into()),
        }
    }
    if j.inputs.is_empty() || j.out.as_os_str().is_empty() { bail!("Give an input and -o FOLDER\n\n{HELP}") }
    if !(0.1..=60.).contains(&j.fps) { bail!("--fps must be between 0.1 and 60") }
    let ctx = Ctx { log: Arc::new(|l| println!("{l}")), cancel: Arc::default(), cpu_limit: cpu, gpu_limit: gpu };
    let _ = CANCEL.set(ctx.cancel.clone());
    let h = on_int as extern "C" fn(i32) as libc::sighandler_t;
    unsafe { libc::signal(libc::SIGINT, h); libc::signal(libc::SIGTERM, h); }
    pipeline::process(&ctx, &Tools::find()?, &j).map(|_| ())
}
