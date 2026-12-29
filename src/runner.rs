//! Child processes: streamed output, cancellation, and a temperature guard that pauses the job
//! (SIGSTOP) when the laptop is too hot and continues it (SIGCONT) once it has cooled.
use anyhow::{bail, Context, Result};
use std::{
    fs,
    io::Read,
    os::{fd::{FromRawFd, OwnedFd}, unix::process::CommandExt},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

pub type Log = Arc<dyn Fn(String) + Send + Sync>;

#[derive(Clone)]
pub struct Ctx {
    pub log: Log,
    pub cancel: Arc<AtomicBool>,
    pub cpu_limit: u32,
    pub gpu_limit: u32,
}

impl Ctx {
    pub fn say(&self, s: impl Into<String>) {
        (self.log)(s.into())
    }
    pub fn check(&self) -> Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            bail!("Stopped by user")
        }
        Ok(())
    }
}

/// Hottest CPU package reading in degrees C.
pub fn cpu_temp() -> Option<u32> {
    fs::read_dir("/sys/class/thermal").ok()?.flatten().filter_map(|e| {
        let p = e.path();
        let kind = fs::read_to_string(p.join("type")).ok()?;
        if kind.trim() != "x86_pkg_temp" {
            return None;
        }
        fs::read_to_string(p.join("temp")).ok()?.trim().parse::<u32>().ok().map(|t| t / 1000)
    }).max()
}

pub fn gpu_temp() -> Option<u32> {
    let o = Command::new("nvidia-smi")
        .args(["--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"])
        .output().ok()?;
    String::from_utf8_lossy(&o.stdout).trim().parse().ok()
}

fn signal(pgid: i32, sig: i32) {
    unsafe { libc::kill(-pgid, sig); }
}

/// Turns a raw output line into something worth showing, or None.
pub type Filter = Box<dyn FnMut(&str) -> Option<String> + Send>;

/// Removes colour and cursor codes.
pub fn plain(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c != '\x1b' { if !c.is_control() || c == '\t' { o.push(c) } continue }
        if it.next_if_eq(&'[').is_some() { for d in it.by_ref() { if ('@'..='~').contains(&d) { break } } }
    }
    o.trim_end().to_string()
}

/// Splits on \n and \r, because progress bars redraw with \r. Reading in blocks keeps the bar live.
fn pump(mut r: impl Read + Send + 'static, log: Log, mut keep: Filter) -> thread::JoinHandle<Vec<String>> {
    thread::spawn(move || {
        let (mut tail, mut line, mut buf) = (Vec::<String>::new(), Vec::<u8>::new(), [0u8; 8192]);
        let mut emit = |line: &mut Vec<u8>| {
            let l = plain(&String::from_utf8_lossy(line));
            line.clear();
            if l.trim().is_empty() { return }
            if let Some(m) = keep(&l) { log(m) }
            tail.push(l);
            if tail.len() > 60 { tail.remove(0); }
        };
        // A pseudo-terminal reports EIO when the program ends, which also stops the loop.
        while let Ok(n) = r.read(&mut buf) {
            if n == 0 { break }
            for &b in &buf[..n] { if b == b'\n' || b == b'\r' { emit(&mut line) } else { line.push(b) } }
        }
        emit(&mut line);
        tail
    })
}

/// (master, slave) of a new 160-column terminal, for programs that report progress only to one.
fn terminal() -> Result<(fs::File, OwnedFd)> {
    let (mut m, mut s) = (0, 0);
    let ws = libc::winsize { ws_row: 40, ws_col: 160, ws_xpixel: 0, ws_ypixel: 0 };
    if unsafe { libc::openpty(&mut m, &mut s, std::ptr::null_mut(), std::ptr::null(), &ws) } != 0 { bail!("no terminal available") }
    unsafe { libc::fcntl(m, libc::F_SETFD, libc::FD_CLOEXEC); libc::fcntl(s, libc::F_SETFD, libc::FD_CLOEXEC); }
    Ok(unsafe { (fs::File::from_raw_fd(m), OwnedFd::from_raw_fd(s)) })
}

/// The lines that explain a failure: real error lines if there are any, else the last few.
fn reason(t: &[String]) -> String {
    let e: Vec<_> = t.iter().filter(|l| l.starts_with("E20")).map(|l| l.split_once("] ").map_or(l.as_str(), |x| x.1)).collect();
    if e.is_empty() { t.iter().rev().take(6).rev().map(String::as_str).collect::<Vec<_>>().join("\n") } else { e.join("\n") }
}

pub fn run(ctx: &Ctx, name: &str, cmd: &mut Command, tty: bool, keep: fn() -> Filter) -> Result<Duration> {
    ctx.check()?;
    let t0 = Instant::now();
    // Own process group so pause/stop reaches helpers too; nice keeps the desktop responsive.
    unsafe {
        cmd.pre_exec(|| {
            libc::nice(5);
            // If Splatinator dies, the job must not keep heating the laptop.
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            Ok(())
        });
    }
    cmd.process_group(0).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut master = None;
    if tty { let (m, s) = terminal()?; cmd.stderr(Stdio::from(s)); master = Some(m); }
    let mut ch = cmd.spawn().with_context(|| format!("could not start {name}"))?;
    cmd.stderr(Stdio::null()); // closes our copy of the terminal, so reading it ends with the program
    let pg = ch.id() as i32;
    let o = pump(ch.stdout.take().unwrap(), ctx.log.clone(), keep());
    let e = match master { Some(m) => pump(m, ctx.log.clone(), keep()), None => pump(ch.stderr.take().unwrap(), ctx.log.clone(), keep()) };
    let (mut paused, mut last) = (false, Instant::now() - Duration::from_secs(9));
    let status = loop {
        if let Some(s) = ch.try_wait()? { break s }
        if ctx.cancel.load(Ordering::Relaxed) {
            signal(pg, libc::SIGCONT);
            signal(pg, libc::SIGTERM);
            let end = Instant::now() + Duration::from_secs(4);
            while ch.try_wait()?.is_none() && Instant::now() < end { thread::sleep(Duration::from_millis(50)) }
            if ch.try_wait()?.is_none() { signal(pg, libc::SIGKILL); ch.wait()?; }
            bail!("Stopped by user");
        }
        if last.elapsed() > Duration::from_secs(1) {
            last = Instant::now();
            let (c, g) = (cpu_temp().unwrap_or(0), gpu_temp().unwrap_or(0));
            if !paused && (c >= ctx.cpu_limit || g >= ctx.gpu_limit) {
                signal(pg, libc::SIGSTOP);
                paused = true;
                ctx.say(format!("Paused to cool down (CPU {c} C, GPU {g} C)"));
            } else if paused && c + 12 <= ctx.cpu_limit && g + 5 <= ctx.gpu_limit {
                signal(pg, libc::SIGCONT);
                paused = false;
                ctx.say("Cooled down, continuing");
            }
        }
        thread::sleep(Duration::from_millis(40));
    };
    let (_, err) = (o.join(), e.join().unwrap_or_default());
    if !status.success() {
        bail!("{name} failed ({status}): {}", reason(&err));
    }
    Ok(t0.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ctx(cpu: u32) -> Ctx {
        Ctx { log: Arc::new(|_| ()), cancel: Arc::default(), cpu_limit: cpu, gpu_limit: 200 }
    }
    #[test]
    fn reports_failure_with_its_output() {
        let e = run(&ctx(200), "x", Command::new("sh").args(["-c", "echo boom >&2; exit 3"]), false, || Box::new(|_| None)).unwrap_err();
        assert!(e.to_string().contains("boom"));
    }
    #[test]
    fn codes_are_removed_and_errors_picked_out() {
        assert_eq!(plain("\x1b[0;31mbad\x1b[m \x1b[2K"), "bad");
        assert_eq!(reason(&["I2026 x] fine".into(), "E20261224 1 a.cc:3] No model".into()]), "No model");
    }
    #[test]
    fn terminal_progress_is_read_and_ends() {
        let seen = Arc::new(std::sync::Mutex::new(vec![]));
        let (s2, mut c) = (seen.clone(), ctx(200));
        c.log = Arc::new(move |l| s2.lock().unwrap().push(l));
        run(&c, "x", Command::new("sh").args(["-c", "test -t 2 && printf 'a\\rb\\n' >&2"]), true, || Box::new(|l| Some(l.into()))).unwrap();
        assert_eq!(*seen.lock().unwrap(), ["a", "b"]);
    }
    #[test]
    fn cancel_stops_a_job_and_its_children() {
        let c = ctx(200);
        let f = c.cancel.clone();
        thread::spawn(move || { thread::sleep(Duration::from_millis(200)); f.store(true, Ordering::Relaxed) });
        let t = Instant::now();
        assert!(run(&c, "x", Command::new("sh").args(["-c", "sleep 30 & sleep 30"]), false, || Box::new(|_| None)).is_err());
        assert!(t.elapsed() < Duration::from_secs(5));
    }
    #[test]
    fn a_paused_job_can_still_be_cancelled() {
        let c = ctx(0); // always "too hot": paused at once
        let f = c.cancel.clone();
        thread::spawn(move || { thread::sleep(Duration::from_millis(400)); f.store(true, Ordering::Relaxed) });
        assert!(run(&c, "x", Command::new("sleep").arg("30"), false, || Box::new(|_| None)).is_err());
    }
}
