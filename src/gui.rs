use crate::{pipeline::{self, Job, Quality, Tools}, runner::{self, Ctx}};
use anyhow::Result;
use eframe::egui::{self, Color32, RichText};
use std::{path::PathBuf, sync::{atomic::{AtomicBool, Ordering}, mpsc::{channel, Receiver, Sender}, Arc}, thread, time::Duration};

enum Msg { Line(String), Files(Vec<PathBuf>), Base(PathBuf), Done(Result<PathBuf, String>), Temps(Option<u32>, Option<u32>) }

struct App {
    tx: Sender<Msg>, rx: Receiver<Msg>, tools: Result<Tools, String>, name: String, base: PathBuf, files: Vec<PathBuf>,
    fps: f64, quality: Quality, log: Vec<String>, busy: bool, cancel: Arc<AtomicBool>, status: String, temps: (Option<u32>, Option<u32>), last: Option<PathBuf>,
}

pub fn open() -> Result<()> {
    let o = eframe::NativeOptions { viewport: egui::ViewportBuilder::default().with_inner_size([960., 620.]).with_min_inner_size([720., 460.]).with_drag_and_drop(true), ..Default::default() };
    eframe::run_native("Splatinator", o, Box::new(|cc| Ok(Box::new(App::new(cc.egui_ctx.clone()))))).map_err(|e| anyhow::anyhow!("{e}"))
}

impl App {
    fn new(egui: egui::Context) -> Self {
        let (tx, rx) = channel();
        let t = tx.clone();
        thread::spawn(move || while t.send(Msg::Temps(runner::cpu_temp(), runner::gpu_temp())).is_ok() {
            egui.request_repaint();
            thread::sleep(Duration::from_secs(3));
        });
        let tools = Tools::find().map_err(|e| e.to_string());
        let base = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default().join("Splats");
        Self { status: if tools.is_ok() { "Ready".into() } else { "Setup needed".into() }, log: tools.as_ref().err().cloned().into_iter().collect(),
            tx, rx, tools, name: String::new(), base, files: vec![], fps: 2., quality: Quality::Balanced, busy: false, cancel: Arc::default(), temps: (None, None), last: None }
    }
    fn pick(&self, ctx: &egui::Context, folder: bool) {
        let (tx, c, base) = (self.tx.clone(), ctx.clone(), self.base.clone());
        thread::spawn(move || {
            if folder { if let Some(d) = rfd::FileDialog::new().set_directory(base).pick_folder() { let _ = tx.send(Msg::Base(d)); } }
            else if let Some(f) = rfd::FileDialog::new().add_filter("Video or photos", &["mp4", "mov", "mkv", "avi", "webm", "jpg", "jpeg", "png", "MP4", "MOV", "JPG", "JPEG", "PNG"]).pick_files() { let _ = tx.send(Msg::Files(f)); }
            c.request_repaint();
        });
    }
    fn start(&mut self, ctx: &egui::Context) {
        let n = self.name.trim();
        if n.is_empty() || n.contains('/') || n.starts_with('.') { self.status = "Give the project a simple name".into(); return }
        if self.files.is_empty() { self.status = "Choose a video or photos".into(); return }
        let Ok(tools) = self.tools.clone() else { return };
        let job = Job { inputs: self.files.clone(), out: self.base.join(n), fps: self.fps, quality: self.quality, train: true, steps: None };
        self.cancel = Arc::default();
        (self.busy, self.last) = (true, None);
        self.log.clear();
        let (tx, c, cancel) = (self.tx.clone(), ctx.clone(), self.cancel.clone());
        thread::spawn(move || {
            let (t2, c2) = (tx.clone(), c.clone());
            let rc = Ctx { log: Arc::new(move |l| { let _ = t2.send(Msg::Line(l)); c2.request_repaint(); }), cancel, cpu_limit: 94, gpu_limit: 84 };
            let r = pipeline::process(&rc, &tools, &job).map_err(|e| format!("{e:#}"));
            let _ = tx.send(Msg::Done(r));
            c.request_repaint();
        });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Line(l) => { if l.starts_with(|c: char| c.is_ascii_digit()) { self.status = l.clone() } self.log.push(l); if self.log.len() > 5000 { self.log.drain(..1000); } }
                Msg::Files(f) => self.files = f,
                Msg::Base(d) => self.base = d,
                Msg::Temps(c, g) => self.temps = (c, g),
                Msg::Done(Ok(p)) => { self.busy = false; self.status = "Done".into(); if let Ok(t) = &self.tools { if let Err(e) = pipeline::view(t, &p) { self.log.push(e.to_string()) } } self.last = Some(p) }
                Msg::Done(Err(e)) => { self.busy = false; self.status = e.lines().next().unwrap_or("Failed").into(); self.log.push(e) }
            }
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        if !dropped.is_empty() && !self.busy { self.files = dropped }
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| ui.horizontal(|ui| {
            if self.busy { ui.spinner(); }
            ui.label(&self.status);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let f = |t: Option<u32>| t.map_or("-".into(), |t| format!("{t} °C"));
                ui.weak(format!("CPU {}   GPU {}", f(self.temps.0), f(self.temps.1)));
            });
        }));
        egui::SidePanel::left("form").resizable(false).exact_width(270.).show(ctx, |ui| {
            ui.add_space(8.);
            ui.add_enabled_ui(!self.busy, |ui| {
                ui.label("Project name");
                ui.add(egui::TextEdit::singleline(&mut self.name).desired_width(f32::INFINITY));
                ui.add_space(6.);
                if ui.button("Choose video or photos...").clicked() { self.pick(ctx, false) }
                ui.weak(match self.files.as_slice() { [] => "or drop them on this window".into(), [f] => f.file_name().unwrap_or_default().to_string_lossy().into_owned(), f => format!("{} files", f.len()) });
                ui.add_space(6.);
                ui.label("Quality");
                ui.horizontal(|ui| for (q, n) in [(Quality::Fast, "Fast"), (Quality::Balanced, "Balanced"), (Quality::High, "High")] { ui.selectable_value(&mut self.quality, q, n); });
                ui.add_space(6.);
                ui.add(egui::Slider::new(&mut self.fps, 0.5..=10.).step_by(0.5).text("frames per second"));
                ui.weak("Only used for video");
                ui.add_space(6.);
                ui.label("Save in");
                ui.horizontal(|ui| { if ui.button("Change").clicked() { self.pick(ctx, true) } ui.weak(self.base.display().to_string()); });
            });
            ui.add_space(14.);
            if self.busy { if ui.button("Stop").clicked() { self.cancel.store(true, Ordering::Relaxed); self.status = "Stopping...".into() } }
            else if ui.add_enabled(self.tools.is_ok(), egui::Button::new(RichText::new("Make splat").strong()).min_size([250., 34.].into())).clicked() { self.start(ctx) }
            if let (Some(p), Ok(t)) = (self.last.clone(), &self.tools) { if ui.button("Open in viewer").clicked() { if let Err(e) = pipeline::view(t, &p) { self.log.push(e.to_string()) } } }
        });
        egui::CentralPanel::default().show(ctx, |ui| egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink(false).show(ui, |ui| {
            if self.log.is_empty() { ui.weak("Walk slowly around the subject and keep it in view. 30 to 60 seconds of video is enough."); }
            for l in &self.log { let r = RichText::new(l).monospace(); ui.label(if l.starts_with("Paused") { r.color(Color32::from_rgb(220, 150, 40)) } else { r }); }
        }));
    }
    fn on_exit(&mut self, _: Option<&eframe::glow::Context>) { self.cancel.store(true, Ordering::Relaxed); thread::sleep(Duration::from_millis(150)); }
}
