//! The winit app: window lifetime, input handling and the requests to the daemon.

use super::draw::{self, ERROR_SECS, NOTICE_SECS, PREVIEW_TEXT, ROW_H, WIN_H, WIN_W};
use super::field::Field;
use super::gfx::{Gfx, Target, Tex};
use super::voice::Recorder;
use super::{UiEvent, UiHandles, UiRequest, UiSender};
use crate::config::trim_heap;
use crate::embed::MODEL_ID;
use crate::store::Store;
use crate::thumbs;
use crate::types::{Filter, Hit, Kind, Status};
use anyhow::Result;
use chrono::{DateTime, Local};
use rusqlite::InterruptHandle;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::cursor::{Cursor, CursorIcon};
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, KeyCode, ModifiersState, NamedKey, PhysicalKey};
use winit::platform::wayland::{KeyboardInteractivity, Layer, WindowAttributesWayland};
use winit::window::{WindowAttributes, WindowId};

const DOUBLE_CLICK: Duration = Duration::from_millis(400);
const PREVIEW_EDGE: u32 = 1280;
const TEXT_PREVIEW_BYTES: usize = 4000;
const PREVIEW_CHUNK_CHARS: usize = 2000;
const PREVIEW_CACHE_CAP: usize = 16;
const CHIP_EDGE: u32 = 1536;
/// Twice the row thumbnail size, for HiDPI outputs.
const ROW_THUMB_EDGE: u32 = 96;
/// Row thumbnails kept on the GPU in an LRU cache.
const MAX_ROW_THUMBS: usize = 128;
/// Drop the wgpu device, glyph atlas and font database after this long closed so idle VRAM is 0.
const GFX_IDLE_UNLOAD: Duration = Duration::from_secs(90);
/// Rows per mouse wheel notch.
const WHEEL_ROWS: f32 = 3.0;
/// The time constant of the scroll animation.
const SCROLL_EASE: f32 = 0.035;
/// The overlay size relative to the 920 x 580 layout, and the Ctrl+= / Ctrl+- limits.
const DEFAULT_ZOOM: f32 = 1.2;
const ZOOM_RANGE: (f32, f32) = (0.8, 1.8);
/// Image files above this size go to the clipboard as a file link, not as image data.
const MAX_COPY_BYTES: u64 = 50 << 20;

pub struct Thumb {
    pub tex: Rc<Tex>,
    pub dims: (u32, u32),
    last_used: u64,
}

pub struct Preview {
    pub path: PathBuf,
    pub tex: Option<Rc<Tex>>,
    pub dims: (u32, u32),
    pub text: Option<String>,
    pub meta: String,
    chunk_id: Option<i64>,
    /// Cached `(scale_bits, logical_height)` for `scroll_preview`.
    text_height: Option<(u32, f32)>,
}

#[derive(Default)]
pub struct State {
    pub query: Field,
    pub chip: Option<Arc<image::RgbImage>>,
    pub chip_tex: Option<Rc<Tex>>,
    pub audio: Option<Arc<Vec<f32>>>,
    pub filter: Filter,
    pub hits: Vec<Hit>,
    pub sel: usize,
    pub scroll: f32,
    pub search_id: u64,
    pub pending: bool,
    pub status: Status,
    pub error: Option<(String, Instant)>,
    /// A confirmation for the status line, such as "Copied the path".
    pub notice: Option<(String, Instant)>,
    pub preview: Option<Preview>,
    pub preview_scroll: f32,
    /// The pointer is over the scrollbar, or drags it.
    pub scrollbar_hot: bool,
    /// The button under the pointer.
    pub hover: Option<draw::Button>,
    /// Row thumbnails of images and videos, by path.
    pub thumbs: HashMap<PathBuf, Thumb>,
}

struct PreviewJob {
    path: PathBuf,
    kind: Kind,
    file_id: Option<i64>,
    chunk_id: Option<i64>,
    want_text: bool,
}

enum PreviewCmd {
    Load(PreviewJob),
    /// Overlay closed: free decoded preview images and SQLite page cache immediately.
    Clear,
}

struct Loaded {
    path: PathBuf,
    image: Option<image::RgbaImage>,
    text: Option<String>,
    meta: Option<String>,
}

enum Msg {
    Preview(Loaded),
    Thumb(PathBuf, Option<image::RgbaImage>),
    PastedImage(image::RgbImage),
    PastedText(String),
    Notice(String),
    Error(String),
}

/// Sends a message from a worker thread and wakes the event loop.
#[derive(Clone)]
struct Wake {
    tx: Sender<Msg>,
    proxy: EventLoopProxy,
}

impl Wake {
    fn send(&self, m: Msg) {
        let _ = self.tx.send(m);
        self.proxy.wake_up();
    }
}

struct App {
    requests: Sender<UiRequest>,
    latest_search: Arc<AtomicU64>,
    sql_interrupt: Arc<InterruptHandle>,
    /// Preview commands for the one worker thread.
    previews: Sender<PreviewCmd>,
    /// Row thumbnail loads, and the paths already asked for.
    thumb_jobs: Sender<(PathBuf, Kind)>,
    thumbs_asked: HashSet<PathBuf>,
    thumb_tick: u64,
    /// `st.scroll` eases toward this value.
    scroll_target: f32,
    last_frame: Option<Instant>,
    /// The pointer position in logical window coordinates.
    pointer: Option<(f32, f32)>,
    /// True once the user moves the selection; new results then keep the selected file.
    moved: bool,
    /// While the scrollbar is dragged: where the pointer holds the thumb, from its top.
    drag: Option<f32>,
    /// The size of the whole overlay; Ctrl+= and Ctrl+- change it until the daemon restarts.
    zoom: f32,
    /// A press in the search field selects text while the pointer moves.
    field_drag: bool,
    /// The pointer shape last set on the window.
    cursor: CursorIcon,
    last_field_click: Option<Instant>,
    events: Receiver<UiEvent>,
    msgs: Receiver<Msg>,
    wake: Wake,
    gfx: Option<Gfx>,
    open: Option<Target>,
    st: State,
    mods: ModifiersState,
    /// True when the next open starts with an empty query (not after Ctrl+S).
    fresh: bool,
    rec: Option<Recorder>,
    /// The clickable areas of the last frame.
    layout: draw::Layout,
    opened_at: Option<Instant>,
    closed_at: Option<Instant>,
}

pub fn run(
    requests: Sender<UiRequest>,
    handles: UiHandles,
    ready: impl FnOnce(UiSender),
) -> Result<()> {
    let event_loop = EventLoop::new()?;
    let proxy = event_loop.create_proxy();
    let (tx, events) = channel();
    ready(UiSender::new(tx, proxy.clone()));
    let (mtx, msgs) = channel();
    let wake = Wake { tx: mtx, proxy };
    let previews = preview_worker(handles.db, wake.clone());
    let thumb_jobs = thumb_worker(wake.clone());
    let app = App {
        requests,
        latest_search: handles.latest_search,
        sql_interrupt: handles.sql_interrupt,
        events,
        msgs,
        wake,
        previews,
        thumb_jobs,
        thumbs_asked: HashSet::new(),
        thumb_tick: 0,
        scroll_target: 0.0,
        last_frame: None,
        pointer: None,
        moved: false,
        drag: None,
        zoom: DEFAULT_ZOOM,
        field_drag: false,
        cursor: CursorIcon::Default,
        last_field_click: None,
        gfx: None,
        open: None,
        st: State::default(),
        mods: ModifiersState::default(),
        fresh: true,
        rec: None,
        layout: draw::Layout::default(),
        opened_at: None,
        closed_at: None,
    };
    event_loop.run_app(app)?;
    Ok(())
}

fn spawn_command(mut cmd: Command, stdin: Option<Vec<u8>>, wake: Wake) {
    // The Nix wrapper sets LD_LIBRARY_PATH for mmsearch; opened apps must not inherit it.
    cmd.env_remove("LD_LIBRARY_PATH");
    cmd.stdout(Stdio::null()).stderr(Stdio::null());
    cmd.stdin(if stdin.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    std::thread::spawn(move || match cmd.spawn() {
        Ok(mut child) => {
            if let (Some(data), Some(mut pipe)) = (stdin, child.stdin.take()) {
                let _ = pipe.write_all(&data);
            }
            let _ = child.wait();
        }
        Err(e) => wake.send(Msg::Error(format!(
            "{}: {e}",
            cmd.get_program().to_string_lossy()
        ))),
    });
}

fn human_size(n: u64) -> String {
    let mut v = n as f64;
    let mut unit = 0;
    while v >= 1024.0 && unit < 4 {
        v /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", ["B", "KB", "MB", "GB", "TB"][unit])
    }
}

fn meta_line(path: &Path) -> String {
    match std::fs::metadata(path) {
        Ok(m) => {
            let when = m.modified().map(|t| {
                DateTime::<Local>::from(t)
                    .format("%Y-%m-%d %H:%M")
                    .to_string()
            });
            format!(
                "{} · modified {}",
                human_size(m.len()),
                when.unwrap_or_else(|_| "unknown".into())
            )
        }
        Err(_) => "file not found".into(),
    }
}

fn quick_meta(modified: Option<i64>) -> String {
    match modified.and_then(|ts| DateTime::from_timestamp(ts, 0)) {
        Some(t) => format!(
            "modified {}",
            t.with_timezone(&Local).format("%Y-%m-%d %H:%M")
        ),
        None => String::new(),
    }
}

fn load_text_preview(store: &mut Option<Store>, db: &Path, job: &PreviewJob) -> Option<String> {
    if job.chunk_id.is_some() || job.file_id.is_some() {
        if store.is_none() {
            *store = Store::open_light(db, MODEL_ID).ok();
        }
        if let Some(s) = store.as_ref() {
            let body = job
                .chunk_id
                .and_then(|id| s.chunk_text(id).ok().flatten())
                .or_else(|| job.file_id.and_then(|id| s.first_text(id).ok().flatten()));
            if let Some(b) = body {
                return Some(b.chars().take(PREVIEW_CHUNK_CHARS).collect());
            }
        }
    }
    if job.kind == Kind::Pdf {
        return None;
    }
    use std::io::Read;
    let mut buf = Vec::new();
    if let Ok(f) = std::fs::File::open(&job.path) {
        let _ = f.take(TEXT_PREVIEW_BYTES as u64).read_to_end(&mut buf);
    }
    // Binary files show no text.
    if !buf.is_empty() && !buf.contains(&0) {
        Some(String::from_utf8_lossy(&buf).into_owned())
    } else {
        None
    }
}

fn cache_get_image(
    cache: &mut VecDeque<(PathBuf, image::RgbaImage)>,
    path: &Path,
) -> Option<image::RgbaImage> {
    let pos = cache.iter().position(|(p, _)| p == path)?;
    let entry = cache.remove(pos)?;
    let img = entry.1.clone();
    cache.push_front(entry);
    Some(img)
}

fn cache_put_image(
    cache: &mut VecDeque<(PathBuf, image::RgbaImage)>,
    path: PathBuf,
    img: image::RgbaImage,
) {
    if let Some(pos) = cache.iter().position(|(p, _)| p == &path) {
        cache.remove(pos);
    }
    cache.push_front((path, img));
    while cache.len() > PREVIEW_CACHE_CAP {
        cache.pop_back();
    }
}

/// One thread loads previews, metadata and SQLite text chunks off the UI thread, skipping
/// to the newest request so rapid navigation never builds a decode backlog.
fn preview_worker(db: PathBuf, wake: Wake) -> Sender<PreviewCmd> {
    let (tx, rx) = channel::<PreviewCmd>();
    std::thread::Builder::new()
        .name("preview".into())
        .spawn(move || {
            let mut next: Option<PreviewCmd> = None;
            let mut store: Option<Store> = None;
            let mut img_cache: VecDeque<(PathBuf, image::RgbaImage)> =
                VecDeque::with_capacity(PREVIEW_CACHE_CAP);
            loop {
                let mut cmd = match next.take() {
                    Some(c) => c,
                    None => match rx.recv() {
                        Ok(c) => c,
                        Err(_) => return,
                    },
                };
                while let Ok(newer) = rx.try_recv() {
                    cmd = newer;
                }
                let job = match cmd {
                    PreviewCmd::Clear => {
                        img_cache.clear();
                        img_cache.shrink_to_fit();
                        store = None;
                        trim_heap();
                        continue;
                    }
                    PreviewCmd::Load(j) => j,
                };
                let meta = meta_line(&job.path);
                match job.kind {
                    Kind::Image => {
                        if let Some(cached) = cache_get_image(&mut img_cache, &job.path) {
                            wake.send(Msg::Preview(Loaded {
                                path: job.path,
                                image: Some(cached),
                                text: None,
                                meta: Some(meta),
                            }));
                            continue;
                        }
                        if let Some(small) = thumbs::load(&job.path) {
                            wake.send(Msg::Preview(Loaded {
                                path: job.path.clone(),
                                image: Some(small),
                                text: None,
                                meta: Some(meta.clone()),
                            }));
                            // The selection moved on or overlay closed: skip full decode.
                            if let Ok(newer) = rx.try_recv() {
                                next = Some(newer);
                                continue;
                            }
                        } else {
                            wake.send(Msg::Preview(Loaded {
                                path: job.path.clone(),
                                image: None,
                                text: None,
                                meta: Some(meta.clone()),
                            }));
                        }
                        let full = thumbs::open_image(&job.path)
                            .ok()
                            .map(|i| i.thumbnail(PREVIEW_EDGE, PREVIEW_EDGE).to_rgba8());
                        if let Some(img) = &full {
                            cache_put_image(&mut img_cache, job.path.clone(), img.clone());
                        }
                        wake.send(Msg::Preview(Loaded {
                            path: job.path,
                            image: full,
                            text: None,
                            meta: Some(meta),
                        }));
                    }
                    Kind::Video => {
                        let poster = thumbs::load(&job.path);
                        wake.send(Msg::Preview(Loaded {
                            path: job.path,
                            image: poster,
                            text: None,
                            meta: Some(meta),
                        }));
                    }
                    _ => {
                        let text = if job.want_text {
                            load_text_preview(&mut store, &db, &job)
                        } else {
                            None
                        };
                        wake.send(Msg::Preview(Loaded {
                            path: job.path,
                            image: None,
                            text,
                            meta: Some(meta),
                        }));
                    }
                }
            }
        })
        .expect("spawn preview worker");
    tx
}

/// Loads row thumbnails, newest request first: visible rows are pushed last so they decode first.
fn thumb_worker(wake: Wake) -> Sender<(PathBuf, Kind)> {
    let (tx, rx) = channel::<(PathBuf, Kind)>();
    std::thread::Builder::new()
        .name("thumbs".into())
        .spawn(move || {
            let mut queue = Vec::new();
            loop {
                if queue.is_empty() {
                    match rx.recv() {
                        Ok(j) => queue.push(j),
                        Err(_) => return,
                    }
                }
                queue.extend(rx.try_iter());
                let Some((path, kind)) = queue.pop() else {
                    continue;
                };
                let small = if let Some(cached) = thumbs::load(&path) {
                    Some(
                        image::DynamicImage::ImageRgba8(cached)
                            .thumbnail(ROW_THUMB_EDGE, ROW_THUMB_EDGE)
                            .to_rgba8(),
                    )
                } else if kind == Kind::Image {
                    thumbs::open_image(&path).ok().map(|img| {
                        // Scale down from the 256 px cached thumbnail instead of scaling the
                        // full-resolution source a second time.
                        match thumbs::store_and_return(&path, &img) {
                            Ok(thumb256) => image::DynamicImage::ImageRgba8(thumb256)
                                .thumbnail(ROW_THUMB_EDGE, ROW_THUMB_EDGE)
                                .to_rgba8(),
                            Err(_) => img.thumbnail(ROW_THUMB_EDGE, ROW_THUMB_EDGE).to_rgba8(),
                        }
                    })
                } else {
                    None
                };
                wake.send(Msg::Thumb(path, small));
            }
        })
        .expect("spawn thumb worker");
    tx
}

impl App {
    fn redraw(&self) {
        if let Some(t) = &self.open {
            t.window.request_redraw();
        }
    }

    fn fail(&mut self, msg: String) {
        tracing::warn!("{msg}");
        self.st.error = Some((msg, Instant::now()));
        self.redraw();
    }

    fn selected(&self) -> Option<&Hit> {
        self.st.hits.get(self.st.sel)
    }

    fn has_query(&self) -> bool {
        !self.st.query.is_empty() || self.st.chip.is_some() || self.st.audio.is_some()
    }

    fn reset_transient_state(&mut self) {
        let status = std::mem::take(&mut self.st.status);
        let error = self.st.error.take();
        let thumbs = std::mem::take(&mut self.st.thumbs);
        // A thumbnail that was missing, say for a video not indexed yet, gets another try.
        self.thumbs_asked.retain(|p| thumbs.contains_key(p));
        let id = self.st.search_id;
        self.st = State {
            status,
            error,
            thumbs,
            search_id: id,
            ..State::default()
        };
        self.scroll_target = 0.0;
        self.moved = false;
    }

    fn open_window(&mut self, el: &dyn ActiveEventLoop) {
        if self.open.is_some() {
            return;
        }
        self.opened_at = Some(Instant::now());
        self.closed_at = None;
        if self.fresh {
            self.reset_transient_state();
            self.fresh = false;
        }
        if self.gfx.is_none() {
            match Gfx::new() {
                Ok(g) => self.gfx = Some(g),
                Err(e) => return self.fail(format!("GPU: {e:#}")),
            }
        }
        let keyboard = if std::env::var("MMSEARCH_NO_GRAB").is_ok_and(|v| v == "1") {
            KeyboardInteractivity::None
        } else {
            KeyboardInteractivity::Exclusive
        };
        let wayland = WindowAttributesWayland::default()
            .with_layer_shell()
            .with_layer(Layer::Overlay)
            .with_exclusive_zone(-1)
            .with_keyboard_interactivity(keyboard);
        let attrs = WindowAttributes::default()
            .with_title("mmsearch")
            .with_decorations(false)
            .with_transparent(true)
            .with_resizable(false)
            .with_surface_size(LogicalSize::new(
                (WIN_W * self.zoom) as f64,
                (WIN_H * self.zoom) as f64,
            ))
            .with_platform_attributes(Box::new(wayland));
        let window = match el.create_window(attrs) {
            Ok(w) => std::sync::Arc::from(w),
            Err(e) => return self.fail(format!("window: {e}")),
        };
        match self
            .gfx
            .as_ref()
            .expect("gfx was created above")
            .target(window)
        {
            Ok(t) => {
                t.window.request_redraw();
                self.open = Some(t);
            }
            Err(e) => return self.fail(format!("surface: {e:#}")),
        }
        let _ = self.requests.send(UiRequest::Shown);
        self.refresh_preview();
    }

    /// Destroys the window and surface; releases preview/chip/hit buffers immediately when closed.
    fn close(&mut self, keep_state: bool) {
        if self.open.take().is_none() {
            return;
        }
        self.rec = None;
        self.drag = None;
        self.field_drag = false;
        self.st.scrollbar_hot = false;
        self.st.hover = None;
        self.pointer = None;
        // A new surface starts with the default pointer.
        self.cursor = CursorIcon::Default;
        self.fresh = !keep_state;
        if !keep_state {
            // Cancel any in-flight search and free VRAM/RAM held by preview, chip, caches and hit list.
            self.st.search_id += 1;
            self.latest_search
                .store(self.st.search_id, Ordering::Release);
            self.sql_interrupt.interrupt();
            self.reset_transient_state();
            if let Some(g) = &mut self.gfx {
                g.clear_text_cache();
            }
            let _ = self.previews.send(PreviewCmd::Clear);
            let _ = self.requests.send(UiRequest::Hidden);
            self.closed_at = Some(Instant::now());
            trim_heap();
        }
    }

    fn notice(&mut self, msg: &str) {
        self.st.notice = Some((msg.to_string(), Instant::now()));
        self.redraw();
    }

    fn search(&mut self) {
        self.st.search_id += 1;
        let id = self.st.search_id;
        // Signal staleness and interrupt SQLite before sending the new request so only older
        // queries can ever be interrupted.
        self.latest_search.store(id, Ordering::Release);
        self.sql_interrupt.interrupt();
        self.moved = false;
        if !self.has_query() {
            self.st.hits.clear();
            self.st.pending = false;
            self.st.sel = 0;
            self.scroll_target = 0.0;
            self.st.scroll = 0.0;
            self.refresh_preview();
            self.redraw();
            return;
        }
        self.st.pending = true;
        let _ = self.requests.send(UiRequest::Search {
            id,
            text: self.st.query.text.clone(),
            image: self.st.chip.clone(),
            audio: self.st.audio.clone(),
            filter: self.st.filter,
            sent_at: Instant::now(),
        });
        self.redraw();
    }

    fn set_chip(&mut self, img: image::RgbImage) {
        // The model scales an image to 280 tokens anyway; a full-page screenshot would only
        // cost memory and time.
        let img = image::DynamicImage::ImageRgb8(img);
        let img = if img.width().max(img.height()) > CHIP_EDGE {
            img.thumbnail(CHIP_EDGE, CHIP_EDGE)
        } else {
            img
        };
        if let Some(g) = &self.gfx {
            self.st.chip_tex = Some(g.upload(&img.to_rgba8()));
        }
        self.st.chip = Some(Arc::new(img.into_rgb8()));
        self.search();
    }

    /// Moves the list to `target`, clamped. Wheel and keys animate; a touchpad moves at once.
    fn set_scroll(&mut self, target: f32, animate: bool) {
        self.scroll_target = target.clamp(0.0, draw::max_scroll(self.st.hits.len()));
        if !animate {
            self.st.scroll = self.scroll_target;
        }
        self.redraw();
    }

    fn select(&mut self, i: usize) {
        if i >= self.st.hits.len() {
            return;
        }
        self.st.sel = i;
        self.moved = true;
        self.set_scroll(draw::scroll_to(i, self.scroll_target), true);
        self.refresh_preview();
    }

    fn step(&mut self, delta: isize) {
        let n = self.st.hits.len() as isize;
        if n > 0 {
            self.select((self.st.sel as isize + delta).clamp(0, n - 1) as usize);
        }
    }

    /// After a wheel scroll, moves the selection to the nearest fully visible row, so the
    /// preview always belongs to a row on screen and the arrow keys go on from there.
    fn keep_selection_visible(&mut self) {
        let rows = draw::full_rows(self.scroll_target, self.st.hits.len());
        if rows.is_empty() || rows.contains(&self.st.sel) {
            return;
        }
        self.st.sel = if self.st.sel < rows.start {
            rows.start
        } else {
            rows.end - 1
        };
        self.moved = true;
        self.refresh_preview();
    }

    /// Scrolls long preview text. Returns false if the preview has no text to scroll.
    fn scroll_preview(&mut self, dy: f32) -> bool {
        let s = self.scale();
        let s_bits = s.to_bits();
        let (Some(pv), Some(g)) = (self.st.preview.as_mut(), self.gfx.as_mut()) else {
            return false;
        };
        if pv.tex.is_some() {
            return false;
        }
        let Some(text) = pv.text.as_deref() else {
            return false;
        };
        let height = match pv.text_height {
            Some((bits, h)) if bits == s_bits => h,
            _ => {
                let h = draw::preview_text_height(g, s, text);
                pv.text_height = Some((s_bits, h));
                h
            }
        };
        let max = (height - PREVIEW_TEXT[3]).max(0.0);
        self.st.preview_scroll = (self.st.preview_scroll - dy).clamp(0.0, max);
        self.redraw();
        true
    }

    fn evict_old_thumbs(&mut self) {
        if self.st.thumbs.len() <= MAX_ROW_THUMBS {
            if self.thumbs_asked.len() > MAX_ROW_THUMBS * 4 {
                self.thumbs_asked.retain(|p| self.st.thumbs.contains_key(p));
            }
            return;
        }
        let mut ticks: Vec<u64> = self.st.thumbs.values().map(|t| t.last_used).collect();
        ticks.sort_unstable();
        let keep = MAX_ROW_THUMBS * 3 / 4;
        let cutoff = ticks[ticks.len().saturating_sub(keep)];
        self.st.thumbs.retain(|path, t| {
            let keep = t.last_used >= cutoff;
            if !keep {
                self.thumbs_asked.remove(path);
            }
            keep
        });
    }

    /// Asks for the thumbnails of the visible rows and of the next page.
    /// Pushes off-screen rows first and visible rows last (reversed) so the LIFO worker decodes
    /// visible rows from top to bottom first.
    fn request_thumbs(&mut self) {
        let n = self.st.hits.len();
        let rows = draw::visible_rows(self.st.scroll, n);
        let next_end = (rows.end + draw::page_rows()).min(n);

        self.thumb_tick += 1;
        let tick = self.thumb_tick;
        for hit in &self.st.hits[rows.start..next_end] {
            if let Some(t) = self.st.thumbs.get_mut(&hit.path) {
                t.last_used = tick;
            }
        }
        self.evict_old_thumbs();

        for hit in &self.st.hits[rows.end..next_end] {
            if matches!(hit.kind, Kind::Image | Kind::Video)
                && self.thumbs_asked.insert(hit.path.clone())
            {
                let _ = self.thumb_jobs.send((hit.path.clone(), hit.kind));
            }
        }
        for hit in self.st.hits[rows.start..rows.end].iter().rev() {
            if matches!(hit.kind, Kind::Image | Kind::Video)
                && self.thumbs_asked.insert(hit.path.clone())
            {
                let _ = self.thumb_jobs.send((hit.path.clone(), hit.kind));
            }
        }
    }

    fn set_filter(&mut self, f: Filter) {
        if f != self.st.filter {
            self.st.filter = f;
            self.search();
        }
    }

    fn cycle_filter(&mut self, delta: isize) {
        let all = Filter::ALL;
        let at = all.iter().position(|&f| f == self.st.filter).unwrap_or(0) as isize;
        self.set_filter(all[(at + delta).rem_euclid(all.len() as isize) as usize]);
    }

    /// Points the preview at the selected hit and loads its image, text and metadata off the UI thread.
    fn refresh_preview(&mut self) {
        let Some(hit) = self.selected() else {
            self.st.preview = None;
            return;
        };
        if self.st.preview.as_ref().is_some_and(|p| p.path == hit.path) {
            // A later search pass can find a better chunk of the same file.
            let chunk_id = hit.chunk_id;
            let file_id = hit.file_id;
            let kind = hit.kind;
            let path = hit.path.clone();
            let text = hit.preview.clone();
            if let Some(pv) = self.st.preview.as_mut() {
                if let Some(text) = text {
                    if pv.tex.is_none() && pv.text.as_ref() != Some(&text) {
                        pv.text = Some(text);
                        pv.text_height = None;
                        pv.chunk_id = chunk_id;
                        self.st.preview_scroll = 0.0;
                        self.redraw();
                    }
                } else if pv.tex.is_none()
                    && chunk_id.is_some()
                    && pv.chunk_id != chunk_id
                    && !matches!(kind, Kind::Image | Kind::Video)
                {
                    pv.chunk_id = chunk_id;
                    let _ = self.previews.send(PreviewCmd::Load(PreviewJob {
                        path,
                        kind,
                        file_id,
                        chunk_id,
                        want_text: true,
                    }));
                }
            }
            return;
        }
        let (path, kind, file_id, chunk_id, modified) = (
            hit.path.clone(),
            hit.kind,
            hit.file_id,
            hit.chunk_id,
            hit.modified,
        );
        let text = hit
            .preview
            .clone()
            .filter(|_| !matches!(kind, Kind::Image | Kind::Video));
        // Reuse an already-uploaded row thumbnail as an instant placeholder while full preview loads.
        let (placeholder_tex, placeholder_dims) = if matches!(kind, Kind::Image | Kind::Video) {
            self.st
                .thumbs
                .get(&path)
                .map_or((None, (0, 0)), |t| (Some(t.tex.clone()), t.dims))
        } else {
            (None, (0, 0))
        };
        self.st.preview_scroll = 0.0;
        self.redraw();
        let want_text = text.is_none()
            && matches!(
                kind,
                Kind::Text | Kind::Code | Kind::Data | Kind::Pdf | Kind::Other
            );
        self.st.preview = Some(Preview {
            path: path.clone(),
            tex: placeholder_tex,
            dims: placeholder_dims,
            text,
            meta: quick_meta(modified),
            chunk_id,
            text_height: None,
        });
        let _ = self.previews.send(PreviewCmd::Load(PreviewJob {
            path,
            kind,
            file_id,
            chunk_id,
            want_text,
        }));
    }

    fn open_file(&mut self) {
        if let Some(hit) = self.selected() {
            let mut cmd = Command::new("setsid");
            cmd.args(["-f", "xdg-open"]).arg(&hit.path);
            spawn_command(cmd, None, self.wake.clone());
            self.close(false);
        }
    }

    fn reveal_file(&mut self) {
        if let Some(hit) = self.selected() {
            let mut cmd = Command::new("busctl");
            cmd.args([
                "--user",
                "call",
                "org.freedesktop.FileManager1",
                "/org/freedesktop/FileManager1",
                "org.freedesktop.FileManager1",
                "ShowItems",
                "ass",
                "1",
            ])
            .arg(crate::thumbs::uri(&hit.path))
            .arg("");
            spawn_command(cmd, None, self.wake.clone());
            self.close(false);
        }
    }

    fn copy_path(&mut self) {
        if let Some(hit) = self.selected() {
            let data = hit.path.to_string_lossy().into_owned().into_bytes();
            spawn_command(Command::new("wl-copy"), Some(data), self.wake.clone());
            self.notice("Copied the path");
        }
    }

    /// Copies an image as image data, and any other file as a file link that file managers
    /// and chat apps paste as the file itself. Disk reads run off the UI thread.
    fn copy_file(&mut self) {
        let Some(hit) = self.selected() else {
            return;
        };
        let path = hit.path.clone();
        let kind = hit.kind;
        let wake = self.wake.clone();
        std::thread::spawn(move || {
            let ext = path
                .extension()
                .map(|e| e.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            let mime = match ext.as_str() {
                "png" => Some("image/png"),
                "jpg" | "jpeg" => Some("image/jpeg"),
                "webp" => Some("image/webp"),
                "gif" => Some("image/gif"),
                _ => None,
            };
            let small = std::fs::metadata(&path).is_ok_and(|m| m.len() <= MAX_COPY_BYTES);
            let image = mime
                .filter(|_| kind == Kind::Image && small)
                .and_then(|m| Some((m, std::fs::read(&path).ok()?)));
            let (mime, data, msg) = match image {
                Some((m, bytes)) => (m, bytes, "Copied the image"),
                None => (
                    "text/uri-list",
                    format!("{}\r\n", thumbs::uri(&path)).into_bytes(),
                    "Copied the file",
                ),
            };
            let mut cmd = Command::new("wl-copy");
            cmd.args(["--type", mime]);
            cmd.env_remove("LD_LIBRARY_PATH");
            cmd.stdout(Stdio::null())
                .stderr(Stdio::null())
                .stdin(Stdio::piped());
            match cmd.spawn() {
                Ok(mut child) => {
                    if let Some(mut pipe) = child.stdin.take() {
                        let _ = pipe.write_all(&data);
                    }
                    wake.send(Msg::Notice(msg.to_string()));
                    let _ = child.wait();
                }
                Err(e) => wake.send(Msg::Error(format!("wl-copy: {e}"))),
            }
        });
    }

    fn paste(&self) {
        let wake = self.wake.clone();
        std::thread::spawn(move || {
            let out = |args: &[&str]| {
                Command::new("wl-paste")
                    .args(args)
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
            };
            let types =
                out(&["--list-types"]).map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
            let image_type = types
                .as_deref()
                .and_then(|t| t.lines().find(|l| l.starts_with("image/")));
            if let Some(ty) = image_type {
                let decoded =
                    out(&["--type", ty]).and_then(|o| image::load_from_memory(&o.stdout).ok());
                if let Some(img) = decoded {
                    return wake.send(Msg::PastedImage(img.into_rgb8()));
                }
            }
            match out(&["--no-newline"]) {
                Some(o) => wake.send(Msg::PastedText(
                    String::from_utf8_lossy(&o.stdout).into_owned(),
                )),
                None => wake.send(Msg::Error("wl-paste: clipboard is empty".into())),
            }
        });
    }

    fn start_recording(&mut self) {
        if self.rec.is_some() {
            return;
        }
        match Recorder::start() {
            Ok(r) => self.rec = Some(r),
            Err(e) => self.fail(format!("microphone: {e:#}")),
        }
        self.redraw();
    }

    fn stop_recording(&mut self) {
        if let Some(r) = self.rec.take() {
            let audio = r.finish();
            // Under 0.2 s is a stray key press.
            if audio.len() >= 3200 {
                self.st.audio = Some(Arc::new(audio));
                self.search();
            }
            self.redraw();
        }
    }

    fn on_event(&mut self, el: &dyn ActiveEventLoop, e: UiEvent) {
        match e {
            UiEvent::Toggle => {
                if self.open.is_some() {
                    self.close(false);
                } else {
                    self.open_window(el);
                    if self.open.is_some() && self.has_query() {
                        self.search();
                    }
                }
            }
            UiEvent::Results { id, hits, done } => {
                if id != self.st.search_id {
                    return;
                }
                // A half-typed word often matches no name or keyword. Keep the old list until
                // the meaning pass answers, so the list does not blink empty on each key.
                if !done && hits.is_empty() && !self.st.hits.is_empty() {
                    self.st.pending = true;
                    self.redraw();
                    return;
                }
                // After the user moved, the selected file stays at the same place on screen
                // while the list reorders around it. Before that, the top result is selected.
                let keep = self
                    .selected()
                    .filter(|_| self.moved)
                    .map(|h| (h.path.clone(), self.st.sel as f32 * ROW_H - self.st.scroll));
                self.st.hits = hits;
                self.st.pending = !done;
                let at = keep.and_then(|(p, offset)| {
                    let i = self.st.hits.iter().position(|h| h.path == p)?;
                    Some((i, offset))
                });
                match at {
                    Some((i, offset)) => {
                        self.st.sel = i;
                        self.set_scroll(i as f32 * ROW_H - offset, false);
                        self.set_scroll(draw::scroll_to(i, self.st.scroll), false);
                    }
                    None => {
                        self.st.sel = 0;
                        self.moved = false;
                        self.set_scroll(0.0, false);
                    }
                }
                self.refresh_preview();
            }
            UiEvent::Status(s) => {
                if self.st.status != s {
                    self.st.status = s;
                    self.redraw();
                }
            }
            UiEvent::ImageChip(img) => {
                self.open_window(el);
                if self.open.is_some() {
                    self.set_chip(img);
                }
            }
            UiEvent::Error(msg) => self.fail(msg),
        }
    }

    fn on_msg(&mut self, m: Msg) {
        match m {
            Msg::Preview(l) => {
                let Some(pv) = self.st.preview.as_mut().filter(|p| p.path == l.path) else {
                    return;
                };
                if let (Some(img), Some(g)) = (&l.image, &self.gfx) {
                    pv.dims = img.dimensions();
                    pv.tex = Some(g.upload(img));
                }
                if l.text.is_some() {
                    pv.text = l.text;
                    pv.text_height = None;
                }
                if let Some(meta) = l.meta {
                    pv.meta = meta;
                }
                self.redraw();
            }
            Msg::Thumb(path, img) => {
                if let (Some(img), Some(g)) = (img, &self.gfx) {
                    self.thumb_tick += 1;
                    let thumb = Thumb {
                        tex: g.upload(&img),
                        dims: img.dimensions(),
                        last_used: self.thumb_tick,
                    };
                    self.st.thumbs.insert(path, thumb);
                    self.evict_old_thumbs();
                    self.redraw();
                }
            }
            Msg::PastedImage(img) => {
                if self.open.is_some() {
                    self.set_chip(img);
                }
            }
            Msg::PastedText(t) => {
                if self.open.is_some() && self.st.query.insert(&t) {
                    self.search();
                }
            }
            Msg::Notice(msg) => self.notice(&msg),
            Msg::Error(e) => self.fail(e),
        }
    }

    /// Runs a query edit: a changed text searches again, a caret move only redraws.
    fn edit(&mut self, changed: bool) {
        if changed {
            self.search();
        } else {
            self.redraw();
        }
    }

    fn set_zoom(&mut self, el: &dyn ActiveEventLoop, zoom: f32) {
        let zoom = ((zoom * 10.0).round() / 10.0).clamp(ZOOM_RANGE.0, ZOOM_RANGE.1);
        if zoom == self.zoom {
            return;
        }
        self.zoom = zoom;
        // A layer surface gets its size when it is created, so the overlay opens again.
        self.close(true);
        self.open_window(el);
        self.notice(&format!("Zoom {:.0}%", zoom * 100.0));
    }

    fn copy_text(&mut self, text: String, msg: &str) {
        spawn_command(
            Command::new("wl-copy"),
            Some(text.into_bytes()),
            self.wake.clone(),
        );
        self.notice(msg);
    }

    fn key(&mut self, el: &dyn ActiveEventLoop, ev: KeyEvent) {
        if ev.state == ElementState::Released {
            if ev.physical_key == PhysicalKey::Code(KeyCode::Space) {
                self.stop_recording();
            }
            return;
        }
        let ctrl = self.mods.control_key();
        let shift = self.mods.shift_key();
        if ctrl && ev.physical_key == PhysicalKey::Code(KeyCode::Space) {
            if !ev.repeat {
                self.start_recording();
            }
            return;
        }
        // A held key repeats editing and movement, never an action that opens or closes something.
        let action = matches!(
            ev.logical_key,
            Key::Named(NamedKey::Escape | NamedKey::Enter | NamedKey::Tab)
        ) || (ctrl && matches!(ev.logical_key, Key::Character(_)));
        if ev.repeat && action {
            return;
        }
        // Physical keys, so these work on layouts that need Shift for digits or symbols.
        if ctrl {
            let PhysicalKey::Code(code) = ev.physical_key else {
                return;
            };
            let digits = [
                KeyCode::Digit1,
                KeyCode::Digit2,
                KeyCode::Digit3,
                KeyCode::Digit4,
                KeyCode::Digit5,
            ];
            if let Some(i) = digits.iter().position(|&d| code == d) {
                return self.set_filter(Filter::ALL[i]);
            }
            match code {
                KeyCode::Equal | KeyCode::NumpadAdd => return self.set_zoom(el, self.zoom + 0.1),
                KeyCode::Minus | KeyCode::NumpadSubtract => {
                    return self.set_zoom(el, self.zoom - 0.1)
                }
                KeyCode::Digit0 | KeyCode::Numpad0 => return self.set_zoom(el, DEFAULT_ZOOM),
                _ => {}
            }
        }
        let page = draw::page_rows() as isize;
        let q = &mut self.st.query;
        match &ev.logical_key {
            Key::Named(NamedKey::Escape) => self.close(false),
            Key::Named(NamedKey::Enter) if ctrl => self.reveal_file(),
            Key::Named(NamedKey::Enter) => self.open_file(),
            Key::Named(NamedKey::ArrowUp) => self.step(-1),
            Key::Named(NamedKey::ArrowDown) => self.step(1),
            Key::Named(NamedKey::PageUp) => self.step(-page),
            Key::Named(NamedKey::PageDown) => self.step(page),
            Key::Named(NamedKey::Home) if ctrl => self.select(0),
            Key::Named(NamedKey::End) if ctrl => self.select(self.st.hits.len().saturating_sub(1)),
            Key::Named(NamedKey::ArrowLeft) => {
                q.left(shift, ctrl);
                self.redraw();
            }
            Key::Named(NamedKey::ArrowRight) => {
                q.right(shift, ctrl);
                self.redraw();
            }
            Key::Named(NamedKey::Home) => {
                q.home(shift);
                self.redraw();
            }
            Key::Named(NamedKey::End) => {
                q.end(shift);
                self.redraw();
            }
            Key::Named(NamedKey::Delete) => {
                let changed = q.delete(ctrl);
                self.edit(changed);
            }
            Key::Named(NamedKey::Tab) => self.cycle_filter(if shift { -1 } else { 1 }),
            Key::Named(NamedKey::Backspace) => {
                if !q.is_empty() {
                    let changed = q.backspace(ctrl);
                    self.edit(changed);
                } else if self.st.chip.take().is_some() {
                    self.st.chip_tex = None;
                    self.search();
                } else if self.st.audio.take().is_some() {
                    self.search();
                }
            }
            Key::Character(c) if ctrl => match c.to_lowercase().as_str() {
                "a" => {
                    q.select_all();
                    self.redraw();
                }
                "j" => self.step(1),
                "k" => self.step(-1),
                "u" => {
                    let changed = q.clear();
                    self.edit(changed);
                }
                "w" => {
                    let changed = q.backspace(true);
                    self.edit(changed);
                }
                "z" if shift => {
                    let changed = q.redo();
                    self.edit(changed);
                }
                "z" => {
                    let changed = q.undo();
                    self.edit(changed);
                }
                "y" => {
                    let changed = q.redo();
                    self.edit(changed);
                }
                "x" => {
                    if let Some(text) = q.take_selection() {
                        self.copy_text(text, "Cut the text");
                        self.search();
                    }
                }
                // With text selected in the query, Ctrl+C copies that text, as in any field.
                "c" if !shift && q.selected().is_some() => {
                    let text = q.selected().unwrap_or_default().to_string();
                    self.copy_text(text, "Copied the text");
                }
                "c" if shift => self.copy_file(),
                "c" => self.copy_path(),
                "v" => self.paste(),
                "s" => {
                    self.close(true);
                    let _ = self.requests.send(UiRequest::CaptureRegion);
                }
                _ => {}
            },
            _ if ctrl || self.mods.alt_key() => {}
            _ => {
                if let Some(text) = &ev.text {
                    let changed = q.insert(text);
                    self.edit(changed);
                }
            }
        }
    }

    /// The caret position in the query nearest to window x coordinate `x`.
    fn field_index(&mut self, x: f32) -> usize {
        let s = self.scale();
        let target = draw::panel_x(x) - self.layout.field_x;
        let Some(g) = self.gfx.as_mut() else {
            return self.st.query.caret;
        };
        let q = &self.st.query;
        let bounds: Vec<usize> = q.boundaries().collect();
        let mut w = |i: usize| draw::query_width(g, s, &q.text[..bounds[i]]);
        // Prefix widths grow with the prefix, so a binary search measures O(log n) prefixes:
        // `lo` ends at the first boundary at or right of the pointer.
        let (mut lo, mut hi) = (0, bounds.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if w(mid) < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        match lo {
            0 => bounds[0],
            n if n == bounds.len() => bounds[n - 1],
            n if target - w(n - 1) < w(n) - target => bounds[n - 1],
            n => bounds[n],
        }
    }

    /// Moves the scrollbar thumb so the pointer at window `y` holds it at the grab point.
    fn drag_to(&mut self, y: f32, grab: f32) {
        let n = self.st.hits.len();
        let top = draw::panel_y(y) - grab;
        self.set_scroll(draw::scroll_for_thumb(top, n), false);
        self.keep_selection_visible();
    }

    fn set_scrollbar_hot(&mut self, hot: bool) {
        if hot != self.st.scrollbar_hot {
            self.st.scrollbar_hot = hot;
            self.redraw();
        }
    }

    fn press(&mut self, b: draw::Button) {
        use draw::Button as B;
        match b {
            B::Open => self.open_file(),
            B::Reveal => self.reveal_file(),
            B::CopyPath => self.copy_path(),
            B::CopyFile => self.copy_file(),
            B::Clear => {
                if self.st.query.clear() {
                    self.search();
                }
            }
            B::RemoveImage => {
                self.st.chip = None;
                self.st.chip_tex = None;
                self.search();
            }
            B::RemoveVoice => {
                self.st.audio = None;
                self.search();
            }
            B::Filter(i) => self.set_filter(Filter::ALL[i]),
            B::Example(i) => {
                self.st.query.clear();
                self.st.query.insert(draw::EXAMPLES[i]);
                self.search();
            }
        }
    }

    fn click(&mut self, x: f32, y: f32) {
        if let Some(b) = self.layout.button_at(x, y) {
            return self.press(b);
        }
        if draw::over_field(x, y) {
            let i = self.field_index(x);
            let double = self
                .last_field_click
                .is_some_and(|t| t.elapsed() < DOUBLE_CLICK);
            if double {
                self.st.query.select_word(i);
                self.last_field_click = None;
            } else {
                self.st.query.click(i, self.mods.shift_key());
                self.field_drag = true;
                self.last_field_click = Some(Instant::now());
            }
            self.redraw();
            return;
        }
        // A press on the thumb drags it. A press on the track jumps the thumb's middle there.
        if draw::over_scrollbar(x, y) {
            if let Some([_, _, at, thumb]) = draw::scrollbar(self.st.scroll, self.st.hits.len()) {
                let py = draw::panel_y(y);
                let grab = if (at..=at + thumb).contains(&py) {
                    py - at
                } else {
                    thumb / 2.0
                };
                self.drag = Some(grab);
                self.set_scrollbar_hot(true);
                self.drag_to(y, grab);
                return;
            }
        }
        // One click opens: pointing already selected the row and showed its preview.
        if let Some(i) = draw::row_at(x, y, self.st.scroll, self.st.hits.len()) {
            self.select(i);
            self.open_file();
        }
    }

    /// A right click on a row shows the file in its folder.
    fn right_click(&mut self, x: f32, y: f32) {
        if let Some(i) = draw::row_at(x, y, self.st.scroll, self.st.hits.len()) {
            self.select(i);
            self.reveal_file();
        }
    }

    /// The hovered button and the pointer shape for a point in window coordinates.
    fn hover(&mut self, x: f32, y: f32) {
        let button = self.layout.button_at(x, y);
        if button != self.st.hover {
            self.st.hover = button;
            self.redraw();
        }
        let n = self.st.hits.len();
        let icon = if self.drag.is_some() {
            CursorIcon::Grabbing
        } else if button.is_some() || draw::row_at(x, y, self.st.scroll, n).is_some() {
            CursorIcon::Pointer
        } else if draw::over_field(x, y) || self.field_drag {
            CursorIcon::Text
        } else {
            CursorIcon::Default
        };
        if icon != self.cursor {
            self.cursor = icon;
            if let Some(t) = &self.open {
                t.window.set_cursor(Cursor::Icon(icon));
            }
        }
    }

    /// Moves `st.scroll` one frame toward the target. Returns true while it still moves.
    fn ease_scroll(&mut self) -> bool {
        let now = Instant::now();
        let dt = self
            .last_frame
            .map_or(1.0 / 60.0, |t| now.duration_since(t).as_secs_f32())
            .min(0.1);
        let d = self.scroll_target - self.st.scroll;
        if d.abs() < 0.5 {
            self.st.scroll = self.scroll_target;
            self.last_frame = None;
            return false;
        }
        self.st.scroll += d * (1.0 - (-dt / SCROLL_EASE).exp());
        self.last_frame = Some(now);
        true
    }

    fn draw(&mut self) {
        let moving = self.ease_scroll();
        self.request_thumbs();
        let (Some(gfx), Some(target)) = (self.gfx.as_mut(), self.open.as_mut()) else {
            return;
        };
        let width = target.window.surface_size().width;
        if width == 0 {
            return;
        }
        let level = self.rec.as_ref().map(Recorder::level);
        let (scene, layout) = draw::build(gfx, &self.st, level, width);
        self.layout = layout;
        match gfx.render(target, &scene) {
            Ok(true) => {
                if let Some(t) = self.opened_at.take() {
                    tracing::debug!("first frame {:?} after open", t.elapsed());
                }
                // The compositor paces the next frame, so the animation runs at its rate.
                if moving {
                    target.window.request_redraw();
                }
            }
            Ok(false) => target.window.request_redraw(),
            Err(e) => tracing::warn!("render: {e:#}"),
        }
    }

    fn scale(&self) -> f32 {
        self.open
            .as_ref()
            .map_or(1.0, |t| t.window.surface_size().width as f32 / WIN_W)
    }
}

impl ApplicationHandler for App {
    fn can_create_surfaces(&mut self, _el: &dyn ActiveEventLoop) {
        // Defer wgpu + FontSystem initialization until the first toggle so the idle daemon
        // holds zero GPU memory and zero font cache RAM before the overlay is used.
    }

    fn proxy_wake_up(&mut self, el: &dyn ActiveEventLoop) {
        while let Ok(e) = self.events.try_recv() {
            self.on_event(el, e);
        }
        while let Ok(m) = self.msgs.try_recv() {
            self.on_msg(m);
        }
    }

    fn about_to_wait(&mut self, el: &dyn ActiveEventLoop) {
        if self.rec.as_ref().is_some_and(Recorder::full) {
            self.stop_recording();
        }
        let now = Instant::now();
        if self
            .st
            .error
            .as_ref()
            .is_some_and(|(_, at)| now.duration_since(*at) >= Duration::from_secs(ERROR_SECS))
        {
            self.st.error = None;
            self.redraw();
        }
        if self
            .st
            .notice
            .as_ref()
            .is_some_and(|(_, at)| now.duration_since(*at) >= Duration::from_secs(NOTICE_SECS))
        {
            self.st.notice = None;
            self.redraw();
        }
        if self.open.is_some() && self.rec.is_some() {
            self.redraw();
            el.set_control_flow(ControlFlow::wait_duration(Duration::from_millis(50)));
        } else if self.open.is_some() {
            let mut next_expiry: Option<Instant> = None;
            if let Some((_, at)) = &self.st.error {
                next_expiry = Some(*at + Duration::from_secs(ERROR_SECS));
            }
            if let Some((_, at)) = &self.st.notice {
                let t = *at + Duration::from_secs(NOTICE_SECS);
                next_expiry = Some(next_expiry.map_or(t, |cur| cur.min(t)));
            }
            match next_expiry {
                Some(t) => el.set_control_flow(ControlFlow::WaitUntil(t)),
                None => el.set_control_flow(ControlFlow::Wait),
            }
        } else if self.gfx.is_some() {
            if let Some(at) = self.closed_at {
                if now.duration_since(at) >= GFX_IDLE_UNLOAD {
                    // Drop GPU textures before the wgpu device and free font/atlas memory.
                    self.st.thumbs.clear();
                    self.st.thumbs.shrink_to_fit();
                    self.thumbs_asked.clear();
                    self.thumbs_asked.shrink_to_fit();
                    self.gfx = None;
                    self.closed_at = None;
                    trim_heap();
                    tracing::debug!("overlay GPU state unloaded");
                    el.set_control_flow(ControlFlow::Wait);
                } else {
                    el.set_control_flow(ControlFlow::WaitUntil(at + GFX_IDLE_UNLOAD));
                }
            } else {
                el.set_control_flow(ControlFlow::Wait);
            }
        } else {
            el.set_control_flow(ControlFlow::Wait);
        }
    }

    fn window_event(&mut self, el: &dyn ActiveEventLoop, id: WindowId, event: WindowEvent) {
        // winit's key-repeat timer stops only on a release or a focus change. The compositor
        // sends neither for a destroyed surface, so a held Enter keeps repeating to the closed window.
        if self.open.as_ref().map(|t| t.window.id()) != Some(id) {
            return;
        }
        match event {
            WindowEvent::CloseRequested => self.close(false),
            WindowEvent::RedrawRequested => self.draw(),
            WindowEvent::SurfaceResized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.redraw()
            }
            WindowEvent::ModifiersChanged(m) => {
                self.mods = m.state();
                if !self.mods.control_key() {
                    self.stop_recording();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => self.key(el, event),
            WindowEvent::PointerButton {
                state: ElementState::Pressed,
                position,
                button,
                ..
            } if button.clone().mouse_button() == Some(MouseButton::Left) => {
                let s = self.scale();
                self.click(position.x as f32 / s, position.y as f32 / s);
            }
            WindowEvent::PointerButton {
                state: ElementState::Pressed,
                position,
                button,
                ..
            } if button.clone().mouse_button() == Some(MouseButton::Right) => {
                let s = self.scale();
                self.right_click(position.x as f32 / s, position.y as f32 / s);
            }
            WindowEvent::PointerButton {
                state: ElementState::Released,
                button,
                ..
            } if button.clone().mouse_button() == Some(MouseButton::Left) => {
                self.field_drag = false;
                if self.drag.take().is_some() {
                    let hot = self
                        .pointer
                        .is_some_and(|(x, y)| draw::over_scrollbar(x, y));
                    self.set_scrollbar_hot(hot);
                }
            }
            WindowEvent::PointerMoved { position, .. } => {
                let s = self.scale();
                let (x, y) = (position.x as f32 / s, position.y as f32 / s);
                self.pointer = Some((x, y));
                self.hover(x, y);
                if let Some(grab) = self.drag {
                    self.drag_to(y, grab);
                    return;
                }
                if self.field_drag {
                    let i = self.field_index(x);
                    self.st.query.click(i, true);
                    self.redraw();
                    return;
                }
                let has_bar = draw::scrollbar(self.st.scroll, self.st.hits.len()).is_some();
                self.set_scrollbar_hot(has_bar && draw::over_scrollbar(x, y));
                // Pointing at a row selects it. Only real motion counts: a list that scrolls
                // under a resting pointer keeps the selection.
                if let Some(i) = draw::row_at(x, y, self.st.scroll, self.st.hits.len()) {
                    if i != self.st.sel {
                        self.st.sel = i;
                        self.moved = true;
                        self.refresh_preview();
                    }
                }
            }
            // Entering sets the pointer but selects no row: the overlay can open under a
            // resting pointer, and the top result must stay selected then.
            WindowEvent::PointerEntered { position, .. } => {
                let s = self.scale();
                let (x, y) = (position.x as f32 / s, position.y as f32 / s);
                self.pointer = Some((x, y));
                self.hover(x, y);
            }
            WindowEvent::PointerLeft { .. } => {
                self.pointer = None;
                if self.st.hover.take().is_some() {
                    self.redraw();
                }
                if self.drag.is_none() {
                    self.set_scrollbar_hot(false);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (dy, animate) = match delta {
                    MouseScrollDelta::LineDelta(_, y) => (y * WHEEL_ROWS * ROW_H, true),
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32 / self.scale(), false),
                    _ => return,
                };
                let over_preview = self.pointer.is_some_and(|(x, y)| draw::over_preview(x, y));
                if !(over_preview && self.scroll_preview(dy)) {
                    self.set_scroll(self.scroll_target - dy, animate);
                    self.keep_selection_visible();
                }
            }
            _ => {}
        }
    }
}
