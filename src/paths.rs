//! The path tier: every path under the root in RAM, fuzzy-matched with nucleo.

use crate::config::{home, trim_heap};
use crate::tiers::path_walker;
use ignore::WalkState;
use nucleo::pattern::{CaseMatching, Normalization};
use nucleo::{Config, Injector, Nucleo, Utf32String};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_AGE: Duration = Duration::from_secs(60);
/// Paths a walker thread buffers before it hands them over.
const BATCH: usize = 4096;
/// Bounded worker count avoids spawning 32+ threads and glibc arenas while keeping fuzzy match fast.
fn worker_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(4, 12))
        .unwrap_or(4)
}
/// Parallel directory walker threads; 4 saturates NVMe/dcache without excess arena churn.
const WALK_THREADS: usize = 4;
/// The longest a search waits for nucleo, so a streaming walk cannot stall it.
const MAX_WAIT: Duration = Duration::from_secs(2);

/// For valid UTF-8 paths (the vast majority), nucleo's own column holds the relative path string
/// so `data` needs no duplicate heap allocation. Only non-UTF-8 paths keep the raw `OsStr`.
type StoredPath = Option<Box<OsStr>>;

struct Live {
    nucleo: Nucleo<StoredPath>,
    injector: Injector<StoredPath>,
    /// The last pattern, so a query that only grew can reuse the previous matches.
    last: String,
}

pub struct PathList {
    live: Mutex<Live>,
    /// When the last walk finished; `None` until the first one does.
    walked: Mutex<Option<Instant>>,
    walking: AtomicBool,
    home: PathBuf,
}

fn new_live() -> Live {
    let nucleo = Nucleo::new(
        Config::DEFAULT.match_paths(),
        Arc::new(|| {}),
        Some(worker_threads()),
        1,
    );
    let injector = nucleo.injector();
    Live {
        nucleo,
        injector,
        last: String::new(),
    }
}

/// Matching uses the path relative to `$HOME`, so the home prefix does not score.
fn push(injector: &Injector<StoredPath>, home: &Path, path: &Path) {
    let rel = path.strip_prefix(home).unwrap_or(path);
    match rel.to_str() {
        Some(s) => {
            injector.push(None, |_, cols| {
                cols[0] = Utf32String::from(s);
            });
        }
        None => {
            let raw: Box<OsStr> = rel.as_os_str().into();
            injector.push(Some(raw), |p, cols| {
                let s = p.as_deref().unwrap_or_default().to_string_lossy();
                cols[0] = Utf32String::from(s.as_ref());
            });
        }
    }
}

/// A walker thread's buffer; it flushes on drop, when the thread ends.
struct Batch<F: Fn(&mut Vec<PathBuf>)> {
    paths: Vec<PathBuf>,
    flush: F,
}

impl<F: Fn(&mut Vec<PathBuf>)> Batch<F> {
    fn add(&mut self, p: PathBuf) {
        self.paths.push(p);
        if self.paths.len() >= BATCH {
            (self.flush)(&mut self.paths);
        }
    }
}

impl<F: Fn(&mut Vec<PathBuf>)> Drop for Batch<F> {
    fn drop(&mut self) {
        (self.flush)(&mut self.paths);
    }
}

/// Walks `root` in parallel and hands the file paths to `flush` in batches.
fn walk(root: &Path, flush: impl Fn(&mut Vec<PathBuf>) + Send + Sync + Clone) {
    let mut b = path_walker(root);
    b.threads(WALK_THREADS);
    b.build_parallel().run(|| {
        let mut batch = Batch {
            paths: Vec::with_capacity(BATCH),
            flush: flush.clone(),
        };
        Box::new(move |entry| {
            if let Ok(e) = entry {
                if e.file_type().is_some_and(|t| !t.is_dir()) {
                    batch.add(e.into_path());
                }
            }
            WalkState::Continue
        })
    });
}

impl PathList {
    pub fn new() -> Arc<PathList> {
        Arc::new(PathList {
            live: Mutex::new(new_live()),
            walked: Mutex::new(None),
            walking: AtomicBool::new(false),
            home: home(),
        })
    }

    /// Walks `root` with `tiers::path_walker` in a background thread, if the list is empty
    /// or older than 60 s. The old list stays searchable, and new paths stream in.
    pub fn refresh(self: &Arc<Self>, root: &Path) {
        let stale = self
            .walked
            .lock()
            .unwrap()
            .is_none_or(|t| t.elapsed() > MAX_AGE);
        if !stale || self.walking.swap(true, Ordering::AcqRel) {
            return;
        }
        let (this, root) = (self.clone(), root.to_path_buf());
        std::thread::Builder::new()
            .name("path-walk".into())
            .spawn(move || {
                this.walk_into_list(&root);
                *this.walked.lock().unwrap() = Some(Instant::now());
                this.walking.store(false, Ordering::Release);
            })
            .expect("spawn path-walk");
    }

    fn walk_into_list(&self, root: &Path) {
        let home = self.home.clone();
        if self.walked.lock().unwrap().is_none() {
            // The first walk streams into the live list.
            let injector = self.live.lock().unwrap().injector.clone();
            walk(root, move |b| {
                for p in b.drain(..) {
                    push(&injector, &home, &p);
                }
            });
        } else {
            // Stream directly into the replacement Nucleo without buffering all paths in a Vec.
            let fresh = new_live();
            let injector = fresh.injector.clone();
            walk(root, move |b| {
                for p in b.drain(..) {
                    push(&injector, &home, &p);
                }
            });
            let old = std::mem::replace(&mut *self.live.lock().unwrap(), fresh);
            drop(old);
            trim_heap();
        }
    }

    /// Replaces the list at once, for the CLI query over a database.
    pub fn set(&self, paths: Vec<PathBuf>) {
        let fresh = new_live();
        for p in &paths {
            push(&fresh.injector, &self.home, p);
        }
        let old = std::mem::replace(&mut *self.live.lock().unwrap(), fresh);
        drop(old);
    }

    /// Best matches first, like fzf with `--scheme path`. Empty query: empty result.
    pub fn search(&self, query: &str, limit: usize) -> Vec<PathBuf> {
        if query.trim().is_empty() || limit == 0 {
            return Vec::new();
        }
        let mut live = self.live.lock().unwrap();
        let append = !live.last.is_empty()
            && query.starts_with(live.last.as_str())
            && !live.last.ends_with('\\');
        live.nucleo
            .pattern
            .reparse(0, query, CaseMatching::Smart, Normalization::Smart, append);
        live.last.clear();
        live.last.push_str(query);
        let start = Instant::now();
        while live.nucleo.tick(10).running && start.elapsed() < MAX_WAIT {}
        let snap = live.nucleo.snapshot();
        let n = (snap.matched_item_count() as usize).min(limit) as u32;
        snap.matched_items(..n)
            .map(|i| match i.data {
                Some(raw) => self.home.join(raw.as_ref()),
                None => self.home.join(i.matcher_columns[0].to_string()),
            })
            .collect()
    }
}
