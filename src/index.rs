//! The indexer: reconcile, inotify watch, live and backlog queues, gate, store writes.

use crate::config::trim_heap;
use crate::embed::MODEL_ID;
use crate::extract::{self, Piece};
use crate::load;
use crate::store::{NewChunk, Store};
use crate::tiers;
use crate::types::Kind;
use crate::vectors::VectorIndex;
use crate::worker::{EmbedService, Priority};
use anyhow::{bail, Result};
use ignore::WalkState;
use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::fs::Metadata;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, UNIX_EPOCH};

const DEBOUNCE: Duration = Duration::from_secs(2);
const MODEL_RETRY: Duration = Duration::from_secs(30);
const POLL: Duration = Duration::from_millis(250);
/// Live files embedded per loop pass, so events and the gate are checked in between.
const LIVE_PER_PASS: usize = 4;
/// More due files than this at once is a bulk copy or checkout: it goes to the gated backlog.
const LIVE_BURST: usize = 64;
/// Text inputs per embedder job, so a query can run between the jobs of a big file or batch.
const TEXTS_PER_JOB: usize = 16;
/// Max text/code/data backlog files grouped into one embedding + SQLite transaction.
const TEXT_BATCH_FILES: usize = 8;
/// Parallel walker threads for startup reconcile.
const WALK_THREADS: usize = 4;

#[derive(Default)]
pub struct Progress {
    /// Content-tier files with an up-to-date row.
    pub indexed: AtomicUsize,
    /// Content-tier files in total.
    pub total: AtomicUsize,
    /// "indexing", "paused (<reason>)", "idle" or "waiting for model".
    pub phase: Mutex<String>,
}

pub struct IndexerHandle {
    pub progress: Arc<Progress>,
}

#[derive(Debug, PartialEq)]
enum Outcome {
    Indexed(usize),
    Unchanged,
    Failed,
    ModelDown,
}

/// Extracted text/code/data file waiting for a shared embedding call and SQLite commit.
struct ExtractedFile {
    path: PathBuf,
    kind: Kind,
    sig: (i64, i64),
    counted: bool,
    pieces: Vec<Piece>,
}

type FileSig = (PathBuf, (i64, i64));

/// Ready-to-commit file chunks for a cross-file text/code/data batch.
struct BuiltFile {
    path: PathBuf,
    kind: Kind,
    sig: (i64, i64),
    counted: bool,
    chunks: Vec<NewChunk>,
}

/// Per-thread walker batch that flushes dirs and files on drop when the thread finishes.
struct WalkBatch {
    dirs: Vec<PathBuf>,
    files: Vec<FileSig>,
    all_dirs: Arc<Mutex<Vec<PathBuf>>>,
    all_files: Arc<Mutex<Vec<FileSig>>>,
}

impl Drop for WalkBatch {
    fn drop(&mut self) {
        if !self.dirs.is_empty() {
            self.all_dirs.lock().unwrap().append(&mut self.dirs);
        }
        if !self.files.is_empty() {
            self.all_files.lock().unwrap().append(&mut self.files);
        }
    }
}

/// The per-file pipeline and the state it keeps: store rows, RAM vectors, backlog.
struct Indexer {
    root: PathBuf,
    store: Store,
    embed: EmbedService,
    vectors: Arc<RwLock<VectorIndex>>,
    progress: Arc<Progress>,
    /// (mtime, size) of every content-tier row, keyed by path relative to `root` to save RAM.
    states: HashMap<Box<Path>, (i64, i64)>,
    backlog: VecDeque<PathBuf>,
    /// The paths still in `backlog`; a popped path that is not here was handled already.
    queued: HashSet<PathBuf>,
    total: usize,
    /// Holds the path being indexed. If it still exists at startup, that file crashed the
    /// previous run, and the indexer skips it until it changes.
    inflight: PathBuf,
}

/// The daemon indexer: startup reconcile, inotify watch, live queue, and the gated backlog.
pub fn spawn(
    root: PathBuf,
    db: PathBuf,
    embed: EmbedService,
    vectors: Arc<RwLock<VectorIndex>>,
) -> Result<IndexerHandle> {
    let progress = Arc::new(Progress::default());
    let (ready_tx, ready_rx) = mpsc::channel();
    let p = progress.clone();
    std::thread::Builder::new()
        .name("indexer".into())
        .spawn(move || {
            let store = match Store::open(&db, MODEL_ID) {
                Ok(s) => {
                    let _ = ready_tx.send(Ok(()));
                    s
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let ix = Indexer::new(root, &db, store, embed, vectors, p);
            if let Err(e) = daemon_loop(ix) {
                tracing::error!("indexer stopped: {e:#}");
            }
        })?;
    ready_rx.recv()??;
    Ok(IndexerHandle { progress })
}

/// One pass over the content tier of `root`, with no gate and no watch. Prints progress to stderr.
pub fn run_once(root: &Path, db: &Path, embed: &EmbedService) -> Result<()> {
    let start = Instant::now();
    let store = Store::open(db, MODEL_ID)?;
    let vectors = Arc::new(RwLock::new(VectorIndex::new()));
    let mut ix = Indexer::new(
        root.to_path_buf(),
        db,
        store,
        embed.clone(),
        vectors,
        Arc::default(),
    );
    ix.reconcile()?;

    let todo = ix.backlog.len();
    eprintln!("{} content files, {todo} to index", ix.total);
    let (mut files, mut chunks, mut errors) = (0, 0, 0);
    let mut last_report = Instant::now();
    while !ix.backlog.is_empty() {
        let (f, c, e, down) = ix.step_backlog()?;
        files += f;
        chunks += c;
        errors += e;
        if down {
            bail!("the model is unavailable: {}", ix.embed.state());
        }
        if last_report.elapsed() >= Duration::from_secs(3) {
            last_report = Instant::now();
            eprintln!("  {} / {todo} files", files + errors);
        }
    }
    let secs = start.elapsed().as_secs_f64();
    eprintln!(
        "indexed {files} files, {chunks} chunks, {errors} errors in {secs:.1} s ({:.1} files/s)",
        files as f64 / secs.max(0.001)
    );
    Ok(())
}

fn is_batchable_text(kind: Kind) -> bool {
    matches!(kind, Kind::Text | Kind::Code | Kind::Data)
}

impl Indexer {
    fn new(
        root: PathBuf,
        db: &Path,
        store: Store,
        embed: EmbedService,
        vectors: Arc<RwLock<VectorIndex>>,
        progress: Arc<Progress>,
    ) -> Self {
        Indexer {
            root,
            store,
            embed,
            vectors,
            progress,
            states: HashMap::new(),
            backlog: VecDeque::new(),
            queued: HashSet::new(),
            total: 0,
            inflight: db.with_extension("inflight"),
        }
    }

    fn state_key<'a>(&self, path: &'a Path) -> &'a Path {
        path.strip_prefix(&self.root).unwrap_or(path)
    }

    fn has_state(&self, path: &Path) -> bool {
        self.states.contains_key(self.state_key(path))
    }

    fn get_state(&self, path: &Path) -> Option<&(i64, i64)> {
        self.states.get(self.state_key(path))
    }

    fn put_state(&mut self, path: &Path, sig: (i64, i64)) {
        let key: Box<Path> = self.state_key(path).into();
        self.states.insert(key, sig);
    }

    fn drop_state(&mut self, path: &Path) {
        self.states.remove(self.state_key(path));
    }

    /// Drops front backlog items that were already handled via the live queue.
    fn prune_backlog_front(&mut self) {
        while self
            .backlog
            .front()
            .is_some_and(|p| !self.queued.contains(p))
        {
            self.backlog.pop_front();
        }
    }

    fn shrink_if_empty(&mut self) {
        if self.backlog.is_empty() && self.backlog.capacity() > 256 {
            self.backlog.shrink_to_fit();
        }
        if self.queued.is_empty() && self.queued.capacity() > 256 {
            self.queued.shrink_to_fit();
            trim_heap();
        }
    }

    /// Compares the content tier with the store. Returns the directories of the tier.
    fn reconcile(&mut self) -> Result<Vec<PathBuf>> {
        if let Ok(bytes) = std::fs::read(&self.inflight) {
            let path = PathBuf::from(OsString::from_vec(bytes));
            tracing::error!(
                "{} crashed the previous run; it stays unindexed until it changes",
                path.display()
            );
            if let Ok(md) = std::fs::symlink_metadata(&path) {
                self.store.set_error(
                    &path,
                    tiers::kind_of(&path),
                    signature(&md).0,
                    signature(&md).1,
                    "crashed the indexer",
                )?;
            }
            std::fs::remove_file(&self.inflight)?;
        }
        // Rows outside this root belong to another `index --root` run; they are not ours to delete.
        let mut old_states: HashMap<Box<Path>, (i64, i64)> = self
            .store
            .file_states()?
            .into_iter()
            .filter(|(p, _)| tiers::in_content_tier(&self.root, p))
            .map(|(p, sig)| {
                let rel: Box<Path> = p.strip_prefix(&self.root).unwrap_or(&p).into();
                (rel, sig)
            })
            .collect();

        // Walk the content tier in parallel, collecting directories and (path, sig) pairs in batches.
        let dirs = Arc::new(Mutex::new(Vec::<PathBuf>::new()));
        let found = Arc::new(Mutex::new(Vec::<(PathBuf, (i64, i64))>::new()));
        let mut walker = tiers::content_walker(&self.root);
        walker.threads(WALK_THREADS);
        walker.build_parallel().run(|| {
            let mut batch = WalkBatch {
                dirs: Vec::with_capacity(1024),
                files: Vec::with_capacity(4096),
                all_dirs: dirs.clone(),
                all_files: found.clone(),
            };
            Box::new(move |entry| {
                if let Ok(e) = entry {
                    if let Some(ft) = e.file_type() {
                        if ft.is_dir() {
                            batch.dirs.push(e.into_path());
                            if batch.dirs.len() >= 1024 {
                                batch.all_dirs.lock().unwrap().append(&mut batch.dirs);
                            }
                        } else if ft.is_file()
                            && tiers::kind_of(e.path()) != Kind::Other
                            && !tiers::skip_content(e.path())
                        {
                            if let Ok(md) = e.metadata() {
                                batch.files.push((e.into_path(), signature(&md)));
                                if batch.files.len() >= 4096 {
                                    batch.all_files.lock().unwrap().append(&mut batch.files);
                                }
                            }
                        }
                    }
                }
                WalkState::Continue
            })
        });
        let dirs = Arc::try_unwrap(dirs).unwrap().into_inner().unwrap();
        let found = Arc::try_unwrap(found).unwrap().into_inner().unwrap();

        // Move surviving entries from `old_states` into `new_states` so no separate `seen` set is needed.
        let mut new_states: HashMap<Box<Path>, (i64, i64)> = HashMap::with_capacity(found.len());
        self.total = found.len();
        for (path, sig) in found {
            let rel = self.state_key(&path);
            match old_states.remove_entry(rel) {
                Some((k, old_sig)) => {
                    if old_sig != sig {
                        self.queued.insert(path.clone());
                        self.backlog.push_back(path);
                    }
                    new_states.insert(k, old_sig);
                }
                None => {
                    self.queued.insert(path.clone());
                    self.backlog.push_back(path);
                }
            }
        }
        self.states = new_states;

        // Media first: photo search is the main use, and text is the bulk of a home.
        self.backlog
            .make_contiguous()
            .sort_by_key(|p| !matches!(tiers::kind_of(p), Kind::Image | Kind::Video | Kind::Audio));

        // Anything left in `old_states` no longer exists in the content tier.
        let gone: Vec<PathBuf> = old_states
            .into_keys()
            .map(|rel| self.root.join(&rel))
            .collect();
        if !gone.is_empty() {
            self.remove_batch(&gone)?;
            self.store.reclaim_pages(4096);
        }
        self.sync_progress();
        trim_heap();
        Ok(dirs)
    }

    fn sync_progress(&self) {
        self.progress.total.store(self.total, Ordering::Relaxed);
        self.progress.indexed.store(
            self.total.saturating_sub(self.queued.len()),
            Ordering::Relaxed,
        );
    }

    /// Drops the rows of every file under the given directories in one transaction + vector pass.
    fn remove_trees(&mut self, dirs: &[PathBuf]) -> Result<()> {
        let rel_dirs: Vec<&Path> = dirs.iter().map(|d| self.state_key(d)).collect();
        let under: Vec<PathBuf> = self
            .states
            .keys()
            .filter(|rel| rel_dirs.iter().any(|d| rel.starts_with(d)))
            .map(|rel| self.root.join(rel))
            .collect();
        if !under.is_empty() {
            self.remove_batch(&under)?;
            self.store.reclaim_pages(4096);
            for p in &under {
                self.queued.remove(p);
                self.total = self.total.saturating_sub(1);
            }
        }
        self.sync_progress();
        Ok(())
    }

    /// Moves a file to the gated backlog.
    fn enqueue(&mut self, path: PathBuf) {
        if self.queued.insert(path.clone()) {
            self.total += !self.has_state(&path) as usize;
            self.backlog.push_back(path);
        }
    }

    fn remove(&mut self, path: &Path) -> Result<()> {
        if let Some(id) = self.store.delete_file(path)? {
            self.vectors.write().unwrap().remove_file(id);
        }
        self.drop_state(path);
        Ok(())
    }

    fn remove_batch(&mut self, paths: &[PathBuf]) -> Result<()> {
        let deleted = self.store.delete_files(paths)?;
        if !deleted.is_empty() {
            let ids: HashSet<i64> = deleted.into_iter().collect();
            self.vectors.write().unwrap().remove_files(&ids);
        }
        for p in paths {
            self.drop_state(p);
        }
        Ok(())
    }

    /// Advances the backlog by either one media/PDF file or a packed batch of text/code/data files.
    /// Returns `(indexed_files, chunks, errors, model_down)`.
    fn step_backlog(&mut self) -> Result<(usize, usize, usize, bool)> {
        self.prune_backlog_front();
        let Some(first) = self.backlog.front() else {
            return Ok((0, 0, 0, false));
        };
        if !is_batchable_text(tiers::kind_of(first)) {
            let path = self.backlog.pop_front().unwrap();
            return match self.process(&path, Priority::Backlog) {
                Ok(Outcome::Indexed(n)) => Ok((1, n, 0, false)),
                Ok(Outcome::Unchanged) => Ok((0, 0, 0, false)),
                Ok(Outcome::Failed) => Ok((0, 0, 1, false)),
                Ok(Outcome::ModelDown) => {
                    self.backlog.push_front(path);
                    Ok((0, 0, 0, true))
                }
                Err(e) => {
                    tracing::warn!("{}: {e:#}", path.display());
                    Ok((0, 0, 1, false))
                }
            };
        }

        // Pack up to TEXT_BATCH_FILES text/code/data files into one embed_texts call and one DB tx.
        let mut extracted: Vec<ExtractedFile> = Vec::new();
        let mut total_prompts = 0usize;
        let mut errors = 0usize;
        while extracted.len() < TEXT_BATCH_FILES {
            self.prune_backlog_front();
            let Some(next) = self.backlog.front() else {
                break;
            };
            let kind = tiers::kind_of(next);
            if !is_batchable_text(kind) {
                break;
            }
            if !extracted.is_empty() && total_prompts >= TEXTS_PER_JOB {
                break;
            }
            let path = self.backlog.pop_front().unwrap();
            let counted = self.has_state(&path) || self.queued.contains(&path);
            let md = match std::fs::symlink_metadata(&path) {
                Ok(md) if md.is_file() => md,
                _ => {
                    let _ = self.remove(&path);
                    self.queued.remove(&path);
                    self.total = self.total.saturating_sub(counted as usize);
                    continue;
                }
            };
            if tiers::skip_content(&path) {
                self.queued.remove(&path);
                continue;
            }
            let sig = signature(&md);
            if self.get_state(&path) == Some(&sig) {
                self.queued.remove(&path);
                continue;
            }
            let _ = std::fs::write(&self.inflight, path.as_os_str().as_bytes());
            let pieces = match extract::extract(&self.root, &path, kind) {
                Ok(p) => p,
                Err(e) => {
                    let _ = std::fs::remove_file(&self.inflight);
                    let _ = self.fail(&path, kind, sig, &format!("{e:#}"));
                    self.queued.remove(&path);
                    errors += 1;
                    continue;
                }
            };
            let _ = std::fs::remove_file(&self.inflight);
            let prompt_count = pieces.iter().filter(|p| p.embed.is_some()).count();
            total_prompts += prompt_count;
            extracted.push(ExtractedFile {
                path,
                kind,
                sig,
                counted,
                pieces,
            });
            if total_prompts >= TEXTS_PER_JOB {
                break;
            }
        }
        if extracted.is_empty() {
            self.sync_progress();
            return Ok((0, 0, errors, false));
        }

        // Flatten all text prompts across the batch into chunks of TEXTS_PER_JOB.
        let mut all_prompts = Vec::with_capacity(total_prompts);
        for f in &extracted {
            for p in &f.pieces {
                if let Some((prompt, _)) = &p.embed {
                    all_prompts.push(prompt.clone());
                }
            }
        }
        let mut all_vecs = Vec::with_capacity(all_prompts.len());
        if !all_prompts.is_empty() {
            let _ = std::fs::write(&self.inflight, extracted[0].path.as_os_str().as_bytes());
            for group in all_prompts.chunks(TEXTS_PER_JOB) {
                match self.embed.embed_texts(Priority::Backlog, group.to_vec()) {
                    Ok(v) => all_vecs.extend(v),
                    Err(e) if model_down(&e) => {
                        let _ = std::fs::remove_file(&self.inflight);
                        for f in extracted.into_iter().rev() {
                            self.backlog.push_front(f.path);
                        }
                        self.sync_progress();
                        return Ok((0, 0, errors, true));
                    }
                    Err(e) => {
                        let _ = std::fs::remove_file(&self.inflight);
                        let msg = format!("{e:#}");
                        for f in extracted {
                            let _ = self.fail(&f.path, f.kind, (0, f.sig.1), &msg);
                            self.queued.remove(&f.path);
                            errors += 1;
                        }
                        self.sync_progress();
                        return Ok((0, 0, errors, false));
                    }
                }
            }
            let _ = std::fs::remove_file(&self.inflight);
        }

        // Assemble chunks and commit the whole batch in one SQLite transaction + one vector lock.
        let mut vec_iter = all_vecs.into_iter();
        let mut built: Vec<BuiltFile> = Vec::with_capacity(extracted.len());
        let mut total_chunks = 0usize;
        for f in extracted {
            let mut chunks = Vec::with_capacity(f.pieces.len());
            for p in f.pieces {
                let vec = p.embed.and_then(|_| vec_iter.next());
                chunks.push(NewChunk { text: p.fts, vec });
            }
            total_chunks += chunks.len();
            built.push(BuiltFile {
                path: f.path,
                kind: f.kind,
                sig: f.sig,
                counted: f.counted,
                chunks,
            });
        }

        let refs: Vec<(&Path, Kind, i64, i64, &[NewChunk])> = built
            .iter()
            .map(|b| {
                (
                    b.path.as_path(),
                    b.kind,
                    b.sig.0,
                    b.sig.1,
                    b.chunks.as_slice(),
                )
            })
            .collect();
        let written = self.store.replace_files(&refs)?;
        {
            let mut vectors = self.vectors.write().unwrap();
            for (b, (file_id, ids)) in built.iter().zip(&written) {
                vectors.remove_file(*file_id);
                for (chunk, &id) in b.chunks.iter().zip(ids) {
                    if let Some(v) = &chunk.vec {
                        vectors.insert(id, *file_id, b.kind, v);
                    }
                }
            }
        }
        let indexed_files = built.len();
        for b in built {
            self.total += !b.counted as usize;
            self.put_state(&b.path, b.sig);
            self.queued.remove(&b.path);
        }
        self.sync_progress();
        Ok((indexed_files, total_chunks, errors, false))
    }

    /// Indexes one file. It skips a file whose (mtime, size) is unchanged, so a chmod or a
    /// touch costs no embedding.
    fn process(&mut self, path: &Path, prio: Priority) -> Result<Outcome> {
        let counted = self.has_state(path) || self.queued.contains(path);
        let outcome = self.process_inner(path, prio, counted);
        let _ = std::fs::remove_file(&self.inflight);
        let outcome = outcome?;
        if outcome != Outcome::ModelDown {
            self.queued.remove(path);
        }
        self.sync_progress();
        Ok(outcome)
    }

    fn process_inner(&mut self, path: &Path, prio: Priority, counted: bool) -> Result<Outcome> {
        let kind = tiers::kind_of(path);
        let md = match std::fs::symlink_metadata(path) {
            Ok(md) if md.is_file() => md,
            _ => {
                self.remove(path)?;
                self.total = self.total.saturating_sub(counted as usize);
                return Ok(Outcome::Unchanged);
            }
        };
        if kind == Kind::Other || tiers::skip_content(path) {
            return Ok(Outcome::Unchanged);
        }
        let sig = signature(&md);
        if self.get_state(path) == Some(&sig) {
            return Ok(Outcome::Unchanged);
        }
        self.total += !counted as usize;
        std::fs::write(&self.inflight, path.as_os_str().as_bytes())?;

        let pieces = match extract::extract(&self.root, path, kind) {
            Ok(p) => p,
            Err(e) => return self.fail(path, kind, sig, &format!("{e:#}")),
        };
        let vecs = match embed_pieces(&self.embed, prio, &pieces) {
            Ok(v) => v,
            Err(e) if model_down(&e) => {
                self.total = self.total.saturating_sub(!counted as usize);
                return Ok(Outcome::ModelDown);
            }
            // An embedding error can be temporary, such as VRAM pressure from a game. A zero
            // mtime makes the next start or the next change of the file retry it.
            Err(e) => return self.fail(path, kind, (0, sig.1), &format!("{e:#}")),
        };
        let chunks: Vec<NewChunk> = pieces
            .into_iter()
            .zip(vecs)
            .map(|(p, vec)| NewChunk { text: p.fts, vec })
            .collect();
        self.write(path, kind, sig, &chunks)?;
        Ok(Outcome::Indexed(chunks.len()))
    }

    fn write(
        &mut self,
        path: &Path,
        kind: Kind,
        (mtime, size): (i64, i64),
        chunks: &[NewChunk],
    ) -> Result<()> {
        let (file_id, ids) = self.store.replace_file(path, kind, mtime, size, chunks)?;
        {
            let mut vectors = self.vectors.write().unwrap();
            vectors.remove_file(file_id);
            for (chunk, id) in chunks.iter().zip(ids) {
                if let Some(v) = &chunk.vec {
                    vectors.insert(id, file_id, kind, v);
                }
            }
        }
        self.put_state(path, (mtime, size));
        Ok(())
    }

    fn fail(&mut self, path: &Path, kind: Kind, sig: (i64, i64), error: &str) -> Result<Outcome> {
        tracing::warn!("{}: {error}", path.display());
        let id = self.store.set_error(path, kind, sig.0, sig.1, error)?;
        self.vectors.write().unwrap().remove_file(id);
        self.put_state(path, sig);
        Ok(Outcome::Failed)
    }
}

fn signature(md: &Metadata) -> (i64, i64) {
    let mtime = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as i64);
    (mtime, md.len() as i64)
}

fn model_down(e: &anyhow::Error) -> bool {
    format!("{e:#}").contains("model unavailable")
}

/// One vector per piece that has an embedding input. Text pieces go in jobs of TEXTS_PER_JOB.
fn embed_pieces(
    embed: &EmbedService,
    prio: Priority,
    pieces: &[Piece],
) -> Result<Vec<Option<Vec<f32>>>> {
    let mut out: Vec<Option<Vec<f32>>> = vec![None; pieces.len()];
    let mut text_idx = Vec::new();
    let mut prompts = Vec::new();
    for (i, p) in pieces.iter().enumerate() {
        match &p.embed {
            Some((prompt, media)) if media.is_empty() => {
                text_idx.push(i);
                prompts.push(prompt.clone());
            }
            Some((prompt, media)) => {
                out[i] = Some(embed.embed(prio, prompt.clone(), media.clone())?)
            }
            None => {}
        }
    }
    for (idx, group) in text_idx
        .chunks(TEXTS_PER_JOB)
        .zip(prompts.chunks(TEXTS_PER_JOB))
    {
        for (&i, v) in idx.iter().zip(embed.embed_texts(prio, group.to_vec())?) {
            out[i] = Some(v);
        }
    }
    Ok(out)
}

/// The non-recursive inotify watches. A recursive watch on $HOME would exhaust the watch limit.
struct Watch {
    watcher: RecommendedWatcher,
    watched: HashSet<PathBuf>,
    warned: bool,
}

impl Watch {
    /// Returns true if `dir` was not watched yet.
    fn add_dir(&mut self, dir: &Path) -> bool {
        if !self.watched.insert(dir.to_path_buf()) {
            return false;
        }
        if let Err(e) = self.watcher.watch(dir, RecursiveMode::NonRecursive) {
            if !self.warned {
                self.warned = true;
                tracing::error!("cannot watch {}: {e}; raise fs.inotify.max_user_watches. New files wait for a restart.", dir.display());
            }
        }
        true
    }

    /// Watches a new directory and the content-tier directories below it. Files already inside
    /// go to `pending`, because they may have arrived before the watch.
    fn add_tree(&mut self, root: &Path, dir: &Path, pending: &mut HashMap<PathBuf, Instant>) {
        if !self.add_dir(dir) {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !tiers::in_content_tier(root, &path) {
                continue;
            }
            match entry.file_type() {
                Ok(t) if t.is_dir() => self.add_tree(root, &path, pending),
                Ok(t)
                    if t.is_file()
                        && tiers::kind_of(&path) != Kind::Other
                        && !tiers::skip_content(&path) =>
                {
                    pending.insert(path, Instant::now() + DEBOUNCE);
                }
                _ => {}
            }
        }
    }

    fn on_event(
        &mut self,
        root: &Path,
        ev: notify::Result<notify::Event>,
        pending: &mut HashMap<PathBuf, Instant>,
        gone: &mut Vec<PathBuf>,
    ) {
        let ev = match ev {
            Ok(ev) => ev,
            Err(e) => {
                tracing::debug!("watch error: {e}");
                return;
            }
        };
        if !matches!(
            ev.kind,
            EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_)
        ) {
            return;
        }
        for path in ev.paths {
            if !tiers::in_content_tier(root, &path) {
                continue;
            }
            match std::fs::symlink_metadata(&path) {
                Ok(m) if m.is_dir() => self.add_tree(root, &path, pending),
                // A watched directory that is gone (deleted or moved away): forget its watches,
                // so that a new directory at the same path is watched again, and drop its rows.
                Err(_) if self.watched.contains(&path) => {
                    self.watched.retain(|d| !d.starts_with(&path));
                    let _ = self.watcher.unwatch(&path);
                    gone.push(path);
                }
                _ => {
                    if tiers::kind_of(&path) != Kind::Other && !tiers::skip_content(&path) {
                        pending.insert(path, Instant::now() + DEBOUNCE);
                    }
                }
            }
        }
    }
}

fn phase(backlog_empty: bool, model_wait: Option<Instant>, busy: Option<&str>) -> String {
    if backlog_empty {
        "idle".into()
    } else if model_wait.is_some_and(|t| t > Instant::now()) {
        "waiting for model".into()
    } else if let Some(reason) = busy {
        format!("paused ({reason})")
    } else {
        "indexing".into()
    }
}

fn daemon_loop(mut ix: Indexer) -> Result<()> {
    let (ev_tx, ev_rx) = mpsc::channel();
    let watcher = notify::recommended_watcher(move |ev| {
        let _ = ev_tx.send(ev);
    })?;
    let mut watch = Watch {
        watcher,
        watched: HashSet::new(),
        warned: false,
    };
    let load = load::watch();

    let dirs = ix.reconcile()?;
    let mut pending: HashMap<PathBuf, Instant> = HashMap::new();
    let root = ix.root.clone();
    for d in &dirs {
        watch.add_dir(d);
    }
    tracing::info!(
        "indexer ready: {} files, {} in the backlog, {} directories watched",
        ix.total,
        ix.backlog.len(),
        watch.watched.len()
    );

    let mut model_wait: Option<Instant> = None;
    let mut gone = Vec::new();
    let mut paused = false;
    loop {
        let mut busy = false;

        while let Ok(ev) = ev_rx.try_recv() {
            watch.on_event(&root, ev, &mut pending, &mut gone);
        }
        if !gone.is_empty() {
            if let Err(e) = ix.remove_trees(&gone) {
                tracing::warn!("removing rows of gone directories: {e:#}");
            }
            gone.clear();
        }

        ix.prune_backlog_front();
        let has_work = !ix.backlog.is_empty() || !pending.is_empty();
        load.set_active(has_work);

        let now = Instant::now();
        let mut due: Vec<PathBuf> = if pending.is_empty() {
            Vec::new()
        } else {
            pending
                .iter()
                .filter(|(_, t)| **t <= now)
                .map(|(p, _)| p.clone())
                .collect()
        };
        if due.len() > LIVE_BURST {
            for p in due.drain(LIVE_PER_PASS..) {
                pending.remove(&p);
                ix.enqueue(p);
            }
        }
        // A closed gate holds live changes too: during a game nothing but queries uses the GPU.
        let gate = load.reason();
        if gate.is_some() && !paused {
            ix.embed.unload();
        }
        paused = gate.is_some();
        let live = if paused { 0 } else { LIVE_PER_PASS };
        for path in due.into_iter().take(live) {
            pending.remove(&path);
            busy = true;
            match ix.process(&path, Priority::Live) {
                Ok(Outcome::ModelDown) => {
                    pending.insert(path, now + MODEL_RETRY);
                }
                Ok(_) => {}
                Err(e) => tracing::warn!("{}: {e:#}", path.display()),
            }
        }

        if model_wait.is_some_and(|t| t <= Instant::now()) {
            model_wait = None;
        }
        ix.prune_backlog_front();
        let ph = phase(
            ix.backlog.is_empty() && pending.is_empty(),
            model_wait,
            gate,
        );
        let run = ph == "indexing";
        *ix.progress.phase.lock().unwrap() = ph;
        if run && !ix.backlog.is_empty() {
            busy = true;
            match ix.step_backlog() {
                Ok((_, _, _, true)) => {
                    model_wait = Some(Instant::now() + MODEL_RETRY);
                }
                Ok(_) => {}
                Err(e) => tracing::warn!("backlog: {e:#}"),
            }
        }

        if !busy {
            ix.shrink_if_empty();
            if let Ok(ev) = ev_rx.recv_timeout(POLL) {
                watch.on_event(&root, ev, &mut pending, &mut gone);
            }
        }
    }
}
