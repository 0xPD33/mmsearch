//! The daemon: wires the embedder, store, indexer, search, IPC and the overlay.

use crate::config;
use crate::embed::{self, Media, MODEL_ID};
use crate::index::{self, Progress};
use crate::ipc::{self, Request};
use crate::paths::PathList;
use crate::search::{MatchItem, Materialize, Searcher};
use crate::store::Store;
use crate::types::{Filter, Status};
use crate::ui::{self, UiEvent, UiHandles, UiRequest, UiSender};
use crate::worker::{EmbedService, Priority};
use crate::{capture, model};
use anyhow::Result;
use serde_json::json;
use std::collections::VecDeque;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

/// All merged results: three lists of `PER_LIST` give at most 600 files. The overlay draws
/// only the visible rows, so a long list costs nothing to draw.
const LIMIT: usize = 600;
/// The typing pause before the semantic matcher runs.
const DEBOUNCE: Duration = Duration::from_millis(150);

struct SemanticJob {
    id: u64,
    text: String,
    image: Option<Arc<image::RgbImage>>,
    audio: Option<Arc<Vec<f32>>>,
    filter: Filter,
    path_hits: Vec<MatchItem>,
    kw_hits: Vec<MatchItem>,
}

pub fn run() -> Result<()> {
    // Bind first: a second daemon stops here, before it walks $HOME or loads a model.
    let listener = ipc::bind()?;
    let root = config::home();
    let db = config::db_path();
    // The index holds extracted document text.
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(config::data_dir())?;
    std::fs::set_permissions(config::data_dir(), std::fs::Permissions::from_mode(0o700))?;

    // The first download takes minutes. Path and keyword search work meanwhile, and the
    // embedder retries its load every minute until the files exist.
    let (model_path, mmproj_path) = model::paths();
    let embed = EmbedService::start(model_path, mmproj_path);
    std::thread::spawn(|| {
        if let Err(e) = model::ensure() {
            tracing::error!("model download failed: {e:#}");
        }
    });

    let vectors = Arc::new(RwLock::new(
        Store::open(&db, MODEL_ID)?.load_vectors_cached(&db, true)?,
    ));
    let paths = PathList::new_cached(config::paths_cache_path());
    paths.refresh(&root);
    let indexer = index::spawn(root.clone(), db.clone(), embed.clone(), vectors.clone())?;
    let searcher = Searcher::new(&db, vectors.clone(), paths.clone())?;
    let semantic_searcher = Arc::new(Searcher::new_light(&db, vectors.clone(), paths.clone())?);
    let cli_searcher = Arc::new(Searcher::new(&db, vectors.clone(), paths.clone())?);
    let latest_search = Arc::new(AtomicU64::new(0));
    let handles = UiHandles {
        db: db.clone(),
        latest_search: latest_search.clone(),
        sql_interrupt: searcher.interrupt_handle(),
    };

    let status = {
        let (progress, embed) = (indexer.progress.clone(), embed.clone());
        Arc::new(move || status(&progress, &embed))
    };
    let (req_tx, req_rx) = mpsc::channel();

    ui::run(req_tx, handles, move |proxy| {
        let ipc_proxy = proxy.clone();
        let ipc_status = status.clone();
        let ipc_searcher = cli_searcher.clone();
        let ipc_vec_searcher = semantic_searcher.clone();
        let ipc_embed = embed.clone();
        let served = ipc::serve(listener, move |req| match req {
            Request::Toggle => {
                let _ = ipc_proxy.send(UiEvent::Toggle);
                json!({ "ok": true })
            }
            Request::Status => serde_json::to_value(ipc_status()).unwrap(),
            Request::Query {
                text,
                image,
                audio,
                limit,
            } => match handle_cli_query(
                &ipc_searcher,
                &ipc_vec_searcher,
                &ipc_embed,
                &text,
                image,
                audio,
                limit,
            ) {
                Ok(hits) => json!({ "hits": hits }),
                Err(e) => json!({ "error": format!("{e:#}") }),
            },
        });
        if let Err(e) = served {
            tracing::error!("IPC: {e:#}");
            let _ = proxy.send(UiEvent::Error(format!("IPC: {e}")));
        }

        // Only wake the UI thread when status fields actually change.
        let status_proxy = proxy.clone();
        std::thread::Builder::new()
            .name("status".into())
            .spawn(move || {
                let mut last: Option<Status> = None;
                loop {
                    let cur = status();
                    if last.as_ref() != Some(&cur) {
                        last = Some(cur.clone());
                        if !status_proxy.send(UiEvent::Status(cur)) {
                            return;
                        }
                    }
                    std::thread::sleep(Duration::from_secs(1));
                }
            })
            .unwrap();

        let sem_slot: Arc<(Mutex<Option<SemanticJob>>, Condvar)> =
            Arc::new((Mutex::new(None), Condvar::new()));
        {
            let sem_slot = sem_slot.clone();
            let sem_proxy = proxy.clone();
            let sem_searcher = semantic_searcher.clone();
            let sem_embed = embed.clone();
            let sem_latest = latest_search.clone();
            std::thread::Builder::new()
                .name("semantic".into())
                .spawn(move || {
                    semantic_loop(sem_slot, sem_proxy, sem_searcher, sem_embed, sem_latest)
                })
                .unwrap();
        }

        std::thread::Builder::new()
            .name("search".into())
            .spawn(move || {
                search_loop(
                    req_rx,
                    proxy,
                    searcher,
                    semantic_searcher,
                    cli_searcher,
                    embed,
                    paths,
                    vectors,
                    root,
                    latest_search,
                    sem_slot,
                )
            })
            .unwrap();
    })
}

fn status(progress: &Progress, embed: &EmbedService) -> Status {
    use std::sync::atomic::Ordering::Relaxed;
    Status {
        indexed: progress.indexed.load(Relaxed),
        total: progress.total.load(Relaxed),
        phase: progress.phase.lock().unwrap().clone(),
        model: embed.state(),
    }
}

fn handle_cli_query(
    searcher: &Searcher,
    vec_searcher: &Searcher,
    embed: &EmbedService,
    text: &str,
    image: Option<PathBuf>,
    audio: Option<PathBuf>,
    limit: usize,
) -> Result<Vec<crate::types::Hit>> {
    let trimmed = text.trim();
    let mut prompt = if trimmed.is_empty() {
        String::new()
    } else {
        embed::query_prompt(trimmed)
    };
    let mut media = Vec::new();
    if let Some(p) = image {
        prompt.push_str(embed::marker());
        media.push(Media::File(p));
    }
    if let Some(p) = audio {
        prompt.push_str(embed::marker());
        media.push(Media::File(p));
    }
    // Run GPU query embedding, path fuzzy match and FTS5 keyword search concurrently.
    let (path_hits, kw_hits, vec_hits) = std::thread::scope(|s| {
        let h_path = s.spawn(|| {
            if trimmed.is_empty() {
                Ok(Vec::new())
            } else {
                searcher.match_paths(trimmed, Filter::All)
            }
        });
        let h_kw = s.spawn(|| {
            if trimmed.is_empty() {
                Ok(None)
            } else {
                searcher.match_keyword(trimmed, Filter::All, false)
            }
        });
        let vec_hits = if prompt.is_empty() {
            Ok(Vec::new())
        } else {
            embed
                .embed(Priority::Query, prompt, media)
                .and_then(|v| vec_searcher.match_vectors(&v, Filter::All))
        };
        let path_hits = h_path.join().unwrap()?;
        let kw_hits = h_kw.join().unwrap()?.unwrap_or_default();
        let vec_hits = vec_hits?;
        anyhow::Ok((path_hits, kw_hits, vec_hits))
    })?;
    searcher.materialize(
        trimmed,
        &path_hits,
        &kw_hits,
        &vec_hits,
        limit,
        Materialize::Full,
    )
}

/// Runs semantic embedding and vector search off `search_loop` so model load/inference never
/// stalls typing or fast path/keyword updates.
fn semantic_loop(
    slot: Arc<(Mutex<Option<SemanticJob>>, Condvar)>,
    proxy: UiSender,
    searcher: Arc<Searcher>,
    embed: EmbedService,
    latest: Arc<AtomicU64>,
) {
    let (m, cv) = &*slot;
    loop {
        let job = {
            let mut g = m.lock().unwrap();
            while g.is_none() {
                g = cv.wait(g).unwrap();
            }
            g.take().unwrap()
        };
        if job.id < latest.load(Ordering::Acquire) {
            continue;
        }
        let mut prompt = if job.text.is_empty() {
            String::new()
        } else {
            embed::query_prompt(&job.text)
        };
        let mut media = Vec::new();
        if let Some(img) = &job.image {
            prompt.push_str(embed::marker());
            media.push(Media::from_image(img));
        }
        if let Some(samples) = &job.audio {
            prompt.push_str(embed::marker());
            media.push(Media::Audio((**samples).clone()));
        }
        if prompt.is_empty() {
            let _ = proxy.send(UiEvent::Results {
                id: job.id,
                hits: Vec::new(),
                done: true,
            });
            continue;
        }

        let vector = match embed.embed_query(job.id, prompt, media) {
            Ok(Some(v)) => Some(v),
            Ok(None) => continue,
            Err(e) => {
                let _ = proxy.send(UiEvent::Error(format!("semantic search off: {e}")));
                None
            }
        };
        if job.id < latest.load(Ordering::Acquire) {
            continue;
        }
        let t0 = Instant::now();
        let vec_hits = match vector.as_deref() {
            Some(v) => match searcher.match_vectors(v, job.filter) {
                Ok(h) => h,
                Err(e) => {
                    let _ = proxy.send(UiEvent::Error(format!("search: {e}")));
                    continue;
                }
            },
            None => Vec::new(),
        };
        let vec_t = t0.elapsed();
        if job.id < latest.load(Ordering::Acquire) {
            continue;
        }
        match searcher.materialize(
            &job.text,
            &job.path_hits,
            &job.kw_hits,
            &vec_hits,
            LIMIT,
            Materialize::Overlay,
        ) {
            Ok(hits) => {
                tracing::debug!(
                    "semantic merge: vector {vec_t:?}, total {:?} ({} hits)",
                    t0.elapsed(),
                    hits.len()
                );
                let _ = proxy.send(UiEvent::Results {
                    id: job.id,
                    hits,
                    done: true,
                });
            }
            Err(e) => {
                let _ = proxy.send(UiEvent::Error(format!("search: {e}")));
            }
        }
    }
}

fn search_loop(
    rx: Receiver<UiRequest>,
    proxy: UiSender,
    searcher: Searcher,
    semantic_searcher: Arc<Searcher>,
    cli_searcher: Arc<Searcher>,
    embed: EmbedService,
    paths: Arc<PathList>,
    vectors: Arc<RwLock<crate::vectors::VectorIndex>>,
    root: PathBuf,
    latest: Arc<AtomicU64>,
    sem_slot: Arc<(Mutex<Option<SemanticJob>>, Condvar)>,
) {
    let send = |e: UiEvent| {
        proxy.send(e);
    };
    let is_stale = |id: u64| id < latest.load(Ordering::Acquire);
    // Requests read ahead of their turn, in arrival order.
    let mut pending: VecDeque<UiRequest> = VecDeque::new();
    loop {
        let mut req = match pending.pop_front() {
            Some(r) => r,
            None => match rx.recv() {
                Ok(r) => r,
                Err(_) => return,
            },
        };
        // Typing can queue several queries while one runs. Answer only the newest one.
        let is_search = |r: &UiRequest| matches!(r, UiRequest::Search { .. });
        if is_search(&req) && pending.iter().any(is_search) {
            continue;
        }
        while is_search(&req) {
            match rx.try_recv() {
                Ok(newer @ UiRequest::Search { .. }) => req = newer,
                Ok(other) => {
                    pending.push_back(other);
                    break;
                }
                Err(_) => break,
            }
        }
        match req {
            UiRequest::Shown => {
                paths.prefetch();
                vectors.read().unwrap().prefetch();
                paths.refresh(&root);
                embed.preload();
            }
            UiRequest::Hidden => {
                searcher.shrink_memory();
                semantic_searcher.shrink_memory();
                cli_searcher.shrink_memory();
                paths.release_pages();
                vectors.read().unwrap().release_pages();
                config::trim_heap();
            }
            UiRequest::CaptureRegion => {
                let proxy = proxy.clone();
                std::thread::spawn(move || {
                    let event = match capture::capture_region() {
                        Ok(Some(img)) => UiEvent::ImageChip(img),
                        // Cancelled: reopen the overlay as it was.
                        Ok(None) => UiEvent::Toggle,
                        Err(e) => UiEvent::Error(format!("capture: {e}")),
                    };
                    let _ = proxy.send(event);
                });
            }
            UiRequest::Search {
                id,
                text,
                image,
                audio,
                filter,
                sent_at,
            } => {
                embed.cancel_queries_before(id);
                if is_stale(id) {
                    continue;
                }
                let trimmed = text.trim().to_string();
                if trimmed.is_empty() && image.is_none() && audio.is_none() {
                    send(UiEvent::Results {
                        id,
                        hits: Vec::new(),
                        done: true,
                    });
                    continue;
                }

                let t0 = Instant::now();
                let mut path_hits = Vec::new();
                let mut kw_hits = Vec::new();
                if !trimmed.is_empty() {
                    // Pass 1: paths only.
                    match searcher.match_paths(&trimmed, filter) {
                        Ok(items) => {
                            path_hits = items;
                            match searcher.materialize(
                                &trimmed,
                                &path_hits,
                                &[],
                                &[],
                                LIMIT,
                                Materialize::PathsOnly,
                            ) {
                                Ok(hits) => send(UiEvent::Results {
                                    id,
                                    hits,
                                    done: false,
                                }),
                                Err(e) => send(UiEvent::Error(format!("search: {e}"))),
                            }
                        }
                        Err(e) => send(UiEvent::Error(format!("search: {e}"))),
                    }
                    let path_t = t0.elapsed();
                    if is_stale(id) || newer_search(&rx, &mut pending) {
                        continue;
                    }
                    // Pass 2: add FTS5 keyword matches while reusing Pass 1 path matches.
                    // Pass raw `text` so a trailing space marks the last word as complete.
                    match searcher.match_keyword(&text, filter, true) {
                        Ok(Some(items)) => {
                            kw_hits = items;
                            if is_stale(id) || newer_search(&rx, &mut pending) {
                                continue;
                            }
                            let fts_t = t0.elapsed();
                            match searcher.materialize(
                                &trimmed,
                                &path_hits,
                                &kw_hits,
                                &[],
                                LIMIT,
                                Materialize::Overlay,
                            ) {
                                Ok(hits) => {
                                    tracing::debug!(
                                        "search times, cumulative: path {path_t:?}, keyword {fts_t:?}, rows {:?} ({} hits)",
                                        t0.elapsed(),
                                        hits.len()
                                    );
                                    send(UiEvent::Results {
                                        id,
                                        hits,
                                        done: false,
                                    });
                                }
                                Err(e) => send(UiEvent::Error(format!("search: {e}"))),
                            }
                        }
                        Ok(None) => continue,
                        Err(e) => send(UiEvent::Error(format!("search: {e}"))),
                    }
                }
                // Skip the typing pause when the query vector is already cached (e.g. filter switches).
                let cached = !trimmed.is_empty()
                    && image.is_none()
                    && audio.is_none()
                    && embed.cached_query(&embed::query_prompt(&trimmed)).is_some();
                let mut stale = is_stale(id);
                if !cached {
                    let deadline = sent_at + DEBOUNCE;
                    while !stale {
                        let wait = deadline.saturating_duration_since(Instant::now());
                        if wait.is_zero() {
                            break;
                        }
                        match rx.recv_timeout(wait) {
                            Ok(r) => {
                                stale = matches!(r, UiRequest::Search { .. });
                                pending.push_back(r);
                            }
                            Err(RecvTimeoutError::Disconnected) => return,
                            Err(RecvTimeoutError::Timeout) => break,
                        }
                    }
                }
                if stale || is_stale(id) || newer_search(&rx, &mut pending) {
                    continue;
                }

                // Hand off to the semantic thread without blocking future keystrokes.
                let (m, cv) = &*sem_slot;
                *m.lock().unwrap() = Some(SemanticJob {
                    id,
                    text: trimmed,
                    image,
                    audio,
                    filter,
                    path_hits,
                    kw_hits,
                });
                cv.notify_one();
            }
        }
    }
}

/// Moves the requests that arrived during a search to `pending`. Returns true if one of them
/// is a newer search, which makes the current one stale; other requests wait their turn.
fn newer_search(rx: &Receiver<UiRequest>, pending: &mut VecDeque<UiRequest>) -> bool {
    let mut newer = false;
    while let Ok(r) = rx.try_recv() {
        newer |= matches!(r, UiRequest::Search { .. });
        pending.push_back(r);
    }
    newer
}
