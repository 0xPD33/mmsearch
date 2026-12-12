//! The embedder thread: one owner of the llama.cpp model, a priority queue, and idle unload.

use crate::config::trim_heap;
use crate::embed::{Embedder, Media};
use anyhow::{anyhow, Result};
use std::collections::{BinaryHeap, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Idle unload after a user search or overlay preload.
const UNLOAD_AFTER: Duration = Duration::from_secs(60);
/// Idle unload after background-only indexing (inotify edits must not pin VRAM for minutes).
const BG_UNLOAD_AFTER: Duration = Duration::from_secs(10);
/// Unload the 530 MB multimodal projector (`mmproj`) independently after media work stops.
const MEDIA_UNLOAD_AFTER: Duration = Duration::from_secs(20);
/// Shrink an expanded >1024-token context (from videos or long audio) back to 1024 quickly.
const CTX_SHRINK_AFTER: Duration = Duration::from_secs(5);
const RETRY_LOAD_AFTER: Duration = Duration::from_secs(60);
const QUERY_CACHE_CAP: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Backlog,
    Live,
    Query,
}

enum Work {
    One(String, Vec<Media>),
    Texts(Vec<String>),
    MediaBatch(Vec<(String, Vec<Media>)>),
}

impl Work {
    fn uses_media(&self) -> bool {
        match self {
            Work::One(_, m) => !m.is_empty(),
            Work::Texts(_) => false,
            Work::MediaBatch(items) => items.iter().any(|(_, m)| !m.is_empty()),
        }
    }
}

struct Job {
    prio: Priority,
    seq: u64,
    /// Non-zero for overlay search queries so stale queued queries cancel immediately.
    query_id: Option<u64>,
    work: Work,
    reply: mpsc::Sender<Result<Option<Vec<Vec<f32>>>>>,
}

impl PartialEq for Job {
    fn eq(&self, o: &Self) -> bool {
        self.prio == o.prio && self.seq == o.seq
    }
}
impl Eq for Job {}
impl PartialOrd for Job {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Job {
    /// Highest priority first, then oldest first.
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.prio.cmp(&o.prio).then(o.seq.cmp(&self.seq))
    }
}

#[derive(Default)]
struct State {
    queue: BinaryHeap<Job>,
    seq: u64,
    latest_query: u64,
    preload: bool,
    unload: bool,
    shutdown: bool,
    model: String,
    /// Small LRU cache of recent text query embeddings so filter switches and repeat queries cost 0 ms.
    query_cache: VecDeque<(String, Vec<f32>)>,
}

impl State {
    fn cache_get(&mut self, prompt: &str) -> Option<Vec<f32>> {
        let pos = self.query_cache.iter().position(|(p, _)| p == prompt)?;
        let entry = self.query_cache.remove(pos)?;
        let vec = entry.1.clone();
        self.query_cache.push_front(entry);
        Some(vec)
    }

    fn cache_put(&mut self, prompt: String, vec: Vec<f32>) {
        if let Some(pos) = self.query_cache.iter().position(|(p, _)| p == &prompt) {
            self.query_cache.remove(pos);
        }
        self.query_cache.push_front((prompt, vec));
        while self.query_cache.len() > QUERY_CACHE_CAP {
            self.query_cache.pop_back();
        }
    }
}

#[derive(Clone)]
pub struct EmbedService {
    shared: Arc<(Mutex<State>, Condvar)>,
    thread: Arc<Mutex<Option<std::thread::JoinHandle<()>>>>,
}

impl EmbedService {
    pub fn start(model: PathBuf, mmproj: PathBuf) -> EmbedService {
        let shared = Arc::new((
            Mutex::new(State {
                model: "unloaded".into(),
                ..Default::default()
            }),
            Condvar::new(),
        ));
        let s = shared.clone();
        let handle = std::thread::Builder::new()
            .name("embedder".into())
            .spawn(move || run(s, model, mmproj))
            .unwrap();
        EmbedService {
            shared,
            thread: Arc::new(Mutex::new(Some(handle))),
        }
    }

    /// Stops the embedder thread and drops its GPU/Vulkan resources before process exit.
    pub fn shutdown(&self) {
        {
            let (m, cv) = &*self.shared;
            m.lock().unwrap().shutdown = true;
            cv.notify_one();
        }
        if let Some(h) = self.thread.lock().unwrap().take() {
            let _ = h.join();
        }
    }

    /// Returns a cached embedding for a text-only query prompt without waking the embedder.
    pub fn cached_query(&self, prompt: &str) -> Option<Vec<f32>> {
        self.shared.0.lock().unwrap().cache_get(prompt)
    }

    /// Embeds one input; blocks until done.
    pub fn embed(&self, prio: Priority, prompt: String, media: Vec<Media>) -> Result<Vec<f32>> {
        if prio == Priority::Query && media.is_empty() {
            if let Some(v) = self.cached_query(&prompt) {
                return Ok(v);
            }
        }
        let cache_key = (prio == Priority::Query && media.is_empty()).then(|| prompt.clone());
        let mut vecs = self
            .submit(prio, None, Work::One(prompt, media))?
            .ok_or_else(|| anyhow!("cancelled"))?;
        let v = vecs.remove(0);
        if let Some(key) = cache_key {
            self.shared.0.lock().unwrap().cache_put(key, v.clone());
        }
        Ok(v)
    }

    /// Embeds an overlay search query. Returns `Ok(None)` if a newer query superseded `id`.
    pub fn embed_query(
        &self,
        id: u64,
        prompt: String,
        media: Vec<Media>,
    ) -> Result<Option<Vec<f32>>> {
        if media.is_empty() {
            if let Some(v) = self.cached_query(&prompt) {
                return Ok(Some(v));
            }
        }
        let cache_key = media.is_empty().then(|| prompt.clone());
        let res = self
            .submit(Priority::Query, Some(id), Work::One(prompt, media))?
            .map(|mut v| v.remove(0));
        if let (Some(key), Some(v)) = (cache_key, res.as_ref()) {
            self.shared.0.lock().unwrap().cache_put(key, v.clone());
        }
        Ok(res)
    }

    /// Drops any queued query jobs older than `id`.
    pub fn cancel_queries_before(&self, id: u64) {
        let mut s = self.shared.0.lock().unwrap();
        if id > s.latest_query {
            s.latest_query = id;
            drop_stale_queries(&mut s);
        }
    }

    /// Embeds text-only inputs in batches; blocks until done.
    pub fn embed_texts(&self, prio: Priority, prompts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        self.submit(prio, None, Work::Texts(prompts))?
            .ok_or_else(|| anyhow!("cancelled"))
    }

    /// Embeds a batch of media inputs, encoding compatible images together via `mtmd_batch_encode`.
    pub fn embed_media_batch(
        &self,
        prio: Priority,
        items: Vec<(String, Vec<Media>)>,
    ) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        self.submit(prio, None, Work::MediaBatch(items))?
            .ok_or_else(|| anyhow!("cancelled"))
    }

    /// Starts the model load now, so the next query does not wait for it.
    pub fn preload(&self) {
        let (m, cv) = &*self.shared;
        m.lock().unwrap().preload = true;
        cv.notify_one();
    }

    /// Frees the model and its VRAM once the queue is empty. The next job loads it again.
    pub fn unload(&self) {
        let (m, cv) = &*self.shared;
        m.lock().unwrap().unload = true;
        cv.notify_one();
    }

    /// "unloaded", "loading", "ready", "ready (cpu)" or "failed: <reason>".
    pub fn state(&self) -> String {
        self.shared.0.lock().unwrap().model.clone()
    }

    fn submit(
        &self,
        prio: Priority,
        query_id: Option<u64>,
        work: Work,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let (tx, rx) = mpsc::channel();
        let (m, cv) = &*self.shared;
        {
            let mut s = m.lock().unwrap();
            if let Some(id) = query_id {
                if id < s.latest_query {
                    return Ok(None);
                }
                s.latest_query = id;
                drop_stale_queries(&mut s);
            }
            s.seq += 1;
            let seq = s.seq;
            s.queue.push(Job {
                prio,
                seq,
                query_id,
                work,
                reply: tx,
            });
        }
        cv.notify_one();
        rx.recv()
            .map_err(|_| anyhow!("the embedder thread stopped"))?
    }
}

fn drop_stale_queries(s: &mut State) {
    let latest = s.latest_query;
    let old = std::mem::take(&mut s.queue);
    for job in old {
        if job.query_id.is_some_and(|id| id < latest) {
            let _ = job.reply.send(Ok(None));
        } else {
            s.queue.push(job);
        }
    }
}

fn run(shared: Arc<(Mutex<State>, Condvar)>, model: PathBuf, mmproj: PathBuf) {
    let (m, cv) = &*shared;
    let mut embedder: Option<Embedder> = None;
    let mut last_used = Instant::now();
    let mut last_query = Option::<Instant>::None;
    let mut last_media = Instant::now();
    let mut last_oversized = Instant::now();
    let mut failed_at: Option<(Instant, String)> = None;

    loop {
        let job = {
            let mut s = m.lock().unwrap();
            loop {
                if s.shutdown {
                    s.model = "unloaded".into();
                    drop(s);
                    drop(embedder);
                    return;
                }
                if let Some(job) = s.queue.pop() {
                    if job.query_id.is_some_and(|id| id < s.latest_query) {
                        let _ = job.reply.send(Ok(None));
                        continue;
                    }
                    break Some(job);
                }
                // Clear the flag even when the model is loaded, or the next unload reloads at once.
                if std::mem::take(&mut s.preload) {
                    last_query = Some(Instant::now());
                    if embedder.is_none() {
                        break None;
                    }
                }
                let asked = std::mem::take(&mut s.unload);
                let now = Instant::now();
                let unload_timeout =
                    if last_query.is_some_and(|t| now.duration_since(t) < UNLOAD_AFTER) {
                        UNLOAD_AFTER
                    } else {
                        BG_UNLOAD_AFTER
                    };
                if embedder.is_some() && (asked || now.duration_since(last_used) >= unload_timeout)
                {
                    s.model = "unloaded".into();
                    // Freeing the model takes a while; status calls must not wait on the lock.
                    drop(s);
                    embedder = None;
                    last_query = None;
                    trim_heap();
                    tracing::info!("embedder unloaded");
                    s = m.lock().unwrap();
                    continue;
                }
                if let Some(e) = embedder.as_mut() {
                    if e.is_ctx_oversized()
                        && now.duration_since(last_oversized) >= CTX_SHRINK_AFTER
                    {
                        drop(s);
                        if let Err(err) = e.shrink_ctx() {
                            tracing::warn!("embedder context shrink failed: {err:#}");
                        }
                        trim_heap();
                        s = m.lock().unwrap();
                        continue;
                    }
                    if e.has_media_loaded() && now.duration_since(last_media) >= MEDIA_UNLOAD_AFTER
                    {
                        drop(s);
                        e.unload_media();
                        trim_heap();
                        tracing::debug!("embedder mmproj unloaded");
                        s = m.lock().unwrap();
                        continue;
                    }
                    let mut wait = unload_timeout.saturating_sub(now.duration_since(last_used));
                    if e.is_ctx_oversized() {
                        wait = wait.min(
                            CTX_SHRINK_AFTER.saturating_sub(now.duration_since(last_oversized)),
                        );
                    }
                    if e.has_media_loaded() {
                        wait = wait
                            .min(MEDIA_UNLOAD_AFTER.saturating_sub(now.duration_since(last_media)));
                    }
                    s = cv
                        .wait_timeout(s, wait.max(Duration::from_millis(50)))
                        .unwrap()
                        .0;
                } else {
                    // Sleep with zero periodic wakeups while unloaded.
                    s = cv.wait(s).unwrap();
                }
            }
        };

        if embedder.is_none() {
            let retry = failed_at
                .as_ref()
                .is_none_or(|(t, _)| t.elapsed() >= RETRY_LOAD_AFTER);
            if retry {
                m.lock().unwrap().model = "loading".into();
                match Embedder::load(&model, &mmproj) {
                    Ok(e) => {
                        let state = if e.gpu { "ready" } else { "ready (cpu)" };
                        embedder = Some(e);
                        failed_at = None;
                        m.lock().unwrap().model = state.into();
                    }
                    Err(e) => {
                        tracing::error!("model load failed: {e:#}");
                        m.lock().unwrap().model = format!("failed: {e}");
                        failed_at = Some((Instant::now(), e.to_string()));
                    }
                }
            }
        }
        let now = Instant::now();
        last_used = now;

        let Some(job) = job else { continue };
        if job.prio == Priority::Query {
            last_query = Some(now);
        }
        // A newer query may have arrived while the model loaded; skip wasted GPU work.
        if let Some(id) = job.query_id {
            if id < m.lock().unwrap().latest_query {
                let _ = job.reply.send(Ok(None));
                continue;
            }
        }
        let used_media = job.work.uses_media();
        let result = match (&mut embedder, &failed_at) {
            (Some(e), _) => {
                let res = match job.work {
                    Work::One(prompt, media) => e.embed(&prompt, &media).map(|v| Some(vec![v])),
                    Work::Texts(prompts) => e.embed_texts(&prompts).map(Some),
                    Work::MediaBatch(items) => e.embed_media_batch(&items).map(Some),
                };
                if used_media {
                    last_media = Instant::now();
                }
                if e.is_ctx_oversized() {
                    last_oversized = Instant::now();
                }
                res
            }
            (None, Some((_, reason))) => Err(anyhow!("model unavailable: {reason}")),
            (None, None) => Err(anyhow!("model unavailable")),
        };
        last_used = Instant::now();
        let _ = job.reply.send(result);
    }
}
