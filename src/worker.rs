//! The embedder thread: one owner of the llama.cpp model, a priority queue, and idle unload.

use crate::config::trim_heap;
use crate::embed::{Embedder, Media};
use anyhow::{anyhow, Result};
use std::collections::BinaryHeap;
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const UNLOAD_AFTER: Duration = Duration::from_secs(5 * 60);
const RETRY_LOAD_AFTER: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Backlog,
    Live,
    Query,
}

enum Work {
    One(String, Vec<Media>),
    Texts(Vec<String>),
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
    model: String,
}

#[derive(Clone)]
pub struct EmbedService {
    shared: Arc<(Mutex<State>, Condvar)>,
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
        std::thread::Builder::new()
            .name("embedder".into())
            .spawn(move || run(s, model, mmproj))
            .unwrap();
        EmbedService { shared }
    }

    /// Embeds one input; blocks until done.
    pub fn embed(&self, prio: Priority, prompt: String, media: Vec<Media>) -> Result<Vec<f32>> {
        let mut vecs = self
            .submit(prio, None, Work::One(prompt, media))?
            .ok_or_else(|| anyhow!("cancelled"))?;
        Ok(vecs.remove(0))
    }

    /// Embeds an overlay search query. Returns `Ok(None)` if a newer query superseded `id`.
    pub fn embed_query(
        &self,
        id: u64,
        prompt: String,
        media: Vec<Media>,
    ) -> Result<Option<Vec<f32>>> {
        Ok(self
            .submit(Priority::Query, Some(id), Work::One(prompt, media))?
            .map(|mut v| v.remove(0)))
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
    let mut failed_at: Option<(Instant, String)> = None;

    loop {
        let job = {
            let mut s = m.lock().unwrap();
            loop {
                if let Some(job) = s.queue.pop() {
                    if job.query_id.is_some_and(|id| id < s.latest_query) {
                        let _ = job.reply.send(Ok(None));
                        continue;
                    }
                    break Some(job);
                }
                // Clear the flag even when the model is loaded, or the next unload reloads at once.
                if std::mem::take(&mut s.preload) && embedder.is_none() {
                    break None;
                }
                let asked = std::mem::take(&mut s.unload);
                if embedder.is_some() && (asked || last_used.elapsed() >= UNLOAD_AFTER) {
                    s.model = "unloaded".into();
                    // Freeing the model takes a while; status calls must not wait on the lock.
                    drop(s);
                    embedder = None;
                    trim_heap();
                    tracing::info!("embedder unloaded");
                    s = m.lock().unwrap();
                    continue;
                }
                s = cv.wait_timeout(s, Duration::from_secs(30)).unwrap().0;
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
        last_used = Instant::now();

        let Some(job) = job else { continue };
        // A newer query may have arrived while the model loaded; skip wasted GPU work.
        if let Some(id) = job.query_id {
            if id < m.lock().unwrap().latest_query {
                let _ = job.reply.send(Ok(None));
                continue;
            }
        }
        let result = match (&mut embedder, &failed_at) {
            (Some(e), _) => match job.work {
                Work::One(prompt, media) => e.embed(&prompt, &media).map(|v| Some(vec![v])),
                Work::Texts(prompts) => e.embed_texts(&prompts).map(Some),
            },
            (None, Some((_, reason))) => Err(anyhow!("model unavailable: {reason}")),
            (None, None) => Err(anyhow!("model unavailable")),
        };
        let _ = job.reply.send(result);
    }
}
