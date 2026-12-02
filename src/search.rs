//! The three matchers and the RRF merge.

use crate::paths::PathList;
use crate::store::Store;
use crate::tiers::kind_of;
use crate::types::{Filter, Hit, Kind};
use crate::vectors::VectorIndex;
use anyhow::Result;
use rusqlite::InterruptHandle;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

/// The RRF constant: score = sum of 1 / (K + rank).
pub const RRF_K: f32 = 60.0;
/// Each matcher returns this many results before the merge.
pub const PER_LIST: usize = 200;

const SNIPPET_CHARS: usize = 160;
const PREVIEW_CHARS: usize = 2000;
/// Path-only hits beyond this rank skip `first_text` lookups so Pass 1 stays fast.
const PATH_SNIPPET_LIMIT: usize = 20;

/// Controls how much chunk text `Searcher::materialize` loads from SQLite.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Materialize {
    /// Pass 1 (paths only): no preview text and bounded first-line snippets.
    PathsOnly,
    /// Overlay passes 2 and 3: snippets for matched chunks and top path hits; lazy previews.
    Overlay,
    /// CLI `mmsearch query`: full snippets and previews for every returned hit.
    Full,
}

/// One candidate emitted by a single matcher, reusable across search passes.
#[derive(Clone)]
pub struct MatchItem {
    pub path: PathBuf,
    pub kind: Kind,
    pub file_id: Option<i64>,
    pub chunk_id: Option<i64>,
}

pub struct Searcher {
    store: Mutex<Store>,
    interrupt: Arc<InterruptHandle>,
    vectors: Arc<RwLock<VectorIndex>>,
    paths: Arc<PathList>,
}

/// What the merge knows about one file.
struct Cand {
    kind: Kind,
    file_id: Option<i64>,
    score: f32,
    /// The best keyword chunk, else the best vector chunk.
    chunk: Option<i64>,
    keyword_chunk: bool,
}

fn has_text(kind: Kind) -> bool {
    matches!(kind, Kind::Text | Kind::Code | Kind::Data | Kind::Pdf)
}

impl Searcher {
    /// Opens its own read connection to the database at `db`.
    pub fn new(
        db: &Path,
        vectors: Arc<RwLock<VectorIndex>>,
        paths: Arc<PathList>,
    ) -> Result<Searcher> {
        let store = Store::open_existing(db, crate::embed::MODEL_ID)?;
        let interrupt = Arc::new(store.interrupt_handle());
        Ok(Searcher {
            store: Mutex::new(store),
            interrupt,
            vectors,
            paths,
        })
    }

    /// Opens a lightweight read connection for the background semantic pass.
    pub fn new_light(
        db: &Path,
        vectors: Arc<RwLock<VectorIndex>>,
        paths: Arc<PathList>,
    ) -> Result<Searcher> {
        let store = Store::open_light(db, crate::embed::MODEL_ID)?;
        let interrupt = Arc::new(store.interrupt_handle());
        Ok(Searcher {
            store: Mutex::new(store),
            interrupt,
            vectors,
            paths,
        })
    }

    pub fn interrupt_handle(&self) -> Arc<InterruptHandle> {
        self.interrupt.clone()
    }

    /// Runs the fuzzy path matcher once.
    pub fn match_paths(&self, text: &str, filter: Filter) -> Result<Vec<MatchItem>> {
        let raw = self.paths.search(text, PER_LIST);
        if raw.is_empty() {
            return Ok(Vec::new());
        }
        let store = self.store.lock().unwrap();
        let mut out = Vec::with_capacity(raw.len());
        for path in raw {
            let row = store.file_by_path(&path)?;
            let kind = row.as_ref().map_or_else(|| kind_of(&path), |r| r.kind);
            if !filter.accepts(kind) {
                continue;
            }
            out.push(MatchItem {
                path,
                kind,
                file_id: row.map(|r| r.id),
                chunk_id: None,
            });
        }
        Ok(out)
    }

    /// Runs the FTS5 keyword matcher once. Returns `Ok(None)` when interrupted by a newer query.
    pub fn match_keyword(&self, text: &str, filter: Filter) -> Result<Option<Vec<MatchItem>>> {
        let store = self.store.lock().unwrap();
        let Some(rows) = store.fts(text, PER_LIST)? else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(rows.len());
        for h in rows {
            if !filter.accepts(h.kind) {
                continue;
            }
            out.push(MatchItem {
                path: h.path,
                kind: h.kind,
                file_id: Some(h.file_id),
                chunk_id: Some(h.chunk_id),
            });
        }
        Ok(Some(out))
    }

    /// Runs the in-RAM vector scan once. Drops the `VectorIndex` read lock before SQLite lookups.
    pub fn match_vectors(&self, vector: &[f32], filter: Filter) -> Result<Vec<MatchItem>> {
        let raw = {
            let guard = self.vectors.read().unwrap();
            guard.search(vector, filter, PER_LIST)
        };
        if raw.is_empty() {
            return Ok(Vec::new());
        }
        let store = self.store.lock().unwrap();
        let mut out = Vec::with_capacity(raw.len());
        for (chunk_id, file_id, _) in raw {
            if let Some(f) = store.file(file_id)? {
                if !filter.accepts(f.kind) {
                    continue;
                }
                out.push(MatchItem {
                    path: f.path,
                    kind: f.kind,
                    file_id: Some(f.id),
                    chunk_id: Some(chunk_id),
                });
            }
        }
        Ok(out)
    }

    /// Merges pre-computed matcher lists with RRF and materializes up to `limit` hits.
    pub fn materialize(
        &self,
        text: &str,
        path_hits: &[MatchItem],
        kw_hits: &[MatchItem],
        vec_hits: &[MatchItem],
        limit: usize,
        mode: Materialize,
    ) -> Result<Vec<Hit>> {
        let mut cands: HashMap<PathBuf, Cand> =
            HashMap::with_capacity(path_hits.len() + kw_hits.len() + vec_hits.len());

        let mut add_list = |items: &[MatchItem], is_keyword: bool| {
            let mut rank = 0usize;
            let mut seen: HashSet<&Path> = HashSet::with_capacity(items.len());
            for item in items {
                if !seen.insert(item.path.as_path()) {
                    continue;
                }
                rank += 1;
                let c = cands.entry(item.path.clone()).or_insert(Cand {
                    kind: item.kind,
                    file_id: item.file_id,
                    score: 0.0,
                    chunk: None,
                    keyword_chunk: false,
                });
                c.score += 1.0 / (RRF_K + rank as f32);
                if item.chunk_id.is_some() && !c.keyword_chunk {
                    c.chunk = item.chunk_id;
                    c.keyword_chunk = is_keyword;
                }
            }
        };

        add_list(path_hits, false);
        add_list(kw_hits, true);
        add_list(vec_hits, false);

        let mut ranked: Vec<_> = cands.into_iter().collect();
        ranked.sort_by(|a, b| b.1.score.total_cmp(&a.1.score).then_with(|| a.0.cmp(&b.0)));

        let words: Vec<String> = text.split_whitespace().map(str::to_lowercase).collect();
        let store = self.store.lock().unwrap();
        let mut hits = Vec::with_capacity(ranked.len().min(limit));
        let mut lower_buf = String::new();
        for (path, c) in ranked {
            if hits.len() >= limit {
                break;
            }
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            let modified = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs() as i64);

            let want_body = has_text(c.kind)
                && match mode {
                    Materialize::Full => true,
                    Materialize::Overlay => c.chunk.is_some() || hits.len() < PATH_SNIPPET_LIMIT,
                    Materialize::PathsOnly => hits.len() < PATH_SNIPPET_LIMIT,
                };
            let body = if want_body {
                let direct = match c.chunk {
                    Some(chunk) => store.chunk_text(chunk)?,
                    None => None,
                };
                match (direct, c.file_id) {
                    (None, Some(id)) => store.first_text(id)?,
                    (b, _) => b,
                }
            } else {
                None
            };

            let preview = if mode == Materialize::Full {
                body.as_deref()
                    .map(|b| b.chars().take(PREVIEW_CHARS).collect())
            } else {
                None
            };
            hits.push(Hit {
                snippet: body
                    .as_deref()
                    .and_then(|b| snippet(b, &words, &mut lower_buf)),
                preview,
                path,
                kind: c.kind,
                score: c.score,
                modified,
                file_id: c.file_id,
                chunk_id: c.chunk,
            });
        }
        Ok(hits)
    }

    /// All three matchers in one call, for CLI `mmsearch query`.
    pub fn full(
        &self,
        text: &str,
        vector: Option<&[f32]>,
        filter: Filter,
        limit: usize,
    ) -> Result<Vec<Hit>> {
        let t0 = std::time::Instant::now();
        let path_hits = self.match_paths(text, filter)?;
        let path_t = t0.elapsed();
        let kw_hits = self.match_keyword(text, filter)?.unwrap_or_default();
        let fts_t = t0.elapsed();
        let vec_hits = match vector {
            Some(v) => self.match_vectors(v, filter)?,
            None => Vec::new(),
        };
        let vec_t = t0.elapsed();
        let hits = self.materialize(
            text,
            &path_hits,
            &kw_hits,
            &vec_hits,
            limit,
            Materialize::Full,
        )?;
        tracing::debug!(
            "search times, cumulative: path {path_t:?}, keyword {fts_t:?}, vector {vec_t:?}, rows {:?} ({} hits)",
            t0.elapsed(),
            hits.len()
        );
        Ok(hits)
    }
}

/// The first line with a query word, else the first non-empty line.
fn snippet(body: &str, words: &[String], lower_buf: &mut String) -> Option<String> {
    let mut lines = body.lines().map(str::trim).filter(|l| !l.is_empty());
    let first = lines.next()?;
    let chosen = if words.is_empty() {
        first
    } else {
        std::iter::once(first)
            .chain(lines)
            .find(|l| {
                lower_buf.clear();
                for ch in l.chars() {
                    for lc in ch.to_lowercase() {
                        lower_buf.push(lc);
                    }
                }
                words.iter().any(|w| lower_buf.contains(w.as_str()))
            })
            .unwrap_or(first)
    };
    Some(chosen.chars().take(SNIPPET_CHARS).collect())
}
