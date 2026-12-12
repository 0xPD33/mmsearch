//! The path tier: every path under the root in a compact mmap-backed cache, filtered by
//! character bitmask + kind and scored with `nucleo-matcher`.

use crate::config::{home, trim_heap, Mmap};
use crate::tiers::{kind_of, path_walker};
use crate::types::{Filter, Kind};
use anyhow::{ensure, Result};
use ignore::WalkState;
use nucleo_matcher::pattern::{CaseMatching, Normalization, Pattern};
use nucleo_matcher::{Config, Matcher, Utf32Str};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ffi::OsStr;
use std::fs::{DirBuilder, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Barrier, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

const MAX_AGE: Duration = Duration::from_secs(60);
const WALK_THREADS: usize = 4;
const SCAN_THREADS: usize = 4;
const PARALLEL_PATHS: usize = 16_384;

const MAGIC: [u8; 8] = *b"MMPATH01";
const HEADER_LEN: usize = 24;
const BIT_NON_ASCII: u32 = 1 << 31;

/// Maps an ASCII byte to its bit in the 32-bit presence mask (`a..=z` -> 0..26, `0..=9` -> 26..31).
#[inline]
fn char_bit(b: u8) -> u32 {
    let lb = b.to_ascii_lowercase();
    if lb.is_ascii_lowercase() {
        1u32 << (lb - b'a')
    } else if lb.is_ascii_digit() {
        1u32 << (26 + ((lb - b'0') % 5))
    } else {
        0
    }
}

#[inline]
fn path_mask(bytes: &[u8]) -> u32 {
    let mut m = 0u32;
    for &b in bytes {
        if b >= 0x80 {
            m |= BIT_NON_ASCII;
        } else {
            m |= char_bit(b);
        }
    }
    m
}

/// Pre-extracted lowercase ASCII needles from positive pattern atoms, sorted longest-first,
/// so `scan_range` rejects non-matching ASCII paths in ~15 ns before running Smith-Waterman DP.
struct Prefilter {
    qmask: u32,
    /// Lowercase ASCII byte sequences that every matching pure-ASCII path must contain in order.
    needles: Vec<Vec<u8>>,
}

impl Prefilter {
    fn from_pattern(pattern: &mut Pattern) -> Self {
        // Evaluate longest positive atoms first inside `Pattern::score` too (addition is commutative),
        // so rare words reject early before short words like "a", "in", "the".
        pattern.atoms.sort_by(|a, b| {
            a.negative
                .cmp(&b.negative)
                .then_with(|| b.needle_text().len().cmp(&a.needle_text().len()))
        });
        let mut qmask = 0u32;
        let mut needles = Vec::new();
        for atom in &pattern.atoms {
            if atom.negative {
                continue;
            }
            match atom.needle_text() {
                Utf32Str::Ascii(bytes) => {
                    let mut lower = Vec::with_capacity(bytes.len());
                    for &b in bytes {
                        qmask |= char_bit(b);
                        lower.push(b.to_ascii_lowercase());
                    }
                    if !lower.is_empty() {
                        needles.push(lower);
                    }
                }
                Utf32Str::Unicode(chars) => {
                    for &c in chars {
                        if c.is_ascii() {
                            qmask |= char_bit(c as u8);
                        }
                    }
                }
            }
        }
        Self { qmask, needles }
    }
}

#[inline]
fn is_subseq_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    let mut hi = 0usize;
    let hlen = haystack.len();
    for &nb in needle_lower {
        loop {
            if hi >= hlen {
                return false;
            }
            let hb = haystack[hi].to_ascii_lowercase();
            hi += 1;
            if hb == nb {
                break;
            }
        }
    }
    true
}

enum Backing {
    Mmap(Mmap),
    /// 8-byte aligned backing for in-memory CLI mode (`mmsearch query --db`), with exact byte length.
    Owned(Vec<u64>, usize),
}

impl Backing {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Backing::Mmap(m) => m.as_bytes(),
            Backing::Owned(words, len) => unsafe {
                std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), *len)
            },
        }
    }
}

/// Immutable snapshot of the path list. Layout in `backing`:
/// `[header: 24B][masks: count*4B][offsets: (count+1)*4B][kinds: count*1B][bytes: bytes_len]`
struct PathSnapshot {
    backing: Backing,
    count: usize,
    masks_off: usize,
    offsets_off: usize,
    kinds_off: usize,
    bytes_off: usize,
    bytes_len: usize,
}

impl PathSnapshot {
    fn empty() -> Self {
        Self {
            backing: Backing::Owned(Vec::new(), 0),
            count: 0,
            masks_off: 0,
            offsets_off: 0,
            kinds_off: 0,
            bytes_off: 0,
            bytes_len: 0,
        }
    }

    fn from_backing(backing: Backing) -> Result<Self> {
        let raw = backing.as_bytes();
        ensure!(raw.len() >= HEADER_LEN, "paths cache too small");
        ensure!(raw[..8] == MAGIC, "bad paths cache magic");
        let count = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let bytes_len = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
        let masks_off = HEADER_LEN;
        let offsets_off = masks_off
            .checked_add(
                count
                    .checked_mul(4)
                    .ok_or_else(|| anyhow::anyhow!("overflow"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("overflow"))?;
        let kinds_off = offsets_off
            .checked_add(
                (count + 1)
                    .checked_mul(4)
                    .ok_or_else(|| anyhow::anyhow!("overflow"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("overflow"))?;
        let bytes_off = kinds_off
            .checked_add(count)
            .ok_or_else(|| anyhow::anyhow!("overflow"))?;
        let total = bytes_off
            .checked_add(bytes_len)
            .ok_or_else(|| anyhow::anyhow!("overflow"))?;
        ensure!(raw.len() == total, "truncated paths cache");
        // Verify final offset equals bytes_len so hot-loop bounds are guaranteed.
        if count > 0 {
            let last_off = u32::from_le_bytes(
                raw[offsets_off + count * 4..offsets_off + (count + 1) * 4]
                    .try_into()
                    .unwrap(),
            ) as usize;
            ensure!(last_off == bytes_len, "corrupt paths cache offsets");
        }
        Ok(Self {
            backing,
            count,
            masks_off,
            offsets_off,
            kinds_off,
            bytes_off,
            bytes_len,
        })
    }

    #[inline]
    fn masks(&self) -> &[u32] {
        if self.count == 0 {
            return &[];
        }
        let s = &self.backing.as_bytes()[self.masks_off..self.offsets_off];
        // Safety: HEADER_LEN (24) is 4-byte aligned, and Mmap/Vec start at >= 4-byte alignment.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u32>(), self.count) }
    }

    #[inline]
    fn offsets(&self) -> &[u32] {
        if self.count == 0 {
            return &[];
        }
        let s = &self.backing.as_bytes()[self.offsets_off..self.kinds_off];
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u32>(), self.count + 1) }
    }

    #[inline]
    fn kinds(&self) -> &[u8] {
        if self.count == 0 {
            return &[];
        }
        &self.backing.as_bytes()[self.kinds_off..self.bytes_off]
    }

    #[inline]
    fn bytes(&self) -> &[u8] {
        if self.bytes_len == 0 {
            return &[];
        }
        &self.backing.as_bytes()[self.bytes_off..self.bytes_off + self.bytes_len]
    }

    fn release_pages(&self) {
        if let Backing::Mmap(m) = &self.backing {
            m.advise_dontneed();
        }
    }

    fn prefetch_prefilter(&self) {
        if let Backing::Mmap(m) = &self.backing {
            m.advise_willneed(0, self.bytes_off);
        }
    }
}

/// Min-heap item: worst score (or longest path on tie) on top so we can evict in O(log k).
#[derive(Clone, Copy)]
struct ScoredPath {
    score: u32,
    neg_len: u32,
    idx: usize,
}

impl PartialEq for ScoredPath {
    fn eq(&self, o: &Self) -> bool {
        self.score == o.score && self.neg_len == o.neg_len && self.idx == o.idx
    }
}
impl Eq for ScoredPath {}
impl PartialOrd for ScoredPath {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for ScoredPath {
    fn cmp(&self, o: &Self) -> Ordering {
        // Reverse order: smallest score on top of Rust's max-BinaryHeap.
        o.score
            .cmp(&self.score)
            .then_with(|| o.neg_len.cmp(&self.neg_len))
            .then_with(|| o.idx.cmp(&self.idx))
    }
}

fn scan_range(
    snap: &PathSnapshot,
    start: usize,
    end: usize,
    pattern: &Pattern,
    pre: &Prefilter,
    filter: Filter,
    limit: usize,
    matcher: &mut Matcher,
    utf32_buf: &mut Vec<char>,
    heap: &mut BinaryHeap<ScoredPath>,
) {
    heap.clear();
    if heap.capacity() < limit + 1 {
        heap.reserve(limit + 1 - heap.capacity());
    }
    let masks = snap.masks();
    let offsets = snap.offsets();
    let kinds = snap.kinds();
    let bytes = snap.bytes();
    let filter_all = filter == Filter::All;
    let qmask = pre.qmask;
    let needles = pre.needles.as_slice();

    for idx in start..end {
        if !filter_all && !filter.accepts(Kind::from_u8(kinds[idx])) {
            continue;
        }
        let pm = masks[idx];
        let is_ascii = (pm & BIT_NON_ASCII) == 0;
        if is_ascii && (pm & qmask) != qmask {
            continue;
        }
        let s_off = offsets[idx] as usize;
        let e_off = offsets[idx + 1] as usize;
        if e_off < s_off || e_off > bytes.len() {
            continue;
        }
        let raw = &bytes[s_off..e_off];
        if is_ascii {
            let mut ok = true;
            for needle in needles {
                if !is_subseq_ascii_ci(raw, needle) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
        }
        let score = if is_ascii {
            // Safety: `BIT_NON_ASCII == 0` guarantees every byte in `raw` is < 0x80 (valid UTF-8).
            let s = unsafe { std::str::from_utf8_unchecked(raw) };
            pattern.score(Utf32Str::Ascii(s.as_bytes()), matcher)
        } else {
            match std::str::from_utf8(raw) {
                Ok(s) => pattern.score(Utf32Str::new(s, utf32_buf), matcher),
                Err(_) => {
                    let lossy = String::from_utf8_lossy(raw);
                    pattern.score(Utf32Str::new(&lossy, utf32_buf), matcher)
                }
            }
        };
        if let Some(score) = score {
            let cand = ScoredPath {
                score,
                neg_len: u32::MAX - (e_off - s_off) as u32,
                idx,
            };
            if heap.len() < limit {
                heap.push(cand);
            } else if let Some(mut worst) = heap.peek_mut() {
                // `cand` is better than `worst` when `cand < worst` under our reversed Ord.
                if cand < *worst {
                    *worst = cand;
                }
            }
        }
    }
}

struct PathScanJob {
    snap: *const PathSnapshot,
    pattern: *const Pattern,
    pre: *const Prefilter,
    filter: Filter,
    limit: usize,
}
unsafe impl Send for PathScanJob {}
unsafe impl Sync for PathScanJob {}

struct PathPoolState {
    gen: u64,
    job: Option<PathScanJob>,
    results: [Vec<ScoredPath>; SCAN_THREADS - 1],
}

/// Persistent 4-thread pool (3 workers + caller) that reuses `nucleo_matcher::Matcher` slabs
/// instead of spawning 12 nucleo threads or reallocating 135 KB matcher buffers per keystroke.
struct PathPool {
    call_lock: Mutex<()>,
    caller_matcher: Mutex<(Matcher, Vec<char>)>,
    state: Arc<(Mutex<PathPoolState>, Condvar)>,
    done: Arc<Barrier>,
}

impl PathPool {
    fn global() -> &'static PathPool {
        static POOL: OnceLock<PathPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let state = Arc::new((
                Mutex::new(PathPoolState {
                    gen: 0,
                    job: None,
                    results: std::array::from_fn(|_| Vec::new()),
                }),
                Condvar::new(),
            ));
            let done = Arc::new(Barrier::new(SCAN_THREADS));
            for slot in 0..(SCAN_THREADS - 1) {
                let st = state.clone();
                let done = done.clone();
                std::thread::Builder::new()
                    .name(format!("path-scan-{}", slot + 1))
                    .spawn(move || {
                        let mut seen = 0u64;
                        let mut matcher = Matcher::new(Config::DEFAULT.match_paths());
                        let mut utf32_buf = Vec::new();
                        let mut heap = BinaryHeap::with_capacity(201);
                        loop {
                            let (snap, pattern, pre, filter, limit) = {
                                let (m, cv) = &*st;
                                let mut g = m.lock().unwrap();
                                while g.gen == seen {
                                    g = cv.wait(g).unwrap();
                                }
                                seen = g.gen;
                                let job = g.job.as_ref().unwrap();
                                (job.snap, job.pattern, job.pre, job.filter, job.limit)
                            };
                            let snap = unsafe { &*snap };
                            let pattern = unsafe { &*pattern };
                            let pre = unsafe { &*pre };
                            let per = snap.count.div_ceil(SCAN_THREADS);
                            let start = (slot + 1) * per;
                            let end = (start + per).min(snap.count);
                            if start < end {
                                scan_range(
                                    snap,
                                    start,
                                    end,
                                    pattern,
                                    pre,
                                    filter,
                                    limit,
                                    &mut matcher,
                                    &mut utf32_buf,
                                    &mut heap,
                                );
                            } else {
                                heap.clear();
                            }
                            {
                                let mut g = st.0.lock().unwrap();
                                g.results[slot].clear();
                                g.results[slot].extend(heap.iter().copied());
                            }
                            done.wait();
                        }
                    })
                    .expect("spawn path scan worker");
            }
            PathPool {
                call_lock: Mutex::new(()),
                caller_matcher: Mutex::new((
                    Matcher::new(Config::DEFAULT.match_paths()),
                    Vec::new(),
                )),
                state,
                done,
            }
        })
    }

    fn run(
        &self,
        snap: &PathSnapshot,
        pattern: &Pattern,
        pre: &Prefilter,
        filter: Filter,
        limit: usize,
    ) -> Vec<ScoredPath> {
        let _call = self.call_lock.lock().unwrap();
        let mut caller = self.caller_matcher.lock().unwrap();
        let (matcher, utf32_buf) = &mut *caller;
        if snap.count <= PARALLEL_PATHS {
            let mut heap = BinaryHeap::with_capacity(limit + 1);
            scan_range(
                snap, 0, snap.count, pattern, pre, filter, limit, matcher, utf32_buf, &mut heap,
            );
            return heap.into_vec();
        }
        {
            let (m, cv) = &*self.state;
            let mut g = m.lock().unwrap();
            g.job = Some(PathScanJob {
                snap: snap as *const PathSnapshot,
                pattern: pattern as *const Pattern,
                pre: pre as *const Prefilter,
                filter,
                limit,
            });
            g.gen += 1;
            cv.notify_all();
        }
        let per = snap.count.div_ceil(SCAN_THREADS);
        let mut heap = BinaryHeap::with_capacity(limit + 1);
        scan_range(
            snap,
            0,
            per.min(snap.count),
            pattern,
            pre,
            filter,
            limit,
            matcher,
            utf32_buf,
            &mut heap,
        );
        self.done.wait();

        let mut g = self.state.0.lock().unwrap();
        g.job = None;
        let mut out = Vec::with_capacity(limit * SCAN_THREADS);
        out.extend(heap.into_vec());
        for part in &mut g.results {
            out.append(part);
        }
        out
    }
}

/// Thread-local walker shard storing raw relative path bytes without per-path heap allocations.
#[derive(Debug)]
struct WalkShard {
    bytes: Vec<u8>,
    lens: Vec<u32>,
    masks: Vec<u32>,
    kinds: Vec<u8>,
}

impl WalkShard {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(1 << 20),
            lens: Vec::with_capacity(16_384),
            masks: Vec::with_capacity(16_384),
            kinds: Vec::with_capacity(16_384),
        }
    }

    fn push(&mut self, home: &Path, path: &Path) {
        let rel = path.strip_prefix(home).unwrap_or(path);
        let raw = rel.as_os_str().as_bytes();
        if raw.is_empty() || raw.len() > u32::MAX as usize {
            return;
        }
        self.bytes.extend_from_slice(raw);
        self.lens.push(raw.len() as u32);
        self.masks.push(path_mask(raw));
        self.kinds.push(kind_of(path) as u8);
    }
}

struct ShardGuard {
    shard: WalkShard,
    all: Arc<Mutex<Vec<WalkShard>>>,
}

impl Drop for ShardGuard {
    fn drop(&mut self) {
        if !self.shard.lens.is_empty() {
            let shard = std::mem::replace(
                &mut self.shard,
                WalkShard {
                    bytes: Vec::new(),
                    lens: Vec::new(),
                    masks: Vec::new(),
                    kinds: Vec::new(),
                },
            );
            self.all.lock().unwrap().push(shard);
        }
    }
}

fn write_shards(shards: &[WalkShard], w: &mut impl Write) -> Result<()> {
    let count: usize = shards.iter().map(|s| s.lens.len()).sum();
    let bytes_len: usize = shards.iter().map(|s| s.bytes.len()).sum();
    ensure!(count <= u32::MAX as usize, "too many paths");
    ensure!(bytes_len <= u32::MAX as usize, "paths arena exceeds 4 GiB");

    w.write_all(&MAGIC)?;
    w.write_all(&(count as u32).to_le_bytes())?;
    w.write_all(&0u32.to_le_bytes())?;
    w.write_all(&(bytes_len as u64).to_le_bytes())?;

    for s in shards {
        let raw =
            unsafe { std::slice::from_raw_parts(s.masks.as_ptr().cast::<u8>(), s.masks.len() * 4) };
        w.write_all(raw)?;
    }

    let mut off = 0u32;
    w.write_all(&off.to_le_bytes())?;
    for s in shards {
        for &len in &s.lens {
            off = off
                .checked_add(len)
                .ok_or_else(|| anyhow::anyhow!("offset overflow"))?;
            w.write_all(&off.to_le_bytes())?;
        }
    }

    for s in shards {
        w.write_all(&s.kinds)?;
    }
    for s in shards {
        w.write_all(&s.bytes)?;
    }
    Ok(())
}

fn build_snapshot_file(shards: &[WalkShard], cache_path: &Path) -> Result<PathSnapshot> {
    if let Some(dir) = cache_path.parent() {
        DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    }
    let tmp = cache_path.with_extension(format!("bin.tmp.{}", std::process::id()));
    {
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        let mut w = BufWriter::with_capacity(256 * 1024, file);
        write_shards(shards, &mut w)?;
        w.flush()?;
    }
    std::fs::rename(&tmp, cache_path)?;
    PathSnapshot::from_backing(Backing::Mmap(Mmap::open(cache_path)?))
}

fn build_snapshot_owned(shards: &[WalkShard]) -> Result<PathSnapshot> {
    let count: usize = shards.iter().map(|s| s.lens.len()).sum();
    let bytes_len: usize = shards.iter().map(|s| s.bytes.len()).sum();
    let total = HEADER_LEN + count * 4 + (count + 1) * 4 + count + bytes_len;
    let mut buf = Vec::with_capacity(total);
    write_shards(shards, &mut buf)?;
    let len = buf.len();
    let mut words = vec![0u64; len.div_ceil(8)];
    unsafe {
        std::ptr::copy_nonoverlapping(buf.as_ptr(), words.as_mut_ptr().cast::<u8>(), len);
    }
    PathSnapshot::from_backing(Backing::Owned(words, len))
}

pub struct PathList {
    snap: RwLock<Arc<PathSnapshot>>,
    cache_path: Option<PathBuf>,
    /// When the last walk finished; `None` until the first one does.
    walked: Mutex<Option<Instant>>,
    walking: AtomicBool,
    home: PathBuf,
}

impl PathList {
    /// In-memory path list for CLI standalone mode (`mmsearch query --db`).
    pub fn new() -> Arc<PathList> {
        Arc::new(PathList {
            snap: RwLock::new(Arc::new(PathSnapshot::empty())),
            cache_path: None,
            walked: Mutex::new(None),
            walking: AtomicBool::new(false),
            home: home(),
        })
    }

    /// Mmap-backed path list for the daemon. Loads any existing cache file immediately.
    pub fn new_cached(cache_path: PathBuf) -> Arc<PathList> {
        let initial = Mmap::open(&cache_path)
            .and_then(|m| PathSnapshot::from_backing(Backing::Mmap(m)))
            .unwrap_or_else(|_| PathSnapshot::empty());
        Arc::new(PathList {
            snap: RwLock::new(Arc::new(initial)),
            cache_path: Some(cache_path),
            walked: Mutex::new(None),
            walking: AtomicBool::new(false),
            home: home(),
        })
    }

    /// Drops resident cache pages from process RSS when idle.
    pub fn release_pages(&self) {
        let snap = self.snap.read().unwrap().clone();
        snap.release_pages();
    }

    /// Prefetches the small bitmask + kind prefix when the overlay opens.
    pub fn prefetch(&self) {
        let snap = self.snap.read().unwrap().clone();
        snap.prefetch_prefilter();
    }

    /// Walks `root` with `tiers::path_walker` in a background thread, if the list is empty
    /// or older than 60 s. The old snapshot stays searchable while the new one builds.
    pub fn refresh(self: &Arc<Self>, root: &Path) {
        let stale = self
            .walked
            .lock()
            .unwrap()
            .is_none_or(|t| t.elapsed() > MAX_AGE);
        if !stale || self.walking.swap(true, AtomicOrdering::AcqRel) {
            return;
        }
        let (this, root) = (self.clone(), root.to_path_buf());
        std::thread::Builder::new()
            .name("path-walk".into())
            .spawn(move || {
                this.walk_into_list(&root);
                *this.walked.lock().unwrap() = Some(Instant::now());
                this.walking.store(false, AtomicOrdering::Release);
            })
            .expect("spawn path-walk");
    }

    fn walk_into_list(&self, root: &Path) {
        let home = self.home.clone();
        let all = Arc::new(Mutex::new(Vec::<WalkShard>::new()));
        let mut b = path_walker(root);
        b.threads(WALK_THREADS);
        b.build_parallel().run(|| {
            let home = home.clone();
            let mut guard = ShardGuard {
                shard: WalkShard::new(),
                all: all.clone(),
            };
            Box::new(move |entry| {
                if let Ok(e) = entry {
                    if e.file_type().is_some_and(|t| !t.is_dir()) {
                        guard.shard.push(&home, e.path());
                    }
                }
                WalkState::Continue
            })
        });
        let shards = Arc::try_unwrap(all).unwrap().into_inner().unwrap();
        let built = match &self.cache_path {
            Some(path) => build_snapshot_file(&shards, path).or_else(|e| {
                tracing::warn!("paths cache write failed, using in-memory fallback: {e:#}");
                build_snapshot_owned(&shards)
            }),
            None => build_snapshot_owned(&shards),
        };
        drop(shards);
        if let Ok(fresh) = built {
            let old = std::mem::replace(&mut *self.snap.write().unwrap(), Arc::new(fresh));
            drop(old);
        }
        trim_heap();
    }

    /// Replaces the list at once, for the CLI query over a database.
    pub fn set(&self, paths: Vec<PathBuf>) {
        let mut shard = WalkShard::new();
        for p in &paths {
            shard.push(&self.home, p);
        }
        if let Ok(fresh) = build_snapshot_owned(&[shard]) {
            *self.snap.write().unwrap() = Arc::new(fresh);
        }
    }

    /// Best matches first, like fzf with `--scheme path`, pre-filtered by `filter`.
    pub fn search(&self, query: &str, filter: Filter, limit: usize) -> Vec<(PathBuf, Kind)> {
        if query.trim().is_empty() || limit == 0 {
            return Vec::new();
        }
        let snap = self.snap.read().unwrap().clone();
        if snap.count == 0 {
            return Vec::new();
        }
        let mut pattern = Pattern::parse(query, CaseMatching::Smart, Normalization::Smart);
        if pattern.atoms.is_empty() {
            return Vec::new();
        }
        let pre = Prefilter::from_pattern(&mut pattern);
        let mut top = PathPool::global().run(&snap, &pattern, &pre, filter, limit);
        // Best first: highest score, then shortest path (highest neg_len), then lowest idx.
        top.sort_unstable();
        top.truncate(limit);

        let offsets = snap.offsets();
        let kinds = snap.kinds();
        let bytes = snap.bytes();
        top.into_iter()
            .map(|ScoredPath { idx, .. }| {
                let raw = &bytes[offsets[idx] as usize..offsets[idx + 1] as usize];
                let rel = Path::new(OsStr::from_bytes(raw));
                (self.home.join(rel), Kind::from_u8(kinds[idx]))
            })
            .collect()
    }
}
