//! The mmap-backed quantized vector index (512-bit binary prefilter + 512d symmetric i8 rerank)
//! and the f16 blob format of the store.

use crate::config::{trim_heap, Mmap};
use crate::types::{Filter, Kind};
use anyhow::{ensure, Result};
use half::f16;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::fs::{DirBuilder, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier, Condvar, Mutex, OnceLock};

/// Matryoshka cut: the index keeps the first DIM of the 768 values, renormalized.
pub const DIM: usize = 512;
const BIT_WORDS: usize = DIM / 64;

/// Rows above which the scan splits across the persistent worker pool.
const PARALLEL_ROWS: usize = 20_000;
/// Rows above which Stage-1 512-bit binary prefiltering runs before exact i8 reranking.
const BINARY_PREFILTER_ROWS: usize = 24_000;
/// Candidates kept per search from Stage-1 binary scan for exact 512d i8 reranking.
const RERANK_K: usize = 4_096;
const THREADS: usize = 4;

const MAGIC: [u8; 8] = *b"MMVECS01";
const HEADER_LEN: usize = 64;

#[inline]
const fn align64(n: usize) -> usize {
    (n + 63) & !63
}

/// Metadata written to `vectors.bin` header to validate cache freshness against SQLite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheStamp {
    pub count: usize,
    pub vec_gen: u64,
    pub max_chunk_id: i64,
}

/// Read-only mmap'd base matrix. Layout (every section 64-byte aligned for AVX-512):
/// `[header 64B][bits: N*64B][scales: N*4B][row_sums: N*4B][chunk_ids: N*8B][file_ids: N*8B][kinds: N*1B][data: N*512B]`
struct MmapVectors {
    mmap: Mmap,
    stamp: CacheStamp,
    bits_off: usize,
    scales_off: usize,
    row_sums_off: usize,
    chunk_ids_off: usize,
    file_ids_off: usize,
    kinds_off: usize,
    data_off: usize,
}

impl MmapVectors {
    fn open(path: &Path, expected: CacheStamp) -> Result<Self> {
        let mmap = Mmap::open(path)?;
        let raw = mmap.as_bytes();
        ensure!(raw.len() >= HEADER_LEN, "vectors cache too small");
        ensure!(raw[..8] == MAGIC, "bad vectors cache magic");
        let count = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
        let vec_gen = u64::from_le_bytes(raw[16..24].try_into().unwrap());
        let max_chunk_id = i64::from_le_bytes(raw[24..32].try_into().unwrap());
        let dim = u32::from_le_bytes(raw[32..36].try_into().unwrap()) as usize;
        let stamp = CacheStamp {
            count,
            vec_gen,
            max_chunk_id,
        };
        ensure!(dim == DIM && stamp == expected, "vectors cache stale");

        let bits_off = HEADER_LEN;
        let scales_off = align64(bits_off + count * BIT_WORDS * 8);
        let row_sums_off = align64(scales_off + count * 4);
        let chunk_ids_off = align64(row_sums_off + count * 4);
        let file_ids_off = align64(chunk_ids_off + count * 8);
        let kinds_off = align64(file_ids_off + count * 8);
        let data_off = align64(kinds_off + count);
        let total = align64(data_off + count * DIM);
        ensure!(raw.len() == total, "truncated vectors cache");

        Ok(Self {
            mmap,
            stamp,
            bits_off,
            scales_off,
            row_sums_off,
            chunk_ids_off,
            file_ids_off,
            kinds_off,
            data_off,
        })
    }

    #[inline]
    fn len(&self) -> usize {
        self.stamp.count
    }

    #[inline]
    fn bits(&self) -> &[u64] {
        if self.len() == 0 {
            return &[];
        }
        unsafe {
            std::slice::from_raw_parts(
                self.mmap.as_bytes().as_ptr().add(self.bits_off).cast(),
                self.len() * BIT_WORDS,
            )
        }
    }

    #[inline]
    fn scales(&self) -> &[f32] {
        if self.len() == 0 {
            return &[];
        }
        unsafe {
            std::slice::from_raw_parts(
                self.mmap.as_bytes().as_ptr().add(self.scales_off).cast(),
                self.len(),
            )
        }
    }

    #[inline]
    fn row_sums(&self) -> &[i32] {
        if self.len() == 0 {
            return &[];
        }
        unsafe {
            std::slice::from_raw_parts(
                self.mmap.as_bytes().as_ptr().add(self.row_sums_off).cast(),
                self.len(),
            )
        }
    }

    #[inline]
    fn chunk_ids(&self) -> &[i64] {
        if self.len() == 0 {
            return &[];
        }
        unsafe {
            std::slice::from_raw_parts(
                self.mmap.as_bytes().as_ptr().add(self.chunk_ids_off).cast(),
                self.len(),
            )
        }
    }

    #[inline]
    fn file_ids(&self) -> &[i64] {
        if self.len() == 0 {
            return &[];
        }
        unsafe {
            std::slice::from_raw_parts(
                self.mmap.as_bytes().as_ptr().add(self.file_ids_off).cast(),
                self.len(),
            )
        }
    }

    #[inline]
    fn kinds(&self) -> &[u8] {
        if self.len() == 0 {
            return &[];
        }
        &self.mmap.as_bytes()[self.kinds_off..self.kinds_off + self.len()]
    }

    #[inline]
    fn data(&self) -> &[i8] {
        if self.len() == 0 {
            return &[];
        }
        unsafe {
            std::slice::from_raw_parts(
                self.mmap.as_bytes().as_ptr().add(self.data_off).cast(),
                self.len() * DIM,
            )
        }
    }

    fn release_pages(&self) {
        self.mmap.advise_dontneed();
    }

    fn prefetch_prefilter(&self) {
        self.mmap.advise_willneed(0, self.data_off);
    }
}

/// In-memory vector storage (used for live delta rows and standalone CLI fallback).
#[derive(Default)]
struct MemVectors {
    bits: Vec<u64>,
    data: Vec<i8>,
    scales: Vec<f32>,
    row_sums: Vec<i32>,
    kinds: Vec<u8>,
    chunk_ids: Vec<i64>,
    file_ids: Vec<i64>,
}

impl MemVectors {
    fn with_capacity(rows: usize) -> Self {
        Self {
            bits: Vec::with_capacity(rows * BIT_WORDS),
            data: Vec::with_capacity(rows * DIM),
            scales: Vec::with_capacity(rows),
            row_sums: Vec::with_capacity(rows),
            kinds: Vec::with_capacity(rows),
            chunk_ids: Vec::with_capacity(rows),
            file_ids: Vec::with_capacity(rows),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.chunk_ids.len()
    }

    fn push_quantized(
        &mut self,
        chunk_id: i64,
        file_id: i64,
        kind: Kind,
        q: &[i8; DIM],
        bits: &[u64; BIT_WORDS],
        scale: f32,
        row_sum: i32,
    ) {
        self.bits.extend_from_slice(bits);
        self.data.extend_from_slice(q);
        self.scales.push(scale);
        self.row_sums.push(row_sum);
        self.kinds.push(kind as u8);
        self.chunk_ids.push(chunk_id);
        self.file_ids.push(file_id);
    }

    fn swap_remove_row(&mut self, row: usize) {
        let last = self.chunk_ids.len() - 1;
        if row != last {
            self.bits
                .copy_within(last * BIT_WORDS..(last + 1) * BIT_WORDS, row * BIT_WORDS);
            self.data
                .copy_within(last * DIM..(last + 1) * DIM, row * DIM);
        }
        self.bits.truncate(last * BIT_WORDS);
        self.data.truncate(last * DIM);
        self.scales.swap_remove(row);
        self.row_sums.swap_remove(row);
        self.kinds.swap_remove(row);
        self.chunk_ids.swap_remove(row);
        self.file_ids.swap_remove(row);
    }

    fn remove_file(&mut self, file_id: i64) {
        for row in (0..self.file_ids.len()).rev() {
            if self.file_ids[row] == file_id {
                self.swap_remove_row(row);
            }
        }
    }

    fn remove_files(&mut self, file_ids: &HashSet<i64>) {
        if file_ids.is_empty() {
            return;
        }
        for row in (0..self.file_ids.len()).rev() {
            if file_ids.contains(&self.file_ids[row]) {
                self.swap_remove_row(row);
            }
        }
    }

    fn shrink_to_fit(&mut self) {
        self.bits.shrink_to_fit();
        self.data.shrink_to_fit();
        self.scales.shrink_to_fit();
        self.row_sums.shrink_to_fit();
        self.kinds.shrink_to_fit();
        self.chunk_ids.shrink_to_fit();
        self.file_ids.shrink_to_fit();
    }

    fn clear_and_shrink(&mut self) {
        *self = Self::default();
    }
}

/// Quantized vector index: optional zero-anon-RAM mmap base plus a small live delta.
pub struct VectorIndex {
    base: Option<MmapVectors>,
    /// File ids deleted or overwritten since `base` was written.
    deleted_base: HashSet<i64>,
    delta: MemVectors,
    cache_path: Option<PathBuf>,
    dirty: bool,
}

/// A row score that orders as a min-heap entry: the worst score on top.
#[derive(Clone, Copy)]
struct Scored(f32, usize);

impl PartialEq for Scored {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Scored {}
impl PartialOrd for Scored {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Scored {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0)
    }
}

/// A binary Hamming candidate: worst (largest) distance on top of Rust's max-BinaryHeap.
#[derive(Clone, Copy, PartialEq, Eq)]
struct HammingCand(u16, usize);

impl PartialOrd for HammingCand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for HammingCand {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.cmp(&o.0).then_with(|| self.1.cmp(&o.1))
    }
}

/// Quantized query representations for binary prefilter, scalar, AVX2 (i16) and AVX-512 VNNI.
struct QuantQuery {
    scale: f32,
    bits: [u64; BIT_WORDS],
    q_i8: [i8; DIM],
    q_i16: [i16; DIM],
    q_u8: [u8; DIM],
}

#[derive(Clone, Copy)]
enum Simd {
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Scalar,
}

#[derive(Clone, Copy)]
enum PopcntSimd {
    #[cfg(target_arch = "x86_64")]
    Avx512Vpopcnt,
    Scalar,
}

fn simd_level() -> Simd {
    static LEVEL: OnceLock<Simd> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
            {
                return Simd::Avx512Vnni;
            }
            if is_x86_feature_detected!("avx2") {
                return Simd::Avx2;
            }
        }
        Simd::Scalar
    })
}

fn popcnt_simd_level() -> PopcntSimd {
    static LEVEL: OnceLock<PopcntSimd> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vpopcntdq") {
                return PopcntSimd::Avx512Vpopcnt;
            }
        }
        PopcntSimd::Scalar
    })
}

/// Renormalizes `buf` in place, quantizes to symmetric i8, and packs 512 sign bits.
pub(crate) fn quantize_in_place(
    buf: &mut [f32; DIM],
    out: &mut [i8; DIM],
    bits: &mut [u64; BIT_WORDS],
) -> (f32, i32) {
    let norm = buf.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        let inv_norm = 1.0 / norm;
        buf.iter_mut().for_each(|x| *x *= inv_norm);
    }
    let max_abs = buf.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    if max_abs == 0.0 {
        out.fill(0);
        bits.fill(0);
        return (0.0, 0);
    }
    let scale = max_abs / 127.0;
    let inv = 127.0 / max_abs;
    let mut sum = 0i32;
    for (word_idx, (chunk_f, chunk_q)) in buf
        .chunks_exact(64)
        .zip(out.chunks_exact_mut(64))
        .enumerate()
    {
        let mut word = 0u64;
        for (bit_idx, (&v, dst)) in chunk_f.iter().zip(chunk_q.iter_mut()).enumerate() {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            *dst = q;
            sum += q as i32;
            if v >= 0.0 {
                word |= 1u64 << bit_idx;
            }
        }
        bits[word_idx] = word;
    }
    (scale, sum)
}

fn quantize_query(full: &[f32]) -> QuantQuery {
    let mut buf = [0.0f32; DIM];
    let n = full.len().min(DIM);
    buf[..n].copy_from_slice(&full[..n]);
    let mut q_i8 = [0i8; DIM];
    let mut bits = [0u64; BIT_WORDS];
    let (scale, _) = quantize_in_place(&mut buf, &mut q_i8, &mut bits);
    let mut q_i16 = [0i16; DIM];
    let mut q_u8 = [0u8; DIM];
    for i in 0..DIM {
        q_i16[i] = q_i8[i] as i16;
        q_u8[i] = (q_i8[i] as i16 + 128) as u8;
    }
    QuantQuery {
        scale,
        bits,
        q_i8,
        q_i16,
        q_u8,
    }
}

#[inline]
fn hamming_scalar(q: &[u64; BIT_WORDS], row: &[u64]) -> u16 {
    ((q[0] ^ row[0]).count_ones()
        + (q[1] ^ row[1]).count_ones()
        + (q[2] ^ row[2]).count_ones()
        + (q[3] ^ row[3]).count_ones()
        + (q[4] ^ row[4]).count_ones()
        + (q[5] ^ row[5]).count_ones()
        + (q[6] ^ row[6]).count_ones()
        + (q[7] ^ row[7]).count_ones()) as u16
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn hamming_avx512(q: &[u64; BIT_WORDS], row: &[u64]) -> u16 {
    use std::arch::x86_64::*;
    let qv = _mm512_loadu_si512(q.as_ptr().cast());
    let rv = _mm512_loadu_si512(row.as_ptr().cast());
    let pop = _mm512_popcnt_epi64(_mm512_xor_si512(qv, rv));
    _mm512_reduce_add_epi64(pop) as u16
}

#[inline]
fn dot_scalar(q: &[i8; DIM], row: &[i8]) -> i32 {
    let mut acc = [0i32; 4];
    for (r, q) in row.chunks_exact(4).zip(q.chunks_exact(4)) {
        acc[0] += r[0] as i32 * q[0] as i32;
        acc[1] += r[1] as i32 * q[1] as i32;
        acc[2] += r[2] as i32 * q[2] as i32;
        acc[3] += r[3] as i32 * q[3] as i32;
    }
    acc[0] + acc[1] + acc[2] + acc[3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(q_i16: &[i16; DIM], row: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let qp = q_i16.as_ptr();
    let rp = row.as_ptr();
    let mut i = 0;
    while i < DIM {
        let r0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rp.add(i).cast()));
        let q0 = _mm256_loadu_si256(qp.add(i).cast());
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(r0, q0));
        let r1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rp.add(i + 16).cast()));
        let q1 = _mm256_loadu_si256(qp.add(i + 16).cast());
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(r1, q1));
        i += 32;
    }
    let sum = _mm256_add_epi32(acc0, acc1);
    let hi = _mm256_extracti128_si256(sum, 1);
    let lo = _mm256_castsi256_si128(sum);
    let s128 = _mm_add_epi32(lo, hi);
    let s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
    let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 1));
    _mm_cvtsi128_si32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_avx512vnni(q_u8: &[u8; DIM], row: &[i8], row_sum: i32) -> i32 {
    use std::arch::x86_64::*;
    // sum((q + 128) * r) - 128 * sum(r) == sum(q * r) with exact i32 accumulation.
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let qp = q_u8.as_ptr();
    let rp = row.as_ptr();
    let mut i = 0;
    while i < DIM {
        let q0 = _mm512_loadu_si512(qp.add(i).cast());
        let r0 = _mm512_loadu_si512(rp.add(i).cast());
        acc0 = _mm512_dpbusd_epi32(acc0, q0, r0);
        let q1 = _mm512_loadu_si512(qp.add(i + 64).cast());
        let r1 = _mm512_loadu_si512(rp.add(i + 64).cast());
        acc1 = _mm512_dpbusd_epi32(acc1, q1, r1);
        i += 128;
    }
    let sum = _mm512_add_epi32(acc0, acc1);
    _mm512_reduce_add_epi32(sum) - row_sum * 128
}

#[inline]
fn exact_score(q: &QuantQuery, row: &[i8], row_sum: i32, scale: f32, simd: Simd) -> f32 {
    let raw = match simd {
        #[cfg(target_arch = "x86_64")]
        Simd::Avx512Vnni => unsafe { dot_avx512vnni(&q.q_u8, row, row_sum) },
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => unsafe { dot_avx2(&q.q_i16, row) },
        Simd::Scalar => dot_scalar(&q.q_i8, row),
    };
    (raw as f32) * (q.scale * scale)
}

fn scan_exact_range(
    data: &[i8],
    scales: &[f32],
    row_sums: &[i32],
    kinds: &[u8],
    file_ids: &[i64],
    deleted: Option<&HashSet<i64>>,
    start: usize,
    end: usize,
    q: &QuantQuery,
    filter: Filter,
    k: usize,
    simd: Simd,
    heap: &mut BinaryHeap<Scored>,
) {
    heap.clear();
    if heap.capacity() < k + 1 {
        heap.reserve(k + 1 - heap.capacity());
    }
    let filter_all = filter == Filter::All;
    for idx in start..end {
        if !filter_all && !filter.accepts(Kind::from_u8(kinds[idx])) {
            continue;
        }
        if let Some(del) = deleted {
            if del.contains(&file_ids[idx]) {
                continue;
            }
        }
        let row = &data[idx * DIM..(idx + 1) * DIM];
        let s = exact_score(q, row, row_sums[idx], scales[idx], simd);
        if heap.len() < k {
            heap.push(Scored(s, idx));
        } else if let Some(mut worst) = heap.peek_mut() {
            if s > worst.0 {
                *worst = Scored(s, idx);
            }
        }
    }
}

fn scan_binary_range(
    bits: &[u64],
    kinds: &[u8],
    file_ids: &[i64],
    deleted: Option<&HashSet<i64>>,
    start: usize,
    end: usize,
    q_bits: &[u64; BIT_WORDS],
    filter: Filter,
    rerank_k: usize,
    pop_simd: PopcntSimd,
    heap: &mut BinaryHeap<HammingCand>,
) {
    heap.clear();
    if heap.capacity() < rerank_k + 1 {
        heap.reserve(rerank_k + 1 - heap.capacity());
    }
    let filter_all = filter == Filter::All;
    let mut worst_dist = u16::MAX;
    for idx in start..end {
        if !filter_all && !filter.accepts(Kind::from_u8(kinds[idx])) {
            continue;
        }
        if let Some(del) = deleted {
            if del.contains(&file_ids[idx]) {
                continue;
            }
        }
        let row = &bits[idx * BIT_WORDS..(idx + 1) * BIT_WORDS];
        let d = match pop_simd {
            #[cfg(target_arch = "x86_64")]
            PopcntSimd::Avx512Vpopcnt => unsafe { hamming_avx512(q_bits, row) },
            PopcntSimd::Scalar => hamming_scalar(q_bits, row),
        };
        if heap.len() < rerank_k {
            heap.push(HammingCand(d, idx));
            if heap.len() == rerank_k {
                worst_dist = heap.peek().unwrap().0;
            }
        } else if d < worst_dist {
            if let Some(mut top) = heap.peek_mut() {
                *top = HammingCand(d, idx);
            }
            worst_dist = heap.peek().unwrap().0;
        }
    }
}

/// Pointers into the caller's borrowed slices, valid strictly while the caller waits at `done`.
struct ScanJob {
    bits: *const u64,
    data: *const i8,
    scales: *const f32,
    row_sums: *const i32,
    kinds: *const u8,
    file_ids: *const i64,
    deleted: *const HashSet<i64>,
    rows: usize,
    q: *const QuantQuery,
    filter: Filter,
    k: usize,
    rerank_k: usize,
    use_binary: bool,
    simd: Simd,
    pop_simd: PopcntSimd,
}
unsafe impl Send for ScanJob {}
unsafe impl Sync for ScanJob {}

struct PoolState {
    gen: u64,
    job: Option<ScanJob>,
    results: [Vec<Scored>; THREADS - 1],
}

/// Persistent 4-thread pool (3 workers + caller) for parallel scans.
struct ScanPool {
    call_lock: Mutex<()>,
    state: Arc<(Mutex<PoolState>, Condvar)>,
    done: Arc<Barrier>,
}

impl ScanPool {
    fn global() -> &'static ScanPool {
        static POOL: OnceLock<ScanPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let state = Arc::new((
                Mutex::new(PoolState {
                    gen: 0,
                    job: None,
                    results: std::array::from_fn(|_| Vec::new()),
                }),
                Condvar::new(),
            ));
            let done = Arc::new(Barrier::new(THREADS));
            for slot in 0..(THREADS - 1) {
                let st = state.clone();
                let done = done.clone();
                std::thread::Builder::new()
                    .name(format!("vec-scan-{}", slot + 1))
                    .spawn(move || {
                        let mut seen = 0u64;
                        let mut heap = BinaryHeap::with_capacity(201);
                        let mut bheap = BinaryHeap::with_capacity(RERANK_K / THREADS + 64);
                        loop {
                            let job = {
                                let (m, cv) = &*st;
                                let mut g = m.lock().unwrap();
                                while g.gen == seen {
                                    g = cv.wait(g).unwrap();
                                }
                                seen = g.gen;
                                let j = g.job.as_ref().unwrap();
                                (
                                    j.bits,
                                    j.data,
                                    j.scales,
                                    j.row_sums,
                                    j.kinds,
                                    j.file_ids,
                                    j.deleted,
                                    j.rows,
                                    j.q,
                                    j.filter,
                                    j.k,
                                    j.rerank_k,
                                    j.use_binary,
                                    j.simd,
                                    j.pop_simd,
                                )
                            };
                            let (
                                bits,
                                data,
                                scales,
                                row_sums,
                                kinds,
                                file_ids,
                                deleted,
                                rows,
                                q,
                                filter,
                                k,
                                rerank_k,
                                use_binary,
                                simd,
                                pop_simd,
                            ) = job;
                            let per = rows.div_ceil(THREADS);
                            let start = (slot + 1) * per;
                            let end = (start + per).min(rows);
                            if start < end {
                                unsafe {
                                    let del = if deleted.is_null() {
                                        None
                                    } else {
                                        Some(&*deleted)
                                    };
                                    let data_s = std::slice::from_raw_parts(data, rows * DIM);
                                    let scales_s = std::slice::from_raw_parts(scales, rows);
                                    let sums_s = std::slice::from_raw_parts(row_sums, rows);
                                    let kinds_s = std::slice::from_raw_parts(kinds, rows);
                                    let fids_s = std::slice::from_raw_parts(file_ids, rows);
                                    let q_ref = &*q;
                                    if use_binary {
                                        let bits_s =
                                            std::slice::from_raw_parts(bits, rows * BIT_WORDS);
                                        scan_binary_range(
                                            bits_s,
                                            kinds_s,
                                            fids_s,
                                            del,
                                            start,
                                            end,
                                            &q_ref.bits,
                                            filter,
                                            rerank_k,
                                            pop_simd,
                                            &mut bheap,
                                        );
                                        rerank_candidates(
                                            &bheap, data_s, scales_s, sums_s, q_ref, k, simd,
                                            &mut heap,
                                        );
                                    } else {
                                        scan_exact_range(
                                            data_s, scales_s, sums_s, kinds_s, fids_s, del, start,
                                            end, q_ref, filter, k, simd, &mut heap,
                                        );
                                    }
                                }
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
                    .expect("spawn vector scan worker");
            }
            ScanPool {
                call_lock: Mutex::new(()),
                state,
                done,
            }
        })
    }

    fn run(
        &self,
        bits: &[u64],
        data: &[i8],
        scales: &[f32],
        row_sums: &[i32],
        kinds: &[u8],
        file_ids: &[i64],
        deleted: Option<&HashSet<i64>>,
        q: &QuantQuery,
        filter: Filter,
        k: usize,
        simd: Simd,
        pop_simd: PopcntSimd,
    ) -> Vec<Scored> {
        let _call = self.call_lock.lock().unwrap();
        let rows = file_ids.len();
        let use_binary = rows >= BINARY_PREFILTER_ROWS;
        // Each shard keeps a generous slice of RERANK_K candidates so global recall stays high.
        let shard_rerank = (RERANK_K / THREADS).max(k * 4);
        {
            let (m, cv) = &*self.state;
            let mut g = m.lock().unwrap();
            g.job = Some(ScanJob {
                bits: bits.as_ptr(),
                data: data.as_ptr(),
                scales: scales.as_ptr(),
                row_sums: row_sums.as_ptr(),
                kinds: kinds.as_ptr(),
                file_ids: file_ids.as_ptr(),
                deleted: deleted.map_or(std::ptr::null(), |d| d as *const HashSet<i64>),
                rows,
                q: q as *const QuantQuery,
                filter,
                k,
                rerank_k: shard_rerank,
                use_binary,
                simd,
                pop_simd,
            });
            g.gen += 1;
            cv.notify_all();
        }

        let per = rows.div_ceil(THREADS);
        let mut heap = BinaryHeap::with_capacity(k + 1);
        if use_binary {
            let mut bheap = BinaryHeap::with_capacity(shard_rerank + 1);
            scan_binary_range(
                bits,
                kinds,
                file_ids,
                deleted,
                0,
                per.min(rows),
                &q.bits,
                filter,
                shard_rerank,
                pop_simd,
                &mut bheap,
            );
            rerank_candidates(&bheap, data, scales, row_sums, q, k, simd, &mut heap);
        } else {
            scan_exact_range(
                data,
                scales,
                row_sums,
                kinds,
                file_ids,
                deleted,
                0,
                per.min(rows),
                q,
                filter,
                k,
                simd,
                &mut heap,
            );
        }
        self.done.wait();

        let mut g = self.state.0.lock().unwrap();
        g.job = None;
        let mut out = Vec::with_capacity(k * THREADS);
        out.extend(heap.into_vec());
        for part in &mut g.results {
            out.append(part);
        }
        out
    }
}

fn rerank_candidates(
    bheap: &BinaryHeap<HammingCand>,
    data: &[i8],
    scales: &[f32],
    row_sums: &[i32],
    q: &QuantQuery,
    k: usize,
    simd: Simd,
    heap: &mut BinaryHeap<Scored>,
) {
    heap.clear();
    if heap.capacity() < k + 1 {
        heap.reserve(k + 1 - heap.capacity());
    }
    for &HammingCand(_, idx) in bheap.iter() {
        let row = &data[idx * DIM..(idx + 1) * DIM];
        let s = exact_score(q, row, row_sums[idx], scales[idx], simd);
        if heap.len() < k {
            heap.push(Scored(s, idx));
        } else if let Some(mut worst) = heap.peek_mut() {
            if s > worst.0 {
                *worst = Scored(s, idx);
            }
        }
    }
}

/// Writes `vectors.bin` atomically from parallel slices (used by both startup cache build and compaction).
fn write_cache_file(
    path: &Path,
    stamp: CacheStamp,
    bits: &[u64],
    scales: &[f32],
    row_sums: &[i32],
    chunk_ids: &[i64],
    file_ids: &[i64],
    kinds: &[u8],
    data: &[i8],
) -> Result<()> {
    if let Some(dir) = path.parent() {
        DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    }
    let tmp = path.with_extension(format!("vectors.tmp.{}", std::process::id()));
    {
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        let mut w = BufWriter::with_capacity(512 * 1024, file);
        let pad_zero = [0u8; 64];
        let write_padded = |w: &mut BufWriter<std::fs::File>, bytes: &[u8]| -> Result<()> {
            w.write_all(bytes)?;
            let rem = bytes.len() & 63;
            if rem != 0 {
                w.write_all(&pad_zero[..64 - rem])?;
            }
            Ok(())
        };

        let mut hdr = [0u8; HEADER_LEN];
        hdr[0..8].copy_from_slice(&MAGIC);
        hdr[8..16].copy_from_slice(&(stamp.count as u64).to_le_bytes());
        hdr[16..24].copy_from_slice(&stamp.vec_gen.to_le_bytes());
        hdr[24..32].copy_from_slice(&stamp.max_chunk_id.to_le_bytes());
        hdr[32..36].copy_from_slice(&(DIM as u32).to_le_bytes());
        w.write_all(&hdr)?;

        unsafe {
            write_padded(
                &mut w,
                std::slice::from_raw_parts(bits.as_ptr().cast(), bits.len() * 8),
            )?;
            write_padded(
                &mut w,
                std::slice::from_raw_parts(scales.as_ptr().cast(), scales.len() * 4),
            )?;
            write_padded(
                &mut w,
                std::slice::from_raw_parts(row_sums.as_ptr().cast(), row_sums.len() * 4),
            )?;
            write_padded(
                &mut w,
                std::slice::from_raw_parts(chunk_ids.as_ptr().cast(), chunk_ids.len() * 8),
            )?;
            write_padded(
                &mut w,
                std::slice::from_raw_parts(file_ids.as_ptr().cast(), file_ids.len() * 8),
            )?;
            write_padded(&mut w, kinds)?;
            write_padded(
                &mut w,
                std::slice::from_raw_parts(data.as_ptr().cast(), data.len()),
            )?;
        }
        w.flush()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

impl VectorIndex {
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    pub fn with_capacity(rows: usize) -> Self {
        Self {
            base: None,
            deleted_base: HashSet::new(),
            delta: MemVectors::with_capacity(rows),
            cache_path: None,
            dirty: false,
        }
    }

    /// Tries to open an existing `vectors.bin` cache whose stamp matches SQLite.
    pub fn open_cache(cache_path: PathBuf, expected: CacheStamp) -> Result<Self> {
        let base = MmapVectors::open(&cache_path, expected)?;
        Ok(Self {
            base: Some(base),
            deleted_base: HashSet::new(),
            delta: MemVectors::default(),
            cache_path: Some(cache_path),
            dirty: false,
        })
    }

    /// Attaches a cache path and writes the current in-memory rows to `vectors.bin`, then switches
    /// to mmap backing so the large matrix drops out of anonymous heap RAM immediately.
    pub fn persist_and_mmap(&mut self, cache_path: PathBuf, stamp: CacheStamp) -> Result<()> {
        write_cache_file(
            &cache_path,
            stamp,
            &self.delta.bits,
            &self.delta.scales,
            &self.delta.row_sums,
            &self.delta.chunk_ids,
            &self.delta.file_ids,
            &self.delta.kinds,
            &self.delta.data,
        )?;
        let base = MmapVectors::open(&cache_path, stamp)?;
        self.base = Some(base);
        self.deleted_base.clear();
        self.deleted_base.shrink_to_fit();
        self.delta.clear_and_shrink();
        self.cache_path = Some(cache_path);
        self.dirty = false;
        trim_heap();
        Ok(())
    }

    /// Compacts `base` (minus deleted rows) + `delta` into a fresh `vectors.bin` by streaming
    /// directly to disk (512 KB buffer, zero full-matrix heap copy).
    pub fn flush_cache(&mut self, stamp: CacheStamp) -> Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let Some(cache_path) = self.cache_path.clone() else {
            return Ok(());
        };
        let keep_base = self.base.as_ref().map_or(0, |b| {
            if self.deleted_base.is_empty() {
                b.len()
            } else {
                b.file_ids()
                    .iter()
                    .filter(|id| !self.deleted_base.contains(id))
                    .count()
            }
        });
        let actual_stamp = CacheStamp {
            count: keep_base + self.delta.len(),
            vec_gen: stamp.vec_gen,
            max_chunk_id: stamp.max_chunk_id,
        };
        if let Some(dir) = cache_path.parent() {
            DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
        }
        let tmp = cache_path.with_extension(format!("vectors.tmp.{}", std::process::id()));
        {
            let file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp)?;
            let mut w = BufWriter::with_capacity(512 * 1024, file);
            let pad_zero = [0u8; 64];
            let finish_pad = |w: &mut BufWriter<std::fs::File>, written: usize| -> Result<()> {
                let rem = written & 63;
                if rem != 0 {
                    w.write_all(&pad_zero[..64 - rem])?;
                }
                Ok(())
            };

            let mut hdr = [0u8; HEADER_LEN];
            hdr[0..8].copy_from_slice(&MAGIC);
            hdr[8..16].copy_from_slice(&(actual_stamp.count as u64).to_le_bytes());
            hdr[16..24].copy_from_slice(&actual_stamp.vec_gen.to_le_bytes());
            hdr[24..32].copy_from_slice(&actual_stamp.max_chunk_id.to_le_bytes());
            hdr[32..36].copy_from_slice(&(DIM as u32).to_le_bytes());
            w.write_all(&hdr)?;

            let no_del = self.deleted_base.is_empty();
            let base_fids = self.base.as_ref().map(MmapVectors::file_ids);

            // Helper macro-style closure for streaming one fixed-stride section from base + delta.
            macro_rules! write_section {
                ($base_bytes:expr, $delta_bytes:expr, $stride:expr) => {{
                    let mut written = 0usize;
                    if let (Some(bb), Some(fids)) = ($base_bytes, base_fids) {
                        if no_del {
                            w.write_all(bb)?;
                            written += bb.len();
                        } else {
                            for (i, &fid) in fids.iter().enumerate() {
                                if !self.deleted_base.contains(&fid) {
                                    let s = i * $stride;
                                    w.write_all(&bb[s..s + $stride])?;
                                    written += $stride;
                                }
                            }
                        }
                    }
                    let db: &[u8] = $delta_bytes;
                    w.write_all(db)?;
                    written += db.len();
                    finish_pad(&mut w, written)?;
                }};
            }

            unsafe {
                write_section!(
                    self.base.as_ref().map(|b| std::slice::from_raw_parts(
                        b.bits().as_ptr().cast(),
                        b.bits().len() * 8
                    )),
                    std::slice::from_raw_parts(
                        self.delta.bits.as_ptr().cast(),
                        self.delta.bits.len() * 8
                    ),
                    BIT_WORDS * 8
                );
                write_section!(
                    self.base.as_ref().map(|b| std::slice::from_raw_parts(
                        b.scales().as_ptr().cast(),
                        b.scales().len() * 4
                    )),
                    std::slice::from_raw_parts(
                        self.delta.scales.as_ptr().cast(),
                        self.delta.scales.len() * 4
                    ),
                    4
                );
                write_section!(
                    self.base.as_ref().map(|b| std::slice::from_raw_parts(
                        b.row_sums().as_ptr().cast(),
                        b.row_sums().len() * 4
                    )),
                    std::slice::from_raw_parts(
                        self.delta.row_sums.as_ptr().cast(),
                        self.delta.row_sums.len() * 4
                    ),
                    4
                );
                write_section!(
                    self.base.as_ref().map(|b| std::slice::from_raw_parts(
                        b.chunk_ids().as_ptr().cast(),
                        b.chunk_ids().len() * 8
                    )),
                    std::slice::from_raw_parts(
                        self.delta.chunk_ids.as_ptr().cast(),
                        self.delta.chunk_ids.len() * 8
                    ),
                    8
                );
                write_section!(
                    self.base.as_ref().map(|b| std::slice::from_raw_parts(
                        b.file_ids().as_ptr().cast(),
                        b.file_ids().len() * 8
                    )),
                    std::slice::from_raw_parts(
                        self.delta.file_ids.as_ptr().cast(),
                        self.delta.file_ids.len() * 8
                    ),
                    8
                );
                write_section!(
                    self.base.as_ref().map(MmapVectors::kinds),
                    self.delta.kinds.as_slice(),
                    1
                );
                write_section!(
                    self.base.as_ref().map(|b| std::slice::from_raw_parts(
                        b.data().as_ptr().cast(),
                        b.data().len()
                    )),
                    std::slice::from_raw_parts(
                        self.delta.data.as_ptr().cast(),
                        self.delta.data.len()
                    ),
                    DIM
                );
            }
            w.flush()?;
        }
        std::fs::rename(&tmp, &cache_path)?;
        self.base = Some(MmapVectors::open(&cache_path, actual_stamp)?);
        self.deleted_base.clear();
        self.deleted_base.shrink_to_fit();
        self.delta.clear_and_shrink();
        self.dirty = false;
        trim_heap();
        Ok(())
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn delta_len(&self) -> usize {
        self.delta.len() + self.deleted_base.len()
    }

    /// Releases clean mmap pages from process RSS when idle.
    pub fn release_pages(&self) {
        if let Some(b) = &self.base {
            b.release_pages();
        }
    }

    /// Prefetches the compact Stage-1 binary + metadata section when the overlay opens.
    pub fn prefetch(&self) {
        if let Some(b) = &self.base {
            b.prefetch_prefilter();
        }
    }

    /// `full` is a unit vector of any length >= DIM. The index cuts, renormalizes and quantizes it.
    pub fn insert(&mut self, chunk_id: i64, file_id: i64, kind: Kind, full: &[f32]) {
        let mut buf = [0.0f32; DIM];
        let n = full.len().min(DIM);
        buf[..n].copy_from_slice(&full[..n]);
        self.push_buf(chunk_id, file_id, kind, &mut buf);
    }

    /// Inserts directly from a SQLite f16 little-endian blob without intermediate heap allocations.
    pub fn insert_blob(&mut self, chunk_id: i64, file_id: i64, kind: Kind, blob: &[u8]) {
        let mut buf = [0.0f32; DIM];
        for (dst, bytes) in buf.iter_mut().zip(blob.chunks_exact(2)) {
            *dst = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
        }
        self.push_buf(chunk_id, file_id, kind, &mut buf);
    }

    fn push_buf(&mut self, chunk_id: i64, file_id: i64, kind: Kind, buf: &mut [f32; DIM]) {
        let mut q = [0i8; DIM];
        let mut bits = [0u64; BIT_WORDS];
        let (scale, row_sum) = quantize_in_place(buf, &mut q, &mut bits);
        self.delta
            .push_quantized(chunk_id, file_id, kind, &q, &bits, scale, row_sum);
        self.dirty = true;
    }

    pub fn shrink_to_fit(&mut self) {
        self.delta.shrink_to_fit();
    }

    pub fn remove_file(&mut self, file_id: i64) {
        if self.base.is_some() {
            self.deleted_base.insert(file_id);
        }
        self.delta.remove_file(file_id);
        self.dirty = true;
    }

    pub fn remove_files(&mut self, file_ids: &HashSet<i64>) {
        if file_ids.is_empty() {
            return;
        }
        if self.base.is_some() {
            self.deleted_base.extend(file_ids.iter().copied());
        }
        self.delta.remove_files(file_ids);
        self.dirty = true;
    }

    /// The top `k` rows matching `filter` by dot product, best first: (chunk_id, file_id, score).
    pub fn search(&self, query_full: &[f32], filter: Filter, k: usize) -> Vec<(i64, i64, f32)> {
        if k == 0 {
            return Vec::new();
        }
        let base_rows = self.base.as_ref().map_or(0, MmapVectors::len);
        let delta_rows = self.delta.len();
        if base_rows == 0 && delta_rows == 0 {
            return Vec::new();
        }

        let q = quantize_query(query_full);
        let simd = simd_level();
        let pop_simd = popcnt_simd_level();
        let mut out: Vec<(i64, i64, f32)> = Vec::with_capacity(k * 2);

        if let Some(b) = &self.base {
            if b.len() > 0 {
                let del = (!self.deleted_base.is_empty()).then_some(&self.deleted_base);
                let scored = if b.len() > PARALLEL_ROWS {
                    ScanPool::global().run(
                        b.bits(),
                        b.data(),
                        b.scales(),
                        b.row_sums(),
                        b.kinds(),
                        b.file_ids(),
                        del,
                        &q,
                        filter,
                        k,
                        simd,
                        pop_simd,
                    )
                } else {
                    let mut heap = BinaryHeap::with_capacity(k + 1);
                    scan_exact_range(
                        b.data(),
                        b.scales(),
                        b.row_sums(),
                        b.kinds(),
                        b.file_ids(),
                        del,
                        0,
                        b.len(),
                        &q,
                        filter,
                        k,
                        simd,
                        &mut heap,
                    );
                    heap.into_vec()
                };
                let cids = b.chunk_ids();
                let fids = b.file_ids();
                out.extend(scored.into_iter().map(|Scored(s, r)| (cids[r], fids[r], s)));
            }
        }

        if delta_rows > 0 {
            let scored = if delta_rows > PARALLEL_ROWS {
                ScanPool::global().run(
                    &self.delta.bits,
                    &self.delta.data,
                    &self.delta.scales,
                    &self.delta.row_sums,
                    &self.delta.kinds,
                    &self.delta.file_ids,
                    None,
                    &q,
                    filter,
                    k,
                    simd,
                    pop_simd,
                )
            } else {
                let mut heap = BinaryHeap::with_capacity(k + 1);
                scan_exact_range(
                    &self.delta.data,
                    &self.delta.scales,
                    &self.delta.row_sums,
                    &self.delta.kinds,
                    &self.delta.file_ids,
                    None,
                    0,
                    delta_rows,
                    &q,
                    filter,
                    k,
                    simd,
                    &mut heap,
                );
                heap.into_vec()
            };
            out.extend(
                scored
                    .into_iter()
                    .map(|Scored(s, r)| (self.delta.chunk_ids[r], self.delta.file_ids[r], s)),
            );
        }

        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        out.truncate(k);
        out
    }
}

impl Default for VectorIndex {
    fn default() -> Self {
        Self::new()
    }
}

/// Appends f16 little-endian bytes for the `vectors.vec` column into `out`.
pub fn write_blob(v: &[f32], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f16::from_f32(x).to_le_bytes());
    }
}
