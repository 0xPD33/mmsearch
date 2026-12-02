//! The in-RAM quantized vector matrix and the f16 blob format of the store.

use crate::types::{Filter, Kind};
use half::f16;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::sync::{Arc, Barrier, Condvar, Mutex, OnceLock};

/// Matryoshka cut: the RAM matrix keeps the first DIM of the 768 values, renormalized.
pub const DIM: usize = 512;

/// Rows above which the scan splits across the persistent worker pool.
const PARALLEL_ROWS: usize = 20_000;
const THREADS: usize = 8;

/// One contiguous row-major symmetric i8 matrix, with per-row scale, sum, kind and store ids.
/// Storing i8 halves RAM and memory bandwidth relative to f16 while keeping SQLite at 768d f16.
pub struct VectorIndex {
    data: Vec<i8>,
    scales: Vec<f32>,
    row_sums: Vec<i32>,
    kinds: Vec<Kind>,
    chunk_ids: Vec<i64>,
    file_ids: Vec<i64>,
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

/// Quantized query representations for scalar, AVX2 (i16) and AVX-512 VNNI (u8 shifted by +128).
struct QuantQuery {
    scale: f32,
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

/// Renormalizes `buf` in place and quantizes it to symmetric i8. Returns `(scale, sum_of_q)`.
fn quantize_in_place(buf: &mut [f32; DIM], out: &mut [i8; DIM]) -> (f32, i32) {
    let norm = buf.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        let inv_norm = 1.0 / norm;
        buf.iter_mut().for_each(|x| *x *= inv_norm);
    }
    let max_abs = buf.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    if max_abs == 0.0 {
        out.fill(0);
        return (0.0, 0);
    }
    let scale = max_abs / 127.0;
    let inv = 127.0 / max_abs;
    let mut sum = 0i32;
    for (dst, &v) in out.iter_mut().zip(buf.iter()) {
        let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
        *dst = q;
        sum += q as i32;
    }
    (scale, sum)
}

fn quantize_query(full: &[f32]) -> QuantQuery {
    let mut buf = [0.0f32; DIM];
    let n = full.len().min(DIM);
    buf[..n].copy_from_slice(&full[..n]);
    let mut q_i8 = [0i8; DIM];
    let (scale, _) = quantize_in_place(&mut buf, &mut q_i8);
    let mut q_i16 = [0i16; DIM];
    let mut q_u8 = [0u8; DIM];
    for i in 0..DIM {
        q_i16[i] = q_i8[i] as i16;
        q_u8[i] = (q_i8[i] as i16 + 128) as u8;
    }
    QuantQuery {
        scale,
        q_i8,
        q_i16,
        q_u8,
    }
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

fn scan_range(
    data: &[i8],
    scales: &[f32],
    row_sums: &[i32],
    kinds: &[Kind],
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
    let q_scale = q.scale;
    for idx in start..end {
        if !filter_all && !filter.accepts(kinds[idx]) {
            continue;
        }
        let row = &data[idx * DIM..(idx + 1) * DIM];
        let raw = match simd {
            #[cfg(target_arch = "x86_64")]
            Simd::Avx512Vnni => unsafe { dot_avx512vnni(&q.q_u8, row, row_sums[idx]) },
            #[cfg(target_arch = "x86_64")]
            Simd::Avx2 => unsafe { dot_avx2(&q.q_i16, row) },
            Simd::Scalar => dot_scalar(&q.q_i8, row),
        };
        let s = (raw as f32) * (q_scale * scales[idx]);
        if heap.len() < k {
            heap.push(Scored(s, idx));
        } else if let Some(mut worst) = heap.peek_mut() {
            if s > worst.0 {
                *worst = Scored(s, idx);
            }
        }
    }
}

/// Pointers into the caller's borrowed `VectorIndex` and `QuantQuery`, valid strictly while
/// the caller is blocked at `ScanPool::done`.
struct ScanJob {
    data: *const i8,
    scales: *const f32,
    row_sums: *const i32,
    kinds: *const Kind,
    rows: usize,
    q: *const QuantQuery,
    filter: Filter,
    k: usize,
    simd: Simd,
}
unsafe impl Send for ScanJob {}
unsafe impl Sync for ScanJob {}

struct PoolState {
    gen: u64,
    job: Option<ScanJob>,
    results: [Vec<Scored>; THREADS - 1],
}

/// Persistent worker threads for parallel scans, avoiding OS thread creation on every query.
struct ScanPool {
    /// Serializes callers so `state.job` belongs to one search at a time.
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
                        loop {
                            let (data, scales, row_sums, kinds, rows, q, filter, k, simd) = {
                                let (m, cv) = &*st;
                                let mut g = m.lock().unwrap();
                                while g.gen == seen {
                                    g = cv.wait(g).unwrap();
                                }
                                seen = g.gen;
                                let job = g.job.as_ref().unwrap();
                                (
                                    job.data,
                                    job.scales,
                                    job.row_sums,
                                    job.kinds,
                                    job.rows,
                                    job.q,
                                    job.filter,
                                    job.k,
                                    job.simd,
                                )
                            };
                            let per = rows.div_ceil(THREADS);
                            let start = (slot + 1) * per;
                            let end = (start + per).min(rows);
                            if start < end {
                                // Safety: caller holds `VectorIndex` and `QuantQuery` live until
                                // after `done.wait()` below.
                                unsafe {
                                    scan_range(
                                        std::slice::from_raw_parts(data, rows * DIM),
                                        std::slice::from_raw_parts(scales, rows),
                                        std::slice::from_raw_parts(row_sums, rows),
                                        std::slice::from_raw_parts(kinds, rows),
                                        start,
                                        end,
                                        &*q,
                                        filter,
                                        k,
                                        simd,
                                        &mut heap,
                                    );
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
        index: &VectorIndex,
        q: &QuantQuery,
        filter: Filter,
        k: usize,
        simd: Simd,
    ) -> Vec<Scored> {
        let _call = self.call_lock.lock().unwrap();
        let rows = index.chunk_ids.len();
        {
            let (m, cv) = &*self.state;
            let mut g = m.lock().unwrap();
            g.job = Some(ScanJob {
                data: index.data.as_ptr(),
                scales: index.scales.as_ptr(),
                row_sums: index.row_sums.as_ptr(),
                kinds: index.kinds.as_ptr(),
                rows,
                q: q as *const QuantQuery,
                filter,
                k,
                simd,
            });
            g.gen += 1;
            cv.notify_all();
        }

        // Calling thread scans shard 0 concurrently with the background workers.
        let per = rows.div_ceil(THREADS);
        let mut heap = BinaryHeap::with_capacity(k + 1);
        scan_range(
            &index.data,
            &index.scales,
            &index.row_sums,
            &index.kinds,
            0,
            per.min(rows),
            q,
            filter,
            k,
            simd,
            &mut heap,
        );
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

impl VectorIndex {
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    pub fn with_capacity(rows: usize) -> Self {
        Self {
            data: Vec::with_capacity(rows * DIM),
            scales: Vec::with_capacity(rows),
            row_sums: Vec::with_capacity(rows),
            kinds: Vec::with_capacity(rows),
            chunk_ids: Vec::with_capacity(rows),
            file_ids: Vec::with_capacity(rows),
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
        let (scale, row_sum) = quantize_in_place(buf, &mut q);
        self.data.extend_from_slice(&q);
        self.scales.push(scale);
        self.row_sums.push(row_sum);
        self.kinds.push(kind);
        self.chunk_ids.push(chunk_id);
        self.file_ids.push(file_id);
    }

    pub fn shrink_to_fit(&mut self) {
        self.data.shrink_to_fit();
        self.scales.shrink_to_fit();
        self.row_sums.shrink_to_fit();
        self.kinds.shrink_to_fit();
        self.chunk_ids.shrink_to_fit();
        self.file_ids.shrink_to_fit();
    }

    fn swap_remove_row(&mut self, row: usize) {
        let last = self.chunk_ids.len() - 1;
        if row != last {
            self.data
                .copy_within(last * DIM..(last + 1) * DIM, row * DIM);
        }
        self.data.truncate(last * DIM);
        self.scales.swap_remove(row);
        self.row_sums.swap_remove(row);
        self.kinds.swap_remove(row);
        self.chunk_ids.swap_remove(row);
        self.file_ids.swap_remove(row);
    }

    pub fn remove_file(&mut self, file_id: i64) {
        // Reverse order: swapping in the last row never skips an unchecked element.
        for row in (0..self.file_ids.len()).rev() {
            if self.file_ids[row] == file_id {
                self.swap_remove_row(row);
            }
        }
    }

    pub fn remove_files(&mut self, file_ids: &HashSet<i64>) {
        if file_ids.is_empty() {
            return;
        }
        for row in (0..self.file_ids.len()).rev() {
            if file_ids.contains(&self.file_ids[row]) {
                self.swap_remove_row(row);
            }
        }
    }

    /// The top `k` rows matching `filter` by dot product, best first: (chunk_id, file_id, score).
    pub fn search(&self, query_full: &[f32], filter: Filter, k: usize) -> Vec<(i64, i64, f32)> {
        let rows = self.chunk_ids.len();
        if rows == 0 || k == 0 {
            return Vec::new();
        }
        let q = quantize_query(query_full);
        let simd = simd_level();
        let mut top = if rows > PARALLEL_ROWS {
            ScanPool::global().run(self, &q, filter, k, simd)
        } else {
            let mut heap = BinaryHeap::with_capacity(k + 1);
            scan_range(
                &self.data,
                &self.scales,
                &self.row_sums,
                &self.kinds,
                0,
                rows,
                &q,
                filter,
                k,
                simd,
                &mut heap,
            );
            heap.into_vec()
        };
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
        top.truncate(k);
        top.into_iter()
            .map(|Scored(s, r)| (self.chunk_ids[r], self.file_ids[r], s))
            .collect()
    }
}

impl Default for VectorIndex {
    fn default() -> Self {
        Self::new()
    }
}

/// Appends f16 little-endian bytes for the `chunks.vec` column into `out`.
pub fn write_blob(v: &[f32], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f16::from_f32(x).to_le_bytes());
    }
}
