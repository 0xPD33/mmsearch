//! EmbeddingGemma 2 through llama.cpp and mtmd, over the raw C API.

use anyhow::{bail, ensure, Context, Result};
use llama_cpp_sys_2 as sys;
use std::ffi::{CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;

/// The maximum context window across all modalities.
pub const N_CTX: u32 = 8192;
/// Default context size: covers text queries, text/code/PDF chunks, images and 30 s voice clips
/// while using ~64x less attention/per-layer scratch VRAM and pinned host RAM than 8192.
const DEFAULT_CTX: u32 = 1024;
/// Intermediate context bucket for 8-frame videos (~2400 tokens) without allocating the 8192 graph.
const MID_CTX: u32 = 3072;
const IMAGE_TOKENS: i32 = 280;
/// Batches up to 4 images or video frames into one `mtmd_batch_encode` GPU pass.
const MTMD_BATCH_MAX_TOKENS: i32 = 1280;
/// Each input runs in its own `llama_process` call: bidirectional attention is O(N^2), so
/// packing sequences together increases both compute and scratch RAM.
const MAX_SEQ: u32 = 1;

/// The model id that the store records; a change rebuilds the index.
pub const MODEL_ID: &str = "embeddinggemma-2-Q8_0";

/// One media item for [`Embedder::embed`].
#[derive(Clone)]
pub enum Media {
    /// A file that mtmd decodes: jpg, png, bmp, gif, wav, mp3, flac.
    File(PathBuf),
    /// Packed 8-bit RGB pixels.
    Rgb {
        width: u32,
        height: u32,
        data: Vec<u8>,
    },
    /// Mono f32 samples at 16 kHz.
    Audio(Vec<f32>),
}

impl Media {
    pub fn from_image(img: &image::RgbImage) -> Media {
        Media::Rgb {
            width: img.width(),
            height: img.height(),
            data: img.as_raw().clone(),
        }
    }

    /// Takes ownership of an `RgbImage` buffer without copying pixels.
    pub fn from_rgb_image(img: image::RgbImage) -> Media {
        let (width, height) = img.dimensions();
        Media::Rgb {
            width,
            height,
            data: img.into_raw(),
        }
    }
}

pub struct Embedder {
    model: *mut sys::llama_model,
    ctx: *mut sys::llama_context,
    ctx_size: u32,
    /// Loaded lazily only when media (image, video, audio) is embedded.
    mctx: *mut sys::mtmd_context,
    mmproj_path: PathBuf,
    /// Reused across calls via `llama_batch_ext_clear` to avoid repeated host allocations.
    batch: *mut sys::llama_batch_ext,
    /// Reusable token buffer for text-only inputs.
    tok_buf: Vec<sys::llama_token>,
    /// False when llama.cpp finds no GPU, for example without a Vulkan driver.
    pub gpu: bool,
}

impl Embedder {
    pub fn load(model_path: &Path, mmproj_path: &Path) -> Result<Self> {
        let model_c = c_path(model_path)?;
        // Drop frees whatever is non-null if a later step fails.
        let mut this = Self {
            model: ptr::null_mut(),
            ctx: ptr::null_mut(),
            ctx_size: 0,
            mctx: ptr::null_mut(),
            mmproj_path: mmproj_path.to_path_buf(),
            batch: ptr::null_mut(),
            tok_buf: Vec::new(),
            gpu: false,
        };
        unsafe {
            sys::llama_log_set(Some(log), ptr::null_mut());
            sys::mtmd_helper_log_set(Some(log), ptr::null_mut());
            sys::llama_backend_init();
            this.gpu = sys::llama_supports_gpu_offload();
            if !this.gpu {
                tracing::warn!("llama.cpp found no GPU; the model runs on the CPU");
            }

            let mut mp = sys::llama_model_default_params();
            mp.n_gpu_layers = 999;
            this.model = sys::llama_model_load_from_file(model_c.as_ptr(), mp);
            ensure!(
                !this.model.is_null(),
                "cannot load {}",
                model_path.display()
            );
        }
        this.resize_ctx(DEFAULT_CTX)?;
        Ok(this)
    }

    pub fn has_media_loaded(&self) -> bool {
        !self.mctx.is_null()
    }

    /// Frees the multimodal projector (`mmproj`) while keeping the compact text model warm.
    pub fn unload_media(&mut self) {
        if !self.mctx.is_null() {
            unsafe { sys::mtmd_free(self.mctx) };
            self.mctx = ptr::null_mut();
        }
    }

    pub fn is_ctx_oversized(&self) -> bool {
        self.ctx_size > DEFAULT_CTX
    }

    /// Shrinks an expanded context back to `DEFAULT_CTX` to return compute VRAM and host RAM.
    pub fn shrink_ctx(&mut self) -> Result<()> {
        if self.ctx_size > DEFAULT_CTX {
            self.resize_ctx(DEFAULT_CTX)?;
        }
        Ok(())
    }

    fn ensure_mtmd(&mut self) -> Result<()> {
        if !self.mctx.is_null() {
            return Ok(());
        }
        let mmproj_c = c_path(&self.mmproj_path)?;
        unsafe {
            let mut mparams = sys::mtmd_context_params_default();
            mparams.use_gpu = true;
            mparams.print_timings = false;
            mparams.warmup = false;
            // The HF processor scales every image to fill max_soft_tokens. llama.cpp only
            // downscales, so a small image gets fewer tokens and a different vector.
            mparams.image_min_tokens = IMAGE_TOKENS;
            mparams.image_max_tokens = IMAGE_TOKENS;
            mparams.batch_max_tokens = MTMD_BATCH_MAX_TOKENS;
            self.mctx = sys::mtmd_init_from_file(mmproj_c.as_ptr(), self.model, mparams);
            ensure!(
                !self.mctx.is_null(),
                "cannot load {}",
                self.mmproj_path.display()
            );
        }
        Ok(())
    }

    fn ensure_ctx_capacity(&mut self, needed: usize) -> Result<()> {
        let needed = needed.min(N_CTX as usize) as u32;
        if needed <= self.ctx_size && !self.ctx.is_null() {
            return Ok(());
        }
        let target = if needed <= DEFAULT_CTX {
            DEFAULT_CTX
        } else if needed <= MID_CTX {
            MID_CTX
        } else {
            N_CTX
        };
        self.resize_ctx(target)
    }

    fn resize_ctx(&mut self, target: u32) -> Result<()> {
        unsafe {
            // Free existing context first so peak VRAM never holds two graphs at once.
            if !self.batch.is_null() {
                sys::llama_batch_ext_free(self.batch);
                self.batch = ptr::null_mut();
            }
            if !self.ctx.is_null() {
                sys::llama_free(self.ctx);
                self.ctx = ptr::null_mut();
            }
            self.ctx_size = 0;

            let mut cp = sys::llama_context_default_params();
            cp.embeddings = true;
            cp.pooling_type = sys::LLAMA_POOLING_TYPE_MEAN;
            cp.n_ctx = target;
            cp.n_batch = target;
            cp.n_ubatch = target;
            cp.n_seq_max = MAX_SEQ;
            cp.kv_unified = true;
            cp.no_perf = true;
            self.ctx = sys::llama_init_from_model(self.model, cp);
            ensure!(!self.ctx.is_null(), "cannot create the llama context");

            self.batch = sys::llama_batch_ext_init(self.ctx);
            ensure!(!self.batch.is_null(), "cannot create the llama batch");
            self.ctx_size = target;
        }
        Ok(())
    }

    /// Embeds one input into a unit vector. `prompt` holds one [`marker`] per item in `media`, in order.
    pub fn embed(&mut self, prompt: &str, media: &[Media]) -> Result<Vec<f32>> {
        if media.is_empty() {
            return self.embed_text_one(prompt);
        }
        self.ensure_mtmd()?;
        let chunks = self.tokenize_media(prompt, media)?;
        self.embed_tokenized_chunks(&chunks)
    }

    /// Embeds multiple media inputs (e.g. a batch of photos) while batching compatible vision
    /// chunks through `mtmd_batch_encode` to reduce GPU launches.
    pub fn embed_media_batch(&mut self, items: &[(String, Vec<Media>)]) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() == 1 {
            return Ok(vec![self.embed(&items[0].0, &items[0].1)?]);
        }
        self.ensure_mtmd()?;

        let mut all_chunks = Vec::with_capacity(items.len());
        let mut media_ptrs: Vec<*const sys::mtmd_input_chunk> = Vec::new();
        for (prompt, media) in items {
            let chunks = self.tokenize_media(prompt, media)?;
            unsafe {
                for i in 0..sys::mtmd_input_chunks_size(chunks.0) {
                    let c = sys::mtmd_input_chunks_get(chunks.0, i);
                    if sys::mtmd_input_chunk_get_type(c) != sys::MTMD_INPUT_CHUNK_TYPE_TEXT {
                        media_ptrs.push(c);
                    }
                }
            }
            all_chunks.push(chunks);
        }

        let encoded = self.encode_media_chunks_batched(&media_ptrs)?;
        let n_embd = unsafe { sys::llama_model_n_embd_inp(self.model) as usize };
        let mut media_idx = 0usize;
        let mut out = Vec::with_capacity(all_chunks.len());
        for chunks in &all_chunks {
            let total = unsafe { chunks_total_tokens(chunks.0) };
            self.ensure_ctx_capacity(total)?;
            unsafe {
                sys::llama_batch_ext_clear(self.batch);
                let mut pos: sys::llama_pos = 0;
                let cap = self.ctx_size as i32;
                for i in 0..sys::mtmd_input_chunks_size(chunks.0) {
                    let chunk = sys::mtmd_input_chunks_get(chunks.0, i);
                    if sys::mtmd_input_chunk_get_type(chunk) == sys::MTMD_INPUT_CHUNK_TYPE_TEXT {
                        let mut n = 0;
                        let tokens = sys::mtmd_input_chunk_get_tokens_text(chunk, &mut n);
                        for &token in std::slice::from_raw_parts(tokens, n) {
                            if pos >= cap {
                                break;
                            }
                            batch_push(
                                self.batch,
                                sys::llama_batch_ext_add_token(self.batch, 0, token),
                                pos,
                            )?;
                            pos += 1;
                        }
                    } else {
                        let (off, n) = encoded.spans[media_idx];
                        media_idx += 1;
                        let rows = &encoded.data[off..off + n * n_embd];
                        for row in rows.chunks_exact(n_embd) {
                            if pos >= cap {
                                break;
                            }
                            let embd = sys::llama_embd {
                                data: row.as_ptr(),
                                n_rows: 1,
                                n_embd,
                            };
                            batch_push(
                                self.batch,
                                sys::llama_batch_ext_add_embd(self.batch, 0, embd),
                                pos,
                            )?;
                            pos += 1;
                        }
                    }
                }
                self.process()?;
                out.push(self.pooled(0)?);
            }
        }
        Ok(out)
    }

    fn tokenize_media(&self, prompt: &str, media: &[Media]) -> Result<Chunks> {
        let bitmaps = media
            .iter()
            .map(|m| self.bitmap(m))
            .collect::<Result<Vec<_>>>()?;
        let bitmap_ptrs: Vec<_> = bitmaps
            .iter()
            .map(|b| b.0 as *const sys::mtmd_bitmap)
            .collect();
        let prompt_c = CString::new(prompt)?;
        unsafe {
            let chunks = Chunks(sys::mtmd_input_chunks_init());
            let text = sys::mtmd_input_text {
                text: prompt_c.as_ptr(),
                text_len: prompt.len(),
                add_special: true,
                // File and query text must not inject control tokens such as <eos>. mtmd parses
                // its own media boundary tokens as special in any case.
                parse_special: false,
            };
            let rc = sys::mtmd_tokenize(
                self.mctx,
                chunks.0,
                &text,
                bitmap_ptrs.as_ptr(),
                bitmap_ptrs.len(),
            );
            ensure!(rc == 0, "mtmd_tokenize failed with {rc}");
            Ok(chunks)
        }
    }

    fn embed_tokenized_chunks(&mut self, chunks: &Chunks) -> Result<Vec<f32>> {
        let (total_tokens, media_ptrs) = unsafe {
            let n_chunks = sys::mtmd_input_chunks_size(chunks.0);
            let mut total = 0usize;
            let mut ptrs = Vec::new();
            for i in 0..n_chunks {
                let c = sys::mtmd_input_chunks_get(chunks.0, i);
                total += sys::mtmd_input_chunk_get_n_tokens(c);
                if sys::mtmd_input_chunk_get_type(c) != sys::MTMD_INPUT_CHUNK_TYPE_TEXT {
                    ptrs.push(c);
                }
            }
            (total, ptrs)
        };
        self.ensure_ctx_capacity(total_tokens)?;

        let n_embd = unsafe { sys::llama_model_n_embd_inp(self.model) as usize };
        let cap = self.ctx_size as i32;

        // Multi-frame inputs (such as 8-frame videos) encode compatible vision chunks in batches.
        let batched = if media_ptrs.len() >= 2 {
            Some(self.encode_media_chunks_batched(&media_ptrs)?)
        } else {
            None
        };

        unsafe {
            sys::llama_batch_ext_clear(self.batch);
            let mut pos: sys::llama_pos = 0;
            let mut media_idx = 0usize;

            for i in 0..sys::mtmd_input_chunks_size(chunks.0) {
                let chunk = sys::mtmd_input_chunks_get(chunks.0, i);
                if sys::mtmd_input_chunk_get_type(chunk) == sys::MTMD_INPUT_CHUNK_TYPE_TEXT {
                    let mut n = 0;
                    let tokens = sys::mtmd_input_chunk_get_tokens_text(chunk, &mut n);
                    for &token in std::slice::from_raw_parts(tokens, n) {
                        if pos >= cap {
                            break;
                        }
                        batch_push(
                            self.batch,
                            sys::llama_batch_ext_add_token(self.batch, 0, token),
                            pos,
                        )?;
                        pos += 1;
                    }
                } else {
                    let rows: &[f32] = if let Some(enc) = &batched {
                        let (off, n) = enc.spans[media_idx];
                        media_idx += 1;
                        &enc.data[off..off + n * n_embd]
                    } else {
                        ensure!(
                            sys::mtmd_encode_chunk(self.mctx, chunk) == 0,
                            "media encode failed"
                        );
                        let n = sys::mtmd_input_chunk_get_n_tokens(chunk);
                        std::slice::from_raw_parts(sys::mtmd_get_output_embd(self.mctx), n * n_embd)
                    };
                    for row in rows.chunks_exact(n_embd) {
                        if pos >= cap {
                            break;
                        }
                        let embd = sys::llama_embd {
                            data: row.as_ptr(),
                            n_rows: 1,
                            n_embd,
                        };
                        batch_push(
                            self.batch,
                            sys::llama_batch_ext_add_embd(self.batch, 0, embd),
                            pos,
                        )?;
                        pos += 1;
                    }
                }
            }
            self.process()?;
            self.pooled(0)
        }
    }

    /// Encodes a slice of non-text chunks, packing compatible chunks into `mtmd_batch_encode`.
    fn encode_media_chunks_batched(
        &self,
        media_ptrs: &[*const sys::mtmd_input_chunk],
    ) -> Result<EncodedMedia> {
        let n_embd = unsafe { sys::llama_model_n_embd_inp(self.model) as usize };
        let total_tokens: usize = unsafe {
            media_ptrs
                .iter()
                .map(|&c| sys::mtmd_input_chunk_get_n_tokens(c))
                .sum()
        };
        let mut data = Vec::with_capacity(total_tokens * n_embd);
        let mut spans = Vec::with_capacity(media_ptrs.len());

        let mut i = 0usize;
        while i < media_ptrs.len() {
            unsafe {
                let batch = MtmdBatch(sys::mtmd_batch_init(self.mctx));
                ensure!(!batch.0.is_null(), "mtmd_batch_init failed");
                let start = i;
                while i < media_ptrs.len() {
                    let rc = sys::mtmd_batch_add_chunk(batch.0, media_ptrs[i]);
                    if rc == 0 {
                        i += 1;
                    } else if rc == 2 || rc == 3 {
                        ensure!(i > start, "chunk rejected from empty mtmd batch ({rc})");
                        break;
                    } else {
                        bail!("mtmd_batch_add_chunk failed with {rc}");
                    }
                }
                let count = i - start;
                if count == 1 {
                    let c = media_ptrs[start];
                    ensure!(
                        sys::mtmd_encode_chunk(self.mctx, c) == 0,
                        "media encode failed"
                    );
                    let n = sys::mtmd_input_chunk_get_n_tokens(c);
                    let src = std::slice::from_raw_parts(
                        sys::mtmd_get_output_embd(self.mctx),
                        n * n_embd,
                    );
                    let off = data.len();
                    data.extend_from_slice(src);
                    spans.push((off, n));
                } else {
                    ensure!(
                        sys::mtmd_batch_encode(batch.0) == 0,
                        "mtmd_batch_encode failed"
                    );
                    for &c in &media_ptrs[start..i] {
                        let ptr = sys::mtmd_batch_get_output_embd(batch.0, c);
                        ensure!(!ptr.is_null(), "missing batch output embedding");
                        let n = sys::mtmd_input_chunk_get_n_tokens(c);
                        let src = std::slice::from_raw_parts(ptr, n * n_embd);
                        let off = data.len();
                        data.extend_from_slice(src);
                        spans.push((off, n));
                    }
                }
            }
        }
        Ok(EncodedMedia { data, spans })
    }

    fn embed_text_one(&mut self, prompt: &str) -> Result<Vec<f32>> {
        self.tokenize_into(prompt)?;
        let n_tok = self.tok_buf.len();
        self.ensure_ctx_capacity(n_tok)?;
        unsafe {
            sys::llama_batch_ext_clear(self.batch);
            for (pos, &t) in self.tok_buf.iter().enumerate() {
                batch_push(
                    self.batch,
                    sys::llama_batch_ext_add_token(self.batch, 0, t),
                    pos as i32,
                )?;
            }
            self.process()?;
            self.pooled(0)
        }
    }

    /// Embeds text-only inputs, one sequence per `llama_process` call. Each input is cut to fit the context.
    pub fn embed_texts(&mut self, prompts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(prompts.len());
        for p in prompts {
            out.push(self.embed_text_one(p)?);
        }
        Ok(out)
    }

    fn tokenize_into(&mut self, text: &str) -> Result<()> {
        unsafe {
            let vocab = sys::llama_model_get_vocab(self.model);
            let guess = (text.len() / 2 + 16).min(N_CTX as usize + 16);
            self.tok_buf.resize(guess, 0);
            let mut n = sys::llama_tokenize(
                vocab,
                text.as_ptr().cast(),
                text.len() as i32,
                self.tok_buf.as_mut_ptr(),
                self.tok_buf.len() as i32,
                true,
                false,
            );
            if n < 0 {
                self.tok_buf.resize((-n) as usize, 0);
                n = sys::llama_tokenize(
                    vocab,
                    text.as_ptr().cast(),
                    text.len() as i32,
                    self.tok_buf.as_mut_ptr(),
                    self.tok_buf.len() as i32,
                    true,
                    false,
                );
            }
            ensure!(n >= 0, "tokenize failed");
            self.tok_buf.truncate((n as usize).min(N_CTX as usize));
            Ok(())
        }
    }

    unsafe fn process(&self) -> Result<()> {
        let mem = sys::llama_get_memory(self.ctx);
        if !mem.is_null() {
            sys::llama_memory_clear(mem, true);
        }
        let rc = sys::llama_process(self.ctx, sys::LLAMA_PROCESS_TYPE_DECODE, self.batch);
        ensure!(rc == 0, "llama_process failed with {rc}");
        Ok(())
    }

    unsafe fn pooled(&self, seq: i32) -> Result<Vec<f32>> {
        let out = sys::llama_get_embeddings_seq(self.ctx, seq);
        ensure!(!out.is_null(), "no pooled embedding for sequence {seq}");
        let n_out = sys::llama_model_n_embd_out(self.model) as usize;
        let mut v = std::slice::from_raw_parts(out, n_out).to_vec();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        ensure!(norm.is_finite() && norm > 0.0, "embedding norm is {norm}");
        let inv = 1.0 / norm;
        v.iter_mut().for_each(|x| *x *= inv);
        Ok(v)
    }

    fn bitmap(&self, media: &Media) -> Result<Bitmap> {
        unsafe {
            let bitmap = match media {
                Media::File(path) => {
                    let path_c = c_path(path)?;
                    let w = sys::mtmd_helper_bitmap_init_from_file(
                        self.mctx,
                        path_c.as_ptr(),
                        false,
                        sys::mtmd_helper_init_opt_default(),
                    );
                    if !w.video_ctx.is_null() {
                        sys::mtmd_helper_video_free(w.video_ctx);
                    }
                    if w.bitmap.is_null() {
                        bail!("cannot decode {}", path.display());
                    }
                    w.bitmap
                }
                Media::Rgb {
                    width,
                    height,
                    data,
                } => {
                    ensure!(
                        data.len() == (*width as usize) * (*height as usize) * 3,
                        "RGB buffer size does not match {width}x{height}"
                    );
                    sys::mtmd_bitmap_init(*width, *height, data.as_ptr())
                }
                Media::Audio(samples) => {
                    sys::mtmd_bitmap_init_from_audio(samples.len(), samples.as_ptr())
                }
            };
            ensure!(!bitmap.is_null(), "cannot create the media bitmap");
            Ok(Bitmap(bitmap))
        }
    }
}

impl Drop for Embedder {
    fn drop(&mut self) {
        unsafe {
            // Free dependent resources before the context and model they reference.
            if !self.batch.is_null() {
                sys::llama_batch_ext_free(self.batch);
            }
            if !self.mctx.is_null() {
                sys::mtmd_free(self.mctx);
            }
            if !self.ctx.is_null() {
                sys::llama_free(self.ctx);
            }
            if !self.model.is_null() {
                sys::llama_model_free(self.model);
            }
        }
    }
}

/// Forwards llama.cpp warnings and errors to tracing (and info at debug level).
unsafe extern "C" fn log(
    level: sys::ggml_log_level,
    text: *const std::os::raw::c_char,
    _: *mut std::os::raw::c_void,
) {
    if level != sys::GGML_LOG_LEVEL_WARN
        && level != sys::GGML_LOG_LEVEL_ERROR
        && !(level == sys::GGML_LOG_LEVEL_INFO
            && tracing::enabled!(target: "llama", tracing::Level::DEBUG))
    {
        return;
    }
    let msg = unsafe { CStr::from_ptr(text) }.to_string_lossy();
    let msg = msg.trim_end();
    if msg.is_empty() {
        return;
    }
    if level == sys::GGML_LOG_LEVEL_ERROR {
        tracing::error!(target: "llama", "{msg}");
    } else if level == sys::GGML_LOG_LEVEL_WARN {
        tracing::warn!(target: "llama", "{msg}");
    } else {
        tracing::debug!(target: "llama", "{msg}");
    }
}

/// The media marker that [`Embedder::embed`] replaces with one media item.
pub fn marker() -> &'static str {
    unsafe { CStr::from_ptr(sys::mtmd_default_marker()) }
        .to_str()
        .unwrap()
}

/// The query prompt from the model card.
pub fn query_prompt(text: &str) -> String {
    // mtmd would read a typed media marker as a media slot and fail the whole query.
    format!(
        "task: search result | query: {}",
        text.replace(marker(), "")
    )
}

/// The document prompt from the model card.
pub fn document_prompt(title: &str, text: &str) -> String {
    format!("title: {title} | text: {text}")
}

fn c_path(path: &Path) -> Result<CString> {
    CString::new(path.as_os_str().as_bytes())
        .with_context(|| format!("NUL in path {}", path.display()))
}

struct Bitmap(*mut sys::mtmd_bitmap);
impl Drop for Bitmap {
    fn drop(&mut self) {
        unsafe { sys::mtmd_bitmap_free(self.0) }
    }
}

struct Chunks(*mut sys::mtmd_input_chunks);
impl Drop for Chunks {
    fn drop(&mut self) {
        unsafe { sys::mtmd_input_chunks_free(self.0) }
    }
}

struct MtmdBatch(*mut sys::mtmd_batch);
impl Drop for MtmdBatch {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { sys::mtmd_batch_free(self.0) }
        }
    }
}

struct EncodedMedia {
    data: Vec<f32>,
    spans: Vec<(usize, usize)>,
}

unsafe fn chunks_total_tokens(chunks: *const sys::mtmd_input_chunks) -> usize {
    let mut total = 0usize;
    for i in 0..sys::mtmd_input_chunks_size(chunks) {
        total += sys::mtmd_input_chunk_get_n_tokens(sys::mtmd_input_chunks_get(chunks, i));
    }
    total
}

/// Gives the batch entry at `idx` its position and marks it for output.
unsafe fn batch_push(
    batch: *mut sys::llama_batch_ext,
    idx: i32,
    pos: sys::llama_pos,
) -> Result<()> {
    ensure!(idx >= 0, "llama_batch_ext add failed with {idx}");
    // M-RoPE models read up to 4 positions; this model reads only the first.
    let p = [pos; 4];
    ensure!(
        sys::llama_batch_ext_set_pos(batch, idx, p.as_ptr()),
        "set_pos failed"
    );
    ensure!(
        sys::llama_batch_ext_set_output_embd(batch, idx, true),
        "set_output_embd failed"
    );
    Ok(())
}
