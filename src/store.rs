//! The SQLite index: files, chunks, FTS5 and vectors.

use crate::types::Kind;
use crate::vectors::{self, VectorIndex};
use anyhow::{bail, ensure, Result};
use rusqlite::{
    params, Connection, ErrorCode, InterruptHandle, OptionalExtension, Row, Transaction,
};
use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::{DirBuilder, OpenOptions};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// 3: separate `vectors` table, `chunks(file_id, ord)` index, incremental auto-vacuum.
pub const SCHEMA_VERSION: i64 = 3;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files(
    id INTEGER PRIMARY KEY, path BLOB NOT NULL UNIQUE, kind TEXT NOT NULL,
    mtime INTEGER NOT NULL, size INTEGER NOT NULL, error TEXT);
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, ord INTEGER NOT NULL, text TEXT);
CREATE INDEX IF NOT EXISTS chunks_file_ord ON chunks(file_id, ord);
CREATE TABLE IF NOT EXISTS vectors(
    chunk_id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, vec BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS vectors_file ON vectors(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(text, content='chunks', content_rowid='id', prefix='2 3');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks WHEN new.text IS NOT NULL BEGIN
    INSERT INTO fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks WHEN old.text IS NOT NULL BEGIN
    INSERT INTO fts(fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
";

const WIPE: &str = "
DROP TABLE IF EXISTS fts;
DROP TABLE IF EXISTS vectors;
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS files;
DROP TABLE IF EXISTS meta;
";

pub struct Store {
    conn: Connection,
}

#[derive(Clone, Debug)]
pub struct FileRow {
    pub id: i64,
    pub path: PathBuf,
    pub kind: Kind,
}

/// One chunk to store. `vec` is the full 768d unit vector.
#[derive(Clone, Debug, Default)]
pub struct NewChunk {
    pub text: Option<String>,
    pub vec: Option<Vec<f32>>,
}

pub struct FtsHit {
    pub file_id: i64,
    pub chunk_id: i64,
    pub path: PathBuf,
    pub kind: Kind,
}

fn path_of(b: Vec<u8>) -> PathBuf {
    PathBuf::from(OsString::from_vec(b))
}

fn file_row(r: &Row) -> rusqlite::Result<FileRow> {
    Ok(FileRow {
        id: r.get(0)?,
        path: path_of(r.get(1)?),
        kind: Kind::parse(&r.get::<_, String>(2)?),
    })
}

fn is_interrupted(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::SqliteFailure(e, _) if e.code == ErrorCode::OperationInterrupted
    )
}

fn connect(path: &Path, cache_kib: i64, mmap_bytes: i64) -> Result<Connection> {
    if let Some(dir) = path.parent() {
        // The index holds extracted document text; new directories get owner-only access.
        DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    }
    // SQLite gives the -wal and -shm files the mode of the database file.
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
    {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e.into()),
    }
    let conn = Connection::open(path)?;
    conn.busy_timeout(Duration::from_secs(5))?;
    conn.pragma_update(None, "cache_size", -cache_kib)?;
    conn.pragma_update(None, "temp_store", "MEMORY")?;
    if mmap_bytes > 0 {
        let _ = conn.pragma_update(None, "mmap_size", mmap_bytes);
    }
    Ok(conn)
}

/// The stored meta value. A database that has tables but no `meta` table is not an
/// mmsearch index, and this returns an error so that nothing changes it.
fn meta(conn: &Connection, path: &Path, key: &str) -> Result<Option<String>> {
    let count = |q: &str| conn.query_row(q, [], |r| r.get::<_, i64>(0));
    if count("SELECT count(*) FROM sqlite_master WHERE type = 'table'")? == 0 {
        return Ok(None);
    }
    ensure!(
        count("SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'meta'")? == 1,
        "{} is not an mmsearch database",
        path.display()
    );
    let v = conn
        .query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0))
        .optional()?;
    Ok(v)
}

fn init(conn: &Connection) -> Result<()> {
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.execute_batch(SCHEMA)?;
    Ok(())
}

/// Migrates schema 2 to schema 3 in place without re-indexing: moves `vec` blobs into a separate
/// `vectors` table, prunes legacy `ord > 0` code vectors, adds `chunks(file_id, ord)`, enables
/// incremental auto-vacuum, and compacts the database once with `VACUUM`.
fn migrate_v2_to_v3(conn: &mut Connection, path: &Path) -> Result<()> {
    let t0 = Instant::now();
    tracing::info!(
        "migrating {} from schema 2 to 3 (one-time, no re-indexing)...",
        path.display()
    );
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    {
        let tx = conn.transaction()?;
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS vectors(
                 chunk_id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, vec BLOB NOT NULL);
             CREATE INDEX IF NOT EXISTS vectors_file ON vectors(file_id);
             INSERT OR IGNORE INTO vectors(chunk_id, file_id, vec)
                 SELECT c.id, c.file_id, c.vec
                 FROM chunks c
                 JOIN files f ON f.id = c.file_id
                 WHERE c.vec IS NOT NULL
                   AND NOT (f.kind = 'code' AND c.ord > 0);
             ALTER TABLE chunks DROP COLUMN vec;
             CREATE INDEX IF NOT EXISTS chunks_file_ord ON chunks(file_id, ord);
             DROP INDEX IF EXISTS chunks_file;
             UPDATE meta SET value = '3' WHERE key = 'schema';",
        )?;
        tx.commit()?;
    }
    tracing::info!(
        "moved vectors and updated schema in {:?}; running one-time VACUUM...",
        t0.elapsed()
    );
    conn.pragma_update(None, "auto_vacuum", "INCREMENTAL")?;
    conn.execute_batch("VACUUM;")?;
    init(conn)?;
    tracing::info!("migration to schema 3 complete in {:?}", t0.elapsed());
    Ok(())
}

/// Upserts the file row and deletes its old chunks and vectors. Returns the file id.
fn put_file(
    tx: &Transaction,
    path: &Path,
    kind: Kind,
    mtime: i64,
    size: i64,
    error: Option<&str>,
) -> Result<i64> {
    let id = {
        let mut st = tx.prepare_cached(
            "INSERT INTO files(path, kind, mtime, size, error) VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(path) DO UPDATE SET kind = ?2, mtime = ?3, size = ?4, error = ?5 RETURNING id",
        )?;
        st.query_row(
            params![
                path.as_os_str().as_bytes(),
                kind.as_str(),
                mtime,
                size,
                error
            ],
            |r| r.get(0),
        )?
    };
    let mut del_vec = tx.prepare_cached("DELETE FROM vectors WHERE file_id = ?1")?;
    del_vec.execute([id])?;
    let mut del_chunks = tx.prepare_cached("DELETE FROM chunks WHERE file_id = ?1")?;
    del_chunks.execute([id])?;
    Ok(id)
}

impl Store {
    /// Opens or creates the index in WAL mode. Migrates schema 2 to 3 in place without re-indexing.
    /// If the model id differs or the schema is unsupported, it deletes all rows and starts empty.
    pub fn open(path: &Path, model_id: &str) -> Result<Store> {
        let mut conn = connect(path, 16_384, 0)?;
        let version = SCHEMA_VERSION.to_string();
        let stored_model = meta(&conn, path, "model")?;
        let stored_schema = meta(&conn, path, "schema")?;

        if stored_model.as_deref() == Some(model_id) && stored_schema.as_deref() == Some(&version) {
            init(&conn)?;
        } else if stored_model.as_deref() == Some(model_id) && stored_schema.as_deref() == Some("2")
        {
            migrate_v2_to_v3(&mut conn, path)?;
        } else {
            if let Some(s) = stored_schema.as_deref() {
                if s.parse::<i64>().is_ok_and(|v| v > SCHEMA_VERSION) {
                    bail!(
                        "{} uses newer schema {s} (this binary supports up to {SCHEMA_VERSION}); upgrade mmsearch instead of wiping the index",
                        path.display()
                    );
                }
            }
            let had_tables = stored_model.is_some() || stored_schema.is_some();
            if had_tables {
                conn.execute_batch(WIPE)?;
            }
            conn.pragma_update(None, "auto_vacuum", "INCREMENTAL")?;
            if had_tables {
                conn.execute_batch("VACUUM;")?;
            }
            init(&conn)?;
            conn.execute(
                "INSERT INTO meta(key, value) VALUES ('model', ?1), ('schema', ?2)",
                params![model_id, version],
            )?;
        }
        Ok(Store { conn })
    }

    /// Opens an index for search. It never creates, wipes or migrates a database, and it
    /// fails if the index was built with another model or schema.
    pub fn open_existing(path: &Path, model_id: &str) -> Result<Store> {
        Self::open_existing_tuned(path, model_id, 65_536, 268_435_456)
    }

    /// Opens an existing index with a small page cache for single-row preview lookups.
    pub fn open_light(path: &Path, model_id: &str) -> Result<Store> {
        Self::open_existing_tuned(path, model_id, 4_096, 0)
    }

    fn open_existing_tuned(
        path: &Path,
        model_id: &str,
        cache_kib: i64,
        mmap_bytes: i64,
    ) -> Result<Store> {
        ensure!(path.exists(), "no index at {}", path.display());
        let conn = connect(path, cache_kib, mmap_bytes)?;
        let version = SCHEMA_VERSION.to_string();
        ensure!(
            meta(&conn, path, "model")?.as_deref() == Some(model_id)
                && meta(&conn, path, "schema")?.as_deref() == Some(&version),
            "{} was built with another model or schema; run `mmsearch index` or the daemon to rebuild it",
            path.display()
        );
        Ok(Store { conn })
    }

    /// Handle to cancel an in-flight SQLite query on this connection from another thread.
    pub fn interrupt_handle(&self) -> InterruptHandle {
        self.conn.get_interrupt_handle()
    }

    /// Returns up to `pages` freed SQLite pages to the filesystem under incremental auto-vacuum.
    pub fn reclaim_pages(&self, pages: i64) {
        let _ = self
            .conn
            .execute_batch(&format!("PRAGMA incremental_vacuum({pages});"));
    }

    /// path -> (mtime, size) of every file row, for the startup reconcile.
    pub fn file_states(&self) -> Result<HashMap<PathBuf, (i64, i64)>> {
        let mut st = self.conn.prepare("SELECT path, mtime, size FROM files")?;
        let rows = st.query_map([], |r| Ok((path_of(r.get(0)?), (r.get(1)?, r.get(2)?))))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Replaces all rows of `path` in one transaction. Returns the file id and the new
    /// chunk ids in the order of `chunks`.
    pub fn replace_file(
        &mut self,
        path: &Path,
        kind: Kind,
        mtime: i64,
        size: i64,
        chunks: &[NewChunk],
    ) -> Result<(i64, Vec<i64>)> {
        let mut res = self.replace_files(&[(path, kind, mtime, size, chunks)])?;
        Ok(res.pop().unwrap())
    }

    /// Replaces rows for several files in one WAL transaction.
    pub fn replace_files(
        &mut self,
        files: &[(&Path, Kind, i64, i64, &[NewChunk])],
    ) -> Result<Vec<(i64, Vec<i64>)>> {
        let tx = self.conn.transaction()?;
        let mut out = Vec::with_capacity(files.len());
        let mut blob_buf = Vec::new();
        for &(path, kind, mtime, size, chunks) in files {
            let id = put_file(&tx, path, kind, mtime, size, None)?;
            let mut ids = Vec::with_capacity(chunks.len());
            {
                let mut ins_chunk = tx
                    .prepare_cached("INSERT INTO chunks(file_id, ord, text) VALUES (?1, ?2, ?3)")?;
                let mut ins_vec = tx.prepare_cached(
                    "INSERT INTO vectors(chunk_id, file_id, vec) VALUES (?1, ?2, ?3)",
                )?;
                for (ord, c) in chunks.iter().enumerate() {
                    ins_chunk.execute(params![id, ord as i64, c.text])?;
                    let chunk_id = tx.last_insert_rowid();
                    if let Some(v) = c.vec.as_deref() {
                        vectors::write_blob(v, &mut blob_buf);
                        ins_vec.execute(params![chunk_id, id, blob_buf.as_slice()])?;
                    }
                    ids.push(chunk_id);
                }
            }
            out.push((id, ids));
        }
        tx.commit()?;
        Ok(out)
    }

    /// Records a failed extraction: no chunks, the error text, and the mtime and size,
    /// so the reconcile does not retry the file until it changes. Returns the file id.
    pub fn set_error(
        &mut self,
        path: &Path,
        kind: Kind,
        mtime: i64,
        size: i64,
        error: &str,
    ) -> Result<i64> {
        let tx = self.conn.transaction()?;
        let id = put_file(&tx, path, kind, mtime, size, Some(error))?;
        tx.commit()?;
        Ok(id)
    }

    /// Deletes all rows of `path`. Returns the deleted file id, if there was one.
    pub fn delete_file(&mut self, path: &Path) -> Result<Option<i64>> {
        let ids = self.delete_files(std::slice::from_ref(&path.to_path_buf()))?;
        Ok(ids.into_iter().next())
    }

    /// Deletes all rows for a batch of paths in one transaction. Returns deleted file ids.
    pub fn delete_files(&mut self, paths: &[PathBuf]) -> Result<Vec<i64>> {
        if paths.is_empty() {
            return Ok(Vec::new());
        }
        let tx = self.conn.transaction()?;
        let mut deleted = Vec::new();
        {
            let mut sel = tx.prepare_cached("SELECT id FROM files WHERE path = ?1")?;
            let mut del_vecs = tx.prepare_cached("DELETE FROM vectors WHERE file_id = ?1")?;
            let mut del_chunks = tx.prepare_cached("DELETE FROM chunks WHERE file_id = ?1")?;
            let mut del_file = tx.prepare_cached("DELETE FROM files WHERE id = ?1")?;
            for path in paths {
                let id: Option<i64> = sel
                    .query_row([path.as_os_str().as_bytes()], |r| r.get(0))
                    .optional()?;
                if let Some(id) = id {
                    del_vecs.execute([id])?;
                    del_chunks.execute([id])?;
                    del_file.execute([id])?;
                    deleted.push(id);
                }
            }
        }
        tx.commit()?;
        Ok(deleted)
    }

    /// FTS5 BM25 search, best first. Only the last incomplete word with 3+ characters uses a
    /// prefix term; completed words and 1-2 character words match whole tokens so broad prefixes
    /// cannot stall search over millions of chunks. Returns `Ok(None)` if interrupted.
    pub fn fts(&self, query: &str, limit: usize) -> Result<Option<Vec<FtsHit>>> {
        let trailing_space = query.chars().last().is_some_and(char::is_whitespace);
        let words: Vec<&str> = query
            .split_whitespace()
            .filter(|w| w.chars().any(char::is_alphanumeric))
            .collect();
        if words.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let last = words.len() - 1;
        let q = words
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let star = if i == last && !trailing_space && w.chars().count() >= 3 {
                    "*"
                } else {
                    ""
                };
                format!("\"{}\"{star}", w.replace('"', "\"\""))
            })
            .collect::<Vec<_>>()
            .join(" ");
        let mut st = self.conn.prepare_cached(
            "SELECT c.file_id, fts.rowid, f.path, f.kind
             FROM fts
             JOIN chunks c ON c.id = fts.rowid
             JOIN files f ON f.id = c.file_id
             WHERE fts MATCH ?1
             ORDER BY fts.rank
             LIMIT ?2",
        )?;
        let rows = match st.query_map(params![q, limit as i64], |r| {
            Ok(FtsHit {
                file_id: r.get(0)?,
                chunk_id: r.get(1)?,
                path: path_of(r.get(2)?),
                kind: Kind::parse(&r.get::<_, String>(3)?),
            })
        }) {
            Ok(rows) => rows,
            Err(e) if is_interrupted(&e) => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let mut out = Vec::new();
        for row in rows {
            match row {
                Ok(h) => out.push(h),
                Err(e) if is_interrupted(&e) => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        }
        Ok(Some(out))
    }

    pub fn file(&self, id: i64) -> Result<Option<FileRow>> {
        let mut st = self
            .conn
            .prepare_cached("SELECT id, path, kind FROM files WHERE id = ?1")?;
        match st.query_row([id], file_row).optional() {
            Ok(v) => Ok(v),
            Err(e) if is_interrupted(&e) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn file_by_path(&self, path: &Path) -> Result<Option<FileRow>> {
        let mut st = self
            .conn
            .prepare_cached("SELECT id, path, kind FROM files WHERE path = ?1")?;
        match st
            .query_row([path.as_os_str().as_bytes()], file_row)
            .optional()
        {
            Ok(v) => Ok(v),
            Err(e) if is_interrupted(&e) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn chunk_text(&self, chunk_id: i64) -> Result<Option<String>> {
        let mut st = self
            .conn
            .prepare_cached("SELECT text FROM chunks WHERE id = ?1")?;
        match st
            .query_row([chunk_id], |r| r.get::<_, Option<String>>(0))
            .optional()
        {
            Ok(v) => Ok(v.flatten()),
            Err(e) if is_interrupted(&e) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// The text of the first chunk of a file that has text, for a preview without a chunk hit.
    pub fn first_text(&self, file_id: i64) -> Result<Option<String>> {
        let mut st = self.conn.prepare_cached(
            "SELECT text FROM chunks WHERE file_id = ?1 AND text IS NOT NULL ORDER BY ord LIMIT 1",
        )?;
        match st.query_row([file_id], |r| r.get(0)).optional() {
            Ok(v) => Ok(v),
            Err(e) if is_interrupted(&e) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Every stored vector, read from the compact `vectors` table and quantized in place.
    pub fn load_vectors(&self) -> Result<VectorIndex> {
        let count: i64 = self
            .conn
            .query_row("SELECT count(*) FROM vectors", [], |r| r.get(0))?;
        let mut index = VectorIndex::with_capacity(count.max(0) as usize);
        let mut st = self.conn.prepare(
            "SELECT v.chunk_id, v.file_id, f.kind, v.vec
             FROM vectors v
             JOIN files f ON f.id = v.file_id",
        )?;
        let mut rows = st.query([])?;
        while let Some(r) = rows.next()? {
            let chunk_id: i64 = r.get(0)?;
            let file_id: i64 = r.get(1)?;
            let kind_str = r.get_ref(2)?.as_str()?;
            let blob = r.get_ref(3)?.as_blob()?;
            index.insert_blob(chunk_id, file_id, Kind::parse(kind_str), blob);
        }
        index.shrink_to_fit();
        crate::config::trim_heap();
        Ok(index)
    }
}
