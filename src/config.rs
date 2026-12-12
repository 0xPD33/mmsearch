//! File locations, allocator tuning and read-only memory maps.

use anyhow::{Context, Result};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};

pub fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
}

fn xdg(var: &str, fallback: &str) -> PathBuf {
    std::env::var_os(var)
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(fallback))
}

pub fn data_dir() -> PathBuf {
    xdg("XDG_DATA_HOME", ".local/share").join("mmsearch")
}

pub fn models_dir() -> PathBuf {
    data_dir().join("models")
}

pub fn db_path() -> PathBuf {
    data_dir().join("index.db")
}

pub fn paths_cache_path() -> PathBuf {
    data_dir().join("paths.bin")
}

pub fn vectors_cache_path(db: &Path) -> PathBuf {
    db.with_extension("vectors.bin")
}

pub fn thumbnails_dir() -> PathBuf {
    xdg("XDG_CACHE_HOME", ".cache").join("thumbnails")
}

/// The IPC socket. It must live in the private runtime directory: a socket in /tmp would let
/// other users talk to the daemon.
pub fn socket_path() -> anyhow::Result<PathBuf> {
    let dir = std::env::var_os("XDG_RUNTIME_DIR")
        .ok_or_else(|| anyhow::anyhow!("XDG_RUNTIME_DIR is not set"))?;
    Ok(PathBuf::from(dir).join("mmsearch.sock"))
}

/// Caps glibc per-thread malloc arenas so short-lived workers do not fragment RSS across dozens
/// of 64 MB arenas.
pub fn configure_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::mallopt(libc::M_ARENA_MAX, 2);
    }
}

/// Returns free heap pages to the OS after large transient allocations drop.
pub fn trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Read-only `MAP_SHARED` file mapping. Clean pages stay in OS page cache without using swap
/// or private anonymous RAM, and `release_pages` drops them from process RSS when idle.
pub struct Mmap {
    ptr: NonNull<u8>,
    len: usize,
}

unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                len: 0,
            });
        }
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("mmap {}", path.display()));
        }
        Ok(Self {
            ptr: NonNull::new(ptr.cast()).expect("mmap returned null"),
            len,
        })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    /// Advises the kernel that mapped pages are not needed right now, dropping resident RSS
    /// while keeping clean pages available in the OS page cache if RAM is free.
    pub fn advise_dontneed(&self) {
        if self.len > 0 {
            unsafe {
                libc::madvise(self.ptr.as_ptr().cast(), self.len, libc::MADV_DONTNEED);
            }
        }
    }

    /// Prefetches a byte range asynchronously into the OS page cache.
    pub fn advise_willneed(&self, offset: usize, len: usize) {
        let end = offset.saturating_add(len).min(self.len);
        if end > offset {
            unsafe {
                libc::madvise(
                    self.ptr.as_ptr().add(offset).cast(),
                    end - offset,
                    libc::MADV_WILLNEED,
                );
            }
        }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe {
                libc::munmap(self.ptr.as_ptr().cast(), self.len);
            }
        }
    }
}
