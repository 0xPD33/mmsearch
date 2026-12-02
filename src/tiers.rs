//! Which files each index tier covers, and the kind of each file.

use crate::types::Kind;
use ignore::{DirEntry, WalkBuilder};
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Single-component directory names the path tier skips.
const PATH_EXCLUDES: &[&str] = &[
    ".git",
    "node_modules",
    ".cache",
    ".cargo",
    ".rustup",
    ".npm",
    ".Trash",
];

/// Relative prefix paths the path tier skips.
const PATH_PREFIX_EXCLUDES: &[&str] = &[".local/state"];

/// Directory names the content tier skips in addition to dot-directories and `PATH_EXCLUDES`.
const CONTENT_EXCLUDES: &[&str] = &[
    "site-packages",
    "__pycache__",
    "venv",
    ".venv",
    "target",
    "dist",
    "build",
    "Sdk",
];

/// Files bigger than this get path search only.
pub const MAX_TEXT_BYTES: u64 = 1 << 20;

/// All paths under `root`, for fuzzy path search.
pub fn path_walker(root: &Path) -> WalkBuilder {
    let root = root.to_path_buf();
    let dot_config = root.join(".config");
    let local_state = root.join(".local/state");
    let mut b = WalkBuilder::new(&root);
    b.hidden(false)
        .follow_links(false)
        .git_ignore(true)
        .git_global(false)
        .parents(false)
        // Network and FUSE mounts under the root (sshfs, rclone) stay out: walking them is slow
        // and indexing them downloads every file.
        .same_file_system(true);
    // `filter_entry` prunes directories top-down, so checking the current entry name suffices.
    b.filter_entry(move |e| {
        if e.depth() == 0 {
            return true;
        }
        let name = e.file_name();
        if is_excluded_name(name, PATH_EXCLUDES) || e.path() == local_state {
            return false;
        }
        !hidden_dir(&dot_config, e)
    });
    b
}

/// Hidden directories hold app data, caches and game files: 73% of the 2M paths in one
/// home, and the fuzzy match scans every path on each keystroke. `~/.config` stays for
/// dotfiles, and so do hidden files such as `~/.zshrc`.
fn hidden_dir(dot_config: &Path, e: &DirEntry) -> bool {
    e.file_type().is_some_and(|t| t.is_dir())
        && e.file_name().as_bytes().starts_with(b".")
        && e.path() != dot_config
}

/// The files that get keyword text and vectors.
pub fn content_walker(root: &Path) -> WalkBuilder {
    let local_state = root.join(".local/state");
    let mut b = WalkBuilder::new(root);
    b.hidden(true)
        .follow_links(false)
        .git_ignore(true)
        .git_global(false)
        .parents(false)
        .same_file_system(true);
    b.filter_entry(move |e| {
        if e.depth() == 0 {
            return true;
        }
        let name = e.file_name();
        if is_excluded_name(name, PATH_EXCLUDES)
            || is_excluded_name(name, CONTENT_EXCLUDES)
            || e.path() == local_state
        {
            return false;
        }
        // A Python venv can have any name; pyvenv.cfg marks it.
        !(e.file_type().is_some_and(|t| t.is_dir()) && e.path().join("pyvenv.cfg").exists())
    });
    b
}

#[inline]
fn is_excluded_name(name: &OsStr, list: &[&str]) -> bool {
    list.iter().any(|&n| name == OsStr::new(n))
}

fn excluded_any_component(rel: &Path) -> bool {
    if PATH_PREFIX_EXCLUDES.iter().any(|&p| rel.starts_with(p)) {
        return true;
    }
    rel.components().any(|c| {
        let name = c.as_os_str();
        is_excluded_name(name, PATH_EXCLUDES) || is_excluded_name(name, CONTENT_EXCLUDES)
    })
}

/// True if a watcher event for `path` belongs to the content tier.
/// It checks the path rules only, not `.gitignore`.
pub fn in_content_tier(root: &Path, path: &Path) -> bool {
    let Ok(rel) = path.strip_prefix(root) else {
        return false;
    };
    if rel
        .components()
        .any(|c| c.as_os_str().as_bytes().starts_with(b"."))
    {
        return false;
    }
    !excluded_any_component(rel)
}

#[inline]
fn ends_with_ascii_ci(bytes: &[u8], suffix: &[u8]) -> bool {
    bytes.len() >= suffix.len() && bytes[bytes.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

#[inline]
fn contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

/// Lockfiles and minified files carry no searchable meaning.
pub fn skip_content(path: &Path) -> bool {
    let Some(name) = path.file_name() else {
        return false;
    };
    let b = name.as_bytes();
    ends_with_ascii_ci(b, b".lock")
        || ends_with_ascii_ci(b, b"-lock.json")
        || ends_with_ascii_ci(b, b"-lock.yaml")
        || contains_ascii_ci(b, b".min.")
        || ends_with_ascii_ci(b, b".map")
}

pub fn kind_of(path: &Path) -> Kind {
    let Some(ext) = path.extension().and_then(OsStr::to_str) else {
        return Kind::Other;
    };
    let mut buf = [0u8; 16];
    if ext.len() > buf.len() {
        return Kind::Other;
    }
    for (dst, &b) in buf.iter_mut().zip(ext.as_bytes()) {
        *dst = b.to_ascii_lowercase();
    }
    let ext = std::str::from_utf8(&buf[..ext.len()]).unwrap_or("");
    match ext {
        "md" | "markdown" | "txt" | "org" | "rst" | "adoc" | "tex" => Kind::Text,
        "rs" | "py" | "js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" | "go" | "c" | "h" | "cc"
        | "cpp" | "hpp" | "cxx" | "java" | "kt" | "kts" | "swift" | "rb" | "php" | "lua" | "sh"
        | "bash" | "zsh" | "fish" | "nix" | "zig" | "gd" | "svelte" | "vue" | "qml" | "cs"
        | "scala" | "hs" | "ml" | "ex" | "exs" | "clj" | "sql" | "css" | "scss" | "html"
        | "htm" | "wgsl" | "glsl" | "dart" | "r" | "jl" | "el" | "vim" => Kind::Code,
        "json" | "jsonc" | "yaml" | "yml" | "toml" | "ini" | "cfg" | "conf" | "xml" | "csv"
        | "kdl" => Kind::Data,
        "pdf" => Kind::Pdf,
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tif" | "tiff" => Kind::Image,
        "mp3" | "flac" | "wav" | "ogg" | "oga" | "opus" | "m4a" | "aac" => Kind::Audio,
        "mp4" | "mkv" | "webm" | "mov" | "avi" | "m4v" => Kind::Video,
        _ => Kind::Other,
    }
}
