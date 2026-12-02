//! Newline-delimited JSON over a Unix socket between the CLI and the daemon.

use crate::config::socket_path;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// A client that sends nothing must not block the next `toggle`.
const SERVER_TIMEOUT: Duration = Duration::from_secs(1);
const CLIENT_TIMEOUT: Duration = Duration::from_secs(5);
const QUERY_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_REQ_LINE: u64 = 4096;
/// Query replies carry up to hundreds of hits with preview text.
const MAX_REPLY_LINE: u64 = 16 << 20;

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "lowercase")]
pub enum Request {
    Toggle,
    Status,
    Query {
        text: String,
        #[serde(default)]
        image: Option<PathBuf>,
        #[serde(default)]
        audio: Option<PathBuf>,
        limit: usize,
    },
}

fn timeout_for(req: &Request) -> Duration {
    match req {
        Request::Query { .. } => QUERY_TIMEOUT,
        Request::Toggle | Request::Status => CLIENT_TIMEOUT,
    }
}

pub fn send(req: &Request) -> Result<Value> {
    let path = socket_path()?;
    let mut stream =
        UnixStream::connect(&path).with_context(|| format!("no daemon at {}", path.display()))?;
    exchange(&mut stream, req)
}

/// Sends `req` to the running daemon if one listens on the socket. Returns `Ok(None)` when no
/// daemon is running so callers like `mmsearch query` can fall back to standalone mode.
pub fn try_send(req: &Request) -> Result<Option<Value>> {
    let Ok(path) = socket_path() else {
        return Ok(None);
    };
    let mut stream = match UnixStream::connect(&path) {
        Ok(s) => s,
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::NotFound | ErrorKind::ConnectionRefused | ErrorKind::PermissionDenied
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e.into()),
    };
    exchange(&mut stream, req).map(Some)
}

fn exchange(stream: &mut UnixStream, req: &Request) -> Result<Value> {
    stream.set_read_timeout(Some(timeout_for(req)))?;
    writeln!(stream, "{}", serde_json::to_string(req)?)?;
    let mut line = String::new();
    BufReader::new(stream.take(MAX_REPLY_LINE)).read_line(&mut line)?;
    Ok(serde_json::from_str(&line)?)
}

/// Binds the socket. It fails if a daemon already listens, so a second daemon stops at once.
pub fn bind() -> Result<UnixListener> {
    let path = socket_path()?;
    if UnixStream::connect(&path).is_ok() {
        bail!("a daemon already listens on {}", path.display());
    }
    let _ = std::fs::remove_file(&path);
    UnixListener::bind(&path).with_context(|| format!("cannot bind {}", path.display()))
}

/// Answers each request with `handler` on a background thread. Each client connection runs
/// concurrently so a silent client or slow query cannot stall `toggle`.
pub fn serve(
    listener: UnixListener,
    handler: impl Fn(Request) -> Value + Send + Sync + 'static,
) -> Result<()> {
    let handler = Arc::new(handler);
    std::thread::Builder::new()
        .name("ipc".into())
        .spawn(move || {
            for stream in listener.incoming().flatten() {
                let handler = handler.clone();
                let _ = std::thread::Builder::new()
                    .name("ipc-conn".into())
                    .spawn(move || {
                        if stream.set_read_timeout(Some(SERVER_TIMEOUT)).is_err() {
                            return;
                        }
                        let mut line = String::new();
                        if BufReader::new((&stream).take(MAX_REQ_LINE))
                            .read_line(&mut line)
                            .is_err()
                        {
                            return;
                        }
                        let reply = match serde_json::from_str::<Request>(&line) {
                            Ok(req) => handler(req),
                            Err(e) => serde_json::json!({ "error": e.to_string() }),
                        };
                        let _ = writeln!(&stream, "{reply}");
                    });
            }
        })?;
    Ok(())
}
