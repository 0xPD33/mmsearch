mod capture;
mod config;
mod daemon;
mod embed;
mod extract;
mod index;
mod ipc;
mod load;
mod model;
mod niri;
mod paths;
mod search;
mod store;
mod thumbs;
mod tiers;
mod types;
mod ui;
mod vectors;
mod worker;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

#[derive(Parser)]
#[command(about = "Multimodal search overlay for Wayland")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the indexer, the store, search and the overlay.
    Daemon,
    /// Open or close the overlay.
    Toggle,
    /// Show index progress and model state.
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Search without the overlay.
    Query {
        #[arg(default_value = "")]
        text: String,
        #[arg(long)]
        image: Option<PathBuf>,
        #[arg(long)]
        audio: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Index one directory once, with no load gate.
    Index {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        db: Option<PathBuf>,
    },
    /// Print the vector of one input as JSON. Put one media marker in PROMPT per --media file.
    Embed {
        #[arg(long, default_value = "")]
        prompt: String,
        #[arg(long)]
        media: Vec<PathBuf>,
    },
}

fn main() -> Result<()> {
    config::configure_allocator();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "mmsearch=info".into()),
        )
        .with_writer(std::io::stderr)
        .init();

    match Cli::parse().cmd {
        Cmd::Daemon => daemon::run(),
        Cmd::Toggle => {
            if let Err(e) = ipc::send(&ipc::Request::Toggle) {
                let _ = std::process::Command::new("notify-send")
                    .args(["-a", "mmsearch", "mmsearch", &format!("{e:#}")])
                    .status();
                bail!(e);
            }
            Ok(())
        }
        Cmd::Status { json } => {
            let v = ipc::send(&ipc::Request::Status)?;
            if json {
                println!("{v}");
            } else {
                let s: types::Status = serde_json::from_value(v)?;
                println!(
                    "index:  {} / {} · {}\nmodel:  {}",
                    s.indexed, s.total, s.phase, s.model
                );
            }
            Ok(())
        }
        Cmd::Query {
            text,
            image,
            audio,
            db,
            limit,
            json,
        } => {
            if db.is_none() {
                let abs = |p: Option<PathBuf>| -> Result<Option<PathBuf>> {
                    p.map(|p| {
                        Ok(if p.is_absolute() {
                            p
                        } else {
                            std::env::current_dir()?.join(p)
                        })
                    })
                    .transpose()
                };
                let req = ipc::Request::Query {
                    text: text.clone(),
                    image: abs(image.clone())?,
                    audio: abs(audio.clone())?,
                    limit,
                };
                if let Some(v) = ipc::try_send(&req)? {
                    if let Some(err) = v.get("error").and_then(|e| e.as_str()) {
                        bail!("{err}");
                    }
                    let hits: Vec<types::Hit> = serde_json::from_value(v["hits"].clone())?;
                    return print_hits(&hits, json);
                }
            }
            let res = query(
                text,
                image,
                audio,
                db.unwrap_or_else(config::db_path),
                limit,
                json,
            );
            exit_after_gpu(res)
        }
        Cmd::Index { root, db } => {
            let embed = start_embedder()?;
            let res = index::run_once(&root, &db.unwrap_or_else(config::db_path), &embed);
            embed.shutdown();
            exit_after_gpu(res)
        }
        Cmd::Embed { prompt, media } => {
            let res = (|| -> Result<()> {
                let (model, mmproj) = model::ensure()?;
                let mut e = embed::Embedder::load(&model, &mmproj)?;
                let media: Vec<_> = media.into_iter().map(embed::Media::File).collect();
                let prompt = if prompt.is_empty() {
                    embed::marker().repeat(media.len())
                } else {
                    prompt
                };
                println!("{}", serde_json::to_string(&e.embed(&prompt, &media)?)?);
                Ok(())
            })();
            exit_after_gpu(res)
        }
    }
}

/// Exits after all Rust resources and stdio flush, skipping glibc's LIFO `atexit` handlers.
/// `ggml-vulkan`'s static `vk_instance` registers before `dlopen`ed driver libraries, so
/// `libGLX_nvidia` tears down while NVIDIA's background NVVM thread is still running.
fn exit_after_gpu(res: Result<()>) -> ! {
    let code = match res {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("Error: {e:?}");
            1
        }
    };
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    unsafe { libc::_exit(code) }
}

fn start_embedder() -> Result<worker::EmbedService> {
    let (model, mmproj) = model::ensure()?;
    Ok(worker::EmbedService::start(model, mmproj))
}

/// A one-shot search over a database, with the path list taken from the database itself.
fn query(
    text: String,
    image: Option<PathBuf>,
    audio: Option<PathBuf>,
    db: PathBuf,
    limit: usize,
    json: bool,
) -> Result<()> {
    let store = store::Store::open_existing(&db, embed::MODEL_ID)?;
    let vectors = Arc::new(RwLock::new(store.load_vectors_cached(&db, false)?));
    let paths = paths::PathList::new();
    paths.set(store.file_states()?.into_keys().collect());
    let searcher = search::Searcher::new(&db, vectors, paths)?;

    let embed = start_embedder()?;
    let mut prompt = if text.is_empty() {
        String::new()
    } else {
        embed::query_prompt(&text)
    };
    let mut media = Vec::new();
    if let Some(p) = image {
        prompt.push_str(embed::marker());
        media.push(embed::Media::File(p));
    }
    if let Some(p) = audio {
        prompt.push_str(embed::marker());
        media.push(embed::Media::File(p));
    }
    let vector = if prompt.is_empty() {
        Ok(None)
    } else {
        embed
            .embed(worker::Priority::Query, prompt, media)
            .map(Some)
    };
    embed.shutdown();
    let vector = vector?;
    let hits = searcher.full(&text, vector.as_deref(), types::Filter::All, limit)?;
    print_hits(&hits, json)
}

fn print_hits(hits: &[types::Hit], json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(hits)?);
    } else {
        for h in hits {
            println!(
                "{:.4}  {:<6}  {}",
                h.score,
                h.kind.as_str(),
                h.path.display()
            );
        }
    }
    Ok(())
}
