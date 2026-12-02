//! System load and AC power, for the backlog gate.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const SAMPLE: Duration = Duration::from_secs(2);
/// The gate stays closed this long after the last busy sample, so a game's loading
/// screen or a short compile does not flip it on and off.
const HOLD: Duration = Duration::from_secs(30);
/// CPU use of other processes, in percent of all cores.
const MAX_CPU: f32 = 50.0;
/// SM use of other processes on any NVIDIA GPU, in percent.
const MAX_GPU: u32 = 33;
/// Available memory, in percent of the total.
const MIN_MEM: u64 = 15;

struct Shared {
    reason: Option<&'static str>,
    active: bool,
}

/// Handle to the load sampler. While inactive (indexer idle), polling and `nvidia-smi` pause.
pub struct LoadGate {
    shared: Arc<(Mutex<Shared>, Condvar)>,
}

impl LoadGate {
    pub fn reason(&self) -> Option<&'static str> {
        self.shared.0.lock().unwrap().reason
    }

    pub fn set_active(&self, active: bool) {
        let (m, cv) = &*self.shared;
        let mut s = m.lock().unwrap();
        if s.active != active {
            s.active = active;
            if active {
                cv.notify_one();
            }
        }
    }
}

/// Starts a sampler thread. Sampling runs only while [`LoadGate::set_active`] is true.
pub fn watch() -> LoadGate {
    let shared = Arc::new((
        Mutex::new(Shared {
            reason: None,
            active: false,
        }),
        Condvar::new(),
    ));
    let bg = shared.clone();
    std::thread::Builder::new()
        .name("load".into())
        .spawn(move || {
            let (m, cv) = &*bg;
            let mut cpu = CpuSample::now();
            let mut last: Option<(&'static str, Instant)> = None;
            let mut was_idle = true;
            loop {
                {
                    let mut s = m.lock().unwrap();
                    while !s.active {
                        if last.as_ref().is_some_and(|(_, t)| t.elapsed() >= HOLD) {
                            last = None;
                            s.reason = None;
                        }
                        was_idle = true;
                        s = cv.wait(s).unwrap();
                    }
                }
                if was_idle {
                    // Refresh baseline after an idle stretch so CPU delta covers only recent load.
                    cpu = CpuSample::now();
                    was_idle = false;
                }
                std::thread::sleep(SAMPLE);
                if !m.lock().unwrap().active {
                    continue;
                }
                let next = CpuSample::now();
                let reason = if !on_ac_power() {
                    Some("battery")
                } else if mem_available_pct().is_some_and(|p| p < MIN_MEM) {
                    Some("low memory")
                } else if cpu.others_pct(&next).is_some_and(|p| p > MAX_CPU) {
                    Some("cpu busy")
                } else if gpu_others_pct().is_some_and(|p| p > MAX_GPU) {
                    Some("gpu busy")
                } else {
                    None
                };
                cpu = next;
                if let Some(r) = reason {
                    last = Some((r, Instant::now()));
                }
                let held = last.filter(|(_, t)| t.elapsed() < HOLD).map(|(r, _)| r);
                m.lock().unwrap().reason = held;
            }
        })
        .expect("spawn load thread");
    LoadGate { shared }
}

/// Jiffies of the whole machine and of this process with its reaped children (ffmpeg).
struct CpuSample {
    total: u64,
    idle: u64,
    own: u64,
}

impl CpuSample {
    fn now() -> CpuSample {
        let stat = std::fs::read_to_string("/proc/stat").unwrap_or_default();
        let mut total = 0u64;
        let mut idle = 0u64;
        if let Some(line) = stat.lines().next() {
            for (i, val) in line
                .split_whitespace()
                .skip(1)
                .take(8)
                .filter_map(|v| v.parse::<u64>().ok())
                .enumerate()
            {
                // user nice system idle iowait irq softirq steal
                total += val;
                if i == 3 || i == 4 {
                    idle += val;
                }
            }
        }
        // The comm field can hold spaces; the fields after it start past the last ')'.
        let own = std::fs::read_to_string("/proc/self/stat")
            .ok()
            .and_then(|s| {
                let rest = s.rsplit_once(')')?.1;
                Some(
                    rest.split_whitespace()
                        .skip(11)
                        .take(4)
                        .filter_map(|x| x.parse::<u64>().ok())
                        .sum(),
                )
            })
            .unwrap_or(0);
        CpuSample { total, idle, own }
    }

    fn others_pct(&self, next: &CpuSample) -> Option<f32> {
        let total = next.total.checked_sub(self.total).filter(|t| *t > 0)?;
        let busy = total.saturating_sub(next.idle.saturating_sub(self.idle));
        let others = busy.saturating_sub(next.own.saturating_sub(self.own));
        Some(others as f32 * 100.0 / total as f32)
    }
}

fn mem_available_pct() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let (mut total, mut avail) = (None, None);
    for line in info.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = rest.split_whitespace().next()?.parse::<u64>().ok();
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail = rest.split_whitespace().next()?.parse::<u64>().ok();
        }
        if total.is_some() && avail.is_some() {
            break;
        }
    }
    Some(avail? * 100 / total?.max(1))
}

/// Compositors: their SM share rises while the daemon embeds, so counting them makes the
/// gate pause itself. A fullscreen game still counts through its own process.
const COMPOSITORS: &[&str] = &[
    "niri",
    "Hyprland",
    "sway",
    "kwin_wayland",
    "gnome-shell",
    "labwc",
    "river",
    "wayfire",
];

/// SM use of all processes but this one and the compositor, from `nvidia-smi pmon`.
/// `None` without NVIDIA.
// ponytail: NVIDIA only; amdgpu's gpu_busy_percent includes our own load, so it needs another approach.
fn gpu_others_pct() -> Option<u32> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["pmon", "-c", "1", "-s", "u"])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    let me = std::process::id();
    let mut per_gpu: std::collections::HashMap<u32, u32> = Default::default();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let (Some(gpu_s), Some(pid_s), Some(_ty), Some(sm_s)) =
            (it.next(), it.next(), it.next(), it.next())
        else {
            continue;
        };
        if pid_s.parse::<u32>().ok() == Some(me) {
            continue;
        }
        let cmd = it.last().unwrap_or("");
        if COMPOSITORS.contains(&cmd) {
            continue;
        }
        let gpu = gpu_s.parse::<u32>().unwrap_or(0);
        *per_gpu.entry(gpu).or_default() += sm_s.parse::<u32>().unwrap_or(0);
    }
    per_gpu.into_values().max().or(Some(0))
}

/// True if an external supply is online (mains, or USB-C on many laptops), or if the
/// machine has no system battery. Device batteries (a mouse, a game pad) do not count.
fn on_ac_power() -> bool {
    let Ok(dir) = std::fs::read_dir("/sys/class/power_supply") else {
        return true;
    };
    let mut battery = false;
    for supply in dir.flatten() {
        let base = supply.path();
        if std::fs::read_to_string(base.join("scope")).is_ok_and(|s| s.trim() == "Device") {
            continue;
        }
        let Ok(kind) = std::fs::read_to_string(base.join("type")) else {
            continue;
        };
        match kind.trim() {
            "Mains" | "USB" | "Wireless" => {
                if std::fs::read_to_string(base.join("online")).is_ok_and(|s| s.trim() == "1") {
                    return true;
                }
            }
            "Battery" => battery = true,
            _ => {}
        }
    }
    !battery
}
