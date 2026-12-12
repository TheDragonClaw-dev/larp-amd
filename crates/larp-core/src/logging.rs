//! One tracing setup for every binary.
//!
//! Filter with `LARP_LOG` (falls back to `RUST_LOG`), e.g.
//! `LARP_LOG=larp_loader=trace,info`. A plain release build logs info
//! and above whatever the filter asks for; a build with the `diagnostics`
//! feature can log every level and by default logs the layer's own debug
//! lines too.
//!
//! # Levels
//!
//! - `error`: something failed and has consequences the layer cannot
//!   cover (the device is removed, a call with no fallback fails).
//! - `warn`: something went wrong or is not supported and the layer fell
//!   back in a way that may show (a feature refused, a file missing, a view
//!   left null). Once per kind, with a count if it repeats; never for an
//!   expected event.
//! - `info`, what a release build shows: what is running (build, console,
//!   title, device, the settings and switches in effect, the upscaler),
//!   milestones (the world is running, the title exited), and the periodic
//!   frame line with the presents' timing. A few dozen lines at the start,
//!   then a few lines each report.
//! - `debug`, what a diagnostics build shows: the periodic reports of
//!   counters, once-per-kind notes, the debugging switches' states, and
//!   events that come at most a few hundred times a run.
//! - `trace`: one line per object, call or frame beyond that; shown only
//!   when `LARP_LOG` asks for it.
//!
//! # Form
//!
//! - A message starts with its subject and a colon (`copy queue: ...`,
//!   `pipelines: ...`): the thing it is about, in plain words, not the
//!   module, which the target already names.
//! - Then what happened, in plain words. A report says what it counts and
//!   over what (`per frame`, `since the last line`).
//! - Every number has a label and a unit (`sent 12.3 MB/frame`,
//!   `waited 0.4 ms`); identifiers are fields (`hash=...`).
//! - No history and no commentary: no "as before", run names, or why the
//!   code is as it is. That is for comments.
//! - A count that shows a wrong premise when it is not 0 says `expected 0`.
//! - A long report continues on lines indented two spaces; no line much
//!   past 200 characters.

use std::io::Write;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

use tracing_subscriber::EnvFilter;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::fmt::writer::BoxMakeWriter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// The filter without `LARP_LOG`: info, and in a diagnostics build the
/// debug lines of the layer's own crates (every target starting `larp`).
const DEFAULT: &str = if cfg!(feature = "diagnostics") {
    "info,larp=debug"
} else {
    "info"
};

pub fn init() {
    let filter = std::env::var("LARP_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(DEFAULT));
    // Experimental, on unless `LARP_EXP_LOG_THREAD` is `0` or `off`: lines below `warn`
    // written by a thread of their own ([`Lines`]). Off, each line is
    // written to stderr where it is made.
    let writer = if threaded() { BoxMakeWriter::new(Lines) } else { BoxMakeWriter::new(std::io::stderr) };
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(writer),
        )
        .try_init();
}

/// The log's writer. The launchers send stderr to a file (`logs\play.log`),
/// and a write there waits for the disk: a frame's thread that wrote its
/// periodic line while the game streamed from the same disk waited 260 to
/// 1,120 ms (six stalls in one ten-minute trace, each beginning at such a
/// line). So lines below `warn` are written by a thread of their own, in
/// order; a `warn` or `error` line first waits until those queued before it
/// are written (at most [`DRAIN`]) and is then written by its own thread,
/// as before, so what is said before a failure ends the process is in the
/// file. [`flush`] waits for the queue too, before an end that says nothing.
#[derive(Clone, Copy)]
struct Lines;

/// Whether the log has a writer thread. Experimental switch
/// `LARP_EXP_LOG_THREAD` (read once; `options.ini` `exp_log_thread`):
/// - unset or `1` (on, the default): lines below `warn` are written by the
///   `larp-log` thread, so a frame never waits for the log's disk;
/// - `0` or `off`: every line is written to stderr where it is made.
fn threaded() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_EXP_LOG_THREAD").map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off")))
}

/// How long a `warn` or `error` line, or [`flush`], waits for the queue.
const DRAIN: Duration = Duration::from_secs(2);

/// The writer thread's queue: its sender and the lines queued and not yet
/// written. `None`: no thread (it could not start), every line is written
/// where it is made.
struct Queue {
    send: Mutex<Sender<Vec<u8>>>,
    pending: Mutex<u64>,
    written: Condvar,
}

fn queue() -> Option<&'static Queue> {
    static QUEUE: OnceLock<Option<&'static Queue>> = OnceLock::new();
    *QUEUE.get_or_init(|| {
        let (send, lines) = channel::<Vec<u8>>();
        let q: &'static Queue =
            Box::leak(Box::new(Queue { send: Mutex::new(send), pending: Mutex::new(0), written: Condvar::new() }));
        let spawned = std::thread::Builder::new().name("larp-log".into()).spawn(move || {
            for line in lines {
                let mut err = std::io::stderr().lock();
                let _ = err.write_all(&line);
                let _ = err.flush();
                drop(err);
                let mut n = q.pending.lock().unwrap_or_else(|e| e.into_inner());
                *n = n.saturating_sub(1);
                q.written.notify_all();
            }
        });
        spawned.ok().map(|_| q)
    })
}

/// Waits up to [`DRAIN`] until the lines queued so far are written.
pub fn flush() {
    if !threaded() {
        return;
    }
    let Some(q) = queue() else { return };
    let mut n = q.pending.lock().unwrap_or_else(|e| e.into_inner());
    let until = std::time::Instant::now() + DRAIN;
    while *n > 0 {
        let left = until.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            break;
        }
        n = q.written.wait_timeout(n, left).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// One event's text, gathered while it is formatted and handed on when the
/// formatting is done (dropped).
struct Line {
    bytes: Vec<u8>,
    queued: bool,
}

impl Write for Line {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for Line {
    fn drop(&mut self) {
        if self.bytes.is_empty() {
            return;
        }
        let bytes = std::mem::take(&mut self.bytes);
        if self.queued
            && let Some(q) = queue()
        {
            *q.pending.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            if q.send.lock().unwrap_or_else(|e| e.into_inner()).send(bytes).is_ok() {
                return;
            }
            // (The thread is gone: undo the count; the line is lost with it.)
            let mut n = q.pending.lock().unwrap_or_else(|e| e.into_inner());
            *n = n.saturating_sub(1);
            return;
        }
        flush();
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(&bytes);
        let _ = err.flush();
    }
}

impl<'a> MakeWriter<'a> for Lines {
    type Writer = Line;

    fn make_writer(&'a self) -> Line {
        Line { bytes: Vec::new(), queued: false }
    }

    fn make_writer_for(&'a self, meta: &tracing::Metadata<'_>) -> Line {
        // `warn` and `error` rank below `info` in tracing's order.
        Line { bytes: Vec::with_capacity(256), queued: *meta.level() > tracing::Level::WARN }
    }
}
