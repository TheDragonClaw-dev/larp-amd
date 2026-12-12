//! The buffers of host copies of title memory, kept for the next copy of
//! their size instead of made and freed each time.
//!
//! While the view narrows (a scope, an aim), the title lets go of the
//! buffer objects of what leaves the view and registers them again as it
//! comes back. Each one comes back to a new host copy (`crate::shadow`
//! `lookup`), and a new copy was a committed resource of its own: a
//! graphics-kernel allocation of about 0.4 ms, about 200 a frame while
//! panning with a magnifying scope, on whichever recording thread met the
//! slot first. As many copies were dropped as made.
//!
//! So a dropped copy's buffer comes here, and a new copy of the same kind
//! and size takes it. It's taken in only once nothing else holds it (its
//! COM count is the pool's alone: no descriptor slot keeps it, no list
//! holds it, nothing is retired with it, so no submission that names it is
//! unfinished). A buffer still held when its copy drops is watched, and taken
//! in once it is free. A thread of its own (`larp-copy-pool`, below normal
//! priority, as the layer's other helper threads) zeroes what is given back,
//! makes ahead the sizes asked for lately, and lets go of what has gone
//! unused for [`IDLE`].
//!
//! Two kinds, the two whose bytes need no zeros from the allocation:
//! - [`Kind::Shared`]: a mirrored copy in the PC's memory
//!   (`Host::shared_buffer`, mapped), below `CARD_LEAST`. A committed buffer
//!   starts zeroed and a refresh may leave parts unwritten, so a buffer given
//!   back is zeroed through its mapping, on the pool's thread, before it is
//!   taken again.
//! - [`Kind::Card`]: an uploaded copy of a buffer object
//!   (`Host::uav_buffer`). Its first upload writes the object's bytes, and
//!   the card zeroes the rest of the buffer in the same batch (a shader may
//!   read up to the buffer's end: `Shadow::first_tail`), before any list can
//!   read it; a recycled one that gets no first upload is made again new
//!   (`crate::shadow` `lookup`).
//!
//! Copies of memory the GPU owns, windows, the fed heap's and pieces are not
//! pooled.
//!
//! **Switches** (read once at start; `options.ini` `exp_copy_pool` and
//! `copy_pool_mb`):
//! - `LARP_EXP_COPY_POOL` (experimental): unset or `1`, on (the default);
//!   `0` or `off`: every copy's buffer is made new and freed at its drop, as
//!   before.
//! - `LARP_COPY_POOL_MB`: the most memory kept unused in the pool, in MiB,
//!   for each kind (the PC's memory, and the card's): 16 to 4096, default
//!   128. The pool holds about what the busiest second of the last minute
//!   took (64 MiB while panning a scope) and lets the rest go after
//!   [`IDLE`]; this caps it.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// What a pooled buffer is.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum Kind {
    /// `Host::shared_buffer`: in the PC's memory, mapped.
    Shared,
    /// `Host::uav_buffer`: in the card's memory.
    Card,
}

/// The largest buffer kept: bigger copies are rare.
const LARGEST: u64 = 4 << 20;
/// A size's buffers kept come to this many bytes at most (or the pool's
/// cap, if lower), or [`MOST_PER_SIZE`] buffers if that is more: 1,024 of
/// the 64 KiB that nearly every churned copy is.
const MOST_BYTES_PER_SIZE: u64 = 64 << 20;
const MOST_PER_SIZE: usize = 128;
/// A buffer not taken for this long is let go (down to the stock kept).
const IDLE: Duration = Duration::from_secs(10);
/// How long a size's busiest second is remembered, in seconds: the stock
/// kept ready is what that second took.
const PEAK_SECONDS: usize = 60;
/// Buffers given back while still held elsewhere, watched at most (the
/// oldest let go past it).
const MOST_LATER: usize = 32_768;
/// Made ahead at most per round of the thread.
const AHEAD_PER_ROUND: usize = 48;
const ROUND: Duration = Duration::from_millis(20);

/// Whether the pool is on: `LARP_EXP_COPY_POOL`, on unless `0` or `off`.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_EXP_COPY_POOL").map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off"));
        tracing::info!(on, most_idle_mib = most_idle() >> 20, "copy pool (LARP_EXP_COPY_POOL, LARP_COPY_POOL_MB)");
        on
    })
}

/// The most idle bytes kept per kind: `LARP_COPY_POOL_MB`, 16 to 4096;
/// unset or `default`: 128, or 64 on a small card
/// (`crate::cardmem::small_card`, an 8 GB card).
fn most_idle() -> u64 {
    // The setting is read once; the default follows the card, decided once
    // the card's figures are known.
    static SET: OnceLock<Option<u64>> = OnceLock::new();
    let set = *SET.get_or_init(|| {
        std::env::var("LARP_COPY_POOL_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|mb| mb.clamp(16, 4096))
    });
    set.unwrap_or_else(|| if crate::cardmem::small_card() { 64 } else { 128 }) << 20
}

/// The most buffers of `size` kept (ready and being zeroed).
fn most_of(size: u64) -> usize {
    ((MOST_BYTES_PER_SIZE.min(most_idle()) / size.max(1)) as usize).max(MOST_PER_SIZE)
}

struct Entry {
    buffer: ID3D12Resource,
    /// The mapping (Shared), or null.
    data: *mut u8,
    since: Instant,
}

// SAFETY: the resource is free-threaded; `data` is its mapping, written
// only by whoever holds the entry.
unsafe impl Send for Entry {}

#[derive(Default)]
struct Size {
    /// Ready to take (zeroed, for Shared).
    ready: VecDeque<Entry>,
    /// Given back, to be zeroed by the thread (Shared).
    dirty: Vec<Entry>,
    /// Takes in the current second.
    asked: u32,
    /// The takes of each of the last [`PEAK_SECONDS`] seconds.
    seconds: VecDeque<u32>,
}

impl Size {
    /// The most takes in one second lately: the stock kept ready.
    fn peak(&self, size: u64) -> usize {
        (self.seconds.iter().copied().max().unwrap_or(0).max(self.asked) as usize).min(most_of(size))
    }
}

#[derive(Default)]
struct Pool {
    sizes: BTreeMap<(Kind, u64), Size>,
    /// Given back while something else held the buffer (a descriptor slot,
    /// a list, a retirement): taken in once the pool's is the only reference.
    later: VecDeque<((Kind, u64), Entry)>,
    /// Idle bytes per kind (ready and dirty).
    idle: [u64; 2],
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);
static WAKE: Condvar = Condvar::new();
static STARTED: AtomicBool = AtomicBool::new(false);

/// Counts since the start: [0] takes answered from the pool, [1] takes that
/// made new, [2] buffers taken in, [3] refused (the pool full), [4] made
/// ahead, [5] let go idle.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn kind_index(kind: Kind) -> usize {
    match kind {
        Kind::Shared => 0,
        Kind::Card => 1,
    }
}

fn lock() -> std::sync::MutexGuard<'static, Option<Pool>> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A buffer of `kind` and `size` (a multiple of 64 KiB) from the pool, with
/// its mapping (Shared), or `None`: make one. Counts the ask for the
/// thread's making ahead.
pub(crate) fn take(kind: Kind, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !on() || size > LARGEST {
        return None;
    }
    start();
    let mut guard = lock();
    let pool = guard.get_or_insert_with(Pool::default);
    let s = pool.sizes.entry((kind, size)).or_default();
    s.asked = s.asked.saturating_add(1);
    match s.ready.pop_front() {
        Some(e) => {
            pool.idle[kind_index(kind)] -= size;
            COUNTS[0].fetch_add(1, Relaxed);
            Some((e.buffer, e.data))
        }
        None => {
            COUNTS[1].fetch_add(1, Relaxed);
            drop(guard);
            WAKE.notify_one();
            None
        }
    }
}

/// `buffer` (`kind`, `size`; `data` its mapping for Shared), whose copy was
/// dropped: kept for the next copy of its size, or let go. `alone`: nothing
/// else holds it; else the pool watches it and takes it in once nothing
/// else does.
pub(crate) fn give(kind: Kind, size: u64, buffer: ID3D12Resource, data: *mut u8, alone: bool) {
    if !on() || size > LARGEST || (kind == Kind::Shared && data.is_null()) {
        return;
    }
    let entry = Entry { buffer, data, since: Instant::now() };
    let mut guard = lock();
    let pool = guard.get_or_insert_with(Pool::default);
    // A refused or overflowing buffer is let go with the lock let go: a
    // release is a graphics-kernel call, and recording threads take this
    // lock.
    let refused: Vec<Entry> = if alone {
        take_in(pool, kind, size, entry).into_iter().collect()
    } else {
        pool.later.push_back(((kind, size), entry));
        let over = pool.later.len().saturating_sub(MOST_LATER);
        pool.later.drain(..over).map(|(_, e)| e).collect()
    };
    drop(guard);
    COUNTS[3].fetch_add(refused.len() as u64, Relaxed);
}

/// Keeps `entry` (held by nothing else) for the next copy of its size, or,
/// if the pool is full, returns it, to be let go with the lock let go.
#[must_use]
fn take_in(pool: &mut Pool, kind: Kind, size: u64, mut entry: Entry) -> Option<Entry> {
    let k = kind_index(kind);
    let s = pool.sizes.entry((kind, size)).or_default();
    if pool.idle[k] + size > most_idle() || s.ready.len() + s.dirty.len() >= most_of(size) {
        return Some(entry);
    }
    pool.idle[k] += size;
    COUNTS[2].fetch_add(1, Relaxed);
    entry.since = Instant::now();
    match kind {
        Kind::Shared => s.dirty.push(entry),
        Kind::Card => s.ready.push_back(entry),
    }
    None
}

fn start() {
    if STARTED.swap(true, Relaxed) {
        return;
    }
    let _ = std::thread::Builder::new().name("larp-copy-pool".into()).spawn(run);
}

fn run() {
    #[cfg(windows)]
    // SAFETY: this thread's own priority.
    unsafe {
        use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let mut second = Instant::now();
    loop {
        // Woken by a take that found none, or each round.
        drop(WAKE.wait_timeout(lock(), ROUND));
        let new_second = second.elapsed() >= Duration::from_secs(1);
        if new_second {
            second = Instant::now();
        }
        // The buffers given back while held: the counts are read with the
        // lock let go (the list is taken out, and what is still held put
        // back ahead of what came meanwhile).
        let waiting = std::mem::take(&mut lock().get_or_insert_with(Pool::default).later);
        let (alone, held): (Vec<_>, Vec<_>) =
            waiting.into_iter().partition(|(_, e)| crate::host::references(&e.buffer) == 1);
        // What to zero, to make, and to let go: chosen under the lock, done
        // outside it.
        let mut dirty: Vec<((Kind, u64), Entry)> = Vec::new();
        let mut make: Vec<(Kind, u64)> = Vec::new();
        let mut old: Vec<Entry> = Vec::new();
        let mut refused: Vec<Entry> = Vec::new();
        {
            let mut guard = lock();
            let pool = guard.get_or_insert_with(Pool::default);
            let newer = std::mem::take(&mut pool.later);
            pool.later = held.into_iter().chain(newer).collect();
            for ((kind, size), e) in alone {
                refused.extend(take_in(pool, kind, size, e));
            }
            let mut freed = [0u64; 2];
            for (&(kind, size), s) in pool.sizes.iter_mut() {
                dirty.extend(s.dirty.drain(..).map(|e| ((kind, size), e)));
                if new_second {
                    s.seconds.push_back(s.asked);
                    if s.seconds.len() > PEAK_SECONDS {
                        s.seconds.pop_front();
                    }
                    s.asked = 0;
                    // Unused too long: let go (the oldest are at the front),
                    // down to the stock kept.
                    let keep = s.peak(size);
                    while s.ready.len() > keep && s.ready.front().is_some_and(|e| e.since.elapsed() >= IDLE) {
                        if let Some(e) = s.ready.pop_front() {
                            freed[kind_index(kind)] += size;
                            old.push(e);
                        }
                    }
                }
                // Ahead: the stock, less what is ready or being zeroed.
                let want = s.peak(size);
                let have = s.ready.len() + dirty.iter().filter(|(k, _)| *k == (kind, size)).count();
                for _ in have..want {
                    if make.len() >= AHEAD_PER_ROUND {
                        break;
                    }
                    make.push((kind, size));
                }
            }
            pool.idle[0] -= freed[0];
            pool.idle[1] -= freed[1];
        }
        COUNTS[3].fetch_add(refused.len() as u64, Relaxed);
        COUNTS[5].fetch_add(old.len() as u64, Relaxed);
        drop((refused, old));
        // Zeroed through the mapping, then ready.
        if !dirty.is_empty() {
            for ((_, size), e) in &dirty {
                // SAFETY: the buffer's mapping, `size` bytes, held by none
                // but this entry.
                unsafe { std::ptr::write_bytes(e.data, 0, *size as usize) };
            }
            let mut guard = lock();
            let pool = guard.get_or_insert_with(Pool::default);
            for (key, e) in dirty {
                pool.sizes.entry(key).or_default().ready.push_back(e);
            }
        }
        // Made ahead.
        for (kind, size) in make {
            let Some(host) = crate::host::host() else { break };
            let made = match kind {
                Kind::Shared => host.shared_buffer(crate::hostmem::Pool::Copies, size),
                Kind::Card => host.uav_buffer(crate::hostmem::Pool::Copies, size).map(|b| (b, std::ptr::null_mut())),
            };
            let Some((buffer, data)) = made else { break };
            COUNTS[4].fetch_add(1, Relaxed);
            let entry = Entry { buffer, data, since: Instant::now() };
            let mut guard = lock();
            let pool = guard.get_or_insert_with(Pool::default);
            let k = kind_index(kind);
            if pool.idle[k] + size > most_idle() {
                drop(guard);
                drop(entry);
                break;
            }
            pool.idle[k] += size;
            pool.sizes.entry((kind, size)).or_default().ready.push_back(entry);
        }
    }
}

/// For the log's memory line: what the pool did since the start (`None`
/// when it is off).
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    let c = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let idle = lock().as_ref().map_or([0, 0], |p| p.idle);
    Some(format!(
        "copy pool: {} copies' buffers taken from the pool, {} made new; {} taken in, {} refused; {} made \
         ahead, {} let go unused; unused now {} MiB in the PC's memory, {} MiB on the card",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        idle[0] >> 20,
        idle[1] >> 20
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stock_follows_the_busiest_second_within_the_caps() {
        // The default cap (128 MiB a kind; 64 MiB a size): 1,024 of 64 KiB,
        // at least 128 of anything.
        assert_eq!(most_of(64 << 10), 1024);
        assert_eq!(most_of(4 << 20), MOST_PER_SIZE);
        let mut s = Size::default();
        s.seconds.extend([3, 40, 7]);
        s.asked = 5;
        assert_eq!(s.peak(64 << 10), 40);
        s.seconds.push_back(5000);
        assert_eq!(s.peak(64 << 10), 1024);
    }
}
