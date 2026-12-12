//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers (two of card heaps while they are made
//! ahead, [`spares`]): made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **Made ahead** (experimental, [`ahead`]). Making a heap can take the
//! driver tens of milliseconds (an upload heap 75 ms; card heaps 3-6 ms in
//! one session, 43-99 ms in others), and the thread whose take found no room
//! waited for it: a disk worker's detile, or the title's recording thread
//! inside a ray tracing structure's rehydration, with the other recording
//! threads and the submissions standing still meanwhile. So once a kind's
//! free room falls under half a heap, the next heap is made on a thread of
//! its own ([`make_ahead`]) and installed empty; a take only makes one itself
//! when that is still not done. Card heaps are kept a heap and a half ahead
//! (four were once made on the title's threads within 2.3 s at a city
//! entry), only while the card's budget allows ([`card_has_room`]), and a
//! take that still makes one says so.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }
}

struct Heap {
    heap: ID3D12Heap,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
}

impl Heap {
    fn empty(&self) -> bool {
        self.free_bytes == HEAP
    }
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: Mutex<[Pool; 4]> = Mutex::new([
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
]);

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released, heaps made ahead.
static COUNT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn pools() -> std::sync::MutexGuard<'static, [Pool; 4]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Two takes short of room at once make a heap each; one
/// that empties goes by the rule for empty heaps, as any other.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        let fullest = pool
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref()?;
                let (&at, &n) = h.free.iter().find(|&(_, &n)| n >= len)?;
                Some((h.free_bytes, i, at, n))
            })
            .min_by_key(|&(free, ..)| free);
        if let Some((_, i, at, n)) = fullest
            && let Some(h) = pool.heaps[i].as_mut()
        {
            h.free.remove(&at);
            if n > len {
                h.free.insert(at + len, n - len);
            }
            h.free_bytes -= len;
            let heap = h.heap.clone();
            let short = short_of_room(kind, pool);
            drop(pools);
            if short {
                make_ahead(device, kind);
            }
            return Some((heap, i, at));
        }
        if pool.refused {
            return None;
        }
    }
    // No room: made here, on the taking thread (for a card heap often the
    // title's recording thread, in a ray tracing structure's build). With the
    // heaps made ahead, said, with why none was ready.
    let began = std::time::Instant::now();
    let heap = make_heap(device, kind)?;
    let took = began.elapsed();
    TAKER_MADE[kind as usize].fetch_add(1, Ordering::Relaxed);
    if kind == Kind::Card && ahead(kind) {
        said_taker_made(took, &std::panic::Location::caller().to_string());
    }
    let number = install(kind, &heap, len);
    if ahead(kind) {
        make_ahead(device, kind);
    }
    Some((heap, number, 0))
}

/// Which heaps are made ahead of need ([`make_ahead`]). Experimental switch
/// `LARP_EXP_HEAPS_AHEAD` (read once; `options.ini` `exp_heaps_ahead`):
/// - unset or `1` (on, the default): every kind. Heaps in the PC's memory
///   (upload, read-back, shared) are made once a kind's free room falls under
///   half a heap; card heaps are kept a heap and a half ahead while the
///   card's budget allows, and two empty ones are kept;
/// - `pc`: only heaps in the PC's memory; card heaps as before;
/// - `0` or `off`: none; a take that finds no room makes the heap itself, as
///   before.
///
/// A heap made ahead is 128 MiB more committed (or of the card's memory)
/// before it is needed.
fn ahead(kind: Kind) -> bool {
    #[derive(Clone, Copy, PartialEq)]
    enum Ahead {
        Off,
        Pc,
        All,
    }
    static AHEAD_OF: std::sync::OnceLock<Ahead> = std::sync::OnceLock::new();
    let mode = *AHEAD_OF.get_or_init(|| {
        // Unset or `default`: all kinds, but on a small card (`crate::cardmem::small_card`,
        // an 8 GB card) the PC's memory only, so no empty card heaps are held ahead of
        // need where the textures need the room most. `on` or `all`: all kinds, any card.
        let mode = match std::env::var("LARP_EXP_HEAPS_AHEAD").map(|v| v.trim().to_ascii_lowercase()) {
            Ok(v) if v == "0" || v == "off" => Ahead::Off,
            Ok(v) if v == "pc" => Ahead::Pc,
            Ok(v) if v != "default" && !v.is_empty() => Ahead::All,
            _ if crate::cardmem::small_card() => Ahead::Pc,
            _ => Ahead::All,
        };
        let said = match mode {
            Ahead::Off => "off",
            Ahead::Pc => "heaps in the PC's memory only",
            Ahead::All => "all kinds",
        };
        tracing::info!("heaps: made ahead of need (LARP_EXP_HEAPS_AHEAD): {said}");
        mode
    });
    match mode {
        Ahead::Off => false,
        Ahead::Pc => kind != Kind::Card,
        Ahead::All => true,
    }
}

/// Heaps a take made itself (no room, none made ahead), by kind.
static TAKER_MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Times a card heap was not made ahead because the card's budget did not
/// allow it ([`card_has_room`]).
static BUDGET_SAID_NO: AtomicU64 = AtomicU64::new(0);

/// Empty heaps a kind keeps ([`put_back`]): two for card heaps while they
/// are made two ahead ([`short_of_room`]), one otherwise.
fn spares(kind: usize) -> usize {
    if kind == Kind::Card as usize && ahead(Kind::Card) { 2 } else { 1 }
}

/// A take made a card heap itself: said (at most once a second), with the
/// card's figures and why none was made ahead, so a run's log tells a
/// budget refusal from a burst that outran the heaps made ahead.
fn said_taker_made(took: std::time::Duration, at: &str) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|l| l.elapsed() < std::time::Duration::from_secs(1)) {
        return;
    }
    *last = Some(std::time::Instant::now());
    drop(last);
    let free: u64 = pools()[Kind::Card as usize].heaps.iter().flatten().map(|h| h.free_bytes).sum();
    let figures = crate::cardmem::figures();
    tracing::info!(
        ms = took.as_secs_f64() * 1e3,
        at,
        free_mb = free >> 20,
        used_mb = figures.as_ref().map(|f| f.used >> 20),
        budget_mb = figures.as_ref().map(|f| f.budget >> 20),
        made_by_takes = TAKER_MADE[Kind::Card as usize].load(Ordering::Relaxed),
        budget_said_no = BUDGET_SAID_NO.load(Ordering::Relaxed),
        made_ahead = COUNT[4].load(Ordering::Relaxed),
        "heaps: a card heap was made by the take that needed it (none ready ahead)"
    );
}

/// Free room under which a heap of a kind in the PC's memory is made ahead,
/// on a thread of its own ([`make_ahead`]).
const AHEAD: u64 = HEAP / 2;

/// One heap made ahead at a time, per kind.
static MAKING_AHEAD: [std::sync::atomic::AtomicBool; 4] = [const { std::sync::atomic::AtomicBool::new(false) }; 4];

/// Whether `pool`, of `kind`, has so little room left that a heap is made
/// ahead ([`ahead`]). Heaps in the PC's memory: under half a heap free. Card
/// heaps: under a heap and a half free (two made ahead in turn), and only
/// while the card's use with one more stays within its budget. That is the
/// budget, not the layer's lower target: a take makes the card heap it needs
/// whatever the budget, so holding back at the target only moved the making
/// onto the title's threads (four in 2.3 s at a city entry, 43-72 ms each).
fn short_of_room(kind: Kind, pool: &Pool) -> bool {
    let free: u64 = pool.heaps.iter().flatten().map(|h| h.free_bytes).sum();
    match kind {
        _ if pool.refused || !ahead(kind) => false,
        Kind::Card => {
            if free >= HEAP + AHEAD {
                return false;
            }
            let room = card_has_room();
            if !room {
                BUDGET_SAID_NO.fetch_add(1, Ordering::Relaxed);
            }
            room
        }
        _ => free < AHEAD,
    }
}

/// Whether the card's use with one more heap stays within its budget; with
/// no figures, it does.
fn card_has_room() -> bool {
    crate::cardmem::figures().is_none_or(|f| f.used + HEAP <= f.budget)
}

/// Makes a heap of `kind` on a thread of its own and installs it empty,
/// unless one is being made already or there is room enough by then: so
/// that the take that would have run out of room finds it, instead of
/// making one itself.
fn make_ahead(device: &ID3D12Device, kind: Kind) {
    if MAKING_AHEAD[kind as usize].swap(true, Ordering::AcqRel) {
        return;
    }
    let device = device.clone();
    let spawned = std::thread::Builder::new().name("larp-heaps-ahead".into()).spawn(move || {
        // Until there is room enough (card heaps: two in turn).
        while short_of_room(kind, &pools()[kind as usize]) {
            let Some(heap) = make_heap(&device, kind) else { break };
            install(kind, &heap, 0);
            COUNT[4].fetch_add(1, Ordering::Relaxed);
        }
        MAKING_AHEAD[kind as usize].store(false, Ordering::Release);
    });
    if spawned.is_err() {
        MAKING_AHEAD[kind as usize].store(false, Ordering::Release);
    }
}

/// A new heap of `kind`, made with no lock held; `None` (and the kind
/// refused from then on) if the driver makes none.
fn make_heap(device: &ID3D12Device, kind: Kind) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.ok().and(heap) else {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if !pool.refused {
            pool.refused = true;
            tracing::warn!(kind = kind as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
        }
        return None;
    };
    crate::made::at("heap of placed buffers", HEAP);
    crate::hostmem::heap_of_pieces(kind.place(), HEAP);
    crate::host::name(&heap, || "a heap of placed buffers".into());
    Some(heap)
}

/// Installs `heap` in its kind's table, in a free number looked for under
/// the lock, with a first piece of `len` bytes at 0 taken (none: 0); its
/// number.
fn install(kind: Kind, heap: &ID3D12Heap, len: u64) -> usize {
    let mut free = BTreeMap::new();
    if HEAP > len {
        free.insert(len, HEAP - len);
    }
    let made = Heap { heap: heap.clone(), free, free_bytes: HEAP - len };
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    }
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back").
fn put_back(kind: usize, heap: usize, mut at: u64, mut len: u64) {
    let released = {
        let mut pools = pools();
        let pool = &mut pools[kind];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free_bytes += len;
        if let Some((&before, &n)) = h.free.range(..at).next_back()
            && before + n == at
        {
            h.free.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = h.free.get(&(at + len)) {
            h.free.remove(&(at + len));
            len += n;
        }
        h.free.insert(at, len);
        // Card heaps made ahead keep two spares ([`spares`]), the others one.
        let other_empty =
            || pool.heaps.iter().enumerate().filter(|(i, h)| *i != heap && h.as_ref().is_some_and(Heap::empty)).count();
        if pool.heaps[heap].as_ref().is_some_and(Heap::empty) && other_empty() >= spares(kind) {
            pool.heaps[heap].take()
        } else {
            None
        }
    };
    // Dropped outside the lock: the host's release of the heap.
    if let Some(h) = released {
        let place = if kind == Kind::Card as usize { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
        crate::hostmem::heap_of_pieces_gone(place, HEAP);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start, heaps
/// made ahead since the start.
pub(crate) fn counts() -> [u64; 6] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
        COUNT[4].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

    fn heaps_of(kind: Kind) -> (usize, usize) {
        let pools = pools();
        let p = &pools[kind as usize];
        (p.heaps.iter().flatten().count(), p.heaps.iter().flatten().filter(|h| h.empty()).count())
    }

    fn upload_heaps() -> (usize, usize) {
        heaps_of(Kind::Upload)
    }

    fn settled() {
        let start = std::time::Instant::now();
        while MAKING_AHEAD.iter().any(|m| m.load(Ordering::Acquire)) {
            assert!(start.elapsed() < std::time::Duration::from_secs(10), "the heap made ahead");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Upload heaps run short of room: the next one is made ahead, on its
    /// thread, so the take that needs it finds it made. Card heaps too, with
    /// no budget figures to stop it (no host here): two ahead, and two kept
    /// spare. With the switch on (`LARP_EXP_HEAPS_AHEAD` unset or `1`).
    #[test]
    fn a_heap_is_made_before_a_take_runs_short() {
        if !ahead(Kind::Card) {
            eprintln!("LARP_EXP_HEAPS_AHEAD is not on: skipped");
            return;
        }
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain creation.
        if unsafe { windows::Win32::Graphics::Direct3D12::D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device: skipped");
            return;
        }
        let device = device.unwrap();
        let ahead = COUNT[4].load(Ordering::Relaxed);
        let mut taken = Vec::new();
        // Four 32 MiB pieces fill a heap; at the third, under half a heap is left.
        for n in 1..=4 {
            taken.push(take(&device, Kind::Upload, MOST).expect("a piece"));
            settled();
            let (heaps, empty) = upload_heaps();
            if n >= 3 {
                assert_eq!(empty, 1, "after piece {n}: one heap made ahead, still empty ({heaps} heaps)");
            }
        }
        assert!(COUNT[4].load(Ordering::Relaxed) > ahead, "a heap made ahead");
        let before = upload_heaps().0;
        // The fifth piece lies in the heap made ahead: no heap is made for it.
        taken.push(take(&device, Kind::Upload, MOST).expect("a piece"));
        assert_eq!(upload_heaps().0, before, "the take made no heap of its own");
        settled();
        // Card heaps: kept a heap and a half ahead, so after the first take's
        // heap no take makes one itself.
        let by_takes = TAKER_MADE[Kind::Card as usize].load(Ordering::Relaxed);
        let mut cards = Vec::new();
        for _ in 0..3 {
            cards.push(take(&device, Kind::Card, MOST).expect("a card piece"));
            settled();
        }
        assert_eq!(heaps_of(Kind::Card).1, 2, "two card heaps made ahead, still empty");
        assert_eq!(TAKER_MADE[Kind::Card as usize].load(Ordering::Relaxed) - by_takes, 1, "only the first take made a heap");
        for (_, number, at) in cards {
            put_back(Kind::Card as usize, number, at, MOST);
        }
        settled();
        assert_eq!(heaps_of(Kind::Card), (2, 2), "all given back: two card spares left");
        for (_, number, at) in taken {
            put_back(Kind::Upload as usize, number, at, MOST);
        }
        settled();
        let (heaps, empty) = upload_heaps();
        assert_eq!((heaps, empty), (1, 1), "all given back: one spare left");
    }
}
