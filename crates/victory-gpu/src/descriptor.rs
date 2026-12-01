//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(any(windows, test))]
mod slots;

thread_local! {
    /// Set while this thread runs the pass over textures picked by index
    /// (`crate::draw::State::heap_textures`): its waits for the locks below
    /// are counted apart from other threads' ([`LOCK_WAITS`]).
    pub(crate) static IN_TEXTURE_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Nanoseconds threads waited for a lock another thread held, since the
/// last 5-second line: the queue of textures picked by index's
/// (`host::TextureQueue`) by the texture pass's thread and by the others
/// (the threads that note slot writes in it), then the table of views'
/// ([`VIEWS`]) likewise. Only waits are counted: a lock taken at once costs
/// nothing here (`try_lock` first).
pub(crate) static LOCK_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A wait for lock `which` (0: the texture queue's, 1: the views table's)
/// that began at `started` is over: counted in [`LOCK_WAITS`].
pub(crate) fn waited(which: usize, started: std::time::Instant) -> u64 {
    let other = usize::from(!IN_TEXTURE_PASS.get());
    let ns = started.elapsed().as_nanos() as u64;
    LOCK_WAITS[2 * which + other].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    ns
}

/// The places that take the lock of the queue of textures picked by index
/// (`host::TextureQueue`), counted apart in [`QUEUE_LOCK`].
pub(crate) mod queue_site {
    /// The pass asks what is known of a slot, or tells what came of it.
    pub(crate) const TELL: usize = 0;
    /// The pass takes the slots due and the queue's counts.
    pub(crate) const DUE: usize = 1;
    /// Slots made due by memory mapped, unmapped or written, by room on
    /// the card again, by levels waiting for it.
    pub(crate) const MADE_DUE: usize = 2;
    /// A slot's record made, copied in or made by a draw or the pass: the
    /// slot queued, kept, or taken out.
    pub(crate) const WRITE: usize = 3;
    /// A draw read the slot through a table: taken out.
    pub(crate) const TABLE: usize = 4;
    /// Slots made stale by a newer view of other memory: taken out.
    pub(crate) const STALE: usize = 5;
    /// Anything else (counts for the lines, the bakes' news).
    pub(crate) const OTHER: usize = 6;
    pub(crate) const COUNT: usize = 7;
}

/// Since the last 5-second line, by [`queue_site`]: the times the texture
/// queue's lock was taken; the nanoseconds threads waited for it; the
/// nanoseconds it was held by the places that hold it for many slots at a
/// time (the slots due, slots made due, stale views); and the times it was
/// not taken because what was asked would have changed nothing
/// (`host::QueueMarks`).
pub(crate) static QUEUE_LOCK: [[std::sync::atomic::AtomicU64; queue_site::COUNT]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; queue_site::COUNT] }; 4];

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                {
                    let mut batch = host::QueueFlusher::new(&h);
                    for i in pending.drain(..) {
                        batch.mirror(i, self.start + u64::from(i) * step, false);
                    }
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

#[cfg(windows)]
fn mirror_in_heaps(heaps: &[(u64, u64, usize)], handle: u64) {
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock the caller holds.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    mirror_slots(heap, [(index, handle)]);
}

#[cfg(windows)]
fn mirror_slots(heap: &Heap, slots: impl IntoIterator<Item = (u32, u64)>) {
    let host = match heap.host.get() {
        Some(host) => host,
        None => {
            let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
            let Some(host) = heap.host.get() else {
                pending.extend(slots.into_iter().map(|(index, _)| index));
                return;
            };
            host
        }
    };
    if let Some(host) = host {
        // One batch of the texture queue's writes for all of them (`QueueFlusher`).
        let mut batch = host::QueueFlusher::new(host);
        for (index, handle) in slots {
            batch.mirror(index, handle, false);
        }
    }
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    mirror_in_heaps(&heaps, handle);
}

/// Mirrors a sequence of `(dst, count)` ranges of stride `step`, hoisting
/// `SHADER_HEAPS` lookup and batching [`host::QueueFlusher`] across consecutive
/// ranges targeting the same shader-visible heap.
#[cfg(windows)]
fn mirror_ranges(step: u64, ranges: impl Iterator<Item = (u64, u32)>) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.is_empty() {
        return;
    }
    struct Active<'a> {
        start: u64,
        end: u64,
        heap: &'a Heap,
        batch: Option<host::QueueFlusher<'a>>,
    }
    fn mirror_into<'a>(
        step: u64,
        heap: &'a Heap,
        batch: &mut Option<host::QueueFlusher<'a>>,
        first: u32,
        dst: u64,
        count: u32,
    ) {
        if let Some(batch) = batch.as_mut() {
            for i in 0..count {
                let index = first + i;
                if index >= heap.desc.count {
                    break;
                }
                batch.mirror(index, dst + u64::from(i) * step, false);
            }
            return;
        }
        if let Some(host) = heap.host.get() {
            if let Some(host) = host {
                let mut b = host::QueueFlusher::new(host);
                for i in 0..count {
                    let index = first + i;
                    if index >= heap.desc.count {
                        break;
                    }
                    b.mirror(index, dst + u64::from(i) * step, false);
                }
                *batch = Some(b);
            }
            return;
        }
        let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
        match heap.host.get() {
            None => {
                let avail = heap.desc.count.saturating_sub(first).min(count);
                pending.extend(first..first + avail);
            }
            Some(host) => {
                drop(pending);
                if let Some(host) = host {
                    let mut b = host::QueueFlusher::new(host);
                    for i in 0..count {
                        let index = first + i;
                        if index >= heap.desc.count {
                            break;
                        }
                        b.mirror(index, dst + u64::from(i) * step, false);
                    }
                    *batch = Some(b);
                }
            }
        }
    }
    let mut active: Option<Active<'_>> = None;
    for (dst, count) in ranges {
        if count == 0 {
            continue;
        }
        let Some(len) = u64::from(count).checked_mul(step) else {
            continue;
        };
        let Some(range_end) = dst.checked_add(len) else {
            continue;
        };
        if let Some(cur) = active.as_mut()
            && dst >= cur.start
            && range_end <= cur.end
            && let Some(first) = cur.heap.index(dst)
            && dst - cur.start == u64::from(first) * step
        {
            mirror_into(step, cur.heap, &mut cur.batch, first, dst, count);
            continue;
        }
        active = None;
        let mut overlaps = heaps.iter().filter(|&&(start, end, _)| dst < end && start < range_end);
        let Some(&(start, end, at)) = overlaps.next() else {
            continue;
        };
        if dst < start || range_end > end || overlaps.next().is_some() {
            for i in 0..u64::from(count) {
                mirror_in_heaps(&heaps, dst + i * step);
            }
            continue;
        }
        // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
        // the `SHADER_HEAPS` lock we hold here.
        let heap = unsafe { &*(at as *const Heap) };
        let Some(first) = heap.index(dst) else {
            continue;
        };
        let Some(heap_step) = increment(heap.desc.kind).map(u64::from) else {
            continue;
        };
        if heap_step != step || dst - start != u64::from(first) * step {
            for i in 0..u64::from(count) {
                mirror_in_heaps(&heaps, dst + i * step);
            }
            continue;
        }
        let mut batch = heap.host.get().and_then(|h| h.as_ref()).map(host::QueueFlusher::new);
        mirror_into(step, heap, &mut batch, first, dst, count);
        let disjoint = !heaps.iter().any(|&(s, e, a)| a != at && s < end && start < e);
        if disjoint {
            active = Some(Active { start, end, heap, batch });
        }
    }
}

/// Mirrors `count` consecutive descriptors of stride `step` starting at `dst`,
/// hoisting the `SHADER_HEAPS` lookup when
/// `count > 1` and the range lies inside a single shader-visible heap.
#[cfg(windows)]
fn mirror_range(dst: u64, count: u32, step: u64) {
    if count == 0 {
        return;
    }
    if count == 1 {
        mirror(dst);
        return;
    }
    let Some(len) = u64::from(count).checked_mul(step) else {
        return;
    };
    let Some(range_end) = dst.checked_add(len) else {
        return;
    };
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut overlaps = heaps.iter().filter(|&&(start, end, _)| dst < end && start < range_end);
    let Some(&(start, end, at)) = overlaps.next() else {
        return;
    };
    if dst < start || range_end > end || overlaps.next().is_some() {
        drop(heaps);
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(first) = heap.index(dst) else {
        return;
    };
    let Some(heap_step) = increment(heap.desc.kind).map(u64::from) else {
        return;
    };
    if heap_step != step || dst - start != u64::from(first) * step {
        drop(heaps);
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
        return;
    }
    let count = heap.desc.count.saturating_sub(first).min(count);
    mirror_slots(heap, (0..count).map(|i| (first + i, dst + u64::from(i) * step)));
}

/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VICTORY_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VICTORY_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) = (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-heap-sync".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-heap-sync");
            // (The submitting thread waits for its rounds.)
            let mut priority = crate::cores::Priority::new();
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends.
            struct Over;
            impl Drop for Over {
                fn drop(&mut self) {
                    SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            loop {
                let mut r = rounds();
                let mut asked = r.0 != r.1;
                // Since the round before: when this thread's own is due, with
                // looks between ([`sync_ahead`]).
                let idle = std::time::Instant::now();
                while !asked {
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.0 != r.1;
                        continue;
                    };
                    // (Picked at every wait: `VICTORY_AB` may flip it.)
                    let look = sync_ahead();
                    let wait = if look { ahead_every().min(every.saturating_sub(idle.elapsed())) } else { every };
                    if look && wait < std::time::Duration::from_millis(1) && !wait.is_zero() {
                        // Awake, for less than the timer can sleep.
                        drop(r);
                        let began = std::time::Instant::now();
                        while began.elapsed() < wait && !SYNC_ROUNDS.0.try_lock().is_ok_and(|r| r.0 != r.1) {
                            std::hint::spin_loop();
                        }
                        r = rounds();
                        asked = r.0 != r.1;
                    } else {
                        let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, wait).unwrap_or_else(|e| e.into_inner());
                        r = back;
                        asked = r.0 != r.1;
                        if !over.timed_out() {
                            continue;
                        }
                    }
                    if asked || !look || idle.elapsed() >= every {
                        break;
                    }
                    // A look at the blocks lately written, until a round is
                    // asked for.
                    drop(r);
                    {
                        let _look = crate::timeline::span("the heaps' records, looked at ahead");
                        let stop = || SYNC_ROUNDS.0.try_lock().is_ok_and(|r| r.0 != r.1);
                        let _ = std::panic::catch_unwind(|| sync_heaps_ahead(None, ahead_window(), AHEAD_MOST, &stop));
                    }
                    r = rounds();
                    asked = r.0 != r.1;
                }
                drop(r);
                priority.keep();
                let _over = asked.then(|| {
                    last = std::time::Instant::now();
                    Over
                });
                let _round =
                    crate::timeline::span(if asked { "the heaps' records, for a submission" } else { "the heaps' records, early" });
                let round = if asked { Round::Asked } else { Round::Early };
                let _ = std::panic::catch_unwind(|| sync_heaps_as(None, sync_ahead(), round));
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

/// [`begin_sync_heaps`] for a submission that needs round `mark` (one that
/// began after what it reads was written, `crate::heap_marks`): asked for if
/// it has not been. 0: as [`begin_sync_heaps`]. Ported from
/// Belobug/VIctory-Belobug-AMD 673be0e and a609a2f.
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    drop(rounds);
    use crate::heap_marks::{EARLY_ROUNDS, LATE_ROUNDS, STATS};
    if asked {
        SYNC_ROUNDS.1.notify_all();
        STATS[LATE_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        STATS[EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// The number of a round of the heaps' records that begins after this call,
/// asked for if none is waiting to begin (at the title's submit: the round
/// runs while the submission waits in the line). 0 if the records are not
/// synced by a thread of their own (or it has not started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::heap_marks::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::heap_marks::STATS[crate::heap_marks::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// The number of the first round that begins after this call, not asked for
/// ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    let (from, to) = (at as u64, at as u64 + len as u64);
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, end, _)| from < end && start < to)
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    sync_heaps_as(None, sync_ahead(), Round::Other);
}

/// What a round of [`sync_heaps`] is made for ([`ROUNDS`]).
#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Round {
    /// Asked for by a submission, which waits for it.
    Asked = 0,
    /// The thread's own, between those ([`sync_early`]).
    Early = 1,
    /// Made by the caller itself (no thread, or a test).
    Other = 2,
}

/// [`sync_heaps`] of the heap at `only` alone (`None`: of all, as it is
/// called), noting where it found records new for the looks between rounds
/// if `stamp` says so ([`sync_ahead`]).
#[cfg(windows)]
fn sync_heaps_as(only: Option<usize>, stamp: bool, round: Round) {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let mut new = 0u64;
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut short = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let (pages_a_job, records_a_job) = sync_jobs();
    // (Picked once a round: `VICTORY_AB` may flip it between rounds.)
    let lean = sync_lean();
    let mut lean_unread = 0u64;
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        if only.is_some_and(|only| only != at) {
            continue;
        }
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        // With [`sync_lean`]: the end of the slots that have host slots, past
        // which nothing is asked about or read.
        let mirrored_end = lean.then(|| (start + u64::from(mirrored_count) * step) as usize);
        let (asked_from, asked_to) = sync_asked(start as usize, end as usize, mirrored_end, crate::watch::PAGE);
        lean_unread += (end as usize - asked_to) as u64;
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index.
        let before = host.copied_before(frame);
        let of_tables = std::sync::atomic::AtomicU64::new(0);
        crate::land::each_view(true, before.len().div_ceil(records_a_job), &|n| {
            let mut batch = host::QueueFlusher::new(host);
            for &index in before.chunks(records_a_job).nth(n).unwrap_or_default() {
                if host.copied_tabled(index, frame) {
                    of_tables.fetch_add(1, Relaxed);
                } else {
                    batch.mirror(index, start + u64::from(index) * step, false);
                }
            }
        });
        let of_tables = of_tables.into_inner();
        tabled += of_tables;
        mirrored += before.len() as u64 - of_tables;
        kinds[4] += before.len() as u64 - of_tables;
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        // Ranges of the heap to look at.
        let mut parts: Vec<(usize, usize)> = Vec::new();
        // Descriptor heap hooks: the slots the title's hooked writers and our own
        // calls wrote records into, in place of the changed pages.
        let hooked = crate::heap_hooks::adopted(start);
        if hooked {
            // First, a block that is not guarded any more (a change of mapping
            // opened it) is guarded again, and what was written there meanwhile is
            // noted: every write into the heap is a hooked one, or faults.
            let began = std::time::Instant::now();
            crate::heap_hooks::reguard(start, |from, to| written.take(from, to));
            spent[0] += since(began);
            for (first, n) in crate::heap_hooks::take(start).unwrap_or_default() {
                let from = start as usize + first as usize * step as usize;
                let to = from + n as usize * step as usize;
                // (Lean: not past the mirrored slots, which are not looked at.)
                let to = mirrored_end.map_or(to, |at| to.min(at));
                if from < to {
                    parts.push((from, to));
                }
            }
        } else {
            let began = std::time::Instant::now();
            let taken = written.take(asked_from, asked_to);
            spent[0] += since(began);
            parts = sync_parts(&taken, mirrored_end, crate::watch::PAGE);
        }
        // The hooks' runs are short: more of them a job.
        let pages_a_job = if hooked { pages_a_job.max(parts.len() / 48) } else { pages_a_job };
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        // (A hooked round is read through the kernel, as the donor's: a run of
        // marked slots is no page, and the heap's memory is read-only at the
        // title's addresses by design.)
        let in_place = sync_in_place() && step == 32 && crate::safecopy::on() && !hooked;
        let found: Vec<std::sync::Mutex<SyncPart>> = parts.chunks(pages_a_job).map(|_| Default::default()).collect();
        let scan = Scan { start, step, mirrored_count, samplers, in_place, hooked, lean, frame, host, copied: &copied };
        crate::land::each_view(true, found.len(), &|n| {
            let mut out = SyncPart::default();
            let mut room = ScanRoom::default();
            for &(from, to) in parts.chunks(pages_a_job).nth(n).unwrap_or_default() {
                let new = scan_part(&scan, from, to, &mut room, &mut out);
                // (For the looks between rounds: the watch said this block was
                // written, and whether a record on it was new.)
                if stamp && !hooked {
                    out.blocks.push(((from / crate::watch::PAGE) as u64, new != 0));
                }
            }
            *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
        });
        drop(copied);
        let mut blocks: Vec<(u64, bool)> = Vec::new();
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            new += part.new;
            blocks.append(&mut part.blocks);
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            short += part.short;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
        }
        spent[1] += since(began);
        if stamp && !blocks.is_empty() {
            ahead_note(start, end, &blocks);
        }
        // What a look between rounds found and left for this round to make
        // ([`AHEAD_LEFT`]; nothing without [`sync_ahead`]).
        make.append(&mut ahead_left(start));
        let began = std::time::Instant::now();
        crate::land::each_view(true, make.len().div_ceil(records_a_job), &|n| {
            let mut batch = host::QueueFlusher::new(host);
            for &index in make.chunks(records_a_job).nth(n).unwrap_or_default() {
                batch.mirror(index, start + u64::from(index) * step, false);
            }
        });
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
    if lean {
        SYNC_LEAN[0].fetch_add(1, Relaxed);
        SYNC_LEAN[1].fetch_add(lean_unread, Relaxed);
    }
    let of = &ROUNDS[round as usize];
    for (count, n) in of.iter().zip([1, looked, new, micros]) {
        count.fetch_add(n, Relaxed);
    }
    of[4].fetch_max(micros, Relaxed);
}

/// What a look at a part of a heap goes by ([`scan_part`]): the heap's first
/// byte, its records' size, how many of its slots have host slots, and the
/// round's ways.
#[cfg(windows)]
struct Scan<'a, 'b> {
    start: u64,
    step: u64,
    mirrored_count: u32,
    samplers: bool,
    in_place: bool,
    hooked: bool,
    lean: bool,
    frame: u64,
    host: &'a host::HostHeap,
    copied: &'a host::Copied<'b>,
}

/// Room a thread keeps from one part to the next ([`scan_part`]).
#[cfg(windows)]
#[derive(Default)]
struct ScanRoom {
    page_bytes: Vec<u8>,
    changed: Vec<u32>,
    bits: Vec<u64>,
}

/// Reads the records of `[from, to)` of a heap, compares them with the ones
/// last seen there (which they are from here on) and sorts the new ones out
/// into `out`: left to the draws that read them through a table, to wait for
/// one, nothing to make, or to make. How many were new (0 too where the part
/// could not be read).
///
/// One body for a round's parts ([`sync_heaps`]) and for the looks between
/// rounds ([`sync_heaps_ahead`]): what a look does with a record is what a
/// round does with it.
#[cfg(windows)]
fn scan_part(scan: &Scan<'_, '_>, from: usize, to: usize, room: &mut ScanRoom, out: &mut SyncPart) -> usize {
    let &Scan { start, step, mirrored_count, samplers, in_place, hooked, lean, frame, host, copied } = scan;
    let ScanRoom { page_bytes, changed, bits } = room;
    let slots = changed_slots(from, to, start as usize, step, mirrored_count);
    // A record that straddles the range's ends is left
    // to the range that holds its first byte.
    let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
    let lead = (start + first * step) as usize;
    let records: &[u8] = if in_place {
        // Read where they are, each record once, and compared
        // as it is read (`host::Copied::changes_in_place`).
        let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
        changed.clear();
        // SAFETY: as below; title memory is read by a copy that
        // fails where a page is not there.
        let whole = unsafe { copied.changes_in_place(first as u32, lead as *const u8, count as usize, bits, changed) };
        out.pages += 1;
        out.views += u64::from(crate::watch::guarded(from, to));
        out.bytes += (to - from) as u64;
        out.looked += count;
        out.short += u64::from(!whole);
        // What was read of the changed records is in the records
        // last seen now.
        // SAFETY: this part's records alone, which nothing else
        // writes meanwhile.
        unsafe { copied.seen(first as u32, count as usize) }
    } else {
        // The page's records are read through the kernel, into a
        // copy: a page the title unmaps meanwhile fails the read
        // where 2,048 reads in place would fault.
        page_bytes.resize(to - from, 0);
        if !crate::host::read_into(from as *const u8, page_bytes) {
            return 0;
        }
        // (A hooked run of marked slots is no page; nor does it ask
        // the guards.)
        if !hooked {
            out.pages += 1;
            out.views += u64::from(crate::watch::guarded(from, to));
        }
        out.bytes += (to - from) as u64;
        let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
            return 0;
        };
        let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
        out.looked += count;
        // Only the records that are not the ones last seen
        // there (`host::Copied::changes`).
        changed.clear();
        let records_read = &records[..(count * step) as usize];
        // SAFETY: the parts are ranges of the heap apart from one
        // another, and only records that lie whole in one are its.
        unsafe {
            if lean {
                copied.changes_lean(first as u32, records_read, changed);
            } else {
                copied.changes(first as u32, records_read, changed);
            }
        }
        records
    };
    for &index in changed.iter() {
        let at = (u64::from(index) - first) as usize * step as usize;
        let word = |n: usize| {
            records
                .get(at + 4 * n..at + 4 * n + 4)
                .and_then(|b| b.try_into().ok())
                .map_or(0, u32::from_le_bytes)
        };
        if !samplers && word(0) == VIEW_TAG {
            // A draw's own table: the draw makes what it
            // reads of it (`draw.rs` `tables`).
            if host.copied_tabled(index, frame) {
                host.copied_view_address(index, start + u64::from(index) * step);
                out.tabled += 1;
                continue;
            }
            // Buffer views and placed textures get no host
            // slot from this anyway, they wait for a draw
            // or a pass: noted some frames on, unless a
            // draw's table turns out to hold them.
            if matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                host.copied_view_address(index, start + u64::from(index) * step);
                out.wait.push(index);
                continue;
            }
        }
        // No view, in a slot that shows none: nothing to make or
        // unmake (32,000 of 41,000 a frame on the water, run
        // b2-water).
        if word(0) != VIEW_TAG && host.shows_none(index) {
            out.nothing += 1;
            continue;
        }
        out.make.push(index);
        out.kinds[if samplers {
            3
        } else if word(0) != VIEW_TAG {
            0
        } else if word(2) >> KIND_SHIFT == 0 {
            1
        } else {
            2
        }] += 1;
    }
    out.new += changed.len() as u64;
    changed.len()
}

/// Whether the thread of the heaps' records, between two rounds, looks at
/// the blocks of the heaps in which it found new records a moment ago
/// (`VICTORY_HEAP_SYNC_AHEAD=1`; off by default: it sleeps until a round is
/// asked for or its own is due, as before). In diagnostics and `ab` builds
/// `VICTORY_AB` naming it turns it on and off while the title runs.
///
/// Why. The write watch says which 64 KiB blocks of a heap were written, not
/// which slots: a round reads every such block whole and compares its 2,048
/// records with the ones last seen. Outdoors (the user's logs of 2026-11-30)
/// that is all of the title's 39.8 MB view heap about once a frame
/// (41-52 MB read, 650,000-850,000 slots looked at) for some 44,000 records
/// that are new, and what a round costs is those, not the compare: each new
/// record of a draw's table or of a view that waits has its address noted
/// under the slot's lock, each other one is made (10 ms a frame "reading and
/// comparing" and 3 "making" of 19, against 20 MB compared twice, which is 2
/// to 4 ms of one thread). A round asked for by a submission finds the
/// records written since the round before it, 2.8 ms earlier on average, and
/// the submitting thread waits for it 2.4-4.3 ms a frame.
///
/// With the switch the thread, while no round is asked for, looks every
/// millisecond ([`ahead_every`]) at the blocks in which a round or a look
/// found a new record within the last few milliseconds ([`ahead_window`]),
/// and at the block after each one in which it finds one now if the watch
/// said that one was written within the last second (the title fills its
/// heap onwards): the same reading, comparing and sorting out as a round's
/// ([`scan_part`]), the same making, on this thread alone and with no
/// question to the write watch, so nothing is guarded again and no write of
/// the title's faults for it. The round asked for then finds those blocks
/// written, as before, reads and compares them, as before, and has only the
/// records written since the look left to sort out and make.
///
/// Why a draw sees no stale descriptor: a round is what it was (it asks the
/// watch about all it asked about, and reads every block the watch names),
/// and a submission waits for the same round. A look only does earlier, for
/// some blocks, what the thread's own early rounds do for all written ones:
/// it reads records the title has there now and brings the host's slots and
/// the records last seen to them. A record written after the look is not the
/// one last seen, and the next round, which the watch tells of its block,
/// finds it. A look reads only blocks the watch named within the last second
/// (written then, so mapped then), by the round's own reads, which fail
/// where a page is gone.
///
/// A round asked for while a look is under way begins when the block being
/// read is done: what the look found to make is left to that round
/// ([`AHEAD_LEFT`]), which makes it on its threads with its own.
///
/// What it costs: the thread's time between rounds, on its core (a look at
/// 48 blocks reads 3 MB twice: 0.23-0.30 ms, `looks_between_rounds_benchmark`,
/// where a round that follows a look is 15 % shorter and the part of it that
/// is not waiting views is about half).
#[cfg(windows)]
fn sync_ahead() -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_HEAP_SYNC_AHEAD") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_AHEAD").is_some_and(|v| v != "0"))
}

/// How long the thread of the heaps' records waits between two looks
/// ([`sync_ahead`]): `VICTORY_HEAP_SYNC_AHEAD_US=<microseconds>`, 1000 if not
/// given, read once. From a millisecond on it sleeps (the title's timer is a
/// millisecond's, so that is one to two); below it stays awake on its core
/// for so long, looking whether a round is asked for.
#[cfg(windows)]
fn ahead_every() -> std::time::Duration {
    static EVERY: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let us = std::env::var("VICTORY_HEAP_SYNC_AHEAD_US").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000u64);
        std::time::Duration::from_micros(us.clamp(50, 100_000))
    })
}

/// Blocks a look reads at most ([`sync_ahead`]): 3 MB of records, twice.
#[cfg(windows)]
const AHEAD_MOST: usize = 48;

/// Microseconds within which the write watch must have named a block for a
/// look to follow the title's writes into it ([`sync_ahead`]).
#[cfg(windows)]
const AHEAD_WRITTEN: u64 = 1_000_000;

/// Microseconds for which a block in which a new record was found is looked
/// at between rounds (`VICTORY_HEAP_SYNC_AHEAD_MS=<ms>`, 4 if not given; read
/// once).
#[cfg(windows)]
fn ahead_window() -> u64 {
    static WINDOW: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *WINDOW.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_AHEAD_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        ms.clamp(1, 1000) * 1000
    })
}

/// What the rounds and the looks found of a heap's 64 KiB blocks
/// ([`sync_ahead`]): the heap's first byte and its first block's number,
/// then for each block the time ([`ahead_clock`]; 0: never) a round last
/// read it because the watch said it was written, and the time a round or a
/// look last found a new record in it.
#[cfg(windows)]
struct Lately {
    start: u64,
    first: u64,
    written: Vec<u64>,
    new: Vec<u64>,
}

#[cfg(windows)]
static AHEAD_LATELY: std::sync::Mutex<Vec<Lately>> = std::sync::Mutex::new(Vec::new());

/// Microseconds since the first call, and never 0.
#[cfg(windows)]
fn ahead_clock() -> u64 {
    static BEGAN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BEGAN.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64 + 1
}

/// A round read `blocks` of the heap at `[start, end)` (each by its number,
/// address / 64 KiB, and whether a record in it was new).
#[cfg(windows)]
fn ahead_note(start: u64, end: u64, blocks: &[(u64, bool)]) {
    const P: u64 = crate::watch::PAGE as u64;
    let now = ahead_clock();
    let (first, count) = (start / P, (end.div_ceil(P) - start / P) as usize);
    let mut lately = AHEAD_LATELY.lock().unwrap_or_else(|e| e.into_inner());
    let at = match lately.iter().position(|l| l.start == start) {
        Some(at) => at,
        None => {
            lately.push(Lately { start, first, written: Vec::new(), new: Vec::new() });
            lately.len() - 1
        }
    };
    let of = &mut lately[at];
    // (A heap of another size where one was: nothing is known of it.)
    if of.written.len() != count {
        (of.written, of.new) = (vec![0; count], vec![0; count]);
    }
    for &(block, new) in blocks {
        let Some(i) = block.checked_sub(first).map(|i| i as usize).filter(|&i| i < count) else {
            continue;
        };
        of.written[i] = now;
        if new {
            of.new[i] = now;
        }
    }
}

/// The heap at `start` is gone.
#[cfg(windows)]
fn ahead_forget(start: u64) {
    AHEAD_LATELY.lock().unwrap_or_else(|e| e.into_inner()).retain(|l| l.start != start);
    AHEAD_LEFT.lock().unwrap_or_else(|e| e.into_inner()).retain(|l| l.0 != start);
}

/// Slots whose records a look found new and sorted out as ones to make
/// (the records last seen have them), left for the round that was asked for
/// while it looked, by the heap's first byte: that round makes them with its
/// own, on its threads, before any submission that waits for it goes on.
#[cfg(windows)]
static AHEAD_LEFT: std::sync::Mutex<Vec<(u64, Vec<u32>)>> = std::sync::Mutex::new(Vec::new());

/// The slots left for the heap at `start` ([`AHEAD_LEFT`]), taken.
#[cfg(windows)]
fn ahead_left(start: u64) -> Vec<u32> {
    let mut left = AHEAD_LEFT.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    left.retain_mut(|(of, slots)| {
        if *of == start {
            out.append(slots);
        }
        *of != start
    });
    out
}

/// A look between rounds ([`sync_ahead`]) at the heap at `only` alone
/// (`None`: at all): the blocks in which a new record was found within
/// `window` microseconds, `most` blocks a heap at most, none more once `stop`
/// says a round is asked for (what was read is still sorted out and made).
#[cfg(windows)]
fn sync_heaps_ahead(only: Option<usize>, window: u64, most: usize, stop: &dyn Fn() -> bool) {
    use std::sync::atomic::Ordering::Relaxed;
    const P: usize = crate::watch::PAGE;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let frame = crate::frame::current();
    let lean = sync_lean();
    let (mut read, mut looked, mut new, mut made, mut cut) = (0u64, 0u64, 0u64, 0u64, false);
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        if only.is_some_and(|only| only != at) {
            continue;
        }
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        // (As a round: heaps with a host heap whose memory the watch tracks.)
        let (Some(Some(host)), Some(_), Some(step)) = (heap.host.get(), &heap.written, increment(heap.desc.kind)) else {
            continue;
        };
        // (With the heap hooks a round reads the slots written and no others.)
        if crate::heap_hooks::adopted(start) {
            continue;
        }
        let step = u64::from(step);
        let mirrored_count = heap.desc.count.min(host.count());
        // (No record past the mirrored slots is sorted out: none is read.)
        let mirrored_end = ((start + u64::from(mirrored_count) * step).min(end)) as usize;
        let now = ahead_clock();
        // The blocks to read, and of all of the heap's whether the watch named
        // them lately and whether this look has had them.
        let (first, mut due, lately, mut had): (u64, Vec<usize>, Vec<bool>, Vec<bool>) = {
            let all = AHEAD_LATELY.lock().unwrap_or_else(|e| e.into_inner());
            let Some(of) = all.iter().find(|l| l.start == start && l.first == start / P as u64) else {
                continue;
            };
            let within = |at: u64, most: u64| at != 0 && now.saturating_sub(at) <= most;
            let due = (0..of.new.len()).filter(|&i| within(of.new[i], window)).collect();
            let lately = of.written.iter().map(|&at| within(at, AHEAD_WRITTEN)).collect();
            (of.first, due, lately, vec![false; of.new.len()])
        };
        if due.is_empty() {
            continue;
        }
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
        let scan = Scan { start, step, mirrored_count, samplers, in_place, hooked: false, lean, frame, host, copied: &copied };
        let (mut out, mut room) = (SyncPart::default(), ScanRoom::default());
        let mut found: Vec<usize> = Vec::new();
        let (mut next, mut blocks) = (0, 0);
        while let Some(&i) = due.get(next) {
            next += 1;
            if std::mem::replace(&mut had[i], true) {
                continue;
            }
            if blocks >= most {
                break;
            }
            if stop() {
                cut = true;
                break;
            }
            // The block's part of the heap, as a round cuts it.
            let block = (first as usize + i) * P;
            let (from, to) = (block.max(start as usize), (block + P).min(mirrored_end));
            if from >= to {
                continue;
            }
            blocks += 1;
            if scan_part(&scan, from, to, &mut room, &mut out) != 0 {
                found.push(i);
                // The title fills its heap onwards: the block after it too,
                // if the watch named it lately.
                if lately.get(i + 1) == Some(&true) && !had[i + 1] {
                    due.push(i + 1);
                }
            }
        }
        drop(copied);
        read += blocks as u64;
        looked += out.looked;
        new += out.new;
        made += out.make.len() as u64;
        // What an earlier look left ([`AHEAD_LEFT`]) and no round took.
        out.make.append(&mut ahead_left(start));
        if cut {
            // A round is asked for: it makes them, on its threads, with its
            // own (it begins when this returns, on this thread).
            if !out.make.is_empty() {
                AHEAD_LEFT.lock().unwrap_or_else(|e| e.into_inner()).push((start, std::mem::take(&mut out.make)));
            }
        } else if !out.make.is_empty() {
            let mut batch = host::QueueFlusher::new(host);
            for &index in &out.make {
                batch.mirror(index, start + u64::from(index) * step, false);
            }
        }
        if !out.wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut out.wait));
        }
        if !found.is_empty() {
            let mut all = AHEAD_LATELY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(of) = all.iter_mut().find(|l| l.start == start) {
                for i in found {
                    if let Some(at) = of.new.get_mut(i) {
                        *at = now;
                    }
                }
            }
        }
        if cut {
            break;
        }
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in AHEAD.iter().zip([1, read, looked, new, made, micros, u64::from(cut)]) {
        count.fetch_add(n, Relaxed);
    }
}

/// Since the last frame line, of the looks between rounds ([`sync_ahead`]):
/// looks, blocks read, slots looked at, records new, of them made, the
/// microseconds they took, and looks cut short by a round asked for.
#[cfg(windows)]
static AHEAD: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Since the last frame line, of the rounds by what they were made for
/// ([`Round`]): rounds, slots looked at, records new, the microseconds they
/// took, and the longest one's.
#[cfg(windows)]
static ROUNDS: [[std::sync::atomic::AtomicU64; 5]; 3] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; 3];

/// Pages [`sync_heaps`] read in place of which a part could not be read
/// ([`sync_in_place`]), since the last frame line.
#[cfg(windows)]
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`sync_heaps`] reads a changed page's records where they are, each
/// once, and compares each with the one last seen as it reads it, 32 bytes at
/// a time (`VICTORY_SYNC_IN_PLACE=1`; off by default: into a copy of the page
/// first, through the kernel, then compared, as before).
///
/// Ported from Belobug/VIctory-Belobug-AMD 15ab94e (measured there: the copy
/// and the compare were each a pass over all of the page, 7.4 and 5.3 ms a
/// frame of the six threads for 35 MB, run heapsync-ab1; on by default there
/// since 8822ed4). Here the round's "reading and comparing" was 2.6-3.1 ms a
/// frame (release run 233354), and the submitting thread waits for the
/// round. A page the title unmaps meanwhile fails where the copy failed; the
/// records before the place are taken as they were read.
#[cfg(windows)]
fn sync_in_place() -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_SYNC_IN_PLACE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_IN_PLACE").is_some_and(|v| v != "0"))
}

/// Whether [`sync_heaps`] keeps to the slots it mirrors and compares their
/// records the quick way (`VICTORY_HEAP_SYNC_LEAN=1`; off by default: as
/// before). In diagnostics and `ab` builds `VICTORY_AB` naming it turns it on
/// and off between rounds.
///
/// Why: the title's view heap has 1,245,184 slots and the host's, capped at
/// 1,000,000 on NVIDIA, mirrors the first 606,783 of them (the rest are the
/// dynamic slots of the draws' tables). A round asked the write watch and the
/// guards about all of the title's heap, and read every changed page of it
/// whole, then looked only at the slots below that end: in the city 36.9 MB
/// read a frame for 632,363 slots looked at (19.4 MB of records), 67.1 MB
/// for 1,537,686 in another run (the user's logs of 2026-11-30); what lay past
/// the end was read for nothing, its pages were reset in the kernel (or made
/// read-only again) at every round, and the title's next writes there faulted
/// again. No slot past the end has a host slot the round could make.
///
/// With the switch: the round asks only about the pages up to the one that
/// holds that end (whole, so it is not found again at every round), reads
/// only the records below it, and compares them eight at a time as words
/// folded by exclusive or ([`host::Copied::changes_lean`]) instead of a call
/// to `memcmp` for every sixteen. What is mirrored is the same: the records
/// below the end that are not the ones last seen there. On a heap the size
/// of the title's with every other page changed (`lean_round_benchmark`,
/// 9800X3D): 0.91 ms a round against 1.72, 9.3 MB read against 19.0.
#[cfg(windows)]
fn sync_lean() -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_HEAP_SYNC_LEAN") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_LEAN").is_some_and(|v| v != "0"))
}

/// What of a heap a round of [`sync_heaps`] asks about: `[start, end)` as
/// before, or with `mirrored_end` (the end of the slots that have host slots,
/// [`sync_lean`]) up to the end of the page that holds it.
#[cfg(any(windows, test))]
fn sync_asked(start: usize, end: usize, mirrored_end: Option<usize>, page: usize) -> (usize, usize) {
    match mirrored_end {
        Some(at) => (start, at.max(start).next_multiple_of(page).min(end)),
        None => (start, end),
    }
}

/// The parts of a heap a round of [`sync_heaps`] reads, from the ranges taken
/// as changed (in order): each cut at the ends of `page`-sized pages; with
/// `mirrored_end` ([`sync_lean`]) cut there too, and what lies past it left
/// out.
#[cfg(any(windows, test))]
fn sync_parts(taken: &[(usize, usize)], mirrored_end: Option<usize>, page: usize) -> Vec<(usize, usize)> {
    let mut parts = Vec::new();
    for &(range_from, range_end) in taken {
        let range_end = mirrored_end.map_or(range_end, |at| range_end.min(at));
        // (All of it past the mirrored end: nothing.)
        if range_from >= range_end {
            continue;
        }
        let mut at = range_from & !(page - 1);
        while at < range_end {
            parts.push((at.max(range_from), (at + page).min(range_end)));
            at += page;
        }
    }
    parts
}

/// Since the last frame line, of [`sync_lean`] rounds: rounds, and bytes of
/// changed pages past the end of the mirrored slots that were not read
/// (those of the pages that hold that end).
#[cfg(windows)]
static SYNC_LEAN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
    /// Records found new, whatever became of them.
    new: u64,
    /// For the looks between rounds ([`ahead_note`]): the 64 KiB blocks
    /// looked at (by number, as the watch counts them), and whether a record
    /// on each was new.
    blocks: Vec<(u64, bool)>,
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// With `VICTORY_SYNC_FINE=1`: pages and records [`sync_heaps`] gives a thread
/// at a time.
#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;
#[cfg(windows)]
const SYNC_AT_A_TIME_FINE: usize = 64;

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`VICTORY_SYNC_FINE=1`: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`];
/// off by default: [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`], as before).
///
/// Ported from Belobug/VIctory-Belobug-AMD a284ca7: a round for a submission
/// finds a dozen pages or so; by eight a job that was two jobs, on two of the
/// six threads, while the submission waited for the round (2 to 3.4 ms at a
/// time, their run city4).
#[cfg(windows)]
fn sync_jobs() -> (usize, usize) {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(fine) = crate::ab::pick("VICTORY_SYNC_FINE") {
        return if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) };
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_FINE").is_some_and(|v| v != "0")) {
        (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE)
    } else {
        (SYNC_PAGES, SYNC_AT_A_TIME)
    }
}

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    crate::heap_hooks::line(frames);
    host::copies::line(frames);
    let [twins, moved, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VICTORY_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    let quick = [0, 1].map(|i| host::SPANS_QUICK[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if quick[0] > 0.0 || sync_jobs().0 == SYNC_PAGES_FINE {
        tracing::info!(
            "writes of view slots per frame (VICTORY_SPANS_QUICK=1): {:.0} leaving the placed views' spans alone, {:.0} under \
             their lock; the heaps' records in jobs of {} pages (VICTORY_SYNC_FINE)",
            quick[0],
            quick[1],
            sync_jobs().0
        );
    }
    let [lean_rounds, lean_unread] = [0, 1].map(|i| SYNC_LEAN[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if lean_rounds > 0 {
        tracing::info!(
            "the heaps' records kept to the mirrored slots (VICTORY_HEAP_SYNC_LEAN=1): {:.1} rounds per frame, {:.1} MB of the \
             heaps past them left unasked and unread a round",
            lean_rounds as f64 / frames,
            lean_unread as f64 / (1 << 20) as f64 / lean_rounds as f64
        );
    }
    let ahead = [0, 1, 2, 3, 4, 5, 6].map(|i| AHEAD[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let rounds = [0, 1, 2].map(|k| [0, 1, 2, 3, 4].map(|i| ROUNDS[k][i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64));
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    let named = crate::ab::bit("VICTORY_HEAP_SYNC_AHEAD").is_some();
    #[cfg(not(any(feature = "diagnostics", feature = "ab")))]
    let named = false;
    if ahead[0] > 0.0 || named || sync_ahead() {
        let [asked, early, other] = rounds;
        tracing::info!(
            "the heaps' records looked at between rounds (VICTORY_HEAP_SYNC_AHEAD=1; {} now): per frame {:.1} looks at {:.1} blocks \
             lately written, {:.0} slots looked at, {:.1} records new, {:.1} of them mirrored, {:.2} ms, {:.2} looks cut short by a \
             round asked for; rounds asked for by submissions: {:.1}, {:.0} slots looked at, {:.1} records new, {:.2} ms (the longest \
             since the last line {:.2} ms); the thread's own rounds: {:.1}, {:.0} slots looked at, {:.1} records new, {:.2} ms (the \
             longest {:.2} ms); other rounds {:.1}",
            if sync_ahead() { "on" } else { "off" },
            ahead[0] / frames,
            ahead[1] / frames,
            ahead[2] / frames,
            ahead[3] / frames,
            ahead[4] / frames,
            ahead[5] / 1000.0 / frames,
            ahead[6] / frames,
            asked[0] / frames,
            asked[1] / frames,
            asked[2] / frames,
            asked[3] / 1000.0 / frames,
            asked[4] / 1000.0,
            early[0] / frames,
            early[1] / frames,
            early[2] / frames,
            early[3] / 1000.0 / frames,
            early[4] / 1000.0,
            other[0] / frames
        );
    }
    if pages == 0 {
        return;
    }
    if sync_in_place() {
        tracing::info!(
            "the heaps' records read where they are (VICTORY_SYNC_IN_PLACE=1): {:.1} pages per frame, {short} of them not all \
             there since the last line",
            pages as f64 / frames
        );
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VICTORY_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that host heap instance (`id`) still exists.
/// Only retire their resources when the host recording cannot run again.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn release_dynamic(heap: usize, id: u64, first: u32, n: u32, retire_resources: bool) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(id, first, n, retire_resources);
    }
}

/// Gives back a batch of `(heap, id, first, n)` dynamic slot ranges, acquiring
/// `SHADER_HEAPS` once for the whole batch and each host heap's dynamic-slot
/// lock once per distinct `(heap, id)` pair. `retire_resources` as for
/// [`release_dynamic`].
#[cfg(windows)]
pub(crate) fn release_dynamic_batch(ranges: &[(usize, u64, u32, u32)], retire_resources: bool) {
    let Some(&(first_heap, first_id, _, _)) = ranges.first() else {
        return;
    };
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let host_for = |heap: usize| -> Option<&host::HostHeap> {
        if heaps.iter().any(|&(_, _, h)| h == heap) {
            // SAFETY: registered heaps are live (removed when dropped, which
            // takes the `SHADER_HEAPS` write lock we hold shared here).
            unsafe { &*(heap as *const Heap) }.host.get()?.as_ref()
        } else {
            None
        }
    };

    // Fast path (the 99% case): every entry belongs to the same `(heap, id)`.
    // Single `SHADER_HEAPS` lookup, single `HostHeap` lock, zero allocations.
    if ranges
        .iter()
        .all(|&(h, id, _, _)| h == first_heap && id == first_id)
    {
        if let Some(host) = host_for(first_heap) {
            host.release_batch(first_id, ranges.iter().map(|&(_, _, first, n)| (first, n)), retire_resources);
        }
        return;
    }

    // General path: group entries by `(heap, id)` so each distinct live host
    // heap is looked up and locked at most once per identity.
    let mut grouped = ranges.to_vec();
    grouped.sort_unstable_by_key(|&(h, id, _, _)| (h, id));
    for group in grouped.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        let (heap, id, _, _) = group[0];
        if let Some(host) = host_for(heap) {
            host.release_batch(id, group.iter().map(|&(_, _, first, n)| (first, n)), retire_resources);
        }
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`.
#[cfg(windows)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        {
            let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
            heaps.retain(|&(_, _, h)| h != at);
        }
        crate::heap_hooks::let_go(self.start);
        ahead_forget(self.start);
        if let Some(Some(host)) = self.host.get() {
            crate::memory::release_heap(std::ptr::from_ref(host) as usize);
        }
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method. Never inlined: small enough that a release build may give
/// each codegen unit its own copy, and the device slot test compares
/// addresses.
#[inline(never)]
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
/// Fast non-cryptographic 64-bit hasher for internal view/shape lookup maps
/// (keeps lock hold times O(1) without extra crate dependencies).
#[derive(Default)]
struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let v = u64::from_ne_bytes(c.try_into().expect("8-byte chunk"));
            h = (h.rotate_left(5) ^ v).wrapping_mul(K);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

type FastMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<FxHasher>>;

struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: FastMap<View, u32>,
    /// Entries naming each resource.
    by_resource: FastMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// Entries of views that no resource releases (constant buffer views
    /// and views of placed memory that did not fit a record), oldest first,
    /// with the generation each was made at: past [`ownerless_cap`] the
    /// oldest is freed, so they cannot grow for the whole run.
    ownerless: std::collections::VecDeque<(u32, u32)>,
}

/// Append-only table of placed-view shapes, kept under its own `RwLock` so
/// frequent `PLACED` lookups across recording threads never stall behind
/// `VIEWS` resource-creation or `forget` writes.
struct ViewShapes {
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: FastMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry)
/// and a released resource take it alone.
static VIEWS: std::sync::OnceLock<std::sync::RwLock<Views>> = std::sync::OnceLock::new();

static VIEW_SHAPES: std::sync::OnceLock<std::sync::RwLock<ViewShapes>> = std::sync::OnceLock::new();

#[inline]
fn views_lock() -> &'static std::sync::RwLock<Views> {
    VIEWS.get_or_init(|| {
        std::sync::RwLock::new(Views {
            list: Vec::new(),
            index: FastMap::default(),
            by_resource: FastMap::default(),
            free: Vec::new(),
            ownerless: std::collections::VecDeque::new(),
        })
    })
}

#[inline]
fn shapes_lock() -> &'static std::sync::RwLock<ViewShapes> {
    VIEW_SHAPES.get_or_init(|| {
        std::sync::RwLock::new(ViewShapes {
            shapes: Vec::new(),
            shape_index: FastMap::default(),
        })
    })
}

/// How many table entries of views without a resource are kept
/// ([`Views::ownerless`]). Once the shapes of placed views are full (the
/// title makes far more of them than it has kinds of textures: 4,194,304
/// after half an hour of play), every placed view it writes becomes such an
/// entry, some 15,000 a second: kept for the run they took 16.7 GB after 70
/// minutes and the frame rate fell by half. A descriptor names the view it
/// was written with for a frame or a few, so the oldest of a million are
/// long out of use; one naming a freed entry reads as stale (no view).
/// `VICTORY_OWNERLESS_VIEWS=<n>` keeps `n` (0: all, as before).
fn ownerless_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_OWNERLESS_VIEWS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1 << 20)
    })
}
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// Diagnostics: which words of placed views' shapes vary. Each new shape's
/// 29 words (unordered, the resource's 14, the view's 14 without its
/// address) go into a set per word, of at most 4,096 values; at 1,000 shapes
/// and then every 50,000 the distinct values per word are logged, with the
/// last shape's words. (Shapes were meant to be as many as the title has
/// kinds of textures and buffers; run leak1 filled all 4,194,304.)
#[cfg(all(windows, feature = "diagnostics"))]
fn shape_census(shape: &Shape, count: usize) {
    use std::collections::HashSet;
    static SEEN: std::sync::Mutex<Vec<HashSet<u32>>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.is_empty() {
        seen.resize_with(29, HashSet::new);
    }
    let (unordered, resource, rest) = shape;
    let words: Vec<u32> = std::iter::once(u32::from(*unordered)).chain(resource.iter().copied()).chain(rest.iter().copied()).collect();
    for (set, &w) in seen.iter_mut().zip(&words) {
        if set.len() < 4096 {
            set.insert(w);
        }
    }
    if count == 1000 || (count > 0 && count.is_multiple_of(50_000)) {
        let distinct: Vec<String> = seen.iter().map(|s| s.len().to_string()).collect();
        let last: Vec<String> = words.iter().map(|w| format!("{w:x}")).collect();
        tracing::info!(
            shapes = count,
            "placed view shapes, distinct values per word (0 unordered, 1-14 the resource, 15-24 the view's words 0-9, 25-28 its words 12-15): {}; the last: {}",
            distinct.join(" "),
            last.join(" ")
        );
    }
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl ViewShapes {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        #[cfg(all(windows, feature = "diagnostics"))]
        shape_census(&shape, self.shapes.len());
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }
}

impl Views {

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        self.entry_kept(view, ownerless_cap())
    }

    /// [`entry`](Self::entry), keeping at most `cap` entries of views
    /// without a resource (0: all).
    fn entry_kept(&mut self, view: View, cap: usize) -> [u32; 2] {
        let ownerless = view.resources() == [0, 0] && matches!(view, View::Constant(..) | View::Placed(..));
        let fresh = !self.index.contains_key(&view);
        let words = self.entry_made(view);
        if ownerless && fresh {
            self.ownerless.push_back((words[0], words[1]));
            while cap != 0 && self.ownerless.len() > cap {
                let (i, generation) = self.ownerless.pop_front().expect("longer than cap");
                self.free_ownerless(i, generation);
            }
        }
        words
    }

    /// Frees entry `i` if it still holds the view it had at `generation`
    /// (it may have been freed and made again for another view since).
    fn free_ownerless(&mut self, i: u32, generation: u32) {
        let Some((view, current)) = self.list.get(i as usize).cloned() else {
            return;
        };
        if current != generation || self.index.get(&view) != Some(&i) {
            return;
        }
        self.index.remove(&view);
        self.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        self.free.push(i);
    }

    fn entry_made(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let known = shapes_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| shapes_write().shape(shape));
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    let lock = views_lock();
    match lock.try_read() {
        Ok(views) => views,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let views = lock.read().unwrap_or_else(|e| e.into_inner());
            waited(1, started);
            views
        }
    }
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    let lock = views_lock();
    match lock.try_write() {
        Ok(views) => views,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let views = lock.write().unwrap_or_else(|e| e.into_inner());
            waited(1, started);
            views
        }
    }
}

fn shapes_read() -> std::sync::RwLockReadGuard<'static, ViewShapes> {
    let lock = shapes_lock();
    match lock.try_read() {
        Ok(shapes) => shapes,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let shapes = lock.read().unwrap_or_else(|e| e.into_inner());
            waited(1, started);
            shapes
        }
    }
}

fn shapes_write() -> std::sync::RwLockWriteGuard<'static, ViewShapes> {
    let lock = shapes_lock();
    match lock.try_write() {
        Ok(shapes) => shapes,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let shapes = lock.write().unwrap_or_else(|e| e.into_inner());
            waited(1, started);
            shapes
        }
    }
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let shapes = shapes_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + shapes.shapes.capacity() as u64 * shape
            + shapes.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        shapes.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
/// Lock-free mirror of `!MADE_LATE.is_empty()` so [`make_waiting`] skips
/// locking on submissions with no newly-made textures.
#[cfg(windows)]
static HAS_MADE_LATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    let mut made = MADE_LATE.lock().unwrap_or_else(|e| e.into_inner());
    made.push(resource);
    HAS_MADE_LATE.store(true, std::sync::atomic::Ordering::Release);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    // A small texture written through unordered access alone may be taken
    // from the heap by index only, by the programs that write it and those
    // that read it: no list would ever name it, and the slot would wait for
    // ever (`crate::resource::made_with_its_view`).
    static UNORDERED_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = !many && crate::resource::made_with_its_view(resource as This);
    if now {
        let n = UNORDERED_NOW.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                n,
                "host copies made for small unordered-access textures when their views were written into the view heap, since the start (VICTORY_UNORDERED_NOW_KB)"
            );
        }
    }
    if many || now {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    if !HAS_MADE_LATE.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let made = {
        let mut guard = MADE_LATE.lock().unwrap_or_else(|e| e.into_inner());
        HAS_MADE_LATE.store(false, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut *guard)
    };
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

// Slot eviction (`VICTORY_SLOT_EVICT=1`, `crate::resource::slot_evict`): memory stack by
// skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0), patch 06 and its base.

/// For `crate::resource::slot_evict`: of the host textures `raws` (raw
/// pointer to title texture), those shown only by title slots a draw makes
/// again by itself (`HostHeap::slots_showing`), with those slots as (heap,
/// index). A texture any other slot shows is left out (the third result
/// counts them). So is one any of whose slots a draw's table showed after
/// frame `cutoff` (the second result counts them): a texture drawn through
/// a table every frame never asks for its host copy again, so its last use
/// is old although it is on screen. The fourth result: with
/// `VICTORY_SAMPLED_MARKS=1`, the textures left out for the third reason
/// that no shader marked since `cutoff` through any of their slots, and no
/// table showed (`crate::sampled`): those eviction could take if it trusted
/// the marks. With `VICTORY_SAMPLED_EVICT=1` it does, for those whose
/// other slots are all a draw's to make again: their slots picked by index
/// come with the others, flagged (the third field), and are queued again
/// once a shader reads them (`crate::sampled::evicted`).
#[cfg(windows)]
#[allow(clippy::type_complexity)]
pub(crate) fn evictable_slots(
    raws: &std::collections::HashMap<usize, usize>,
    frame: u64,
    cutoff: u64,
) -> (std::collections::HashMap<usize, Vec<(usize, u32, bool)>>, u64, u64, Vec<usize>) {
    let set: std::collections::HashSet<usize> = raws.keys().copied().collect();
    let mut by_texture: std::collections::HashMap<usize, Vec<(usize, u32, bool)>> = std::collections::HashMap::new();
    let mut blocked = std::collections::HashSet::new();
    // Blocked for another reason than being picked by index.
    let mut other = std::collections::HashSet::new();
    let mut seen = std::collections::HashSet::new();
    let mut sampled = std::collections::HashSet::new();
    {
        // (The heaps stay while the lock is held: `mirror`.)
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        for &(_, _, at) in heaps.iter() {
            // SAFETY: a registered heap, live while the lock is held.
            let Some(Some(host)) = unsafe { &*(at as *const Heap) }.host.get() else {
                continue;
            };
            for (index, raw, ok, lately, indexed) in host.slots_showing(&set, frame, cutoff) {
                if lately {
                    seen.insert(raw);
                }
                if crate::sampled::sampled_since(index, cutoff).unwrap_or(true) {
                    sampled.insert(raw);
                }
                if ok || indexed {
                    by_texture.entry(raw).or_default().push((at, index, indexed));
                }
                if !ok {
                    blocked.insert(raw);
                }
                if !ok && !indexed {
                    other.insert(raw);
                }
            }
        }
    }
    let kept = seen.iter().filter(|raw| !blocked.contains(raw)).count() as u64;
    let cold = blocked
        .iter()
        .filter(|raw| !sampled.contains(raw) && !seen.contains(raw))
        .filter_map(|raw| raws.get(raw).copied())
        .collect();
    let trusted = crate::sampled::evict_on();
    by_texture.retain(|raw, _| {
        !seen.contains(raw) && (!blocked.contains(raw) || trusted && !other.contains(raw) && !sampled.contains(raw))
    });
    (
        by_texture.into_iter().filter_map(|(raw, slots)| Some((*raws.get(&raw)?, slots))).collect(),
        kept,
        blocked.len() as u64,
        cold,
    )
}

/// Puts the slots of title texture `resource` back to waiting for its host
/// copy ([`evictable_slots`]): null now, made again when the texture is
/// ([`make_waiting`]) or after the draw that reads them through a table.
/// Returns how many were made, and whether a slot was being made by another
/// thread meanwhile ([`HostHeap::texture_slot_evicted`]): then the texture is
/// in use and its host copy must stay. Called before the host copy is let go.
#[cfg(windows)]
pub(crate) fn evict_slots(resource: usize, slots: &[(usize, u32, bool)]) -> (u64, bool) {
    let (mut n, mut busy) = (0, false);
    for &(at, index, indexed) in slots {
        // (The heap stays while the lock is held: `mirror`.)
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        if !heaps.iter().any(|&(_, _, h)| h == at) {
            continue;
        }
        // SAFETY: a registered heap, live while the lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(handle), Some(Some(host))) = (heap.handle(index), heap.host.get()) else {
            continue;
        };
        let Some(evicted) = host.texture_slot_evicted(index) else {
            busy = true;
            continue;
        };
        if evicted {
            drop(heaps);
            if indexed {
                crate::sampled::evicted(at, index);
            }
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            let handles = waiting.entry(resource).or_default();
            if !handles.contains(&handle) {
                handles.push(handle);
            }
            n += 1;
        }
    }
    (n, busy)
}

/// Slot `index` of heap `at`, picked by index and put back to null by slot
/// eviction, was read by a shader since (`crate::sampled`): queued again
/// ([`HostHeap::texture_slot_sampled_again`]) if the heap is still there.
#[cfg(windows)]
pub(crate) fn sampled_again(at: usize, index: u32) {
    // (The heap stays while the lock is held: `mirror`.)
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if !heaps.iter().any(|&(_, _, h)| h == at) {
        return;
    }
    // SAFETY: a registered heap, live while the lock is held.
    if let Some(Some(host)) = unsafe { &*(at as *const Heap) }.host.get() {
        host.texture_slot_sampled_again(index);
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    let words = [VIEW_TAG, i, generation];
    // Descriptor heap hooks: into the hooked view heap through our view of
    // it (its pages are read-only at the title's address), and noted.
    #[cfg(windows)]
    let hooked = {
        let mut bytes = [0u8; 12];
        for (k, word) in words.iter().enumerate() {
            bytes[4 * k..4 * k + 4].copy_from_slice(&word.to_le_bytes());
        }
        crate::heap_hooks::write(handle, &bytes)
    };
    #[cfg(not(windows))]
    let hooked = false;
    if !hooked {
        // SAFETY: the handle is a descriptor slot, at least 16 bytes.
        unsafe { (handle as *mut [u32; 3]).write_unaligned(words) };
    }
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    if !views_read().by_resource.contains_key(&resource) {
        return;
    }
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    with_view_at(i, generation, View::clone)
}

/// For object-backed views, keep the record live while reading the resource's
/// guest address. Resource destruction invalidates its generation under the write lock.
fn with_view_at<R>(i: u32, generation: u32, read: impl FnOnce(&View) -> R) -> Option<R> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| read(view))
        }
        CONSTANT => Some(read(&constant_of(i, generation))),
        PLACED => shapes_read().placed_of(i, generation).as_ref().map(read),
        _ => None,
    }
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
///
/// A null `desc` writes a null constant buffer view (`Constant(0, 0)`, which
/// the host makes as a null view), as D3D12's `CreateConstantBufferView`
/// does. It left the slot as it was, so the view written there before
/// stayed live (makmatvey's fix, Marvisak/VIctory#2449).
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    let view = match words(desc) {
        Some([lo, hi, size, _]) => View::Constant(u64::from(lo) | u64::from(hi) << 32, size),
        None => View::Constant(0, 0),
    };
    record(handle, view);
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = normal_placed(false, resource, desc);
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = normal_placed(true, resource, desc);
        record(handle, View::Placed(true, resource, desc));
    }
}

/// A placed view as the title gives it carries bytes no view reads: the
/// padding of the resource description (words 1 and 13), of a shader
/// resource view's description (word 3), and the union's words past the
/// member of the view's dimension. The title leaves them as its stack held
/// them, so nearly every view of placed memory was a shape of its own: run
/// leak1 filled the 4,194,304 shapes the records can name in 20 minutes on
/// the water, then made 5.6 million table entries that nothing lets go
/// (3.3 GB), and the frame time doubled; the reported slow-down, white
/// picture and stuttering sound after long play. Those bytes are cleared.
/// With `VICTORY_PLACED_FOLD=1`, a buffer view's first element is folded
/// into its address and its buffer's width made the view's own length, so
/// views of one ring of buffers at many offsets are one shape (off: it
/// swapped clothing for single frames).
/// `VICTORY_PLACED_NORMAL=0`: kept as the title gave them, as before.
/// `VICTORY_PLACED_FOLD=1`: [`normal_placed`] also folds a buffer view's
/// first element into its address.
fn placed_fold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_FOLD").is_some_and(|v| v == "1"))
}

fn normal_placed(unordered: bool, mut resource: [u32; 14], mut desc: [u32; 16]) -> ([u32; 14], [u32; 16]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_NORMAL").is_none_or(|v| v != "0")) {
        return (resource, desc);
    }
    resource[1] = 0;
    resource[13] = 0;
    // The union's first word, and the words of the dimension's member
    // (unknown dimensions keep all of them).
    let (start, used) = if unordered {
        (2, match desc[1] {
            1 => 7,
            2 => 1,
            3 => 3,
            4 => 2,
            5 => 4,
            6 => 1,
            7 => 2,
            8 => 3,
            _ => 8,
        })
    } else {
        desc[3] = 0;
        (4, match desc[1] {
            1 => 5,
            2 => 3,
            3 => 5,
            4 => 4,
            5 => 6,
            6 => 1,
            7 => 2,
            8 => 3,
            9 => 3,
            10 => 5,
            11 => 2,
            _ => 6,
        })
    };
    for w in &mut desc[(start + used).min(10)..10] {
        *w = 0;
    }
    // A buffer view of a buffer: its first element into its address
    // (`VICTORY_PLACED_FOLD=1`; off by default). With it on, characters'
    // clothing and caps changed to other variants of theirs for single frames
    // in cutscenes (the boat ride, RTX 5070, 2026-11-27): views the title
    // keeps apart were taken for one. `VICTORY_PLACED_NORMAL=0` (no
    // clearing either) had it gone too; the clearing above alone was our
    // own before this merge, and keeps the shapes from leaking.
    if resource[0] == 1 && desc[1] == 1 && placed_fold() {
        let (count, stride, flags) = if unordered { (desc[4], desc[5], desc[8]) } else { (desc[6], desc[7], desc[8]) };
        // (Raw: a flag of 1 in both kinds of view.)
        let element = if stride > 0 {
            u64::from(stride)
        } else if flags & 1 != 0 {
            4
        } else {
            crate::resource::element(desc[0]).map_or(0, |(bytes, _)| bytes)
        };
        if element > 0 {
            let first = u64::from(desc[start]) | u64::from(desc[start + 1]) << 32;
            let address = (u64::from(desc[10]) | u64::from(desc[11]) << 32).wrapping_add(first.wrapping_mul(element));
            let len = u64::from(count) * element;
            (desc[start], desc[start + 1]) = (0, 0);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            (resource[4], resource[5]) = (len as u32, (len >> 32) as u32);
        }
    }
    (resource, desc)
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 && count != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        // (Into the hooked view heap: through our view, and noted.)
        #[cfg(windows)]
        unsafe {
            if !crate::heap_hooks::copy(dst, src, len as usize) {
                crate::titlewrite::put(dst as *mut u8, src as *const u8, len as usize)
            }
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        mirror_range(dst, count, step);
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    if dst_starts.is_null() || src_starts.is_null() || dst_ranges == 0 || src_ranges == 0 {
        return;
    }
    // SAFETY: the title passes `n` starts and sizes (or null sizes meaning 1 per range).
    let range_at = |starts: *const u64, sizes: *const u32, i: usize| unsafe {
        (*starts.add(i), if sizes.is_null() { 1 } else { *sizes.add(i) })
    };
    // One range into one range: as `copy_simple` (the common case).
    if src_ranges == 1 && dst_ranges == 1 {
        let (from, left) = range_at(src_starts, src_sizes, 0);
        let (to, room) = range_at(dst_starts, dst_sizes, 0);
        let count = left.min(room);
        if count != 0 {
            copy_simple(std::ptr::null(), count, to, from, kind);
        }
        return;
    }
    let copy_bytes = |to: u64, from: u64, bytes: usize| {
        // SAFETY: both ranges are descriptor slots the title owns.
        #[cfg(windows)]
        unsafe {
            crate::titlewrite::put(to as *mut u8, from as *const u8, bytes)
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(from as *const u8, to as *mut u8, bytes)
        };
    };
    // The ranges as they are now: the title's arrays may lie in the slots this copy writes
    // (`general_path_snapshots_metadata_before_overwriting_it`).
    let dst: Vec<(u64, u32)> = (0..dst_ranges as usize).map(|i| range_at(dst_starts, dst_sizes, i)).collect();
    let src: Vec<(u64, u32)> = (0..src_ranges as usize).map(|i| range_at(src_starts, src_sizes, i)).collect();
    let mut di = 0usize;
    let (mut to, mut room) = dst[0];
    di += 1;
    #[cfg(windows)]
    let mut copied_total = 0u64;
    #[cfg(windows)]
    let mut skipped_any = false;
    #[cfg(windows)]
    let mut written_segments: Vec<(u64, u32)> = Vec::new();
    'outer: for si in 0..src_ranges as usize {
        let (mut from, mut left) = src[si];
        while left > 0 {
            while room == 0 {
                if di >= dst_ranges as usize {
                    break 'outer;
                }
                (to, room) = dst[di];
                di += 1;
            }
            let n = left.min(room);
            let bytes = u64::from(n) * step;
            if to != 0 && from != 0 {
                copy_bytes(to, from, bytes as usize);
                #[cfg(windows)]
                if skipped_any {
                    written_segments.push((to, n));
                } else {
                    copied_total += u64::from(n);
                }
            } else {
                #[cfg(windows)]
                if !skipped_any {
                    skipped_any = true;
                    let mut rem = copied_total;
                    for j in 0..dst_ranges as usize {
                        if rem == 0 {
                            break;
                        }
                        let (d, c) = dst[j];
                        let take = rem.min(u64::from(c)) as u32;
                        if take > 0 && d != 0 {
                            written_segments.push((d, take));
                        }
                        rem -= u64::from(take);
                    }
                }
            }
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
    #[cfg(windows)]
    if skipped_any {
        if !written_segments.is_empty() {
            mirror_ranges(step, written_segments.into_iter());
        }
    } else if copied_total > 0 {
        let mut rem = copied_total;
        mirror_ranges(
            step,
            (0..dst_ranges as usize).map_while(|j| {
                if rem == 0 {
                    return None;
                }
                let (d, c) = dst[j];
                let take = rem.min(u64::from(c)) as u32;
                rem -= u64::from(take);
                Some((d, take))
            }),
        );
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    // Descriptor heap hooks: the title's hooked writers tell this heap's slots.
    #[cfg(windows)]
    if placed && visible && desc.kind == VIEWS_KIND {
        crate::heap_hooks::adopt(start, desc.count);
    }
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::DESCRIPTOR_HEAP);

#[cfg(all(test, windows))]
mod safety_tests {
    use super::*;
    use crate::object::S_OK;

    #[test]
    fn released_view_heap_evicts_memory_heap_entry() {
        #[repr(C)]
        struct Extended(HeapDesc, Placement);

        struct HeapGuard(This);
        impl HeapGuard {
            fn release_now(&mut self) -> u32 {
                let ptr = std::mem::replace(&mut self.0, std::ptr::null());
                if ptr.is_null() { 0 } else { release(ptr) }
            }
        }
        impl Drop for HeapGuard {
            fn drop(&mut self) {
                let _ = self.release_now();
            }
        }

        let Some(host) = crate::host::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let extended = Extended(
            HeapDesc {
                kind: VIEWS_KIND,
                count: 64,
                flags: SHADER_VISIBLE,
                nodes: 1,
            },
            Placement {
                address: 0,
                size: 0,
            },
        );
        let mut raw = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], &mut raw),
            S_OK
        );
        let mut h = HeapGuard(raw);
        let Some(host_heap) = heap(h.0).host() else {
            return;
        };
        let key = std::ptr::from_ref(host_heap) as usize;
        if crate::memory::ready(
            &list,
            host_heap,
            &[],
            &[],
            &[],
            crate::memory::Use::Reads,
            None,
        )
        .is_none()
        {
            return;
        }
        assert!(crate::memory::has_heap(key));
        assert_eq!(h.release_now(), 0);
        assert!(!crate::memory::has_heap(key));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    #[test]
    fn single_range_dispatch_preserves_complete_descriptor_bytes() {
        use std::ptr::null;

        for kind in 0..4 {
            let step = increment(kind).unwrap() as usize;
            let words = step / size_of::<u64>();
            for (source_size, destination_size) in [
                (None, None),
                (None, Some(4)),
                (Some(3), None),
                (Some(4), Some(4)),
                (Some(3), Some(2)),
                (Some(0), Some(4)),
                (Some(2), Some(0)),
            ] {
                for destination in [1, 4] {
                    let mut actual: [u64; 128] = std::array::from_fn(|i| i as u64 + 17);
                    let mut expected = actual;
                    let copied =
                        source_size.unwrap_or(1).min(destination_size.unwrap_or(1)) as usize;
                    expected.copy_within(..copied * words, destination * words);
                    let src = actual.as_mut_ptr() as u64;
                    let dst = src + (destination * step) as u64;

                    copy(
                        null(),
                        1,
                        &dst,
                        destination_size.as_ref().map_or(null(), std::ptr::from_ref),
                        1,
                        &src,
                        source_size.as_ref().map_or(null(), std::ptr::from_ref),
                        kind,
                    );
                    assert_eq!(
                        actual, expected,
                        "{kind} {source_size:?} {destination_size:?} {destination}"
                    );
                }
            }
        }
    }

    #[test]
    fn general_path_snapshots_metadata_before_overwriting_it() {
        let mut descriptors = [11u64, 12, 13, 14, 21, 22, 23, 24, 0, 0, 0, 0, 0, 0, 0, 0];
        let slots = descriptors.as_mut_ptr();
        let start = slots as u64;
        let dest = [start + 64, start + 96];
        // SAFETY: both initialized source handle entries are in the first
        // destination slot, and all descriptor accesses stay in the array.
        unsafe {
            slots.add(8).write(start);
            slots.add(9).write(start + 32);
            copy(
                std::ptr::null(),
                2,
                dest.as_ptr(),
                std::ptr::null(),
                2,
                slots.add(8),
                std::ptr::null(),
                0,
            );
        }
        assert_eq!(
            descriptors,
            [
                11, 12, 13, 14, 21, 22, 23, 24, 11, 12, 13, 14, 21, 22, 23, 24
            ]
        );
    }

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    /// The pages a lean round asks about end with the page that holds the
    /// end of the mirrored slots (whole), and never past the heap.
    #[test]
    fn a_lean_round_asks_up_to_the_page_of_the_mirrored_end() {
        const P: usize = 64 << 10;
        let start = 0x40_0000_0000usize;
        let end = start + 1_245_184 * 32;
        assert_eq!(sync_asked(start, end, None, P), (start, end));
        let at = start + 606_783 * 32;
        let (from, to) = sync_asked(start, end, Some(at), P);
        assert_eq!(from, start);
        assert!(to >= at && to - at < P && to.is_multiple_of(P), "{to:#x}");
        // A heap whose slots are all mirrored: the whole heap, not past it.
        assert_eq!(sync_asked(start, start + 100, Some(start + 100), P), (start, start + 100));
        // On a page's end: that page, no more.
        assert_eq!(sync_asked(start, end, Some(start + 3 * P), P), (start, start + 3 * P));
    }

    /// What a round finds a heap's changed records to be, the old way (all
    /// taken, every part read whole, compared by `changed_records`) and the
    /// lean way (taken up to the mirrored end's page, parts cut there,
    /// compared eight at a time): records of the title's heap in plain
    /// memory, the ranges the write watch would give, the records last seen.
    /// The slots whose records were new, in the order the round has them,
    /// and the bytes it read.
    fn round_of(
        heap: &[u8],
        seen: &mut [u8],
        taken: &[(usize, usize)],
        mirrored: u32,
        lean: bool,
    ) -> (Vec<u32>, usize) {
        const P: usize = 64 << 10;
        let (start, step) = (heap.as_ptr() as usize, 32u64);
        let end = start + heap.len();
        let mirrored_end = lean.then(|| start + mirrored as usize * 32);
        let (_, to) = sync_asked(start, end, mirrored_end, P);
        // (The write watch's answer, as `Tracked::take` cuts it.)
        let taken: Vec<(usize, usize)> =
            taken.iter().map(|&(a, b)| (a.max(start), b.min(to))).filter(|r| r.0 < r.1).collect();
        let mut out = Vec::new();
        let mut read = 0;
        let mut copy = Vec::new();
        for (from, to) in sync_parts(&taken, mirrored_end, P) {
            let slots = changed_slots(from, to, start, step, mirrored);
            let first = ((from - start) as u64).div_ceil(step).max(slots.start);
            let lead = (start as u64 + first * step) as usize;
            copy.clear();
            copy.extend_from_slice(&heap[from - start..to - start]);
            read += to - from;
            let Some(records) = copy.get(lead.wrapping_sub(from)..) else {
                continue;
            };
            let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first)) as usize;
            let at = first as usize * 32;
            let last = &mut seen[at..at + count * 32];
            if lean {
                crate::descriptor::host::tests_changed_records_lean(last, &records[..count * 32], 32, first as u32, &mut out);
            } else {
                crate::descriptor::host::tests_changed_records(last, &records[..count * 32], 32, first as u32, &mut out);
            }
        }
        (out, read)
    }

    /// A heap like the title's (slots past the host's capacity are the
    /// draws' tables, which the title writes all the time), changed in the
    /// patterns a frame has: the old and the lean round mirror the same
    /// slots, leave the same records last seen below the mirrored end, and
    /// the lean one reads no byte past that end.
    #[test]
    fn the_lean_round_mirrors_what_the_old_round_mirrors() {
        const P: usize = 64 << 10;
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Slots: a small heap (40 pages) with its end in the middle of a page.
        let (count, mirrored) = (40 * P / 32, 21 * P as u32 / 32 + 77);
        // (A 64 KiB aligned heap, as the title's placed heaps are.)
        let mut backing = vec![0u8; count * 32 + P];
        let off = backing.as_ptr().align_offset(P);
        let heap = &mut backing[off..off + count * 32];
        for b in heap.iter_mut() {
            *b = random() as u8;
        }
        let start = heap.as_ptr() as usize;
        let mut seen_old = heap.to_vec();
        let mut seen_new = heap.to_vec();
        for frame in 0..24 {
            // The title writes: scattered records, a run of a draw's table,
            // the tables past the end, and records written as they were.
            let mut taken: Vec<(usize, usize)> = Vec::new();
            for _ in 0..40 {
                let slot = (random() as usize) % count;
                let n = 1 + (random() as usize) % if frame % 3 == 0 { 300 } else { 4 };
                for s in slot..(slot + n).min(count) {
                    if random() % 4 != 0 {
                        heap[s * 32 + (random() as usize) % 32] ^= 1 + (random() % 255) as u8;
                    }
                }
                let (a, b) = (start + slot * 32, start + (slot + n).min(count) * 32);
                // As the write watch says it: 4 KiB parts, or whole pages.
                let unit = if frame % 2 == 0 { 4096 } else { P };
                taken.push((a & !(unit - 1), b.next_multiple_of(unit)));
            }
            taken.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for (a, b) in taken {
                match merged.last_mut() {
                    Some(last) if a <= last.1 => last.1 = last.1.max(b),
                    _ => merged.push((a, b)),
                }
            }
            let (old, read_old) = round_of(heap, &mut seen_old, &merged, mirrored, false);
            let (new, read_new) = round_of(heap, &mut seen_new, &merged, mirrored, true);
            assert_eq!(new, old, "frame {frame}");
            assert!(new.iter().all(|&s| s < mirrored));
            assert!(read_new <= read_old, "frame {frame}: {read_new} > {read_old}");
            let below = mirrored as usize * 32;
            assert_eq!(seen_new[..below], seen_old[..below], "frame {frame}");
            // What the round mirrored is what the heap holds now.
            for &s in &new {
                assert_eq!(seen_new[s as usize * 32..][..32], heap[s as usize * 32..][..32]);
            }
        }
    }

    /// A round over a heap the size of the title's (1,245,184 slots, the
    /// first 606,783 mirrored) whose changed pages are half of all, with 3%
    /// of the records below the mirrored end new: the old round's reading
    /// and comparing against the lean round's.
    /// `cargo test --release -p victory-gpu lean_round_benchmark -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn lean_round_benchmark() {
        const P: usize = 64 << 10;
        let mut seed = 0x0DDB_1A5E_5BAD_5EEDu64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (count, mirrored) = (1_245_184usize, 606_783u32);
        let mut backing = vec![0u8; count * 32 + P];
        let off = backing.as_ptr().align_offset(P);
        let heap = &mut backing[off..off + count * 32];
        for b in heap.iter_mut() {
            *b = random() as u8;
        }
        let start = heap.as_ptr() as usize;
        let seen_base = heap.to_vec();
        for s in 0..mirrored as usize {
            if random() % 33 == 0 {
                heap[s * 32 + 3] ^= 0x77;
            }
        }
        // Every other page changed, all through the heap.
        let taken: Vec<(usize, usize)> = (0..count * 32 / P).step_by(2).map(|p| (start + p * P, start + (p + 1) * P)).collect();
        let mut results = Vec::new();
        for lean in [false, true] {
            let rounds = 8;
            let mut spent = std::time::Duration::ZERO;
            let mut found = (Vec::new(), 0);
            for _ in 0..rounds {
                let mut seen = seen_base.clone();
                let began = std::time::Instant::now();
                found = round_of(heap, &mut seen, &taken, mirrored, lean);
                spent += began.elapsed();
            }
            let ms = spent.as_secs_f64() * 1e3 / rounds as f64;
            println!(
                "{}: {:.2} ms a round, {:.1} MB read, {} records new",
                if lean { "lean" } else { "old" },
                ms,
                found.1 as f64 / (1 << 20) as f64,
                found.0.len()
            );
            results.push(found.0);
        }
        assert_eq!(results[0], results[1]);
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// A placed shader-visible heap of `kind` over `blocks` 64 KiB blocks of
    /// write-watched memory, with its host heap: the memory, the heap and its
    /// slots. `None` without a host device (nothing is left behind).
    #[cfg(windows)]
    fn watched_heap(kind: u32, blocks: usize) -> Option<(*mut u8, This, u32)> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let bytes = blocks * crate::watch::PAGE;
        // SAFETY: memory of the test's own.
        let memory = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!memory.is_null());
        let step = increment(kind).unwrap() as usize;
        let count = (bytes / step) as u32;
        let desc = HeapDesc { kind, count, flags: SHADER_VISIBLE, nodes: 1 };
        let placement = Placement { address: memory as u64, size: bytes as u64 };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if heap(h).host().is_none() || heap(h).written.is_none() {
            slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
            // SAFETY: this allocation belongs to the test.
            unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
            return None;
        }
        Some((memory.cast(), h, count))
    }

    #[cfg(windows)]
    fn unwatch_heap(memory: *mut u8, h: This) {
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(memory.cast(), 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
    }

    /// The records last seen of the heap `h`, all of them.
    #[cfg(windows)]
    fn seen_of(h: This, step: usize, count: u32) -> Vec<u8> {
        let host = heap(h).host().unwrap();
        let copied = host.copied_begin(step);
        // SAFETY: nothing else reads the records meanwhile (the lock is held).
        unsafe { copied.seen(0, count as usize) }.to_vec()
    }

    /// What every slot of the heap `h` shows.
    #[cfg(windows)]
    fn shown_of(h: This, count: u32) -> Vec<(u64, bool, u64)> {
        let host = heap(h).host().unwrap();
        (0..count).map(|i| host.shown_for_tests(i)).collect()
    }

    /// The title's writes of a stretch of a frame, into two heaps alike:
    /// single records, a run (a draw's table), a run copied from elsewhere in
    /// the heap as bytes, records written again as they were, slots cleared.
    /// `records` are the kinds of record to write, `step` bytes each.
    #[cfg(windows)]
    fn title_writes(random: &mut impl FnMut() -> u64, heaps: [*mut u8; 2], count: usize, step: usize, records: &[Vec<u8>], writes: usize) {
        let put = |slot: usize, bytes: &[u8]| {
            for memory in heaps {
                // SAFETY: inside the heap's memory.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), memory.add(slot * step), step) };
            }
        };
        for _ in 0..writes {
            let slot = random() as usize % count;
            match random() % 8 {
                // A run of records, as a draw's table is filled.
                0 => {
                    let n = 1 + random() as usize % 40;
                    for s in slot..(slot + n).min(count) {
                        put(s, &records[random() as usize % records.len()]);
                    }
                }
                // A run copied from elsewhere in the heap, as bytes.
                1 => {
                    let n = 1 + random() as usize % 300;
                    let from = random() as usize % count;
                    let n = n.min(count - slot).min(count - from);
                    for memory in heaps {
                        // SAFETY: both runs lie in the heap.
                        unsafe { std::ptr::copy(memory.add(from * step), memory.add(slot * step), n * step) };
                    }
                }
                // The record again, as it is: the block is written, nothing is new.
                2 => {
                    // SAFETY: inside the first heap's memory.
                    let now = unsafe { std::slice::from_raw_parts(heaps[0].add(slot * step), step) }.to_vec();
                    put(slot, &now);
                }
                // Cleared.
                3 => put(slot, &vec![0; step]),
                // Bytes that are no record (and are new every time).
                4 => {
                    let mut bytes = vec![0u8; step];
                    for b in bytes.iter_mut().skip(4) {
                        *b = random() as u8;
                    }
                    put(slot, &bytes);
                }
                _ => put(slot, &records[random() as usize % records.len()]),
            }
        }
    }

    /// Records of a view heap as the title copies them in: constant buffer
    /// views (they wait for a draw), views of objects that are gone (made as
    /// none), each with what the title has in the record's other bytes.
    #[cfg(windows)]
    fn view_records(random: &mut impl FnMut() -> u64, n: usize) -> Vec<Vec<u8>> {
        (0..n)
            .map(|k| {
                let [i, generation] = if k % 4 == 3 {
                    // (No entry of the views' table has this generation.)
                    [0x00ff_fff0 + k as u32, 0x0123_4567]
                } else {
                    words_for(View::Constant(0x10_0000_0000 + (random() % (1 << 30)) * 256, 256 * (1 + (k as u32 % 8))))
                };
                let mut bytes = vec![0u8; 32];
                for (word, at) in [VIEW_TAG, i, generation].iter().zip([0, 4, 8]) {
                    bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
                }
                for b in &mut bytes[12..] {
                    *b = random() as u8;
                }
                bytes
            })
            .collect()
    }

    /// Records of a sampler heap: samplers the device made (their host slots
    /// are made at once).
    #[cfg(windows)]
    fn sampler_records(n: usize) -> Vec<Vec<u8>> {
        (0..n)
            .map(|k| {
                let mut elsewhere = [0u64; 2];
                let sampler = [21, 1 + k as u32 % 3, 1 + (k as u32 / 3) % 3, 3, 0, 1 + k as u32 % 16, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
                create_sampler(std::ptr::null(), &sampler, elsewhere.as_mut_ptr() as u64);
                elsewhere.iter().flat_map(|w| w.to_le_bytes()).collect()
            })
            .collect()
    }

    /// Two heaps the title writes alike, one synced by rounds alone, as
    /// before, and one with looks between the rounds ([`sync_ahead`]), over
    /// many frames of scattered records, tables, copies as bytes and records
    /// written as they were: after every round both show the same in every
    /// slot (the record each host slot is made from, whether it shows none,
    /// the address noted for it) and have the same records last seen, which
    /// are the title's wherever the watch named a block. A view heap and a
    /// sampler heap, each with its twin; looks of all sizes, some cut short.
    #[cfg(windows)]
    #[test]
    fn looks_between_rounds_leave_what_rounds_alone_leave() {
        let mut seed = 0x5EED_0F_A_10_0Cu64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for kind in [VIEWS_KIND, SAMPLERS] {
            let step = increment(kind).unwrap() as usize;
            let blocks = if kind == VIEWS_KIND { 6 } else { 3 };
            let Some((memory_a, a, count)) = watched_heap(kind, blocks) else {
                return; // no host GPU
            };
            let Some((memory_b, b, _)) = watched_heap(kind, blocks) else {
                unwatch_heap(memory_a, a);
                return;
            };
            let records = if kind == VIEWS_KIND { view_records(&mut random, 24) } else { sampler_records(12) };
            // Some slots a draw read through a table lately, in both.
            if kind == VIEWS_KIND {
                for _ in 0..count / 8 {
                    let slot = random() as u32 % count;
                    for h in [a, b] {
                        heap(h).host().unwrap().texture_slot_tabled(slot, true);
                    }
                }
            }
            let (mut looks, mut found) = (0, 0);
            for frame in 0..48 {
                crate::frame::test_advance();
                // Three stretches of the title's writes; after each, in the
                // second heap, perhaps a look.
                for _ in 0..3 {
                    let writes = if frame % 5 == 4 { 0 } else { 1 + random() as usize % 60 };
                    title_writes(&mut random, [memory_a, memory_b], count as usize, step, &records, writes);
                    if random() % 4 != 0 {
                        let most = [1, 2, 48, 1000][random() as usize % 4];
                        // (Cut short after some blocks, as by a round asked for.)
                        let left = std::cell::Cell::new(if random() % 3 == 0 { random() % 4 } else { u64::MAX });
                        let stop = || {
                            left.set(left.get().saturating_sub(1));
                            left.get() == 0
                        };
                        let before = AHEAD[3].load(std::sync::atomic::Ordering::Relaxed);
                        sync_heaps_ahead(Some(b as usize), u64::MAX, most, &stop);
                        looks += 1;
                        found += AHEAD[3].load(std::sync::atomic::Ordering::Relaxed) - before;
                    }
                }
                sync_heaps_as(Some(a as usize), false, Round::Other);
                sync_heaps_as(Some(b as usize), true, Round::Other);
                let (shown_a, shown_b) = (shown_of(a, count), shown_of(b, count));
                if let Some(at) = (0..count as usize).find(|&i| shown_a[i] != shown_b[i]) {
                    panic!("kind {kind} frame {frame} slot {at}: {:x?} by rounds alone, {:x?} with looks", shown_a[at], shown_b[at]);
                }
                let (seen_a, seen_b) = (seen_of(a, step, count), seen_of(b, step, count));
                assert!(seen_a == seen_b, "kind {kind} frame {frame}: the records last seen differ");
                // (What the rounds have seen is what the title has: every
                // block written was named by the watch.)
                // SAFETY: the heap's memory.
                let title = unsafe { std::slice::from_raw_parts(memory_b, count as usize * step) };
                assert!(seen_b == title, "kind {kind} frame {frame}: a record the title wrote was not seen");
            }
            // The looks did find records before the rounds did.
            assert!(looks > 20 && found > 100, "kind {kind}: {looks} looks found {found} records");
            // What waited for a draw is made alike some frames on.
            for _ in 0..8 {
                crate::frame::test_advance();
                sync_heaps_as(Some(a as usize), false, Round::Other);
                sync_heaps_as(Some(b as usize), true, Round::Other);
            }
            assert!(shown_of(a, count) == shown_of(b, count), "kind {kind}: after the waits");
            unwatch_heap(memory_a, a);
            unwatch_heap(memory_b, b);
        }
    }

    /// A look reads only blocks in which a record was found new within its
    /// window, and the block after one in which it finds one now only if the
    /// watch named that one lately; a block that was never written is never
    /// read by a look.
    #[cfg(windows)]
    #[test]
    fn a_look_reads_only_blocks_lately_written() {
        const P: usize = crate::watch::PAGE;
        let Some((memory, h, count)) = watched_heap(VIEWS_KIND, 4) else {
            return; // no host GPU
        };
        let at = h as usize;
        let looked = || AHEAD[1].load(std::sync::atomic::Ordering::Relaxed);
        let put = |slot: usize, byte: u8| {
            // SAFETY: inside the heap's memory.
            unsafe { memory.add(slot * 32 + 20).write(byte) };
        };
        let per = P / 32;
        // Nothing known of the heap: a look reads nothing.
        put(5, 1);
        let before = looked();
        sync_heaps_ahead(Some(at), u64::MAX, 48, &|| false);
        assert_eq!(looked(), before);
        // A round finds a record new in block 0 (and the watch names blocks 0
        // and 2: in block 2 a record is written as it was).
        put(2 * per + 7, 0);
        sync_heaps_as(Some(at), true, Round::Other);
        // Written again, and block 1 too, which the watch never named.
        put(6, 2);
        put(per + 3, 3);
        let before = looked();
        sync_heaps_ahead(Some(at), u64::MAX, 48, &|| false);
        // Block 0 alone: block 1 is not followed into.
        assert_eq!(looked() - before, 1);
        let seen = seen_of(h, 32, count);
        assert_eq!(seen[6 * 32 + 20], 2);
        assert_eq!(seen[(per + 3) * 32 + 20], 0, "a look read a block the watch never named");
        // The round reads it, as before.
        sync_heaps_as(Some(at), true, Round::Other);
        assert_eq!(seen_of(h, 32, count)[(per + 3) * 32 + 20], 3);
        // Now blocks 0 and 1 had new records; block 2 was named by the watch:
        // a look that finds block 1 written again follows into block 2.
        put(per + 4, 4);
        put(2 * per + 9, 5);
        let before = looked();
        sync_heaps_ahead(Some(at), u64::MAX, 48, &|| false);
        assert_eq!(looked() - before, 3);
        assert_eq!(seen_of(h, 32, count)[(2 * per + 9) * 32 + 20], 5);
        // Outside the window: nothing is read.
        std::thread::sleep(std::time::Duration::from_millis(3));
        put(8, 6);
        let before = looked();
        sync_heaps_ahead(Some(at), 1, 48, &|| false);
        assert_eq!(looked(), before);
        unwatch_heap(memory, h);
    }

    /// What the looks between rounds take off a round a submission waits for:
    /// two view heaps of 64 blocks (131,072 slots) the title writes alike, some
    /// 2,200 records in 33 blocks between two rounds as outdoors (the user's
    /// logs of 2026-11-30), three quarters of them constant buffer views (their
    /// addresses are noted, they wait for a draw), the rest no views; in the
    /// second heap a look after nine tenths of the writes.
    /// `cargo test --release -p victory-gpu looks_between_rounds_benchmark -- --ignored --nocapture`
    /// (with `VICTORY_SYNC_IN_PLACE=1 VICTORY_SYNC_FINE=1` in the environment:
    /// the rounds as the launchers have them).
    ///
    /// 9800X3D, 2026-11-30, release: a round by itself 0.60-0.65 ms, after a
    /// look 0.51-0.55 ms (709 of 2,164 records left to it); the look 0.30 ms
    /// on its one thread for 48 blocks. Read in place: 0.50 against 0.42 ms,
    /// the look 0.23 ms. Of a round here only 0.19 ms is asking, reading,
    /// comparing and making; the rest is the views that waited four frames
    /// for a draw and are made then (every round is a frame here, so some
    /// 1,600 a round against 500-670 a frame in the title), which a look
    /// leaves as it is. So a look takes about half of the part of a round
    /// that it can take.
    #[cfg(windows)]
    #[test]
    #[ignore = "benchmark"]
    fn looks_between_rounds_benchmark() {
        use std::sync::atomic::Ordering::Relaxed;
        const BLOCKS: usize = 64;
        let mut seed = 0x0B5E_55ED_0F_C0DEu64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let Some((memory_a, a, count)) = watched_heap(VIEWS_KIND, BLOCKS) else {
            return; // no host GPU
        };
        let Some((memory_b, b, _)) = watched_heap(VIEWS_KIND, BLOCKS) else {
            unwatch_heap(memory_a, a);
            return;
        };
        let per = crate::watch::PAGE / 32;
        let records = view_records(&mut random, 64);
        let (rounds, each) = (200, 2200);
        let mut spent = [std::time::Duration::ZERO; 3];
        let mut counts = [[0u64; 2]; 3];
        let read = |of: &[std::sync::atomic::AtomicU64], i: usize| of[i].load(Relaxed);
        for round in 0..rounds + 8 {
            crate::frame::test_advance();
            // The title's writes move through the heap: 33 blocks from here on.
            let base = round * 11 % BLOCKS;
            let mut writes = |n: usize, heaps: [*mut u8; 2]| {
                for _ in 0..n {
                    let slot = ((base + random() as usize % 33) % BLOCKS) * per + random() as usize % per;
                    let mut bytes = records[random() as usize % records.len()].clone();
                    if random() % 4 == 0 {
                        bytes[0] ^= 0x55;
                    }
                    bytes[16..24].copy_from_slice(&random().to_le_bytes());
                    for memory in heaps {
                        // SAFETY: inside the heap's memory.
                        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), memory.add(slot * 32), 32) };
                    }
                }
            };
            writes(each * 9 / 10, [memory_a, memory_b]);
            let warm = round < 8;
            let before = [read(&AHEAD, 2), read(&AHEAD, 3)];
            let began = std::time::Instant::now();
            sync_heaps_ahead(Some(b as usize), u64::MAX, AHEAD_MOST, &|| false);
            if !warm {
                spent[2] += began.elapsed();
                counts[2][0] += read(&AHEAD, 2) - before[0];
                counts[2][1] += read(&AHEAD, 3) - before[1];
            }
            writes(each / 10, [memory_a, memory_b]);
            for (k, h) in [a, b].into_iter().enumerate() {
                let of = &ROUNDS[Round::Other as usize];
                let before = [read(of, 1), read(of, 2)];
                let began = std::time::Instant::now();
                sync_heaps_as(Some(h as usize), k == 1, Round::Other);
                if !warm {
                    spent[k] += began.elapsed();
                    counts[k][0] += read(of, 1) - before[0];
                    counts[k][1] += read(of, 2) - before[1];
                }
            }
        }
        assert!(shown_of(a, count) == shown_of(b, count));
        let per_round = |k: usize| (spent[k].as_secs_f64() * 1e3 / rounds as f64, counts[k][0] / rounds as u64, counts[k][1] / rounds as u64);
        let (alone, with, look) = (per_round(0), per_round(1), per_round(2));
        println!("a round by itself:        {:.3} ms, {} slots looked at, {} records new", alone.0, alone.1, alone.2);
        println!("a round after a look:     {:.3} ms, {} slots looked at, {} records new", with.0, with.1, with.2);
        println!("the look (one thread):    {:.3} ms, {} slots looked at, {} records new", look.0, look.1, look.2);
        // (Both heaps' rounds, the first eight too.)
        let split = [2, 3, 4].map(|i| SYNC_SPLIT[i].load(Relaxed) as f64 / 1e6 / (2 * (rounds + 8)) as f64);
        println!("of a round, on average:   {:.3} ms asking the watch, {:.3} reading and comparing, {:.3} making", split[0], split[1], split[2]);
        unwatch_heap(memory_a, a);
        unwatch_heap(memory_b, b);
    }

    /// Two placed views alike but for the words their kind does not use
    /// (the padding after the component mapping, the union's unused tail)
    /// are one record; a used word still tells them apart.
    #[test]
    fn placed_views_ignore_unused_view_words() {
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let null = std::ptr::null();
        let resource = [1, 0, 0, 0, 0x4000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        // A structured buffer view: words 4-5 first element, 6 count, 7
        // stride, 8 flags; 3 and 9 are not used.
        let srv = [0, 1, 0x1688, 0, 16, 0, 64, 16, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
        // An unordered buffer view: words 2-3 first element, 4 count, 5
        // stride, 6-7 counter offset, 8 flags; 9 is not used.
        let uav = [0, 1, 16, 0, 64, 16, 0, 0, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
        for (unordered, create, desc, unused, used) in [
            (false, create_placed_srv as extern "system" fn(_, _, _, _), srv, [3usize, 9], 6usize),
            (true, create_placed_uav, uav, [9, 9], 4),
        ] {
            create(null, &resource, &desc, handle);
            let first = slot;
            // Kept as `normal_placed` makes it (a buffer view's first element folded into its address).
            let (r, d) = normal_placed(unordered, resource, desc);
            assert_eq!(view(handle), Some(View::Placed(unordered, r, d)));
            let mut noisy = desc;
            for w in unused {
                noisy[w] = 0xdead_beef;
            }
            create(null, &resource, &noisy, handle);
            assert_eq!(slot, first, "unused words left out");
            let mut other = desc;
            other[used] += 1;
            create(null, &resource, &other, handle);
            assert_ne!(slot, first, "a used word counts");
        }
        // A 2D texture view uses four words of the union (4-7): 8 and 9 go.
        let mut tex = [28, 4, 0x1688, 0x77, 0, 1, 0, 0, 0x55, 0x66, 0x2000, 0x6, 0, 0, 0, 0];
        create_placed_srv(null, &resource, &tex, handle);
        tex[3] = 0;
        (tex[8], tex[9]) = (0, 0);
        assert_eq!(view(handle), Some(View::Placed(false, resource, tex)));
    }

    #[test]
    fn placed_views_share_resources_across_description_padding() {
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let view_desc = [0u32; 16];
        let null = std::ptr::null();
        let mut resource = [3, 0, 0, 0, 8, 0, 8, 0x10001, 28, 1, 0, 0, 0, 0];
        let expected = resource;
        for (unordered, create) in [
            (false, create_placed_srv as extern "system" fn(_, _, _, _)),
            (true, create_placed_uav),
        ] {
            create(null, &expected, &view_desc, handle);
            let first = slot;
            resource[1] = 0xaaaa_aaaa;
            resource[13] = 0xbbbb_bbbb;
            create(null, &resource, &view_desc, handle);
            assert_eq!(slot, first);
            assert_eq!(
                view(handle),
                Some(View::Placed(unordered, expected, view_desc))
            );
            let mut other = resource;
            other[12] = 4;
            create(null, &other, &view_desc, handle);
            assert_ne!(slot, first);
        }
    }

    /// A null constant buffer view description writes a null view over the
    /// slot, as D3D12 does: the view there before is not read again.
    #[test]
    fn a_null_cbv_clears_the_view_there_before() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let at = slots.as_ptr() as u64;
        create_cbv(null, &[0x1000, 1, 256, 0], at);
        assert_eq!(view(at), Some(View::Constant(0x1_0000_1000, 256)));
        create_cbv(null, std::ptr::null(), at);
        assert_eq!(view(at), Some(View::Constant(0, 0)));
        create_srv(null, null, std::ptr::null(), at);
        assert_eq!(view(at), Some(View::Shader(0, None)));
        create_cbv(null, std::ptr::null(), at);
        assert_eq!(view(at), Some(View::Constant(0, 0)));
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// Entries of views no resource releases stay under their cap: the
    /// oldest go stale, the newest still name their views, entries are
    /// reused rather than added, and views of resources are never dropped.
    #[test]
    fn ownerless_entries_are_capped() {
        let mut views = Views {
            list: Vec::new(),
            index: FastMap::default(),
            by_resource: FastMap::default(),
            free: Vec::new(),
            ownerless: std::collections::VecDeque::new(),
        };
        let placed = |n: u32| View::Placed(false, [n; 14], [n; 16]);
        let named = |views: &Views, words: [u32; 2], view: &View| {
            views.list.get(words[0] as usize).is_some_and(|(v, g)| *g == words[1] && v == view)
        };
        let words: Vec<[u32; 2]> = (0..10).map(|n| views.entry_kept(placed(n), 4)).collect();
        assert_eq!(views.index.len(), 4, "four kept");
        assert!(views.list.len() <= 5, "entries reused, not added: {}", views.list.len());
        for n in 0..6 {
            assert!(!named(&views, words[n], &placed(n as u32)), "entry {n} stale");
        }
        for n in 6..10 {
            assert!(named(&views, words[n], &placed(n as u32)), "entry {n} kept");
        }
        // The same view written again keeps its words.
        assert_eq!(views.entry_kept(placed(9), 4), words[9]);
        // A view of a resource is freed with the resource only.
        let shader = View::Shader(0x1234, None);
        let kept = views.entry_kept(shader.clone(), 4);
        for n in 10..40 {
            views.entry_kept(placed(n), 4);
        }
        assert!(named(&views, kept, &shader));
        assert!(views.list.len() <= 6);
        // 0 keeps them all.
        for n in 40..60 {
            views.entry_kept(placed(n), 0);
        }
        assert_eq!(views.index.len(), 1 + 4 + 20);
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn buffer_views_differing_in_padding_are_one_shape_and_offsets_stay_apart() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A raw buffer view of 17 dwords (format 0x27, raw flag), its
        // resource 0x1_0000 bytes wide; padding as a stack might leave it.
        let resource = |junk: u32, width: u32| -> [u32; 14] {
            [1, junk, 0, 0, width, 0, 1, 0x10001, 0, 1, 0, 1, 0, junk ^ 0x5a5a]
        };
        let view_desc = |junk: u32, first: u32, address: u64| -> [u32; 16] {
            let mut d = [0u32; 16];
            d[..10].copy_from_slice(&[0x27, 1, 0x1688, junk, first, 0, 17, 0, 1, junk.rotate_left(7)]);
            (d[10], d[11]) = (address as u32, (address >> 32) as u32);
            d[12] = 0x16;
            d
        };
        let base = 0xd_7771_0000u64;
        let kept: [u32; 14] = [1, 0, 0, 0, 0x1_0000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        let mut seen = Vec::new();
        for n in 0..500u32 {
            // Other padding every time, seven offsets into one ring.
            create_placed_srv(null, &resource(n.wrapping_mul(0x9e37_79b9), 0x1_0000), &view_desc(n.wrapping_mul(0x85eb_ca6b), n % 7, base), at);
            let Some(View::Placed(false, r, d)) = view(at) else { panic!("a placed view") };
            // Padding cleared; the first element and the address kept as given
            // (folding them is VICTORY_PLACED_FOLD=1, off: it swapped clothing).
            assert_eq!(u64::from(d[10]) | u64::from(d[11]) << 32, base);
            assert_eq!((d[4], d[5], d[6], r), (n % 7, 0, 17, kept));
            assert_eq!((r[1], r[13], d[3], d[9]), (0, 0, 0, 0));
            seen.push((r, d[..10].to_vec()));
        }
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 7, "one shape for each offset, whatever the padding");
    }

    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses; words 1 and
        // 13 are the description's padding, which placed views keep as zero.
        let resource: [u32; 14] = std::array::from_fn(|k| if k == 1 || k == 13 { 0 } else { 0x5ee0_0000 + k as u32 });
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        // (As views are kept: their padding cleared, `normal_placed`.)
        let kept = normal_placed(false, resource, desc).0;
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == kept,
            _ => false,
        };
        let entries = || views_read().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || shapes_read().shapes.iter().filter(|s| s.1 == kept).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            let (r, d) = normal_placed(false, resource, desc);
            assert_eq!(view(at), Some(View::Placed(false, r, d)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        let (r, d) = normal_placed(true, resource, desc);
        assert_eq!(view(at), Some(View::Placed(true, r, d)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        let (r, d) = normal_placed(false, resource, desc);
        assert_eq!(view(at), Some(View::Placed(false, r, d)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    #[cfg(windows)]
    #[test]
    fn contiguous_descriptor_copies_replay_pending_and_update_live_slots() {
        let null = std::ptr::null();
        let desc = HeapDesc { kind: SAMPLERS, count: 320, flags: SHADER_VISIBLE, nodes: 0 };
        let mut h = null;
        assert_eq!(create(desc, Placement { address: 0, size: 0 }, &mut h), S_OK);
        let heap = heap(h);
        let dst = heap.start;
        let mut source = [[0u64; 2]; 304];
        let src = source.as_mut_ptr() as u64;
        for i in [0, 255, 256, 303] {
            create_sampler(null, &[21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0], src + i * 16);
        }
        copy_simple(null, 304, dst, src, SAMPLERS);
        assert_eq!(heap.pending.lock().unwrap().as_slice(), (0..304).collect::<Vec<_>>());
        if crate::host::host().is_some() {
            let host = heap.host().expect("host sampler heap");
            for i in [0, 255, 256, 303] {
                assert!(host.made(i));
            }
            // SAFETY: these are full descriptors in the live source and destination.
            unsafe {
                std::ptr::copy_nonoverlapping(src as *const u8, (dst + 16) as *mut u8, 16);
                (dst as *mut [u64; 2]).write_unaligned([0; 2]);
            }
            copy_simple(null, 304, dst, dst, SAMPLERS);
            assert!(!host.made(0));
            assert!(host.made(1));
            assert!(host.made(303));
        }
        release(h);
    }
}

#[cfg(all(test, windows))]
mod audit_regressions {
    use super::*;
    #[test]
    fn audit_range_matches_individual_with_aliases() {
        let memory = [0u64; 16];
        let start = memory.as_ptr() as u64;
        let register = |start, count| {
            let h = Box::new(Heap {
                object: Object::new(&FUNCTIONS),
                desc: HeapDesc {
                    kind: 0,
                    count,
                    flags: SHADER_VISIBLE,
                    nodes: 0,
                },
                start,
                memory: None,
                host: Default::default(),
                pending: Default::default(),
                written: None,
            });
            SHADER_HEAPS.write().unwrap().push((
                start,
                start + u64::from(count) * 32,
                &*h as *const Heap as usize,
            ));
            h
        };
        let earlier = register(start + 32, 1);
        let later = register(start, 3);
        for i in 0..3 {
            mirror(start + i * 32);
        }
        let take = || {
            (
                std::mem::take(&mut *earlier.pending.lock().unwrap()),
                std::mem::take(&mut *later.pending.lock().unwrap()),
            )
        };
        let expected = take();
        mirror_range(start, 3, 32);
        assert_eq!(take(), expected);
        mirror_ranges(32, [(start, 1), (start + 32, 1), (start + 64, 1)].into_iter());
        assert_eq!(take(), expected);
    }

    #[cfg(windows)]
    #[test]
    fn copy_multi_range_preserves_bytes_and_mirrors_single_slot_ranges() {
        let mut src_buf = [0u8; 32 * 4];
        for slot in 0..4usize {
            src_buf[slot * 32..(slot + 1) * 32].fill((slot + 1) as u8);
        }
        let mut dst_buf = [0u8; 32 * 5];
        let dst_base = dst_buf.as_mut_ptr() as u64;
        let src_base = src_buf.as_ptr() as u64;
        let heap = Box::new(Heap {
            object: Object::new(&FUNCTIONS),
            desc: HeapDesc {
                kind: 0,
                count: 5,
                flags: SHADER_VISIBLE,
                nodes: 0,
            },
            start: dst_base,
            memory: None,
            host: Default::default(),
            pending: Default::default(),
            written: None,
        });
        SHADER_HEAPS.write().unwrap().push((
            dst_base,
            dst_base + 5 * 32,
            &*heap as *const Heap as usize,
        ));
        let dst_starts = [dst_base, dst_base + 64, dst_base + 128];
        let dst_sizes = [1u32, 2, 1];
        let src_starts = [src_base, src_base + 32, src_base + 64, src_base + 96];
        copy(
            std::ptr::null(),
            dst_starts.len() as u32,
            dst_starts.as_ptr(),
            dst_sizes.as_ptr(),
            src_starts.len() as u32,
            src_starts.as_ptr(),
            std::ptr::null(),
            0,
        );
        assert_eq!(&dst_buf[0..32], &[1u8; 32]);
        assert_eq!(&dst_buf[32..64], &[0u8; 32]);
        assert_eq!(&dst_buf[64..96], &[2u8; 32]);
        assert_eq!(&dst_buf[96..128], &[3u8; 32]);
        assert_eq!(&dst_buf[128..160], &[4u8; 32]);
        assert_eq!(*heap.pending.lock().unwrap(), vec![0, 2, 3, 4]);
    }
}

#[cfg(all(test, windows))]
mod dynamic_slots_tests {
    use super::*;
    use crate::object::S_OK;

    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    /// Batched dynamic-slot reclamation handles empty batches, single-heap
    /// fast path, multi-heap grouping, wrong host-heap identities, title-slot
    /// indices below `host.count()`, and mixed valid/stale/dropped heap entries.
    #[test]
    fn release_dynamic_batch_handles_empty_single_multi_wrong_id_and_stale() {
        // Empty batch is a safe no-op.
        release_dynamic_batch(&[], true);

        let desc = HeapDesc { kind: VIEWS_KIND, count: 16, flags: SHADER_VISIBLE, nodes: 1 };
        let make_heap = || -> This {
            let mut h = std::ptr::null();
            assert_eq!(create(desc, Placement { address: 0, size: 0 }, &mut h), S_OK);
            h
        };

        let h1 = make_heap();
        let Some(host1) = heap(h1).host() else {
            release(h1);
            return; // no host GPU
        };
        let h2 = make_heap();
        let Some(host2) = heap(h2).host() else {
            release(h2);
            release(h1);
            return;
        };
        let h_stale = make_heap();
        let Some(host_stale) = heap(h_stale).host() else {
            release(h_stale);
            release(h2);
            release(h1);
            return;
        };
        let stale_addr = h_stale as usize;
        let stale_id = host_stale.id();
        let stale_slot = host_stale.dynamic(4).expect("stale heap slots");
        // Drop `h_stale` so its address is removed from `SHADER_HEAPS`.
        release(h_stale);

        let addr1 = h1 as usize;
        let id1 = host1.id();
        let addr2 = h2 as usize;
        let id2 = host2.id();
        let free1_init = host1.free_dynamic();
        let free2_init = host2.free_dynamic();

        // Single-heap fast path: allocate several ranges, test wrong-id fast
        // path first (no-op), then release with the right id (including
        // duplicate and a title-slot index below `host1.count()`).
        let a1 = host1.dynamic(5).unwrap();
        let a2 = host1.dynamic(7).unwrap();
        let a3 = host1.dynamic(3).unwrap();
        assert_eq!(host1.free_dynamic(), free1_init - 15);

        release_dynamic_batch(&[
            (addr1, id1.wrapping_add(999), a1, 5),
            (addr1, id1.wrapping_add(999), a2, 7),
        ], true);
        assert_eq!(host1.free_dynamic(), free1_init - 15, "wrong id must not free");

        release_dynamic_batch(&[
            (addr1, id1, 0, 4),  // title slot (< host1.count()), ignored safely
            (addr1, id1, a1, 5),
            (addr1, id1, a2, 7),
            (addr1, id1, a2, 7), // duplicate
            (addr1, id1, a3, 3),
        ], true);
        assert_eq!(host1.free_dynamic(), free1_init, "single-heap fast path frees all once");

        // Multi-heap + wrong-id + stale dropped heap + unknown address mixed in one batch.
        let b1 = host1.dynamic(6).unwrap();
        let b2 = host1.dynamic(4).unwrap();
        let c1 = host2.dynamic(8).unwrap();
        let c2 = host2.dynamic(2).unwrap();
        let keep1 = host1.dynamic(3).unwrap();
        assert_eq!(host1.free_dynamic(), free1_init - 13);
        assert_eq!(host2.free_dynamic(), free2_init - 10);

        release_dynamic_batch(&[
            (addr2, id2, c1, 8),
            (stale_addr, stale_id, stale_slot, 4), // dropped heap
            (addr1, id1, b1, 6),
            (addr1, id2, keep1, 3),                // wrong id for h1
            (0xDEAD_BEEF, 12345, 16, 4),           // unregistered address
            (addr2, id2, c2, 2),
            (addr1, id1, b2, 4),
            (addr2, id1, c2, 2),                   // wrong id for h2
        ], true);
        assert_eq!(host1.free_dynamic(), free1_init - 3, "only valid h1 ranges freed; keep1 stays taken");
        assert_eq!(host2.free_dynamic(), free2_init, "all valid h2 ranges freed");

        // Release remaining slot via single-range helper and verify cleanup.
        release_dynamic(addr1, id1, keep1, 3, true);
        assert_eq!(host1.free_dynamic(), free1_init);

        release(h2);
        release(h1);
    }
}
