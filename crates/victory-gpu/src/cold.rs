//! Cold blocks of write-watched title memory, read-only and left out of the
//! kernel's askings (`VICTORY_COLD_BLOCKS=1`; off by default, flipped while
//! the title runs with `VICTORY_AB`). `docs/emulator-buffer-cache-notes.md`
//! section 8 names it as the next step: the city's submitting thread asks
//! the kernel about ~1.5 GB of write-watched memory a frame in ~340 askings
//! (4.5-5 ms), and what an asking costs is mostly the pages it walks,
//! written or not (`write_watch_asking_benchmark`), so the cost follows what
//! is watched, not what the title writes.
//!
//! What it does: a 64 KiB block the askings found clean [`after`] times in a
//! row is made read-only by the asking that would have found it clean once
//! more, *before* that asking's kernel call. If the call finds nothing
//! written in it, the block is cold: read-only, with no write the kernel
//! holds back and none the journal lacks (every earlier asking of it held
//! the range until its answer was noted, as this one holds it). From then on
//! askings leave it out: a run of cold blocks at an end of an asked range is
//! cut off, one inside it of [`MIN_SKIP`] blocks or more is cut out, and a
//! range that is all cold costs no kernel call at all. The first write to a
//! cold block faults into the guards' handler (`super::install`), which
//! takes the block's state back before it gives write access back
//! ([`fault`]); the write then lands and the kernel's write watch keeps it
//! for the next asking, which walks the block again because it is cold no
//! more.
//!
//! Why no write is missed. A block's state is one atomic byte: open,
//! cooling, cold, opening. Only an asking that holds the block's range
//! (`super::ASKING`) makes it cooling and then cold; whatever opens it (a
//! fault, a kernel write told ahead, a change of the memory) makes it
//! opening *before* the protection changes, so a write can only land in a
//! block that is not cold. An asking, or a check by the states ([`all`]),
//! that still saw the block cold looked before that write landed: the write
//! is to it what a write just after an asking always was, found by the next
//! one. A write that lands between the protection and the kernel call of the
//! asking that cools a block is found by that call (the block is then opened
//! again) or keeps the block from becoming cold.
//!
//! What must hold besides, and what is done for it:
//!
//! - The kernel does not fault into the handler: a file read into a cold
//!   block would fail. Every path by which the runtime has the kernel write
//!   title memory tells it first (`super::kernel_writing`, `super::writing`:
//!   `ReadFile`, `fread`, DirectStorage, our own copies back), and those
//!   open the cold blocks there ([`open_range`]); while a kernel write is
//!   under way no block of its range is cooled ([`kernel_begin`]).
//! - Memory that is freed, decommitted, committed anew or mapped over is
//!   forgotten first ([`forget`], from `super::title_memory_freed` and its
//!   siblings): a state left behind would be taken for true of the next
//!   memory at the address, which is writable with nobody told.
//! - A block is cooled only if every 4 KiB page of it is private, in memory
//!   and plainly read-write ([`plain`]): what the title protects itself, and
//!   memory that is not there, is left alone.
//! - Nothing is cooled while the card reads title memory in place
//!   (`crate::inplace::holds_any`).
//! - As a check on all of the above, one asking in [`AUDIT_EVERY`] also asks
//!   the kernel about the cold runs it would have left out. A write found in
//!   a block that is still cold, or a cold block the kernel no longer
//!   watches, is a write that could have been missed: it is told as written
//!   there and then, logged, and the switch turns itself off for the rest of
//!   the run ([`BROKEN`]).
//!
//! `VICTORY_COLD_CENSUS=1` (any build) only counts: how long blocks stay
//! clean, as the share of walked blocks that had been clean for 2, 4, 8, ..
//! askings, and how many writes ended such a run (each would be a fault),
//! logged every five seconds. With the switch on the line says what was
//! left out instead.

use std::sync::Mutex;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU16, AtomicU64, AtomicUsize};

use super::{BLOCK, KERNEL_PAGE};

/// Writable, as the title has it; nothing of ours.
const OPEN: u8 = 0;
/// Read-only by the asking that holds its range, which has not heard the
/// kernel's answer yet.
const COOLING: u8 = 1;
/// Read-only, and nothing written that the journal lacks.
const COLD: u8 = 2;
/// Being given write access back.
const OPENING: u8 = 3;

/// A run of cold blocks inside an asked range is cut out of the asking if it
/// is this long (1 MiB): walking less costs more than the kernel call saved
/// (`write_watch_asking_benchmark`: ranges 1 MiB apart or more are cheaper
/// asked one by one).
const MIN_SKIP: usize = 16;

/// One asking in this many (a prime, so that it comes to every range in
/// turn) also asks about what it would have left out.
const AUDIT_EVERY: u64 = 251;

/// The most blocks one asking makes read-only: each costs a question about
/// its sixteen pages and a share of a change of protection, ~4 microseconds
/// (`cold_blocks_benchmark`: with 64 an asking, the frame in which 1.5 GiB
/// became cold all at once took 100 ms of asking; with 8 the cooling of
/// that much is spread over some ten frames).
const COOL_MOST: usize = 8;

/// The times a block's wait is doubled after a write found it cold.
const STRIKES_MOST: u8 = 6;
/// A block that is never cooled: not plainly read-write memory of the title's.
const NEVER: u8 = u8::MAX;

/// Blocks to a piece of the table: 4 GiB.
const PIECE_BLOCKS: usize = 1 << 16;
/// 128 TiB, what a process has.
const PIECES: usize = 1 << 15;

/// What is kept of each block of 4 GiB.
struct Piece {
    state: [AtomicU8; PIECE_BLOCKS],
    /// The askings in a row that found the block clean.
    streak: [AtomicU16; PIECE_BLOCKS],
    /// How often a write found it cold ([`need`]); [`NEVER`].
    strikes: [AtomicU8; PIECE_BLOCKS],
    /// The askings in a row that found the block written (the census's).
    hot: [AtomicU16; PIECE_BLOCKS],
}

static TABLE: [AtomicPtr<Piece>; PIECES] = [const { AtomicPtr::new(std::ptr::null_mut()) }; PIECES];

/// The piece `block` is in, if anything was ever kept of its 4 GiB.
fn piece(block: usize) -> Option<&'static Piece> {
    let piece = TABLE.get(block / PIECE_BLOCKS)?.load(Acquire);
    // SAFETY: null, or a piece made by `piece_made`, which is never freed.
    unsafe { piece.as_ref() }
}

/// The same, made if it was not there. `None` above the address space.
fn piece_made(block: usize) -> Option<&'static Piece> {
    let place = TABLE.get(block / PIECE_BLOCKS)?;
    if place.load(Acquire).is_null() {
        let layout = std::alloc::Layout::new::<Piece>();
        // SAFETY: a layout of non-zero size; all zeros is every atomic at 0.
        let made = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<Piece>();
        if made.is_null() {
            return None;
        }
        if place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire).is_err() {
            // SAFETY: made just now with this layout, and another thread's is there.
            unsafe { std::alloc::dealloc(made.cast(), layout) };
        }
    }
    piece(block)
}

/// Blocks `[first, last)` by piece: the piece (if there) and the blocks of
/// it, as `(from, to)`.
fn spans(first: usize, last: usize) -> impl Iterator<Item = (Option<&'static Piece>, usize, usize)> {
    let last = last.min(PIECES * PIECE_BLOCKS);
    let mut at = first;
    std::iter::from_fn(move || {
        if at >= last {
            return None;
        }
        let to = ((at / PIECE_BLOCKS + 1) * PIECE_BLOCKS).min(last);
        let span = (piece(at), at, to);
        at = to;
        Some(span)
    })
}

/// Whether any block was ever cooled: until then the handler, the kernel's
/// writes and the changes of memory have nothing to look at.
static EVER: AtomicBool = AtomicBool::new(false);

/// A write was found that the cold blocks could have hidden: no block is
/// left out or cooled any more.
static BROKEN: AtomicBool = AtomicBool::new(false);

/// The ranges (blocks) the kernel writes now ([`kernel_begin`]); its lock
/// is held by whatever cools blocks or opens them by hand, not by faults.
static KERNEL: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn kernel() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
    KERNEL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the last line ([`report`]): askings, kernel calls made, kernel
/// calls a cold range saved, blocks walked, blocks left out, blocks cooled,
/// blocks a fault opened, blocks opened by hand, blocks not cooled because
/// they are not plain memory.
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// Since the start: writes found in blocks that were cold, and cold blocks
/// the kernel no longer watched ([`audit`]).
static FOUND_WRONG: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The blocks cold now.
static COLD_NOW: AtomicUsize = AtomicUsize::new(0);

/// The census's thresholds: askings a block had been clean for.
const STEPS: [u16; 7] = [2, 4, 8, 16, 32, 64, 128];
/// Since the last line: of the blocks walked, those clean for at least each
/// of [`STEPS`] askings before; and the writes that ended such a run.
static CLEAN_FOR: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static ENDED_AT: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Since the last line: the pages of 4 KiB found written, and of them those
/// in blocks that at least each of [`STEPS`] askings before had found
/// written too, one after the other; and those blocks, each asking.
static FOUND: AtomicU64 = AtomicU64::new(0);
/// Since the last line: the runs those pages lay in (pages that follow each
/// other count once: what forgetting them costs follows the runs).
static FOUND_RUNS: AtomicU64 = AtomicU64::new(0);
static HOT_PAGES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static HOT_BLOCKS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Since the start: blocks a fault opened.
static FAULTS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// [`on`] and [`after`], for this thread's calls.
    pub(super) static ON_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(super) static AFTER_IN_TEST: std::cell::Cell<Option<u16>> = const { std::cell::Cell::new(None) };
}

/// Whether cold blocks are left out of the askings (`VICTORY_COLD_BLOCKS=1`).
pub(super) fn on() -> bool {
    if BROKEN.load(Relaxed) {
        return false;
    }
    #[cfg(test)]
    if let Some(on) = ON_IN_TEST.get() {
        return on;
    }
    // (On only when `1`; with `VICTORY_AB` naming it, as that says now. The
    // macro keeps the switch's number: this is asked at every check that
    // nothing else answers.)
    crate::asked_for!("VICTORY_COLD_BLOCKS")
}

/// Whether the switch can come on in this run: it is set, or `VICTORY_AB`
/// names it. (For the runtime, which binds the title's `VirtualProtect` to
/// its own only where something of ours depends on it.)
pub fn cold_blocks_may_run() -> bool {
    std::env::var_os("VICTORY_COLD_BLOCKS").is_some_and(|v| v == "1")
        || std::env::var("VICTORY_AB").is_ok_and(|v| v.split(',').any(|s| s.trim() == "VICTORY_COLD_BLOCKS"))
}

/// `VICTORY_COLD_CENSUS=1`: the askings count how long blocks stay clean.
fn census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COLD_CENSUS").is_some_and(|v| v == "1"))
}

/// Whether the askings go through [`asked`].
pub(super) fn tracks() -> bool {
    on() || census()
}

/// The askings in a row that must have found a block clean before it is
/// cooled (`VICTORY_COLD_AFTER`, 32 unless given: a submission asks once,
/// the city has ~17 submissions a frame, so a block written once a frame or
/// every other frame is never cooled).
fn after() -> u16 {
    #[cfg(test)]
    if let Some(after) = AFTER_IN_TEST.get() {
        return after;
    }
    static AFTER: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *AFTER.get_or_init(|| {
        std::env::var("VICTORY_COLD_AFTER").ok().and_then(|v| v.trim().parse::<u16>().ok()).map_or(32, |n| n.max(2))
    })
}

/// The clean askings a block with `strikes` needs: doubled for each write
/// that found it cold, so a block written every so often faults a few times
/// in a run and then stays open.
fn need(after: u16, strikes: u8) -> u32 {
    if strikes == NEVER { u32::MAX } else { u32::from(after) << strikes.min(STRIKES_MOST) }
}

/// Write access back to `block`, as [`super::unguard`] gives it.
fn make_writable(block: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let mut old = 0;
    // SAFETY: a block we made read-only; only its protection changes.
    unsafe {
        if VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0
            && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
        {
            // Not what we left there: other memory's, which keeps its protection.
            VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
        }
    }
}

/// Opens `block` if it is cooling or cold: its state first, then its
/// protection. Whether there was anything to open (by this thread or by one
/// it waited for). `strike`: a write found it cold.
fn open_block(p: &Piece, block: usize, strike: bool) -> bool {
    let i = block % PIECE_BLOCKS;
    loop {
        match p.state[i].load(SeqCst) {
            OPEN => return false,
            OPENING => {
                // Another thread is at it: writable once its state says so.
                let mut spins = 0u32;
                while p.state[i].load(SeqCst) == OPENING {
                    spins += 1;
                    if spins < 256 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
                return true;
            }
            was => {
                if p.state[i].compare_exchange(was, OPENING, SeqCst, SeqCst).is_err() {
                    continue;
                }
                if was == COLD {
                    COLD_NOW.fetch_sub(1, Relaxed);
                    if strike {
                        // (A lost count would only cool it once more.)
                        let strikes = p.strikes[i].load(Relaxed);
                        if strikes < STRIKES_MOST {
                            p.strikes[i].store(strikes + 1, Relaxed);
                        }
                    }
                }
                p.streak[i].store(0, Relaxed);
                make_writable(block);
                p.state[i].store(OPEN, SeqCst);
                return true;
            }
        }
    }
}

/// A write to `block` faulted: whether it was cold (or cooling), and is
/// writable now. Called by the guards' handler for a block that is not
/// theirs; takes no lock.
pub(super) fn fault(block: usize) -> bool {
    if !EVER.load(Relaxed) {
        return false;
    }
    let Some(p) = piece(block) else {
        return false;
    };
    let opened = open_block(p, block, true);
    if opened {
        COUNTS[6].fetch_add(1, Relaxed);
        FAULTS.fetch_add(1, Relaxed);
    }
    opened
}

/// Whether a block of `[first, last)` is not open.
fn any_kept(first: usize, last: usize) -> bool {
    spans(first, last).any(|(p, from, to)| {
        p.is_some_and(|p| p.state[from % PIECE_BLOCKS..=(to - 1) % PIECE_BLOCKS].iter().any(|s| s.load(SeqCst) != OPEN))
    })
}

/// [`open_range`] with [`KERNEL`]'s lock held.
fn open_held(first: usize, last: usize) {
    for (p, from, to) in spans(first, last) {
        let Some(p) = p else {
            continue;
        };
        for block in from..to {
            if p.state[block % PIECE_BLOCKS].load(SeqCst) != OPEN && open_block(p, block, false) {
                COUNTS[7].fetch_add(1, Relaxed);
            }
        }
    }
}

/// Blocks `[first, last)` are about to be written past the handler (by the
/// kernel), or to change: the cold ones are opened.
pub(super) fn open_range(first: usize, last: usize) {
    if !EVER.load(SeqCst) || first >= last || !any_kept(first, last) {
        return;
    }
    let _held = kernel();
    open_held(first, last);
}

/// The kernel writes blocks `[first, last)` until [`kernel_end`]: opened,
/// and not cooled meanwhile.
pub(super) fn kernel_begin(first: usize, last: usize) {
    if first >= last {
        return;
    }
    let mut held = kernel();
    held.push((first, last));
    if EVER.load(SeqCst) {
        open_held(first, last);
    }
}

pub(super) fn kernel_end(first: usize, last: usize) {
    if first >= last {
        return;
    }
    let mut held = kernel();
    if let Some(i) = held.iter().position(|&r| r == (first, last)) {
        held.swap_remove(i);
    }
}

/// Blocks `[first, last)` are other memory from now on (freed, decommitted,
/// committed anew, mapped over): opened, and nothing kept of them.
pub(super) fn forget(first: usize, last: usize) {
    if first >= last || !(EVER.load(SeqCst) || tracks()) {
        return;
    }
    let _held = kernel();
    for (p, from, to) in spans(first, last) {
        let Some(p) = p else {
            continue;
        };
        for block in from..to {
            let i = block % PIECE_BLOCKS;
            if p.state[i].load(SeqCst) != OPEN && open_block(p, block, false) {
                COUNTS[7].fetch_add(1, Relaxed);
            }
            p.streak[i].store(0, Relaxed);
            p.strikes[i].store(0, Relaxed);
        }
    }
}

/// Whether any block was ever cooled (for callers that would have to ask
/// Windows for a range before [`forget`]).
pub(super) fn ever() -> bool {
    EVER.load(SeqCst)
}

/// Whether every block of `[first, last)` is cold: nothing was written
/// there that the journal lacks, and nothing can be until a fault or a
/// kernel write opens a block, which takes its state first.
pub(super) fn all(first: usize, last: usize) -> bool {
    first < last
        && EVER.load(Relaxed)
        && on()
        && spans(first, last).all(|(p, from, to)| {
            p.is_some_and(|p| p.state[from % PIECE_BLOCKS..=(to - 1) % PIECE_BLOCKS].iter().all(|s| s.load(SeqCst) == COLD))
        })
}

thread_local! {
    /// This thread's next asking looks at what it would leave out ([`audit_due`]).
    static AUDIT_NOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The answers given for ranges that are all cold, with no asking ([`all`]).
static ANSWERED: AtomicU64 = AtomicU64::new(0);

/// For a caller about to answer for a range from [`all`] alone: whether
/// this time the kernel is asked after all, with the range held, so that
/// what is never asked about is audited as well (one answer in
/// [`AUDIT_EVERY`]).
pub(super) fn audit_due() -> bool {
    let due = ANSWERED.fetch_add(1, Relaxed) % AUDIT_EVERY == AUDIT_EVERY - 1;
    if due {
        AUDIT_NOW.set(true);
    }
    due
}

/// Which of `blocks` are plain memory of the title's: every 4 KiB page
/// private, in memory and read-write, by one question about all their pages
/// (`QueryWorkingSetEx`, which walks nothing: `super::page_ask`). A block
/// with a page that is away, never touched, shared or protected otherwise is
/// not cooled: its protection is not ours to set and give back.
fn plain(blocks: &[usize]) -> Vec<bool> {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const PARTS: usize = BLOCK / KERNEL_PAGE;
    thread_local! {
        static ROOM: std::cell::RefCell<Vec<PSAPI_WORKING_SET_EX_INFORMATION>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    ROOM.with(|room| {
        let mut room = room.borrow_mut();
        room.clear();
        for &block in blocks {
            for part in 0..PARTS {
                // SAFETY: plain data, the address asked about in it.
                let mut info: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
                info.VirtualAddress = (block * BLOCK + part * KERNEL_PAGE) as *mut _;
                room.push(info);
            }
        }
        let bytes = (room.len() * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
        // SAFETY: our own process; `room` holds that many records.
        let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), room.as_mut_ptr().cast(), bytes) } != 0;
        room.chunks(PARTS)
            .map(|pages| {
                ok && pages.iter().all(|page| {
                    // SAFETY: every form of the answer is these bits.
                    let flags = unsafe { page.VirtualAttributes.Flags };
                    // Bit 0: in memory; bits 4 to 14 its protection; bit 15: it can be shared.
                    flags & 1 != 0 && (flags >> 4) & 0x7ff == PAGE_READWRITE as usize && flags >> 15 & 1 == 0
                })
            })
            .collect()
    })
}

/// Makes the blocks of `runs` (each `(from, to)`, open ones the askings
/// found clean long enough) read-only and cooling; those it did, as runs.
/// The caller holds their range and asks the kernel about them next.
fn cool(runs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let blocks: Vec<usize> = runs.iter().flat_map(|&(from, to)| from..to).collect();
    if blocks.is_empty() || crate::inplace::holds_any() {
        return Vec::new();
    }
    // (Not under any lock: it registers the handler with Windows.)
    super::install();
    let plain = plain(&blocks);
    let mut done: Vec<(usize, usize)> = Vec::new();
    let held = kernel();
    EVER.store(true, SeqCst);
    let mut i = 0;
    while i < blocks.len() {
        let block = blocks[i];
        let Some(p) = piece_made(block) else {
            i += 1;
            continue;
        };
        let slot = block % PIECE_BLOCKS;
        if !plain[i] {
            // Looked at again after as long a wait as a write would cost it.
            let strikes = p.strikes[slot].load(Relaxed);
            if strikes < STRIKES_MOST {
                p.strikes[slot].store(strikes + 1, Relaxed);
            }
            p.streak[slot].store(0, Relaxed);
            COUNTS[8].fetch_add(1, Relaxed);
            i += 1;
            continue;
        }
        // The run of plain blocks that follow each other, in one piece of
        // the table, none of it being written by the kernel.
        let mut k = i;
        while k < blocks.len()
            && blocks[k] == block + (k - i)
            && blocks[k] / PIECE_BLOCKS == block / PIECE_BLOCKS
            && plain[k]
            && !held.iter().any(|&(a, b)| (a..b).contains(&blocks[k]))
            && p.state[blocks[k] % PIECE_BLOCKS].compare_exchange(OPEN, COOLING, SeqCst, SeqCst).is_ok()
        {
            k += 1;
        }
        if k == i {
            i += 1;
            continue;
        }
        let (from, to) = (block, block + (k - i));
        let mut old = 0;
        // SAFETY: private, committed, read-write memory of the title's; only
        // its protection changes, and the handler gives it back.
        let ok = unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READONLY, &mut old) } != 0;
        if ok && old == PAGE_READWRITE {
            match done.last_mut() {
                Some(last) if last.1 == from => last.1 = to,
                _ => done.push((from, to)),
            }
        } else {
            // Not as asked a moment ago, or not one allocation: as it was,
            // and left alone from now on.
            if ok {
                // (`old` is the first page's: the rest was read-write a moment ago.)
                let mut was = 0;
                // SAFETY: as above; the protections found there.
                unsafe {
                    VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READWRITE, &mut was);
                    VirtualProtect((from * BLOCK) as *const _, KERNEL_PAGE, old, &mut was);
                }
            }
            for b in from..to {
                let s = b % PIECE_BLOCKS;
                p.strikes[s].store(NEVER, Relaxed);
                p.streak[s].store(0, Relaxed);
                if p.state[s].compare_exchange(COOLING, OPENING, SeqCst, SeqCst).is_ok() {
                    if !ok {
                        // (A change that failed may have been made in part.)
                        make_writable(b);
                    }
                    p.state[s].store(OPEN, SeqCst);
                }
            }
            COUNTS[8].fetch_add((to - from) as u64, Relaxed);
        }
        i = k;
    }
    drop(held);
    done
}

/// What the kernel says of the cold blocks `[from, to)` an asking would
/// have left out: nothing, if all is as it must be. A page written in a
/// block that is still cold after the answer, or a block the kernel does
/// not watch, is told as written and opened; `wrong` counts them.
fn audit(from: usize, to: usize, out: &mut Vec<(usize, u16)>, wrong: &mut [u64; 2]) {
    match super::kernel_written_inner(from, to) {
        Some(pages) => {
            for &(page, _) in &pages {
                if piece(page).is_some_and(|p| p.state[page % PIECE_BLOCKS].load(SeqCst) == COLD) {
                    wrong[0] += 1;
                    open_range(page, page + 1);
                }
            }
            out.extend(pages);
        }
        None if to - from > 1 => {
            // Across two reservations, perhaps: each half for itself.
            let mid = from + (to - from) / 2;
            audit(from, mid, out, wrong);
            audit(mid, to, out, wrong);
        }
        None => {
            if piece(from).is_some_and(|p| p.state[from % PIECE_BLOCKS].load(SeqCst) == COLD) {
                wrong[1] += 1;
                open_range(from, to);
                out.push((from, super::WHOLE));
            }
        }
    }
}

/// The pages of `[first, last)` the kernel says were written since it was
/// last asked, as `super::kernel_written_inner` gives them, with the cold
/// blocks left out ([`on`]) and the blocks' clean askings counted. The
/// caller holds the range (`super::Asking`).
pub(super) fn asked(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    let on = on();
    let n = COUNTS[0].fetch_add(1, Relaxed);
    report(n);
    let ever = EVER.load(SeqCst);
    if !on {
        // Counted only (the census, or the switch off for now).
        let written = super::kernel_written_inner(first, last)?;
        COUNTS[1].fetch_add(1, Relaxed);
        count(&[(first, last)], &written, census());
        return Some(written);
    }
    let auditing = ever && (AUDIT_NOW.replace(false) || n % AUDIT_EVERY == AUDIT_EVERY - 1);
    let after = after();
    // What is asked, what is left out, and what would be clean long enough
    // with this asking.
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    let mut left_out: Vec<(usize, usize)> = Vec::new();
    let mut warm: Vec<(usize, usize)> = Vec::new();
    let mut to_cool = 0;
    let mut at = first;
    let mut cold_from: Option<usize> = None;
    let end_cold = |cold_from: &mut Option<usize>, at: &mut usize, end: usize, pieces: &mut Vec<(usize, usize)>, left_out: &mut Vec<(usize, usize)>| {
        if let Some(from) = cold_from.take()
            && (end - from >= MIN_SKIP || from == *at || end == last)
        {
            if from > *at {
                pieces.push((*at, from));
            }
            left_out.push((from, end));
            *at = end;
        }
    };
    for (p, from, to) in spans(first, last) {
        let Some(p) = p else {
            end_cold(&mut cold_from, &mut at, from, &mut pieces, &mut left_out);
            continue;
        };
        for block in from..to {
            let i = block % PIECE_BLOCKS;
            let state = if ever { p.state[i].load(SeqCst) } else { OPEN };
            if state == COLD {
                cold_from.get_or_insert(block);
                continue;
            }
            end_cold(&mut cold_from, &mut at, block, &mut pieces, &mut left_out);
            if state == OPEN
                && to_cool < COOL_MOST
                && u32::from(p.streak[i].load(Relaxed)) + 1 >= need(after, p.strikes[i].load(Relaxed))
            {
                to_cool += 1;
                match warm.last_mut() {
                    Some(run) if run.1 == block => run.1 = block + 1,
                    _ => warm.push((block, block + 1)),
                }
            }
        }
    }
    end_cold(&mut cold_from, &mut at, last.min(PIECES * PIECE_BLOCKS), &mut pieces, &mut left_out);
    if at < last {
        pieces.push((at, last));
    }
    // Read-only before the kernel is asked: what was written until now, the
    // answer holds; what is written from now on, faults.
    let cooling = if auditing { Vec::new() } else { cool(&warm) };
    let mut written: Vec<(usize, u16)> = Vec::new();
    let mut refused = false;
    for &(a, b) in &pieces {
        match super::kernel_written_inner(a, b) {
            Some(pages) => {
                COUNTS[1].fetch_add(1, Relaxed);
                written.extend(pages);
            }
            None => {
                refused = true;
                break;
            }
        }
    }
    if refused {
        // Not write-watched memory of one reservation: the caller asks by
        // halves, or the guards. What was made read-only for this asking is
        // open again, and what the kernel did answer (and forgot with that)
        // is noted now, by an asking of its own.
        for &(from, to) in &cooling {
            reopen(from, to);
        }
        if !written.is_empty() {
            let mut j = super::journal_mut();
            let now = super::next_asking();
            for (page, parts) in written {
                j.note(page, parts, now);
            }
        }
        return None;
    }
    if pieces.is_empty() {
        COUNTS[2].fetch_add(1, Relaxed);
    }
    COUNTS[4].fetch_add(left_out.iter().map(|&(a, b)| (b - a) as u64).sum(), Relaxed);
    count(&pieces, &written, false);
    // A block that is cold has no write: one opened for a write is cold no
    // more before the write lands. (Cold runs too short to cut out are
    // walked with the rest; the long ones are looked at by the audit.)
    let mut wrong = [0u64; 2];
    if ever {
        for &(page, _) in &written {
            if piece(page).is_some_and(|p| p.state[page % PIECE_BLOCKS].load(SeqCst) == COLD) {
                wrong[0] += 1;
                open_range(page, page + 1);
            }
        }
    }
    // The blocks made read-only for this asking: cold if the kernel found
    // nothing in them (and no fault opened them since), open again if it did.
    for &(from, to) in &cooling {
        for block in from..to {
            let Some(p) = piece(block) else {
                continue;
            };
            let i = block % PIECE_BLOCKS;
            if written.binary_search_by_key(&block, |w| w.0).is_ok() {
                reopen(block, block + 1);
            } else if p.state[i].compare_exchange(COOLING, COLD, SeqCst, SeqCst).is_ok() {
                COLD_NOW.fetch_add(1, Relaxed);
                COUNTS[5].fetch_add(1, Relaxed);
            }
        }
    }
    if auditing {
        let before = written.len();
        for &(from, to) in &left_out {
            audit(from, to, &mut written, &mut wrong);
        }
        if written.len() != before {
            written.sort_unstable_by_key(|w| w.0);
        }
    }
    if wrong != [0, 0] {
        found_wrong(first, last, wrong);
    }
    Some(written)
}

/// A block made read-only for an asking is opened again without a strike.
fn reopen(from: usize, to: usize) {
    for block in from..to {
        if let Some(p) = piece(block) {
            open_block(p, block, false);
        }
    }
}

/// The audit found what must not be: said, and the switch is off from now on.
fn found_wrong(first: usize, last: usize, wrong: [u64; 2]) {
    let writes = FOUND_WRONG[0].fetch_add(wrong[0], Relaxed) + wrong[0];
    let unwatched = FOUND_WRONG[1].fetch_add(wrong[1], Relaxed) + wrong[1];
    // (A test goes on: other tests' memory is cold beside it.)
    if !cfg!(test) && !BROKEN.swap(true, SeqCst) {
        tracing::warn!(
            from = format_args!("{:#x}", first * BLOCK),
            to = format_args!("{:#x}", last * BLOCK),
            writes,
            unwatched,
            "VICTORY_COLD_BLOCKS: a cold block was written without a fault, or is no longer write-watched memory; told as written now, and the switch is off for the rest of the run"
        );
    }
}

/// Counts the clean askings of the blocks of `pieces`, which the kernel was
/// asked about and found `written` (in page order) in.
fn count(pieces: &[(usize, usize)], written: &[(usize, u16)], census: bool) {
    let mut walked = 0u64;
    let mut clean = [0u64; STEPS.len()];
    let mut ended = [0u64; STEPS.len()];
    let (mut hot_pages, mut hot_blocks) = ([0u64; STEPS.len()], [0u64; STEPS.len()]);
    let mut w = 0;
    for &(a, b) in pieces {
        walked += (b - a) as u64;
        while w < written.len() && written[w].0 < a {
            w += 1;
        }
        let mut block = a;
        while block < b {
            let to = ((block / PIECE_BLOCKS + 1) * PIECE_BLOCKS).min(b);
            let Some(p) = piece_made(block) else {
                break;
            };
            for block in block..to {
                let streak = &p.streak[block % PIECE_BLOCKS];
                let was = streak.load(Relaxed);
                let hit = w < written.len() && written[w].0 == block;
                if hit {
                    if census {
                        // How long it has been written at every asking.
                        let hot = &p.hot[block % PIECE_BLOCKS];
                        let before = hot.load(Relaxed);
                        hot.store(before.saturating_add(1), Relaxed);
                        for (k, &step) in STEPS.iter().enumerate() {
                            if before >= step {
                                hot_pages[k] += u64::from(written[w].1.count_ones());
                                hot_blocks[k] += 1;
                            }
                        }
                    }
                    w += 1;
                    if was != 0 {
                        streak.store(0, Relaxed);
                    }
                } else {
                    streak.store(was.saturating_add(1), Relaxed);
                    if census && was == 0 {
                        p.hot[block % PIECE_BLOCKS].store(0, Relaxed);
                    }
                }
                if census && was >= STEPS[0] {
                    let to = if hit { &mut ended } else { &mut clean };
                    for (k, &step) in STEPS.iter().enumerate() {
                        if was >= step {
                            to[k] += 1;
                        }
                    }
                }
            }
            block = to;
        }
    }
    COUNTS[3].fetch_add(walked, Relaxed);
    if census {
        FOUND.fetch_add(written.iter().map(|w| u64::from(w.1.count_ones())).sum(), Relaxed);
        // A run begins at each written page whose page before is not written.
        let mut runs = 0u64;
        let mut before: Option<(usize, u16)> = None;
        for &(page, parts) in written {
            let joined = before.is_some_and(|(p, m)| p + 1 == page && m >> 15 != 0) && parts & 1 != 0;
            runs += u64::from((parts & !(parts << 1)).count_ones()) - u64::from(joined);
            before = Some((page, parts));
        }
        FOUND_RUNS.fetch_add(runs, Relaxed);
        for k in 0..STEPS.len() {
            if clean[k] != 0 {
                CLEAN_FOR[k].fetch_add(clean[k], Relaxed);
            }
            if ended[k] != 0 {
                ENDED_AT[k].fetch_add(ended[k], Relaxed);
            }
            if hot_blocks[k] != 0 {
                HOT_PAGES[k].fetch_add(hot_pages[k], Relaxed);
                HOT_BLOCKS[k].fetch_add(hot_blocks[k], Relaxed);
            }
        }
    }
}

/// Every five seconds, looked at every 256 askings: the line.
fn report(asking: u64) {
    if asking % 256 != 255 {
        return;
    }
    static BEGAN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = BEGAN.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let last = LAST.load(Relaxed);
    if now < last + 5000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let seconds = (now - last) as f64 / 1e3;
    let take = |c: &AtomicU64| c.swap(0, Relaxed);
    let counts: Vec<u64> = COUNTS.iter().map(take).collect();
    let (clean, ended): (Vec<u64>, Vec<u64>) = (CLEAN_FOR.iter().map(take).collect(), ENDED_AT.iter().map(take).collect());
    let walked = counts[3].max(1) as f64;
    if census() && !on() {
        let share = |all: &[u64]| {
            STEPS.iter().zip(all).map(|(step, &n)| format!(">={step}: {:.1}%", n as f64 * 100.0 / walked)).collect::<Vec<_>>().join(", ")
        };
        let ends = STEPS.iter().zip(&ended).map(|(step, &n)| format!(">={step}: {:.0}", n as f64 / seconds)).collect::<Vec<_>>().join(", ");
        let found = take(&FOUND);
        let runs = take(&FOUND_RUNS);
        let (hot_pages, hot_blocks): (Vec<u64>, Vec<u64>) = (HOT_PAGES.iter().map(take).collect(), HOT_BLOCKS.iter().map(take).collect());
        let hot = STEPS
            .iter()
            .zip(hot_pages.iter().zip(&hot_blocks))
            .map(|(step, (&pages, &blocks))| format!(">={step}: {:.1}% ({:.1} pages a block)", pages as f64 * 100.0 / found.max(1) as f64, pages as f64 / blocks.max(1) as f64))
            .collect::<Vec<_>>()
            .join(", ");
        tracing::info!(
            "cold census: {:.0} askings a second walked {:.0} blocks of 64 KiB a second ({:.0} MiB); of those, clean for this many askings before: {}; writes a second that ended such a run (each a fault with the switch on): {}; {:.0} pages of 4 KiB found written a second in {:.0} runs, of them in blocks found written at each of this many askings before: {}",
            counts[0] as f64 / seconds,
            counts[3] as f64 / seconds,
            counts[3] as f64 / seconds / 16.0,
            share(&clean),
            ends,
            found as f64 / seconds,
            runs as f64 / seconds,
            hot,
        );
    } else {
        tracing::info!(
            "cold blocks: {} cold now ({} MiB); a second: {:.0} askings, {:.0} kernel calls, {:.0} askings with no call, {:.0} blocks walked, {:.0} left out ({:.1}%), {:.0} cooled, {:.0} opened by a fault, {:.0} opened for a kernel write or a change, {:.0} not plain memory; found wrong since the start: {} writes, {} unwatched",
            COLD_NOW.load(Relaxed),
            COLD_NOW.load(Relaxed) / 16,
            counts[0] as f64 / seconds,
            counts[1] as f64 / seconds,
            counts[2] as f64 / seconds,
            counts[3] as f64 / seconds,
            counts[4] as f64 / seconds,
            counts[4] as f64 * 100.0 / (counts[3] + counts[4]).max(1) as f64,
            counts[5] as f64 / seconds,
            counts[6] as f64 / seconds,
            counts[7] as f64 / seconds,
            counts[8] as f64 / seconds,
            FOUND_WRONG[0].load(Relaxed),
            FOUND_WRONG[1].load(Relaxed),
        );
    }
}

/// For tests: the state of `block`, the blocks cold now, and what the
/// audits found wrong.
#[cfg(test)]
pub(super) fn state_of(block: usize) -> u8 {
    piece(block).map_or(OPEN, |p| p.state[block % PIECE_BLOCKS].load(SeqCst))
}

#[cfg(test)]
pub(super) fn is_cold(block: usize) -> bool {
    state_of(block) == COLD
}

#[cfg(test)]
pub(super) fn wrong_so_far() -> [u64; 2] {
    [FOUND_WRONG[0].load(Relaxed), FOUND_WRONG[1].load(Relaxed)]
}

#[cfg(test)]
mod tests {
    use super::super::{KERNEL_PAGE, PAGE, kernel_writing, title_memory_allocated, title_memory_freed, writes};
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect, VirtualQuery,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// Write-watched memory of `blocks` blocks, every page touched (a page
    /// never touched is not cooled); forgotten and freed when dropped.
    struct Watched(usize, usize);

    impl Watched {
        fn new(blocks: usize) -> Watched {
            // SAFETY: a fresh allocation of our own.
            let at = unsafe { VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
            assert!(at != 0 && at.is_multiple_of(BLOCK));
            // What another test left of memory that was here.
            forget(at / BLOCK, at / BLOCK + blocks);
            for page in (at..at + blocks * BLOCK).step_by(KERNEL_PAGE) {
                // SAFETY: committed memory of ours.
                unsafe { (page as *mut u8).write_volatile(0) };
            }
            Watched(at, blocks)
        }
        fn first(&self) -> usize {
            self.0 / BLOCK
        }
        fn end(&self) -> usize {
            self.0 + self.1 * BLOCK
        }
        fn put(&self, offset: usize, byte: u8) {
            // SAFETY: committed memory of ours; a cold block faults into the handler.
            unsafe { ((self.0 + offset) as *mut u8).write_volatile(byte) };
        }
        fn bytes(&self) -> &[u8] {
            // SAFETY: committed, readable memory of ours.
            unsafe { std::slice::from_raw_parts(self.0 as *const u8, self.1 * BLOCK) }
        }
        fn cold(&self) -> usize {
            (self.first()..self.first() + self.1).filter(|&b| is_cold(b)).count()
        }
    }

    impl Drop for Watched {
        fn drop(&mut self) {
            title_memory_freed(self.0, self.1 * BLOCK);
            // SAFETY: the allocation made in `new`.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }

    fn protection(at: usize) -> u32 {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        assert_ne!(unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) }, 0);
        info.Protect
    }

    fn switch(on: bool, after: u16) {
        ON_IN_TEST.set(Some(on));
        AFTER_IN_TEST.set(Some(after));
    }

    /// A copy of title memory kept as the host's copies are: the pages the
    /// journal says were written after the copy took them are taken again.
    struct Copy {
        bytes: Vec<u8>,
        taken: Vec<u64>,
    }

    impl Copy {
        fn new(m: &Watched) -> Copy {
            Copy { bytes: vec![0; m.1 * BLOCK], taken: vec![0; m.1] }
        }
        /// Refreshes pages `[from, to)` of the memory; the pages it took.
        fn refresh(&mut self, m: &Watched, from: usize, to: usize) -> Vec<usize> {
            let (now, written) = writes(m.0 + from * PAGE, m.0 + to * PAGE, false).expect("write-watched");
            let mut took = Vec::new();
            for (page, at) in written {
                let k = page - m.first();
                if at > self.taken[k] {
                    self.bytes[k * PAGE..(k + 1) * PAGE].copy_from_slice(&m.bytes()[k * PAGE..(k + 1) * PAGE]);
                    took.push(k);
                }
            }
            for k in from..to {
                self.taken[k] = now;
            }
            took
        }
    }

    /// Blocks the askings find clean become cold and read-only; an asking
    /// of cold memory answers from the journal; a write opens its block,
    /// lands, and is told by the next asking, with the other blocks cold
    /// still.
    #[test]
    fn a_cold_block_is_opened_by_a_write_and_told() {
        let _one = super::super::one_view_test();
        switch(true, 2);
        let m = Watched::new(40);
        let (first, last) = (m.first(), m.first() + 40);
        // (A few blocks an asking: `COOL_MOST`.)
        let (mut before, _) = writes(m.0, m.end(), false).expect("write-watched");
        for _ in 0..40 {
            before = writes(m.0, m.end(), false).expect("write-watched").0;
        }
        assert_eq!(m.cold(), 40);
        assert!(all(first, last));
        assert_eq!(protection(m.0), PAGE_READONLY);
        assert_eq!(protection(m.0 + 39 * BLOCK + 15 * KERNEL_PAGE), PAGE_READONLY);
        // Answered with no kernel call while it is cold.
        // (But for one answer in `AUDIT_EVERY`, which other tests count too.)
        let asked_here = super::super::KERNEL_ASKED_HERE.get();
        let (mut now, mut written) = writes(m.0, m.end(), false).expect("write-watched");
        if super::super::KERNEL_ASKED_HERE.get() != asked_here {
            let asked_here = super::super::KERNEL_ASKED_HERE.get();
            (now, written) = writes(m.0, m.end(), false).expect("write-watched");
            assert_eq!(super::super::KERNEL_ASKED_HERE.get(), asked_here);
        }
        assert!(written.iter().all(|w| w.1 <= before) && now > before);
        // A write: the block is open before it lands.
        m.put(7 * BLOCK + 5000, 9);
        assert_eq!(m.bytes()[7 * BLOCK + 5000], 9);
        assert_eq!(state_of(first + 7), OPEN);
        assert_eq!(protection(m.0 + 7 * BLOCK), PAGE_READWRITE);
        assert_eq!(m.cold(), 39);
        assert!(!all(first, last) && all(first, first + 7) && all(first + 8, last));
        let (then, written) = writes(m.0, m.end(), false).expect("write-watched");
        assert_eq!(written.iter().filter(|w| w.1 > now).collect::<Vec<_>>(), [&(first + 7, then)]);
        // Cold again after as many clean askings as a block with a strike needs.
        for _ in 0..6 {
            writes(m.0, m.end(), false).expect("write-watched");
        }
        assert_eq!(m.cold(), 40);
        // With the switch off nothing is left out, and a write is told as ever.
        switch(false, 2);
        assert!(!all(first, last));
        let (now, _) = writes(m.0, m.end(), false).expect("write-watched");
        m.put(3 * BLOCK, 1);
        let (then, written) = writes(m.0, m.end(), false).expect("write-watched");
        assert_eq!(written.iter().filter(|w| w.1 > now).collect::<Vec<_>>(), [&(first + 3, then)]);
        ON_IN_TEST.set(None);
        AFTER_IN_TEST.set(None);
    }

    /// Memory that is freed, decommitted or committed anew is forgotten:
    /// open, writable, and what is written there afterwards is told.
    #[test]
    fn what_was_cold_is_forgotten_when_the_memory_changes() {
        let _one = super::super::one_view_test();
        switch(true, 2);
        let m = Watched::new(8);
        for _ in 0..4 {
            writes(m.0, m.end(), false).expect("write-watched");
        }
        assert_eq!(m.cold(), 8);
        // The title decommits two blocks and commits them again.
        title_memory_freed(m.0 + 2 * BLOCK, 2 * BLOCK);
        assert_eq!(m.cold(), 6);
        assert_eq!(protection(m.0 + 2 * BLOCK), PAGE_READWRITE);
        // SAFETY: our own memory, decommitted and committed again.
        unsafe {
            assert_ne!(VirtualFree((m.0 + 2 * BLOCK) as *mut _, 2 * BLOCK, MEM_DECOMMIT), 0);
            assert!(!VirtualAlloc((m.0 + 2 * BLOCK) as *const _, 2 * BLOCK, MEM_COMMIT, PAGE_READWRITE).is_null());
        }
        title_memory_allocated(m.0 + 2 * BLOCK, 2 * BLOCK);
        let (now, _) = writes(m.0, m.end(), false).expect("write-watched");
        m.put(2 * BLOCK + 17, 4);
        m.put(5 * BLOCK + 17, 5);
        let (then, written) = writes(m.0, m.end(), false).expect("write-watched");
        assert_eq!(written.iter().filter(|w| w.1 > now).collect::<Vec<_>>(), [&(m.first() + 2, then), &(m.first() + 5, then)]);
        // A commit inside it, told ahead: open before the title's call.
        for _ in 0..8 {
            writes(m.0, m.end(), false).expect("write-watched");
        }
        assert!(is_cold(m.first() + 6));
        super::super::title_memory_changing(m.0 + 6 * BLOCK, BLOCK);
        assert_eq!(state_of(m.first() + 6), OPEN);
        assert_eq!(protection(m.0 + 6 * BLOCK), PAGE_READWRITE);
        ON_IN_TEST.set(None);
        AFTER_IN_TEST.set(None);
    }

    /// A block the title protects itself, and one with a page that was
    /// never touched, are left as they are.
    #[test]
    fn memory_that_is_not_plain_is_not_cooled() {
        let _one = super::super::one_view_test();
        switch(true, 2);
        // SAFETY: a fresh allocation of our own; only half of it is touched.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 4 * BLOCK, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        forget(at / BLOCK, at / BLOCK + 4);
        for page in (at..at + 2 * BLOCK).step_by(KERNEL_PAGE) {
            // SAFETY: committed memory of ours.
            unsafe { (page as *mut u8).write_volatile(1) };
        }
        let mut old = 0;
        // SAFETY: one page of ours, read-only as a title might have it.
        assert_ne!(unsafe { VirtualProtect((at + BLOCK + KERNEL_PAGE) as *const _, KERNEL_PAGE, PAGE_READONLY, &mut old) }, 0);
        for _ in 0..12 {
            writes(at, at + 4 * BLOCK, false).expect("write-watched");
        }
        assert!(is_cold(at / BLOCK));
        assert!(!is_cold(at / BLOCK + 1) && !is_cold(at / BLOCK + 2) && !is_cold(at / BLOCK + 3));
        assert_eq!(protection(at + BLOCK), PAGE_READWRITE);
        assert_eq!(protection(at + BLOCK + KERNEL_PAGE), PAGE_READONLY);
        assert_eq!(protection(at + BLOCK + 2 * KERNEL_PAGE), PAGE_READWRITE);
        title_memory_freed(at, 4 * BLOCK);
        // SAFETY: our allocation.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        ON_IN_TEST.set(None);
        AFTER_IN_TEST.set(None);
    }

    /// A kernel read into a cold block fails; told ahead it lands, the
    /// blocks it writes stay open while it is under way however often the
    /// memory is asked about, and the bytes are told afterwards.
    #[test]
    fn the_kernel_writes_what_was_cold_once_it_is_told() {
        let _one = super::super::one_view_test();
        use std::io::{Read, Seek, Write};
        switch(true, 2);
        let m = Watched::new(6);
        let mut copy = Copy::new(&m);
        for _ in 0..4 {
            copy.refresh(&m, 0, 6);
        }
        assert_eq!(m.cold(), 6);
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our memory, across two blocks; nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((m.0 + 2 * BLOCK - 6) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(!read(&mut file), "the kernel does not fault into our handler");
        let writing = kernel_writing(m.0 + 2 * BLOCK - 6, 13);
        assert_eq!(m.cold(), 4);
        for _ in 0..8 {
            copy.refresh(&m, 0, 6);
            assert_eq!((state_of(m.first() + 1), state_of(m.first() + 2)), (OPEN, OPEN));
        }
        assert!(read(&mut file));
        drop(writing);
        assert_eq!(&m.bytes()[2 * BLOCK - 6..2 * BLOCK + 7], b"from the disk");
        assert_eq!(copy.refresh(&m, 0, 6), [1, 2]);
        assert_eq!(copy.bytes, m.bytes());
        // And `writing` (our own kernel writes, and reads to plain addresses).
        for _ in 0..8 {
            copy.refresh(&m, 0, 6);
        }
        assert_eq!(m.cold(), 6);
        super::super::writing(m.0 + 4 * BLOCK, 13);
        assert_eq!(state_of(m.first() + 4), OPEN);
        ON_IN_TEST.set(None);
        AFTER_IN_TEST.set(None);
    }

    /// Byte for byte: a copy refreshed through the askings holds what the
    /// memory holds after every round of writes of every kind (the title's
    /// stores, kernel reads, ranges refreshed in part), with blocks cooled
    /// after two clean askings so that nearly every write meets a cold
    /// block, and with the switch turned off and on on the way as
    /// `VICTORY_AB` does.
    #[test]
    fn a_copy_refreshed_past_cold_blocks_is_the_memory_byte_for_byte() {
        let _one = super::super::one_view_test();
        use std::io::{Read, Seek, SeekFrom, Write};
        const BLOCKS: usize = 96;
        switch(true, 2);
        let m = Watched::new(BLOCKS);
        let mut copy = Copy::new(&m);
        let mut file = tempfile::tempfile().unwrap();
        let disk: Vec<u8> = (0..3 * BLOCK).map(|i| (i * 31 + 7) as u8).collect();
        file.write_all(&disk).unwrap();
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let (mut most_cold, mut faults) = (0, 0u64);
        for round in 0..1500usize {
            if round % 190 == 150 {
                ON_IN_TEST.set(Some(false));
            } else if round % 190 == 0 {
                ON_IN_TEST.set(Some(true));
            }
            // The title's stores: most to a few blocks, some anywhere.
            for _ in 0..next(5) {
                let block = if next(4) != 0 { next(6) * 16 + next(2) } else { next(BLOCKS) };
                let (offset, len) = (block * BLOCK + next(BLOCK - 80), 1 + next(80));
                faults += u64::from(is_cold(m.first() + block));
                for k in 0..len {
                    m.put(offset + k, (round + k) as u8 | 1);
                }
            }
            // A file read, told ahead.
            if next(9) == 0 {
                let (offset, len) = (next(BLOCKS * BLOCK - 3 * BLOCK), 1 + next(3 * BLOCK - 1));
                let from = next(3 * BLOCK - len + 1);
                let writing = kernel_writing(m.0 + offset, len);
                // A refresh of part of it while the read is under way.
                if next(2) == 0 {
                    let a = next(BLOCKS);
                    copy.refresh(&m, a, a + 1 + next(BLOCKS - a));
                }
                file.seek(SeekFrom::Start(from as u64)).unwrap();
                // SAFETY: `len` bytes of our memory; nothing else refers to them.
                let into = unsafe { std::slice::from_raw_parts_mut((m.0 + offset) as *mut u8, len) };
                file.read_exact(into).expect("the kernel's write lands");
                drop(writing);
                assert_eq!(&m.bytes()[offset..offset + len], &disk[from..from + len]);
            }
            // Parts of the memory refreshed, then all of it.
            for _ in 0..next(3) {
                let a = next(BLOCKS);
                copy.refresh(&m, a, a + 1 + next(BLOCKS - a));
            }
            copy.refresh(&m, 0, BLOCKS);
            if copy.bytes != m.bytes() {
                let at = copy.bytes.iter().zip(m.bytes()).position(|(a, b)| a != b).unwrap_or(0);
                panic!("round {round}: the copy differs at block {} offset {:#x}, state {}", at / BLOCK, at % BLOCK, state_of(m.first() + at / BLOCK));
            }
            most_cold = most_cold.max(m.cold());
        }
        assert!(most_cold > BLOCKS / 2, "{most_cold} blocks cold at most");
        assert!(faults > 100, "{faults} writes met a cold block");
        ON_IN_TEST.set(None);
        AFTER_IN_TEST.set(None);
    }

    /// The askings past cold blocks tell the same pages as the kernel's
    /// alone: two memories written alike, one asked with the switch and one
    /// without, name the same pages as new at every asking.
    #[test]
    fn askings_past_cold_blocks_tell_what_the_kernel_tells() {
        let _one = super::super::one_view_test();
        const BLOCKS: usize = 80;
        let (a, b) = (Watched::new(BLOCKS), Watched::new(BLOCKS));
        AFTER_IN_TEST.set(Some(3));
        let mut seed = 77u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        // (Each page's own "since": ranges are asked in part.)
        let (mut since_a, mut since_b) = (vec![0u64; BLOCKS], vec![0u64; BLOCKS]);
        let mut cold_seen = 0;
        for round in 0..1200usize {
            for _ in 0..next(4) {
                let block = if next(3) != 0 { next(5) * 13 } else { next(BLOCKS) };
                let offset = block * BLOCK + next(BLOCK);
                a.put(offset, round as u8 | 1);
                b.put(offset, round as u8 | 1);
            }
            let from = if next(3) == 0 { next(BLOCKS) } else { 0 };
            let to = if from == 0 { BLOCKS } else { from + 1 + next(BLOCKS - from) };
            let new = |m: &Watched, on: bool, since: &mut Vec<u64>| -> Vec<usize> {
                // The pages written after each page's own last asking.
                ON_IN_TEST.set(Some(on));
                let (now, written) = writes(m.0 + from * PAGE, m.0 + to * PAGE, false).expect("write-watched");
                let new = written.iter().map(|w| (w.0 - m.first(), w.1)).filter(|&(k, at)| at > since[k]).map(|w| w.0).collect();
                since[from..to].fill(now);
                new
            };
            let (with, without) = (new(&a, true, &mut since_a), new(&b, false, &mut since_b));
            assert_eq!(with, without, "round {round}, pages {from}..{to}");
            cold_seen += a.cold();
        }
        assert!(cold_seen > 1200 * BLOCKS / 2, "{cold_seen}");
        assert_eq!(b.cold(), 0);
        ON_IN_TEST.set(None);
        AFTER_IN_TEST.set(None);
    }

    /// `no_write_is_lost_between_askers` with cold blocks: threads that
    /// write pages and ask about overlapping ranges at the same time, blocks
    /// cooled after two clean askings and opened by the writes' faults;
    /// whoever wrote a page before asking is told of that write. Half the
    /// threads ask without the switch, as when it is flipped while the title
    /// runs.
    #[test]
    fn no_write_is_lost_between_askers_past_cold_blocks() {
        let _one = super::super::one_view_test();
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        let m = Watched::new(PAGES);
        let at = m.0;
        let cold_seen = AtomicU64::new(0);
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let cold_seen = &cold_seen;
                s.spawn(move || {
                    switch(t % 4 != 3, 2);
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for round in 0..4000 {
                        // (Most writes to a few pages, so that others stay cold.)
                        let page = if next(4) != 0 { next(6) * 8 } else { next(PAGES) };
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        cold_seen.fetch_add(u64::from(is_cold(at / PAGE + page)), Relaxed);
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(round) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(cold_seen.load(Relaxed) > 0, "no write met a cold block");
    }

    /// The audit: a cold block made writable behind our back (what a missed
    /// hook would leave) and written is told as written within
    /// [`AUDIT_EVERY`] askings or answers, and counted.
    #[test]
    fn the_audit_tells_a_write_to_a_block_that_stayed_cold() {
        let _one = super::super::one_view_test();
        switch(true, 2);
        let m = Watched::new(40);
        for _ in 0..40 {
            writes(m.0, m.end(), false).expect("write-watched");
        }
        assert_eq!(m.cold(), 40);
        let (before, _) = writes(m.0, m.end(), false).expect("write-watched");
        let wrong = wrong_so_far()[0];
        let mut old = 0;
        // SAFETY: a block of ours, as a title's unseen `VirtualProtect` would leave it.
        assert_ne!(unsafe { VirtualProtect((m.0 + 20 * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) }, 0);
        m.put(20 * BLOCK + 9, 9);
        assert!(is_cold(m.first() + 20));
        let mut told = None;
        for n in 0..3 * AUDIT_EVERY {
            let (now, written) = writes(m.0, m.end(), false).expect("write-watched");
            if written.iter().any(|&w| w == (m.first() + 20, now)) {
                assert!(now > before);
                told = Some(n);
                break;
            }
        }
        assert!(told.is_some(), "never told");
        assert!(wrong_so_far()[0] > wrong);
        assert_eq!(state_of(m.first() + 20), OPEN);
        ON_IN_TEST.set(None);
        AFTER_IN_TEST.set(None);
    }

    /// What the askings of a city frame cost with and without cold blocks,
    /// modelled on run 128 and the session of 2026-11-30: ~340 askings a
    /// frame in 17 submissions walking ~1.5 GB, ~2,700 pages of 4 KiB found
    /// written a frame. How the title's writes lie is not known off the
    /// title (`VICTORY_COLD_CENSUS=1` says), so three layouts of the hot
    /// blocks are run: gathered at the start of each range, in clumps of
    /// four blocks spread evenly, and single blocks spread evenly; each with
    /// a tenth and with a third of the blocks hot, and with seventeen writes
    /// a frame to blocks that are not (a fault each, where the block is cold). Two shapes of frame:
    /// the same 96 MiB asked in every submission, and 1.5 GiB of which each
    /// submission asks its own seventeenth.
    /// `cargo test --release -p victory-gpu cold_blocks_benchmark -- --ignored --nocapture`
    /// (`VICTORY_BENCH_BUSY=6` adds threads that read the memory.)
    ///
    /// Found (2026-11-30, Ryzen 7 9800X3D, Windows 11, other builds running
    /// beside it, so a line is good to some 0.5 ms): no gain that stands out
    /// of the noise. With six busy threads the askings of a frame took
    /// 2.6-4.1 ms without and 2.1-4.4 ms with 60-86 % of the blocks cold
    /// (the same 96 MiB: 2.59 against 2.59, 2.93/2.91, 3.37/3.07, 4.05/4.13,
    /// 3.68/3.64, 3.50/3.82; 1.5 GiB: 2.61/2.09, 3.54/3.00, 2.95/3.01,
    /// 3.45/3.75, 3.95/3.76, 3.50/4.43), the title's writes 1.1-1.6 ms either
    /// way with 11-15 faults a frame. On a quiet machine the same: 2.2-4.8
    /// against 2.4-4.8 ms. Cooling 1.5 GiB cost up to 109 ms in one frame
    /// with 64 blocks an asking and ~30 ms a frame over some ten frames with
    /// 8 ([`COOL_MOST`]). Why: see `asking_cost_by_part`.
    #[test]
    #[ignore = "benchmark"]
    fn cold_blocks_benchmark() {
        let _one = super::super::one_view_test();
        const SUBMISSIONS: usize = 17;
        const RANGES: usize = 20;
        let busy: usize = std::env::var("VICTORY_BENCH_BUSY").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        for (shape, blocks) in [("the same 96 MiB in each of 17 submissions", 96 * 16), ("1.5 GiB, a seventeenth a submission", 1536 * 16 / 17 * 17)] {
            let same = blocks == 96 * 16;
            for (layout, hot_share) in [("gathered", 10), ("gathered", 33), ("clumps of 4", 10), ("clumps of 4", 33), ("single", 10), ("single", 33)] {
                let mut line = format!("{busy} busy threads; {shape}; hot blocks {layout}, {hot_share}%:");
                for on in [false, true] {
                    switch(on, 32);
                    let m = std::sync::Arc::new(Watched::new(blocks));
                    // (Busy threads that read the memory, as the title's do:
                    // a change of a page's entry is told to their cores.)
                    let stop = std::sync::Arc::new(AtomicBool::new(false));
                    let threads: Vec<_> = (0..busy)
                        .map(|t| {
                            let (stop, m) = (stop.clone(), m.clone());
                            std::thread::spawn(move || {
                                let mut x = t as u64 + 1;
                                while !stop.load(Relaxed) {
                                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                                    std::hint::black_box(m.bytes()[(x >> 33) as usize % (m.1 * BLOCK)]);
                                }
                            })
                        })
                        .collect();
                    // The ranges a submission asks about, and the hot blocks.
                    let per = if same { blocks / RANGES } else { blocks / SUBMISSIONS / RANGES };
                    let ranges = |submission: usize| -> Vec<(usize, usize)> {
                        let base = if same { 0 } else { submission * RANGES * per };
                        (0..RANGES).map(|r| (m.first() + base + r * per, m.first() + base + (r + 1) * per)).collect()
                    };
                    let hot: Vec<usize> = (0..blocks)
                        .filter(|&b| match layout {
                            "gathered" => b % per < per * hot_share / 100,
                            "clumps of 4" => b % (400 / hot_share) < 4,
                            _ => b % (100 / hot_share) == 0,
                        })
                        .collect();
                    let cold: Vec<usize> = (0..blocks).filter(|b| hot.binary_search(b).is_err()).collect();
                    let mut seed = 99u64;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    let warm = if same { 8 } else { 80 };
                    let frames = 30;
                    let (mut asking, mut writing, mut worst, mut found) = (0f64, 0f64, 0f64, 0usize);
                    let faults = FAULTS.load(Relaxed);
                    for frame in 0..warm + frames {
                        let (mut asked_ns, mut wrote_ns) = (0u128, 0u128);
                        for submission in 0..SUBMISSIONS {
                            // What the title writes before the submission.
                            let began = std::time::Instant::now();
                            for _ in 0..2700 / SUBMISSIONS {
                                let block = if same { hot[next(hot.len())] } else { hot[(submission * hot.len() / SUBMISSIONS + next(hot.len() / SUBMISSIONS)).min(hot.len() - 1)] };
                                m.put(block * BLOCK + next(16) * KERNEL_PAGE, frame as u8 | 1);
                            }
                            // (And one write a submission to a block that is not hot.)
                            m.put(cold[next(cold.len())] * BLOCK + next(16) * KERNEL_PAGE, 1);
                            wrote_ns += began.elapsed().as_nanos();
                            let began = std::time::Instant::now();
                            for (first, last) in ranges(submission) {
                                let written = if on { asked(first, last) } else { super::super::kernel_written_inner(first, last) }.expect("write-watched");
                                found += written.iter().map(|w| w.1.count_ones() as usize).sum::<usize>();
                            }
                            asked_ns += began.elapsed().as_nanos();
                        }
                        if frame >= warm {
                            asking += asked_ns as f64 / 1e6;
                            writing += wrote_ns as f64 / 1e6;
                        } else {
                            worst = worst.max(asked_ns as f64 / 1e6);
                            found = 0;
                        }
                    }
                    line += &format!(
                        " {} asking {:.2} ms a frame, the writes {:.2} ms, {} pages found a frame",
                        if on { "; with cold blocks" } else { " without" },
                        asking / frames as f64,
                        writing / frames as f64,
                        found / frames
                    );
                    if on {
                        line += &format!(
                            ", {:.0}% of the blocks cold, {:.0} faults a frame, the worst frame while cooling {:.2} ms",
                            m.cold() as f64 * 100.0 / blocks as f64,
                            (FAULTS.load(Relaxed) - faults) as f64 / (warm + frames) as f64,
                            worst
                        );
                    }
                    stop.store(true, Relaxed);
                    threads.into_iter().for_each(|t| t.join().unwrap_or(()));
                }
                println!("{line}");
            }
        }
        ON_IN_TEST.set(None);
        AFTER_IN_TEST.set(None);
    }

    /// What an asking's time is made of: 340 askings a frame over 96 MiB
    /// (17 submissions of 20 ranges), with nothing written; with ~2,700
    /// pages of 4 KiB written a frame, each alone in its block's run, in the
    /// hot tenth of the memory; and the same pages with the kernel only
    /// asked, not told to forget (no reset). With idle and with busy threads
    /// (`VICTORY_BENCH_BUSY`).
    /// `cargo test --release -p victory-gpu asking_cost_by_part -- --ignored --nocapture`
    ///
    /// Found (the same machine and day; ms a frame, two runs): with six busy
    /// threads, 340 askings with nothing written 2.7-3.9, with the pages
    /// written 5.7-8.9, without reset 2.8-3.6; as 68 askings 2.7 and 5.3; as
    /// 17 askings 1.7 and 4.2. So under load a frame's askings are about
    /// 1.7 ms of walking (a microsecond a MiB), 1 ms of calls (3
    /// microseconds each) and 2.6-5 ms of forgetting the pages found written
    /// (1.0-1.9 microseconds a page, whatever the number of calls: it is the
    /// change of each page's entry told to the other cores). Quiet: 1.1-3.2
    /// with nothing written, 1.2-1.9 with the pages, 0.9 and 1.25 as 17
    /// askings. Cold blocks can only take from the walk and the calls; the
    /// larger part is the reset, which only not resetting saves.
    #[test]
    #[ignore = "benchmark"]
    fn asking_cost_by_part() {
        use windows_sys::Win32::System::Memory::GetWriteWatch;
        let _one = super::super::one_view_test();
        const BLOCKS: usize = 96 * 16;
        const PER: usize = BLOCKS / 20;
        let busy: usize = std::env::var("VICTORY_BENCH_BUSY").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let m = std::sync::Arc::new(Watched::new(BLOCKS));
        // (Busy threads that have the memory in their page tables' caches, as the title's have.)
        let threads: Vec<_> = (0..busy)
            .map(|t| {
                let (stop, m) = (stop.clone(), m.clone());
                std::thread::spawn(move || {
                    let mut x = t as u64 + 1;
                    while !stop.load(Relaxed) {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        std::hint::black_box(m.bytes()[(x >> 33) as usize % (BLOCKS * BLOCK)]);
                    }
                })
            })
            .collect();
        let mut found = vec![0usize; BLOCKS * 16];
        let mut seed = 5u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for (what, pages, reset, calls) in [
            ("nothing written", 0usize, 1u32, 20usize),
            ("2,700 pages written a frame", 2700, 1, 20),
            ("2,700 pages written a frame, asked without reset", 2700, 0, 20),
            ("nothing written, 4 askings a submission", 0, 1, 4),
            ("2,700 pages written a frame, 4 askings a submission", 2700, 1, 4),
            ("nothing written, 1 asking a submission", 0, 1, 1),
            ("2,700 pages written a frame, 1 asking a submission", 2700, 1, 1),
        ] {
            let frames = 40;
            let per = PER * 20 / calls;
            let (mut ns, mut got) = (0u128, 0usize);
            for frame in 0..frames {
                for _ in 0..17 {
                    for _ in 0..pages / 17 {
                        m.put((next(BLOCKS / 10) * 10) * BLOCK + next(16) * KERNEL_PAGE, frame as u8 | 1);
                    }
                    let began = std::time::Instant::now();
                    for r in 0..calls {
                        let mut count = found.len();
                        let mut granularity = 0u32;
                        // SAFETY: the answer holds `count` entries; our allocation.
                        let failed = unsafe { GetWriteWatch(reset, (m.0 + r * per * BLOCK) as *const _, per * BLOCK, found.as_mut_ptr().cast(), &mut count, &mut granularity) };
                        assert_eq!(failed, 0);
                        got += count;
                    }
                    ns += began.elapsed().as_nanos();
                }
            }
            println!("{busy} busy threads; {what}: {:.2} ms a frame of {} askings, {} pages found a frame", ns as f64 / 1e6 / frames as f64, 17 * calls, got / frames);
        }
        stop.store(true, Relaxed);
        threads.into_iter().for_each(|t| t.join().unwrap_or(()));
    }
}
