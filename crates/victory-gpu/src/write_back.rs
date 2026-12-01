//! The ranges the title writes back from its CPU caches for the graphics processor (`clwb`
//! loops, which `victory_loader::clwb_sites` replaces by `ud2` with `VICTORY_CLWB_SITES` or hooks
//! with `VICTORY_CLWB_HOOK=1`, and reports here). [GDK-informed]
//!
//! The console's cached graphics memory is not coherent with the GPU: the title must write back
//! what the GPU is to read. Such memory is known here by the protection the title asked for
//! ([`region`]: the GPU reaches it, the CPU caches and writes it), the 32-bit graphics heap's
//! parts among it (`0x2004`).
//!
//! `VICTORY_CLWB_DIRTY=1` (off by default; with `VICTORY_AB` on and off while the title runs):
//! a write-back over such memory marks its 64 KiB pages, and the next refresh that looks at them
//! notes them written in the write watch's journal (`watch::note_written_back`), so a copy takes
//! them though the asking that stands for its submission is older. A hint that adds writes and
//! takes none away: the kernel and the guards are asked as before. Leaving them out for memory
//! the title writes back is not done: the title may write such memory and not write it back
//! (streaming stores need none; DMA and file reads into it; places other than the eight loops,
//! in its DLLs), and the census of run 78 found it writes back whole buffers, 80 % of them in
//! blocks the guards said were not written. What it would save, and how well the write-backs
//! and the askings agree, is measured instead (diagnostics builds, every 5 s with the census):
//! per place (as run 78 did), and on the submitting thread the askings, checks and copies over
//! that memory.

use crate::watch::{Bits, PAGE};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// The title's code at `site` (offset in its image) wrote back `[start, start + len)` from the CPU's
/// caches. `len` 0: the place is measured from now on (said once at load, before the title runs).
pub fn title_memory_written_back(site: usize, start: usize, len: usize) {
    #[cfg(feature = "diagnostics")]
    on::add(site, start, len);
    #[cfg(not(feature = "diagnostics"))]
    let _ = site;
    if len > 0 {
        mark(start, len, dirty());
    }
}

/// The blocks (`watch::PAGE`) of memory the title must write back for the GPU ([`region`]).
static MUST: Bits = Bits::new();
/// (`VICTORY_CLWB_DIRTY`) The blocks of it written back since a refresh last looked at them.
static MARKS: Bits = Bits::new();
/// Marks set and not yet taken: none, and a refresh looks at no bit.
static PENDING: AtomicUsize = AtomicUsize::new(0);

/// Whether the dirty marks are used (`VICTORY_CLWB_DIRTY=1`).
pub(crate) fn dirty() -> bool {
    crate::asked_for!("VICTORY_CLWB_DIRTY")
}

/// Whether memory the title asked for with the console's protection `protect` and XMem `flags`
/// must be written back from the CPU's caches before the GPU reads it: the GPU reaches it (not
/// the CPU flag alone), the CPU caches it (neither uncached, `0x200`, nor write-combined,
/// `0x400`) and may write it, and none of the console's bits past the GPU's access ones is
/// there (`0x20000` on: other ways of the GPU to the memory, not taken for this). The title's
/// pool: `0x2004`, the CPU and the GPU reading and writing. [GDK-informed]
pub(crate) fn must_write_back(protect: u32, flags: u64) -> bool {
    flags & 3 != 1 && protect & (0x200 | 0x400) == 0 && protect & 0xcc != 0 && protect >> 17 == 0
}

/// The title asked for `[at, at + len)` with `protect` and `flags` (`census::region`, all builds):
/// its blocks are memory the title must write back, or are not any more (the newest range says).
pub(crate) fn region(at: usize, len: usize, protect: u32, flags: u64) {
    if at == 0 || len == 0 {
        return;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    if must_write_back(protect, flags) {
        MUST.set_all(first, last);
    } else {
        MUST.clear_all(first, last);
    }
}

/// `[start, start + len)` (`len` not 0) written back: with `dirty`, its blocks in memory the
/// title must write back are marked.
pub(crate) fn mark(start: usize, len: usize, dirty: bool) {
    let (first, last) = (start / PAGE, start.saturating_add(len).div_ceil(PAGE));
    if !MUST.any(first, last) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let mut marked = 0;
    for block in first..last {
        if !MUST.any(block, block + 1) {
            continue;
        }
        #[cfg(feature = "diagnostics")]
        on::seen(block);
        if dirty {
            // Counted ahead of the bit: a refresh that finds the bit finds the count too.
            PENDING.fetch_add(1, Relaxed);
            if MARKS.swap_on(block) {
                PENDING.fetch_sub(1, Relaxed);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    marked += 1;
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    on::must(len, marked);
}

/// The marked blocks of `[first, last)`, taken (`watch::note_written_back`).
pub(crate) fn take_marks(first: usize, last: usize) -> Vec<usize> {
    if PENDING.load(Relaxed) == 0 {
        return Vec::new();
    }
    let taken = MARKS.take_in(first, last);
    if !taken.is_empty() {
        PENDING.fetch_sub(taken.len(), Relaxed);
        #[cfg(feature = "diagnostics")]
        on::taken(taken.len());
    }
    taken
}

/// Of marks taken, `n` blocks were noted written in the journal (the rest the guards hold).
pub(crate) fn noted(n: usize) {
    #[cfg(feature = "diagnostics")]
    on::noted(n);
    #[cfg(not(feature = "diagnostics"))]
    let _ = n;
}

#[cfg(feature = "diagnostics")]
pub(crate) use on::{Work, asked, line, submitting, timed};

/// The guards' blocks.
#[cfg(any(test, feature = "diagnostics"))]
const BLOCK: usize = crate::watch::PAGE;

/// The pieces of `[start, start + len)` by the guards' blocks.
#[cfg(any(test, feature = "diagnostics"))]
fn pieces(start: usize, len: usize) -> impl Iterator<Item = (usize, usize)> {
    let end = start.saturating_add(len);
    let mut at = start;
    std::iter::from_fn(move || {
        (at < end).then(|| {
            let next = (at / BLOCK + 1).saturating_mul(BLOCK).min(end);
            let piece = (at, next - at);
            at = next;
            piece
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn census_of_write_backs_goes_by_guard_block() {
        let p: Vec<_> = pieces(BLOCK - 64, 128 + BLOCK).collect();
        assert_eq!(p, [(BLOCK - 64, 64), (BLOCK, BLOCK), (2 * BLOCK, 64)]);
        assert_eq!(pieces(0x1000, 0).count(), 0);
        assert_eq!(pieces(4 * BLOCK, 64).collect::<Vec<_>>(), [(4 * BLOCK, 64)]);
        assert_eq!(pieces(usize::MAX - 10, 100).map(|p| p.1).sum::<usize>(), 10);
        // Without the diagnostics feature nothing is counted, and nothing fails.
        title_memory_written_back(0x4e4b680, 0, 0);
        title_memory_written_back(0x4e4b680, 0x7ff0_0000_0000, 64);
    }

    #[test]
    fn memory_that_must_be_written_back() {
        // The title's pool: CPU and GPU read-write, graphics flags.
        assert!(must_write_back(0x2004, 3));
        assert!(must_write_back(0x2004, 2 | 4));
        // GPU read-only, CPU read-write: written back all the same.
        assert!(must_write_back(0x1004, 3));
        // The CPU flag alone; write-combined; uncached; the CPU cannot write; another bit.
        assert!(!must_write_back(0x2004, 1));
        assert!(!must_write_back(0x2404, 3));
        assert!(!must_write_back(0x2204, 3));
        assert!(!must_write_back(0x2002, 3));
        assert!(!must_write_back(0x2001, 3));
        assert!(!must_write_back(0x4_2004, 3));
        assert!(!must_write_back(0x2_2004, 3));
    }

    /// Marks: only over memory that must be written back, only with the switch, each block once
    /// until a refresh takes it, and taken once.
    #[test]
    fn write_backs_mark_blocks_once_until_taken() {
        // Addresses of no test's memory (the bits are the process's).
        let base = 0x7d00_0000_0000usize;
        region(base, 8 * PAGE, 0x2004, 3);
        region(base + 8 * PAGE, 4 * PAGE, 0x2404, 3);
        // The newest range says: a page of the first made write-combined.
        region(base + 6 * PAGE, PAGE, 0x2404, 3);
        let first = base / PAGE;
        mark(base + 64, 128, false);
        assert!(take_marks(first, first + 16).is_empty(), "the switch off");
        // Two blocks from the middle of one into the next; one over the newer write-combined
        // block, one wholly outside; one over three blocks.
        mark(base + PAGE - 64, 128, true);
        mark(base + 6 * PAGE + 64, 64, true);
        mark(base + 9 * PAGE, 4096, true);
        mark(base + 3 * PAGE, 3 * PAGE, true);
        mark(base + PAGE, 64, true);
        assert_eq!(take_marks(first + 2, first + 4), [first + 3]);
        assert_eq!(take_marks(first, first + 16), [first, first + 1, first + 4, first + 5]);
        assert!(take_marks(first, first + 16).is_empty(), "taken once");
        // Written back again: marked again.
        mark(base, 64, true);
        assert_eq!(take_marks(first, first + 1), [first]);
    }
}

#[cfg(feature = "diagnostics")]
mod on {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

    use super::{MUST, pieces};
    use crate::watch::{Bits, PAGE};

    const CLASSES: usize = crate::census::CLASSES.len();

    /// A place: its offset in the image (0 for a free slot), and since the last line its calls,
    /// bytes, bytes in guarded blocks, guarded blocks met (counted at every call), and bytes and
    /// guarded bytes per class.
    struct Slot {
        site: AtomicUsize,
        calls: AtomicU64,
        bytes: AtomicU64,
        guarded: AtomicU64,
        blocks: AtomicU64,
        by_class: [AtomicU64; CLASSES],
        guarded_by_class: [AtomicU64; CLASSES],
    }

    const SLOTS: usize = 64;
    static PLACES: [Slot; SLOTS] = [const {
        Slot {
            site: AtomicUsize::new(0),
            calls: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            guarded: AtomicU64::new(0),
            blocks: AtomicU64::new(0),
            by_class: [const { AtomicU64::new(0) }; CLASSES],
            guarded_by_class: [const { AtomicU64::new(0) }; CLASSES],
        }
    }; SLOTS];

    /// The slot of `site`, taken if it has none; `None` when all are taken.
    fn slot(site: usize) -> Option<&'static Slot> {
        let site = site.max(1);
        let first = (site ^ site >> 7) % SLOTS;
        (0..SLOTS).map(|k| &PLACES[(first + k) % SLOTS]).find(|s| {
            let there = s.site.compare_exchange(0, site, Relaxed, Relaxed).unwrap_or_else(|there| there);
            there == 0 || there == site
        })
    }

    pub(super) fn add(site: usize, start: usize, len: usize) {
        let Some(slot) = slot(site) else { return };
        if len == 0 {
            return;
        }
        slot.calls.fetch_add(1, Relaxed);
        slot.bytes.fetch_add(len as u64, Relaxed);
        let mut by_class = [0u64; CLASSES];
        let mut guarded_by_class = [0u64; CLASSES];
        let (mut guarded, mut blocks) = (0, 0);
        for (at, n) in pieces(start, len) {
            let class = crate::census::class_of(at);
            by_class[class] += n as u64;
            if crate::watch::guards_any(at, n) {
                guarded += n as u64;
                blocks += 1;
                guarded_by_class[class] += n as u64;
            }
        }
        slot.guarded.fetch_add(guarded, Relaxed);
        slot.blocks.fetch_add(blocks, Relaxed);
        for class in 0..CLASSES {
            if by_class[class] > 0 {
                slot.by_class[class].fetch_add(by_class[class], Relaxed);
            }
            if guarded_by_class[class] > 0 {
                slot.guarded_by_class[class].fetch_add(guarded_by_class[class], Relaxed);
            }
        }
    }

    /// Blocks of memory that must be written back, written back since the askings last looked at
    /// them; and blocks an asking found written that none had written back then.
    static SEEN: Bits = Bits::new();
    static UNSEEN: Bits = Bits::new();

    /// Since the last line: write-backs over memory that must be written back and their bytes;
    /// blocks marked (`VICTORY_CLWB_DIRTY`), marks taken by refreshes, of them noted written in
    /// the journal; blocks of that memory the askings (kernel or guards) found written, of them
    /// written back since the asking before, of the others written back after the asking that
    /// found them; blocks written back that an asking found not written.
    static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
    const CALLS: usize = 0;
    const BYTES: usize = 1;
    const MARKED: usize = 2;
    const TAKEN: usize = 3;
    const NOTED: usize = 4;
    const FOUND: usize = 5;
    const COVERED: usize = 6;
    const LATE: usize = 7;
    const UNWRITTEN: usize = 8;

    pub(super) fn seen(block: usize) {
        SEEN.set(block);
        if UNSEEN.take(block) {
            COUNTS[LATE].fetch_add(1, Relaxed);
        }
    }

    pub(super) fn must(len: usize, marked: u64) {
        COUNTS[CALLS].fetch_add(1, Relaxed);
        COUNTS[BYTES].fetch_add(len as u64, Relaxed);
        COUNTS[MARKED].fetch_add(marked, Relaxed);
    }

    pub(super) fn taken(n: usize) {
        COUNTS[TAKEN].fetch_add(n as u64, Relaxed);
    }

    pub(super) fn noted(n: usize) {
        COUNTS[NOTED].fetch_add(n as u64, Relaxed);
    }

    /// An asking (`watch::kernel_written`, the guards in `watch::writes`) of pages `[first,
    /// last)` found `written` written: counted against the write-backs over memory that must be
    /// written back.
    pub(crate) fn asked(first: usize, last: usize, written: &mut dyn Iterator<Item = usize>) {
        if !MUST.any(first, last) {
            return;
        }
        let (mut found, mut covered) = (0, 0);
        for block in written {
            if block < first || block >= last || !MUST.any(block, block + 1) {
                continue;
            }
            found += 1;
            if SEEN.take(block) {
                covered += 1;
            } else {
                UNSEEN.set(block);
            }
        }
        let unwritten = SEEN.take_in(first, last).len() as u64;
        COUNTS[FOUND].fetch_add(found, Relaxed);
        COUNTS[COVERED].fetch_add(covered, Relaxed);
        COUNTS[UNWRITTEN].fetch_add(unwritten, Relaxed);
    }

    /// Work of the submitting thread's that is timed by class of memory.
    #[derive(Clone, Copy)]
    pub(crate) enum Work {
        /// A refresh's asking (`watch::writes`: the journal, the guards, the kernel).
        Asking,
        /// A refresh's check that nothing is new (`watch::nothing_new`).
        Check,
        /// A refresh's copying (`Shadow::copy_stale`).
        Copying,
        /// Kernel askings (`watch::kernel_written`, inside the askings above too).
        Kernel,
    }

    /// Per class of memory (all; that must be written back; of it under 4 GiB, the 32-bit
    /// graphics heap's parts) and [`Work`]: calls, nanoseconds, bytes, since the last line.
    static TIMES: [[[AtomicU64; 3]; 4]; 3] = [const { [const { [const { AtomicU64::new(0) }; 3] }; 4] }; 3];

    /// Whether this is the submitting thread (`victory-submit`).
    pub(crate) fn submitting() -> bool {
        thread_local! {
            static IS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
        }
        IS.with(|is| {
            if is.get() == 0 {
                is.set(if std::thread::current().name() == Some("victory-submit") { 1 } else { 2 });
            }
            is.get() == 1
        })
    }

    /// `work` on memory from `at` took `ns` (and `bytes`): counted if this is the submitting thread.
    pub(crate) fn timed(at: usize, work: Work, ns: u64, bytes: u64) {
        if !submitting() {
            return;
        }
        let block = at / PAGE;
        let must = MUST.any(block, block + 1);
        for class in [Some(0), must.then_some(1), (must && at < 1 << 32).then_some(2)].into_iter().flatten() {
            let t = &TIMES[class][work as usize];
            t[0].fetch_add(1, Relaxed);
            t[1].fetch_add(ns, Relaxed);
            t[2].fetch_add(bytes, Relaxed);
        }
    }

    /// The log lines over the last `frames` frames (from `census::tick`): per place, if any place
    /// is measured; the dirty marks and the submitting thread's work over the memory that must be
    /// written back, if anything was counted.
    pub(crate) fn line(frames: f64) {
        places_line(frames);
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let m = COUNTS.each_ref().map(|a| a.swap(0, Relaxed));
        let t = TIMES.each_ref().map(|class| class.each_ref().map(|work| work.each_ref().map(|a| a.swap(0, Relaxed))));
        if m.iter().all(|&v| v == 0) && t[1].iter().all(|w| w[0] == 0) {
            return;
        }
        let per = |n: u64| n as f64 / frames;
        let work = |class: usize| {
            let [asking, check, copying, kernel] = t[class];
            format!(
                "askings {:.1} ({:.2} ms), checks {:.1} ({:.2} ms), copying {:.2} MB ({:.2} ms), kernel askings {:.1} ({:.2} ms)",
                per(asking[0]),
                per(asking[1]) / 1e6,
                per(check[0]),
                per(check[1]) / 1e6,
                mb(copying[2]) / frames,
                per(copying[1]) / 1e6,
                per(kernel[0]),
                per(kernel[1]) / 1e6
            )
        };
        tracing::info!(
            "title write-backs over memory that must be written back (VICTORY_CLWB_HOOK, VICTORY_CLWB_SITES; VICTORY_CLWB_DIRTY {} now), per frame over {frames:.0} frames: {:.1} calls, {:.2} MB; dirty marks: {:.1} blocks marked, {:.1} taken by refreshes, {:.1} of them noted written ({:.1} left to the guards); the askings over that memory found {:.1} blocks written, {:.1} of them written back since the asking before, {:.1} written back after, and {:.1} written back not written; the submitting thread over all memory: {}; over memory that must be written back: {}; of it under 4 GiB (the 32-bit heap): {}",
            if super::dirty() { "on" } else { "off" },
            per(m[CALLS]),
            mb(m[BYTES]) / frames,
            per(m[MARKED]),
            per(m[TAKEN]),
            per(m[NOTED]),
            per(m[TAKEN].saturating_sub(m[NOTED])),
            per(m[FOUND]),
            per(m[COVERED]),
            per(m[LATE]),
            per(m[UNWRITTEN]),
            work(0),
            work(1),
            work(2)
        );
    }

    /// The line per place, if any place is measured.
    fn places_line(frames: f64) {
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let share = |part: u64, all: u64| if all == 0 { 0.0 } else { 100.0 * part as f64 / all as f64 };
        let mut places: Vec<(usize, String)> = Vec::new();
        let (mut calls_all, mut bytes_all, mut guarded_all) = (0, 0, 0);
        for s in &PLACES {
            let site = s.site.load(Relaxed);
            if site == 0 {
                continue;
            }
            let [calls, bytes, guarded, blocks] = [&s.calls, &s.bytes, &s.guarded, &s.blocks].map(|a| a.swap(0, Relaxed));
            calls_all += calls;
            bytes_all += bytes;
            guarded_all += guarded;
            let mut classes = String::new();
            for (class, name) in crate::census::CLASSES.iter().enumerate() {
                let (b, g) = (s.by_class[class].swap(0, Relaxed), s.guarded_by_class[class].swap(0, Relaxed));
                if b > 0 {
                    classes.push_str(&format!(" {name} {:.2} MB ({:.0} % guarded)", mb(b) / frames, share(g, b)));
                }
            }
            places.push((
                site,
                format!(
                    " {site:#x}: {:.1} calls, {:.2} MB, {:.0} % in guarded blocks ({:.1} guarded blocks met){};",
                    calls as f64 / frames,
                    mb(bytes) / frames,
                    share(guarded, bytes),
                    blocks as f64 / frames,
                    if classes.is_empty() { String::new() } else { format!(", by class:{classes}") }
                ),
            ));
        }
        if places.is_empty() {
            return;
        }
        places.sort_unstable_by_key(|p| p.0);
        let places: String = places.into_iter().map(|p| p.1).collect();
        tracing::info!(
            "title write-backs (VICTORY_CLWB_SITES, VICTORY_CLWB_HOOK), per frame over {frames:.0} frames: {:.1} calls, {:.2} MB, {:.2} MB ({:.0} %) in blocks guarded then; per place:{places}",
            calls_all as f64 / frames,
            mb(bytes_all) / frames,
            mb(guarded_all) / frames,
            share(guarded_all, bytes_all)
        );
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn census_of_write_backs_per_place() {
            // Counted in the place's slot; a registration counts nothing.
            let site = 0x5_32f1b0;
            add(site, 0, 0);
            let s = slot(site).unwrap();
            assert_eq!(s.calls.load(Relaxed), 0);
            add(site, 0x7ff0_0000_0000, 3 * 64);
            add(site, 0x7ff0_0000_1000, 64);
            assert_eq!((s.calls.load(Relaxed), s.bytes.load(Relaxed)), (2, 4 * 64));
            assert_eq!(s.by_class.iter().map(|c| c.load(Relaxed)).sum::<u64>(), 4 * 64);
            assert!(std::ptr::eq(slot(site).unwrap(), s));
            assert!(!std::ptr::eq(slot(site + 1).unwrap(), s));
        }

        /// The askings against the write-backs: written and written back before, written and
        /// written back after, written back and not written.
        #[test]
        fn askings_counted_against_write_backs() {
            let base = 0x7c00_0000_0000usize;
            super::super::region(base, 8 * PAGE, 0x2004, 3);
            let first = base / PAGE;
            for block in [first, first + 1, first + 2] {
                seen(block);
            }
            let was = COUNTS.each_ref().map(|a| a.load(Relaxed));
            asked(first, first + 8, &mut [first, first + 3, first + 9].into_iter());
            seen(first + 3);
            let now = COUNTS.each_ref().map(|a| a.load(Relaxed));
            let d = |i: usize| now[i] - was[i];
            // (Other tests count too: at least these.)
            assert!(d(FOUND) >= 2 && d(COVERED) >= 1 && d(LATE) >= 1 && d(UNWRITTEN) >= 2);
            assert!(SEEN.take_in(first, first + 8) == [first + 3]);
        }
    }
}
