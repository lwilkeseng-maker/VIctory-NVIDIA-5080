//! Blocks the title writes every frame, taken without asking
//! (`VICTORY_REFRESH_VOLATILE=1`, off by default; with `VICTORY_AB` naming it,
//! on and off while the title runs).
//!
//! A refresh of view memory asks the guards (`crate::watch::writes`): a block
//! found written is made read-only again under the guards' one lock, and the
//! title's next write to it faults and opens it. For a block the title
//! writes every frame that is a change of protection on our thread and a
//! fault on the title's, every frame, to learn what the frame before already
//! said. Outdoors (runs 138-141) the refresh threads made some 390 blocks
//! read-only a frame, held the guards' lock 19.5 ms a frame for it and
//! waited 15.6 ms for it, summed, which is the refreshes' 15.5 ms on the
//! submitting thread: its helpers stand in line for that lock.
//!
//! So a copy remembers, for each of its 64 KiB pages, in how many frames on
//! end an asking found the page written whole (the guards' answer; the
//! kernel's write watch names 4 KiB parts and is asked for all ranges at
//! once, which costs nothing a block). A frame counts once, however many of
//! its flushes asked, and only what was found written counts: a block is
//! asked about by a dozen flushes a frame and written between two of them,
//! so most of a frame's answers are "nothing new" for a block written every
//! frame. Frames are on end while no more than one lies between them (the
//! submissions of a frame are prepared across the next one's start). After
//! [`after`] such frames the page is volatile for [`hold`] frames: a refresh
//! takes it as written without asking anything, title memory read and put in
//! as for a written block (compared in 256-byte pieces for a copy in the
//! card's memory, `VICTORY_TAKE_FINE`, so only what changed goes up). Nobody
//! makes the block read-only meanwhile, so the title's writes to it fault
//! once and no more. Only while the block is open, though: one that is
//! read-only and published (another copy's asking made it so, and the title
//! has not written it since) is asked about as before, which is the
//! journal's answer with no lock of the guards', and leaves the page noted,
//! so that the next flush knows it for unchanged in 25 ns instead of reading
//! it again. When the hold ends the page is asked about again (the guards
//! find it open, tell it written whatever the title did, and make it
//! read-only), and it is counted from nothing: written in [`after`] frames
//! on end after that, it is volatile for another hold; else it is an
//! ordinary page.
//!
//! What it costs, and the bar: the guards tell a block written once, and
//! the frame's later flushes know it for unchanged; a volatile block is read
//! by every flush whose range holds it. Measured (`volatile_refresh_bench`,
//! release, this machine, one title thread): the guards' way costs 4-5 us a
//! block and frame (the change of protection, the fault, one copy), a read
//! of a 64 KiB block 1.5 us, so with 390 such blocks under two long copies
//! that ten submissions a frame refresh, reading them every time took five
//! times the guards' way. In the title the change of protection is told at
//! ~50 us a block (the line above; every core's translation cache is told
//! of it, and the views of a page shown at several addresses each change)
//! and waits in line, which reading does not. So a page is volatile only
//! while it is read little: one of which more than [`most`] times 64 KiB
//! are read in one frame is barred for [`bar`] frames and goes the guards'
//! way. What is left volatile are the blocks few flushes of a frame read
//! (a draw's constants, read by the lists that draw with them) and the
//! short copies inside a block (some hundred bytes a read).
//!
//! Correctness: nothing here says "unchanged". A volatile page is always
//! read from title memory, at every refresh of a range that holds it, and
//! its notes (`copied`, `ranged`) are left as the last asking set them: so
//! where another copy's asking makes the block read-only and publishes it,
//! the journal's write is newer than this copy's note and the page is still
//! taken. The other pages of the range are asked about as before, run by
//! run. A page whose CPU side was given back (`cold`) is not volatile. What
//! changes is when a block is read-only, never what a refresh leaves in the
//! copy: the bytes title memory holds when it reads them, as before. (One
//! difference in what is read, not in what is right: a volatile page the
//! title unmaps reads as zeros, as every page read while unmapped does,
//! where the guards knew it absent and left the copy's old bytes.)
//!
//! All of it is in the refresh (`Shadow::update_free`): the guards
//! (`crate::watch`) are not changed, they are asked less.

use super::{PAGE, Shadow};
use std::sync::atomic::{AtomicU64, Ordering};

/// Whether pages written every frame are taken without asking
/// (`VICTORY_REFRESH_VOLATILE=1`).
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_REFRESH_VOLATILE")
}

/// Tests: [`on`] for the copies of these ids alone (a copy not named goes by
/// the variable), as `TAKE_FINE_TEST`.
#[cfg(test)]
pub(crate) static TEST: std::sync::Mutex<Vec<(u64, bool)>> = std::sync::Mutex::new(Vec::new());

fn number(name: &str, least: u64, most: u64, unless: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).filter(|n| (least..=most).contains(n)).unwrap_or(unless)
}

/// Frames on end a page is found written before it is volatile
/// (`VICTORY_REFRESH_VOLATILE_AFTER`, 3 unless given; 14 at most).
fn after() -> u8 {
    static N: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *N.get_or_init(|| number("VICTORY_REFRESH_VOLATILE_AFTER", 1, 14, 3) as u8)
}

/// Frames a volatile page is taken without asking before it is asked about
/// again (`VICTORY_REFRESH_VOLATILE_FRAMES`, 60 unless given).
fn hold() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| number("VICTORY_REFRESH_VOLATILE_FRAMES", 1, 1 << 20, 60) as u32)
}

/// How many times its 64 KiB a volatile page may be read in one frame
/// before it is barred (`VICTORY_REFRESH_VOLATILE_READS`, 3 unless given; 15
/// at most): by the benchmark's numbers the guards' way costs what three
/// reads do, by the title's lines what twenty do.
fn most() -> u8 {
    static N: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *N.get_or_init(|| number("VICTORY_REFRESH_VOLATILE_READS", 1, 15, 3) as u8)
}

/// Frames a page read too much is not volatile again
/// (`VICTORY_REFRESH_VOLATILE_BAR`, 600 unless given).
fn bar() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| number("VICTORY_REFRESH_VOLATILE_BAR", 1, 1 << 20, 600) as u32)
}

/// Since the last frame line: pages taken without asking and their bytes;
/// refreshes that asked nothing at all; pages that became volatile; pages
/// asked about again at a hold's end; pages barred.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let c: [f64; 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if c.iter().all(|v| *v == 0.0) {
        return;
    }
    tracing::info!(
        "blocks the title writes every frame, taken without asking, per frame (VICTORY_REFRESH_VOLATILE is {}: after {} frames \
         written, for {} frames; barred for {} frames once read more than {} times 64 KiB in a frame): {:.0} block reads {:.2} MB \
         with no asking, {:.0} refreshes that asked nothing; {:.1} blocks became volatile, {:.1} asked about again at a hold's \
         end, {:.1} barred",
        if on() { "on" } else { "off" },
        after(),
        hold(),
        bar(),
        most(),
        c[0],
        c[1] / 1e6,
        c[2],
        c[3],
        c[4],
        c[5],
    );
}

/// The frames a note keeps (16 million: nine days at 20 a second. shortcut:
/// past that a page may count as volatile or barred, or not, a hold too
/// long; either is only a page read once more or asked once more).
const FRAMES: u64 = (1 << 24) - 1;

/// [`Note::streak`] of a page that is barred until [`Note::until`].
const BARRED: u8 = 15;

/// The most [`Note::reads`] holds.
const READS: u16 = (1 << 12) - 1;

/// A page's note, in one word: the frame it was last found written in, or,
/// while volatile, last read in (plus one; 0: never); the frame its hold
/// (or its bar) ends with (0: neither); the frames on end it was found
/// written ([`BARRED`]: barred); and what was read of it in the frame
/// `last`, in 256 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Note {
    last: u32,
    until: u32,
    streak: u8,
    reads: u16,
}

const NONE: Note = Note { last: 0, until: 0, streak: 0, reads: 0 };

impl Note {
    fn of(word: u64) -> Note {
        Note {
            last: (word & FRAMES) as u32,
            until: (word >> 24 & FRAMES) as u32,
            streak: (word >> 48 & 15) as u8,
            reads: (word >> 52) as u16,
        }
    }

    fn word(self) -> u64 {
        u64::from(self.last) | u64::from(self.until) << 24 | u64::from(self.streak) << 48 | u64::from(self.reads) << 52
    }

    /// Whether the page is taken without asking in `frame`.
    fn volatile(self, frame: u64) -> bool {
        self.streak != BARRED && self.until != 0 && ((frame & FRAMES) as u32) < self.until
    }

    /// Whether the page is kept from being volatile in `frame`.
    fn barred(self, frame: u64) -> bool {
        self.streak == BARRED && ((frame & FRAMES) as u32) < self.until
    }
}

/// `frame` as a note has it (never 0), and the frame `after` frames later.
fn stamp(frame: u64, after: u32) -> u32 {
    (((frame + 1 + u64::from(after)) & FRAMES) as u32).max(1)
}

/// What a page's note became.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Became {
    Same,
    /// Volatile from here on.
    Volatile,
    /// Its hold ended: asked about again, and counted from nothing.
    Probed,
}

/// Frames between two in which a page was found written that still count as
/// on end.
const GAP: u32 = 2;

/// An asking in `frame` found the page written whole.
fn written(note: Note, frame: u64, after: u8, hold: u32) -> (Note, Became) {
    let now = stamp(frame, 0);
    if note.volatile(frame) || note.barred(frame) {
        // Nothing during a hold (asked about where the block was published):
        // the hold runs its time. Nor while barred.
        return (note, Became::Same);
    }
    // (A bar that is over: an ordinary page again.)
    let note = if note.streak == BARRED { NONE } else { note };
    if note.until != 0 {
        // Its hold is over (it was asked about): open all that time, it is
        // told written whatever the title did. The guards have it read-only
        // now, and the frames after this one tell.
        return (Note { last: now, ..NONE }, Became::Probed);
    }
    if note.last == now {
        // Once a frame: a block is asked about by every flush that holds it,
        // and rests open between them.
        return (note, Became::Same);
    }
    let on_end = note.last != 0 && (now.wrapping_sub(note.last) & FRAMES as u32) <= GAP;
    let streak = if on_end { (note.streak + 1).min(BARRED - 1) } else { 1 };
    if streak >= after {
        return (Note { last: now, until: stamp(frame, hold), streak, reads: 0 }, Became::Volatile);
    }
    (Note { last: now, until: 0, streak, reads: 0 }, Became::Same)
}

/// `bytes` of a volatile page were read in `frame`. The note, and whether
/// the page is barred from here on: more than `most` times 64 KiB of it
/// were read in this frame.
fn read(note: Note, frame: u64, bytes: usize, most: u8, bar: u32) -> (Note, bool) {
    let now = stamp(frame, 0);
    let units = bytes.div_ceil(256).clamp(1, READS as usize) as u16;
    let reads = if note.last == now { note.reads.saturating_add(units).min(READS) } else { units };
    if u32::from(reads) > u32::from(most) * (PAGE / 256) as u32 {
        return (Note { last: now, until: stamp(frame, bar), streak: BARRED, reads: 0 }, true);
    }
    (Note { last: now, reads, ..note }, false)
}

/// Tests: the frame the notes go by (`u64::MAX`: the title's), so that other
/// tests' frames do not come between a test's.
#[cfg(test)]
pub(crate) static FRAME_TEST: AtomicU64 = AtomicU64::new(u64::MAX);

/// The frame the notes go by.
fn frame() -> u64 {
    #[cfg(test)]
    {
        let frame = FRAME_TEST.load(Ordering::Relaxed);
        if frame != u64::MAX {
            return frame;
        }
    }
    crate::frame::current()
}

impl Shadow {
    /// [`on`] for this copy (in tests: as [`TEST`] names it).
    pub(super) fn volatile_on(&self) -> bool {
        #[cfg(test)]
        if let Some(&(_, on)) = TEST.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(id, _)| *id == self.id) {
            return on;
        }
        on()
    }

    /// The pages' notes, made when first needed.
    fn hot(&self) -> &[AtomicU64] {
        self.hot.get_or_init(|| (0..self.copied.len()).map(|_| AtomicU64::new(0)).collect())
    }

    /// An asking found page `i` (of `copied`) written whole since the copy
    /// took it. (Under `copy_lock`.)
    pub(super) fn volatile_written(&self, i: usize) {
        let Some(at) = self.hot().get(i) else {
            return;
        };
        let note = Note::of(at.load(Ordering::Relaxed));
        let (next, became) = written(note, frame(), after(), hold());
        if next != note {
            at.store(next.word(), Ordering::Relaxed);
        }
        match became {
            Became::Same => {}
            Became::Volatile => _ = COUNTS[3].fetch_add(1, Ordering::Relaxed),
            Became::Probed => _ = COUNTS[4].fetch_add(1, Ordering::Relaxed),
        }
    }

    /// [`Shadow::update_free`] of `[from, to)` where some of its pages are
    /// volatile: those are read from title memory with no asking, the runs
    /// of pages between them asked about as before (`asked`). `None` if
    /// none is (nothing done).
    pub(super) fn update_volatile(&self, from: usize, to: usize, asked: impl Fn(usize, usize) -> usize) -> Option<usize> {
        // (No table: nothing learnt yet.)
        let hot = self.hot.get()?;
        let frame = frame();
        let base = self.start as usize / PAGE;
        // (Not a block that is read-only and published: the journal knows
        // all of it, with no lock of the guards'.)
        let is = |page: usize| {
            page.checked_sub(base).is_some_and(|i| {
                hot.get(i).is_some_and(|at| Note::of(at.load(Ordering::Relaxed)).volatile(frame))
                    && !self.side_dropped(i)
                    && !crate::watch::block_published(page)
            })
        };
        let (first, last) = (from / PAGE, (to - 1) / PAGE);
        // Runs of pages alike, as they are now (a page is looked at once).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        for page in first..=last {
            let kind = is(page);
            match runs.last_mut() {
                Some(run) if run.2 == kind => run.1 = page + 1,
                _ => runs.push((page, page + 1, kind)),
            }
        }
        if runs.iter().all(|run| !run.2) {
            return None;
        }
        let mut bytes = 0;
        let (mut pages, mut all) = (0u64, true);
        for (page, end, kind) in runs {
            // Cut to the range.
            let (a, b) = ((page * PAGE).max(from), (end * PAGE).min(to));
            if !kind {
                all = false;
                bytes += asked(a, b);
                continue;
            }
            // As a written block is taken: under the copy's lock, the copy
            // holding it from before.
            let _lock = self.copy_lock.lock().unwrap_or_else(|e| e.into_inner());
            bytes += self.take_all(vec![(a, b, true)]);
            pages += (end - page) as u64;
            COUNTS[1].fetch_add((b - a) as u64, Ordering::Relaxed);
            // What was read of each page counts against it.
            for page in page..end {
                let Some(at) = hot.get(page - base) else {
                    continue;
                };
                let read_bytes = ((page + 1) * PAGE).min(b) - (page * PAGE).max(a);
                let (next, barred) = read(Note::of(at.load(Ordering::Relaxed)), frame, read_bytes, most(), bar());
                at.store(next.word(), Ordering::Relaxed);
                if barred {
                    COUNTS[5].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        COUNTS[0].fetch_add(pages, Ordering::Relaxed);
        if all {
            COUNTS[2].fetch_add(1, Ordering::Relaxed);
        }
        Some(bytes)
    }

    /// Tests: whether page `i` is volatile now.
    #[cfg(test)]
    pub(crate) fn volatile_page(&self, i: usize) -> bool {
        self.hot.get().and_then(|hot| hot.get(i)).is_some_and(|at| Note::of(at.load(Ordering::Relaxed)).volatile(frame()))
    }

    /// Tests: whether page `i` is barred now.
    #[cfg(test)]
    pub(crate) fn volatile_barred(&self, i: usize) -> bool {
        self.hot.get().and_then(|hot| hot.get(i)).is_some_and(|at| Note::of(at.load(Ordering::Relaxed)).barred(frame()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_keeps_its_four_numbers() {
        for note in [
            NONE,
            Note { last: FRAMES as u32, until: FRAMES as u32, streak: BARRED, reads: READS },
            Note { last: 7, until: 90, streak: 2, reads: 300 },
            Note { last: 1 << 23, until: 1, streak: 14, reads: 1 },
        ] {
            assert_eq!(Note::of(note.word()), note);
        }
    }

    /// Written three frames on end: volatile for the hold, and not before.
    #[test]
    fn a_page_written_every_frame_becomes_volatile_for_the_hold() {
        let mut note = NONE;
        for frame in 10..12 {
            let (next, became) = written(note, frame, 3, 60);
            assert_eq!(became, Became::Same);
            assert!(!next.volatile(frame));
            // (Asked again in the same frame: counted once.)
            assert_eq!(written(next, frame, 3, 60), (next, Became::Same));
            note = next;
        }
        let (note, became) = written(note, 12, 3, 60);
        assert_eq!(became, Became::Volatile);
        assert!((12..73).all(|frame| note.volatile(frame)));
        assert!(!note.volatile(73));
    }

    /// One frame may lie between two written ones; after more the count
    /// begins again.
    #[test]
    fn frames_apart_start_the_count_again() {
        let (note, _) = written(NONE, 1, 3, 60);
        let (note, _) = written(note, 3, 3, 60);
        assert_eq!(note.streak, 2);
        let (far, became) = written(note, 6, 3, 60);
        assert_eq!((far.streak, became), (1, Became::Same));
        let (far, _) = written(far, 7, 3, 60);
        assert!(!far.volatile(7));
        assert_eq!(written(far, 9, 3, 60).1, Became::Volatile);
        assert_eq!(written(note, 5, 3, 60).1, Became::Volatile);
    }

    /// At a hold's end the page is asked about, told written (it was open),
    /// and counted from nothing: three more frames written make it volatile
    /// again, fewer do not. Reads during the hold change nothing of that.
    #[test]
    fn a_hold_ends_with_the_count_begun_again() {
        let mut note = NONE;
        for frame in 0..3 {
            note = written(note, frame, 3, 10).0;
        }
        assert!(note.volatile(12) && !note.volatile(13));
        for frame in 3..13 {
            let (next, barred) = read(note, frame, PAGE, 3, 600);
            assert!(!barred && next.volatile(frame));
            note = next;
        }
        let (probed, became) = written(note, 13, 3, 10);
        assert_eq!(became, Became::Probed);
        assert_eq!(probed.streak, 0);
        // (Told written again in the probe's frame: nothing.)
        assert_eq!(written(probed, 13, 3, 10), (probed, Became::Same));
        let (one, became) = written(probed, 14, 3, 10);
        assert_eq!((one.streak, became), (1, Became::Same));
        let (two, _) = written(one, 15, 3, 10);
        let (again, became) = written(two, 16, 3, 10);
        assert_eq!(became, Became::Volatile);
        assert!(again.volatile(16) && again.volatile(26) && !again.volatile(27));
        // Not written for a while after the probe: an ordinary page.
        let (late, became) = written(one, 40, 3, 10);
        assert_eq!((late.streak, became), (1, Became::Same));
    }

    /// Asked about during a hold (its block was published): the hold runs
    /// its time whatever the answer.
    #[test]
    fn an_asking_during_a_hold_changes_nothing() {
        let mut note = NONE;
        for frame in 0..3 {
            note = written(note, frame, 3, 10).0;
        }
        for frame in 3..13 {
            assert_eq!(written(note, frame, 3, 10), (note, Became::Same));
        }
        assert_eq!(written(note, 13, 3, 10).1, Became::Probed);
    }

    /// With one frame asked for: volatile at the first written frame, and
    /// still asked about after a hold, a frame later volatile again.
    #[test]
    fn after_one_frame_still_probes() {
        let (note, became) = written(NONE, 5, 1, 4);
        assert_eq!(became, Became::Volatile);
        let (probed, became) = written(note, 10, 1, 4);
        assert_eq!(became, Became::Probed);
        assert!(!probed.volatile(10));
        assert_eq!(written(probed, 11, 1, 4).1, Became::Volatile);
    }

    /// Read whole more than three times in one frame, a page is barred: not
    /// volatile, and found written it stays an ordinary page until the bar
    /// is over, then it is counted from nothing. Short reads, or three whole
    /// ones a frame, bar nothing.
    #[test]
    fn a_page_read_too_much_in_a_frame_is_barred() {
        let mut note = NONE;
        for frame in 0..3 {
            note = written(note, frame, 3, 60).0;
        }
        // Three whole reads a frame, frame after frame.
        let mut calm = note;
        for frame in 3..20 {
            for _ in 0..3 {
                let (next, barred) = read(calm, frame, PAGE, 3, 100);
                assert!(!barred);
                calm = next;
            }
        }
        assert!(calm.volatile(20));
        // Forty reads of 300 bytes in a frame.
        let mut short = note;
        for _ in 0..40 {
            let (next, barred) = read(short, 5, 300, 3, 100);
            assert!(!barred);
            short = next;
        }
        // A fourth whole read in the frame.
        let mut much = note;
        for n in 0..4 {
            let (next, barred) = read(much, 7, PAGE, 3, 100);
            assert_eq!(barred, n == 3);
            much = next;
        }
        assert!(!much.volatile(7) && much.barred(7) && much.barred(107) && !much.barred(108));
        for frame in 8..108 {
            assert_eq!(written(much, frame, 3, 60), (much, Became::Same));
        }
        let (over, became) = written(much, 108, 3, 60);
        assert_eq!((over.streak, became), (1, Became::Same));
        let (over, _) = written(over, 109, 3, 60);
        assert_eq!(written(over, 110, 3, 60).1, Became::Volatile);
    }
}
