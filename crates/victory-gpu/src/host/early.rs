//! Submissions prepared ahead (`VICTORY_PREP_AHEAD=1`; off by default): while
//! the thread that serves the line of submissions (`crate::queue::behind`)
//! prepares and sends one submission, threads of ours bring the host copies
//! that the next ones in the line refresh up to date, so that at their turn
//! most of those refreshes find nothing new.
//!
//! Why: the title's main thread waits for fences whose signals stand in the
//! line behind that one thread's preparing, ~55 ms in runs 84-87, and the
//! refreshes of host copies were 10-14 ms a frame of it. A refresh reads
//! title memory and writes the copy; done earlier it is done the same way,
//! and the write watch tells what was written after it.
//!
//! What runs ahead: for the first submissions in the line ([`depth`] of each
//! queue), per host copy the span of all their refreshes, in pieces of
//! [`PIECE`], each looked at ([`Shadow::nothing_new`]) and, where something
//! changed, refreshed ([`Shadow::update`]). Nothing else: the submission's
//! own asking of the write watch, its steps (copies, fills, the title's
//! buffer copies, textures), its declarations of what shaders write, the
//! snapshots and what goes to copies in the card's memory stay where they
//! were, on the thread that sends it, in order.
//!
//! Why that is right:
//!
//! - A refresh notes per page the write-watch asking after which it took the
//!   page. Whatever writes the page later (the title, our own steps of an
//!   earlier submission, what flights land) is found by a later asking with a
//!   higher number, and the refresh at the submission's turn copies the page
//!   again. A refresh ahead is a refresh like the ones the title's own
//!   threads and the submitting thread already make at any time; at the
//!   submission's turn everything is asked and looked at as before.
//! - The title wrote what a submission reads before it submitted it, and the
//!   lists in the line were submitted before a refresh ahead of them begins.
//!   What a copy holds after a refresh ahead is never older than what its
//!   submission needs. (An earlier submission still being prepared, or on
//!   the card, may read bytes the title wrote after submitting it, in ranges
//!   it only reads: as it may now with the next submission's refreshes, which
//!   come while it is on the card.)
//! - What shaders may be writing is never written: [`Shadow::update`] copies
//!   around the ranges of flights in the air and of the submission being
//!   prepared (`pending`), as it does for the submitting thread. A range is
//!   declared written ([`Shadow::writing`], which takes its snapshot) only
//!   once no refresh ahead is under way on that copy, and from then on none
//!   begins on it until the submission is sent ([`claim`], [`Claims`]): a
//!   refresh ahead looks at what is declared when it begins.
//! - A refresh ahead copies at most [`PIECE`] at a time: no piece is long
//!   enough for the copy to spread its work over the threads the submitting
//!   thread's refreshes use (`crate::shadow::wide_each`), and no copy's lock
//!   is held for long.
//! - It never changes the write watch's standing asking for the submission
//!   being prepared (`crate::watch::ask_once`): it only asks, through the
//!   refresh, about ranges that asking does not hold, as any refresh does. No
//!   piece begins while the submitting thread asks the kernel for a whole
//!   submission ([`asking`]), which would otherwise wait for every range held
//!   by another thread.
//!
//! Why it measured neutral in the city (run 122, paired phases +0.6 ms; the
//! frame lines of `victory-nvidia-20261130-081745.log`, 275 frames on, 262
//! off): the submitting thread's refreshes went from 14.0 to 12.7 ms a frame,
//! its copies in the card's memory from 19.6 to 21.1, the rest the same
//! (70.4 against 69.2 ms in its submissions).
//!
//! - Work redone: 40-58 MB a frame were copied ahead (16-25 ms on its two
//!   threads), and at their turn the submitting thread copied 43-65 MB again
//!   of the same copies (21-41 ms in 230-340 refreshes). A piece was the
//!   span of all a submission's refreshes of a copy (from the lowest to the
//!   highest), title data of other submissions between them, which the title
//!   goes on writing; and pieces were taken whenever the line moved, often
//!   before the submissions in front had done their own steps (the title's
//!   buffer copies, fills) and before flights landed, which write the same
//!   pages again.
//! - Starved and late: 2 submissions of each queue were looked at while the
//!   line held 13 on average (up to 45), so about 20 of 39 a frame; 3,000-3,800
//!   pieces a frame were left because the submitting thread was there first.
//! - Overhead and contention: 141-163 looks at the line a frame (a poke on
//!   every move and every 4 ms), 2 ms a frame under the line's lock (47 ms in
//!   one frame); some 16,000 pieces a frame only found current; the copying
//!   ahead took memory bandwidth and cores from the card's memory copies.
//! - The submitting thread still did everything of its own: the asking of
//!   the whole spans, the look at all 8,100 refreshes a frame (7,000 of them
//!   known to copy nothing), the steps and the copies in the card's memory.
//!
//! # The next submissions, beside the submitting thread (`VICTORY_PREP_NEXT`)
//!
//! `VICTORY_PREP_NEXT=1` (off by default; A/B-able) makes the same threads a
//! stage of a pipeline instead: the moment the submission being prepared has
//! done everything of its own that writes bytes the next one reads (its
//! refreshes, its steps, its fills: after its last flush, [`kick`]), while it
//! goes on with the ordered rest (snapshots, what is declared written, the
//! copies in the card's memory, the heaps' records, recording and sending,
//! the bookkeeping after it) and while the next one is planned and waits for
//! flights, the threads bring up to date what the next submission of each
//! queue in the line ([`next_depth`]) reads, so that at its turn its
//! refreshes find most of it current and copy nothing.
//!
//! What is brought up to date is not the span of all of a copy's refreshes
//! but the ranges the submission reads itself ([`next_ranges`]): its
//! refreshes before it first gives the copy to shaders, joined where less
//! than [`next_gap`] lies between them, widened to whole pages inside that
//! span (a page taken in part is copied again at the next refresh, a whole
//! one is noted). Those bytes are the submission's: the title wrote them
//! before it submitted it and does not write them again before its fence;
//! what is written between them is other submissions' data, which the title
//! goes on writing. So far less is redone at the turn than with the spans.
//! (Nothing rests on that: if the title, a step or a flight writes them
//! after all, the turn finds it and copies it, as before.)
//!
//! It is right for the reasons above: a piece is a refresh like any other,
//! after which the write watch finds whatever writes the pages later (the
//! title, steps of the submissions still in front, flights that land), and
//! the submission's own refreshes at its turn ask and look as before; claims
//! and the asking keep pieces off what shaders are given and off a whole
//! submission's asking; a piece of a submission the submitting thread has
//! reached is left to it ([`Outcome::Late`]). Nothing of the order changes:
//! the submitting thread alone does every step, declaration and send, in the
//! line's order.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::{ByCopy, HostList, Step};
use crate::shadow::Shadow;

/// The most of a copy one refresh ahead takes at a time: less than the
/// length from which a refresh spreads its copying over other threads
/// (`Shadow::take_all`, 1 MiB), a multiple of the write watch's page.
const PIECE: usize = 512 << 10;

/// Whether submissions are prepared ahead now (`VICTORY_PREP_AHEAD=1`; with
/// `VICTORY_AB` naming it, diagnostics builds, on and off while the title
/// runs).
pub(crate) fn on() -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_PREP_AHEAD") {
        return on && usable();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PREP_AHEAD")) && usable()
}

/// Whether the next submissions' bytes are prepared beside the submitting
/// thread now (`VICTORY_PREP_NEXT=1`; with `VICTORY_AB` naming it, on and off
/// while the title runs: what is to do is dropped at once when it goes off).
pub(crate) fn next_on() -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_PREP_NEXT") {
        return on && usable();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PREP_NEXT")) && usable()
}

/// Whether `switch` may be on at some time of this run.
fn maybe(switch: &str) -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if crate::ab::bit(switch).is_some() {
        return true;
    }
    crate::switch::on(switch)
}

/// Whether it may be on at some time of this run: the threads are made, and
/// the submitting thread tells them what it gives to shaders ([`claim`]).
pub(crate) fn wanted() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| (maybe("VICTORY_PREP_AHEAD") || maybe("VICTORY_PREP_NEXT")) && usable())
}

/// Whether the next submissions may be prepared at some time of this run.
fn next_wanted() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| maybe("VICTORY_PREP_NEXT") && usable())
}

/// How many submissions of each queue are prepared next at each [`kick`]
/// (`VICTORY_PREP_NEXT_DEPTH`, 1 unless given, 1 to 4).
fn next_depth() -> usize {
    static DEPTH: OnceLock<usize> = OnceLock::new();
    *DEPTH.get_or_init(|| number("VICTORY_PREP_NEXT_DEPTH").unwrap_or(1).clamp(1, 4))
}

/// The most that may lie between two ranges a submission reads for both to
/// be brought up to date as one (`VICTORY_PREP_NEXT_GAP_KB`, 64 unless given).
fn next_gap() -> usize {
    static GAP: OnceLock<usize> = OnceLock::new();
    *GAP.get_or_init(|| number("VICTORY_PREP_NEXT_GAP_KB").unwrap_or(64).min(1 << 20) << 10)
}

/// Not with the diagnostic that checks every refresh against what the card
/// holds (`crate::host::upcheck`): it notes each change as made by the
/// submission being prepared.
fn usable() -> bool {
    !super::upcheck::on() && !FAILED.load(Relaxed)
}

/// How many submissions of each queue are prepared ahead
/// (`VICTORY_PREP_AHEAD_DEPTH`, 2 unless given, 1 to 8).
fn depth() -> usize {
    static DEPTH: OnceLock<usize> = OnceLock::new();
    *DEPTH.get_or_init(|| number("VICTORY_PREP_AHEAD_DEPTH").unwrap_or(2).clamp(1, 8))
}

/// How many threads prepare ahead (`VICTORY_PREP_AHEAD_THREADS`, 2 unless
/// given, 1 to 8), or next (`VICTORY_PREP_NEXT_THREADS`, 3 unless given):
/// the more of the two when both may be on.
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let ahead = number("VICTORY_PREP_AHEAD_THREADS").unwrap_or(2);
        let next = if next_wanted() { number("VICTORY_PREP_NEXT_THREADS").unwrap_or(3) } else { 0 };
        ahead.max(next).clamp(1, 8)
    })
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// Gives each of the first `most` submissions of each queue in the line, in
/// the line's order, with its entry's number and its host lists in the
/// order they run, to the function; under the line's lock, so that nothing
/// takes an entry out or detaches its lists meanwhile
/// (`crate::queue::behind`).
pub(crate) type Gather = fn(usize, &mut dyn FnMut(u64, &[&HostList]));

/// The number below which every entry of the line was taken out to be done.
pub(crate) type Taken = fn() -> u64;

/// A piece of a copy to bring up to date, for the entry of the line
/// numbered `number`.
struct Item {
    number: u64,
    shadow: Arc<Shadow>,
    from: usize,
    to: usize,
    /// For the next submissions ([`next_on`]), not ahead.
    next: bool,
}

/// What the threads have to do.
struct Work {
    todo: VecDeque<Item>,
    /// The entries whose pieces were found, by number.
    seen: Vec<u64>,
    /// Moves of the line told ([`poke`]), and the last of them a look at
    /// the line began after.
    poked: u64,
    looked: u64,
    /// A thread is looking at the line.
    looking: bool,
    /// The same for [`kick`]: kicks told, the last a look began after, and
    /// the entries prepared next, by number.
    kicked: u64,
    kick_looked: u64,
    next_seen: Vec<u64>,
}

static WORK: Mutex<Work> = Mutex::new(Work {
    todo: VecDeque::new(),
    seen: Vec::new(),
    poked: 0,
    looked: 0,
    looking: false,
    kicked: 0,
    kick_looked: 0,
    next_seen: Vec::new(),
});
static MORE: Condvar = Condvar::new();

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The threads are there.
static STARTED: AtomicBool = AtomicBool::new(false);

/// Makes the threads, once (with [`wanted`]).
pub(crate) fn start(gather: Gather, taken: Taken) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !wanted() {
        return;
    }
    ONCE.call_once(|| {
        let mut made = 0;
        for i in 0..threads() {
            let spawned = std::thread::Builder::new().name(format!("victory-ahead-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-ahead");
                serve(gather, taken)
            });
            match spawned {
                Ok(_) => made += 1,
                Err(e) => tracing::warn!(error = %e, "a thread to prepare submissions ahead could not be made"),
            }
        }
        if made > 0 {
            STARTED.store(true, Relaxed);
            tracing::info!(
                threads = made,
                depth = depth(),
                next_depth = next_depth(),
                ahead = on(),
                next = next_on(),
                "submissions are prepared on threads of ours: the host copies the next ones in the line refresh are \
                 brought up to date before their turn (VICTORY_PREP_AHEAD: ahead in the line; VICTORY_PREP_NEXT: the next \
                 ones, beside the submitting thread)"
            );
        }
    });
}

/// The line moved: entries were put in it, taken out, or translated.
pub(crate) fn poke() {
    if !STARTED.load(Relaxed) || !on() {
        return;
    }
    let mut work = held(&WORK);
    work.poked += 1;
    drop(work);
    MORE.notify_one();
}

/// The submission being prepared on this thread has done everything of its
/// own that writes bytes a later one reads (its refreshes, steps and fills):
/// the next ones in the line are prepared beside the rest of it
/// ([`next_on`]). Costs the submitting thread a lock and a wake.
pub(crate) fn kick() {
    if !STARTED.load(Relaxed) || !next_on() {
        return;
    }
    let mut work = held(&WORK);
    work.kicked += 1;
    drop(work);
    NEXT_STATS[N_KICKS].fetch_add(1, Relaxed);
    MORE.notify_one();
}

/// A thread's loop: pieces, one at a time, and a look at the line when there
/// are none and it moved.
fn serve(gather: Gather, taken: Taken) -> ! {
    loop {
        let item = next(gather, taken);
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| refresh(&GATE, &item, taken()))) {
            Ok(outcome) => count(outcome, item.next),
            Err(_) => give_up(),
        }
        let_go(item.shadow);
    }
}

/// A thread that prepares ahead panicked.
static FAILED: AtomicBool = AtomicBool::new(false);

/// Preparing ahead is off for the rest of the run: the submitting thread
/// does all of it, as without the switch.
fn give_up() {
    if !FAILED.swap(true, Relaxed) {
        tracing::warn!(
            "a thread that prepares submissions ahead panicked: VICTORY_PREP_AHEAD and VICTORY_PREP_NEXT are off for the rest of the run"
        );
    }
}

/// The next piece to do: of an entry the submitting thread has not reached.
fn next(gather: Gather, taken: Taken) -> Item {
    let mut work = held(&WORK);
    loop {
        let (ahead, next) = (on(), next_on());
        if ahead || next {
            let now = taken();
            // Those it reached first are left to it; those of a way that
            // went off are dropped.
            while work.todo.front().is_some_and(|i| i.number < now || !(if i.next { next } else { ahead })) {
                if let Some(item) = work.todo.pop_front() {
                    late(item.next);
                    let_go(item.shadow);
                }
            }
            if let Some(item) = work.todo.pop_front() {
                return item;
            }
            // The next ones first: they are due soonest.
            if next && !work.looking && work.kick_looked != work.kicked {
                work.looking = true;
                let kicked = work.kicked;
                work.next_seen.retain(|&n| n >= now);
                let seen = work.next_seen.clone();
                drop(work);
                let (items, numbers) = std::panic::catch_unwind(|| look_next(gather, taken, &seen)).unwrap_or_else(|_| {
                    give_up();
                    (Vec::new(), Vec::new())
                });
                work = held(&WORK);
                work.looking = false;
                work.kick_looked = kicked;
                work.next_seen.extend(numbers);
                // In front of anything ahead, in their order.
                for item in items.into_iter().rev() {
                    work.todo.push_front(item);
                }
                MORE.notify_all();
                continue;
            }
            if ahead && !work.looking && work.looked != work.poked {
                work.looking = true;
                let poked = work.poked;
                work.seen.retain(|&n| n >= now);
                let seen = work.seen.clone();
                drop(work);
                let (items, numbers) = std::panic::catch_unwind(|| look(gather, taken, &seen)).unwrap_or_else(|_| {
                    give_up();
                    (Vec::new(), Vec::new())
                });
                work = held(&WORK);
                work.looking = false;
                work.looked = poked;
                work.seen.extend(numbers);
                work.todo.extend(items);
                MORE.notify_all();
                continue;
            }
        } else if !work.todo.is_empty() {
            // Switched off: nothing is kept.
            for item in std::mem::take(&mut work.todo) {
                let_go(item.shadow);
            }
            work.seen.clear();
            work.next_seen.clear();
        }
        work = MORE.wait_timeout(work, Duration::from_millis(4)).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The pieces of the submissions in the line that `seen` does not hold, and
/// their numbers.
fn look(gather: Gather, taken: Taken, seen: &[u64]) -> (Vec<Item>, Vec<u64>) {
    let began = Instant::now();
    let (mut items, mut numbers) = (Vec::new(), Vec::new());
    let now = taken();
    gather(depth(), &mut |number, lists| {
        if number < now || seen.contains(&number) || numbers.contains(&number) {
            return;
        }
        numbers.push(number);
        pieces(number, lists, &mut items);
    });
    STATS[LOOKS].fetch_add(1, Relaxed);
    STATS[SUBMISSIONS].fetch_add(numbers.len() as u64, Relaxed);
    STATS[PIECES].fetch_add(items.len() as u64, Relaxed);
    STATS[LOOK_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    (items, numbers)
}

/// Per copy that `lists` refresh, the span of all their refreshes, cut to
/// the copy and into pieces of [`PIECE`] (as `Batch::copy_spans` finds it
/// for the submission's one asking). Not of copies that are title memory in
/// place, nor of memory that is not write-watched, which every refresh
/// copies whole anyway.
fn pieces(number: u64, lists: &[&HostList], out: &mut Vec<Item>) {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
    // (Most come several times on end.)
    let mut last = (0, 0);
    for list in lists {
        for step in &list.deferred().copies {
            let Step::Refresh(shadow, address, len) = step else {
                continue;
            };
            let (from, to) = (*address, *address + *len);
            let key = Arc::as_ptr(shadow) as usize;
            let i = if last.0 == key && key != 0 {
                last.1
            } else {
                *at.entry(key).or_insert_with(|| {
                    spans.push((shadow.clone(), from, to));
                    spans.len() - 1
                })
            };
            last = (key, i);
            let span = &mut spans[i];
            (span.1, span.2) = (span.1.min(from), span.2.max(to));
        }
    }
    for (shadow, from, to) in spans {
        if shadow.in_place() || shadow.unwatched() {
            continue;
        }
        let (start, size) = shadow.span();
        let (from, to) = (from.max(start as usize), to.min((start + size) as usize));
        out.extend(cut(from, to).map(|(from, to)| Item {
            number,
            shadow: shadow.clone(),
            from,
            to,
            next: false,
        }));
    }
}

/// `[from, to)` in pieces of at most [`PIECE`], cut on its lines.
fn cut(from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut at = from;
    std::iter::from_fn(move || {
        (at < to).then(|| {
            let next = ((at / PIECE + 1) * PIECE).min(to);
            let piece = (at, next);
            at = next;
            piece
        })
    })
}

/// A step of a submission, as [`next_ranges`] sees it: a refresh of copy
/// number `.0` (of those the walk met), from, to; or the copy is given to
/// shaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mark {
    Refresh(usize, usize, usize),
    Write(usize),
}

/// The pieces of the next submissions in the line ([`next_depth`] of each
/// queue) that `seen` does not hold, and their numbers. Under the line's
/// lock only the steps are read (the copies they name and their ranges);
/// the ranges are worked out after.
fn look_next(gather: Gather, taken: Taken, seen: &[u64]) -> (Vec<Item>, Vec<u64>) {
    let began = Instant::now();
    let now = taken();
    // Per submission: its number, the copies it names, its marks.
    let mut found: Vec<(u64, Vec<Arc<Shadow>>, Vec<Mark>)> = Vec::new();
    // (A submission whose lists are still being translated is not given:
    // it is looked at again at the next kick.)
    gather(next_depth(), &mut |number, lists| {
        if number < now || seen.contains(&number) || found.iter().any(|f| f.0 == number) {
            return;
        }
        let (copies, marks) = marks_of(lists);
        found.push((number, copies, marks));
    });
    let locked = began.elapsed();
    let gap = next_gap();
    let (mut items, mut numbers) = (Vec::new(), Vec::new());
    for (number, copies, marks) in found {
        numbers.push(number);
        for (i, from, to) in next_ranges(&marks, copies.len(), gap) {
            let shadow = &copies[i];
            if shadow.in_place() || shadow.unwatched() {
                continue;
            }
            let (start, size) = shadow.span();
            let (from, to) = (from.max(start as usize), to.min((start + size) as usize));
            items.extend(cut(from, to).map(|(from, to)| Item {
                number,
                shadow: shadow.clone(),
                from,
                to,
                next: true,
            }));
        }
    }
    NEXT_STATS[N_LOOKS].fetch_add(1, Relaxed);
    NEXT_STATS[N_SUBMISSIONS].fetch_add(numbers.len() as u64, Relaxed);
    NEXT_STATS[N_PIECES].fetch_add(items.len() as u64, Relaxed);
    NEXT_STATS[N_PIECE_BYTES].fetch_add(items.iter().map(|i| (i.to - i.from) as u64).sum(), Relaxed);
    NEXT_STATS[N_LOCKED_US].fetch_add(locked.as_micros() as u64, Relaxed);
    NEXT_STATS[N_LOOK_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    (items, numbers)
}

/// The copies `lists` name in their refreshes and gives to shaders, in the
/// order they first come, and the steps as [`Mark`]s.
fn marks_of(lists: &[&HostList]) -> (Vec<Arc<Shadow>>, Vec<Mark>) {
    let mut at: ByCopy<usize> = ByCopy::default();
    let (mut copies, mut marks): (Vec<Arc<Shadow>>, Vec<Mark>) = (Vec::new(), Vec::new());
    // (Most come several times on end.)
    let mut last = (0, 0);
    let mut index = |shadow: &Arc<Shadow>| {
        let key = Arc::as_ptr(shadow) as usize;
        if last.0 == key && key != 0 {
            return last.1;
        }
        let i = *at.entry(key).or_insert_with(|| {
            copies.push(shadow.clone());
            copies.len() - 1
        });
        last = (key, i);
        i
    };
    for list in lists {
        for step in &list.deferred().copies {
            match step {
                Step::Refresh(shadow, address, len) => marks.push(Mark::Refresh(index(shadow), *address, *address + *len)),
                Step::GpuWrite(shadow, ..) => marks.push(Mark::Write(index(shadow))),
                _ => {}
            }
        }
    }
    (copies, marks)
}

/// Per copy (its number among `copies`), the ranges the submission reads of
/// it to bring up to date next: its refreshes before it first gives the copy
/// to shaders (as at its turn, where the refreshes in front of its steps
/// stop there for that copy, the whole submission taken as one part, which
/// leaves out more, never less), joined where at most `gap` lies between
/// them, then widened to whole pages ([`crate::watch::PAGE`]) inside the
/// span from the first to the last of them, which its turn refreshes in
/// front of everything. In the order of the copies, each's ranges in
/// address order, none touching another.
fn next_ranges(marks: &[Mark], copies: usize, gap: usize) -> Vec<(usize, usize, usize)> {
    const PAGE: usize = crate::watch::PAGE;
    let mut ranges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); copies];
    let mut given = vec![false; copies];
    for mark in marks {
        match *mark {
            Mark::Refresh(i, from, to) if i < copies && !given[i] && from < to => ranges[i].push((from, to)),
            Mark::Write(i) if i < copies => given[i] = true,
            _ => {}
        }
    }
    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    for (i, mut ranges) in ranges.into_iter().enumerate() {
        if ranges.is_empty() {
            continue;
        }
        ranges.sort_unstable();
        let low = ranges[0].0;
        let high = ranges.iter().map(|r| r.1).max().unwrap_or(low);
        // Joined across small gaps.
        let mut joined: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for (from, to) in ranges {
            match joined.last_mut() {
                Some(last) if from <= last.1.saturating_add(gap) => last.1 = last.1.max(to),
                _ => joined.push((from, to)),
            }
        }
        // Whole pages, inside the span; joined again where they now meet.
        let first = out.len();
        for (from, to) in joined {
            let (from, to) = ((from / PAGE * PAGE).max(low), to.div_ceil(PAGE).saturating_mul(PAGE).min(high));
            if out.len() > first
                && let Some(last) = out.last_mut()
                && from <= last.2
            {
                last.2 = last.2.max(to);
            } else {
                out.push((i, from, to));
            }
        }
    }
    out
}

/// What became of a piece.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Outcome {
    /// The submitting thread reached its submission first, or the switch
    /// went off.
    Late,
    /// The submission being prepared gives the copy to its shaders.
    Claimed,
    /// Known to be as the title has it, with nothing asked.
    Current(Duration),
    /// Refreshed: the bytes copied (0: nothing was new after all).
    Copied(usize, Duration),
}

/// Brings `item` up to date, unless the entry it is for was reached
/// (`taken`) or its copy is claimed.
fn refresh(gate: &Gate, item: &Item, taken: u64) -> Outcome {
    if item.number < taken || !(if item.next { next_on() } else { on() }) {
        return Outcome::Late;
    }
    refresh_piece(gate, &item.shadow, item.from, item.to)
}

/// [`refresh`] of `[from, to)` of a copy, the switch and the line aside.
fn refresh_piece(gate: &Gate, shadow: &Arc<Shadow>, from: usize, to: usize) -> Outcome {
    let key = Arc::as_ptr(shadow) as usize;
    let Some(_busy) = gate.begin(key) else {
        return Outcome::Claimed;
    };
    let began = Instant::now();
    let _doing = crate::timeline::span("a copy's refresh ahead of its submission");
    if crate::watch::light() && shadow.nothing_new(from, to - from) {
        return Outcome::Current(began.elapsed());
    }
    let copied = shadow.update(from, to - from);
    if copied > 0 {
        held(&RECENT).insert(key, Instant::now());
    }
    Outcome::Copied(copied, began.elapsed())
}

fn count(outcome: Outcome, next: bool) {
    let us = |d: Duration| d.as_micros() as u64;
    if next {
        let at = match outcome {
            Outcome::Late => N_LATE,
            Outcome::Claimed => N_CLAIMED,
            Outcome::Current(took) => {
                NEXT_STATS[N_CURRENT_US].fetch_add(us(took), Relaxed);
                N_CURRENT
            }
            Outcome::Copied(0, took) => {
                NEXT_STATS[N_EMPTY_US].fetch_add(us(took), Relaxed);
                N_EMPTY
            }
            Outcome::Copied(bytes, took) => {
                NEXT_STATS[N_COPIED_BYTES].fetch_add(bytes as u64, Relaxed);
                NEXT_STATS[N_COPIED_US].fetch_add(us(took), Relaxed);
                N_COPIED
            }
        };
        NEXT_STATS[at].fetch_add(1, Relaxed);
        return;
    }
    match outcome {
        Outcome::Late => STATS[LATE].fetch_add(1, Relaxed),
        Outcome::Claimed => STATS[CLAIMED].fetch_add(1, Relaxed),
        Outcome::Current(took) => {
            STATS[CURRENT].fetch_add(1, Relaxed);
            STATS[CURRENT_US].fetch_add(us(took), Relaxed)
        }
        Outcome::Copied(0, took) => {
            STATS[EMPTY].fetch_add(1, Relaxed);
            STATS[EMPTY_US].fetch_add(us(took), Relaxed)
        }
        Outcome::Copied(bytes, took) => {
            STATS[COPIED].fetch_add(1, Relaxed);
            STATS[COPIED_BYTES].fetch_add(bytes as u64, Relaxed);
            STATS[COPIED_US].fetch_add(us(took), Relaxed)
        }
    };
}

/// A piece dropped before it began: its submission was reached, or its way
/// of preparing went off.
fn late(next: bool) {
    if next {
        NEXT_STATS[N_LATE].fetch_add(1, Relaxed);
    } else {
        STATS[LATE].fetch_add(1, Relaxed);
    }
}

/// Lets go of a copy: if ours is the last hold on it, once the submissions
/// running now are done, as the sweep lets go of copies.
fn let_go(shadow: Arc<Shadow>) {
    if Arc::strong_count(&shadow) == 1 {
        super::retire(shadow);
    }
}

/// Who works on which copy: the threads that prepare ahead, each on one
/// piece at a time (`busy`), and the submission being prepared, which keeps
/// them off the copies it gives to shaders (`claimed`, a count per copy by
/// address) and off all of them while it asks the kernel (`asking`).
struct Gate {
    state: Mutex<GateState>,
    moved: Condvar,
}

#[derive(Default)]
struct GateState {
    busy: Vec<usize>,
    claimed: ByCopy<u32>,
    asking: u32,
}

static GATE: Gate = Gate::new();

impl Gate {
    const fn new() -> Gate {
        Gate {
            state: Mutex::new(GateState {
                busy: Vec::new(),
                claimed: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
                asking: 0,
            }),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, GateState> {
        held(&self.state)
    }

    /// A thread that prepares ahead begins on the copy `key`: once nobody
    /// asks the kernel for a submission, and not if the copy is claimed.
    fn begin(&self, key: usize) -> Option<Busy<'_>> {
        let mut state = self.lock();
        while state.asking > 0 {
            state = self.moved.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner()).0;
        }
        if state.claimed.contains_key(&key) {
            return None;
        }
        state.busy.push(key);
        Some(Busy(self, key))
    }

    /// The submission being prepared takes the copy `key`: once no refresh
    /// ahead is under way on it. The microseconds waited.
    fn claim(&self, key: usize) -> u64 {
        let mut state = self.lock();
        let began = state.busy.contains(&key).then(Instant::now);
        while state.busy.contains(&key) {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        *state.claimed.entry(key).or_insert(0) += 1;
        began.map_or(0, |b| b.elapsed().as_micros() as u64)
    }

    /// Gives back the copies `keys` took.
    fn unclaim(&self, keys: impl Iterator<Item = usize>) {
        let mut state = self.lock();
        for key in keys {
            if let Some(n) = state.claimed.get_mut(&key) {
                *n -= 1;
                if *n == 0 {
                    state.claimed.remove(&key);
                }
            }
        }
    }

    fn asking_begins(&self) {
        self.lock().asking += 1;
    }

    fn asking_ends(&self) {
        let mut state = self.lock();
        state.asking -= 1;
        drop(state);
        self.moved.notify_all();
    }
}

/// A piece under way on a copy.
struct Busy<'a>(&'a Gate, usize);

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        if let Some(i) = state.busy.iter().position(|&k| k == self.1) {
            state.busy.swap_remove(i);
        }
        drop(state);
        self.0.moved.notify_all();
    }
}

thread_local! {
    /// The copies this thread's submission claimed, by address.
    static CLAIMED_HERE: std::cell::RefCell<ByCopy<()>> = std::cell::RefCell::new(ByCopy::default());
}

/// Before the submission being prepared on this thread gives a range of
/// `shadow` to its shaders (`Shadow::writing`) or puts bytes under them
/// (`Shadow::placed_copy`): no refresh ahead is under way on the copy, and
/// none begins on it until the submission is sent ([`Claims`]).
pub(crate) fn claim(shadow: &Shadow) {
    if !wanted() {
        return;
    }
    let key = std::ptr::from_ref(shadow) as usize;
    if CLAIMED_HERE.with_borrow(|c| c.contains_key(&key)) {
        return;
    }
    let waited = GATE.claim(key);
    CLAIMED_HERE.with_borrow_mut(|c| c.insert(key, ()));
    if waited > 0 {
        STATS[CLAIM_WAITS].fetch_add(1, Relaxed);
        STATS[CLAIM_WAIT_US].fetch_add(waited, Relaxed);
    }
}

/// Held while a submission is prepared and sent: what it claimed is given
/// back when it is dropped.
pub(crate) struct Claims(());

impl Claims {
    pub(crate) fn new() -> Claims {
        Claims(())
    }
}

impl Drop for Claims {
    fn drop(&mut self) {
        if !wanted() {
            return;
        }
        let keys: Vec<usize> = CLAIMED_HERE.with_borrow_mut(|c| c.drain().map(|(k, ())| k).collect());
        if !keys.is_empty() {
            GATE.unclaim(keys.into_iter());
        }
    }
}

/// `ask` (an asking of the kernel for a whole submission, which holds every
/// range): no refresh ahead begins meanwhile.
pub(crate) fn asking<T>(ask: impl FnOnce() -> T) -> T {
    if !wanted() {
        return ask();
    }
    GATE.asking_begins();
    let asked = ask();
    GATE.asking_ends();
    asked
}

/// Copies refreshed ahead lately, by address, and when.
static RECENT: Mutex<ByCopy<Instant>> = Mutex::new(std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()));

/// How long after a refresh ahead a refresh of the copy at its submission's
/// turn counts as its check.
const RECENT_FOR: Duration = Duration::from_millis(250);

/// The submitting thread's refresh of `shadow` copied `bytes` in `us`
/// microseconds: if the copy was refreshed ahead lately, counted as copied
/// again (what was written after the refresh ahead, and the ends of the
/// range that no refresh notes).
pub(crate) fn copied_again(shadow: &Shadow, bytes: usize, us: u64) {
    if !STARTED.load(Relaxed) || bytes == 0 {
        return;
    }
    let key = std::ptr::from_ref(shadow) as usize;
    if held(&RECENT).get(&key).is_some_and(|at| at.elapsed() < RECENT_FOR) {
        STATS[AGAIN].fetch_add(1, Relaxed);
        STATS[AGAIN_BYTES].fetch_add(bytes as u64, Relaxed);
        STATS[AGAIN_US].fetch_add(us, Relaxed);
    }
}

/// Since the last frame line: looks at the line, the submissions and pieces
/// they found and the microseconds they took under the line's lock; pieces
/// left because the submitting thread was there first, or claimed; found
/// current (and the microseconds); refreshed with nothing to copy (and the
/// microseconds); refreshed with something to copy, the bytes and the
/// microseconds; the submitting thread's refreshes of copies refreshed
/// ahead lately that copied something, their bytes and microseconds; its
/// waits for a refresh ahead before it gave a copy to shaders, and their
/// microseconds.
static STATS: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];
const LOOKS: usize = 0;
const SUBMISSIONS: usize = 1;
const PIECES: usize = 2;
const LOOK_US: usize = 3;
const LATE: usize = 4;
const CLAIMED: usize = 5;
const CURRENT: usize = 6;
const CURRENT_US: usize = 7;
const EMPTY: usize = 8;
const EMPTY_US: usize = 9;
const COPIED: usize = 10;
const COPIED_BYTES: usize = 11;
const COPIED_US: usize = 12;
const AGAIN: usize = 13;
const AGAIN_BYTES: usize = 14;
const AGAIN_US: usize = 15;
const CLAIM_WAITS: usize = 16;
const CLAIM_WAIT_US: usize = 17;

/// Since the last frame line, for the next submissions ([`next_on`]): kicks;
/// looks at the line, the submissions and pieces they found, the bytes of
/// those, the microseconds under the line's lock and in all; pieces left to
/// the submitting thread, claimed, found current (and the microseconds),
/// refreshed with nothing new (and the microseconds), refreshed with
/// something new, the bytes and the microseconds.
static NEXT_STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
const N_KICKS: usize = 0;
const N_LOOKS: usize = 1;
const N_SUBMISSIONS: usize = 2;
const N_PIECES: usize = 3;
const N_PIECE_BYTES: usize = 4;
const N_LOCKED_US: usize = 5;
const N_LOOK_US: usize = 6;
const N_LATE: usize = 7;
const N_CLAIMED: usize = 8;
const N_CURRENT: usize = 9;
const N_CURRENT_US: usize = 10;
const N_EMPTY: usize = 11;
const N_EMPTY_US: usize = 12;
const N_COPIED: usize = 13;
const N_COPIED_BYTES: usize = 14;
const N_COPIED_US: usize = 15;

/// Since the last frame line, of the thread that serves the line of
/// submissions (`crate::queue::behind`), which does them one at a time:
/// microseconds of its work on the line's entries, of those on submissions,
/// and the submissions (entries that run; joined ones count once).
static SERIAL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const S_WORK_US: usize = 0;
const S_RUNS_US: usize = 1;
const S_RUNS: usize = 2;

/// The thread that serves the line did an entry in `us` microseconds; `run`:
/// a submission.
pub(crate) fn serial(us: u64, run: bool) {
    SERIAL[S_WORK_US].fetch_add(us, Relaxed);
    if run {
        SERIAL[S_RUNS_US].fetch_add(us, Relaxed);
        SERIAL[S_RUNS].fetch_add(1, Relaxed);
    }
}

/// For the frame-rate line: the submitting thread's own serial time, and
/// with [`next_wanted`] what was prepared beside it; `again`: the bytes,
/// microseconds and refreshes of its copying again at their turn.
fn serial_line(frames: f64, again: [f64; 3]) {
    let s: Vec<f64> = SERIAL.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    if s[S_WORK_US] == 0.0 {
        return;
    }
    let ms = |us: f64| us / 1000.0 / frames;
    let head = format!(
        "the submitting thread per frame (one submission at a time): {:.1} ms working on the line's entries, {:.1} ms of it          in {:.1} submissions",
        ms(s[S_WORK_US]),
        ms(s[S_RUNS_US]),
        s[S_RUNS] / frames
    );
    if !STARTED.load(Relaxed) || !next_wanted() {
        tracing::info!("{head} (VICTORY_PREP_NEXT off)");
        return;
    }
    let n: Vec<f64> = NEXT_STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let per = |i: usize| n[i] / frames;
    let nms = |i: usize| ms(n[i]);
    let mb = |v: f64| v / (1 << 20) as f64 / frames;
    tracing::info!(
        "{head}; the next submissions' bytes prepared beside it (VICTORY_PREP_NEXT {}, {} threads, {} of each queue, joined          across {} KB): {:.1} kicks, {:.1} submissions in {:.1} looks ({:.2} ms under the line's lock, {:.2} in all), {:.0}          pieces ({:.2} MB): {:.0} found current ({:.1} ms), {:.0} refreshed with something new ({:.2} MB in {:.1} ms), {:.0}          with nothing new ({:.1} ms), {:.0} left to the submitting thread, which was there first, {:.0} left because the          submission being prepared gives the copy to its shaders; at their turn the submitting thread copied {:.2} MB again of          copies refreshed beside or ahead ({:.1} ms in {:.1} refreshes)",
        if next_on() { "on" } else { "off now" },
        threads(),
        next_depth(),
        next_gap() >> 10,
        per(N_KICKS),
        per(N_SUBMISSIONS),
        per(N_LOOKS),
        nms(N_LOCKED_US),
        nms(N_LOOK_US),
        per(N_PIECES),
        mb(n[N_PIECE_BYTES]),
        per(N_CURRENT),
        nms(N_CURRENT_US),
        per(N_COPIED),
        mb(n[N_COPIED_BYTES]),
        nms(N_COPIED_US),
        per(N_EMPTY),
        nms(N_EMPTY_US),
        per(N_LATE),
        per(N_CLAIMED),
        mb(again[0]),
        ms(again[1]),
        again[2] / frames,
    );
}

/// For the frame-rate line: the submitting thread's serial time, and what
/// was done ahead and beside it, per frame.
pub(crate) fn line(frames: f64) {
    let s: Vec<f64> = if STARTED.load(Relaxed) {
        STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect()
    } else {
        vec![0.0; STATS.len()]
    };
    serial_line(frames, [s[AGAIN_BYTES], s[AGAIN_US], s[AGAIN]]);
    if !STARTED.load(Relaxed) {
        return;
    }
    held(&RECENT).retain(|_, at| at.elapsed() < RECENT_FOR);
    if !maybe("VICTORY_PREP_AHEAD") {
        return;
    }
    let per = |i: usize| s[i] / frames;
    let ms = |i: usize| s[i] / 1000.0 / frames;
    let mb = |i: usize| s[i] / (1 << 20) as f64 / frames;
    // What the submitting thread did not have to copy: the copying done
    // ahead, less what it copied again of the same copies. (Its own
    // refreshes run on several threads: compare the "preparing per frame"
    // line's refreshes with the switch on and off for the time it saved.)
    let saved = (ms(COPIED_US) - ms(AGAIN_US)).max(0.0);
    tracing::info!(
        "preparing ahead per frame (VICTORY_PREP_AHEAD {}, {} threads, {} submissions of each queue ahead): {:.1} submissions \
         looked at in {:.1} looks ({:.2} ms under the line's lock), {:.0} pieces of copies: {:.0} found current ({:.1} ms), {:.0} \
         refreshed with something new ({:.2} MB in {:.1} ms), {:.0} with nothing new ({:.1} ms), {:.0} left to the submitting \
         thread, which was there first, {:.0} left because the submission being prepared gives the copy to its shaders; at their \
         turn the submitting thread copied {:.2} MB again of copies refreshed ahead ({:.1} ms in {:.0} refreshes, written since \
         or at the ends of ranges), and waited {:.2} ms in {:.1} waits for a refresh ahead before giving a copy to shaders; \
         copying taken off the submitting thread, about {saved:.1} ms",
        if on() { "on" } else { "off" },
        threads(),
        depth(),
        per(SUBMISSIONS),
        per(LOOKS),
        ms(LOOK_US),
        per(PIECES),
        per(CURRENT),
        ms(CURRENT_US),
        per(COPIED),
        mb(COPIED_BYTES),
        ms(COPIED_US),
        per(EMPTY),
        ms(EMPTY_US),
        per(LATE),
        per(CLAIMED),
        mb(AGAIN_BYTES),
        ms(AGAIN_US),
        per(AGAIN),
        ms(CLAIM_WAIT_US),
        per(CLAIM_WAITS),
    );
}

/// Whether the switch is on now, for the "preparing per frame" line.
pub(crate) fn said() -> &'static str {
    match (STARTED.load(Relaxed), on()) {
        (false, _) => "off",
        (true, true) => "on",
        (true, false) => "off now",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

    const PAGE: usize = 64 << 10;
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// Write-watched title memory for a test, written once whole.
    fn title(len: usize) -> usize {
        // SAFETY: a plain allocation, never given back (copies of it stay
        // known to the write watch).
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        // SAFETY: the test's own memory.
        unsafe { std::ptr::write_bytes(at as *mut u8, 1, len) };
        at
    }

    fn memory(len: usize) -> *mut u8 {
        // SAFETY: a plain allocation.
        unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast() }
    }

    fn byte(at: usize) -> u8 {
        // SAFETY: the test's own memory.
        unsafe { (at as *const u8).read_volatile() }
    }

    fn write(at: usize, value: u8) {
        // SAFETY: the test's own memory.
        unsafe { (at as *mut u8).write_volatile(value) };
    }

    /// A refresh ahead copies the title's bytes; one the title writes after
    /// it is found at the submission's turn and copied again, and only that.
    #[test]
    fn what_is_written_after_a_refresh_ahead_is_copied_at_its_turn() {
        let gate = Gate::new();
        let region = title(8 * PAGE);
        let data = memory(8 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (8 * PAGE) as u64, false);
        // Ahead: never taken, so all of it.
        let ahead = refresh_piece(&gate, &copy, region, region + 8 * PAGE);
        assert!(matches!(ahead, Outcome::Copied(n, _) if n == 8 * PAGE), "{ahead:?}");
        let held = |offset: usize| unsafe { data.add(offset).read_volatile() };
        assert_eq!(held(3 * PAGE + 5), 1);
        // The title writes after it (its next frame's data).
        write(region + 2 * PAGE + 100, 7);
        // At the submission's turn, as the submitting thread refreshes: the
        // 4 KiB the kernel names, no more.
        assert_eq!(copy.update(region, 8 * PAGE), 4096);
        assert_eq!(held(2 * PAGE + 100), 7);
        // Nothing written since: nothing to copy.
        assert_eq!(copy.update(region, 8 * PAGE), 0);
        // Ahead again with nothing written: nothing copied either.
        let ahead = refresh_piece(&gate, &copy, region, region + 8 * PAGE);
        assert!(matches!(ahead, Outcome::Current(_) | Outcome::Copied(0, _)), "{ahead:?}");
        // Written after a refresh ahead that found it current, once more.
        write(region + 6 * PAGE + 9, 8);
        let ahead = refresh_piece(&gate, &copy, region, region + 8 * PAGE);
        assert!(matches!(ahead, Outcome::Copied(4096, _)), "{ahead:?}");
        write(region + 6 * PAGE + 10, 9);
        assert_eq!(copy.update(region, 8 * PAGE), 4096);
        assert_eq!((held(6 * PAGE + 9), held(6 * PAGE + 10)), (8, 9));
        assert_eq!(byte(region + 6 * PAGE + 10), 9);
    }

    /// What shaders may be writing is left as it is; a claimed copy is not
    /// touched at all, until it is given back.
    #[test]
    fn a_refresh_ahead_keeps_off_what_shaders_write() {
        let gate = Gate::new();
        let region = title(4 * PAGE);
        let data = memory(4 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (4 * PAGE) as u64, false);
        assert!(matches!(refresh_piece(&gate, &copy, region, region + 4 * PAGE), Outcome::Copied(..)));
        // Shaders of a flight write the second page of the copy, and the
        // title writes both its first and second pages meanwhile.
        copy.writing(region + PAGE, PAGE);
        write(region + PAGE + 3, 5);
        write(region + 3, 6);
        let ahead = refresh_piece(&gate, &copy, region, region + 4 * PAGE);
        assert!(matches!(ahead, Outcome::Copied(4096, _)), "{ahead:?}");
        let held = |offset: usize| unsafe { data.add(offset).read_volatile() };
        assert_eq!((held(3), held(PAGE + 3)), (6, 1), "the first page taken, the shaders' left");
        // Claimed by the submission being prepared: not even looked at.
        let key = Arc::as_ptr(&copy) as usize;
        gate.claim(key);
        write(region + 2 * PAGE, 4);
        assert_eq!(refresh_piece(&gate, &copy, region, region + 4 * PAGE), Outcome::Claimed);
        assert_eq!(held(2 * PAGE), 1);
        gate.unclaim([key].into_iter());
        assert!(matches!(refresh_piece(&gate, &copy, region + 2 * PAGE, region + 3 * PAGE), Outcome::Copied(4096, _)));
        assert_eq!(held(2 * PAGE), 4);
    }

    /// A claim waits for the refresh ahead under way on its copy, and none
    /// begins on it after; a submission's asking holds back new pieces.
    #[test]
    fn a_claim_waits_for_the_piece_under_way() {
        let gate: &'static Gate = Box::leak(Box::new(Gate::new()));
        let done = Arc::new(AtomicBool::new(false));
        let (begun, wait) = std::sync::mpsc::channel();
        let helper = {
            let done = done.clone();
            std::thread::spawn(move || {
                let busy = gate.begin(1).expect("not claimed");
                begun.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(30));
                done.store(true, Relaxed);
                drop(busy);
            })
        };
        wait.recv().unwrap();
        gate.claim(1);
        assert!(done.load(Relaxed), "the claim came back before the piece was done");
        assert!(gate.begin(1).is_none());
        // Another copy is free.
        assert!(gate.begin(2).is_some());
        helper.join().unwrap();
        gate.unclaim([1].into_iter());
        assert!(gate.begin(1).is_some());
        // While a submission asks the kernel nothing begins.
        gate.asking_begins();
        let started = Arc::new(AtomicBool::new(false));
        let waiter = {
            let started = started.clone();
            std::thread::spawn(move || {
                let _busy = gate.begin(3);
                started.store(true, Relaxed);
            })
        };
        std::thread::sleep(Duration::from_millis(20));
        assert!(!started.load(Relaxed));
        gate.asking_ends();
        waiter.join().unwrap();
        assert!(started.load(Relaxed));
    }

    /// Pieces are cut on the piece's lines, end to end, none longer than a
    /// piece.
    #[test]
    fn spans_are_cut_on_the_pieces_lines() {
        let from = 5 * PIECE - PAGE;
        let pieces: Vec<(usize, usize)> = cut(from, from + 2 * PIECE + 3).collect();
        assert_eq!(pieces, [(from, 5 * PIECE), (5 * PIECE, 6 * PIECE), (6 * PIECE, from + 2 * PIECE + 3)]);
        assert_eq!(cut(PIECE, PIECE).count(), 0);
        assert_eq!(cut(7, 9).collect::<Vec<_>>(), [(7, 9)]);
    }

    /// What is brought up to date next is what the submission reads: its
    /// refreshes before it gives the copy to shaders, joined across small
    /// gaps, widened to whole pages inside the span of them; not the data
    /// between ranges far apart, and nothing refreshed after a shader write
    /// (that the submission orders after its shaders).
    #[test]
    fn the_next_ones_ranges_are_what_they_read() {
        use Mark::{Refresh, Write};
        let gap = 64 << 10;
        let marks = [
            // Copy 0: two reads close together, one far off.
            Refresh(0, 10, 20),
            Refresh(0, 30 << 10, (30 << 10) + 8),
            Refresh(0, 5 * PAGE + 100, 5 * PAGE + 200),
            // Copy 1: read, given to shaders, read again (left out).
            Refresh(1, 2 * PAGE + 4, 2 * PAGE + 8),
            Write(1),
            Refresh(1, 9 * PAGE, 10 * PAGE),
            // Copy 2: given to shaders before any read: nothing.
            Write(2),
            Refresh(2, 0, PAGE),
            // Copy 3: reads that meet once widened, out of order.
            Refresh(3, 3 * PAGE + 5, 3 * PAGE + 9),
            Refresh(3, PAGE + 7, PAGE + 9),
            Refresh(3, 2 * PAGE + (PAGE - 3), 3 * PAGE + 1),
        ];
        let found = next_ranges(&marks, 4, gap);
        assert_eq!(
            found,
            [
                // Widened to the page, but not before the first read.
                (0, 10, PAGE),
                // Not past the last read.
                (0, 5 * PAGE, 5 * PAGE + 200),
                (1, 2 * PAGE + 4, 2 * PAGE + 8),
                (3, PAGE + 7, 3 * PAGE + 9),
            ]
        );
        // With no gap allowed, copy 0's first two stay apart until widened
        // into the same page.
        assert_eq!(next_ranges(&marks[..2], 1, 0), [(0, 10, (30 << 10) + 8)]);
        // Copies out of reach are passed over.
        assert!(next_ranges(&[Refresh(7, 0, 9)], 1, gap).is_empty());
    }

    /// A submission the submitting thread reached, or one already prepared,
    /// is not prepared next (a line of entries 5, 6 (twice: two queues may
    /// not give the same, but a look must not take it twice) and 9, entries
    /// below 6 taken out to be done).
    #[test]
    fn the_next_ones_are_those_not_reached_nor_seen() {
        fn line(_most: usize, each: &mut dyn FnMut(u64, &[&HostList])) {
            each(5, &[]);
            each(6, &[]);
            each(6, &[]);
            each(9, &[]);
        }
        fn taken() -> u64 {
            6
        }
        let (items, numbers) = look_next(line, taken, &[]);
        assert!(items.is_empty());
        assert_eq!(numbers, [6, 9]);
        let (_, numbers) = look_next(line, taken, &[9]);
        assert_eq!(numbers, [6]);
    }

    /// The submission's own bytes, brought up to date beside the one before
    /// it, are not copied again at its turn; whatever is written after that
    /// (by the title in the same pages, by steps in front of it, by flights
    /// that land) is, and its copy then holds what title memory holds.
    #[test]
    fn bytes_prepared_next_are_kept_and_later_writes_found_at_the_turn() {
        let gate = Gate::new();
        let region = title(8 * PAGE);
        let data = memory(8 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (8 * PAGE) as u64, false);
        // Earlier frames took all of it.
        assert_eq!(copy.update(region, 8 * PAGE), 8 * PAGE);
        // The title writes this submission's data in pages 0, 2 and 7 and
        // other data in page 4, and submits it.
        write(region + 15, 2);
        write(region + 2 * PAGE + 5000, 3);
        write(region + 7 * PAGE + 20, 4);
        write(region + 4 * PAGE + 100, 5);
        // Beside the submission in front of it: what it reads.
        let reads = [
            Mark::Refresh(0, region + 10, region + 20),
            Mark::Refresh(0, region + 2 * PAGE + 4990, region + 2 * PAGE + 5010),
            Mark::Refresh(0, region + 7 * PAGE + 5, region + 7 * PAGE + 50),
        ];
        let ranges = next_ranges(&reads, 1, 64 << 10);
        assert_eq!(
            ranges,
            [(0, region + 10, region + PAGE), (0, region + 2 * PAGE, region + 3 * PAGE), (0, region + 7 * PAGE, region + 7 * PAGE + 50)]
        );
        let mut beside = 0;
        for &(_, from, to) in &ranges {
            for (from, to) in cut(from, to) {
                match refresh_piece(&gate, &copy, from, to) {
                    Outcome::Copied(n, _) => beside += n,
                    Outcome::Current(_) => {}
                    other => panic!("{other:?}"),
                }
            }
        }
        // Page 0 from the first read, page 2's written part, page 7 to the
        // last read.
        assert_eq!(beside, (4096 - 10) + 4096 + 50);
        // Meanwhile: the title writes more of the other data in page 4, and
        // a step in front of it (or a landing) writes page 2 again.
        write(region + 4 * PAGE + 200, 6);
        write(region + 2 * PAGE + 9000, 7);
        // Its turn refreshes the span of its reads: page 2's part written
        // before it was brought up to date is not copied again (the ends,
        // pages taken in part, are, as at every turn).
        let turn = copy.update(region + 10, 7 * PAGE + 50 - 10);
        assert_eq!(turn, (4096 - 10) + 4096 + 4096 + 50, "page 0's part, page 2's newly written part, page 4, page 7's part");
        // SAFETY: the test's own memory.
        let held = |offset: usize| unsafe { data.add(offset).read_volatile() };
        for offset in [15, 2 * PAGE + 5000, 7 * PAGE + 20, 4 * PAGE + 100, 4 * PAGE + 200, 2 * PAGE + 9000] {
            assert_eq!(held(offset), byte(region + offset), "at {offset:#x}");
        }
    }
}
