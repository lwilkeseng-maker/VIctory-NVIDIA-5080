//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`VICTORY_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are fxceless/victory-fork's, commit f85101b6
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in the
//! line.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;
use crate::host::gaps::{self, Change, Lane as Reason};

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    fn reason(_: &Self::Ask) -> Reason { Reason::Unknown }
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Why the last [`Work::take_along`] on this thread gave its `next` back
    /// (one of the `STOP_` places).
    fn refused() -> usize {
        STOP_OTHER
    }
    /// Whether [`Work::take_along`] may also be offered the first entry of
    /// another queue (`VICTORY_JOIN_ACROSS`, [`join_across`]).
    fn across() -> bool {
        false
    }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
    /// A mark taken when an entry that runs is put in the line (by the thread
    /// that puts it, before the line's lock): the round of the heaps' records
    /// begun after that (`crate::heap_marks`). 0: none.
    fn mark_now() -> u64 {
        0
    }
    /// A mark taken when a wait goes or is taken along (on our thread): a
    /// round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written
    /// only just before the wait was met (by the CPU, which writes, then
    /// meets the wait): it was met in memory. A wait met by a bottom-of-pipe
    /// write of a flight or of the submission it is taken along with is the
    /// card's order, not the CPU's.
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
    /// The higher of two marks (one that holds two numbers: of each).
    fn join(a: u64, b: u64) -> u64 {
        a.max(b)
    }
    /// The line moved: entries were put in it or taken out to be done (told
    /// with none of its locks held).
    fn moved() {}
    /// Diagnostics: what the thread that serves the line does from now on
    /// (one of the `DOING_` places).
    fn doing(_doing: usize) {}
    /// Diagnostics: whether something in `line` (what is in it) meets `ask`
    /// once it goes.
    fn in_line(_ask: &Self::Ask, _line: &mut dyn Iterator<Item = &Self>) -> bool {
        false
    }
    /// Diagnostics: the line stands, none of its queues' first entries free
    /// to go; the oldest of them is number `number`, which waits for `ask`
    /// (`in_line`: [`Work::in_line`]).
    fn stands(_number: u64, _ask: Option<&Self::Ask>, _in_line: bool) {}
    /// Whether it is a signal of a fence the title waits for
    /// (`crate::fence::watched`): what the title's frame stands on.
    fn urgent(&self) -> bool {
        false
    }
    /// Whether a submission stops taking submissions along behind an
    /// [`Work::urgent`] signal it took along ([`signal_soon`]).
    fn soon() -> bool {
        false
    }
    /// Whether the queue of the oldest [`Work::urgent`] signal goes before
    /// older entries of other queues ([`signal_first`]).
    fn first() -> bool {
        false
    }
}

/// What the thread that serves the line does ([`Work::doing`]): nothing is
/// in it; it stands at a fence wait, at a wait for a memory value, at lists
/// still being translated; it looks at what may go; it does a submission, a
/// present, anything else (a signal, a wait that goes).
const DOING_EMPTY: usize = 0;
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const DOING_FENCE: usize = 1;
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const DOING_VALUE: usize = 2;
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const DOING_LISTS: usize = 3;
const DOING_LOOK: usize = 4;
const DOING_RUN: usize = 5;
const DOING_PRESENT: usize = 6;
const DOING_OTHER: usize = 7;
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const DOINGS: usize = 8;

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (it is no longer in `items`;
    /// what that queue is given stays behind it all the same).
    running: Option<usize>,
    /// Other queues whose first entries were taken along with it
    /// ([`join_across`]): what they are given stays behind it too.
    also: Vec<usize>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past:
    /// what is behind a wait may have been written only before the wait was
    /// met, not before it was put in the line.
    floors: Vec<(usize, u64)>,
    /// Since when a present has stood behind work whose parts are not known
    /// yet, with nothing going.
    stuck: Option<Instant>,
}

impl<W> State<W> {
    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64, join: fn(u64, u64) -> u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = join(f.1, mark),
            None => self.floors.push((queue, mark)),
        }
    }
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
    /// One more than the highest number of an entry taken out to be done
    /// (an entry below it is being done or was done, or stands behind a
    /// wait of its queue while later ones go).
    taken: AtomicU64,
    /// [`fold_force`] for this line.
    fold_force: OnceLock<Option<Duration>>,
}

/// `VICTORY_FOLD_FORCE_MS=n`: a present that has stood n ms behind work
/// whose parts are not known yet goes on without it, as one goes past a
/// wait nobody meets. Off by default. A list thread held long (a driver
/// creating pipelines on a cold library takes 20 to 49 s) holds every
/// present behind it, and the title's watchdog writes to 0 once no frame
/// was shown for 30 s. A present that goes this way shows the image as the
/// card has it: the frame without the draws of what it went past.
fn fold_force() -> Option<Duration> {
    let ms: u64 = std::env::var("VICTORY_FOLD_FORCE_MS").ok()?.trim().parse().ok()?;
    (ms > 0).then(|| Duration::from_millis(ms))
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                also: Vec::new(),
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                floors: Vec::new(),
                stuck: None,
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
            taken: AtomicU64::new(0),
            fold_force: OnceLock::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W, mark: u64) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        state.items.push_back(Entry { number, queue, what, mark });
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what, mark);
        }
        state.asked += 1;
        gaps::change(Change::Notify);
        drop(state);
        self.work.notify_one();
        W::moved();
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always || state.running == Some(queue) || state.also.contains(&queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what, 0);
        } else {
            now();
        }
        state.asked += 1;
        gaps::change(Change::Notify);
        drop(state);
        self.work.notify_one();
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        gaps::change(Change::Notify);
        drop(state);
        self.work.notify_one();
        W::moved();
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_none() && state.also.is_empty() {
            return;
        }
        state.asked += 1;
        gaps::change(Change::Notify);
        let ticket = state.asked;
        self.work.notify_one();
        while state.served < ticket {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Submissions in the line or being done, of `queue` and of other queues
    /// (for `crate::fence::chain`: what a signal asked now stands behind).
    pub(super) fn ahead(&self, queue: usize) -> (usize, usize) {
        let state = self.lock();
        let (mut own, mut other) = (0, 0);
        for e in state.items.iter().filter(|e| e.what.runs()) {
            if e.queue == queue { own += 1 } else { other += 1 }
        }
        // What is being done now (with what it took along).
        if let Some(running) = state.running {
            if running == queue || state.also.contains(&queue) { own += 1 } else { other += 1 }
        }
        (own, other)
    }

    /// With [`Work::first`]: the queue of the oldest [`Work::urgent`] signal
    /// before `limit` and before any present, with the waits (not lists being
    /// translated) of that queue in front of the signal. `None`: there is no
    /// such signal.
    fn urgent_queue(state: &State<W>, limit: u64) -> Option<(usize, Vec<W::Ask>)> {
        let signal = state.items.iter().take_while(|e| e.number < limit && !e.what.shows()).find(|e| e.what.urgent())?;
        let (queue, number) = (signal.queue, signal.number);
        let asks = state
            .items
            .iter()
            .take_while(|e| e.number < number)
            .filter(|e| e.queue == queue && !e.what.folded())
            .filter_map(|e| e.what.ask())
            .collect();
        Some((queue, asks))
    }

    /// Waits until at most `most` presents are in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        while state.presents > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        while state.runs > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        let mut blocked = Reason::Unknown;
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    gaps::change(Change::Park(if state.items.is_empty() { Reason::NoEntries } else { blocked }));
                    if state.items.is_empty() {
                        W::doing(DOING_EMPTY);
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                    } else {
                        // It stands at something the CPU may write without
                        // a call of ours.
                        let (back, out) =
                            self.work.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                        state = back;
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                gaps::change(Change::Resume);
                (state.asked, state.next)
            };
            blocked = self.look(limit);
            let mut state = self.lock();
            state.served = state.served.max(asked);
            drop(state);
            self.moved.notify_all();
        }
    }

    /// Gives each of the first `most` entries that run of each queue in the
    /// line, in the line's order, with its number, to `each`, under the
    /// line's lock: nothing is taken out of the line, unfolded or taken
    /// along meanwhile ([`crate::host::early`]).
    fn runs_ahead(&self, most: usize, each: &mut dyn FnMut(u64, &W)) {
        let state = self.lock();
        // Per queue, how many were given.
        let mut given: Vec<(usize, usize)> = Vec::new();
        for e in state.items.iter().filter(|e| e.what.runs()) {
            let at = match given.iter().position(|g| g.0 == e.queue) {
                Some(at) => at,
                None => {
                    given.push((e.queue, 0));
                    given.len() - 1
                }
            };
            if given[at].1 >= most {
                continue;
            }
            given[at].1 += 1;
            each(e.number, &e.what);
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    fn look(&self, limit: u64) -> Reason {
        loop {
            if let Err(blocked) = self.step(limit) { return blocked; }
        }
    }

    /// The parts of `entry`, which stands for them, in place `at`.
    fn unfold(state: &mut State<W>, at: usize, entry: Entry<W>) {
        let began = Instant::now();
        let (number, queue, runs, mark) = (entry.number, entry.queue, usize::from(entry.what.runs()), entry.mark);
        let parts = entry.what.unfold();
        STATS[UNFOLDING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        state.runs -= runs;
        state.runs += parts.iter().filter(|p| p.runs()).count();
        for (i, what) in parts.into_iter().enumerate() {
            state.items.insert(at + i, Entry { number, queue, what, mark });
        }
    }

    /// With [`join_across`]: where the next entry to offer along with one of
    /// queue `own` stands in the line, of those before `limit`: the first of
    /// `own`'s, or, if one comes before it, the first entry of another queue
    /// (nothing of its queue in front of it) that is not `refused`, not a
    /// present, not still being translated and has no present of any queue
    /// in front of it. The order is the line's, which is the order of the
    /// title's calls.
    fn next_across(state: &State<W>, own: usize, refused: &[usize], limit: u64) -> Option<usize> {
        // Queues met so far: their first entry is behind us.
        let mut seen: Vec<usize> = Vec::new();
        let mut past_present = false;
        for (at, e) in state.items.iter().enumerate() {
            if e.number >= limit {
                continue;
            }
            if e.queue == own {
                return Some(at);
            }
            if seen.contains(&e.queue) {
                continue;
            }
            seen.push(e.queue);
            if e.what.shows() {
                past_present = true;
                continue;
            }
            if past_present || refused.contains(&e.queue) || e.what.folded() {
                continue;
            }
            return Some(at);
        }
        None
    }

    /// The number of the oldest present before `limit`, once it has stood
    /// [`fold_force`] behind work whose parts are not known yet.
    fn past_folded(&self, limit: u64) -> Option<u64> {
        let most = (*self.fold_force.get_or_init(fold_force))?;
        let mut state = self.lock();
        let present = state.items.iter().find(|e| e.number < limit && e.what.shows())?.number;
        let since = *state.stuck.get_or_insert_with(Instant::now);
        if since.elapsed() < most {
            return None;
        }
        tracing::warn!(
            ms = since.elapsed().as_millis() as u64,
            "a present went past work whose parts are not known yet: the frame is shown without its draws"
        );
        Some(present)
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(&self, limit: u64) -> Result<(), Reason> {
        W::doing(DOING_LOOK);
        // Each queue's first entry, oldest first.
        let mut heads: Vec<(u64, usize, Option<W::Ask>, bool)> = Vec::new();
        // Whether one of them stands for others not known yet.
        let mut folded = false;
        // With [`Work::first`]: the queue of the oldest urgent signal.
        let mut urgent = None;
        {
            let state = self.lock();
            for e in state.items.iter().take_while(|e| e.number < limit) {
                if !heads.iter().any(|h| h.1 == e.queue) {
                    heads.push((e.number, e.queue, e.what.ask(), e.what.shows()));
                    folded |= e.what.folded();
                }
            }
            if heads.is_empty() && state.items.is_empty() {
                W::doing(DOING_EMPTY);
            }
            if heads.len() > 1 && W::first() {
                urgent = Self::urgent_queue(&state, limit);
            }
        }
        let Some(&(first, ..)) = heads.first() else {
            return Err(Reason::Unknown);
        };
        // Diagnostics: what the line stands at, the oldest first entry (told
        // with none of the line's locks held).
        let stands = || {
            let ask = heads[0].2.as_ref();
            let in_line = ask.is_some_and(|ask| W::in_line(ask, &mut self.lock().items.iter().map(|e| &e.what)));
            W::stands(first, ask, in_line);
        };
        let ready = heads.iter().find(|(number, _, ask, shows)| match ask {
            Some(ask) => W::met(ask),
            // A present comes behind everything given before it.
            None => !shows || *number == first || !super::forces(),
        });
        // With [`Work::first`]: the first entry of the queue whose signal the
        // title waits for goes before older first entries of other queues, if
        // it is free to go and nothing of that queue in front of the signal
        // stands at a wait not met now (a wait for another queue would stand
        // longer behind that queue's work held back: then the line's order).
        // As when an older first entry stands at a wait: within a queue the
        // order is the title's; nothing passes a present (the signal is in
        // front of every present, so is its queue's first entry).
        let ready = match (ready, urgent) {
            (Some(oldest), Some((queue, asks))) if oldest.1 != queue => {
                match heads.iter().find(|h| h.1 == queue) {
                    Some(head) if head.2.as_ref().is_none_or(W::met) && asks.iter().all(W::met) => {
                        SOON[SOON_FIRST].fetch_add(1, Relaxed);
                        Some(head)
                    }
                    _ => Some(oldest),
                }
            }
            (ready, _) => ready,
        };
        let (number, forced) = match ready {
            Some(head) => (head.0, false),
            None => {
                // Nothing is free to run. With a present in the line the
                // oldest goes on regardless: a wait is not kept across
                // frames (`super::present`). (Not while there is work whose
                // parts are not known: it may be what is waited for.)
                let blocked = || {
                    #[cfg(feature = "diagnostics")]
                    let tracing = crate::timeline::on();
                    #[cfg(not(feature = "diagnostics"))]
                    let tracing = false;
                    if cfg!(test) || gaps::enabled() || tracing {
                        Reason::heads(heads.iter().map(|h| h.2.as_ref().map_or(Reason::Unknown, W::reason)))
                    } else {
                        Reason::Unknown
                    }
                };
                if folded {
                    let Some(present) = self.past_folded(limit) else {
                        stands();
                        return Err(blocked());
                    };
                    (present, true)
                } else {
                    let state = self.lock();
                    if !super::forces() || !state.items.iter().any(|e| e.number < limit && e.what.shows()) {
                        drop(state);
                        stands();
                        return Err(blocked());
                    }
                    (first, true)
                }
            }
        };
        let mut entry = {
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return Err(Reason::Unknown);
            };
            let Some(entry) = state.items.remove(at) else {
                return Err(Reason::Unknown);
            };
            state.stuck = None;
            state.running = Some(entry.queue);
            self.taken.fetch_max(entry.number + 1, Relaxed);
            entry
        };
        W::moved();
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        // The highest mark of what it is made of (`crate::heap_marks`).
        let mut mark = entry.mark;
        if entry.what.ask().is_some() && !entry.what.folded() && entry.what.raises() {
            // A wait that goes: what its queue has behind it was written
            // before it was met, which is now at the latest.
            let later = W::mark_later();
            self.lock().raise(entry.queue, later, W::join);
        }
        if entry.what.folded() {
            // Its parts take its place: behind everything before it, before
            // everything after it (they share its number; the first of them
            // is found first).
            let mut state = self.lock();
            state.running = None;
            let at = state.items.iter().position(|e| e.number > entry.number).unwrap_or(state.items.len());
            Self::unfold(&mut state, at, entry);
            drop(state);
            self.moved.notify_all();
            return Ok(());
        }
        // What follows it in its queue, if that can go with it. (Nobody else
        // takes anything out, and what comes in goes to the end.) With
        // [`Work::across`] also the first entry of another queue, in the
        // line's order ([`join_across`]).
        let across = runs > 0 && !forced && W::across();
        // Queues whose first entry was offered and given back since the
        // last one taken along; and the queues of what was taken along.
        let mut refused: Vec<usize> = Vec::new();
        let mut queues: Vec<usize> = vec![entry.queue];
        // An urgent signal was taken along: with [`Work::soon`] no submission
        // goes along behind it (it would be prepared, sent and run on the card
        // before the signal is given to the card).
        let mut urgent_taken = false;
        while runs > 0 && !forced {
            // (Another queue's entry counts as being done from the moment it
            // leaves the line, under the same lock: what that queue is given
            // meanwhile goes behind it, [`Lane::push_behind`]. `added`: it
            // was not so before.)
            let next = {
                let mut state = self.lock();
                let at = if across {
                    Self::next_across(&state, entry.queue, &refused, limit)
                } else {
                    state.items.iter().position(|e| e.queue == entry.queue && e.number < limit)
                };
                at.and_then(|at| {
                    let e = state.items.remove(at)?;
                    let added = e.queue != entry.queue && !state.also.contains(&e.queue);
                    if added {
                        state.also.push(e.queue);
                    }
                    Some((at, e, added))
                })
            };
            let Some((at, next, added)) = next else {
                join_stopped(STOP_NOTHING);
                break;
            };
            let other = next.queue != entry.queue;
            // (Back where it was: parts of one submission share a number.)
            // ([`Lane::next_across`] never gives another queue's.)
            if next.what.folded() {
                let free = next.what.ask().is_none_or(|ask| W::met(&ask));
                let mut state = self.lock();
                if free {
                    Self::unfold(&mut state, at, next);
                    continue;
                }
                state.items.insert(at, next);
                join_stopped(STOP_FOLDED);
                break;
            }
            if urgent_taken && next.what.runs() {
                if W::soon() {
                    let mut state = self.lock();
                    let queue = next.queue;
                    state.items.insert(at, next);
                    if added {
                        state.also.retain(|&q| q != queue);
                    }
                    drop(state);
                    SOON[SOON_STOPPED].fetch_add(1, Relaxed);
                    break;
                }
                // (Without the switch: how often it is held so.)
                SOON[SOON_HELD].fetch_add(1, Relaxed);
                urgent_taken = false;
            }
            let Entry { number, queue, what, mark: theirs } = next;
            let waits = what.ask().is_some() && what.raises();
            let urgent = what.urgent();
            match entry.what.take_along(what) {
                Ok(run) => {
                    urgent_taken |= urgent;
                    self.taken.fetch_max(number + 1, Relaxed);
                    runs += usize::from(run);
                    mark = W::join(mark, theirs);
                    refused.clear();
                    if waits {
                        let later = W::mark_later();
                        self.lock().raise(queue, later, W::join);
                    }
                    if other {
                        if !queues.contains(&queue) {
                            queues.push(queue);
                        }
                        JOIN_STOPS[ACROSS_TAKEN].fetch_add(u64::from(run), Relaxed);
                    }
                }
                Err(what) => {
                    let mut state = self.lock();
                    state.items.insert(at, Entry { number, queue, what, mark: theirs });
                    if added {
                        state.also.retain(|&q| q != queue);
                    }
                    drop(state);
                    if other {
                        // Its queue's first entry stays first; this one's
                        // own may still go.
                        refused.push(queue);
                        continue;
                    }
                    join_stopped(W::refused());
                    break;
                }
            }
        }
        if runs > 0 {
            let state = self.lock();
            let floor = queues.iter().map(|&q| state.floor(q)).fold(0, W::join);
            drop(state);
            entry.what.marked(W::join(mark, floor));
        }
        W::doing(if shows {
            DOING_PRESENT
        } else if runs > 0 {
            DOING_RUN
        } else {
            DOING_OTHER
        });
        entry.what.go(forced);
        W::doing(DOING_LOOK);
        {
            let mut state = self.lock();
            state.running = None;
            state.also.clear();
            state.presents -= usize::from(shows);
            state.runs -= runs;
        }
        self.moved.notify_all();
        Ok(())
    }
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence to reach the value. The line holds a
    /// reference to the fence (the title may release it meanwhile), and drops
    /// it when the wait is passed or the job is thrown away.
    Wait(crate::fence::FenceRef, u64),
    /// A part of a submission to the queue (its address) waits for a memory
    /// value.
    Value(usize, crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(usize, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the parts of it are known when they are.
    Lists(usize, Recordings),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, and the signals given behind them.
    Joined(usize, Vec<crate::list::Detached>, Vec<usize>, Vec<usize>, Vec<(crate::fence::FenceRef, u64)>),
    /// A signal of the queue's (the fence is held, as for a wait).
    Signal(crate::fence::FenceRef, u64),
    /// A frame is shown: the base texture (and optional overlay plane) and the states their lists leave them in.
    Present(
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        super::Shown,
    ),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Wait(crate::fence::FenceRef, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings),
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            Job::Wait(fence, value) => Some(Ask::Wait(fence.clone(), *value)),
            Job::Value(_, wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, lists) => Some(Ask::Lists(lists.clone())),
            _ => None,
        }
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, recordings) = self else {
            return vec![self];
        };
        let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
        let jobs = jobs_of(queue as This, &lists);
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        QUEUED.fetch_sub(1, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn mark_now() -> u64 {
        // (The clock first: what is ready now is ready when the round is
        // asked for.)
        let ready = crate::watch::ready_tick();
        marks(if crate::heap_marks::on() { crate::descriptor::round_after_now() } else { 0 }, ready)
    }

    fn mark_later() -> u64 {
        // (Asked for now: the round runs while the line does what is before
        // the part behind the wait.)
        let ready = crate::watch::ready_tick();
        marks(if crate::heap_marks::on() { crate::descriptor::round_after_now() } else { 0 }, ready)
    }

    fn join(a: u64, b: u64) -> u64 {
        let ((round, ready), (other, others)) = (marks_of(a), marks_of(b));
        marks(round.max(other), ready.max(others))
    }

    fn raises(&self) -> bool {
        // (Without the switch no mark is taken: the memory is not read.)
        if !crate::heap_marks::on() {
            return true;
        }
        match self {
            Job::Value(_, wait) => wait.met(),
            _ => true,
        }
    }

    fn marked(&mut self, mark: u64) {
        let (round, ready) = marks_of(mark);
        crate::heap_marks::set_mark(round);
        crate::watch::set_serving(ready);
    }

    fn moved() {
        crate::host::early::poke();
    }

    fn reason(ask: &Ask) -> Reason {
        match ask {
            Ask::Lists(recordings) => {
                #[cfg(feature = "diagnostics")]
                if crate::timeline::on() {
                    for r in recordings.iter().filter(|r| !r.done()) {
                        crate::timeline::point("lane awaiting recording", std::sync::Arc::as_ptr(r) as u64);
                    }
                }
                let _ = recordings;
                Reason::Recording
            }
            Ask::Wait(..) => Reason::Fence,
            Ask::Value(..) => Reason::Value,
        }
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            Ask::Wait(fence, value) => fence_met(fence.as_this(), *value),
            Ask::Value(wait) => super::value_met(wait),
            Ask::Lists(recordings) => recordings.iter().all(|r| r.done()),
        }
    }

    #[cfg(feature = "diagnostics")]
    fn doing(doing: usize) {
        thread_clock::doing(doing);
    }

    #[cfg(feature = "diagnostics")]
    fn in_line(ask: &Ask, line: &mut dyn Iterator<Item = &Job>) -> bool {
        let Ask::Wait(fence, value) = ask else {
            return false;
        };
        let (fence, value) = (fence.as_this(), *value);
        // (A loop: `Iterator::any` needs a sized iterator.)
        for job in line {
            let meets = match job {
                Job::Signal(f, v) => f.as_this() == fence && *v >= value,
                Job::Joined(.., signals) => signals.iter().any(|(f, v)| f.as_this() == fence && *v >= value),
                _ => false,
            };
            if meets {
                return true;
            }
        }
        false
    }

    #[cfg(feature = "diagnostics")]
    fn stands(number: u64, ask: Option<&Ask>, in_line: bool) {
        thread_clock::stands(number, ask, in_line);
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn refused() -> usize {
        REFUSED.get()
    }

    fn across() -> bool {
        join_across() && !crate::host::two_queues::on()
    }

    fn urgent(&self) -> bool {
        matches!(self, Job::Signal(fence, _) if crate::fence::watched(fence.as_this()))
    }

    fn soon() -> bool {
        signal_soon()
    }

    fn first() -> bool {
        signal_first()
    }

    #[allow(clippy::result_large_err)]
    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        // Why `next` is given back ([`Work::refused`]).
        let refuse = |why: usize, next: Job| {
            REFUSED.set(why);
            Err(next)
        };
        let (most, most_lists) = crate::host::joins();
        if most < 2 {
            return refuse(STOP_OTHER, next);
        }
        // Nothing but waits and signals that a submission may follow.
        let (queue, count, lists, signals) = match self {
            Job::Run(queue, lists, order) => (*queue, 1, (&*lists, &*order), &[][..]),
            Job::Joined(queue, lists, order, parts, signals) => (*queue, 1 + parts.len(), (&*lists, &*order), &signals[..]),
            _ => return refuse(STOP_OTHER, next),
        };
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(_, wait) => {
                let met = wait.met();
                let ahead = !met && crate::host::late_met_known(wait) == Some(true);
                if !met && !ahead && !hosts().any(|list| crate::host::will_meet(list, wait)) {
                    return refuse(STOP_VALUE, next);
                }
                // Met by a flight in the air: on a queue of its own the
                // submission would wait for it.
                if ahead && crate::host::two_queues::on() && !hosts().any(|list| crate::host::will_meet(list, wait)) {
                    crate::host::two_queues::value_passed(queue, wait);
                }
            }
            Job::Wait(fence, value) => {
                let value = *value;
                if !signals.iter().any(|(f, v)| f.as_this() == fence.as_this() && *v >= value) {
                    if !fence_met(fence.as_this(), value) {
                        return refuse(STOP_FENCE, next);
                    }
                    #[cfg(feature = "diagnostics")]
                    if crate::fence::completed(fence.as_this()) < value {
                        thread_clock::count(thread_clock::ON_CARD);
                    }
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, more, order) => {
                let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| more[i].host()).collect();
                if count >= most {
                    return refuse(STOP_MOST, next);
                }
                if lists.1.len() + runs.len() > most_lists {
                    return refuse(STOP_LISTS, next);
                }
                match crate::host::join_refusal(hosts(), &runs) {
                    Some(crate::host::JoinRefusal::Steps) => return refuse(STOP_STEPS, next),
                    Some(crate::host::JoinRefusal::Reads) => return refuse(STOP_READS, next),
                    None => {}
                }
            }
            Job::Present(..) => return refuse(STOP_PRESENT, next),
            Job::Joined(..) | Job::Lists(..) => return refuse(STOP_OTHER, next),
        }
        let taken = std::mem::replace(self, Job::Wait(crate::fence::FenceRef::none(), 0));
        let (queue, mut lists, mut order, mut parts, mut signals) = match taken {
            Job::Run(queue, lists, order) => (queue, lists, order, Vec::new(), Vec::new()),
            Job::Joined(queue, lists, order, parts, signals) => (queue, lists, order, parts, signals),
            other => {
                *self = other;
                return refuse(STOP_OTHER, next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals);
        Ok(run)
    }

    fn go(self, forced: bool) {
        let began = Instant::now();
        let runs = matches!(self, Job::Run(..) | Job::Joined(..));
        let operation = match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        };
        let _doing = crate::timeline::span(operation);
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        match self {
            // (A folded one is unfolded, never done.)
            Job::Lists(..) => {}
            Job::Wait(_fence, _value) => {
                // Diagnostics: passed before the fence got there, behind the
                // flight that signals it (`VICTORY_WAIT_ON_CARD`).
                #[cfg(feature = "diagnostics")]
                if !forced && crate::fence::completed(_fence.as_this()) < _value {
                    thread_clock::count(thread_clock::ON_CARD);
                }
            }
            Job::Value(queue, wait) => {
                if !forced {
                    crate::host::two_queues::value_passed(queue, &wait);
                }
            }
            Job::Run(queue, lists, order) => {
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || format!("RUN submission of {} lists (its thread's)", order.len()));
                #[cfg(feature = "diagnostics")]
                slowed();
                let after = crate::host::two_queues::take_after(queue);
                crate::host::two_queues::for_title(super::kind_of(queue), after, || match crate::host::host() {
                    Some(host) => host.execute_late(lists, order),
                    None => drop(lists),
                });
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, lists, order, parts, signals) => {
                #[cfg(feature = "diagnostics")]
                slowed();
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                let after = crate::host::two_queues::take_after(queue);
                crate::host::two_queues::for_title(super::kind_of(queue), after, || match crate::host::host() {
                    Some(host) => host.execute_parts(lists, order, &parts),
                    None => drop(lists),
                });
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, Relaxed);
                let chain = crate::fence::chain::on();
                for (fence, value) in signals {
                    #[cfg(feature = "diagnostics")]
                    crate::fence::latency::left_line(fence.as_this() as usize, value);
                    if chain {
                        crate::fence::chain::left_line(fence.as_this(), value);
                    }
                    if !crate::host::late_signal(fence.as_this(), value) {
                        crate::fence::set(fence.as_this(), value);
                    }
                }
            }
            Job::Signal(fence, value) => {
                #[cfg(feature = "diagnostics")]
                crate::fence::latency::left_line(fence.as_this() as usize, value);
                if crate::fence::chain::on() {
                    crate::fence::chain::left_line(fence.as_this(), value);
                }
                if !crate::host::late_signal(fence.as_this(), value) {
                    crate::fence::set(fence.as_this(), value);
                }
            }
            Job::Present(texture, overlay, shown) => {
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX { texture.state.load(Relaxed) } else { state };
                    let overlay = overlay.map(|(ov, ov_state)| {
                        let st = if ov_state == u32::MAX { ov.state.load(Relaxed) } else { ov_state };
                        (ov, st)
                    });
                    let shows = apart::Shows { texture, state, overlay, shown };
                    // On the thread that presents (`VICTORY_PRESENT_APART`),
                    // or here.
                    let left = if present_apart() { apart::hand(shows).err() } else { Some(shows) };
                    if let Some(shows) = left {
                        shows.show();
                    }
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
        }
        // (The mark was this submission's alone.)
        crate::heap_marks::set_mark(0);
        crate::watch::set_serving(0);
        let elapsed_us = began.elapsed().as_micros() as u64;
        STATS[BUSY].fetch_add(elapsed_us, Relaxed);
        // The submitting thread's own serial time (`VICTORY_PREP_NEXT`'s line).
        crate::host::early::serial(elapsed_us, runs);
        if elapsed_us >= 10_000 && crate::host::submission_timing() {
            tracing::info!(operation, elapsed_us, queued = QUEUED.load(Relaxed), forced, "slow submission worker job");
        }
    }
}

static LANE: Lane<Job> = Lane::new();

impl Lane<Job> {
    /// [`Lane::runs_ahead`] with the host lists of each submission, in the
    /// order they run: those it was given, or the lists of ours that its
    /// recordings were translated into, once all of them are (a submission
    /// still being translated is passed over; it is looked at again when the
    /// line next moves). The lists stay where they are: they are detached
    /// when the entry is unfolded or done, under the same lock.
    fn lists_ahead(&self, most: usize, each: &mut dyn FnMut(u64, &[&crate::host::HostList])) {
        self.runs_ahead(most, &mut |number, what| match what {
            Job::Run(_, lists, order) | Job::Joined(_, lists, order, ..) => {
                let hosts: Vec<&crate::host::HostList> = order.iter().filter_map(|&i| lists.get(i)).map(|l| l.host()).collect();
                each(number, &hosts);
            }
            Job::Lists(_, recordings) => {
                if !recordings.iter().all(|r| r.done()) {
                    return;
                }
                let hosts: Vec<&crate::host::HostList> =
                    recordings.iter().filter_map(|r| crate::list::host_list_held(r.back())).collect();
                each(number, &hosts);
            }
            _ => {}
        });
    }
}

/// For [`crate::host::early`]: the first `most` submissions of each queue in
/// the line, with their host lists ([`Lane::lists_ahead`]).
fn gather_ahead(most: usize, each: &mut dyn FnMut(u64, &[&crate::host::HostList])) {
    LANE.lists_ahead(most, each);
}

/// For [`crate::host::early`]: entries below this number were taken out of
/// the line to be done.
fn taken() -> u64 {
    LANE.taken.load(Relaxed)
}

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present; parts joined; what our thread spent taking the
/// lists of submissions whose translation was done out of the line.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;
/// Microseconds of [`Lane::unfold`] (the lists detached, new host lists
/// given to the title's lists), under the line's lock and not in [`BUSY`].
const UNFOLDING: usize = 11;

/// Since the last frame-rate line: why a submission took no more along
/// ([`Work::take_along`], `VICTORY_JOIN_PARTS`), by the `STOP_` places; and
/// ([`ACROSS_TAKEN`]) submissions of another queue taken along
/// ([`join_across`]). In every build: one count per submission the line's
/// thread does, and the frame line says where the ~30 submissions a frame
/// of the city stop being joined (13.8 joined, run 124).
static JOIN_STOPS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
/// Nothing more of its queue in the line yet (the line's thread is up to
/// the title's submit calls).
const STOP_NOTHING: usize = 0;
/// A submission's two marks in one: the round of the heaps' records it needs
/// (`crate::heap_marks`) and the clock's number when it was ready
/// (`crate::watch::rest_once`), 32 bits each. A number that does not fit is
/// 0, "none known": the round is then asked for at the preparing, and the
/// submission counts as ready only when it is prepared. (Both count a few
/// thousand a second at most: weeks of play.)
fn marks(round: u64, ready: u64) -> u64 {
    let fits = |n: u64| if n > u64::from(u32::MAX) { 0 } else { n };
    fits(round) << 32 | fits(ready)
}

/// [`marks`], apart again.
fn marks_of(mark: u64) -> (u64, u64) {
    (mark >> 32, mark & u64::from(u32::MAX))
}

/// Its next is still being translated (`VICTORY_THIN`).
const STOP_FOLDED: usize = 1;
/// `VICTORY_JOIN_PARTS` parts, or `VICTORY_JOIN_LISTS` lists, joined already.
const STOP_MOST: usize = 2;
const STOP_LISTS: usize = 3;
/// The next does on the CPU what may write title memory (a title buffer
/// copy done by the CPU, work that writes title memory): `crate::host::JoinRefusal::Steps`.
const STOP_STEPS: usize = 4;
/// The next reads what those ahead give their shaders, write back or write
/// when done: `crate::host::JoinRefusal::Reads`.
const STOP_READS: usize = 5;
/// A wait for a memory value that neither memory nor those ahead meet.
const STOP_VALUE: usize = 6;
/// A wait for a fence not there, nor signalled by those ahead.
const STOP_FENCE: usize = 7;
const STOP_PRESENT: usize = 8;
const STOP_OTHER: usize = 9;
const ACROSS_TAKEN: usize = 10;

/// Since the last frame-rate line, in every build: urgent signals
/// ([`Work::urgent`]) that had a submission taken along behind them (without
/// [`signal_soon`]); submissions not taken along behind one (with it); and
/// times the first entry of the queue of the oldest urgent signal went before
/// an older first entry of another queue ([`signal_first`]).
static SOON: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const SOON_HELD: usize = 0;
const SOON_STOPPED: usize = 1;
const SOON_FIRST: usize = 2;

/// Whether a submission takes no more submissions along behind a signal of a
/// fence the title waits for (`VICTORY_SIGNAL_SOON=1`; off by default;
/// `VICTORY_AB=<s>,VICTORY_SIGNAL_SOON` on and off while the title runs).
///
/// With `VICTORY_JOIN_PARTS` a submission takes along what follows it on its
/// queue: waits that are met, signals, and further submissions, which are
/// prepared together and sent as one flight, and only then are the signals
/// taken along given to the card, behind that whole flight (run 138: ~20 of
/// ~40 submissions a frame joined to the one before). A signal the title's
/// main thread waits for (`crate::fence::watched`; ~13 a frame, run 85) so
/// waits for the preparing of the parts behind it, and on the card for their
/// running. With the switch the submission ends at that signal: it goes to
/// the card behind its own parts, and what follows is prepared next, joined
/// with what follows it. The cost: more submissions, each with its fixed
/// share of the submitting thread's work (the "joined" count of the line
/// falls). Order is the same: what follows still goes behind the signal.
fn signal_soon() -> bool {
    crate::asked_for!("VICTORY_SIGNAL_SOON")
}

/// Whether the queue that has the oldest signal the title waits for in the
/// line goes first (`VICTORY_SIGNAL_FIRST=1`; off by default;
/// `VICTORY_AB=<s>,VICTORY_SIGNAL_FIRST`). Not with two host queues
/// (`crate::host::two_queues`).
///
/// The line does the oldest first entry of its queues that is free to go: a
/// signal of the graphics queue waits for its queue's submissions and for
/// every older submission of the compute and copy queues too, which the
/// signal does not need (queues are ordered only by their fences). With the
/// switch the first entry of that signal's queue goes first, as long as
/// nothing of that queue in front of the signal stands at a wait not met now
/// (a wait for another queue's signal would then stand longer: the line's
/// order is kept). Everything stays in its queue's order, and in front of
/// the next present; the line already lets a younger first entry go while an
/// older one stands at a wait, which is all this does.
fn signal_first() -> bool {
    crate::asked_for!("VICTORY_SIGNAL_FIRST") && !crate::host::two_queues::on()
}

/// The chain's switches, for `crate::fence::chain`'s line.
pub(super) fn switches() -> String {
    format!(
        "VICTORY_SIGNAL_SOON {}, VICTORY_SIGNAL_FIRST {}",
        if signal_soon() { "on" } else { "off" },
        if signal_first() { "on" } else { "off" }
    )
}

thread_local! {
    /// Why the last [`Job::take_along`] on this thread gave its next back.
    static REFUSED: std::cell::Cell<usize> = const { std::cell::Cell::new(STOP_OTHER) };
}

/// A submission took no more along, for reason `why` (a `STOP_` place).
fn join_stopped(why: usize) {
    JOIN_STOPS[why.min(STOP_OTHER)].fetch_add(1, Relaxed);
}

/// Whether a submission being done takes along the first entries of the
/// other queues too, in the line's order, and not only what follows it on
/// its own queue (`VICTORY_JOIN_ACROSS=1`; off by default; with
/// `VICTORY_AB=<s>,VICTORY_JOIN_ACROSS` on and off while the title runs).
/// Only with `VICTORY_JOIN_PARTS` (which joins at all) and one host queue.
///
/// In the city ~30 submissions a frame reach the host and 13.8 of them are
/// joined to the one before (run 124); each costs the submitting thread a
/// fixed share (the submission lock, a write-watch asking, a round of the
/// heaps' records, the list that sends to copies in the card's memory and
/// the compare, a `Signal`). The title's direct and compute queues take
/// turns, and a queue's part that waits for the other queue's signal stood
/// as that queue's first entry until the card had run and the relay had
/// landed the flight with the signal (`fence_met`), with this one's next
/// parts held behind it.
///
/// What changes: every title queue goes to the one host queue, in the order
/// the line sends things in, so another queue's first entry that is free to
/// go (its wait met in memory, or by a signal of what was already taken
/// along, as for a part of the same queue) may go in the same host
/// submission, as a part of its own (its own `ExecuteCommandLists`, as every
/// part). It goes after what it was taken with: the line's order for those
/// that come later in it, and for one that came earlier but stood at a wait
/// a queue's order is all the title asks (the queues run beside each other
/// on the console). The same [`crate::host::join_refusal`] test as for a part of
/// the same queue decides whether its CPU work may be done together.
/// Never past a present, never a submission still being translated; what
/// the other queue is given meanwhile goes behind it (`State::also`). Not
/// with two host queues (`crate::host::two_queues`), where a queue's kind
/// says which host queue its parts go to.
fn join_across() -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_ACROSS") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_ACROSS").is_some_and(|v| v == "1"))
}

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
/// A causal test (diagnostics): the submitting thread made slower on purpose, by
/// `VICTORY_SUBMIT_SLOW_US` microseconds (busy) before each submission it runs, while
/// `VICTORY_AB=<s>,VICTORY_SUBMIT_SLOW` has it on. If the frame grows by about what is added
/// a frame, that thread holds the frame; if not, something else does (runs 86-92 found the
/// title waiting for fences that sit in its line, yet taking work off it moved nothing).
#[cfg(feature = "diagnostics")]
fn slowed() {
    static US: OnceLock<Option<(u32, u64)>> = OnceLock::new();
    let Some((bit, us)) = *US.get_or_init(|| {
        let bit = crate::ab::bit("VICTORY_SUBMIT_SLOW")?;
        Some((bit, number("VICTORY_SUBMIT_SLOW_US").unwrap_or(300) as u64))
    }) else {
        return;
    };
    if !crate::ab::on(bit) {
        return;
    }
    let began = std::time::Instant::now();
    while (began.elapsed().as_micros() as u64) < us {
        std::hint::spin_loop();
    }
}

fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    let most = *MOST.get_or_init(|| number("VICTORY_SUBMIT_FRAMES").unwrap_or(1));
    // Diagnostics: one more frame ahead and not, while the title runs
    // (`crate::ab`, `VICTORY_AB=<s>,VICTORY_SUBMIT_FRAMES`).
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_SUBMIT_FRAMES") {
        return if on { most + 1 } else { most };
    }
    most
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// Whether a queue's wait for a fence goes to the card as soon as the
/// signal that meets it is behind a flight in the air
/// (`VICTORY_WAIT_ON_CARD=1`; off by default; in diagnostics builds also
/// `VICTORY_AB=<s>,VICTORY_WAIT_ON_CARD`).
///
/// Without it the queue stands at the wait until the fence is set, which is
/// when the relay has landed that flight: the card has run everything sent
/// before it and the queue's next part is still to be prepared, so the card
/// may go idle while the title's queues wait for each other. With it the
/// part behind the wait is prepared and sent at once, behind that flight on
/// the one queue the flights go to, which runs it only after the flight:
/// the order the wait asks for, as for a wait for a memory value a flight's
/// bottom-of-pipe write meets (`crate::host::late_met_known`). Preparing it
/// sees what the flights ahead write as any submission sent while flights
/// are in the air does (`crate::host::late_blocked`, the relay's ranges);
/// the fence itself is set when the flight has landed, as before, so the
/// title never sees it earlier. Not with two host queues (only planned,
/// `crate::host::two_queues`: such a wait is not in its plan).
fn wait_on_card() -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_WAIT_ON_CARD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_ON_CARD").is_some_and(|v| v == "1"))
}

/// Whether a queue may pass its wait for `fence` to reach `value`: the
/// fence is there, or with [`wait_on_card`] the signal that gets it there is
/// behind a flight in the air.
fn fence_met(fence: This, value: u64) -> bool {
    crate::fence::completed(fence) >= value || (wait_on_card() && crate::host::late_signal_pending(fence, value))
}

/// Whether presents are shown by a thread of their own, not by the thread
/// that serves the line (`VICTORY_PRESENT_APART=1`; off by default; in
/// diagnostics builds also `VICTORY_AB=<s>,VICTORY_PRESENT_APART`).
///
/// With DLSS Frame Generation the swap chain's Present call takes ~28-30 ms
/// of an ~80 ms frame (run 95's streamline line: frame generation paces the
/// frames it shows in it), and the thread that serves the line is the one
/// that makes it: nothing else is prepared or sent meanwhile, the card runs
/// out of flights, and once the call returns the line's backlog goes to the
/// card at once (flights queued ~12 ms behind each other, then gaps).
///
/// With it the line's thread hands the present over and waits only until
/// the swap chain's Present is called ([`present_calls`]): the copy to the
/// back buffer is sent, frame generation's tags and constants are given
/// (their states are those the line left), so all of that is ahead of what
/// the line sends next, as before. Only the call itself, with its pacing,
/// is beside the next frame's submissions. What to watch: frame generation's
/// work on the card reads the frame's tagged textures (depth, motion,
/// colour without the interface); if it is not put on the queue at the very
/// start of the call, the next frame's first submissions may run before it
/// (smears or wrong pixels in the generated frames only).
fn present_apart() -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_PRESENT_APART") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRESENT_APART").is_some_and(|v| v == "1"))
}

/// The swap chain's Present is called now (`crate::host`).
pub(super) fn present_calls() {
    apart::calls();
}

/// Presents shown by a thread of their own ([`present_apart`]).
mod apart {
    use std::cell::Cell;
    use std::collections::VecDeque;
    use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
    use std::time::Instant;

    use crate::resource::HostTexture;

    /// A present: the base texture and the state its lists leave it in,
    /// the overlay plane and its state, the frame.
    pub(super) struct Shows {
        pub(super) texture: Arc<HostTexture>,
        pub(super) state: u32,
        pub(super) overlay: Option<(Arc<HostTexture>, u32)>,
        pub(super) shown: super::super::Shown,
    }

    // SAFETY: as `Job`: D3D12 objects are free-threaded; a present is touched
    // by the thread that hands it over and then by the one that shows it.
    unsafe impl Send for Shows {}

    impl Shows {
        pub(super) fn show(self) {
            let over = self.overlay.as_ref().map(|(ov, state)| (&ov.texture, *state));
            super::super::show_planes(&self.texture.texture, self.state, over, self.shown);
        }
    }

    /// Presents handed over and not taken, in order; the number of the last
    /// handed over; the highest whose Present was called (or that was shown
    /// without one).
    struct Hands {
        waiting: VecDeque<(u64, Shows)>,
        handed: u64,
        called: u64,
    }

    static HANDS: Mutex<Hands> = Mutex::new(Hands { waiting: VecDeque::new(), handed: 0, called: 0 });
    static MOVED: Condvar = Condvar::new();

    thread_local! {
        /// The number of the present this thread shows now (0: none).
        static SHOWING: Cell<u64> = const { Cell::new(0) };
    }

    fn hands() -> MutexGuard<'static, Hands> {
        HANDS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Hands `shows` to the thread that presents and waits until it has
    /// called the swap chain's Present with it, or is done with it without
    /// one; given back if there is no such thread.
    #[allow(clippy::result_large_err)]
    pub(super) fn hand(shows: Shows) -> Result<(), Shows> {
        if !started() {
            return Err(shows);
        }
        let began = Instant::now();
        let _handing = crate::timeline::span("a present handed over, until its Present is called");
        let mut hands = hands();
        hands.handed += 1;
        let ticket = hands.handed;
        hands.waiting.push_back((ticket, shows));
        MOVED.notify_all();
        while hands.called < ticket {
            hands = MOVED.wait(hands).unwrap_or_else(|e| e.into_inner());
        }
        drop(hands);
        #[cfg(feature = "diagnostics")]
        {
            super::thread_clock::count(super::thread_clock::APART);
            super::thread_clock::add(super::thread_clock::HANDING_US, began.elapsed().as_micros() as u64);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = began;
        Ok(())
    }

    /// The swap chain's Present is called: if on the thread that presents,
    /// the line goes on.
    pub(super) fn calls() {
        let ticket = SHOWING.get();
        if ticket != 0 {
            reached(ticket);
        }
    }

    fn reached(ticket: u64) {
        let mut hands = hands();
        hands.called = hands.called.max(ticket);
        drop(hands);
        MOVED.notify_all();
    }

    /// Starts the thread, once: whether there is one.
    fn started() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let worker = || {
                crate::cores::keep_on_fast_cores("victory-present");
                // What it does is what the line waits for: it never waits
                // for the line (`crate::host::Host::execute`).
                super::OURS.set(true);
                let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(serve));
                if ended.is_err() {
                    // The line would stand at its next present for good.
                    crate::host::fail(format_args!("the thread that shows presents panicked"));
                }
            };
            match std::thread::Builder::new().name("victory-present".into()).spawn(worker) {
                Ok(_) => {
                    tracing::info!("presents are shown by a thread of their own, beside the line (VICTORY_PRESENT_APART)");
                    true
                }
                Err(e) => {
                    tracing::warn!(error = %e, "no thread to show presents: the line's thread shows them");
                    false
                }
            }
        })
    }

    fn serve() {
        loop {
            let (ticket, shows) = {
                let mut hands = hands();
                loop {
                    if let Some(next) = hands.waiting.pop_front() {
                        break next;
                    }
                    hands = MOVED.wait(hands).unwrap_or_else(|e| e.into_inner());
                }
            };
            let began = Instant::now();
            SHOWING.set(ticket);
            shows.show();
            SHOWING.set(0);
            reached(ticket);
            #[cfg(feature = "diagnostics")]
            super::thread_clock::add(super::thread_clock::APART_US, began.elapsed().as_micros() as u64);
            #[cfg(not(feature = "diagnostics"))]
            let _ = began;
        }
    }
}

/// Diagnostics: what the line's thread does by the clock, what it stands at
/// and why, and what it did while the card had nothing of ours queued (the
/// card's clock in `crate::host`, [`card_idle`]); a line every 5 s beside
/// the flight stamps' (`crate::host::flight_stamps`). (Not upstream's
/// `crate::host::gaps`, which this file also tells: that one times the
/// line's parking by reason; this one what the thread does and what the
/// card's idle time is spent on.)
#[cfg(feature = "diagnostics")]
mod thread_clock {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, MutexGuard};
    use std::time::Instant;

    use super::{Ask, DOING_EMPTY, DOING_FENCE, DOING_LISTS, DOING_LOOK, DOING_OTHER, DOING_PRESENT, DOING_RUN, DOING_VALUE, DOINGS};

    struct Clock {
        /// When the last stretch began (`None`: never).
        since: Option<Instant>,
        doing: usize,
        /// The card has nothing of ours queued.
        idle: bool,
        /// Microseconds by what the line's thread did, and of them those
        /// with the card idle.
        spent: [u64; DOINGS],
        idle_by: [u64; DOINGS],
        /// The entry the line last stood at, and at what.
        stood: (u64, usize),
    }

    static CLOCK: Mutex<Clock> = Mutex::new(Clock {
        since: None,
        doing: DOING_EMPTY,
        idle: false,
        spent: [0; DOINGS],
        idle_by: [0; DOINGS],
        stood: (u64::MAX, 0),
    });

    fn clock() -> MutexGuard<'static, Clock> {
        CLOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn flush(clock: &mut Clock) {
        let now = Instant::now();
        if let Some(since) = clock.since {
            let us = now.saturating_duration_since(since).as_micros() as u64;
            clock.spent[clock.doing] += us;
            if clock.idle {
                clock.idle_by[clock.doing] += us;
            }
        }
        clock.since = Some(now);
    }

    /// Fence waits passed before the fence got there (`VICTORY_WAIT_ON_CARD`).
    pub(super) const ON_CARD: usize = 0;
    /// The line stood (a new entry each time) at a fence wait whose signal
    /// is behind a flight in the air, behind what is still in the line, or
    /// not given yet (the CPU's, or a call to come).
    const FENCE_FLIGHT: usize = 1;
    const FENCE_LINE: usize = 2;
    const FENCE_NONE: usize = 3;
    /// It stood at a wait for a memory value that no flight in the air
    /// writes (the CPU's, or a later submission's), that flights may write
    /// in a way not known here, that a flight writes (looked at again).
    const VALUE_NONE: usize = 4;
    const VALUE_UNSURE: usize = 5;
    const VALUE_FLIGHT: usize = 6;
    /// It stood at lists still being translated.
    const LISTS: usize = 7;
    /// The title's fence waits given to the line, and of them those not
    /// reached then.
    pub(super) const GIVEN: usize = 8;
    pub(super) const NOT_THERE: usize = 9;
    /// Presents shown apart (`VICTORY_PRESENT_APART`), microseconds showing
    /// them there, and the line's thread waiting for them to reach the
    /// Present call.
    pub(super) const APART: usize = 10;
    pub(super) const APART_US: usize = 11;
    pub(super) const HANDING_US: usize = 12;
    const COUNTS: usize = 13;

    static COUNTED: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

    pub(super) fn count(what: usize) {
        add(what, 1);
    }

    pub(super) fn add(what: usize, n: u64) {
        COUNTED[what].fetch_add(n, Relaxed);
    }

    pub(super) fn doing(doing: usize) {
        let mut clock = clock();
        if clock.doing != doing || clock.since.is_none() {
            flush(&mut clock);
            clock.doing = doing;
        }
    }

    pub(super) fn card_idle(idle: bool) {
        let mut clock = clock();
        flush(&mut clock);
        clock.idle = idle;
    }

    pub(super) fn stands(number: u64, ask: Option<&Ask>, in_line: bool) {
        let at = match ask {
            Some(Ask::Wait(..)) => DOING_FENCE,
            Some(Ask::Value(_)) => DOING_VALUE,
            Some(Ask::Lists(_)) => DOING_LISTS,
            None => return,
        };
        doing(at);
        {
            let mut clock = clock();
            if clock.stood == (number, at) {
                return;
            }
            clock.stood = (number, at);
        }
        count(match ask {
            Some(Ask::Wait(fence, value)) if crate::host::late_signal_pending(fence.as_this(), *value) => FENCE_FLIGHT,
            Some(Ask::Wait(..)) if in_line => FENCE_LINE,
            Some(Ask::Wait(..)) => FENCE_NONE,
            Some(Ask::Value(wait)) => match crate::host::late_met_known(wait) {
                Some(false) => VALUE_NONE,
                None => VALUE_UNSURE,
                Some(true) => VALUE_FLIGHT,
            },
            _ => LISTS,
        });
    }

    pub(super) fn line(frames: f64) {
        let (spent, idle) = {
            let mut clock = clock();
            flush(&mut clock);
            (std::mem::take(&mut clock.spent), std::mem::take(&mut clock.idle_by))
        };
        let n: Vec<f64> = COUNTED.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
        let ms = |us: u64| us as f64 / 1000.0 / frames;
        let [s, i] = [spent, idle].map(|v| v.map(ms));
        let stood = |of: &[usize]| of.iter().map(|&k| n[k]).sum::<f64>();
        tracing::info!(
            "the line's thread per frame (VICTORY_WAIT_ON_CARD {}, VICTORY_PRESENT_APART {}): sending submissions {:.1} ms, \
             presenting {:.1} (the swap chain's Present with frame generation's pacing in it, unless apart), signals and waits \
             that go {:.1}, looking at what may go {:.1}; standing at fence waits {:.1} ms ({:.2} times: {:.2} with the signal \
             behind a flight in the air, {:.2} behind what is still in the line, {:.2} not given yet), at memory-value waits \
             {:.1} ms ({:.2} times: {:.2} written by no flight in the air, the CPU's or a later submission's; {:.2} written by \
             flights in a way not known here; {:.2} by a flight), at lists being translated {:.1} ms ({:.2} times), with \
             nothing in the line {:.1} ms; fence waits given {:.1} ({:.1} not reached then), {:.2} passed before the fence got \
             there (behind the flight that signals it); presents shown apart {:.2} ({:.1} ms showing there, the line's thread \
             waited {:.1} ms for them to reach the Present call)",
            if super::wait_on_card() { "on" } else { "off" },
            if super::present_apart() { "on" } else { "off" },
            s[DOING_RUN],
            s[DOING_PRESENT],
            s[DOING_OTHER],
            s[DOING_LOOK],
            s[DOING_FENCE],
            stood(&[FENCE_FLIGHT, FENCE_LINE, FENCE_NONE]),
            n[FENCE_FLIGHT],
            n[FENCE_LINE],
            n[FENCE_NONE],
            s[DOING_VALUE],
            stood(&[VALUE_NONE, VALUE_UNSURE, VALUE_FLIGHT]),
            n[VALUE_NONE],
            n[VALUE_UNSURE],
            n[VALUE_FLIGHT],
            s[DOING_LISTS],
            n[LISTS],
            s[DOING_EMPTY],
            n[GIVEN],
            n[NOT_THERE],
            n[ON_CARD],
            n[APART],
            n[APART_US] / 1000.0,
            n[HANDING_US] / 1000.0,
        );
        tracing::info!(
            "the card with nothing of ours queued per frame (the card's clock): {:.1} ms, by what the line's thread did \
             meanwhile: sending submissions {:.1} (preparing them, or waiting in them for landings), presenting {:.1} (frame \
             generation's own work on the card counts as idle here: no signal of ours is behind it), signals and waits that go \
             {:.1}, looking at what may go {:.1}, standing at fence waits {:.1}, at memory-value waits {:.1}, at lists being \
             translated {:.1}, with nothing in the line {:.1}; the flight stamps' gaps beyond this are other work on the queue \
             (presents, frame generation) or the card starting what was sent",
            i.iter().sum::<f64>(),
            i[DOING_RUN],
            i[DOING_PRESENT],
            i[DOING_OTHER],
            i[DOING_LOOK],
            i[DOING_FENCE],
            i[DOING_VALUE],
            i[DOING_LISTS],
            i[DOING_EMPTY],
        );
    }
}

/// Diagnostics: the card has nothing of ours queued from now on (`idle`),
/// or has again (`crate::host`'s card clock).
#[cfg(feature = "diagnostics")]
pub(super) fn card_idle(idle: bool) {
    thread_clock::card_idle(idle);
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "1") || crate::list::thin::wanted()) && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(any(feature = "diagnostics", feature = "ab"))]
pub(super) fn leave() {
    LANE.wait_presents(0);
    LANE.drain();
}

/// Starts the thread, once: whether there is one.
fn started() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::host::late_free_present() || !super::cuts() {
            tracing::warn!("VICTORY_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: submissions are prepared by the thread that makes them");
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_submit_core("victory-submit");
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("victory-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)"
                );
                // The threads that prepare what is in the line ahead
                // (`VICTORY_PREP_AHEAD`), if they may be wanted.
                crate::host::early::start(gather_ahead, taken);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Relaxed)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    let queue = this as usize;
    if crate::list::thin::on() {
        let recordings = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        let before = QUEUED.fetch_add(1, Relaxed);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        LANE.push(queue, [Job::Lists(queue, recordings)]);
        room(before + 1);
        return;
    }
    let jobs = jobs_of(this, lists);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue, jobs);
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// What a submission of `lists` is in the line.
fn jobs_of(this: This, lists: &[This]) -> Vec<Job> {
    let queue = this as usize;
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} lists {named:?} to the line (the first {first} in one piece)",
            super::kind_of(queue)
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        jobs.push(Job::Run(queue, taken, order));
    }
    if first < lists.len() {
        for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
            jobs.extend(waits.into_iter().map(|wait| Job::Value(queue, wait)));
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let chain = crate::fence::chain::on();
    if chain {
        let (own, other) = LANE.ahead(this as usize);
        crate::fence::chain::asked(fence, value, own, other);
    }
    LANE.push_behind(this as usize, false, Job::Signal(crate::fence::FenceRef::retain(fence), value), || {
        if chain {
            crate::fence::chain::left_line(fence, value);
        }
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence, value);
        }
    });
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let always = crate::fence::completed(fence) < value;
    #[cfg(feature = "diagnostics")]
    {
        thread_clock::count(thread_clock::GIVEN);
        if always {
            thread_clock::count(thread_clock::NOT_THERE);
        }
    }
    LANE.push_behind(this as usize, always, Job::Wait(crate::fence::FenceRef::retain(fence), value), || {});
}

/// A present on queue `this` of `texture`, in the state the lists recorded so
/// far leave it in.
pub(super) fn present(
    this: This,
    texture: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    overlay: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    shown: super::Shown,
) {
    QUEUED.fetch_add(1, Relaxed);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    LANE.push(this as usize, [Job::Present(texture, overlay, shown)]);
    let began = Instant::now();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    LANE.wait_presents(frames_most());
    STATS[AT_PRESENT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (VICTORY_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms, and {:.2} ms more taking translated lists out of the \
         line (under its lock); threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a present {:.2}; {:.1} of the \
         submissions were prepared together with the one before them (VICTORY_JOIN_PARTS)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(UNFOLDING),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames
    );
    let j: Vec<f64> = JOIN_STOPS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    if crate::host::joins().0 > 1 {
        tracing::info!(
            "joining submissions, per frame: took no more along at {:.1}: nothing more of its queue in the line {:.1}, the next \
             still translated {:.1}, parts or lists at the most {:.1} / {:.1}, the next copies or writes title memory on the CPU \
             {:.1}, it reads what those ahead write {:.1}, a memory value not met {:.1}, a fence not met {:.1}, a present {:.1}, \
             other {:.1}; {:.1} of another queue taken along (VICTORY_JOIN_ACROSS {})",
            j[..=STOP_OTHER].iter().sum::<f64>(),
            j[STOP_NOTHING],
            j[STOP_FOLDED],
            j[STOP_MOST],
            j[STOP_LISTS],
            j[STOP_STEPS],
            j[STOP_READS],
            j[STOP_VALUE],
            j[STOP_FENCE],
            j[STOP_PRESENT],
            j[STOP_OTHER],
            j[ACROSS_TAKEN],
            if join_across() { "on" } else { "off" },
        );
    }
    let soon: Vec<f64> = SOON.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "signals the title waits for, in the line per frame ({}): {:.1} had a submission taken along behind them, {:.1} \
         submissions were not taken along behind one; their queue went first {:.1} times",
        switches(),
        soon[SOON_HELD],
        soon[SOON_STOPPED],
        soon[SOON_FIRST],
    );
    #[cfg(feature = "diagnostics")]
    thread_clock::line(frames);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
        /// Stands for its parts, which are known once the fence has the value.
        Folded(usize, u64, Vec<T>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) | &T::Folded(fence, value, _) => Some((fence, value)),
                _ => None,
            }
        }
        fn reason(_: &Self::Ask) -> Reason { Reason::Fence }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..) | T::Folded(..))
        }
        fn folded(&self) -> bool {
            matches!(self, T::Folded(..))
        }
        fn unfold(self) -> Vec<T> {
            match self {
                T::Folded(_, _, parts) => parts,
                other => vec![other],
            }
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) => Ok(false),
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Folded(..) => unreachable!("a folded one is unfolded"),
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
        }
        fn mark_now() -> u64 {
            NOW.get()
        }
        fn mark_later() -> u64 {
            LATER.get()
        }
        fn marked(&mut self, mark: u64) {
            let name = match self {
                T::Run(name, _) | T::Slow(name, ..) => name.to_string(),
                T::Group(names, ..) => names.join("+"),
                _ => "?".into(),
            };
            MARKS.with(|m| m.borrow_mut().push((name, mark)));
        }
        fn doing(doing: usize) {
            DOING.with(|d| d.borrow_mut().push(doing));
        }
        fn in_line(ask: &(usize, u64), line: &mut dyn Iterator<Item = &T>) -> bool {
            for t in line {
                if matches!(t, &T::Signal(f, v, _) if f == ask.0 && v >= ask.1) {
                    return true;
                }
            }
            false
        }
        fn stands(number: u64, ask: Option<&(usize, u64)>, in_line: bool) {
            STOOD.with(|s| s.borrow_mut().push((number, ask.copied(), in_line)));
        }
        fn across() -> bool {
            ACROSS.get()
        }
        fn urgent(&self) -> bool {
            matches!(self, T::Signal(f, ..) if URGENT.with(|u| u.borrow().contains(f)))
        }
        fn soon() -> bool {
            SOON_HERE.get()
        }
        fn first() -> bool {
            FIRST_HERE.get()
        }
    }

    /// With [`Work::soon`]: a submission takes along a signal the title
    /// waits for and nothing that runs behind it; what follows is joined
    /// with what follows it. Other signals are taken along as before.
    #[test]
    fn a_signal_the_title_waits_for_ends_a_joined_submission() {
        let log: Log = Default::default();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        let (f, g) = (fence(), fence());
        URGENT.with(|u| u.borrow_mut().push(f));
        let line = |soon: bool, signalled: usize, value: u64| {
            SOON_HERE.set(soon);
            log.lock().unwrap().clear();
            let lane = Lane::new();
            lane.push(1, [part("a"), T::Signal(signalled, value, log.clone()), part("b"), part("c")]);
            look(&lane);
            assert_eq!(crate::fence::completed(signalled as This), value);
            let state = lane.lock();
            assert_eq!((state.runs, state.items.len()), (0, 0));
            drop(state);
            log.lock().unwrap().clone()
        };
        assert_eq!(line(false, f, 1), ["a+b+c"], "without the switch: joined behind the signal");
        assert_eq!(line(true, f, 2), ["a", "b+c"]);
        assert_eq!(line(true, g, 1), ["a+b+c"], "a fence the title does not wait for");
        SOON_HERE.set(false);
        URGENT.with(|u| u.borrow_mut().clear());
    }

    /// With [`Work::first`]: the queue of a signal the title waits for goes
    /// before older entries of other queues, in its own order; not when a
    /// wait of its queue in front of the signal is not met, and never past a
    /// present.
    #[test]
    fn the_queue_of_a_signal_the_title_waits_for_goes_first() {
        let log: Log = Default::default();
        let run = |name| T::Run(name, log.clone());
        let (f, g) = (fence(), fence());
        URGENT.with(|u| u.borrow_mut().push(f));
        let frame = |first: bool| {
            FIRST_HERE.set(first);
            log.lock().unwrap().clear();
            let lane = Lane::new();
            lane.push(2, [run("compute 1")]);
            lane.push(1, [run("draw 1")]);
            lane.push(1, [run("draw 2")]);
            lane.push_behind(1, false, T::Signal(f, 7, log.clone()), || panic!("queue 1 is not empty"));
            lane.push(2, [run("compute 2")]);
            look(&lane);
            log.lock().unwrap().clone()
        };
        assert_eq!(frame(false), ["compute 1", "draw 1", "draw 2", "signal 7", "compute 2"]);
        assert_eq!(frame(true), ["draw 1", "draw 2", "signal 7", "compute 1", "compute 2"]);

        // A wait of its queue in front of the signal, not met: the line's
        // order (queue 2's signal meets it).
        log.lock().unwrap().clear();
        let lane = Lane::new();
        lane.push(2, [run("compute 1")]);
        lane.push(1, [run("draw 1"), T::Wait(g, 1), run("draw 2")]);
        lane.push_behind(1, false, T::Signal(f, 8, log.clone()), || panic!("queue 1 is not empty"));
        lane.push_behind(2, true, T::Signal(g, 1, log.clone()), || {});
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["compute 1", "draw 1", "signal 1", "draw 2", "signal 8"]);

        // Not past a present of another queue.
        log.lock().unwrap().clear();
        let lane = Lane::new();
        lane.push(2, [run("compute")]);
        lane.push(3, [T::Present("present", log.clone())]);
        lane.push(1, [run("draw")]);
        lane.push_behind(1, false, T::Signal(f, 9, log.clone()), || panic!("queue 1 is not empty"));
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["compute", "present", "draw", "signal 9"]);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
        drop(state);
        FIRST_HERE.set(false);
        URGENT.with(|u| u.borrow_mut().clear());
    }

    /// What a signal asked now stands behind: submissions of its queue and of
    /// others, in the line.
    #[test]
    fn what_a_signal_stands_behind_is_counted_by_queue() {
        let log: Log = Default::default();
        let run = |name| T::Run(name, log.clone());
        let lane = Lane::new();
        lane.push(1, [run("a")]);
        lane.push(2, [run("b"), T::Wait(fence(), 1), run("c")]);
        assert_eq!(lane.ahead(1), (1, 2));
        assert_eq!(lane.ahead(2), (2, 1));
        assert_eq!(lane.ahead(3), (0, 3));
    }

    /// With [`Work::across`]: another queue's first entry goes along with a
    /// submission in the line's order, a wait it stands at only once what
    /// was taken along meets it, never past a present; and nothing of that
    /// queue stays counted as being done afterwards.
    #[test]
    fn other_queues_first_entries_are_taken_along_in_the_lines_order() {
        let log: Log = Default::default();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        ACROSS.set(true);
        // The order of the title's calls, whatever queue.
        let lane = Lane::new();
        lane.push(1, [part("a")]);
        lane.push(2, [part("b")]);
        lane.push(1, [part("c")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["a+b+c"]);
        // Without it: the queue's own only.
        ACROSS.set(false);
        log.lock().unwrap().clear();
        let lane = Lane::new();
        lane.push(1, [part("a")]);
        lane.push(2, [part("b")]);
        lane.push(1, [part("c")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["a+c", "b"]);
        // A wait of the other queue goes once a signal taken along meets it.
        ACROSS.set(true);
        log.lock().unwrap().clear();
        let f = fence();
        let lane = Lane::new();
        lane.push(2, [T::Wait(f, 1), part("b")]);
        lane.push(1, [part("a")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("queue 1 is not empty"));
        lane.push(1, [part("c")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["a+b+c"]);
        assert_eq!(value(f), 1);
        assert!(lane.lock().items.is_empty());
        // What was taken along is not counted as being done any more: a
        // signal of queue 2 with nothing of it in the line is at once.
        let mut now = false;
        lane.push_behind(2, false, T::Signal(f, 2, log.clone()), || now = true);
        assert!(now && lane.lock().also.is_empty());
        // Not past a present of another queue.
        log.lock().unwrap().clear();
        let lane = Lane::new();
        lane.push(1, [part("a")]);
        lane.push(2, [T::Present("p", log.clone())]);
        lane.push(3, [part("b")]);
        lane.push(1, [part("c")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["a+c", "p", "b"]);
        ACROSS.set(false);
    }

    /// [`Lane::next_across`]: the first of the queue's own, or another
    /// queue's first entry before it that may be offered.
    #[test]
    fn next_across_offers_first_entries_only() {
        let log: Log = Default::default();
        let lane: Lane<T> = Lane::new();
        let f = fence();
        lane.push(2, [T::Wait(f, 1), T::Run("x", log.clone())]);
        lane.push(3, [T::Folded(f, 1, Vec::new())]);
        lane.push(1, [T::Run("own", log.clone())]);
        let state = lane.lock();
        // Queue 2's wait first; refused, its run is not a first entry, and
        // queue 3's is still being translated: the queue's own.
        assert_eq!(Lane::next_across(&state, 1, &[], u64::MAX), Some(0));
        assert_eq!(Lane::next_across(&state, 1, &[2], u64::MAX), Some(3));
        // Nothing of the queue's own before the limit.
        assert_eq!(Lane::next_across(&state, 1, &[2], 3), None);
        assert_eq!(Lane::next_across(&state, 4, &[2], u64::MAX), Some(3));
        assert_eq!(Lane::next_across(&state, 4, &[2, 1], u64::MAX), None);
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// What [`Work::across`] gives in a test.
        static ACROSS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// Fences whose signals are [`Work::urgent`] in a test, and what
        /// [`Work::soon`] and [`Work::first`] give.
        static URGENT: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
        static SOON_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        static FIRST_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// What [`Work::mark_now`] and [`Work::mark_later`] give in a test.
        static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The marks submissions were done with, by name.
        static MARKS: std::cell::RefCell<Vec<(String, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
        /// What [`Work::doing`] and [`Work::stands`] were told.
        static DOING: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
        static STOOD: std::cell::RefCell<Vec<(u64, Option<(usize, u64)>, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// The thread that serves the line is told what it does: a submission
    /// and a present as such, and where it stands the oldest of its queues'
    /// first entries, with whether something still in the line meets it.
    #[test]
    fn the_line_says_what_it_does_and_what_it_stands_at() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        // Queue 2 waits for what queue 1 signals behind a wait of its own.
        lane.push(1, [T::Run("a", log.clone())]);
        lane.push(2, [T::Wait(f, 1), T::Run("behind the signal", log.clone())]);
        lane.push(1, [T::Wait(f, 7), T::Signal(f, 1, log.clone())]);
        DOING.take();
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["a"]);
        let doing = DOING.take();
        assert!(doing.contains(&DOING_RUN) && doing.contains(&DOING_LOOK));
        // Numbers: a 0, queue 2's wait 1, queue 1's wait 3.
        assert_eq!(STOOD.take(), [(1, Some((f, 1)), true)]);
        // Nothing in the line: told so.
        crate::fence::set(f as This, 7);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["a", "behind the signal", "signal 1"]);
        assert!(STOOD.take().is_empty());
        lane.push(1, [T::Present("present", log.clone())]);
        look(&lane);
        let doing = DOING.take();
        assert!(doing.contains(&DOING_PRESENT));
        assert_eq!(doing.last(), Some(&DOING_EMPTY));
    }

    /// A submission's two marks in one: each is kept for itself, the higher
    /// of each when two are joined (one from a later moment need not be the
    /// higher in both), and one that does not fit is "none known".
    #[test]
    fn two_marks_in_one_are_joined_each_for_itself() {
        assert_eq!(marks_of(marks(7, 9)), (7, 9));
        assert_eq!(marks_of(<Job as Work>::join(marks(7, 2), marks(3, 9))), (7, 9));
        assert_eq!(marks_of(<Job as Work>::join(marks(3, 9), marks(7, 2))), (7, 9));
        assert_eq!(<Job as Work>::join(0, 0), 0);
        assert_eq!(<Job as Work>::join(0, marks(4, 5)), marks(4, 5));
        // (Only the round known, as with `VICTORY_REST_ONCE` off and the
        // heaps' records asked for at the submit: the round as it was.)
        assert_eq!(marks_of(marks(11, 0)), (11, 0));
        let most = u64::from(u32::MAX);
        assert_eq!(marks_of(marks(most, most)), (most, most));
        assert_eq!(marks_of(marks(most + 1, 5)), (0, 5));
        assert_eq!(marks_of(marks(5, most + 1)), (5, 0));
    }

    /// (Ported from Belobug/VIctory-Belobug-AMD 673be0e.) A submission is
    /// done with the mark taken when it was put in the line, or, behind a
    /// wait of its queue, at least the one taken when that wait went (what
    /// is behind a wait may be written only before it is met); one taken
    /// along with others, the highest of all.
    #[test]
    fn a_submission_needs_what_was_written_before_it_and_its_queues_waits() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        NOW.set(5);
        lane.push(1, [run("a")]);
        NOW.set(6);
        lane.push(1, [T::Wait(f, 1), run("b")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("a".to_string(), 5)], "b stands at its wait");
        // The wait is met later; what b reads may have been written just
        // before that.
        LATER.set(9);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(MARKS.take(), [("b".to_string(), 9)]);
        // Another queue went past no wait; this one did, for good.
        NOW.set(7);
        lane.push(2, [run("c")]);
        NOW.set(3);
        lane.push(1, [run("d")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("c".to_string(), 7), ("d".to_string(), 9)]);
        // Taken along: a met wait between two parts raises them both.
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(10);
        LATER.set(12);
        lane.push(3, [part("x"), T::Wait(f, 1), part("y")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("x+y".to_string(), 12)]);
        // A present is no submission: it is told no mark.
        lane.push(3, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(MARKS.take().is_empty());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "x+y", "present"]);
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    #[test]
    fn a_delayed_fence_reports_its_head_until_the_producer_finishes() {
        let lane = Lane::new();
        let f = fence();
        let log: Log = Default::default();
        lane.push(1, [T::Wait(f, 2), T::Run("after", log.clone())]);
        assert_eq!(lane.look(u64::MAX), Reason::Fence);
        assert!(log.lock().unwrap().is_empty());
        lane.push(2, [T::Signal(f, 2, log.clone())]);
        lane.look(u64::MAX);
        assert!(lane.lock().items.is_empty());
        assert_eq!(*log.lock().unwrap(), ["signal 2", "after"]);
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// What is prepared ahead is the first submissions of each queue still
    /// in the line, whatever stands before them; what was taken out to be
    /// done is told by number.
    #[test]
    fn what_is_ahead_is_the_first_submissions_of_each_queue() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        let ahead = |lane: &Lane<T>| {
            let mut numbers = Vec::new();
            lane.runs_ahead(2, &mut |number, what| {
                assert!(what.runs());
                numbers.push(number);
            });
            numbers
        };
        // Numbers 0 to 2, and 3 to 5 behind a wait of another queue.
        lane.push(1, [run("a"), run("b"), run("c")]);
        lane.push(2, [T::Wait(f, 1), run("x"), run("y")]);
        assert_eq!(ahead(&lane), [0, 1, 4, 5]);
        assert_eq!(lane.taken.load(Relaxed), 0);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c"]);
        assert_eq!(lane.taken.load(Relaxed), 3);
        assert_eq!(ahead(&lane), [4, 5], "the queue that stands at its wait");
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(lane.taken.load(Relaxed), 6);
        assert!(ahead(&lane).is_empty());
        // Taken along: told too.
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(3, [part("p"), part("q")]);
        assert_eq!(ahead(&lane), [6, 7]);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "p+q");
        assert_eq!(lane.taken.load(Relaxed), 8);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// Work whose parts are not known holds a present, which is not forced
    /// past it; with `VICTORY_FOLD_FORCE_MS` it is, after that long, and the
    /// work keeps its place and goes once it is known.
    #[test]
    fn a_present_goes_past_folded_work_only_after_the_limit() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(1, [T::Folded(f, 1, vec![run("lists")])]);
        lane.push(1, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(log.lock().unwrap().is_empty(), "without the switch it stands");
        let lane = Lane::new();
        lane.fold_force.set(Some(Duration::from_millis(30))).unwrap();
        lane.push(1, [T::Folded(f, 1, vec![run("lists")])]);
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        look(&lane);
        assert!(log.lock().unwrap().is_empty(), "not before the limit");
        std::thread::sleep(Duration::from_millis(40));
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["present"], "what is behind the folded work on its queue stays");
        assert_eq!(lane.lock().presents, 0);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["present", "lists", "next frame"]);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len(), state.stuck), (0, 0, 0, None));
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }
}
